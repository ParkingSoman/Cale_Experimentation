"""Reversible physical in-memory slices. Reopen the immutable parent files for restoration."""

from contextlib import contextmanager
from fast_fetch import ROOT
from runtime import load
from surgery import survivors
from replacement import substitute, trial


@contextmanager
def shrink(e, cut, mode):
    import mlx.core as mx

    if sum(map(len, cut)) < 400:
        with trial(e, cut, mode):
            yield
        return
    # Never hold a second checkpoint. Keep the small routing matrices and bank modules.
    # Each bank's payload is replaced in-place with freshly gathered packed rows.
    restore = []
    for i, ids in enumerate(survivors(cut)):
        if not cut[i]:
            continue
        mlp = e.model.layers[i].mlp
        bank = mlp.switch_mlp
        gate = mlp.gate.weight
        ix = mx.array(ids, mx.uint32)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            op = getattr(bank, proj)
            for key in ("weight", "scales", "biases"):
                if getattr(op, key).shape[0] != 256:
                    raise ValueError("Original bank required")
                setattr(op, key, getattr(op, key)[ix])
                mx.eval(getattr(op, key))
        restore.append((i, bank, gate))
        if mode == "compact":
            mlp.gate.weight = gate[ix]
            mlp.num_experts = len(ids)
        else:
            mlp.switch_mlp = substitute(bank, gate, ids, mode, True)
    mx.clear_cache()
    print(
        "packed",
        mode,
        sum(map(len, cut)),
        round(mx.get_active_memory() / 2**30, 3),
        "GiB",
        flush=True,
    )
    try:
        yield
    finally:
        idx = load(ROOT / "model.safetensors.index.json")["weight_map"]
        sources = {}
        for i, bank, gate in restore:
            mlp = e.model.layers[i].mlp
            mlp.switch_mlp = bank
            mlp.gate.weight = gate
            mlp.num_experts = 256
            for proj in ("gate_proj", "up_proj", "down_proj"):
                op = getattr(bank, proj)
                for key in ("weight", "scales", "biases"):
                    name = (
                        f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}.{key}"
                    )
                    shard = idx[name]
                    if shard not in sources:
                        sources[shard] = mx.load(str(ROOT / shard))
                    setattr(op, key, sources[shard].pop(name))
        sources.clear()
        mx.clear_cache()
