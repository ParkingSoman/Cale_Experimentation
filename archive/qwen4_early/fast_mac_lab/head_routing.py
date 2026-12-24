"""Compare pre-attention query/key swaps and value swaps with gates untouched."""

from contextlib import contextmanager
import numpy as np
from head_probe import regions, forward
from head_capture import ROOT
from kant_capture import HERE, inputs, digest, save_json
from kant_pairs import build, KANT_AXES
from qualify_kant import PILOT


def channels(layer):
    if layer.linear_attn is not None:
        block = layer.linear_attn
        dim = 2 * block.key_dim
        yield (
            block,
            "in_proj_qkv",
            np.arange(dim + block.value_dim) < dim,
            np.arange(dim + block.value_dim) >= dim,
        )
    else:
        block = layer.self_attn
        # The second half within each full-attention query head is the output gate.
        q = np.tile(np.arange(2 * block.head_dim) < block.head_dim, block.num_heads)
        yield block, "q_proj", q, np.zeros_like(q)
        yield block, "k_proj", True, False
        yield block, "v_proj", False, True


@contextmanager
def patch_route(eng, donor, store, mask, mode):
    import mlx.core as mx

    originals = []
    try:
        for idx, layer in enumerate(eng.layers):
            for block, key, qk, val in channels(layer):
                orig = getattr(block, key)
                originals.append((block, key, orig))
                select = mx.array(qk if mode == "qk" else val)

                def patch(x, orig=orig, k=(idx, key), select=select):
                    z = orig(x)
                    if mode == "clean":
                        store[k] = z[donor]
                        return z
                    return mx.where(mask & select, store[k], z)

                setattr(block, key, patch)
        yield
    finally:
        for block, key, orig in originals:
            setattr(block, key, orig)


def routes(eng):
    import mlx.core as mx

    path = ROOT / "routing"
    path.mkdir(exist_ok=True)
    for axis in KANT_AXES:
        ps = [p for p in build("dev", 1) if p.axis == axis]
        vals = {k: [] for k in ("clean", "qk", "value")}
        for j in (0, 2):
            rows = inputs(eng, [ps[i] for i in PILOT[j : j + 2]])
            order = np.argsort([len(r[0]) for r in rows], kind="stable")
            donor = mx.array(np.argsort(order)[order ^ 1].astype(np.int32))
            gate = mx.array(regions(rows)["evidence"][order, ..., None])
            store = {}
            for mode in vals:
                with patch_route(eng, donor, store, gate, mode):
                    vals[mode].extend(forward(eng, rows).tolist())
            store.clear()
        stats = {}
        for key in ("qk", "value"):
            shift = (np.array(vals["clean"]) - vals[key]) * np.tile([1, -1, -1, 1], 2)
            stats[key] = dict(
                shift=float(shift.mean()),
                pairs=int((shift.reshape(-1, 2) > 0).all(1).sum()),
                prompts=int((shift > 0).sum()),
            )
        print(axis, stats, flush=True)
        save_json(
            path / f"{axis}.json",
            dict(
                source=digest(HERE / "head_routing.py"),
                indices=list(PILOT[:4]),
                margins=vals,
                stats=stats,
            ),
        )


if __name__ == "__main__":
    from kant_capture import open_teacher, check_identity

    eng = open_teacher()
    check_identity(eng)
    routes(eng)
