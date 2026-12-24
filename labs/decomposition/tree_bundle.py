"""Save and cold-load only the changed quantized banks. The original revision supplies unchanged weights."""

import sys
import time
from functools import partial
from unittest.mock import patch
import mlx.core as mx
from fast import Fast, backend, ROOT
from tree_confirm import fresh, CHOICE
from tree_roots import KEYS
from tree_run import worker, OUT, load, save, sha, CONFIG, evaluate, END
from tree_trial import digest

FIELDS = ("weight", "scales", "biases")


def export(label):
    e = fresh(label)
    folder = OUT / label
    spec = load(folder / "recipe.json")
    artifact = folder / "banks.safetensors"
    tensors = {}
    for i in spec["layers"]:
        bank = e.model.model.layers[i].mlp.switch_mlp
        for k in KEYS:
            for f in FIELDS:
                tensors[f"L{i}.{k}.{f}"] = getattr(getattr(bank, k), f)
    tmp = folder / "staged.safetensors"
    mx.save_safetensors(str(tmp), tensors)
    tmp.replace(artifact)
    manifest = dict(
        model=e.identity,
        sha256=sha(artifact),
        bytes=artifact.stat().st_size,
        layers=spec["layers"],
        width=spec["width"],
        down_bits=spec["down_bits"],
        bank_hashes=load(folder / "packed.json"),
        based_on=e.identity["weights_receipt"],
    )
    save(folder / "banks.json", manifest)
    print(artifact, manifest["bytes"], flush=True)


def reload_banks(folder):
    start = time.monotonic()
    m = load(folder / "banks.json")
    packed = folder / "banks.safetensors"
    assert sha(packed) == m["sha256"]
    backend(ROOT)
    import mlx_vlm.utils as v

    with patch.object(
        v, "load_model_weights", partial(v.load_model_weights, lazy=True)
    ):
        e = Fast()
    assert e.identity["weights_receipt"] == m["based_on"]
    model = m["model"]
    for k in e.identity:
        assert e.identity[k] == model[k], k
    data = mx.load(str(packed))
    for i in m["layers"]:
        bank = e.model.model.layers[i].mlp.switch_mlp
        for k in KEYS:
            proj = getattr(bank, k)
            for f in FIELDS:
                setattr(proj, f, data.pop(f"L{i}.{k}.{f}"))
        bank.down_proj.bits = m["down_bits"]
        assert (
            bank.down_proj.input_dims
            == bank.up_proj.output_dims
            == bank.gate_proj.output_dims
            == m["width"]
        )
        assert digest(bank) == m["bank_hashes"][str(i)]
    assert not data
    mx.eval(e.model.model.parameters())
    mx.clear_cache()
    e.identity = model
    e.effort = CONFIG["effort"]
    print("Bank reload verified", round(time.monotonic() - start, 2), flush=True)
    return e


if __name__ == "__main__":
    label = load(CHOICE)["selected"]
    with worker():
        if sys.argv[1] == "export":
            export(label)
        elif sys.argv[1] == "reload":
            e = reload_banks(OUT / label)
            assert e.identity == load(OUT / label / "seed73/settings.json")["model"]
            save(
                OUT / label / "reloaded.json",
                dict(
                    model=e.identity,
                    memory=e.stats(),
                    pack=sha(OUT / label / "banks.json"),
                ),
            )
            for arg in sys.argv[2:]:
                if time.time() > END - 30:
                    break
                seed, tasks = arg.split("/")
                evaluate(
                    e, label, seed=int(seed), tasks=tuple(map(int, tasks)), until=END
                )
        else:
            raise ValueError("Expected export or reload")
