"""Reconstruct a narrowed standalone inference graph, with all eight routes still present."""

import sys
import time
import hashlib
from functools import partial
from unittest.mock import patch
import numpy as np
import mlx.core as mx

from fast import Fast, backend, ROOT
from fast_export import account
from tree_run import worker, evaluate, OUT, steady, END, CONFIG
from runtime import load, save, sha, HERE
from tree_roots import ROWS, KEYS
from tree_metal import fold_layer


def digest(bank):
    h = hashlib.sha256()
    for k in KEYS:
        m = getattr(bank, k)
        for f in ("weight", "scales", "biases"):
            h.update(np.asarray(getattr(m, f).view(mx.uint8)))
    return h.hexdigest()


def build(name, width, kind, which=None, one=False, match=None, n=ROWS, bits=None):
    start = time.time()
    root = OUT / f"roots{n}"
    meta = load(root / "complete.json")
    assert meta["n"] == n and not meta["diagnostic"] and meta["depth"] == 40
    path = OUT / name
    maps = path / "maps"
    maps.mkdir(exist_ok=True, parents=True)
    layers = list(range(40)) if which is None else list(which)
    recipe = dict(
        width=width,
        method=kind,
        down_bits=bits,
        layers=layers,
        one=one,
        match=match,
        roots=meta,
        modules={
            f: sha(HERE / f)
            for f in ["tree_math.py", "tree_metal.py", "tree_pilot.py", "tree_trial.py"]
        },
    )
    if (path / "recipe.json").is_file() and load(path / "recipe.json") != recipe:
        raise ValueError("Changed recipe, choose a new label")
    save(path / "recipe.json", recipe)
    backend(ROOT)
    import mlx_vlm.utils as v

    with patch.object(
        v, "load_model_weights", partial(v.load_model_weights, lazy=True)
    ):
        e = Fast()
    e.effort = CONFIG["effort"]
    net = e.model.model
    hashes = {}
    for i in layers:
        steady()
        ref = None
        if match:
            with np.load(OUT / match / "maps" / f"L{i}.npz") as record:
                ref = [record[k] for k in record.files]
        h = fold_layer(
            net, i, root, width, kind, one, ref, maps / f"L{i}.npz", bits=bits
        )
        hashes[str(i)] = digest(net.layers[i].mlp.switch_mlp)
        if ref is not None:
            assert len(ref) == len(h) and all(
                np.array_equal(a, b) for a, b in zip(ref, h)
            )
        if len(h[-1]) != 256 or np.any(np.diff(h[-1], axis=-1) <= 0):
            raise ValueError("Unsorted or duplicate channel")
        mx.clear_cache()
    if (path / "packed.json").exists() and load(path / "packed.json") != hashes:
        raise ValueError("Nonreproducible layer weights")
    save(path / "packed.json", hashes)
    mx.eval(net.parameters())
    mx.clear_cache()
    expected = account()
    change = 3 * len(layers) * (512 - width) * 2048
    expected["text"] -= change * 256
    expected["all_parameters"] -= change * 256
    expected["active_text_estimate"] -= change * 8
    expected.pop("tensor_bytes")
    expected["routed_tensor_bytes"] = 0
    for i, b in enumerate(net.layers):
        sw = b.mlp.switch_mlp
        w = width if i in layers else 512
        assert (
            sw.gate_proj.output_dims
            == sw.up_proj.output_dims
            == sw.down_proj.input_dims
            == w
        )
        for k in KEYS:
            m = getattr(sw, k)
            assert m.weight.shape[0] == 256
            expected["routed_tensor_bytes"] += sum(
                getattr(m, f).nbytes for f in ("weight", "scales", "biases")
            )
    e.identity.update(
        recipe=sha(path / "recipe.json"),
        packed=sha(path / "packed.json"),
        footprint=expected,
    )
    save(
        path / "built.json",
        dict(
            footprint=expected,
            stats=e.stats(),
            seconds=time.time() - start,
            identity=e.identity,
        ),
    )
    print(name, "built", expected, time.time() - start, flush=True)
    return e


def main(args):
    name, kind, width = args[:3]
    which = (
        None
        if len(args) < 4 or args[3] == "all"
        else list(map(int, args[3].split(",")))
    )
    reference = args[4] if len(args) >= 5 and args[4] != "-" else None
    e = build(
        name,
        int(width),
        kind.removesuffix("-once"),
        which,
        kind.endswith("-once"),
        reference,
        bits=int(args[5]) if len(args) > 5 else None,
    )
    until = min(END, time.time() + 1800)
    evaluate(e, name, until=until)


if __name__ == "__main__":
    with worker():
        main(sys.argv[1:])
