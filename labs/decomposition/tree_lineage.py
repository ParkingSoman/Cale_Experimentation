"""Use the live router as a second parent level, holding real shared channels intact."""

from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
import time
import numpy as np
import tree_metal as metal
import tree_trial
from tree_pilot import directions, branches
from tree_run import OUT, worker, save, sha, load, evaluate, END
from tree_roots import lazy, array
from tree_replay import measure
from tree_conditional import conditional

N = 16384
ROOT = OUT / f"roots{N}"


@contextmanager
def ancestry(root=ROOT, macro=True):
    """A macro-parent contributes the signed average routed write, times its actual weight."""
    meta = load(root / "complete.json")
    assert meta["context"] and not meta["diagnostic"]
    cache = {}

    def enhanced(root, i):
        z = branches(root, i)
        if macro and i:
            with np.load(root / f"L{i - 1}.npz") as f:
                route = np.zeros((len(z["x"]), 256), dtype="f")
                np.put_along_axis(
                    route, f["ix"].astype("i"), f["w"].astype("f"), axis=1
                )
                cache[i] = f["centroids"]
            z["prev"] = np.hstack([z["prev"], route])
        return z

    def inputs(net, i):
        p, r = directions(net, i)
        if macro and i:
            norm = net.layers[i].mlp_hyper_connection.hc_norm
            gain = 1 + array(norm.weight).reshape(4, -1).mean(0)
            p = np.vstack([p, cache.pop(i) * gain])
        return p, r

    base = metal.compile_batch

    def select(
        gate, up, write, x, w, p, parent, readers, width, kind, one=False, force=None
    ):
        fn = conditional if kind in ("conditional", "energy", "energyfold") else base
        return fn(gate, up, write, x, w, p, parent, readers, width, kind, one, force)

    with (
        patch.object(metal, "compile_batch", select),
        patch.object(metal, "directions", inputs),
        patch.object(metal, "branches", enhanced),
    ):
        yield


def trial(label, width, kind, bits=4, which=None, one=False, match=None, macro=True):
    path = OUT / label / "lineage.json"
    extra = dict(
        source=sha(Path(__file__)),
        conditional=sha(Path("tree_conditional.py")),
        macro=macro,
    )
    if path.exists():
        assert extra == load(path)
    save(path, extra)
    with ancestry(macro=macro):
        e = tree_trial.build(label, width, kind, which, one, match, n=N, bits=bits)
    return e


def local(layers, label):
    net, _ = lazy()
    methods = [
        (384, "family", 4),
        (384, "delete", 4),
        (384, "generic", 4),
        (384, "family-once", 4),
        (384, "weak", 4),
        (384, "reader", 4),
        (384, "shuffled", 4),
        (384, "magnitude", 4),
        (384, "energy", 4),
        (384, "energyfold", 4),
        (384, "conditional", 4),
    ]
    for version, macro in (("branch", True), ("context", False)):
        rows = []
        with ancestry(macro=macro):
            for i in layers:
                measure(
                    net,
                    i,
                    rows,
                    methods if macro else methods[:2],
                    label + "-" + version,
                    root=ROOT,
                )


if __name__ == "__main__":
    with worker():
        mode, *args = sys.argv[1:]
        if mode == "local":
            local(list(map(int, args[1:])), args[0])
        else:
            label, kind, width = args[:3]
            layers = (
                None
                if len(args) < 4 or args[3] == "all"
                else list(map(int, args[3].split(",")))
            )
            ref = None if len(args) < 5 or args[4] == "-" else args[4]
            bits = 4 if len(args) < 6 else int(args[5])
            assert mode in ("branch", "context")
            e = trial(
                label,
                int(width),
                kind.removesuffix("-once"),
                bits,
                layers,
                kind.endswith("-once"),
                ref,
                mode == "branch",
            )
            evaluate(e, label, until=min(END, time.time() + 1800))
