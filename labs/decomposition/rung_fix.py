"""Only 50% candidates and the uncut packing control. No answer-based fitting."""

import argparse
import numpy as np
from rung_prices import OUT
from tree_run import worker, load, sha
from rung_long import long_work
from rung_run import build


def run(a):
    path = OUT / f"{a.mask}.npz"
    cut = 50
    if a.mask == "zero":
        mask = np.zeros((40, 256, 512), bool)
        cut = 0
        assert a.arm == "delete"
    else:
        info = (
            load(path.with_suffix(".json"))
            if path.with_suffix(".json").exists()
            else load(OUT / "selection.json")[a.mask]
        )
        if sha(path) != info["sha"]:
            raise ValueError("Stale selection")
        mask = np.load(path)["drop"]
    folder = OUT / f"{a.mask}-{a.arm}-{a.bits}bit"
    hook = None
    if a.arm == "endpoint" or (a.arm == "sibling" and a.mask == "per-route"):
        from rung_endpoint import Branch

        hook = Branch(folder, mask, deploy=a.arm == "endpoint")
    e = build(a.mask, cut, a.arm, folder, override=mask, bits=a.bits, hook=hook)
    long_work(e, folder, a.tasks, a.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mask")
    p.add_argument("arm", choices=["delete", "sibling", "direct", "endpoint"])
    p.add_argument("--bits", type=int, choices=[4, 8], default=4)
    p.add_argument("--tasks", type=int, nargs="+", choices=range(1, 7), default=[4])
    p.add_argument("--seed", type=int, default=73)
    with worker():
        run(p.parse_args())
