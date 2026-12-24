"""Allow a bounded number of outside experts per token. Hold the physical cache fixed."""

import os
import sys
import time
import numpy as np
from runtime import run, save, load
from trials import suite
from demand import LAB, BASE, cold, counters
from evidence import trace, read_rows, metrics, compare


def constrain(e, extra, pool=256):
    import mlx.core as mx
    import mlx.nn as nn

    with np.load(LAB.parents[1] / "stats.npz") as d:
        ranking = np.argsort(-d["damage"].sum(0), axis=1, kind="stable")

    if not 1 <= extra <= 7 or not 48 <= pool <= 256:
        raise ValueError("invalid expert budget")

    class Gate(nn.Module):
        def __init__(self, gate, ids, available):
            super().__init__()
            self.source = gate
            ok = np.zeros(256, dtype=bool)
            ok[ids] = True
            self.core = mx.array(ok)
            allowed = np.zeros(256, dtype=bool)
            allowed[available] = True
            self.excluded = mx.array(~allowed | ok)

        def __call__(self, x):
            g = self.source(x)
            outside = mx.where(self.excluded, -float("inf"), g)
            top = mx.argpartition(outside, kth=-extra, axis=-1)[..., -extra:]
            allowed = mx.any(mx.arange(256) == top[..., None], axis=-2) | self.core
            return mx.where(allowed, g, -float("inf")).astype(g.dtype)

    for i, layer in enumerate(e.model.layers):
        layer.mlp.gate = Gate(
            layer.mlp.gate, ranking[i, : 48 - extra], ranking[i, :pool]
        )


def measure(slots, extra, pool=256, blocks=("02",), name=None):
    from admission import check

    folder = LAB / (name or f"capacity{slots}-outside{extra}")
    ref = read_rows(BASE / "reference/dev")
    e = cold(slots)
    if extra < 8:
        constrain(e, extra, pool)
    save(
        folder / "startup.json",
        dict(slots=slots, outside=extra, pool=pool, blocks=blocks, stats=e.stats()),
    )
    for c in suite():
        if c["id"].split("-")[2] not in blocks:
            continue
        for arm in (True, False):
            key = c["id"] + ("-on" if arm else "-off")
            log = folder / "cost" / (key + ".json")
            if log.exists():
                continue
            check()
            if (p := folder / "dev" / (key + ".json")).exists():
                p.rename(folder / f"interrupted-{time.time_ns()}.json")
            before = counters(e)
            row = run(e, folder / "dev", [c], (arm,))[key]
            cost = {k: v - before[k] for k, v in counters(e).items()}
            cost.update(same=trace(row) == trace(ref[key]), stats=e.stats())
            save(log, cost)
            print("demand", slots, extra, key, cost, flush=True)
    rows = read_rows(folder / "dev")
    events = [load(p) for p in (folder / "cost").glob("*.json")]
    save(
        folder / "scores.json",
        dict(
            metrics=metrics(rows),
            paired=compare({k: ref[k] for k in rows}, rows),
            peak=max(v["stats"]["peak"] for v in events),
            same=sum(v["same"] for v in events),
            bytes=sum(v["fetched_bytes"] for v in events),
        ),
    )


def wave():
    for slots, extra in [(8, 8), (48, 8), (48, 1), (48, 3)]:
        if not (LAB / f"capacity{slots}-outside{extra}/scores.json").exists():
            print("cold stream trial", slots, extra, flush=True)
            measure(slots, extra)
            os.execv(sys.executable, [sys.executable, "-Bu", __file__])
    if not (LAB / "work/review.json").exists():
        from stress import stress

        stress()
    os.execv(sys.executable, [sys.executable, "-Bu", "native_search.py"])


if __name__ == "__main__":
    from admission import install

    install()
    wave()
