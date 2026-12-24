"""Disjoint transfer and total-capacity sweeps with unchanged resident memory."""

from demand import LAB
from elastic import measure
from runtime import load, save


def wave():
    # Compare the original 47+1 intervention and a three-outsider arm on new cases.
    trials = [
        (1, 256, ("04", "05")),
        (3, 256, ("04",)),
        (1, 128, ("04",)),
        (1, 64, ("04",)),
    ]
    rows = {}
    for extra, pool, blocks in trials:
        name = f"limit{pool}-outside{extra}"
        path = LAB / name / "scores.json"
        if not path.exists():
            print("pool test", pool, extra, blocks, flush=True)
            measure(48, extra, pool, blocks, name)
            return
        rows[name] = load(path)
    save(LAB / "limits.json", rows)
