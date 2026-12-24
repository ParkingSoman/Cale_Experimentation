"""Second restoration round on the exported model's observed regressions."""

import numpy as np
from runtime import load, save, run
from evidence import read_rows, compare, metrics
from native_routes import calibrate
from packed import shrink
from surgery import EMPTY
from trials import suite


def repair(engine, root, original):
    from frontier_repair import augment, norm
    from impulse import experiment

    experiment(engine, root)

    specimen = root / "rescue128/specimen"
    if not (specimen / "result.json").exists():
        return
    folder = root / "frontier" / "cascade"
    rows = read_rows(specimen / "dev")
    losses = sorted(
        k for k, r in rows.items() if not r["passed"] and original[k]["passed"]
    )
    gains = sorted(
        k for k, r in rows.items() if r["passed"] and not original[k]["passed"]
    )
    neutral = sorted(
        k for k, r in rows.items() if r["passed"] and original[k]["passed"]
    )
    probes = set(k.rsplit("-", 1)[0] for k in losses + gains)
    pool = [c for c in suite() if c["id"] in probes]
    f = folder / "losses.npz"
    if not f.exists():
        save(folder / "selection.json", dict(losses=losses, gains=gains))
        calibrate(engine, {k: original[k] for k in losses}, f)
    with np.load(f) as stats:
        z = stats["damage"]
        risk = norm(z.sum(0)) + norm(z[[2, 3, 4, 5]].sum(0))
    initial = load(root / "rescue128/summary.json")["cut"]

    def attempt(label, cut, cases):
        p = folder / label
        if (p / "scores.json").exists():
            return load(p / "scores.json")
        save(p / "cut.json", cut)
        print("iterated repair", label, flush=True)
        with shrink(engine, cut, "compact"):
            trial = run(engine, p / "dev", cases)
        result = dict(
            metrics=metrics(trial),
            paired=compare({k: original[k] for k in trial}, trial),
            recovered=[k for k in losses if k in trial and trial[k]["passed"]],
            lost_gains=[k for k in gains if k in trial and not trial[k]["passed"]],
            collateral=[k for k in neutral if k in trial and not trial[k]["passed"]],
            projected_text=35037607076 - sum(map(len, cut)) * 3147776,
        )
        save(p / "scores.json", result)
        return result

    candidates = {}
    for n in (160, 40, 400):
        cut = augment(initial, EMPTY, risk, n)
        r = attempt(f"add{n}", cut, pool)
        candidates[n] = (
            len(r["recovered"]) - len(r["collateral"]) - len(r["lost_gains"]),
            -n,
        )
    top = max(candidates, key=candidates.get)
    extra = [c for c in suite() if c["id"] not in probes]
    # Check a disjoint dialogue per family. None of these is sealed validation.
    check = [
        next(c for c in extra if c["family"] == family)
        for family in sorted({c["family"] for c in extra})
    ]
    attempt(f"check{top}", augment(initial, EMPTY, risk, top), check)
