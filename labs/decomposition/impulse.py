"""One prediction of altered routing, then immediate return to the same bank."""

from unittest.mock import patch
import numpy as np
from runtime import load, save, run
from stage_bank import Controller, schedule
from trials import suite
from evidence import trace


def experiment(e, root):
    folder = root / "frontier/impulse"
    if (folder / "analysis.json").exists():
        return
    d = load(root / "frontier/timed/2/design.json")
    original = d["layers"][0]
    target = d["layers"][2]
    events = []
    for i, (old, new) in enumerate(zip(original, target)):
        events.extend(
            (i, r, a)
            for r, a in zip(
                sorted(set(old) - set(new)), sorted(set(new) - set(old)), strict=True
            )
        )
    rng = np.random.default_rng(8402)
    rng.shuffle(events)
    assert len(events) == 160

    def measure(n, delay, random, block):
        label = f"{block}-n{n}-delay{delay}-random{random}"
        path = folder / label
        if (path / "result.json").exists():
            return load(path / "result.json")
        c = next(v for v in suite() if v["id"] == f"dev-411-{block}-programming")
        altered = [set(row) for row in original]
        rand = np.random.default_rng(731 + random)
        for i, r, a in events[:n]:
            if random:
                r = int(rand.choice(sorted(altered[i] & set(original[i]))))
                a = int(
                    rand.choice(sorted(set(range(256)) - set(original[i]) - altered[i]))
                )
            altered[i].remove(r)
            altered[i].add(a)
        cfg = dict(
            layers=[
                original,
                original,
                [sorted(row) for row in altered],
                original,
                original,
                original,
            ]
        )
        save(path / "design.json", cfg)

        def pulse(ctl, x, **kw):
            # Only the first generated step. An offset increments on consumed tokens.
            if ctl.e.steps:
                return ctl.model(x, **kw)
            if x.size == 1 and ctl.countdown is None and int(x.item()) == ctl.end:
                ctl.countdown = delay
            if ctl.countdown is not None:
                if ctl.countdown == 0:
                    ctl.move(2, False)
                if ctl.countdown == -1:
                    ctl.move(0, False)
                ctl.countdown -= 1
            ctl.pos += x.size
            return ctl.model(x, **kw)

        print("decision pulse", label, flush=True)
        with patch.object(Controller, "__call__", pulse), schedule(e, cfg) as ctl:
            ctl.countdown = None
            k = c["id"] + "-on"
            if (path / "dev" / (k + ".json")).exists():
                import time

                (path / "dev" / (k + ".json")).rename(
                    path / f"partial-{time.time_ns()}.json"
                )
            row = run(e, path / "dev", [c], (True,))[k]
            log = ctl.log
        v = trace(row)[0]
        prior = trace(
            load(folder / f"{block}-n0-delay0-random0" / "dev" / (k + ".json"))
        )[0]
        result = dict(
            label=label,
            n=n,
            delay=delay,
            control=random,
            block=block,
            passed=row["passed"],
            end=v.index(ctl.end) if ctl.end in v else None,
            divergence=next(
                (i for i, (a, b) in enumerate(zip(prior, v)) if a != b), None
            ),
            reply=row["turns"][0]["reply"],
            calls=row["turns"][0]["calls"],
            moves=log,
        )
        save(path / "result.json", result)
        return result

    results = []
    for n, delay, rand in [
        (0, 0, 0),
        (160, 0, 0),
        (160, 1, 0),
        (80, 0, 0),
        (40, 0, 0),
        (16, 0, 0),
        (4, 0, 0),
        (1, 0, 0),
        (160, 0, 1),
        (160, 0, 2),
        (160, 0, 3),
        (160, 0, 4),
    ]:
        results.append(measure(n, delay, rand, "03"))
    success = [
        v["n"]
        for v in results
        if v["n"]
        and v["passed"]
        and len(v["calls"]) == 1
        and v["calls"][0]["output"] == "23"
        and not v["control"]
        and not v["delay"]
    ]
    best = min(success, default=160)
    for block in ("02", "04", "05"):
        for n in (0, best):
            results.append(measure(n, 0, 0, block))
    save(
        folder / "analysis.json",
        dict(smallest_tested=best if success else None, results=results),
    )
