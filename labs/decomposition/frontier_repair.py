"""Repair large cuts by tracing actual damage, then test budget-neutral reallocations."""

from pathlib import Path
import numpy as np
from surgery import ranks, select
from native_routes import calibrate
from evidence import read_rows
from runtime import save
from search import matched


def performance(item):
    m = item["metrics"]
    p = item["paired"]["original"]
    return (
        m["on"]["passed"] / m["on"]["n"],
        -len(p["new_failures"]) / m["on"]["n"],
        m["off"]["passed"] / m["off"]["n"],
        -item["projected_text"],
    )


def augment(cut, base, risk, count):
    candidates = sorted(
        (
            (risk[i, j], i, j)
            for i, row in enumerate(cut)
            for j in set(row) - set(base[i])
        ),
        reverse=True,
    )
    current = [set(row) for row in cut]
    for _, i, j in candidates[:count]:
        current[i].remove(j)
    return [sorted(v) for v in current]


def exchange(cut, base, risk, count, penalty):
    restored = augment(cut, base, risk, count)
    current = [set(row) for row in restored]
    opts = sorted(
        (penalty[i, j], i, j)
        for i, row in enumerate(cut)
        for j in set(range(256)) - set(row)
    )
    budget = sum(map(len, cut)) - sum(map(len, current))
    for _, i, j in opts:
        if not budget:
            break
        if len(current[i]) < 240:
            current[i].add(j)
            budget -= 1
    return [sorted(v) for v in current]


def norm(x):
    return x / np.maximum(x.mean(-1, keepdims=True), 1e-10)


def repairs(data, base, history, engine, root):
    # Limit reranking to development trajectory evidence. The confirmation battery never enters here.
    original = read_rows(Path(root).parents[1] / "reference/dev")

    penalty = ranks(data, "balanced")
    mapping = {r["label"]: r for r in history}
    for n in (128, 192, 64):
        parent = mapping[f"best{n}"]
        cut = parent["cut"]
        pairs = parent["paired"]["original"]
        failures = list(
            dict.fromkeys(
                pairs["lost"] + pairs["unrecovered"] + list(pairs["new_failures"])
            )
        )
        samples = {k: original[k] for k in failures if k in original}
        samples.setdefault(
            "dev-411-03-composition-on", original["dev-411-03-composition-on"]
        )
        folder = root / "frontier" / f"damage{n}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "failed.npz"
        if not path.exists():
            save(folder / "selected.json", list(samples))
            calibrate(engine, samples, path, base)
        with np.load(path) as bad:
            risk = norm(bad["damage"].sum(0)) + norm(bad["damage"][[2, 3, 4, 5]].sum(0))
        yield f"rescue{n}", augment(cut, base, risk, 4 * 40), None
        yield f"exchange{n}", exchange(cut, base, risk, 4 * 40, penalty + risk), None
        yield f"matched{n}", matched(data, cut, base), None
        if n == 128 and root.name == "original":
            from nominated import search as nominations

            nominations(engine, root, data, original)
            from timed_repair import test as timed

            timed(engine, root, data, original)
            from atlas import experiment

            experiment(engine, root, transfer=True)
            from isolate import isolate

            isolate(engine, root)
            from stability import stable

            stable(engine, root)
            from cascade import repair

            repair(engine, root, original)
            from stage_transfer import wider

            wider(engine, original, root / "frontier" / "stages", data)
        if n == 128:
            continue
        # Where do full-width blocks matter? Restore an equal number of layers in each band.
        for start in [0, 12, 24, 34]:
            layercut = [
                list(row) if not start <= i < start + 6 else list(base[i])
                for i, row in enumerate(cut)
            ]
            yield f"band{n}-{start}", layercut, None
        attempts = [r for r in history if r["label"].startswith(f"band{n}-")]
        if attempts:
            top = max(attempts, key=performance)
            band = int(top["label"].split("-")[-1])
            for offset in (0, 3):
                layercut = [
                    list(row)
                    if not band + offset <= i < band + offset + 3
                    else list(base[i])
                    for i, row in enumerate(cut)
                ]
                yield f"half{n}-{band + offset}", layercut, None
        # Combine the strongest restored block with local interventions in the remaining banks.
        winner = max(
            [parent]
            + [
                r
                for r in history
                if r["label"].startswith(
                    (f"band{n}-", f"half{n}-", f"rescue{n}", f"exchange{n}")
                )
            ],
            key=performance,
        )
        if winner["label"] != parent["label"]:
            yield f"mix{n}", augment(winner["cut"], base, risk + penalty, 80), None
        save(
            folder / "best.json", dict(label=winner["label"], metrics=winner["metrics"])
        )
    for n in (32, 96, 128, 160, 208, 232, 240):
        for method in ("replacement", "frequency", "magnitude", "balanced"):
            yield f"{method}{n}", select(data, method, n, base), None
