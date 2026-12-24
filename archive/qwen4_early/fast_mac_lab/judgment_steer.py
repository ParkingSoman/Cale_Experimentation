"""Development screening and frozen confirmation. Never choose a vector on confirmation."""

from pathlib import Path
import json
import numpy as np
from judgment_capture import (
    ROOT,
    AXES,
    lock,
    run,
    prepare,
    endpos,
    digest,
    teacher,
    capture_set,
)
from judgment_fit import KINDS, fit, analyze
from kant_metrics import GATES, ARMS, STRENGTHS, effect, score, rank_candidate
from kant_pairs import unrelated


def intervention(data, kind, strength, arm):
    import mlx.core as mx

    source = arm.split("_")[0] if "_" in arm else "v"
    vector = mx.array(data[source][kind, 0])
    center = mx.array(data["center"][kind, 0])
    scale = mx.array(
        data["scale"][kind, 0] * strength * (-1 if arm.endswith("minus") else 1)
    )

    def edit(layer, x, bi, j):
        old = x[bi, j].astype(mx.float32).reshape(len(bi), -1, 2048)
        v = vector[layer]
        if arm in ("remove", "restore"):
            component = ((old.mean(axis=1) - center[layer]) @ v)[:, None, None] * v
            new = old - component
            if arm == "restore":
                new = new + component
        else:
            new = old + scale[layer] * v
        x[bi, j] = new.reshape(len(bi), -1).astype(x.dtype)
        return x

    return kind, edit


def measure(eng, folder, seq, data, kind, strength, arms):
    margins = {}
    for arm in arms:
        file = folder / (arm + ".json")
        if not file.exists():
            edit = None if arm == "clean" else intervention(data, kind, strength, arm)
            m, _ = run(eng, seq, edit=edit)
            lock(file, m.tolist())
        margins[arm] = np.array(json.loads(file.read_text()))
        if margins[arm].shape != (len(seq),):
            raise ValueError(file)
    return margins


def metrics(ps, m):
    directed, shift = effect(ps, m["plus"], m["minus"])
    rates = []
    for pol in (1, -1):
        idx = [i for i, r in enumerate(ps) if r.polarity == pol]
        rates.append(
            effect(
                [ps[i] for i in idx],
                *(m[k].reshape(-1, 2)[idx] for k in ("plus", "minus")),
            )[0]
        )
    return dict(
        directed=directed, shift=shift, worst_polarity=min(rates), polarities=rates
    )


def pilot(axis, pairs):
    # One complete block per family, both polarities. No cherry-picking subjects.
    return [i for i, p in enumerate(pairs) if p.block.endswith("-0")]


def select(eng, axis, data):
    path = ROOT / axis
    ps, seq = prepare(eng, axis, "dev")
    ix = pilot(axis, ps)
    mini = [ps[i] for i in ix]
    rows = [seq[2 * i + j] for i in ix for j in (0, 1)]
    base = json.loads((path / "dev/baseline.json").read_text())
    grid = []
    for k, kind in enumerate(KINDS):
        for s in STRENGTHS:
            folder = path / "pilot" / f"{kind}_{s}"
            m = measure(eng, folder, rows, data, k, s, ("plus", "minus"))
            row = dict(
                kind=k,
                source=kind,
                strength=s,
                auroc=base[kind + "_evidence"],
                **metrics(mini, m),
            )
            print(axis, "pilot", row, flush=True)
            grid.append(row)
    # Probe the late read as a diagnostic only. It can already see the question.
    late = []
    last = [(ids, [start, end, end]) for ids, (start, _, end) in rows]
    late_data = {name: x[:, 1:] for name, x in data.items()}
    for k, kind in enumerate(KINDS):
        for s in STRENGTHS:
            folder = path / "pilot" / f"preanswer_{kind}_{s}"
            m = measure(eng, folder, last, late_data, k, s, ("plus", "minus"))
            row = dict(
                source=kind,
                strength=s,
                auroc=base[kind + "_preanswer"],
                **metrics(mini, m),
            )
            print(axis, "preanswer", row, flush=True)
            late.append(row)
    lock(path / "pilot.json", dict(indices=ix, grid=grid, preanswer=late))
    choice = max(grid, key=rank_candidate)
    v = data["v"][choice["kind"], 0]
    file = path / "candidate.npy"
    if not file.exists():
        np.save(file, v)
    np.testing.assert_array_equal(v, np.load(file))
    return dict(
        **choice,
        candidate=digest(file),
        all_vectors=digest(path / "directions.npz"),
        pilot=digest(path / "pilot.json"),
    )


def collateral(eng):
    rows = []
    labels = []
    for text, gold in unrelated():
        text = text.replace("Yes or No", "True or False")
        ids = eng.encode_prompt(text)
        pos = endpos(eng.tok, ids, text.split(" Answer")[0])
        rows.append((ids, [pos, pos, len(ids) - 1]))
        labels.append(gold)
    return rows, labels


def check(eng, axis, choice, data, split):
    ps, seq = prepare(eng, axis, split)
    path = ROOT / axis
    base = json.loads((path / split / "baseline.json").read_text())
    k, s = choice["kind"], choice["strength"]
    auroc = base[KINDS[k] + "_evidence"]
    # When separation already fails, measure every arm on a disjoint
    # stratified development panel, saving the full evaluation for survivors.
    short = split == "dev" and auroc < GATES["auroc"]
    ix = [i for i, p in enumerate(ps) if not short or p.block.endswith("-1")]
    subset = [ps[i] for i in ix]
    rows = [seq[2 * i + j] for i in ix for j in (0, 1)]
    folder = path / split / "causal"
    lock(folder / "config.json", dict(indices=ix, choice=choice, arms=list(ARMS)))
    m = measure(eng, folder, rows, data, k, s, ARMS)
    original = np.concatenate(
        [np.load(f)["m"] for f in sorted((path / split).glob("*.npz"))]
    ).reshape(-1, 2)
    np.testing.assert_array_equal(original[ix].ravel(), m["clean"])
    others, labels = collateral(eng)
    ctrl = measure(
        eng,
        path / "unrelated",
        others,
        data,
        k,
        s,
        ("clean", "plus", "minus", "remove"),
    )
    report = score(subset, dict(auroc=auroc), m, ctrl, labels)
    report["n_pairs"] = len(ix)
    report["panel_only"] = short
    report.update(metrics(subset, m))
    if report["worst_polarity"] < 0.75:
        report["failed"].append("polarity")
    for key in ("family", "foil"):
        groups = {}
        for group in sorted({getattr(p, key) for p in subset}):
            ids = [j for j, p in enumerate(subset) if getattr(p, key) == group]
            groups[group] = dict(
                n=len(ids),
                **metrics(
                    [subset[i] for i in ids],
                    {a: v.reshape(-1, 2)[ids] for a, v in m.items()},
                ),
            )
        report[key] = groups
    lock(folder / "results.json", report)
    print(
        axis,
        split,
        {k: v for k, v in report.items() if k not in ("family", "foil")},
        flush=True,
    )
    return report


def main():
    lock(
        ROOT / "protocol.json",
        dict(
            gates=GATES,
            strengths=list(STRENGTHS),
            source={
                f: digest(Path(__file__).with_name(f))
                for f in (
                    "judgment_steer.py",
                    "kant_metrics.py",
                    "kant_pairs.py",
                    "judgment_fit.py",
                )
            },
        ),
    )
    data = {key: fit(key) for key in AXES}
    eng = teacher()
    selected = {key: select(eng, key, data[key]) for key in AXES}
    lock(ROOT / "selection.json", selected)
    dev = {key: check(eng, key, selected[key], data[key], "dev") for key in AXES}
    for axis in AXES:
        if dev[axis]["failed"]:
            print(axis, "rejected. Leaving held-out cases sealed.", flush=True)
            continue
        capture_set(eng, axis, "test")
        analyze(axis, "test", data[axis])
        check(eng, axis, selected[axis], data[axis], "test")


if __name__ == "__main__":
    main()
