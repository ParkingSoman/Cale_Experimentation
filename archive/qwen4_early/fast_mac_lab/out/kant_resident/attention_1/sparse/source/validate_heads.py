"""Evaluate frozen development winners. Stop early on a failed unrelated or AUROC gate."""

import json
from dataclasses import asdict
import numpy as np
from head_capture import ROOT, SITES, capture, locate
from head_fit import project
from head_search import measure
from kant_capture import HERE, OUT, digest, save_json, check_identity, open_teacher
from kant_metrics import (
    ARMS,
    GATES,
    score,
    discrimination,
    diagnostic_by_domain,
    effect,
)
from kant_pairs import KANT_AXES, build
from qualify_kant import get_probe_rows, PILOT, causal_metrics, promising


def validate(eng, source, attempt):
    meta = json.loads(source.read_text())
    if (
        not meta["passed"]
        or sorted(meta["pairs"]) != list(range(32))
        or not all(promising(s) for s in meta["stages"])
        or meta["auroc"] < GATES["auroc"]
    ):
        raise ValueError("Development must pass first")
    axis, site, strength = meta["axis"], meta["site"], meta["strength"]
    index = SITES.index(site)
    candidate = source.with_name(source.name.split("_pilot_")[0] + ".npz")
    if digest(candidate) != meta["candidate"]:
        raise ValueError("Changed vector")
    root = ROOT / f"validation_{attempt}" / axis
    root.mkdir(parents=True, exist_ok=True)
    config = dict(
        source=source.name,
        pilot=digest(source),
        candidate=digest(candidate),
        checkpoint=digest(OUT / "checkpoint.json"),
        gates=GATES,
        attempt=attempt,
        code={
            p: digest(HERE / p)
            for p in [
                "head_search.py",
                "head_capture.py",
                "validate_heads.py",
                "head_fit.py",
                "kant_metrics.py",
                "kant_pairs.py",
            ]
        },
    )
    path = root / "frozen.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Use fresh evaluation")
    save_json(path, config)
    path = root / "results.json"
    if path.exists():
        return json.loads(path.read_text())
    data = dict(np.load(candidate))
    np.savez(root / "candidate.npz", **data)
    dev = [p for p in build("dev", 1) if p.axis == axis]
    sample = [dev[i] for i in PILOT]
    rows, positions = locate(eng, sample)
    alt = [
        (
            eng.encode_prompt(t.replace("Answer Yes or No.", "Answer True or False.")),
            end,
        )
        for (_, end), t in zip(rows, [t for p in sample for t in p.texts()])
    ]
    for (x, end), (y, _) in zip(rows, alt):
        assert x[: end + 1] == y[: end + 1]
    if site == "prompt":
        raise ValueError("Pre-answer diagnostics only")
    assert all(
        len(eng.tok.encode(w, add_special_tokens=False)) == 1 for w in ["True", "False"]
    )
    alt_margins = measure(
        eng,
        alt,
        np.array(positions)[:, index],
        data,
        strength,
        labels=("True", "False"),
    )
    diagnostic = causal_metrics(sample, alt_margins)
    print("True/False dev", diagnostic, flush=True)
    save_json(root / "alternate.json", dict(diagnostic=diagnostic, margins=alt_margins))
    rows, labels = get_probe_rows(eng)
    # Final content token before the question mark on unrelated word interventions.
    positions = [j - int(site == "word") for _, j in rows]
    arms = ("clean", "plus", "minus", "remove")
    other = measure(eng, rows, positions, data, strength, arms)
    save_json(root / "unrelated.json", other)
    acc = {
        a: float((np.array(m) * np.where(labels, 1, -1) > 0).mean())
        for a, m in other.items()
    }
    loss = acc["clean"] - min(acc[a] for a in arms[1:])
    out = dict(
        unrelated_accuracy=acc,
        unrelated_loss=loss,
        alternate=diagnostic,
        heldout_evaluated=False,
    )
    print("Unrelated", acc, loss, flush=True)
    if loss > GATES["unrelated_loss"]:
        out["failed"] = ["unrelated_loss"]
        save_json(path, out)
        return out
    pairs = [p for p in build("test", attempt) if p.axis == axis]
    save_json(root / "heldout.json", [asdict(p) for p in pairs])
    rows, positions = locate(eng, pairs)
    positions = np.array(positions)[:, index]
    blocks = [capture(eng, pairs[j : j + 2]) for j in range(0, 64, 2)]
    z = np.concatenate([b[0][:, index] for b in blocks])
    margins = {"clean": np.concatenate([b[1] for b in blocks]).tolist()}
    del blocks
    x = project(eng, z).reshape(64, 2, 40, 2048)
    np.savez(root / "heldout.npz", states=x, margins=margins["clean"])
    stats = discrimination(data, x)
    print("AUROC", stats["auroc"], flush=True)
    if stats["auroc"] < GATES["auroc"]:
        out.update(stats, failed=["auroc"], heldout_evaluated=True)
        save_json(path, out)
        return out
    for arm in ARMS[1:]:
        margins.update(measure(eng, rows, positions, data, strength, (arm,)))
        save_json(root / "margins.json", margins)
        print(arm, flush=True)
    result = score(pairs, stats, margins, other, labels)
    arrays = {k: np.asarray(m).reshape(-1, 2) for k, m in margins.items()}
    result["by_domain"] = diagnostic_by_domain(pairs, data, x, arrays)
    result["by_polarity"] = {}
    for pol in (1, -1):
        ix = [i for i, p in enumerate(pairs) if p.polarity == pol]
        result["by_polarity"][str(pol)] = effect(
            [pairs[i] for i in ix], arrays["plus"][ix], arrays["minus"][ix]
        )[0]
    result.update(alternate=diagnostic, heldout_evaluated=True)
    save_json(path, result)
    return result


if __name__ == "__main__":
    eng = open_teacher()
    check_identity(eng)
    for p in sorted((ROOT / "sparse").glob("*_pilot_*.json")):
        if json.loads(p.read_text())["passed"]:
            r = validate(eng, p, 1)
            print(p.name, {k: r[k] for k in [*GATES, "failed"] if k in r})
