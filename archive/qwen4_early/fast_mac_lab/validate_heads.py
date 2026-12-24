"""Evaluate frozen development winners. Stop early on a failed unrelated or AUROC gate."""

import argparse
import json
from dataclasses import asdict
import numpy as np
from head_capture import ROOT, capture, locate
from head_fit import project, site_indices, pool
from head_search import measure
from head_schedule import schedule_rows
from kant_capture import HERE, OUT, digest, save_json, check_identity, open_teacher
from kant_metrics import (
    ARMS,
    GATES,
    score,
    discrimination,
    diagnostic_by_domain,
    effect,
    rank_candidate,
)
from kant_pairs import build
from qualify_kant import get_probe_rows, PILOT, causal_metrics, promising


def roles(axis):
    from kant_pairs import KANT_AXES

    return ([0, 3], [0, 1], [0, 5], [0, 4])[KANT_AXES.index(axis)]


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
    contextual = site in ("schedule", "roles")
    index = site_indices("word" if contextual else site)

    def placement(ps):
        if contextual:
            rows, slots = schedule_rows(eng, ps)
            if site == "roles":
                slots = slots[:, roles(axis)]
            return rows, slots
        rows, sites = locate(eng, ps)
        return rows, np.array(sites)[:, index]

    candidate = source.with_name(source.name.split("_pilot_")[0] + ".npz")
    if digest(candidate) != meta["candidate"]:
        raise ValueError("Changed vector")
    root = ROOT / f"validation_{attempt}" / axis
    test_index = {1: 1, 2: 2, 3: 1, 4: 1, 5: 2}[attempt]
    for prev in ROOT.glob(f"validation_*/{axis}/heldout.json"):
        if prev.parent == root:
            continue
        prior = json.loads(prev.with_name("frozen.json").read_text())
        if prior.get("test_index", prior["attempt"]) == test_index:
            raise ValueError("Held-out domains already consumed")
    root.mkdir(parents=True, exist_ok=True)
    config = dict(
        source=source.name,
        pilot=digest(source),
        candidate=digest(candidate),
        checkpoint=digest(OUT / "checkpoint.json"),
        gates=GATES,
        attempt=attempt,
        test_index=test_index,
        code={
            p: digest(HERE / p)
            for p in [
                "head_search.py",
                "head_schedule.py",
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
    rows, positions = placement(sample)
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
        positions,
        data,
        strength,
        labels=("True", "False"),
    )
    diagnostic = causal_metrics(sample, alt_margins)
    print("True/False dev", diagnostic, flush=True)
    save_json(root / "alternate.json", dict(diagnostic=diagnostic, margins=alt_margins))
    rows, labels = get_probe_rows(eng)
    # Final content token before the question mark on unrelated word interventions.
    width = positions.shape[1]
    positions = [
        list(range(j - width + 1 - int(site == "word"), j + 1 - int(site == "word")))
        for _, j in rows
    ]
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
    pairs = [p for p in build("test", test_index) if p.axis == axis]
    save_json(root / "heldout.json", [asdict(p) for p in pairs])
    rows, positions = placement(pairs)
    blocks = [capture(eng, pairs[j : j + 2]) for j in range(0, 64, 2)]
    z = np.concatenate([pool(b[0], "word" if contextual else site) for b in blocks])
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
    ap = argparse.ArgumentParser()
    ap.add_argument("search", choices=["sparse", "causal", "pooled", "scheduled"])
    ap.add_argument("--attempt", type=int, required=True, choices=[1, 2])
    ap.add_argument(
        "--routes",
        action="store_true",
        help="Also compare query/key and value swaps on development prompts",
    )
    args = ap.parse_args()
    winners = {}
    for p in sorted((ROOT / args.search).glob("*_pilot_*.json")):
        meta = json.loads(p.read_text())
        if not meta["passed"] or meta["site"] == "prompt":
            continue
        rank = rank_candidate(
            dict(**meta["stages"][-1], strength=meta["strength"], auroc=meta["auroc"])
        )
        axis = meta["axis"]
        if axis not in winners or rank > winners[axis][0]:
            winners[axis] = (rank, p)
    eng = None
    for axis, (_, p) in winners.items():
        previous = ROOT / f"validation_{args.attempt}" / axis / "results.json"
        if previous.exists():
            frozen = json.loads(previous.with_name("frozen.json").read_text())
            if frozen["pilot"] != digest(p):
                raise ValueError("Consumed attempt. Use fresh domains.")
            r = json.loads(previous.read_text())
        else:
            if eng is None:
                eng = open_teacher()
                check_identity(eng)
            r = validate(eng, p, args.attempt)
        print(p.name, {k: r[k] for k in [*GATES, "failed"] if k in r})
    if not winners:
        print("No eligible development winners")

    if args.routes:
        from head_routing import routes

        if eng is None:
            eng = open_teacher()
            check_identity(eng)
        routes(eng)
