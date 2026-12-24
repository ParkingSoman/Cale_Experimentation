"""Native-only paired experiments. Never use the surrogate's calibration rows or metrics."""

from pathlib import Path
import sys
import time
import json
import numpy as np
from fast import Fast as Native, BASE
from runtime import run, load, save, sha, suite
from admission import check as guard, install
from native_baseline import RESULTS, record
from native_probe import screen, structural
from fast_report import report
from native_routes import calibrate
from packed import shrink
from replacement import trial as bypass
from fast_export import account, export, reload_compact
from evidence import compare, trace, read_rows, metrics, gcheck, gscore, map_stats
from surgery import select, EMPTY, ranks
from search import split, matched
from campaign import qualifying, leads_for, preserve_claims
from transfer import confirmation, responsiveness, fixture_swap
from gauntlet import milestones
from adjudicate import review

LAB = BASE / "search"


def event(name, **kw):
    r = dict(phase=name, time=time.time(), **kw)
    print(r, flush=True)
    save(LAB / "status.json", r)
    with (LAB / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")


def round_list(data, base):
    scores = []
    for method in (
        "frequency",
        "magnitude",
        "interaction",
        "replacement",
        "balanced",
        "delegate",
        "random",
    ):
        for n in (8, 16, 32, 64, 128):
            cut = select(data, method, n, base)
            risk = data["damage"]
            fraction = np.array(
                [
                    sum(r[i, x].sum() for i, x in enumerate(cut)) / max(r.sum(), 1e-9)
                    for r in risk
                ]
            )
            scores.append(
                dict(method=method, n=n, cut=cut, stage_fraction=fraction.tolist())
            )
    viable = [s for s in scores if s["n"] == 8 and s["method"] != "random"]
    best = min(viable, key=lambda s: max(s["stage_fraction"]))
    first = best["cut"]
    yield "best8", first, scores
    yield "matched", matched(data, first, base), scores

    def sparse(score, n):
        score = score.copy()
        for i, removed in enumerate(base):
            score[i, removed] = np.inf
        out = [list(row) for row in base]
        for pos in np.argsort(score.ravel(), kind="stable"):
            i, j = divmod(int(pos), 256)
            if len(out[i]) < 192 and np.isfinite(score[i, j]):
                out[i].append(j)
                if sum(map(len, out)) >= sum(map(len, base)) + n:
                    break
        return [sorted(row) for row in out]

    # Enrich for internal arithmetic while protecting observed tool use.
    rare = ranks(data, "balanced") + data["exposure"] / np.maximum(
        1, data["exposure"].mean(axis=1, keepdims=True)
    )
    delegate = (1 + data["external"]) * (1 + rare) / (1 + data["internal"])
    yield "operation32", sparse(delegate, 32), scores
    yield "tail320", sparse(rare, 320), scores
    yield "zero-tail320", sparse(rare, 320), scores
    yield "neighbor-tail320", sparse(rare, 320), scores
    yield "zero-best8", first, scores
    yield "neighbor-operation32", sparse(delegate, 32), scores
    yield "zero-operation32", sparse(delegate, 32), scores
    yield "repair", split(first, base, data), scores
    yield "uneven8", select(data, "balanced", 8, base, True), scores
    for n in (64, 16, 4, 1):
        yield f"zero-tail{n}", sparse(rare, n), scores
        if n == 16 and (LAB / "original/closest.json").exists():
            from geometry import paired_cuts

            for depth in (2, 1):
                group, control = paired_cuts(base, depth)
                yield f"zero-cluster{depth}", group, scores
                yield f"zero-control{depth}", control, scores
        yield f"tail{n}", sparse(rare, n), scores
    for n in (8, 64):
        yield f"operation{n}", sparse(delegate, n), scores
    restored = split(first, base, data)
    for n in (4, 8, 16, 32, 64):
        restored = split(restored, base, data)
        yield f"restore_{n}", restored, scores
    yield "delegate", select(data, "delegate", 8, base), scores
    for n in (16, 32, 64, 128, 4, 1):
        yield f"balanced{n}", select(data, "balanced", n, base), scores
    # Try localized reductions in the most redundant banks under the measured risk.
    risk = data["damage"].sum(0)
    for n in (8, 2, 1):
        allocation = select(data, "replacement", n, base)
        ranked = sorted(
            range(40),
            key=lambda i: sum(risk[i, j] for j in allocation[i] if j not in base[i]),
        )
        for layer in ranked[:8]:
            c = [list(row) for row in base]
            c[layer] = allocation[layer]
            yield f"layer{layer}-{n}", c, scores


def side_trial(e, root, base, index, history, ancestor):
    types = ["shared", "layer", "head", "recurrent", "lowrank", "conditional"]
    kind = types[(index // 3 - 1) % len(types)]
    path = root / "structural" / f"{index}-{kind}"
    dst = path / "analysis.json"
    if dst.exists():
        return
    losses = list(
        dict.fromkeys(x for v in history[::-1] for x in v["paired"]["parent"]["lost"])
    )
    cases = sorted(suite(), key=lambda c: (c["id"] + "-on" not in losses, c["id"]))[:6]
    event("structural", method=kind, round=index, revisit=[c["id"] for c in cases])
    try:
        with shrink(e, base, "compact"), structural(e, kind) as layer:
            rows = run(e, path / "sample", cases)
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        event("structural branch error", round=index, method=kind, problem=repr(exc))
        save(path / "error.json", dict(error=repr(exc)))
        return
    pairs = compare({k: ancestor[k] for k in rows}, rows)
    save(
        dst,
        dict(
            method=kind,
            layer=layer,
            metrics=metrics(rows),
            paired=pairs,
            state="exploratory",
            eligibility="diagnostic only",
        ),
    )


def audit(root, index, history):
    from collections import Counter

    lost = Counter(k for r in history for k in r["paired"]["parent"]["lost"])
    risks = Counter(
        x
        for r in history
        for failures in r["paired"]["parent"]["new_failures"].values()
        for x in failures
    )
    summary = dict(
        repeated_losses=lost.most_common(),
        new_failures=risks.most_common(),
        tested=[x["label"] for x in history],
        decision="Isolate individual layers and revisit repeated failures"
        if lost
        else "Check fresh transfer and the counterfactual tools",
    )
    save(root / f"review-{index}.json", summary)
    event(
        "assumption review",
        round=index,
        recurring=lost.most_common(3),
        decision=summary["decision"],
    )


def assess(e, root, cases, cut, original, ancestor, folder):
    rows = {}
    for case in cases:
        guard()
        rows.update(run(e, root / folder, [case]))
        save(root / f"{folder}-progress.json", metrics(rows))
    replay = review(rows, root / f"{folder}-equations.json")
    pairs = {
        k: compare(v, rows) for k, v in [("original", original), ("parent", ancestor)]
    }
    effects = responsiveness(e, root / (folder + "-effects"), rows, leads_for(pairs))
    # Also guard both arms against newly introduced unsupported claims,
    # incompletion, or contradictions hidden by a superficially valid answer.
    for label, reference in [("original", original), ("parent", ancestor)]:
        previous = review(reference, root / f"{folder}-{label}-equations.json")
        for k in set(replay) - set(previous):
            pairs[label]["new_failures"][k] = ["contradiction"]
        for k, r in rows.items():
            if k.endswith("-off"):
                flags = (set(r["flags"]) - set(reference[k]["flags"])) & {
                    "protocol",
                    "repeat",
                    "unsupported",
                    "incomplete",
                }
                if flags:
                    pairs[label]["new_failures"][k] = sorted(flags)
    for pair in pairs.values():
        if pair["new_failures"]:
            pair["eligible"] = False
    eligible = qualifying(pairs, effects)
    return dict(
        metrics=metrics(rows),
        paired=pairs,
        effects=effects,
        eligible=eligible,
        contradictions=replay,
    )


def search():
    LAB.mkdir(exist_ok=True, parents=True)
    if not (RESULTS / "counts.json").exists():
        raise RuntimeError("Collect native parent first")
    ref = read_rows(RESULTS / "dev")
    if len(ref) != 120 or len(gscore(RESULTS / "gauntlet")) != 6:
        raise ValueError("Missing native baseline")
    e = Native()
    record(e)
    e.effort = load(RESULTS / "freeze.json")["effort"]
    if not all(
        s["ple"]["rows"] > 0
        for r in ref.values()
        for t in r["turns"]
        for s in t["steps"]
    ):
        raise ValueError("missing PLE evidence")
    base = EMPTY
    base_mode = "compact"
    parent = "original"
    ancestor = ref
    while True:
        root = LAB / parent
        root.mkdir(exist_ok=True)
        route = root / "stats.npz"
        if not route.exists():
            event("calibration", parent=parent)
            subset = {k: r for k, r in ancestor.items() if "-00-" in k or "-01-" in k}
            if parent == "original" and e.effort == "off":
                subset.update(
                    {
                        k: r
                        for k, r in read_rows(RESULTS / "pilot/low").items()
                        if r["case"]["family"] in ("math", "inference")
                    }
                )
            if base_mode == "compact":
                calibrate(e, subset, route, base)
            else:
                with bypass(e, base, base_mode):
                    calibrate(e, subset, route, EMPTY)
        map_stats(route, root)
        with np.load(route) as arr:
            data = {k: arr[k] for k in arr.files}
        designs = list(round_list(data, base))
        scores = designs[0][2]
        save(root / "projections.json", scores)
        event("paired next-token probes", parent=parent)
        grid = screen(e, root / "probes", ancestor, data, base, scores, base_mode)
        from frontier import explore

        cases = suite()
        first = [
            next(c for c in cases if c["family"] == family and "-03-" in c["id"])
            for family in (
                "math",
                "programming",
                "knowledge",
                "delegation",
                "composition",
                "planning",
                "inference",
                "language",
                "ambiguity",
                "recovery",
            )
        ]
        rest = [c for c in cases if c not in first]
        # Keep early rejections cheap. Full comparison and promotion require every pair.
        batches = [first] + [rest[i : i + 10] for i in range(0, len(rest), 10)]
        history = []
        prior_cuts = []
        for index, (label, cut, scores) in enumerate(
            explore(data, base, history, grid, e, root), 1
        ):
            mode = (
                label.split("-", 1)[0]
                if label.startswith(("zero-", "neighbor-", "rescale-"))
                else "compact"
            )
            if cut == base or (mode, cut) in prior_cuts:
                continue
            prior_cuts.append((mode, cut))
            folder = root / label
            state = folder / "summary.json"
            if not state.exists():
                event("trial", parent=parent, label=label)
                save(
                    folder / "intervention.json",
                    dict(
                        cut=cut,
                        mode=mode,
                        source=sha(route),
                        ancestor=parent,
                        reference=sha(RESULTS / "identity.json"),
                    ),
                )
                with shrink(e, cut, mode):
                    selected = []
                    swap = None
                    for batch in batches:
                        selected += batch
                        keys = [
                            c["id"] + suffix
                            for c in selected
                            for suffix in ("-on", "-off")
                        ]
                        result = assess(
                            e,
                            folder,
                            selected,
                            cut,
                            {k: ref[k] for k in keys},
                            {k: ancestor[k] for k in keys},
                            "dev",
                        )
                        result["full_screen"] = len(selected) == 60
                        save(folder / "interim.json", result)
                        if not result["eligible"]:
                            break
                    if result["eligible"]:
                        swap = fixture_swap(e, folder / "counterfactual")
                result.update(
                    label=label,
                    swap=swap,
                    cut=cut,
                    state="experimental",
                    mode=mode,
                    projected_text=account()["text"]
                    - sum(map(len, cut)) * (3147776 if mode == "compact" else 3145728),
                )
                save(state, result)
            info = load(state)
            report()
            if info["cut"] != cut:
                raise ValueError("stale intervention")
            if (
                info["eligible"]
                and info["full_screen"]
                and (
                    info["swap"] or not load(RESULTS / "changed_result.json")["passed"]
                )
                and "confirmation" not in info
            ):
                event("confirmation", parent=parent, label=label)
                seed = 6311 + index + sum(map(len, base))
                fresh = confirmation(seed)
                reference = run(e, folder / "reference", fresh)
                previous = reference
                if base != EMPTY:
                    with bypass(e, base, base_mode):
                        previous = run(e, folder / "prior", fresh)
                with shrink(e, cut, mode):
                    confirmed = assess(
                        e, folder, fresh, cut, reference, previous, "test"
                    )
                info.update(seed=seed, confirmation=confirmed)
                if confirmed["eligible"] and preserve_claims(
                    info["effects"], confirmed["effects"]
                ):
                    info["state"] = "provisional"
                save(state, info)
                report()
            if info["state"] == "provisional" and not info.get("reload_finished"):
                save(LAB / "pending.json", dict(folder=str(folder), ancestor=parent))
                return True
            if info["state"] == "validated":
                base_mode = mode
                base = cut
                parent = sha(state)[:16]
                ancestor = read_rows(folder / "dev")
                break
            history.append(info)
            if len(history) % 3 == 0:
                side_trial(e, root / "frontier", cut, len(history), history, ancestor)
            if len(history) % 5 == 0:
                audit(root / "frontier", len(history), history)
        else:
            return False


def cold():
    pending = LAB / "pending.json"
    row = load(pending)
    folder = Path(row["folder"])
    info = load(folder / "summary.json")
    event("export", label=info["label"])
    receipt = export(folder / "checkpoint", info["cut"], info.get("mode", "compact"))
    eng = reload_compact(folder / "checkpoint")
    check = run(eng, folder / "cold", confirmation(info["seed"]))
    original = read_rows(folder / "test")
    delta = [k for k, r in check.items() if trace(r) != trace(original[k])]
    info.update(cold_changes=delta, physical=receipt["footprint"])
    if not delta:
        milestones(eng, folder / "gauntlet")
        from review import previous

        if all(
            gcheck(gscore(p), gscore(folder / "gauntlet"))
            for p in (RESULTS / "gauntlet", previous(row["ancestor"]))
        ):
            info["state"] = "review_required"
        else:
            info["state"] = "experimental"
            info["reason"] = "milestone regression or insufficient evidence"
    else:
        info["state"] = "experimental"
    info["reload_finished"] = True
    save(folder / "summary.json", info)
    save(pending, {})
    report()


if __name__ == "__main__":
    install()
    if (LAB / "pending.json").exists() and load(LAB / "pending.json"):
        cold()
    elif not (LAB / "original/frontier/demand/summary.json").exists():
        from demand import probe

        probe()
    elif (LAB / "original/frontier/demand/work/review.json").exists() and not (
        LAB / "original/frontier/demand/limits.json"
    ).exists():
        from limits import wave

        wave()
    elif (LAB / "original/rescue128/summary.json").exists() and not (
        LAB / "original/rescue128/specimen/result.json"
    ).exists():
        from specimen import investigate

        investigate()
    elif (LAB / "original/rescue128/specimen/result.json").exists() and not (
        LAB / "original/rescue128/specimen/stream.json"
    ).exists():
        from specimen import stream

        stream()
    elif not search():
        sys.exit(0)
    # Drop all original GPU references before materialization and cold replay.
    import os

    os.execv(sys.executable, [sys.executable, "-Bu", str(Path(__file__).resolve())])
