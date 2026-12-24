"""Paired causal evaluation. Masks come exclusively from the frozen coarsening ladder."""

import ast
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import sys
import time
import numpy as np
import mlx.core as mx
from tree_run import worker, OUT, engine, steady, save, load, sha, END
from trials import read

OLD = Path("../../clean/neurons/m1_llm/rcore_stage1_24rung_explorer.py")


def questions(per):
    by_family = defaultdict(list)
    for item in read("development"):
        by_family[item["family"]].append(item)
    rows = []
    for j in range(per):
        for fam, items in sorted(by_family.items()):
            ex = items[j]
            answer = ex["anchor"]["answers"][0]
            assert answer == ex["variants"]["retrieve"]["answers"][0]
            for kind, v in (
                ("solve", ex["anchor"]),
                ("retrieve", ex["variants"]["retrieve"]),
            ):
                rows.append(
                    dict(
                        pair=ex["id"],
                        kind=kind,
                        faculty=ex["faculty"],
                        family=fam,
                        prompt=v["prompt"],
                        answer=answer,
                    )
                )
    statement = next(
        s
        for s in ast.walk(ast.parse(OLD.read_text()))
        if isinstance(s, ast.Assign)
        and getattr(s.targets[0], "id", "") == "paired_facts_raw"
    )
    facts = ast.literal_eval(statement.value)
    for j, (question, answer, story) in enumerate(
        facts[:: max(1, len(facts) // (per * 10))][: per * 10]
    ):
        for kind, prefix in (("recall", ""), ("evidence", story + "\n")):
            rows.append(
                dict(
                    pair=f"fact{j}",
                    family=f"fact{j}",
                    faculty="knowledge",
                    kind=kind,
                    prompt=prefix + question + " Give only the short answer.",
                    answer=answer,
                )
            )
    return rows


@contextmanager
def intervention(e, folder, arm):
    backup = []
    try:
        if arm != "parent":
            info = load(folder / "complete.json")
            assert info["stats"] == sha(folder / "stats.json") and info["count"] == 40
            for r in load(folder / "stats.json"):
                i = r["layer"]
                path = folder / f"L{i}.npz"
                assert r["sha"] == sha(path)
                with np.load(path) as z:
                    chosen = z[arm]
                proj = e.model.model.layers[i].mlp.switch_mlp.gate_proj
                assert proj.scales.shape[:2] == chosen.shape
                # Zeroing both affine terms makes the whole gate identically zero,
                # preserving all other packed fields and all routing coefficients.
                backup.append((proj, proj.scales, proj.biases))
                live = mx.array((~chosen)[..., None])
                proj.scales = proj.scales * live
                proj.biases = proj.biases * live
                mx.eval(proj.scales, proj.biases)
            mx.clear_cache()
        yield
    finally:
        for proj, a, b in backup:
            proj.scales, proj.biases = a, b
        mx.clear_cache()


def score(e, r):
    ids = e.tok.encode_chat([dict(role="user", content=r["prompt"])])
    goal = e.tok.tokenize_segment(str(r["answer"]), allow_special=False)
    assert len(goal) > 0
    x = mx.array([ids + goal[:-1]], mx.int32)
    e.ple.rows_read = 0
    y = (
        e.model(x, cache=e.model.make_cache(), logits_to_keep=len(goal))
        .logits[0]
        .astype(mx.float32)
    )
    assert y.shape[0] == len(goal)
    p = y[mx.arange(len(goal)), mx.array(goal)] - mx.logsumexp(y, axis=-1)
    pred = mx.argmax(y, axis=-1)
    mx.eval(p, pred)
    assert e.ple.rows_read > 0
    return dict(
        **r,
        tokens=len(ids),
        gold=goal,
        pred=pred.tolist(),
        nll=-float(mx.mean(p).item()),
        hit=pred.tolist() == goal,
    )


def evaluate(version, arms, per):
    assert (OUT / "freeze.json").is_file()
    source = OUT / f"survival-{version}"
    rows = questions(per)
    e = engine("parent")
    e.effort = "off"
    out = OUT / f"effects-{version}-{per}"
    signature = dict(
        model=e.identity,
        items=rows,
        version=version,
        code=sha(Path(__file__)),
        masks=sha(source / "complete.json"),
    )
    if (out / "settings.json").exists():
        assert load(out / "settings.json") == signature
    save(out / "settings.json", signature)
    for name in arms:
        f = out / f"{name}.json"
        if f.exists():
            continue
        t = time.time()
        steady()
        res = []
        with intervention(e, source, name):
            for j, r in enumerate(rows):
                if j % 40 == 0:
                    steady()
                    print(name, j, round(time.time() - t, 2), flush=True)
                if time.time() > END - 8:
                    return
                res.append(score(e, r))
        save(f, res)
        print(
            name,
            len(res),
            sum(q["hit"] for q in res),
            round(time.time() - t, 2),
            flush=True,
        )


def report(version, per):
    out = OUT / f"effects-{version}-{per}"
    baseline = load(out / "parent.json")
    x = {}
    for name in ("parent", "survivor", "other", "unique", "single"):
        f = out / f"{name}.json"
        if not f.exists():
            continue
        x[name] = load(f)
        assert all(
            (a["pair"], a["kind"], a["gold"]) == (b["pair"], b["kind"], b["gold"])
            for a, b in zip(baseline, x[name], strict=True)
        )
    results = {}
    for key in ("solve", "retrieve", "recall", "evidence"):
        results[key] = {}
        for group, rows in x.items():
            a = [r for r in rows if r["kind"] == key]
            results[key][group] = dict(
                n=len(a),
                hits=sum(q["hit"] for q in a),
                nll=float(np.mean([q["nll"] for q in a])),
            )
    rng = np.random.default_rng(20261217)
    for left, right in (("survivor", "other"), ("unique", "single")):
        if left not in x or right not in x:
            continue
        for test, control in (("solve", "retrieve"), ("recall", "evidence")):
            pairs = defaultdict(dict)
            for a, b in zip(x[left], x[right]):
                if a["kind"] in (test, control):
                    pairs[a["family"], a["pair"]][a["kind"]] = a["nll"] - b["nll"]
            by = defaultdict(list)
            for (fam, p), v in pairs.items():
                by[fam].append(v[test] - v[control])
            family = {k: float(np.mean(v)) for k, v in by.items()}
            values = np.array(list(family.values()))
            draws = rng.choice(values, (10000, len(values))).mean(axis=1)
            results[f"{left}-{right}/{test}-{control}"] = dict(
                contrast=float(values.mean()),
                groups=family,
                positive=int((values > 0).sum()),
                bootstrap=np.quantile(draws, [0.025, 0.975]).tolist(),
            )
    save(out / "contrast.json", results)
    print(
        {k: {a: b for a, b in v.items() if a != "groups"} for k, v in results.items()}
    )


if __name__ == "__main__":
    version = sys.argv[1]
    per = int(sys.argv[2])
    if len(sys.argv) > 3:
        with worker():
            evaluate(version, sys.argv[3:], per)
    report(version, per)
