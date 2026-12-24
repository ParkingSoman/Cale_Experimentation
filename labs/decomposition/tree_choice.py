"""Stripped answer-format sensitivity test, using new development items in both option orders."""

import sys
import time
import numpy as np
import mlx.core as mx
from tree_effect import intervention, OUT, worker, engine, steady, read, save, sha, END
from pathlib import Path
from collections import defaultdict
from runtime import load


def pairs():
    counts = defaultdict(int)
    for x in read("development"):
        f = x["family"]
        counts[f] += 1
        if not 5 <= counts[f] <= 8:
            continue
        ans = x["anchor"]["answers"][0]
        alt = x["variants"]["change"]["answers"][0]
        assert ans != alt and ans == x["variants"]["retrieve"]["answers"][0]
        for kind, case in (
            ("solve", x["anchor"]),
            ("retrieve", x["variants"]["retrieve"]),
        ):
            q = case["prompt"].split("Reply only")[0].strip()
            for swap in (False, True):
                a, b = (alt, ans) if swap else (ans, alt)
                yield dict(
                    pair=x["id"],
                    family=f,
                    kind=kind,
                    swap=swap,
                    prompt=f"{q}\nWhich answer is correct?\nA) {a}\nB) {b}\nReply with the option letter only.",
                )


def measure(e, row):
    tok = e.tok
    ids = tok.encode_chat([dict(role="user", content=row["prompt"])])
    # Same letter slot on every trial. Compare only the two option logits.
    ids += tok.tokenize_segment("Answer:\n", allow_special=False)
    tokens = [tok.tokenize_segment(v, allow_special=False) for v in ("A", "B")]
    assert all(len(t) == 1 for t in tokens)
    e.ple.rows_read = 0
    y = (
        e.model(mx.array([ids], mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
        .logits[0, -1, :]
        .astype(mx.float32)
    )
    scores = y[mx.array([v[0] for v in tokens])]
    mx.eval(scores)
    assert e.ple.rows_read > 0
    a, b = scores.tolist()
    margin = b - a if row["swap"] else a - b
    return dict(**row, margin=margin, correct=margin > 0)


def report(out):
    groups = {}
    for p in sorted(out.glob("arm-*.json")):
        a = load(p)
        by = defaultdict(list)
        for r in a:
            by[r["kind"], r["family"], r["pair"]].append(r["margin"])
        assert all(len(v) == 2 for v in by.values())
        groups[p.stem[4:]] = {k: float(np.mean(v)) for k, v in by.items()}
    stats = {}
    for arm, d in groups.items():
        stats[arm] = {}
        for k in ["solve", "retrieve"]:
            y = np.array([v for (kind, _, _), v in d.items() if k == kind])
            stats[arm][k] = dict(
                n=len(y), hits=int((y > 0).sum()), margin=float(y.mean())
            )
    for a, b in [("survivor", "other"), ("unique", "single")]:
        if not {a, b}.issubset(groups):
            continue
        z = defaultdict(list)
        for k in groups[a]:
            kind, f, i = k
            if kind != "solve":
                continue
            copy = ("retrieve", f, i)
            # Positive means survivor ablation hurt solving disproportionately.
            z[f].append(groups[b][k] - groups[a][k] - groups[b][copy] + groups[a][copy])
        x = np.array([np.mean(v) for v in z.values()])
        boots = np.random.default_rng(20261217).choice(x, (10000, len(x))).mean(1)
        stats[a + "-" + b] = dict(
            contrast=float(x.mean()),
            bootstrap=np.quantile(boots, [0.025, 0.975]).tolist(),
            positive=int((x > 0).sum()),
        )
    save(out / "summary.json", stats)
    print(stats, flush=True)


def run(arms):
    assert (OUT / "freeze.json").is_file()
    source = OUT / "survival-branch"
    out = OUT / "counterbalanced"
    todo = list(pairs())
    e = engine("parent")
    e.effort = "off"
    identity = dict(
        source=sha(Path(__file__)),
        masks=sha(source / "complete.json"),
        identity=e.identity,
        items=todo,
    )
    if (out / "settings.json").exists():
        assert identity == load(out / "settings.json")
    save(out / "settings.json", identity)
    t = time.time()
    for arm in arms:
        path = out / f"arm-{arm}.json"
        if path.exists():
            continue
        steady()
        rows = []
        with intervention(e, source, arm):
            for j, r in enumerate(todo):
                if j % 40 == 0:
                    steady()
                    print(arm, j, round(time.time() - t, 1), flush=True)
                if time.time() > END - 10:
                    return
                rows.append(measure(e, r))
        save(path, rows)
        report(out)


if __name__ == "__main__":
    with worker():
        run(sys.argv[1:])
