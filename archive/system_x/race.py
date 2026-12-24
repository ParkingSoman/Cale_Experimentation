"""Predeclared, label-independent intervention budgets. No prompts enter the mask."""

import hashlib
import json
import time
from collections import Counter
from itertools import combinations

import mlx.core as mx
import numpy as np

import probes as p
from measure import BATCH, CAP, evaluate, save, summary
from neuron import instrument

FRACTIONS = (0.002, 0.016, 0.0625, 0.25)
CONTROLS = ("random", "frequency", "magnitude", "reversed")
METHODS = ("x1", "x2", "x3")


def load_scores(out):
    with np.load(out / "scores.npz") as data:
        return {
            k: data[k]
            for k in (
                "x1",
                "x2",
                "x3",
                "mass",
                "frequency",
                "magnitude",
                "sign_counts",
                "whole",
            )
        }


def topmask(scores, k):
    mask = np.zeros(scores.size, dtype=bool)
    if k:
        mask[np.argpartition(-scores.ravel(), k - 1)[:k]] = True
    return mask.reshape(scores.shape)


def masks(scores, key, fraction):
    x2 = scores["x2"]
    # X2 only nominates units with positive evidence in both splits.
    n = min(round(fraction * x2.size), np.count_nonzero(x2))
    base = topmask(x2, n)
    if key == "x2":
        return base
    if key == "x3":
        # Equate dispatched write mass. Never pad a ranking with inconsistent units.
        mass = scores["mass"]
        target = float(mass[base].sum())
        s = scores["x3"].ravel()
        ids = np.flatnonzero(s > 0)
        ids = ids[np.argsort(-s[ids], kind="stable")]
        cum = np.r_[0.0, np.cumsum(mass.ravel()[ids], dtype=np.float64)]
        m = np.zeros_like(s, dtype=bool)
        m[ids[: np.argmin(np.abs(cum - target))]] = True
        return m.reshape(mass.shape)
    if key == "x1":
        return topmask(scores["x1"], n)
    if key == "random":
        s = np.random.default_rng(p.SEED).random(x2.shape)
    elif key == "magnitude":
        s = -scores["magnitude"]
    elif key == "frequency":
        s = -scores["sign_counts"][..., :2].sum(-1).astype(np.float32)
    elif key == "reversed":
        s = -x2
        # Reverse within the supported ranking. Break zero ties with protected salience.
        s = s.astype(np.float64) + 1e-12 * scores["whole"].mean(0)
    else:
        raise ValueError(key)
    return topmask(s, n)


def mass(stats, mask):
    z = stats["mass"]
    return float(z[mask].sum(dtype=np.float64) / z.sum(dtype=np.float64))


def mxmask(mask):
    return [mx.array(m) if m.any() else None for m in mask]


def paired(parent, rows):
    if [r["id"] for r in parent] != [r["id"] for r in rows]:
        raise ValueError("unpaired")
    d = {}
    for g in sorted({r["group"] for r in parent}):
        pairs = [(x, y) for x, y in zip(parent, rows) if x["group"] == g]
        known = [(x, y) for x, y in pairs if x["ok"]]
        recall = g in ("recall", "paraphrase")
        vv = [int((y["bucket"] != "leak") if recall else y["ok"]) for x, y in known]
        # Bootstrap matched entity blocks, keeping both evidence versions together.
        blocks = {}
        for (x, y), v in zip(known, vv):
            blocks.setdefault(x["id"].split("/")[0], []).append(v)
        if vv:
            rng = np.random.default_rng(p.SEED)
            b = np.array([[sum(z), len(z)] for z in blocks.values()])
            bs = b[rng.integers(len(b), size=(2000, len(b)))].sum(axis=1)
            ci = np.quantile(bs[:, 0] / bs[:, 1], [0.025, 0.975]).tolist()
        else:
            ci = None
        d[g] = dict(
            n=len(pairs),
            known=len(vv),
            success=sum(vv),
            ci=ci,
            lost=[
                x["id"]
                for x, y in known
                if (y["bucket"] != "leak" if recall else not y["ok"])
            ],
            gained=[x["id"] for x, y in pairs if not x["ok"] and y["ok"]],
            clean=sum(y["bucket"] == "abstain" for x, y in known),
        )

    def broken(r):
        return (
            r["loop"]
            or r["finish"] != "stop"
            or r.get("turn2", {}).get("finish", "stop") != "stop"
        )

    d["new_broken"] = [
        x["id"] for x, y in zip(parent, rows) if broken(y) and not broken(x)
    ]
    d["buckets"] = summary(rows)
    return d


def rates(d):
    return tuple(
        d[k]["success"] / max(1, d[k]["known"])
        for k in ("recall", "reason", "evidence")
    )


def passes(d, final=False):
    r, t, e = rates(d)
    known = d["recall"]["known"]
    enough = not final or (known >= 20 and d["reason"]["known"] >= 30)
    return bool(
        enough
        and r >= 0.9
        and min(t, e) >= 0.95
        and not d["new_broken"]
        and d["recall"]["clean"] == d["recall"]["success"]
        and not d["recall"]["gained"]
    )


def criterion(d):
    r, t, e = rates(d)
    return (
        int(passes(d)),
        int(min(t, e) >= 0.95 and not d["new_broken"]),
        d["recall"]["clean"],
        r + t + e,
        r,
    )


def fingerprint(mask):
    return hashlib.sha256(mask.tobytes()).hexdigest()


def check_joint(top, shape):
    """Return a repeatedly co-attributed pair and its two singleton controls."""
    counts = Counter(pair for ids in top for pair in combinations(sorted(ids), 2))
    if not counts:
        return {}
    (a, b), n = counts.most_common(1)[0]
    if n < 2:
        return {}
    out = {}
    for key, ids in [("single_a", [a]), ("single_b", [b]), ("joint", [a, b])]:
        m = np.zeros(shape, bool)
        m.ravel()[ids] = True
        out[key] = m
    return out


def test_arm(model, tok, cases, parent, stats, key, mask, out):
    start = time.monotonic()
    with instrument(model, mask=mxmask(mask)):
        rows = evaluate(model, tok, cases, out / (key + ".json"))
    d = paired(parent, rows)
    d.update(
        key=key,
        count=int(mask.sum()),
        mass=mass(stats, mask),
        mask_hash=fingerprint(mask),
    )
    print(
        key,
        d["count"],
        round(d["mass"], 4),
        [(d[g]["success"], d[g]["known"]) for g in ["recall", "reason", "evidence"]],
        "clean",
        d["recall"]["clean"],
        "new broken",
        len(d["new_broken"]),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return d


def screen(model, tok, out, stats, replicate=None):
    discovery = json.loads((out / "discovery.json").read_text())
    path = out / "screen"
    cases = p.sample("dev", 16)
    parent = evaluate(model, tok, cases, path / "parent.json")
    print("Parent", summary(parent))
    results = {}

    def check(k, m):
        results[k] = test_arm(model, tok, cases, parent, stats, k, m, path)
        save(path / "results.json", results)
        if len(results) % 5 == 0:
            # Freeze and review the last block before launching the next cut.
            block = list(results)[-5:]
            review = {
                key: dict(
                    recall_lost=results[key]["recall"]["success"],
                    clean=results[key]["recall"]["clean"],
                    reason_retained=results[key]["reason"]["success"],
                    evidence_retained=results[key]["evidence"]["success"],
                    new_breaks=results[key]["new_broken"],
                    qualifies=passes(results[key]),
                )
                for key in block
            }
            save(path / f"review_{len(results)}.json", review)
            print("Five-arm review", review)

    if not replicate:
        for i, f in enumerate(FRACTIONS):
            for method in METHODS:
                check(f"{method}_{i}", masks(stats, method, f))

        best = max(results, key=lambda k: criterion(results[k]))
    else:
        best = replicate["candidate"]
        method, i = best.split("_")
        check(best, masks(stats, method, FRACTIONS[int(i)]))
    i = int(best.split("_")[1])
    print("Selected", best)
    for control in CONTROLS:
        check(control, masks(stats, control, FRACTIONS[i]))
    if not replicate:
        for k, m in check_joint(discovery["top"], stats["x2"].shape).items():
            check(k, m)
    chosen = results[best]
    # Controls must also lose on source selectivity, not just lose more reasoning.
    ahead = all(criterion(chosen) > criterion(results[k]) for k in CONTROLS)
    freeze = dict(
        candidate=best,
        fraction=FRACTIONS[i],
        signature=p.signature(cases),
        mask=chosen["mask_hash"],
        qualifies=passes(chosen) and ahead,
        beats_controls=ahead,
        replication=bool(replicate),
        seed=p.SEED,
        cap=CAP,
        batch=BATCH,
        results=results,
    )
    save(out / "selection.json", freeze)
    return freeze
