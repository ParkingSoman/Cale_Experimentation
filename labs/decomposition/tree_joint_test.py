"""Cross-fit local compensation on disjoint causal blocks with a fixed pilot path.

Only the new coefficient fit and reranking are cross-fitted. Removal order,
original gate discovery, column scales and inherited writes remain conditioned
on the original full dictionary. This is a diagnostic, not a fresh model test.
"""

from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from tree_parent_fit import residualize, coactivation, optimal, best_scalar
import tree_joint25 as pilot
from tree_live_basis import ANCHOR, LIVE
from tree_run import worker, save, sha

SHRINK = sys.argv[1:] == ["shrink"]


def trial(
    data,
    e,
    j,
    z,
    gate,
    w,
    live,
    write,
    s,
    old,
    beta,
    ids,
    values,
    orientation,
    inv,
    rms,
):
    rows = data.routes[e]
    hist = data.history[ids].astype(float)
    c = beta.astype(float) / s
    norm = write @ write
    metrics = {}
    for fold in range(4):
        valid = np.arange(hist.shape[1]) // 128 % 4 == fold
        seen = ~valid[rows]
        prior = ~valid[ANCHOR]
        train = np.r_[prior, seen]
        push = coactivation(
            hist, rows[seen], w[512:][seen], gate[seen, j], 1.0, values, orientation
        )
        rank = np.argsort(-push, kind="stable")[:4]
        h = np.vstack(
            (data.history[old].astype(float), hist[rank] * (push[rank] > 0)[:, None])
        )
        masked = h.copy()
        masked[:, valid] = 0
        x = z[:, live]
        res, a, off = residualize(
            x[train], z[train, j], masked, rows[seen], ANCHOR[prior]
        )
        r, v = res[prior.sum() :, 0], res[prior.sum() :, 1:]
        g = v.T @ v + off
        b = v.T @ r
        alpha = max(0.0, best_scalar(g[:4, :4], b[:4], c))
        zero = np.zeros(4)
        proposed = {
            "siblings": (zero, zero),
            "current": (c, zero),
            "scalar": (c * alpha, zero),
            "joint": (optimal(g[:4, :4], b[:4]), zero),
            "reranked": (zero, optimal(g[4:, 4:], b[4:])),
        }
        if SHRINK:
            for name in ("joint", "reranked"):
                left, right = proposed[name]
                for alpha in (0.125, 0.25, 0.5):
                    proposed[f"{name}_{alpha}"] = (alpha * left, alpha * right)
        # The held-out direct signal excludes all surrogate anchors. On all
        # other held-out rows the child's message and sibling activations are zero.
        held = rows[~seen]
        target = z[512:, j][~seen]
        xh = x[512:][~seen]
        absent = valid.copy()
        absent[held] = False
        off_test = h[:, absent] @ h[:, absent].T
        for key, (left, right) in proposed.items():
            q = np.r_[left, right]
            f = a[:, 0] - a[:, 1:] @ q
            err = target - xh @ f - q @ h[:, held]
            charge = q @ off_test @ q
            bucket = metrics.setdefault(key, dict(sse=0.0, off=0.0, on=0.0))
            bucket["sse"] += float(norm * (err @ err + charge))
            bucket["on"] += float(norm * (err @ err))
            bucket["off"] += float(norm * charge)
    return dict(
        layer=e // 256,
        expert=e % 256,
        channel=j,
        example=(e, j) == (13 * 256 + 246, 141),
        routes=len(rows),
        trials=metrics,
    )


def summary(rows):
    result = {}
    for name in rows[0]["trials"]:
        stats = [r["trials"][name] for r in rows]
        record = {k: sum(v[k] for v in stats) for k in ("sse", "off", "on")}
        record["gain_ppm"] = 1e6 * (
            1 - record["sse"] / result.get("siblings", record)["sse"]
        )
        record["better"] = sum(
            v["sse"] < r["trials"]["siblings"]["sse"] - 1e-14
            for v, r in zip(stats, rows)
        )
        result[name] = record
    return dict(n=len(rows), trials=result, driver=sha(Path(__file__)))


def publish(file, values):
    label = "shrink25" if SHRINK else "crossfit25"
    save(LIVE / file.name.replace("joint25", label), values)


if __name__ == "__main__":
    with (
        worker(),
        patch.object(pilot, "compare", trial),
        patch.object(pilot, "summarize", summary),
        patch.object(pilot, "save", publish),
    ):
        pilot.run()
