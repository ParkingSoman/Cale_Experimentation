"""Same-removal counterfactuals on the 25% pilot. Never reads language or G1."""

from pathlib import Path
from collections import defaultdict
import time
import numpy as np
from scipy.linalg import solve_triangular
from tree_parent_fit import (
    residualize,
    gram,
    optimal,
    squared,
    best_scalar,
    coactivation,
)
from tree_live_basis import LIVE, ANCHOR
from tree_live_data import Inputs
from tree_run import save, sha, steady, worker, load
from tree_single import DIR, TRI


def picks():
    root = DIR / "rec-1310720"
    assert sha(root / "masks.npz") == load(root / "selection.json")["sha"]
    with np.load(root / "masks.npz") as f:
        mask = f["tree"]
    for i in range(40):
        with np.load(DIR / f"L{i}.npz") as f:
            mask[i] &= np.any(f["beta"] != 0, axis=-1)
    assert mask.sum() == 827668
    rng = np.random.default_rng(41217)
    ids = rng.choice(np.flatnonzero(mask), size=1024, replace=False)
    a = defaultdict(list)
    for key in ids:
        a[int(key) // 512].append(int(key) % 512)
    assert 141 not in a[13 * 256 + 246]
    a[13 * 256 + 246].append(141)
    return a


def compare(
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
    push = coactivation(hist, rows, w[512:], gate[:, j], inv[rows], values, orientation)
    plain = coactivation(hist, rows, w[512:], gate[:, j], 1.0, values, orientation)

    def top(a):
        order = np.argsort(-a, kind="stable")[:4]
        return order, a[order] > 0

    chosen, ok = top(plain)
    without, valid = top(push)
    new = ids[chosen]
    h = np.vstack(
        (
            data.history[old].astype(float),
            hist[chosen] * ok[:, None],
            hist[without] * valid[:, None],
        )
    )
    res, fit, off = residualize(z[:, live], z[:, j], h, rows, ANCHOR)
    g, b = gram(res, off)
    c = beta.astype(float) / s
    best = best_scalar(g[:4, :4], b[:4], c)
    c4 = optimal(g[:4, :4], b[:4])
    cr = optimal(g[4:8, 4:8], b[4:8])
    crms = optimal(g[8:, 8:], b[8:])
    gr, br = gram(res, off, prior=False)
    routed = optimal(gr[4:8, 4:8], br[4:8])
    zero = np.zeros(4)
    models = {
        "siblings": (zero, zero),
        "current": (c, zero),
        "rms_budget": (c / rms, zero),
        "scalar": (max(0.0, best) * c, zero),
        "signed_scalar": (best * c, zero),
        "joint": (c4, zero),
        "reranked": (zero, cr),
        "row_rms": (zero, crms),
        "route_scalar": (max(0.0, best_scalar(gr[:4, :4], br[:4], c)) * c, zero),
        "route_joint": (optimal(gr[:4, :4], br[:4]), zero),
        "route_objective": (zero, routed),
    }
    norm = write @ write
    trials = {}
    for name, (left, right) in models.items():
        q = np.r_[left, zero, right] if name == "row_rms" else np.r_[left, right, zero]
        err = res[:, 0] - res[:, 1:] @ q
        charge = q @ off @ q
        total = squared(res, off, q)
        # Actual inherited physical update q * s * (write / s).
        take = np.flatnonzero(q)
        delta = q[take, None] * write
        rounded = delta.astype("f2")
        assert np.isfinite(rounded).all()
        trials[name] = dict(
            sse=float(norm * total),
            routed=float(norm * (err[512:] @ err[512:] + charge)),
            off=float(norm * charge),
            coef=(q[take] * s).tolist(),
            ids=np.r_[old, new, ids[without]][take].tolist(),
            edges=len(take),
            coef_fp16=int(np.count_nonzero((q[take] * s).astype("f2"))),
            vectors_fp16=int(rounded.any(1).sum()),
            weight_energy=float(np.sum(delta**2)),
            fp16_energy=float(np.sum(rounded.astype(float) ** 2)),
        )
    assert trials["joint"]["sse"] <= trials["scalar"]["sse"] + 1e-9
    assert trials["reranked"]["sse"] <= trials["siblings"]["sse"] + 1e-9
    return dict(
        layer=e // 256,
        expert=e % 256,
        channel=j,
        example=(e, j) == (13 * 256 + 246, 141),
        routes=len(rows),
        opens=int((gate[:, j] > 0).sum()),
        parents=old.tolist(),
        new=new[ok].tolist(),
        ranks=(chosen[ok] + 1).tolist(),
        push=plain.tolist(),
        rms_push=push.tolist(),
        original_overlap=(h[:4, rows] != 0).sum(1).tolist(),
        new_overlap=(h[4:8, rows] != 0).sum(1)[ok].tolist(),
        changed=len(set(old) - set(new[ok])),
        rms_replaced=len(set(new[ok]) ^ set(ids[without[valid]])) > 0,
        scale=best,
        trials=trials,
    )


def summarize(rows):
    result = {}
    for label in rows[0]["trials"]:
        s = [v["trials"][label] for v in rows]
        r = {
            k: sum(x[k] for x in s)
            for k in (
                "sse",
                "routed",
                "off",
                "edges",
                "coef_fp16",
                "vectors_fp16",
                "weight_energy",
                "fp16_energy",
            )
        }
        r["improved"] = sum(
            x["sse"] < v["trials"]["siblings"]["sse"] - 1e-14 for x, v in zip(s, rows)
        )
        r["gain_ppm"] = 1e6 * (1 - r["sse"] / result.get("siblings", r)["sse"])
        r["routed_gain_ppm"] = 1e6 * (
            1 - r["routed"] / result.get("siblings", r)["routed"]
        )
        result[label] = r
    return dict(
        n=len(rows),
        replaced=sum(x["changed"] for x in rows),
        changed=sum(x["changed"] > 0 for x in rows),
        rms_changed=sum(x["rms_replaced"] for x in rows),
        no_candidates=sum(not x["new"] for x in rows),
        median_routes=float(np.median([x["routes"] for x in rows])),
        trials=result,
    )


def run():
    start = time.monotonic()
    todo = picks()
    data = Inputs(40)
    orientation = np.concatenate(
        [np.load(LIVE / f"basis{i}.npz")["orient"] for i in range(40)]
    ).astype(float)
    results = []
    scales = load(LIVE / "rms.json")["rows"]
    for i in range(1, 40):
        steady()
        with np.load(DIR / f"L{i}.npz") as f:
            order, scale, p, beta, steps = [
                f[k] for k in ("order", "scale", "parent", "beta", "steps")
            ]
        with np.load(LIVE / f"basis{i}.npz") as f:
            top, values = f["top"], f["values"]
        assert sha(LIVE / f"rms{i}.npz") == scales[i]["sha"]
        inv = (1 / np.load(LIVE / f"rms{i}.npz")["rms"].astype(float)).mean(1)
        for e in sorted(k for k in todo if k // 256 == i):
            a = e % 256
            raw, d, w, gate = data.open(e, with_gate=True)
            seq = order[a].astype(int)
            s = scale[a].astype(float)
            z = (raw / s).astype("f").astype(float)
            path = np.zeros((512, 512))
            path[TRI] = steps[a]
            pos = np.argsort(seq)
            last = max(pos[j] for j in todo[e]) + 1
            earlier = seq[:last]
            cur = solve_triangular(
                np.eye(last) - path[:last, :last],
                d[earlier] * s[earlier, None],
                trans="T",
                unit_diagonal=True,
                check_finite=False,
            )
            for j in todo[e]:
                t = pos[j]
                ids = top[a, j, :16].astype(int)
                results.append(
                    compare(
                        data,
                        e,
                        j,
                        z,
                        gate,
                        w,
                        seq[t + 1 :],
                        cur[t],
                        s[j],
                        p[a, j].astype(int),
                        beta[a, j],
                        ids,
                        values[a, j, :16],
                        orientation[ids],
                        inv,
                        scales[i]["rms"],
                    )
                )
        print("audit", i, len(results), round(time.monotonic() - start, 1), flush=True)
    save(LIVE / "joint25-rows.json", results)
    sample = [r for r in results if not r["example"]]
    assert len(sample) == 1024
    report = summarize(sample)
    report["example"] = next(r for r in results if r["example"])
    report["sources"] = {
        f: sha(Path(f))
        for f in ("tree_parent_fit.py", "tree_joint25.py", "tree_parent_rms.py")
    }
    save(LIVE / "joint25.json", report)
    print(report)


if __name__ == "__main__":
    with worker():
        run()
