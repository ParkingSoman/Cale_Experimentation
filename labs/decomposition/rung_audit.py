"""Frozen local transfer check. Diagnostic text is read only after fitting."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from tree_pilot import expert_weights, data as old
from tree_roots import lazy, matrix, array, KEYS
from tree_run import worker, steady, save, sha, load, OUT
from rung_capture import data, CACHE
from rung_math import HOME, sibling, centered, endpoint, unit


def gram(a, w):
    t = unit((a * w[:, None]).T)
    return (t @ t.T)[np.triu_indices(t.shape[0], 1)]


def corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def reader(m):
    g, u, d = [array(matrix(getattr(m.shared_expert, k))).astype("f") for k in KEYS]
    c = array(matrix(m.shared_expert_gate))

    def features(x):
        t = x @ g.T
        s = expit(t)
        return t, s, x @ u.T, expit(x @ c.T)

    def nonlinear(x):
        t, s, v, f = features(x)
        return ((t * s * v) * f) @ d.T

    def linear(x, gain):
        t, s, v, f = features(x)
        a = s * (1 + t * (1 - s)) * v * f
        b = t * s * f
        y = b * v * (1 - f)

        def op(idx):
            aa, bb, yy = a[idx], b[idx], y[idx]

            def j(z):
                z = z * gain
                return (aa * (z @ g.T) + bb * (z @ u.T) + yy * (z @ c.T)) @ d.T

            def jt(z):
                e = z @ d
                return (
                    (aa * e) @ g
                    + (bb * e) @ u
                    + np.sum(yy * e, axis=1, keepdims=True) @ c
                ) * gain

            probe = np.random.default_rng(10).choice([-1.0, 1.0], x.shape)
            return j, jt, float(np.mean(j(probe) ** 2))

        return op

    return nonlinear, linear


def evaluate(net, i, mask):
    z = data(i)
    m = mask[i]
    ok = (m.sum(1) >= 64) & (m.sum(1) <= 448)
    if not ok.any():
        raise ValueError(i)
    e = int(np.argmax(z["hits"] * ok))
    drop = m[e]
    keep = ~drop
    g, u, d = expert_weights(net, i, e)

    def select(bank):
        r, c = np.where(bank["ix"] == e)
        x = bank["x"][r]
        t = x @ g.T
        return r, bank["w"][r, c], (t * expit(t)) * (x @ u.T)

    r, w, a = select(z)
    assert len(r) >= 2
    points = np.linspace(0, len(r) - 1, min(len(r), 32)).astype(int)
    xn = data(i + 1)
    gain = z["mi"] @ xn["mgain"] / len(z["x"]) ** 2
    actual, linear = reader(net.layers[i + 1].mlp)
    op = linear(xn["x"][r[points]], gain)
    del xn
    y = a[:, drop] @ d[drop]
    x = a[:, keep]
    coef, mu = sibling(x, y, w)
    models = {
        "full": (coef, mu),
        "mean": (np.zeros_like(coef), np.average(y, axis=0, weights=w**2)),
    }
    xx, yy, ax, ay = centered(x[points], y[points], w[points])
    q = np.linalg.qr(xx.T, mode="reduced")[0]
    a0 = xx @ q
    stat = {}
    for name, operator in (
        ("ridge", None),
        ("gated", op(np.arange(len(points)))),
        ("scrambled", op(np.random.default_rng(i).permutation(len(points)))),
    ):
        if operator is not None:
            # Preserve the same ridge as fitting all columns before the QR reduction.
            operator = (*operator[:2], operator[-1] * len(points) / xx.shape[1])
        else:
            operator = (lambda z: z, lambda z: z, len(points) / xx.shape[1])
        q0, stat[name] = endpoint(a0, yy, operator, maxiter=180, atol=1e-4)
        c = q @ q0
        models[name] = c, (ay - ax @ c)[0]
    f = (r // 128 // 2) % 2 == 0
    out = dict(
        layer=i,
        expert=e,
        deleted=int(drop.sum()),
        fit=len(r),
        solver=stat,
        split=corr(gram(a[f], w[f]), gram(a[~f], w[~f])),
    )
    basis = gram(a, w)
    _, wd, ad = select(old(OUT / "roots16384", i))
    for name, fetch in (
        ("native", lambda j: data(j, True)),
        ("text", lambda j: old(OUT / "diagnostic8192", j)),
    ):
        rows, wt, aa = select(fetch(i))
        if len(rows) < 2:
            out[name] = dict(n=len(rows))
            continue
        nextx = fetch(i + 1)["x"][rows]
        goal = actual(nextx)
        lost = aa[:, drop] @ d[drop]

        def loss(pred):
            final = actual(nextx + ((pred - lost) * wt[:, None] * gain).astype("f"))
            return float(((goal - final).astype(float) ** 2).sum())

        err = loss(0.0)
        test = gram(aa, wt)
        out[name] = dict(
            n=len(rows),
            native=corr(basis, test),
            dictionary=corr(gram(ad, wd), test),
            delete=err,
            **{k: loss(aa[:, keep] @ c + b) for k, (c, b) in models.items()},
        )
    return out


def run():
    path = OUT / "singletons/rec-2621440/masks.npz"
    assert sha(path) == load(path.with_name("selection.json"))["sha"]
    mask = np.load(path)["tree"].astype(bool)
    assert mask.sum() == 2621440
    dest = HOME / "audit"
    dest.mkdir(exist_ok=True)
    fingerprint = [sha(Path(__file__)), sha(CACHE / "complete.json"), sha(path)]
    net, _ = lazy()
    results = []
    for i in np.linspace(0, 38, 16, dtype=int).tolist():
        steady()
        p = dest / f"L{i}.json"
        if not p.exists():
            save(p, dict(recipe=fingerprint, result=evaluate(net, i, mask)))
        assert load(p)["recipe"] == fingerprint
        results.append(load(p)["result"])
        print(results[-1], flush=True)
        net.layers[i] = None
        net.layers[i + 1] = None
    summary = dict(split=float(np.median([r["split"] for r in results])))
    for test in ("native", "text"):
        a = [r[test] for r in results if r[test].get("delete", 0) > 0]
        summary[test] = dict(
            n=len(a),
            wins=sum(r["gated"] < r["scrambled"] for r in a),
            **{
                k: float(np.median([r[k] for r in a if r[k] is not None]))
                for k in ("native", "dictionary")
            },
            recovery={
                k: 1 - sum(r[k] for r in a) / sum(r["delete"] for r in a)
                for k in ("mean", "full", "ridge", "gated", "scrambled")
            },
        )
    save(dest / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    with worker():
        run()
