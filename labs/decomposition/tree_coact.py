"""Replay a fixed global deletion order with coactivation-ranked skip parents.

A single reversed Cholesky per bank has each surviving suffix as a leading
principal block. Parent choices and the pre-removal sibling solve remain
specific to each step. Earlier routed parent candidates use the cached
geometric top 16, making this a transfer comparison on fixed choices.
"""

import time
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from tree_parent_fit import optimal, coactivation


def suffix(z, order, y):
    # y[step, target, position]. Return ridge coefficients in original IDs.
    m = z.shape[1]
    kept = np.ones(m, bool)
    kept[order] = False
    rev = np.r_[np.flatnonzero(kept), order[::-1]]
    x = z[:, rev]
    lower = cholesky(x.T @ x + np.eye(m) * 0.15, lower=True, check_finite=False)
    rhs = x.T @ y.reshape(-1, len(z)).T
    left = solve_triangular(lower, rhs, lower=True, check_finite=False)
    left = left.reshape(m, len(order), -1)
    left[np.arange(m)[:, None] >= m - 1 - np.arange(len(order))[None, :]] = 0
    f = solve_triangular(
        lower, left.reshape(m, -1), trans="T", lower=True, check_finite=False
    )
    f = f[np.argsort(rev)].T
    return f.reshape(*y.shape[:2], m)


def qualify():
    rng = np.random.default_rng(194)
    for n in (1, 3, 13, 37):
        z = rng.normal(size=(42, n))
        order = rng.permutation(n)[: n // 2 + 1]
        y = rng.normal(size=(len(order), 5, len(z)))
        f = suffix(z, order, y)
        for i in range(len(order)):
            live = np.ones(n, bool)
            live[order[: i + 1]] = False
            x = z[:, live]
            ref = np.linalg.solve(x.T @ x + 0.15 * np.eye(live.sum()), x.T @ y[i].T)
            np.testing.assert_allclose(f[i][:, live].T, ref, atol=1e-10)
            assert not f[i][:, ~live].any()
    print("Verified suffix fits against individual refits.")


def bank(data, e, raw, gate, w, scale, order, ids, values, orient, anchor):
    rows = data.routes[e]
    n = len(order)
    z = (raw / scale).astype("f").astype(float)
    # Same positive coactivation as the direct audit. A layer-wide RMS
    # divides all candidates by the same positive constant, so cancels here.
    push = np.empty(ids.shape)
    for k, j in enumerate(order):
        push[k] = coactivation(
            data.history[ids[k]],
            rows,
            w[512:],
            gate[:, j],
            1.0,
            values[k],
            orient[ids[k]],
        )
    rank = np.argsort(-push, axis=1, kind="stable")[:, :4]
    p = np.take_along_axis(ids, rank, 1)
    allowed = np.take_along_axis(push, rank, 1) > 0
    uniq, idx = np.unique(p, return_inverse=True)
    idx = idx.reshape(p.shape)
    hist = data.history[uniq].astype(float)
    y = np.empty((n, 5, len(z)))
    y[:, 0] = z[:, order].T
    y[:, 1:] = hist[:, np.r_[anchor, rows]][idx] * allowed[:, :, None]
    hist[:, rows] = 0
    off = hist @ hist.T
    f = suffix(z, order, y)
    r = y - (f.reshape(-1, 512) @ z.T).reshape(y.shape)
    # Keep the synthetic prior for the sibling fit. Parent budgets are
    # charged only on the actual dictionary including every inactive route.
    active = r[:, :, len(anchor) :]
    g = active[:, 1:] @ active[:, 1:].transpose(0, 2, 1)
    offpieces = (
        off[idx[:, :, None], idx[:, None, :]]
        * allowed[:, :, None]
        * allowed[:, None, :]
    )
    g += offpieces
    b = np.einsum("ijk,ik->ij", active[:, 1:], active[:, 0])
    c = np.array([optimal(g[k], b[k]) for k in range(n)])
    assert not c[~allowed].any()
    path = f[:, 0] - np.einsum("ijk,ij->ik", f[:, 1:], c)
    err = r[:, 0] - np.einsum("ijk,ij->ik", r[:, 1:], c)
    charge = np.einsum("ij,ijk,ik->i", c, offpieces, c)
    sse = np.sum(err**2, axis=1) + charge
    assert np.all(
        np.sum(err[:, len(anchor) :] ** 2, 1) + charge
        <= np.sum(active[:, 0] ** 2, 1) + 1.0e-10
    )
    return path.astype("f"), p, c * scale[order, None], sse


def run():
    from tree_live_basis import LIVE, ANCHOR
    from tree_live_data import Inputs
    from tree_run import steady, sha, save, load

    start = time.monotonic()
    source = LIVE / "dynamic-40-65536"
    dest = LIVE / "coact-40-65536"
    dest.mkdir(exist_ok=True)
    record = load(source / "report.json")
    assert record["n"] == 65536 and sha(source / "steps.npz") == record["steps"]
    with np.load(source / "steps.npz") as old:
        seq = old["seq"]
        path = old["coeff"]
        cost = old["cost"]
        parent = old["parent"]
        beta = old["beta"]
    data = Inputs(40)
    experts = seq // 512
    orient = np.concatenate(
        [np.load(LIVE / f"basis{i}.npz")["orient"] for i in range(40)]
    ).astype(float)
    delta = np.zeros((40 * 768, 2048), "f")
    oldp = parent.copy()
    old_paid = beta.any(1)
    for i in range(1, 40):
        steady()
        with np.load(LIVE / f"basis{i}.npz") as z:
            scale, ids, values = z["s"], z["top"], z["values"]
        for a in np.unique(experts[experts // 256 == i]):
            ix = np.flatnonzero(experts == a)
            order = seq[ix] % 512
            if not len(data.routes[a]):
                assert not old_paid[ix].any()
                continue
            e = a % 256
            raw, d, w, gate = data.open(a, with_gate=True)
            f, p, q, err = bank(
                data,
                a,
                raw,
                gate,
                w,
                scale[e],
                order,
                ids[e, order, :16],
                values[e, order, :16],
                orient,
                ANCHOR,
            )
            path[ix] = f
            parent[ix] = p
            beta[ix] = q
            current = solve_triangular(
                np.eye(len(ix)) - f[:, order],
                d[order] * scale[e, order, None],
                trans="T",
                unit_diagonal=True,
                check_finite=False,
            )
            cost[ix] = np.sum(current**2, 1) * err
            for row, coeff, write in zip(
                p, q, current / scale[e, order, None], strict=True
            ):
                delta[row] += coeff[:, None] * write
        print(
            "coactivation",
            i,
            int(beta.any(1).sum()),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    chosen = np.flatnonzero(delta.any(1))
    assert np.isfinite(delta).all() and np.isfinite(path).all()
    np.savez(dest / "updates.npz", ids=chosen, delta=delta[chosen])
    np.savez(
        dest / "steps.npz", seq=seq, cost=cost, parent=parent, beta=beta, coeff=path
    )
    now = beta.any(1)
    new = np.where(beta != 0, parent.astype(int), -1)
    unchanged = (oldp[:, :, None] == new[:, None, :]).any(2)
    save(
        dest / "report.json",
        dict(
            n=len(seq),
            runtime=time.monotonic() - start,
            steps=sha(dest / "steps.npz"),
            updates=sha(dest / "updates.npz"),
            selection=record["steps"],
            source={f: sha(Path(f)) for f in ("tree_coact.py", "tree_parent_fit.py")},
            paid_before=int(old_paid.sum()),
            paid=int(now.sum()),
            lost=int((old_paid & ~now).sum()),
            gained=int((now & ~old_paid).sum()),
            changed_on_paid=int((old_paid & ~unchanged.all(1)).sum()),
            sse=float(cost.sum()),
            units=len(chosen),
            units_fp16=int(delta.astype("f2").any(1).sum()),
            update_norm=float(np.linalg.norm(delta)),
            update_norm_fp16=float(np.linalg.norm(delta.astype("f2").astype("f"))),
        ),
    )


if __name__ == "__main__":
    import sys

    qualify()
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        from tree_run import worker

        with worker():
            run()
