"""One terminal sibling solve and sparse upstream carriers on actual route histories."""

import numpy as np
from scipy.sparse import csr_matrix
import mlx.core as mx
from tree_roots import array
from tree_run import sha, load
from tree_metal import tr
from rung_graph import batches, observations, activity
from rung_capture import D
from rung_cache import fitdata as data, cache_path
from rung_rank import RANK, ancestry


def selection(rule, cut):
    rec = load(RANK / "masks.json")["report"][str(cut)]
    if rec.get("blocked_by_coverage"):
        raise ValueError(rec)
    path = RANK / f"cut-{cut}.npz"
    if sha(path) != rec["sha"]:
        raise ValueError(path)
    mask = np.load(path)[rule]
    assert mask.sum() == rec["removed"]
    return mask


def carriers(mask, shuffle=False):
    """Push each fully removed macro node through its earlier writers once.
    Select two largest surviving routed carriers. Router, head and shared
    computations stay in the original model. Do not turn them into route biases.
    """
    _, info, slabs = ancestry()
    index = info["index"]
    nodes = np.flatnonzero((index[:, 0] == 4) & (index[:, 2] < 256))
    assert np.array_equal(index[nodes, 1] * 256 + index[nodes, 2], np.arange(10240))
    result = np.full((40, 256, 2), -1, "i")
    deleted = mask.all(2).ravel()
    # Only eliminated rows need a transitive expansion.
    history = []
    rng = np.random.default_rng(94)
    for i in range(40):
        at = i * 256
        earlier = nodes[:at]
        slab = next(p for p in slabs if p.shape[1] == nodes[at])
        edge = slab[:256, earlier].copy()
        gone = np.flatnonzero(deleted[:at])
        if len(gone):
            edge += edge[:, gone] @ np.vstack(history)[:, :at]
            edge[:, gone] = 0
        if i:
            best = np.argpartition(-edge, 1, axis=1)[:, :2]
            active = np.take_along_axis(edge, best, axis=1) > 0
            if shuffle:
                for j in np.unique(best // 256):
                    pool = np.flatnonzero(~deleted[j * 256 : (j + 1) * 256]) + 256 * j
                    perm = rng.permutation(pool)
                    which = (best // 256 == j) & active
                    best[which] = perm[np.searchsorted(pool, best[which])]
            result[i] = np.where(active, best, -1)
        local = deleted[at : at + 256]
        if local.any():
            history.append(np.pad(edge[local], ((0, 0), (0, 10240 - at))))
    assert not np.any(deleted[result[result >= 0]])
    return result


def histories():
    # Sparse [expert, native position] matrix for all routed ancestors.
    from scipy.sparse import vstack

    stack = []
    for i in range(40):
        with np.load(cache_path(i)) as f:
            ix = f["ix"].astype("i")
            rows = np.repeat(np.arange(len(ix)), 8)
            stack.append(
                csr_matrix(
                    (f["w"].ravel().astype("f"), (ix.ravel(), rows)),
                    shape=(256, len(ix)),
                )
            )
    return vstack(stack, format="csr")


def observations_for_parents(indices, history, rows, length):
    n, k = indices.shape
    h = history[np.maximum(indices.ravel(), 0)].toarray().reshape(n, k, -1)
    h[indices < 0] = 0
    seen = np.zeros((n, length, k), "f")
    for j, r in enumerate(rows):
        seen[j, : len(r)] = h[j][:, r // 8].T
    return mx.array(seen), mx.array(h @ h.transpose(0, 2, 1))


def simultaneous(a, w, d, drop, h=None, hh=None, *, legacy=False):
    """Batched Schur solve. h is weighted already and is zero off its own route.
    hh is over all positions including where the child is absent.
    """
    n, _, width = a.shape
    m = mx.array(drop)
    count = (~drop).sum(1)
    k = max(int(count.max()), 1)
    order = np.argsort(drop, axis=1, kind="stable")[:, :k]
    idx = mx.array(order.astype("i"))
    valid = mx.array(np.arange(k)[None, :] < count[:, None])
    mean = (tr(w) @ (a * w)) / mx.maximum(tr(w) @ w, 1e-20)
    z = (a - mean) * w
    x = mx.take_along_axis(z, idx[:, None, :], axis=2) * valid[:, None, :]
    gram = tr(x) @ x
    if legacy:
        ridge = mx.maximum(
            mx.sum(x * x, (1, 2)) / mx.maximum(mx.array(count.astype("f")), 1), 1e-16
        )
    else:
        # Exactly the diagonal mass / original width from rung_math.orders.
        full = tr(z) @ z
        ridge = mx.maximum(
            mx.sum(mx.diagonal(full, axis1=1, axis2=2), axis=1) / width, 1e-20
        )
    g = gram + ridge[:, None, None] * mx.eye(k)
    # Combine deleted activations and parents in a single right hand side.
    y = z * m[:, None, :]
    if h is not None:
        mu = (tr(w) @ h) / mx.maximum(tr(w) @ w, 1e-20)
        centered = h - w * mu
        y = mx.concatenate([y, centered], axis=2)
    beta = mx.linalg.solve(g, tr(x) @ y, stream=mx.cpu)
    missing = d * m[:, :, None]
    correction = beta[:, :, :width] @ missing
    intercept = mean @ missing
    parent = None
    if h is not None:
        response = beta[:, :, width:]
        u = centered - x @ response
        residual = z @ missing - x @ correction
        gg = tr(u) @ u + hh - tr(h) @ h
        scale = mx.maximum(
            mx.sum(mx.diagonal(gg, axis1=1, axis2=2), 1) / h.shape[-1], 1e-12
        )
        gg = gg + scale[:, None, None] * mx.eye(h.shape[-1])
        parent = mx.linalg.solve(gg, tr(u) @ residual, stream=mx.cpu)
        correction = correction - response @ parent
        intercept = intercept - mu @ parent
    base = mx.take_along_axis(d, idx[..., None], axis=1)
    b = intercept - mx.take_along_axis(mean, idx[:, None, :], axis=2) @ correction
    return base + correction, b[:, 0], parent


def fit(i, sw, mask, parents=None, history=None, delete=False, z=None, legacy=False):
    if z is None:
        z = data(i)
    rows = observations(z)
    counts = (~mask).sum(1)
    offsets = np.r_[0, counts.cumsum()]
    writes = np.empty((int(counts.sum()), D), "f")
    mean = np.zeros((256, D), "f")
    deltas = {}
    for ids in batches(rows):
        g, u, d, t, v, a, w = activity(z, rows, sw, ids)
        kw = {}
        if parents is not None:
            h, hh = observations_for_parents(
                parents[ids], history, [rows[e] for e in ids], a.shape[1]
            )
            kw = dict(h=h, hh=hh)
        if delete or not mask[ids].any():
            old = array(d)
            for j, e in enumerate(ids):
                writes[offsets[e] : offsets[e + 1]] = old[j, ~mask[e]]
            continue
        new, bias, q = simultaneous(a, w, d, mask[ids], legacy=legacy, **kw)
        mx.eval(new, bias)
        ww = array(new)
        mean[ids] = array(bias)
        for j, e in enumerate(ids):
            writes[offsets[e] : offsets[e + 1]] = ww[j, : counts[e]]
        if q is not None:
            dq = array(q)
            for j, e in enumerate(ids):
                for k, ix in enumerate(parents[e]):
                    if ix >= 0:
                        deltas[ix] = deltas.get(ix, 0) + dq[j, k]
    assert np.isfinite(writes).all() and np.isfinite(mean).all()
    return writes, mean, deltas
