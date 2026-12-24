"""Continuous ancestry, reverse flow, and one bounded physical write correction.

All routines operate on arrays. No tokenizer, task, teacher labels, or prompt data.
"""

import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.sparse.linalg import LinearOperator, lsmr

HOME = Path(__file__).resolve().parent / "out/neuron_tree/rungs_v1"
BUDGETS = (25, 50, 75, 87.5, 96.875)
RULES = ("blind", "guided")


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def shares(push):
    w = np.abs(np.asarray(push, dtype=float))
    mass = w.sum(-1, keepdims=True)
    if not np.all(np.isfinite(mass)) or (mass <= 0).any():
        raise ValueError("Unobserved node cannot be assigned a parent")
    return w / mass


def forward_reverse(blocks, units=None):
    """Rows in each slab read the preceding prefix. Row zero is the embedding root."""
    n = 1 + sum(len(p) for p in blocks)
    depth = np.zeros(n)
    value = np.ones(n) if units is None else np.array(units, dtype=float, copy=True)
    total = value.sum()
    offset = 1
    for p in blocks:
        if p.ndim != 2 or p.shape[1] != offset or (p < 0).any():
            raise ValueError("Non-causal edges")
        np.testing.assert_allclose(p.sum(1, dtype=float), 1, atol=2e-6)
        end = offset + len(p)
        depth[offset:end] = 1 + p @ depth[:offset]
        offset = end
    for p in reversed(blocks):
        offset -= len(p)
        value[:offset] += p.T @ value[offset : offset + len(p)]
    np.testing.assert_allclose(value[0], total, rtol=1e-5)
    return depth, value


def boundary(p, removed):
    """Exact reference for a local family DAG. Stops each path at the first retained node."""
    if np.triu(p).any():
        raise ValueError("Noncausal family")
    dead = np.flatnonzero(removed)
    live = np.flatnonzero(~removed)
    direct = p[np.ix_(dead, live)]
    internal = p[np.ix_(dead, dead)]
    upstream = solve(
        np.eye(len(dead)) - internal, direct, lower=True, assume_a="lower triangular"
    )
    downstream = p[np.ix_(live, dead)]
    return live, upstream, downstream, downstream @ upstream


def orders(grams, writes, values):
    """Exact adaptive paths for both rules. Gram is centered and route-weighted."""
    from scipy.linalg import cho_factor, cho_solve

    size, n, _ = grams.shape
    if writes.shape != grams.shape or values.shape != (size, n):
        raise ValueError("Misaligned bank")
    lib = ct.CDLL(str(HOME / "order.dylib"))
    lib.rung_order.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 6
    lib.rung_order.restype = ct.c_int
    ridge = np.maximum(np.trace(grams, axis1=1, axis2=2, dtype=float) / n, 1e-20)
    eye = np.eye(n)
    h = np.stack(
        [
            cho_solve(cho_factor(g + l * eye), eye)
            for g, l in zip(grams, ridge, strict=True)
        ]
    )
    result = {}
    for rule, val in zip(RULES, (np.ones_like(values), values)):
        ids = np.empty((size, n), dtype="i")
        costs = np.empty((size, n), dtype="d")
        args = [
            np.array(a, order="C", dtype="d", copy=True)
            for a in (h, writes, ridge, val)
        ]
        code = lib.rung_order(n, size, *[a.ctypes.data for a in args + [ids, costs]])
        if code:
            raise ArithmeticError(f"Invalid conditional price {code}")
        result[rule] = (ids, costs)
    return result


def centered(x, y, w):
    """Route-conditional intercept. The router multiplies the output once at inference."""
    w = np.asarray(w, dtype=float).reshape(-1, 1)
    if w.shape[0] != len(x) or not w.any():
        raise ValueError("No observations")
    q = w * w / np.sum(w * w)
    mx = q.T @ x
    my = q.T @ y
    return (x - mx) * w, (y - my) * w, mx, my


def sibling(x, y, w):
    """Simultaneously replace all lost columns by surviving signed features and one mean."""
    if not len(x):
        raise ValueError("Missing branch observations")
    a, b, mx, my = centered(x, y, w)
    if x.shape[1] == 0:
        return np.empty((0, y.shape[1])), my[0]
    lam = max(float((a * a).sum()) / x.shape[1], 1e-20)
    if a.shape[0] < a.shape[1]:
        coef = a.T @ solve(a @ a.T + lam * np.eye(len(a)), b, assume_a="pos")
    else:
        coef = solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b, assume_a="pos")
    return coef, (my - mx @ coef)[0]


def joint(x, y, w, parents, rows, n, operator=None, *, atol=1e-5, maxiter=80):
    """Fit parent and sibling deltas jointly via the Schur complement.

    rows contains the firing positions of this expert. parents includes *every*
    position. A parent's false positives therefore remain in the loss. An optional
    reader operator acts on the complete [positions,write] residual at the boundary.
    """
    if len(rows) != len(x) or len(parents) != n or len(set(rows)) != len(rows):
        raise ValueError("Route shape mismatch")
    w = np.asarray(w, dtype=float).ravel()
    d = y.shape[1]
    target = np.zeros((n, d))
    target[rows] = y * w[:, None]
    # Residualize parent carriers and target against exactly the same sibling response.
    cols = np.column_stack((parents[rows] / w[:, None], y))
    fit, mu = sibling(x, cols, w)
    prediction = (x @ fit + mu) * w[:, None]
    r = target.copy()
    k = parents.shape[1]
    r[rows] -= prediction[:, k:]
    u = parents.astype(float).copy()
    u[rows] -= prediction[:, :k]
    q, info = endpoint(u, r, operator, atol=atol, maxiter=maxiter)
    # The response is linear, so this equals an independent final fit after subtraction.
    return q, fit[:, k:] - fit[:, :k] @ q, mu[k:] - mu[:k] @ q, info


def endpoint(u, r, operator=None, *, atol=1e-5, maxiter=80):
    """Regularized matrix-free solve. operator=(J,J_transpose,mean squared gain)."""
    d = r.shape[1]
    n = u.shape[1]
    if not n:
        return np.zeros((0, d)), {"status": 0, "steps": 0}
    j, jt, gain = (lambda a: a, lambda a: a, 1.0) if operator is None else operator
    b = j(r)

    def mv(a):
        return j(u @ a.reshape(n, d)).ravel()

    def rmv(a):
        return (u.T @ jt(a.reshape(b.shape))).ravel()

    lam = max(float((u * u).sum() / n * gain), 1e-20)
    op = LinearOperator((b.size, n * d), matvec=mv, rmatvec=rmv, dtype=float)
    res = lsmr(op, b.ravel(), damp=np.sqrt(lam), atol=atol, btol=atol, maxiter=maxiter)
    if res[1] not in (0, 1, 2, 4, 5) or not np.isfinite(res[0]).all():
        raise ArithmeticError(f"Endpoint solve failed {res[1:4]}")
    return res[0].reshape(n, d), dict(
        status=int(res[1]), steps=int(res[2]), gradient=float(res[4])
    )
