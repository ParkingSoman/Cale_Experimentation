"""Small signed parent solve after the actual ridge response of the surviving siblings."""

import numpy as np
from scipy.linalg import solve


def residualize(x, target, history, routed, anchor):
    # One factorization for both the child and all proposed parent columns.
    # Sparse sibling inputs are identically zero on the off-route complement.
    on = np.vstack((history[:, anchor].T, history[:, routed].T))
    y = np.column_stack((target, on))
    a = solve(
        x.T @ x + np.eye(x.shape[1]) * 0.15, x.T @ y, assume_a="pos", check_finite=False
    )
    res = y - x @ a
    hist = history.copy()
    hist[:, routed] = 0
    off = hist @ hist.T
    return res, a, off


def gram(res, off, prior=True):
    y = res if prior else res[512:]
    r, v = y[:, 0], y[:, 1:]
    return v.T @ v + off, v.T @ r


def optimal(g, b):
    # Normalize first. Inactive or dependent parents get a minimum-norm
    # standardized solution instead of a huge arbitrary null-space component.
    scale = np.sqrt(np.maximum(g.diagonal(), 0.0))
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0)
    corr = g * inv[:, None] * inv[None, :]
    return np.linalg.lstsq(corr, b * inv, rcond=1e-10)[0] * inv


def best_scalar(g, b, c):
    denom = c @ g @ c
    return float(c @ b / denom) if denom > 0 else 0.0


def squared(res, off, c):
    r = res[:, 0] - res[:, 1:] @ c
    return float(r @ r + c @ off @ c)


def coactivation(history, rows, route, gate, rms, values, orientation):
    # Divide out the signed activation RMS in the discovery scores to
    # recover raw coupling. The full dictionary count cancels for ranking.
    weight = (gate > 0) * route
    weighted = history[:, rows].astype(float) @ (weight * rms)
    raw = np.divide(
        values,
        orientation,
        out=np.zeros_like(values, dtype=float),
        where=orientation != 0,
    )
    return weighted * raw / history.shape[1]


def check():
    rng = np.random.default_rng(20261217)
    n = 151
    active = rng.choice(n, size=24, replace=False)
    prior = np.arange(0, n, 4)
    for m in (0, 3, 48):
        a = rng.normal(size=(len(prior) + len(active), m))
        h = rng.normal(size=(4, n))
        h[2] = h[1]
        h[3] = 0
        t = rng.normal(size=len(a))
        y, fit, off = residualize(a, t, h, active, prior)
        g, b = gram(y, off)
        sol = optimal(g, b)
        # Full design with all inactive rows explicitly present.
        x = np.zeros((len(prior) + n, m))
        target = np.zeros(len(x))
        indices = np.r_[np.arange(len(prior)), len(prior) + active]
        x[indices] = a
        target[indices] = t
        p = h[:, np.r_[prior, np.arange(n)]].T
        full = np.column_stack([target, p])
        z = full - x @ np.linalg.solve(x.T @ x + 0.15 * np.eye(m), x.T @ full)
        ref = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=1e-10)[0]
        np.testing.assert_allclose(z[:, 1:] @ ref, z[:, 1:] @ sol, atol=1e-10)
        for c in (sol, rng.normal(size=4)):
            np.testing.assert_allclose(
                squared(y, off, c), np.sum((z[:, 0] - z[:, 1:] @ c) ** 2), rtol=1e-10
            )
    print("All four-parent solves and off-route scores match direct full designs.")


if __name__ == "__main__":
    check()
