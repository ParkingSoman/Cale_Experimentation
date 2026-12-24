"""Check batched production solves against the CPU reference on uneven routes."""

import numpy as np
import mlx.core as mx
from rung_math import joint, sibling
from rung_fold import simultaneous
from tree_run import worker


def check(tol=2e-5):
    errors = []

    def compare(actual, expected, atol):
        err = np.linalg.norm(actual - expected) / max(1e-8, np.linalg.norm(expected))
        errors.append(float(err))
        if tol == 2e-5:
            np.testing.assert_allclose(actual, expected, atol=atol)
        else:
            assert err < tol, err

    rng = np.random.default_rng(301)
    e, n, width, d = 4, 50, 8, 13
    x = rng.normal(size=(e, n, width)).astype("f")
    down = rng.normal(size=(e, width, d)).astype("f")
    w = rng.uniform(0.01, 0.6, size=(e, n, 1)).astype("f")
    p = rng.normal(size=(e, 3 * n, 2)).astype("f")
    drop = np.arange(width)[None, :] < np.array([0, 2, 7, 8])[:, None]
    for use in (False, True):
        extra = [mx.array(p[:, :n]), mx.array(p.transpose(0, 2, 1) @ p)] if use else []
        a, b, q = simultaneous(
            mx.array(x), mx.array(w), mx.array(down), drop, *extra, legacy=True
        )
        for j in range(e):
            keep = ~drop[j]
            live = x[j][:, keep]
            y = x[j][:, ~keep] @ down[j, ~keep]
            if use:
                delta, fit, bias, stat = joint(
                    live, y, w[j], p[j], np.arange(n), 3 * n, atol=1e-9
                )
                compare(np.asarray(q[j]), delta, atol=2e-5)
            else:
                fit, bias = sibling(live, y, w[j])
            compare(np.asarray(a[j, : keep.sum()]), down[j, keep] + fit, atol=2e-5)
            compare(np.asarray(b[j]), bias, atol=2e-5)
    # Corrected deployment shares the original 512-column penalty.
    a, b, _ = simultaneous(mx.array(x), mx.array(w), mx.array(down), drop)
    for j in range(e):
        keep = ~drop[j]
        avg = np.average(
            x[j].astype(float), axis=0, weights=w[j, :, 0].astype(float) ** 2
        )
        z = (x[j] - avg) * w[j]
        y = z[:, ~keep] @ down[j, ~keep]
        live = z[:, keep]
        ridge = np.sum(z**2) / width
        fit = np.linalg.solve(live.T @ live + ridge * np.eye(keep.sum()), live.T @ y)
        compare(np.asarray(a[j, : keep.sum()]), down[j, keep] + fit, atol=2e-5)
        compare(
            np.asarray(b[j]), avg[~keep] @ down[j, ~keep] - avg[keep] @ fit, atol=2e-5
        )
    print(
        "max relative error across empty, intact and unequal-width families",
        max(errors),
    )


if __name__ == "__main__":
    with worker():
        with mx.stream(mx.cpu):
            check()
        check(0.005)
