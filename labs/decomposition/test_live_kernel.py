"""Compare the live kernel to fresh basis solves and explicit write transfer."""

import time
import unittest

import numpy as np

from tree_live_kernel import bounds, update


def direct(z, writes, live, parents):
    """Recompute every constrained sibling fit from its own design matrix."""
    n = len(live)
    lower = np.full(n, np.inf)
    actual = np.full(n, np.inf)
    coefficient = np.zeros((n, n))
    for j in np.flatnonzero(live):
        keep = np.flatnonzero(live & (np.arange(n) != j))
        a = z[:, keep]
        targets = np.column_stack([z[:, j], z[:, j] - parents[:, j]])
        fit = np.linalg.solve(a.T @ a + 0.15 * np.eye(len(keep)), a.T @ targets)
        coefficient[j, keep] = fit[:, 1]
        residual = np.linalg.norm(targets - a @ fit, axis=0)
        energy = writes[j] @ writes[j]
        actual[j] = residual[1] ** 2 * energy
        lower[j] = max(0.0, residual[0] - np.linalg.norm(parents[:, j])) ** 2 * energy
    return lower, actual, coefficient


class TestLiveKernel(unittest.TestCase):
    def test_all_removals(self):
        rng = np.random.default_rng(20261217)
        for n in (1, 7, 15, 32):
            z = rng.normal(size=(n + 19, n))
            z /= np.linalg.norm(z, axis=0)
            if n > 3:
                z[:, 1] = z[:, 2]  # regularization permits identical siblings
                z[:, 3] = 0
            d = rng.normal(size=(n, 17))
            h = np.ascontiguousarray(np.linalg.inv(z.T @ z + 0.15 * np.eye(n)))
            w = np.ascontiguousarray(d @ d.T, dtype=np.float32)
            live = np.ones(n, bool)
            for step in range(n):
                parents = rng.normal(size=z.shape) * 0.02
                parents[:, ::2] = 0
                penalty = np.linalg.norm(parents, axis=0)
                expected, actual, fit = direct(z, d, live, parents)
                before = bounds(h, w, live, penalty)
                np.testing.assert_allclose(before, expected, rtol=2e-6, atol=1e-10)
                self.assertTrue(np.all(before <= actual * (1.0 + 2e-6) + 1e-10))
                j = np.argmin(actual)
                if step % 2:
                    j = rng.choice(np.flatnonzero(live))
                d += fit[j, :, None] * d[j]
                d[j] = 0
                after = update(h, w, live, penalty, j, fit[j])
                self.assertFalse(live[j])
                self.assertTrue(np.isposinf(after[~live]).all())
                keep = np.flatnonzero(live)
                precision = np.zeros_like(h)
                a = z[:, keep]
                precision[np.ix_(keep, keep)] = np.linalg.inv(
                    a.T @ a + 0.15 * np.eye(len(keep))
                )
                np.testing.assert_allclose(h, precision, rtol=1e-11, atol=2e-13)
                np.testing.assert_allclose(w, d @ d.T, rtol=1e-5, atol=3e-6)
                np.testing.assert_allclose(
                    after, bounds(h, w, live, penalty), atol=1e-12
                )
                np.testing.assert_allclose(
                    after, direct(z, d, live, parents)[0], rtol=2e-6, atol=1e-10
                )

    def test_stale_excluded_entries(self):
        h = np.eye(5)
        w = np.eye(5, dtype=np.float32)
        live = np.array([False, True, True, False, True])
        h[~live, :] = h[:, ~live] = 19.0
        w[~live, :] = w[:, ~live] = 19.0
        penalty = np.zeros(5)
        np.testing.assert_allclose(bounds(h, w, live, penalty)[live], 0.85)
        after = update(h, w, live, penalty, 2, np.zeros(5))
        np.testing.assert_allclose(after[live], 0.85)
        self.assertTrue(np.isposinf(after[~live]).all())
        for arr in (h, w):
            self.assertFalse(arr[~live, :].any() or arr[:, ~live].any())

    def test_fail_before_mutation(self):
        h = np.eye(4)
        w = np.eye(4, dtype=np.float32)
        live = np.ones(4, bool)
        p = np.zeros(4)
        for invalid in (-1, 4):
            with self.assertRaises(ValueError):
                update(h, w, live, p, invalid, np.zeros(4))
        with self.assertRaises(ValueError):
            update(h, w, live, p, 0, h[0])
        with self.assertRaises(ValueError):
            update(h, w, live, p, 0, np.zeros(4, dtype=np.float32))
        with self.assertRaises(ValueError):
            update(h.T, w, live, p, 0, np.zeros(4))
        self.assertTrue(live.all())
        update(h, w, live, p, 0, np.zeros(4))
        with self.assertRaises(ValueError):
            update(h, w, live, p, 0, np.zeros(4))


def benchmark():
    rng = np.random.default_rng(73)
    n = 512
    z = rng.normal(size=(n, n)) / np.sqrt(n)
    h = np.ascontiguousarray(np.linalg.inv(z.T @ z + 0.15 * np.eye(n)))
    d = rng.normal(size=(n, 64))
    w = np.asarray(d @ d.T, dtype=np.float32)
    live = np.ones(n, bool)
    p = rng.uniform(0, 0.05, size=n)
    elapsed = []
    chosen = np.argmin(bounds(h, w, live, p))
    for _ in range(n):
        f = -h[chosen] / h[chosen, chosen]
        f[chosen] = 0
        start = time.perf_counter_ns()
        current = update(h, w, live, p, chosen, f)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        chosen = np.argmin(current)
    print("512 decisions, milliseconds per kernel call including Python", flush=True)
    print(
        "mean",
        np.mean(elapsed),
        "first 64 mean",
        np.mean(elapsed[:64]),
        "p95",
        np.percentile(elapsed, 95),
        flush=True,
    )


if __name__ == "__main__":
    if unittest.main(exit=False).result.wasSuccessful():
        benchmark()
    else:
        raise SystemExit(1)
