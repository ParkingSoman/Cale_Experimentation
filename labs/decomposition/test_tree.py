"""Engineering tests only. No synthetic arrays are used to claim empirical recovery."""

import unittest
import numpy as np
from tree_math import relationships, act, collapse, broadcast, norm
from tree_run import repeated, repeated_exchange


class TreeTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.g, self.u, self.p, self.b, self.w = [
            r.standard_normal(s)
            for s in [(80, 16), (80, 16), (80, 10), (16, 10), (16, 7)]
        ]
        self.r = np.linspace(0.02, 0.5, 80)
        self.a = relationships(self.g, self.u, self.r, self.p, self.b)

    def test_rescale(self):
        c = np.geomspace(0.3, 3, 16)
        a = relationships(self.g, self.u * c, self.r, self.p, self.b)
        i, w, _ = collapse(self.a, self.w, 8)
        j, v, _ = collapse(a, self.w / c[:, None], 8)
        np.testing.assert_array_equal(i, j)
        np.testing.assert_allclose(w, v * c[j, None])

    def test_permute(self):
        p = np.arange(16)[::-1]
        a = relationships(self.g[:, p], self.u[:, p], self.r, self.p, self.b[p])
        i, w, _ = collapse(self.a, self.w, 8)
        j, v, _ = collapse(a, self.w[p], 8)
        np.testing.assert_array_equal(i, p[j][::-1])
        np.testing.assert_allclose(w, v[::-1])

    def test_signed_residual(self):
        i = np.arange(9)
        a = act(self.g, self.u) * self.r[:, None]
        w, dp, b = broadcast(self.a, i, a, self.p, self.w)
        # Check residual normal equations AFTER parent transfer.
        target = a @ self.w - self.p @ dp
        z = a[:, i] / norm(a[:, i], 0)
        np.testing.assert_allclose(
            z.T @ (target - a[:, i] @ w),
            0.15 * (w - self.w[i]) * norm(a[:, i], 0)[:, None],
            atol=1e-9,
        )

    def test_missing_parent(self):
        a = relationships(self.g, self.u, self.r, self.p, self.b * 0)
        self.assertEqual(a.rivals.sum(), 0)
        self.assertEqual(a.family.sum(), 0)
        i, w, _ = collapse(a, self.w, 16)
        np.testing.assert_array_equal(w, self.w)

    def test_cycle(self):
        self.assertTrue(repeated([1, 4, 2, 6] * 128))
        self.assertFalse(repeated(list(range(512))))

    def test_exchange(self):
        steps = [dict(prompt_ids=[2] + [3, 4] * n, gen_ids=[3]) for n in range(3)]
        self.assertTrue(repeated_exchange(steps, [2] + [3, 4] * 3))
        self.assertFalse(repeated_exchange(steps, [2] + [3, 4] * 2 + [3, 5]))
        self.assertFalse(repeated_exchange(steps, [2] + [3, 4] * 2))


if __name__ == "__main__":
    unittest.main()
