import unittest
import numpy as np
import rung_math as r


class Checks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(77)

    def test_depth(self):
        p = [
            np.ones((2, 1)),
            r.shares([[1, -1, 2], [0, 0, 2]]),
            r.shares([[1, 0, 0, 0, 1]]),
        ]
        d, v = r.forward_reverse(p)
        np.testing.assert_allclose(d, [0, 1, 1, 1.75, 2, 2])
        np.testing.assert_allclose(v, [6, 1.25, 3, 1, 1.5, 1])
        with self.assertRaises(ValueError):
            r.shares([[0, 0]])

    def test_branch(self):
        p = np.zeros((7, 7))
        p[1, 0] = p[2, 1] = p[4, 2] = 1
        p[3, :2] = [0.6, 0.4]
        p[5, [2, 3, 4]] = [0.1, 0.2, 0.7]
        p[6, 5] = 1
        live, up, down, cross = r.boundary(p, np.array([0, 0, 1, 1, 1, 0, 0], bool))
        np.testing.assert_allclose(cross[2], [0.12, 0.88, 0, 0])
        self.assertTrue((cross[3] == 0).all())
        self.assertEqual(down[2, 0], 0.1)

    def test_order(self):
        x = self.rng.normal(size=(80, 12))
        x[:, 3] = x[:, 2]
        w = self.rng.normal(size=(12, 14))
        v = self.rng.uniform(1, 15, size=12)
        g = x.T @ x
        runs = r.orders(g[None], (w @ w.T)[None], v[None])
        lam = g.trace() / len(v)
        for rule, (ids, prices) in runs.items():
            live = list(range(len(v)))
            y = w.copy()
            for j, c in zip(ids[0], prices[0]):
                scores = {}
                for i in live:
                    k = [t for t in live if t != i]
                    a = x[:, k]
                    f = np.linalg.solve(a.T @ a + lam * np.eye(len(k)), a.T @ x[:, i])
                    err = np.linalg.norm(x[:, i] - a @ f) ** 2 + lam * (f @ f)
                    scores[i] = err * (y[i] @ y[i]) * (v[i] if rule == "guided" else 1)
                    if i == j:
                        change = k, f
                self.assertEqual(j, min(scores, key=scores.get))
                np.testing.assert_allclose(scores[j], c, rtol=1e-9)
                k, f = change
                y[k] += f[:, None] * y[j]
                live.remove(j)

    def test_solve(self):
        rng = self.rng
        n = 57
        rows = np.arange(0, n, 3)
        w = rng.uniform(0.1, 0.5, len(rows))
        p = rng.normal(size=(n, 4))
        p[:, 3] = p[:, 1]
        x = rng.normal(size=(len(rows), 8))
        y = rng.normal(size=(len(rows), 13))
        q, b, m, info = r.joint(x, y, w, p, rows, n, atol=1e-11)
        b0, m0 = r.sibling(x, y - p[rows] @ q / w[:, None], w)
        np.testing.assert_allclose(b0, b, atol=1e-10)
        np.testing.assert_allclose(m0, m, atol=1e-10)
        p[rows] = 0
        q, *_ = r.joint(x, y, w, p, rows, n)
        np.testing.assert_allclose(q, 0, atol=1e-9)
        b, m = r.sibling(x, np.ones_like(y), w)
        np.testing.assert_allclose(x @ b + m, 1, atol=1e-10)

    def test_reader(self):
        rng = self.rng
        n, k, d, h = 21, 4, 13, 5
        u = rng.normal(size=(n, k))
        y = rng.normal(size=(n, d))
        j = rng.normal(size=(n, h, d))
        gain = np.sum(j * j) / n / d
        a = lambda x: np.einsum("nhd,nd->nh", j, x)
        at = lambda x: np.einsum("nhd,nh->nd", j, x)
        z, _ = r.endpoint(u, y, (a, at, gain), atol=1e-12)
        design = np.einsum("nk,nhd->nhkd", u, j).reshape(n * h, k * d)
        lam = gain * np.sum(u * u) / k
        exact = np.linalg.solve(
            design.T @ design + lam * np.eye(k * d), design.T @ a(y).ravel()
        )
        np.testing.assert_allclose(z.ravel(), exact, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
