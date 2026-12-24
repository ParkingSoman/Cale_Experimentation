import unittest
import numpy as np
from geometry import hc, HERE


class Derivatives(unittest.TestCase):
    def test_oblique_projection(self):
        from translation import coordinates

        rng = np.random.default_rng(6)
        w = rng.normal(size=(32, 90))
        j = rng.normal(size=(56, 32))
        c = w @ w.T
        e, d, vals = coordinates(c, j, 8)
        p = d @ e.T
        np.testing.assert_allclose(p @ p, p, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(j @ (w - p @ w)) ** 2, vals[8:].sum())
        # The weighted optimum cannot lose to either separate PCA.
        for x in [c, j.T @ j]:
            u = np.linalg.eigh(x)[1][:, -8:]
            self.assertLess(
                np.linalg.norm(j @ (w - p @ w)), np.linalg.norm(j @ (w - u @ u.T @ w))
            )

    def test_raw_reader_vjp(self):
        import geometry as g

        rng = np.random.default_rng(12)
        h = rng.normal(size=(2, 4, 2048))
        cot = rng.normal(size=(2, 2048))
        perturb = rng.normal(size=h.shape)
        gain = 1 + g.weight(13, "attn_hyper_connection.hc_norm").reshape(4, -1)
        down = g.weight(13, "attn_hyper_connection.input_mix_weight_down")
        up = g.weight(13, "attn_hyper_connection.input_mix_weight_up")

        def fun(x):
            return hc(x, gain, down, up, cot)[0]

        eps = 1e-5
        num = ((fun(h + eps * perturb) - fun(h - eps * perturb)) * cot).sum(1) / (
            2 * eps
        )
        grad = g.reader(13, "attn", h, cot)
        np.testing.assert_allclose(num, (grad * perturb).sum((1, 2)), rtol=1e-6)

    def test_four_stream_vjp(self):
        rng = np.random.default_rng(370)
        h = rng.normal(size=(7, 4, 24))
        gain = 1 + rng.normal(size=(4, 24))
        down = rng.normal(size=(8, 96)) * 0.3
        up = rng.normal(size=(96, 8)) * 0.2
        c = rng.normal(size=(7, 24))
        t = rng.normal(size=(7, 1, 24)) * rng.uniform(0, 2, (7, 4, 1))

        def fun(x):
            return hc(x, gain, down, up, c)

        _, grad = fun(h)
        eps = 1e-5
        finite = ((fun(h + t * eps)[0] - fun(h - t * eps)[0]) * c).sum(1) / (2 * eps)
        np.testing.assert_allclose(finite, (grad * t).sum((1, 2)), rtol=1e-7, atol=1e-8)

    def test_fold_changes_coordinates(self):
        rng = np.random.default_rng(917)
        x = rng.normal(size=(8, 512))
        w = rng.normal(size=(512, 256))
        q = np.linalg.qr(rng.normal(size=(256, 32)))[0]
        np.testing.assert_allclose((x @ (w @ q)) @ q.T, (x @ w) @ q @ q.T, atol=1e-12)

    def test_basis(self):
        path = HERE / "cache/basis12.npz"
        if not path.exists():
            self.skipTest("Run geometry.py first")
        q = np.load(path)
        for v in q.values():
            np.testing.assert_allclose(v.T @ v, np.eye(128), atol=1e-5)
        np.testing.assert_allclose(q["high"].T @ q["low"], 0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
