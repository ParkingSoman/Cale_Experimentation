import unittest
import numpy as np
from rung_family import discover, transfer, G, OUT


class Family(unittest.TestCase):
    def test_after_broadcast(self):
        rng = np.random.default_rng(1812)
        a = rng.normal(size=(80, 4))
        k = rng.normal(size=(80, 7))
        k[:30] = 0
        y = k[:, 1:4] - k[:, 3:6]
        w = np.r_[np.ones(6), 0.0]
        b, once, twice = transfer(a, k, y, w)
        g = k.T @ k + np.diag(w)
        np.testing.assert_allclose(g @ (once - twice), k.T @ (a @ b), atol=1e-10)
        np.testing.assert_allclose(k[:, -1] @ (y - a @ b - k @ twice), 0, atol=1e-10)
        self.assertLess(np.min(twice), 0)
        self.assertGreater(np.max(twice), 0)

        def error(c):
            return np.sum((y - a @ b - k @ c) ** 2) + np.sum(c**2 * w[:, None])

        self.assertLess(error(twice), error(once))

    def test_real_graph(self):
        mask = np.load(OUT / "per-route.npz")["drop"]
        plan, read = discover(mask)
        i, e, _ = plan["child"]
        p, k, _ = plan["parent"]
        with np.load(G / "graph.npz") as f:
            opener = f["opener"]
            parent = opener[i - 1, e]
            self.assertEqual(list(f["index"][parent]), [4, p, k])
            child = np.where((f["index"] == [4, i, e]).all(1))[0].item()
            self.assertTrue(mask[i, e].any() and not mask[i, e].all())
            for j, r, *_ in plan["peers"]:
                self.assertEqual(opener[j - 1, r], parent)
                self.assertTrue((~mask[j, r]).any())
                self.assertLess(j, np.nonzero(read)[0].min())
            self.assertTrue(any(j != i for j, *_ in plan["peers"]))
            for j, k, t in plan["listeners"]:
                self.assertGreater(j, i)
                self.assertEqual(f["opener" if t > 0 else "veto"][j - 1, k], child)
                self.assertTrue(k == 256 or not mask[j, k].all())


if __name__ == "__main__":
    unittest.main()
