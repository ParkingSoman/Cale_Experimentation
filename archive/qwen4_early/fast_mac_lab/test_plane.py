"""Regression tests for the exploratory export and the four-cell evaluation."""

from collections import Counter
import json
import os
import unittest

import numpy as np

from eval_kant import forward
from eval_plane import measure
from export_kant import dual
from export_plane import bases
from plane_runtime import ROOT, load, tokenizer, trace
from plane_tasks import suite


class PlaneTests(unittest.TestCase):
    def test_readout_ceiling(self):
        from inspect_plane import best_count

        points = [[1, 1], [1, -1], [-1, 1], [-1, -1]]
        self.assertEqual(best_count(points, [True, True, False, False]), 4)
        # Each antipodal pair has a shared label. Without a bias any
        # separating line through the origin gets at most one per pair.
        self.assertEqual(best_count(points, [True, False, False, True]), 2)
        self.assertEqual(best_count([[0, 0], [1, 0], [1, 0]], [True, True, False]), 1)

    def test_oblique_basis(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=(40, 16, 2))
        v[:, :, 1] += v[:, :, 0] * 0.5
        d = dual(v)
        np.testing.assert_allclose(
            d @ v, np.broadcast_to(np.eye(2), (40, 2, 2)), atol=1e-6
        )
        w = rng.normal(size=(16, 16))
        z = rng.normal(size=(2, 1))
        np.testing.assert_allclose((d @ w @ v) @ z, d @ (w @ (v @ z)), atol=1e-6)
        v[5, :, 0] = v[5, :, 1]
        with self.assertRaises(ValueError):
            dual(v)

    def test_frozen_cells(self):
        rows = suite()
        self.assertEqual(len(rows), len(set(it.text for it in rows)))
        for group, n in [
            ("pilot", 16),
            ("test", 128),
            ("negation", 32),
            ("contradiction", 32),
        ]:
            batch = [it for it in rows if it.group == group]
            self.assertEqual(len(batch), n)
            self.assertEqual(sum(it.gold for it in batch), n // 2)
            if group in ("pilot", "test"):
                self.assertEqual(len(set(it.subject for it in batch)), n // 4)
                self.assertEqual(
                    set(Counter(it.cell for it in batch).values()), {n // 4}
                )
                for it in batch:
                    self.assertEqual(
                        it.gold, it.cell in ("same_right", "opposite_wrong")
                    )
                truth = np.array([[it.gold, not it.gold] for it in batch], float)
                path = np.zeros((n, 41, 2))
                self.assertEqual(
                    measure(batch, truth, path)["perfect_quartets"], n // 4
                )
                self.assertEqual(measure(batch, truth * 0, path)["correct"], 0)
                self.assertEqual(measure(batch, truth[:, ::-1], path)["correct"], 0)
        self.assertFalse(
            {it.subject for it in rows if it.group == "pilot"}
            & {it.subject for it in rows if it.group == "test"}
        )

    @unittest.skipUnless(
        (ROOT / "direct/test.npz").exists(), "requires evaluated export"
    )
    def test_controls_and_saved_runs(self):
        from safetensors import safe_open
        from eval_plane import ARMS

        _, arms = bases()

        def gram(v):
            return v.transpose(0, 2, 1) @ v

        for key in ("random_0", "random_1"):
            np.testing.assert_allclose(gram(arms["plane"]), gram(arms[key]), atol=4e-6)
        base = ROOT / "direct"
        for group in ("pilot", "test", "negation", "contradiction"):
            rows = [it for it in suite() if it.group == group]
            result = json.loads((base / f"{group}.json").read_text())
            with np.load(base / f"{group}.npz") as db:
                for arm, (name, drop) in ARMS.items():
                    scores = db[arm + "_scores"]
                    path = db[arm + "_path"]
                    self.assertEqual(path.shape, (len(rows), 41, 2))
                    if drop is not None:
                        self.assertTrue((path[:, :, drop] == 0).all())
                    with safe_open(
                        str(ROOT / f"{name}.safetensors"), framework="numpy"
                    ) as weights:
                        head = weights.get_tensor("answer")
                        self.assertEqual(
                            weights.get_slice("embedding").get_shape(), [248320, 2]
                        )
                        for i in range(40):
                            self.assertEqual(
                                weights.get_slice(f"{i}.gu").get_shape(), [256, 1024, 2]
                            )
                            self.assertEqual(
                                weights.get_slice(f"{i}.dn").get_shape(), [256, 2, 512]
                            )
                    np.testing.assert_allclose(
                        scores, path[:, -1].astype(float) @ head.T, atol=1e-8
                    )
                    self.assertEqual(
                        measure(rows, scores, path)["correct"], result[arm]["correct"]
                    )

    @unittest.skipUnless(
        os.environ.get("KANT_METAL_TEST") == "1"
        and (ROOT / "plane.safetensors").exists(),
        "requires Metal and exported weights",
    )
    def test_interactive(self):
        model, tok = load(), tokenizer()
        prompts = [it.text for it in suite()[:4]]
        traces = [trace(model, tok, p) for p in prompts]
        ids = [t["ids"] for t in traces]
        scores, paths = forward(model, ids, trace_tokens=True)
        for i, t in enumerate(traces):
            states = np.array(t["states"])
            self.assertEqual(states.shape, (len(ids[i]), 41, 2))
            self.assertTrue(np.isfinite(states).all())
            np.testing.assert_array_equal(
                states[:, 0], np.array(model["embedding"])[ids[i]]
            )
            np.testing.assert_array_equal(
                states[-1, -1] @ np.array(model["answer"]).T, t["scores"]
            )
            self.assertEqual(np.argmax(scores[i]), np.argmax(t["scores"]))
            self.assertTrue((paths[i, :, : paths.shape[2] - len(ids[i])] == 0).all())
        np.testing.assert_array_equal(scores, forward(model, ids)[0])


if __name__ == "__main__":
    unittest.main()
