"""Regression checks on the saved trajectories. No accelerator required."""

import unittest
import numpy as np
from report import ROOT, load, pairs


class ReplayTests(unittest.TestCase):
    def test_sigmoid_output_gate(self):
        import cpu_replay as c
        from topia.engine.numpy_ref import _silu

        self.assertEqual(c.cfg["output_gate_type"], "sigmoid")
        self.assertIs(c.Ref._run_deltanet.__globals__["_silu"], _silu)
        self.assertIs(c.delta.__globals__["_silu"], c.delta_activation)
        x = np.linspace(-2, 2, 8192, dtype="f").reshape(1, 1, 8192)
        np.testing.assert_allclose(
            c.delta_activation(x), x / (1 + np.exp(-x)), atol=1e-6
        )
        z = x.reshape(1, 2, 32, 128)
        np.testing.assert_allclose(
            c.delta_activation(z), 1 / (1 + np.exp(-z)), atol=1e-6
        )

    def test_single_step_real_weights(self):
        # At zero recurrent state, each value head outputs
        # beta * (q.k) * v before normalization and the sigmoid gate.
        import cpu_replay as c
        import geometry as g

        def w(k):
            return g.weight(12, "linear_attn." + k)

        ld = {
            k: w(k)
            for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
        }
        ld.update(
            conv1d_b=None,
            conv1d_w=w("conv1d").reshape(-1, 4),
            dn_norm=w("norm"),
            A_log=np.zeros(32, dtype="f"),
            dt_bias=np.zeros(32, dtype="f"),
        )
        x = np.random.default_rng(211).normal(size=(1, 1, 2048)).astype("f") * 0.2
        actual = c.delta(c.model, ld, x, None)
        h = (x @ ld["in_proj_qkv"].T) * ld["conv1d_w"][:, -1]
        q, k, v = np.split(h * g.sig(h), [2048, 4096], axis=-1)

        def unit(a):
            a = a.reshape(16, 128)
            return a / np.sqrt((a * a).sum(1, keepdims=True) + 1e-6)

        dots = (unit(q) * unit(k)).sum(1).repeat(2) / np.sqrt(128.0)
        y = (
            v.reshape(32, 128)
            * (dots * g.sig(x @ ld["in_proj_b"].T).flatten())[:, None]
        )
        y = y / np.sqrt(np.mean(y * y, axis=1, keepdims=True) + 1e-6) * ld["dn_norm"]
        expected = (y.reshape(1, 1, -1) * g.sig(x @ ld["in_proj_z"].T)) @ ld[
            "out_proj"
        ].T
        self.assertLess(
            np.linalg.norm(actual - expected) / np.linalg.norm(expected), 1e-4
        )

    def test_no_intervention_and_direct_path(self):
        d = load("pulse_to19")
        for k, item in d["rows"].items():
            a = item["reads"]["13"]
            # The direct mixer is run at length one. The full mixer uses
            # a different batch shape and BF16 reductions can round differently.
            np.testing.assert_allclose(a["read"], a["direct"], rtol=1e-4, atol=1e-7)
            if k in ("high", "low", "random", "static"):
                np.testing.assert_allclose(item["write"], 0.25, atol=0.001)
            if k in ("identity", "base"):
                self.assertFalse(
                    any(np.any(v["later_residual"]) for v in item["reads"].values())
                )

    def test_locked_counterfactuals(self):
        for transfer, n in [(False, 10), (True, 4)]:
            switch, normal, locked = pairs(transfer)
            self.assertEqual(switch.shape, (8, n))
            self.assertTrue(switch.any() and not switch.all())
            self.assertTrue(np.all(np.isfinite(normal + locked)))

    def test_lock_retains_only_ids(self):
        from unittest.mock import patch
        import cpu_replay as c

        rng = np.random.default_rng(47)
        x = rng.normal(size=(7, 32))
        with (
            patch.object(c, "weight", return_value=np.eye(32)),
            patch.object(c, "lengths", [1, 1], create=True),
        ):
            natural, weights = c.router(13, x)
            fixed, changed = c.router(13, x, 1)
            np.testing.assert_array_equal(fixed[:3], natural[:3])
            np.testing.assert_array_equal(fixed[3:], np.tile(natural[1:3], (2, 1)))
            np.testing.assert_allclose(changed.sum(1), 1)
            self.assertFalse(np.allclose(weights[3:], changed[3:]))
            logits = np.take_along_axis(x, fixed, 1)
            np.testing.assert_allclose(
                changed, np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            )

    def test_stream_conservation(self):
        d = load("matched_to15")
        vals = dict(zip(d["arms"], np.array(d["injection"])))
        np.testing.assert_allclose(
            sum(vals[f"remove{i}"] ** 2 for i in range(4)), 1, atol=1e-5
        )
        for i in range(4):
            np.testing.assert_allclose(
                vals[f"only{i}"] ** 2 + vals[f"remove{i}"] ** 2, 1, atol=1e-5
            )

    def test_different_batch_sizes(self):
        short = load("matched_to15")
        long = load("cpu_to19")
        for arm in set(short["arms"]) & set(long["arms"]):
            for key in ("13", "14", "15"):

                def residual(d):
                    return d["layers"][key]["residual"][d["arms"].index(arm)]

                np.testing.assert_allclose(residual(short), residual(long), atol=1e-5)

    def test_census(self):
        d = load("census")
        self.assertGreaterEqual(d["unique"], max(d["distinct_by_domain"]))
        self.assertLessEqual(d["unique"], d["experts"] * 512)
        for k in ["count", "absolute"]:
            self.assertGreaterEqual(d[k]["hindsight"], 40 / 512)
            self.assertLessEqual(d[k]["hindsight"], 1)
        events = d["count"]["hindsight"] * d["positions"] * d["selected_per_position"]
        self.assertAlmostEqual(events, round(events))

    def test_marginal_expert_intervention(self):
        d = load("factorial_to39")
        route = d["L31"]
        for i, arm in enumerate(d["arms"]):
            natural = route["top9"][i]
            used = set(route["used"][i])
            if i < len(d["arms"]) - 4:
                self.assertEqual(used, set(natural[:8]))
                continue
            original = d["arms"].index("base" if arm.startswith("clean") else "remove3")
            for layer in range(13, 31):
                row = d["layers"][str(layer)]
                np.testing.assert_allclose(
                    row["residual"][i], row["residual"][original], atol=1e-6
                )
            self.assertEqual(set(natural[7:]), {15, 22})
            self.assertEqual(used, set(natural[:7]) | {int(arm[-2:])})
            np.testing.assert_allclose(
                route["logits"][i], route["logits"][original], atol=1e-5
            )

    def test_cpu_cache(self):
        for path in ROOT.glob("L12_*to*.json"):
            if "pulse" in path.name:
                continue
            import json

            d = json.loads(path.read_text())
            self.assertEqual(d["output_gate"], "sigmoid")
            self.assertEqual(d["source_sha"], load("pulse_to19")["prefix_sha"])
            if "parity" in d:
                self.assertLess(max(d["parity"].values()), 1e-4)
            for values in d["layers"].values():
                for key, value in values.items():
                    self.assertLessEqual(max(value[1]), 1e-4, key)
            if "head" in d:
                kl = np.array(d["head"]["kl"])
                self.assertGreaterEqual(kl.min(), -1e-5)
                np.testing.assert_array_equal(d["head"]["top"][0], d["head"]["top"][1])


if __name__ == "__main__":
    unittest.main()
