import unittest
import torch
import types
import numpy as np
import bands
from test_atlas import miniature
from lens_check import impact
from cases import BANDS


class Tests(unittest.TestCase):
    def test_patching(self):
        torch.set_num_threads(1)
        engine = miniature()
        ids = torch.tensor([[1, 3, 4], [3, 2, 0]])
        mask = ids.ne(0).long()
        layers = (0, 1)
        h = bands.Patch(engine, layers, 0.0)
        ref = h.trace(engine, ids, mask)
        self.assertTrue(h.assert_verified())
        trial = bands.Patch(engine, layers)
        after = trial.trace(engine, ids, mask)
        self.assertTrue(trial.assert_verified())
        delta = bands.distance(ref, after)
        self.assertTrue(
            all(v[0] == 0 and v[1] > 0 for v in delta["pre_layer_relative"])
        )
        patch = bands.Patch(engine, layers, patch={0: h.store[0]})
        restore = bands.Patch(engine, [1])
        self.assertTrue(
            torch.equal(
                patch.trace(engine, ids, mask)[0], restore.trace(engine, ids, mask)[0]
            )
        )
        self.assertEqual(patch.assert_verified()["L00.moe.out"]["delta_l2"], 0)
        direction = bands.Patch(
            engine, layers, basis={i: torch.eye(engine.D)[:, :1] for i in layers}
        )
        direction.trace(engine, ids, mask)
        self.assertTrue(direction.assert_verified())

    def test_restore_exception(self):
        w = torch.randn(2, 8, 4, dtype=torch.bfloat16)
        b = w.clone()
        engine = types.SimpleNamespace(moe_bf16=[types.SimpleNamespace(down_proj=w)])
        with self.assertRaisesRegex(ValueError, "abort"):
            with bands.narrow(engine, [0], {0: np.tile(np.arange(4), (2, 1))}, 2):
                self.assertEqual(w[:, :, 2:].count_nonzero(), 0)
                raise ValueError("abort")
        self.assertTrue(torch.equal(b.view(torch.uint8), w.view(torch.uint8)))

    def test_interaction(self):
        self.assertEqual(
            bands.contrasts(
                {
                    k: {"x": v}
                    for k, v in zip(("base", "early", "middle", "joint"), (10, 8, 7, 2))
                }
            )["x"],
            -3,
        )

    def test_exclusion(self):
        original = {
            k: dict(domain="logic", ok=True, stop="eos") for k in ("rava", "nilo")
        }
        trial = dict(original, rava=dict(domain="logic", ok=False, stop="eos"))
        self.assertEqual(bands.comparisons(original, trial)["overall"]["losses"], 0)
        self.assertEqual(
            bands.comparisons(original, trial, True)["overall"]["losses"], 1
        )

    def test_floor(self):
        bad = {"a": dict(domain="logic", ok=False, stop="cap_hit")}
        self.assertFalse(bands.comparisons(bad, bad)["development_only_pass"])
        good = {"a": dict(domain="logic", ok=True, stop="eos")}
        self.assertTrue(bands.comparisons(good, good)["development_only_pass"])
        rows = [
            dict(
                band=k,
                parent=p,
                width=w,
                projection_params=w,
                kind="budget",
                paired={"development_only_pass": w >= t},
            )
            for k in BANDS
            for p, t in [("stabilized", 384), ("purified", 64)]
            for w in [0, 32, 64, 128, 256, 384, 512]
        ]
        self.assertEqual(
            bands.frontier(rows)["early"], {"stabilized": 384, "purified": 64}
        )
        with self.assertRaises(ValueError):
            bands.frontier(rows[1:])

    def test_lens(self):
        x = torch.eye(3)
        self.assertAlmostEqual(impact(x, x[:, :1], x)["relative_gain"], 1.0)
