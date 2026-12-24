from types import SimpleNamespace
import unittest
import os
from unittest.mock import patch
import numpy as np

from head_capture import word_prefix
from head_fit import select, load
from head_groups import groups
from head_probe import regions, tap
from head_search import screen
from kant_pairs import KANT_AXES, build


class HeadTests(unittest.TestCase):
    def test_site_independent_of_question(self):
        for split in ["train", "dev", "test"]:
            pairs = build(split, 1)
            for left, right in zip(pairs[::2], pairs[1::2]):
                self.assertEqual(left.polarity, -right.polarity)
                for key in ("positive", "negative"):
                    body = getattr(left, key)
                    self.assertEqual(body, getattr(right, key))
                    prefix = word_prefix(left.axis, body)
                    self.assertTrue(
                        body.startswith(prefix) and 0 < len(prefix) < len(body)
                    )
                    if left.axis == KANT_AXES[0]:
                        self.assertTrue(
                            body[len(prefix) :].startswith(
                                " the state of " + body.split(".")[0][6:]
                            )
                        )

    def test_regions(self):
        rows = [
            ([7, 8, a, 6, 5, b, 4, 1, 0] + ([0] if b == 2 else []), 3)
            for b in (2, 3)
            for a in (8, 9)
        ]
        masks = regions(rows)
        self.assertTrue((sum(masks.values()) <= 1).all())
        for i, (ids, _) in enumerate(rows):
            self.assertEqual(
                np.flatnonzero(masks["evidence"][i]).tolist(), [2 + 10 - len(ids)]
            )
            self.assertTrue(masks["final"][i, -1])

    def test_directions(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((128, 2, 16)) * 0.01
        x[:, 0, 5] = 1
        x[:, 1, 10] = 1
        v, mask = select(x, [4, 2], 1)
        self.assertTrue(mask[0, 5] and mask[1, 10])
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
        g = groups(mask, [4, 2], 12)
        np.testing.assert_array_equal(g["random"].sum(1), mask.sum(1))
        self.assertFalse((mask & g["complement"]).any())
        np.testing.assert_allclose(select(-x, [4, 2], 1)[0], -v)
        with self.assertRaises(ValueError):
            load(KANT_AXES[0], "test", "word")

    def test_tap_cleanup(self):
        block = SimpleNamespace(num_v_heads=2, out_proj=lambda x: x * 2)
        layer = SimpleNamespace(linear_attn=block)
        eng = SimpleNamespace(layers=[layer])
        with self.assertRaises(ValueError):
            with tap(eng, lambda idx, z, n: z + n):
                self.assertEqual(block.out_proj(3), 10)
                raise ValueError
        self.assertEqual(block.out_proj(3), 6)

    def test_screen(self):
        dev = build("dev", 1)[:32]
        rows = list(range(64))

        def margins(eng, batch, pos, data, strength):
            v = np.array([dev[t // 2].polarity for t in batch])
            return {"plus": v.tolist(), "minus": (-v).tolist()}

        with patch("head_search.measure", side_effect=margins) as m:
            self.assertFalse(screen(None, dev, rows, rows, {}, 1, 0.5)["passed"])
            self.assertEqual(m.call_count, 1)
            result = screen(None, dev, rows, rows, {}, 1, 0.91)
            self.assertTrue(result["passed"])
            self.assertEqual(sorted(result["pairs"]), list(range(32)))
            self.assertEqual(m.call_count, 4)

    def test_schedule_follows_evidence(self):
        from tokenizers import Tokenizer
        from head_schedule import schedule_rows
        from kant_capture import HERE

        tok = Tokenizer.from_file(
            str(
                HERE.parent
                / "local_mac_lab/kit/tokenizer/tokenizer-compat/tokenizer.json"
            )
        )

        def encode(s, add_special_tokens=False):
            return tok.encode(s, add_special_tokens=add_special_tokens).ids

        eng = SimpleNamespace(tok=SimpleNamespace(encode=encode), encode_prompt=encode)
        for split in ("train", "dev", "test"):
            for axis in KANT_AXES:
                ps = [p for p in build(split, 1) if p.axis == axis]
                rows, slots = schedule_rows(eng, ps)
                for (ids, end), slot in zip(rows, slots):
                    self.assertEqual(len(set(slot)), len(slot))
                    self.assertTrue(0 <= min(slot) <= max(slot) < end)
                np.testing.assert_array_equal(
                    slots.reshape(-1, 4, slots.shape[-1])[:, :2],
                    slots.reshape(-1, 4, slots.shape[-1])[:, 2:],
                )

    @unittest.skipUnless(os.environ.get("KANT_METAL_TEST") == "1", "requires Metal")
    def test_upstream_isolation(self):
        import mlx.core as mx
        from head_inputs import steer

        def twice(x):
            return mx.concatenate([x, x], axis=-1)

        def linear(x):
            return x * 2

        layers = []
        for i in range(40):
            layers.append(
                SimpleNamespace(
                    linear_attn=None,
                    self_attn=SimpleNamespace(
                        q_proj=twice,
                        k_proj=linear,
                        v_proj=linear,
                        head_dim=2,
                        num_heads=1,
                    ),
                )
            )
        eng = SimpleNamespace(layers=layers)
        data = dict(
            v=np.tile(np.array([[1.0, 0.0]], dtype="f"), (40, 1)),
            relative=np.ones((40, 1), "f"),
            path=np.array("qk"),
        )
        a = mx.array([[[3.0, 4.0], [5.0, 6.0]]])
        with steer(eng, np.array([[0]]), data, 1.0, "plus"):
            for layer in layers:
                b = layer.self_attn
                np.testing.assert_array_equal(
                    np.asarray(b.q_proj(a)),
                    [[[8.0, 4.0, 3.0, 4.0], [5.0, 6.0, 5.0, 6.0]]],
                )
                np.testing.assert_array_equal(
                    np.asarray(b.k_proj(a)), [[[16.0, 8.0], [10.0, 12.0]]]
                )
                np.testing.assert_array_equal(
                    np.asarray(b.v_proj(a)), [[[6.0, 8.0], [10.0, 12.0]]]
                )
        np.testing.assert_array_equal(np.asarray(a), [[[3.0, 4.0], [5.0, 6.0]]])

    @unittest.skipUnless(os.environ.get("KANT_METAL_TEST") == "1", "requires Metal")
    def test_projected_donor_and_schedule(self):
        import mlx.core as mx
        from head_mediation import partial_swap
        from head_search import intervene

        blocks = [
            SimpleNamespace(num_v_heads=1, out_proj=lambda z: z) for _ in range(40)
        ]
        eng = SimpleNamespace(layers=[SimpleNamespace(linear_attn=b) for b in blocks])
        base = mx.array([[[1.0, 2.0], [3.0, 4.0]]])
        v = np.tile(np.array([[1.0, 0.0]], dtype="f"), (40, 1))
        data = dict(
            v=v,
            scale=np.tile(np.array([[2.0, -3.0]], dtype="f"), (40, 1)),
            center=np.zeros_like(v),
        )
        for arm, expected in [
            ("plus", [[[3.0, 2.0], [0.0, 4.0]]]),
            ("minus", [[[-1.0, 2.0], [6.0, 4.0]]]),
            ("remove", [[[0.0, 2.0], [0.0, 4.0]]]),
            ("restore", [[[1.0, 2.0], [3.0, 4.0]]]),
        ]:
            with intervene(eng, np.array([[0, 1]]), data, 1.0, arm):
                for b in blocks:
                    np.testing.assert_array_equal(
                        np.asarray(b.out_proj(base + 0.0)), expected
                    )
        for arm, expected in [
            ("parallel", [[[6.0, 2.0], [3.0, 4.0]]]),
            ("perpendicular", [[[1.0, 7.0], [3.0, 4.0]]]),
            ("full", [[[6.0, 7.0], [3.0, 4.0]]]),
        ]:
            with partial_swap(
                eng,
                [base + 5.0] * 40,
                mx.array([[[True], [False]]]),
                mx.array(v == v),
                mx.array(v),
                arm,
            ):
                np.testing.assert_array_equal(
                    np.asarray(blocks[1].out_proj(base)), expected
                )
        self.assertIs(blocks[0].out_proj(base), base)


if __name__ == "__main__":
    unittest.main()
