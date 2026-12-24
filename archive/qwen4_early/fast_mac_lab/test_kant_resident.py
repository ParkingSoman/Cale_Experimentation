"""CPU invariants and an optional Metal smoke test with synthetic projections only."""

from collections import Counter
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from kant_pairs import KANT_AXES, build, unrelated
from kant_metrics import (
    ARMS,
    SEED,
    GATES,
    auc,
    discrimination,
    effect,
    fit,
    score,
    rank_candidate,
)
from kant_capture import BATCH
from qualify_kant import publish, promising, screen, PILOT
from export_kant import dual, qualified
from eval_kant import metrics


class CorpusTests(unittest.TestCase):
    def test_contrasts(self):
        seen = set()
        for split, attempt, n in (
            ("train", 0, 128),
            ("dev", 0, 32),
            ("test", 0, 64),
            ("test", 1, 64),
        ):
            pairs = build(split, attempt)
            self.assertEqual(
                Counter(p.axis for p in pairs), dict.fromkeys(KANT_AXES, n)
            )
            for axis in KANT_AXES:
                group = [p for p in pairs if p.axis == axis]
                self.assertEqual(len({(p.start, p.polarity) for p in group}), 4)
                self.assertEqual(
                    set(Counter((p.start, p.polarity) for p in group).values()),
                    {n // 4},
                )
                for p in group:
                    self.assertNotEqual(p.positive, p.negative)
                    for text in p.texts():
                        self.assertNotIn(text, seen)
                        seen.add(text)
                        self.assertFalse(
                            any(
                                w in text
                                for w in ("Python", "print(", " = ", "<think>")
                            )
                        )
                    if axis == "affirm_negate":
                        self.assertEqual(
                            Counter(
                                p.positive.replace(",", "").replace(".", "").split()
                            ),
                            Counter(
                                p.negative.replace(",", "").replace(".", "").split()
                            ),
                        )
        self.assertEqual(len(unrelated()), 64)
        self.assertEqual(sum(y for _, y in unrelated()), 32)

    def test_heldout_conditions_counterbalanced(self):
        for attempt in (0, 1):
            group = [p for p in build("test", attempt) if p.axis == "causal_cond"]
            for domain in {p.domain for p in group}:
                for field in ("positive", "negative"):
                    colours = Counter(
                        getattr(p, field).split("The signal is ")[1].split(",")[0]
                        for p in group
                        if p.domain == domain
                    )
                    self.assertEqual(len(colours), 4)
                    self.assertEqual(set(colours.values()), {8})

    def test_crossed_verbs(self):
        for split in ("train", "dev", "test"):
            rows = [p for p in build(split, 1) if p.axis == "affirm_negate"]
            for domain in {p.domain for p in rows}:
                pos = [
                    p.positive.rsplit(". ", 1)[-1].split(" ")[0]
                    for p in rows
                    if p.domain == domain
                ]
                neg = [
                    p.negative.rsplit(". ", 1)[-1].split(" ")[0]
                    for p in rows
                    if p.domain == domain
                ]
                self.assertEqual(Counter(pos), Counter(neg))
                self.assertEqual(len(set(pos)), 4)

    def test_causal_ranking(self):
        self.assertNotIn("reproducibility", GATES)
        row = dict(
            auroc=0.95, directed=0.91, worst_polarity=0.82, shift=0.1, strength=0.03
        )
        a = dict(row, reproducibility=-0.1)
        b = dict(row, reproducibility=0.99)
        self.assertEqual(rank_candidate(a), rank_candidate(b))
        self.assertGreater(
            rank_candidate(a),
            rank_candidate(dict(b, directed=0.81, worst_polarity=0.74)),
        )
        self.assertGreater(
            rank_candidate(a), rank_candidate(dict(b, directed=1, auroc=0.6))
        )

    def test_direct_and_reversed_questions(self):
        row = dict(
            auroc=0.99, directed=0.5, worst_polarity=0.0, shift=10, strength=0.03
        )
        balanced = dict(row, directed=0.3, worst_polarity=0.25, shift=0.1)
        self.assertGreater(rank_candidate(balanced), rank_candidate(row))

    def test_screen_short_circuits(self):
        from unittest.mock import patch

        dev = build("dev")[:32]
        self.assertEqual(len(set(PILOT)), 8)
        for offset in (0, 4):
            sample = [dev[i] for i in PILOT[offset : offset + 4]]
            self.assertEqual(
                {(p.start, p.polarity) for p in sample},
                {(0, 1), (0, -1), (1, 1), (1, -1)},
            )
        with tempfile.TemporaryDirectory() as tmp:

            def pilot(measurements):
                with patch("qualify_kant.measure", side_effect=measurements) as mock:
                    row = screen(
                        None, Path(tmp), KANT_AXES[0], dev, list(range(64)), 0, {}, 0.03
                    )
                    self.assertEqual(mock.call_count, row["n"] // 4)
                    for call in mock.call_args_list:
                        self.assertEqual(len(call.args[2]), 8)
                    return row

            constant = dict(plus=[1] * 8, minus=[-1] * 8)
            good = dict(plus=[1, 1, -1, -1] * 2, minus=[-1, -1, 1, 1] * 2)
            row = pilot([constant])
            self.assertEqual(row["n"], 4)
            self.assertFalse(promising(row))
            self.assertFalse(promising(pilot([good, constant])))
            self.assertTrue(promising(pilot([good, good])))

    def test_residency(self):
        self.assertLessEqual(BATCH, 8)
        self.assertFalse((Path(__file__).parent / "kant_stream.py").exists())

    def test_fit(self):
        pairs = build("train")[:128]
        rng = np.random.default_rng(1)
        target = rng.normal(size=(40, 16)).astype(np.float32)
        x = rng.normal(size=(128, 2, 40, 16)).astype(np.float32) * 0.1
        x[:, 0] += target
        x[:, 1] -= target
        for method in ("mean", "normalized"):
            data = fit(pairs, x, SEED, method)
            stats = discrimination(data, x)
            self.assertEqual(stats["auroc"], 1.0)
            self.assertGreater(stats["reproducibility"], 0.99)
            self.assertEqual(len(stats["layer_auroc"]), 40)
            for key in ("random", "v", "shuffle"):
                np.testing.assert_allclose(
                    np.linalg.norm(data[key], axis=-1), 1, atol=1e-6
                )
        with self.assertRaises(ValueError):
            fit(build("dev"), x, SEED)

    def test_pair_polarity_and_controls(self):
        pairs = build("test")[:64]
        signs = np.array([p.polarity for p in pairs])[:, None] * np.ones((1, 2))
        zero = np.zeros_like(signs)
        self.assertEqual(effect(pairs, signs, -signs)[0], 1)
        self.assertEqual(effect(pairs, signs * [1, -1], zero)[0], 0)
        self.assertEqual(effect(pairs, zero, zero)[0], 0)
        self.assertEqual(auc([1, 1], [1, 1]), 0.5)
        arms = dict.fromkeys(ARMS, zero)
        arms.update(plus=signs, minus=-signs)
        u = {k: np.ones(64) for k in ("clean", "plus", "minus", "remove")}
        stats = dict(auroc=0.9, reproducibility=-0.4)

        def failed():
            return score(pairs, stats, arms, u, np.ones(64, dtype=bool))["failed"]

        self.assertFalse(failed())
        arms["shuffle_plus"] = signs
        u["minus"][:2] = -1
        self.assertEqual(set(failed()), {"advantage", "unrelated_loss"})
        arms["restore"] = signs
        self.assertIn("restoration", failed())

    def test_block_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(publish(root, {}))
            self.assertFalse(
                publish(root, dict.fromkeys(KANT_AXES, {"failed": ["directed"]}))
            )
            with self.assertRaises(RuntimeError):
                qualified(root)

    def test_direct_projection(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(40, 16, 4))
        d = dual(v)
        z = rng.normal(size=4)
        h = rng.normal(size=(16, 16))
        np.testing.assert_allclose(
            (d @ h @ v) @ z, (d @ (h @ (v @ z[:, None])))[..., 0], atol=1e-5
        )
        np.testing.assert_allclose((d @ v) @ z, np.broadcast_to(z, (40, 4)), atol=1e-5)
        v[:, :, 1] = v[:, :, 0]
        with self.assertRaises(ValueError):
            dual(v)

    def test_scoring(self):
        from python_emergence_suite import build_python_emergence_suite

        items = [
            item for group in build_python_emergence_suite().values() for item in group
        ]
        self.assertEqual(len(items), 176)
        m = metrics(items, [1 if item.gold == "True" else -1 for item in items])
        self.assertEqual(m["overall"]["balanced_accuracy"], 1.0)
        self.assertTrue(m["xor_table"]["perfect"])
        self.assertEqual(
            set(m["select_table"]["truth_table"]), {"00", "01", "10", "11"}
        )
        self.assertNotIn("qwen4_q4_engine", sys.modules)


@unittest.skipUnless(os.environ.get("KANT_METAL_TEST") == "1", "requires Metal")
class MetalTests(unittest.TestCase):
    def test_steering_scope_and_energy(self):
        from types import SimpleNamespace
        import mlx.core as mx
        from qualify_kant import make_hook

        engine = SimpleNamespace(HC=2, D=4)
        data = dict(
            v=np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
            center=np.zeros((1, 4), np.float32),
            scale=np.ones(1, np.float32),
        )
        for suffix in (False, True):
            data["suffix"] = np.array(suffix)
            for site in (0, 1):

                def apply(arm):
                    hook, _ = make_hook(engine, site, data, 0.125, arm)
                    h = mx.ones((2, 6, 8))
                    return np.array(
                        hook(0, h, mx.arange(2), mx.array([2, 4]), [0, 1])
                    ).reshape(2, 6, 2, 4)

                added = apply("plus") - 1
                np.testing.assert_allclose(
                    (added**2).sum(axis=(1, 2, 3)), np.full(2, 2 * 0.125**2), atol=1e-6
                )
                np.testing.assert_allclose(apply("minus") - 1, -added, atol=1e-6)
                self.assertTrue((apply("restore") == 1).all())
                for i, at in enumerate([2, 4]):
                    expected = list(range(at, 6)) if suffix else [at]
                    actual = np.flatnonzero(added[i, :, 0, 0]).tolist()
                    self.assertEqual(actual, expected if site == 0 else [5])

    def test_projected_network_roundtrip(self):
        from types import SimpleNamespace as NS
        import mlx.core as mx
        from export_kant import project
        from eval_kant import forward

        mx.random.seed(1)

        def w(*dims):
            return mx.random.normal(dims) * 0.04

        def matrix(*dims):
            x = w(*dims)
            return NS(dequant_full=lambda: x, dequant_rows=lambda ids: x[ids])

        gu, su, bu = mx.quantize(w(8, 128, 64), group_size=64, bits=3)
        dn, sd, bd = mx.quantize(w(8, 64, 64), group_size=64, bits=3)
        moe = NS(
            gu_w=gu, gu_s=su, gu_b=bu, dn_w=dn, dn_s=sd, dn_b=bd, bits=3, group_size=64
        )
        sh = NS(
            gate_proj=matrix(64, 64),
            up_proj=matrix(64, 64),
            down_proj=matrix(64, 64),
            gate_w=matrix(1, 64),
        )
        att = NS(
            q_proj=matrix(128, 64),
            k_proj=matrix(32, 64),
            v_proj=matrix(32, 64),
            o_proj=matrix(64, 64),
            q_norm_w=w(32),
            k_norm_w=w(32),
        )
        lin = NS(
            in_proj_qkv=matrix(128, 64),
            key_dim=32,
            _conv1d_w_mlx=w(128, 4, 1),
            out_proj=matrix(64, 64),
            in_proj_a=matrix(2, 64),
            in_proj_b=matrix(2, 64),
            in_proj_z=matrix(64, 64),
            norm_w=w(32),
            A_log=w(2),
            dt_bias=w(2),
        )
        layers = [
            NS(
                self_attn=att if i % 4 == 3 else None,
                linear_attn=lin,
                router_w=w(8, 64),
                shared_expert=sh,
                moe=moe,
            )
            for i in range(40)
        ]
        fake = NS(
            layers=layers,
            text_cfg={"vocab_size": 20},
            embed=matrix(20, 64),
            lm_head=matrix(20, 64),
            inv_freq=w(4),
            token_id_for_word=lambda word: int(word == "True"),
        )
        v = np.array(w(40, 64, 4))
        model = project(fake, v)
        with tempfile.TemporaryDirectory() as tmp:
            file = str(Path(tmp) / "mock.safetensors")
            mx.save_safetensors(file, model)
            restored = mx.load(file)
            mx.eval(restored)
            np.testing.assert_allclose(
                np.array(restored["embedding"]),
                np.array(fake.embed.dequant_full()) @ dual(v)[0].T,
                atol=1e-5,
            )
            y, path = forward(restored, [[1, 2, 3, 4], [2, 3]])
            self.assertEqual(path.shape, (2, 41, 4))
            self.assertTrue(np.isfinite(y).all())

    def test_toy_forward(self):
        import mlx.core as mx
        from eval_kant import forward

        mx.random.seed(23)

        def w(*shape):
            return mx.random.normal(shape) * 0.05

        model = dict(embedding=w(20, 4), answer=w(4), inv_freq=w(4))
        common = dict(
            gate=w(8, 4),
            up=w(8, 4),
            down=w(4, 8),
            shared=w(1, 4),
            route=w(12, 4),
            gu=w(12, 16, 4).astype(mx.float16),
            dn=w(12, 4, 8).astype(mx.float16),
        )
        fa = dict(
            qg=w(128, 4), k=w(32, 4), val=w(32, 4), out=w(4, 64), qn=w(32), kn=w(32)
        )
        dn = dict(
            qk=w(64, 4),
            conv=w(64, 4, 1),
            val=w(64, 4),
            out=w(4, 64),
            a=w(2, 4),
            b=w(2, 4),
            decay=w(2),
            dt=w(2),
            norm=w(32),
            z=w(64, 4),
        )
        for layer in range(40):
            params = {**common, **(fa if layer % 4 == 3 else dn)}
            model.update({f"{layer}.{k}": v for k, v in params.items()})
        rows = [[1, 2, 3, 4], [3, 4]]
        y, path = forward(model, rows)
        self.assertEqual(path.shape, (2, 41, 4))
        self.assertTrue(np.isfinite(y).all())
        _, ablated = forward(model, rows, drop=2)
        self.assertTrue((ablated[:, :, 2] == 0).all())
        np.testing.assert_allclose(forward(model, rows[1:])[0], y[1:], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
