import unittest
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from collections import Counter
import numpy as np
from judgment_cases import AXES, SIZES, DOMAINS, build, relation, a, b, c, And, Or
from judgment_capture import align, lock, ROOT
from judgment_fit import accuracy, balanced
from judgment_line import orthogonal, strip
from judgment_steer import metrics, pilot
from judgment_transfer import DIR, transfer_rows, examples
from kant_metrics import unit


class JudgmentTests(unittest.TestCase):
    def test_crossed_semantics(self):
        all_, one = And(a, b, c), Or(a, b, c)
        self.assertEqual(
            [relation(x, y) for x in (all_, one) for y in (~all_, ~one)],
            ["exact", "contrary", "subcontrary", "exact"],
        )
        self.assertEqual(relation(a, ~a), "exact")
        self.assertEqual(relation(a, b), "independent")
        self.assertEqual(relation(a & ~b, b & ~a), "contrary")
        self.assertEqual(
            relation(a, a), "independent"
        )  # both true and both false are possible

    def test_separation(self):
        seen = set()
        for ds in DOMAINS.values():
            words = {w for d in ds for w in d}
            self.assertFalse(seen & words)
            seen.update(words)
        for axis in AXES:
            for split in ("train", "dev"):
                pairs = build(axis, split)
                self.assertEqual(len(pairs), SIZES[split])
                self.assertEqual(len(set(r.block for r in pairs)), len(pairs) // 4)
                if axis == "opposition":
                    for i in range(0, len(pairs), 4):
                        rows = pairs[i : i + 4 : 2]
                        self.assertTrue(
                            all(
                                p.positive.startswith(p.first)
                                and p.negative.startswith(p.first)
                                for p in rows
                            )
                        )
                        self.assertEqual(
                            Counter(p.positive[len(p.first) :] for p in rows),
                            Counter(p.negative[len(p.first) :] for p in rows),
                        )

    def test_balanced_difference(self):
        rng = np.random.default_rng(22)
        A, B, C = rng.normal(size=(3, 4, 8, 4, 5))
        cols = [A + B + C, A - B - C, -A - B + C, -A + B - C]
        blocks = ((cols[0] - cols[1]) + (cols[2] - cols[3])) / 4
        np.testing.assert_allclose(balanced(blocks), balanced(C))
        v = unit(rng.normal(size=(40, 2048)))
        mat = orthogonal(v)
        np.testing.assert_allclose(np.linalg.pinv(mat)[:, 0], v, atol=1e-8)
        d = strip(
            dict(
                embedding=np.zeros((100, 2)),
                answer=np.zeros((2, 2)),
                dn=np.zeros((3, 2, 7)),
                gu=np.zeros((3, 14, 2)),
                conv=np.zeros((4, 2, 1)),
            )
        )
        self.assertEqual(
            [x.shape for x in d.values()],
            [(100, 1), (2, 1), (3, 1, 7), (3, 14, 1), (4, 2, 1)],
        )

    def test_scoring(self):
        ps = build(AXES[0], "dev")
        ix = pilot(AXES[0], ps)
        self.assertEqual(len(ix), 32)
        s = np.array([p.polarity for p in ps])[:, None]
        self.assertEqual(accuracy(ps, s * [1, -1])["both"], 128)
        self.assertEqual(accuracy(ps, s * [0, 0])["correct"], 0)
        self.assertEqual(
            metrics(ps, dict(plus=s * [1, 1], minus=s * [-1, -1]))["directed"], 1.0
        )
        bias = np.ones((128, 2))
        self.assertEqual(
            metrics(ps, dict(plus=bias, minus=-bias))["worst_polarity"], 0.0
        )

    def test_cache_and_padding(self):
        with TemporaryDirectory() as t:
            p = Path(t) / "x.json"
            lock(p, {"id": 1})
            with self.assertRaises(ValueError):
                lock(p, {"id": 2})
        order, pos = align(
            [([1, 2, 3], [0, 1, 2]), ([4, 5], [0, 0, 1]), ([6, 7], [1, 1, 1])]
        )
        np.testing.assert_array_equal(order, [1, 2, 0])
        np.testing.assert_array_equal(pos, [[1, 1, 2], [2, 2, 2], [0, 1, 2]])

    @unittest.skipUnless(
        (DIR / "sources.json").exists(), "download transfer data first"
    )
    def test_external(self):
        rows = list(examples(transfer_rows()))
        self.assertEqual(len(rows), 280)
        self.assertEqual(
            sum(r["source"] == "ScoNe" and r["label"] == "entailment" for r in rows), 96
        )
        self.assertTrue(
            all(r["label"] in ("neutral", "entailment", "contradiction") for r in rows)
        )

    @unittest.skipUnless(
        (ROOT / "selection.json").exists(), "requires frozen selection"
    )
    def test_replay(self):
        for axis, selection in json.loads(
            (ROOT / "selection.json").read_text()
        ).items():
            folder = ROOT / axis
            with np.load(folder / "directions.npz") as f:
                v = f["v"][selection["kind"], 0]
                np.testing.assert_array_equal(v, np.load(folder / "candidate.npy"))
                np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
            path = folder / "dev/causal"
            if (path / "results.json").exists():
                idx = json.loads((path / "config.json").read_text())["indices"]
                ps = build(axis, "dev")
                m = {
                    k: np.array(json.loads((path / (k + ".json")).read_text()))
                    for k in ("plus", "minus")
                }
                self.assertEqual(
                    metrics([ps[i] for i in idx], m)["directed"],
                    json.loads((path / "results.json").read_text())["directed"],
                )

    @unittest.skipUnless(os.environ.get("KANT_METAL_TEST") == "1", "requires Metal")
    def test_line_smoke(self):
        import mlx.core as mx
        from plane_runtime import load
        from judgment_line import line_forward

        model = strip(load("random_0"))
        seq = [([1, 2, 3], 1), ([1, 2], 0)]
        for mode in ("rms", "fixed", "raw"):
            m, scales = line_forward(model, seq, mode)
            self.assertTrue(np.isfinite(m).all())
            if mode == "fixed":
                self.assertEqual(len(scales), 80)
                np.testing.assert_allclose(
                    m, line_forward(model, seq, mode, scales=scales)[0]
                )
        mx.eval(model)


if __name__ == "__main__":
    unittest.main()
