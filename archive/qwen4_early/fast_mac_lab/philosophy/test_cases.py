import unittest
from collections import Counter
import numpy as np
from cases import make, KANT_AXES, PILOT, SPLITS
from explore import development, locate, direction, load
from transfer import probes


class Tests(unittest.TestCase):
    def test_balance(self):
        for axis in KANT_AXES:
            seen = set()
            for split, size in [
                ("train", 128),
                ("dev", 32),
                ("test", 64),
                ("transfer", 8),
            ]:
                ps = probes(axis) if split == "transfer" else make(axis, split)
                self.assertEqual(len(ps), size)
                for left, right in zip(ps[::2], ps[1::2]):
                    self.assertEqual((left.polarity, right.polarity), (1, -1))
                    self.assertEqual(
                        (left.positive, left.negative), (right.positive, right.negative)
                    )
                    self.assertNotEqual(left.question, right.question)
                    self.assertNotEqual(left.positive, left.negative)
                texts = [t for p in ps for t in p.texts()]
                self.assertEqual(len(set(texts)), 2 * size)
                self.assertFalse(seen.intersection(texts))
                seen.update(texts)
                if split != "transfer":
                    self.assertEqual(set(p.domain for p in ps), set(SPLITS[split]))
                    self.assertEqual(
                        set(
                            Counter(
                                (p.domain, p.family, p.polarity, p.start) for p in ps
                            ).values()
                        ),
                        {2},
                    )

    def test_coverage(self):
        for axis in KANT_AXES:
            ps = [development(axis)[j] for j in PILOT]
            for field in ("family", "entity"):
                self.assertEqual(len({getattr(p, field) for p in ps}), 4)
            self.assertEqual(sum(p.start for p in ps), 4)
            self.assertEqual(sum(p.polarity for p in ps), 0)
        with self.assertRaises(ValueError):
            load(KANT_AXES[0], "test")

    def test_alignment(self):
        from kant_capture import HERE
        from tokenizers import Tokenizer
        from types import SimpleNamespace

        tok = Tokenizer.from_file(
            str(
                HERE.parent
                / "local_mac_lab/kit/tokenizer/tokenizer-compat/tokenizer.json"
            )
        )

        def encode(s, add_special_tokens=False):
            return tok.encode(s, add_special_tokens=add_special_tokens).ids

        eng = SimpleNamespace(tok=SimpleNamespace(encode=encode), encode_prompt=encode)
        for a in KANT_AXES:
            for ps in (make(a, "train"), development(a), make(a, "test"), probes(a)):
                rows, slots = locate(eng, ps)
                for i, (ids, end) in enumerate(rows):
                    self.assertTrue(min(slots[i]) >= 0 and max(slots[i]) == end)
                    y, k = rows[i ^ 2]
                    self.assertEqual(ids[: end + 1], y[: k + 1])

    def test_contrast(self):
        delta = np.random.default_rng(4).standard_normal((16, 40, 4096), dtype="f")
        v, mask = direction(delta, [32, 32, 32, 16] * 10, 4, True)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1.0e-5)
        np.testing.assert_array_equal(mask.sum(-1), [512, 512, 512, 1024] * 10)
        np.testing.assert_allclose(
            direction(-delta, [32, 32, 32, 16] * 10, 4, True)[0], -v, atol=1.0e-5
        )


if __name__ == "__main__":
    unittest.main()
