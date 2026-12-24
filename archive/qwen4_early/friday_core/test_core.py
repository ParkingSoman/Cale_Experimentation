import unittest
import numpy as np
import calibration as cal
import base as b
import forge as f
from topia.protocol.tool_parser import parse_strict_tool_calls


class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.remap, cls.rows, cls.w, cls.val, cls.key = cal.build()

    def test_splits(self):
        tr = {r["family"] for r in self.rows if not r["val"]}
        va = {r["family"] for r in self.rows if r["val"]}
        self.assertFalse(tr & va)
        self.assertTrue(va and tr)
        pos = 0
        for r in self.rows:
            n = len(r["sub"])
            self.assertTrue(np.all(self.val[pos : pos + n] == r["val"]))
            self.assertTrue(np.all(self.w[pos : pos + r["start"]] == 0))
            self.assertTrue(np.all(self.w[pos + r["start"] : pos + n] > 0))
            pos += n
        self.assertEqual(pos, len(self.w))

    def test_protocol(self):
        tools = [r for r in self.rows if r["domain"] == "tools"]
        self.assertEqual(len(tools), 18)
        self.assertEqual(len(set(tuple(r["ids"]) for r in tools)), 18)
        self.assertEqual(sum(r["results"] for r in tools), 5)
        self.assertEqual(sum(r["calls"] for r in tools), 18)
        for r in tools:
            ids = r["ids"][r["start"] :]
            while 248058 in ids:
                lo, hi = ids.index(248058), ids.index(248059) + 1
                parsed = parse_strict_tool_calls(ids[lo:hi], self.tok)
                self.assertTrue(parsed.protocol_valid, parsed.protocol_errors)
                ids = ids[hi:]
        self.assertNotIn(
            248058, self.tok.tokenize_segment("<tool_call>", allow_special=False)
        )

    def test_external_disjoint(self):
        from evaluate import fixed_cases, score

        cases = list(fixed_cases())
        self.assertEqual(len({name for name, *_ in cases}), 24)
        corpus = [self.tok.decode(r["ids"][r["start"] :]).casefold() for r in self.rows]
        for name, msgs, _, _ in cases:
            for m in msgs:
                prompt = m["content"].split(" End with ####")[0].casefold()
                self.assertFalse(any(prompt in sample for sample in corpus), name)
        self.assertTrue(score("Answer is 8. #### 8", [], "8"))
        self.assertFalse(score("#### 8 but maybe 9", [], "8"))

    def test_survival(self):
        mx = f.mx
        routed = mx.ones((256, 1024, 2), dtype=f.BF)
        down = mx.ones((256, 2, 512), dtype=f.BF)
        for arm in ("B", "C"):
            e, c = f.shape(arm, 0)
            g, d, sg, su, lut = f.select(routed, down, np.ones((256, 512)), e, c)
            self.assertEqual(g.shape, (e, c * 2, 2))
            self.assertEqual(d.shape, (e, 2, c))
            self.assertEqual(sg.shape, su.shape)
            self.assertEqual(sg.shape, (768, 2))
            self.assertEqual(int(mx.sum(lut < 0).item()), 256 - e)

    def test_counts(self):
        self.assertEqual(f.count("A"), 2961235520)
        self.assertEqual(f.count("B"), f.count("C"))
        self.assertEqual(f.count("B"), 4449623616)
        self.assertEqual(f.count("B", full_shared=True), 4452771392)
        self.assertEqual(f.count("C", full_shared=True), 4452771392)
        self.assertEqual(len(f.KEEP), 36)

    def test_ridge(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 16))
        r = x @ rng.normal(size=(16, 16))
        fallback = rng.normal(size=(80, 6))
        mask = np.arange(80) >= 60
        a, b0, _, _, d = b.solve_anti_overfit_w0_fsh_np(
            x, r, np.ones(80), fallback, None, val_mask=mask, r0=16
        )
        self.assertLess(d["va_rel_of_res"], 0.2)
        self.assertEqual((b0 @ a).shape, (16, 16))


if __name__ == "__main__":
    unittest.main()
