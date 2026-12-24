import unittest
import tempfile
import json
from pathlib import Path
import torch
import campaign
import read_edit as purify
import measure_live as m
from test_atlas import miniature


class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_protocol_and_graders import load_native_qwen4_tokenizer

        cls.tok = load_native_qwen4_tokenizer()
        torch.set_num_threads(1)

    def test_supported_states_fixed(self):
        torch.manual_seed(17)
        x = torch.randn(24, 64)
        d, p = purify.contrast(x, "joint")
        supported = x.view(4, 3, 2, -1)[:, 1:].reshape(-1, 64)
        self.assertLess((supported @ p.T).abs().max().item(), 1e-5)
        self.assertLess((d @ p @ d - d).abs().max().item(), 1e-5)
        with self.assertRaises(ValueError):
            purify.contrast(x * 0, "joint")

    def test_cohort_distinct(self):
        a, b = (purify.prompts(self.tok, i) for i in range(2))
        self.assertEqual(len(set(map(tuple, a + b))), 48)

    def test_screen(self):
        # No fitted positions. Project a small hidden state to a stub vocabulary.
        engine = miniature()
        engine.tokenizer = self.tok
        raw = engine.forward_batch
        engine.forward_batch = lambda ids, mask, **kw: raw(ids % 32, mask, **kw)
        engine.project_logits_exact = lambda h, **kw: h[:, 0:1].expand(-1, 248320)
        screen = m.make_screen(engine)
        self.assertEqual(set(screen(None).values()), {0.0})

    def test_full_audit(self):
        class Stub:
            tokenizer = self.tok

            def greedy_generate_batch(s, prompts, caps, hooks, exact_m1):
                n = len(prompts)
                return (
                    ["No"] * n,
                    [[2751]] * n,
                    {"stop_reasons": ["cap_hit"] * n},
                    None,
                    None,
                )

        with tempfile.TemporaryDirectory() as tmp:
            result = m.audit(Stub(), None, "mock", Path(tmp), False)
            self.assertEqual(result["passed"], {})
            self.assertEqual(sum(result["glk64"].values()), 13)
            rows = json.loads((Path(tmp) / "mock.live.json").read_text())["rows"]
            self.assertTrue(all("ids" in row for row in rows))

    def test_tool_integrity(self):
        obj = {"kind": "tool", "id": "TD2_Arith_Calc"}
        good = "<tool_call>\n<function=calc>\n<parameter=expr>\n13 * 7\n</parameter>\n</function>\n</tool_call>"
        for raw, expected in [
            (good, True),
            ("extra " + good, False),
            (good + good, False),
            (good.replace("13 * 7", "7 - 13"), False),
            (
                good.replace(
                    "</parameter>",
                    "</parameter>\n<parameter=expr>\n13 * 7\n</parameter>",
                ),
                False,
            ),
        ]:
            ids = self.tok.tokenize_segment(raw, allow_special=True)
            self.assertEqual(m.grade(obj, raw, list(ids), "eos", self.tok)[0], expected)

    def test_no_accidental_release(self):
        # Existing external artifacts are never opened or used as an assertion.
        import ast

        tree = ast.parse(Path(campaign.__file__).read_text())
        choices = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.keyword) and n.arg == "choices"
        ]
        self.assertEqual(
            set(ast.literal_eval(choices[0].value)),
            {"restore", "bands", "atlas", "purify", "compress"},
        )


if __name__ == "__main__":
    unittest.main()
