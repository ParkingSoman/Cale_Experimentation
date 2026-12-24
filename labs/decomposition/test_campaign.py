import json
import unittest
import numpy as np

from runtime import (
    bounded,
    TOOLS,
    TOPIA,
    TOK,
    load_topia_tokenizer,
    parse_strict_tool_calls,
)
from trials import suite, grade
from transfer import confirmation
from surgery import survivors, EMPTY, select, trajectory, footprint
from search import split, matched
from evidence import compare, gcheck


class Tests(unittest.TestCase):
    def test_calc(self):
        self.assertEqual(bounded("38*(10+20)"), "1140")
        for expr in (
            "x",
            "__import__('os')",
            "2**5000",
            "True",
            "1e309",
            "[1]",
            "2" * 150,
        ):
            with self.assertRaises(ValueError):
                bounded(expr)

    def test_corpus(self):
        self.assertTrue(TOPIA.exists())
        train = suite()
        test = confirmation(411)
        self.assertEqual((len(train), len(test)), (60, 120))
        self.assertEqual(len({c["id"] for c in train + test}), 180)
        self.assertFalse(
            {c["turns"][0][0] for c in train} & {c["turns"][0][0] for c in test}
        )
        self.assertEqual(json.dumps(test), json.dumps(confirmation(411)))

    def test_protocol(self):
        tok = load_topia_tokenizer(TOK)
        p = tok.encode_chat(
            [dict(role="user", content="unit")], tools=TOOLS, reasoning_effort="low"
        )
        self.assertEqual(p[-1], tok.control_id("<think>"))
        g = tok.tokenize_segment(
            "unit</think><tool_call>\n<function=calc>\n<parameter=expr>\n52*30\n</parameter>\n</function>\n</tool_call>",
            allow_special=True,
        )
        parsed = parse_strict_tool_calls([p[-1]] + g, tok)
        self.assertTrue(parsed.protocol_valid)
        self.assertFalse(parse_strict_tool_calls([p[-1]] + g[:-1], tok).protocol_valid)
        x, stages = trajectory(tok, dict(prompt_ids=p, gen_ids=g), False)
        self.assertEqual(len(x), len(stages))
        self.assertTrue({0, 1, 2, 3} <= set(stages))

    def test_grader(self):
        def score(text, **kwargs):
            t = dict(
                reply=text,
                calls=[],
                steps=[dict(gen_ids=[], errors=[], stop_reason="eos")],
            )
            t.update(kwargs)
            return grade(dict(turns=[["q", "54"]], policy="free"), [t], True)

        self.assertTrue(score("54")["passed"])
        self.assertTrue(score("**54**")["verdict"][0]["correct"])
        self.assertFalse(score("Maybe 54. No 55")["passed"])
        self.assertFalse(score("54", steps=[])["passed"])

    def test_cut(self):
        data = {
            k: np.random.default_rng(99).random((6, 40, 256))
            for k in ("counts", "damage", "mag")
        }
        data["interaction"] = np.zeros((40, 256, 256))
        cut = select(data, "balanced", 8)
        for alt in [
            cut,
            matched(data, cut, EMPTY),
            select(data, "replacement", 8, uneven=True),
        ]:
            self.assertEqual(sum(map(len, survivors(alt))), 9920)
        self.assertEqual(sum(map(len, split(cut, EMPTY, data))), 160)
        self.assertEqual(sum(map(len, select(data, "balanced", 2, cut))), 400)
        for bad in ([1, 1], [256], [-1], list(range(249))):
            with self.assertRaises(ValueError):
                survivors([bad] + EMPTY[1:])
        self.assertGreater(footprint()["weights"], 35 * 10**9)

    def test_pairing(self):
        def make(p, g):
            row = dict(
                case={"policy": "free"},
                effort="off",
                turns=[dict(steps=[], calls=[])],
                flags=[],
                passed=p,
                verdict=[dict(correct=p)],
            )
            return {
                "a-on": row,
                "a-off": dict(row, passed=g, verdict=[dict(correct=g)]),
            }

        a = make(True, True)
        self.assertTrue(compare(a, a)["eligible"])
        self.assertFalse(compare(a, make(False, True))["eligible"])
        self.assertFalse(compare(a, make(True, False))["eligible"])
        self.assertFalse(gcheck({}, {}))


class Reliability(unittest.TestCase):
    def test_outage_rules(self):
        from campaign import qualifying, preserve_claims

        effect = {"x": {"failed_when_unavailable": True}}
        review = {
            "parent": dict(
                lost=[], new_failures={}, unrecovered=[], possible_delegation=["x"]
            )
        }
        self.assertFalse(qualifying(review, {}))
        self.assertTrue(qualifying(review, effect))
        self.assertFalse(preserve_claims(effect, {}))
        self.assertTrue(preserve_claims(effect, effect))
        review["parent"]["new_failures"] = {"y": ["protocol"]}
        self.assertFalse(qualifying(review, effect))

    def test_replay(self):
        from adjudicate import contradictions

        self.assertEqual(contradictions("496 × 769 = 381,424"), [])
        self.assertEqual(len(contradictions("496 × 769 = 380,444")), 1)

    def test_confirm_family(self):
        for seed in (1410, 1411, 1412):
            items = confirmation(seed)
            self.assertEqual(len({c["turns"][0][0] for c in items}), 120)
            self.assertEqual(sum(len(c["turns"]) > 1 for c in items), 24)

    def test_sandbox_reject(self):
        from unittest.mock import patch
        from gauntlet import isolated
        from pathlib import Path
        import tempfile

        with (
            tempfile.TemporaryDirectory() as d,
            patch("gauntlet.subprocess.Popen", side_effect=PermissionError) as proc,
        ):
            with self.assertRaises(PermissionError):
                isolated(Path(d), ["true"])
            self.assertEqual(proc.call_count, 1)
            self.assertEqual(proc.call_args.args[0][0], "/usr/bin/sandbox-exec")


if __name__ == "__main__":
    unittest.main()
