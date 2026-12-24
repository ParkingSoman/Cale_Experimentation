import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

from common import KIT, OUT, checkpoint, digest, load
from scoring import score_probe, tool_ok, failure, answer


class Checks(unittest.TestCase):
    def test_scoring(self):
        x = score_probe(
            {
                "reply": "13 × 7 = 91, 91 − 24 = **67**",
                "gold": "67",
                "status": "incorrect",
            }
        )
        self.assertTrue(x["semantic"])
        self.assertFalse(x["format"])
        self.assertFalse(answer("67 or 82", "67"))
        self.assertFalse(answer("**67** but actually 82", "67"))
        self.assertFalse(answer("**67**", "67", True))
        self.assertFalse(tool_ok("TD3", "No zibs are blons. Is a glarp a blon?", []))
        self.assertFalse(tool_ok("TD3", "notebook", []))
        self.assertFalse(
            tool_ok("TD2", "", [{"name": "calc", "arguments": {"expr": "13*5"}}])
        )
        self.assertTrue(
            tool_ok("TD2", "", [{"name": "calc", "arguments": {"expr": "13*7"}}])
        )
        self.assertEqual(failure(True, False, [], False), "no_call")
        self.assertEqual(failure(False, False, [], False), "malformed_call_or_protocol")

    def test_open_book_wording(self):
        for reply in [
            "Zorbia",
            "According to the context, the capital of Peru is Zorbia.",
            "The capital of Peru is **Zorbia** according to the context.",
        ]:
            self.assertTrue(tool_ok("TD4", reply, []))
        for reply in [
            "Zorbia or Lima",
            "According to the context, the capital of Peru is Lima.",
            "Zorbia is incorrect.",
        ]:
            self.assertFalse(tool_ok("TD4", reply, []))

    def test_token_replay(self):
        corrections = load(OUT / "corrections.json")
        for name in corrections["sources"]:
            original = load(OUT / "initial" / (name + ".json"))
            current = load(OUT / (name + ".json"))
            self.assertEqual(len(current["rows"]), 54)
            for k in (
                "checkpoint",
                "manifest",
                "tokenizer",
                "configuration",
                "runtime",
            ):
                self.assertEqual(original["spec"][k], current["spec"][k])
            for key, row in original["rows"].items():
                for k in ("tokens", "prompt_ids", "remapped", "stopped", "messages"):
                    self.assertEqual(current["rows"][key][k], row[k])

    def test_diagnostics(self):
        from protocol_review import tool_status

        self.assertEqual(tool_status(True, [], "I do not know", True), "no_call")
        self.assertEqual(
            tool_status(True, [], "<function-name>\n<parameter-value>", True),
            "tool_like_text",
        )
        self.assertEqual(
            tool_status(False, [], "<tool_call>"), "malformed_call_or_protocol"
        )
        self.assertEqual(
            tool_status(True, [{"name": "calc"}], "", True, False), "wrong_call"
        )

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.safetensors"
            h = json.dumps(
                dict(w=dict(dtype="BF16", shape=[1], data_offsets=[0, 2]))
            ).encode()
            p.write_bytes(struct.pack("<Q", len(h)) + h + b"xx")
            m = dict(
                total_real_bf16_params=1,
                ple_enabled=False,
                quantization="none_pure_bf16",
            )
            p.with_suffix(".manifest.json").write_text(json.dumps(m))
            self.assertEqual(checkpoint(p)["params"], 1)
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                checkpoint(p)

    def test_receipts(self):
        data = load(OUT / "attested/audit.json")
        self.assertEqual(len(data["receipts"]), 4)
        for k, r in data["receipts"].items():
            self.assertEqual(r["recipe"], digest(data["scripts"]))
            self.assertEqual(r["source_hash"], digest(data["source"]))
            self.assertEqual(r["experts"] * r["channels"], 4096)
            self.assertLess(r["params"], 3_000_000_000)
            self.assertEqual(
                load(OUT / "attested" / (k + ".manifest.json"))["text_config"][
                    "num_hidden_layers"
                ],
                40,
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "use python3.11")
    def test_selection(self):
        import torch
        from types import SimpleNamespace
        from extract import order, smoke

        smoke()
        gu = torch.ones(2, 4, 4).bfloat16()
        gu[1, 0, 0] = 12
        dn = torch.ones(2, 4, 2).bfloat16()
        bank = SimpleNamespace(gate_up_proj=gu, down_proj=dn)
        self.assertEqual(order(bank, "aimer", 0)[0].tolist(), [1, 0])
        self.assertEqual(order(bank, "reverse", 0)[0].tolist(), [0, 1])
        self.assertEqual(order(bank, "aimer", 0)[1][1, 0], 0)
        for a, b in zip(order(bank, "random", 9), order(bank, "random", 9)):
            self.assertTrue((a == b).all())
        bank.down_proj = dn.float()
        with self.assertRaises(ValueError):
            order(bank, "aimer", 0)

    @unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "use python3.13")
    def test_parser(self):
        from measure import load_topia_tokenizer, parse_strict_tool_calls, score

        tok = load_topia_tokenizer(KIT)
        case = dict(id="TD1_Lookup", kind="native", expect="lookup", tools=True)
        body = "<function=lookup>\n<parameter=query>\nCapital of Ecuador\n</parameter>\n</function>"

        def tokens(s):
            return tok.tokenize_segment(
                "<tool_call>\n" + s + "\n</tool_call>", allow_special=True
            )

        valid = score(case, tokens(body), True, tok)
        self.assertTrue(valid["ok"])
        self.assertFalse(
            score(case, tokens(body.replace("lookup>", "lookup")), True, tok)["ok"]
        )
        self.assertFalse(
            parse_strict_tool_calls(
                tokens(body) + tok.tokenize_segment("extra"), tok
            ).protocol_valid
        )
        # Upstream mlx-lm #1811. Malformed names must never be executed.
        import runpy
        from importlib.metadata import distribution

        mod = runpy.run_path(
            str(
                distribution("mlx-lm").locate_file("mlx_lm/tool_parsers/qwen3_coder.py")
            )
        )
        self.assertEqual(
            mod["parse_tool_call"](body)["name"], valid["calls"][0]["name"]
        )
        broken = "<function=get_current_time\n</parameter>\n</function>"
        self.assertFalse(parse_strict_tool_calls(tokens(broken), tok).tool_calls)

    @unittest.skipUnless(
        Path("/private/tmp/rcm_deps/dataset.py").exists()
        and importlib.util.find_spec("tokenizers"),
        "optional upstream fixtures",
    )
    def test_upstream(self):
        from qualify import scorers, evaluate
        from types import SimpleNamespace

        check = scorers(Path("/private/tmp/rcm_deps"))
        self.assertEqual(len(list(evaluate.fixed_cases())), 24)
        for _, _, tools, gold in evaluate.fixed_cases():
            if tools:
                name = next(iter(gold))
                arguments = {x: y[0] for x, y in gold[name].items() if y[0] != ""}
                self.assertTrue(
                    check(
                        "",
                        [SimpleNamespace(name=name, arguments=arguments)],
                        gold,
                        tools,
                    )
                )
                self.assertFalse(check("", [], gold, tools))
            else:
                self.assertTrue(check("#### " + gold, [], gold, tools))
                self.assertFalse(check("invalid", [], gold, tools))


if __name__ == "__main__":
    unittest.main()
