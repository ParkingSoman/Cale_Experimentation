"""Exercise the real Topia single-agent loop with inert generated text."""

import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import qualify
from common import KIT, load
from topia.engine.contract import GenerationResult


class Inert:
    backend_name = "fixture"

    def info(self):
        return {"backend": self.backend_name}

    def generate(self, prompt_ids, **kwargs):
        return GenerationResult(
            [32], 0.01, 0.01, 100, len(prompt_ids), 1, "fixture", True
        )


class HarnessTest(unittest.TestCase):
    def test_sealed_boundary(self):
        from independent import validate
        from measure import cases

        interview = dict(
            reviewer="fixture",
            unseen_families_attested=True,
            sessions=[dict(family="fixture", questions=["one", "two"])],
        )
        validate(interview)
        interview["sessions"][0]["questions"][1] = next(cases())["q"]
        with self.assertRaises(ValueError):
            validate(interview)
        interview["sessions"][0]["questions"] = ["one"]
        with self.assertRaises(ValueError):
            validate(interview)
        interview["sessions"][0]["questions"] = ["one", "two"]
        interview["unseen_families_attested"] = False
        with self.assertRaises(ValueError):
            validate(interview)

    def test_release_rejects_mixed_inputs(self):
        from common import OUT
        from measure import provenance
        from review import vector

        candidate = "aimer_256x16"
        model = OUT / "attested" / (candidate + ".safetensors")
        receipt = load(model.with_suffix(".receipt.json"))
        ident = {k: receipt[k] for k in ("checkpoint", "manifest", "params", "bytes")}
        spec = dict(**ident, **provenance(), backend="cold_m5")
        with patch.object(qualify, "checkpoint", return_value=ident):
            d = dict(spec=spec, rows={}, det=0, no_dc=0)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                qualify.gate(model, d)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                vector(d)
            d["spec"]["grader"] = "changed"
            with self.assertRaisesRegex(ValueError, "integrity"):
                qualify.gate(model, d)
            d["spec"]["checkpoint"] = "changed"
            with self.assertRaisesRegex(ValueError, "identity"):
                qualify.gate(model, d)

    def test_no_call(self):
        tok = qualify.load_topia_tokenizer(KIT)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(qualify, "ROOT", Path(td)),
            patch.object(qualify, "OUT", Path(td) / "out"),
            patch.object(qualify.evaluate, "guard"),
        ):
            self.assertFalse(
                qualify.gauntlet(Inert(), tok, "inert", 42, {"fixture": True})
            )
            traces = load(Path(td) / "out/inert/traces_42.json")["traces"]
            self.assertEqual(len(traces), 6)
            for t in traces.values():
                self.assertEqual(t["turns"][0]["tokens"], [32])
                self.assertEqual(t["classification"], "no_call")
                self.assertEqual(t["events"], [])


if __name__ == "__main__":
    unittest.main()
