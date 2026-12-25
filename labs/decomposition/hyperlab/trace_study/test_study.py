"""CPU invariants for attribution and cache position alignment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from ..neuron_law_lab import reconstruct_vault_token_positions
from .donors import extract
from .summarize import paired
from .stretch import cases, grade


class TestStudy(unittest.TestCase):
    def test_masked_donors(self):
        def mock_capture(engine, seqs, masks, dest, meta):
            self.assertEqual(len(seqs), len(set(meta["ids"])))
            self.assertEqual(sum(np.count_nonzero(m) for m in masks), len(seqs) * 512)
            for seq, vm in zip(seqs, masks):
                self.assertEqual(len(vm), len(seq))
                self.assertFalse(vm[:3].any())
                self.assertTrue(vm[3] and vm[-1])

        with (
            TemporaryDirectory() as d,
            patch("hyperlab.trace_study.capture.capture", mock_capture),
        ):
            out = Path(d)
            for name in ["python", "control", "deduction", "falsification"]:
                bank = [
                    dict(
                        id=f"{name}-{i}",
                        prompt_ids=[1, 2, 3],
                        gen_ids=[4] * (420 if i == 16 else 660),
                        stop_reason="eos" if i else "cap_hit",
                        text="</think>test",
                    )
                    for i in range(17)
                ]
                (out / f"donor_{name}.json").write_text(json.dumps(bank))
            for n in ["control", "python", "mixed", "py1", "py4", "py8"]:
                extract(None, n, out)

    def test_legacy_positions(self):
        # Same number of tokens but a different split permutation can pass length checks.
        def mock_load(*args, batch_size, **kwargs):
            def bucket(a, b):
                return dict(
                    T=4,
                    ids_np=np.ones((2, 4), np.int32),
                    valid_A=np.array(a),
                    valid_B=np.array(b),
                )

            if batch_size == 24:
                return [bucket([1, 2, 3], [5, 6])]
            return [bucket([1, 2], [5, 6, 7])]

        with (
            TemporaryDirectory() as d,
            patch("nt_routing_bakeoff._load_balanced_buckets", mock_load),
        ):
            path = Path(d)
            meta = dict(max_seq_len=4, corpus_spec="fake", max_traces=2, n_valid=5)
            (path / "meta.json").write_text(json.dumps(meta))
            np.savez(
                path / "tokens.npz",
                valid_A=np.arange(3),
                valid_B=np.arange(3, 5),
                ctrl_w=np.ones(5),
            )
            self.assertEqual(
                reconstruct_vault_token_positions(path).tolist(), [1, 2, 3, 1, 2]
            )
            np.savez(
                path / "tokens.npz",
                valid_A=np.arange(3),
                valid_B=np.arange(3, 5),
                ctrl_w=np.zeros(5),
            )
            with self.assertRaises(ValueError):
                reconstruct_vault_token_positions(path)
            np.savez(path / "tokens.npz", positions=np.asarray([1, 2, 1, 2, 3]))
            self.assertEqual(
                reconstruct_vault_token_positions(path).tolist(), [1, 2, 1, 2, 3]
            )

    def test_stretch(self):
        self.assertEqual(
            list(cases()),
            json.loads(Path(__file__).with_name("stretch.json").read_text()),
        )
        for case in cases():
            row = dict(stop_reason="eos", text="</think>" + case["answers"][0])
            self.assertTrue(grade(row, case)[0])
            self.assertFalse(grade(dict(row, stop_reason="cap_hit"), case)[0])

    def test_explicit_correction(self):
        c = dict(skill="falsification", answers=["1463"])
        row = dict(text="</think>1234 is wrong.\n**Answer: 1463**", stop_reason="eos")
        self.assertTrue(grade(row, c)[0])
        row["text"] = "</think>1463\n**Answer: 1234**"
        self.assertFalse(grade(row, c)[0])

    def test_standalone_line(self):
        c = dict(skill="deduction", answers=["TDFGJK"])
        row = dict(text="</think>TDFGKJ is invalid.\n**TDFGJK**", stop_reason="eos")
        self.assertTrue(grade(row, c)[0])
        row["text"] = "</think>TDFGJK\nTDFGKJ"
        self.assertFalse(grade(row, c)[0])

    def test_pairs(self):
        self.assertEqual(paired({"a": True}, {"a": True})["exact_two_sided"], 1.0)
        self.assertEqual(
            paired(dict.fromkeys(range(6), True), dict.fromkeys(range(6), False))[
                "exact_two_sided"
            ],
            0.03125,
        )


if __name__ == "__main__":
    unittest.main()
