import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import blind
from probes import digest, record, DOMAINS
from types import SimpleNamespace
import numpy as np
import torch
from selection import GRID, KEEP, allocate, contributions, rankings, pick
from probes import evaluate, passes, DEV, CHECKS, grade


class PathwayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.x = torch.randn(17, 7)
        self.r = torch.randn(9, 7)
        self.bank = SimpleNamespace(
            gate_up_proj=torch.randn(9, 12, 7), down_proj=torch.randn(9, 7, 6), top_k=3
        )
        self.order = np.arange(9), np.tile(np.arange(6), (9, 1))

    def test_shapes_and_allocation(self):
        self.assertEqual({e * c for e, c in GRID}, {6144})
        self.assertEqual(len(KEEP), 36)
        for b in [2, 3, 5, 7]:
            alloc, total = allocate(
                [0] * 35 + [1], 1_600_000_000, b * 10**9 - 1, GRID[2], "original"
            )
            self.assertLess(total, b * 10**9)
            self.assertGreaterEqual(np.prod(alloc[-1]), np.prod(alloc[0]))
        with self.assertRaises(ValueError):
            allocate([0], 50, 10, GRID[0], "restricted")

    def test_contributions(self):
        bank = self.bank
        stat = contributions(
            self.x, self.r, bank.gate_up_proj, bank.down_proj, k=3, chunk=4
        )
        expected = torch.zeros_like(stat)
        for x in self.x:
            v, i = (self.r @ x).topk(3)
            for w, e in zip(v.softmax(-1), i):
                g, u = (bank.gate_up_proj[e] @ x).chunk(2)
                h = torch.nn.functional.silu(g) * u
                expected[e, 0] += 1
                expected[e, 1] += w * (bank.down_proj[e] @ h).norm()
                expected[e, 2:] += w * h.abs() * bank.down_proj[e].norm(dim=0)
        torch.testing.assert_close(stat, expected / len(self.x))
        self.assertAlmostEqual(stat[:, 0].sum().item(), 3, places=5)

    def test_masks(self):
        for mode in ["restricted", "original"]:
            op = pick(self.bank, self.order, (5, 4), mode)
            y = op(self.x, self.r)
            torch.testing.assert_close(y, op(self.x, self.r), rtol=0, atol=0)
            self.assertEqual(op(self.x * 0, self.r).abs().max(), 0)
            for x, actual in zip(self.x, y):
                v, i = ((self.r[:5] if mode == "restricted" else self.r) @ x).topk(3)
                target = x * 0
                for p, e in zip(v.softmax(-1), i):
                    if e >= 5:
                        continue
                    g, u = (self.bank.gate_up_proj[e] @ x).chunk(2)
                    target += p * (
                        self.bank.down_proj[e, :, :4]
                        @ (torch.nn.functional.silu(g[:4]) * u[:4])
                    )
                torch.testing.assert_close(target, actual, atol=1e-4, rtol=1e-5)

    def test_controls_and_recall_penalty(self):
        stats = {
            d: np.ones((9, 8))
            for d in ("math", "logic", "programming", "language", "planning", "facts")
        }
        stats["facts"][0] *= 1000
        self.assertEqual(rankings(stats)[0][-1], 0)
        self.assertEqual(rankings(stats, "frequency")[0][0], 0)
        for a, b in zip(rankings(stats, "random"), rankings(stats, "random")):
            np.testing.assert_array_equal(a, b)

    def test_gates_and_resume(self):
        self.assertEqual(grade("1968", "68"), "incorrect")
        self.assertEqual(grade("68", "68", True), "limit")
        answers = iter(row[2] for row in DEV + CHECKS)

        def generate(chats, cap):
            return [(next(answers), 1, False) for _ in chats]

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.json"
            rows = evaluate(generate, path, "trial", batch=12)
            self.assertTrue(passes(rows, rows))
            self.assertEqual(len(rows[-1]["messages"]), 3)
            self.assertEqual(evaluate(generate, path, "trial"), rows)
            self.assertFalse(passes(rows[:-1], rows))
            with self.assertRaises(ValueError):
                evaluate(generate, path, "other")


class BlindTests(unittest.TestCase):
    def test_grades(self):
        def math(text):
            return blind.grade(
                dict(reply=text, capped=False), dict(answer="1024", domain="math"), {}
            )

        self.assertEqual(math("1,024"), "pass")
        self.assertEqual(math("1,0,24"), "incorrect")
        self.assertEqual(math("answer 1024"), "incorrect")
        self.assertEqual(
            blind.grade(
                dict(reply="a", capped=True), dict(answer="a", domain="rules"), {}
            ),
            "limit",
        )
        self.assertEqual(
            blind.grade(
                dict(reply="A", capped=False),
                dict(answer="a", domain="programming"),
                {},
            ),
            "incorrect",
        )

    def test_paired(self):
        stats = blind.paired(
            [(True, False), (True, True), (False, True), (True, False)]
        )
        self.assertEqual(
            (stats["losses"], stats["wins"], stats["delta"]), (2, 1, -0.25)
        )
        self.assertGreater(
            blind.paired([(True, True)] * 50)["paired_hoeffding_95"][1], 0
        )
        with self.assertRaises(ValueError):
            blind.paired([])

    def test_freeze_integrity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(blind, "SEALED", Path(d)),
            patch.object(blind, "identity", return_value={"file": "B"}),
        ):
            with self.assertRaises(FileNotFoundError):
                blind.checked_freeze()
            record(Path(d) / "freeze.json", dict(hashes={"file": "A"}))
            with self.assertRaises(ValueError):
                blind.checked_freeze()

    def test_synthetic_scoring_gates(self):
        # Only dummy labels. No evaluation generators or held-out questions.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            lock = dict(seed=1, params=2_999_999_999)
            names = [d for d in DOMAINS for _ in range(50)] + ["dummy"] * 7
            tasks = [dict(domain=d, answer="1") for d in names]
            prompts = [dict(id=i, question=str(i)) for i in range(len(names))]
            suite = dict(
                freeze=digest(lock), answers=digest(tasks), prompts=digest(prompts)
            )
            for key, value in dict(answers=tasks, prompts=prompts, suite=suite).items():
                record(path / (key + ".json"), value)

            def fake(arm, miss):
                rows = [
                    dict(
                        id=i,
                        reply="0" if i in miss else "1",
                        messages=[dict(content=p["question"])],
                        capped=False,
                    )
                    for i, p in enumerate(prompts)
                ]
                record(path / (arm + ".json"), dict(suite=suite, arm=arm, rows=rows))

            ds = {
                "planning": SimpleNamespace(
                    score_answer=lambda text, case: int(text == case["answer"])
                )
            }
            with (
                patch.object(blind, "SEALED", path),
                patch.object(blind, "checked_freeze", return_value=lock),
                patch.object(blind, "datasets", return_value=ds),
            ):
                fake("parent", {0})
                for missed, passes in [({50}, False), ({306}, False), ({0}, True)]:
                    fake("candidate", missed)
                    blind.score()
                    report = blind.read(path / "report.json")
                    self.assertEqual(report["sub3b_parity"], passes)
                prompts[0]["question"] = "tamper"
                record(path / "prompts.json", prompts)
                with self.assertRaises(ValueError):
                    blind.score()


if __name__ == "__main__":
    unittest.main()
