"""Specialist summaries keep the raw score and report strict passes separately."""
import unittest

from .run import _grade_and_summarize_suite


class TestGradeSummary(unittest.TestCase):
    def test_stop_and_thought_closure(self):
        rows = [
            {"id": "math-00", "text": "</think>FINAL: 1170", "stop_reason": "eos"},
            {"id": "math-01", "text": "</think>FINAL: 360/41", "stop_reason": "repeat_ngram_loop"},
            {"id": "math-02", "text": "FINAL: 200", "stop_reason": "eos"},
            {"id": "math-03", "text": "</think>FINAL: 9", "stop_reason": "eos"},
        ]
        result = _grade_and_summarize_suite("math_24", rows)
        self.assertEqual((result["passed"], result["total"], result["pct"]), (3, 4, 75.0))
        self.assertEqual((result["raw_passed"], result["strict_passed"]), (3, 1))
        self.assertEqual([r["passed"] for r in result["items"]], [True, True, True, False])
        self.assertEqual([r["raw_passed"] for r in result["items"]], [True, True, True, False])
        self.assertEqual([r["strict_passed"] for r in result["items"]], [True, False, False, False])

    def test_missing_stop(self):
        row = {"id": "math-03", "text": "</think>FINAL: 8"}
        result = _grade_and_summarize_suite("math_24", [row])
        self.assertEqual((result["passed"], result["strict_passed"]), (1, 0))

    def test_summary_log_keeps_original_prefix(self):
        from .run import _format_suite_score

        summary = _grade_and_summarize_suite("math_24", [
            {"id": "math-03", "text": "</think>FINAL: 8", "stop_reason": "cap_hit"},
        ])
        self.assertEqual(_format_suite_score(summary), "1/1 (100.0%) raw, strict=0/1")
