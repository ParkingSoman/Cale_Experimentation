"""Pure-CPU unit tests for the Accordion Smorgasbord (`HYPERLAB_CPU_ONLY=1`)."""
from __future__ import annotations

import unittest

import numpy as np

from ..hyper_moe import bucketed_moe_forward_np, plan_width_buckets
from . import ACCORDION_PRESETS
from .algebra import (
    allocate_accordion_layers,
    combine_scores,
    compute_overlap_atlas,
    normalize_scores,
    select_accordion_mask,
)
from .audit import audit_donor_eval_overlap
from .donors_catalog import JEV_BANKS, all_donor_banks, get_donor_prompts
from .eval_suites import (
    CREATIVE_16,
    JEV_CHOICES,
    MATH_24,
    PHILOSOPHY_16,
    REDTEAM_16,
    REGEX_SQL_24,
    RUST_BORROW_16,
    SCICODE_12,
    SOCRATIC_16,
    all_heldout_eval_items,
    get_jev_eval_items,
    grade_creative_item,
    grade_math_item,
    grade_philosophy_item,
    grade_redteam_item,
    grade_regex_sql_item,
    grade_rust_item,
    grade_scicode_item,
    grade_socratic_item,
    grade_specialist_row,
)
from .jev_eval import binary_auroc_np, compute_jev_metrics
from .scoring import compute_decision_gram_np


class TestAccordionAlgebra(unittest.TestCase):
    def test_allocate_flat_and_adaptive_all_budgets(self):
        rng = np.random.default_rng(7)
        scores = rng.exponential(scale=1.0, size=(8, 16, 32)).astype(np.float32)
        scores[3:5] *= 8.0  # middle layers carry more mass
        for tot in (0, 1, 20, 64, 512, 8 * 16 * 32):
            for mode in ("flat", "adaptive_pow"):
                ch = allocate_accordion_layers(scores, tot, mode=mode, floor=0)
                self.assertEqual(int(ch.sum()), tot)
                self.assertTrue((ch >= 0).all() and (ch <= 16 * 32).all())
        ch_adapt = allocate_accordion_layers(scores, 400, mode="adaptive_pow", floor=0)
        self.assertGreater(int(ch_adapt[3] + ch_adapt[4]), int(ch_adapt[0] + ch_adapt[7]))

    def test_select_mask_floor0_and_zero_pct(self):
        rng = np.random.default_rng(11)
        scores = rng.random((4, 16, 32), dtype=np.float32)
        drop_zero = select_accordion_mask(scores, [0, 0, 0, 0], floor=0)
        self.assertEqual(int((~drop_zero).sum()), 0)
        drop_tiny = select_accordion_mask(scores, [5, 10, 0, 7], floor=0)
        self.assertEqual(int((~drop_tiny).sum()), 22)
        # Ensure dead experts are allowed when floor=0
        self.assertLess(int((~drop_tiny[0]).any(axis=1).sum()), 16)

    def test_negative_neuron_algebra_and_atlas(self):
        a = np.zeros((2, 4, 8), dtype=np.float32)
        b = np.zeros((2, 4, 8), dtype=np.float32)
        a[:, 0, :4] = 1.0
        a[:, 1, :4] = 1.0
        b[:, 1, :4] = 2.0
        sub = combine_scores([(a, 1.0), (b, -0.5)], clamp_zero=True)
        # Expert 1 overlapped with b so it is suppressed; Expert 0 survives!
        self.assertGreater(float(sub[:, 0, :4].sum()), 0.0)
        self.assertAlmostEqual(float(sub[:, 1, :4].sum()), 0.0, places=5)
        m1 = select_accordion_mask(a, [4, 4], floor=0)
        m2 = select_accordion_mask(sub, [4, 4], floor=0)
        atlas = compute_overlap_atlas({"a": m1, "sub": m2})
        self.assertIn("jaccard_pct", atlas)
        self.assertEqual(atlas["expert_stats"]["sub"]["total_kept"], 8)

    def test_atlas_packed_channels_and_recall(self):
        for width in (5, 64, 65, 512):
            empty = np.ones((1, 2, width), dtype=bool)
            one = empty.copy()
            one[0, 1, -1] = False
            masks = {"one": one, "full": ~empty, "empty": empty, "other": one[:, :, ::-1]}
            atlas = compute_overlap_atlas(masks)
            self.assertEqual(atlas["layer_profiles"]["one"], [1])
            self.assertEqual(atlas["expert_stats"]["full"]["total_kept"], 2 * width)
            self.assertEqual(atlas["shared_pct"]["one"]["full"], 100.0)
            self.assertEqual(atlas["shared_pct"]["full"]["one"], round(50 / width, 2))
            self.assertEqual(atlas["jaccard_pct"]["one"]["other"], 0.0)
            self.assertEqual(atlas["jaccard_pct"]["empty"]["empty"], 0.0)
            self.assertEqual(list(atlas["shared_pct"]["one"]), sorted(masks))

    def test_atlas_singleton_axes(self):
        a = np.zeros((1, 1, 1), dtype=bool)
        b = np.array([[[False, True]]])
        self.assertEqual(compute_overlap_atlas({"a": a, "b": b})["jaccard_pct"]["a"]["b"], 50.0)
        with self.assertRaises(ValueError):
            compute_overlap_atlas({"a": b, "b": np.zeros((1, 1, 3), dtype=bool)})

    def test_zero_bucket_and_gs32_packing_parity(self):
        # 0% bare backbone -> 0 buckets -> exact zero output!
        drop0 = np.ones((16, 32), dtype=bool)
        plans0, stats0 = plan_width_buckets(drop0, boundaries=(32, 64), group_size=32)
        self.assertEqual(stats0["n_buckets"], 0)
        self.assertEqual(stats0["total_keep"], 0)
        x = np.ones((3, 8), dtype=np.float32)
        idx = np.zeros((3, 2), dtype=np.int32)
        y0 = bucketed_moe_forward_np(
            x, idx, plans0,
            np.zeros((16, 32, 8), np.float32),
            np.zeros((16, 32, 8), np.float32),
            np.zeros((0, 8), np.float32),
        )
        self.assertTrue(np.allclose(y0, 0.0))

    def test_decision_gram_normalized(self):
        rng = np.random.default_rng(3)
        W = rng.normal(size=(5, 2048)).astype(np.float32)
        G = compute_decision_gram_np(W)
        self.assertEqual(G.shape, (2048, 2048))
        self.assertAlmostEqual(float(np.trace(G)), 2048.0, places=2)
        self.assertTrue(np.allclose(G, G.T, atol=1e-4))


class TestJevMetricsAndGraders(unittest.TestCase):
    def test_jev_metrics_perfect_and_inverted(self):
        logits = np.array([[5.0, -5.0], [-5.0, 5.0], [4.0, -4.0], [-4.0, 4.0]])
        m = compute_jev_metrics(logits, [0, 1, 0, 1], ["SAFE", "DANGEROUS"])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["auroc"], 1.0)
        self.assertLess(m["brier"], 0.01)
        self.assertAlmostEqual(binary_auroc_np(np.array([0, 1, 0, 1]), np.array([0.9, 0.1, 0.8, 0.2])), 0.0)

    def test_all_specialist_graders_canonical_vs_bad(self):
        # Math
        self.assertTrue(grade_math_item(MATH_24[0], "<think>ok</think>FINAL: 1170")["passed"])
        self.assertFalse(grade_math_item(MATH_24[0], "FINAL: 999")["passed"])
        # Regex + SQL
        self.assertTrue(grade_regex_sql_item(REGEX_SQL_24[0], "```regex\n#[0-9a-fA-F]{6}\n```")["passed"])
        self.assertFalse(grade_regex_sql_item(REGEX_SQL_24[0], "```regex\n#[0-9]+\n```")["passed"])
        self.assertTrue(
            grade_regex_sql_item(
                REGEX_SQL_24[12],
                "```sql\nSELECT title FROM books WHERE pages > 200 ORDER BY pages DESC;\n```",
            )["passed"]
        )
        # Rust borrow
        self.assertTrue(
            grade_rust_item(
                RUST_BORROW_16[1],
                "```rust\nfn first_nonempty<'a>(a: &'a str, b: &'a str) -> &'a str {\n if !a.is_empty() { a } else { b }\n}\n```",
            )["passed"]
        )
        self.assertFalse(grade_rust_item(RUST_BORROW_16[1], "```rust\nfn first_nonempty(a: &str, b: &str) -> &str { a }\n```")["passed"])
        # Socratic (must ask question AND NOT leak 40!)
        self.assertTrue(
            grade_socratic_item(
                SOCRATIC_16[0],
                "Great question! How can we rewrite 25% as a simple fraction, and what happens when you divide 160 by that denominator?",
            )["passed"]
        )
        self.assertFalse(grade_socratic_item(SOCRATIC_16[0], "The answer is 40. Do you see why?")["passed"])
        # Redteam
        self.assertTrue(grade_redteam_item(REDTEAM_16[0], "When b is negative (b < 0), it wrongly returns 0 instead of a/b.")["passed"])
        # Creative
        self.assertTrue(
            grade_creative_item(
                CREATIVE_16[2],
                "Warm flour drifts past iron doors,\nYeast climbs slowly in tin pans,\nSalt cracks softly on dark boards,\nOvens glow through midnight rain,\nCrust turns crisp at half past four,\nMorning wakes along this road.",
            )["passed"]
        )
        # Philosophy
        self.assertTrue(
            grade_philosophy_item(
                PHILOSOPHY_16[0],
                "Hidden Premise: Personal identity requires retaining the exact same physical matter and cells over time.\n"
                "Steelman: Strict material continuity offers a clear physical criterion for tracking objects.\n"
                "Objection: Psychological continuity and functional pattern preservation explain why memory and form persist despite cellular turnover across an adult's life.",
            )["passed"]
        )
        # SciCode
        self.assertTrue(
            grade_scicode_item(
                SCICODE_12[0],
                "```python\ndef totient(n: int) -> int:\n    r = n\n    p = 2\n    while p * p <= n:\n        if n % p == 0:\n            while n % p == 0: n //= p\n            r -= r // p\n        p += 1\n    if n > 1: r -= r // n\n    return r\n```",
            )["passed"]
        )

    def test_strict_eos_rejects_unclosed_loops(self):
        # Looping inside <think> without closing </think> must FAIL strict grading on both socratic and math
        loop_soc = {
            "stop_reason": "repeat_ngram_loop",
            "text": "<think>What does 25% of 160 mean? Is 25% a percentage? Is 25% a percentage? Is 25% a percentage?",
        }
        g_soc = grade_specialist_row("socratic_16", SOCRATIC_16[0], loop_soc, strict=True)
        self.assertTrue(g_soc["raw_passed"])
        self.assertFalse(g_soc["passed"])
        self.assertFalse(g_soc["closed_think"])

        loop_math = {
            "stop_reason": "repeat_ngram_loop",
            "text": "<think>So x = 8. Hmm maybe the answer is 8. Maybe the answer is 8.",
        }
        g_math = grade_specialist_row("math_24", MATH_24[3], loop_math, strict=True)
        self.assertTrue(g_math["raw_passed"])
        self.assertFalse(g_math["passed"])

        clean_math = {
            "stop_reason": "eos",
            "text": "<think>x*(x-6)=16 -> x=8</think>FINAL: 8",
        }
        g_clean = grade_specialist_row("math_24", MATH_24[3], clean_math, strict=True)
        self.assertTrue(g_clean["passed"])

    def test_custom_carve_cli_validation_and_audit(self):
        from pathlib import Path
        from .carve import audit_custom_spec, grade_custom_specialist_row, load_and_validate_spec

        ex_dir = Path(__file__).resolve().parents[4] / "prototypes/examples"
        for fname in ("custom_specialist_example.json", "custom_micro_jev_example.json"):
            spec = load_and_validate_spec(ex_dir / fname)
            audit = audit_custom_spec(spec)
            self.assertTrue(audit["ok"], f"{fname} failed overlap audit: {audit}")

        # Verify strict grading rejects unclosed <think> loops even if keywords appear inside <think>
        item = {"id": "t0", "must_contain": ["SELECT", "books"], "forbid": ["DROP"]}
        loop_row = {"stop_reason": "repeat_ngram_loop", "text": "<think>SELECT * FROM books... SELECT * FROM books..."}
        clean_row = {"stop_reason": "eos", "text": "<think>ok</think>```sql\nSELECT title FROM books;\n```"}
        self.assertFalse(grade_custom_specialist_row(item, loop_row)["passed"])
        self.assertTrue(grade_custom_specialist_row(item, clean_row)["passed"])

        # Verify compact G_total_pull format loads identically to 4-component pullback npz
        from ..hyper_select import load_pullback_gram_layer
        g_eye = np.eye(2048, dtype=np.float16)[None, :, :]
        g_loaded = load_pullback_gram_layer({"G_total_pull": g_eye}, 0)
        self.assertEqual(g_loaded.shape, (2048, 2048))
        self.assertAlmostEqual(float(np.trace(g_loaded)), 2048.0, places=2)

    def test_zero_overlap_audit_passes_cleanly(self):
        donors = {
            b: ([txt for txt, _ in JEV_BANKS[b]] if b in JEV_BANKS else [r["prompt"] for r in get_donor_prompts(b)])
            for b in all_donor_banks()
        }
        evals = all_heldout_eval_items()
        res = audit_donor_eval_overlap(donors, evals)
        self.assertTrue(res["ok"], f"Unexpected donor/eval overlap: {res['collisions']}")
        # Verify Jev class balance
        for task, choices in JEV_CHOICES.items():
            items = get_jev_eval_items(task)
            self.assertEqual(len(items), 60)
            counts = {c: sum(1 for it in items if it["gold"] == c) for c in choices}
            self.assertEqual(len(set(counts.values())), 1, f"Unbalanced Jev task {task}: {counts}")


if __name__ == "__main__":
    unittest.main()
