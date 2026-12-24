#!/usr/bin/env python3
"""Sandboxed unit tests for `courier_blob_lab` (zero Metal/Colab required)."""
from __future__ import annotations

import unittest
import numpy as np

from adapter import InterventionSpec, ToyCourierModel
from basis import (
    audit_attention_alignment,
    build_jacobian_pullback_bases,
    build_matched_control_bases,
    build_steering_bases,
    collect_discover_traces,
    extract_steering_vectors,
    unit_vec,
)
from tasks import ALL_FACULTIES, PRIMARY_FACULTIES, build_benchmark, grade_yes_no_output


class TestCourierBlobLab(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = build_benchmark(n_per_faculty=6)
        self.model = ToyCourierModel(n_layers=4, d_model=24, d_mlp=48, seed=7)

    def test_zero_overlap_discover_heldout(self) -> None:
        disc_prompts = {it.prompt for it in self.bench["discover"]}
        held_prompts = {it.prompt for it in self.bench["heldout"]}
        self.assertTrue(disc_prompts.isdisjoint(held_prompts))

        disc_tags = {it.template_tag for it in self.bench["discover"]}
        held_tags = {it.template_tag for it in self.bench["heldout"]}
        self.assertTrue(disc_tags.isdisjoint(held_tags), f"Overlapping templates: {disc_tags & held_tags}")

        # Balanced Yes/No golds in every faculty & split
        for split in ("discover", "heldout"):
            for f in ALL_FACULTIES:
                golds = [it.gold for it in self.bench[split] if it.faculty == f]
                self.assertEqual(golds.count("Yes"), golds.count("No"), f"Imbalanced {split}/{f}")

    def test_exact_determinism_and_conservation(self) -> None:
        pids = self.model.encode_prompt(self.bench["heldout"][0].prompt)
        tr1 = self.model.forward_trace(pids)
        tr2 = self.model.forward_trace(pids)
        self.assertEqual(float(np.max(np.abs(tr1.logits_last - tr2.logits_last))), 0.0)

        eye_map = {L: np.eye(self.model.D, dtype=np.float64) for L in range(self.model.R)}
        tr_full = self.model.forward_trace(pids, iv=InterventionSpec(mode="mlp_write_blob", bases=eye_map))
        self.assertLess(float(np.max(np.abs(tr1.logits_last - tr_full.logits_last))), 1e-5)

        tr_global = self.model.forward_trace(pids, iv=InterventionSpec(mode="global_residual", bases=eye_map))
        self.assertLess(float(np.max(np.abs(tr1.logits_last - tr_global.logits_last))), 1e-5)

    def test_exact_jacobian_vjp_matches_finite_differences(self) -> None:
        pids = self.model.encode_prompt(self.bench["discover"][0].prompt)
        rng = np.random.default_rng(11)
        v_t = unit_vec(rng.standard_normal(self.model.D))
        target_L = self.model.R - 1
        pb = self.model.jacobian_pullback_last_pos(pids, target_layer=target_L, v_target=v_t)

        eps = 1e-6
        for probe_L in range(target_L + 1):
            d = unit_vec(rng.standard_normal(self.model.D))
            tr_p = self.model.forward_trace(
                pids, iv=InterventionSpec(mode="steer_mlp_write", steer_vecs={probe_L: d}, alpha=eps, layers=[probe_L], last_pos_only=True)
            )
            tr_m = self.model.forward_trace(
                pids, iv=InterventionSpec(mode="steer_mlp_write", steer_vecs={probe_L: d}, alpha=-eps, layers=[probe_L], last_pos_only=True)
            )
            fd = float(np.dot(v_t, tr_p.h_mean[target_L] - tr_m.h_mean[target_L]) / (2.0 * eps))
            vjp = float(np.dot(pb[probe_L], d))
            self.assertAlmostEqual(vjp, fd, places=5, msg=f"VJP mismatch at L={probe_L}: {vjp} vs {fd}")

    def test_basis_ranks_orthogonality_and_controls(self) -> None:
        traces = collect_discover_traces(self.model, self.bench["discover"])
        s_info = extract_steering_vectors(traces, ALL_FACULTIES, field="m_out")
        b1 = build_steering_bases(s_info, ("deduction",))
        b3 = build_steering_bases(s_info, PRIMARY_FACULTIES)
        b4 = build_steering_bases(s_info, ALL_FACULTIES)

        for L in range(self.model.R):
            self.assertEqual(b1["per_layer"][L].shape, (self.model.D, 1))
            self.assertEqual(b3["per_layer"][L].shape, (self.model.D, 3))
            self.assertEqual(b4["per_layer"][L].shape, (self.model.D, 4))
            # Orthonormality Q^T Q == I
            self.assertLess(float(np.max(np.abs(b3["per_layer"][L].T @ b3["per_layer"][L] - np.eye(3)))), 1e-10)
            self.assertLess(float(np.max(np.abs(b4["per_layer"][L].T @ b4["per_layer"][L] - np.eye(4)))), 1e-10)

        Q_jac, _ = build_jacobian_pullback_bases(self.model, self.bench["discover"], s_info, PRIMARY_FACULTIES, n_prompts_per_faculty=2)
        for L in range(self.model.R):
            self.assertEqual(Q_jac[L].shape, (self.model.D, 3))
            self.assertLess(float(np.max(np.abs(Q_jac[L].T @ Q_jac[L] - np.eye(3)))), 1e-10)

        ctrl3 = build_matched_control_bases(traces, k=3, field="m_out", seed=42)
        audit = audit_attention_alignment(self.model, self.bench["heldout"][:8], b3["per_layer"], ctrl3["random"])
        self.assertEqual(audit["k"], 3)
        self.assertGreaterEqual(audit["mean_mlp_in_Q"], 0.0)
        self.assertLessEqual(audit["mean_mlp_in_Q"], 1.0)

    def test_grader_yes_no(self) -> None:
        self.assertTrue(grade_yes_no_output("Yes.", "Yes", "No"))
        self.assertTrue(grade_yes_no_output("**No** — they conflict.", "No", "Yes"))
        self.assertFalse(grade_yes_no_output("Yes and No", "No", "Yes"))
        self.assertFalse(grade_yes_no_output("", "Yes", "No"))


if __name__ == "__main__":
    unittest.main()
