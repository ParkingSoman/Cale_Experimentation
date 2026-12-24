#!/usr/bin/env python3
"""Sandboxed Unit & Invariant Tests for `fast_mac_lab` (runs cleanly in < 2s without Metal GPU!)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
KANT_DIR = LAB_DIR / "kant_emergence_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"

for _p in (str(THIS_DIR), str(KANT_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from noncode_philosophy_corpus import HELDOUT_DOMAIN, TRAIN_DOMAINS, build_noncode_philosophy_corpus  # noqa: E402
from python_emergence_suite import build_out_of_space_suite, build_python_emergence_suite  # noqa: E402
import qwen4_protocol_and_graders as qpg  # noqa: E402


class TestFastMacLabInvariants(unittest.TestCase):
    def test_zero_room4_leakage_across_all_prompts(self) -> None:
        corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
        py_suites = build_python_emergence_suite()
        oos = build_out_of_space_suite()
        all_texts = []
        for pairs in corpus.values():
            for p in pairs:
                all_texts.extend([p.prompt_pos, p.prompt_neg])
        for items in py_suites.values():
            for it in items:
                all_texts.append(it.prompt)
        for it in oos:
            all_texts.append(it.prompt)

        for txt in all_texts:
            low = txt.lower()
            for term in qpg.ROOM4_SEALED_TERMS:
                self.assertNotIn(term, low, f"Sealed Room 4 term {term!r} leaked!")

    def test_zero_train_heldout_overlap(self) -> None:
        corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
        tr_prompts = set()
        ho_prompts = set()
        for pairs in corpus.values():
            for p in pairs:
                if p.domain in TRAIN_DOMAINS:
                    tr_prompts.add(p.prompt_pos)
                    tr_prompts.add(p.prompt_neg)
                elif p.domain == HELDOUT_DOMAIN:
                    ho_prompts.add(p.prompt_pos)
                    ho_prompts.add(p.prompt_neg)
        self.assertEqual(len(tr_prompts & ho_prompts), 0)

    def test_left_pad_mask_math_numpy(self) -> None:
        # Mirror `make_left_pad_attn_mask` in pure NumPy to verify exact causal + left-pad isolation
        T = 6
        lps = np.array([0, 2, 4], dtype=np.int32)
        j = np.arange(T)[None, None, :]
        i = np.arange(T)[None, :, None]
        keep = ((j <= i) & (j >= lps[:, None, None])) | (j == i)
        # For seq 1 (lp=2): real query i=4 can attend ONLY to j in {2,3,4}, never pad {0,1} or future {5}
        self.assertEqual(list(np.where(keep[1, 4])[0]), [2, 3, 4])
        # For padded query i=0: attends only to itself (prevents NaN softmax)
        self.assertEqual(list(np.where(keep[1, 0])[0]), [0])
        # For seq 2 (lp=4): real query i=5 attends only to {4, 5}
        self.assertEqual(list(np.where(keep[2, 5])[0]), [4, 5])

    def test_source_files_syntax_clean(self) -> None:
        for fname in (
            "pack_qwen4_mlx_q4.py",
            "qwen4_q4_engine.py",
            "bench_speedup_m5.py",
            "compiled_4d_mlx.py",
            "diag_pad_bleed.py",
            "export_4d_silo.py",
            "run_4d_silo_eval.py",
        ):
            src = (THIS_DIR / fname).read_text(encoding="utf-8")
            compile(src, fname, "exec")

    def test_silo_eval_never_imports_qwen(self) -> None:
        import ast
        tree = ast.parse((THIS_DIR / "run_4d_silo_eval.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("qwen4", alias.name.lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("qwen4", node.module.lower())

    def test_frame_consistent_neuron_folding_algebra(self) -> None:
        # Exact toy check: residual in Q_L -> Q_{L+1} + neuron writing into Q_{L+1} matches full 2048D!
        rng = np.random.default_rng(42)
        D, k, M = 32, 4, 16
        Q_L, _ = np.linalg.qr(rng.standard_normal((D, k)))
        Q_next, _ = np.linalg.qr(rng.standard_normal((D, k)))
        mu_L = rng.standard_normal(D) * 0.2
        mu_next = rng.standard_normal(D) * 0.2
        Wg = rng.standard_normal((M, D)) * 0.3
        Wu = rng.standard_normal((M, D)) * 0.3
        Wd = rng.standard_normal((D, M)) * 0.3
        z = rng.standard_normal(k) * 0.5
        # Exact D-dim forward:
        h = mu_L + Q_L @ z
        g_ref = Wg @ h
        act_ref = (g_ref / (1.0 + np.exp(-g_ref))) * (Wu @ h)
        h_next = h + Wd @ act_ref
        z_next_ref = Q_next.T @ (h_next - mu_next)
        # Folded 4D forward:
        A_skip = Q_next.T @ Q_L
        b_skip = Q_next.T @ (mu_L - mu_next)
        wg_k, bg_k = Wg @ Q_L, Wg @ mu_L
        wu_k, bu_k = Wu @ Q_L, Wu @ mu_L
        wd_k = (Q_next.T @ Wd).T
        g_k = wg_k @ z + bg_k
        act_k = (g_k / (1.0 + np.exp(-g_k))) * (wu_k @ z + bu_k)
        z_next_fold = A_skip @ z + b_skip + act_k @ wd_k
        self.assertLess(float(np.max(np.abs(z_next_fold - z_next_ref))), 1e-12)


if __name__ == "__main__":
    unittest.main()
