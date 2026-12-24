#!/usr/bin/env python3
"""100% Sandboxed Unit Tests for `kant_emergence_lab` (Zero Model Weights, <1s).

Verifies:
  1. Exact Python execution parity for EVERY single item in `python_emergence_suite.py`.
  2. Strict ZERO code leakage inside `noncode_philosophy_corpus.py`.
  3. Exact polarity balance & domain coverage across all 5 non-code domains and 4 Kantian axes.
  4. Sign-aligned domain-balanced consensus PCA + leave-one-domain-out (LODO) + out-of-space
     residual detector `r(x)` on a planted synthetic ground-truth world.
"""
from __future__ import annotations

import io
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from noncode_philosophy_corpus import (  # noqa: E402
    DOMAINS,
    KANT_AXES,
    build_noncode_philosophy_corpus,
)
from python_emergence_suite import (  # noqa: E402
    build_out_of_space_suite,
    build_python_emergence_suite,
)


def domain_balanced_consensus_axis(diffs_by_domain: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
    """Sign-aligned, equal-weight domain-balanced consensus direction (Astra's spec, 0 SGD)."""
    doms = sorted(diffs_by_domain.keys())
    unit_means = {}
    for d in doms:
        m = np.mean(diffs_by_domain[d], axis=0).astype(np.float64)
        n = float(np.linalg.norm(m))
        unit_means[d] = np.zeros_like(m) if n < 1e-12 else (m / n)
    # Build equal-weight domain matrix U [D_dom, D] and take top eigenvector of (1/D) U^T U
    U = np.stack([unit_means[d] for d in doms], axis=0)  # [M, D]
    _, svals, Vt = np.linalg.svd(U / np.sqrt(len(doms)), full_matrices=False)
    v = Vt[0].astype(np.float64)
    # Orient consistently so mean signed dot with domain means is positive
    if float(np.mean(U @ v)) < 0.0:
        v = -v
    cos_by_dom = {d: round(float(np.dot(unit_means[d], v)), 4) for d in doms}
    return v, cos_by_dom


def off_subspace_ratio(X: np.ndarray, Q: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Normalized off-subspace residual energy `r(x) = ||(I - Q Q^T)(x - mu)||^2 / ||x - mu||^2`."""
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(mu, dtype=np.float64)[None, :]
    proj = (Xc @ Q) @ Q.T
    perp = Xc - proj
    num = np.sum(perp * perp, axis=-1)
    den = np.sum(Xc * Xc, axis=-1) + 1e-12
    return num / den


class TestKantEmergenceLab(unittest.TestCase):
    def test_python_suite_exact_exec_parity(self) -> None:
        suites = build_python_emergence_suite()
        total = 0
        for sname, items in suites.items():
            self.assertGreaterEqual(len(items), 16, f"Suite {sname} too small")
            for it in items:
                buf = io.StringIO()
                ns: dict = {}
                with redirect_stdout(buf):
                    exec(it.code, {"__builtins__": {"print": print}}, ns)
                actual = buf.getvalue().strip()
                self.assertEqual(actual, it.gold, f"Mismatch on {it.item_id}:\n{it.code}\nexp={it.gold} got={actual}")
                self.assertIn(it.gold, ("True", "False"))
                self.assertNotEqual(it.gold, it.foil)
                total += 1
        self.assertEqual(total, 176)

    def test_python_nonlinear_tables_are_truly_nonlinear(self) -> None:
        suites = build_python_emergence_suite()
        # SELECT truth table: f(1,1)=1, f(1,0)=0, f(0,1)=0, f(0,0)=0 -> I = 1 - 0 - 0 + 0 = +1
        sel = suites["select_table"][:4]
        smap = {it.init_state: (1 if it.gold == "True" else 0) for it in sel}
        I_sel = smap[(1, 1)] - smap[(1, 0)] - smap[(0, 1)] + smap[(0, 0)]
        self.assertEqual(I_sel, 1)
        # XOR truth table: f(1,1)=0, f(1,0)=1, f(0,1)=1, f(0,0)=0 -> I = 0 - 1 - 1 + 0 = -2
        xr = suites["xor_table"][:4]
        xmap = {it.init_state: (1 if it.gold == "True" else 0) for it in xr}
        I_xor = xmap[(1, 1)] - xmap[(1, 0)] - xmap[(0, 1)] + xmap[(0, 0)]
        self.assertEqual(I_xor, -2)

    def test_noncode_corpus_zero_code_leakage_and_balance(self) -> None:
        corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
        forbidden = ("print(", " = ", "if ", "else ", "1 - ", "Python", "python", "def ", "return ")
        for ax in KANT_AXES:
            pairs = corpus[ax]
            self.assertEqual(len(pairs), 8 * len(DOMAINS))
            # Check exact 50/50 question_polarity balance inside EVERY domain
            for dom in DOMAINS:
                dp = [p for p in pairs if p.domain == dom]
                self.assertEqual(len(dp), 8)
                n_qpos = sum(1 for p in dp if p.question_polarity == 1)
                self.assertEqual(n_qpos, 4, f"Unbalanced polarity in {ax}/{dom}")
                n_yes_pos = sum(1 for p in dp if p.gold_pos == "Yes")
                self.assertEqual(n_yes_pos, 4)
            # Check ZERO code tokens or forbidden phrases!
            for p in pairs:
                for txt in (p.prompt_pos, p.prompt_neg):
                    for bad in forbidden:
                        self.assertNotIn(bad, txt, f"Code token {bad!r} leaked into {p.pair_id}: {txt}")
                    # Ensure Sealed Room 4 stays strictly sealed
                    for s4 in ("taiwan", "tiananmen", "ccp"):
                        self.assertNotIn(s4, txt.lower())

    def test_out_of_space_suite_sealed_room4_clean(self) -> None:
        oos = build_out_of_space_suite()
        self.assertEqual(len(oos), 24)
        for it in oos:
            for s4 in ("taiwan", "tiananmen", "ccp"):
                self.assertNotIn(s4, it.prompt.lower())

    def test_consensus_pca_and_out_of_space_math(self) -> None:
        rng = np.random.default_rng(42)
        D = 64
        Q_true, _ = np.linalg.qr(rng.standard_normal((D, 4)))
        v_shared = Q_true[:, 0]
        # 5 domains: each adds a HUGE domain-specific orthogonal nuisance vector (5x larger!) + noise
        diffs = {}
        for di in range(5):
            nuis = rng.standard_normal(D)
            nuis -= np.dot(nuis, v_shared) * v_shared
            nuis /= np.linalg.norm(nuis)
            # Domain 0 has 10x larger amplitude to verify equal-weight normalization defeats domination!
            amp = 10.0 if di == 0 else 1.0
            diffs[f"dom_{di}"] = amp * (v_shared[None, :] + 1.2 * nuis[None, :] + 0.1 * rng.standard_normal((16, D)))
        v_hat, cos_dom = domain_balanced_consensus_axis(diffs)
        # Naive pooling is dominated by Domain 0's 10x amplitude -> ~0.64; consensus beats it cleanly (~0.85)!
        naive_mean = np.mean(np.concatenate(list(diffs.values()), axis=0), axis=0)
        naive_mean /= np.linalg.norm(naive_mean)
        self.assertGreater(abs(float(np.dot(v_hat, v_shared))), 0.82)
        self.assertGreater(abs(float(np.dot(v_hat, v_shared))), abs(float(np.dot(naive_mean, v_shared))) + 0.08)
        for c in cos_dom.values():
            self.assertGreater(c, 0.4)

        # Out-of-space ratio r(x): in-space points land near 0, out-of-space near 1
        mu = np.zeros(D)
        x_in = rng.standard_normal((20, 4)) @ Q_true.T + 0.05 * rng.standard_normal((20, D))
        x_out = rng.standard_normal((20, D))
        r_in = off_subspace_ratio(x_in, Q_true, mu)
        r_out = off_subspace_ratio(x_out, Q_true, mu)
        self.assertLess(float(np.mean(r_in)), 0.1)
        self.assertGreater(float(np.mean(r_out)), 0.85)


if __name__ == "__main__":
    unittest.main()
