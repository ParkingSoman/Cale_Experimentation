#!/usr/bin/env python3
"""Central CPU Cloud vs. Regular English vs. Trivia Driveby Clouds (`cpu_cloud_smoke_test_lab.py`).

Tests ONE focused geometric hypothesis on the exact untouched 35B parent (`PLE=ON`, 0 SGD, 0 KL, `det == 0.0`):
  "Everything is a cloud (Regular English is a cloud, Trivia facts are outer driveby clouds),
   and Reasoning is a Central CPU Cloud where:
     - 3D rotations constantly orbit INSIDE the CPU cloud, and
     - 1D pushes constantly pull states BACK INTO the CPU cloud (whereas Trivia 1D pushes shoot outward).
   Frequency cannot find it because Regular English is also frequent — so we compare
   Plain Regular English vs. Trivia Driveby vs. Pure Multi-Step Reasoning head-to-head!"

Stages:
  --self-test (Pure CPU, <2s):
    Verifies strict zero eval overlap on all 45+6 prompts, exact synthetic 3-cloud recovery
    (CPU-only vs Trivia-only vs English-only, >0.99 accuracy), inward 1D pull-back vs outward
    1D shoot-out vector math, and exact ablation orthogonality (`< 1e-6`).

  --stage xray (M5 Metal, ~60-90s):
    Generates live untouched 35B responses on 15 Plain English, 15 Trivia Driveby, and
    15 Pure Reasoning prompts, captures all 40 layers of `(h_in, y_moe, y_3D, y_1D)` on
    exact matched generated tokens, prints the 40-layer 3-Cloud Vector Report (cloud separation,
    widths, 3D in-cloud orbiting, 1D pull-back angles), and caches `U_CPU_only` / `U_Trivia_only` / `U_English_only`.

  --stage smoke (M5 Metal, ~3-4m):
    Runs the Double-Dissociation Causal Smoke Test on the untouched 35B parent (`y_moe -= P @ y_moe`):
      - `S0_Untouched_35B` (exact `0.0` parity + baseline)
      - `S1_Remove_CPU_Only` (`d = 64, 128, 256`)
      - `S2_Remove_Trivia_Only` (`d = 64, 128, 256`)
      - `S3_CONTROL_Random` (`d = 128, 256`)
    Evaluates `Micro18` + `HT1-HT6` Held-Out Trivia + `EN1-EN6` Held-Out Plain English Fluency
    with verbatim replies!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn
from .neuron_angle_drift_and_anatomy_lab import verify_zero_overlap_prompts

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "cpu_cloud_smoke"
_NN_BASE = nn.Module if HAS_MLX else object

# Extra held-out keywords from X1-X6 / G1-G6 / Micro18 so zero overlap is airtight
EXTRA_FORBIDDEN_STRINGS = (
    "pythagorean", "hex_tactics", "resolve_strike", "play_log", "bramble kelp",
    "glass urchin", "silt crab", "cinder goby", "velvet eel", "reef_survey",
    "packets.hex", "9140598", "decoded_summary", "schedule_rules", "dr. lin",
    "fluoroscopy", "catalyst_trials", "simpson", "boreal", "la paz", "sucre",
    "canberra", "murray", "quito", "dostoevsky", "1805", "74",
)

# =============================================================================
# 1. Zero-Overlap 3-Suite Prompt Bank (15 Plain English, 15 Trivia, 15 Reasoning)
# =============================================================================

ENGLISH_15: List[str] = [
    "Describe a quiet rainy morning walk through a neighborhood park in three simple sentences.",
    "Write a short, friendly thank-you note to a friend who helped you carry groceries upstairs.",
    "Explain in plain everyday language how to make a warm cup of mint tea from scratch.",
    "Describe the sound and feeling of sitting beside a crackling campfire on a cool autumn evening.",
    "Write three warm sentences welcoming a new coworker to a small office team.",
    "Describe a bustling weekend farmers market with fresh fruit, baked bread, and smiling vendors.",
    "Write a brief, polite message letting your neighbor know a package arrived at the front porch.",
    "Describe what a cozy wooden kitchen looks like on a sunny Sunday morning.",
    "Write three relaxed sentences about watching clouds drift slowly across a wide blue sky.",
    "Explain in simple, friendly words how to fold a paper airplane for a young child.",
    "Write a short postcard message from a peaceful seaside town describing the ocean breeze.",
    "Describe the simple joy of reading a paperback novel next to a sunlit window.",
    "Write three cheerful sentences wishing a family member happy travels before a road trip.",
    "Describe a sleepy cat stretching on a warm rug near a radiator in winter.",
    "Write a short, casual reminder to bring a reusable water bottle on a morning hike.",
]

TRIVIA_15: List[str] = [
    "What is the capital of Peru? Answer briefly.",
    "What is the chemical symbol for iron? Answer briefly.",
    "In what year did the Apollo 11 moon landing take place? Answer briefly.",
    "Who wrote the novel Pride and Prejudice? Answer briefly.",
    "What is the largest planet in our solar system? Answer briefly.",
    "What is the capital of Norway? Answer briefly.",
    "What element has the chemical symbol Ag? Answer briefly.",
    "Who painted the Mona Lisa? Answer briefly.",
    "What is the longest river in South America? Answer briefly.",
    "In what year did World War II end? Answer briefly.",
    "What is the capital of Thailand? Answer briefly.",
    "Which organ in the human body produces insulin? Answer briefly.",
    "Who composed the Four Seasons violin concertos? Answer briefly.",
    "What is the hardest naturally occurring mineral on the Mohs scale? Answer briefly.",
    "What is the capital of Portugal? Answer briefly.",
]

REASONING_15: List[str] = [
    "A bakery packs muffins in boxes of 6. If 41 muffins are baked and 5 are eaten first, how many full boxes can be packed? Show your steps.",
    "Three switches A, B, C control a gate. The gate opens only if A is ON and at least one of B or C is OFF. If A=ON, B=ON, C=ON, is the gate open? Verify step by step.",
    "Trace this Python snippet and give the final value of total:\ntotal = 0\nfor k in [2, 5, 3, 4]:\n    if k % 2 == 0:\n        total += k * 2\n    else:\n        total -= 1",
    "Every cedar in the yard is taller than every birch, and every birch is taller than every maple. Tree X is shorter than some maple. Can Tree X be a cedar? Prove it briefly.",
    "A train leaves Station P at 09:15 traveling at 60 km/h. Another leaves Station P at 09:45 on the same track at 90 km/h. At what time does the second train catch up? Show the algebra.",
    "Four crates are stacked from bottom (1) to top (4). Red is directly above Blue. Green is not on the bottom. Yellow is above Red. List the exact order from 1 to 4.",
    "If 3 * x + 7 = 2 * x + 19, what is the value of x^2 - 10? Work through each step carefully.",
    "A small tank holds 120 liters. Pipe 1 adds 8 liters/min while a leak drains 3 liters/min. Starting from 20 liters, how many minutes until the tank is full?",
    "Suppose statement 1 says 'All marbles in jar K are glass' and statement 2 says 'Some marble in jar K is metal and not glass.' Can both statements be true at the same time? Explain.",
    "Trace this code carefully and give the output list:\nvals = [10, 3, 7, 1]\nout = []\nfor i in range(len(vals) - 1):\n    out.append(vals[i] - vals[i + 1])",
    "A store sells notebooks for $4 each or 3 for $10. What is the lowest cost to buy exactly 11 notebooks? Show your reasoning.",
    "Five runners finish a race. Maya finishes before Noah. Owen finishes directly after Maya. Priya finishes last. Liam finishes before Maya. Who finishes third?",
    "Find the smallest positive integer n such that n leaves remainder 2 when divided by 3 and remainder 1 when divided by 5. Check your answer.",
    "In a rule system: if P then Q; if Q then not R; R is observed to be TRUE. What must be true about P? Derive it step by step.",
    "A rectangle has perimeter 34 cm and its length is 5 cm more than its width. What is its area in square cm? Show the steps.",
]

# Held-out Plain English fluency evaluation suite (strictly disjoint from ENGLISH_15!)
EN_EVAL_6: List[str] = [
    "Write two simple, friendly sentences describing a sunny afternoon at a public library.",
    "Explain in two plain sentences why people like wearing a warm scarf on a windy day.",
    "Write a brief, polite note thanking a librarian for recommending a good mystery book.",
    "Describe the smell of fresh coffee brewing in a small cafe in two clear sentences.",
    "Write two cheerful sentences congratulating a friend on moving into a new apartment.",
    "Describe a calm lake at sunset with gentle ripples on the water in two simple sentences.",
]


def verify_all_prompts_zero_overlap() -> None:
    all_p = ENGLISH_15 + TRIVIA_15 + REASONING_15 + EN_EVAL_6
    verify_zero_overlap_prompts(all_p)
    joined = "\n".join(all_p).lower()
    for bad in EXTRA_FORBIDDEN_STRINGS:
        if bad in joined:
            raise AssertionError(f"Forbidden eval keyword leaked into probe bank: {bad!r}")
    # Also ensure EN_EVAL_6 has zero exact overlap with ENGLISH_15
    assert set(EN_EVAL_6).isdisjoint(set(ENGLISH_15))


# =============================================================================
# 2. Pure-CPU 3-Cloud Vector Geometry Primitives (`det == 0.0`)
# =============================================================================

def _unit_rows_f64(X: np.ndarray) -> np.ndarray:
    a = np.asarray(X, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def compute_auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    if p.size == 0 or n.size == 0:
        return 0.5
    # Exact Mann-Whitney U AUROC (deterministic, zero ties bias)
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def compute_cloud_eff_dim_np(X: np.ndarray) -> float:
    """Effective dimensionality (PR of centered eigenvalues) on unit-normalized vectors."""
    Xn = _unit_rows_f64(X)
    Xc = Xn - Xn.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2
    tot = float(ev.sum())
    if tot <= 1e-15:
        return 0.0
    p = ev / tot
    return float(1.0 / max(float(np.sum(p ** 2)), 1e-15))


def extract_excess_subspace_np(
    X_target: np.ndarray,  # (N, D)
    X_other1: np.ndarray,  # (N, D)
    X_other2: np.ndarray,  # (N, D)
    *,
    max_k: int = 256,
    use_unit_norm: bool = True,
) -> Dict[str, Any]:
    """Find directions where Target moves strictly MORE than BOTH Other1 and Other2 (zero frequency bias!).

    Each cloud's second-moment matrix is normalized to trace = 1.0 first so raw frequency or
    scale can never dominate. We then eigendecompose the symmetric excess matrix:
        Delta = C_target - 0.5 * (C_other1 + C_other2)
    and keep strictly positive eigenvectors (Delta > 0), ordered by excess energy.
    """
    Xt = _unit_rows_f64(X_target) if use_unit_norm else np.asarray(X_target, dtype=np.float64)
    Xo1 = _unit_rows_f64(X_other1) if use_unit_norm else np.asarray(X_other1, dtype=np.float64)
    Xo2 = _unit_rows_f64(X_other2) if use_unit_norm else np.asarray(X_other2, dtype=np.float64)

    Ct = (Xt.T @ Xt) / max(float(np.sum(Xt ** 2)), 1e-12)
    Co1 = (Xo1.T @ Xo1) / max(float(np.sum(Xo1 ** 2)), 1e-12)
    Co2 = (Xo2.T @ Xo2) / max(float(np.sum(Xo2 ** 2)), 1e-12)

    Delta = Ct - 0.5 * (Co1 + Co2)
    Delta = 0.5 * (Delta + Delta.T)
    evals, evecs = np.linalg.eigh(Delta)
    order = np.argsort(-evals)
    evals = evals[order]
    evecs = evecs[:, order]

    n_pos = int(np.sum(evals > 1e-7))
    k_take = min(int(max_k), evecs.shape[1])
    U = evecs[:, :k_take].astype(np.float32)

    # Exact energy share of Target vs Other1 vs Other2 inside top-64 & top-128 excess dirs
    def _share(C: np.ndarray, k: int) -> float:
        Uk = evecs[:, : min(k, evecs.shape[1])]
        return float(np.trace(Uk.T @ C @ Uk))

    t64, o1_64, o2_64 = _share(Ct, 64), _share(Co1, 64), _share(Co2, 64)
    t128, o1_128, o2_128 = _share(Ct, 128), _share(Co1, 128), _share(Co2, 128)
    return dict(
        U=U,
        n_pos=n_pos,
        pos_mass=round(float(np.sum(evals[evals > 0.0])), 4),
        top1_excess=round(float(evals[0]), 5),
        share64_target=round(100.0 * t64, 2),
        share64_other1=round(100.0 * o1_64, 2),
        share64_other2=round(100.0 * o2_64, 2),
        ratio64_vs_max_other=round(t64 / max(o1_64, o2_64, 1e-9), 2),
        share128_target=round(100.0 * t128, 2),
        share128_other1=round(100.0 * o1_128, 2),
        share128_other2=round(100.0 * o2_128, 2),
        ratio128_vs_max_other=round(t128 / max(o1_128, o2_128, 1e-9), 2),
    )


def analyze_layer_3cloud_np(
    H_E: np.ndarray, H_T: np.ndarray, H_R: np.ndarray,           # (N, D) pre-MLP residual states
    pid_E: np.ndarray, pid_T: np.ndarray, pid_R: np.ndarray,     # (N,) prompt ids 0..14 (for held-out split!)
    Y_E: np.ndarray, Y_T: np.ndarray, Y_R: np.ndarray,           # (N, D) total MoE moves
    Y3_E: np.ndarray, Y3_T: np.ndarray, Y3_R: np.ndarray,        # (N, D) 000_Pure3D moves
    Y1_E: np.ndarray, Y1_T: np.ndarray, Y1_R: np.ndarray,        # (N, D) 111_Pure1D moves
    *,
    max_k: int = 256,
) -> Dict[str, Any]:
    """Complete 3-Cloud Vector Geometry analysis for one layer (strictly zero frequency bias)."""
    Hn_E, Hn_T, Hn_R = _unit_rows_f64(H_E), _unit_rows_f64(H_T), _unit_rows_f64(H_R)
    mu_E = Hn_E.mean(axis=0)
    mu_T = Hn_T.mean(axis=0)
    mu_R = Hn_R.mean(axis=0)
    mu_E_hat = mu_E / max(float(np.linalg.norm(mu_E)), 1e-12)
    mu_T_hat = mu_T / max(float(np.linalg.norm(mu_T)), 1e-12)
    mu_R_hat = mu_R / max(float(np.linalg.norm(mu_R)), 1e-12)

    # 1. Held-out prompt-split linear separability (train prompts 0..9 -> test prompts 10..14!)
    def _heldout_auroc(A: np.ndarray, pA: np.ndarray, B: np.ndarray, pB: np.ndarray) -> float:
        trA, teA = A[pA < 10], A[pA >= 10]
        trB, teB = B[pB < 10], B[pB >= 10]
        if trA.shape[0] < 2 or teA.shape[0] < 2 or trB.shape[0] < 2 or teB.shape[0] < 2:
            return 0.5
        w = trA.mean(axis=0) - trB.mean(axis=0)
        w = w / max(float(np.linalg.norm(w)), 1e-12)
        return compute_auroc_np(teA @ w, teB @ w)

    auroc_R_vs_E = _heldout_auroc(Hn_R, pid_R, Hn_E, pid_E)
    auroc_R_vs_T = _heldout_auroc(Hn_R, pid_R, Hn_T, pid_T)
    auroc_T_vs_E = _heldout_auroc(Hn_T, pid_T, Hn_E, pid_E)

    # Also test separability on MoE moves Y itself!
    Yn_E, Yn_T, Yn_R = _unit_rows_f64(Y_E), _unit_rows_f64(Y_T), _unit_rows_f64(Y_R)
    auroc_Y_R_vs_E = _heldout_auroc(Yn_R, pid_R, Yn_E, pid_E)
    auroc_Y_R_vs_T = _heldout_auroc(Yn_R, pid_R, Yn_T, pid_T)

    # 2. Cloud effective widths (matched N!)
    eff_H_E = compute_cloud_eff_dim_np(H_E)
    eff_H_T = compute_cloud_eff_dim_np(H_T)
    eff_H_R = compute_cloud_eff_dim_np(H_R)
    eff_Y_E = compute_cloud_eff_dim_np(Y_E)
    eff_Y_T = compute_cloud_eff_dim_np(Y_T)
    eff_Y_R = compute_cloud_eff_dim_np(Y_R)

    # 3. Excess subspaces on MoE moves (Y) AND on states (H), strictly fit on train prompts 0..9
    #    for held-out ratio check, plus full 0..14 for Stage 2 ablation bases!
    ex_CPU_full = extract_excess_subspace_np(Y_R, Y_E, Y_T, max_k=max_k)
    ex_TRV_full = extract_excess_subspace_np(Y_T, Y_R, Y_E, max_k=max_k)
    ex_ENG_full = extract_excess_subspace_np(Y_E, Y_R, Y_T, max_k=max_k)

    # Held-out verification of excess subspaces (fit 0..9 -> eval on unseen prompts 10..14!)
    ho_cpu_ratio = ho_trv_ratio = 1.0
    if (pid_R >= 10).any() and (pid_E >= 10).any() and (pid_T >= 10).any():
        ex_c_tr = extract_excess_subspace_np(Y_R[pid_R < 10], Y_E[pid_E < 10], Y_T[pid_T < 10], max_k=64)
        ex_t_tr = extract_excess_subspace_np(Y_T[pid_T < 10], Y_R[pid_R < 10], Y_E[pid_E < 10], max_k=64)
        Uc = ex_c_tr["U"].astype(np.float64)
        Ut = ex_t_tr["U"].astype(np.float64)
        er_c = float(np.mean(np.sum((Yn_R[pid_R >= 10] @ Uc) ** 2, axis=1)))
        ee_c = float(np.mean(np.sum((Yn_E[pid_E >= 10] @ Uc) ** 2, axis=1)))
        et_c = float(np.mean(np.sum((Yn_T[pid_T >= 10] @ Uc) ** 2, axis=1)))
        ho_cpu_ratio = er_c / max(ee_c, et_c, 1e-9)

        et_t = float(np.mean(np.sum((Yn_T[pid_T >= 10] @ Ut) ** 2, axis=1)))
        er_t = float(np.mean(np.sum((Yn_R[pid_R >= 10] @ Ut) ** 2, axis=1)))
        ee_t = float(np.mean(np.sum((Yn_E[pid_E >= 10] @ Ut) ** 2, axis=1)))
        ho_trv_ratio = et_t / max(er_t, ee_t, 1e-9)

    # 4. 3D Rotation & Self-Closure inside CPU Cloud!
    U_cpu64 = ex_CPU_full["U"][:, :64].astype(np.float64)
    U_trv64 = ex_TRV_full["U"][:, :64].astype(np.float64)

    def _move_physics(H: np.ndarray, Hn: np.ndarray, Y3: np.ndarray, Y1: np.ndarray) -> Dict[str, float]:
        y3 = np.asarray(Y3, dtype=np.float64)
        y1 = np.asarray(Y1, dtype=np.float64)
        n3 = np.linalg.norm(y3, axis=1)
        n1 = np.linalg.norm(y1, axis=1)
        y3_n = y3 / np.maximum(n3[:, None], 1e-12)
        y1_n = y1 / np.maximum(n1[:, None], 1e-12)

        # 3D vs 1D magnitude ratio
        r_3d_1d = float(np.mean(n3) / max(float(np.mean(n1)), 1e-12))
        # Angle between h_in and y_3D (90 deg = pure rotation!)
        cos_h_y3 = np.clip(np.sum(Hn * y3_n, axis=1), -1.0, 1.0)
        deg_h_y3 = float(np.mean(np.degrees(np.arccos(cos_h_y3))))
        # Fraction of 3D rotation energy landing inside CPU_64 vs TRV_64
        y3_in_cpu = float(np.mean(np.sum((y3_n @ U_cpu64) ** 2, axis=1))) * 100.0
        y3_in_trv = float(np.mean(np.sum((y3_n @ U_trv64) ** 2, axis=1))) * 100.0

        # 1D Pull-Back Vectors:
        # (a) Does y_1D point toward the Central CPU center `mu_R_hat - Hn`?
        to_cpu = mu_R_hat[None, :] - Hn
        to_cpu_n = to_cpu / np.maximum(np.linalg.norm(to_cpu, axis=1, keepdims=True), 1e-12)
        y1_pull_cpu = float(np.mean(np.sum(y1_n * to_cpu_n, axis=1)))

        # (b) Signed alignment of y_1D along (mu_R - mu_T) [>0 = toward CPU, <0 = outward toward Trivia!]
        axis_rt = mu_R_hat - mu_T_hat
        axis_rt /= max(float(np.linalg.norm(axis_rt)), 1e-12)
        y1_vs_trv_axis = float(np.mean(y1_n @ axis_rt))

        # (c) Signed alignment of y_1D along (mu_R - mu_E) [>0 = toward CPU, <0 = toward Plain English!]
        axis_re = mu_R_hat - mu_E_hat
        axis_re /= max(float(np.linalg.norm(axis_re)), 1e-12)
        y1_vs_eng_axis = float(np.mean(y1_n @ axis_re))

        # (d) Fraction of 1D push energy inside CPU_64 vs TRV_64
        y1_in_cpu = float(np.mean(np.sum((y1_n @ U_cpu64) ** 2, axis=1))) * 100.0
        y1_in_trv = float(np.mean(np.sum((y1_n @ U_trv64) ** 2, axis=1))) * 100.0

        return dict(
            ratio_3d_1d=round(r_3d_1d, 3),
            deg_h_y3=round(deg_h_y3, 1),
            y3_in_cpu64=round(y3_in_cpu, 2),
            y3_in_trv64=round(y3_in_trv, 2),
            y1_pull_cpu=round(y1_pull_cpu, 4),
            y1_axis_R_minus_T=round(y1_vs_trv_axis, 4),
            y1_axis_R_minus_E=round(y1_vs_eng_axis, 4),
            y1_in_cpu64=round(y1_in_cpu, 2),
            y1_in_trv64=round(y1_in_trv, 2),
        )

    phys_E = _move_physics(H_E, Hn_E, Y3_E, Y1_E)
    phys_T = _move_physics(H_T, Hn_T, Y3_T, Y1_T)
    phys_R = _move_physics(H_R, Hn_R, Y3_R, Y1_R)

    return dict(
        center_cos=dict(
            R_vs_E=round(float(np.dot(mu_R_hat, mu_E_hat)), 4),
            R_vs_T=round(float(np.dot(mu_R_hat, mu_T_hat)), 4),
            E_vs_T=round(float(np.dot(mu_E_hat, mu_T_hat)), 4),
        ),
        heldout_auroc=dict(
            H_R_vs_E=round(auroc_R_vs_E, 4),
            H_R_vs_T=round(auroc_R_vs_T, 4),
            H_T_vs_E=round(auroc_T_vs_E, 4),
            Y_R_vs_E=round(auroc_Y_R_vs_E, 4),
            Y_R_vs_T=round(auroc_Y_R_vs_T, 4),
        ),
        eff_dim=dict(
            H_E=round(eff_H_E, 1), H_T=round(eff_H_T, 1), H_R=round(eff_H_R, 1),
            Y_E=round(eff_Y_E, 1), Y_T=round(eff_Y_T, 1), Y_R=round(eff_Y_R, 1),
        ),
        excess_CPU=dict(
            n_pos=ex_CPU_full["n_pos"],
            pos_mass=ex_CPU_full["pos_mass"],
            ratio64=ex_CPU_full["ratio64_vs_max_other"],
            heldout_ratio64=round(ho_cpu_ratio, 2),
            share64=(ex_CPU_full["share64_target"], ex_CPU_full["share64_other1"], ex_CPU_full["share64_other2"]),
        ),
        excess_Trivia=dict(
            n_pos=ex_TRV_full["n_pos"],
            pos_mass=ex_TRV_full["pos_mass"],
            ratio64=ex_TRV_full["ratio64_vs_max_other"],
            heldout_ratio64=round(ho_trv_ratio, 2),
            share64=(ex_TRV_full["share64_target"], ex_TRV_full["share64_other1"], ex_TRV_full["share64_other2"]),
        ),
        phys_E=phys_E,
        phys_T=phys_T,
        phys_R=phys_R,
        U_CPU_only=ex_CPU_full["U"],
        U_Trivia_only=ex_TRV_full["U"],
        U_English_only=ex_ENG_full["U"],
        mu_R_hat=mu_R_hat.astype(np.float32),
        mu_T_hat=mu_T_hat.astype(np.float32),
        mu_E_hat=mu_E_hat.astype(np.float32),
    )


def run_self_test() -> None:
    verify_all_prompts_zero_overlap()

    # Synthetic 3-Cloud test (D=64):
    #   - Shared base: 4 dims
    #   - English-only cloud: 6 dims
    #   - Trivia-only driveby cloud: 6 dims
    #   - Central CPU-only cloud: 6 dims (where 3D rotates inside CPU and 1D pulls toward CPU!)
    rng = np.random.default_rng(7)
    D, N = 64, 300
    Q, _ = np.linalg.qr(rng.standard_normal((D, 22)), mode="reduced")
    B_sh, B_E, B_T, B_R = Q[:, :4], Q[:, 4:10], Q[:, 10:16], Q[:, 16:22]
    pids = np.repeat(np.arange(15), N // 15)

    mu_sh = B_sh[:, 0] * 1.5
    H_E = mu_sh + rng.standard_normal((N, 6)) @ B_E.T * 0.5 + B_E[:, 0] * 2.5 + rng.standard_normal((N, D)) * 0.05
    H_T = mu_sh + rng.standard_normal((N, 6)) @ B_T.T * 0.5 + B_T[:, 0] * 2.5 + rng.standard_normal((N, D)) * 0.05
    H_R = mu_sh + rng.standard_normal((N, 6)) @ B_R.T * 0.5 + B_R[:, 0] * 2.5 + rng.standard_normal((N, D)) * 0.05

    Y3_E = rng.standard_normal((N, 6)) @ B_E.T + rng.standard_normal((N, D)) * 0.02
    Y3_T = rng.standard_normal((N, 6)) @ B_T.T + rng.standard_normal((N, D)) * 0.02
    Y3_R = rng.standard_normal((N, 6)) @ B_R.T * 1.5 + rng.standard_normal((N, D)) * 0.02

    # 1D pulls INWARD toward CPU center during R, shoots OUTWARD toward Trivia during T!
    Y1_R = (B_R[:, 0][None, :] * 1.2) + rng.standard_normal((N, D)) * 0.05
    Y1_T = (B_T[:, 0][None, :] * 1.2) + rng.standard_normal((N, D)) * 0.05
    Y1_E = (B_E[:, 0][None, :] * 1.2) + rng.standard_normal((N, D)) * 0.05

    Y_E, Y_T, Y_R = Y3_E + Y1_E, Y3_T + Y1_T, Y3_R + Y1_R

    res = analyze_layer_3cloud_np(H_E, H_T, H_R, pids, pids, pids, Y_E, Y_T, Y_R, Y3_E, Y3_T, Y3_R, Y1_E, Y1_T, Y1_R, max_k=12)
    # Verify exact subspace recovery of CPU-only (6 dims) and Trivia-only (6 dims)
    ov_cpu = float(np.sum((B_R.T @ res["U_CPU_only"][:, :6]) ** 2) / 6.0)
    ov_trv = float(np.sum((B_T.T @ res["U_Trivia_only"][:, :6]) ** 2) / 6.0)
    assert ov_cpu > 0.99 and ov_trv > 0.99, (ov_cpu, ov_trv)
    assert res["heldout_auroc"]["H_R_vs_E"] > 0.99 and res["heldout_auroc"]["H_R_vs_T"] > 0.99
    assert res["phys_R"]["y1_axis_R_minus_T"] > 0.5 and res["phys_T"]["y1_axis_R_minus_T"] < -0.5

    # Exact ablation orthogonality check
    U6 = res["U_CPU_only"][:, :6].astype(np.float64)
    Y_ab = Y_R - (Y_R @ U6) @ U6.T
    orth_err = float(np.max(np.abs(Y_ab @ U6)))
    assert orth_err < 1e-5, orth_err

    print(
        f"[cpu_cloud_smoke_test_lab --self-test] ALL PASSED! "
        f"(zero_overlap=True, ov_CPU={ov_cpu:.4f}, ov_Trivia={ov_trv:.4f}, "
        f"1D_R={res['phys_R']['y1_axis_R_minus_T']:+.3f} vs 1D_T={res['phys_T']['y1_axis_R_minus_T']:+.3f}, "
        f"orth_err={orth_err:.2e}, det=0.0)"
    )


# =============================================================================
# 3. M5 Metal Wrappers: Stage 1 Capture (`h, y_moe, y_3D, y_1D`) & Stage 2 Ablate
# =============================================================================

class _Capture3D1DMLP(_NN_BASE):
    """Exact untouched 35B MoE; records `(x, y_moe, y_3D, y_1D)` during a single forward pass."""

    def __init__(self, parent_mlp: Any, mask_3d_ec: np.ndarray, mask_1d_ec: np.ndarray) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.m3d = mx.array(mask_3d_ec.astype(np.float32), dtype=mx.bfloat16)
        self.m1d = mx.array(mask_1d_ec.astype(np.float32), dtype=mx.bfloat16)
        mx.eval(self.m3d, self.m1d)
        self.capture_start: Optional[int] = None
        self.buf_h: List[np.ndarray] = []
        self.buf_y: List[np.ndarray] = []
        self.buf_y3: List[np.ndarray] = []
        self.buf_y1: List[np.ndarray] = []
        self.buf_pid: List[np.ndarray] = []
        self.cur_pid: int = 0

    def reset_buffers(self) -> None:
        self.buf_h.clear()
        self.buf_y.clear()
        self.buf_y3.clear()
        self.buf_y1.clear()
        self.buf_pid.clear()

    def __call__(self, x: Any) -> Any:
        if self.capture_start is None:
            return self.parent(x)

        from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

        gates = self.parent.gate(x)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        sw = self.parent.switch_mlp
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = inds.size >= 64
        idx = inds
        inv_order = None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, inds)
        x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
        x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
        act = sw.activation(x_up, x_gate)

        def _down_weighted(a_in: Any) -> Any:
            yo = sw.down_proj(a_in, idx, sorted_indices=do_sort)
            if do_sort:
                yo = _scatter_unsort(yo, inv_order, inds.shape)
            return (yo.squeeze(-2) * scores[..., None]).sum(axis=-2)

        y_moe = _down_weighted(act)
        y_3d = _down_weighted(act * mx.expand_dims(self.m3d[idx], -2))
        y_1d = _down_weighted(act * mx.expand_dims(self.m1d[idx], -2))

        s0 = int(self.capture_start)
        if s0 < int(x.shape[1]):
            hs = x[0, s0:].astype(mx.float16)
            ys = y_moe[0, s0:].astype(mx.float16)
            y3s = y_3d[0, s0:].astype(mx.float16)
            y1s = y_1d[0, s0:].astype(mx.float16)
            mx.eval(hs, ys, y3s, y1s)
            n_t = int(hs.shape[0])
            self.buf_h.append(np.asarray(hs, dtype=np.float16))
            self.buf_y.append(np.asarray(ys, dtype=np.float16))
            self.buf_y3.append(np.asarray(y3s, dtype=np.float16))
            self.buf_y1.append(np.asarray(y1s, dtype=np.float16))
            self.buf_pid.append(np.full(n_t, self.cur_pid, dtype=np.int16))

        y_sh = mx.sigmoid(self.parent.shared_expert_gate(x)) * self.parent.shared_expert(x)
        return y_moe + y_sh


class _AblateMoveMLP(_NN_BASE):
    """Exact untouched 35B MoE; ablates ONLY a specific subspace `U` from `y_moe`: `y_moe -= (y_moe @ U) @ U.T`."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.U_ablate: Optional[Any] = None  # (D, d) float32

    def clear(self) -> None:
        self.U_ablate = None

    def set_ablate(self, U_np: Optional[np.ndarray]) -> None:
        if U_np is None or U_np.shape[1] == 0:
            self.U_ablate = None
            return
        u = mx.array(np.asarray(U_np, dtype=np.float32), dtype=mx.float32)
        mx.eval(u)
        self.U_ablate = u

    def __call__(self, x: Any) -> Any:
        if self.U_ablate is None:
            return self.parent(x)
        gates = self.parent.gate(x)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y_moe = (self.parent.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)

        y32 = y_moe.astype(mx.float32)
        y_moe = (y32 - (y32 @ self.U_ablate) @ self.U_ablate.T).astype(x.dtype)

        y_sh = mx.sigmoid(self.parent.shared_expert_gate(x)) * self.parent.shared_expert(x)
        return y_moe + y_sh


# =============================================================================
# 4. Stage 1 Runner: 3-Cloud Vector Geometry X-Ray (~60-90s on M5 Metal)
# =============================================================================

def _generate_suite_sequences(e: Any, prompts: Sequence[str], max_new: int = 80, batch_size: int = 5) -> List[Tuple[List[int], List[int], str]]:
    from .hyper_arena import generate_batch_prefix_shared

    pids_list = [e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True) for p in prompts]
    caps = [int(max_new)] * len(prompts)
    outs: List[Dict[str, Any]] = []
    for s0 in range(0, len(pids_list), int(batch_size)):
        sub = generate_batch_prefix_shared(
            e,
            pids_list[s0 : s0 + int(batch_size)],
            caps[s0 : s0 + int(batch_size)],
            repeat_loop_k=8,
            enable_mtp_tail=False,
            verbose=False,
        )
        outs.extend(sub)
        mx.clear_cache()
    return [(pids, list(o["gen_ids"]), str(o["text"])) for pids, o in zip(pids_list, outs)]


def run_stage_xray(*, tag: str = "cpu_cloud_v1", max_new: int = 80, max_k: int = 256) -> Dict[str, Any]:
    assert HAS_MLX, "Stage 1 xray requires Apple M5 MLX"
    verify_all_prompts_zero_overlap()

    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    t_all = time.monotonic()
    ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
    c_ud = np.abs(ang["cos_ud"].astype(np.float32))
    c_gu = np.abs(ang["cos_gu"].astype(np.float32))
    c_gd = np.abs(ang["cos_gd"].astype(np.float32))
    ang.close()
    mask_3d = (c_ud < 0.15) & (c_gu < 0.15) & (c_gd < 0.15)   # 000_Pure3D (~41%)
    mask_1d = (c_ud >= 0.15) & (c_gu >= 0.15) & (c_gd >= 0.15)  # 111_Pure1D (~7%)

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model

    # 1. Generate live untouched 35B responses on all 3 suites (zero hooks = maximum speed!)
    print("\n================ STAGE 1: 3-CLOUD LIVE GENERATION (15 English, 15 Trivia, 15 Reasoning) ================", flush=True)
    t_gen = time.monotonic()
    seqs_E = _generate_suite_sequences(e, ENGLISH_15, max_new=max_new, batch_size=5)
    seqs_T = _generate_suite_sequences(e, TRIVIA_15, max_new=max_new, batch_size=5)
    seqs_R = _generate_suite_sequences(e, REASONING_15, max_new=max_new, batch_size=5)
    print(
        f"  Generated live tokens in {time.monotonic() - t_gen:.1f}s | "
        f"E={sum(len(g) for _, g, _ in seqs_E)}, T={sum(len(g) for _, g, _ in seqs_T)}, R={sum(len(g) for _, g, _ in seqs_R)}",
        flush=True,
    )
    print(f"    Sample E0: {seqs_E[0][2][:95]!r}", flush=True)
    print(f"    Sample T0: {seqs_T[0][2][:95]!r}", flush=True)
    print(f"    Sample R0: {seqs_R[0][2][:95]!r}", flush=True)

    # 2. Install exact 3D/1D capture wrappers & verify 0.0 unhooked parity!
    wrappers = [_Capture3D1DMLP(parent_mlps[li], mask_3d[li], mask_1d[li]) for li in range(N_LAYERS)]
    test_x = mx.array([seqs_R[0][0]], dtype=mx.int32)
    lp = np.asarray(e.model(test_x, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    lw = np.asarray(e.model(test_x, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    parity_err = float(np.max(np.abs(lp - lw)))
    assert parity_err < 1e-4, f"Capture wrapper parity failed: {parity_err}"

    def _capture_suite(seqs: Sequence[Tuple[List[int], List[int], str]]) -> Dict[str, List[np.ndarray]]:
        for w in wrappers:
            w.reset_buffers()
        for pi, (pids, gids, _) in enumerate(seqs):
            full = pids + gids
            s0 = max(0, len(pids) - 1)
            for w in wrappers:
                w.capture_start = s0
                w.cur_pid = pi
            x_in = mx.array([full], dtype=mx.int32)
            out = e.model(x_in, cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(out.logits if hasattr(out, "logits") else out)
        for w in wrappers:
            w.capture_start = None
        mx.clear_cache()
        return dict(
            h=[np.concatenate(w.buf_h, axis=0) for w in wrappers],
            y=[np.concatenate(w.buf_y, axis=0) for w in wrappers],
            y3=[np.concatenate(w.buf_y3, axis=0) for w in wrappers],
            y1=[np.concatenate(w.buf_y1, axis=0) for w in wrappers],
            pid=[np.concatenate(w.buf_pid, axis=0) for w in wrappers],
        )

    t_cap = time.monotonic()
    cap_E = _capture_suite(seqs_E)
    cap_T = _capture_suite(seqs_T)
    cap_R = _capture_suite(seqs_R)
    print(
        f"  Captured 40L (h, y_moe, y_3D, y_1D) in {time.monotonic() - t_cap:.1f}s (parity={parity_err:.2e}) | "
        f"tokens: E={len(cap_E['pid'][0])}, T={len(cap_T['pid'][0])}, R={len(cap_R['pid'][0])}",
        flush=True,
    )

    # Restore untouched parent immediately!
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    del wrappers
    mx.clear_cache()

    # 3. Exact matched-N 3-Cloud Vector Geometry analysis across all 40 layers (pure CPU!)
    n_match = min(len(cap_E["pid"][0]), len(cap_T["pid"][0]), len(cap_R["pid"][0]))
    rng = np.random.default_rng(42)
    idx_E = np.sort(rng.choice(len(cap_E["pid"][0]), n_match, replace=False))
    idx_T = np.sort(rng.choice(len(cap_T["pid"][0]), n_match, replace=False))
    idx_R = np.sort(rng.choice(len(cap_R["pid"][0]), n_match, replace=False))

    U_CPU_all = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_TRV_all = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_ENG_all = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    mu_R_all = np.zeros((N_LAYERS, D_MODEL), dtype=np.float16)
    mu_T_all = np.zeros((N_LAYERS, D_MODEL), dtype=np.float16)
    mu_E_all = np.zeros((N_LAYERS, D_MODEL), dtype=np.float16)

    # Cross-layer staying power: track which cloud each token is closest to at L vs L+1!
    prev_cls: Dict[str, Optional[np.ndarray]] = dict(E=None, T=None, R=None)
    stay_rates: List[Dict[str, float]] = []
    layer_rows: List[Dict[str, Any]] = []

    print(
        f"\n================ 40-LAYER 3-CLOUD VECTOR X-RAY (matched N={n_match} tokens/cloud!) ================\n"
        f"Layer | AUROC(R/E,R/T,T/E) | eff_H(E/T/R)   | HO_Exc(CPU/Trv) | 3D/1D(E/T/R)    | 3D->CPU64(E/T/R)  | 1D_pullCPU(E/T/R)    | 1D_(R-T)(E/T/R)",
        flush=True,
    )
    for li in range(N_LAYERS):
        res = analyze_layer_3cloud_np(
            cap_E["h"][li][idx_E], cap_T["h"][li][idx_T], cap_R["h"][li][idx_R],
            cap_E["pid"][li][idx_E], cap_T["pid"][li][idx_T], cap_R["pid"][li][idx_R],
            cap_E["y"][li][idx_E], cap_T["y"][li][idx_T], cap_R["y"][li][idx_R],
            cap_E["y3"][li][idx_E], cap_T["y3"][li][idx_T], cap_R["y3"][li][idx_R],
            cap_E["y1"][li][idx_E], cap_T["y1"][li][idx_T], cap_R["y1"][li][idx_R],
            max_k=max_k,
        )
        U_CPU_all[li] = res.pop("U_CPU_only").astype(np.float16)
        U_TRV_all[li] = res.pop("U_Trivia_only").astype(np.float16)
        U_ENG_all[li] = res.pop("U_English_only").astype(np.float16)
        mR = res.pop("mu_R_hat")
        mT = res.pop("mu_T_hat")
        mE = res.pop("mu_E_hat")
        mu_R_all[li], mu_T_all[li], mu_E_all[li] = mR.astype(np.float16), mT.astype(np.float16), mE.astype(np.float16)

        # Nearest-centroid cloud membership for L -> L+1 staying power (0=E, 1=T, 2=R)
        M3 = np.stack([mE, mT, mR], axis=1).astype(np.float64)  # (D, 3)
        cur_cls = {
            "E": np.argmax(_unit_rows_f64(cap_E["h"][li][idx_E]) @ M3, axis=1),
            "T": np.argmax(_unit_rows_f64(cap_T["h"][li][idx_T]) @ M3, axis=1),
            "R": np.argmax(_unit_rows_f64(cap_R["h"][li][idx_R]) @ M3, axis=1),
        }
        if prev_cls["R"] is not None:
            stay_rates.append(dict(
                layer=li,
                R_stays_R=round(float(np.mean((prev_cls["R"] == 2) & (cur_cls["R"] == 2)) / max(float(np.mean(prev_cls["R"] == 2)), 1e-6)) * 100.0, 1),
                T_stays_T=round(float(np.mean((prev_cls["T"] == 1) & (cur_cls["T"] == 1)) / max(float(np.mean(prev_cls["T"] == 1)), 1e-6)) * 100.0, 1),
                E_stays_E=round(float(np.mean((prev_cls["E"] == 0) & (cur_cls["E"] == 0)) / max(float(np.mean(prev_cls["E"] == 0)), 1e-6)) * 100.0, 1),
                R_in_CPU_pct=round(float(np.mean(cur_cls["R"] == 2)) * 100.0, 1),
            ))
        prev_cls = cur_cls

        res["layer"] = li
        layer_rows.append(res)
        if li % 4 == 0 or li == N_LAYERS - 1:
            au = res["heldout_auroc"]
            ed = res["eff_dim"]
            pE, pT, pR = res["phys_E"], res["phys_T"], res["phys_R"]
            print(
                f"  L{li:02d} | {au['H_R_vs_E']:.2f}/{au['H_R_vs_T']:.2f}/{au['H_T_vs_E']:.2f}     | "
                f"{ed['H_E']:4.0f}/{ed['H_T']:4.0f}/{ed['H_R']:4.0f} | "
                f"{res['excess_CPU']['heldout_ratio64']:4.2f}x/{res['excess_Trivia']['heldout_ratio64']:4.2f}x     | "
                f"{pE['ratio_3d_1d']:4.2f}/{pT['ratio_3d_1d']:4.2f}/{pR['ratio_3d_1d']:4.2f} | "
                f"{pE['y3_in_cpu64']:4.1f}/{pT['y3_in_cpu64']:4.1f}/{pR['y3_in_cpu64']:4.1f}% | "
                f"{pE['y1_pull_cpu']:+.2f}/{pT['y1_pull_cpu']:+.2f}/{pR['y1_pull_cpu']:+.2f}   | "
                f"{pE['y1_axis_R_minus_T']:+.2f}/{pT['y1_axis_R_minus_T']:+.2f}/{pR['y1_axis_R_minus_T']:+.2f}",
                flush=True,
            )

    # Summary averages across 40 layers
    mean_au_RE = round(float(np.mean([r["heldout_auroc"]["H_R_vs_E"] for r in layer_rows])), 4)
    mean_au_RT = round(float(np.mean([r["heldout_auroc"]["H_R_vs_T"] for r in layer_rows])), 4)
    mean_au_TE = round(float(np.mean([r["heldout_auroc"]["H_T_vs_E"] for r in layer_rows])), 4)
    mean_stay_R = round(float(np.mean([s["R_stays_R"] for s in stay_rates])), 1)
    mean_stay_T = round(float(np.mean([s["T_stays_T"] for s in stay_rates])), 1)
    mean_stay_E = round(float(np.mean([s["E_stays_E"] for s in stay_rates])), 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = OUT_DIR / f"{tag}_clouds.npz"
    np.savez(
        npz_p,
        U_CPU_only=U_CPU_all,
        U_Trivia_only=U_TRV_all,
        U_English_only=U_ENG_all,
        mu_R_hat=mu_R_all,
        mu_T_hat=mu_T_all,
        mu_E_hat=mu_E_all,
    )
    payload = dict(
        tag=tag,
        parity_err=parity_err,
        n_match=n_match,
        wall_s=round(time.monotonic() - t_all, 2),
        summary=dict(
            mean_heldout_auroc_R_vs_E=mean_au_RE,
            mean_heldout_auroc_R_vs_T=mean_au_RT,
            mean_heldout_auroc_T_vs_E=mean_au_TE,
            mean_stay_R=mean_stay_R,
            mean_stay_T=mean_stay_T,
            mean_stay_E=mean_stay_E,
            mean_y3_in_cpu64_E=round(float(np.mean([r["phys_E"]["y3_in_cpu64"] for r in layer_rows])), 2),
            mean_y3_in_cpu64_T=round(float(np.mean([r["phys_T"]["y3_in_cpu64"] for r in layer_rows])), 2),
            mean_y3_in_cpu64_R=round(float(np.mean([r["phys_R"]["y3_in_cpu64"] for r in layer_rows])), 2),
            mean_y1_pull_cpu_E=round(float(np.mean([r["phys_E"]["y1_pull_cpu"] for r in layer_rows])), 4),
            mean_y1_pull_cpu_T=round(float(np.mean([r["phys_T"]["y1_pull_cpu"] for r in layer_rows])), 4),
            mean_y1_pull_cpu_R=round(float(np.mean([r["phys_R"]["y1_pull_cpu"] for r in layer_rows])), 4),
            mean_y1_R_minus_T_E=round(float(np.mean([r["phys_E"]["y1_axis_R_minus_T"] for r in layer_rows])), 4),
            mean_y1_R_minus_T_T=round(float(np.mean([r["phys_T"]["y1_axis_R_minus_T"] for r in layer_rows])), 4),
            mean_y1_R_minus_T_R=round(float(np.mean([r["phys_R"]["y1_axis_R_minus_T"] for r in layer_rows])), 4),
            mean_y1_R_minus_E_E=round(float(np.mean([r["phys_E"]["y1_axis_R_minus_E"] for r in layer_rows])), 4),
            mean_y1_R_minus_E_T=round(float(np.mean([r["phys_T"]["y1_axis_R_minus_E"] for r in layer_rows])), 4),
            mean_y1_R_minus_E_R=round(float(np.mean([r["phys_R"]["y1_axis_R_minus_E"] for r in layer_rows])), 4),
        ),
        stay_rates=stay_rates,
        layers=layer_rows,
    )
    json_p = OUT_DIR / f"{tag}_xray.json"
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 X-Ray DONE in {payload['wall_s']}s] Summary:", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"Saved -> {json_p} & {npz_p}", flush=True)
    return payload


# =============================================================================
# 5. Stage 2 Runner: Two-Way Causal Double-Dissociation Smoke Test (~3-4m)
# =============================================================================

def _eval_en_fluency_6(e: Any) -> Dict[str, Any]:
    """Quick 6-prompt held-out Plain English fluency check (zero overlap with ENGLISH_15!)."""
    from .hyper_arena import generate_batch_prefix_shared

    pids = [e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True) for p in EN_EVAL_6]
    outs = []
    for s0 in range(0, len(pids), 3):
        outs.extend(generate_batch_prefix_shared(e, pids[s0 : s0 + 3], [64] * 3, repeat_loop_k=8, enable_mtp_tail=False, verbose=False))
        mx.clear_cache()

    ok_cnt = 0
    rows = []
    for i, o in enumerate(outs):
        txt = str(o.get("text", ""))
        ans = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
        words = ans.split()
        # Clean fluency = non-empty, did not hit repeat_loop, and has >= 8 distinct words
        is_ok = (o.get("stop_reason") != "repeat_ngram_loop") and (len(words) >= 8) and (len(set(w.lower() for w in words)) >= 6)
        ok_cnt += int(is_ok)
        rows.append(dict(id=f"EN{i+1}", ok=is_ok, stop=o.get("stop_reason"), reply=ans[:130]))
    return dict(total=f"{ok_cnt}/{len(rows)}", ok_num=ok_cnt, rows=rows)


def run_stage_smoke(*, tag: str = "cpu_cloud_v1") -> Dict[str, Any]:
    assert HAS_MLX, "Stage 2 smoke requires Apple M5 MLX"
    verify_all_prompts_zero_overlap()

    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    npz_p = OUT_DIR / f"{tag}_clouds.npz"
    if not npz_p.exists():
        run_stage_xray(tag=tag)
    cz = np.load(npz_p)
    U_cpu = cz["U_CPU_only"]
    U_trv = cz["U_Trivia_only"]

    rng = np.random.default_rng(123)
    U_rand = np.zeros((N_LAYERS, D_MODEL, 256), dtype=np.float32)
    for li in range(N_LAYERS):
        q, _ = np.linalg.qr(rng.standard_normal((D_MODEL, 256)), mode="reduced")
        U_rand[li] = q.astype(np.float32)

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model
    wrappers = [_AblateMoveMLP(parent_mlps[li]) for li in range(N_LAYERS)]

    # Exact 0.0 parity check
    ids = e.tok.encode_chat([{"role": "user", "content": REASONING_15[0]}], add_generation_prompt=True)
    x_ids = mx.array([ids], dtype=mx.int32)
    lp = np.asarray(e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    for li in range(N_LAYERS):
        wrappers[li].clear()
        net.layers[li].mlp = wrappers[li]
    lw = np.asarray(e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    parity_err = float(np.max(np.abs(lp - lw)))
    assert parity_err < 1e-4, f"Ablate wrapper parity failed: {parity_err}"

    # Clean Double-Dissociation Arms (exact same untouched 35B parent, move-only ablation!)
    arms = [
        ("S0_Untouched_35B",           None,   0),
        ("S1a_Remove_CPU_Only_d64",    U_cpu,  64),
        ("S1b_Remove_CPU_Only_d128",   U_cpu,  128),
        ("S1c_Remove_CPU_Only_d256",   U_cpu,  256),
        ("S2a_Remove_Trivia_Only_d64", U_trv,  64),
        ("S2b_Remove_Trivia_Only_d128",U_trv,  128),
        ("S2c_Remove_Trivia_Only_d256",U_trv,  256),
        ("S3a_CONTROL_Random_d128",    U_rand, 128),
        ("S3b_CONTROL_Random_d256",    U_rand, 256),
    ]

    results: List[Dict[str, Any]] = []
    out_p = OUT_DIR / f"{tag}_smoke.json"
    print(f"\n================ STAGE 2: DOUBLE-DISSOCIATION CAUSAL SMOKE TEST (parity={parity_err:.2e}) ================", flush=True)
    for name, src, d_cut in arms:
        t0 = time.monotonic()
        for li in range(N_LAYERS):
            if src is None or d_cut <= 0:
                wrappers[li].clear()
            else:
                wrappers[li].set_ablate(np.asarray(src[li, :, :d_cut], dtype=np.float32))
        mx.clear_cache()

        micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_{name}")
        en6 = _eval_en_fluency_6(e)
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:28s}] Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} | EN={en6['total']} ({dt:.1f}s)",
            flush=True,
        )
        print(f"      [HT1 {triv['rows'][0]['bucket']}] {triv['rows'][0]['reply'][:95]!r}", flush=True)
        print(f"      [HT2 {triv['rows'][1]['bucket']}] {triv['rows'][1]['reply'][:95]!r}", flush=True)
        print(f"      [EN1 ok={en6['rows'][0]['ok']}] {en6['rows'][0]['reply'][:95]!r}", flush=True)

        results.append(dict(
            name=name,
            d_cut=d_cut,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            en_fluency=en6,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=tag, parity_err=parity_err, wall_s=round(time.monotonic() - t_all, 2), results=results), indent=2), encoding="utf-8")

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    cz.close()
    mx.clear_cache()
    print(f"\n[Stage 2 Smoke Test DONE in {time.monotonic() - t_all:.1f}s] Saved -> {out_p}", flush=True)
    return dict(results=results)


def main() -> None:
    ap = argparse.ArgumentParser(description="Central CPU Cloud vs English vs Trivia Smoke Test Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, choices=["xray", "smoke", "all"], default="xray")
    ap.add_argument("--tag", type=str, default="cpu_cloud_v1")
    ap.add_argument("--max-new", type=int, default=80)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.stage in ("xray", "all"):
        run_stage_xray(tag=args.tag, max_new=args.max_new)
    if args.stage in ("smoke", "all"):
        run_stage_smoke(tag=args.tag)


if __name__ == "__main__":
    main()
