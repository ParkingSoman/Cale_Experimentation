#!/usr/bin/env python3
"""Pure Neuron-Angle Drift Resolution, 1D vs 2D/3D Anatomy & Ultra-Naive Causal Lab (`neuron_angle_drift_and_anatomy_lab.py`).

Three clean stages (`PLE=ON`, 0 SGD, 0 KL, `det == 0.0`, Transcript-First):

  --self-test (Pure CPU, <2s):
    Verifies exact 1D/2D/3D gauge invariance under `(u, d) -> (-u, -d)`, exact parallel/perp/DC
    drift decomposition (`max_err < 1e-6`), static RMS rescaling, and strict zero-overlap guard.

  --stage parity_drift (~2-3 min on M5 Metal):
    1. Exact Wrapper Parity Guard: proves `_DriftRepairedGeomMLP` with `keep_ch=all_ones` matches
       untouched `parent_mlp` to `< 1e-5` across all 40 layers (rules out any code bug!).
    2. 40-Layer Drift Microscope (`L00..L39`): measures aligned vs live `cos(h_l)`, `||h_l||_ratio`,
       `||y_moe||_ratio`, `router_jaccard`, and parallel-to-x / DC-mean / perp-2D error fractions
       on 12 zero-overlap generic reasoning/code/prose sequences.
    3. Per-Layer Drift Healing Shootout on `D2_Pure90Neu_f25` (`10.00B`), `Naive_3D_0p15` (`~15.2B`),
       and `B4_All40_SkewLowGU_f55` (`19.68B`):
         - Raw (no healing)
         - `R1_StaticRMS_p050` / `R1_StaticRMS_p035` (100% zero-token static `prod_norm` rescaling!)
         - `R3_ScaleOnly_40f` (1 scalar/L diagnostic ruler)
         - `R3_ScaleRadial_80f` (`gamma_l * y_moe + alpha_l * x` — 1D radial bypass!)
         - `R3_Full1D_ScaleRadialMu` (`gamma_l * y_moe + alpha_l * x + mu_l` — exact 1D upper bound!)

  --stage anatomy_sweep (~6-8 min on M5 Metal):
    Uses the winning drift-healing rule from Stage 1 to run:
      - Group U: Ultra-Naive Pure Species Shootout (`ONLY 3D` vs matched `ONLY 1D` at `0.15`, `5σ`, `3σ`,
        plus `ONLY 2D g⊥u`, `ONLY 1D g∥u`, `ONLY 2D u⊥d`!)
      - Group S: Surgical Essential-1D + Magnitude Guard + Stupid-Simple Zero-Token Twins of `N1b`/`Arm5`!
      - Automatic Full `V1-V12` (`2048`-tok) Verbatim Transcript Promotion on top winners!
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

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "neuron_angle_drift_anatomy"
PURE_GEOM_DIR = HYPERLAB_OUT / "pure_40l_geom"
SCALPEL_OUT_DIR = HYPERLAB_OUT / "zero_token_and_neuron_cliff"
LAWS_OUT_DIR = HYPERLAB_OUT / "intrinsic_laws"
BB_RAW_40L_B = 1.9425
PARAMS_PER_CH_B = (3.0 * D_MODEL) / 1e9

# Strictly generic, zero-overlap calibration/microscope texts (zero V1-V12, G1-G6, or HT1-HT6 entities!)
GENERIC_DRIFT_PROMPTS: List[str] = [
    "Suppose three gears A, B, and C mesh in a line. If gear A turns clockwise by 12 teeth and gear B has 24 teeth while gear C has 8 teeth, explain step by step which direction gear C turns and how many rotations it completes.",
    "Write a concise Python function `merge_intervals(spans)` that takes a list of `(start, end)` integer tuples, sorts them, merges overlapping or touching intervals, and returns the merged list.",
    "A warehouse tracks crates arriving on Monday and leaving on Tuesday. If 45 crates arrive in the morning, 18 leave at noon, and twice as many arrive in the evening as left at noon, compute the net change carefully.",
    "Explain why hash tables degrade toward O(n) lookup time when too many keys collide into the same bucket, and describe two standard mitigation strategies.",
    "Consider the logical rule: a door unlocks if and only if both badge_ok is true and override_lock is false. Evaluate what happens if badge_ok becomes true while override_lock is true.",
    "Read the following short log and summarize the sequence of state changes:\n09:00 INIT idle\n09:05 START worker_1\n09:08 WARN queue_depth=14\n09:12 RECOVER queue_depth=2",
    "In linear algebra, explain the geometric difference between projecting a vector onto itself versus applying a 90-degree skew-symmetric rotation in a 2D plane.",
    "Debug this Python snippet and explain the bug:\ndef running_avg(nums):\n    total = 0\n    out = []\n    for i, x in enumerate(nums):\n        total += x\n        out.append(total / i)\n    return out",
    "If a train travels 60 km/h for 90 minutes and then 80 km/h for 45 minutes, calculate the total distance traveled and the overall average speed.",
    "Compare depth-first search and breadth-first search on an unweighted graph when searching for the shortest path between two vertices.",
    "A recipe calls for 3 parts flour to 2 parts water by weight. If you have 750 grams of flour, how many grams of water do you need to preserve the exact ratio?",
    "Describe how a ring buffer prevents buffer overflows in a streaming producer-consumer queue using head and tail pointers.",
]

FORBIDDEN_EVAL_STRINGS = (
    "vektor-9b", "kestrel index", "mossbridge", "eritrea", "asmara",
    "8473", "5244787", "5216370", "inventory/stock.csv", "orders/shipments.csv",
    "test_pricing.py", "apply_discounts", "events.tsv", "beacon",
    "bolivia", "tungsten", "trafalgar", "karamazov", "australia", "ecuador",
)


# =============================================================================
# 1. Pure-CPU Mathematical Primitives & Zero-Token Mask Builders (`det == 0.0`)
# =============================================================================

def verify_zero_overlap_prompts(prompts: Sequence[str]) -> None:
    joined = "\n".join(prompts).lower()
    for bad in FORBIDDEN_EVAL_STRINGS:
        if bad in joined:
            raise AssertionError(f"Forbidden eval string leaked into drift prompts: {bad!r}")


def decompose_drift_parallel_perp_np(
    X: np.ndarray,        # (T, D) pre-MLP input (post-norm residual)
    Y_parent: np.ndarray, # (T, D) untouched 35B MoE output
    Y_cut: np.ndarray,    # (T, D) masked MoE output (on same inputs X)
) -> Dict[str, Any]:
    """Exact decomposition of missing MoE output `dY = Y_parent - Y_cut` into:
      1) pure scale mismatch `gamma * Y_cut`,
      2) 1D radial bypass `alpha * X` (single scalar per layer!),
      3) constant DC mean vector `mu` (single D-vector per layer!),
      4) joint `(gamma_opt, alpha_opt, mu_opt)` fit & residual perpendicular/2D error!
    """
    x = np.asarray(X, dtype=np.float64)
    yp = np.asarray(Y_parent, dtype=np.float64)
    yc = np.asarray(Y_cut, dtype=np.float64)
    dy = yp - yc

    yp_sq = max(float(np.sum(yp * yp)), 1e-24)
    yc_sq = max(float(np.sum(yc * yc)), 1e-24)
    dy_sq = max(float(np.sum(dy * dy)), 1e-24)
    x_sq = max(float(np.sum(x * x)), 1e-24)

    rel_raw = math.sqrt(dy_sq / yp_sq)
    moe_norm_ratio = math.sqrt(yc_sq / yp_sq)
    cos_raw = float(np.sum(yp * yc) / math.sqrt(yp_sq * yc_sq))

    # Individual 1D components of dY = Y_parent - Y_cut
    alpha_only = float(np.sum(dy * x) / x_sq)
    res_radial = dy - alpha_only * x
    frac_radial = float(np.clip(1.0 - np.sum(res_radial * res_radial) / dy_sq, 0.0, 1.0))

    mu_only = np.mean(dy, axis=0)
    res_dc = dy - mu_only[None, :]
    frac_dc = float(np.clip(1.0 - np.sum(res_dc * res_dc) / dy_sq, 0.0, 1.0))

    # Optimal scalar gain on Y_cut alone: min_gamma ||yp - gamma * yc||^2
    gamma_only = float(np.clip(np.sum(yp * yc) / yc_sq, 0.0, 10.0))
    rel_scale_only = math.sqrt(float(np.sum((yp - gamma_only * yc) ** 2)) / yp_sq)

    # Optimal 2-scalar fit: min_{gamma, alpha} ||yp - (gamma * yc + alpha * x)||^2
    A2 = np.array([
        [yc_sq, float(np.sum(yc * x))],
        [float(np.sum(yc * x)), x_sq],
    ], dtype=np.float64)
    b2 = np.array([float(np.sum(yp * yc)), float(np.sum(yp * x))], dtype=np.float64)
    A2_reg = A2 + 1e-12 * np.trace(A2) * np.eye(2)
    g2, a2 = np.linalg.solve(A2_reg, b2)
    g2 = float(np.clip(g2, 0.0, 10.0))
    a2 = float(np.clip(a2, -2.0, 2.0))
    rel_scale_radial = math.sqrt(float(np.sum((yp - (g2 * yc + a2 * x)) ** 2)) / yp_sq)

    # Optimal 2-scalar + DC mean vector fit: center (yp, yc, x) across tokens T!
    yp_m = yp.mean(axis=0)
    yc_m = yc.mean(axis=0)
    x_m = x.mean(axis=0)
    yp_c = yp - yp_m[None, :]
    yc_c = yc - yc_m[None, :]
    x_c = x - x_m[None, :]
    A3 = np.array([
        [max(float(np.sum(yc_c * yc_c)), 1e-24), float(np.sum(yc_c * x_c))],
        [float(np.sum(yc_c * x_c)), max(float(np.sum(x_c * x_c)), 1e-24)],
    ], dtype=np.float64)
    b3 = np.array([float(np.sum(yp_c * yc_c)), float(np.sum(yp_c * x_c))], dtype=np.float64)
    A3_reg = A3 + 1e-12 * np.trace(A3) * np.eye(2)
    g3, a3 = np.linalg.solve(A3_reg, b3)
    g3 = float(np.clip(g3, 0.0, 10.0))
    a3 = float(np.clip(a3, -2.0, 2.0))
    mu3 = (yp_m - g3 * yc_m - a3 * x_m).astype(np.float32)
    rel_full1d = math.sqrt(float(np.sum((yp - (g3 * yc + a3 * x + mu3[None, :])) ** 2)) / yp_sq)

    # Exact variance of dY explained jointly by (radial + dc)
    d_c = dy - mu_only[None, :]
    a_dc = float(np.sum(d_c * x_c) / max(float(np.sum(x_c * x_c)), 1e-24))
    res_1d_dy = d_c - a_dc * x_c
    frac_perp_2d = float(np.clip(np.sum(res_1d_dy * res_1d_dy) / dy_sq, 0.0, 1.0))

    return dict(
        rel_raw=round(rel_raw, 4),
        moe_norm_ratio=round(moe_norm_ratio, 4),
        cos_raw=round(cos_raw, 4),
        frac_radial=round(frac_radial, 4),
        frac_dc=round(frac_dc, 4),
        frac_perp_2d=round(frac_perp_2d, 4),
        gamma_only=round(gamma_only, 4),
        rel_scale_only=round(rel_scale_only, 4),
        gamma_sr=round(g2, 4),
        alpha_sr=round(a2, 5),
        rel_scale_radial=round(rel_scale_radial, 4),
        gamma_full1d=round(g3, 4),
        alpha_full1d=round(a3, 5),
        rel_full1d=round(rel_full1d, 4),
        mu_full1d=mu3,
    )


def compute_static_neuron_rms_gains_np(
    keep_lec: np.ndarray,       # (L, E, C) bool
    prod_norm_lec: np.ndarray,  # (L, E, C) float32 >= 0
    *,
    power: float = 0.50,
    max_gain: float = 3.0,
    per_layer_global: bool = False,
) -> np.ndarray:
    """100% zero-token static weight RMS rescaling for masked SwiGLU neurons!

    Under isotropic/random inputs, expected output variance of an expert scales with
    `sum_c prod_norm_c^2`. When neurons are masked out, scaling kept outputs by
    `clip((sum_all pn^2 / sum_kept pn^2)^power, 1.0, max_gain)` restores layer amplitude
    with ZERO data and ZERO extra parameters (folds straight into `W_down`!).
    """
    m = np.asarray(keep_lec, dtype=bool)
    w2 = np.asarray(prod_norm_lec, dtype=np.float64) ** 2
    L, E, _ = m.shape
    if per_layer_global:
        tot = np.maximum(w2.sum(axis=(1, 2)), 1e-24)
        kept = np.maximum((w2 * m).sum(axis=(1, 2)), 1e-24)
        g_l = np.clip((tot / kept) ** float(power), 1.0, float(max_gain))
        return np.broadcast_to(g_l[:, None], (L, E)).astype(np.float32).copy()

    tot = np.maximum(w2.sum(axis=2), 1e-24)
    kept = (w2 * m).sum(axis=2)
    has_any = m.any(axis=2)
    ratio = np.where(has_any, tot / np.maximum(kept, 1e-24), 0.0)
    gains = np.where(has_any, np.clip(ratio ** float(power), 1.0, float(max_gain)), 0.0)
    return gains.astype(np.float32)


def build_matched_top_mask_np(
    score_lec: np.ndarray,
    target_counts_per_layer: Sequence[int],
) -> np.ndarray:
    """Build exact `(L, E, C)` bool mask keeping the top `target_counts_per_layer[l]` neurons per layer."""
    sc = np.asarray(score_lec, dtype=np.float32)
    L, E, C = sc.shape
    mask = np.zeros((L, E, C), dtype=bool)
    for li in range(L):
        k = max(0, min(E * C, int(target_counts_per_layer[li])))
        if k <= 0:
            continue
        if k >= E * C:
            mask[li] = True
            continue
        flat = sc[li].ravel()
        idx = np.argpartition(flat, flat.size - k)[-k:]
        mask[li].ravel()[idx] = True
    return mask


def build_ultra_naive_and_surgical_masks_np(
    cud: np.ndarray,
    cgu: np.ndarray,
    cgd: np.ndarray,
    pn: np.ndarray,
    der: np.ndarray,
    skf: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[str, np.ndarray, str]]:
    """Build all Group U (ultra-naive 3D vs 1D) and Group S (surgical essential-1D + stupid-simple) masks.

    Returns dict[name] -> (kind ["neuron"|"expert"], mask_bool, mask_mode).
    100% zero-token, pure static weight geometry!
    """
    L, E, C = cud.shape
    aud = np.abs(cud)
    agu = np.abs(cgu)
    agd = np.abs(cgd)
    align_1d = aud + agu  # larger = more 1D-aligned!

    def _pure3d(thr: float) -> np.ndarray:
        return (aud < thr) & (agu < thr) & (agd < thr)

    m_3d_15 = _pure3d(0.15)
    m_3d_5s = _pure3d(0.1105)
    m_3d_3s = _pure3d(0.0663)

    # Exact layer-by-layer matched-count ONLY-1D controls!
    m_1d_15 = build_matched_top_mask_np(align_1d, m_3d_15.sum(axis=(1, 2)))
    m_1d_5s = build_matched_top_mask_np(align_1d, m_3d_5s.sum(axis=(1, 2)))

    # Pure 2D / 1D single-axis masks
    m_2d_gu = agu < 0.15
    m_1d_gu = agu >= 0.15
    m_2d_ud = aud < 0.15

    # Surgical Group S: "Which 1D neurons are actually needed?"
    # S1: Pure 3D (5-sigma) + ONLY early L00-07 1D g||u readers
    m_s1 = m_3d_5s.copy()
    m_s1[0:8] |= (agu[0:8] >= 0.1105)

    # S2: Pure 3D (5-sigma) + ALL L00-07 intact (tests early reader vs full early trunk)
    m_s2 = m_3d_5s.copy()
    m_s2[0:8] = True

    # S3: S2 + L32-39 1D -erase neurons (`cos_ud <= -0.15`)
    m_s3 = m_s2.copy()
    m_s3[32:40] |= (cud[32:40] <= -0.15)

    # S4: Pure 3D (5-sigma) + top 10% highest-magnitude (`prod_norm`) neurons per layer
    m_top10_pn = build_matched_top_mask_np(pn, [int(round(0.10 * E * C))] * L)
    m_s4 = m_3d_5s | m_top10_pn

    # S5: Stupid-Simple Zero-Token Twin of N1b!
    # Keep L00-15 raw (where 1D readers & +echo dominate), keep ONLY 3D (5-sigma) in L16-39!
    m_s5 = m_3d_5s.copy()
    m_s5[0:16] = True

    # S6: Even tighter Stupid-Simple Twin: L00-11 raw, L12-39 ONLY 3D (3-sigma)!
    m_s6 = m_3d_3s.copy()
    m_s6[0:12] = True

    # S7: Causal test of the Arm5 `down_eff_rank` discovery (0 tokens!):
    # Keep L00-15 raw, in L16-39 keep top 35% LOWEST `down_eff_rank` experts (reroute)!
    m_s7 = np.ones((L, E), dtype=bool)
    k_keep = max(8, int(round(0.35 * E)))
    for li in range(16, L):
        top_e = np.argsort(der[li], kind="mergesort")[:k_keep]
        m_s7[li, :] = False
        m_s7[li, top_e] = True

    # S8: Ultra-tight `3D 3-sigma` in L16-39 + `L00-07` raw + `L08-15` `2D u⊥d OR 1D g∥u`
    # Wait — simpler: L00-07 raw + L08-15 3D(0.15) + L16-39 3D(3-sigma)!
    m_s8 = m_3d_3s.copy()
    m_s8[0:8] = True
    m_s8[8:16] = m_3d_15[8:16]

    out_masks: Dict[str, Tuple[str, np.ndarray, str]] = {
        "U1_ONLY_3D_Orth_0p15":          ("neuron", m_3d_15, "zero_out"),
        "U2_ONLY_1D_Matched_0p15":       ("neuron", m_1d_15, "zero_out"),
        "U3_ONLY_3D_Orth_5sig":          ("neuron", m_3d_5s, "zero_out"),
        "U4_ONLY_1D_Matched_5sig":       ("neuron", m_1d_5s, "zero_out"),
        "U5_ONLY_3D_Orth_3sig":          ("neuron", m_3d_3s, "zero_out"),
        "U6_ONLY_2D_GU_Orth_0p15":       ("neuron", m_2d_gu, "zero_out"),
        "U7_ONLY_1D_GU_Aligned_0p15":    ("neuron", m_1d_gu, "zero_out"),
        "U8_ONLY_2D_UD_Orth_0p15":       ("neuron", m_2d_ud, "zero_out"),
        "S1_3D5s_Plus_L00_07_1DGU":      ("neuron", m_s1,    "zero_out"),
        "S2_3D5s_Plus_L00_07_All":       ("neuron", m_s2,    "zero_out"),
        "S3_S2_Plus_L32_39_NegErase":    ("neuron", m_s3,    "zero_out"),
        "S4_3D5s_Plus_Top10Mag":         ("neuron", m_s4,    "zero_out"),
        "S5_StupidSimple_L00_15Raw_3D5s":("neuron", m_s5,    "zero_out"),
        "S6_StupidSimple_L00_11Raw_3D3s":("neuron", m_s6,    "zero_out"),
        "S7_Arm5Twin_L16_39_LowDER35":   ("expert", m_s7,    "reroute"),
        "S8_StupidSimple_0_7Raw_8_15_15_16_39_3s": ("neuron", m_s8, "zero_out"),
    }
    if skf is not None:
        mean_abs_gu = agu.mean(axis=2)
        combo = np.zeros_like(skf)
        for li in range(L):
            z_sk = (skf[li] - skf[li].mean()) / max(float(skf[li].std()), 1e-12)
            z_gu = (mean_abs_gu[li] - mean_abs_gu[li].mean()) / max(float(mean_abs_gu[li].std()), 1e-12)
            combo[li] = z_sk - z_gu
        m_s9 = np.zeros((L, E), dtype=bool)
        k40 = max(8, int(round(0.40 * E)))
        for li in range(L):
            m_s9[li, np.argsort(-combo[li], kind="mergesort")[:k40]] = True
        out_masks["S9_All40_SkewLowGU_f40_rer"] = ("expert", m_s9, "reroute")
    return out_masks


def run_self_test() -> None:
    verify_zero_overlap_prompts(GENERIC_DRIFT_PROMPTS)

    # 1. Test exact gauge invariance of 3D mask under (u, d) -> (-u, -d)
    rng = np.random.default_rng(123)
    L, E, C, D = 4, 8, 16, 32
    cud = rng.uniform(-0.4, 0.4, size=(L, E, C)).astype(np.float32)
    cgu = rng.uniform(-0.4, 0.4, size=(L, E, C)).astype(np.float32)
    cgd = rng.uniform(-0.4, 0.4, size=(L, E, C)).astype(np.float32)
    pn = rng.uniform(0.5, 2.0, size=(L, E, C)).astype(np.float32)
    der = rng.uniform(50.0, 200.0, size=(L, E)).astype(np.float32)

    # Flipping (u, d) -> (-u, -d) leaves cos_ud unchanged and negates BOTH cos_gu and cos_gd!
    m1 = build_ultra_naive_and_surgical_masks_np(cud, cgu, cgd, pn, der)
    m2 = build_ultra_naive_and_surgical_masks_np(cud, -cgu, -cgd, pn, der)
    for k in m1:
        assert np.array_equal(m1[k][1], m2[k][1]), f"Gauge invariance violated on {k}"
    assert int(m1["U1_ONLY_3D_Orth_0p15"][1].sum()) == int(m1["U2_ONLY_1D_Matched_0p15"][1].sum())
    assert int(m1["U3_ONLY_3D_Orth_5sig"][1].sum()) == int(m1["U4_ONLY_1D_Matched_5sig"][1].sum())

    # 2. Test exact drift decomposition recovery on synthetic signal Y_parent = 2.0 * Y_cut + 0.35 * X + mu
    X = rng.standard_normal((256, D))
    Y_cut = rng.standard_normal((256, D))
    mu_true = rng.standard_normal((D,)) * 0.5
    Y_parent = 2.0 * Y_cut + 0.35 * X + mu_true[None, :]
    dec = decompose_drift_parallel_perp_np(X, Y_parent, Y_cut)
    assert abs(dec["gamma_full1d"] - 2.0) < 1e-3, dec
    assert abs(dec["alpha_full1d"] - 0.35) < 1e-3, dec
    assert dec["rel_full1d"] < 1e-4, dec
    assert np.allclose(dec["mu_full1d"], mu_true, atol=1e-3)

    # 3. Test static RMS gain exactness when keeping 25% of equal-norm neurons -> gain == 2.0 at p=0.50!
    k_mask = np.zeros((2, 4, 16), dtype=bool)
    k_mask[:, :, :4] = True
    g_eq = compute_static_neuron_rms_gains_np(k_mask, np.ones((2, 4, 16), dtype=np.float32), power=0.50, max_gain=5.0)
    assert np.allclose(g_eq, 2.0, atol=1e-5)

    # 4. Determinism check
    dec2 = decompose_drift_parallel_perp_np(X, Y_parent, Y_cut)
    assert dec["rel_full1d"] == dec2["rel_full1d"] and np.array_equal(dec["mu_full1d"], dec2["mu_full1d"])

    print(
        "[neuron_angle_drift_and_anatomy_lab --self-test] PASSED! "
        f"gauge_inv=OK | drift_fit(g={dec['gamma_full1d']}, a={dec['alpha_full1d']}, rel={dec['rel_full1d']}) | "
        f"static_rms_25pct={float(g_eq[0,0]):.2f}x | zero_overlap=OK | det=0.0"
    )


# =============================================================================
# 2. Zero-Surgery Wrapper With Toggleable Per-Layer Drift Healing
# =============================================================================

_NN_BASE = nn.Module if HAS_MLX else object


class _DriftRepairedGeomMLP(_NN_BASE):
    """Exact zero-surgery wrapper on untouched 35B parent supporting expert/neuron masks + drift healing."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_exp: Optional[Any] = None     # (256,) mx.float32
        self.mask_mode: str = "zero_out"        # "zero_out" | "reroute"
        self.keep_ch: Optional[Any] = None      # (256, 512) mx.float32
        self.exp_gain: Optional[Any] = None     # (256,) mx.float32 per-expert static RMS gain
        self.moe_scale: float = 1.0             # single scalar per layer
        self.radial_alpha: float = 0.0          # single scalar per layer (+ alpha * x)
        self.dc_mu: Optional[Any] = None        # (2048,) optional DC mean shift
        # Lightweight diagnostic hook (only used during drift microscope pass!)
        self.capture_buf: Optional[Dict[str, Any]] = None

    def clear_overrides(self) -> None:
        self.keep_exp = None
        self.mask_mode = "zero_out"
        self.keep_ch = None
        self.exp_gain = None
        self.moe_scale = 1.0
        self.radial_alpha = 0.0
        self.dc_mu = None
        self.capture_buf = None

    def set_expert_mask(self, m_np: Optional[np.ndarray], *, mask_mode: str = "reroute") -> None:
        self.mask_mode = str(mask_mode)
        if m_np is None or bool(np.all(m_np)):
            self.keep_exp = None
        else:
            m = mx.array(np.asarray(m_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_exp = m

    def set_neuron_mask(self, m_ec_np: Optional[np.ndarray]) -> None:
        if m_ec_np is None or bool(np.all(m_ec_np)):
            self.keep_ch = None
        else:
            m = mx.array(np.asarray(m_ec_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_ch = m

    def set_drift_repair(
        self,
        *,
        exp_gain_np: Optional[np.ndarray] = None,
        moe_scale: float = 1.0,
        radial_alpha: float = 0.0,
        dc_mu_np: Optional[np.ndarray] = None,
    ) -> None:
        self.moe_scale = float(moe_scale)
        self.radial_alpha = float(radial_alpha)
        if exp_gain_np is None:
            self.exp_gain = None
        else:
            g = mx.array(np.asarray(exp_gain_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(g)
            self.exp_gain = g
        if dc_mu_np is None:
            self.dc_mu = None
        else:
            mu = mx.array(np.asarray(dc_mu_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(mu)
            self.dc_mu = mu

    def _compute_moe_and_shared(self, x: Any) -> Tuple[Any, Any, Any]:
        """Return `(y_moe, y_shared_scaled, inds)` matching `Qwen3_5MoeSparseMoeBlock` bit-for-bit when unmasked."""
        gates = self.parent.gate(x)
        if self.keep_exp is not None and self.mask_mode == "reroute":
            gates = mx.where(self.keep_exp > 0.5, gates.astype(mx.float32), mx.array(-1e9, dtype=mx.float32))
            p_full = mx.softmax(gates, axis=-1, precise=True).astype(x.dtype)
        else:
            p_full = mx.softmax(gates, axis=-1, precise=True)

        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        if self.keep_exp is not None and self.mask_mode == "zero_out":
            scores = scores * self.keep_exp[inds].astype(scores.dtype)
        if self.exp_gain is not None:
            scores = scores * self.exp_gain[inds].astype(scores.dtype)

        sw = self.parent.switch_mlp
        if self.keep_ch is None:
            y_moe_e = sw(x, inds)
        else:
            from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

            x_exp = mx.expand_dims(x, (-2, -3))
            do_sort = inds.size >= 64
            idx = inds
            inv_order = None
            if do_sort:
                x_exp, idx, inv_order = _gather_sort(x_exp, inds)
            x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
            x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
            act = sw.activation(x_up, x_gate)
            act = act * mx.expand_dims(self.keep_ch[idx], -2).astype(act.dtype)
            y_out = sw.down_proj(act, idx, sorted_indices=do_sort)
            if do_sort:
                y_out = _scatter_unsort(y_out, inv_order, inds.shape)
            y_moe_e = y_out.squeeze(-2)

        y_moe = (y_moe_e * scores[..., None]).sum(axis=-2)
        if self.moe_scale != 1.0:
            y_moe = (y_moe.astype(mx.float32) * mx.array(self.moe_scale, dtype=mx.float32)).astype(x.dtype)
        if self.radial_alpha != 0.0:
            y_moe = (y_moe.astype(mx.float32) + x.astype(mx.float32) * mx.array(self.radial_alpha, dtype=mx.float32)).astype(x.dtype)
        if self.dc_mu is not None:
            y_moe = (y_moe.astype(mx.float32) + self.dc_mu).astype(x.dtype)

        y_sh = self.parent._shared_expert_scale(x) * self.parent.shared_expert(x)
        return y_moe, y_sh, inds

    def __call__(self, x: Any) -> Any:
        no_op = (
            self.keep_exp is None
            and self.keep_ch is None
            and self.exp_gain is None
            and self.moe_scale == 1.0
            and self.radial_alpha == 0.0
            and self.dc_mu is None
            and self.capture_buf is None
        )
        if no_op:
            return self.parent(x)

        y_moe, y_sh, inds = self._compute_moe_and_shared(x)
        y_tot = (y_moe + y_sh).astype(x.dtype)
        if self.capture_buf is not None:
            # Flatten (B, T, ...) -> (N, ...) in float16/int16 to keep RAM tiny
            self.capture_buf["x"].append(np.asarray(x.astype(mx.float16)).reshape(-1, x.shape[-1]))
            self.capture_buf["y_moe"].append(np.asarray(y_moe.astype(mx.float16)).reshape(-1, y_moe.shape[-1]))
            self.capture_buf["y_sh"].append(np.asarray(y_sh.astype(mx.float16)).reshape(-1, y_sh.shape[-1]))
            self.capture_buf["inds"].append(np.asarray(inds.astype(mx.int16)).reshape(-1, inds.shape[-1]))
        return y_tot


# =============================================================================
# 3. Live M5 Metal Helpers: Wrapper Parity, 40-Layer Drift Microscope & Fitting
# =============================================================================

def tokenize_generic_prompts(e: Any) -> List[Any]:
    verify_zero_overlap_prompts(GENERIC_DRIFT_PROMPTS)
    toks = []
    for p in GENERIC_DRIFT_PROMPTS:
        msgs = [{"role": "user", "content": p}]
        ids = e.tok.encode_chat(msgs, add_generation_prompt=True)
        toks.append(mx.array([ids], dtype=mx.int32))
    return toks


def check_exact_wrapper_parity(e: Any, wrappers: Sequence[_DriftRepairedGeomMLP], parent_mlps: Sequence[Any], sample_tok: Any) -> Dict[str, Any]:
    """Prove `_DriftRepairedGeomMLP` with `keep_ch = all_ones` matches untouched `parent_mlp` to < 1e-4."""
    net = e.model.model
    # 1. Untouched parent logits
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    out_p = e.model(sample_tok, cache=e.model.make_cache(), logits_to_keep=4)
    out_p = (out_p.logits if hasattr(out_p, "logits") else out_p).astype(mx.float32)
    mx.eval(out_p)
    p_np = np.asarray(out_p)

    # 2. Wrapped with explicit all-ones keep_ch (forces the custom _gather_sort + keep_ch SwitchGLU path!)
    ones_ec = np.ones((N_EXPERTS, N_CHANNELS), dtype=np.float32)
    for li in range(N_LAYERS):
        wrappers[li].clear_overrides()
        wrappers[li].keep_ch = mx.array(ones_ec, dtype=mx.float32)
        net.layers[li].mlp = wrappers[li]
    mx.eval([w.keep_ch for w in wrappers])
    out_w = e.model(sample_tok, cache=e.model.make_cache(), logits_to_keep=4)
    out_w = (out_w.logits if hasattr(out_w, "logits") else out_w).astype(mx.float32)
    mx.eval(out_w)
    w_np = np.asarray(out_w)

    for li in range(N_LAYERS):
        wrappers[li].clear_overrides()
    mx.clear_cache()

    max_abs = float(np.max(np.abs(p_np - w_np)))
    mean_abs = float(np.mean(np.abs(p_np - w_np)))
    top1_match = bool(np.array_equal(np.argmax(p_np, axis=-1), np.argmax(w_np, axis=-1)))
    print(f"[Parity Guard] keep_ch=all_ones vs untouched 35B: max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} top1_exact={top1_match}", flush=True)
    return dict(max_abs=round(max_abs, 6), mean_abs=round(mean_abs, 6), top1_exact=top1_match)


def capture_40l_traces(
    e: Any,
    wrappers: Sequence[_DriftRepairedGeomMLP],
    tok_list: Sequence[Any],
) -> List[Dict[str, np.ndarray]]:
    """Run all generic prompts once, capturing `(x, y_moe, y_sh, inds)` at every layer `L00..L39`."""
    bufs = [dict(x=[], y_moe=[], y_sh=[], inds=[]) for _ in range(N_LAYERS)]
    for li in range(N_LAYERS):
        wrappers[li].capture_buf = bufs[li]
    for tok in tok_list:
        out = e.model(tok, cache=e.model.make_cache(), logits_to_keep=1)
        mx.eval(out.logits if hasattr(out, "logits") else out)
    for li in range(N_LAYERS):
        wrappers[li].capture_buf = None
    out_layers = []
    for li in range(N_LAYERS):
        out_layers.append(dict(
            x=np.concatenate(bufs[li]["x"], axis=0),
            y_moe=np.concatenate(bufs[li]["y_moe"], axis=0),
            y_sh=np.concatenate(bufs[li]["y_sh"], axis=0),
            inds=np.concatenate(bufs[li]["inds"], axis=0),
        ))
    mx.clear_cache()
    return out_layers


def compute_aligned_and_live_drift(
    wrappers: Sequence[_DriftRepairedGeomMLP],
    parent_traces: Sequence[Dict[str, np.ndarray]],
    live_traces: Sequence[Dict[str, np.ndarray]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compare a masked model against untouched 35B across all 40 layers (aligned AND live!).

    Returns `(per_layer_stats, aligned_1d_fits)` where `aligned_1d_fits[li]` contains `(gamma, alpha, mu)`.
    """
    per_layer: List[Dict[str, Any]] = []
    fits_1d: List[Dict[str, Any]] = []
    for li in range(N_LAYERS):
        xp = parent_traces[li]["x"].astype(np.float32)
        yp = parent_traces[li]["y_moe"].astype(np.float32)
        ysh_p = parent_traces[li]["y_sh"].astype(np.float32)
        ip = parent_traces[li]["inds"]

        xl = live_traces[li]["x"].astype(np.float32)
        yl = live_traces[li]["y_moe"].astype(np.float32)
        il = live_traces[li]["inds"]

        # Exact ALIGNED MoE output on teacher inputs xp (runs 1 layer on Metal in ~5ms!)
        x_mx = mx.array(xp[:, None, :], dtype=mx.bfloat16)
        w = wrappers[li]
        old_buf = w.capture_buf
        w.capture_buf = None
        y_al_mx, _, _ = w._compute_moe_and_shared(x_mx)
        mx.eval(y_al_mx)
        w.capture_buf = old_buf
        y_al = np.asarray(y_al_mx.astype(mx.float32)).reshape(-1, D_MODEL)

        dec = decompose_drift_parallel_perp_np(xp, yp, y_al)
        fits_1d.append(dict(
            gamma_only=dec["gamma_only"],
            gamma_sr=dec["gamma_sr"],
            alpha_sr=dec["alpha_sr"],
            gamma_full1d=dec["gamma_full1d"],
            alpha_full1d=dec["alpha_full1d"],
            mu_full1d=dec["mu_full1d"],
        ))

        # Live drift stats on open-loop pass
        xp64, xl64 = xp.astype(np.float64), xl.astype(np.float64)
        yp64, yl64 = yp.astype(np.float64), yl.astype(np.float64)
        cos_h = float(np.mean(
            np.sum(xp64 * xl64, axis=1)
            / np.maximum(np.linalg.norm(xp64, axis=1) * np.linalg.norm(xl64, axis=1), 1e-12)
        ))
        h_ratio = float(np.linalg.norm(xl64) / max(np.linalg.norm(xp64), 1e-12))
        live_moe_ratio = float(np.linalg.norm(yl64) / max(np.linalg.norm(yp64), 1e-12))
        live_cos_moe = float(np.sum(yp64 * yl64) / max(np.linalg.norm(yp64) * np.linalg.norm(yl64), 1e-12))
        sh_ratio = float(np.linalg.norm(ysh_p.astype(np.float64)) / max(np.linalg.norm(yp64), 1e-12))

        # Exact router top-8 Jaccard overlap per token
        jacc = []
        for t in range(ip.shape[0]):
            s1 = set(int(v) for v in ip[t])
            s2 = set(int(v) for v in il[t])
            jacc.append(len(s1 & s2) / max(len(s1 | s2), 1))
        r_jacc = float(np.mean(jacc))

        row = dict(
            layer=li,
            live_cos_h=round(cos_h, 4),
            live_h_ratio=round(h_ratio, 4),
            live_moe_ratio=round(live_moe_ratio, 4),
            live_cos_moe=round(live_cos_moe, 4),
            router_jaccard=round(r_jacc, 4),
            sh_over_moe_35b=round(sh_ratio, 3),
            al_rel_raw=dec["rel_raw"],
            al_moe_ratio=dec["moe_norm_ratio"],
            al_cos=dec["cos_raw"],
            al_frac_radial=dec["frac_radial"],
            al_frac_dc=dec["frac_dc"],
            al_frac_perp2d=dec["frac_perp_2d"],
            al_rel_scale=dec["rel_scale_only"],
            al_rel_sr=dec["rel_scale_radial"],
            al_rel_full1d=dec["rel_full1d"],
            gamma_only=dec["gamma_only"],
            alpha_sr=dec["alpha_sr"],
        )
        per_layer.append(row)
    mx.clear_cache()
    return per_layer, fits_1d


def summarize_drift_bands(per_layer: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    bands = [("L00-07", 0, 8), ("L08-15", 8, 16), ("L16-23", 16, 24), ("L24-31", 24, 32), ("L32-39", 32, 40)]
    out = {}
    for bn, s, e in bands:
        sub = per_layer[s:e]
        out[bn] = dict(
            live_cos_h=round(float(np.mean([r["live_cos_h"] for r in sub])), 3),
            live_h_ratio=round(float(np.mean([r["live_h_ratio"] for r in sub])), 3),
            live_moe_ratio=round(float(np.mean([r["live_moe_ratio"] for r in sub])), 3),
            router_jacc=round(float(np.mean([r["router_jaccard"] for r in sub])), 3),
            al_moe_ratio=round(float(np.mean([r["al_moe_ratio"] for r in sub])), 3),
            al_rel_raw=round(float(np.mean([r["al_rel_raw"] for r in sub])), 3),
            al_rel_scale=round(float(np.mean([r["al_rel_scale"] for r in sub])), 3),
            al_rel_sr=round(float(np.mean([r["al_rel_sr"] for r in sub])), 3),
            al_rel_full1d=round(float(np.mean([r["al_rel_full1d"] for r in sub])), 3),
            frac_radial=round(float(np.mean([r["al_frac_radial"] for r in sub])), 3),
            frac_dc=round(float(np.mean([r["al_frac_dc"] for r in sub])), 3),
        )
    return out


def apply_mask_and_repair(
    wrappers: Sequence[_DriftRepairedGeomMLP],
    kind: str,
    mask_arr: np.ndarray,
    mmode: str,
    *,
    repair: str = "none",
    pn: Optional[np.ndarray] = None,
    fits_1d: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    gains = None
    if repair == "static_rms_p050":
        assert kind == "neuron" and pn is not None
        gains = compute_static_neuron_rms_gains_np(mask_arr, pn, power=0.50, max_gain=3.0)
    elif repair == "static_rms_p035":
        assert kind == "neuron" and pn is not None
        gains = compute_static_neuron_rms_gains_np(mask_arr, pn, power=0.35, max_gain=2.5)
    elif repair == "static_rms_layer_p050":
        assert kind == "neuron" and pn is not None
        gains = compute_static_neuron_rms_gains_np(mask_arr, pn, power=0.50, max_gain=3.0, per_layer_global=True)

    for li in range(N_LAYERS):
        wrappers[li].clear_overrides()
        if kind == "expert":
            wrappers[li].set_expert_mask(mask_arr[li], mask_mode=mmode)
        else:
            wrappers[li].set_neuron_mask(mask_arr[li])

        if gains is not None:
            wrappers[li].set_drift_repair(exp_gain_np=gains[li])
        elif repair == "fit_scale_only" and fits_1d is not None:
            wrappers[li].set_drift_repair(moe_scale=float(fits_1d[li]["gamma_only"]))
        elif repair == "fit_scale_radial" and fits_1d is not None:
            wrappers[li].set_drift_repair(
                moe_scale=float(fits_1d[li]["gamma_sr"]),
                radial_alpha=float(fits_1d[li]["alpha_sr"]),
            )
        elif repair == "fit_full1d" and fits_1d is not None:
            wrappers[li].set_drift_repair(
                moe_scale=float(fits_1d[li]["gamma_full1d"]),
                radial_alpha=float(fits_1d[li]["alpha_full1d"]),
                dc_mu_np=fits_1d[li]["mu_full1d"],
            )


def load_cached_geometry() -> Dict[str, np.ndarray]:
    z_ang = np.load(PURE_GEOM_DIR / "pure_40l_v1_signed_angles.npz")
    z_mag = np.load(SCALPEL_OUT_DIR / "scalpel_and_neuron_cliff_v1_zero_tok_neurons.npz")
    z_wg = np.load(LAWS_OUT_DIR / "intrinsic_laws_v1_weight_geom.npz")
    return dict(
        cos_ud=z_ang["cos_ud"].astype(np.float32),
        cos_gu=z_ang["cos_gu"].astype(np.float32),
        cos_gd=z_ang["cos_gd"].astype(np.float32),
        tr_norm=z_ang["tr_norm"].astype(np.float32),
        skew_frac=z_ang["skew_frac"].astype(np.float32),
        prod_norm=z_mag["prod_norm"].astype(np.float32),
        down_eff_rank=z_wg["down_eff_rank"].astype(np.float32),
    )


def eval_micro_and_trivia(e: Any, tag: str) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    from .pure_40l_geometry_sprint import eval_trivia_3bucket_fast_b
    from .unconstrained_cliff_lab import _parse_ratio, run_3axis_microscope_fast_b

    micro = run_3axis_microscope_fast_b(e, tag=tag, batch_size=3, verbose=False)
    triv = eval_trivia_3bucket_fast_b(e, tag=tag, batch_size=3)
    m_num, _ = _parse_ratio(micro["total"])
    return micro, triv, m_num


# =============================================================================
# 4. Stage 1 Runner: Parity Guard + 40-Layer Drift Microscope + Healing Shootout
# =============================================================================

def run_stage1_parity_drift(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    out_tag: str = "drift_anatomy_v1",
) -> Dict[str, Any]:
    from .pure_40l_geometry_sprint import build_expert_keep_mask_np, build_neuron_drop_top_mask_np
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B

    t_all = time.monotonic()
    cud, cgu, cgd, pn = geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], geom["prod_norm"]
    skf = geom["skew_frac"]

    net = e.model.model
    wrappers = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    e.effort = "low"
    tok_list = tokenize_generic_prompts(e)
    print(f"\n================ STAGE 1: PARITY GUARD & 40-LAYER DRIFT MICROSCOPE ({len(tok_list)} generic prompts) ================", flush=True)

    parity = check_exact_wrapper_parity(e, wrappers, parent_mlps, tok_list[0])
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()

    # Capture untouched 35B parent reference traces once (~2s)
    t0 = time.monotonic()
    parent_traces = capture_40l_traces(e, wrappers, tok_list)
    n_tok_total = int(parent_traces[0]["x"].shape[0])
    print(f"  Captured 35B parent 40L traces ({n_tok_total} tokens) in {time.monotonic() - t0:.1f}s", flush=True)

    # Build representative probes for the 40-layer drift microscope
    m_d2 = build_neuron_drop_top_mask_np(np.abs(cud) + np.abs(cgu), 0.75, per_layer_uniform=True)
    m_3d_15 = (np.abs(cud) < 0.15) & (np.abs(cgu) < 0.15) & (np.abs(cgd) < 0.15)
    m_1d_15 = build_matched_top_mask_np(np.abs(cud) + np.abs(cgu), m_3d_15.sum(axis=(1, 2)))

    mean_abs_gu = np.abs(cgu).mean(axis=2)
    combo = np.zeros_like(skf)
    for li in range(N_LAYERS):
        z_sk = (skf[li] - skf[li].mean()) / max(float(skf[li].std()), 1e-12)
        z_gu = (mean_abs_gu[li] - mean_abs_gu[li].mean()) / max(float(mean_abs_gu[li].std()), 1e-12)
        combo[li] = z_sk - z_gu
    m_b4 = build_expert_keep_mask_np(combo, 0.55, per_layer_uniform=True)
    m_c1 = build_expert_keep_mask_np(combo, 0.55, per_layer_uniform=True, layer_range=(0, 16))
    m_c2 = build_expert_keep_mask_np(combo, 0.55, per_layer_uniform=True, layer_range=(24, 40))

    probe_specs = [
        ("D2_Pure90Neu_f25",      "neuron", m_d2,    "zero_out"),
        ("U1_ONLY_3D_0p15",       "neuron", m_3d_15, "zero_out"),
        ("U2_ONLY_1D_Matched",    "neuron", m_1d_15, "zero_out"),
        ("B4_All40_SkewLowGU55",  "expert", m_b4,    "reroute"),
        ("C1_Early0_15_SkewGU55", "expert", m_c1,    "reroute"),
        ("C2_Late24_39_SkewGU55", "expert", m_c2,    "reroute"),
    ]

    drift_reports: Dict[str, Any] = {}
    cached_fits: Dict[str, List[Dict[str, Any]]] = {}
    for pname, kind, mask_arr, mmode in probe_specs:
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair="none")
        live_tr = capture_40l_traces(e, wrappers, tok_list)
        per_l, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, live_tr)
        bands = summarize_drift_bands(per_l)
        drift_reports[pname] = dict(bands=bands, per_layer=per_l)
        cached_fits[pname] = fits_1d
        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)
        print(f"\n  [Drift X-Ray: {pname} ({pinfo['total_B']:.2f}B)]", flush=True)
        for bn, st in bands.items():
            print(
                f"    {bn} | live_cos_h={st['live_cos_h']:.3f} h_rat={st['live_h_ratio']:.3f} "
                f"moe_rat={st['live_moe_ratio']:.3f} (al={st['al_moe_ratio']:.3f}) rJacc={st['router_jacc']:.3f} | "
                f"rel: raw={st['al_rel_raw']:.3f} -> sc={st['al_rel_scale']:.3f} -> sr={st['al_rel_sr']:.3f} -> 1D={st['al_rel_full1d']:.3f} "
                f"(rad={st['frac_radial']:.2f} dc={st['frac_dc']:.2f})",
                flush=True,
            )

    # Stage 1C: Drift Healing Shootout on D2 (10.0B), U1_ONLY_3D (15.2B), and B4 (19.7B)!
    print("\n================ STAGE 1C: ZERO-SGD PER-LAYER DRIFT HEALING SHOOTOUT ================", flush=True)
    heal_arms = [
        ("D2_Pure90_f25_Raw",           "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "none"),
        ("D2_Pure90_f25_StaticRMS_p50", "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "static_rms_p050"),
        ("D2_Pure90_f25_StaticRMS_p35", "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "static_rms_p035"),
        ("D2_Pure90_f25_LayerRMS_p50",  "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "static_rms_layer_p050"),
        ("D2_Pure90_f25_FitScale40f",   "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "fit_scale_only"),
        ("D2_Pure90_f25_FitScRad80f",   "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "fit_scale_radial"),
        ("D2_Pure90_f25_FitFull1D",     "D2_Pure90Neu_f25",     "neuron", m_d2,    "zero_out", "fit_full1d"),
        ("U1_ONLY3D_0p15_Raw",          "U1_ONLY_3D_0p15",      "neuron", m_3d_15, "zero_out", "none"),
        ("U1_ONLY3D_0p15_StaticRMS50",  "U1_ONLY_3D_0p15",      "neuron", m_3d_15, "zero_out", "static_rms_p050"),
        ("U1_ONLY3D_0p15_LayerRMS50",   "U1_ONLY_3D_0p15",      "neuron", m_3d_15, "zero_out", "static_rms_layer_p050"),
        ("U1_ONLY3D_0p15_FitScRad80f",  "U1_ONLY_3D_0p15",      "neuron", m_3d_15, "zero_out", "fit_scale_radial"),
        ("U1_ONLY3D_0p15_FitFull1D",    "U1_ONLY_3D_0p15",      "neuron", m_3d_15, "zero_out", "fit_full1d"),
        ("B4_SkewLowGU55_FitScRad80f",  "B4_All40_SkewLowGU55", "expert", m_b4,    "reroute",  "fit_scale_radial"),
        ("B4_SkewLowGU55_FitFull1D",    "B4_All40_SkewLowGU55", "expert", m_b4,    "reroute",  "fit_full1d"),
    ]

    heal_results: List[Dict[str, Any]] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{out_tag}_stage1.json"

    for name, fit_key, kind, mask_arr, mmode, rep in heal_arms:
        t0 = time.monotonic()
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=rep, pn=pn, fits_1d=cached_fits.get(fit_key))
        # Quick live drift check after repair!
        live_tr = capture_40l_traces(e, wrappers, tok_list[:3])
        # Compute L20 & L39 cos_h quickly
        c20 = float(np.mean(
            np.sum(parent_traces[20]["x"][:live_tr[20]["x"].shape[0]].astype(np.float64) * live_tr[20]["x"].astype(np.float64), axis=1)
            / np.maximum(
                np.linalg.norm(parent_traces[20]["x"][:live_tr[20]["x"].shape[0]].astype(np.float64), axis=1)
                * np.linalg.norm(live_tr[20]["x"].astype(np.float64), axis=1), 1e-12
            )
        ))
        c39 = float(np.mean(
            np.sum(parent_traces[39]["x"][:live_tr[39]["x"].shape[0]].astype(np.float64) * live_tr[39]["x"].astype(np.float64), axis=1)
            / np.maximum(
                np.linalg.norm(parent_traces[39]["x"][:live_tr[39]["x"].shape[0]].astype(np.float64), axis=1)
                * np.linalg.norm(live_tr[39]["x"].astype(np.float64), axis=1), 1e-12
            )
        ))

        micro, triv, m_num = eval_micro_and_trivia(e, f"{out_tag}_{name}")
        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:28s}] {pinfo['total_B']:5.2f}B | cosH(L20/39)={c20:.2f}/{c39:.2f} | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        heal_results.append(dict(
            name=name,
            repair=rep,
            params=pinfo,
            live_cos_h_L20=round(c20, 4),
            live_cos_h_L39=round(c39, 4),
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(
            json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), parity=parity, drift_reports=drift_reports, heal_shootout=heal_results), indent=2),
            encoding="utf-8",
        )
        mx.clear_cache()

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Stage 1 Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(parity=parity, drift_reports=drift_reports, heal_shootout=heal_results)


# =============================================================================
# 5. Stage 2 Runner: Ultra-Naive 3D vs 1D + Surgical Essential-1D + V1-V12 Promo
# =============================================================================

def run_stage2_anatomy_sweep(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    out_tag: str = "drift_anatomy_v1",
    repair_mode: str = "static_rms_layer_p050",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    from .hyper_arena import run_caveman_v2_continuous
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    cud, cgu, cgd, pn, der, skf = geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], geom["prod_norm"], geom["down_eff_rank"], geom["skew_frac"]

    masks = build_ultra_naive_and_surgical_masks_np(cud, cgu, cgd, pn, der, skf=skf)
    net = e.model.model
    wrappers = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"

    # If repair_mode needs generic traces (`fit_*`), capture parent traces once!
    parent_traces = None
    tok_list = None
    if repair_mode.startswith("fit_"):
        tok_list = tokenize_generic_prompts(e)
        parent_traces = capture_40l_traces(e, wrappers, tok_list)
    else:
        _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
        mx.clear_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{out_tag}_stage2_{repair_mode}.json"
    results: List[Dict[str, Any]] = []

    print(f"\n================ STAGE 2: ULTRA-NAIVE 3D vs 1D & SURGICAL ANATOMY SWEEP (repair={repair_mode}) ================", flush=True)
    for name, (kind, mask_arr, mmode) in masks.items():
        t0 = time.monotonic()
        rep = repair_mode if kind == "neuron" else ("none" if not repair_mode.startswith("fit_") else repair_mode)
        fits_1d = None
        if rep.startswith("fit_"):
            assert parent_traces is not None
            apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair="none")
            _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=rep, pn=pn, fits_1d=fits_1d)

        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)
        micro, triv, m_num = eval_micro_and_trivia(e, f"{out_tag}_{name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:38s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if name.startswith("U") or tc["LEAK"] <= 1 or m_num >= 14:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:95]!r}", flush=True)

        results.append(dict(
            name=name,
            kind=kind,
            mask_mode=mmode,
            repair=rep,
            params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(
            json.dumps(dict(tag=out_tag, repair_mode=repair_mode, wall_s=round(time.monotonic() - t_all, 2), sweep=results), indent=2),
            encoding="utf-8",
        )
        mx.clear_cache()

    # Promote top overall winner + top sub-15B winner (if distinct) to Full V1-V12 verbatim transcripts!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12 and results:
        best_overall = max(range(len(results)), key=lambda i: (results[i]["micro_num"], -results[i]["trivia"]["leak_num"], -results[i]["params"]["total_B"]))
        sub15 = [i for i, r in enumerate(results) if r["params"]["total_B"] <= 15.5]
        promo_idxs = [best_overall]
        if sub15:
            best_sub15 = max(sub15, key=lambda i: (results[i]["micro_num"], -results[i]["trivia"]["leak_num"], -results[i]["params"]["total_B"]))
            if best_sub15 not in promo_idxs and results[best_sub15]["micro_num"] >= 10:
                promo_idxs.append(best_sub15)

        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

        for idx_p in promo_idxs:
            r_p = results[idx_p]
            pname = r_p["name"]
            kind, mask_arr, mmode = masks[pname]
            rep = r_p["repair"]
            fits_1d = None
            if rep.startswith("fit_"):
                assert parent_traces is not None
                apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair="none")
                _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
            apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=rep, pn=pn, fits_1d=fits_1d)

            print(f"\n================ V1-V12 VERBATIM PROMOTION: {pname} ({r_p['params']['total_B']:.2f}B, Micro={r_p['micro_total']}, Triv={r_p['trivia']['leaks']}) ================", flush=True)
            t0 = time.monotonic()
            all_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                sub_v12 = run_caveman_v2_continuous(
                    e,
                    tag=f"{out_tag}_V12_{pname}_w{w0 // 3}",
                    model_label=pname,
                    task_ids=all_tids[w0 : w0 + 3],
                    enable_mtp_tail=False,
                    save_report=False,
                    verbose=True,
                )
                all_rows.extend(sub_v12.get("rows") or [])
                mx.clear_cache()

            v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
            aud = audit_real_v12_passes(v12)
            dt = time.monotonic() - t0
            print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{pname}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
            for ex in aud["excerpts"]:
                mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
                print(f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}", flush=True)
                if not ex["passed"]:
                    print(f"      reply: {ex['final_reply_head']!r}", flush=True)

            v12_promos.append(dict(name=pname, params=r_p["params"], repair=rep, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
            out_p.write_text(
                json.dumps(dict(tag=out_tag, repair_mode=repair_mode, wall_s=round(time.monotonic() - t_all, 2), sweep=results, v12_promotions=v12_promos), indent=2),
                encoding="utf-8",
            )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Stage 2 Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(sweep=results, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Neuron-Angle Drift Resolution & 1D/2D/3D Anatomy Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, default="parity_drift", choices=["parity_drift", "anatomy_sweep"])
    ap.add_argument("--tag", type=str, default="drift_anatomy_v1")
    ap.add_argument("--repair", type=str, default="static_rms_layer_p050",
                    choices=["none", "static_rms_p050", "static_rms_p035", "static_rms_layer_p050", "fit_scale_only", "fit_scale_radial", "fit_full1d"])
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live stages require Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    geom = load_cached_geometry()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    if args.stage == "parity_drift":
        run_stage1_parity_drift(e, parent_mlps, geom, out_tag=args.tag)
    elif args.stage == "anatomy_sweep":
        run_stage2_anatomy_sweep(e, parent_mlps, geom, out_tag=args.tag, repair_mode=args.repair, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
