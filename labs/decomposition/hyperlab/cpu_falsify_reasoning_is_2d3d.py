#!/usr/bin/env python3
"""Pure-CPU Falsification of `Reasoning ⊂ 2D/3D` & Static Geometric Narrowing (`cpu_falsify_reasoning_is_2d3d.py`).

Tests two razor-sharp questions using ONLY existing cached artifacts on disk (zero GPU/MLX, ~30s):

  F1. Aggressive Hunt for 1D Reasoning Exceptions (Try to FALSIFY `Reasoning ⊂ 2D/3D`!)
      - Checks 4 strict, independent Reasoning neuron sets (`R_spec_5x`, `R_spec_2x`,
        `R_3B_spec`, `R_top90_energy`) against matched `T_spec_5x` & `E_spec_5x` controls.
      - Reports threshold-free `max(|cos_gd|, |cos_ud|)` percentiles + energy-weighted shares.
      - Autopsies the top 1D neurons that fire on `R_pure` using `atlas_v1_scores.npz`
        (`hb_flag`, `push_endthink`, `push_toolcall`, `p1d_top1_z`, `out_eP`, `E_E/E_R`)
        to determine whether they are plumbing/control/English overlap OR genuine 1D reasoning.

  F2. Zero-Text Static Geometric Narrowing Microscope (Can We Narrow Below 55.9%?)
      - Evaluates every 100% zero-text static weight property (`cos_ud`, `cos_gd`, `cos_gu`,
        signed & unsigned, `wd_norm2`, `p1d_top1_z`, `out_dk`, `in_dk`, `skew_frac`, `tr_norm`)
        via exact raw AND activity-matched AUROC separating `R_spec_5x` from `T_spec_5x`
        and from `All Other Active Neurons` (both globally and strictly INSIDE 2D/3D).
      - Builds a clean Zero-Text Static Pareto Ladder showing how tight a box inside 2D/3D
        still captures high `R_pure` energy while rejecting Trivia/English.

  F3. Depth-by-Depth Audit (`L00..L39` & 5 Bands)
      - Checks whether `Reasoning ⊂ 2D/3D` holds uniformly across all 40 layers or breaks
        in Early (`L00-07`) / Late (`L32-39`) layers.

  F4. Live-Weight Action on 25 Real Mind-Changing Reasoning Steps (`dF_parent` on `arm5_base_6p03B`)
      - Exact 6-species pure-CPU forward pass (`1D_Pos`, `1D_Neg`, `1D_GD`, `2D_GU_Pos`,
        `2D_GU_Neg`, `Pure3D`, `0.0` parity error) on 1,024 held-out vault tokens across 8 layers.
      - Measures each species' share of general output vs. actual `dF_parent` reasoning subspace
        (enrichment ratio), plus a free cross-layer 1D Boomerang check (`y_1d_pos` vs `y_1d_neg`).

Usage:
  python cpu_falsify_reasoning_is_2d3d.py --self-test
  python cpu_falsify_reasoning_is_2d3d.py --run
"""
from __future__ import annotations

import argparse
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

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from .cpu_falsify_theory import _silu, load_bucketed_layer_cpu
from .hyper_vault import unpack_int8_g64_np

NT_FAST = DECOMP_DIR / "out/neuron_tree/nt_fast"
OUT_DIR = HYPERLAB_OUT / "cpu_falsify_reasoning_2d3d"
VAULT_DIR = VAULT_ROOT / "vault_69babafcc456"

SPECIES6_NAMES = (
    "1D_Pos",
    "1D_Neg",
    "1D_GD",
    "2D_GU_Pos",
    "2D_GU_Neg",
    "Pure3D",
)


# =============================================================================
# 0. Exact Math Helpers (AUROC, 6-Species Exact Partition, Matched Controls)
# =============================================================================

def auroc_exact_np(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    *,
    max_per_class: int = 120_000,
    seed: int = 42,
) -> float:
    """Exact rank-based AUROC (`P(s_pos > s_neg) + 0.5 P(s_pos == s_neg)`), subsampling cleanly if huge."""
    pos = np.asarray(scores[pos_mask], dtype=np.float64)
    neg = np.asarray(scores[neg_mask], dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    rng = np.random.default_rng(seed)
    if pos.size > max_per_class:
        pos = pos[rng.choice(pos.size, max_per_class, replace=False)]
    if neg.size > max_per_class:
        neg = neg[rng.choice(neg.size, max_per_class, replace=False)]

    all_s = np.concatenate([pos, neg])
    n_pos = pos.size
    n_neg = neg.size
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]

    # Average ranks for ties (1-indexed)
    n = sorted_s.size
    ranks = np.empty(n, dtype=np.float64)
    # Fast vectorized tie handling
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = sorted_s[1:] != sorted_s[:-1]
    diff[n] = True
    boundaries = np.flatnonzero(diff)
    for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
        ranks[b0:b1] = 0.5 * (b0 + b1 - 1) + 1.0

    inv_ranks = np.empty(n, dtype=np.float64)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(inv_ranks[:n_pos].sum())
    u = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1.0)
    return float(u / (n_pos * n_neg))


def auroc_matched_deciles_np(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    activity: np.ndarray,
    *,
    n_bins: int = 10,
    seed: int = 42,
) -> float:
    """Activity-matched AUROC: weighted mean AUROC within `n_bins` quantiles of total activity."""
    both = pos_mask | neg_mask
    if not np.any(both):
        return 0.5
    edges = np.quantile(activity[both], np.linspace(0.0, 1.0, n_bins + 1))
    edges[-1] += 1e-12
    aucs: List[float] = []
    weights: List[float] = []
    for bi in range(n_bins):
        in_b = (activity >= edges[bi]) & (activity < edges[bi + 1])
        pm = pos_mask & in_b
        nm = neg_mask & in_b
        np_b = int(pm.sum())
        nn_b = int(nm.sum())
        if np_b >= 20 and nn_b >= 20:
            aucs.append(auroc_exact_np(scores, pm, nm, max_per_class=25_000, seed=seed + bi))
            weights.append(float(min(np_b, nn_b)))
    if not aucs:
        return 0.5
    return float(np.average(aucs, weights=weights))


def classify_6species_np(
    cos_ud: np.ndarray,
    cos_gd: np.ndarray,
    cos_gu: np.ndarray,
    *,
    thr_1d: float = 0.15,
    thr_gu: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Disjoint, exhaustive 6-way partition of SwiGLU neurons (`sum(masks) == 1` everywhere)."""
    is_1d_pos = cos_ud >= thr_1d
    is_1d_neg = cos_ud <= -thr_1d
    is_1d_gd = (~is_1d_pos) & (~is_1d_neg) & (np.abs(cos_gd) >= thr_1d)
    is_rot = ~(is_1d_pos | is_1d_neg | is_1d_gd)
    is_2d_gu_pos = is_rot & (cos_gu >= thr_gu)
    is_2d_gu_neg = is_rot & (cos_gu <= -thr_gu)
    is_pure3d = is_rot & (~is_2d_gu_pos) & (~is_2d_gu_neg)
    return {
        "1D_Pos": is_1d_pos,
        "1D_Neg": is_1d_neg,
        "1D_GD": is_1d_gd,
        "2D_GU_Pos": is_2d_gu_pos,
        "2D_GU_Neg": is_2d_gu_neg,
        "Pure3D": is_pure3d,
    }


def forward_6species_cpu(
    x: np.ndarray,           # (N, D) float32
    top8_idx: np.ndarray,    # (N, 8) int
    top8_w: np.ndarray,      # (N, 8) float32
    buckets: Sequence[Dict[str, Any]],
    *,
    thr_1d: float = 0.15,
    thr_gu: float = 0.15,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact pure-CPU MoE forward split into 6 disjoint geometric species (`sum == y_tot`)."""
    N, D = x.shape
    y_tot = np.zeros((N, D), dtype=np.float64)
    y_sp = {nm: np.zeros((N, D), dtype=np.float64) for nm in SPECIES6_NAMES}

    idx_i = top8_idx.astype(np.int32)
    w_f = top8_w.astype(np.float32)

    tok_ids = np.repeat(np.arange(N, dtype=np.int32), idx_i.shape[1])
    exp_ids = idx_i.ravel()
    w_flat = w_f.ravel()

    order = np.argsort(exp_ids, kind="mergesort")
    exp_s = exp_ids[order]
    tok_s = tok_ids[order]
    w_s = w_flat[order]
    uniq_e, starts, counts = np.unique(exp_s, return_index=True, return_counts=True)
    e_to_slice = {int(e): (int(st), int(st + c)) for e, st, c in zip(uniq_e, starts, counts)}

    for bk in buckets:
        e_live = bk["e_live"]
        remap = bk["remap"]
        active = bk["active"]
        G_b, U_b, D_b = bk["G"], bk["U"], bk["D"]

        orig_experts = np.flatnonzero(remap < e_live)
        for ex in orig_experts:
            ex_i = int(ex)
            sl = e_to_slice.get(ex_i)
            if sl is None:
                continue
            st, ed = sl
            t_loc = tok_s[st:ed]
            w_loc = w_s[st:ed]
            row = int(remap[ex_i])
            act_mask = active[row]
            if not np.any(act_mask):
                continue

            Ge = G_b[row, act_mask, :]        # (k, D)
            Ue = U_b[row, act_mask, :]        # (k, D)
            De_dk = D_b[row][:, act_mask]     # (D, k)
            dn_col = De_dk.T                  # (k, D)

            xe = x[t_loc]                     # (m, D)
            h = _silu(xe @ Ge.T) * (xe @ Ue.T)  # (m, k)
            yw = (h @ De_dk.T) * w_loc[:, None]
            np.add.at(y_tot, t_loc, yw)

            # Signed triangle from exact active weights
            gn = np.maximum(np.linalg.norm(Ge, axis=1), 1e-12)
            un = np.maximum(np.linalg.norm(Ue, axis=1), 1e-12)
            dn = np.maximum(np.linalg.norm(dn_col, axis=1), 1e-12)
            c_ud = np.sum(Ue * dn_col, axis=1) / (un * dn)
            c_gd = np.sum(Ge * dn_col, axis=1) / (gn * dn)
            c_gu = np.sum(Ge * Ue, axis=1) / (gn * un)
            sp_masks = classify_6species_np(c_ud, c_gd, c_gu, thr_1d=thr_1d, thr_gu=thr_gu)

            for nm, mk in sp_masks.items():
                if np.any(mk):
                    ys = (h[:, mk] @ De_dk[:, mk].T) * w_loc[:, None]
                    np.add.at(y_sp[nm], t_loc, ys)

    return y_tot.astype(np.float32), {nm: arr.astype(np.float32) for nm, arr in y_sp.items()}


def fit_ridge_logit_score_np(
    X_feat: np.ndarray,      # (M, F) standardized features
    y_bin: np.ndarray,       # (M,) in {0, 1}
    *,
    l2: float = 10.0,
) -> np.ndarray:
    """Fast balanced ridge discriminant weights `w (F,)` (pure NumPy, zero sklearn dependency)."""
    pos = y_bin > 0.5
    neg = ~pos
    # Balance class weights so rare class gets equal leverage
    w_row = np.where(pos, 0.5 / max(float(pos.sum()), 1.0), 0.5 / max(float(neg.sum()), 1.0))
    y_signed = np.where(pos, 1.0, -1.0)
    Xw = X_feat * w_row[:, None]
    A = X_feat.T @ Xw + float(l2) * np.eye(X_feat.shape[1], dtype=np.float64) / max(X_feat.shape[0], 1)
    b = X_feat.T @ (w_row * y_signed)
    w = np.linalg.solve(A, b)
    n = np.linalg.norm(w)
    return (w / max(n, 1e-12)).astype(np.float64)


# =============================================================================
# 1. Pure-CPU Synthetic Ground-Truth Self-Test (`--self-test`)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(123)

    # (A) Exact 6-species partition parity on synthetic bucketed MoE
    N, D, E, K = 64, 64, 8, 16
    scale = 1.0 / math.sqrt(D)
    G = (rng.standard_normal((E, K, D)) * scale).astype(np.float32)
    U = (rng.standard_normal((E, K, D)) * scale).astype(np.float32)
    D_w = (rng.standard_normal((E, D, K)) * scale).astype(np.float32)
    # Plant clear 1D_Pos, 1D_Neg, 2D_GU_Pos channels
    D_w[:, :, 0] = U[:, 0, :]
    D_w[:, :, 1] = -U[:, 1, :]
    G[:, 2, :] = U[:, 2, :]
    bks = [dict(e_live=E, w_pad=K, remap=np.arange(E, dtype=np.int32), active=np.ones((E, K), dtype=bool), G=G, U=U, D=D_w)]
    x = rng.standard_normal((N, D)).astype(np.float32)
    t_idx = rng.integers(0, E, size=(N, 2)).astype(np.int32)
    t_w = np.full((N, 2), 0.5, dtype=np.float32)
    y_tot, y_sp = forward_6species_cpu(x, t_idx, t_w, bks)
    y_sum = sum(y_sp.values())
    parity = float(np.max(np.abs(y_sum - y_tot)))
    rel_parity = parity / max(float(np.max(np.abs(y_tot))), 1e-12)
    assert rel_parity < 1e-6, f"6-species parity failed: abs={parity}, rel={rel_parity}"
    assert float(np.sum(y_sp["1D_Pos"] ** 2)) > 0 and float(np.sum(y_sp["1D_Neg"] ** 2)) > 0

    # (B) AUROC & activity-matched AUROC recovery on planted signal vs pure noise
    M = 4000
    act = rng.lognormal(0.0, 1.0, size=M)
    pos = np.zeros(M, dtype=bool); pos[:1000] = True
    neg = ~pos
    # Pure signal feature
    sig = np.where(pos, 1.5, -1.5) + rng.standard_normal(M) * 0.25
    auc_sig = auroc_exact_np(sig, pos, neg)
    assert auc_sig > 0.99, f"AUROC signal failed: {auc_sig}"
    # Confounded feature (depends ONLY on activity, pos has higher activity)
    pos_c = act > np.median(act)
    neg_c = ~pos_c
    # Shuffle slightly so each decile has overlap
    flip = rng.random(M) < 0.25
    pos_c = np.where(flip, ~pos_c, pos_c)
    neg_c = ~pos_c
    auc_raw_conf = auroc_exact_np(act, pos_c, neg_c)
    auc_match_conf = auroc_matched_deciles_np(act, pos_c, neg_c, act)
    assert auc_raw_conf > 0.70 and abs(auc_match_conf - 0.5) < 0.08, (auc_raw_conf, auc_match_conf)

    # (C) Synthetic dF_parent enrichment flags planted 1D driver vs pure 2D/3D driver
    Q_df, _ = np.linalg.qr(rng.standard_normal((D, 4)))
    y_1d_planted = rng.standard_normal((N, 4)) @ Q_df.T
    y_3d_bg = rng.standard_normal((N, D)) * 1.0
    y_tot_s = y_1d_planted + y_3d_bg
    gen_1d = float(np.sum(y_1d_planted ** 2) / np.sum(y_tot_s ** 2))
    df_1d = float(np.sum((y_1d_planted @ Q_df) ** 2) / np.sum((y_tot_s @ Q_df) ** 2))
    assert df_1d / gen_1d > 3.0, (df_1d, gen_1d)

    print(
        "[cpu_falsify_reasoning_is_2d3d --self-test] PASS! "
        f"(6sp_parity={parity:.1e} | auc_sig={auc_sig:.4f} | "
        f"confound raw={auc_raw_conf:.3f} -> matched={auc_match_conf:.3f} | "
        f"planted_1d_dF_enrich={df_1d/gen_1d:.2f}x)"
    )


# =============================================================================
# 2. Load All Cached Arrays Once (Pure CPU, ~2s)
# =============================================================================

def load_all_neuron_caches() -> Dict[str, Any]:
    ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
    cos_ud = ang["cos_ud"].astype(np.float32)
    cos_gd = ang["cos_gd"].astype(np.float32)
    cos_gu = ang["cos_gu"].astype(np.float32)
    tr_norm = ang["tr_norm"].astype(np.float32)      # (40, 256)
    skew_frac = ang["skew_frac"].astype(np.float32)  # (40, 256)
    ang.close()

    cm = np.load(HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_cloud_map.npz")
    E = cm["neu_energy"].astype(np.float64)          # (4, 40, 256, 512): R, E, T, O
    wd_norm2 = cm["wd_norm2"].astype(np.float32)     # (40, 256, 512)
    neu_static = cm["neu_static"].astype(np.float32) # (40, 256, 512)
    cm.close()

    at = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
    atlas = {
        k: at[k].astype(np.float32) if at[k].dtype != np.bool_ else at[k].astype(bool)
        for k in (
            "out_dk", "in_dk", "p1d_top1_z",
            "push_endthink", "push_toolcall", "push_imend",
            "hb_flag", "out_eP", "out_eL", "out_eC", "out_eR",
        )
    }
    at.close()

    m_3b = ~np.load(NT_FAST / "importance/Law3_SqrtDC_sp_t8.npz")["drop"].astype(bool)

    # Normalize each domain so total energy = 1.0 (fair cross-domain comparison)
    En = E / np.maximum(E.sum(axis=(1, 2, 3), keepdims=True), 1e-30)
    eR, eE, eT, eO = En[0], En[1], En[2], En[3]
    tot_n = eR + eE + eT + eO
    m_1d = np.maximum(np.abs(cos_ud), np.abs(cos_gd))

    # Broadcast expert-level static features to (40, 256, 512)
    skew_full = np.broadcast_to(skew_frac[:, :, None], cos_ud.shape).copy()
    tr_full = np.broadcast_to(tr_norm[:, :, None], cos_ud.shape).copy()
    layer_full = np.broadcast_to(np.arange(N_LAYERS, dtype=np.float32)[:, None, None], cos_ud.shape).copy()

    return dict(
        cos_ud=cos_ud, cos_gd=cos_gd, cos_gu=cos_gu, m_1d=m_1d,
        skew_full=skew_full, tr_full=tr_full, layer_full=layer_full,
        E=E, En=En, eR=eR, eE=eE, eT=eT, eO=eO, tot_n=tot_n,
        wd_norm2=wd_norm2, neu_static=neu_static,
        atlas=atlas, m_3b=m_3b,
    )


# =============================================================================
# 3. F1: Aggressive Hunt for 1D Reasoning Exceptions
# =============================================================================

def _summarize_neuron_set(
    mk: np.ndarray,
    D: Dict[str, Any],
    sp6: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    n = int(mk.sum())
    if n == 0:
        return dict(count=0)
    m1 = D["m_1d"][mk]
    eR = D["eR"][mk]
    eR_sum = float(eR.sum())
    eT_sum = float(D["eT"][mk].sum())
    eE_sum = float(D["eE"][mk].sum())
    eO_sum = float(D["eO"][mk].sum())
    is_1d = m1 >= 0.15
    is_1d_strong = m1 >= 0.25
    is_2d_gu = sp6["2D_GU_Pos"][mk] | sp6["2D_GU_Neg"][mk]
    is_pure3d = sp6["Pure3D"][mk]

    # Energy-weighted 1D vs 2D/3D share inside this set
    ew_1d = float(eR[is_1d].sum()) / max(eR_sum, 1e-30)
    ew_1d_strong = float(eR[is_1d_strong].sum()) / max(eR_sum, 1e-30)
    ew_2dgu = float(eR[is_2d_gu].sum()) / max(eR_sum, 1e-30)
    ew_3d = float(eR[is_pure3d].sum()) / max(eR_sum, 1e-30)

    return dict(
        count=n,
        pct_of_35b=round(100.0 * n / mk.size, 4),
        R_energy_pct=round(100.0 * eR_sum, 2),
        E_energy_pct=round(100.0 * eE_sum, 2),
        T_energy_pct=round(100.0 * eT_sum, 2),
        O_energy_pct=round(100.0 * eO_sum, 2),
        m1d_p50=round(float(np.percentile(m1, 50)), 4),
        m1d_p75=round(float(np.percentile(m1, 75)), 4),
        m1d_p90=round(float(np.percentile(m1, 90)), 4),
        m1d_p95=round(float(np.percentile(m1, 95)), 4),
        m1d_p99=round(float(np.percentile(m1, 99)), 4),
        count_pct_1D=round(100.0 * float(is_1d.mean()), 2),
        count_pct_1D_strong25=round(100.0 * float(is_1d_strong.mean()), 2),
        count_pct_2D_GU=round(100.0 * float(is_2d_gu.mean()), 2),
        count_pct_Pure3D=round(100.0 * float(is_pure3d.mean()), 2),
        energy_pct_1D=round(100.0 * ew_1d, 2),
        energy_pct_1D_strong25=round(100.0 * ew_1d_strong, 2),
        energy_pct_2D_GU=round(100.0 * ew_2dgu, 2),
        energy_pct_Pure3D=round(100.0 * ew_3d, 2),
        kr_3b_pct=round(100.0 * float(D["m_3b"][mk].mean()), 2),
    )


def _topk_mask_within(score: np.ndarray, base_mask: np.ndarray, k: int) -> np.ndarray:
    idx = np.flatnonzero(base_mask.ravel())
    if idx.size <= k:
        return base_mask.copy()
    vals = score.ravel()[idx]
    top_local = np.argpartition(vals, vals.size - k)[vals.size - k :]
    out = np.zeros(base_mask.size, dtype=bool)
    out[idx[top_local]] = True
    return out.reshape(base_mask.shape)


def _top_energy_cover_mask(energy: np.ndarray, target_frac: float = 0.90) -> np.ndarray:
    flat = energy.ravel()
    order = np.argsort(flat)[::-1]
    csum = np.cumsum(flat[order])
    cutoff = int(np.searchsorted(csum, target_frac * float(csum[-1]))) + 1
    out = np.zeros(flat.size, dtype=bool)
    out[order[:cutoff]] = True
    return out.reshape(energy.shape)


def run_f1_hunt_1d_exceptions(D: Dict[str, Any], sp6: Dict[str, np.ndarray]) -> Dict[str, Any]:
    t0 = time.monotonic()
    eR, eE, eT, eO = D["eR"], D["eE"], D["eT"], D["eO"]
    active = D["tot_n"] > 0
    eps = 1e-18

    max_other_R = np.maximum(np.maximum(eT, eE), eO)
    r_spec_5x = active & (eR > 5.0 * np.maximum(max_other_R, eps))
    r_spec_2x = active & (eR > 2.0 * np.maximum(eT, eps)) & (eR > 2.0 * np.maximum(eE, eps)) & (eR > 1.5 * np.maximum(eO, eps))
    r_3b_spec = D["m_3b"] & (eR > 2.0 * np.maximum(eT, eps)) & (eR > 2.0 * np.maximum(eE, eps))
    r_top90 = _top_energy_cover_mask(eR, 0.90)
    r_top95 = _top_energy_cover_mask(eR, 0.95)

    # Strict Trivia-only and English-only controls (exact same 5x rule!)
    t_spec_5x = active & (eT > 5.0 * np.maximum(np.maximum(eR, eE), eO))
    e_spec_5x = active & (eE > 5.0 * np.maximum(np.maximum(eR, eT), eO))

    sets = {
        "R_spec_5x_Top100": _topk_mask_within(eR, r_spec_5x, 100),
        "R_spec_5x_Top1000": _topk_mask_within(eR, r_spec_5x, 1000),
        "R_spec_5x_Top10000": _topk_mask_within(eR, r_spec_5x, 10000),
        "R_spec_5x_All": r_spec_5x,
        "R_spec_2x_All": r_spec_2x,
        "R_3B_Kept_Spec": r_3b_spec,
        "R_Top90pct_Energy": r_top90,
        "R_Top95pct_Energy": r_top95,
        "CTRL_T_spec_5x_Top1000": _topk_mask_within(eT, t_spec_5x, 1000),
        "CTRL_T_spec_5x_All": t_spec_5x,
        "CTRL_E_spec_5x_Top1000": _topk_mask_within(eE, e_spec_5x, 1000),
        "CTRL_E_spec_5x_All": e_spec_5x,
    }
    set_summaries = {nm: _summarize_neuron_set(mk, D, sp6) for nm, mk in sets.items()}

    # Autopsy of the 1D exceptions! Compare:
    # (1) Top-500 1D neurons by raw R_pure energy (what makes up the 11.07%?)
    # (2) Top-200 1D neurons inside strict R_spec_5x (are ANY of them genuine pure reasoning?)
    # (3) Top-500 2D/3D neurons inside strict R_spec_5x (reference: what real reasoning neurons look like!)
    is_1d_all = D["m_1d"] >= 0.15
    top500_1d_rawR = _topk_mask_within(eR, is_1d_all & active, 500)
    top200_1d_Rspec = _topk_mask_within(eR, is_1d_all & r_spec_5x, 200)
    top500_rot_Rspec = _topk_mask_within(eR, (~is_1d_all) & r_spec_5x, 500)
    top500_rot_rawR = _topk_mask_within(eR, (~is_1d_all) & active, 500)

    at = D["atlas"]

    def _autopsy(mk: np.ndarray) -> Dict[str, Any]:
        if not np.any(mk):
            return dict(count=0)
        eR_m = eR[mk]; eE_m = eE[mk]; eT_m = eT[mk]; eO_m = eO[mk]
        # Domain dominance breakdown inside this group
        dom_E = eE_m > eR_m
        dom_T = eT_m > eR_m
        dom_O = eO_m > eR_m
        dom_R_strict = (eR_m > 2.0 * np.maximum(np.maximum(eE_m, eT_m), eO_m))
        # Control / plumbing flags
        ctrl_tok = (
            (np.abs(at["push_endthink"][mk]) > 2.5)
            | (np.abs(at["push_toolcall"][mk]) > 2.5)
            | (np.abs(at["push_imend"][mk]) > 2.5)
            | at["hb_flag"][mk]
        )
        # Layer bands
        ls = D["layer_full"][mk]
        band_pct = {
            f"L{s:02d}-{e-1:02d}": round(100.0 * float(np.mean((ls >= s) & (ls < e))), 1)
            for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
        }
        cud = D["cos_ud"][mk]
        cgd = D["cos_gd"][mk]
        return dict(
            count=int(mk.sum()),
            R_energy_pct=round(100.0 * float(eR_m.sum()), 2),
            E_energy_pct=round(100.0 * float(eE_m.sum()), 2),
            T_energy_pct=round(100.0 * float(eT_m.sum()), 2),
            pct_actually_English_dom=round(100.0 * float(dom_E.mean()), 1),
            pct_actually_Trivia_dom=round(100.0 * float(dom_T.mean()), 1),
            pct_actually_Outer_dom=round(100.0 * float(dom_O.mean()), 1),
            pct_strict_R_dom_2x=round(100.0 * float(dom_R_strict.mean()), 1),
            pct_control_or_hb_flag=round(100.0 * float(ctrl_tok.mean()), 1),
            hb_flag_pct=round(100.0 * float(at["hb_flag"][mk].mean()), 1),
            med_p1d_top1_z=round(float(np.median(at["p1d_top1_z"][mk])), 2),
            med_out_dk=round(float(np.median(at["out_dk"][mk])), 2),
            med_out_eP_plumb=round(float(np.median(at["out_eP"][mk])), 4),
            med_out_eL_lang=round(float(np.median(at["out_eL"][mk])), 4),
            med_out_eR_reas=round(float(np.median(at["out_eR"][mk])), 4),
            med_wd_norm2=round(float(np.median(D["wd_norm2"][mk])), 4),
            pct_eraser_cud_lt_N15=round(100.0 * float(np.mean(cud <= -0.15)), 1),
            pct_amp_cud_gt_P15=round(100.0 * float(np.mean(cud >= 0.15)), 1),
            pct_gd_aligned=round(100.0 * float(np.mean(np.abs(cgd) >= 0.15)), 1),
            med_cos_ud=round(float(np.median(cud)), 4),
            med_cos_gu=round(float(np.median(D["cos_gu"][mk])), 4),
            kr_3b_pct=round(100.0 * float(D["m_3b"][mk].mean()), 1),
            band_pct=band_pct,
        )

    # Also inspect the single top-20 highest-R_pure 1D neurons individually (exact coords & stats)
    flat_1d_idx = np.flatnonzero((is_1d_all & active).ravel())
    flat_1d_eR = eR.ravel()[flat_1d_idx]
    top20_loc = flat_1d_idx[np.argsort(flat_1d_eR)[::-1][:20]]
    top20_rows = []
    for fi in top20_loc:
        li, ei, ci = np.unravel_index(int(fi), eR.shape)
        er_v = float(eR[li, ei, ci])
        ee_v = float(eE[li, ei, ci])
        et_v = float(eT[li, ei, ci])
        top20_rows.append(dict(
            loc=f"L{li:02d}:E{ei:03d}:C{ci:03d}",
            R_share_pct=round(100.0 * er_v, 3),
            E_over_R=round(ee_v / max(er_v, 1e-18), 2),
            T_over_R=round(et_v / max(er_v, 1e-18), 2),
            cos_ud=round(float(D["cos_ud"][li, ei, ci]), 3),
            cos_gd=round(float(D["cos_gd"][li, ei, ci]), 3),
            cos_gu=round(float(D["cos_gu"][li, ei, ci]), 3),
            p1d_top1_z=round(float(at["p1d_top1_z"][li, ei, ci]), 2),
            hb_flag=bool(at["hb_flag"][li, ei, ci]),
            push_endthink=round(float(at["push_endthink"][li, ei, ci]), 2),
            in_3b=bool(D["m_3b"][li, ei, ci]),
        ))

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        sets=set_summaries,
        autopsy=dict(
            Top500_1D_by_rawR=_autopsy(top500_1d_rawR),
            Top200_1D_inside_Rspec5x=_autopsy(top200_1d_Rspec),
            Top500_2D3D_inside_Rspec5x=_autopsy(top500_rot_Rspec),
            Top500_2D3D_by_rawR=_autopsy(top500_rot_rawR),
        ),
        top20_1d_rawR_neurons=top20_rows,
        _masks=dict(r_spec_5x=r_spec_5x, t_spec_5x=t_spec_5x, e_spec_5x=e_spec_5x, r_spec_2x=r_spec_2x),
    )


# =============================================================================
# 4. F2: Zero-Text Static Geometric Narrowing Microscope
# =============================================================================

def run_f2_static_narrowing(D: Dict[str, Any], masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
    t0 = time.monotonic()
    r_spec = masks["r_spec_5x"]
    t_spec = masks["t_spec_5x"]
    e_spec = masks["e_spec_5x"]
    active = D["tot_n"] > 0
    is_rot = D["m_1d"] < 0.15
    other_active = active & (~r_spec)

    at = D["atlas"]
    # Strictly 100% ZERO-TEXT static weight + unembedding features!
    zero_text_feats: Dict[str, np.ndarray] = {
        "neg_max_1d (-max(|ud|,|gd|))": -D["m_1d"],
        "neg_abs_cos_ud (-|cos_ud|)": -np.abs(D["cos_ud"]),
        "neg_cos_ud (-cos_ud, signed)": -D["cos_ud"],
        "neg_abs_cos_gd (-|cos_gd|)": -np.abs(D["cos_gd"]),
        "cos_gd (signed)": D["cos_gd"],
        "abs_cos_gu (|cos_gu|)": np.abs(D["cos_gu"]),
        "cos_gu (signed)": D["cos_gu"],
        "wd_norm2 (output norm^2)": D["wd_norm2"],
        "neg_p1d_top1_z (-word_lock)": -at["p1d_top1_z"],
        "neg_out_dk (-out_vocab_kurt)": -at["out_dk"],
        "neg_in_dk (-in_vocab_kurt)": -at["in_dk"],
        "expert_skew_frac": D["skew_full"],
        "neg_expert_tr_norm (-tr_norm)": -D["tr_full"],
        "layer_depth": D["layer_full"],
        "neu_static (zero-text score)": D["neu_static"],
    }

    leaderboard: List[Dict[str, Any]] = []
    for fname, arr in zero_text_feats.items():
        auc_RT_all = auroc_exact_np(arr, r_spec, t_spec)
        auc_RT_matched = auroc_matched_deciles_np(arr, r_spec, t_spec, D["tot_n"])
        auc_RT_in_rot = auroc_exact_np(arr, r_spec & is_rot, t_spec & is_rot)
        auc_RE_in_rot = auroc_exact_np(arr, r_spec & is_rot, e_spec & is_rot)
        auc_RO_in_rot = auroc_exact_np(arr, r_spec & is_rot, other_active & is_rot)
        # Also report means for R_spec vs T_spec inside 2D/3D (for intuitive direction check)
        mu_R = float(np.mean(arr[r_spec & is_rot]))
        mu_T = float(np.mean(arr[t_spec & is_rot]))
        leaderboard.append(dict(
            feature=fname,
            auc_R_vs_T_all=round(auc_RT_all, 4),
            auc_R_vs_T_actMatched=round(auc_RT_matched, 4),
            auc_R_vs_T_in_2D3D=round(auc_RT_in_rot, 4),
            auc_R_vs_E_in_2D3D=round(auc_RE_in_rot, 4),
            auc_R_vs_Other_in_2D3D=round(auc_RO_in_rot, 4),
            mean_R_in_2D3D=round(mu_R, 4),
            mean_T_in_2D3D=round(mu_T, 4),
        ))
    leaderboard.sort(key=lambda r: abs(r["auc_R_vs_T_in_2D3D"] - 0.5), reverse=True)

    # Check fine-grained signed `cos_gu` & `cos_ud` bins inside 2D/3D to spot exact sweet spots!
    gu_bins = [(-1.0, -0.25), (-0.25, -0.15), (-0.15, -0.05), (-0.05, 0.05), (0.05, 0.15), (0.15, 0.25), (0.25, 1.01)]
    gu_profile = []
    for lo, hi in gu_bins:
        mk = is_rot & (D["cos_gu"] >= lo) & (D["cos_gu"] < hi)
        er_p = 100.0 * float(D["eR"][mk].sum())
        et_p = 100.0 * float(D["eT"][mk].sum())
        ee_p = 100.0 * float(D["eE"][mk].sum())
        gu_profile.append(dict(
            cos_gu_bin=f"[{lo:+.2f},{hi:+.2f})",
            pop_pct=round(100.0 * float(mk.mean()), 2),
            R_energy_pct=round(er_p, 2),
            E_energy_pct=round(ee_p, 2),
            T_energy_pct=round(et_p, 2),
            R_over_T=round(er_p / max(et_p, 1e-6), 3),
            kr_3b_pct=round(100.0 * float(D["m_3b"][mk].mean()), 2),
        ))

    # Build a clean 5-fold cross-validated ZERO-TEXT static linear score (using ONLY pure static weight features!)
    # Split cleanly by expert ID (experts 0..204 train, 205..255 held-out test — zero leakage!)
    pure_names = [
        "neg_max_1d (-max(|ud|,|gd|))",
        "neg_cos_ud (-cos_ud, signed)",
        "neg_abs_cos_gd (-|cos_gd|)",
        "abs_cos_gu (|cos_gu|)",
        "cos_gu (signed)",
        "wd_norm2 (output norm^2)",
        "neg_p1d_top1_z (-word_lock)",
        "neg_out_dk (-out_vocab_kurt)",
        "neg_in_dk (-in_vocab_kurt)",
        "expert_skew_frac",
        "neg_expert_tr_norm (-tr_norm)",
    ]
    # Standardize each feature globally using train experts only
    exp_grid = np.broadcast_to(np.arange(N_EXPERTS)[None, :, None], D["cos_ud"].shape)
    tr_exp = exp_grid < 205
    te_exp = ~tr_exp

    rng = np.random.default_rng(77)
    tr_pos_idx = np.flatnonzero((r_spec & tr_exp).ravel())
    tr_neg_idx = np.flatnonzero((t_spec & tr_exp).ravel())
    tr_pos_sub = tr_pos_idx[rng.choice(tr_pos_idx.size, min(60_000, tr_pos_idx.size), replace=False)]
    tr_neg_sub = tr_neg_idx[rng.choice(tr_neg_idx.size, min(60_000, tr_neg_idx.size), replace=False)]
    tr_sub = np.concatenate([tr_pos_sub, tr_neg_sub])
    y_sub = np.concatenate([np.ones(tr_pos_sub.size), np.zeros(tr_neg_sub.size)])

    means, stds = [], []
    X_sub = np.empty((tr_sub.size, len(pure_names)), dtype=np.float64)
    for fi, nm in enumerate(pure_names):
        flat = zero_text_feats[nm].ravel()
        vals = flat[tr_sub].astype(np.float64)
        mu = float(np.mean(vals))
        sd = max(float(np.std(vals)), 1e-8)
        means.append(mu); stds.append(sd)
        X_sub[:, fi] = (vals - mu) / sd

    w_static = fit_ridge_logit_score_np(X_sub, y_sub, l2=10.0)
    # Score ALL 5.24M neurons with this zero-text static geometric formula!
    s_static = np.zeros(D["cos_ud"].size, dtype=np.float32)
    for fi, nm in enumerate(pure_names):
        s_static += np.float32(w_static[fi]) * ((zero_text_feats[nm].ravel() - np.float32(means[fi])) / np.float32(stds[fi]))
    s_static = s_static.reshape(D["cos_ud"].shape)

    ho_auc_all = auroc_exact_np(s_static, r_spec & te_exp, t_spec & te_exp)
    ho_auc_rot = auroc_exact_np(s_static, r_spec & te_exp & is_rot, t_spec & te_exp & is_rot)
    ho_auc_matched = auroc_matched_deciles_np(s_static, r_spec & te_exp, t_spec & te_exp, D["tot_n"])

    # Pareto Ladder: both interpretable hand-cut boxes AND held-out zero-text static score quantiles!
    def _eval_box(name: str, mk: np.ndarray, *, eval_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if eval_mask is None:
            m = mk
            denom_R = 1.0; denom_E = 1.0; denom_T = 1.0; denom_O = 1.0
            pop = 100.0 * float(m.mean())
            rs_cov = 100.0 * float(m[r_spec].mean())
        else:
            m = mk & eval_mask
            denom_R = max(float(D["eR"][eval_mask].sum()), 1e-30)
            denom_E = max(float(D["eE"][eval_mask].sum()), 1e-30)
            denom_T = max(float(D["eT"][eval_mask].sum()), 1e-30)
            denom_O = max(float(D["eO"][eval_mask].sum()), 1e-30)
            pop = 100.0 * float(m.sum()) / float(eval_mask.sum())
            rs_cov = 100.0 * float(m[r_spec & eval_mask].mean())
        r_p = 100.0 * float(D["eR"][m].sum()) / denom_R
        e_p = 100.0 * float(D["eE"][m].sum()) / denom_E
        t_p = 100.0 * float(D["eT"][m].sum()) / denom_T
        o_p = 100.0 * float(D["eO"][m].sum()) / denom_O
        return dict(
            box=name,
            pop_pct=round(pop, 2),
            R_energy_pct=round(r_p, 2),
            E_energy_pct=round(e_p, 2),
            T_energy_pct=round(t_p, 2),
            O_energy_pct=round(o_p, 2),
            R_over_T=round(r_p / max(t_p, 1e-6), 3),
            R_spec5x_recall_pct=round(rs_cov, 2),
            kr_3b_pct=round(100.0 * float(D["m_3b"][m].mean()), 2) if np.any(m) else 0.0,
        )

    # Interpretable geometric boxes (100% zero-text!)
    p50_wd = float(np.median(D["wd_norm2"]))
    p75_wd = float(np.percentile(D["wd_norm2"], 75))
    p50_z = float(np.median(at["p1d_top1_z"]))
    p50_sk = float(np.median(D["skew_full"]))

    pareto_interpretable = [
        _eval_box("0. All 35B (100%)", np.ones_like(is_rot)),
        _eval_box("1. All 2D/3D (max<0.15)", is_rot),
        _eval_box("2. 2D/3D + Tight (max<0.12)", D["m_1d"] < 0.12),
        _eval_box("3. 2D/3D + HighNorm (wd>p50)", is_rot & (D["wd_norm2"] > p50_wd)),
        _eval_box("4. 2D/3D + LowWordLock (z<p50)", is_rot & (at["p1d_top1_z"] < p50_z)),
        _eval_box("5. 2D/3D + HighSkew (skew>p50)", is_rot & (D["skew_full"] > p50_sk)),
        _eval_box("6. 2D/3D + HighNorm + LowWordLock", is_rot & (D["wd_norm2"] > p50_wd) & (at["p1d_top1_z"] < p50_z)),
        _eval_box("7. 2D/3D + Top25%Norm (wd>p75)", is_rot & (D["wd_norm2"] > p75_wd)),
        _eval_box("8. 2D_GU Only (max<0.15 & |gu|>=0.15)", is_rot & (np.abs(D["cos_gu"]) >= 0.15)),
        _eval_box("9. 2D_GU_Pos Only (max<0.15 & gu>=+0.15)", is_rot & (D["cos_gu"] >= 0.15)),
        _eval_box("10. 2D_GU_Neg Only (max<0.15 & gu<=-0.15)", is_rot & (D["cos_gu"] <= -0.15)),
    ]

    # Held-out (unseen experts 205..255!) Pareto curve for the combined Zero-Text Static Geometric Formula
    pareto_heldout_static = []
    te_scores = s_static[te_exp]
    for keep_pct in (55.9, 40.0, 25.0, 15.0, 10.0, 5.0, 3.17):
        thr = float(np.percentile(te_scores, 100.0 - keep_pct))
        pareto_heldout_static.append(
            _eval_box(f"ZeroTextStatic_Top{keep_pct:g}% (unseen experts)", s_static >= thr, eval_mask=te_exp)
        )

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        single_feature_leaderboard=leaderboard,
        cos_gu_profile_inside_2d3d=gu_profile,
        heldout_static_combo=dict(
            weights={nm: round(float(w), 4) for nm, w in zip(pure_names, w_static)},
            auroc_R_vs_T_unseen_experts=round(ho_auc_all, 4),
            auroc_R_vs_T_in_2D3D_unseen=round(ho_auc_rot, 4),
            auroc_R_vs_T_actMatched_unseen=round(ho_auc_matched, 4),
        ),
        pareto_interpretable=pareto_interpretable,
        pareto_heldout_static=pareto_heldout_static,
    )


# =============================================================================
# 5. F3: Depth-by-Depth Audit (`L00..L39` & 5 Bands)
# =============================================================================

def run_f3_depth_audit(D: Dict[str, Any], sp6: Dict[str, np.ndarray], masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
    t0 = time.monotonic()
    r_spec = masks["r_spec_5x"]
    t_spec = masks["t_spec_5x"]
    is_1d = D["m_1d"] >= 0.15
    is_2dgu = sp6["2D_GU_Pos"] | sp6["2D_GU_Neg"]
    is_3d = sp6["Pure3D"]

    bands: List[Dict[str, Any]] = []
    for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]:
        eR_b = D["eR"][s:e]; eT_b = D["eT"][s:e]; eE_b = D["eE"][s:e]
        m1_b = is_1d[s:e]; m2_b = is_2dgu[s:e]; m3_b = is_3d[s:e]
        rs_b = r_spec[s:e]; ts_b = t_spec[s:e]
        r_tot = max(float(eR_b.sum()), 1e-30)
        t_tot = max(float(eT_b.sum()), 1e-30)
        e_tot = max(float(eE_b.sum()), 1e-30)
        bands.append(dict(
            band=f"L{s:02d}-{e-1:02d}",
            pop_1D_pct=round(100.0 * float(m1_b.mean()), 1),
            pop_2D3D_pct=round(100.0 * float((~m1_b).mean()), 1),
            R_energy_in_1D_pct=round(100.0 * float(eR_b[m1_b].sum()) / r_tot, 2),
            R_energy_in_2DGU_pct=round(100.0 * float(eR_b[m2_b].sum()) / r_tot, 2),
            R_energy_in_Pure3D_pct=round(100.0 * float(eR_b[m3_b].sum()) / r_tot, 2),
            T_energy_in_1D_pct=round(100.0 * float(eT_b[m1_b].sum()) / t_tot, 2),
            E_energy_in_1D_pct=round(100.0 * float(eE_b[m1_b].sum()) / e_tot, 2),
            Rspec5x_count=int(rs_b.sum()),
            Rspec5x_in_1D_count_pct=round(100.0 * float(m1_b[rs_b].mean()), 2) if np.any(rs_b) else 0.0,
            Rspec5x_in_1D_energy_pct=round(100.0 * float(eR_b[rs_b & m1_b].sum()) / max(float(eR_b[rs_b].sum()), 1e-30), 2) if np.any(rs_b) else 0.0,
            Tspec5x_in_1D_count_pct=round(100.0 * float(m1_b[ts_b].mean()), 2) if np.any(ts_b) else 0.0,
        ))

    per_layer: List[Dict[str, Any]] = []
    for li in range(N_LAYERS):
        eR_l = D["eR"][li]; m1_l = is_1d[li]; rs_l = r_spec[li]
        r_tot = max(float(eR_l.sum()), 1e-30)
        per_layer.append(dict(
            layer=li,
            R_in_1D_pct=round(100.0 * float(eR_l[m1_l].sum()) / r_tot, 2),
            Rspec5x_in_1D_energy_pct=round(100.0 * float(eR_l[rs_l & m1_l].sum()) / max(float(eR_l[rs_l].sum()), 1e-30), 2) if np.any(rs_l) else 0.0,
            pop_1D_pct=round(100.0 * float(m1_l.mean()), 1),
        ))

    return dict(wall_s=round(time.monotonic() - t0, 2), bands=bands, per_layer=per_layer)


# =============================================================================
# 6. F4: Live-Weight 6-Species Action on `dF_parent` + Bonus 1D Boomerang Check
# =============================================================================

def run_f4_live_6species_and_boomerang() -> Dict[str, Any]:
    t0 = time.monotonic()
    arm5_dir = CKPT_ROOT / "arm5_base_6p03B"
    df_z = np.load(HYPERLAB_OUT / "transition_microscope/transition_xray_v1_deltaf.npz")
    dF_all = df_z["dF_parent"].astype(np.float64)  # (40, 25, 2048)
    df_z.close()

    rng = np.random.default_rng(29)
    z0 = np.load(VAULT_DIR / "L00.npz", mmap_mode="r")
    n_tot = int(z0["x_q"].shape[0])
    tok_idx = np.sort(rng.choice(n_tot, size=1024, replace=False))

    probe_layers = [0, 4, 8, 12, 16, 24, 32, 38]
    layer_rows: List[Dict[str, Any]] = []
    saved_y1_pos: Dict[int, np.ndarray] = {}
    saved_y1_neg: Dict[int, np.ndarray] = {}
    saved_y1_all: Dict[int, np.ndarray] = {}
    saved_y3_all: Dict[int, np.ndarray] = {}

    for li in probe_layers:
        z = np.load(VAULT_DIR / f"L{li:02d}.npz", mmap_mode="r")
        x_sub = unpack_int8_g64_np(np.asarray(z["x_q"][tok_idx]), np.asarray(z["x_s"][tok_idx]))
        t8_i = np.asarray(z["top8_idx"][tok_idx], dtype=np.int32)
        t8_w = np.asarray(z["top8_w"][tok_idx], dtype=np.float32)

        bks = load_bucketed_layer_cpu(arm5_dir, li)
        y_tot, y_sp = forward_6species_cpu(x_sub, t8_i, t8_w, bks)
        parity = float(np.max(np.abs(sum(y_sp.values()) - y_tot)))

        # Orthonormal 25-D basis of actual mind-changing reasoning steps `dF_parent[li]`
        Q_df, _ = np.linalg.qr(dF_all[li].T, mode="reduced")  # (2048, 25)
        yt64 = y_tot.astype(np.float64)
        tot_e = max(float(np.sum(yt64 ** 2)), 1e-30)
        tot_df_e = max(float(np.sum((yt64 @ Q_df) ** 2)), 1e-30)

        sp_stats: Dict[str, Any] = {}
        for nm in SPECIES6_NAMES:
            ys = y_sp[nm].astype(np.float64)
            gen_sh = float(np.sum(ys ** 2)) / tot_e
            df_sh = float(np.sum((ys @ Q_df) ** 2)) / tot_df_e
            # Linear signed contribution to y_tot (accounts for cross-species interference!)
            lin_gen = float(np.sum(ys * yt64)) / tot_e
            lin_df = float(np.sum((ys @ Q_df) * (yt64 @ Q_df))) / tot_df_e
            sp_stats[nm] = dict(
                gen_energy_pct=round(100.0 * gen_sh, 2),
                dF_energy_pct=round(100.0 * df_sh, 2),
                dF_enrichment=round(df_sh / max(gen_sh, 1e-9), 3),
                lin_gen_contrib_pct=round(100.0 * lin_gen, 2),
                lin_dF_contrib_pct=round(100.0 * lin_df, 2),
            )

        # Combined 1D vs 2D/3D totals
        y1 = (y_sp["1D_Pos"] + y_sp["1D_Neg"] + y_sp["1D_GD"]).astype(np.float64)
        y23 = (y_sp["2D_GU_Pos"] + y_sp["2D_GU_Neg"] + y_sp["Pure3D"]).astype(np.float64)
        gen_1d = float(np.sum(y1 ** 2)) / tot_e
        df_1d = float(np.sum((y1 @ Q_df) ** 2)) / tot_df_e
        gen_23 = float(np.sum(y23 ** 2)) / tot_e
        df_23 = float(np.sum((y23 @ Q_df) ** 2)) / tot_df_e
        lin_df_1d = float(np.sum((y1 @ Q_df) * (yt64 @ Q_df))) / tot_df_e
        lin_df_23 = float(np.sum((y23 @ Q_df) * (yt64 @ Q_df))) / tot_df_e

        # Local cosine of 1D_Pos and 1D_Neg with current residual x_sub
        xn = np.maximum(np.linalg.norm(x_sub, axis=1), 1e-12)
        yp_n = np.maximum(np.linalg.norm(y_sp["1D_Pos"], axis=1), 1e-12)
        yn_n = np.maximum(np.linalg.norm(y_sp["1D_Neg"], axis=1), 1e-12)
        cos_pos_x = float(np.mean(np.sum(y_sp["1D_Pos"] * x_sub, axis=1) / (yp_n * xn)))
        cos_neg_x = float(np.mean(np.sum(y_sp["1D_Neg"] * x_sub, axis=1) / (yn_n * xn)))

        saved_y1_pos[li] = y_sp["1D_Pos"]
        saved_y1_neg[li] = y_sp["1D_Neg"]
        saved_y1_all[li] = y1.astype(np.float32)
        saved_y3_all[li] = y23.astype(np.float32)

        layer_rows.append(dict(
            layer=li,
            parity=round(parity, 7),
            combined_1D=dict(gen_pct=round(100.0 * gen_1d, 2), dF_pct=round(100.0 * df_1d, 2), lin_dF_pct=round(100.0 * lin_df_1d, 2), dF_enrich=round(df_1d / max(gen_1d, 1e-9), 3)),
            combined_2D3D=dict(gen_pct=round(100.0 * gen_23, 2), dF_pct=round(100.0 * df_23, 2), lin_dF_pct=round(100.0 * lin_df_23, 2), dF_enrich=round(df_23 / max(gen_23, 1e-9), 3)),
            cos_1DPos_with_x=round(cos_pos_x, 4),
            cos_1DNeg_with_x=round(cos_neg_x, 4),
            species=sp_stats,
        ))

    # Bonus Boomerang Check across the 8 probed layers on the exact same 1,024 tokens!
    def _mean_cos(A: np.ndarray, B: np.ndarray) -> float:
        an = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        bn = np.maximum(np.linalg.norm(B, axis=1), 1e-12)
        return float(np.mean(np.sum(A * B, axis=1) / (an * bn)))

    boomerang_pairs = {}
    for l_early in (4, 8, 16):
        for l_late in (24, 32, 38):
            boomerang_pairs[f"L{l_early:02d}pos_vs_L{l_late:02d}neg"] = round(_mean_cos(saved_y1_pos[l_early], saved_y1_neg[l_late]), 4)
            boomerang_pairs[f"L{l_early:02d}1D_vs_L{l_late:02d}1D"] = round(_mean_cos(saved_y1_all[l_early], saved_y1_all[l_late]), 4)

    # Net-to-total travel ratio across the 8 probed layers
    sum_1d = sum(saved_y1_all[li].astype(np.float64) for li in probe_layers)
    path_1d = sum(np.linalg.norm(saved_y1_all[li].astype(np.float64), axis=1) for li in probe_layers)
    r_boom_1d = float(np.mean(np.linalg.norm(sum_1d, axis=1) / np.maximum(path_1d, 1e-12)))

    sum_3d = sum(saved_y3_all[li].astype(np.float64) for li in probe_layers)
    path_3d = sum(np.linalg.norm(saved_y3_all[li].astype(np.float64), axis=1) for li in probe_layers)
    r_boom_3d = float(np.mean(np.linalg.norm(sum_3d, axis=1) / np.maximum(path_3d, 1e-12)))

    # Mean across all 8 layers per species
    sp_mean = {}
    for nm in SPECIES6_NAMES:
        sp_mean[nm] = dict(
            gen_energy_pct=round(float(np.mean([r["species"][nm]["gen_energy_pct"] for r in layer_rows])), 2),
            dF_energy_pct=round(float(np.mean([r["species"][nm]["dF_energy_pct"] for r in layer_rows])), 2),
            lin_dF_contrib_pct=round(float(np.mean([r["species"][nm]["lin_dF_contrib_pct"] for r in layer_rows])), 2),
            dF_enrichment=round(float(np.mean([r["species"][nm]["dF_enrichment"] for r in layer_rows])), 3),
        )

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        mean_all8_1D_lin_dF_pct=round(float(np.mean([r["combined_1D"]["lin_dF_pct"] for r in layer_rows])), 2),
        mean_all8_2D3D_lin_dF_pct=round(float(np.mean([r["combined_2D3D"]["lin_dF_pct"] for r in layer_rows])), 2),
        mean_all8_1D_gen_pct=round(float(np.mean([r["combined_1D"]["gen_pct"] for r in layer_rows])), 2),
        mean_all8_2D3D_gen_pct=round(float(np.mean([r["combined_2D3D"]["gen_pct"] for r in layer_rows])), 2),
        species_mean_all8=sp_mean,
        boomerang_bonus=dict(
            net_over_path_1D=round(r_boom_1d, 4),
            net_over_path_2D3D=round(r_boom_3d, 4),
            cross_layer_cos=boomerang_pairs,
        ),
        layers=layer_rows,
    )


# =============================================================================
# 7. Main Runner & Concise Console Verdict
# =============================================================================

def run_all(*, save: bool = True) -> Dict[str, Any]:
    t_all = time.monotonic()
    print("[F0] Loading 5.24M cached static geometry + 4-domain energy + atlas scores...", flush=True)
    D = load_all_neuron_caches()
    sp6 = classify_6species_np(D["cos_ud"], D["cos_gd"], D["cos_gu"], thr_1d=0.15, thr_gu=0.15)

    print("[F1] Hunting for 1D Reasoning Exceptions (trying to falsify Reasoning ⊂ 2D/3D)...", flush=True)
    f1 = run_f1_hunt_1d_exceptions(D, sp6)
    masks = f1.pop("_masks")
    for k in ("R_spec_5x_Top100", "R_spec_5x_Top1000", "R_spec_5x_All", "R_3B_Kept_Spec", "R_Top90pct_Energy", "CTRL_T_spec_5x_Top1000", "CTRL_E_spec_5x_Top1000"):
        s = f1["sets"][k]
        print(
            f"     {k:24s}: n={s['count']:7d} | 1D_cnt={s['count_pct_1D']:5.2f}% 1D_E={s['energy_pct_1D']:5.2f}% "
            f"| 2DGU_E={s['energy_pct_2D_GU']:5.2f}% Pure3D_E={s['energy_pct_Pure3D']:5.2f}% | m1d_p90={s['m1d_p90']:.3f}",
            flush=True,
        )
    a1 = f1["autopsy"]["Top500_1D_by_rawR"]
    a2 = f1["autopsy"]["Top200_1D_inside_Rspec5x"]
    ar = f1["autopsy"]["Top500_2D3D_inside_Rspec5x"]
    print(
        f"     Autopsy Top500 1D(rawR): R_E={a1['R_energy_pct']}% | E_dom={a1['pct_actually_English_dom']}% T_dom={a1['pct_actually_Trivia_dom']}% "
        f"| R_strict2x={a1['pct_strict_R_dom_2x']}% | ctrl/hb={a1['pct_control_or_hb_flag']}% | eraser={a1['pct_eraser_cud_lt_N15']}% amp={a1['pct_amp_cud_gt_P15']}%",
        flush=True,
    )
    print(
        f"     Autopsy Top200 1D(Rspec5x): R_E={a2['R_energy_pct']}% | ctrl/hb={a2['pct_control_or_hb_flag']}% p1d_z={a2['med_p1d_top1_z']} "
        f"vs Top500 2D/3D(Rspec5x): R_E={ar['R_energy_pct']}% ctrl/hb={ar['pct_control_or_hb_flag']}% p1d_z={ar['med_p1d_top1_z']}",
        flush=True,
    )

    print("[F2] Running Zero-Text Static Geometric Narrowing Microscope...", flush=True)
    f2 = run_f2_static_narrowing(D, masks)
    print("     Top Zero-Text Static Features separating R_spec5x vs T_spec5x (INSIDE 2D/3D):", flush=True)
    for row in f2["single_feature_leaderboard"][:8]:
        print(
            f"       {row['feature']:32s}: AUC_in2D3D={row['auc_R_vs_T_in_2D3D']:.4f} "
            f"| AUC_all={row['auc_R_vs_T_all']:.4f} | actMatched={row['auc_R_vs_T_actMatched']:.4f} "
            f"| vsOther={row['auc_R_vs_Other_in_2D3D']:.4f}",
            flush=True,
        )
    hc = f2["heldout_static_combo"]
    print(
        f"     Combined Zero-Text Static Score (UNSEEN experts): AUC_all={hc['auroc_R_vs_T_unseen_experts']:.4f} "
        f"| AUC_in2D3D={hc['auroc_R_vs_T_in_2D3D_unseen']:.4f} | actMatched={hc['auroc_R_vs_T_actMatched_unseen']:.4f}",
        flush=True,
    )
    for row in f2["pareto_heldout_static"]:
        print(
            f"       {row['box']:42s}: pop={row['pop_pct']:5.2f}% | R={row['R_energy_pct']:5.2f}% "
            f"T={row['T_energy_pct']:5.2f}% E={row['E_energy_pct']:5.2f}% | R/T={row['R_over_T']:5.2f}x",
            flush=True,
        )

    print("[F3] Running Depth-by-Depth Audit (5 bands)...", flush=True)
    f3 = run_f3_depth_audit(D, sp6, masks)
    for b in f3["bands"]:
        print(
            f"     {b['band']}: pop_1D={b['pop_1D_pct']:4.1f}% | R_in_1D={b['R_energy_in_1D_pct']:5.2f}% "
            f"(Rspec5x_1D_E={b['Rspec5x_in_1D_energy_pct']:5.2f}%) | T_in_1D={b['T_energy_in_1D_pct']:5.2f}% E_in_1D={b['E_energy_in_1D_pct']:5.2f}%",
            flush=True,
        )

    print("[F4] Running Live-Weight 6-Species Action on 25 `dF_parent` Steps + Boomerang Bonus...", flush=True)
    f4 = run_f4_live_6species_and_boomerang()
    print(
        f"     All-8 Mean: 1D gen={f4['mean_all8_1D_gen_pct']}% -> lin_dF={f4['mean_all8_1D_lin_dF_pct']}% "
        f"| 2D/3D gen={f4['mean_all8_2D3D_gen_pct']}% -> lin_dF={f4['mean_all8_2D3D_lin_dF_pct']}%",
        flush=True,
    )
    for nm, st in f4["species_mean_all8"].items():
        print(
            f"       {nm:10s}: gen={st['gen_energy_pct']:5.2f}% | dF={st['dF_energy_pct']:5.2f}% "
            f"(lin_dF={st['lin_dF_contrib_pct']:+6.2f}%) | enrich={st['dF_enrichment']:.2f}x",
            flush=True,
        )
    bb = f4["boomerang_bonus"]
    print(
        f"     Boomerang Bonus: net/path 1D={bb['net_over_path_1D']} vs 2D/3D={bb['net_over_path_2D3D']} "
        f"| L08pos_vs_L32neg={bb['cross_layer_cos']['L08pos_vs_L32neg']} | L08pos_vs_L38neg={bb['cross_layer_cos']['L08pos_vs_L38neg']}",
        flush=True,
    )

    report = dict(
        total_wall_s=round(time.monotonic() - t_all, 2),
        F1_hunt_1d_exceptions=f1,
        F2_static_narrowing=f2,
        F3_depth_audit=f3,
        F4_live_6species_dF=f4,
    )
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_p = OUT_DIR / "report_v1.json"
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[cpu_falsify_reasoning_is_2d3d] Saved -> {out_p} ({report['total_wall_s']}s total)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU falsification of `Reasoning ⊂ 2D/3D` & static geometric narrowing.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic ground-truth unit tests.")
    ap.add_argument("--run", action="store_true", help="Run F1..F4 on real cached 35B/6B/3B data.")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    if args.run:
        run_all(save=True)
    if not args.self_test and not args.run:
        ap.print_help()


if __name__ == "__main__":
    main()
