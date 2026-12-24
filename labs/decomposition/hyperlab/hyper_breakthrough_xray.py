#!/usr/bin/env python3
"""Head-to-Head Clean `<3B` Zero-SGD Architecture Breakthrough Bake-Off (`hyper_breakthrough_xray.py`).

Tests radically cleaner, unified per-layer architectures (100% raw 40L backbone, ZERO dead experts,
ZERO `sink_topk` hacks, ZERO SGD) at the EXACT SAME `<2.988B` parameter budget (`26.15M` MLP params/L)
on 4 representative layers (`L04, L15, L19, L27`) using the cached TeacherOracleVault:

  0. `Baseline_SparseMoE_f96` : Current `av10/av11` sparse MoE (`4,256 ch`, 96 live / 160 dead + sink8)
  1. `A0_PureDenseSwiGLU`     : Single dense SwiGLU (`4,256 ch` top MoE neurons, 0 router, 1 dense GEMM!)
  2. `A1_ExpertGatedSwiGLU`   : `y = ((1 + p @ dG) * SiLU(x W_g) * (x W_u)) @ W_d` (ALL 256 experts alive!)
  3. `B1_SuperExperts_K16`    : Functional clustering `256 -> 16` uniform super-experts (`256 ch` each, 0 dead!)
  4. `B2_SuperExperts_K32`    : Functional clustering `256 -> 32` uniform super-experts (`128 ch` each, 0 dead!)
  5. `B3_DenseCore_SuperK16`  : `1,024 ch` dense nonlinear core + `16 x 192 ch` super-experts (0 dead!)

Usage:
  python3 hyper_breakthrough_xray.py --self-test
  PYTHONPATH=research/qwen4_35b_lab/decomposition out/fast/env/bin/python -Bu hyperlab/hyper_breakthrough_xray.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

from hyperlab import D_MODEL, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, VAULT_ROOT
from hyperlab._mlx_compat import HAS_MLX, mx


# =============================================================================
# 1. Pure-CPU Functional Expert Clustering (256 -> K Balanced Super-Experts)
# =============================================================================

def cluster_experts_functional_cpu(
    top8_idx: np.ndarray,      # (N, 8) uint8/int32
    top8_w: np.ndarray,        # (N, 8) float32
    score_ec: np.ndarray,      # (256, 512) float32
    k_clusters: int,
    *,
    expert_mean_dirs: Optional[np.ndarray] = None,  # optional (256, D) normalized output dirs
    n_iters: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Cluster all `256` experts into `K` functional super-experts with zero empty clusters.

    Uses co-activation similarity (experts that frequently co-activate on the same tokens OR
    share output direction `expert_mean_dirs` belong together) + balanced k-means++.
    Returns `e2c` (`(256,)` int32 in `0..K-1`).
    """
    E = int(score_ec.shape[0])
    K = int(k_clusters)
    assert 1 <= K <= E

    # Build compact functional feature vector per expert:
    # 1) Token co-activation profile projected onto 64 random hash buckets (exact Johnson-Lindenstrauss!)
    rng = np.random.default_rng(seed)
    N = int(top8_idx.shape[0])
    # Subsample up to 16K tokens for ultra-fast (<15ms) co-activation sketching
    step = max(1, N // 16384)
    idx_s = top8_idx[::step].astype(np.int32)
    w_s = top8_w[::step].astype(np.float32)
    n_s = idx_s.shape[0]

    # Exact (E, E) co-activation matrix C[i, j] = sum_t w_t(i) * w_t(j) via sparse scatter
    # Using chunked dense one-hot (n_s <= 16384 -> ~16MB!)
    P_mat = np.zeros((n_s, E), dtype=np.float32)
    rows_arange = np.arange(n_s, dtype=np.int32)[:, None]
    P_mat[rows_arange, idx_s] = w_s
    coact = P_mat.T @ P_mat  # (256, 256)
    norms = np.maximum(np.sqrt(np.diag(coact)), 1e-8)
    coact_cos = coact / (norms[:, None] * norms[None, :])  # (256, 256) in [0, 1]

    # Top-48 spectral embedding of co-activation cosine similarity
    ev, V = np.linalg.eigh(0.5 * (coact_cos + coact_cos.T))
    d_emb = min(48, E)
    ev_top = np.maximum(ev[::-1][:d_emb], 0.0)
    feats = V[:, ::-1][:, :d_emb] * np.sqrt(ev_top)[None, :]
    if expert_mean_dirs is not None:
        md = np.asarray(expert_mean_dirs, dtype=np.float32)
        md = md / np.maximum(np.linalg.norm(md, axis=1, keepdims=True), 1e-8)
        # Weight output direction similarity alongside co-activation
        feats = np.concatenate([feats, 1.5 * md[:, : min(64, md.shape[1])]], axis=1)

    fnorm = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-8)
    X = (feats / fnorm).astype(np.float64)
    e_mass = np.maximum(score_ec.sum(axis=1).astype(np.float64), 1e-8)

    # Energy-weighted k-means++ initialization (seed highest-energy distinct experts first!)
    centers = np.zeros((K, X.shape[1]), dtype=np.float64)
    first = int(np.argmax(e_mass))
    centers[0] = X[first]
    min_d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for c in range(1, K):
        pick = int(np.argmax(min_d2 * np.sqrt(e_mass)))
        centers[c] = X[pick]
        d2 = np.sum((X - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    # Spherical k-means with energy weighting
    e2c = np.zeros(E, dtype=np.int32)
    for _ in range(n_iters):
        sims = X @ centers.T  # (E, K)
        e2c_new = np.argmax(sims, axis=1).astype(np.int32)
        # Rescue any empty cluster by moving the farthest expert from the largest cluster
        for c in range(K):
            if not np.any(e2c_new == c):
                counts = np.bincount(e2c_new, minlength=K)
                big = int(np.argmax(counts))
                members = np.flatnonzero(e2c_new == big)
                worst = members[int(np.argmin(sims[members, big]))]
                e2c_new[worst] = c
        if np.array_equal(e2c_new, e2c):
            break
        e2c = e2c_new
        for c in range(K):
            mem = np.flatnonzero(e2c == c)
            w_m = e_mass[mem][:, None]
            ctr = np.sum(X[mem] * w_m, axis=0)
            centers[c] = ctr / max(float(np.linalg.norm(ctr)), 1e-8)
    return e2c


def build_super_expert_routes_np(
    top8_idx: np.ndarray,      # (N, 8) uint8/int32
    top8_w: np.ndarray,        # (N, 8) float32
    e2c: np.ndarray,           # (256,) int32 in 0..K-1
    k_clusters: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map ALL 256 exact top-8 routes cleanly to `K` super-experts (ZERO dead mass!).

    Multiple original experts belonging to the same super-expert have their routing weights
    summed cleanly into that super-expert slot -> `sum_c w_c(x) == sum_k top8_w(x)` EXACTLY!
    Returns `(c_idx [N, K_max], c_w [N, K_max])` where `K_max = min(8, K)`.
    """
    N, K_top = top8_idx.shape
    K_max = min(K_top, int(k_clusters))
    c_raw = e2c[top8_idx.astype(np.int32)]  # (N, 8)
    w_raw = top8_w.astype(np.float32)       # (N, 8)

    # Accumulate weights per (token, cluster) cleanly
    W_full = np.zeros((N, int(k_clusters)), dtype=np.float32)
    rows = np.arange(N, dtype=np.int32)[:, None]
    np.add.at(W_full, (rows, c_raw), w_raw)

    # Extract top K_max non-zero clusters per token
    if K_max < int(k_clusters):
        part = np.argpartition(W_full, int(k_clusters) - K_max, axis=1)[:, -K_max:]
        w_out = np.take_along_axis(W_full, part, axis=1)
        ord_k = np.argsort(-w_out, axis=1)
        c_out = np.take_along_axis(part, ord_k, axis=1).astype(np.int32)
        w_out = np.take_along_axis(w_out, ord_k, axis=1).astype(np.float32)
    else:
        c_out = np.broadcast_to(np.arange(int(k_clusters), dtype=np.int32)[None, :], (N, int(k_clusters))).copy()
        w_out = W_full
    return c_out, w_out


def select_super_expert_channels_cpu(
    score_ec: np.ndarray,      # (256, 512) float32
    e2c: np.ndarray,           # (256,) int32 in 0..K-1
    k_clusters: int,
    ch_per_cluster: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """For each super-expert `c in 0..K-1`, select the top `ch_per_cluster` `(orig_expert, orig_ch)` pairs!"""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    C_orig = int(score_ec.shape[1])
    for c in range(int(k_clusters)):
        mem = np.flatnonzero(e2c == c).astype(np.int32)
        sub_s = score_ec[mem].ravel()  # (len(mem) * 512,)
        k_take = min(int(ch_per_cluster), sub_s.size)
        top_flat = np.argpartition(sub_s, sub_s.size - k_take)[-k_take:]
        top_flat = top_flat[np.argsort(-sub_s[top_flat])]
        orig_e = mem[top_flat // C_orig].astype(np.int32)
        orig_c = (top_flat % C_orig).astype(np.int32)
        out.append((orig_e, orig_c))
    return out


def select_global_top_neurons_cpu(
    score_ec: np.ndarray,      # (256, 512) float32
    m_neurons: int,
    *,
    max_per_expert: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select top `m_neurons` `(orig_expert, orig_ch)` pairs globally across all 256 experts (with per-expert cap)."""
    E, C = score_ec.shape
    cap = min(int(max_per_expert), C)
    ord_c = np.argsort(-score_ec, axis=1)[:, :cap]
    top_s = np.take_along_axis(score_ec, ord_c, axis=1)
    flat_s = top_s.ravel()
    k_take = min(int(m_neurons), flat_s.size)
    pick = np.argpartition(flat_s, flat_s.size - k_take)[-k_take:]
    pick = pick[np.argsort(-flat_s[pick])]
    orig_e = (pick // cap).astype(np.int32)
    orig_c = ord_c[orig_e, pick % cap].astype(np.int32)
    return orig_e, orig_c


def solve_dense_ridge_split_half_cpu(
    Phi_A: np.ndarray,         # (N_A, P) float32
    R_A: np.ndarray,           # (N_A, D) float32
    Phi_B: np.ndarray,         # (N_B, P) float32
    R_B: np.ndarray,           # (N_B, D) float32
    yB_tot_sq: float,
    *,
    mult_grid: Sequence[float] = (0.02, 0.1, 0.5, 2.5, 10.0, 50.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pure-CPU exact split-half diagonal-scaled Ridge (used for self-tests and small P)."""
    P = int(Phi_A.shape[1])
    G_A = (Phi_A.astype(np.float64).T @ Phi_A.astype(np.float64))
    B_A = (Phi_A.astype(np.float64).T @ R_A.astype(np.float64))
    G_B = (Phi_B.astype(np.float64).T @ Phi_B.astype(np.float64))
    B_B = (Phi_B.astype(np.float64).T @ R_B.astype(np.float64))
    G_A = 0.5 * (G_A + G_A.T)
    G_B = 0.5 * (G_B + G_B.T)
    yB_sq = float(np.sum(R_B.astype(np.float64) ** 2))
    diag_A = np.maximum(np.diag(G_A), 0.0)
    pos = diag_A[diag_A > 1e-12]
    tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))

    best_mult, best_eB = float(mult_grid[0]), yB_sq
    for mult in mult_grid:
        reg = (0.30 * float(mult)) * np.maximum(diag_A, tau) + 1e-6
        Gt = G_A.copy()
        Gt[np.diag_indices(P)] += reg
        Wt = cho_solve(cho_factor(Gt, overwrite_a=True, check_finite=False), B_A, check_finite=False)
        eB = float(yB_sq + float(np.sum(Wt * (G_B @ Wt))) - 2.0 * float(np.sum(Wt * B_B)))
        if eB < best_eB:
            best_eB, best_mult = eB, float(mult)

    G_all = G_A + G_B
    B_all = B_A + B_B
    diag_all = np.maximum(np.diag(G_all), 0.0)
    pos_all = diag_all[diag_all > 1e-12]
    tau_all = max(1e-6, 0.20 * (float(np.median(pos_all)) if pos_all.size > 0 else 1.0))
    G_all[np.diag_indices(P)] += (0.30 * best_mult) * np.maximum(diag_all, tau_all) + 1e-6
    W_sol = cho_solve(cho_factor(G_all, overwrite_a=True, check_finite=False), B_all, check_finite=False)
    rel_chol = float(np.sqrt(max(best_eB, 0.0) / max(yB_tot_sq, 1e-24)))
    return W_sol.astype(np.float32), dict(rel_chol=round(rel_chol, 4), best_mult=best_mult)


# =============================================================================
# 2. MLX Metal GPU Fast 4-Layer Head-to-Head Breakthrough Bake-Off (< 45s!)
# =============================================================================

def _extract_selected_gu_mlx(sw_orig: Any, orig_e: np.ndarray, orig_c: np.ndarray) -> Tuple[Any, Any]:
    """Dequantize ONLY the unique experts referenced by `(orig_e, orig_c)` and gather `(W_g, W_u)` `[M, D]` bf16."""
    from nt_fast_engine import _dequant_experts

    uniq_e = np.unique(orig_e)
    e2u = {int(ex): i for i, ex in enumerate(uniq_e)}
    g_parts, u_parts = [], []
    for st in range(0, len(uniq_e), 32):
        sub = uniq_e[st : min(len(uniq_e), st + 32)].tolist()
        gm, um, _ = _dequant_experts(sw_orig, sub)
        mx.eval(gm, um)
        g_parts.append(np.asarray(gm.astype(mx.float16)))
        u_parts.append(np.asarray(um.astype(mx.float16)))
    g_all = np.concatenate(g_parts, axis=0)  # (U, 512, D)
    u_all = np.concatenate(u_parts, axis=0)
    u_idx = np.array([e2u[int(ex)] for ex in orig_e], dtype=np.int32)
    Wg = mx.array(g_all[u_idx, orig_c], dtype=mx.bfloat16)  # (M, D)
    Wu = mx.array(u_all[u_idx, orig_c], dtype=mx.bfloat16)  # (M, D)
    return Wg, Wu


def _solve_gram_split_half_gpu(
    Phi_A_bf: Any,       # (N_A, P) bf16
    R_A_bf: Any,         # (N_A, D) bf16
    Phi_B_bf: Any,       # (N_B, P) bf16
    R_B_bf: Any,         # (N_B, D) bf16
    yB_sq: float,
    yB_tot_sq: float,
    *,
    mult_grid: Sequence[float] = (0.02, 0.1, 0.5, 2.5, 10.0, 50.0),
    chunk: int = 4096,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact BF16 Metal Gram + FP32/FP64 AMX Split-Half Ridge."""
    P = int(Phi_A_bf.shape[1])
    D = int(R_A_bf.shape[1])

    def _gram(Ph, Rh):
        G = mx.zeros((P, P), dtype=mx.float32)
        B = mx.zeros((P, D), dtype=mx.float32)
        N_h = int(Ph.shape[0])
        for c0 in range(0, N_h, chunk):
            c1 = min(N_h, c0 + chunk)
            p_c = Ph[c0:c1]
            r_c = Rh[c0:c1]
            G = G + (p_c.T @ p_c).astype(mx.float32)
            B = B + (p_c.T @ r_c).astype(mx.float32)
        mx.eval(G, B)
        gn = np.asarray(G, dtype=np.float32).copy()
        bn = np.asarray(B, dtype=np.float32).copy()
        gn[:] = 0.5 * (gn + gn.T)
        return gn, bn

    G_A, B_A = _gram(Phi_A_bf, R_A_bf)
    G_B, B_B = _gram(Phi_B_bf, R_B_bf)
    diag_A = np.maximum(np.diag(G_A).astype(np.float64), 0.0)
    pos = diag_A[diag_A > 1e-12]
    tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))

    best_mult, best_eB = float(mult_grid[0]), yB_sq
    best_W_A = None
    for mult in mult_grid:
        reg = ((0.30 * float(mult)) * np.maximum(diag_A, tau) + 1e-4).astype(np.float32)
        Gt = G_A.copy()
        Gt[np.diag_indices(P)] += reg
        try:
            Wt = cho_solve(cho_factor(Gt, overwrite_a=True, check_finite=False), B_A, check_finite=False)
        except np.linalg.LinAlgError:
            continue
        eB = float(yB_sq + float(np.sum(Wt * (G_B @ Wt), dtype=np.float64)) - 2.0 * float(np.sum(Wt * B_B, dtype=np.float64)))
        if eB < best_eB:
            best_eB, best_mult = eB, float(mult)
            best_W_A = Wt
    rel_chol = float(np.sqrt(max(best_eB, 0.0) / max(yB_tot_sq, 1e-24)))
    if best_W_A is None:
        best_W_A = np.zeros((P, D), dtype=np.float32)
    return best_W_A.astype(np.float32), dict(rel_chol=round(rel_chol, 4), best_mult=best_mult, eB=best_eB)


def run_layer_bakeoff_mlx(
    vault: Any,
    parent_mlps: Sequence[Any],
    layer_idx: int,
    *,
    budget_params_m: float = 26.15,
    max_train_A: int = 16384,
    max_val_B: int = 8192,
) -> Dict[str, Any]:
    """Compare all 6 clean architectures head-to-head on layer `layer_idx` at exact `budget_params_m` M params!"""
    from hyperlab.hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp, _solve_vault_layer_gpu_fast
    from hyperlab.hyper_select import select_floored_ragged_tiles
    from hyperlab.hyper_vault import unpack_int8_g64_np

    z = vault.load_layer(layer_idx)
    score_ec = np.asarray(z["score_energy"], dtype=np.float32)
    sw_orig = ensure_parent_switch_mlp(parent_mlps[layer_idx])
    do_sh = layer_idx >= 4

    # Exact same stratified train/val split for ALL contenders!
    vA_full, vB_full = vault.valid_A, vault.valid_B
    idx_A = vA_full[np.linspace(0, len(vA_full) - 1, min(max_train_A, len(vA_full)), dtype=np.int32)]
    idx_B = vB_full[np.linspace(0, len(vB_full) - 1, min(max_val_B, len(vB_full)), dtype=np.int32)]
    sel_idx = np.concatenate([idx_A, idx_B])
    N_A, N_B = len(idx_A), len(idx_B)
    N_sub = N_A + N_B

    x_np = unpack_int8_g64_np(z["x_q"][sel_idx], z["x_s"][sel_idx])
    ym_np = unpack_int8_g64_np(z["y_moe_q"][sel_idx], z["y_moe_s"][sel_idx])
    a0_np = unpack_int8_g64_np(z["act0_q"][sel_idx], z["act0_s"][sel_idx]) if do_sh else None
    inv_rms = np.asarray(z["inv_rms"][sel_idx], dtype=np.float32)
    tok_scale = (inv_rms * vault.sqrt_w[sel_idx]).astype(np.float32)
    t8_idx = np.asarray(z["top8_idx"][sel_idx], dtype=np.int32)
    t8_w = np.asarray(z["top8_w"][sel_idx], dtype=np.float32)

    x_bf = mx.array(x_np, dtype=mx.bfloat16)
    ts_mx = mx.array(tok_scale, dtype=mx.float32)[:, None]
    ys_eff_mx = mx.array(ym_np * tok_scale[:, None], dtype=mx.float32)
    ys_A_bf = ys_eff_mx[:N_A].astype(mx.bfloat16)
    ys_B_bf = ys_eff_mx[N_A:].astype(mx.bfloat16)
    yB_tot_sq = float(mx.sum(ys_eff_mx[N_A:] ** 2).item())
    s_eff_bf = mx.array(a0_np * tok_scale[:, None], dtype=mx.bfloat16) if (do_sh and a0_np is not None) else None

    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 0. Baseline: Sparse MoE (`4,256 ch = 133 tiles = 26.15M`, min_e=96, sink8, 160 dead!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    n_tiles_base = int(round(budget_params_m * 1e6 / (32 * 3 * D_MODEL)))
    drop_r = select_floored_ragged_tiles(score_ec, n_tiles_base, tile=32, max_tiles_per_expert=16, min_live_experts=96)
    _, _, _, v_base = _solve_vault_layer_gpu_fast(
        sw_orig, z, vault, drop_r,
        do_sh=do_sh, routed_mode="sink_topk", top_k_live=8,
        mult_grid=(0.5, 2.5, 10.0, 50.0), solver_mode="fast_gpu_global", max_vault_tokens=N_sub,
    )
    results["0_Baseline_SparseMoE_f96"] = dict(
        params_M=round(n_tiles_base * 32 * 3 * D_MODEL / 1e6, 2),
        live_experts=96, dead_experts=160, rel_chol=v_base["rel_chol"],
        best_mult=v_base["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    # -------------------------------------------------------------------------
    # 0B. C1: ALL-256 Zero-Dead-Expert Exact Top-8 (`tile=8`, floor=8ch/exp, 0 sink_topk!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    n_tiles_8 = int(round(budget_params_m * 1e6 / (8 * 3 * D_MODEL)))
    drop_c1 = select_floored_ragged_tiles(score_ec, n_tiles_8, tile=8, max_tiles_per_expert=64, min_live_experts=256)
    _, _, _, v_c1 = _solve_vault_layer_gpu_fast(
        sw_orig, z, vault, drop_c1,
        do_sh=do_sh, routed_mode="nofallback", top_k_live=8,
        mult_grid=(0.5, 2.5, 10.0, 50.0), solver_mode="fast_gpu_global", max_vault_tokens=N_sub,
    )
    results["0B_C1_All256_ExactTop8_Tile8"] = dict(
        params_M=round(n_tiles_8 * 8 * 3 * D_MODEL / 1e6, 2),
        live_experts=256, dead_experts=0, rel_chol=v_c1["rel_chol"],
        best_mult=v_c1["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    # -------------------------------------------------------------------------
    # 0C. C2: ALL-256 Zero-Dead-Expert Exact Top-8 (`tile=16`, floor=16ch/exp, 0 sink_topk!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    n_tiles_16 = int(round(budget_params_m * 1e6 / (16 * 3 * D_MODEL)))
    drop_c2 = select_floored_ragged_tiles(score_ec, n_tiles_16, tile=16, max_tiles_per_expert=32, min_live_experts=256)
    _, _, _, v_c2 = _solve_vault_layer_gpu_fast(
        sw_orig, z, vault, drop_c2,
        do_sh=do_sh, routed_mode="nofallback", top_k_live=8,
        mult_grid=(0.5, 2.5, 10.0, 50.0), solver_mode="fast_gpu_global", max_vault_tokens=N_sub,
    )
    results["0C_C2_All256_ExactTop8_Tile16"] = dict(
        params_M=round(n_tiles_16 * 16 * 3 * D_MODEL / 1e6, 2),
        live_experts=256, dead_experts=0, rel_chol=v_c2["rel_chol"],
        best_mult=v_c2["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    # -------------------------------------------------------------------------
    # 0D. C3: Pure Unconstrained Top-Channel Selection (`tile=8`, min_e=0, exact top-8)
    #     (Diagnostic: lets energy allocate 1..512ch freely without even a 32ch floor!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    drop_c3 = select_floored_ragged_tiles(score_ec, n_tiles_8, tile=8, max_tiles_per_expert=64, min_live_experts=0)
    live_c3 = int((~drop_c3).any(axis=1).sum())
    _, _, _, v_c3 = _solve_vault_layer_gpu_fast(
        sw_orig, z, vault, drop_c3,
        do_sh=do_sh, routed_mode="nofallback", top_k_live=8,
        mult_grid=(0.5, 2.5, 10.0, 50.0), solver_mode="fast_gpu_global", max_vault_tokens=N_sub,
    )
    results["0D_C3_FreeTile8_ExactTop8"] = dict(
        params_M=round(n_tiles_8 * 8 * 3 * D_MODEL / 1e6, 2),
        live_experts=live_c3, dead_experts=256 - live_c3, rel_chol=v_c3["rel_chol"],
        best_mult=v_c3["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    # -------------------------------------------------------------------------
    # 1. A0: Pure Dense SwiGLU (`M=4,256` top MoE neurons, 0 router, 1 dense GEMM!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    M_dense = int(budget_params_m * 1e6 // (3 * D_MODEL))
    oe_d, oc_d = select_global_top_neurons_cpu(score_ec, M_dense, max_per_expert=128)
    Wg_d, Wu_d = _extract_selected_gu_mlx(sw_orig, oe_d, oc_d)
    # Compute H(x) = SiLU(x @ Wg^T) * (x @ Wu^T) * tok_scale in chunks to stay tiny in RAM
    H_parts = []
    for c0 in range(0, N_sub, 4096):
        c1 = min(N_sub, c0 + 4096)
        xc = x_bf[c0:c1]
        g = (xc @ Wg_d.T).astype(mx.float32)
        u = (xc @ Wu_d.T).astype(mx.float32)
        h = (g * mx.sigmoid(g) * u * ts_mx[c0:c1]).astype(mx.bfloat16)
        H_parts.append(h)
    H_all_bf = mx.concatenate(H_parts, axis=0)
    mx.eval(H_all_bf)
    Phi_A = mx.concatenate([H_all_bf[:N_A], s_eff_bf[:N_A]], axis=1) if s_eff_bf is not None else H_all_bf[:N_A]
    Phi_B = mx.concatenate([H_all_bf[N_A:], s_eff_bf[N_A:]], axis=1) if s_eff_bf is not None else H_all_bf[N_A:]
    W_a0, info_a0 = _solve_gram_split_half_gpu(Phi_A, ys_A_bf, Phi_B, ys_B_bf, yB_tot_sq, yB_tot_sq)
    results["1_A0_PureDenseSwiGLU"] = dict(
        params_M=round(M_dense * 3 * D_MODEL / 1e6, 2),
        live_experts=256, dead_experts=0, active_ch_per_tok=M_dense,
        rel_chol=info_a0["rel_chol"], best_mult=info_a0["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    # -------------------------------------------------------------------------
    # 2. A1: Shared Dense Nonlinear Bank + Expert-Gated Modulated Readout (ALL 256 Alive!)
    #    y(x) = H_dense(x) @ W_d0 + sum_{c=1}^{16} q_c(x) * (H_core(x) @ W_{d,c})
    #    Factored: H(x) (`M=3,072`, 12.6M for W_g/W_u), Base W_d0 (6.3M), plus
    #    16 functional router clusters each with a rank-224 readout over shared H(x) (7.3M) = 26.1M!
    #    Wait — even cleaner: Expert-Modulated Shared Neurons `H_mod(x) = (p(x) @ G_256) * H(x)`
    #    where `G_256` is initialized directly from each neuron's parent expert cluster + 1-shot residual!
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    # Test clean Router-Clustered Gated Shared SwiGLU (K=16 clusters over M=4,080 shared neurons + ALL 256 p(x)!)
    # First get K=16 functional clusters from co-activation
    e2c_16 = cluster_experts_functional_cpu(t8_idx[:N_A], t8_w[:N_A], score_ec, 16)
    c16_idx, c16_w = build_super_expert_routes_np(t8_idx, t8_w, e2c_16, 16)
    # Build dense Q_16 (N_sub, 16) cluster routing matrix (sum of weights = 1.0, ZERO dead experts!)
    Q16_np = np.zeros((N_sub, 16), dtype=np.float32)
    np.add.at(Q16_np, (np.arange(N_sub)[:, None], c16_idx), c16_w)
    Q16_bf = mx.array(Q16_np, dtype=mx.bfloat16)

    # Project H_all_bf onto its top r=256 PCA basis Z (N_sub, 256) -> EVERY expert cluster gets full 256->2048 readout!
    # Cost: M_core=3008 (W_g,W_u,W_d0 = 18.48M) + P_proj(3008x256=0.77M) + 16 x (256x2048=8.39M -> use r=208 -> 6.82M) = 26.07M!
    M_a1 = 3008
    r_a1 = 208
    H_a1 = H_all_bf[:, :M_a1]
    # Exact SVD/PCA of H_a1[:N_A] via (M_a1 x M_a1) Gram
    G_h = (H_a1[:N_A].T @ H_a1[:N_A]).astype(mx.float32)
    mx.eval(G_h)
    gh_np = np.asarray(G_h, dtype=np.float32)
    gh_np = 0.5 * (gh_np + gh_np.T)
    _, eig_v = np.linalg.eigh(gh_np)
    P_proj = mx.array(eig_v[:, -r_a1:].astype(np.float32)).astype(mx.bfloat16)  # (M_a1, r_a1)
    Z_all = (H_a1 @ P_proj).astype(mx.bfloat16)  # (N_sub, r_a1)
    # Kronecker feature [H_a1 (3008), Q16 ⊗ Z_all (16*208 = 3328), S_sh (512)] -> P = 6,848!
    QZ_parts = [Q16_bf[:, c : c + 1] * Z_all for c in range(16)]
    Phi_a1 = mx.concatenate([H_a1] + QZ_parts + ([s_eff_bf] if s_eff_bf is not None else []), axis=1)
    mx.eval(Phi_a1)
    _, info_a1 = _solve_gram_split_half_gpu(Phi_a1[:N_A], ys_A_bf, Phi_a1[N_A:], ys_B_bf, yB_tot_sq, yB_tot_sq)
    params_a1 = (M_a1 * 3 * D_MODEL + M_a1 * r_a1 + 16 * r_a1 * D_MODEL) / 1e6
    results["2_A1_SharedBank_ClusterReadout"] = dict(
        params_M=round(params_a1, 2),
        live_experts=256, dead_experts=0, active_ch_per_tok=M_a1,
        rel_chol=info_a1["rel_chol"], best_mult=info_a1["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )
    del Phi_a1, QZ_parts, Z_all, H_all_bf
    mx.clear_cache()

    # -------------------------------------------------------------------------
    # 3 & 4. B1 / B2: Functional Super-Expert Merging (`256 -> K=16` and `256 -> K=32`, ZERO dead!)
    # -------------------------------------------------------------------------
    for tag_b, K_c in (("3_B1_SuperExperts_K16", 16), ("4_B2_SuperExperts_K32", 32)):
        t0 = time.monotonic()
        ch_c = int(budget_params_m * 1e6 // (K_c * 3 * D_MODEL))
        ch_c = max(32, (ch_c // 32) * 32)
        e2c = cluster_experts_functional_cpu(t8_idx[:N_A], t8_w[:N_A], score_ec, K_c)
        c_idx, c_w = build_super_expert_routes_np(t8_idx, t8_w, e2c, K_c)
        ch_list = select_super_expert_channels_cpu(score_ec, e2c, K_c, ch_c)

        # Build sparse super-expert feature matrix Phi (N_sub, K_c * ch_c + F_sh) on GPU!
        M_tot = K_c * ch_c
        # Pre-extract all (K_c * ch_c) W_g, W_u once
        all_oe = np.concatenate([x[0] for x in ch_list])
        all_oc = np.concatenate([x[1] for x in ch_list])
        Wg_b, Wu_b = _extract_selected_gu_mlx(sw_orig, all_oe, all_oc)
        Wg_b = Wg_b.reshape(K_c, ch_c, D_MODEL)
        Wu_b = Wu_b.reshape(K_c, ch_c, D_MODEL)

        # Build cluster routing weights Q_K (N_sub, K_c)
        Q_np = np.zeros((N_sub, K_c), dtype=np.float32)
        np.add.at(Q_np, (np.arange(N_sub)[:, None], c_idx), c_w)
        Q_mx = mx.array(Q_np * tok_scale[:, None], dtype=mx.float32)  # (N_sub, K_c)

        # Compute exact weighted activations per cluster on GPU (only K_c=16 or 32 GEMMs!)
        phi_cols = []
        for c in range(K_c):
            qc = Q_mx[:, c : c + 1]
            g = (x_bf @ Wg_b[c].T).astype(mx.float32)
            u = (x_bf @ Wu_b[c].T).astype(mx.float32)
            act_c = (g * mx.sigmoid(g) * u * qc).astype(mx.bfloat16)
            phi_cols.append(act_c)
        if s_eff_bf is not None:
            phi_cols.append(s_eff_bf)
        Phi_b = mx.concatenate(phi_cols, axis=1)
        mx.eval(Phi_b)
        _, info_b = _solve_gram_split_half_gpu(Phi_b[:N_A], ys_A_bf, Phi_b[N_A:], ys_B_bf, yB_tot_sq, yB_tot_sq)
        avg_active_c = float(np.mean(np.sum(Q_np > 0, axis=1)))
        results[tag_b] = dict(
            params_M=round(M_tot * 3 * D_MODEL / 1e6, 2),
            live_experts=256, dead_experts=0, K_clusters=K_c, ch_per_cluster=ch_c,
            avg_active_ch_per_tok=round(avg_active_c * ch_c, 0),
            rel_chol=info_b["rel_chol"], best_mult=info_b["best_mult"], dt_s=round(time.monotonic() - t0, 2),
        )
        del Phi_b, phi_cols, Wg_b, Wu_b
        mx.clear_cache()

    # -------------------------------------------------------------------------
    # 5. B3: Dense Core (1,024 ch) + Functional Super-Experts (K=16 x 192 ch = 4,096 ch, ZERO dead!)
    # -------------------------------------------------------------------------
    t0 = time.monotonic()
    M_core = 1024
    K_c3, ch_c3 = 16, 192
    oe_c3, oc_c3 = select_global_top_neurons_cpu(score_ec, M_core, max_per_expert=64)
    Wg_c3, Wu_c3 = _extract_selected_gu_mlx(sw_orig, oe_c3, oc_c3)
    H_c3 = ((x_bf @ Wg_c3.T).astype(mx.float32))
    H_c3 = (H_c3 * mx.sigmoid(H_c3) * (x_bf @ Wu_c3.T).astype(mx.float32) * ts_mx).astype(mx.bfloat16)

    ch_list3 = select_super_expert_channels_cpu(score_ec, e2c_16, K_c3, ch_c3)
    Wg_s3, Wu_s3 = _extract_selected_gu_mlx(
        sw_orig, np.concatenate([x[0] for x in ch_list3]), np.concatenate([x[1] for x in ch_list3])
    )
    Wg_s3 = Wg_s3.reshape(K_c3, ch_c3, D_MODEL)
    Wu_s3 = Wu_s3.reshape(K_c3, ch_c3, D_MODEL)
    Q16_s = mx.array(Q16_np * tok_scale[:, None], dtype=mx.float32)
    cols3 = [H_c3]
    for c in range(K_c3):
        g = (x_bf @ Wg_s3[c].T).astype(mx.float32)
        u = (x_bf @ Wu_s3[c].T).astype(mx.float32)
        cols3.append((g * mx.sigmoid(g) * u * Q16_s[:, c : c + 1]).astype(mx.bfloat16))
    if s_eff_bf is not None:
        cols3.append(s_eff_bf)
    Phi_b3 = mx.concatenate(cols3, axis=1)
    mx.eval(Phi_b3)
    _, info_b3 = _solve_gram_split_half_gpu(Phi_b3[:N_A], ys_A_bf, Phi_b3[N_A:], ys_B_bf, yB_tot_sq, yB_tot_sq)
    results["5_B3_Dense1024_SuperK16"] = dict(
        params_M=round((M_core + K_c3 * ch_c3) * 3 * D_MODEL / 1e6, 2),
        live_experts=256, dead_experts=0, rel_chol=info_b3["rel_chol"],
        best_mult=info_b3["best_mult"], dt_s=round(time.monotonic() - t0, 2),
    )

    del Phi_b3, cols3, Wg_s3, Wu_s3, Wg_c3, Wu_c3
    release_parent_switch_mlp(parent_mlps[layer_idx])
    mx.clear_cache()
    return results


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: hyper_breakthrough_xray.py ===", flush=True)
    rng = np.random.default_rng(7)
    N, E, C = 512, 64, 32
    # Construct 4 crisp functional clusters of 16 experts each
    top8_idx = np.zeros((N, 8), dtype=np.int32)
    top8_w = np.full((N, 8), 1.0 / 8.0, dtype=np.float32)
    for t in range(N):
        cl = t % 4
        top8_idx[t] = rng.choice(np.arange(cl * 16, (cl + 1) * 16), size=8, replace=False)
    score_ec = rng.uniform(0.1, 1.0, size=(E, C)).astype(np.float32)
    e2c = cluster_experts_functional_cpu(top8_idx, top8_w, score_ec, 4)
    assert len(np.unique(e2c)) == 4
    # Every cluster should recover the 4 ground-truth blocks cleanly!
    for cl in range(4):
        uniq = np.unique(e2c[cl * 16 : (cl + 1) * 16])
        assert len(uniq) == 1, f"Expected pure cluster for block {cl}, got {uniq}"
    c_idx, c_w = build_super_expert_routes_np(top8_idx, top8_w, e2c, 4)
    # Exact probability mass conservation (ZERO dead mass!)
    mass_diff = float(np.max(np.abs(c_w.sum(axis=1) - top8_w.sum(axis=1))))
    assert mass_diff < 1e-6, f"Route mass not conserved: {mass_diff}"
    ch_sel = select_super_expert_channels_cpu(score_ec, e2c, 4, 16)
    assert len(ch_sel) == 4 and all(len(oe) == 16 for oe, _ in ch_sel)
    oe_g, oc_g = select_global_top_neurons_cpu(score_ec, 40, max_per_expert=8)
    assert len(oe_g) == 40 and len(oc_g) == 40
    # Split-half ridge sanity
    Phi_A = rng.standard_normal((200, 16)).astype(np.float32)
    Phi_B = rng.standard_normal((100, 16)).astype(np.float32)
    W_true = rng.standard_normal((16, 8)).astype(np.float32)
    R_A = Phi_A @ W_true
    R_B = Phi_B @ W_true
    W_hat, info = solve_dense_ridge_split_half_cpu(Phi_A, R_A, Phi_B, R_B, float(np.sum(R_B**2)))
    assert info["rel_chol"] < 0.05, f"Expected near-exact fit, got {info}"
    print(f"  [PASS] Clustering purity=100%, route_mass_err={mass_diff:.1e}, ridge_rel={info['rel_chol']}", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layers", type=str, default="4,15,19,27")
    ap.add_argument("--budget-m", type=float, default=26.15)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    from hyperlab.hyper_daemon import load_hyper_engine
    from hyperlab.hyper_vault import TeacherOracleVault

    vdir = sorted(VAULT_ROOT.glob("vault_*"))[-1]
    vault = TeacherOracleVault(vdir)
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    all_res: Dict[str, Any] = {}
    t_all = time.monotonic()
    print(f"\n=== CLEAN <3B ZERO-SGD ARCHITECTURE BREAKTHROUGH BAKE-OFF (Budget={args.budget_m}M/L, 100% Raw BB) ===", flush=True)
    for l in layers:
        print(f"\n--- Layer L{l:02d} ---", flush=True)
        r = run_layer_bakeoff_mlx(vault, parent_mlps, l, budget_params_m=args.budget_m)
        all_res[f"L{l:02d}"] = r
        for name, row in r.items():
            print(
                f"  {name:32s} | params={row['params_M']:5.2f}M | dead_exp={row['dead_experts']:3d} | "
                f"rel_chol={row['rel_chol']:.4f} (m={row['best_mult']:4.1f}) | {row['dt_s']:4.2f}s",
                flush=True,
            )

    # Print mean rel_chol across all tested layers!
    print("\n=== MEAN HELD-OUT rel_chol ACROSS TESTED LAYERS ===", flush=True)
    names = list(next(iter(all_res.values())).keys())
    summary = {}
    for name in names:
        vals = [all_res[f"L{l:02d}"][name]["rel_chol"] for l in layers]
        m = round(float(np.mean(vals)), 4)
        summary[name] = dict(mean_rel_chol=m, by_layer={f"L{l:02d}": v for l, v in zip(layers, vals)})
        print(f"  {name:32s} | MEAN rel_chol = {m:.4f} | per-layer = {[round(v, 4) for v in vals]}", flush=True)

    out_p = HYPERLAB_OUT / "breakthrough_xray_4L.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(layers=layers, budget_m=args.budget_m, summary=summary, detail=all_res, wall_s=round(time.monotonic() - t_all, 2)), indent=2))
    print(f"\nSaved -> {out_p} (total {time.monotonic()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
