#!/usr/bin/env python3
"""Principle 2 — Pure-Weight Attention as Bookmarks (`bookmark_geometry.py`).

IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE:
  - Input: ONLY frozen model weights (`config.json` + safetensors) and pure-weight
    analytical highway flow tensors (`mu_r, Sigma_r, Omega_r, Omega_gate_r,
    Omega_attn_r, T_0_to_r`, optional `J_attn, J_mlp`) from `highway_flow.py`.
  - ZERO external text, ZERO tokenizers, ZERO sequence forward passes, ZERO random
    seeds, ZERO `scipy`/`sklearn`, ZERO hardcoded model sizes, ZERO supervised fitting
    on any grading ruler (`+1/-1` pre-locked physical signs ONLY!).
  - Exact determinism (`0.0` diff, `TF32=False`) and exact symmetry invariance
    (`< 1e-4`) verified on CPU via `--local_sym_test` under:
      1. Positive & signed SwiGLU wire rescaling `D_c`
      2. Switch permutation `Pi` (`0.0` exact)
      3. Highway orthogonal rotation `Q` (float64)
      4. Internal head-channel orthogonal rotations `U_v, U_k, U_g` (full `O(d_v)`,
         full `O(d_k)` on DeltaNet, exact RoPE-commuting `U_k` on Full Attention)

Physical mechanisms calculated strictly from frozen weights + highway flow:
  1. Exact Pure-Weight RoPE Lag Profiles (Full Attention) across lags
     `Delta in {0, 1, 2, 4, 8, 16, 32, 64}` via exact cyclic trace identities,
     and exact Gated DeltaNet analytical retention `alpha_bar`, half-life, write
     gain `beta_bar`, input gating variance, and lag-`0..K-1` depthwise `conv1d`
     temporal center-of-mass under `(mu_r, Sigma_r)`.
  2. Highway-Metric Copy Identity vs. Associative Transformation (`ov_copy_id_sigma`,
     exact vocabulary-wide same-word copy push `vocab_copy_diag_direct` /
     `vocab_copy_diag_transport`, exit coverage effective rank `o_exit_erank`,
     and exit spikiness `o_exit_kurtosis` / `o_exit_top16_rms`).
  3. Backward-Pulled Dictionary Key & Query Selectivity (`T_{0->r}^T` pulled onto
     the complete frozen `embed_tokens.weight` dictionary): key/query kurtosis,
     CV, top-16 peak-to-RMS, dictionary tail eccentricity, Key-vs-Query asymmetry,
     and Key DC-vs-content alignment.
  4. Highway-Weighted Causal `H2H` Control-Bus & Bookmark Bridges (`Sigma_r / Omega_r`
     weighted) and Pre-Locked (`+1/-1`) Pure-Weight Head Role Coordinates.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

try:
    from weight_calculus import (
        atomic_json_save,
        atomic_torch_save,
        load_frozen_weights_only,
        safe_best_dtype,
        set_exact_determinism,
    )
except ImportError:
    from __init__ import (  # type: ignore
        atomic_json_save,
        atomic_torch_save,
        load_frozen_weights_only,
        safe_best_dtype,
        set_exact_determinism,
    )


EXACT_LAGS: Tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64)
LONG_RANGE_LAGS: Tuple[int, ...] = (16, 32, 64)


# =============================================================================
# 0. Pre-Locked Physical Signs (H2A: ZERO Fitting, Equal Unit Weight = +1 / -1!)
# =============================================================================
HEAD_ROLE_PRELOCKED_SIGNS: Dict[str, Dict[str, float]] = {
    # Open-Book Copy Pointer (H2A):
    # Copies arbitrary novel words straight across long spans toward lm_head exit
    # via multi-hop transported vocab copy trace, bypassing associative MLP gates.
    "head_open_copy_axis": {
        "vocab_copy_diag_transport": +1.0,
        "o_exit_minus_attn_demand": +1.0,
        "o_gate_dn_align_metric": -1.0,
        "rope_trace_self_minus_long": -1.0,
        "conv_lag0_frac": +1.0,
    },
    # Encyclopedia Memory-Bank Head (alias: head_enc_memory_axis) (H2A):
    # Slow-decay associative transformer mapping multi-token entity spans to DIFFERENT
    # exit facts / late associative switches, NOT literal copy and NOT upstream control-bus.
    "head_cloud_memory_axis": {
        "vocab_copy_diag_transport": -1.0,
        "o_exit_minus_attn_demand": +1.0,
        "o_gate_dn_align_metric": +1.0,
        "h2h_ctrl_out_metric": -1.0,
        "h2h_to_qk_out_metric": -1.0,
        "conv_lag0_frac": -1.0,
        "effective_memory_retention": +1.0,
    },
    # Entity Bookmark Head (H2A cleanup; H2B upstream Act-1 switch->key/beta queued for Sprint 2):
    # Cross-word, persistent, non-control-bus content tracker (removes DC-saturated k_dc_frac
    # and flat unweighted-vocab eccentricity).
    "head_entity_bookmark_axis": {
        "effective_memory_retention": +1.0,
        "self_share": -1.0,
        "long_range_persist": +1.0,
        "h2h_ctrl_out_metric": -1.0,
        "o_exit_minus_attn_demand": +1.0,
    },
    # Punctuation / Anchor Bookmark Head (H2A):
    # Fast-decay short-reach anchor that stays upstream/local rather than dumping facts to exit.
    "head_punct_bookmark_axis": {
        "effective_memory_retention": -1.0,
        "dn_log_half_life": -1.0,
        "self_share": +1.0,
        "long_range_persist": -1.0,
        "o_exit_minus_attn_demand": -1.0,
    },
    # Self-Anchor Head (H2A):
    # Lag-0 self-dominated fast-decay head with lag-0 conv focus.
    "head_self_anchor_axis": {
        "self_share": +1.0,
        "effective_memory_retention": -1.0,
        "dn_log_half_life": -1.0,
        "long_range_persist": -1.0,
        "conv_lag0_frac": +1.0,
    },
    # Unified Placeholder Head (Punctuation + Self-Anchor) (H2A):
    "head_placeholder_axis": {
        "effective_memory_retention": -1.0,
        "dn_log_half_life": -1.0,
        "self_share": +1.0,
        "long_range_persist": -1.0,
    },
    # Control-Bus / Reasoning Spine Head (H2A):
    # Early/mid sender driving downstream DeltaNet alpha/beta control gates & attention demand.
    "head_control_bus_axis": {
        "h2h_ctrl_out_metric": +1.0,
        "h2h_out_minus_in_metric": +1.0,
        "o_omega_attn_align": +1.0,
        "o_exit_minus_attn_demand": -1.0,
        "o_live_write_erank": -1.0,
    },
}

CANONICAL_DUAL_SIGNS: Dict[str, float] = {
    "ov_copy_id_sigma": +1.0,
    "vocab_copy_diag_transport": +1.0,
    "o_live_exit_align": -1.0,
    "o_exit_minus_attn_demand": -1.0,
    "o_live_write_erank": -1.0,
    "h2h_ctrl_out_metric": +1.0,
    "h2h_out_minus_in_metric": +1.0,
    "o_vs_gate_up_asym_metric": -1.0,
}


# =============================================================================
# 1. Exact Pure-NumPy / Pure-Torch Linear Algebra & Quadrature (ZERO scipy!)
# =============================================================================
def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact vectorized 1-based average ranks with tie handling in O(N log N) (zero scipy)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_r = 0.5 * (starts + 1 + ends)
    ranks_sorted = np.repeat(avg_r, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def rank_standardize(x: np.ndarray) -> np.ndarray:
    """Outlier-free monotone rank standardization to mean 0, unit variance."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    out = np.zeros_like(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    if int(finite.sum()) < 2:
        return out
    r = average_ranks(arr[finite])
    r = r - r.mean()
    std = float(r.std())
    if std > 1e-12:
        out[finite] = r / std
    return out


def canonicalize_eigenvector_sign(v: np.ndarray) -> np.ndarray:
    """Deterministic zero-seed sign convention: largest-magnitude entry is positive."""
    if v.size == 0:
        return v
    idx = int(np.argmax(np.abs(v)))
    return -v if v[idx] < 0.0 else v


def compute_spectral_coords(S: np.ndarray, n_coords: int = 2) -> np.ndarray:
    """Deterministic non-trivial eigenvectors of symmetric normalized Laplacian L_sym."""
    N = int(S.shape[0])
    W = np.maximum(np.asarray(S, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    deg = W.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(N, dtype=np.float64) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, evecs = np.linalg.eigh(L_sym)
    out = np.zeros((N, n_coords), dtype=np.float32)
    k_take = min(n_coords, max(0, N - 1))
    for j in range(k_take):
        out[:, j] = canonicalize_eigenvector_sign(evecs[:, j + 1].copy()).astype(np.float32)
    return out


@torch.no_grad()
def gauss_hermite_std_normal(n: int = 15, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Golub-Welsch nodes and weights for standard normal Z ~ N(0, 1) (zero scipy, zero seeds).

    Returns `(nodes, weights)` in float64 such that `E[f(Z)] = sum_j weights[j] * f(nodes[j])`
    is exact for all polynomials up to degree `2n - 1`.
    """
    J = torch.zeros((n, n), dtype=torch.float64)
    if n > 1:
        off = torch.arange(1, n, dtype=torch.float64).sqrt()
        idx = torch.arange(n - 1, dtype=torch.long)
        J[idx, idx + 1] = off
        J[idx + 1, idx] = off
    nodes, evecs = torch.linalg.eigh(J)
    weights = evecs[0, :].pow(2)
    weights = weights / weights.sum()
    if device is not None:
        nodes = nodes.to(device=device)
        weights = weights.to(device=device)
    return nodes, weights


@torch.no_grad()
def sym_matrix_sqrt_psd(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 symmetric PSD matrix square root `M^{1/2}` and clamped eigenvalues.

    100% Q-equivariant: `(Q M Q^T)^{1/2} == Q M^{1/2} Q^T` even with degenerate eigenvalues.
    """
    Ms = 0.5 * (M.double() + M.double().T)
    evals, evecs = torch.linalg.eigh(Ms)
    evals_pos = evals.clamp_min(0.0)
    sqrt_M = (evecs * evals_pos.sqrt().unsqueeze(0)) @ evecs.T
    sqrt_M = 0.5 * (sqrt_M + sqrt_M.T)
    return sqrt_M, evals_pos


@torch.no_grad()
def unit_row_gram(W: torch.Tensor, D: int) -> torch.Tensor:
    """Exact D_c (positive & signed), Pi invariant and Q-equivariant `(D, D)` unit-row Gram (`tr == D`)."""
    Wf = W.to(dtype=torch.float64)
    norms = Wf.norm(dim=1, keepdim=True)
    valid = norms.squeeze(1) > 1e-18
    if not bool(valid.any()):
        return torch.zeros((D, D), dtype=torch.float64, device=Wf.device)
    Wu = Wf[valid] / norms[valid].clamp_min(1e-18)
    G = (Wu.T @ Wu) * (float(D) / float(Wu.shape[0]))
    return 0.5 * (G + G.T)


@torch.no_grad()
def compute_chunked_vocab_moments(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    final_gamma: torch.Tensor,
    dev: torch.device,
    chunk: int = 16384,
) -> Dict[str, torch.Tensor]:
    """Compute exact float64 vocabulary moments, cross-gram `M_EU`, and dictionary tail eccentricity.

    ZERO text, ZERO tokens — operates purely on frozen `embed_tokens.weight` and `lm_head.weight`!
    Returns (all on CPU float64 unless small):
      - `mu_0`: `(D,)` embedding mean
      - `Sigma_0`: `(D, D)` centered embedding covariance
      - `G_embed`: `(D, D)` raw uncentered normalized embedding Gram (`tr == D`)
      - `G_exit`: `(D, D)` folded exit normalized Gram (`tr == D`)
      - `M_EU_direct`: `(D, D)` exact `(1/V) E^T U_eff` same-word embed-to-exit matrix
      - `r_dict`: `(V,)` float32 100% Q-invariant dictionary tail eccentricity per word
    """
    V_emb, D = int(W_emb.shape[0]), int(W_emb.shape[1])
    V_lm = int(W_lm.shape[0])
    V_shared = min(V_emb, V_lm)

    fg = final_gamma.to(device=dev, dtype=torch.float64).unsqueeze(0)

    emb_sum = torch.zeros(D, dtype=torch.float64, device=dev)
    G_emb_raw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_exit_raw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    M_EU = torch.zeros((D, D), dtype=torch.float64, device=dev)

    for st in range(0, V_emb, chunk):
        ed = min(V_emb, st + chunk)
        eb = W_emb[st:ed].to(device=dev, dtype=torch.float64)
        emb_sum.add_(eb.sum(dim=0))
        G_emb_raw.add_(eb.T @ eb)
        if st < V_shared:
            ed_s = min(V_shared, ed)
            ub = W_lm[st:ed_s].to(device=dev, dtype=torch.float64) * fg
            G_exit_raw.add_(ub.T @ ub)
            M_EU.add_(eb[: ed_s - st].T @ ub)

    if V_lm > V_shared:
        for st in range(V_shared, V_lm, chunk):
            ed = min(V_lm, st + chunk)
            ub = W_lm[st:ed].to(device=dev, dtype=torch.float64) * fg
            G_exit_raw.add_(ub.T @ ub)

    mu_0 = emb_sum / float(V_emb)
    E_unc = 0.5 * (G_emb_raw + G_emb_raw.T) / float(V_emb)
    Sigma_0 = E_unc - torch.outer(mu_0, mu_0)
    Sigma_0 = 0.5 * (Sigma_0 + Sigma_0.T)

    # Normalized Grams (tr == D)
    tr_e = float(E_unc.diagonal().sum().item())
    G_embed = E_unc * (float(D) / tr_e) if tr_e > 1e-24 else torch.eye(D, dtype=torch.float64, device=dev)
    G_exit_unc = 0.5 * (G_exit_raw + G_exit_raw.T) / float(V_lm)
    tr_u = float(G_exit_unc.diagonal().sum().item())
    G_exit = G_exit_unc * (float(D) / tr_u) if tr_u > 1e-24 else torch.eye(D, dtype=torch.float64, device=dev)
    M_EU_direct = M_EU / float(max(1, V_shared))

    # Exact Q-invariant Mahalanobis tail eccentricity r_dict(w) = (1/D) (e_w - mu_0)^T (Sigma_0 + eps I)^{-1} (e_w - mu_0)
    evals0, evecs0 = torch.linalg.eigh(Sigma_0)
    evals0 = evals0.clamp_min(0.0)
    eps0 = max(1e-12, 1e-4 * float(evals0.mean().item()))
    inv_sqrt_e0 = (evals0 + eps0).rsqrt()
    W_whiten = evecs0 * inv_sqrt_e0.unsqueeze(0)  # (D, D): || (e - mu_0) @ W_whiten ||^2 = Mahalanobis^2

    r_dict_cpu = torch.empty(V_emb, dtype=torch.float32, device="cpu")
    use_f64_mat = (V_emb * D <= 2_000_000)
    W_wh_op = W_whiten if use_f64_mat else W_whiten.float()
    mu0_op = mu_0 if use_f64_mat else mu_0.float()
    inv_D = 1.0 / float(D)
    for st in range(0, V_emb, chunk):
        ed = min(V_emb, st + chunk)
        eb = W_emb[st:ed].to(device=dev, dtype=W_wh_op.dtype) - mu0_op.unsqueeze(0)
        z = eb @ W_wh_op
        r_dict_cpu[st:ed] = (z.pow(2).sum(dim=1) * inv_D).float().cpu()

    return dict(
        mu_0=mu_0.cpu(),
        Sigma_0=Sigma_0.cpu(),
        G_embed=G_embed.cpu(),
        G_exit=G_exit.cpu(),
        G_embed_unc=E_unc.cpu(),
        G_exit_unc=G_exit_unc.cpu(),
        M_EU_direct=M_EU_direct.cpu(),
        r_dict=r_dict_cpu,
    )


# =============================================================================
# 2. Exact RoPE Lag Operators & DeltaNet Analytical Timescales
# =============================================================================
@torch.no_grad()
def compute_rope_inv_freq(
    head_dim: int,
    rotary_dim: int,
    rope_theta: float,
) -> torch.Tensor:
    """Exact Qwen3.5 RoPE inverse frequencies `1 / (theta ** (2i / rotary_dim))` in float64."""
    rot_d = int(rotary_dim)
    if rot_d <= 0:
        return torch.empty(0, dtype=torch.float64)
    idx = torch.arange(0, rot_d, 2, dtype=torch.float64)
    return 1.0 / (float(rope_theta) ** (idx / float(rot_d)))


@torch.no_grad()
def build_rope_lag_matrix(
    head_dim: int,
    inv_freq: torch.Tensor,
    delta: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact relative RoPE rotation matrix `R(Delta)` in float64 matching Qwen3.5 `apply_rotary_pos_emb`.

    Satisfies `(R_pos(t) q)^T (R_pos(t - Delta) k) == q^T R(Delta) k` exactly for all `t, Delta`.
    With Qwen3.5 half-split `rotate_half([x1, x2]) = [-x2, x1]`:
      `R(Delta)[i, i]           =  cos(Delta * omega_i)`
      `R(Delta)[i, i + half]    = +sin(Delta * omega_i)`
      `R(Delta)[i + half, i]    = -sin(Delta * omega_i)`
      `R(Delta)[i + half, i+h]  =  cos(Delta * omega_i)`
      `R(Delta)[j, j]           =  1.0` for pass-through dims `j >= 2 * half`.
    """
    hd = int(head_dim)
    R = torch.eye(hd, dtype=torch.float64, device=device)
    half = int(inv_freq.numel())
    if half > 0 and float(delta) != 0.0:
        freqs = float(delta) * inv_freq.to(device=device, dtype=torch.float64)
        c = torch.cos(freqs)
        s = torch.sin(freqs)
        idx = torch.arange(half, dtype=torch.long, device=device)
        R[idx, idx] = c
        R[idx, idx + half] = s
        R[idx + half, idx] = -s
        R[idx + half, idx + half] = c
    return R


@torch.no_grad()
def compute_full_attn_rope_lag_profile(
    Wq: torch.Tensor,          # (dk, D) float64
    Wk: torch.Tensor,          # (dk, D) float64
    Sigma_sqrt: torch.Tensor,  # (D, D) float64
    inv_freq: torch.Tensor,    # (rot_dim // 2,) float64
    lags: Sequence[int] = EXACT_LAGS,
) -> Dict[str, Any]:
    """Exact pure-weight RoPE lag profile `A_h(Delta) = Sigma^{1/2} W_Q^T R(Delta) W_K Sigma^{1/2}`.

    Uses exact `O(dk^2 D)` cyclic trace identities in float64 (algebraically identical to
    forming the `(D, D)` matrix `A_h(Delta)` to machine precision `< 1e-13`!).
    """
    dev = Wq.device
    dk = int(Wq.shape[0])
    Qt = Wq @ Sigma_sqrt  # (dk, D)
    Kt = Wk @ Sigma_sqrt  # (dk, D)

    Gq = Qt @ Qt.T        # (dk, dk)
    Gk = Kt @ Kt.T        # (dk, dk)
    Cqk = Qt @ Kt.T       # (dk, dk)

    nq = float(Gq.diagonal().sum().clamp_min(0.0).sqrt().item())
    nk = float(Gk.diagonal().sum().clamp_min(0.0).sqrt().item())
    nq_nk = max(nq * nk, 1e-30)

    frob_list: List[float] = []
    trace_norm_list: List[float] = []
    self_align_0 = 0.0

    for lag in lags:
        R = build_rope_lag_matrix(dk, inv_freq, float(lag), device=dev)
        tr_val = float((R * Cqk).sum().item())
        RGkRt = R @ Gk @ R.T
        frob_sq = max(0.0, float((Gq * RGkRt).sum().item()))
        frob = math.sqrt(frob_sq)
        frob_list.append(frob)
        trace_norm_list.append(float(max(-1.0, min(1.0, tr_val / nq_nk))))
        if lag == 0:
            self_align_0 = (
                float(max(-1.0, min(1.0, tr_val / (math.sqrt(float(dk)) * frob))))
                if frob > 1e-24
                else 0.0
            )

    # Exact lag ratios
    f0 = frob_list[0]
    f_ge1 = frob_list[1:] if len(frob_list) > 1 else [f0]
    f_max_ge1 = max(f_ge1) if f_ge1 else f0
    f1 = frob_list[1] if len(frob_list) > 1 else f0
    long_idx = [i for i, lg in enumerate(lags) if lg in LONG_RANGE_LAGS]
    f_long = sum(frob_list[i] for i in long_idx) / float(max(1, len(long_idx)))
    tr_long = sum(trace_norm_list[i] for i in long_idx) / float(max(1, len(long_idx)))

    self_anchor_ratio = f0 / max(f_max_ge1, 1e-24)
    self_share = f0 / max(f0 + f_max_ge1, 1e-24)
    long_range_persist = f_long / max(f1, 1e-24)

    # Exact analytical channel-wise long-range phase retention (zero arbitrary frequency cutoff!):
    # On pass-through channels omega=0 -> weight = 1.0; on rotary channels -> mean_{16,32,64} cos^2(Delta*omega)
    # Wait: cos^2 is invariant to arbitrary 2D rotation inside each RoPE pair (exact U_k^{rope} symmetry!).
    half = int(inv_freq.numel())
    ch_retain = torch.ones(dk, dtype=torch.float64, device=dev)
    if half > 0:
        inv_f = inv_freq.to(device=dev, dtype=torch.float64)
        c2_acc = torch.zeros(half, dtype=torch.float64, device=dev)
        for lg in LONG_RANGE_LAGS:
            c2_acc.add_(torch.cos(float(lg) * inv_f).pow(2))
        c2_mean = c2_acc / float(len(LONG_RANGE_LAGS))
        ch_retain[:half] = c2_mean
        ch_retain[half : 2 * half] = c2_mean

    # Exact energy-weighted pass/slow retention in Q and K (100% invariant to Q and U_k^{rope}!)
    q_ch_e = Gq.diagonal().clamp_min(0.0)
    k_ch_e = Gk.diagonal().clamp_min(0.0)
    q_ret = float((q_ch_e * ch_retain).sum().item()) / max(float(q_ch_e.sum().item()), 1e-24)
    k_ret = float((k_ch_e * ch_retain).sum().item()) / max(float(k_ch_e.sum().item()), 1e-24)
    pass_energy_frac = math.sqrt(max(0.0, q_ret * k_ret))

    return dict(
        frob_norms=frob_list,
        traces_norm=trace_norm_list,
        self_anchor_ratio=float(self_anchor_ratio),
        self_share=float(self_share),
        long_range_persist=float(long_range_persist),
        trace_lag0=float(trace_norm_list[0]),
        trace_long=float(tr_long),
        qk_self_align_sigma=float(self_align_0),
        pass_energy_frac=float(pass_energy_frac),
    )


@torch.no_grad()
def compute_deltanet_timescales_and_lag_profile(
    Wq: torch.Tensor,          # (dk, D) float64 signed lag-0
    Wk: torch.Tensor,          # (dk, D) float64 signed lag-0
    w_a: torch.Tensor,         # (1, D) float64 folded with input_layernorm / rho_r
    w_b: torch.Tensor,         # (1, D) float64 folded with input_layernorm / rho_r
    A_log_h: float,
    dt_bias_h: float,
    mu_r: torch.Tensor,        # (D,) float64
    Sigma_r: torch.Tensor,     # (D, D) float64
    Sigma_sqrt: torch.Tensor,  # (D, D) float64
    gh_nodes: torch.Tensor,    # (N_gh,) float64
    gh_weights: torch.Tensor,  # (N_gh,) float64
    lags: Sequence[int] = EXACT_LAGS,
) -> Dict[str, Any]:
    """Exact analytical DeltaNet retention `alpha_bar`, half-life, write gain `beta_bar`,
    gating dynamics (`alpha_std, beta_std`), and unified lag profile under `(mu_r, Sigma_r)`.
    """
    wa = w_a.reshape(-1)
    wb = w_b.reshape(-1)

    mu_a = float((wa @ mu_r).item()) + float(dt_bias_h)
    var_a = max(0.0, float((wa @ (Sigma_r @ wa)).item()))
    sd_a = math.sqrt(var_a)

    mu_b = float((wb @ mu_r).item())
    var_b = max(0.0, float((wb @ (Sigma_r @ wb)).item()))
    sd_b = math.sqrt(var_b)

    # Exact 1D Gauss-Hermite expectations (zero seeds, exact to machine precision for smooth gates!)
    a_pts = mu_a + sd_a * gh_nodes
    b_pts = mu_b + sd_b * gh_nodes
    a_exp = math.exp(float(A_log_h))
    # Numerically stable softplus in float64
    sp_a = torch.where(a_pts > 30.0, a_pts, torch.log1p(torch.exp(a_pts.clamp_max(30.0))))
    alpha_pts = torch.exp((-a_exp * sp_a).clamp_min(-80.0)).clamp(0.0, 1.0)
    beta_pts = torch.sigmoid(b_pts)

    alpha_bar = float((gh_weights * alpha_pts).sum().item())
    alpha_e2 = float((gh_weights * alpha_pts.pow(2)).sum().item())
    alpha_std = math.sqrt(max(0.0, alpha_e2 - alpha_bar * alpha_bar))

    beta_bar = float((gh_weights * beta_pts).sum().item())
    beta_e2 = float((gh_weights * beta_pts.pow(2)).sum().item())
    beta_std = math.sqrt(max(0.0, beta_e2 - beta_bar * beta_bar))

    a_clamped = max(1e-6, min(1.0 - 1e-6, alpha_bar))
    half_life = math.log(2.0) / (-math.log(a_clamped))
    log_half_life = math.log1p(half_life)

    # Exact lag-0 QK affinity under Sigma_r + exact recurrent decay alpha_bar^Delta at lag Delta >= 1
    dk = int(Wq.shape[0])
    Qt = Wq @ Sigma_sqrt
    Kt = Wk @ Sigma_sqrt
    Gq = Qt @ Qt.T
    Gk = Kt @ Kt.T
    Cqk = Qt @ Kt.T
    tr0 = float(Cqk.diagonal().sum().item())
    frob0 = math.sqrt(max(0.0, float((Gq * Gk).sum().item())))
    nq = float(Gq.diagonal().sum().clamp_min(0.0).sqrt().item())
    nk = float(Gk.diagonal().sum().clamp_min(0.0).sqrt().item())
    nq_nk = max(nq * nk, 1e-30)

    tr0_norm = float(max(-1.0, min(1.0, tr0 / nq_nk)))
    qk_self_align = float(max(-1.0, min(1.0, tr0 / (math.sqrt(float(dk)) * frob0)))) if frob0 > 1e-24 else 0.0

    frob_list: List[float] = []
    trace_norm_list: List[float] = []
    for lag in lags:
        decay = 1.0 if lag == 0 else (a_clamped ** float(lag))
        frob_list.append(frob0 * decay)
        trace_norm_list.append(tr0_norm * decay)

    f0 = frob_list[0]
    f_ge1 = frob_list[1:] if len(frob_list) > 1 else [f0]
    f_max_ge1 = max(f_ge1) if f_ge1 else f0
    f1 = frob_list[1] if len(frob_list) > 1 else f0
    long_idx = [i for i, lg in enumerate(lags) if lg in LONG_RANGE_LAGS]
    f_long = sum(frob_list[i] for i in long_idx) / float(max(1, len(long_idx)))
    tr_long = sum(trace_norm_list[i] for i in long_idx) / float(max(1, len(long_idx)))

    return dict(
        alpha_bar=alpha_bar,
        alpha_std=alpha_std,
        half_life=half_life,
        log_half_life=log_half_life,
        beta_bar=beta_bar,
        beta_std=beta_std,
        frob_norms=frob_list,
        traces_norm=trace_norm_list,
        self_anchor_ratio=float(1.0 / max(a_clamped, 1e-6)),
        self_share=float(1.0 / (1.0 + a_clamped)),
        long_range_persist=float(f_long / max(f1, 1e-24)) if f1 > 1e-24 else float(
            sum(a_clamped ** float(lg) for lg in LONG_RANGE_LAGS) / (float(len(LONG_RANGE_LAGS)) * a_clamped)
        ),
        trace_lag0=tr0_norm,
        trace_long=float(tr_long),
        qk_self_align_sigma=qk_self_align,
    )


# =============================================================================
# 3. Exact Highway-Metric OV Copy-vs-Associative & Live Output Operators
# =============================================================================
@torch.no_grad()
def compute_live_output_operator(
    O: torch.Tensor,        # (D, dv) float64
    V: torch.Tensor,        # (dv, D) float64
    Sigma_r: torch.Tensor,  # (D, D) float64
) -> torch.Tensor:
    """Exact U_v-invariant, Q-equivariant live output matrix `O_live = O (V Sigma_r V^T)^{1/2}` (`D x dv`)."""
    Cv = V @ Sigma_r @ V.T  # (dv, dv)
    Cv_sqrt, _ = sym_matrix_sqrt_psd(Cv)
    return O @ Cv_sqrt


@torch.no_grad()
def compute_ov_copy_id_in_metric(
    O: torch.Tensor,           # (D, dv) float64
    V: torch.Tensor,           # (dv, D) float64
    Sigma_sqrt: torch.Tensor,  # (D, D) float64
) -> float:
    """Exact Sigma_r-metric OV copy identity `tr(Sigma^{1/2} O V Sigma^{1/2}) / (sqrt(dv) ||Sigma^{1/2} O V Sigma^{1/2}||_F)`.

    100% invariant to Q, U_v, and positive scalar rescaling of O, V, Sigma_r!
    """
    dv = float(O.shape[1])
    A = Sigma_sqrt @ O     # (D, dv)
    B = V @ Sigma_sqrt     # (dv, D)
    tr_ab = float((B @ A).diagonal().sum().item())
    Ga = A.T @ A           # (dv, dv)
    Gb = B @ B.T           # (dv, dv)
    frob_sq = max(0.0, float((Ga * Gb).sum().item()))
    if frob_sq <= 1e-30:
        return 0.0
    return float(max(-1.0, min(1.0, tr_ab / (math.sqrt(dv) * math.sqrt(frob_sq)))))


@torch.no_grad()
def compute_ov_copy_id_flat(O: torch.Tensor, V: torch.Tensor) -> float:
    """Flat Euclidean OV copy identity `tr(O V) / (sqrt(dv) ||O V||_F)`."""
    dv = float(O.shape[1])
    tr_ov = float((V @ O).diagonal().sum().item())
    Go = O.T @ O
    Gv = V @ V.T
    frob_sq = max(0.0, float((Go * Gv).sum().item()))
    if frob_sq <= 1e-30:
        return 0.0
    return float(max(-1.0, min(1.0, tr_ov / (math.sqrt(dv) * math.sqrt(frob_sq)))))


@torch.no_grad()
def compute_vocab_copy_diag_ratio(
    O: torch.Tensor,        # (D, dv) float64
    V: torch.Tensor,        # (dv, D) float64
    M_EU: torch.Tensor,     # (D, D) float64 = (1/V) E_r^T U_r
    G_emb_unc: torch.Tensor,# (D, D) float64 = (1/V) E_r^T E_r
    G_exit_unc: torch.Tensor,# (D, D) float64 = (1/V) U_r^T U_r
) -> float:
    """Exact vocabulary-wide same-word diagonal copy push vs. total cross-word push!

    Measures:
      `tr(V M_EU O) / (sqrt(dv) * sqrt(tr((O^T G_exit_unc O) (V G_emb_unc V^T))))`
    - High positive: reading token `w` pushes the exit logit of the EXACT SAME token `w`
      (Open-Book literal copy pointer!).
    - Zero / negative: reading token `w` maps to a DIFFERENT exit token `w'`
      (Encyclopedia associative memory transform!).
    100% invariant to Q, U_v, and positive scalar rescaling!
    """
    dv = float(O.shape[1])
    num = float((V @ M_EU @ O).diagonal().sum().item())
    Go = O.T @ G_exit_unc @ O  # (dv, dv)
    Gv = V @ G_emb_unc @ V.T   # (dv, dv)
    den_sq = max(0.0, float((Go * Gv).sum().item()))
    if den_sq <= 1e-30:
        return 0.0
    return float(max(-1.0, min(1.0, num / (math.sqrt(dv) * math.sqrt(den_sq)))))


@torch.no_grad()
def compute_gram_erank_norm(G: torch.Tensor) -> float:
    """Normalized participation-ratio effective rank `((sum e)^2 / sum e^2) / dim` in `(0, 1]`."""
    d = float(G.shape[0])
    if d <= 0:
        return 0.0
    Gs = 0.5 * (G.double() + G.double().T)
    evals = torch.linalg.eigvalsh(Gs).clamp_min(0.0)
    s1 = float(evals.sum().item())
    s2 = float(evals.pow(2).sum().item())
    if s2 <= 1e-30:
        return 0.0
    return float(max(0.0, min(1.0, (s1 * s1 / s2) / d)))


@torch.no_grad()
def compute_quadratic_alignment(O_mat: torch.Tensor, M_metric: torch.Tensor) -> float:
    """Dimensionless alignment `sqrt(tr(O^T M O) / (||O||_F^2 * (tr(M)/D)))` (`1.0` = isotropic)."""
    D = float(M_metric.shape[0])
    o2 = float(O_mat.pow(2).sum().item())
    tr_m = float(M_metric.diagonal().sum().item())
    if o2 <= 1e-30 or tr_m <= 1e-30:
        return 0.0
    val = float((O_mat * (M_metric @ O_mat)).sum().item())
    norm_val = val / (o2 * (tr_m / D))
    return math.sqrt(max(0.0, norm_val))


# =============================================================================
# 4. Exact Single-Pass Chan-Pebay Streaming Dictionary Selectivity (ZERO Text!)
# =============================================================================
@torch.no_grad()
def stream_dictionary_subspace_stats(
    proj_mats: List[torch.Tensor],        # list of K matrices, each (d_i, D) on dev
    W_vocab_cpu: torch.Tensor,            # (V, D) on CPU
    dev: torch.device,
    mu_center_cpu: Optional[torch.Tensor] = None,  # (D,) optional centering
    col_scale_cpu: Optional[torch.Tensor] = None,  # (D,) optional column scale (e.g. final_gamma)
    word_weight_cpu: Optional[torch.Tensor] = None,# (V,) optional per-word eccentricity r_dict(w)
    vocab_chunk: int = 16384,
    top_k: int = 16,
) -> Dict[str, np.ndarray]:
    """Compute exact 4-moment streaming selectivity of `s_i(w) = ||P_i x_w||_2^2` across all V words!

    Uses exact Pebay (2008) / Chan parallel moment merge in float64 for ZERO cancellation error.
    100% invariant to Q, internal row rotation U_i of P_i, and positive scalar rescaling of P_i!
    """
    K = len(proj_mats)
    V, D = int(W_vocab_cpu.shape[0]), int(W_vocab_cpu.shape[1])
    if K == 0 or V == 0:
        z = np.zeros(K, dtype=np.float64)
        return dict(kurtosis=z, cv=z, top16_rms=z, eccentricity=z, mean=z)

    use_f64 = (V * D <= 2_000_000)
    mat_dtype = torch.float64 if use_f64 else torch.float32

    # Pack all projection matrices horizontally into one `(D, sum d_i)` matrix for a single GEMM per chunk!
    dims = [int(P.shape[0]) for P in proj_mats]
    P_cat = torch.cat([P.to(device=dev, dtype=mat_dtype) for P in proj_mats], dim=0).T.contiguous()  # (D, sum_d)

    mu_d = mu_center_cpu.to(device=dev, dtype=mat_dtype).unsqueeze(0) if mu_center_cpu is not None else None
    sc_d = col_scale_cpu.to(device=dev, dtype=mat_dtype).unsqueeze(0) if col_scale_cpu is not None else None

    # Chan-Pebay parallel accumulators in float64 across K projections
    n_acc = 0.0
    mean_acc = torch.zeros(K, dtype=torch.float64, device=dev)
    m2_acc = torch.zeros(K, dtype=torch.float64, device=dev)
    m3_acc = torch.zeros(K, dtype=torch.float64, device=dev)
    m4_acc = torch.zeros(K, dtype=torch.float64, device=dev)
    ecc_num = torch.zeros(K, dtype=torch.float64, device=dev)
    ecc_den = torch.zeros(K, dtype=torch.float64, device=dev)
    ecc_base_sum = 0.0

    k_eff = min(int(top_k), V)
    top_vals = torch.full((K, k_eff), -1.0, dtype=torch.float64, device=dev)

    for st in range(0, V, vocab_chunk):
        ed = min(V, st + vocab_chunk)
        B = ed - st
        xb = W_vocab_cpu[st:ed].to(device=dev, dtype=mat_dtype)
        if sc_d is not None:
            xb = xb * sc_d
        if mu_d is not None:
            xb = xb - mu_d

        Y = xb @ P_cat  # (B, sum_d)
        # Compute squared norms per projection block -> (B, K) in float64
        S_blk = torch.empty((B, K), dtype=torch.float64, device=dev)
        col_off = 0
        for i, di in enumerate(dims):
            yi = Y[:, col_off : col_off + di]
            S_blk[:, i] = yi.double().pow(2).sum(dim=1)
            col_off += di

        # Running exact top-k of s(w)
        k_cur = min(k_eff, B)
        c_top = torch.topk(S_blk, k=k_cur, dim=0, largest=True).values.T  # (K, k_cur)
        top_vals = torch.topk(torch.cat([top_vals, c_top], dim=1), k=k_eff, dim=1, largest=True).values

        # Eccentricity weighted mean
        if word_weight_cpu is not None:
            rw = word_weight_cpu[st:ed].to(device=dev, dtype=torch.float64)  # (B,)
            ecc_base_sum += float(rw.sum().item())
            ecc_num.add_((S_blk * rw.unsqueeze(1)).sum(dim=0))
            ecc_den.add_(S_blk.sum(dim=0))

        # Exact Chan-Pebay chunk moments
        n_b = float(B)
        mu_b = S_blk.mean(dim=0)
        d_b = S_blk - mu_b.unsqueeze(0)
        d_b2 = d_b.pow(2)
        m2_b = d_b2.sum(dim=0)
        m3_b = (d_b2 * d_b).sum(dim=0)
        m4_b = d_b2.pow(2).sum(dim=0)

        if n_acc == 0.0:
            n_acc = n_b
            mean_acc = mu_b
            m2_acc = m2_b
            m3_acc = m3_b
            m4_acc = m4_b
        else:
            n_a = n_acc
            n_tot = n_a + n_b
            delta = mu_b - mean_acc
            delta2 = delta * delta
            delta3 = delta2 * delta
            delta4 = delta2 * delta2

            new_mean = mean_acc + delta * (n_b / n_tot)
            new_m2 = m2_acc + m2_b + delta2 * (n_a * n_b / n_tot)
            new_m3 = (
                m3_acc
                + m3_b
                + delta3 * (n_a * n_b * (n_a - n_b) / (n_tot * n_tot))
                + 3.0 * delta * (n_a * m2_b - n_b * m2_acc) / n_tot
            )
            new_m4 = (
                m4_acc
                + m4_b
                + delta4 * (n_a * n_b * (n_a * n_a - n_a * n_b + n_b * n_b) / (n_tot * n_tot * n_tot))
                + 6.0 * delta2 * (n_a * n_a * m2_b + n_b * n_b * m2_acc) / (n_tot * n_tot)
                + 4.0 * delta * (n_a * m3_b - n_b * m3_acc) / n_tot
            )
            n_acc = n_tot
            mean_acc = new_mean
            m2_acc = new_m2
            m3_acc = new_m3
            m4_acc = new_m4

    var = (m2_acc / max(n_acc, 1.0)).clamp_min(0.0)
    sd = var.sqrt()
    cv = torch.where(mean_acc > 1e-24, sd / mean_acc.clamp_min(1e-24), torch.zeros_like(sd))
    kurt = torch.where(
        var > 1e-24,
        (m4_acc / max(n_acc, 1.0)) / var.pow(2).clamp_min(1e-48),
        torch.zeros_like(var),
    )
    rms = mean_acc.clamp_min(0.0).sqrt()
    top_norm_mean = top_vals.clamp_min(0.0).sqrt().mean(dim=1)
    top16_rms = torch.where(rms > 1e-24, top_norm_mean / rms.clamp_min(1e-24), torch.zeros_like(rms))

    if word_weight_cpu is not None and ecc_base_sum > 1e-24:
        ecc_base_mean = ecc_base_sum / float(V)
        ecc = torch.where(
            ecc_den > 1e-24,
            (ecc_num / ecc_den.clamp_min(1e-24)) / ecc_base_mean,
            torch.ones_like(ecc_den),
        )
    else:
        ecc = torch.ones(K, dtype=torch.float64, device=dev)

    return dict(
        kurtosis=kurt.cpu().numpy(),
        cv=cv.cpu().numpy(),
        top16_rms=top16_rms.cpu().numpy(),
        eccentricity=ecc.cpu().numpy(),
        mean=mean_acc.cpu().numpy(),
    )


# =============================================================================
# 5. Model Weight & Flow Bundle Extraction (Dynamic, Zero Hardcoded 2B Sizes!)
# =============================================================================
@torch.no_grad()
def extract_head_doors_and_mlps(
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Dynamically extract ALL Full-Attn & DeltaNet head doors (compact CPU float32),
    RoPE params, and exact downstream MLP `G_gate_dn` / `G_up_dn` Grams (streaming on `dev`
    so ZERO `(M, D)` MLP matrices accumulate in CPU RAM -> peak CPU RAM < 4 GB!).
    """
    cfg = text_model.config
    layer_types = getattr(cfg, "layer_types", None)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    n_layers = len(text_model.layers)
    D = int(getattr(cfg, "hidden_size", text_model.embed_tokens.weight.shape[1]))
    M_inter = int(text_model.layers[0].mlp.down_proj.weight.shape[1])
    gram_dev = dev if dev is not None else text_model.embed_tokens.weight.device

    # Extract exact RoPE inv_freq directly from text_model.rotary_emb when present!
    rope_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rope_inv_freq = text_model.rotary_emb.inv_freq.detach().cpu().double()
    else:
        rp = getattr(cfg, "rope_parameters", None) or {}
        rope_theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
        partial_factor = float(rp.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0)))
        hd_cfg = int(getattr(cfg, "head_dim", D // cfg.num_attention_heads))
        rot_d = int(hd_cfg * partial_factor)
        rope_inv_freq = compute_rope_inv_freq(hd_cfg, rot_d, rope_theta)

    all_doors: List[Dict[str, Any]] = []
    G_gate_dn: List[torch.Tensor] = [None] * n_layers  # type: ignore
    G_up_dn: List[torch.Tensor] = [None] * n_layers    # type: ignore

    # Pass A: Stream downstream MLP unit-row Grams in reverse order on `gram_dev` (zero CPU MLP bloat!)
    acc_g = torch.zeros((D, D), dtype=torch.float64, device=gram_dev)
    acc_u = torch.zeros((D, D), dtype=torch.float64, device=gram_dev)
    cnt_r = 0
    for r in range(n_layers - 1, -1, -1):
        blk = text_model.layers[r]
        gp = (1.0 + blk.post_attention_layernorm.weight.detach().to(device=gram_dev, dtype=torch.float64))
        wg = blk.mlp.gate_proj.weight.detach().to(device=gram_dev, dtype=torch.float64) * gp.unsqueeze(0)
        wu = blk.mlp.up_proj.weight.detach().to(device=gram_dev, dtype=torch.float64) * gp.unsqueeze(0)
        acc_g.add_(unit_row_gram(wg, D))
        acc_u.add_(unit_row_gram(wu, D))
        del wg, wu, gp
        cnt_r += 1
        G_gate_dn[r] = (acc_g / float(cnt_r)).to(dtype=torch.float32).cpu().clone()
        G_up_dn[r] = (acc_u / float(cnt_r)).to(dtype=torch.float32).cpu().clone()
    del acc_g, acc_u

    # Pass B: Extract compact float32 head doors on CPU (sharing identical views where exact!)
    for r, blk in enumerate(text_model.layers):
        in_ln_w = blk.input_layernorm.weight.detach().cpu().float()
        gi = 1.0 + in_ln_w

        if layer_types is not None and r < len(layer_types):
            is_full = str(layer_types[r]) == "full_attention"
        else:
            is_full = hasattr(blk, "self_attn") and blk.self_attn is not None

        if is_full:
            sa = blk.self_attn
            hd = int(sa.head_dim)
            q_w = sa.q_proj.weight.detach().cpu().float() * gi.unsqueeze(0)
            k_w = sa.k_proj.weight.detach().cpu().float() * gi.unsqueeze(0)
            v_w = sa.v_proj.weight.detach().cpu().float() * gi.unsqueeze(0)
            o_w = sa.o_proj.weight.detach().cpu().float()

            has_gate = int(q_w.shape[0]) == 2 * int(o_w.shape[1])
            H_q = int(o_w.shape[1]) // hd
            H_kv = int(k_w.shape[0]) // hd
            kv_group = max(1, H_q // H_kv)

            if has_gate:
                qg = q_w.view(H_q, 2, hd, D)
                Wq_all = qg[:, 0, :, :]
                Wgate_all = qg[:, 1, :, :]
            else:
                Wq_all = q_w.view(H_q, hd, D)
                Wgate_all = None

            Wk_all = k_w.view(H_kv, hd, D)
            Wv_all = v_w.view(H_kv, hd, D)
            Wo_all = o_w.view(D, H_q, hd)

            qn_w = (
                (1.0 + sa.q_norm.weight.detach().cpu().float())
                if (hasattr(sa, "q_norm") and sa.q_norm is not None)
                else None
            )
            kn_w = (
                (1.0 + sa.k_norm.weight.detach().cpu().float())
                if (hasattr(sa, "k_norm") and sa.k_norm is not None)
                else None
            )

            # Deduplicate shared KV slices on CPU (exact shared references, 0 extra RAM!)
            Wk_list = [Wk_all[kvh].contiguous().clone() for kvh in range(H_kv)]
            Wk_scaled = [
                (Wk_list[kvh] * kn_w.unsqueeze(1)).contiguous() if kn_w is not None else Wk_list[kvh]
                for kvh in range(H_kv)
            ]
            Wv_list = [Wv_all[kvh].contiguous().clone() for kvh in range(H_kv)]

            for h in range(H_q):
                kvh = h // kv_group
                Wq_h = Wq_all[h].contiguous().clone()
                Wq_sc = (Wq_h * qn_w.unsqueeze(1)).contiguous() if qn_w is not None else Wq_h
                Wo_h = Wo_all[:, h, :].contiguous().clone()
                all_doors.append(
                    dict(
                        rung=int(r),
                        kind="full_attn",
                        head=int(h),
                        id=f"L{r:02d}_FAh{h:02d}",
                        kv_group_idx=int(kvh),
                        head_k_dim=int(hd),
                        head_v_dim=int(hd),
                        Q_raw=Wq_h,
                        K_raw=Wk_list[kvh],
                        q_norm_scale=qn_w,
                        k_norm_scale=kn_w,
                        Q=Wq_sc,
                        K=Wk_scaled[kvh],
                        Q_signed=Wq_sc,
                        K_signed=Wk_scaled[kvh],
                        V=Wv_list[kvh],
                        V_signed=Wv_list[kvh],
                        V_dc=Wv_list[kvh],
                        gate=Wgate_all[h].contiguous().clone() if Wgate_all is not None else None,
                        beta=None,
                        alpha=None,
                        O=Wo_h,
                        A_log=None,
                        dt_bias=None,
                        conv_lag0_frac=1.0,
                        conv_com_q=0.0,
                        conv_com_k=0.0,
                        conv_com_v=0.0,
                        conv_com_mean=0.0,
                        inv_freq=rope_inv_freq,
                    )
                )
            del q_w, k_w, v_w, o_w, Wq_all, Wk_all, Wv_all, Wo_all, Wgate_all
        else:
            la = blk.linear_attn
            qkv_base = la.in_proj_qkv.weight.detach().cpu().float() * gi.unsqueeze(0)
            z_w = la.in_proj_z.weight.detach().cpu().float() * gi.unsqueeze(0)
            a_w = la.in_proj_a.weight.detach().cpu().float() * gi.unsqueeze(0)
            b_w = la.in_proj_b.weight.detach().cpu().float() * gi.unsqueeze(0)
            o_w = la.out_proj.weight.detach().cpu().float()

            k_dim = int(la.key_dim)
            v_dim = int(la.value_dim)
            H_v = int(la.num_v_heads)
            hk = int(la.head_k_dim)
            hv = int(la.head_v_dim)
            H_k = k_dim // hk
            kv_rep = max(1, H_v // H_k)

            if hasattr(la, "conv1d") and la.conv1d is not None:
                wc = la.conv1d.weight.detach().cpu().double()
                if wc.ndim == 3:
                    wc = wc[:, 0, :]  # (C, K)
                K_tap = int(wc.shape[1])
                ch_l2 = wc.norm(dim=-1).clamp_min(1e-12).float()
                tap_lag0 = wc[:, -1].float()
                tap_dc = wc.sum(dim=-1).float()
                qkv_l2 = qkv_base * ch_l2.unsqueeze(1)
                qkv_lag0 = qkv_base * tap_lag0.unsqueeze(1)
                qkv_dc = qkv_base * tap_dc.unsqueeze(1)

                # Exact lag-0..K-1 energy profile & temporal center-of-mass
                e_taps = wc.pow(2)
                tot_e = e_taps.sum(dim=-1).clamp_min(1e-24)
                lags_rev = torch.arange(K_tap - 1, -1, -1, dtype=torch.float64).unsqueeze(0)
                com_ch = (e_taps * lags_rev).sum(dim=-1) / tot_e
                lag0_ch = e_taps[:, -1] / tot_e
                cq_com, ck_com, cv_com = torch.split(com_ch, [k_dim, k_dim, v_dim], dim=0)
                cq_l0, ck_l0, cv_l0 = torch.split(lag0_ch, [k_dim, k_dim, v_dim], dim=0)
                conv_q_com = cq_com.view(H_k, hk).mean(dim=1)
                conv_k_com = ck_com.view(H_k, hk).mean(dim=1)
                conv_v_com = cv_com.view(H_v, hv).mean(dim=1)
                conv_q_l0 = cq_l0.view(H_k, hk).mean(dim=1)
                conv_k_l0 = ck_l0.view(H_k, hk).mean(dim=1)
                conv_v_l0 = cv_l0.view(H_v, hv).mean(dim=1)
            else:
                qkv_l2 = qkv_base
                qkv_lag0 = qkv_base
                qkv_dc = qkv_base
                conv_q_com = torch.zeros(H_k, dtype=torch.float64)
                conv_k_com = torch.zeros(H_k, dtype=torch.float64)
                conv_v_com = torch.zeros(H_v, dtype=torch.float64)
                conv_q_l0 = torch.ones(H_k, dtype=torch.float64)
                conv_k_l0 = torch.ones(H_k, dtype=torch.float64)
                conv_v_l0 = torch.ones(H_v, dtype=torch.float64)

            Wq_l2, Wk_l2, Wv_l2 = torch.split(qkv_l2, [k_dim, k_dim, v_dim], dim=0)
            Wq_s, Wk_s, Wv_s = torch.split(qkv_lag0, [k_dim, k_dim, v_dim], dim=0)
            _, _, Wv_dc = torch.split(qkv_dc, [k_dim, k_dim, v_dim], dim=0)

            Wq_l2 = Wq_l2.view(H_k, hk, D)
            Wk_l2 = Wk_l2.view(H_k, hk, D)
            Wv_l2 = Wv_l2.view(H_v, hv, D)
            Wq_s = Wq_s.view(H_k, hk, D)
            Wk_s = Wk_s.view(H_k, hk, D)
            Wv_s = Wv_s.view(H_v, hv, D)
            Wv_dc = Wv_dc.view(H_v, hv, D)
            Wz_all = z_w.view(H_v, hv, D)
            Wo_all = o_w.view(D, H_v, hv)

            # Standard (non-zero-centered) scale for Qwen3_5RMSNormGated `la.norm`!
            if hasattr(la, "norm") and la.norm is not None and hasattr(la.norm, "weight"):
                nw = la.norm.weight.detach().cpu().float()
                if nw.numel() == hv:
                    Wo_all = Wo_all * nw.view(1, 1, hv)
                elif nw.numel() == H_v * hv:
                    Wo_all = Wo_all * nw.view(1, H_v, hv)

            A_log_t = la.A_log.detach().cpu().double()
            dt_bias_t = la.dt_bias.detach().cpu().double()

            # Deduplicate shared K/Q slices across kv_rep heads on CPU!
            Wq_l2_u = [Wq_l2[kh].contiguous().clone() for kh in range(H_k)]
            Wk_l2_u = [Wk_l2[kh].contiguous().clone() for kh in range(H_k)]
            Wq_s_u = [Wq_s[kh].contiguous().clone() for kh in range(H_k)]
            Wk_s_u = [Wk_s[kh].contiguous().clone() for kh in range(H_k)]

            for h in range(H_v):
                kh = h // kv_rep
                c_l0 = float((conv_q_l0[kh] + conv_k_l0[kh] + conv_v_l0[h]).item() / 3.0)
                c_q = float(conv_q_com[kh].item())
                c_k = float(conv_k_com[kh].item())
                c_v = float(conv_v_com[h].item())
                all_doors.append(
                    dict(
                        rung=int(r),
                        kind="deltanet",
                        head=int(h),
                        id=f"L{r:02d}_DNh{h:02d}",
                        kv_group_idx=int(kh),
                        head_k_dim=int(hk),
                        head_v_dim=int(hv),
                        Q_raw=None,
                        K_raw=None,
                        q_norm_scale=None,
                        k_norm_scale=None,
                        Q=Wq_l2_u[kh],
                        K=Wk_l2_u[kh],
                        Q_signed=Wq_s_u[kh],
                        K_signed=Wk_s_u[kh],
                        V=Wv_l2[h].contiguous().clone(),
                        V_signed=Wv_s[h].contiguous().clone(),
                        V_dc=Wv_dc[h].contiguous().clone(),
                        gate=Wz_all[h].contiguous().clone(),
                        beta=b_w[h : h + 1, :].contiguous().clone(),
                        alpha=a_w[h : h + 1, :].contiguous().clone(),
                        O=Wo_all[:, h, :].contiguous().clone(),
                        A_log=float(A_log_t[h].item()),
                        dt_bias=float(dt_bias_t[h].item()),
                        conv_lag0_frac=c_l0,
                        conv_com_q=c_q,
                        conv_com_k=c_k,
                        conv_com_v=c_v,
                        conv_com_mean=(c_q + c_k + c_v) / 3.0,
                        inv_freq=None,
                    )
                )
            del qkv_base, qkv_l2, qkv_lag0, qkv_dc, z_w, a_w, b_w, o_w, Wq_l2, Wk_l2, Wv_l2, Wq_s, Wk_s, Wv_s, Wv_dc, Wz_all, Wo_all

    final_gamma = 1.0 + text_model.norm.weight.detach().cpu().double()
    W_emb = text_model.embed_tokens.weight.detach().cpu().clone()
    if lm_head.weight.data_ptr() == text_model.embed_tokens.weight.data_ptr():
        W_lm = W_emb
    else:
        W_lm = lm_head.weight.detach().cpu().clone()

    return dict(
        head_doors=all_doors,
        mlp_blocks=None,
        G_gate_dn=G_gate_dn,
        G_up_dn=G_up_dn,
        W_emb=W_emb,
        W_lm=W_lm,
        final_gamma=final_gamma,
        rms_eps=rms_eps,
        n_layers=n_layers,
        n_heads=len(all_doors),
        hidden_size=D,
        intermediate_size=M_inter,
        vocab_size=int(W_emb.shape[0]),
    )


def assemble_prelocked_head_coords(
    feats: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Assemble strictly pre-locked (`+1 / -1`, ZERO fitting!) pure-weight head coordinates & unsupervised axes.

    Shared identically by full compilation (`compute_bookmark_head_geometry`) and fast local
    recombination (`--recombine_from_pt`) so both produce 100% bit-for-bit identical tensors!
    """
    first_t = next(iter(feats.values()))
    H_tot = int(first_t.numel())
    feat_np = {k: v.detach().cpu().float().numpy().reshape(H_tot) for k, v in feats.items()}
    mesh_coords_np: Dict[str, np.ndarray] = {}

    for cname, sign_dict in HEAD_ROLE_PRELOCKED_SIGNS.items():
        acc = np.zeros(H_tot, dtype=np.float64)
        n_used = 0
        for fk, sgn in sign_dict.items():
            if fk in feat_np:
                z = rank_standardize(feat_np[fk])
                if float(np.std(z)) > 1e-8:
                    acc += float(sgn) * z
                    n_used += 1
        if n_used > 0:
            acc /= float(n_used)
        mesh_coords_np[cname] = acc.astype(np.float32)

    # Exact alias for downstream consumers expecting `head_enc_memory_axis`
    mesh_coords_np["head_enc_memory_axis"] = mesh_coords_np["head_cloud_memory_axis"].copy()

    # Exact parameter-free natural contrast coordinates (equal unit difference of rank-standardized coords)
    z_enc = rank_standardize(mesh_coords_np["head_cloud_memory_axis"])
    z_open = rank_standardize(mesh_coords_np["head_open_copy_axis"])
    z_ph = rank_standardize(mesh_coords_np["head_placeholder_axis"])
    z_ctrl = rank_standardize(mesh_coords_np["head_control_bus_axis"])

    mesh_coords_np["head_enc_minus_open_axis"] = (z_enc - z_open).astype(np.float32)
    mesh_coords_np["head_enc_minus_reas_axis"] = (z_enc - z_ctrl).astype(np.float32)
    mesh_coords_np["head_enc_minus_placeholder_axis"] = (z_enc - z_ph).astype(np.float32)

    mesh_coords_t = {k: torch.from_numpy(v.copy()) for k, v in mesh_coords_np.items()}

    # Primary pre-locked Stage-2 contract keys matching `grade_readonly_ruler.py` (`+1.0` polarity!)
    coords_t = dict(
        enc_vs_open_score=mesh_coords_t["head_enc_minus_open_axis"].clone(),
        enc_vs_reas_score=mesh_coords_t["head_enc_minus_reas_axis"].clone(),
        enc_vs_placeholder_score=mesh_coords_t["head_enc_minus_placeholder_axis"].clone(),
        cloud_memory_score=mesh_coords_t["head_cloud_memory_axis"].clone(),
        open_copy_score=mesh_coords_t["head_open_copy_axis"].clone(),
        placeholder_score=mesh_coords_t["head_placeholder_axis"].clone(),
        punct_bookmark_score=mesh_coords_t["head_punct_bookmark_axis"].clone(),
        entity_bookmark_score=mesh_coords_t["head_entity_bookmark_axis"].clone(),
        self_anchor_score=mesh_coords_t["head_self_anchor_axis"].clone(),
        control_bus_score=mesh_coords_t["head_control_bus_axis"].clone(),
    )

    # Unsupervised global PCA + Fiedler + Canonical Dual Axis (zero labels!)
    Z_cols: List[np.ndarray] = []
    for k in sorted(feat_np.keys()):
        if k == "is_full_attn":
            continue
        col = rank_standardize(feat_np[k])
        if float(np.std(col)) > 1e-8:
            Z_cols.append(col)

    unsup_axes: Dict[str, torch.Tensor] = {}
    canon_acc = np.zeros(H_tot, dtype=np.float64)
    n_c = 0
    for fk, sgn in CANONICAL_DUAL_SIGNS.items():
        if fk in feat_np:
            z = rank_standardize(feat_np[fk])
            if float(np.std(z)) > 1e-8:
                canon_acc += float(sgn) * z
                n_c += 1
    if n_c > 0:
        unsup_axes["canonical_dual_axis"] = torch.from_numpy((canon_acc / float(n_c)).astype(np.float32))

    if Z_cols:
        Z = np.stack(Z_cols, axis=1)  # (H_tot, P)
        Gp = (Z.T @ Z) / float(max(1, H_tot))
        Gp = 0.5 * (Gp + Gp.T)
        ev_p, evec_p = np.linalg.eigh(Gp)
        ord_p = np.argsort(-ev_p)
        for j in range(min(3, len(Z_cols))):
            vj = canonicalize_eigenvector_sign(evec_p[:, ord_p[j]].copy())
            unsup_axes[f"unsupervised_pc{j + 1}"] = torch.from_numpy((Z @ vj).astype(np.float32))
        if 3 <= H_tot <= 2048:
            Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
            S_cos = Zn @ Zn.T
            fc = compute_spectral_coords(S_cos, n_coords=2)
            unsup_axes["unsupervised_fiedler"] = torch.from_numpy(fc[:, 0].copy())

    return coords_t, mesh_coords_t, unsup_axes


def _write_bookmark_summary_json(res: Dict[str, Any], out_json: str) -> Dict[str, Any]:
    top_heads_by_role: Dict[str, List[Dict[str, Any]]] = {}
    for cname, cvec in res["mesh_coords"].items():
        arr = cvec.numpy()
        order = np.argsort(-arr)[:5]
        top_heads_by_role[cname] = [
            dict(
                rank=int(rk + 1),
                global_idx=int(idx),
                id=res["head_meta"][int(idx)]["id"],
                rung=res["head_meta"][int(idx)]["rung"],
                kind=res["head_meta"][int(idx)]["kind"],
                score=round(float(arr[int(idx)]), 4),
            )
            for rk, idx in enumerate(order)
        ]

    feat_summary: Dict[str, Dict[str, float]] = {}
    for k, v in res["features"].items():
        a = v.numpy().astype(np.float64)
        feat_summary[k] = dict(
            min=round(float(np.min(a)), 5),
            median=round(float(np.median(a)), 5),
            mean=round(float(np.mean(a)), 5),
            max=round(float(np.max(a)), 5),
            std=round(float(np.std(a)), 5),
        )

    summary = dict(
        meta=res["meta"],
        top_heads_by_role=top_heads_by_role,
        feature_summary=feat_summary,
        prelocked_signs=res["prelocked_signs"],
    )
    atomic_json_save(summary, out_json)
    return summary


def _pick_key(d: Dict[str, Any], candidates: Sequence[str]) -> Optional[Any]:
    for k in candidates:
        if k in d and d[k] is not None:
            return d[k]
    return None


def normalize_flow_bundle(
    flow_input: Any,
    n_layers: int,
    hidden_size: int,
    G_embed: Optional[torch.Tensor] = None,
    G_exit: Optional[torch.Tensor] = None,
    mu_0: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Load or normalize `@flow-geometer`'s pure-weight highway flow bundle into uniform per-layer lists.

    Supports:
      - Real `highway_flow.py` (`flow_v1`) directory containing `flow_meta.pt`,
        `layer_{r:02d}_ellipsoids.pt`, and `layer_{r:02d}_transport.pt` (loaded via
        `highway_flow.load_flow_layer`, keeping CPU RAM compact in float32 until per-layer use!).
      - Legacy per-layer shards (`layer_00.pt` / `flow_00.pt`) or consolidated `.pt` file.
      - In-memory dict (for `--local_sym_test` and Python API calls).
      - `None` (clean isotropic/embed-to-exit pure-static fallback).
    """
    D = int(hidden_size)
    eye_d = torch.eye(D, dtype=torch.float64)
    zero_d = torch.zeros(D, dtype=torch.float64)
    default_sigma = G_embed.double().clone() if G_embed is not None else eye_d.clone()
    default_omega = G_exit.double().clone() if G_exit is not None else eye_d.clone()
    default_mu = mu_0.double().clone() if mu_0 is not None else zero_d.clone()

    raw_layers: List[Dict[str, Any]] = [{} for _ in range(n_layers)]
    flow_g_exit: Optional[torch.Tensor] = None
    loaded_from_flow_v1 = False

    if isinstance(flow_input, (str, Path)):
        p = Path(flow_input)
        loaded_any = False
        if p.is_dir():
            if (p / "layer_00_ellipsoids.pt").is_file():
                try:
                    from weight_calculus.highway_flow import load_flow_layer, unpack_sym_triu
                except ImportError:
                    from highway_flow import load_flow_layer, unpack_sym_triu  # type: ignore

                loaded_from_flow_v1 = True
                loaded_any = True
                meta_p = p / "flow_meta.pt"
                if meta_p.is_file():
                    fmeta = safe_torch_load(str(meta_p), map_location="cpu")
                    if "G_exit_triu" in fmeta:
                        flow_g_exit = unpack_sym_triu(
                            fmeta["G_exit_triu"], d=D, dtype=torch.float64, device=torch.device("cpu")
                        )
                    elif "G_exit" in fmeta:
                        flow_g_exit = fmeta["G_exit"].detach().cpu().double()

                for r in range(n_layers):
                    ld = load_flow_layer(str(p), r, device=torch.device("cpu"), dtype=torch.float32)
                    # Keep only needed compact float32 tensors per layer to keep CPU RAM < 3 GB!
                    keep_keys = (
                        "mu_r", "Sigma_r", "Omega_r", "Omega_gate_r", "Omega_attn_r",
                        "T_0_to_r", "J_attn_r", "J_mlp_r",
                        "head_cross_word_frac", "head_lag_pi", "head_write_rms", "head_gate_mean",
                    )
                    raw_layers[r] = {k: ld[k] for k in keep_keys if k in ld}
                    del ld
            else:
                found_per_layer = False
                for r in range(n_layers):
                    for pat in (
                        f"layer_{r:02d}.pt",
                        f"layer_{r:03d}.pt",
                        f"flow_layer_{r:02d}.pt",
                        f"flow_{r:02d}.pt",
                        f"rung_{r:02d}.pt",
                    ):
                        cand = p / pat
                        if cand.is_file():
                            raw_layers[r] = safe_torch_load(str(cand), map_location="cpu")
                            found_per_layer = True
                            loaded_any = True
                            break
                if not found_per_layer:
                    for name in ("flow_v1.pt", "highway_flow.pt", "flow_tensors.pt", "flow.pt"):
                        cand = p / name
                        if cand.is_file():
                            flow_input = safe_torch_load(str(cand), map_location="cpu")
                            loaded_any = True
                            break
        elif p.is_file():
            flow_input = safe_torch_load(str(p), map_location="cpu")
            loaded_any = True

        if not loaded_any:
            raise FileNotFoundError(
                f"flow_dir/path '{flow_input}' was provided, but no flow_v1 shards "
                f"(layer_00_ellipsoids.pt + layer_00_transport.pt) or .pt bundle were found!"
            )

    if isinstance(flow_input, dict):
        if "G_exit" in flow_input and flow_input["G_exit"] is not None:
            flow_g_exit = flow_input["G_exit"].detach().cpu().double()
        if "layers" in flow_input and isinstance(flow_input["layers"], (list, tuple)):
            for r in range(min(n_layers, len(flow_input["layers"]))):
                if isinstance(flow_input["layers"][r], dict):
                    raw_layers[r] = flow_input["layers"][r]
        else:
            for key, val in flow_input.items():
                if isinstance(val, (list, tuple)) and len(val) >= n_layers:
                    for r in range(n_layers):
                        raw_layers[r][key] = val[r]
                elif isinstance(val, torch.Tensor) and val.ndim >= 2 and int(val.shape[0]) >= n_layers:
                    for r in range(n_layers):
                        raw_layers[r][key] = val[r]

    mu_list: List[torch.Tensor] = []
    sigma_list: List[torch.Tensor] = []
    omega_list: List[torch.Tensor] = []
    omega_gate_list: List[torch.Tensor] = []
    omega_attn_list: List[torch.Tensor] = []
    T_0r_list: List[torch.Tensor] = []
    J_attn_list: List[Optional[torch.Tensor]] = []
    J_mlp_list: List[Optional[torch.Tensor]] = []
    head_flow_extras: List[Dict[str, torch.Tensor]] = []

    store_dtype = torch.float32 if loaded_from_flow_v1 else torch.float64

    for r in range(n_layers):
        ld = raw_layers[r] if isinstance(raw_layers[r], dict) else {}
        mu_t = _pick_key(ld, ("mu", "mu_r", "mu_in", "mu_pre_attn"))
        sig_t = _pick_key(ld, ("Sigma", "Sigma_r", "Sigma_in", "Sigma_pre_attn", "sigma", "sigma_r"))
        om_t = _pick_key(ld, ("Omega", "Omega_r", "Omega_out", "Omega_next", "omega", "omega_r"))
        omg_t = _pick_key(ld, ("Omega_gate", "Omega_gate_r", "omega_gate", "omega_gate_r"))
        oma_t = _pick_key(ld, ("Omega_attn", "Omega_attn_r", "omega_attn", "omega_attn_r"))
        T_t = _pick_key(ld, ("T_0_to_r", "T_0r", "T_cum", "T_pullback"))
        Ja_t = _pick_key(ld, ("J_attn", "J_attn_r"))
        Jm_t = _pick_key(ld, ("J_mlp", "J_mlp_r"))

        mu_list.append(mu_t.detach().cpu().to(store_dtype).reshape(D) if mu_t is not None else default_mu.to(store_dtype).clone())
        if sig_t is not None:
            s64 = sig_t.detach().cpu().to(store_dtype).reshape(D, D)
            sigma_list.append(0.5 * (s64 + s64.T))
        else:
            sigma_list.append(default_sigma.to(store_dtype).clone())

        if om_t is not None:
            o64 = om_t.detach().cpu().to(store_dtype).reshape(D, D)
            omega_list.append(0.5 * (o64 + o64.T))
        else:
            omega_list.append(default_omega.to(store_dtype).clone())

        if omg_t is not None:
            og64 = omg_t.detach().cpu().to(store_dtype).reshape(D, D)
            omega_gate_list.append(0.5 * (og64 + og64.T))
        else:
            omega_gate_list.append(omega_list[-1].clone())

        if oma_t is not None:
            oa64 = oma_t.detach().cpu().to(store_dtype).reshape(D, D)
            omega_attn_list.append(0.5 * (oa64 + oa64.T))
        else:
            omega_attn_list.append(omega_list[-1].clone())

        T_0r_list.append(T_t.detach().cpu().to(store_dtype).reshape(D, D) if T_t is not None else eye_d.to(store_dtype).clone())
        J_attn_list.append(Ja_t.detach().cpu().to(store_dtype).reshape(D, D) if Ja_t is not None else None)
        J_mlp_list.append(Jm_t.detach().cpu().to(store_dtype).reshape(D, D) if Jm_t is not None else None)

        extras_r: Dict[str, torch.Tensor] = {}
        for ek in ("head_cross_word_frac", "head_lag_pi", "head_write_rms", "head_gate_mean"):
            if ek in ld and ld[ek] is not None:
                extras_r[ek] = ld[ek].detach().cpu().float()
        head_flow_extras.append(extras_r)

    # Build backward-from-exit transport T_{r->L} cleanly from (I + J_mlp_k)(I + J_attn_k) if available,
    # normalized by Frobenius RMS scale so deep products never overflow/underflow (100% Q-equivariant!).
    T_rL_list: List[torch.Tensor] = [eye_d.to(store_dtype).clone() for _ in range(n_layers)]
    has_jacobians = all((J_mlp_list[r] is not None) for r in range(n_layers))
    if has_jacobians:
        acc = eye_d.clone()
        for r in range(n_layers - 1, -1, -1):
            step_mlp = eye_d + J_mlp_list[r].double()  # type: ignore
            T_rL_r = acc @ step_mlp
            rms_s = math.sqrt(max(1e-24, float(T_rL_r.pow(2).sum().item()) / float(D)))
            T_rL_norm = T_rL_r / rms_s
            T_rL_list[r] = T_rL_norm.to(store_dtype)
            if J_attn_list[r] is not None:
                acc = T_rL_norm @ (eye_d + J_attn_list[r].double())  # type: ignore
                rms_a = math.sqrt(max(1e-24, float(acc.pow(2).sum().item()) / float(D)))
                acc = acc / rms_a
            else:
                acc = T_rL_norm

    return dict(
        mu=mu_list,
        Sigma=sigma_list,
        Omega=omega_list,
        Omega_gate=omega_gate_list,
        Omega_attn=omega_attn_list,
        T_0_to_r=T_0r_list,
        T_r_to_L=T_rL_list,
        J_attn=J_attn_list,
        J_mlp=J_mlp_list,
        G_exit_flow=flow_g_exit,
        head_flow_extras=head_flow_extras,
        loaded_from_flow_v1=loaded_from_flow_v1,
    )


class _FlowStreamAdapter:
    """Bounded-RAM 1-layer-at-a-time streaming adapter for `flow_v1` shards OR in-memory flow dicts.

    For `flow_v1` directories (`layer_XX_ellipsoids.pt` + `layer_XX_transport.pt`):
      - Never unpacks all 24 layers simultaneously! Peak RAM for flow shards < 0.7 GB.
      - Precomputes `T_r_to_L[r]` (float32 CPU, ~384 MiB for 24x2048x2048) in one backward pass
        streaming 1 `layer_XX_transport.pt` shard at a time.
      - Streams `layer_r` and `layer_{r+1}` with a 2-slot LRU cache so each file is read ONCE in Blocks 1–3.
    """

    def __init__(
        self,
        flow_input: Any,
        n_layers: int,
        hidden_size: int,
        G_embed: torch.Tensor,
        G_exit: torch.Tensor,
        mu_0: torch.Tensor,
    ) -> None:
        self.n_layers = int(n_layers)
        self.D = int(hidden_size)
        self.loaded_from_flow_v1 = False
        self.G_exit_flow: Optional[torch.Tensor] = None
        self._flow_v1_dir: Optional[Path] = None
        self._mem_bundle: Optional[Dict[str, Any]] = None
        self._cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self.T_r_to_L: List[torch.Tensor] = [torch.eye(self.D, dtype=torch.float32) for _ in range(self.n_layers)]

        if isinstance(flow_input, (str, Path)):
            p = Path(flow_input)
            if p.is_dir() and (p / "layer_00_ellipsoids.pt").is_file():
                try:
                    from weight_calculus.highway_flow import unpack_sym_triu
                except ImportError:
                    from highway_flow import unpack_sym_triu  # type: ignore

                self._unpack_triu = unpack_sym_triu
                self._flow_v1_dir = p
                self.loaded_from_flow_v1 = True

                meta_p = p / "flow_meta.pt"
                if meta_p.is_file():
                    fmeta = safe_torch_load(str(meta_p), map_location="cpu")
                    if "G_exit_triu" in fmeta:
                        self.G_exit_flow = unpack_sym_triu(
                            fmeta["G_exit_triu"], d=self.D, dtype=torch.float64, device=torch.device("cpu")
                        )
                    elif "G_exit" in fmeta:
                        self.G_exit_flow = fmeta["G_exit"].detach().cpu().double()
                    del fmeta

                # Stream 1 transport shard at a time backwards to build scale-normalized T_{r->L}
                eye_d = torch.eye(self.D, dtype=torch.float64)
                acc = eye_d.clone()
                for r in range(self.n_layers - 1, -1, -1):
                    trn = safe_torch_load(str(p / f"layer_{r:02d}_transport.pt"), map_location="cpu")
                    Jm = trn.get("J_mlp_r")
                    Ja = trn.get("J_attn_r")
                    if Jm is not None:
                        step_mlp = eye_d + Jm.double()
                        T_rL_r = acc @ step_mlp
                        rms_s = math.sqrt(max(1e-24, float(T_rL_r.pow(2).sum().item()) / float(self.D)))
                        T_rL_norm = T_rL_r / rms_s
                        self.T_r_to_L[r] = T_rL_norm.to(dtype=torch.float32).clone()
                        if Ja is not None:
                            acc = T_rL_norm @ (eye_d + Ja.double())
                            rms_a = math.sqrt(max(1e-24, float(acc.pow(2).sum().item()) / float(self.D)))
                            acc = acc / rms_a
                        else:
                            acc = T_rL_norm
                    del trn
                return

        # Fallback to standard normalize_flow_bundle (handles in-memory dicts, legacy .pt, None, & fail-loud!)
        self._mem_bundle = normalize_flow_bundle(
            flow_input=flow_input,
            n_layers=n_layers,
            hidden_size=hidden_size,
            G_embed=G_embed,
            G_exit=G_exit,
            mu_0=mu_0,
        )
        self.loaded_from_flow_v1 = bool(self._mem_bundle.get("loaded_from_flow_v1", False))
        self.G_exit_flow = self._mem_bundle.get("G_exit_flow")
        self.T_r_to_L = self._mem_bundle["T_r_to_L"]

    def get_layer(self, r: int) -> Dict[str, torch.Tensor]:
        if self._flow_v1_dir is None:
            mb = self._mem_bundle
            assert mb is not None
            return dict(
                mu=mb["mu"][r],
                Sigma=mb["Sigma"][r],
                Omega=mb["Omega"][r],
                Omega_gate=mb["Omega_gate"][r],
                Omega_attn=mb["Omega_attn"][r],
                T_0_to_r=mb["T_0_to_r"][r],
            )
        if r in self._cache:
            return self._cache[r]
        # Keep cache size <= 2 layers at any moment
        for old_k in list(self._cache.keys()):
            if old_k < r:
                del self._cache[old_k]

        ell = safe_torch_load(str(self._flow_v1_dir / f"layer_{r:02d}_ellipsoids.pt"), map_location="cpu")
        trn = safe_torch_load(str(self._flow_v1_dir / f"layer_{r:02d}_transport.pt"), map_location="cpu")
        cpu = torch.device("cpu")
        rec = dict(
            mu=ell["mu_r"].to(dtype=torch.float32).clone(),
            Sigma=self._unpack_triu(ell["Sigma_r_triu"], d=self.D, dtype=torch.float32, device=cpu),
            Omega=self._unpack_triu(ell["Omega_r_triu"], d=self.D, dtype=torch.float32, device=cpu),
            Omega_gate=self._unpack_triu(ell["Omega_gate_r_triu"], d=self.D, dtype=torch.float32, device=cpu),
            Omega_attn=self._unpack_triu(ell["Omega_attn_r_triu"], d=self.D, dtype=torch.float32, device=cpu),
            T_0_to_r=trn["T_0_to_r"].to(dtype=torch.float32).clone(),
        )
        del ell, trn
        self._cache[r] = rec
        return rec

    def get_sigma(self, r: int) -> torch.Tensor:
        if self._flow_v1_dir is None:
            assert self._mem_bundle is not None
            return self._mem_bundle["Sigma"][r]
        ell = safe_torch_load(str(self._flow_v1_dir / f"layer_{r:02d}_ellipsoids.pt"), map_location="cpu")
        sig = self._unpack_triu(ell["Sigma_r_triu"], d=self.D, dtype=torch.float32, device=torch.device("cpu"))
        del ell
        return sig

    def clear_cache(self) -> None:
        self._cache.clear()


# =============================================================================
# 6. Core Pure-Weight Bookmark Geometry Engine (ALL 4 Physical Blocks)
# =============================================================================
@torch.no_grad()
def compute_bookmark_head_geometry(
    head_doors: List[Dict[str, Any]],
    mlp_blocks: Optional[List[Dict[str, torch.Tensor]]],
    W_emb_cpu: torch.Tensor,
    W_lm_cpu: torch.Tensor,
    final_gamma: torch.Tensor,
    flow_bundle: Optional[Any],
    dev: torch.device,
    rms_eps: float = 1e-6,
    vocab_chunk: int = 16384,
    G_gate_dn_precomp: Optional[List[torch.Tensor]] = None,
    G_up_dn_precomp: Optional[List[torch.Tensor]] = None,
    n_layers_override: Optional[int] = None,
    hidden_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute ALL Principle-2 pure-weight head invariants, highway-weighted H2H bridges,
    and pre-locked (`+1/-1`, zero fitting!) head role coordinates in bounded RAM (`< 4.5 GB`).
    """
    t0 = time.perf_counter()
    H_tot = len(head_doors)
    if mlp_blocks is not None and len(mlp_blocks) > 0:
        n_layers = len(mlp_blocks)
        D = int(mlp_blocks[0]["W_down"].shape[0])
    else:
        assert n_layers_override is not None and hidden_size_override is not None
        n_layers = int(n_layers_override)
        D = int(hidden_size_override)
    V = int(W_emb_cpu.shape[0])

    # 1. Exact vocabulary moments & Q-invariant tail eccentricity (zero text!)
    vmom = compute_chunked_vocab_moments(
        W_emb=W_emb_cpu,
        W_lm=W_lm_cpu,
        final_gamma=final_gamma,
        dev=dev,
        chunk=vocab_chunk,
    )
    mu_0 = vmom["mu_0"]
    Sigma_0 = vmom["Sigma_0"].to(device=dev)
    G_embed = vmom["G_embed"].to(device=dev)
    G_exit = vmom["G_exit"].to(device=dev)
    G_emb_unc = vmom["G_embed_unc"].to(device=dev)
    G_exit_unc = vmom["G_exit_unc"].to(device=dev)
    M_EU_direct = vmom["M_EU_direct"].to(device=dev)
    r_dict_cpu = vmom["r_dict"]

    # 2. Bounded-RAM streaming flow adapter (loads 1 layer at a time for flow_v1!)
    flow_stream = _FlowStreamAdapter(
        flow_input=flow_bundle,
        n_layers=n_layers,
        hidden_size=D,
        G_embed=vmom["G_embed"],
        G_exit=vmom["G_exit"],
        mu_0=mu_0,
    )

    # 3. Causal downstream MLP Gate & Up unit-row Grams (precomputed on dev OR from mlp_blocks)
    if G_gate_dn_precomp is not None and G_up_dn_precomp is not None:
        G_gate_dn_cpu = G_gate_dn_precomp
        G_up_dn_cpu = G_up_dn_precomp
    else:
        assert mlp_blocks is not None
        G_gate_dn_cpu = [None] * n_layers  # type: ignore
        G_up_dn_cpu = [None] * n_layers    # type: ignore
        acc_g = torch.zeros((D, D), dtype=torch.float64, device=dev)
        acc_u = torch.zeros((D, D), dtype=torch.float64, device=dev)
        cnt_r = 0
        for r in range(n_layers - 1, -1, -1):
            acc_g.add_(unit_row_gram(mlp_blocks[r]["W_gate_folded"].to(dev), D))
            acc_u.add_(unit_row_gram(mlp_blocks[r]["W_up_folded"].to(dev), D))
            cnt_r += 1
            G_gate_dn_cpu[r] = (acc_g / float(cnt_r)).cpu().clone()
            G_up_dn_cpu[r] = (acc_u / float(cnt_r)).cpu().clone()
        del acc_g, acc_u

    gh_nodes, gh_weights = gauss_hermite_std_normal(15, device=dev)

    # 5. Allocate per-head feature arrays
    n_lags = len(EXACT_LAGS)
    lag_frob_mat = torch.zeros((H_tot, n_lags), dtype=torch.float32)
    lag_trace_mat = torch.zeros((H_tot, n_lags), dtype=torch.float32)

    feat_names = (
        # Block 1: RoPE lags & DeltaNet timescales
        "self_anchor_ratio",
        "self_share",
        "long_range_persist",
        "rope_trace_lag0",
        "rope_trace_long",
        "rope_trace_self_minus_long",
        "qk_self_align_sigma",
        "effective_memory_retention",
        "dn_alpha_bar",
        "dn_alpha_std",
        "dn_log_half_life",
        "dn_beta_bar",
        "dn_beta_std",
        "conv_lag0_frac",
        "conv_com_mean",
        "conv_com_k",
        "conv_com_v",
        "rope_pass_energy_frac",
        "is_full_attn",
        # Block 2: Highway-metric Copy Identity vs Associative Transform
        "ov_copy_id_sigma",
        "ov_copy_id_sigma_dc",
        "ov_copy_id_flat",
        "vocab_copy_diag_direct",
        "vocab_copy_diag_transport",
        "vocab_copy_diag_dc",
        "o_live_exit_align",
        "o_flat_exit_align",
        "o_exit_erank",
        "o_live_write_erank",
        "o_flat_write_erank",
        "o_exit_kurtosis",
        "o_exit_cv",
        "o_exit_top16_rms",
        "o_omega_total_align",
        "o_omega_gate_align",
        "o_omega_attn_align",
        "o_exit_minus_attn_demand",
        "o_gate_dn_align_metric",
        "o_up_dn_align_metric",
        "o_vs_gate_up_asym_metric",
        "v_embed_align_transport",
        # Block 3: Backward-pulled Dictionary Key & Query Selectivity
        "k_dict_kurtosis",
        "k_dict_cv",
        "k_dict_top16_rms",
        "k_dict_eccentricity",
        "k_dict_erank",
        "k_dc_frac",
        "q_dict_kurtosis",
        "q_dict_cv",
        "q_dict_top16_rms",
        "q_dict_eccentricity",
        "q_dict_erank",
        "q_dc_frac",
        "k_over_q_dict_cv",
        "k_over_q_dict_kurtosis",
        "k_minus_q_dict_eccentricity",
        "k_minus_q_dc_frac",
        "k_direct_dict_eccentricity",
        "k_direct_dict_cv",
        "mean_q_key_dict_kurtosis",
        "mean_q_key_dict_top16_rms",
        "mean_q_key_dict_eccentricity",
        "dn_beta_dict_eccentricity",
        "dn_beta_dict_kurtosis",
        "write_key_dict_eccentricity",
        # Block 4: Highway-weighted H2H Control-Bus & Bookmark Bridges
        "h2h_ctrl_out_metric",
        "h2h_ctrl_in_metric",
        "h2h_to_qk_out_metric",
        "h2h_to_q_out_metric",
        "h2h_to_k_out_metric",
        "h2h_to_v_out_metric",
        "h2h_to_gate_out_metric",
        "h2h_out_mean_metric",
        "h2h_in_mean_metric",
        "h2h_out_minus_in_metric",
        "h2h_ctrl_out_flat",
    )
    feats: Dict[str, torch.Tensor] = {k: torch.zeros(H_tot, dtype=torch.float32) for k in feat_names}

    # Keep normalized compact CPU output operators for Block 4 H2H (float32 when large, float64 for small tests!)
    o_store_dtype = torch.float64 if (D <= 128) else torch.float32
    O_live_unit_cpu: List[torch.Tensor] = [None] * H_tot  # type: ignore
    O_flat_unit_cpu: List[torch.Tensor] = [None] * H_tot  # type: ignore
    rungs_list: List[int] = [int(hd["rung"]) for hd in head_doors]
    deff_layer: List[float] = [float(D)] * n_layers

    # Group heads by layer for clean 1-layer-at-a-time streaming
    layer_to_head_idxs: List[List[int]] = [[] for _ in range(n_layers)]
    for i, hd in enumerate(head_doors):
        layer_to_head_idxs[int(hd["rung"])].append(i)

    # 6. Streaming Layer-by-Layer Exact Geometry (Blocks 1, 2, 3 — ONLY 1 layer unpacked at a time!)
    for r in range(n_layers):
        h_idxs = layer_to_head_idxs[r]
        if not h_idxs:
            continue

        fl_r = flow_stream.get_layer(r)
        mu_r = fl_r["mu"].to(device=dev, dtype=torch.float64)
        Sig_raw = fl_r["Sigma"].to(device=dev, dtype=torch.float64)
        Sig_sqrt, ev = sym_matrix_sqrt_psd(Sig_raw)
        Sig_r = 0.5 * ((Sig_sqrt @ Sig_sqrt) + (Sig_sqrt @ Sig_sqrt).T)
        del Sig_raw

        tr1 = float(ev.sum().item())
        tr2 = float(ev.pow(2).sum().item())
        deff_layer[r] = (tr1 * tr1 / tr2) if tr2 > 1e-30 else float(D)
        rho_r = math.sqrt((float(mu_r.pow(2).sum().item()) + tr1) / float(D) + rms_eps)
        inv_rho = 1.0 / max(rho_r, 1e-12)

        T_0r = fl_r["T_0_to_r"].to(device=dev, dtype=torch.float64)
        T_rL = flow_stream.T_r_to_L[r].to(device=dev, dtype=torch.float64)
        G_gate_dn_r = G_gate_dn_cpu[r].to(device=dev, dtype=torch.float64)
        G_up_dn_r = G_up_dn_cpu[r].to(device=dev, dtype=torch.float64)

        # Exact downstream demand indexing (`#13`):
        # `Omega_r`, `Omega_gate_r`, `Omega_attn_r` in layer `r` act on `h_r` (entering block `r`).
        # Therefore, for heads exiting block `r`'s attention:
        #   - If `r < n_layers - 1`: downstream demand is layer `r + 1`'s `Omega_r`, `Omega_gate_r`, `Omega_attn_r`.
        #   - If `r == n_layers - 1`: downstream total demand is exit `G_exit` (`flow_meta["G_exit"]` if loaded),
        #     downstream gate demand is block `r`'s own MLP `G_gate_dn_r`, and downstream attn demand is `0`.
        if r < n_layers - 1:
            fl_next = flow_stream.get_layer(r + 1)
            Omega_dn = fl_next["Omega"].to(device=dev, dtype=torch.float64)
            Omega_gate_dn = fl_next["Omega_gate"].to(device=dev, dtype=torch.float64)
            Omega_attn_dn = fl_next["Omega_attn"].to(device=dev, dtype=torch.float64)
        else:
            Omega_dn = (
                flow_stream.G_exit_flow.to(device=dev, dtype=torch.float64)
                if flow_stream.G_exit_flow is not None
                else G_exit
            )
            Omega_gate_dn = G_gate_dn_r
            Omega_attn_dn = torch.zeros((D, D), dtype=torch.float64, device=dev)

        # Multi-hop transported vocab cross-gram M_EU_r = T_{0->r} M_EU_direct T_{r->L}
        M_EU_r = T_0r @ M_EU_direct @ T_rL
        G_emb_r_unc = T_0r @ G_emb_unc @ T_0r.T
        G_emb_r_unc = 0.5 * (G_emb_r_unc + G_emb_r_unc.T)
        G_exit_r_unc = T_rL.T @ G_exit_unc @ T_rL
        G_exit_r_unc = 0.5 * (G_exit_r_unc + G_exit_r_unc.T)

        # Collect projection matrices for single-pass chunked dictionary streaming in layer r!
        # Deduplicate shared KV groups for K/Q pulled & direct to keep FLOPs minimal (bit-for-bit identical!).
        k_pull_mats: List[torch.Tensor] = []
        k_pull_map: Dict[int, int] = {}
        k_direct_mats: List[torch.Tensor] = []
        k_direct_map: Dict[int, int] = {}
        q_pull_mats: List[torch.Tensor] = []
        q_pull_map: Dict[Tuple[str, int], int] = {}
        mqk_pull_mats: List[torch.Tensor] = []
        beta_pull_mats: List[torch.Tensor] = []
        beta_head_positions: List[int] = []
        o_exit_mats: List[torch.Tensor] = []

        for gi in h_idxs:
            hd = head_doors[gi]
            is_full = hd["kind"] == "full_attn"
            feats["is_full_attn"][gi] = 1.0 if is_full else 0.0

            O_d = hd["O"].to(device=dev, dtype=torch.float64)
            V_l2 = hd["V"].to(device=dev, dtype=torch.float64) * inv_rho
            V_s = hd["V_signed"].to(device=dev, dtype=torch.float64) * inv_rho
            V_dc = hd["V_dc"].to(device=dev, dtype=torch.float64) * inv_rho

            if is_full:
                # Exact linearized Q/K normalization under (mu_r, Sigma_r)
                if hd["Q_raw"] is not None:
                    Wq_raw = hd["Q_raw"].to(device=dev, dtype=torch.float64) * inv_rho
                    dk_h = float(Wq_raw.shape[0])
                    q_e2 = (
                        float((Wq_raw @ mu_r).pow(2).sum().item())
                        + float((Wq_raw * (Wq_raw @ Sig_r)).sum().item())
                    ) / dk_h + rms_eps
                    Wq_d = Wq_raw / math.sqrt(max(q_e2, 1e-24))
                    if hd["q_norm_scale"] is not None:
                        Wq_d = Wq_d * hd["q_norm_scale"].to(device=dev, dtype=torch.float64).unsqueeze(1)
                else:
                    Wq_d = hd["Q"].to(device=dev, dtype=torch.float64) * inv_rho

                if hd["K_raw"] is not None:
                    Wk_raw = hd["K_raw"].to(device=dev, dtype=torch.float64) * inv_rho
                    dk_h = float(Wk_raw.shape[0])
                    k_e2 = (
                        float((Wk_raw @ mu_r).pow(2).sum().item())
                        + float((Wk_raw * (Wk_raw @ Sig_r)).sum().item())
                    ) / dk_h + rms_eps
                    Wk_d = Wk_raw / math.sqrt(max(k_e2, 1e-24))
                    if hd["k_norm_scale"] is not None:
                        Wk_d = Wk_d * hd["k_norm_scale"].to(device=dev, dtype=torch.float64).unsqueeze(1)
                else:
                    Wk_d = hd["K"].to(device=dev, dtype=torch.float64) * inv_rho

                inv_f = hd["inv_freq"]
                if inv_f is None:
                    inv_f = torch.empty(0, dtype=torch.float64)

                lp = compute_full_attn_rope_lag_profile(
                    Wq=Wq_d,
                    Wk=Wk_d,
                    Sigma_sqrt=Sig_sqrt,
                    inv_freq=inv_f,
                    lags=EXACT_LAGS,
                )
                lag_frob_mat[gi] = torch.tensor(lp["frob_norms"], dtype=torch.float32)
                lag_trace_mat[gi] = torch.tensor(lp["traces_norm"], dtype=torch.float32)

                feats["self_anchor_ratio"][gi] = lp["self_anchor_ratio"]
                feats["self_share"][gi] = lp["self_share"]
                feats["long_range_persist"][gi] = lp["long_range_persist"]
                feats["rope_trace_lag0"][gi] = lp["trace_lag0"]
                feats["rope_trace_long"][gi] = lp["trace_long"]
                feats["rope_trace_self_minus_long"][gi] = lp["trace_lag0"] - lp["trace_long"]
                feats["qk_self_align_sigma"][gi] = lp["qk_self_align_sigma"]
                feats["rope_pass_energy_frac"][gi] = lp["pass_energy_frac"]
                feats["effective_memory_retention"][gi] = lp["pass_energy_frac"]
                feats["dn_alpha_bar"][gi] = 1.0
                feats["dn_alpha_std"][gi] = 0.0
                feats["dn_log_half_life"][gi] = math.log1p(1.0 / max(1.0 - lp["pass_energy_frac"], 1e-3))
                feats["dn_beta_bar"][gi] = 0.5
                feats["dn_beta_std"][gi] = 0.0
                feats["conv_lag0_frac"][gi] = 1.0
                feats["conv_com_mean"][gi] = 0.0
                feats["conv_com_k"][gi] = 0.0
                feats["conv_com_v"][gi] = 0.0

                # Exact lag-averaged RoPE rotation for mean-query key logit vector
                R_long = torch.zeros((int(Wq_d.shape[0]), int(Wq_d.shape[0])), dtype=torch.float64, device=dev)
                for lg in LONG_RANGE_LAGS:
                    R_long.add_(build_rope_lag_matrix(int(Wq_d.shape[0]), inv_f, float(lg), device=dev))
                R_long.div_(float(len(LONG_RANGE_LAGS)))
                mu_q_h = Wq_d @ mu_r  # (dk,)
                v_mqk = (Wk_d @ T_0r).T @ (R_long.T @ mu_q_h)  # (D,)
                mqk_pull_mats.append(v_mqk.unsqueeze(0))

                Wq_dict = Wq_d
                Wk_dict = Wk_d
                q_dedup_key = ("full", int(hd["head"]))
            else:
                Wq_l2 = hd["Q"].to(device=dev, dtype=torch.float64) * inv_rho
                Wk_l2 = hd["K"].to(device=dev, dtype=torch.float64) * inv_rho
                Wq_s = hd["Q_signed"].to(device=dev, dtype=torch.float64) * inv_rho
                Wk_s = hd["K_signed"].to(device=dev, dtype=torch.float64) * inv_rho
                wa_d = hd["alpha"].to(device=dev, dtype=torch.float64) * inv_rho
                wb_d = hd["beta"].to(device=dev, dtype=torch.float64) * inv_rho

                dp = compute_deltanet_timescales_and_lag_profile(
                    Wq=Wq_s,
                    Wk=Wk_s,
                    w_a=wa_d,
                    w_b=wb_d,
                    A_log_h=float(hd["A_log"]),
                    dt_bias_h=float(hd["dt_bias"]),
                    mu_r=mu_r,
                    Sigma_r=Sig_r,
                    Sigma_sqrt=Sig_sqrt,
                    gh_nodes=gh_nodes,
                    gh_weights=gh_weights,
                    lags=EXACT_LAGS,
                )
                lag_frob_mat[gi] = torch.tensor(dp["frob_norms"], dtype=torch.float32)
                lag_trace_mat[gi] = torch.tensor(dp["traces_norm"], dtype=torch.float32)

                feats["self_anchor_ratio"][gi] = dp["self_anchor_ratio"]
                feats["self_share"][gi] = dp["self_share"]
                feats["long_range_persist"][gi] = dp["long_range_persist"]
                feats["rope_trace_lag0"][gi] = dp["trace_lag0"]
                feats["rope_trace_long"][gi] = dp["trace_long"]
                feats["rope_trace_self_minus_long"][gi] = dp["trace_lag0"] - dp["trace_long"]
                feats["qk_self_align_sigma"][gi] = dp["qk_self_align_sigma"]
                feats["effective_memory_retention"][gi] = dp["alpha_bar"]
                feats["dn_alpha_bar"][gi] = dp["alpha_bar"]
                feats["dn_alpha_std"][gi] = dp["alpha_std"]
                feats["dn_log_half_life"][gi] = dp["log_half_life"]
                feats["dn_beta_bar"][gi] = dp["beta_bar"]
                feats["dn_beta_std"][gi] = dp["beta_std"]
                feats["conv_lag0_frac"][gi] = float(hd["conv_lag0_frac"])
                feats["conv_com_mean"][gi] = float(hd["conv_com_mean"])
                feats["conv_com_k"][gi] = float(hd["conv_com_k"])
                feats["conv_com_v"][gi] = float(hd["conv_com_v"])
                feats["rope_pass_energy_frac"][gi] = dp["alpha_bar"]

                mu_q_h = Wq_s @ mu_r
                v_mqk = (Wk_s @ T_0r).T @ mu_q_h
                mqk_pull_mats.append(v_mqk.unsqueeze(0))

                beta_pull_mats.append(wb_d @ T_0r)  # (1, D)
                beta_head_positions.append(gi)

                Wq_dict = Wq_l2
                Wk_dict = Wk_l2
                q_dedup_key = ("dn", int(hd["kv_group_idx"]))

            # --- Block 2: Highway-Metric Copy Identity vs Associative Transform ---
            O_live = compute_live_output_operator(O_d, V_l2, Sig_r)  # (D, dv) float64
            n_ol = float(O_live.norm().item())
            O_live_unit_cpu[gi] = (O_live / max(n_ol, 1e-24)).to(dtype=o_store_dtype).cpu().clone()
            n_of = float(O_d.norm().item())
            O_flat_unit_cpu[gi] = (O_d / max(n_of, 1e-24)).to(dtype=o_store_dtype).cpu().clone()

            feats["ov_copy_id_sigma"][gi] = compute_ov_copy_id_in_metric(O_d, V_s, Sig_sqrt)
            feats["ov_copy_id_sigma_dc"][gi] = compute_ov_copy_id_in_metric(O_d, V_dc, Sig_sqrt)
            feats["ov_copy_id_flat"][gi] = compute_ov_copy_id_flat(O_d, V_s)

            feats["vocab_copy_diag_direct"][gi] = compute_vocab_copy_diag_ratio(
                O_d, V_s, M_EU_direct, G_emb_unc, G_exit_unc
            )
            feats["vocab_copy_diag_transport"][gi] = compute_vocab_copy_diag_ratio(
                O_d, V_s, M_EU_r, G_emb_r_unc, G_exit_r_unc
            )
            feats["vocab_copy_diag_dc"][gi] = compute_vocab_copy_diag_ratio(
                O_d, V_dc, M_EU_direct, G_emb_unc, G_exit_unc
            )

            feats["o_live_exit_align"][gi] = compute_quadratic_alignment(O_live, G_exit)
            feats["o_flat_exit_align"][gi] = compute_quadratic_alignment(O_d, G_exit)
            feats["o_exit_erank"][gi] = compute_gram_erank_norm(O_live.T @ G_exit @ O_live)
            feats["o_live_write_erank"][gi] = compute_gram_erank_norm(O_live.T @ O_live)
            feats["o_flat_write_erank"][gi] = compute_gram_erank_norm(O_d.T @ O_d)

            e_om = compute_quadratic_alignment(O_live, Omega_dn)
            e_omg = compute_quadratic_alignment(O_live, Omega_gate_dn)
            e_oma = compute_quadratic_alignment(O_live, Omega_attn_dn)
            feats["o_omega_total_align"][gi] = e_om
            feats["o_omega_gate_align"][gi] = e_omg
            feats["o_omega_attn_align"][gi] = e_oma
            e_ex = float(feats["o_live_exit_align"][gi].item())
            feats["o_exit_minus_attn_demand"][gi] = math.log((e_ex + 1e-2) / (e_oma + 1e-2))

            e_g_dn = compute_quadratic_alignment(O_live, G_gate_dn_r)
            e_u_dn = compute_quadratic_alignment(O_live, G_up_dn_r)
            feats["o_gate_dn_align_metric"][gi] = e_g_dn
            feats["o_up_dn_align_metric"][gi] = e_u_dn
            feats["o_vs_gate_up_asym_metric"][gi] = (e_u_dn * e_u_dn) - (e_g_dn * e_g_dn)

            V_pull = V_l2 @ T_0r  # (dv, D)
            feats["v_embed_align_transport"][gi] = compute_quadratic_alignment(V_pull.T, G_embed)

            # Queue O_live^T for exact exit vocabulary kurtosis / top-16 sharpness streaming
            o_exit_mats.append(O_live.T.contiguous())  # (dv, D)

            # --- Block 3: Analytical DC fraction, dictionary rank, & queue K/Q pulled projections ---
            k_dc_e = float((Wk_dict @ mu_r).pow(2).sum().item())
            k_var_e = max(0.0, float((Wk_dict * (Wk_dict @ Sig_r)).sum().item()))
            feats["k_dc_frac"][gi] = k_dc_e / max(k_dc_e + k_var_e, 1e-30)

            q_dc_e = float((Wq_dict @ mu_r).pow(2).sum().item())
            q_var_e = max(0.0, float((Wq_dict * (Wq_dict @ Sig_r)).sum().item()))
            feats["q_dc_frac"][gi] = q_dc_e / max(q_dc_e + q_var_e, 1e-30)
            feats["k_minus_q_dc_frac"][gi] = float(feats["k_dc_frac"][gi] - feats["q_dc_frac"][gi])

            K_pull = Wk_dict @ T_0r  # (dk, D)
            Q_pull = Wq_dict @ T_0r  # (dk, D)
            feats["k_dict_erank"][gi] = compute_gram_erank_norm(K_pull @ Sigma_0 @ K_pull.T)
            feats["q_dict_erank"][gi] = compute_gram_erank_norm(Q_pull @ Sigma_0 @ Q_pull.T)

            kv_key = int(hd["kv_group_idx"])
            if kv_key not in k_pull_map:
                k_pull_map[kv_key] = len(k_pull_mats)
                k_pull_mats.append(K_pull)
                k_direct_map[kv_key] = len(k_direct_mats)
                k_direct_mats.append(Wk_dict)
            if q_dedup_key not in q_pull_map:
                q_pull_map[q_dedup_key] = len(q_pull_mats)
                q_pull_mats.append(Q_pull)

        # Single-pass streaming over embed_tokens.weight for all K, Q, K_direct, mean_q_key, beta in layer r!
        n_kp = len(k_pull_mats)
        n_kd = len(k_direct_mats)
        n_qp = len(q_pull_mats)
        n_mq = len(mqk_pull_mats)
        n_bp = len(beta_pull_mats)
        all_emb_mats = k_pull_mats + k_direct_mats + q_pull_mats + mqk_pull_mats + beta_pull_mats

        emb_stats = stream_dictionary_subspace_stats(
            proj_mats=all_emb_mats,
            W_vocab_cpu=W_emb_cpu,
            dev=dev,
            mu_center_cpu=mu_0,
            col_scale_cpu=None,
            word_weight_cpu=r_dict_cpu,
            vocab_chunk=vocab_chunk,
            top_k=16,
        )

        off_kd = n_kp
        off_qp = off_kd + n_kd
        off_mq = off_qp + n_qp
        off_bp = off_mq + n_mq

        for loc_i, gi in enumerate(h_idxs):
            hd = head_doors[gi]
            ki = k_pull_map[int(hd["kv_group_idx"])]
            kdi = off_kd + k_direct_map[int(hd["kv_group_idx"])]
            qkey = ("full", int(hd["head"])) if hd["kind"] == "full_attn" else ("dn", int(hd["kv_group_idx"]))
            qi = off_qp + q_pull_map[qkey]
            mqi = off_mq + loc_i

            feats["k_dict_kurtosis"][gi] = float(emb_stats["kurtosis"][ki])
            feats["k_dict_cv"][gi] = float(emb_stats["cv"][ki])
            feats["k_dict_top16_rms"][gi] = float(emb_stats["top16_rms"][ki])
            feats["k_dict_eccentricity"][gi] = float(emb_stats["eccentricity"][ki])

            feats["k_direct_dict_eccentricity"][gi] = float(emb_stats["eccentricity"][kdi])
            feats["k_direct_dict_cv"][gi] = float(emb_stats["cv"][kdi])

            feats["q_dict_kurtosis"][gi] = float(emb_stats["kurtosis"][qi])
            feats["q_dict_cv"][gi] = float(emb_stats["cv"][qi])
            feats["q_dict_top16_rms"][gi] = float(emb_stats["top16_rms"][qi])
            feats["q_dict_eccentricity"][gi] = float(emb_stats["eccentricity"][qi])

            feats["k_over_q_dict_cv"][gi] = math.log(
                (float(emb_stats["cv"][ki]) + 1e-6) / (float(emb_stats["cv"][qi]) + 1e-6)
            )
            feats["k_over_q_dict_kurtosis"][gi] = math.log(
                (float(emb_stats["kurtosis"][ki]) + 1e-6) / (float(emb_stats["kurtosis"][qi]) + 1e-6)
            )
            feats["k_minus_q_dict_eccentricity"][gi] = float(
                emb_stats["eccentricity"][ki] - emb_stats["eccentricity"][qi]
            )

            feats["mean_q_key_dict_kurtosis"][gi] = float(emb_stats["kurtosis"][mqi])
            feats["mean_q_key_dict_top16_rms"][gi] = float(emb_stats["top16_rms"][mqi])
            feats["mean_q_key_dict_eccentricity"][gi] = float(emb_stats["eccentricity"][mqi])
            feats["write_key_dict_eccentricity"][gi] = float(emb_stats["eccentricity"][ki])

        for b_loc, gi in enumerate(beta_head_positions):
            bi = off_bp + b_loc
            b_ecc = float(emb_stats["eccentricity"][bi])
            feats["dn_beta_dict_eccentricity"][gi] = b_ecc
            feats["dn_beta_dict_kurtosis"][gi] = float(emb_stats["kurtosis"][bi])
            feats["write_key_dict_eccentricity"][gi] = 0.5 * (
                float(feats["k_dict_eccentricity"][gi].item()) + b_ecc
            )

        # Single-pass streaming over lm_head.weight (with final_gamma folded) for exit sharpness!
        exit_stats = stream_dictionary_subspace_stats(
            proj_mats=o_exit_mats,
            W_vocab_cpu=W_lm_cpu,
            dev=dev,
            mu_center_cpu=None,
            col_scale_cpu=final_gamma,
            word_weight_cpu=None,
            vocab_chunk=vocab_chunk,
            top_k=16,
        )
        for loc_i, gi in enumerate(h_idxs):
            feats["o_exit_kurtosis"][gi] = float(exit_stats["kurtosis"][loc_i])
            feats["o_exit_cv"][gi] = float(exit_stats["cv"][loc_i])
            feats["o_exit_top16_rms"][gi] = float(exit_stats["top16_rms"][loc_i])

        del mu_r, Sig_r, Sig_sqrt, T_0r, T_rL, G_gate_dn_r, G_up_dn_r, Omega_dn, Omega_gate_dn, Omega_attn_dn
        del M_EU_r, G_emb_r_unc, G_exit_r_unc, k_pull_mats, k_direct_mats, q_pull_mats, mqk_pull_mats, beta_pull_mats, o_exit_mats

    flow_stream.clear_cache()

    # 7. Block 4: Exact Highway-Weighted Causal H2H Bridges (`r1 < r2`) — Streamed 1 layer at a time!
    #    H2H_metric[h1, h2, door] = sqrt(D_eff(r2)) * ||A_{h2} O_{h1}^{live}||_F / (||A_{h2} Sigma_{r2}^{1/2}||_F * ||O_{h1}^{live}||_F)
    subdoors = ("K", "V", "Q", "gate", "beta", "alpha")
    H2H_mats: Dict[str, np.ndarray] = {k: np.zeros((H_tot, H_tot), dtype=np.float64) for k in subdoors}
    H2H_ctrl_flat_mat = np.zeros((H_tot, H_tot), dtype=np.float64)

    sqrt_D = math.sqrt(float(D))
    for r2 in range(1, n_layers):
        tgt_idxs = layer_to_head_idxs[r2]
        if not tgt_idxs:
            continue
        up_idxs = [i for i in range(H_tot) if rungs_list[i] < r2]
        if not up_idxs:
            continue

        Sig2_raw = flow_stream.get_sigma(r2).to(device=dev, dtype=torch.float64)
        Sig2_sqrt, _ = sym_matrix_sqrt_psd(Sig2_raw)
        del Sig2_raw
        sqrt_deff2 = math.sqrt(max(1.0, deff_layer[r2]))
        # Build upstream matrices ONCE per target layer r2 on `dev` (bounded RAM/VRAM, 16x faster!)
        O_up_live = torch.cat([O_live_unit_cpu[i].to(device=dev, dtype=torch.float64) for i in up_idxs], dim=1)
        dv_up = [int(O_live_unit_cpu[i].shape[1]) for i in up_idxs]
        has_any_ctrl_r2 = any(
            (head_doors[j].get("beta") is not None and head_doors[j].get("alpha") is not None)
            for j in tgt_idxs
        )
        O_up_flat = (
            torch.cat([O_flat_unit_cpu[i].to(device=dev, dtype=torch.float64) for i in up_idxs], dim=1)
            if has_any_ctrl_r2
            else None
        )

        for j in tgt_idxs:
            hd2 = head_doors[j]
            for dkey in subdoors:
                A_raw = hd2.get(dkey)
                if A_raw is None:
                    continue
                A = A_raw.to(device=dev, dtype=torch.float64)
                a_sig_norm = float((A @ Sig2_sqrt).norm().item())
                if a_sig_norm <= 1e-24:
                    continue
                prod = A @ O_up_live  # (d_sub, sum dv_i)
                col_off = 0
                mat_k = H2H_mats[dkey]
                scale = sqrt_deff2 / a_sig_norm
                for u_idx, dv_i in zip(up_idxs, dv_up):
                    blk_p = prod[:, col_off : col_off + dv_i]
                    mat_k[u_idx, j] = float(blk_p.norm().item()) * scale
                    col_off += dv_i

            # Flat control-bus baseline (`beta` + `alpha`) for direct comparison
            if O_up_flat is not None and hd2.get("beta") is not None and hd2.get("alpha") is not None:
                ab_acc = np.zeros(len(up_idxs), dtype=np.float64)
                for ck in ("beta", "alpha"):
                    Ac = hd2[ck].to(device=dev, dtype=torch.float64)
                    ac_n = float(Ac.norm().item())
                    if ac_n <= 1e-24:
                        continue
                    pc = Ac @ O_up_flat
                    col_off = 0
                    for idx_u, dv_i in enumerate(dv_up):
                        ab_acc[idx_u] += 0.5 * float(pc[:, col_off : col_off + dv_i].norm().item()) * sqrt_D / ac_n
                        col_off += dv_i
                for idx_u, u_idx in enumerate(up_idxs):
                    H2H_ctrl_flat_mat[u_idx, j] = ab_acc[idx_u]
        del O_up_live, O_up_flat, Sig2_sqrt

    sq_sum = sum(H2H_mats[k] ** 2 for k in subdoors)
    cnt_m = sum((H2H_mats[k] > 0.0).astype(np.float64) for k in subdoors)
    H2H_total = np.sqrt(sq_sum / np.maximum(cnt_m, 1.0))
    H2H_ctrl = 0.5 * (H2H_mats["beta"] + H2H_mats["alpha"])
    H2H_qk = 0.5 * (H2H_mats["Q"] + H2H_mats["K"])

    rungs_np = np.asarray(rungs_list, dtype=np.int64)
    has_ctrl = np.asarray(
        [(hd.get("beta") is not None and hd.get("alpha") is not None) for hd in head_doors],
        dtype=bool,
    )

    for i in range(H_tot):
        dn = rungs_np > rungs_np[i]
        up = rungs_np < rungs_np[i]
        dn_ctrl = dn & has_ctrl
        if np.any(dn):
            feats["h2h_out_mean_metric"][i] = float(H2H_total[i, dn].mean())
            feats["h2h_to_qk_out_metric"][i] = float(H2H_qk[i, dn].mean())
            feats["h2h_to_q_out_metric"][i] = float(H2H_mats["Q"][i, dn].mean())
            feats["h2h_to_k_out_metric"][i] = float(H2H_mats["K"][i, dn].mean())
            feats["h2h_to_v_out_metric"][i] = float(H2H_mats["V"][i, dn].mean())
            g_pos = dn & (H2H_mats["gate"][i] > 0.0)
            feats["h2h_to_gate_out_metric"][i] = float(H2H_mats["gate"][i, g_pos].mean()) if np.any(g_pos) else 0.0
        if np.any(up):
            feats["h2h_in_mean_metric"][i] = float(H2H_total[up, i].mean())
        if np.any(dn_ctrl):
            feats["h2h_ctrl_out_metric"][i] = float(H2H_ctrl[i, dn_ctrl].mean())
            feats["h2h_ctrl_out_flat"][i] = float(H2H_ctrl_flat_mat[i, dn_ctrl].mean())
        if has_ctrl[i] and np.any(up):
            feats["h2h_ctrl_in_metric"][i] = float(H2H_ctrl[up, i].mean())
        feats["h2h_out_minus_in_metric"][i] = float(
            feats["h2h_out_mean_metric"][i] - feats["h2h_in_mean_metric"][i]
        )

    # 8. Assemble Pre-Locked (`+1 / -1`, ZERO Fitting!) Pure-Weight Head Role Coordinates
    coords_t, mesh_coords_t, unsup_axes = assemble_prelocked_head_coords(feats)

    head_meta = [
        dict(
            global_idx=int(i),
            id=str(hd["id"]),
            rung=int(hd["rung"]),
            kind=str(hd["kind"]),
            head=int(hd["head"]),
            kv_group_idx=int(hd["kv_group_idx"]),
            head_k_dim=int(hd["head_k_dim"]),
            head_v_dim=int(hd["head_v_dim"]),
        )
        for i, hd in enumerate(head_doors)
    ]

    h2h_compact = dict(
        H2H_total=torch.from_numpy(H2H_total.astype(np.float16)),
        H2H_to_K=torch.from_numpy(H2H_mats["K"].astype(np.float16)),
        H2H_to_V=torch.from_numpy(H2H_mats["V"].astype(np.float16)),
        H2H_to_Q=torch.from_numpy(H2H_mats["Q"].astype(np.float16)),
        H2H_to_gate=torch.from_numpy(H2H_mats["gate"].astype(np.float16)),
        H2H_to_beta=torch.from_numpy(H2H_mats["beta"].astype(np.float16)),
        H2H_to_alpha=torch.from_numpy(H2H_mats["alpha"].astype(np.float16)),
    )

    elapsed = round(time.perf_counter() - t0, 2)
    return dict(
        meta=dict(
            principle="principle2_pure_weight_bookmark_geometry",
            n_layers=int(n_layers),
            n_heads=int(H_tot),
            hidden_size=int(D),
            vocab_size=int(V),
            lags=list(EXACT_LAGS),
            loaded_from_flow_v1=bool(flow_stream.loaded_from_flow_v1),
            zero_sampling=True,
            zero_external_text=True,
            zero_random_seeds=True,
            zero_ruler_fitting=True,
            tf32_disabled=True,
            elapsed_sec=elapsed,
        ),
        head_meta=head_meta,
        features=feats,
        lag_profiles=dict(
            lags=torch.tensor(EXACT_LAGS, dtype=torch.int64),
            frob_norms=lag_frob_mat,
            traces_norm=lag_trace_mat,
        ),
        h2h_metric=h2h_compact,
        coords=coords_t,
        mesh_coords=mesh_coords_t,
        axes=dict(
            heads=dict(
                mesh_coords={k: v.clone() for k, v in mesh_coords_t.items()},
                pure_weight_all=unsup_axes,
            )
        ),
        prelocked_signs=dict(
            head_roles=HEAD_ROLE_PRELOCKED_SIGNS,
            canonical_dual=CANONICAL_DUAL_SIGNS,
        ),
    )


# =============================================================================
# 7. Fast Local CPU Symmetry, Exactness & Determinism Unit Test (`--local_sym_test`)
#    ZERO random calls (pure deterministic harmonic algebra — 100% cage-clean!)
# =============================================================================
def _det_matrix(rows: int, cols: int, phase: float) -> torch.Tensor:
    """Deterministic full-rank well-conditioned float64 matrix using pure trig algebra (ZERO random!)."""
    r_idx = torch.arange(rows, dtype=torch.float64).unsqueeze(1)
    c_idx = torch.arange(cols, dtype=torch.float64).unsqueeze(0)
    a = torch.sin((r_idx + 1.0) * 1.6180339887 + (c_idx + 1.0) * 2.7182818284 + phase)
    b = torch.cos(((r_idx + 0.5) * (c_idx + 0.5)) * 0.37123 + phase * 1.41421356)
    c = torch.sin((r_idx * 0.731 + c_idx * 1.193 + phase) * 3.14159265)
    return (0.6 * a + 0.3 * b + 0.1 * c)


def _det_orth(dim: int, phase: float) -> torch.Tensor:
    """Deterministic exact float64 orthogonal matrix via QR of a full-rank harmonic matrix."""
    A = _det_matrix(dim, dim, phase) + 0.25 * torch.eye(dim, dtype=torch.float64)
    Q_mat, R_mat = torch.linalg.qr(A)
    sgn = torch.where(R_mat.diagonal() >= 0.0, torch.ones(dim, dtype=torch.float64), -torch.ones(dim, dtype=torch.float64))
    return Q_mat * sgn.unsqueeze(0)


def _det_spd(dim: int, phase: float) -> torch.Tensor:
    """Deterministic well-conditioned symmetric positive-definite float64 matrix."""
    F_mat = _det_matrix(dim, dim, phase)
    S = (F_mat @ F_mat.T) / float(dim) + 0.35 * torch.eye(dim, dtype=torch.float64)
    return 0.5 * (S + S.T)


def run_local_symmetry_unit_test() -> Dict[str, Any]:
    """Verify exact `0.0` determinism, exact RoPE / cyclic-trace / Gauss-Hermite identities,
    and `< 1e-4` invariance across ALL features & coordinates under:
      1. Positive AND signed SwiGLU wire rescaling `D_c`
      2. Switch permutation `Pi` (`0.0` exact)
      3. Highway orthogonal rotation `Q` (float64)
      4. Internal head-channel orthogonal rotations `U_v, U_k, U_g`
    Runs on Mac CPU in `< 5s` with ZERO random seeds!
    """
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    # 1. Verify Gauss-Hermite exactness on moments 0..4
    gh_x, gh_w = gauss_hermite_std_normal(15)
    gh_err = max(
        abs(float(gh_w.sum().item()) - 1.0),
        abs(float((gh_w * gh_x).sum().item())),
        abs(float((gh_w * gh_x.pow(2)).sum().item()) - 1.0),
        abs(float((gh_w * gh_x.pow(4)).sum().item()) - 3.0),
    )

    # 2. Brute-force verify exact RoPE lag matrix R(Delta) against apply_rotary_pos_emb AND cyclic trace!
    hd_chk, rot_chk, D_chk = 16, 8, 24
    inv_f_chk = compute_rope_inv_freq(hd_chk, rot_chk, 10000.0)
    q_v = _det_matrix(1, hd_chk, 1.1).squeeze(0)
    k_v = _det_matrix(1, hd_chk, 2.3).squeeze(0)

    def _apply_pos_rope_vec(v: torch.Tensor, pos: int, inv_f: torch.Tensor) -> torch.Tensor:
        h = int(inv_f.numel())
        rot_d = 2 * h
        vr, vp = v[:rot_d], v[rot_d:]
        ang = float(pos) * inv_f
        c = torch.cat([torch.cos(ang), torch.cos(ang)], dim=0)
        s = torch.cat([torch.sin(ang), torch.sin(ang)], dim=0)
        rh = torch.cat([-vr[h:], vr[:h]], dim=0)
        return torch.cat([vr * c + rh * s, vp], dim=0)

    rope_pos_err = 0.0
    t_pos = 70
    q_t = _apply_pos_rope_vec(q_v, t_pos, inv_f_chk)
    for lg in EXACT_LAGS:
        k_s = _apply_pos_rope_vec(k_v, t_pos - lg, inv_f_chk)
        dot_true = float((q_t * k_s).sum().item())
        R_lg = build_rope_lag_matrix(hd_chk, inv_f_chk, float(lg))
        dot_mat = float((q_v @ (R_lg @ k_v)).item())
        rope_pos_err = max(rope_pos_err, abs(dot_true - dot_mat))

    # Brute-force verify cyclic trace vs full (D x D) A_h(Delta) = Sigma^{1/2} W_Q^T R(Delta) W_K Sigma^{1/2}
    Wq_chk = _det_matrix(hd_chk, D_chk, 3.1)
    Wk_chk = _det_matrix(hd_chk, D_chk, 4.2)
    Sig_chk = _det_spd(D_chk, 5.3)
    Sig_sqrt_chk, _ = sym_matrix_sqrt_psd(Sig_chk)
    lp_fast = compute_full_attn_rope_lag_profile(Wq_chk, Wk_chk, Sig_sqrt_chk, inv_f_chk, EXACT_LAGS)
    cyclic_trace_err = 0.0
    nq_c = float((Wq_chk @ Sig_sqrt_chk).norm().item())
    nk_c = float((Wk_chk @ Sig_sqrt_chk).norm().item())
    for idx_l, lg in enumerate(EXACT_LAGS):
        R_lg = build_rope_lag_matrix(hd_chk, inv_f_chk, float(lg))
        A_full = Sig_sqrt_chk @ Wq_chk.T @ R_lg @ Wk_chk @ Sig_sqrt_chk
        frob_true = float(A_full.norm().item())
        tr_true = float(A_full.diagonal().sum().item()) / (nq_c * nk_c)
        cyclic_trace_err = max(
            cyclic_trace_err,
            abs(frob_true - lp_fast["frob_norms"][idx_l]),
            abs(tr_true - lp_fast["traces_norm"][idx_l]),
        )

    # 3. Build compact synthetic hybrid model (L0=DeltaNet, L1=Full-Attn, L2=DeltaNet)
    #    D=28, M=36, V=64, H0=4 (hk=hv=6), H1=4 (hd=8, rot_dim=4), H2=4 (hk=hv=6)
    D, M, V = 28, 36, 64
    H_dn, hk_dn, hv_dn = 4, 6, 6
    H_fa, hd_fa, rot_fa = 4, 8, 4
    inv_f_fa = compute_rope_inv_freq(hd_fa, rot_fa, 10000.0)

    def _build_bundle() -> Dict[str, Any]:
        doors: List[Dict[str, Any]] = []
        # Layer 0: DeltaNet
        for h in range(H_dn):
            kh = h // 2
            Q_m = _det_matrix(hk_dn, D, 10.0 + kh * 1.7)
            K_m = _det_matrix(hk_dn, D, 20.0 + kh * 1.9)
            V_m = _det_matrix(hv_dn, D, 30.0 + h * 2.1)
            doors.append(
                dict(
                    rung=0, kind="deltanet", head=h, id=f"L00_DNh{h:02d}", kv_group_idx=kh,
                    head_k_dim=hk_dn, head_v_dim=hv_dn,
                    Q_raw=None, K_raw=None, q_norm_scale=None, k_norm_scale=None,
                    Q=Q_m, K=K_m, Q_signed=Q_m, K_signed=K_m,
                    V=V_m, V_signed=V_m, V_dc=V_m * (0.9 + 0.1 * h),
                    gate=_det_matrix(hv_dn, D, 40.0 + h * 1.3),
                    beta=_det_matrix(1, D, 50.0 + h * 1.1),
                    alpha=_det_matrix(1, D, 60.0 + h * 1.2),
                    O=_det_matrix(D, hv_dn, 70.0 + h * 1.5),
                    A_log=-0.5 - 0.4 * h,
                    dt_bias=-1.0 + 0.3 * h,
                    conv_lag0_frac=0.55 + 0.1 * h,
                    conv_com_q=0.8 - 0.15 * kh,
                    conv_com_k=0.7 - 0.1 * kh,
                    conv_com_v=0.9 - 0.15 * h,
                    conv_com_mean=0.8 - 0.12 * h,
                    inv_freq=None,
                )
            )
        # Layer 1: Full-Attention (q_norm_scale=None, k_norm_scale=None so U_k^{rope} is exact!)
        for h in range(H_fa):
            kvh = h // 2
            Q_m = _det_matrix(hd_fa, D, 110.0 + h * 1.7)
            K_m = _det_matrix(hd_fa, D, 120.0 + kvh * 1.9)
            V_m = _det_matrix(hd_fa, D, 130.0 + kvh * 2.1)
            doors.append(
                dict(
                    rung=1, kind="full_attn", head=h, id=f"L01_FAh{h:02d}", kv_group_idx=kvh,
                    head_k_dim=hd_fa, head_v_dim=hd_fa,
                    Q_raw=Q_m, K_raw=K_m, q_norm_scale=None, k_norm_scale=None,
                    Q=Q_m, K=K_m, Q_signed=Q_m, K_signed=K_m,
                    V=V_m, V_signed=V_m, V_dc=V_m,
                    gate=_det_matrix(hd_fa, D, 140.0 + h * 1.3),
                    beta=None, alpha=None,
                    O=_det_matrix(D, hd_fa, 170.0 + h * 1.5),
                    A_log=None, dt_bias=None,
                    conv_lag0_frac=1.0, conv_com_q=0.0, conv_com_k=0.0, conv_com_v=0.0, conv_com_mean=0.0,
                    inv_freq=inv_f_fa,
                )
            )
        # Layer 2: DeltaNet
        for h in range(H_dn):
            kh = h // 2
            Q_m = _det_matrix(hk_dn, D, 210.0 + kh * 1.7)
            K_m = _det_matrix(hk_dn, D, 220.0 + kh * 1.9)
            V_m = _det_matrix(hv_dn, D, 230.0 + h * 2.1)
            doors.append(
                dict(
                    rung=2, kind="deltanet", head=h, id=f"L02_DNh{h:02d}", kv_group_idx=kh,
                    head_k_dim=hk_dn, head_v_dim=hv_dn,
                    Q_raw=None, K_raw=None, q_norm_scale=None, k_norm_scale=None,
                    Q=Q_m, K=K_m, Q_signed=Q_m, K_signed=K_m,
                    V=V_m, V_signed=V_m, V_dc=V_m * (1.1 - 0.08 * h),
                    gate=_det_matrix(hv_dn, D, 240.0 + h * 1.3),
                    beta=_det_matrix(1, D, 250.0 + h * 1.1),
                    alpha=_det_matrix(1, D, 260.0 + h * 1.2),
                    O=_det_matrix(D, hv_dn, 270.0 + h * 1.5),
                    A_log=-1.2 - 0.3 * h,
                    dt_bias=-0.5 + 0.25 * h,
                    conv_lag0_frac=0.4 + 0.12 * h,
                    conv_com_q=1.1 - 0.1 * kh,
                    conv_com_k=1.0 - 0.12 * kh,
                    conv_com_v=1.2 - 0.15 * h,
                    conv_com_mean=1.1 - 0.12 * h,
                    inv_freq=None,
                )
            )

        mlps = []
        flow_layers = []
        for r in range(3):
            mlps.append(
                dict(
                    rung=r,
                    W_gate_folded=_det_matrix(M, D, 300.0 + r * 10.0),
                    W_up_folded=_det_matrix(M, D, 350.0 + r * 10.0),
                    W_down=_det_matrix(D, M, 400.0 + r * 10.0),
                )
            )
            T_r = torch.eye(D, dtype=torch.float64) if r == 0 else (
                torch.eye(D, dtype=torch.float64) + 0.15 * _det_matrix(D, D, 500.0 + r * 7.0) / math.sqrt(float(D))
            )
            flow_layers.append(
                dict(
                    mu=_det_matrix(1, D, 600.0 + r * 3.0).squeeze(0) * 0.3,
                    Sigma=_det_spd(D, 650.0 + r * 4.0),
                    Omega=_det_spd(D, 700.0 + r * 4.0),
                    Omega_gate=_det_spd(D, 750.0 + r * 4.0),
                    Omega_attn=_det_spd(D, 800.0 + r * 4.0),
                    T_0_to_r=T_r,
                    J_attn=0.1 * _det_matrix(D, D, 850.0 + r * 5.0) / math.sqrt(float(D)),
                    J_mlp=0.1 * _det_matrix(D, D, 900.0 + r * 5.0) / math.sqrt(float(D)),
                )
            )

        W_emb = _det_matrix(V, D, 1000.0)
        W_lm = _det_matrix(V, D, 1100.0)
        final_gamma = torch.ones(D, dtype=torch.float64)
        return dict(
            doors=doors,
            mlps=mlps,
            flow=dict(layers=flow_layers),
            W_emb=W_emb,
            W_lm=W_lm,
            final_gamma=final_gamma,
        )

    def _eval(b: Dict[str, Any]) -> Dict[str, Any]:
        return compute_bookmark_head_geometry(
            head_doors=b["doors"],
            mlp_blocks=b["mlps"],
            W_emb_cpu=b["W_emb"],
            W_lm_cpu=b["W_lm"],
            final_gamma=b["final_gamma"],
            flow_bundle=b["flow"],
            dev=dev,
            vocab_chunk=24,
        )

    def _max_diff(res_a: Dict[str, Any], res_b: Dict[str, Any]) -> Tuple[float, str]:
        md = 0.0
        worst = ""
        for k, va in res_a["features"].items():
            vb = res_b["features"][k]
            d = float((va.double() - vb.double()).abs().max().item())
            if d > md:
                md = d
                worst = f"features.{k}"
        for k, va in res_a["coords"].items():
            vb = res_b["coords"][k]
            d = float((va.double() - vb.double()).abs().max().item())
            if d > md:
                md = d
                worst = f"coords.{k}"
        for k, va in res_a["mesh_coords"].items():
            vb = res_b["mesh_coords"][k]
            d = float((va.double() - vb.double()).abs().max().item())
            if d > md:
                md = d
                worst = f"mesh_coords.{k}"
        for k in ("frob_norms", "traces_norm"):
            d = float((res_a["lag_profiles"][k].double() - res_b["lag_profiles"][k].double()).abs().max().item())
            if d > md:
                md = d
                worst = f"lag_profiles.{k}"
        for k, va in res_a["h2h_metric"].items():
            vb = res_b["h2h_metric"][k]
            d = float((va.double() - vb.double()).abs().max().item())
            if d > md:
                md = d
                worst = f"h2h_metric.{k}"
        return md, worst

    base = _build_bundle()
    r0 = _eval(base)
    r0_det = _eval(base)
    det_diff, _ = _max_diff(r0, r0_det)

    # Check 0 NaNs / Infs and non-trivial variance across all 10 primary coordinates
    n_nonfinite = 0
    for d_check in (r0["features"], r0["coords"], r0["mesh_coords"], r0["h2h_metric"]):
        for v in d_check.values():
            n_nonfinite += int((~torch.isfinite(v)).sum().item())
    min_coord_std = min(float(v.float().std().item()) for v in r0["coords"].values())

    # 3a) Positive SwiGLU wire rescaling D_c (c_m > 0)
    c_pos = torch.exp(0.7 * torch.sin(torch.arange(M, dtype=torch.float64) * 1.23 + 0.5))
    b_dc_pos = dict(base)
    b_dc_pos["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_pos.unsqueeze(1),
            W_down=m["W_down"] / c_pos.unsqueeze(0),
        )
        for m in base["mlps"]
    ]
    dc_pos_diff, dc_pos_w = _max_diff(r0, _eval(b_dc_pos))

    # 3b) Signed SwiGLU wire rescaling D_c (mixed c_m > 0 and c_m < 0!)
    signs = torch.where((torch.arange(M) % 2) == 0, torch.ones(M, dtype=torch.float64), -torch.ones(M, dtype=torch.float64))
    c_sgn = c_pos * signs
    b_dc_sgn = dict(base)
    b_dc_sgn["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_sgn.unsqueeze(1),
            W_down=m["W_down"] / c_sgn.unsqueeze(0),
        )
        for m in base["mlps"]
    ]
    dc_sgn_diff, dc_sgn_w = _max_diff(r0, _eval(b_dc_sgn))

    # 3c) Switch permutation Pi (deterministic bijection: (7*k + 5) % M since gcd(7, 36)==1)
    perm = torch.tensor([(7 * k + 5) % M for k in range(M)], dtype=torch.long)
    b_pi = dict(base)
    b_pi["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"][perm],
            W_up_folded=m["W_up_folded"][perm],
            W_down=m["W_down"][:, perm],
        )
        for m in base["mlps"]
    ]
    pi_diff, pi_w = _max_diff(r0, _eval(b_pi))

    # 3d) Highway orthogonal rotation Q (exact float64)
    Q_rot = _det_orth(D, 77.7)
    b_q = dict(base)
    b_q["doors"] = []
    for hd in base["doors"]:
        h2 = dict(hd)
        for k in ("Q_raw", "K_raw", "Q", "K", "Q_signed", "K_signed", "V", "V_signed", "V_dc", "gate", "beta", "alpha"):
            if hd.get(k) is not None:
                h2[k] = hd[k] @ Q_rot.T
        h2["O"] = Q_rot @ hd["O"]
        b_q["doors"].append(h2)
    b_q["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"] @ Q_rot.T,
            W_up_folded=m["W_up_folded"] @ Q_rot.T,
            W_down=Q_rot @ m["W_down"],
        )
        for m in base["mlps"]
    ]
    b_q["flow"] = dict(
        layers=[
            dict(
                mu=Q_rot @ fl["mu"],
                Sigma=Q_rot @ fl["Sigma"] @ Q_rot.T,
                Omega=Q_rot @ fl["Omega"] @ Q_rot.T,
                Omega_gate=Q_rot @ fl["Omega_gate"] @ Q_rot.T,
                Omega_attn=Q_rot @ fl["Omega_attn"] @ Q_rot.T,
                T_0_to_r=Q_rot @ fl["T_0_to_r"] @ Q_rot.T,
                J_attn=Q_rot @ fl["J_attn"] @ Q_rot.T,
                J_mlp=Q_rot @ fl["J_mlp"] @ Q_rot.T,
            )
            for fl in base["flow"]["layers"]
        ]
    )
    b_q["W_emb"] = base["W_emb"] @ Q_rot.T
    b_q["W_lm"] = base["W_lm"] @ Q_rot.T
    q_diff, q_w = _max_diff(r0, _eval(b_q))

    # 3e) Internal head-channel orthogonal rotations U_v, U_k, U_g
    #     - Full O(dv) on ALL heads
    #     - Full O(dk) on DeltaNet heads
    #     - Exact RoPE-commuting U_k (2D planar rotations in each RoPE pair + full O(d_pass)) on Full-Attn heads!
    b_u = dict(base)
    b_u["doors"] = []
    # Pre-generate group-shared U_k for shared KV groups so K/Q stay consistent across GQA/DeltaNet groups
    uk_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    for idx_h, hd in enumerate(base["doors"]):
        h2 = dict(hd)
        dv_h = int(hd["O"].shape[1])
        dk_h = int(hd["Q"].shape[0])
        U_v = _det_orth(dv_h, 900.0 + idx_h * 3.1)
        g_key = (int(hd["rung"]), int(hd["kv_group_idx"]))
        if g_key not in uk_cache:
            if hd["kind"] == "full_attn":
                # Build exact RoPE-commuting orthogonal U_k: 2D rotation in each rotary pair + full O(d_pass)
                U_k = torch.eye(dk_h, dtype=torch.float64)
                half = int(hd["inv_freq"].numel())
                for p_i in range(half):
                    ang = 0.43 * (p_i + 1) + 0.27 * idx_h
                    c, s = math.cos(ang), math.sin(ang)
                    U_k[p_i, p_i] = c
                    U_k[p_i, p_i + half] = -s
                    U_k[p_i + half, p_i] = s
                    U_k[p_i + half, p_i + half] = c
                if 2 * half < dk_h:
                    U_pass = _det_orth(dk_h - 2 * half, 950.0 + idx_h * 2.3)
                    U_k[2 * half :, 2 * half :] = U_pass
                uk_cache[g_key] = U_k
            else:
                uk_cache[g_key] = _det_orth(dk_h, 920.0 + idx_h * 2.7)
        U_k = uk_cache[g_key]

        h2["O"] = hd["O"] @ U_v.T
        h2["V"] = U_v @ hd["V"]
        h2["V_signed"] = U_v @ hd["V_signed"]
        h2["V_dc"] = U_v @ hd["V_dc"]
        h2["Q"] = U_k @ hd["Q"]
        h2["K"] = U_k @ hd["K"]
        h2["Q_signed"] = U_k @ hd["Q_signed"]
        h2["K_signed"] = U_k @ hd["K_signed"]
        if hd.get("Q_raw") is not None:
            h2["Q_raw"] = U_k @ hd["Q_raw"]
        if hd.get("K_raw") is not None:
            h2["K_raw"] = U_k @ hd["K_raw"]
        if hd.get("gate") is not None:
            U_g = _det_orth(int(hd["gate"].shape[0]), 980.0 + idx_h * 1.9)
            h2["gate"] = U_g @ hd["gate"]
        b_u["doors"].append(h2)
    u_diff, u_w = _max_diff(r0, _eval(b_u))

    # 3f) Real `flow_v1` shard roundtrip test via `highway_flow.load_flow_layer` + fail-loud check!
    import tempfile
    try:
        from weight_calculus.highway_flow import pack_sym_triu_f32
    except ImportError:
        from highway_flow import pack_sym_triu_f32  # type: ignore

    with tempfile.TemporaryDirectory(prefix="bm_flow_v1_test_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        # Fail-loud check on empty directory
        fail_loud_ok = False
        try:
            normalize_flow_bundle(str(tmp_p), n_layers=3, hidden_size=D)
        except FileNotFoundError:
            fail_loud_ok = True

        # Write exact flow_v1 shard format (`flow_meta.pt`, `layer_XX_ellipsoids.pt`, `layer_XX_transport.pt`)
        vm_tmp = compute_chunked_vocab_moments(base["W_emb"], base["W_lm"], base["final_gamma"], dev=dev, chunk=24)
        torch.save(
            dict(schema_version="flow_v1", d=D, n_layers=3, G_exit_triu=pack_sym_triu_f32(vm_tmp["G_exit"])),
            str(tmp_p / "flow_meta.pt"),
        )
        for r_i, fl in enumerate(base["flow"]["layers"]):
            torch.save(
                dict(
                    rung=r_i,
                    d=D,
                    mu_r=fl["mu"].to(torch.float32),
                    Sigma_r_triu=pack_sym_triu_f32(fl["Sigma"]),
                    Omega_r_triu=pack_sym_triu_f32(fl["Omega"]),
                    Omega_gate_r_triu=pack_sym_triu_f32(fl["Omega_gate"]),
                    Omega_attn_r_triu=pack_sym_triu_f32(fl["Omega_attn"]),
                ),
                str(tmp_p / f"layer_{r_i:02d}_ellipsoids.pt"),
            )
            torch.save(
                dict(
                    rung=r_i,
                    d=D,
                    T_0_to_r=fl["T_0_to_r"].to(torch.float32),
                    J_attn_r=fl["J_attn"].to(torch.float32),
                    J_mlp_r=fl["J_mlp"].to(torch.float32),
                ),
                str(tmp_p / f"layer_{r_i:02d}_transport.pt"),
            )
        r_shard = compute_bookmark_head_geometry(
            head_doors=base["doors"],
            mlp_blocks=base["mlps"],
            W_emb_cpu=base["W_emb"],
            W_lm_cpu=base["W_lm"],
            final_gamma=base["final_gamma"],
            flow_bundle=str(tmp_p),
            dev=dev,
            vocab_chunk=24,
        )
        flow_v1_loaded_flag = bool(r_shard["meta"].get("loaded_from_flow_v1", False))
        flow_v1_roundtrip_diff, flow_v1_roundtrip_w = _max_diff(r0, r_shard)

    passed = (
        (n_nonfinite == 0)
        and (min_coord_std > 1e-3)
        and (det_diff == 0.0)
        and (gh_err < 1e-12)
        and (rope_pos_err < 1e-12)
        and (cyclic_trace_err < 1e-12)
        and (dc_pos_diff < 1e-4)
        and (dc_sgn_diff < 1e-4)
        and (pi_diff == 0.0)
        and (q_diff < 1e-4)
        and (u_diff < 1e-4)
        and fail_loud_ok
        and flow_v1_loaded_flag
        and (flow_v1_roundtrip_diff < 1e-4)
    )
    report = dict(
        status="PASS" if passed else "FAIL",
        elapsed_sec=round(time.perf_counter() - t0, 3),
        n_nonfinite=n_nonfinite,
        min_coord_std=round(min_coord_std, 5),
        det_diff=det_diff,
        gauss_hermite_err=gh_err,
        rope_pos_bruteforce_err=rope_pos_err,
        rope_cyclic_trace_err=cyclic_trace_err,
        dc_pos_diff=dc_pos_diff,
        dc_pos_worst=dc_pos_w,
        dc_signed_diff=dc_sgn_diff,
        dc_signed_worst=dc_sgn_w,
        pi_diff=pi_diff,
        pi_worst=pi_w,
        q_diff=q_diff,
        q_worst=q_w,
        u_diff=u_diff,
        u_worst=u_w,
        flow_v1_fail_loud_ok=fail_loud_ok,
        flow_v1_loaded_flag=flow_v1_loaded_flag,
        flow_v1_roundtrip_diff=flow_v1_roundtrip_diff,
        flow_v1_roundtrip_worst=flow_v1_roundtrip_w,
        threshold=1e-4,
        n_features=len(r0["features"]),
        n_mesh_coords=len(r0["mesh_coords"]),
    )
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise AssertionError(f"Bookmark geometry symmetry test FAILED: {report}")
    return report


# =============================================================================
# 8. CLI Runner for Real Frozen Model + Pure-Weight `flow_v1`
# =============================================================================
def run_on_frozen_model(args: argparse.Namespace) -> Dict[str, Any]:
    set_exact_determinism()
    t_all = time.perf_counter()
    dev = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    )
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
    print(f"[bookmark_geometry] Loading frozen weights ONLY: {args.model_path} on dev={dev} ({gpu_name})", flush=True)

    text_model, lm_head, _, mdtype = load_frozen_weights_only(args.model_path, dev=dev)
    w_pack = extract_head_doors_and_mlps(text_model, lm_head, dev=dev)
    del text_model, lm_head
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[bookmark_geometry] Extracted {w_pack['n_heads']} heads across {w_pack['n_layers']} layers "
        f"(D={w_pack['hidden_size']}, V={w_pack['vocab_size']}, dtype={mdtype}). Running pure-weight geometry...",
        flush=True,
    )

    flow_path = args.flow_dir if args.flow_dir else None
    res = compute_bookmark_head_geometry(
        head_doors=w_pack["head_doors"],
        mlp_blocks=w_pack["mlp_blocks"],
        W_emb_cpu=w_pack["W_emb"],
        W_lm_cpu=w_pack["W_lm"],
        final_gamma=w_pack["final_gamma"],
        flow_bundle=flow_path,
        dev=dev,
        rms_eps=w_pack["rms_eps"],
        vocab_chunk=int(args.vocab_chunk),
        G_gate_dn_precomp=w_pack["G_gate_dn"],
        G_up_dn_precomp=w_pack["G_up_dn"],
        n_layers_override=w_pack["n_layers"],
        hidden_size_override=w_pack["hidden_size"],
    )

    res["meta"]["model_path"] = str(args.model_path)
    res["meta"]["flow_dir"] = str(flow_path) if flow_path else None
    res["meta"]["device"] = gpu_name
    res["meta"]["dtype"] = str(mdtype)
    res["meta"]["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)

    # Verify zero NaNs / Infs before saving
    for grp_name in ("features", "mesh_coords", "h2h_metric"):
        for k, v in res[grp_name].items():
            if not bool(torch.isfinite(v).all().item()):
                raise RuntimeError(f"Non-finite values detected in {grp_name}.{k}!")

    out_pt = args.out_pt
    out_json = args.out_json or str(Path(out_pt).with_suffix(".json"))
    size_mb = atomic_torch_save(res, out_pt, max_mb=10.0)
    res["meta"]["output_pt_mb"] = round(size_mb, 3)

    summary = _write_bookmark_summary_json(res, out_json)
    print(
        f"[bookmark_geometry] DONE in {res['meta']['total_elapsed_sec']}s | "
        f"saved {out_pt} ({size_mb:.3f} MiB < 10 MiB) & {out_json}",
        flush=True,
    )
    return summary


def run_recombine_from_pt(args: argparse.Namespace) -> Dict[str, Any]:
    """Deterministically re-assemble pre-locked `+1/-1` head coordinates from an existing pure-weight `.pt`."""
    set_exact_determinism()
    t0 = time.perf_counter()
    src = safe_torch_load(args.recombine_from_pt, map_location="cpu")
    feats = src["features"]
    coords_t, mesh_coords_t, unsup_axes = assemble_prelocked_head_coords(feats)

    res = dict(src)
    res["coords"] = coords_t
    res["mesh_coords"] = mesh_coords_t
    res["axes"] = dict(
        heads=dict(
            mesh_coords={k: v.clone() for k, v in mesh_coords_t.items()},
            pure_weight_all=unsup_axes,
        )
    )
    res["prelocked_signs"] = dict(
        head_roles=HEAD_ROLE_PRELOCKED_SIGNS,
        canonical_dual=CANONICAL_DUAL_SIGNS,
    )
    meta = dict(src.get("meta", {}))
    meta["coord_version"] = "H2A_prelocked"
    meta["recombined_from"] = str(args.recombine_from_pt)
    meta["recombine_elapsed_sec"] = round(time.perf_counter() - t0, 3)
    res["meta"] = meta

    for grp_name in ("features", "coords", "mesh_coords", "h2h_metric"):
        for k, v in res[grp_name].items():
            if not bool(torch.isfinite(v).all().item()):
                raise RuntimeError(f"Non-finite values detected in {grp_name}.{k}!")

    out_pt = args.out_pt
    out_json = args.out_json or str(Path(out_pt).with_suffix(".json"))
    size_mb = atomic_torch_save(res, out_pt, max_mb=10.0)
    res["meta"]["output_pt_mb"] = round(size_mb, 3)
    summary = _write_bookmark_summary_json(res, out_json)
    print(
        f"[bookmark_geometry] RECOMBINED (H2A) in {meta['recombine_elapsed_sec']}s | "
        f"saved {out_pt} ({size_mb:.3f} MiB < 10 MiB) & {out_json}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Principle 2: Pure-Weight Attention as Bookmarks")
    ap.add_argument("--local_sym_test", action="store_true", help="Run fast Mac CPU symmetry & exactness unit test")
    ap.add_argument(
        "--recombine_from_pt",
        type=str,
        default="",
        help="Optional existing pure-weight bookmark_heads_*.pt to re-assemble pre-locked coords deterministically",
    )
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B", help="Frozen model checkpoint path")
    ap.add_argument("--flow_dir", type=str, default="", help="Path to pure-weight highway_flow output dir or .pt")
    ap.add_argument(
        "--out_pt",
        type=str,
        default=str(SCRIPT_DIR / "out" / "bookmark_heads_v1.pt"),
        help="Compact (< 10 MiB) output .pt path",
    )
    ap.add_argument("--out_json", type=str, default="", help="Optional summary JSON path")
    ap.add_argument("--vocab_chunk", type=int, default=16384, help="Chunk size for bounded-VRAM vocab streaming")
    ap.add_argument("--device", type=str, default="", help="Optional explicit device (cuda/mps/cpu)")
    args = ap.parse_args()

    if args.local_sym_test:
        run_local_symmetry_unit_test()
    elif args.recombine_from_pt:
        run_recombine_from_pt(args)
    else:
        run_on_frozen_model(args)


if __name__ == "__main__":
    main()
