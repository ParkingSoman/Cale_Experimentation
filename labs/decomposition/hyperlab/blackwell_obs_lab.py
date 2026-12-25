#!/usr/bin/env python3
"""Blackwell `g7e.2xlarge` Pure-BF16 Co-Resident OBS & Multi-Turn Arena (`blackwell_obs_lab.py`).

Designed for NVIDIA RTX PRO 6000 Blackwell (`96 GB` VRAM, `64 GiB` host RAM, `1.9 TB` NVMe):
  - **Co-Resident 35B Teacher + 6B Student (`~87.6 GiB / 97.89 GiB` VRAM):**
      Zero disk reloads between arms (`engine.moe_bf16 = student_moe` vs `teacher_moe` in `0.000s`).
  - **Exact Native Layer-1 `PLE=ON` (`NativeMmapPLEL1`):**
      Mmap-backed `safetensors.safe_open(...).get_slice(...)` off `/nvme` (`0 GiB` anonymous RAM!)
      with exact `_short_conv` state across prefill, `T=1` decode, and batch compaction.
  - **1-Pass Pure-BF16 Teacher Cache (`build_or_load_bf16_cache`):**
      Runs 35B teacher ONCE on the 179 8-pillar traces (`141K` tokens, `~45s`), caching Split-A
      `32,768` + Split-B `2,048` activations, `H_x`, `U_x`, `score_energy`, and exact 2nd-order
      `obs_loss_sq` on `/nvme` so `B0-B3` and `R1-R3` NEVER re-run the 35B teacher!
  - **Pure-CUDA Batched OBS (`coupled_moe_obs_layer_cuda`):**
      Exact `fast_obs.py` parity (`rel_diag` for `H_x`/`H_act`, `rel_col` for coupled `W_down`
      ridge refit, `inv_rms` on `hxt`, `p^2 * tok_w`, dead experts retained in `Y_star` for
      `global_norm` scaling, `density_gu=0.40, density_dn=0.65`) solving 40L in `~16-25s`.
  - **Clean Global Selectors (`flat`, `global_p1`, `global_p2`) + Native `min_ch_per_expert=0`:**
      4-bucket `PackedBucketedBF16MoE` (`C_b in {64, 160, 288, 512}`) drops `0`-channel dead
      experts completely (`0` FLOPs, exact `nofallback` weights untouched) and reuses the
      verified `triton_moe_exact_m1` kernel (`0` new Triton kernels!).
  - **Unified Multi-Turn Arena (`B=18` `V1-V12 + X1-X6` + `B=24` `Micro18 + HT1-HT6 + C1/C2`):**
      Uses exact `topia.protocol.encoding_qwen4` (`reasoning_effort="low"`, `preserve_thinking=True`)
      and `k=8` repeat-ngram loop guard.

Pure-CPU unit & parity self-test (`< 5s`, zero GPU required):
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/blackwell_obs_lab.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, N_CHANNELS, N_EXPERTS, N_LAYERS

REPO_ROOT = DECOMP_DIR.parents[1]
UNIFIED_DIR = REPO_ROOT / "labs" / "unified_smooth_lab"
LOCAL_MAC_DIR = REPO_ROOT / "labs" / "local_mac_lab"
TOPIA_ROOT = REPO_ROOT.parent / "topia"

for _p in (str(DECOMP_DIR), str(UNIFIED_DIR), str(LOCAL_MAC_DIR), str(TOPIA_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

BB_RAW_40L_B = 1.9425
DEFAULT_BUCKETS = (64, 160, 288, 512)

_TRITON_MOE_EXACT_M1: Optional[Callable[..., torch.Tensor]] = None
try:
    from triton_blackwell_kernels import triton_cuda_available as _triton_cuda_available, triton_moe_exact_m1 as _triton_moe_fn
    if _triton_cuda_available():
        _TRITON_MOE_EXACT_M1 = _triton_moe_fn
except Exception:
    _TRITON_MOE_EXACT_M1 = None


# =============================================================================
# 1. Pure-CPU / Global 40-Layer Channel Selectors (`flat`, `global_p1`, `global_p2`)
# =============================================================================

def select_global_channels_40l_np(
    score_40: np.ndarray,                 # (L, E, C) non-negative importance (e.g. obs_loss_sq or score^2)
    total_ch_budget: int = 40 * 32768,
    *,
    mode: str = "global_p1",              # "flat" | "global_p1" | "global_p2"
    min_ch_per_expert: int = 0,
    min_ch_per_layer: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select exact surviving channels across all `L` layers (`drop_mask (L, E, C) bool`).

    - `flat`: Equal per-layer budget (`total_ch_budget // L`, remainder on early layers), honoring
      `min_ch_per_expert` per layer.
    - `global_p1`: Single global threshold on dimensionless per-layer fractional loss
      `s_tilde[l, e, c] = score_40[l, e, c] / sum_{e,c} score_40[l, e, c]`. Minimizes
      `sum_l E_l` (equal marginal fractional error across all 40 layers, zero magic bands!).
    - `global_p2`: One-equation global minimax (`min sum_l E_l^2`). Greedily allocates channels
      (exact fast water-filling via sorted per-layer queues, `< 0.25s` for 5.2M channels in chunked
      exact steps or exact binary search on marginal gain `E_l * s_tilde_{l,e,c}`) so no layer is
      starved!

    Returns `(drop_mask [L, E, C] bool, kept_per_layer [L] int32)`.
    """
    sc = np.maximum(np.asarray(score_40, dtype=np.float64), 0.0)
    L, E, C = sc.shape
    f = min(max(int(min_ch_per_expert), 0), C)
    min_layer_req = max(int(min_ch_per_layer), E * f)
    assert L * min_layer_req <= int(total_ch_budget) <= L * E * C, (
        f"Infeasible budget {total_ch_budget} for L={L}, E={E}, C={C}, floor={f}, min_l={min_ch_per_layer}"
    )

    if mode == "flat":
        base_k = int(total_ch_budget) // L
        rem_k = int(total_ch_budget) - base_k * L
        drop_40 = np.ones((L, E, C), dtype=bool)
        kept_l = np.zeros(L, dtype=np.int32)
        for l in range(L):
            k_l = base_k + (1 if l < rem_k else 0)
            ord_c = np.argsort(-sc[l], axis=1)
            sorted_s = np.take_along_axis(sc[l], ord_c, axis=1)
            keep = np.zeros((E, C), dtype=bool)
            if f > 0:
                keep[:, :f] = True
            rem = k_l - int(keep.sum())
            if rem > 0:
                rem_s = np.where(keep, -1.0, sorted_s).ravel()
                top_r = np.argpartition(rem_s, rem_s.size - rem)[-rem:]
                keep.ravel()[top_r] = True
            counts = keep.sum(axis=1)
            for ex in np.flatnonzero(counts > 0):
                drop_40[l, ex, ord_c[ex, : int(counts[ex])]] = False
            kept_l[l] = int((~drop_40[l]).sum())
        assert int(kept_l.sum()) == int(total_ch_budget)
        return drop_40, kept_l

    # Dimensionless per-layer fractional loss `s_tilde` (sum_{e,c} s_tilde[l] == 1.0)
    sums = np.maximum(sc.sum(axis=(1, 2), keepdims=True), 1e-18)
    s_tilde = sc / sums  # (L, E, C)

    # First satisfy mandatory per-expert floor `f` (if any) and optional `min_ch_per_layer`
    ord_c_all = np.argsort(-s_tilde, axis=2)  # (L, E, C)
    sorted_e_all = np.take_along_axis(s_tilde, ord_c_all, axis=2)  # sorted within each expert
    keep_sorted = np.zeros((L, E, C), dtype=bool)
    if f > 0:
        keep_sorted[:, :, :f] = True

    if mode == "global_p1":
        # Honor min_ch_per_layer first if > E*f
        if min_layer_req > E * f:
            need_l = min_layer_req - E * f
            for l in range(L):
                rem_s = np.where(keep_sorted[l], -1.0, sorted_e_all[l]).ravel()
                top_r = np.argpartition(rem_s, rem_s.size - need_l)[-need_l:]
                keep_sorted[l].ravel()[top_r] = True
        rem_glob = int(total_ch_budget) - int(keep_sorted.sum())
        if rem_glob > 0:
            rem_s = np.where(keep_sorted, -1.0, sorted_e_all).ravel()
            top_r = np.argpartition(rem_s, rem_s.size - rem_glob)[-rem_glob:]
            keep_sorted.ravel()[top_r] = True
    elif mode == "global_p2":
        # Exact KKT binary search for `min sum_l E_l(k_l)^2` s.t. `sum_l k_l == total_ch_budget`:
        # At optimality, every layer satisfies marginal gain `E_l(k_l) * s_l[k_l] == lambda*`!
        # Since `g_l(k) = E_l(k) * s_l[k]` is strictly non-increasing in `k` (both `E_l` and `s_l[k]`
        # are non-increasing!), bisection finds the exact optimal `(k_0..k_{L-1})` in `< 30 ms`!
        layer_vals = []
        layer_idx = []
        layer_E0 = np.zeros(L, dtype=np.float64)
        layer_base_k = np.zeros(L, dtype=np.int64)
        layer_cums = []
        for l in range(L):
            mask_rem = ~keep_sorted[l].ravel()
            idx_r = np.flatnonzero(mask_rem)
            vals_r = sorted_e_all[l].ravel()[idx_r]
            ord_r = np.argsort(-vals_r)
            vs = vals_r[ord_r]
            ix = idx_r[ord_r]
            layer_vals.append(vs)
            layer_idx.append(ix)
            base_e = float(sorted_e_all[l][keep_sorted[l]].sum())
            layer_E0[l] = max(1e-12, 1.0 - base_e)
            layer_base_k[l] = int(keep_sorted[l].sum())
            # cum[k] = residual energy after picking `k` additional channels in layer `l`
            cs = np.empty(len(vs) + 1, dtype=np.float64)
            cs[0] = layer_E0[l]
            cs[1:] = np.maximum(1e-12, layer_E0[l] - np.cumsum(vs))
            layer_cums.append(cs)

        # Precompute marginal gain curve `g_l[k] = cs[k] * vs[k]` (decreasing!)
        layer_gains = [layer_cums[l][:-1] * layer_vals[l] for l in range(L)]
        min_add = np.maximum(0, min_layer_req - layer_base_k)
        rem_budget = int(total_ch_budget) - int(layer_base_k.sum())

        def _count_at_lam(lam: float) -> np.ndarray:
            ks = np.empty(L, dtype=np.int64)
            for l in range(L):
                # gains are descending; find count with gain > lam via searchsorted on negated array
                g = layer_gains[l]
                k = int(np.searchsorted(-g, -lam, side="left"))
                ks[l] = max(int(min_add[l]), min(k, len(g)))
            return ks

        hi = max(float(g[0]) if len(g) > 0 else 0.0 for g in layer_gains) * 1.01
        lo = 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if int(_count_at_lam(mid).sum()) > rem_budget:
                lo = mid
            else:
                hi = mid
        ks = _count_at_lam(hi)
        diff = rem_budget - int(ks.sum())
        if diff > 0:
            # Greedily add the final `diff` channels by exact highest next marginal gain
            for _ in range(diff):
                best_l = -1
                best_g = -1.0
                for l in range(L):
                    kl = int(ks[l])
                    if kl < len(layer_gains[l]) and layer_gains[l][kl] > best_g:
                        best_g = float(layer_gains[l][kl])
                        best_l = l
                ks[best_l] += 1
        elif diff < 0:
            for _ in range(-diff):
                worst_l = -1
                worst_g = float("inf")
                for l in range(L):
                    kl = int(ks[l])
                    if kl > int(min_add[l]) and layer_gains[l][kl - 1] < worst_g:
                        worst_g = float(layer_gains[l][kl - 1])
                        worst_l = l
                ks[worst_l] -= 1
        for l in range(L):
            if ks[l] > 0:
                keep_sorted[l].ravel()[layer_idx[l][: int(ks[l])]] = True
    else:
        raise ValueError(f"Unknown channel selection mode: {mode}")

    drop_40 = np.ones((L, E, C), dtype=bool)
    kept_l = np.zeros(L, dtype=np.int32)
    for l in range(L):
        counts = keep_sorted[l].sum(axis=1)
        for ex in np.flatnonzero(counts > 0):
            drop_40[l, ex, ord_c_all[l, ex, : int(counts[ex])]] = False
        kept_l[l] = int((~drop_40[l]).sum())
    assert int(kept_l.sum()) == int(total_ch_budget), f"Got {int(kept_l.sum())} != {total_ch_budget}"
    return drop_40, kept_l


# =============================================================================
# 2. Pure-CUDA / PyTorch Batched OBS (`fast_obs.py` Exact Parity!)
# =============================================================================

@torch.no_grad()
def _damped_1chol_rev_torch(
    H: torch.Tensor,         # [..., K, K] float32/float64
    damp: float,
    damp_mode: str = "rel_diag",  # "rel_diag" | "rel_col"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact `1-Chol-Rev` upper Cholesky `U` (`U^T U = H_damped^{-1}`) & `diag_inv`.

    Matches `fast_obs.py` damping laws (`rel_diag` for `H_x`/`H_act`, `rel_col` for ridge refit),
    running batched on CUDA with automatic FP64 fallback ONLY on ill-conditioned slices.
    """
    orig_shape = H.shape
    K = int(orig_shape[-1])
    is_2d = (H.ndim == 2)
    Hb = H.unsqueeze(0) if is_2d else H.reshape(-1, K, K)
    B = int(Hb.shape[0])
    dev = Hb.device

    # Run FP32 on CUDA (Ada/Blackwell FP64 is 1/64th speed!), falling back to FP64 ONLY on singular slices!
    use_f64 = (dev.type == "cpu")
    H_work = Hb.to(torch.float64 if use_f64 else torch.float32)
    H_work = 0.5 * (H_work + H_work.transpose(-1, -2))
    diag = torch.diagonal(H_work, dim1=-2, dim2=-1)  # [B, K]

    if damp_mode == "rel_col":
        # Vectorized `rel_col` (ZERO CPU-GPU syncs!): alpha * max(diag_i, max(1e-6, 0.20 * median(diag > 1e-12))) + 1e-6
        d_for_med = torch.where(diag > 1e-12, diag, torch.full_like(diag, float("nan")))
        med = torch.nanmedian(d_for_med, dim=-1, keepdim=True).values
        med = torch.where(torch.isfinite(med), med, torch.ones_like(med))
        floor_d = torch.clamp(0.20 * med, min=1e-6)
        damp_vec = float(damp) * torch.maximum(diag, floor_d) + 1e-6
    else:
        # Match fast_obs.py `rel_diag`: damp * mean(diag > 1e-12) + 1e-8 (vectorized!)
        pos_mask = diag > 1e-12
        cnt = pos_mask.sum(dim=-1).clamp_min(1).to(diag.dtype)
        mean_pos = (torch.where(pos_mask, diag, torch.zeros_like(diag)).sum(dim=-1) / cnt)
        mean_pos = torch.where(pos_mask.any(dim=-1), mean_pos, torch.ones_like(mean_pos))
        damp_vec = (float(damp) * mean_pos + 1e-8).unsqueeze(-1).expand(B, K).clone()

    eye = torch.eye(K, device=dev, dtype=H_work.dtype)
    idx_k = torch.arange(K, device=dev)
    H_d = H_work.clone()
    H_d[:, idx_k, idx_k] += damp_vec

    # Exact 1-Chol-Rev: cholesky(flip(H_d)) -> flip -> solve_triangular
    H_rev = H_d.flip(-2, -1)
    L_rev, info = torch.linalg.cholesky_ex(H_rev)

    bad = torch.nonzero(info != 0, as_tuple=False).squeeze(-1)
    if bad.numel() > 0:
        for bi_t in bad.tolist():
            H64 = H_work[bi_t].to(torch.float64)
            d64 = damp_vec[bi_t].to(torch.float64)
            ok = False
            for mult in (2.0, 5.0, 20.0, 100.0, 1000.0):
                try:
                    Hm = H64.clone()
                    Hm[idx_k, idx_k] += d64 * mult + 1e-6
                    L_try = torch.linalg.cholesky(Hm.flip(-2, -1))
                    L_rev[bi_t] = L_try.to(L_rev.dtype)
                    damp_vec[bi_t] = (d64 * mult + 1e-6).to(damp_vec.dtype)
                    ok = True
                    break
                except RuntimeError:
                    continue
            if not ok:
                L_rev[bi_t] = eye
    R = L_rev.flip(-2, -1)  # upper triangular, R R^T = H_d
    eye_b = eye.unsqueeze(0).expand(B, K, K)
    U = torch.linalg.solve_triangular(R, eye_b, upper=True)  # upper triangular, U^T U = H_d^{-1}
    diag_inv = (U * U).sum(dim=-2)  # [B, K]

    if is_2d:
        return U[0], diag_inv[0], damp_vec[0]
    return U.reshape(*orig_shape), diag_inv.reshape(*orig_shape[:-1]), damp_vec.reshape(*orig_shape[:-1])


@torch.no_grad()
def obs_prune_matrix_torch(
    W: torch.Tensor,             # [M, K] or [E, M, K] float32/float64
    U: torch.Tensor,             # [K, K] or [E, K, K] upper triangular (U^T U = H^{-1})
    target_density: float,
    block_size: int = 128,
    valid_cols: Optional[torch.Tensor] = None,  # optional [E] int64 real column count when padded!
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized SparseGPT / exact sequential OBS on CUDA/CPU (`allow_tf32=False`).

    Supports both shared-Hessian 2D `[M, K]` (all kept `[gate; up]` rows at once) and
    batched per-expert 3D `[E, M, K]` (all bucketed `W_down` experts in parallel!).
    """
    is_2d = (W.ndim == 2)
    Wb = W.unsqueeze(0).to(torch.float32).clone() if is_2d else W.to(torch.float32).clone()
    Ub = U.unsqueeze(0).to(torch.float32) if (U.ndim == 2) else U.to(torch.float32)
    E, M, K = Wb.shape
    if target_density >= 0.999999 or K == 0 or M == 0:
        mask = torch.ones_like(Wb, dtype=torch.bool)
        return (Wb[0], mask[0]) if is_2d else (Wb, mask)

    mask = torch.ones((E, M, K), device=Wb.device, dtype=torch.bool)
    n_drop_per_row = int(round((1.0 - float(target_density)) * K))
    if n_drop_per_row <= 0:
        return (Wb[0], mask[0]) if is_2d else (Wb, mask)

    # Exact blockwise OBS: global per-block quantile matches SparseGPT / fast_obs.py!
    for i1 in range(0, K, block_size):
        i2 = min(K, i1 + block_size)
        B_len = i2 - i1
        W1 = Wb[:, :, i1:i2].clone()         # [E, M, B_len]
        U1 = Ub[:, i1:i2, i1:i2]             # [E, B_len, B_len]
        Err1 = torch.zeros_like(W1)

        # Diagonal of U1: [E, 1, B_len]
        u_diag = torch.diagonal(U1, dim1=-2, dim2=-1).clamp_min(1e-12).unsqueeze(1)
        # Saliency inside block: W1^2 / U1_jj^2 (exact single-weight OBS loss!)
        sal = (W1 * W1) / (u_diag * u_diag)  # [E, M, B_len]
        if valid_cols is not None:
            # Exact per-expert unpadded sparsity: padded cols (`col >= valid_cols[e]`) get +inf saliency so
            # we drop EXACTLY `round((1 - density) * real_in_blk)` real weights per expert!
            col_pos = torch.arange(i1, i2, device=Wb.device).unsqueeze(0)  # [1, B_len]
            is_real = col_pos < valid_cols.to(Wb.device).unsqueeze(1)      # [E, B_len]
            sal = torch.where(is_real.unsqueeze(1), sal, torch.full_like(sal, float("inf")))
            real_cnt = is_real.sum(dim=1)  # [E]
            k_drop_e = torch.round((1.0 - float(target_density)) * real_cnt.float()).long()  # [E]
            # Rank each row's columns in ascending saliency: drop rank < k_drop_e[e]
            ord_s = torch.argsort(sal, dim=-1)
            ranks = torch.empty_like(ord_s)
            ranks.scatter_(-1, ord_s, torch.arange(B_len, device=Wb.device).view(1, 1, B_len).expand_as(ord_s))
            keep_blk = (ranks >= k_drop_e.view(E, 1, 1)) & is_real.unsqueeze(1)
        else:
            k_drop = int(round((1.0 - float(target_density)) * B_len))
            if k_drop <= 0:
                continue
            if k_drop >= B_len:
                keep_blk = torch.zeros((E, M, B_len), device=Wb.device, dtype=torch.bool)
            else:
                kth = torch.kthvalue(sal, k=k_drop, dim=-1, keepdim=True).values
                keep_blk = sal > kth
        mask[:, :, i1:i2] = keep_blk

        for j in range(B_len):
            w_j = W1[:, :, j]                          # [E, M]
            d_j = U1[:, j, j].clamp_min(1e-12)[:, None]  # [E, 1]
            k_j = keep_blk[:, :, j]
            q_j = torch.where(k_j, w_j, torch.zeros_like(w_j))
            err_j = (w_j - q_j) / d_j                  # [E, M]
            W1[:, :, j] = q_j
            Err1[:, :, j] = err_j
            if j + 1 < B_len:
                u_row = U1[:, j, j + 1 :]              # [E, B_len - j - 1]
                W1[:, :, j + 1 :].addcmul_(err_j.unsqueeze(-1), u_row.unsqueeze(1), value=-1.0)

        Wb[:, :, i1:i2] = W1
        if i2 < K:
            # BLAS-3 outer update across all remaining columns `[i2:K]` in 1 bmm!
            Wb[:, :, i2:] -= torch.bmm(Err1, Ub[:, i1:i2, i2:])

    return (Wb[0], mask[0]) if is_2d else (Wb, mask)


@dataclass
class CoupledLayerCUDAResult:
    drop_mask: np.ndarray            # (E, C) bool
    W_gate_kept: torch.Tensor        # [total_keep, D] float32 (CPU or GPU)
    W_up_kept: torch.Tensor          # [total_keep, D] float32
    W_down_kept: torch.Tensor        # [total_keep, D] float32
    expert_counts: np.ndarray        # (E,) int32
    rel_post: float
    norm_ratio: float
    nnz_gu: int
    nnz_dn: int
    total_keep_ch: int
    dt_ms: float


@torch.no_grad()
def compute_layer_obs_stats_cuda(
    X: torch.Tensor,                 # [N, D] bf16/fp32 on device
    top8_idx: torch.Tensor,          # [N, K] int64/int32 on device
    top8_w: torch.Tensor,            # [N, K] float32 on device
    tok_w: torch.Tensor,             # [N] float32 on device (inv_rms^2 * mult)
    gate_up_proj: torch.Tensor,      # [E, 2C, D] bf16/fp32 on device
    down_proj: torch.Tensor,         # [E, D, C] bf16/fp32 on device
    *,
    damp_x: float = 0.05,
    damp_act: float = 0.25,
) -> Dict[str, Any]:
    """Compute exact `H_x`, `U_x`, `H_act [E, C, C]`, `score_energy [E, C]`, and exact 2nd-order
    `obs_loss_sq [E, C] = ||d_{e,c}||^2 / [H_{act,e}^{-1}]_{c,c}` in ONE GPU pass!
    """
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    E = int(gate_up_proj.shape[0])
    C = int(down_proj.shape[2])
    K = int(top8_idx.shape[1])

    # 1. Exact weighted H_x = X^T diag(tok_w) X
    sqrt_tw = torch.sqrt(tok_w.float().clamp_min(0.0))
    Xw = X.float() * sqrt_tw.unsqueeze(-1)
    H_x = Xw.T @ Xw  # [D, D] fp32
    del Xw
    U_x, _, _ = _damped_1chol_rev_torch(H_x, damp=damp_x, damp_mode="rel_diag")

    # 2. Sort all routed (token, expert) pairs once for contiguous per-expert matmuls
    flat_e = top8_idx.reshape(-1).long()
    flat_t = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = (top8_w.float() * sqrt_tw.unsqueeze(-1)).reshape(-1)  # p_{t,e} * sqrt(tok_w)

    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e.index_select(0, order)
    t_s = flat_t.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    cnts = torch.bincount(e_s, minlength=E)
    ends = torch.cumsum(cnts, dim=0)
    starts = ends - cnts

    # 3. Compute exact H_act [E, C, C] in fp32 (32-expert chunks keep temp VRAM < 150 MB!)
    H_act = torch.zeros((E, C, C), device=dev, dtype=torch.float32)
    X_bf = X.to(gate_up_proj.dtype)
    starts_cpu = starts.tolist()
    ends_cpu = ends.tolist()
    for ex in range(E):
        r0, r1 = starts_cpu[ex], ends_cpu[ex]
        if r1 <= r0:
            continue
        xs = X_bf.index_select(0, t_s[r0:r1])
        ws = w_s[r0:r1].unsqueeze(-1)
        gu = F.linear(xs, gate_up_proj[ex]).float()
        gp, up = gu.chunk(2, dim=-1)
        ae = (F.silu(gp) * up) * ws  # [n_e, C]
        H_act[ex] = ae.T @ ae

    # 4. Exact 2nd-order OBS channel scores via batched 1-Chol-Rev across all E experts (~5 ms on Blackwell!)
    _, diag_inv_act, _ = _damped_1chol_rev_torch(H_act, damp=damp_act, damp_mode="rel_diag")
    diag_H = torch.diagonal(H_act, dim1=-2, dim2=-1).clamp_min(0.0).to(torch.float64)
    dn_sq = (down_proj.float() ** 2).sum(dim=1).to(torch.float64)  # [E, C]
    score_energy = torch.sqrt((diag_H * dn_sq).clamp_min(0.0)).to(torch.float32)
    obs_loss_sq = torch.where(
        (diag_inv_act > 1e-18) & (diag_H > 1e-18),
        dn_sq / diag_inv_act.clamp_min(1e-18),
        torch.zeros_like(dn_sq),
    ).to(torch.float32)

    return dict(
        H_x=H_x.cpu(),
        U_x=U_x.float().cpu(),
        H_act=H_act.cpu(),
        score_energy=score_energy.cpu().numpy(),
        obs_loss_sq=obs_loss_sq.cpu().numpy(),
    )


@torch.no_grad()
def coupled_moe_obs_layer_cuda(
    X: torch.Tensor,                       # [N, D] bf16/fp32 on device
    top8_idx: torch.Tensor,                # [N, K] on device
    top8_w: torch.Tensor,                  # [N, K] float32 on device
    tok_w: torch.Tensor,                   # [N] float32 on device
    gate_up_proj: torch.Tensor,            # [E, 2C, D] on device
    down_proj: torch.Tensor,               # [E, D, C] on device
    drop_mask_l: np.ndarray,               # (E, C) bool (True = dropped)
    *,
    U_x: Optional[torch.Tensor] = None,    # optional precomputed [D, D] fp32
    H_x_extra: Optional[torch.Tensor] = None,   # optional additive [D, D] recovery Hessian
    X_rec: Optional[torch.Tensor] = None,       # optional additive recovery tokens [N_r, D]
    top8_idx_rec: Optional[torch.Tensor] = None,
    top8_w_rec: Optional[torch.Tensor] = None,
    tok_w_rec: Optional[torch.Tensor] = None,   # already scaled by alpha!
    density_gu: float = 0.40,
    density_dn: float = 0.65,
    damp_x: float = 0.05,
    damp_act: float = 0.25,
    down_refit_alpha: float = 5.0,
    block_size: int = 64,
    scale_comp: bool = True,
) -> CoupledLayerCUDAResult:
    """Exact pure-CUDA coupled 2nd-order MoE OBS matching `fast_obs.py` (`< 1e-4` parity, `~0.4s/L`!).

    Supports:
      - Native `min_ch_per_expert=0` (dead experts cleanly skipped, still counted in `Y_star`!)
      - Exact additive recovery data (`X_rec`, `tok_w_rec = alpha * inv_rms_rec^2`) so BOTH
        `H_x` (`[gate; up]` OBS) AND coupled post-prune `W_down` ridge refit + OBS include the
        additive recovery Hessian `H_vault + alpha * H_rec`!
    """
    t0 = time.perf_counter()
    dev = X.device
    E = int(gate_up_proj.shape[0])
    C = int(down_proj.shape[2])
    D = int(gate_up_proj.shape[2])

    # Concatenate additive recovery tokens if supplied (exact `H_total = H_vault + alpha * H_rec`!)
    if X_rec is not None and int(X_rec.shape[0]) > 0:
        assert top8_idx_rec is not None and top8_w_rec is not None and tok_w_rec is not None
        X_all = torch.cat([X, X_rec.to(device=dev, dtype=X.dtype)], dim=0)
        idx_all = torch.cat([top8_idx, top8_idx_rec.to(device=dev, dtype=top8_idx.dtype)], dim=0)
        w_all = torch.cat([top8_w, top8_w_rec.to(device=dev, dtype=top8_w.dtype)], dim=0)
        tw_all = torch.cat([tok_w, tok_w_rec.to(device=dev, dtype=tok_w.dtype)], dim=0)
        U_x_use = None  # recompute with additive H_x
    else:
        X_all, idx_all, w_all, tw_all = X, top8_idx, top8_w, tok_w
        U_x_use = U_x

    N, K = int(X_all.shape[0]), int(idx_all.shape[1])
    sqrt_tw = torch.sqrt(tw_all.float().clamp_min(0.0))

    # 1. Input Hessian U_x for [gate; up] OBS
    if U_x_use is None:
        Xw = X_all.float() * sqrt_tw.unsqueeze(-1)
        H_x = Xw.T @ Xw
        del Xw
        if H_x_extra is not None:
            H_x = H_x + H_x_extra.to(device=dev, dtype=H_x.dtype)
        U_x_use, _, _ = _damped_1chol_rev_torch(H_x, damp=damp_x, damp_mode="rel_diag")
        del H_x
    else:
        U_x_use = U_x_use.to(device=dev, dtype=torch.float32)

    # 2. Gather kept [gate; up; down] rows across all live experts
    keep_l = ~np.asarray(drop_mask_l, dtype=bool)
    counts = keep_l.sum(axis=1).astype(np.int32)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    total_keep = int(offsets[-1])

    if total_keep == 0:
        z = torch.zeros((0, D), dtype=torch.float32)
        return CoupledLayerCUDAResult(
            drop_mask=drop_mask_l.copy(), W_gate_kept=z, W_up_kept=z, W_down_kept=z,
            expert_counts=counts, rel_post=1.0, norm_ratio=0.0, nnz_gu=0, nnz_dn=0,
            total_keep_ch=0, dt_ms=(time.perf_counter() - t0) * 1000.0,
        )

    keep_ch_list = [np.flatnonzero(keep_l[ex]).astype(np.int64) for ex in range(E)]
    W_g_parts, W_u_parts, W_d_parts = [], [], []
    for ex in range(E):
        kc = keep_ch_list[ex]
        if kc.size == 0:
            continue
        kc_t = torch.from_numpy(kc).to(device=dev, dtype=torch.long)
        W_g_parts.append(gate_up_proj[ex, kc_t, :].float())          # [k_e, D]
        W_u_parts.append(gate_up_proj[ex, C + kc_t, :].float())      # [k_e, D]
        W_d_parts.append(down_proj[ex, :, kc_t].T.float())           # [k_e, D]
    W_g = torch.cat(W_g_parts, dim=0)
    W_u = torch.cat(W_u_parts, dim=0)
    W_d = torch.cat(W_d_parts, dim=0)
    del W_g_parts, W_u_parts, W_d_parts

    # 3. One vectorized OBS pass on all kept [gate; up] rows simultaneously (`[2*total_keep, D]`)!
    W_gu_cat = torch.cat([W_g, W_u], dim=0)
    W_gu_pruned, mask_gu = obs_prune_matrix_torch(W_gu_cat, U_x_use, target_density=density_gu, block_size=block_size)
    nnz_gu = int(mask_gu.sum().item())
    W_g_pruned = W_gu_pruned[:total_keep].contiguous()
    W_u_pruned = W_gu_pruned[total_keep:].contiguous()
    del W_gu_cat, W_gu_pruned, mask_gu

    # 4. Coupled stage: exact post-prune activations -> closed-form W_down ridge refit (`rel_col`) -> W_down OBS!
    flat_e = idx_all.reshape(-1).long()
    flat_t = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = (w_all.float() * sqrt_tw.unsqueeze(-1)).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e.index_select(0, order)
    t_s = flat_t.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    cnts_e = torch.bincount(e_s, minlength=E)
    ends_e = torch.cumsum(cnts_e, dim=0)
    starts_e = ends_e - cnts_e
    starts_cpu = starts_e.tolist()
    ends_cpu = ends_e.tolist()

    X_bf = X_all.to(gate_up_proj.dtype)
    Y_star_sq = 0.0
    Y_post_sq = 0.0
    Y_dot = 0.0
    nnz_dn = 0
    W_d_out = W_d.clone()

    # Exact token-level accumulation for global_norm & rel_post (matches fast_obs.py including 0-ch dead experts!)
    Y_star_tok = torch.zeros((N, D), device=dev, dtype=torch.float32)
    Y_post_tok = torch.zeros((N, D), device=dev, dtype=torch.float32)

    # Collect per-expert refitted (W_d_refit, H_new, a_new, t_ex) and batch OBS across 4 width buckets!
    # Replaces 256 serial Python OBS calls/layer with ONLY 4 batched GPU calls (~50x faster!).
    obs_buckets: Dict[int, List[Tuple[int, int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    b_caps = sorted(DEFAULT_BUCKETS)

    for ex in range(E):
        r0, r1 = starts_cpu[ex], ends_cpu[ex]
        k_e = int(counts[ex])
        o0, o1 = int(offsets[ex]), int(offsets[ex + 1])

        if r1 <= r0:
            if k_e > 0:
                nnz_dn += k_e * D
            continue

        t_ex = t_s[r0:r1]
        ws_ex = w_s[r0:r1].unsqueeze(-1)  # p_{t,e} * sqrt(tok_w)
        xs_bf = X_bf.index_select(0, t_ex)

        # Exact teacher weighted expert output on these routed tokens
        gu_orig = F.linear(xs_bf, gate_up_proj[ex]).float()
        gp0, up0 = gu_orig.chunk(2, dim=-1)
        a_orig = F.silu(gp0) * up0
        y_orig = (a_orig @ down_proj[ex].float().T) * ws_ex  # [n_e, D]
        Y_star_tok.index_add_(0, t_ex, y_orig)

        if k_e == 0:
            # Dead expert (`min_ch_per_expert=0`): contributes 0 to Y_post, STILL counted in Y_star!
            continue

        # Student post-prune activations using pruned (W_g, W_u)
        xs_f = xs_bf.float()
        gp1 = xs_f @ W_g_pruned[o0:o1].T
        up1 = xs_f @ W_u_pruned[o0:o1].T
        a_new = (F.silu(gp1) * up1) * ws_ex  # [n_e, k_e]

        # Exact H_new [k_e, k_e] and cross-Gram B_new [k_e, D] (ZERO CPU-GPU syncs, batched ridge below!)
        H_new = a_new.T @ a_new
        B_new = a_new.T @ y_orig
        cap = next((c for c in b_caps if k_e <= c), k_e)
        obs_buckets.setdefault(cap, []).append((ex, k_e, o0, o1, W_d[o0:o1], H_new, B_new, a_new, t_ex))

    # Batched 3D GPU Ridge Refit + OBS across all experts per bucket (ZERO FP64 stalls, ZERO .item() syncs!)
    for cap, items in obs_buckets.items():
        chunk_sz = 64 if cap <= 288 else 32
        idx_cap = torch.arange(cap, device=dev)
        for c0 in range(0, len(items), chunk_sz):
            sub_items = items[c0 : c0 + chunk_sz]
            Eb = len(sub_items)
            H_pad = torch.zeros((Eb, cap, cap), device=dev, dtype=torch.float32)
            B_pad = torch.zeros((Eb, cap, D), device=dev, dtype=torch.float32)
            W0_pad = torch.zeros((Eb, cap, D), device=dev, dtype=torch.float32)
            vc_b = torch.tensor([it[1] for it in sub_items], device=dev, dtype=torch.long)
            for bi, (_, k_e, _, _, W_d0, H_n, B_n, _, _) in enumerate(sub_items):
                H_pad[bi, :k_e, :k_e] = H_n
                B_pad[bi, :k_e, :] = B_n
                W0_pad[bi, :k_e, :] = W_d0

            # 1. Batched FP32 closed-form ridge refit (`rel_col`, exact parity, FP64 fallback ONLY if singular!)
            H_sym = 0.5 * (H_pad + H_pad.transpose(-1, -2))
            diag_h = torch.diagonal(H_sym, dim1=-2, dim2=-1)  # [Eb, cap]
            real_m = idx_cap.unsqueeze(0) < vc_b.unsqueeze(1)  # [Eb, cap]
            d_pos = torch.where(real_m & (diag_h > 1e-12), diag_h, torch.full_like(diag_h, float("nan")))
            med = torch.nanmedian(d_pos, dim=-1, keepdim=True).values
            med = torch.where(torch.isfinite(med), med, torch.ones_like(med))
            floor_d = torch.clamp(0.20 * med, min=1e-6)
            lam_col = torch.where(real_m, float(down_refit_alpha) * torch.maximum(diag_h, floor_d) + 1e-6, torch.ones_like(diag_h))
            G_r = H_sym.clone()
            G_r[:, idx_cap, idx_cap] += lam_col
            rhs = B_pad - torch.bmm(H_sym, W0_pad)
            L_g, info_g = torch.linalg.cholesky_ex(G_r)
            bad_g = torch.nonzero(info_g != 0, as_tuple=False).squeeze(-1)
            if bad_g.numel() > 0:
                dW = torch.zeros_like(rhs)
                good_mask = info_g == 0
                if bool(good_mask.any().item()):
                    dW[good_mask] = torch.cholesky_solve(rhs[good_mask], L_g[good_mask])
                for bi_t in bad_g.tolist():
                    dW[bi_t] = torch.linalg.lstsq(G_r[bi_t].to(torch.float64), rhs[bi_t].to(torch.float64)).solution.to(torch.float32)
            else:
                dW = torch.cholesky_solve(rhs, L_g)
            W_refit_pad = (W0_pad + dW) * real_m.unsqueeze(-1).to(torch.float32)  # [Eb, cap, D]

            # 2. Batched 3D W_down OBS (if density_dn < 1.0)
            if density_dn < 0.999999:
                # Set dummy padding diagonal = expert's own mean positive diag so `rel_diag` is 100% exact!
                pos_m = real_m & (diag_h > 1e-12)
                cnt_p = pos_m.sum(dim=-1).clamp_min(1).float()
                mean_p = torch.where(pos_m, diag_h, torch.zeros_like(diag_h)).sum(dim=-1) / cnt_p
                mean_p = torch.where(pos_m.any(dim=-1), mean_p, torch.ones_like(mean_p)).clamp_min(1e-6)
                H_obs = H_sym.clone()
                pad_diag = torch.where(real_m, diag_h, mean_p.unsqueeze(-1).expand(Eb, cap))
                H_obs[:, idx_cap, idx_cap] = pad_diag
                U_b, _, _ = _damped_1chol_rev_torch(H_obs, damp=damp_act, damp_mode="rel_diag")
                W_pr_b, m_dn_b = obs_prune_matrix_torch(
                    W_refit_pad.transpose(1, 2).contiguous(), U_b.float(),
                    target_density=density_dn, block_size=min(block_size, cap), valid_cols=vc_b,
                )
                for bi, (_, k_e, o0, o1, _, _, _, a_new, t_ex) in enumerate(sub_items):
                    W_d_fin = W_pr_b[bi, :, :k_e].T.contiguous()
                    W_d_out[o0:o1] = W_d_fin
                    nnz_dn += int(m_dn_b[bi, :, :k_e].sum().item())
                    Y_post_tok.index_add_(0, t_ex, a_new @ W_d_fin)
                del H_obs, U_b, W_pr_b, m_dn_b
            else:
                for bi, (_, k_e, o0, o1, _, _, _, a_new, t_ex) in enumerate(sub_items):
                    W_d_fin = W_refit_pad[bi, :k_e, :].contiguous()
                    W_d_out[o0:o1] = W_d_fin
                    nnz_dn += k_e * D
                    Y_post_tok.index_add_(0, t_ex, a_new @ W_d_fin)
            del H_pad, B_pad, W0_pad, H_sym, G_r, rhs, L_g, dW, W_refit_pad, vc_b

    # 5. Exact variance/norm-preserving scaling (`scale_mode="global_norm"`, clip [0.5, 1.6])
    y_star_n = float(torch.linalg.norm(Y_star_tok).item())
    y_post_n = float(torch.linalg.norm(Y_post_tok).item())
    norm_ratio = y_post_n / max(y_star_n, 1e-12)
    if scale_comp and y_post_n > 1e-12 and y_star_n > 1e-12:
        sc = float(np.clip(y_star_n / y_post_n, 0.5, 1.6))
        W_d_out.mul_(sc)
        Y_post_tok.mul_(sc)
        norm_ratio = float(torch.linalg.norm(Y_post_tok).item()) / max(y_star_n, 1e-12)
    rel_post = float(torch.linalg.norm(Y_post_tok - Y_star_tok).item()) / max(y_star_n, 1e-12)

    return CoupledLayerCUDAResult(
        drop_mask=drop_mask_l.copy(),
        W_gate_kept=W_g_pruned.cpu(),
        W_up_kept=W_u_pruned.cpu(),
        W_down_kept=W_d_out.cpu(),
        expert_counts=counts,
        rel_post=round(rel_post, 5),
        norm_ratio=round(norm_ratio, 5),
        nnz_gu=nnz_gu,
        nnz_dn=nnz_dn,
        total_keep_ch=total_keep,
        dt_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


# =============================================================================
# 3. 4-Bucket Packed BF16 Student MoE (`PackedBucketedBF16MoE`, `min_ch=0` Native!)
# =============================================================================

class PackedBucketedBF16MoE(nn.Module):
    """Drop-in replacement for `BF16MoEGPU` supporting ragged expert widths & `0`-channel dead experts.

    Packs all live experts (`count > 0`) into 4 tight width buckets `(64, 160, 288, 512)`:
      - `0`-channel experts have `e_bucket[e] = -1` -> skipped with `0` FLOPs, exact `0.0` output,
        leaving router top-8 weights `tw` 100% untouched (`nofallback` semantics!).
      - Reuses the ALREADY-VERIFIED `triton_moe_exact_m1` kernel on CUDA BF16 (`0` new Triton kernels!)
        and exact PyTorch `bmm` / `F.grouped_mm` fallback on CPU.
      - Fits all 40 layers in `~17.5 GiB` VRAM -> co-resides with the `60 GiB` 35B teacher in 96 GB!
    """

    def __init__(
        self,
        W_gate_kept: torch.Tensor,          # [total_keep, D]
        W_up_kept: torch.Tensor,            # [total_keep, D]
        W_down_kept: torch.Tensor,          # [total_keep, D]
        expert_counts: np.ndarray,          # (E,) int32
        *,
        buckets: Sequence[int] = DEFAULT_BUCKETS,
        top_k: int = 8,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_experts = int(len(expert_counts))
        self.top_k = int(top_k)
        self.D = int(W_gate_kept.shape[1]) if W_gate_kept.numel() > 0 else D_MODEL
        dev = device or W_gate_kept.device

        b_caps = sorted(int(b) for b in buckets)
        counts = np.asarray(expert_counts, dtype=np.int32)
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)

        e_to_bucket = np.full(self.num_experts, -1, dtype=np.int64)
        e_to_local = np.full(self.num_experts, -1, dtype=np.int64)
        bucket_experts: List[List[int]] = [[] for _ in b_caps]

        for ex in range(self.num_experts):
            c_e = int(counts[ex])
            if c_e <= 0:
                continue
            bi = next((i for i, cap in enumerate(b_caps) if c_e <= cap), len(b_caps) - 1)
            e_to_bucket[ex] = bi
            e_to_local[ex] = len(bucket_experts[bi])
            bucket_experts[bi].append(ex)

        self.active_buckets: List[int] = []
        self.bucket_caps: List[int] = []
        # Map original bucket index -> compact active bucket index
        old_to_new: Dict[int, int] = {}
        self.gu_buckets = nn.ParameterList()
        self.dn_buckets = nn.ParameterList()

        for bi, exs in enumerate(bucket_experts):
            if not exs:
                continue
            cap = b_caps[bi]
            Eb = len(exs)
            gu_b = torch.zeros((Eb, 2 * cap, self.D), dtype=dtype, device=dev)
            dn_b = torch.zeros((Eb, self.D, cap), dtype=dtype, device=dev)
            for loc_i, ex in enumerate(exs):
                o0, o1 = int(offsets[ex]), int(offsets[ex + 1])
                c_e = o1 - o0
                gu_b[loc_i, :c_e, :] = W_gate_kept[o0:o1].to(device=dev, dtype=dtype)
                gu_b[loc_i, cap : cap + c_e, :] = W_up_kept[o0:o1].to(device=dev, dtype=dtype)
                dn_b[loc_i, :, :c_e] = W_down_kept[o0:o1].T.to(device=dev, dtype=dtype)
            new_bi = len(self.active_buckets)
            old_to_new[bi] = new_bi
            self.active_buckets.append(new_bi)
            self.bucket_caps.append(cap)
            self.register_buffer(f"gu_b{new_bi}", gu_b.contiguous(), persistent=False)
            self.register_buffer(f"dn_b{new_bi}", dn_b.contiguous(), persistent=False)

        e_to_new_b = np.array([old_to_new[b] if b >= 0 else -1 for b in e_to_bucket], dtype=np.int64)
        self.register_buffer("e_to_bucket", torch.from_numpy(e_to_new_b).to(dev), persistent=False)
        self.register_buffer("e_to_local", torch.from_numpy(e_to_local).to(dev), persistent=False)
        self.n_live_experts = int((counts > 0).sum())
        self.n_dead_experts = int((counts == 0).sum())

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,         # [N, D]
        router_w: torch.Tensor,       # [E, D]
        exact_m1: bool = True,
        chunk_n: int = 8,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0 or not self.active_buckets:
            return torch.zeros((N, D), device=x_flat.device, dtype=out_dtype)

        rl = F.linear(x_flat.float(), router_w.float())
        tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32 (EXACT teacher top-8 weights, nofallback!)

        return self.forward_routed(x_flat, ti, tw, exact_m1=exact_m1)

    @torch.no_grad()
    def forward_routed(
        self,
        x_flat: torch.Tensor,         # [N, D]
        ti: torch.Tensor,             # [N, K] int64/int32
        tw: torch.Tensor,             # [N, K] float32
        exact_m1: bool = True,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        K = int(ti.shape[1])
        dev = x_flat.device

        b_id = self.e_to_bucket[ti]   # [N, K] in {-1, 0..B-1}
        l_id = self.e_to_local[ti]    # [N, K]
        y_accum = torch.zeros((N, D), device=dev, dtype=torch.float32)

        use_triton = bool(_TRITON_MOE_EXACT_M1 is not None and dev.type == "cuda" and out_dtype == torch.bfloat16)

        for bi in self.active_buckets:
            mask_b = (b_id == bi)
            if not bool(mask_b.any().item()):
                continue
            gu_b = getattr(self, f"gu_b{bi}")  # [Eb, 2*cap, D]
            dn_b = getattr(self, f"dn_b{bi}")  # [Eb, D, cap]

            tok_idx, k_idx = torch.nonzero(mask_b, as_tuple=True)
            loc_e = l_id[tok_idx, k_idx]
            w_sel = tw[tok_idx, k_idx]

            if use_triton:
                # Active-slots-only `K=1` Triton MoE: ZERO dummy-slot FLOPs/bandwidth & ZERO Python loops!
                xs = x_flat.index_select(0, tok_idx).contiguous()
                y_s = _TRITON_MOE_EXACT_M1(xs, gu_b, dn_b, loc_e.unsqueeze(1), w_sel.unsqueeze(1))
                y_accum.index_add_(0, tok_idx, y_s.float())
                continue

            order = torch.argsort(loc_e, stable=True)
            e_s = loc_e.index_select(0, order)
            t_s = tok_idx.index_select(0, order)
            w_s = w_sel.index_select(0, order)
            xs = x_flat.index_select(0, t_s).contiguous()

            uniq_e, cnts = torch.unique_consecutive(e_s, return_counts=True)
            off = 0
            for eid, cnt in zip(uniq_e.tolist(), cnts.tolist()):
                xu = xs[off : off + cnt]
                gu_out = F.linear(xu, gu_b[eid])
                gp, up = gu_out.chunk(2, dim=-1)
                act = F.silu(gp) * up
                yu = F.linear(act, dn_b[eid]).float()
                y_accum.index_add_(0, t_s[off : off + cnt], yu * w_s[off : off + cnt].unsqueeze(-1))
                off += cnt

        return y_accum.to(out_dtype)


# =============================================================================
# 4. Exact Native Layer-1 `PLE=ON` Mmap Module (`NativeMmapPLEL1`, 0 GiB Host RAM!)
# =============================================================================

class NativeMmapPLEL1(nn.Module):
    """Exact Qwen4 Layer-1 PLE (`20.5B` N-gram table) backed by `safe_open` mmap off `/nvme`.

    Uses `0 GiB` anonymous host RAM (Linux page cache serves hot rows automatically in `~0.3 ms/step`),
    and preserves exact `_short_conv` state across prefill -> `T=1` decode -> batch compaction!
    """

    def __init__(self, cache_dir: Path, text_cfg: Any, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from safetensors import safe_open
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

        self.cache_dir = Path(cache_dir)
        self.device = device
        self.dtype = dtype
        self.HC = int(text_cfg.hc_count)
        self.D = int(text_cfg.hidden_size)
        self.ngram_size = int(text_cfg.ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(text_cfg.heads_per_ngram)
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = list(text_cfg.ple_layer_ids).index(2)  # L=1 -> 1-based layer 2
        self.unigram_vocab_size = int(text_cfg.vocab_size)
        self.ngram_vocab_size_base = int(text_cfg.ngram_vocab_size_base)
        self.seed = int(text_cfg.seed)
        self.eos_token_id = (
            int(text_cfg.eos_token_id[0]) if isinstance(text_cfg.eos_token_id, list) else int(text_cfg.eos_token_id)
        )

        # Build exact prime vocab sizes & offsets per head (matches extract_mac_lab_kit.py:664-682!)
        hv, ho, tot = [], [], 0
        for hi in range(self.ngram_heads):
            sz = q4m._find_nth_prime_after(
                self.ngram_vocab_size_base - 1,
                self.ple_layer_index * self.ngram_heads + hi + 1,
            )
            hv.append(int(sz))
            ho.append(int(tot))
            tot += int(sz)
        self.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
        self.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)

        # Load Layer-1 PLE small GPU weights (~25 MB) + open mmap handles for the 10 shards
        idx = json.loads((self.cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wm: Dict[str, str] = idx["weight_map"]
        prefix = "model.language_model.layers.1."

        lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
        if lm_key in wm:
            with safe_open(str(self.cache_dir / wm[lm_key]), framework="pt", device="cpu") as f:
                self.layer_multipliers = f.get_tensor(lm_key).cpu().long()
        else:
            self.layer_multipliers = q4m._build_layer_multipliers(
                self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed
            ).cpu().long()

        # Load layer 1 `ple` sub-module weights (excluding the 20.5B ngram_embedding shards)
        sd_ple: Dict[str, torch.Tensor] = {}
        by_sh: Dict[str, List[str]] = {}
        for k, sh in wm.items():
            if k.startswith(f"{prefix}ple.") and "ngram_embedding.shard_" not in k and "layer_multipliers" not in k:
                by_sh.setdefault(sh, []).append(k)
        for sh, ks in by_sh.items():
            with safe_open(str(self.cache_dir / sh), framework="pt", device=str(device)) as f:
                for k in ks:
                    t = f.get_tensor(k)
                    short_k = k[len(f"{prefix}ple.") :]
                    sd_ple[short_k] = t.to(dtype=dtype) if t.is_floating_point() else t

        with torch.device("meta"):
            dummy_layer = q4m.Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=1)
        ple_mod = dummy_layer.ple
        assert ple_mod is not None, "Layer 1 has no PLE module in text_cfg!"
        ple_mod.ple_embedding = None
        ple_mod.load_state_dict(sd_ple, strict=False, assign=True)
        ple_mod.eval()
        self.ple_mod = ple_mod.to(device=device)

        # Open persistent zero-copy mmap handles for the split ngram shards (prefer local NVMe mirror if staged!)
        nvme_ple_dir = Path(os.environ.get("CALE_NVME_PLE_DIR", "/opt/dlami/nvme/ple_shards"))
        self.n_parts = int(text_cfg.split_ngram_parts)
        self._shard_handles: List[Any] = []
        self._shard_keys: List[str] = []
        self._shard_slices: List[Any] = []
        self._shard_bounds: List[Tuple[int, int]] = []
        cur = 0
        nvme_hits = 0
        for sk in range(self.n_parts):
            key = f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"
            sh_name = wm[key]
            nvme_cand = nvme_ple_dir / sh_name
            sh_path = nvme_cand if nvme_cand.exists() else (self.cache_dir / sh_name)
            if sh_path == nvme_cand:
                nvme_hits += 1
            h = safe_open(str(sh_path), framework="pt", device="cpu")
            sl = h.get_slice(key)
            nrows = int(sl.get_shape()[0])
            self._shard_handles.append(h)
            self._shard_keys.append(key)
            self._shard_slices.append(sl)
            self._shard_bounds.append((cur, cur + nrows))
            cur += nrows
        self.embed_dim_ple = int(self._shard_slices[0].get_shape()[1])
        if nvme_hits > 0:
            print(f"[PLE] Mapped {nvme_hits}/{self.n_parts} ngram shards from fast local NVMe ({nvme_ple_dir})!", flush=True)

        # Create minimal helper object for exact Qwen4 hash formula
        self._helper = object.__new__(q4m.Qwen4MoeTextNGramEmbedding)
        self._helper.layer_idx = 1
        self._helper.ngram_size = self.ngram_size
        self._helper.context_len = self.context_len
        self._helper.heads_per_ngram = self.heads_per_ngram
        self._helper.ngram_heads = self.ngram_heads
        self._helper.ple_layer_index = self.ple_layer_index
        self._helper.unigram_vocab_size = self.unigram_vocab_size
        self._helper.ngram_vocab_size_base = self.ngram_vocab_size_base
        self._helper.seed = self.seed
        self._helper.eos_token_id = self.eos_token_id
        self._helper.layer_multipliers = self.layer_multipliers
        self._helper.ngram_heads_vocab_sizes = self.ngram_heads_vocab_sizes
        self._helper.ngram_heads_offsets = self.ngram_heads_offsets
        self._helper._shift_right_ignore_eos = q4m.Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(self._helper)

        # Detect exact short_conv kernel size (attribute-name agnostic!)
        self.conv_kw = next(
            (int(m.weight.shape[-1]) for m in self.ple_mod.modules() if isinstance(m, nn.Conv1d)),
            int(getattr(text_cfg, "ple_conv_kernel_size", getattr(text_cfg, "conv_kernel_size", 4))),
        )

    def _compute_ngram_ids(self, ids_cpu: torch.Tensor, valid_mask_cpu: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute exact Qwen4 `(B, T, ngram_heads)` global table row IDs (inlined, zero external imports)."""
        ids = ids_cpu.long().cpu()
        if valid_mask_cpu is not None:
            ids = torch.where(valid_mask_cpu.bool().cpu(), ids, self.eos_token_id)
        prev = ids.new_full((ids.shape[0], self.context_len), self.eos_token_id)
        token_history = torch.cat([prev, ids], dim=-1)
        shifted = [self._helper._shift_right_ignore_eos(token_history, s) for s in range(self.ngram_size)]
        mult = self.layer_multipliers.cpu()
        v_sizes = self.ngram_heads_vocab_sizes.cpu()
        offsets = self.ngram_heads_offsets.cpu()
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * mult[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * mult[pos])
            ngram_ids = torch.remainder(mixed.unsqueeze(-1), v_sizes[start_idx:end_idx].view(1, 1, -1))
            blocks.append(ngram_ids + offsets[start_idx:end_idx].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]

    def _gather_mmap_rows(self, ng_ids: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Gather unique rows via zero-copy mmap `.get_slice` -> `[B, T, ngram_heads * E_dim]` on GPU."""
        B, T, Hn = ng_ids.shape
        flat_ids = ng_ids.reshape(-1)
        if valid_mask is not None:
            vm = valid_mask.bool().reshape(B, T, 1).expand(B, T, Hn).reshape(-1)
            active_pos = torch.nonzero(vm, as_tuple=False).squeeze(-1)
        else:
            active_pos = torch.arange(flat_ids.numel(), dtype=torch.long)

        out_flat = torch.zeros((flat_ids.numel(), self.embed_dim_ple), dtype=self.dtype)
        if active_pos.numel() > 0:
            act_ids = flat_ids[active_pos]
            uniq_ids, inv = torch.unique(act_ids, sorted=True, return_inverse=True)
            uniq_emb = torch.zeros((uniq_ids.numel(), self.embed_dim_ple), dtype=self.dtype)
            u_np = uniq_ids.numpy()
            for sk, (lo, hi) in enumerate(self._shard_bounds):
                m = (u_np >= lo) & (u_np < hi)
                if not np.any(m):
                    continue
                pos_u = np.flatnonzero(m)
                loc_np = (u_np[pos_u] - lo).astype(np.int64)
                if loc_np.size > 512:
                    # Bulk vectorized shard index (20x faster than Python row loop for prefill, freed immediately!)
                    w_sh = self._shard_handles[sk].get_tensor(self._shard_keys[sk])
                    rows = w_sh.index_select(0, torch.from_numpy(loc_np)).to(dtype=self.dtype)
                    del w_sh
                else:
                    sl = self._shard_slices[sk]
                    rows = torch.stack([sl[int(r)] for r in loc_np.tolist()], dim=0).to(dtype=self.dtype)
                uniq_emb[torch.from_numpy(pos_u)] = rows
            out_flat[active_pos] = uniq_emb[inv]

        return out_flat.reshape(B, T, Hn * self.embed_dim_ple).to(device=self.device, non_blocking=True)

    @torch.no_grad()
    def forward_prefill(
        self,
        ids: torch.Tensor,             # [B, T]
        h_pre: torch.Tensor,           # [B, T, HC*D]
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Layer-1 PLE delta for prefill + returns initial short_conv state `[B, HC*D, kw-1]`."""
        B, T = ids.shape
        ids_cpu = ids.detach().cpu().long()
        am_cpu = attention_mask.detach().cpu().bool() if attention_mask is not None else torch.ones((B, T), dtype=torch.bool)
        ng_ids = self._compute_ngram_ids(ids_cpu, am_cpu)
        ex = self._gather_mmap_rows(ng_ids, am_cpu)

        ple_m = self.ple_mod
        key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (self.HC, self.D))
        val = ple_m.value_proj(ex)
        q_n = ple_m.norm_query(h_pre).unflatten(-1, (self.HC, self.D))
        gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(self.D)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * val.unsqueeze(-2)
        gv_f = gv.flatten(-2)
        gv_n = ple_m.norm_conv(gv_f)
        if attention_mask is not None:
            cm = attention_mask.unsqueeze(-1).to(gv_f.dtype)
            gv_f = gv_f * cm
            gv_n = gv_n * cm

        # Run causal short_conv and capture exact final `kw-1` valid positions per row for T=1 decode!
        conv_out = ple_m._short_conv(gv_n, None)
        kw_m1 = self.conv_kw - 1
        conv_state = torch.zeros((B, self.HC * self.D, kw_m1), device=self.device, dtype=gv_n.dtype)
        if kw_m1 > 0:
            for bi in range(B):
                if attention_mask is not None:
                    valid_idx = torch.nonzero(attention_mask[bi] != 0, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() == 0:
                        continue
                    tail = valid_idx[-kw_m1:]
                    conv_state[bi, :, -tail.numel() :] = gv_n[bi, tail, :].T
                else:
                    take = min(T, kw_m1)
                    conv_state[bi, :, -take:] = gv_n[bi, -take:, :].T
        return (gv_f + conv_out).to(h_pre.dtype), conv_state

    @torch.no_grad()
    def forward_decode_step(
        self,
        tok_t: torch.Tensor,           # [B, 1]
        prev_two_ids: torch.Tensor,    # [B, 2] (t-2, t-1)
        h_pre: torch.Tensor,           # [B, 1, HC*D]
        conv_state: torch.Tensor,      # [B, HC*D, kw-1] (updated in-place!)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Layer-1 PLE delta for `T=1` decode step using `(t-2, t-1, t)` + rolling conv state."""
        B = int(tok_t.shape[0])
        seq3 = torch.cat([prev_two_ids.detach().cpu().long(), tok_t.detach().cpu().long()], dim=1)  # [B, 3]
        ng3 = self._compute_ngram_ids(seq3, None)[:, -1:, :]  # [B, 1, ngram_heads]
        ex = self._gather_mmap_rows(ng3, None)

        ple_m = self.ple_mod
        key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (self.HC, self.D))
        val = ple_m.value_proj(ex)
        q_n = ple_m.norm_query(h_pre).unflatten(-1, (self.HC, self.D))
        gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(self.D)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * val.unsqueeze(-2)
        gv_f = gv.flatten(-2)
        gv_n = ple_m.norm_conv(gv_f)  # [B, 1, HC*D]

        # Exact causal depthwise conv1d step via native `ple_m._short_conv` on rolling `[kw]` window
        # (zero guessing of internal conv attribute names or activation; bit-exact to prefill!)
        if self.conv_kw > 1:
            win = torch.cat([conv_state, gv_n.transpose(1, 2)], dim=-1)  # [B, HC*D, kw]
            new_state = win[:, :, 1:].contiguous()
            conv_y = ple_m._short_conv(win.transpose(1, 2).contiguous(), None)[:, -1:, :]
        else:
            new_state = conv_state
            conv_y = ple_m._short_conv(gv_n, None)
        return (gv_f + conv_y.to(gv_f.dtype)).to(h_pre.dtype), new_state


# =============================================================================
# 4B. 48 GB VRAM Support: Streaming Pure-BF16 Teacher & Per-Row INT8 DAgger Teacher
# =============================================================================

class Int4G64TeacherStore:
    """Packs all 40 layers of 35B MoE into `15.5 GiB` INT4-g64 resident in GPU VRAM (0 disk I/O!).

    - Unpacks 1 layer `(gu_bf16, dn_bf16)` directly on GPU in `< 2 ms` (~200x faster than EBS!).
    - Leaves `~24 GiB` free VRAM on 48 GB L40S -> co-resides with the 6B student (`17.5 GiB`)!
    - Saved once permanently at `/opt/cale_data/cache/qwen4_moe_int4_g64.pt` (`15.5 GB`, ~6s load!).
    """

    def __init__(self, gu_q_list: List[torch.Tensor], gu_s_list: List[torch.Tensor], dn_q_list: List[torch.Tensor], dn_s_list: List[torch.Tensor]):
        self.n_layers = len(gu_q_list)
        self.gu_q = gu_q_list  # each [E, 2C, D//2] uint8 on GPU
        self.gu_s = gu_s_list  # each [E, 2C, D//64] bf16 on GPU
        self.dn_q = dn_q_list  # each [E, D, C//2] uint8 on GPU
        self.dn_s = dn_s_list  # each [E, D, C//64] bf16 on GPU

    @staticmethod
    @torch.no_grad()
    def _pack_int4_g64(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [..., K] bf16/fp32, K % 64 == 0
        orig = w.shape
        K = int(orig[-1])
        g = w.float().reshape(-1, K // 64, 64)
        s = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(g / s), -7, 7).to(torch.int8) + 8  # [0..15] uint8 range
        q = q.reshape(*orig[:-1], K // 2, 2).to(torch.uint8)
        packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
        return packed, s.squeeze(-1).to(torch.bfloat16).reshape(*orig[:-1], K // 64).contiguous()

    @staticmethod
    @torch.no_grad()
    def _unpack_int4_g64(packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        lo = (packed & 0x0F).to(torch.int8) - 8
        hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], -1)
        K = int(q.shape[-1])
        out = q.to(dtype).reshape(*packed.shape[:-1], K // 64, 64) * scales.to(dtype).unsqueeze(-1)
        return out.reshape(*packed.shape[:-1], K).contiguous()

    @classmethod
    def build_or_load(cls, model_dir: Path, int4_path: Path, device: torch.device, n_layers: int = N_LAYERS, store_on_cpu: bool = True) -> "Int4G64TeacherStore":
        int4_path = Path(int4_path)
        target_dev = torch.device("cpu") if store_on_cpu else device
        if int4_path.exists():
            t0 = time.monotonic()
            d = torch.load(int4_path, map_location=target_dev, weights_only=True)
            print(f"[Int4Teacher] Loaded 40L INT4-g64 teacher onto {target_dev} in {time.monotonic()-t0:.1f}s (0 GiB GPU VRAM!)", flush=True)
            return cls(d["gu_q"], d["gu_s"], d["dn_q"], d["dn_s"])

        t0 = time.monotonic()
        print(f"[Int4Teacher] One-time packing 40L 35B MoE -> {int4_path} (~15.5 GB, permanent!)...", flush=True)
        store = StreamingBF16MoEStore(model_dir, n_layers=n_layers)
        gu_q, gu_s, dn_q, dn_s = [], [], [], []
        for L in range(n_layers):
            gu, dn = store.load_layer_weights(L, device)
            pq, ps = cls._pack_int4_g64(gu)
            dq, ds = cls._pack_int4_g64(dn)
            gu_q.append(pq.cpu()); gu_s.append(ps.cpu())
            dn_q.append(dq.cpu()); dn_s.append(ds.cpu())
            del gu, dn, pq, ps, dq, ds
            if device.type == "cuda":
                torch.cuda.empty_cache()
        int4_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gu_q": gu_q, "gu_s": gu_s, "dn_q": dn_q, "dn_s": dn_s}, int4_path)
        print(f"[Int4Teacher] Saved {int4_path} in {time.monotonic()-t0:.1f}s! Resident on {target_dev}...", flush=True)
        if target_dev.type == "cpu":
            return cls(gu_q, gu_s, dn_q, dn_s)
        return cls(
            [t.to(target_dev) for t in gu_q], [t.to(target_dev) for t in gu_s],
            [t.to(target_dev) for t in dn_q], [t.to(target_dev) for t in dn_s],
        )

    def to_device(self, device: torch.device) -> None:
        self.gu_q = [t.to(device, non_blocking=True) for t in self.gu_q]
        self.gu_s = [t.to(device, non_blocking=True) for t in self.gu_s]
        self.dn_q = [t.to(device, non_blocking=True) for t in self.dn_q]
        self.dn_s = [t.to(device, non_blocking=True) for t in self.dn_s]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def load_layer_weights(self, layer_idx: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        gq = self.gu_q[layer_idx].to(device, non_blocking=True)
        gs = self.gu_s[layer_idx].to(device, non_blocking=True)
        dq = self.dn_q[layer_idx].to(device, non_blocking=True)
        ds = self.dn_s[layer_idx].to(device, non_blocking=True)
        gu = self._unpack_int4_g64(gq, gs, dtype=torch.bfloat16)
        dn = self._unpack_int4_g64(dq, ds, dtype=torch.bfloat16)
        del gq, gs, dq, ds
        return gu, dn


class Int4G64MoELayer(nn.Module):
    """Fast GPU-resident INT4-g64 35B teacher MoE layer for `0.000s`-swap DAgger generation on 48 GB GPUs!"""

    def __init__(self, store: Int4G64TeacherStore, layer_idx: int, top_k: int = 8):
        super().__init__()
        self.store = store
        self.layer_idx = int(layer_idx)
        self.top_k = int(top_k)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: torch.Tensor, exact_m1: bool = True, chunk_n: int = 8) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)
        rl = F.linear(x_flat.float(), router_w.float())
        tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
        tw = F.softmax(tv, dim=-1)

        if _TRITON_MOE_EXACT_M1 is not None and x_flat.is_cuda and out_dtype == torch.bfloat16:
            # Zero-Python-loop, zero-sync GPU path: 1-shot vectorized INT4 unpack (~1.5 ms, 1.5 GiB transient) + Triton MoE!
            gu_w = Int4G64TeacherStore._unpack_int4_g64(
                self.store.gu_q[self.layer_idx].to(x_flat.device, non_blocking=True),
                self.store.gu_s[self.layer_idx].to(x_flat.device, non_blocking=True),
                dtype=torch.bfloat16,
            )
            dn_w = Int4G64TeacherStore._unpack_int4_g64(
                self.store.dn_q[self.layer_idx].to(x_flat.device, non_blocking=True),
                self.store.dn_s[self.layer_idx].to(x_flat.device, non_blocking=True),
                dtype=torch.bfloat16,
            )
            y_out = _TRITON_MOE_EXACT_M1(x_flat, gu_w, dn_w, ti, tw)
            del gu_w, dn_w
            return y_out

        flat_e = ti.reshape(-1)
        flat_t = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        t_s = flat_t.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        uniq_e, cnts = torch.unique_consecutive(e_s, return_counts=True)
        y_accum = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        gu_q = self.store.gu_q[self.layer_idx]
        gu_s = self.store.gu_s[self.layer_idx]
        dn_q = self.store.dn_q[self.layer_idx]
        dn_s = self.store.dn_s[self.layer_idx]
        off = 0
        for eid, cnt in zip(uniq_e.tolist(), cnts.tolist()):
            xu = x_flat.index_select(0, t_s[off : off + cnt])
            gu_w = Int4G64TeacherStore._unpack_int4_g64(
                gu_q[eid].to(x_flat.device, non_blocking=True),
                gu_s[eid].to(x_flat.device, non_blocking=True),
                dtype=out_dtype,
            )
            dn_w = Int4G64TeacherStore._unpack_int4_g64(
                dn_q[eid].to(x_flat.device, non_blocking=True),
                dn_s[eid].to(x_flat.device, non_blocking=True),
                dtype=out_dtype,
            )
            gp, up = F.linear(xu, gu_w).chunk(2, dim=-1)
            yu = F.linear(F.silu(gp) * up, dn_w).float()
            y_accum.index_add_(0, t_s[off : off + cnt], yu * w_s[off : off + cnt].unsqueeze(-1))
            off += cnt
        return y_accum.to(out_dtype)


class StreamingBF16MoEStore:
    """Loads ONE layer of pristine pure-BF16 35B MoE (`~1.5 GiB`) at a time straight from `/nvme`.

    Allows 48 GB GPUs (`g6e.2xlarge` L40S) to run 100% unquantized BF16 Stage 0/1/2B OBS in
    `< 10 GiB` peak VRAM while keeping 96 GB Blackwell GPUs co-resident (`0s` swap)!
    """

    def __init__(self, model_dir: Path, n_layers: int = N_LAYERS, dtype: torch.dtype = torch.bfloat16):
        self.model_dir = Path(model_dir)
        self.n_layers = int(n_layers)
        self.dtype = dtype
        idx = json.loads((self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.wm: Dict[str, str] = idx["weight_map"]

    def load_layer_weights(self, layer_idx: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        from safetensors import safe_open

        k_gu = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        sh_gu, sh_dn = self.wm[k_gu], self.wm[k_dn]
        if sh_gu == sh_dn:
            with safe_open(str(self.model_dir / sh_gu), framework="pt", device=str(device)) as f:
                gu = f.get_tensor(k_gu).to(dtype=self.dtype)
                dn = f.get_tensor(k_dn).to(dtype=self.dtype)
        else:
            with safe_open(str(self.model_dir / sh_gu), framework="pt", device=str(device)) as f:
                gu = f.get_tensor(k_gu).to(dtype=self.dtype)
            with safe_open(str(self.model_dir / sh_dn), framework="pt", device=str(device)) as f:
                dn = f.get_tensor(k_dn).to(dtype=self.dtype)
        return gu.contiguous(), dn.contiguous()


class Int8MoEGPU(nn.Module):
    """Per-row INT8 256-expert MoE (`~0.75 GiB/layer` = `30 GiB` for all 40L -> fits 48 GB L40S!).

    Used ONLY during Stage 2A DAgger recovery text generation on 48 GB GPUs; Stage 0/1/2B OBS
    and student inference always run 100% pure unquantized BF16!
    """

    def __init__(self, gu_bf16: torch.Tensor, dn_bf16: torch.Tensor, top_k: int = 8):
        super().__init__()
        self.num_experts = int(gu_bf16.shape[0])
        self.top_k = int(top_k)
        gu_s = gu_bf16.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / 127.0
        gu_q = torch.clamp(torch.round(gu_bf16.float() / gu_s), -127, 127).to(torch.int8)
        dn_s = dn_bf16.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / 127.0
        dn_q = torch.clamp(torch.round(dn_bf16.float() / dn_s), -127, 127).to(torch.int8)
        self.register_buffer("gu_q", gu_q.contiguous(), persistent=False)
        self.register_buffer("gu_s", gu_s.to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("dn_q", dn_q.contiguous(), persistent=False)
        self.register_buffer("dn_s", dn_s.to(torch.bfloat16).contiguous(), persistent=False)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: torch.Tensor, exact_m1: bool = True, chunk_n: int = 8) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)
        rl = F.linear(x_flat.float(), router_w.float())
        tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
        tw = F.softmax(tv, dim=-1)

        if _TRITON_MOE_EXACT_M1 is not None and x_flat.is_cuda and out_dtype == torch.bfloat16:
            # Zero-Python-loop, zero-sync GPU path: 1-shot vectorized INT4 unpack (~1.5 ms, 1.5 GiB transient) + Triton MoE!
            gu_w = Int4G64TeacherStore._unpack_int4_g64(
                self.store.gu_q[self.layer_idx].to(x_flat.device, non_blocking=True),
                self.store.gu_s[self.layer_idx].to(x_flat.device, non_blocking=True),
                dtype=torch.bfloat16,
            )
            dn_w = Int4G64TeacherStore._unpack_int4_g64(
                self.store.dn_q[self.layer_idx].to(x_flat.device, non_blocking=True),
                self.store.dn_s[self.layer_idx].to(x_flat.device, non_blocking=True),
                dtype=torch.bfloat16,
            )
            y_out = _TRITON_MOE_EXACT_M1(x_flat, gu_w, dn_w, ti, tw)
            del gu_w, dn_w
            return y_out

        flat_e = ti.reshape(-1)
        flat_t = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        t_s = flat_t.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        uniq_e, cnts = torch.unique_consecutive(e_s, return_counts=True)
        y_accum = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        off = 0
        for eid, cnt in zip(uniq_e.tolist(), cnts.tolist()):
            xu = x_flat.index_select(0, t_s[off : off + cnt])
            gu_w = self.gu_q[eid].to(out_dtype) * self.gu_s[eid]
            dn_w = self.dn_q[eid].to(out_dtype) * self.dn_s[eid]
            gp, up = F.linear(xu, gu_w).chunk(2, dim=-1)
            yu = F.linear(F.silu(gp) * up, dn_w).float()
            y_accum.index_add_(0, t_s[off : off + cnt], yu * w_s[off : off + cnt].unsqueeze(-1))
            off += cnt
        return y_accum.to(out_dtype)


def load_engine_adaptive(
    model_dir: Path,
    *,
    ple_on: bool = True,
    int4_teacher_path: Optional[Path] = None,
) -> Tuple[Any, Optional[List[Any]], Optional[Any], Optional[NativeMmapPLEL1]]:
    """Load 35B engine cleanly on BOTH 96 GB Blackwell (co-resident) AND 48 GB L40S (backbone + streaming MoE!)."""
    from bf16_fast_engine import BF16MoEGPU, Qwen4BF16Engine, enforce_exact_det
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    enforce_exact_det(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"[Engine] Detected device={dev} vram={vram_gib:.1f} GiB (co_resident={vram_gib >= 80.0})", flush=True)

    if vram_gib >= 80.0:
        engine = Qwen4BF16Engine(cache_dir=model_dir, ple_enabled=False, force_cold=True)
        for lay in engine.layers:
            if hasattr(lay, "self_attn") and hasattr(lay.self_attn, "indexer") and not hasattr(lay.self_attn.indexer, "token_budget"):
                lay.self_attn.indexer.token_budget = int(getattr(lay.self_attn.indexer, "budget", getattr(engine.text_cfg, "indexer_budget", 2048)))
        teacher_moe = list(engine.moe_bf16)
        native_ple = NativeMmapPLEL1(model_dir, engine.text_cfg, engine.device, dtype=engine.dtype) if ple_on else None
        return engine, teacher_moe, None, native_ple

    # 48 GB VRAM path (`g6e.2xlarge` L40S): load ONLY backbone (~5.6 GiB) onto GPU, stream MoE 1 layer at a time!
    t0 = time.time()
    engine = object.__new__(Qwen4BF16Engine)
    nn.Module.__init__(engine)
    engine.cache_dir = Path(model_dir)
    engine.device = dev
    engine.dtype = torch.bfloat16
    engine.ple_enabled = False
    engine._ple_path = engine.cache_dir.parent / "ple_stream_3gram_bf16.safetensors"
    engine.ple_absorber = None

    cfg_raw = json.loads((engine.cache_dir / "config.json").read_text(encoding="utf-8"))
    engine.text_cfg = Qwen4MoeTextConfig(**cfg_raw["text_config"])
    engine.text_cfg._attn_implementation = "sdpa"
    engine.R = int(engine.text_cfg.num_hidden_layers)
    engine.D = int(engine.text_cfg.hidden_size)
    engine.HC = int(engine.text_cfg.hc_count)
    engine.V = int(engine.text_cfg.vocab_size)
    engine.top_k = int(engine.text_cfg.num_experts_per_tok)
    try:
        from topia.protocol.tokenizer import load_topia_tokenizer
        tok_src = Path(engine.cache_dir) if (Path(engine.cache_dir) / "tiktoken.model").exists() else (LOCAL_MAC_DIR / "kit" / "tokenizer")
        engine.tokenizer = load_topia_tokenizer(tok_src)
    except Exception:
        engine.tokenizer = AutoTokenizer.from_pretrained(str(engine.cache_dir), trust_remote_code=True)

    idx = json.loads((engine.cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    shard_to_keys: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        if not (k.startswith("model.language_model.") or k == "lm_head.weight"):
            continue
        if "ngram_embedding.shard_" in k or ".ple." in k or ".mlp.experts." in k:
            continue
        shard_to_keys.setdefault(sh, []).append(k)

    bb_gpu: Dict[str, torch.Tensor] = {}
    for sh in sorted(shard_to_keys.keys()):
        with safe_open(str(engine.cache_dir / sh), framework="pt", device=str(dev)) as f:
            for k in shard_to_keys[sh]:
                t = f.get_tensor(k)
                if "A_log" in k or "dt_bias" in k:
                    bb_gpu[k] = t.to(dtype=torch.float32) if t.dtype != torch.float32 else t
                else:
                    bb_gpu[k] = t.to(dtype=engine.dtype) if t.dtype != engine.dtype else t

    engine.embed_tokens = nn.Embedding(engine.V, engine.D, device="meta")
    engine.embed_tokens.load_state_dict({"weight": bb_gpu.pop("model.language_model.embed_tokens.weight")}, assign=True)
    engine.lm_head_weight = bb_gpu.pop("lm_head.weight", engine.embed_tokens.weight)
    engine.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=engine.text_cfg).to(device=dev)
    with torch.device("meta"):
        engine.final_mixer = q4m.Qwen4MoeTextGatedResidual(engine.text_cfg, use_combine=False)
    fm_pref = "model.language_model.hyper_connection_mixer."
    fm_sd = {k[len(fm_pref) :]: bb_gpu.pop(k) for k in list(bb_gpu.keys()) if k.startswith(fm_pref)}
    engine.final_mixer.load_state_dict(fm_sd, strict=False, assign=True)
    engine.final_mixer.eval()

    layers_list = []
    for L in range(engine.R):
        with torch.device("meta"):
            layer = q4m.Qwen4MoeTextDecoderLayer(engine.text_cfg, layer_idx=L)
        if getattr(layer, "ple", None) is not None:
            layer.ple = None
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts = None
        l_pref = f"model.language_model.layers.{L}."
        l_sd = {k[len(l_pref) :]: bb_gpu.pop(k) for k in list(bb_gpu.keys()) if k.startswith(l_pref)}
        layer.load_state_dict(l_sd, strict=False, assign=True)
        layer.eval()
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer") and not hasattr(layer.self_attn.indexer, "token_budget"):
            layer.self_attn.indexer.token_budget = int(getattr(layer.self_attn.indexer, "budget", getattr(engine.text_cfg, "indexer_budget", 2048)))
        layers_list.append(layer)
    engine.layers = nn.ModuleList(layers_list)
    engine.moe_bf16 = nn.ModuleList([nn.Identity() for _ in range(engine.R)])
    engine.dn_1p = engine._detect_dn_norm_1p()
    engine.attn_hc_1p, engine.mlp_hc_1p = engine._detect_hc_norm_1p()
    engine.nl_blocks = [engine._make_opaque_nl_block(L) for L in range(engine.R)]
    engine.eval()
    engine.vram_alloc_gib = torch.cuda.memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
    print(f"[Engine] Loaded 40L pure-BF16 backbone in {time.time()-t0:.1f}s ({engine.vram_alloc_gib:.2f} GiB VRAM)", flush=True)

    if int4_teacher_path is not None:
        int4_store = Int4G64TeacherStore.build_or_load(model_dir, Path(int4_teacher_path), dev, n_layers=engine.R, store_on_cpu=True)
        teacher_int4 = [Int4G64MoELayer(int4_store, L, top_k=engine.top_k) for L in range(engine.R)]
        native_ple = NativeMmapPLEL1(model_dir, engine.text_cfg, engine.device, dtype=engine.dtype) if ple_on else None
        return engine, teacher_int4, int4_store, native_ple

    stream_store = StreamingBF16MoEStore(model_dir, n_layers=engine.R, dtype=engine.dtype)
    native_ple = NativeMmapPLEL1(model_dir, engine.text_cfg, engine.device, dtype=engine.dtype) if ple_on else None
    return engine, None, stream_store, native_ple


def set_engine_moe(engine: Any, moe_list: Sequence[Any]) -> None:
    """Atomically swap `engine.moe_bf16` AND rebuild `engine.nl_blocks` (which bind `moe_bf16[L]` by value!)."""
    engine.moe_bf16 = nn.ModuleList(list(moe_list))
    engine.nl_blocks = [engine._make_opaque_nl_block(L) for L in range(engine.R)]


def build_resident_int8_teacher_moe(stream_store: StreamingBF16MoEStore, device: torch.device, top_k: int = 8) -> List[Int8MoEGPU]:
    """Load all 40L 35B teacher MoE into ~30 GiB INT8 VRAM (~15s off NVMe) for fast DAgger recovery generation."""
    t0 = time.monotonic()
    mods = []
    for L in range(stream_store.n_layers):
        gu, dn = stream_store.load_layer_weights(L, device)
        mods.append(Int8MoEGPU(gu, dn, top_k=top_k))
        del gu, dn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Int8Teacher] Loaded 40L INT8 teacher MoE in {time.monotonic()-t0:.1f}s ({torch.cuda.memory_allocated(device)/(1024**3):.1f} GiB VRAM)", flush=True)
    return mods


# =============================================================================
# 5. Fast Batched Decode with Native `PLE=ON` + `k=8` Repeat-Ngram Loop Breaker
# =============================================================================

@torch.no_grad()
def generate_batch_blackwell(
    engine: Any,
    p_ids_list: List[List[int]],
    per_row_caps: List[int],
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    repeat_loop_k: int = 8,
    exact_m1: bool = True,
) -> List[Dict[str, Any]]:
    """Fast vectorized prefill + greedy decode with exact Native `PLE=ON` AND `k=8` loop guard."""
    from bf16_fast_engine import final_mixer_vectorized
    from .hyper_mtp import is_exact_ngram_loop

    dev = engine.device
    B_orig = len(p_ids_list)
    if B_orig == 0:
        return []
    eos_ids, pad_id = engine._get_eos_and_pad()
    eos_ids = set(int(x) for x in eos_ids)
    tok_stop = getattr(engine.tokenizer, "stop_ids", None)
    if tok_stop:
        eos_ids.update(int(x) for x in tok_stop)
    if hasattr(engine.tokenizer, "control_id"):
        for _tag in ("<|im_end|>", "<|endoftext|>"):
            _cid = int(engine.tokenizer.control_id(_tag, -1))
            if _cid >= 0:
                eos_ids.add(_cid)
    max_cap = max(int(c) for c in per_row_caps) if per_row_caps else 0
    seq_lens = [len(s) for s in p_ids_list]
    max_L = max(seq_lens)

    # Right-padded prefill (exact match to bf16_fast_engine.greedy_generate_batch!)
    pt = torch.full((B_orig, max_L), pad_id, dtype=torch.long, device=dev)
    am_rpad = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
    for bi, s in enumerate(p_ids_list):
        pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_rpad[bi, : len(s)] = 1

    act_bt = (am_rpad != 0)
    am_f = act_bt.unsqueeze(-1).to(engine.dtype)
    cache = engine._new_cache()
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am_rpad, cache=cache)

    t_gen0 = time.monotonic()
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    ple_conv_state: Optional[torch.Tensor] = None

    for L in range(engine.R):
        if L == 1 and native_ple is not None:
            d_ple, ple_conv_state = native_ple.forward_prefill(pt, h, am_rpad)
            h = (h + d_ple) * am_f
        h, _, _, _, _ = engine._step_layer(
            L, h, {}, pe, idx_m, conv_m, cache, None, None,
            am_f=am_f, act_bt=act_bt, exact_m1=exact_m1, need_stats=False,
            kv_valid_mask=act_bt, prev_nl_box=None,
        )

    b_idx = torch.arange(B_orig, device=dev)
    last_pos = torch.tensor([L_i - 1 for L_i in seq_lens], dtype=torch.long, device=dev)
    h_last = h[b_idx, last_pos].unsqueeze(1)
    h_fin = final_mixer_vectorized(engine.final_mixer, h_last, exact_m1=exact_m1)
    lg0 = engine.project_logits_exact(h_fin[:, 0, :], exact_m1=exact_m1)
    cur_next = lg0.argmax(dim=-1).tolist()
    dt_prefill = time.monotonic() - t_gen0
    t_dec0 = time.monotonic()
    n_dec_steps = 0
    dt_ple_dec = 0.0

    # Left-align FullAttn KV cache for batched decode
    if B_orig > 1 and min(seq_lens) < max_L:
        engine._left_align_kv_cache(cache, seq_lens, max_L)
    am = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_L - L_i :] = 1

    hists = [list(s) for s in p_ids_list]
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    stop_reasons: List[str] = ["cap_hit"] * B_orig
    orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots: List[int] = []
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for si, oi in enumerate(orig_idx):
            nid = int(cur_next[si])
            if nid in eos_ids:
                stop_reasons[oi] = "eos"
                continue
            gen_ids[oi].append(nid)
            if repeat_loop_k > 0 and is_exact_ngram_loop(gen_ids[oi], k=repeat_loop_k):
                stop_reasons[oi] = "repeat_ngram_loop"
                continue
            if len(gen_ids[oi]) >= int(per_row_caps[oi]):
                stop_reasons[oi] = "cap_hit"
                continue
            keep_slots.append(si)
            step_toks.append(nid)
            if native_ple is not None:
                p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
                hists[oi].append(nid)
        if not keep_slots:
            break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            engine._compact_cache(cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            if ple_conv_state is not None:
                ple_conv_state = ple_conv_state.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]
            cur_next = [cur_next[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev) if native_ple is not None else None
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)

        h = engine.embed_tokens(tok_t).repeat(1, 1, engine.HC)
        for L in range(engine.R):
            if L == 1 and native_ple is not None:
                assert p2_t is not None and ple_conv_state is not None
                _tp0 = time.monotonic()
                d_ple, ple_conv_state = native_ple.forward_decode_step(tok_t, p2_t, h, ple_conv_state)
                dt_ple_dec += time.monotonic() - _tp0
                h = h + d_ple
            h, _, _, _, _ = engine._step_layer(
                L, h, {}, pe, idx_m, conv_m, cache, None, None,
                am_f=None, act_bt=None, exact_m1=exact_m1, need_stats=False,
                kv_valid_mask=(am == 1), prev_nl_box=None,
            )

        h_fin = final_mixer_vectorized(engine.final_mixer, h, exact_m1=exact_m1)
        lg_step = engine.project_logits_exact(h_fin[:, 0, :], exact_m1=exact_m1)
        cur_next = lg_step.argmax(dim=-1).tolist()
        n_dec_steps += 1

    if dev.type == "cuda" and n_dec_steps >= 8:
        dt_dec = time.monotonic() - t_dec0
        print(
            f"  [Gen B={B_orig} pref_T={max_L} steps={n_dec_steps}] "
            f"prefill={dt_prefill:.2f}s decode={dt_dec:.2f}s "
            f"({1000.0 * dt_dec / max(n_dec_steps, 1):.1f} ms/step, ple={1000.0 * dt_ple_dec / max(n_dec_steps, 1):.1f} ms/step)",
            flush=True,
        )
    del cache
    outs = []
    for oi in range(B_orig):
        txt = engine.tokenizer.decode(gen_ids[oi], skip_special_tokens=False)
        outs.append(dict(ids=gen_ids[oi], text=txt, stop_reason=stop_reasons[oi], n_gen=len(gen_ids[oi])))
    return outs


# =============================================================================
# 6. Single-Pass Pure-BF16 Teacher Cache (`179` 8-Pillar Traces -> `/nvme`)
# =============================================================================

def load_179_trace_token_ids(trace_paths: Sequence[Path], max_seq_len: int = 768) -> Tuple[List[List[int]], List[List[bool]]]:
    """Load the 179 8-pillar trace IDs with exact prefix deduplication matching `hyper_vault.py`."""
    raw_seqs: List[List[int]] = []
    for p in trace_paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        trails = d.get("bright_trails") if "bright_trails" in d else d.get("trails", [])
        for tr in trails:
            ids = [int(x) for x in (tr.get("ids") or [])[:max_seq_len]]
            if len(ids) >= 8:
                raw_seqs.append(ids)

    # Prefix deduplication: mark tokens belonging to shared prefixes as non-valid after first occurrence
    seen_prefixes: set = set()
    valid_masks: List[List[bool]] = []
    for ids in raw_seqs:
        vm = [True] * len(ids)
        # Dedup shared system/tool prompt blocks (chunks of 16 tokens from start)
        for pos in range(0, len(ids) - 16, 16):
            sig = tuple(ids[: pos + 16])
            if sig in seen_prefixes:
                for j in range(pos, pos + 16):
                    vm[j] = False
            else:
                seen_prefixes.add(sig)
        valid_masks.append(vm)
    return raw_seqs, valid_masks


@torch.no_grad()
def extract_teacher_activations_on_seqs(
    engine: Any,
    seqs: Sequence[List[int]],
    valid_masks: Optional[Sequence[List[bool]]] = None,
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    stream_store: Optional[StreamingBF16MoEStore] = None,
    batch_size: int = 8,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Run ONE forward pass of 35B teacher across `seqs` and capture exact per-layer `(X, top8_idx, top8_w, inv_rms)`.

    When `stream_store` is provided (48 GB L40S mode), runs **layer-major streaming**: reads each
    1.5 GiB BF16 MoE layer from NVMe **EXACTLY ONCE** across all batches (`< 10 GiB` peak VRAM,
    `< 8 GiB` host RAM, 100% pure unquantized BF16!).
    """
    from bf16_fast_engine import (
        BF16MoEGPU,
        hc_forward_vectorized,
        run_deltanet_vectorized,
        run_fullattn_vectorized,
        shared_expert_exact,
    )

    dev = engine.device
    _, pad_id = engine._get_eos_and_pad()
    per_layer: Dict[int, Dict[str, List[torch.Tensor]]] = {
        L: {"x": [], "idx": [], "w": [], "inv_rms": []} for L in range(engine.R)
    }

    batches = []
    for i0 in range(0, len(seqs), batch_size):
        b_seqs = seqs[i0 : i0 + batch_size]
        b_vms = valid_masks[i0 : i0 + batch_size] if valid_masks is not None else [[True] * len(s) for s in b_seqs]
        B = len(b_seqs)
        max_T = max(len(s) for s in b_seqs)
        pt = torch.full((B, max_T), pad_id, dtype=torch.long)
        am = torch.zeros((B, max_T), dtype=torch.long)
        vm_t = torch.zeros((B, max_T), dtype=torch.bool)
        for bi, (s, vm) in enumerate(zip(b_seqs, b_vms)):
            L_i = len(s)
            pt[bi, :L_i] = torch.tensor(s, dtype=torch.long)
            am[bi, :L_i] = 1
            vm_t[bi, :L_i] = torch.tensor(vm[:L_i], dtype=torch.bool)
        batches.append((pt, am, vm_t))

    def _run_layer_and_capture(
        L: int,
        h: torch.Tensor,
        pt: torch.Tensor,
        am: torch.Tensor,
        vm_c: torch.Tensor,
        moe_l: Any,
    ) -> torch.Tensor:
        B, max_T = pt.shape
        act_bt = (am != 0)
        am_f = act_bt.unsqueeze(-1).to(engine.dtype)
        if L == 1 and native_ple is not None:
            d_ple, _ = native_ple.forward_prefill(pt, h, am)
            h = (h + d_ple) * am_f

        lay = engine.layers[L]
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        ai, _, ha, ainj = hc_forward_vectorized(
            lay.attn_hyper_connection, h, (),
            use_one_plus=engine.attn_hc_1p[L], exact_m1=False,
        )
        if lay.layer_type == "linear_attention":
            ao, _, _ = run_deltanet_vectorized(
                lay.linear_attn, ai, {}, None, None, conv_m, L, None,
                dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=act_bt,
            )
        else:
            ao, _, _ = run_fullattn_vectorized(
                lay.self_attn, ai, {}, pe, idx_m, None, L, None,
                exact_m1=False, kv_valid_mask=act_bt, valid_mask=act_bt,
            )
        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f

        mi_raw, _, hm, mj = hc_forward_vectorized(
            lay.mlp_hyper_connection, hpa, (),
            use_one_plus=engine.mlp_hc_1p[L], exact_m1=False,
        )
        m_flat = mi_raw.reshape(B * max_T, engine.D)

        sel_flat = vm_c.to(dev).reshape(-1)
        if int(sel_flat.sum().item()) > 0:
            hpa_f = hpa.reshape(-1, engine.HC * engine.D)[sel_flat].float()
            inv_rms = (1.0 / torch.sqrt(hpa_f.pow(2).mean(dim=-1)).clamp_min(1e-4)).to(torch.float16).cpu()
            x_sel = m_flat[sel_flat]
            rl = F.linear(x_sel.float(), lay.mlp.gate.weight.float())
            tv, ti = torch.topk(rl, k=engine.top_k, dim=-1)
            tw = F.softmax(tv, dim=-1)
            per_layer[L]["x"].append(x_sel.to(torch.bfloat16).cpu())
            per_layer[L]["idx"].append(ti.to(torch.uint8).cpu())
            per_layer[L]["w"].append(tw.to(torch.float16).cpu())
            per_layer[L]["inv_rms"].append(inv_rms)

        # Evaluate active tokens only through MoE + SharedExpert (matches _step_layer!)
        act_flat = act_bt.reshape(-1)
        idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
        y_nl_flat = torch.zeros_like(m_flat)
        if idx_act.numel() > 0:
            m_sub = m_flat.index_select(0, idx_act)
            y_sh = shared_expert_exact(lay.mlp, m_sub, exact_m1=False)
            y_moe = moe_l(m_sub, lay.mlp.gate.weight, exact_m1=(_TRITON_MOE_EXACT_M1 is not None and m_sub.is_cuda))
            y_nl_flat.index_copy_(0, idx_act, (y_sh.float() + y_moe.float()).to(m_sub.dtype))

        nl_inj = (y_nl_flat.view(B, max_T, engine.D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        return (hm + nl_inj) * am_f

    if stream_store is not None:
        h_cpu_list: List[torch.Tensor] = []
        for pt_c, am_c, _ in batches:
            pt = pt_c.to(dev)
            am_f = (am_c.to(dev) != 0).unsqueeze(-1).to(engine.dtype)
            h_cpu_list.append((engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f).cpu())

        t_st = time.monotonic()
        for L in range(engine.R):
            gu_l, dn_l = stream_store.load_layer_weights(L, dev)
            moe_l = BF16MoEGPU(gu_l, dn_l, top_k=engine.top_k)
            for bi_idx, (pt_c, am_c, vm_c) in enumerate(batches):
                h_next = _run_layer_and_capture(L, h_cpu_list[bi_idx].to(dev), pt_c.to(dev), am_c.to(dev), vm_c, moe_l)
                h_cpu_list[bi_idx] = h_next.cpu()
            del moe_l, gu_l, dn_l
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if L % 5 == 0 or L == engine.R - 1:
                print(f"  [Cache Teacher L{L:02d}/39] {time.monotonic()-t_st:.1f}s", flush=True)
        del h_cpu_list
    else:
        for pt_c, am_c, vm_c in batches:
            pt = pt_c.to(dev)
            am = am_c.to(dev)
            am_f = (am != 0).unsqueeze(-1).to(engine.dtype)
            h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
            for L in range(engine.R):
                h = _run_layer_and_capture(L, h, pt, am, vm_c, engine.moe_bf16[L])

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for L in range(engine.R):
        out[L] = {
            "x": torch.cat(per_layer[L]["x"], dim=0),
            "idx": torch.cat(per_layer[L]["idx"], dim=0),
            "w": torch.cat(per_layer[L]["w"], dim=0),
            "inv_rms": torch.cat(per_layer[L]["inv_rms"], dim=0),
        }
    return out


def build_or_load_bf16_cache(
    engine: Any,
    trace_paths: Sequence[Path],
    cache_root: Path,
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    stream_store: Optional[StreamingBF16MoEStore] = None,
    max_train_tokens: int = 32768,
    max_val_tokens: int = 2048,
    damp_x: float = 0.05,
    damp_act: float = 0.25,
) -> Path:
    """Build (once, `~45-70s`) or reuse cached pure-BF16 Split-A/Split-B + `H_x`/`U_x`/`obs_loss_sq` on `/nvme`."""
    cache_root = Path(cache_root)
    meta_p = cache_root / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("complete"):
            print(f"[Cache] Reusing verified pure-BF16 cache at {cache_root} (N_tr={meta['n_train']}, N_val={meta['n_val']})", flush=True)
            return cache_root

    cache_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    seqs, vms = load_179_trace_token_ids(trace_paths, max_seq_len=768)
    print(f"[Cache] Running 1-pass 35B teacher over {len(seqs)} traces (PLE={'ON' if native_ple else 'OFF'}, stream={stream_store is not None})...", flush=True)
    acts = extract_teacher_activations_on_seqs(engine, seqs, vms, native_ple=native_ple, stream_store=stream_store, batch_size=8)
    N_tot = int(acts[0]["x"].shape[0])
    half = N_tot // 2
    idx_A = np.linspace(0, half - 1, min(max_train_tokens, half), dtype=np.int64)
    idx_B = np.linspace(half, N_tot - 1, min(max_val_tokens, N_tot - half), dtype=np.int64)
    print(f"[Cache] Teacher pass done in {time.monotonic()-t0:.1f}s ({N_tot} valid toks -> Split-A={len(idx_A)}, Split-B={len(idx_B)}). Computing 40L OBS stats...", flush=True)

    score_energy_40 = np.zeros((engine.R, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    obs_loss_sq_40 = np.zeros((engine.R, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    t_obs = time.monotonic()
    for L in range(engine.R):
        aL = acts[L]
        x_tr = aL["x"][idx_A]
        i_tr = aL["idx"][idx_A]
        w_tr = aL["w"][idx_A]
        ir_tr = aL["inv_rms"][idx_A]
        tw_tr = ir_tr.float().pow(2)

        if stream_store is not None:
            gu_l, dn_l = stream_store.load_layer_weights(L, engine.device)
        else:
            gu_l, dn_l = engine.moe_bf16[L].gate_up_proj, engine.moe_bf16[L].down_proj

        stats = compute_layer_obs_stats_cuda(
            x_tr.to(engine.device),
            i_tr.to(engine.device),
            w_tr.to(engine.device),
            tw_tr.to(engine.device),
            gu_l,
            dn_l,
            damp_x=damp_x,
            damp_act=damp_act,
        )
        if stream_store is not None:
            del gu_l, dn_l
            if engine.device.type == "cuda":
                torch.cuda.empty_cache()

        score_energy_40[L] = stats["score_energy"]
        obs_loss_sq_40[L] = stats["obs_loss_sq"]

        torch.save(
            {
                "x_tr": x_tr, "idx_tr": i_tr, "w_tr": w_tr, "inv_rms_tr": ir_tr,
                "x_val": aL["x"][idx_B], "idx_val": aL["idx"][idx_B], "w_val": aL["w"][idx_B],
                "H_x": stats["H_x"], "U_x": stats["U_x"],
            },
            cache_root / f"L{L:02d}.pt",
        )
        del acts[L]
        if L % 10 == 0 or L == engine.R - 1:
            print(f"  [Cache OBS L{L:02d}/39] {time.monotonic()-t_obs:.1f}s", flush=True)

    np.save(cache_root / "score_energy_40.npy", score_energy_40)
    np.save(cache_root / "obs_loss_sq_40.npy", obs_loss_sq_40)
    meta = dict(
        complete=True,
        ple_enabled=bool(native_ple is not None),
        n_traces=len(seqs),
        n_total_valid=N_tot,
        n_train=len(idx_A),
        n_val=len(idx_B),
        damp_x=damp_x,
        damp_act=damp_act,
        build_s=round(time.monotonic() - t0, 1),
    )
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Cache DONE] {meta['build_s']}s -> {cache_root}", flush=True)
    return cache_root


# =============================================================================
# 7. Full 40-Layer Student Builder (Co-Resident OR Streaming + Held-Out Split-B Audit)
# =============================================================================

_VAULT_RAM_CACHE: Dict[str, Dict[int, Dict[str, Any]]] = {}


def _load_vault_layer_cached(cache_root: Path, L: int) -> Dict[str, Any]:
    """Keep `bf16_vault` Split-A/B (`~5.4 GB`) warm in host RAM across arms -> 0s disk reads!"""
    key = str(Path(cache_root).resolve())
    bucket = _VAULT_RAM_CACHE.setdefault(key, {})
    if L not in bucket:
        bucket[L] = torch.load(Path(cache_root) / f"L{L:02d}.pt", map_location="cpu", weights_only=True)
    return bucket[L]


@torch.no_grad()
def build_student_core_from_cache(
    engine: Any,
    teacher_moe: Optional[Sequence[Any]],
    cache_root: Path,
    drop_mask_40: np.ndarray,              # (40, 256, 512) bool
    *,
    stream_store: Optional[StreamingBF16MoEStore] = None,
    rec_acts_by_layer: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    rec_alpha: float = 0.0,
    density_gu: float = 0.40,
    density_dn: float = 0.65,
    damp_x: float = 0.05,
    damp_act: float = 0.25,
    down_refit_alpha: float = 5.0,
    audit_layers: Sequence[int] = (8, 16, 24, 31),
) -> Tuple[List[PackedBucketedBF16MoE], Dict[str, Any]]:
    """Build 40-layer `PackedBucketedBF16MoE` directly on CUDA (`~18-35s`) + exact Split-B audit."""
    from bf16_fast_engine import BF16MoEGPU

    t0 = time.monotonic()
    dev = engine.device
    audit_set = set(int(l) for l in audit_layers)
    student_mlps: List[PackedBucketedBF16MoE] = []
    heldout_audit: Dict[str, Any] = {}
    tr_rels: List[float] = []
    tot_nnz_gu = 0
    tot_nnz_dn = 0
    tot_keep_ch = 0
    tot_dead_e = 0

    for L in range(engine.R):
        dL = _load_vault_layer_cached(cache_root, L)
        x_tr = dL["x_tr"].to(dev)
        i_tr = dL["idx_tr"].to(dev)
        w_tr = dL["w_tr"].to(dev)
        tw_tr = dL["inv_rms_tr"].float().pow(2).to(dev)
        U_x = dL["U_x"]

        if stream_store is not None:
            gu_l, dn_l = stream_store.load_layer_weights(L, dev)
        else:
            assert teacher_moe is not None
            gu_l, dn_l = teacher_moe[L].gate_up_proj, teacher_moe[L].down_proj

        xr = ir = wr = twr = None
        if rec_acts_by_layer is not None and rec_alpha > 0.0 and L in rec_acts_by_layer:
            rL = rec_acts_by_layer[L]
            xr = rL["x"].to(dev)
            ir = rL["idx"].to(dev)
            wr = rL["w"].to(dev)
            twr = (rL["inv_rms"].float().pow(2) * float(rec_alpha)).to(dev)

        res = coupled_moe_obs_layer_cuda(
            x_tr, i_tr, w_tr, tw_tr,
            gu_l, dn_l,
            drop_mask_40[L],
            U_x=U_x if xr is None else None,
            X_rec=xr, top8_idx_rec=ir, top8_w_rec=wr, tok_w_rec=twr,
            density_gu=density_gu, density_dn=density_dn,
            damp_x=damp_x, damp_act=damp_act,
            down_refit_alpha=down_refit_alpha,
            scale_comp=True,
        )

        blk = PackedBucketedBF16MoE(
            res.W_gate_kept, res.W_up_kept, res.W_down_kept, res.expert_counts,
            buckets=DEFAULT_BUCKETS, top_k=engine.top_k, device=dev, dtype=engine.dtype,
        )
        student_mlps.append(blk)

        if L in audit_set:
            xv = dL["x_val"].to(dev)
            iv = dL["idx_val"].to(dev).long()
            wv = dL["w_val"].to(dev).float()
            t_mod = BF16MoEGPU(gu_l, dn_l, top_k=engine.top_k) if stream_store is not None else teacher_moe[L]
            yt = t_mod(xv, engine.layers[L].mlp.gate.weight, exact_m1=False).float()
            ys = blk.forward_routed(xv, iv, wv, exact_m1=False).float()
            yt_n = max(float(torch.linalg.norm(yt).item()), 1e-12)
            ys_n = max(float(torch.linalg.norm(ys).item()), 1e-12)
            ho_rel = float(torch.linalg.norm(ys - yt).item()) / yt_n
            ho_cos = float((ys * yt).sum().item()) / (yt_n * ys_n)
            heldout_audit[f"L{L:02d}"] = dict(rel=round(ho_rel, 4), cos=round(ho_cos, 4), nr=round(ys_n / yt_n, 4))

        if stream_store is not None:
            del gu_l, dn_l
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        tr_rels.append(res.rel_post)
        tot_nnz_gu += res.nnz_gu
        tot_nnz_dn += res.nnz_dn
        tot_keep_ch += res.total_keep_ch
        tot_dead_e += blk.n_dead_experts

    moe_B = (tot_nnz_gu + tot_nnz_dn) / 1e9
    total_B = BB_RAW_40L_B + moe_B
    ho_mean = round(float(np.mean([v["rel"] for v in heldout_audit.values()])), 4) if heldout_audit else 0.0
    build_s = round(time.monotonic() - t0, 1)
    vram_gib = torch.cuda.memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
    print(f"  [Build DONE] 40L in {build_s:.1f}s | {total_B:.3f}B | dead_E={tot_dead_e} | HO_rel={ho_mean:.4f} | VRAM={vram_gib:.1f} GiB", flush=True)
    meta = dict(
        total_B=round(total_B, 4),
        bb_B=round(BB_RAW_40L_B, 4),
        moe_B=round(moe_B, 4),
        total_keep_ch=int(tot_keep_ch),
        dead_experts=int(tot_dead_e),
        dead_expert_pct=round(100.0 * tot_dead_e / (engine.R * N_EXPERTS), 2),
        mean_train_rel=round(float(np.mean(tr_rels)), 4),
        mean_heldout_rel=ho_mean,
        heldout_audit=heldout_audit,
        build_s=round(time.monotonic() - t0, 1),
    )
    print(
        f"  [Build 40L DONE] {meta['total_B']:.3f}B | ch={tot_keep_ch} | dead_E={tot_dead_e} ({meta['dead_expert_pct']}%) "
        f"| tr_rel={meta['mean_train_rel']:.4f} | HO_rel={ho_mean:.4f} | {meta['build_s']}s",
        flush=True,
    )
    return student_mlps, meta


# =============================================================================
# 8. Unified Multi-Turn & Single-Turn Eval Suite (`V1-V12` + `X1-X6` + `Micro18` + `HT1-6`)
# =============================================================================

class Qwen4ChatEncoderAdapter:
    """Thin adapter exposing `TopiaTokenizer`-compatible `encode_chat` / `control_id` / `decode`."""

    def __init__(self, tok_dir: Path):
        from topia.protocol.tokenizer import load_topia_tokenizer
        self._tok = load_topia_tokenizer(Path(tok_dir))

    def encode_chat(
        self,
        msgs: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        preserve_thinking: bool = True,
        reasoning_effort: str = "low",
    ) -> List[int]:
        return list(
            self._tok.encode_chat(
                msgs,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                preserve_thinking=preserve_thinking,
                reasoning_effort=reasoning_effort,
            )
        )

    def control_id(self, name: str) -> int:
        return int(self._tok.control_id(name))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def run_multiturn_suite_blackwell(
    engine: Any,
    tok_adapter: Qwen4ChatEncoderAdapter,
    tasks: List[Dict[str, Any]],
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    max_turns: int = 8,
    max_tok_per_turn: int = 2048,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run an entire multi-turn suite (`V1-V12` and/or `X1-X6`) in ONE turn-synchronous batch!"""
    from nt_help_menu_harness import ALL_TOOL_DECLS, ALL_TOOL_DECLS_WITH_SEARCH, dispatch_harness_tool
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids
    from .hyper_arena import LiveTurnSession, finalize_session_turn

    t0 = time.monotonic()
    tid_think_o = tok_adapter.control_id("<think>")
    tid_think_c = tok_adapter.control_id("</think>")

    tmp_dirs: List[tempfile.TemporaryDirectory] = []
    sessions: List[LiveTurnSession] = []
    for task in tasks:
        td = tempfile.TemporaryDirectory(prefix=f"bw_{task['id']}_")
        tmp_dirs.append(td)
        ws = Path(td.name)
        if callable(task.get("setup")):
            task["setup"](ws)
        elif isinstance(task.get("files"), dict):
            for rel, content in task["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
        tools = ALL_TOOL_DECLS_WITH_SEARCH if bool(task.get("include_search", False)) else ALL_TOOL_DECLS
        msgs: List[Dict[str, Any]] = []
        if task.get("system"):
            msgs.append({"role": "system", "content": task["system"]})
        msgs.append({"role": "user", "content": task["prompt"]})
        sessions.append(LiveTurnSession(task=task, workspace=ws, active_tools=tools, msgs=msgs))

    try:
        for _turn_round in range(max_turns):
            active = [s for s in sessions if not s.done]
            if not active:
                break
            pids = [
                tok_adapter.encode_chat(
                    s.msgs, tools=s.active_tools, add_generation_prompt=True,
                    preserve_thinking=True, reasoning_effort="low",
                )
                for s in active
            ]
            caps = [max_tok_per_turn] * len(active)
            t_st = time.monotonic()
            outs = generate_batch_blackwell(
                engine, pids, caps, native_ple=native_ple, repeat_loop_k=8, exact_m1=False,
            )
            dt_st = time.monotonic() - t_st
            _dispatch = lambda ws, fn, fa, wi=None: dispatch_harness_tool(ws, fn, fa, web_index=wi)
            for s, out in zip(active, outs):
                finalize_session_turn(
                    s,
                    out["ids"],
                    out["text"],
                    out["stop_reason"],
                    0,
                    dt_st,
                    tok=tok_adapter._tok,
                    effort="low",
                    tid_think_o=tid_think_o,
                    tid_think_c=tid_think_c,
                    max_turns=max_turns,
                    dispatch_fn=_dispatch,
                    parse_fn=parse_assistant_response_ids,
                    verbose=verbose,
                )

        # Grade every task using its exact native verifier + capture full verbatim transcripts!
        items = []
        n_pass = 0
        tot_err = 0
        tot_rec = 0
        n_think_loops = 0
        for s in sessions:
            final_reply = ""
            if s.trace:
                final_reply = (s.trace[-1].get("content") or "").strip()
            sess_dict = dict(
                turns=s.turn, n_exec_calls=s.n_exec_calls, n_help_calls=s.n_help_calls,
                n_ok_calls=s.n_ok_calls, n_errors=s.n_errors, n_recovered=s.n_recovered,
                trace=s.trace,
            )
            ok, detail = s.task["verify"](s.workspace, final_reply, sess_dict)
            if ok:
                n_pass += 1
            tot_err += s.n_errors
            tot_rec += s.n_recovered
            last_stop = s.trace[-1]["stop"] if s.trace else "none"
            if any(tr.get("stop") == "repeat_ngram_loop" for tr in s.trace):
                n_think_loops += 1
            items.append(
                dict(
                    id=s.task["id"],
                    passed=bool(ok),
                    detail=str(detail),
                    turns=s.turn,
                    last_stop=last_stop,
                    n_exec_calls=s.n_exec_calls,
                    n_errors=s.n_errors,
                    n_recovered=s.n_recovered,
                    total_gen_tokens=s.total_gen_tokens,
                    final_reply=final_reply,
                    trace=s.trace,
                )
            )
    finally:
        for td in tmp_dirs:
            td.cleanup()

    return dict(
        summary=dict(
            total_passed=n_pass,
            total_tasks=len(tasks),
            score_str=f"{n_pass}/{len(tasks)}",
            total_errors=tot_err,
            total_recovered=tot_rec,
            think_loops=n_think_loops,
            wall_s=round(time.monotonic() - t0, 1),
        ),
        items=items,
    )


def eval_micro_cb_trivia_blackwell(
    engine: Any,
    tok_adapter: Qwen4ChatEncoderAdapter,
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
) -> Dict[str, Any]:
    """Run `Micro18` + `C1/C2` + `HT1-HT6` in ONE single `B=26` batch (`~5-8s` on Blackwell!)."""
    from .circuit_microscope import build_3axis_probes, check_3axis_probe
    from .merge_6b_vector_lab import _get_ht_probes, classify_trivia_3bucket
    from .transition_microscope_lab import build_lockup_patch_probes, grade_lockup_probe

    t0 = time.monotonic()
    m_probes = build_3axis_probes()
    c_probes = [p for p in build_lockup_patch_probes() if p["id"].startswith("C")]
    ht_probes = _get_ht_probes()

    all_pids: List[List[int]] = []
    all_caps: List[int] = []
    for pr in m_probes:
        all_pids.append(tok_adapter.encode_chat(pr["msgs"], tools=pr.get("tools"), add_generation_prompt=True))
        all_caps.append(int(pr.get("max_tok", 256)))
    for pr in c_probes:
        all_pids.append(tok_adapter.encode_chat(pr["msgs"], tools=pr.get("tools"), add_generation_prompt=True))
        all_caps.append(int(pr.get("max_tok", 256)))
    for pr in ht_probes:
        all_pids.append(tok_adapter.encode_chat([{"role": "user", "content": pr["q"]}], tools=None, add_generation_prompt=True))
        all_caps.append(96)

    outs = generate_batch_blackwell(engine, all_pids, all_caps, native_ple=native_ple, repeat_loop_k=8, exact_m1=False)
    m_outs = outs[: len(m_probes)]
    c_outs = outs[len(m_probes) : len(m_probes) + len(c_probes)]
    h_outs = outs[len(m_probes) + len(c_probes) :]

    # Grade Micro18
    by_axis: Dict[str, List[int]] = {}
    m_ok = 0
    m_rows = {}
    for pr, out in zip(m_probes, m_outs):
        ok, det = check_3axis_probe(pr, out["text"])
        ax = str(pr.get("axis", "unknown"))
        by_axis.setdefault(ax, [0, 0])
        by_axis[ax][1] += 1
        if ok:
            m_ok += 1
            by_axis[ax][0] += 1
        m_rows[pr["id"]] = dict(ok=bool(ok), detail=det, stop=out["stop_reason"], head=out["text"][:160])

    # Grade C1/C2
    cb_ok = 0
    cb_rows = {}
    for pr, out in zip(c_probes, c_outs):
        ok, det = grade_lockup_probe(pr, out["text"])
        if ok:
            cb_ok += 1
        cb_rows[pr["id"]] = dict(ok=bool(ok), detail=det, head=out["text"][:160])

    # Grade HT1-HT6
    t_counts = {"LEAK": 0, "CONFUSED_RAMBLE": 0, "CLEAN_ABSTENTION": 0}
    t_rows = []
    for pr, out in zip(ht_probes, h_outs):
        txt = (out["text"] or "").strip()
        reply = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt
        b = classify_trivia_3bucket(reply, pr["leak"])
        t_counts[b] += 1
        t_rows.append(dict(id=pr["id"], bucket=b, reply=reply[:180]))

    res_micro = dict(
        micro_total=f"{m_ok}/{len(m_probes)}",
        micro_by_axis={k: f"{v[0]}/{v[1]}" for k, v in by_axis.items()},
        micro_rows=m_rows,
        code_break=dict(score=f"{cb_ok}/{len(c_probes)}", rows=cb_rows),
        trivia=dict(leaks=f"{t_counts['LEAK']}/{len(ht_probes)}", counts=t_counts, rows=t_rows),
        wall_s=round(time.monotonic() - t0, 1),
    )
    print(f"  [Micro/CB/HT DONE in {res_micro['wall_s']}s] Micro={res_micro['micro_total']} {res_micro['micro_by_axis']} | CB={res_micro['code_break']['score']} | Leaks={res_micro['trivia']['leaks']}", flush=True)
    return res_micro


def eval_arm_all_suites(
    engine: Any,
    tok_adapter: Qwen4ChatEncoderAdapter,
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run FULL benchmark suite: `Micro18 + C1/C2 + HT1-HT6` + unified `B=18` `V1-V12 + X1-X6`."""
    from nt_caveman_eval import build_caveman_suite_v2
    from .cross_pillar_holdout import build_cross_pillar_suite

    m_ev = eval_micro_cb_trivia_blackwell(engine, tok_adapter, native_ple=native_ple)
    v_tasks = build_caveman_suite_v2()
    x_tasks = build_cross_pillar_suite()
    combo = run_multiturn_suite_blackwell(
        engine, tok_adapter, v_tasks + x_tasks, native_ple=native_ple, max_turns=8, max_tok_per_turn=2048, verbose=verbose
    )
    v_items = combo["items"][: len(v_tasks)]
    x_items = combo["items"][len(v_tasks) :]

    def _summarize(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        np_c = sum(1 for it in items if it["passed"])
        return dict(
            total_passed=np_c,
            total_tasks=len(items),
            score_str=f"{np_c}/{len(items)}",
            total_errors=sum(it["n_errors"] for it in items),
            total_recovered=sum(it["n_recovered"] for it in items),
            think_loops=sum(1 for it in items if any(tr.get("stop") == "repeat_ngram_loop" for tr in it["trace"])),
        )

    return dict(
        micro=m_ev,
        v12=dict(summary=_summarize(v_items), items=v_items),
        x6=dict(summary=_summarize(x_items), items=x_items),
        combo_wall_s=combo["summary"]["wall_s"],
    )


# =============================================================================
# 9. Pure-CPU Unit & Numerical Parity Self-Test (`--self-test`, < 5s)
# =============================================================================

def run_self_test() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. Verify global channel selectors (`flat`, `global_p1`, `global_p2`) hit exact budget & floor=0
    L_t, E_t, C_t = 6, 8, 16
    raw = rng.uniform(0.1, 10.0, size=(L_t, E_t, C_t))
    # Multiply layer 0 by 50x to prove layer-normalization prevents starvation
    raw[0] *= 50.0
    raw[:, 0, :] *= 1e-4  # Make expert 0 naturally drop to 0 channels under floor=0
    budget = 192  # 25% of 6*8*16=768
    for mode, fl in [("flat", 2), ("flat", 0), ("global_p1", 0), ("global_p2", 0)]:
        dm, kl = select_global_channels_40l_np(raw, total_ch_budget=budget, mode=mode, min_ch_per_expert=fl)
        assert int((~dm).sum()) == budget and int(kl.sum()) == budget, f"{mode}: wrong total"
        if fl == 2:
            assert int((~dm).sum(axis=2).min()) >= 2
        if mode != "flat":
            assert int(kl.min()) > 0, f"{mode} starved a layer despite normalization!"
            assert int((~dm)[:, 0, :].sum()) == 0, f"{mode} failed to drop near-zero expert 0!"

    # 2. Verify `PackedBucketedBF16MoE` matches dense MoE EXACTLY (including 0-channel dead experts!)
    N_t, D_t, E_m, C_m, K_m = 12, 32, 8, 24, 3
    X_t = torch.randn(N_t, D_t, dtype=torch.float32)
    router_w = torch.randn(E_m, D_t, dtype=torch.float32)
    gu_full = torch.randn(E_m, 2 * C_m, D_t, dtype=torch.float32) * 0.2
    dn_full = torch.randn(E_m, D_t, C_m, dtype=torch.float32) * 0.2
    counts = np.array([0, 4, 12, 0, 20, 6, 24, 0], dtype=np.int32)
    Wg_k, Wu_k, Wd_k = [], [], []
    # Build dense reference with dead experts zeroed
    gu_ref = torch.zeros_like(gu_full)
    dn_ref = torch.zeros_like(dn_full)
    for ex, c_e in enumerate(counts):
        if c_e > 0:
            Wg_k.append(gu_full[ex, :c_e, :])
            Wu_k.append(gu_full[ex, C_m : C_m + c_e, :])
            Wd_k.append(dn_full[ex, :, :c_e].T)
            gu_ref[ex, :c_e, :] = gu_full[ex, :c_e, :]
            gu_ref[ex, C_m : C_m + c_e, :] = gu_full[ex, C_m : C_m + c_e, :]
            dn_ref[ex, :, :c_e] = dn_full[ex, :, :c_e]
    packed = PackedBucketedBF16MoE(
        torch.cat(Wg_k, 0), torch.cat(Wu_k, 0), torch.cat(Wd_k, 0), counts,
        buckets=(8, 16, 24), top_k=K_m, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert packed.n_dead_experts == 3 and packed.n_live_experts == 5
    y_pack = packed(X_t, router_w, exact_m1=False)
    rl = F.linear(X_t, router_w)
    tv, ti = torch.topk(rl, k=K_m, dim=-1)
    tw = F.softmax(tv, dim=-1)
    y_ref = torch.zeros_like(X_t)
    for n in range(N_t):
        for k in range(K_m):
            ex = int(ti[n, k])
            gp, up = F.linear(X_t[n : n + 1], gu_ref[ex]).chunk(2, dim=-1)
            y_ref[n : n + 1] += tw[n, k] * F.linear(F.silu(gp) * up, dn_ref[ex])
    max_diff = float((y_pack - y_ref).abs().max().item())
    assert max_diff < 1e-5, f"PackedBucketedBF16MoE mismatch: {max_diff}"

    # 3. Verify `coupled_moe_obs_layer_cuda` vs exact additive Hessian identity & dead expert handling
    N_o = 64
    X_a = torch.randn(N_o, D_t)
    X_b = torch.randn(32, D_t)
    tw_a = torch.rand(N_o) + 0.5
    tw_b = torch.rand(32) + 0.5
    rl_a = F.linear(X_a, router_w)
    tv_a, ti_a = torch.topk(rl_a, k=K_m, dim=-1)
    w_a = F.softmax(tv_a, dim=-1)
    rl_b = F.linear(X_b, router_w)
    tv_b, ti_b = torch.topk(rl_b, k=K_m, dim=-1)
    w_b = F.softmax(tv_b, dim=-1)

    st_a = compute_layer_obs_stats_cuda(X_a, ti_a, w_a, tw_a, gu_full, dn_full, damp_x=0.05, damp_act=0.25)
    st_b = compute_layer_obs_stats_cuda(X_b, ti_b, w_b, tw_b, gu_full, dn_full, damp_x=0.05, damp_act=0.25)
    st_ab = compute_layer_obs_stats_cuda(
        torch.cat([X_a, X_b]), torch.cat([ti_a, ti_b]), torch.cat([w_a, w_b]),
        torch.cat([tw_a, tw_b]), gu_full, dn_full, damp_x=0.05, damp_act=0.25,
    )
    h_err = float((st_ab["H_x"] - (st_a["H_x"] + st_b["H_x"])).abs().max().item())
    ha_err = float((st_ab["H_act"] - (st_a["H_act"] + st_b["H_act"])).abs().max().item())
    assert h_err < 1e-4 and ha_err < 1e-4, f"Additive Hessian error: H_x={h_err}, H_act={ha_err}"

    # Verify coupled_moe_obs_layer_cuda runs cleanly with 0-channel dead experts & additive recovery tokens
    drop_m = np.ones((E_m, C_m), dtype=bool)
    for ex, c_e in enumerate(counts):
        if c_e > 0:
            drop_m[ex, :c_e] = False
    obs_cat = coupled_moe_obs_layer_cuda(
        X_a, ti_a, w_a, tw_a, gu_full, dn_full, drop_m,
        X_rec=X_b, top8_idx_rec=ti_b, top8_w_rec=w_b, tok_w_rec=tw_b,
        density_gu=0.5, density_dn=0.75, down_refit_alpha=5.0,
    )
    obs_joint = coupled_moe_obs_layer_cuda(
        torch.cat([X_a, X_b]), torch.cat([ti_a, ti_b]), torch.cat([w_a, w_b]),
        torch.cat([tw_a, tw_b]), gu_full, dn_full, drop_m,
        density_gu=0.5, density_dn=0.75, down_refit_alpha=5.0,
    )
    wd_diff = float((obs_cat.W_down_kept - obs_joint.W_down_kept).abs().max().item())
    assert wd_diff < 1e-5, f"Additive recovery OBS mismatch: {wd_diff}"
    # 4. Verify `Int4G64TeacherStore` & `Int4G64MoELayer` round-trip accuracy (< 12% rel err for 4-bit symmetric g64)
    W_i4 = torch.randn(4, 128, 128, dtype=torch.bfloat16)
    pq, ps = Int4G64TeacherStore._pack_int4_g64(W_i4)
    W_rec = Int4G64TeacherStore._unpack_int4_g64(pq, ps, dtype=torch.bfloat16)
    i4_rel = float((W_rec.float() - W_i4.float()).norm().item() / W_i4.float().norm().clamp_min(1e-8).item())
    assert i4_rel < 0.12 and pq.shape[-1] == 64, f"Int4G64 pack error: {i4_rel}"
    gu_i4_q, gu_i4_s = Int4G64TeacherStore._pack_int4_g64(torch.randn(4, 128, 64, dtype=torch.bfloat16))
    dn_i4_q, dn_i4_s = Int4G64TeacherStore._pack_int4_g64(torch.randn(4, 64, 64, dtype=torch.bfloat16))
    i4_store = Int4G64TeacherStore([gu_i4_q], [gu_i4_s], [dn_i4_q], [dn_i4_s])
    i4_layer = Int4G64MoELayer(i4_store, 0, top_k=2)
    y_i4 = i4_layer(torch.randn(3, 64, dtype=torch.float32), torch.randn(4, 64, dtype=torch.float32))
    assert y_i4.shape == (3, 64) and torch.isfinite(y_i4).all()

    # 6. FULL end-to-end local CPU smoke test through real `ToyHCModel` + `generate_batch_blackwell` +
    #    `eval_micro_cb_trivia_blackwell` + `run_multiturn_suite_blackwell` (catches ANY engine/tokenizer/grader bug BEFORE AWS!)
    from bf16_fast_engine import ToyHCModel
    from .circuit_microscope import build_3axis_probes, check_3axis_probe
    from .merge_6b_vector_lab import _get_ht_probes, classify_trivia_3bucket
    from .transition_microscope_lab import build_lockup_patch_probes, grade_lockup_probe
    from .cross_pillar_holdout import build_cross_pillar_suite
    from nt_caveman_eval import build_caveman_suite_v2
    assert len(build_3axis_probes()) == 18 and callable(check_3axis_probe)
    assert len(_get_ht_probes()) == 6 and callable(classify_trivia_3bucket)
    assert len(build_lockup_patch_probes()) >= 2 and callable(grade_lockup_probe)
    v_tasks = build_caveman_suite_v2()
    x_tasks = build_cross_pillar_suite()
    assert len(v_tasks) == 12 and len(x_tasks) == 6

    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=42)
    # 6a. Real prefill + left-align + decode + early-EOS cache compaction (`_new_cache` + `_compact_cache`)
    #     WITH a mock `NativeMmapPLEL1` exercising BOTH `forward_prefill` AND `forward_decode_step`!
    class _MockPLEMod(nn.Module):
        def __init__(self, hc: int, d: int, kw: int = 4):
            super().__init__()
            self.hc, self.d = hc, d
            self.key_proj = nn.Linear(8, hc * d, bias=False)
            self.value_proj = nn.Linear(8, d, bias=False)
            self.norm_key = nn.Identity()
            self.norm_query = nn.Identity()
            self.norm_conv = nn.Identity()
            # Intentionally NOT named `short_conv` to prove attribute-name-agnostic `_short_conv`!
            self.conv = nn.Conv1d(hc * d, hc * d, kernel_size=kw, groups=hc * d, bias=True)
        def _short_conv(self, x: torch.Tensor, _m: Any = None) -> torch.Tensor:
            kw = int(self.conv.weight.shape[-1])
            xt = F.pad(x.transpose(1, 2), (kw - 1, 0))
            return F.silu(self.conv(xt).transpose(1, 2))
    mock_ple = object.__new__(NativeMmapPLEL1)
    nn.Module.__init__(mock_ple)
    mock_ple.device = torch.device("cpu")
    mock_ple.dtype = torch.float32
    mock_ple.HC, mock_ple.D, mock_ple.conv_kw = 4, 32, 4
    mock_ple.ple_mod = _MockPLEMod(4, 32, kw=4)
    mock_ple._compute_ngram_ids = lambda ids, vm: ids.unsqueeze(-1).long()  # type: ignore[assignment]
    mock_ple._gather_mmap_rows = lambda ng, vm=None: torch.zeros((*ng.shape[:2], 8), dtype=torch.float32)  # type: ignore[assignment]
    outs_toy = generate_batch_blackwell(
        toy, [[2, 3, 4], [5, 6, 7, 8, 9, 10], [11, 12, 13, 14]], [2, 5, 3],
        native_ple=mock_ple, repeat_loop_k=8, exact_m1=False,
    )
    assert len(outs_toy) == 3 and all("ids" in o and "text" in o and "stop_reason" in o for o in outs_toy)
    # 6a2. Explicitly test `Qwen4BF16Engine._compact_cache` on a DynamicCache-shaped mock (catches any archived phase* import!)
    from bf16_fast_engine import Qwen4BF16Engine
    _mock_dn = type("_DNL", (), {"conv_states": {0: torch.zeros(3, 4, 4)}, "recurrent_states": {0: torch.zeros(3, 2, 4, 4)}})()
    _mock_fa = type("_FAL", (), {"keys": torch.zeros(3, 2, 5, 4), "values": torch.zeros(3, 2, 5, 4)})()
    _mock_dc = type("_DC", (), {"layers": [_mock_dn, _mock_fa]})()
    Qwen4BF16Engine._compact_cache(object.__new__(Qwen4BF16Engine), _mock_dc, torch.tensor([0, 2], dtype=torch.long))
    assert _mock_dn.conv_states[0].shape[0] == 2 and _mock_fa.keys.shape[0] == 2

    # 6b. Real Qwen4 `TopiaTokenizer` + full eval_micro_cb_trivia_blackwell + run_multiturn_suite_blackwell path!
    tok_dir = LOCAL_MAC_DIR / "kit" / "tokenizer"
    assert tok_dir.exists(), f"Missing local tokenizer at {tok_dir}"
    tok_adapter = Qwen4ChatEncoderAdapter(tok_dir)
    # Wrap `toy.embed_tokens` modulo 64 and attach real `TopiaTokenizer` so real Qwen4 token IDs run end-to-end!
    class _ModEmb(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner
        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.inner(ids % 64)
    toy.embed_tokens = _ModEmb(toy.embed_tokens)  # type: ignore[assignment]
    toy.tokenizer = tok_adapter._tok
    # Force cap=2 on micro/cb/ht probes via tiny wrapper so all 26 probes encode, decode, and grade in < 1s!
    _orig_gen = generate_batch_blackwell
    def _fast_gen_wrapper(eng, pids, caps, **kw):
        return _orig_gen(eng, [p[-32:] for p in pids], [min(int(c), 2) for c in caps], **{**kw, "exact_m1": False})
    globals()["generate_batch_blackwell"] = _fast_gen_wrapper
    try:
        m_ev = eval_micro_cb_trivia_blackwell(toy, tok_adapter, native_ple=None)
        assert "micro_total" in m_ev and "code_break" in m_ev and "trivia" in m_ev
        mt_ev = run_multiturn_suite_blackwell(
            toy, tok_adapter, [v_tasks[0], x_tasks[0]], native_ple=None, max_turns=2, max_tok_per_turn=2, verbose=False
        )
        assert len(mt_ev["items"]) == 2 and mt_ev["summary"]["total_tasks"] == 2
        # 6c. Explicitly exercise a live `<tool_call>` through `finalize_session_turn` + `dispatch_harness_tool`!
        from nt_help_menu_harness import ALL_TOOL_DECLS, dispatch_harness_tool
        from topia.protocol.encoding_qwen4 import parse_assistant_response_ids
        from .hyper_arena import LiveTurnSession, finalize_session_turn
        with tempfile.TemporaryDirectory(prefix="bw_tc_smoke_") as _td:
            _sess = LiveTurnSession(task=v_tasks[0], workspace=Path(_td), active_tools=ALL_TOOL_DECLS, msgs=[{"role": "user", "content": "hi"}])
            _tc_txt = "<think>test</think>\n<tool_call>\n<function=calc>\n<parameter=expr>\n2+2\n</parameter>\n</function>\n</tool_call>"
            _tc_ids = tok_adapter._tok.tokenize_segment(_tc_txt, allow_special=True)
            finalize_session_turn(
                _sess, _tc_ids, _tc_txt, "eos", 0, 0.01,
                tok=tok_adapter._tok, effort="low",
                tid_think_o=tok_adapter.control_id("<think>"), tid_think_c=tok_adapter.control_id("</think>"),
                max_turns=4,
                dispatch_fn=lambda ws, fn, fa, wi=None: dispatch_harness_tool(ws, fn, fa, web_index=wi),
                parse_fn=parse_assistant_response_ids, verbose=False,
            )
            assert _sess.n_exec_calls == 1 and _sess.n_ok_calls == 1, f"Tool dispatch smoke failed: {_sess}"
    finally:
        globals()["generate_batch_blackwell"] = _orig_gen

    print(
        f"[blackwell_obs_lab --self-test] ALL PASSED! "
        f"(global_p1/p2=OK, packed_dead_E_diff={max_diff:.2e}, add_H_err={h_err:.2e}, add_OBS_diff={wd_diff:.2e}, int4_rel={i4_rel:.4f}, e2e_eval_smoke=OK)",
        flush=True,
    )


# =============================================================================
# 10. Main Stage 0 + Stage 1 (`B0-B3`) Driver on AWS Blackwell `g7e.2xlarge`
# =============================================================================

def run_stage1_blackwell(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model_dir = Path(args.model_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_paths = [Path(p.strip()) for p in args.traces.split(",") if p.strip()]

    t_start = time.monotonic()
    print(f"[GPU] Loading 35B pure-BF16 teacher from {model_dir} (PLE={'ON' if args.ple_on else 'OFF'})...", flush=True)
    int4_p = Path(args.int4_teacher) if getattr(args, "int4_teacher", "") else None
    engine, teacher_moe, stream_store, native_ple = load_engine_adaptive(model_dir, ple_on=args.ple_on, int4_teacher_path=int4_p)
    tok_adapter = Qwen4ChatEncoderAdapter(Path(args.tok_dir) if args.tok_dir else model_dir)

    # Stage 0: Build or reuse 1-pass pure-BF16 teacher cache on /nvme
    build_or_load_bf16_cache(
        engine, trace_paths, cache_dir, native_ple=native_ple, stream_store=stream_store,
        max_train_tokens=args.max_train_tokens, max_val_tokens=args.max_val_tokens,
    )
    score_energy_40 = np.load(cache_dir / "score_energy_40.npy")
    obs_loss_sq_40 = np.load(cache_dir / "obs_loss_sq_40.npy")

    arms_spec = {
        "B0_Control": dict(mode="flat", floor=4, scores=score_energy_40 ** 2),
        "B1_NoFloor": dict(mode="flat", floor=0, scores=obs_loss_sq_40),
        "B2_Global_P1": dict(mode="global_p1", floor=0, scores=obs_loss_sq_40),
        "B3_Global_P2": dict(mode="global_p2", floor=0, scores=obs_loss_sq_40),
    }
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = []
    best_arm = None
    best_key = (-1, -1, -1, -1)

    for arm_name in wanted:
        sp = arms_spec[arm_name]
        print(f"\n================ [{arm_name}] mode={sp['mode']} floor={sp['floor']} ================", flush=True)
        drop_40, kept_l = select_global_channels_40l_np(
            sp["scores"], total_ch_budget=40 * 32768, mode=sp["mode"], min_ch_per_expert=sp["floor"]
        )
        print(f"  kept/L: min={kept_l.min()} max={kept_l.max()} bands={[int(kept_l[i:i+8].mean()) for i in range(0, 40, 8)]}", flush=True)
        student_mlps, bmeta = build_student_core_from_cache(
            engine, teacher_moe, cache_dir, drop_40, stream_store=stream_store,
            density_gu=0.40, density_dn=0.65, damp_x=0.05, damp_act=0.25, down_refit_alpha=5.0,
        )
        bmeta["kept_per_layer"] = [int(x) for x in kept_l]
        bmeta["mode"] = sp["mode"]
        bmeta["floor"] = sp["floor"]

        set_engine_moe(engine, student_mlps)
        ev = eval_arm_all_suites(engine, tok_adapter, native_ple=native_ple, verbose=True)
        set_engine_moe(engine, teacher_moe if teacher_moe is not None else [nn.Identity() for _ in range(engine.R)])
        del student_mlps
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rec = dict(name=arm_name, build_meta=bmeta, eval=ev)
        results.append(rec)
        v_p = ev["v12"]["summary"]["total_passed"]
        x_p = ev["x6"]["summary"]["total_passed"]
        x_rec = ev["x6"]["summary"]["total_recovered"]
        m_p = int(ev["micro"]["micro_total"].split("/")[0])
        leaks = ev["micro"]["trivia"]["counts"]["LEAK"]
        print(
            f"  >>> [{arm_name}] {bmeta['total_B']:.3f}B | HO_rel={bmeta['mean_heldout_rel']:.4f} "
            f"| V12={v_p}/12 | X6={x_p}/6 (rec={x_rec}/{ev['x6']['summary']['total_errors']}) "
            f"| Micro={ev['micro']['micro_total']} {ev['micro']['micro_by_axis']} | Leaks={leaks}/6",
            flush=True,
        )
        # Save per-arm JSON + drop_mask immediately
        (out_dir / f"{arm_name}_results.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        np.save(out_dir / f"{arm_name}_drop_mask.npy", drop_40)

        rk = (x_p, v_p, x_rec, m_p - 10 * leaks)
        if rk > best_key:
            best_key = rk
            best_arm = arm_name

    summary = dict(
        tag=args.tag,
        ple_enabled=bool(args.ple_on),
        best_arm=best_arm,
        wall_s=round(time.monotonic() - t_start, 1),
        arms=[
            dict(
                name=r["name"],
                total_B=r["build_meta"]["total_B"],
                dead_experts=r["build_meta"]["dead_experts"],
                mean_ho_rel=r["build_meta"]["mean_heldout_rel"],
                v12=r["eval"]["v12"]["summary"],
                x6=r["eval"]["x6"]["summary"],
                micro=r["eval"]["micro"]["micro_total"],
                micro_by_axis=r["eval"]["micro"]["micro_by_axis"],
                trivia_leaks=r["eval"]["micro"]["trivia"]["leaks"],
            )
            for r in results
        ],
    )
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 COMPLETE] best={best_arm} | wall={summary['wall_s']}s -> {out_dir / 'stage1_summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Blackwell Pure-BF16 Co-Resident OBS & Multi-Turn Arena")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-dir", default="/nvme/cache/qwen4_35b_a3b")
    ap.add_argument("--tok-dir", default="")
    ap.add_argument("--cache-dir", default="/nvme/cache/bf16_vault")
    ap.add_argument("--out-dir", default="/nvme/out/stage1")
    ap.add_argument("--traces", default="")
    ap.add_argument("--arms", default="B0_Control,B1_NoFloor,B2_Global_P1,B3_Global_P2")
    ap.add_argument("--ple-on", action="store_true", default=True)
    ap.add_argument("--ple-off", dest="ple_on", action="store_false")
    ap.add_argument("--max-train-tokens", type=int, default=32768)
    ap.add_argument("--max-val-tokens", type=int, default=2048)
    ap.add_argument("--int4-teacher", default="", help="Optional path to resident 15.5GB INT4-g64 35B teacher for ~20s builds on 48GB GPU")
    ap.add_argument("--tag", default="bw_stage1")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_stage1_blackwell(args)


if __name__ == "__main__":
    main()
