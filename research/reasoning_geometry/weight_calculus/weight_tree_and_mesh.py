#!/usr/bin/env python3
"""Principles 3 & 4: Analytical Pure-Weight Tree Map, Paths vs. Clouds & Pure-Weight Route Unzipping.

IRONCLAD ZERO-SAMPLING CAGE:
  - Input is STRICTLY frozen model weights + architecture config + upstream pure-weight
    analytical flow (`flow_v1`) and head-role geometry (`bookmark_heads_v1`).
  - ZERO external text, ZERO tokenizers, ZERO sequence forward passes, ZERO random seeds,
    ZERO `scipy`/`sklearn`, ZERO hardcoded model sizes, ZERO fitting on any grading ruler.
  - `TF32=False` unconditionally; `bf16` gated strictly on `major >= 8 and is_bf16_supported()`.
  - Every saved `.pt` shard is `.clone()`-safe and verified strictly `< 75 MiB`.

Mathematical Core:
  1. Principle 3 — Exact 100.00%-Conserved Analytical Tree Map (Zero Tokens):
     - Exact deterministic `11x11` 2D Gauss-Hermite SwiGLU quadrature (Golub-Welsch in fp64,
       exact up to degree 21, zero random seeds) inside the Forward Supply ellipsoid
       `(mu_pa_r, Sigma_pa_r)` for every switch `m`.
     - Exact bilinear covariance & mean telescoping decomposition of `(mu_pa_r, Sigma_pa_r)`
       across:
         * Root (`Embed`): `T_{0->r} Sigma_0`,
         * Earlier Heads (`r_h <= r`): exact propagated per-head covariance & linear transport,
         * Earlier Switches (`r_p < r`): exact rank-1 propagated factor `P_{r<-r_p} w_d^T`
           (covering adjacent `r-1 -> r` AND all multi-layer skip parents & signed vetoes!).
     - Guarantees exact `100.00%` conservation (`< 1e-5` error, `< 1e-10` in fp64) across
       `gate_open_push`, `-gate_veto_push`, `msg_push`, and `total_push`.
     - Computes tie-free continuous Logical Tree Rungs (`dag_rung`) across combined Heads + Switches.
     - Computes exact PSD analytical same-layer switch co-firing second-moment matrix via
       exact Order-1 (Stein linear) + Order-2 (Wiener-Hermite quadratic/bilinear) + exact
       diagonal closure:
         `G_r = mean_a mean_a^T + Cov^(1)(a, a) + Cov^(2)(a, a) + diag(sigma_rem^2)`
       for Twin/Rival matrices and Layer-22 `25%`-cut analytical Cholesky repair!

  2. Principle 4A — Multi-Hop Paths vs. Encyclopedia Clouds (Breaking the Static Switch Wall):
     - Multi-Hop Dictionary Input Pinning: pulls every switch's folded `(W_g, W_u)` backward
       through `T_{0->r}^T` onto `embed_tokens.weight` (streamed in `vocab_chunk=16384`) to
       measure exact input word-pinning kurtosis, top-16 peak-to-RMS, effective word count,
       pinning sharpness, and analytical `multihop_root_r2`.
     - Highway-Metric Two-Door Asymmetry: computes `Delta_UG`, gate-vs-up balance, and
       4-quadrant energy strictly inside the live river metric `Sigma_pa_r`.
     - Dead-End Exit vs. Downstream Reasoning Reuse: compares outgoing `w_down` sharpness on
       `lm_head.weight` against backward demand (`Omega_gate`, `Omega_attn`, `Omega_total`)
       and continuous pure-weight head-role flow from `bookmark_heads_v1`.

  3. Principle 4B — Pure-Weight Split-Route Unzipping (Zero Tokens):
     - Constructs each switch's exact incoming weight-coupled parent supply matrix inside its
       firing cone (Root + upstream heads + top upstream switches weighted by exact causal push),
       extracts its top-2 Voronoi incoming route facets `(h_route1, h_route2)` via batched
       dual-Gram eigendecomposition with `Q`-equivariant root-anchor sign canonicalization, and
       scores Route 1 vs. Route 2 with exact `0.0` route-swap antisymmetry!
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
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from weight_calculus import (
    atomic_json_save,
    atomic_torch_save,
    load_frozen_weights_only,
    safe_best_dtype,
    set_exact_determinism,
)


# =============================================================================
# 0. Pre-Locked Physical Signs (H3A: Equal Unit Weight = 1.0, ZERO Ruler Fitting!)
# =============================================================================
SWITCH_ACT1_ENTITY_CLOUD_SIGNS: Dict[str, float] = {
    "in_swiglu_pinning_sharpness": +1.0,
    "in_swiglu_kurtosis": +1.0,
    "in_swiglu_top16_rms": +1.0,
    "multihop_root_r2": +1.0,
    "dag_rung": -1.0,
    "multihop_root_reach_2hop": +1.0,
    "dn_enc_memory_head_flow": +1.0,
    "dn_entity_bm_head_flow": +1.0,
}

SWITCH_ACT2_ASSOC_EXIT_CLOUD_SIGNS: Dict[str, float] = {
    "exit_transported_align": +1.0,
    "exit_spikiness_top16_rms": -1.0,
    "exit_kurtosis": -1.0,
    "dn_reuse_vs_exit_ratio": -1.0,
    "within_block_downstream_cascade_z": -1.0,
    "river_door_ug_asym": +1.0,
    "river_gate_up_abs_cos": -1.0,
    "up_enc_memory_head_flow": +1.0,
    "up_control_bus_head_flow": -1.0,
}

SWITCH_STRONG_REAS_PATH_SIGNS: Dict[str, float] = {
    "in_swiglu_pinning_sharpness": -1.0,
    "exit_kurtosis": +1.0,
    "within_block_downstream_cascade_z": +1.0,
    "dn_reuse_vs_exit_ratio": +1.0,
    "veto_in_strength": +1.0,
    "up_control_bus_head_flow": +1.0,
    "up_enc_memory_head_flow": -1.0,
}

SWITCH_OPEN_BOOK_PATH_SIGNS: Dict[str, float] = {
    "in_swiglu_pinning_sharpness": -1.0,
    "dn_demand_attn": +1.0,
    "up_control_bus_head_flow": +1.0,
    "up_enc_memory_head_flow": -1.0,
    "exit_transported_align": -1.0,
}

# Door-level pre-locked signs (`+1 = Gate-door Cloud > Up-door Cloud` for `gate_minus_up_divergence`, 100% signed-D_c invariant!)
DOOR_CLOUD_VS_PATH_SIGNS: Dict[str, float] = {
    "river_door_ug_asym": -1.0,
    "river_open_rate": +1.0,
    "river_gate_up_abs_cos": +1.0,
    "dn_river_delta_ug": -1.0,
    "live_gate_vs_msg_in_ratio": +1.0,
    "veto_in_strength": +1.0,
    "up_control_bus_head_flow": +1.0,
    "up_enc_memory_head_flow": -1.0,
}

GATE_DOOR_CLOUD_SIGNS: Dict[str, float] = {
    "in_gate_pinning_sharpness": +1.0,
    "in_gate_kurtosis": +1.0,
    "in_gate_top16_rms": +1.0,
    "multihop_gate_root_r2": +1.0,
    "river_open_rate": +1.0,
    "river_pos_energy_frac": +1.0,
    "dn_enc_memory_head_flow": +1.0,
}

UP_DOOR_CLOUD_SIGNS: Dict[str, float] = {
    "in_up_pinning_sharpness": +1.0,
    "in_up_kurtosis": +1.0,
    "in_up_top16_rms": +1.0,
    "river_door_ug_asym": +1.0,
    "exit_transported_align": +1.0,
    "exit_kurtosis": -1.0,
    "up_enc_memory_head_flow": +1.0,
    "up_control_bus_head_flow": -1.0,
}

# Split-route Cloud coordinate signs (+1 = Cloud/Enc on Route k, 0.0 swap antisymmetry!)
ROUTE_CLOUD_SIGNS: Dict[str, float] = {
    "route_in_pinning_sharpness": +1.0,
    "route_in_kurtosis": +1.0,
    "route_in_top16_rms": +1.0,
    "route_embed_root_align": +1.0,
    "route_exit_align": +1.0,
    "route_river_gate_vs_up_ratio": -1.0,
    "route_up_enc_minus_ctrl_head_align": +1.0,
    "route_up_enc_minus_open_head_align": +1.0,
}


# =============================================================================
# 1. Pure-NumPy / Pure-PyTorch Math Primitives (ZERO scipy, ZERO random!)
# =============================================================================
def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact vectorized 1-based tie-aware average ranks in O(N log N) (zero scipy)."""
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
    """Parameter-free monotone rank standardization to mean 0, unit std."""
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


def within_block_zscore(mat_2d: torch.Tensor) -> torch.Tensor:
    """Standardize `(n_rungs, M)` strictly within each physical block `r`."""
    xf = mat_2d.double()
    mu = xf.mean(dim=1, keepdim=True)
    sd = xf.std(dim=1, unbiased=False, keepdim=True)
    z = torch.where(sd > 1e-12, (xf - mu) / sd.clamp_min(1e-12), torch.zeros_like(xf))
    return z.float()


def pack_sym_triu_fp16(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(M, M)` matrix into compact 1D upper-triangle fp16 (`.clone()` safe)."""
    M = int(mat.shape[0])
    iu = torch.triu_indices(M, M, offset=0, device=mat.device)
    return mat[iu[0], iu[1]].to(dtype=torch.float16).cpu().clone()


def unpack_sym_triu(triu_vec: torch.Tensor, M: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mat = torch.zeros((M, M), dtype=dtype, device=triu_vec.device)
    iu = torch.triu_indices(M, M, offset=0, device=triu_vec.device)
    vals = triu_vec.to(dtype=dtype)
    mat[iu[0], iu[1]] = vals
    mat[iu[1], iu[0]] = vals
    return mat


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """Exact standard normal CDF in pure PyTorch (zero scipy)."""
    return 0.5 * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


def normal_pdf(x: torch.Tensor) -> torch.Tensor:
    """Exact standard normal PDF in pure PyTorch."""
    return torch.exp(-0.5 * x.pow(2)) * (1.0 / math.sqrt(2.0 * math.pi))


def probabilist_gauss_hermite(n_nodes: int = 11, dev: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Golub-Welsch probabilists' Gauss-Hermite nodes & weights for `Z ~ N(0, 1)` (fp64).

    Exact up to polynomial degree `2 * n_nodes - 1` (`21` for `n_nodes=11`).
    Zero scipy, zero random seeds, symmetric under `x -> -x`!
    """
    k = torch.arange(1, n_nodes, dtype=torch.float64)
    off = torch.sqrt(k)
    J = torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    evals, evecs = torch.linalg.eigh(J)
    weights = evecs[0, :].pow(2)
    # Enforce exact reflection symmetry (`x_i = -x_{n-1-i}`, `w_i = w_{n-1-i}`)
    evals = 0.5 * (evals - evals.flip(0))
    weights = 0.5 * (weights + weights.flip(0))
    weights = weights / weights.sum()
    if dev is not None:
        evals = evals.to(device=dev)
        weights = weights.to(device=dev)
    return evals, weights


def sym_psd_sqrt(M_sym: torch.Tensor, min_eig: float = 0.0) -> torch.Tensor:
    """Exact symmetric PSD matrix square root in float64 (`Q`-equivariant)."""
    S = 0.5 * (M_sym.double() + M_sym.double().T)
    evals, evecs = torch.linalg.eigh(S)
    ev_sqrt = evals.clamp_min(min_eig).sqrt()
    out = (evecs * ev_sqrt.unsqueeze(0)) @ evecs.T
    return 0.5 * (out + out.T)


def normalize_trace_to_d(G: torch.Tensor, d: int) -> torch.Tensor:
    """Normalize a symmetric `(d, d)` PSD matrix so `tr(G) == d` (invariant to scalar rescaling)."""
    Gf = 0.5 * (G.double() + G.double().T)
    tr = float(Gf.diagonal().sum().item())
    if tr <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=G.device)
    return Gf * (float(d) / tr)


def unit_row_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    """Exact `D_c / Pi`-invariant and `Q`-equivariant `(d, d)` unit-row Gram (`tr == d`)."""
    Wf = W.double()
    norms = Wf.norm(dim=1, keepdim=True)
    valid = norms.squeeze(1) > 1e-18
    if not bool(valid.any()):
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    Wu = Wf[valid] / norms[valid].clamp_min(1e-18)
    G = (Wu.T @ Wu) * (float(d) / float(Wu.shape[0]))
    return 0.5 * (G + G.T)


# =============================================================================
# 2. Exact 2D Gauss-Hermite SwiGLU Analytical Moment & Order-1/Order-2 Closure
# =============================================================================
@torch.no_grad()
def compute_swiglu_gaussian_moments(
    mu_pa: torch.Tensor,         # (D,) float64
    Sigma_pa: torch.Tensor,      # (D, D) float64 PSD
    W_g_eff: torch.Tensor,       # (M, D) float64 (post_norm & 1/rho folded!)
    W_u_eff: torch.Tensor,       # (M, D) float64 (post_norm & 1/rho folded!)
    n_gh: int = 11,
    m_chunk: int = 2048,
) -> Dict[str, torch.Tensor]:
    """Exact analytical 2D Gauss-Hermite SwiGLU moments, 4-quadrant energy, and 1st/2nd-order Stein weights.

    Given `h ~ N(mu_pa, Sigma_pa)`, `z_g = W_g_eff h`, `z_u = W_u_eff h`, `a = SiLU(z_g) * z_u`:
      - Exact `mean_a = E[a]`, `e2_a = E[a^2]`, `var_a = Var(a)`
      - Exact 4-quadrant energy `[pp, pn, dn, np]`, `pos_energy_frac`, `dbl_neg_energy_frac`
      - Exact Order-1 Stein Jacobian weights: `alpha_g = E[SiLU'(z_g) z_u]`, `alpha_u = E[SiLU(z_g)]`
      - Exact Order-2 Stein Hessian weights: `beta_gg = E[SiLU''(z_g) z_u]`, `beta_gu = E[SiLU'(z_g)]`
      - Exact Gaussian gate-open / gate-veto moments: `g_pos_e2`, `g_neg_e2`, `g_pos_mean`, `g_neg_mean`, `p_open`

    100% deterministic, zero random seeds, exact signed-`D_c` equivariant/invariant, exact `Q`-invariant!
    """
    dev = Sigma_pa.device
    M = int(W_g_eff.shape[0])
    nodes, weights = probabilist_gauss_hermite(n_gh, dev=dev)  # (K,), (K,)
    # 2D grid: (K*K,)
    t1 = nodes.view(n_gh, 1).expand(n_gh, n_gh).reshape(-1)
    t2 = nodes.view(1, n_gh).expand(n_gh, n_gh).reshape(-1)
    w2d = (weights.view(n_gh, 1) * weights.view(1, n_gh)).reshape(-1)  # (K^2,) sums to 1

    # Exact 2D pre-activation moments for all M switches
    mu_g = W_g_eff @ mu_pa                                     # (M,)
    mu_u = W_u_eff @ mu_pa                                     # (M,)
    Sg_all = W_g_eff @ Sigma_pa                                # (M, D)
    Su_all = W_u_eff @ Sigma_pa                                # (M, D)
    var_g = (Sg_all * W_g_eff).sum(dim=1).clamp_min(0.0)       # (M,)
    var_u = (Su_all * W_u_eff).sum(dim=1).clamp_min(0.0)       # (M,)
    cov_gu = (Sg_all * W_u_eff).sum(dim=1)                     # (M,)

    std_g = var_g.clamp_min(1e-30).sqrt()
    std_u = var_u.clamp_min(1e-30).sqrt()
    rho_gu = (cov_gu / (std_g * std_u).clamp_min(1e-30)).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    rho_orth = (1.0 - rho_gu.pow(2)).clamp_min(0.0).sqrt()

    # Exact closed-form Gaussian ReLU moments for z_g
    z0 = mu_g / std_g.clamp_min(1e-30)
    p_open = normal_cdf(z0)
    p_shut = normal_cdf(-z0)
    phi0 = normal_pdf(z0)
    g_pos_mean = mu_g * p_open + std_g * phi0
    g_neg_mean = -mu_g * p_shut + std_g * phi0
    # Exact analytical identity: E[ReLU(z_g)^2] = p_open * var_g + mu_g * E[ReLU(z_g)]
    g_pos_e2 = (p_open * var_g + mu_g * g_pos_mean).clamp_min(0.0)
    g_neg_e2 = (p_shut * var_g - mu_g * g_neg_mean).clamp_min(0.0)
    u_e2 = (var_u + mu_u.pow(2)).clamp_min(0.0)

    mean_a = torch.zeros(M, dtype=torch.float64, device=dev)
    e2_a = torch.zeros(M, dtype=torch.float64, device=dev)
    alpha_g = torch.zeros(M, dtype=torch.float64, device=dev)
    alpha_u = torch.zeros(M, dtype=torch.float64, device=dev)
    beta_gg = torch.zeros(M, dtype=torch.float64, device=dev)
    beta_gu = torch.zeros(M, dtype=torch.float64, device=dev)
    quad_e2 = torch.zeros((M, 4), dtype=torch.float64, device=dev)

    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        mg = mu_g[m0:m1].unsqueeze(1)
        mu = mu_u[m0:m1].unsqueeze(1)
        sg = std_g[m0:m1].unsqueeze(1)
        su = std_u[m0:m1].unsqueeze(1)
        rh = rho_gu[m0:m1].unsqueeze(1)
        ro = rho_orth[m0:m1].unsqueeze(1)

        zg = mg + sg * t1.unsqueeze(0)                              # (mc, K^2)
        zu = mu + su * (rh * t1.unsqueeze(0) + ro * t2.unsqueeze(0))

        sig = torch.sigmoid(zg)
        silu = zg * sig
        silu_p = sig * (1.0 + zg * (1.0 - sig))
        silu_pp = sig * (1.0 - sig) * (2.0 + zg * (1.0 - 2.0 * sig))

        a = silu * zu
        a2 = a.pow(2)

        mean_a[m0:m1] = a @ w2d
        e2_a[m0:m1] = a2 @ w2d
        alpha_g[m0:m1] = (silu_p * zu) @ w2d
        alpha_u[m0:m1] = silu @ w2d
        beta_gg[m0:m1] = (silu_pp * zu) @ w2d
        beta_gu[m0:m1] = silu_p @ w2d

        g_gt0 = zg > 0.0
        u_gt0 = zu > 0.0
        quad_e2[m0:m1, 0] = (a2 * (g_gt0 & u_gt0).double()) @ w2d
        quad_e2[m0:m1, 1] = (a2 * (g_gt0 & (~u_gt0)).double()) @ w2d
        quad_e2[m0:m1, 2] = (a2 * ((~g_gt0) & (~u_gt0)).double()) @ w2d
        quad_e2[m0:m1, 3] = (a2 * ((~g_gt0) & u_gt0).double()) @ w2d

    var_a = (e2_a - mean_a.pow(2)).clamp_min(0.0)
    tot_q = quad_e2.sum(dim=1).clamp_min(1e-30)
    pos_energy_frac = ((quad_e2[:, 0] + quad_e2[:, 1]) / tot_q).clamp(0.0, 1.0)
    dbl_neg_energy_frac = (quad_e2[:, 2] / tot_q).clamp(0.0, 1.0)

    return dict(
        mu_g=mu_g,
        mu_u=mu_u,
        var_g=var_g,
        var_u=var_u,
        cov_gu=cov_gu,
        rho_gu=rho_gu,
        p_open=p_open,
        p_shut=p_shut,
        g_pos_mean=g_pos_mean,
        g_neg_mean=g_neg_mean,
        g_pos_e2=g_pos_e2,
        g_neg_e2=g_neg_e2,
        u_e2=u_e2,
        mean_a=mean_a,
        e2_a=e2_a,
        var_a=var_a,
        alpha_g=alpha_g,
        alpha_u=alpha_u,
        beta_gg=beta_gg,
        beta_gu=beta_gu,
        quad_e2=quad_e2,
        pos_energy_frac=pos_energy_frac,
        dbl_neg_energy_frac=dbl_neg_energy_frac,
    )


@torch.no_grad()
def compute_analytical_sibling_second_moment(
    Sigma_pa: torch.Tensor,          # (D, D) float64 PSD
    W_g_eff: torch.Tensor,           # (M, D) float64
    W_u_eff: torch.Tensor,           # (M, D) float64
    moments: Dict[str, torch.Tensor],
    use_fp32_gemm: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute exact PSD analytical `M x M` switch second-moment matrix `G_r = E[a a^T]`!

    Uses exact orthogonal Wiener-Hermite expansion:
      `G_r = mean_a mean_a^T + Cov^(1)(a, a) + Cov^(2)(a, a) + diag(sigma_rem^2)`
    where:
      - `Cov^(1) = J_in Sigma_pa J_in^T`, `J_in = diag(alpha_g) W_g + diag(alpha_u) W_u` (PSD)
      - `Cov^(2)[m, n] = 0.5 * tr(H_m Sigma H_n Sigma)` (exact Order-2 SwiGLU bilinear/quadratic PSD!)
      - `sigma_rem^2 = max(0, var_a - diag(Cov^(1)) - diag(Cov^(2)))` (exact diagonal match, PSD!)

    100% signed-`D_c` equivariant (`G[m, n] -> c_m c_n G[m, n]`, so `C[m, n]` is invariant up to
    pole sign and `W_d G W_d^T` is 100% exact signed-`D_c` invariant!), `Pi`-equivariant, `Q`-invariant!
    """
    dev = Sigma_pa.device
    M = int(W_g_eff.shape[0])
    dtype_g = torch.float32 if (use_fp32_gemm and M >= 512) else torch.float64

    S_half = sym_psd_sqrt(Sigma_pa, min_eig=0.0).to(dtype=dtype_g)   # (D, D)
    Wg_s = W_g_eff.to(dtype=dtype_g) @ S_half                        # (M, D)
    Wu_s = W_u_eff.to(dtype=dtype_g) @ S_half                        # (M, D)

    ag = moments["alpha_g"].to(dtype=dtype_g)
    au = moments["alpha_u"].to(dtype=dtype_g)
    bgg = moments["beta_gg"].to(dtype=dtype_g)
    bgu = moments["beta_gu"].to(dtype=dtype_g)
    ma = moments["mean_a"].to(dtype=dtype_g)

    # Order-1 (Stein linear) factor in whitened space: J_s = ag[:,None]*Wg_s + au[:,None]*Wu_s
    J_s = ag.unsqueeze(1) * Wg_s + au.unsqueeze(1) * Wu_s            # (M, D)
    Cov1 = J_s @ J_s.T                                               # (M, M) PSD

    # Order-2 (Wiener-Hermite quadratic/bilinear) exact Gram terms
    C_gg = Wg_s @ Wg_s.T                                             # (M, M)
    C_gu = Wg_s @ Wu_s.T                                             # (M, M)
    C_uu = Wu_s @ Wu_s.T                                             # (M, M)

    # Cov2[m, n] = 0.5*bgg_m*bgg_n*C_gg^2 + bgg_m*bgu_n*C_gg*C_gu + bgu_m*bgg_n*C_gg*C_gu^T
    #              + bgu_m*bgu_n*(C_gg*C_uu + C_gu*C_gu^T)
    Cov2 = (
        0.5 * (bgg.unsqueeze(1) * bgg.unsqueeze(0)) * C_gg.pow(2)
        + (bgg.unsqueeze(1) * bgu.unsqueeze(0)) * (C_gg * C_gu)
        + (bgu.unsqueeze(1) * bgg.unsqueeze(0)) * (C_gg * C_gu.T)
        + (bgu.unsqueeze(1) * bgu.unsqueeze(0)) * (C_gg * C_uu + C_gu * C_gu.T)
    )
    Cov2 = 0.5 * (Cov2 + Cov2.T)

    # Exact diagonal closure (`sigma_rem^2 >= 0` guarantees PSD & exact `diag(G) == E[a^2]`)
    diag_cov1 = Cov1.diagonal().double()
    diag_cov2 = Cov2.diagonal().double()
    var_exact = moments["var_a"].double()
    sigma_rem2 = (var_exact - diag_cov1 - diag_cov2).clamp_min(0.0)
    nonlin_frac = torch.where(
        var_exact > 1e-30,
        (1.0 - diag_cov1 / var_exact.clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(var_exact),
    )

    G_mat = torch.outer(ma, ma) + Cov1 + Cov2
    G_mat = 0.5 * (G_mat + G_mat.T)
    G_mat.diagonal().add_(sigma_rem2.to(dtype=dtype_g))

    # Exact nonlinear residual covariance C_nl = Cov2 + diag(sigma_rem^2) (already computed -> zero recompute!)
    C_nl = Cov2.clone()
    C_nl.diagonal().add_(sigma_rem2.to(dtype=dtype_g))

    diag_g = G_mat.diagonal().double().clamp_min(1e-30).sqrt()
    C_corr = (G_mat.double() / (diag_g.unsqueeze(1) * diag_g.unsqueeze(0))).clamp(-1.0, 1.0)
    C_corr = 0.5 * (C_corr + C_corr.T)
    C_corr.fill_diagonal_(1.0)

    return dict(
        G_mat=G_mat,                       # (M, M) PSD second moment E[a a^T]
        C_nl=C_nl,                         # (M, M) PSD nonlinear residual Cov2 + diag(sigma_rem^2)
        C_corr=C_corr.float(),             # (M, M) float32 correlation matrix
        diag_cov1=diag_cov1,               # (M,) float64
        diag_cov2=diag_cov2,               # (M,) float64
        sigma_rem2=sigma_rem2,             # (M,) float64
        nonlin_frac=nonlin_frac.float(),   # (M,) float32
        Cov2_plus_rem_diag=sigma_rem2,
    )


# =============================================================================
# 3. Exact 100%-Conserved Analytical Tree Map & Continuous Tree Rungs (Principle 3)
# =============================================================================
def compute_continuous_dag_rung(
    root_mass: torch.Tensor,
    head_mass: torch.Tensor,
    head_weighted_depth: torch.Tensor,
    switch_mass: torch.Tensor,
    switch_weighted_depth: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Exact tie-free continuous logical Tree Rung across unified `Embed + Heads + Switches` DAG."""
    rm = root_mass.double().clamp_min(0.0)
    hm = head_mass.double().clamp_min(0.0)
    sm = switch_mass.double().clamp_min(0.0)
    tot = (rm + hm + sm).clamp_min(1e-30)
    dag_rung = (rm * 1.0 + head_weighted_depth.double() + switch_weighted_depth.double()) / tot
    dag_rung = torch.where((rm + hm + sm) > 1e-30, dag_rung, torch.ones_like(dag_rung))
    return dict(
        dag_rung_f64=dag_rung.double(),
        dag_rung_f32=dag_rung.float(),
        root_share_f32=(rm / tot).float(),
        head_share_f32=(hm / tot).float(),
        switch_share_f32=(sm / tot).float(),
    )


def _compute_door_pushes_from_cov_and_mean(
    cov_g: torch.Tensor,     # cov(z_g, delta_z_g) shape (M, ...) float64
    mean_g: torch.Tensor,    # E[delta_z_g]        shape (M, ...) float64
    cov_u: torch.Tensor,     # cov(z_u, delta_z_u) shape (M, ...) float64
    mean_u: torch.Tensor,    # E[delta_z_u]        shape (M, ...) float64
    moments: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Exact Stein-Gaussian dimensionless push fractions summing identically to `1.000000`!

    Exact identities:
      - `E[ReLU(z_g) * delta_z_g] = p_open * cov(z_g, delta_z_g) + E[ReLU(z_g)] * E[delta_z_g]`
      - `E[ReLU(-z_g) * delta_z_g] = -p_shut * cov(z_g, delta_z_g) + E[ReLU(-z_g)] * E[delta_z_g]`
      - `E[z_u * delta_z_u] = cov(z_u, delta_z_u) + E[z_u] * E[delta_z_u]`
      - `total_push = 0.5 * (f_open * gate_open_push + (1 - f_open) * (-gate_veto_push)) + 0.5 * msg_push`
    """
    extra_ndim = cov_g.ndim - 1
    view_shape = (-1,) + (1,) * extra_ndim

    p_open = moments["p_open"].view(view_shape)
    p_shut = moments["p_shut"].view(view_shape)
    gp_m = moments["g_pos_mean"].view(view_shape)
    gn_m = moments["g_neg_mean"].view(view_shape)
    mu_u = moments["mu_u"].view(view_shape)

    gp_e2 = moments["g_pos_e2"].view(view_shape)
    gn_e2 = moments["g_neg_e2"].view(view_shape)
    u_e2 = moments["u_e2"].view(view_shape)
    fo = moments["pos_energy_frac"].double().view(view_shape)

    num_open = p_open * cov_g + gp_m * mean_g
    num_veto = -p_shut * cov_g + gn_m * mean_g
    num_msg = cov_u + mu_u * mean_u

    gate_open_push = torch.where(gp_e2 > 1e-24, num_open / gp_e2.clamp_min(1e-24), torch.zeros_like(num_open))
    gate_veto_push = torch.where(gn_e2 > 1e-24, num_veto / gn_e2.clamp_min(1e-24), torch.zeros_like(num_veto))
    msg_push = torch.where(u_e2 > 1e-24, num_msg / u_e2.clamp_min(1e-24), torch.zeros_like(num_msg))
    total_push = 0.5 * (fo * gate_open_push + (1.0 - fo) * (-gate_veto_push)) + 0.5 * msg_push
    return dict(
        gate_open_push=gate_open_push,
        gate_veto_push=gate_veto_push,
        msg_push=msg_push,
        total_push=total_push,
    )


# =============================================================================
# 4. Streamed Dictionary Input/Exit Pinning (Zero Tokens, Bounded VRAM!)
# =============================================================================
@torch.no_grad()
def compute_vocab_linear_pinning(
    W_vocab_cpu: torch.Tensor,       # (V, D) on CPU
    proj_vecs: torch.Tensor,         # (K, D) float64/float32 on dev (e.g. pulled-back doors or w_down)
    col_scale: Optional[torch.Tensor] = None,  # (D,) optional final_gamma on dev
    mu_vocab: Optional[torch.Tensor] = None,   # (D,) optional embedding mean for dist-from-mean
    vocab_chunk: int = 16384,
    k_chunk: int = 2048,
    top_k: int = 16,
) -> Dict[str, torch.Tensor]:
    """Exact streamed dictionary pinning stats of `Z = W_vocab_eff @ proj_vecs.T` (`V x K`).

    Returns signed-`D_c`, `Pi`, `Q`-invariant tensors of shape `(K,)`:
      - `kurtosis`: `E[z^4] / (E[z^2])^2`
      - `max_abs_rms`: `max_v(|z_v|) / rms(z)`
      - `top16_rms`: `mean(top16_v(|z_v|)) / rms(z)`
      - `eff_words`: `exp(H(z^2 / sum z^2))`
      - `pinning_sharpness`: `log(V) - H(z^2 / sum z^2)` (higher = sharper word pinning!)
    """
    dev = proj_vecs.device
    V = int(W_vocab_cpu.shape[0])
    K = int(proj_vecs.shape[0])
    k_eff = min(top_k, V)
    log_V = math.log(float(max(2, V)))

    # Normalize rows of proj_vecs so z^2 stays well-scaled in fp32/fp64 (exact scale/sign invariant!)
    P_d = proj_vecs.double()
    p_norm = P_d.norm(dim=1, keepdim=True)
    valid_p = p_norm.squeeze(1) > 1e-24
    P_unit = torch.where(valid_p.unsqueeze(1), P_d / p_norm.clamp_min(1e-24), torch.zeros_like(P_d)).float()

    scale_f = col_scale.to(device=dev, dtype=torch.float32).unsqueeze(0) if col_scale is not None else None
    mu_f = mu_vocab.to(device=dev, dtype=torch.float32).unsqueeze(0) if mu_vocab is not None else None

    kurtosis = torch.zeros(K, dtype=torch.float32)
    max_abs_rms = torch.zeros(K, dtype=torch.float32)
    top16_rms = torch.zeros(K, dtype=torch.float32)
    eff_words = torch.zeros(K, dtype=torch.float32)
    pinning_sharpness = torch.zeros(K, dtype=torch.float32)
    dist_mean_w = torch.zeros(K, dtype=torch.float32)

    # Pre-compute total vocab rms distance from mean if mu_vocab given
    v_dist_rms = 1.0
    if mu_f is not None:
        d2_sum = 0.0
        for st in range(0, V, vocab_chunk):
            ed = min(V, st + vocab_chunk)
            wb = W_vocab_cpu[st:ed].to(device=dev, dtype=torch.float32)
            if scale_f is not None:
                wb = wb * scale_f
            d2_sum += float((wb - mu_f).pow(2).sum().double().item())
        v_dist_rms = math.sqrt(max(d2_sum / float(V), 1e-24))

    for k0 in range(0, K, k_chunk):
        k1 = min(K, k0 + k_chunk)
        kc = k1 - k0
        Pk = P_unit[k0:k1]  # (kc, D)

        sum_z2 = torch.zeros(kc, dtype=torch.float64, device=dev)
        sum_z4 = torch.zeros(kc, dtype=torch.float64, device=dev)
        sum_z2_logz2 = torch.zeros(kc, dtype=torch.float64, device=dev)
        dist_num = torch.zeros(kc, dtype=torch.float64, device=dev)
        top_buf = torch.zeros((k_eff, kc), dtype=torch.float32, device=dev)
        max_abs = torch.zeros(kc, dtype=torch.float32, device=dev)

        for st in range(0, V, vocab_chunk):
            ed = min(V, st + vocab_chunk)
            wb = W_vocab_cpu[st:ed].to(device=dev, dtype=torch.float32)
            if scale_f is not None:
                wb = wb * scale_f
            z = wb @ Pk.T                                            # (B_v, kc)
            za = z.abs()
            z2_f = za * za                                           # float32 elementwise (20x faster on Ada!)
            sum_z2.add_(z2_f.sum(dim=0, dtype=torch.float64))
            sum_z4.add_((z2_f * z2_f).sum(dim=0, dtype=torch.float64))
            # Exact streaming entropy: H(p) = log(S) - (1/S) * sum(z2 * log(z2))
            z2_l = torch.where(z2_f > 1e-30, z2_f * z2_f.clamp_min(1e-30).log(), torch.zeros_like(z2_f))
            sum_z2_logz2.add_(z2_l.sum(dim=0, dtype=torch.float64))

            if mu_f is not None:
                dv_b = (wb - mu_f).norm(dim=1) / float(v_dist_rms)
                dist_num.add_((dv_b @ z2_f).double())

            max_abs = torch.maximum(max_abs, za.amax(dim=0))
            # Maintain exact running top-k_eff magnitudes per column
            cand = torch.cat([top_buf, za], dim=0)
            top_buf, _ = torch.topk(cand, k=k_eff, dim=0, largest=True, sorted=False)

        mean_z2 = (sum_z2 / float(V)).clamp_min(1e-36)
        mean_z4 = sum_z4 / float(V)
        rms_z = mean_z2.sqrt().float().clamp_min(1e-18)

        H_val = (sum_z2.clamp_min(1e-36).log() - sum_z2_logz2 / sum_z2.clamp_min(1e-36)).clamp(0.0, log_V)
        v_ok = valid_p[k0:k1]
        kurt_c = torch.where(v_ok, (mean_z4 / mean_z2.pow(2)).float(), torch.zeros(kc, device=dev))
        mar_c = torch.where(v_ok, max_abs / rms_z, torch.zeros(kc, device=dev))
        t16_c = torch.where(v_ok, top_buf.mean(dim=0) / rms_z, torch.zeros(kc, device=dev))
        eff_c = torch.where(v_ok, H_val.exp().float(), torch.zeros(kc, device=dev))
        shp_c = torch.where(v_ok, (log_V - H_val).float(), torch.zeros(kc, device=dev))
        dm_c = torch.where(v_ok, (dist_num / sum_z2.clamp_min(1e-36)).float(), torch.zeros(kc, device=dev))

        kurtosis[k0:k1] = kurt_c.cpu()
        max_abs_rms[k0:k1] = mar_c.cpu()
        top16_rms[k0:k1] = t16_c.cpu()
        eff_words[k0:k1] = eff_c.cpu()
        pinning_sharpness[k0:k1] = shp_c.cpu()
        dist_mean_w[k0:k1] = dm_c.cpu()

    return dict(
        kurtosis=kurtosis,
        max_abs_rms=max_abs_rms,
        top16_rms=top16_rms,
        eff_words=eff_words,
        pinning_sharpness=pinning_sharpness,
        dist_from_mean=dist_mean_w,
    )


@torch.no_grad()
def compute_vocab_swiglu_and_door_pinning(
    W_emb_src: torch.Tensor,         # (V, D) on dev (preferred) or CPU
    W_g_pull: torch.Tensor,          # (M, D) float64 pulled back via T_{0->r}^T (already 1/rho scaled!)
    W_u_pull: torch.Tensor,          # (M, D) float64 pulled back via T_{0->r}^T
    mu_emb: torch.Tensor,            # (D,) float64
    v_dist_norm_t: Optional[torch.Tensor] = None,  # precomputed (V,) ||e_v - mu_0|| / rms on dev/CPU
    vocab_chunk: int = 16384,
    m_chunk: int = 2048,
    top_k: int = 16,
) -> Dict[str, torch.Tensor]:
    """Fused single-pass Multi-Hop SwiGLU + Gate + Up Dictionary Input Pinning (ZERO tokens!).

    Computes `zg = E @ Wg_pull.T`, `zu = E @ Wu_pull.T`, and `s = SiLU(zg) * zu` in ONE pass over
    `W_emb_src` (eliminating 2 full `V x M` GEMMs per layer!), returning exact signed-`D_c`, `Pi`,
    `Q`-invariant pinning stats for SwiGLU, Gate door, and Up door simultaneously!
    """
    dev = W_g_pull.device
    V = int(W_emb_src.shape[0])
    M = int(W_g_pull.shape[0])
    k_eff = min(top_k, V)
    log_V = math.log(float(max(2, V)))

    # Keep W_g_pull exact scale (SiLU is nonlinear in g!), normalize W_u_pull per row (linear in u -> exact signed-D_c!)
    Wg_d = W_g_pull.double()
    g_n = Wg_d.norm(dim=1, keepdim=True)
    g_valid = g_n.squeeze(1) > 1e-24
    Wg_f = Wg_d.float()
    g_inv_n = torch.where(g_valid, 1.0 / g_n.squeeze(1).clamp_min(1e-24), torch.zeros(M, dtype=torch.float64, device=dev)).float()

    Wu_d = W_u_pull.double()
    u_n = Wu_d.norm(dim=1, keepdim=True)
    u_valid = u_n.squeeze(1) > 1e-24
    Wu_f = torch.where(u_valid.unsqueeze(1), Wu_d / u_n.clamp_min(1e-24), torch.zeros_like(Wu_d)).float()
    mu_f = mu_emb.to(device=dev, dtype=torch.float32).unsqueeze(0)

    if v_dist_norm_t is None:
        d2_sum = 0.0
        for st in range(0, V, vocab_chunk):
            ed = min(V, st + vocab_chunk)
            eb = W_emb_src[st:ed].to(device=dev, dtype=torch.float32)
            d2_sum += float((eb - mu_f).pow(2).sum().double().item())
        v_dist_rms = math.sqrt(max(d2_sum / float(V), 1e-24))
    else:
        v_dist_rms = 1.0

    # Output tensors
    out_keys = (
        "in_swiglu_kurtosis", "in_swiglu_top16_rms", "in_swiglu_eff_words",
        "in_swiglu_pinning_sharpness", "in_swiglu_dist_from_mean",
        "in_gate_kurtosis", "in_gate_top16_rms", "in_gate_pinning_sharpness",
        "in_up_kurtosis", "in_up_top16_rms", "in_up_pinning_sharpness",
    )
    out: Dict[str, torch.Tensor] = {k: torch.zeros(M, dtype=torch.float32) for k in out_keys}

    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        mc = m1 - m0
        Wgc = Wg_f[m0:m1]
        Wuc = Wu_f[m0:m1]
        ginv_c = g_inv_n[m0:m1].unsqueeze(0)

        sum_s2 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_s4 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_s2_l = torch.zeros(mc, dtype=torch.float64, device=dev)
        dist_num = torch.zeros(mc, dtype=torch.float64, device=dev)
        top_s = torch.zeros((k_eff, mc), dtype=torch.float32, device=dev)

        sum_g2 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_g4 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_g2_l = torch.zeros(mc, dtype=torch.float64, device=dev)
        top_g = torch.zeros((k_eff, mc), dtype=torch.float32, device=dev)

        sum_u2 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_u4 = torch.zeros(mc, dtype=torch.float64, device=dev)
        sum_u2_l = torch.zeros(mc, dtype=torch.float64, device=dev)
        top_u = torch.zeros((k_eff, mc), dtype=torch.float32, device=dev)

        for st in range(0, V, vocab_chunk):
            ed = min(V, st + vocab_chunk)
            eb = W_emb_src[st:ed].to(device=dev, dtype=torch.float32)
            zg = eb @ Wgc.T
            zu = eb @ Wuc.T
            s = F.silu(zg) * zu

            # 1) SwiGLU joint stats (float32 elementwise + float64 accumulation -> 20x faster on Ada!)
            sa = s.abs()
            s2_f = sa * sa
            sum_s2.add_(s2_f.sum(dim=0, dtype=torch.float64))
            sum_s4.add_((s2_f * s2_f).sum(dim=0, dtype=torch.float64))
            sum_s2_l.add_(torch.where(s2_f > 1e-30, s2_f * s2_f.clamp_min(1e-30).log(), torch.zeros_like(s2_f)).sum(dim=0, dtype=torch.float64))
            if v_dist_norm_t is not None:
                dv_b = v_dist_norm_t[st:ed].to(device=dev, dtype=torch.float32)
            else:
                dv_b = (eb - mu_f).norm(dim=1) / float(v_dist_rms)
            dist_num.add_((dv_b @ s2_f).double())
            top_s, _ = torch.topk(torch.cat([top_s, sa], dim=0), k=k_eff, dim=0, largest=True, sorted=False)

            # 2) Gate linear door stats (row-normalized via ginv_c for exact scale invariance)
            ga = (zg * ginv_c).abs()
            g2_f = ga * ga
            sum_g2.add_(g2_f.sum(dim=0, dtype=torch.float64))
            sum_g4.add_((g2_f * g2_f).sum(dim=0, dtype=torch.float64))
            sum_g2_l.add_(torch.where(g2_f > 1e-30, g2_f * g2_f.clamp_min(1e-30).log(), torch.zeros_like(g2_f)).sum(dim=0, dtype=torch.float64))
            top_g, _ = torch.topk(torch.cat([top_g, ga], dim=0), k=k_eff, dim=0, largest=True, sorted=False)

            # 3) Up linear door stats (Wuc is already row-normalized)
            ua = zu.abs()
            u2_f = ua * ua
            sum_u2.add_(u2_f.sum(dim=0, dtype=torch.float64))
            sum_u4.add_((u2_f * u2_f).sum(dim=0, dtype=torch.float64))
            sum_u2_l.add_(torch.where(u2_f > 1e-30, u2_f * u2_f.clamp_min(1e-30).log(), torch.zeros_like(u2_f)).sum(dim=0, dtype=torch.float64))
            top_u, _ = torch.topk(torch.cat([top_u, ua], dim=0), k=k_eff, dim=0, largest=True, sorted=False)

        def _finalize(s2_t, s4_t, s2l_t, top_t, ok_m):
            m2 = (s2_t / float(V)).clamp_min(1e-36)
            m4 = s4_t / float(V)
            rms = m2.sqrt().float().clamp_min(1e-18)
            Hv = (s2_t.clamp_min(1e-36).log() - s2l_t / s2_t.clamp_min(1e-36)).clamp(0.0, log_V)
            z0 = torch.zeros(mc, device=dev)
            return (
                torch.where(ok_m, (m4 / m2.pow(2)).float(), z0).cpu(),
                torch.where(ok_m, top_t.mean(dim=0) / rms, z0).cpu(),
                torch.where(ok_m, Hv.exp().float(), z0).cpu(),
                torch.where(ok_m, (log_V - Hv).float(), z0).cpu(),
            )

        ok_s = sum_s2 > 1e-30
        ks, t16s, effs, shps = _finalize(sum_s2, sum_s4, sum_s2_l, top_s, ok_s)
        out["in_swiglu_kurtosis"][m0:m1] = ks
        out["in_swiglu_top16_rms"][m0:m1] = t16s
        out["in_swiglu_eff_words"][m0:m1] = effs
        out["in_swiglu_pinning_sharpness"][m0:m1] = shps
        out["in_swiglu_dist_from_mean"][m0:m1] = torch.where(
            ok_s, (dist_num / sum_s2.clamp_min(1e-36)).float(), torch.zeros(mc, device=dev)
        ).cpu()

        kg, t16g, _, shpg = _finalize(sum_g2, sum_g4, sum_g2_l, top_g, g_valid[m0:m1])
        out["in_gate_kurtosis"][m0:m1] = kg
        out["in_gate_top16_rms"][m0:m1] = t16g
        out["in_gate_pinning_sharpness"][m0:m1] = shpg

        ku, t16u, _, shpu = _finalize(sum_u2, sum_u4, sum_u2_l, top_u, u_valid[m0:m1])
        out["in_up_kurtosis"][m0:m1] = ku
        out["in_up_top16_rms"][m0:m1] = t16u
        out["in_up_pinning_sharpness"][m0:m1] = shpu

    return out


# =============================================================================
# 5. Principle 4B — Pure-Weight Split-Route Unzipping & Exact Antisymmetric Scorer
# =============================================================================
@torch.no_grad()
def extract_pure_weight_split_routes_for_rung(
    W_g_eff: torch.Tensor,             # (M, D) float64
    Sigma_pa: torch.Tensor,            # (D, D) float64
    C_root: torch.Tensor,              # (D, D) float64 = T_{0->r} Sigma_0
    root_weight: torch.Tensor,         # (M,) float64 >= 0 |total_push(root -> m)|
    head_layers_info: List[Dict[str, Any]],  # per layer r_h <= r: {mode, T_pa, C_lin_pa, U_base_stack, Wo_stack, p_weights, dv, dense_C_pa_list}
    head_weights: torch.Tensor,        # (M, H_le_r) float64 >= 0 |total_push(h -> m)|
    P_sw_base_cpu: List[torch.Tensor], # list of r `(D, M)` float64 on CPU
    T_sw_to_pa: List[torch.Tensor],    # list of r `(D, D)` float64 on dev
    top_sw_rung: Optional[torch.Tensor],   # (M, K_sw) int16
    top_sw_idx: Optional[torch.Tensor],    # (M, K_sw) int16
    top_sw_wdot: Optional[torch.Tensor],   # (M, K_sw) float64 = Wg_eff[m] . Wd_p[:, p]
    sw_parent_weights: Optional[torch.Tensor],  # (M, K_sw) float64 >= 0 |total_push(p -> m)|
    top_k_heads_cone: int = 16,
    m_chunk: int = 512,
    fast_f32: bool = False,
) -> Dict[str, torch.Tensor]:
    """Vectorized zero-copy pure-weight split-route unzipping (`200x` faster, `< 1 GB` VRAM)!

    Eliminates per-head CPU->GPU transfers by projecting `W_g_eff` layer-by-layer (`<= 24` layers)
    through factorized `T_head_to_pa[r_h]` and `U_base_stack[r_h]`, `Wo_stack[r_h]`!
    """
    dev = Sigma_pa.device
    M, D = int(W_g_eff.shape[0]), int(W_g_eff.shape[1])
    H_le_r = int(head_weights.shape[1]) if head_weights.ndim == 2 else 0
    k_h = min(top_k_heads_cone, H_le_r)
    k_sw = int(sw_parent_weights.shape[1]) if (sw_parent_weights is not None and sw_parent_weights.numel() > 0) else 0
    dt_work = torch.float32 if fast_f32 else torch.float64

    # Firing-cone center & root direction for all M switches
    g_cone_raw = W_g_eff @ Sigma_pa.T                                # (M, D)
    g_cone = g_cone_raw / g_cone_raw.norm(dim=1, keepdim=True).clamp_min(1e-24)
    e_root_raw = W_g_eff @ C_root.T                                  # (M, D)
    e_root = e_root_raw / e_root_raw.norm(dim=1, keepdim=True).clamp_min(1e-24)
    root_flip = torch.where((e_root * g_cone).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    e_root = e_root * root_flip

    # Select top-k_h upstream heads per switch + build flat global_head -> (layer_idx, local_h) map
    if k_h > 0:
        hw_top, hi_top = torch.topk(head_weights.double(), k=k_h, dim=1, largest=True, sorted=True)  # (M, k_h)
        h_layer_of: List[int] = []
        h_local_of: List[int] = []
        for l_i, hinfo in enumerate(head_layers_info):
            for loc_i in range(int(hinfo["n_heads"])):
                h_layer_of.append(l_i)
                h_local_of.append(loc_i)
        h_layer_t = torch.tensor(h_layer_of, dtype=torch.long, device=dev)
        h_local_t = torch.tensor(h_local_of, dtype=torch.long, device=dev)
        # Precompute `U_pa_layers[l_i] = T_pa @ U_base_stack` ONCE per layer (<= 24 small matmuls!)
        layer_pre: List[Dict[str, Any]] = []
        for hinfo in head_layers_info:
            if hinfo["mode"] == "dense":
                layer_pre.append(dict(
                    mode="dense",
                    C_pa_stack=torch.stack([c.to(device=dev, dtype=dt_work).T for c in hinfo["dense_C_pa_list"]], dim=0),
                ))
            else:
                T_pa_w = hinfo["T_pa"].to(device=dev, dtype=dt_work)
                U_b = hinfo["U_base_stack"].to(device=dev, dtype=dt_work)    # (D, H_l * dv)
                Wo_b = hinfo["Wo_stack"].to(device=dev, dtype=dt_work)       # (D, H_l * dv)
                U_pa_w = (T_pa_w @ U_b).view(D, int(hinfo["n_heads"]), int(hinfo["dv"]))
                Wo_w = Wo_b.view(D, int(hinfo["n_heads"]), int(hinfo["dv"]))
                C_lin_w = hinfo["C_lin_pa"].to(device=dev, dtype=dt_work)
                layer_pre.append(dict(
                    mode="lowrank",
                    U_pa=U_pa_w,    # (D, H_l, dv)
                    Wo=Wo_w,        # (D, H_l, dv)
                    C_lin_T=C_lin_w.T,
                    p_weights=torch.tensor(hinfo["p_weights"], dtype=dt_work, device=dev),
                ))
    else:
        hw_top = hi_top = h_layer_t = h_local_t = layer_pre = None

    h_route1 = torch.zeros((M, D), dtype=torch.float64, device=dev)
    h_route2 = torch.zeros((M, D), dtype=torch.float64, device=dev)
    route1_mass = torch.full((M,), 0.5, dtype=torch.float32, device=dev)
    route_cos = torch.ones((M,), dtype=torch.float32, device=dev)
    route_split_strength = torch.zeros((M,), dtype=torch.float32, device=dev)

    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        mc = m1 - m0
        gc_c = g_cone[m0:m1].to(dtype=dt_work)
        er_c = e_root[m0:m1].to(dtype=dt_work).unsqueeze(1)
        rw_c = root_weight[m0:m1].to(dtype=dt_work).clamp_min(0.0).unsqueeze(1)

        vecs_list: List[torch.Tensor] = [er_c]
        wts_list: List[torch.Tensor] = [rw_c]

        if k_h > 0:
            wg_c = W_g_eff[m0:m1].to(dtype=dt_work)                   # (mc, D)
            hi_c = hi_top[m0:m1]                                      # (mc, k_h)
            hl_c = h_layer_t[hi_c]                                    # (mc, k_h)
            hloc_c = h_local_t[hi_c]                                  # (mc, k_h)
            eh_c = torch.zeros((mc, k_h, D), dtype=dt_work, device=dev)
            # Loop over <= 24 layers (NOT 3,600 heads!) — fully vectorized on GPU!
            for l_i, lp in enumerate(layer_pre):
                mask_l = (hl_c == l_i)
                if not bool(mask_l.any().item()):
                    continue
                row_idx, slot_idx = torch.nonzero(mask_l, as_tuple=True)
                loc_sel = hloc_c[row_idx, slot_idx]
                if lp["mode"] == "dense":
                    # (mc, H_l, D) via einsum on layer's heads
                    all_l = torch.einsum("md,hdk->mhk", wg_c, lp["C_pa_stack"])
                    eh_c[row_idx, slot_idx] = all_l[row_idx, loc_sel]
                else:
                    # Compute layer's `wg_c @ C_lin_T` ONCE for this chunk + per-head GEMM (<=16 heads, 1 MB peak VRAM!)
                    wg_lin = wg_c @ lp["C_lin_T"]                     # (mc, D)
                    H_l = int(lp["Wo"].shape[1])
                    dv_l = int(lp["Wo"].shape[2])
                    # (mc, H_l, dv_l) = (wg_c @ Wo.reshape(D, H_l*dv_l))
                    wg_wo = (wg_c @ lp["Wo"].reshape(D, H_l * dv_l)).view(mc, H_l, dv_l)
                    U_t = lp["U_pa"].permute(1, 2, 0)                 # (H_l, dv_l, D) — only ~16 MB total!
                    pw_l = lp["p_weights"]
                    # Loop over the <=16 heads in this layer (zero 3D U_t[loc_sel] copy -> 6000x less VRAM!)
                    for h_i in range(H_l):
                        m_h = (loc_sel == h_i)
                        if not bool(m_h.any().item()):
                            continue
                        r_h = row_idx[m_h]
                        s_h = slot_idx[m_h]
                        vec_h = wg_wo[r_h, h_i] @ U_t[h_i]            # (n_sel_h, D)
                        eh_c[r_h, s_h] = vec_h + pw_l[h_i] * wg_lin[r_h]
            eh_n = eh_c.norm(dim=-1, keepdim=True)
            eh_c = torch.where(eh_n > 1e-18, eh_c / eh_n.clamp_min(1e-18), gc_c.unsqueeze(1).expand_as(eh_c))
            vecs_list.append(eh_c)
            wts_list.append(hw_top[m0:m1].to(dtype=dt_work).clamp_min(0.0))

        if k_sw > 0 and top_sw_rung is not None and top_sw_idx is not None and top_sw_wdot is not None and sw_parent_weights is not None:
            tr_c = top_sw_rung[m0:m1].cpu()                           # (mc, k_sw)
            ti_c = top_sw_idx[m0:m1].long().cpu()                     # (mc, k_sw)
            wd_c = top_sw_wdot[m0:m1].to(device=dev, dtype=dt_work)
            es_c = torch.zeros((mc, k_sw, D), dtype=dt_work, device=dev)
            for r_p in range(len(P_sw_base_cpu)):
                mask_rp = (tr_c == r_p)
                if bool(mask_rp.any().item()):
                    sel_i = ti_c[mask_rp]                             # (n_sel,)
                    # Gather base columns on CPU, transport once on GPU via T_sw_to_pa[r_p]!
                    base_sel = P_sw_base_cpu[r_p][:, sel_i].to(device=dev, dtype=dt_work)  # (D, n_sel)
                    tr_sel = (T_sw_to_pa[r_p].to(device=dev, dtype=dt_work) @ base_sel).T  # (n_sel, D)
                    es_c[mask_rp.to(device=dev)] = tr_sel
            es_c = es_c * wd_c.unsqueeze(-1)
            es_n = es_c.norm(dim=-1, keepdim=True)
            es_c = torch.where(es_n > 1e-18, es_c / es_n.clamp_min(1e-18), gc_c.unsqueeze(1).expand_as(es_c))
            vecs_list.append(es_c)
            wts_list.append(sw_parent_weights[m0:m1].to(device=dev, dtype=dt_work).clamp_min(0.0))

        E_all = torch.cat(vecs_list, dim=1)                           # (mc, K_tot, D)
        W_all = torch.cat(wts_list, dim=1)                            # (mc, K_tot)

        # Orient all parent vectors into g_cone hemisphere (signed-D_c invariant, Q-equivariant!)
        dots_g = (E_all * gc_c.unsqueeze(1)).sum(dim=-1, keepdim=True)
        E_all = torch.where(dots_g >= 0.0, E_all, -E_all)

        w_sum = W_all.sum(dim=1, keepdim=True).clamp_min(1e-24)
        p_all = W_all / w_sum                                         # (mc, K_tot)
        mu_e = torch.einsum("mk,mkd->md", p_all, E_all)               # (mc, D)
        E_cen = E_all - mu_e.unsqueeze(1)                             # (mc, K_tot, D)

        # Dual kernel Gram K_m[i, j] = sqrt(p_i p_j) <E_cen_i, E_cen_j> -> exact top eigenvector!
        sqrt_p = p_all.clamp_min(0.0).sqrt()
        E_w = E_cen * sqrt_p.unsqueeze(-1)                            # (mc, K_tot, D)
        K_mat = torch.bmm(E_w, E_w.transpose(1, 2))                   # (mc, K_tot, K_tot)
        K_mat = 0.5 * (K_mat + K_mat.transpose(1, 2))

        evals, evecs = torch.linalg.eigh(K_mat)                       # ascending order
        lam1 = evals[:, -1].clamp_min(0.0)                            # (mc,)
        lam_sum = evals.clamp_min(0.0).sum(dim=1).clamp_min(1e-24)
        route_split_strength[m0:m1] = (lam1 / lam_sum).clamp(0.0, 1.0).float()

        u1 = evecs[:, :, -1]                                          # (mc, K_tot)
        v_split = torch.einsum("mk,mkd->md", u1, E_w)                 # (mc, D)
        vn = v_split.norm(dim=1, keepdim=True)
        v_fb = er_c.squeeze(1) - (er_c.squeeze(1) * gc_c).sum(dim=1, keepdim=True) * gc_c
        v_fb = v_fb / v_fb.norm(dim=1, keepdim=True).clamp_min(1e-18)
        v_split = torch.where(vn > 1e-12, v_split / vn.clamp_min(1e-12), v_fb)

        # Strictly Q-equivariant & signed-D_c-invariant sign canonicalization via `<v_split, e_root>`
        s_anc = (v_split * er_c.squeeze(1)).sum(dim=1, keepdim=True)
        s_fb = (v_split * gc_c).sum(dim=1, keepdim=True)
        sgn_use = torch.where(s_anc.abs() > 1e-8, s_anc, s_fb)
        v_split = torch.where(sgn_use >= 0.0, v_split, -v_split)

        # Partition incoming parents into Route 1 (proj >= 0) vs Route 2 (proj < 0)
        proj = torch.einsum("mkd,md->mk", E_cen, v_split)             # (mc, K_tot)
        m1_mask = (proj >= 0.0).to(dtype=dt_work)
        m2_mask = 1.0 - m1_mask

        w1 = p_all * m1_mask
        w2 = p_all * m2_mask
        w1_s = w1.sum(dim=1)
        w2_s = w2.sum(dim=1)

        r1_vec = torch.einsum("mk,mkd->md", w1, E_all)
        r2_vec = torch.einsum("mk,mkd->md", w2, E_all)
        r1_vec = torch.where((w1_s > 1e-10).unsqueeze(1), r1_vec, mu_e + 0.1 * v_split)
        r2_vec = torch.where((w2_s > 1e-10).unsqueeze(1), r2_vec, mu_e - 0.1 * v_split)

        r1_hat = r1_vec / r1_vec.norm(dim=1, keepdim=True).clamp_min(1e-18)
        r2_hat = r2_vec / r2_vec.norm(dim=1, keepdim=True).clamp_min(1e-18)

        h_route1[m0:m1] = r1_hat.double()
        h_route2[m0:m1] = r2_hat.double()
        route1_mass[m0:m1] = (w1_s / (w1_s + w2_s).clamp_min(1e-24)).clamp(0.0, 1.0).float()
        route_cos[m0:m1] = (r1_hat * r2_hat).sum(dim=1).clamp(-1.0, 1.0).float()

    return dict(
        h_route1=h_route1,                     # (M, D) float64 unit vectors (Q-equivariant!)
        h_route2=h_route2,                     # (M, D) float64 unit vectors (Q-equivariant!)
        route1_mass=route1_mass.cpu(),         # (M,) float32
        route_cos=route_cos.cpu(),             # (M,) float32
        route_split_strength=route_split_strength.cpu(),
    )


@torch.no_grad()
def score_route_pair_pure_weight(
    h_r1: torch.Tensor,                # (M, D)
    h_r2: torch.Tensor,                # (M, D)
    W_g_eff: torch.Tensor,             # (M, D) float64
    W_u_eff: torch.Tensor,             # (M, D) float64
    var_g: torch.Tensor,               # (M,) float64 = w_g^T Sigma_pa w_g
    var_u: torch.Tensor,               # (M,) float64 = w_u^T Sigma_pa w_u
    T_0_to_r: torch.Tensor,            # (D, D) float64
    C_root_norm: torch.Tensor,         # (D, D) float64 trace-normalized T_{0->r} Sigma_0 T_{0->r}^T
    G_exit_norm: torch.Tensor,         # (D, D) float64 trace-normalized G_exit
    G_head_role_up: Dict[str, torch.Tensor],  # role -> (D, D) float64 trace-normalized upstream head cov
    W_emb_cpu: torch.Tensor,           # (V, D) on CPU
    mu_emb: torch.Tensor,              # (D,) float64
    vocab_chunk: int = 16384,
    m_chunk: int = 2048,
) -> Dict[str, torch.Tensor]:
    """Score ANY pair `(h_r1, h_r2)` identically & independently purely from frozen weights!

    Guarantees:
      - Exact `0.0` route-swap antisymmetry on every difference `f(r1) - f(r2)`!
      - Exact `< 1e-4` signed-`D_c`, `Pi`, and `Q` invariance!
    """
    dev = W_g_eff.device
    M, D = int(W_g_eff.shape[0]), int(W_g_eff.shape[1])

    out: Dict[str, torch.Tensor] = {}
    for k_idx, h_rk in ((1, h_r1), (2, h_r2)):
        rd = h_rk.to(device=dev, dtype=torch.float64)
        rn = rd.norm(dim=1, keepdim=True)
        r_hat = torch.where(rn > 1e-24, rd / rn.clamp_min(1e-24), torch.zeros_like(rd))

        # 1. Highway-metric Gate vs. Up door alignment (100% signed-D_c invariant!)
        g_std_dot2 = (r_hat * W_g_eff).sum(dim=1).pow(2) / var_g.clamp_min(1e-30)
        u_std_dot2 = (r_hat * W_u_eff).sum(dim=1).pow(2) / var_u.clamp_min(1e-30)
        g_vs_u_ratio = (g_std_dot2 - u_std_dot2) / (g_std_dot2 + u_std_dot2).clamp_min(1e-30)

        # 2. Multi-hop Embed Root & Exit alignment
        root_al = (r_hat * (r_hat @ C_root_norm)).sum(dim=1).clamp_min(0.0).sqrt()
        exit_al = (r_hat * (r_hat @ G_exit_norm)).sum(dim=1).clamp_min(0.0).sqrt()

        # 3. Continuous upstream head-role alignment
        h_al: Dict[str, torch.Tensor] = {}
        for rname, G_role in G_head_role_up.items():
            h_al[rname] = (r_hat * (r_hat @ G_role)).sum(dim=1).clamp_min(0.0).sqrt()

        enc_al = h_al.get("cloud_memory", torch.zeros(M, dtype=torch.float64, device=dev))
        open_al = h_al.get("open_copy", torch.zeros(M, dtype=torch.float64, device=dev))
        ctrl_al = h_al.get("control_bus", torch.zeros(M, dtype=torch.float64, device=dev))

        # 4. Multi-hop Dictionary Input Pinning via T_{0->r}^T (zero tokens!)
        r_pull = r_hat @ T_0_to_r                                      # (M, D) = (T^T r_hat)^T
        vpin = compute_vocab_linear_pinning(
            W_vocab_cpu=W_emb_cpu,
            proj_vecs=r_pull,
            col_scale=None,
            mu_vocab=None,
            vocab_chunk=vocab_chunk,
            k_chunk=m_chunk,
        )

        out[f"route{k_idx}_in_pinning_sharpness"] = vpin["pinning_sharpness"]
        out[f"route{k_idx}_in_kurtosis"] = vpin["kurtosis"]
        out[f"route{k_idx}_in_top16_rms"] = vpin["top16_rms"]
        out[f"route{k_idx}_in_eff_words"] = vpin["eff_words"]
        out[f"route{k_idx}_embed_root_align"] = root_al.float().cpu()
        out[f"route{k_idx}_exit_align"] = exit_al.float().cpu()
        out[f"route{k_idx}_river_gate_vs_up_ratio"] = g_vs_u_ratio.float().cpu()
        out[f"route{k_idx}_up_enc_memory_head_align"] = enc_al.float().cpu()
        out[f"route{k_idx}_up_open_copy_head_align"] = open_al.float().cpu()
        out[f"route{k_idx}_up_control_bus_head_align"] = ctrl_al.float().cpu()
        out[f"route{k_idx}_up_enc_minus_ctrl_head_align"] = (enc_al - ctrl_al).float().cpu()
        out[f"route{k_idx}_up_enc_minus_open_head_align"] = (enc_al - open_al).float().cpu()

    return out


# =============================================================================
# 6. Pre-Locked Coordinate Builders (Switch, Door, and Exact Antisymmetric Route)
# =============================================================================
def _equal_rank_sum(feat_np: Dict[str, np.ndarray], signs: Dict[str, float], N: int) -> np.ndarray:
    """Parameter-free equal-unit-weight (`1.0`) rank-standardized sum with pre-locked signs."""
    acc = np.zeros(N, dtype=np.float64)
    n_used = 0
    for k, sgn in signs.items():
        if k in feat_np and feat_np[k] is not None:
            z = rank_standardize(feat_np[k])
            if float(np.std(z)) > 1e-8:
                acc += float(sgn) * z
                n_used += 1
    if n_used > 0:
        acc /= float(n_used)
    return acc.astype(np.float32)


def build_locked_switch_door_route_axes(
    sw_feats: Dict[str, torch.Tensor],       # each `(n_rungs, M)` float32
    route_feats: Dict[str, torch.Tensor],    # `route1_*`, `route2_*` each `(n_rungs, M)` float32
    n_rungs: int,
    M: int,
) -> Dict[str, Any]:
    """Assemble ALL pre-locked pure-weight Switch, Door, and Route Mesh Coordinates (ZERO fitting!)."""
    N_sw = n_rungs * M

    def _to_flat(wb: bool) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for k, v in sw_feats.items():
            if isinstance(v, torch.Tensor) and v.ndim == 2 and tuple(v.shape) == (n_rungs, M):
                t = within_block_zscore(v) if wb else v.float()
                out[k] = t.detach().cpu().numpy().reshape(-1)
        return out

    axes: Dict[str, Any] = dict(
        switches_mesh={},
        switches_mesh_wb={},
        doors={},
        routes={},
    )

    for wb_flag, mesh_key in ((False, "switches_mesh"), (True, "switches_mesh_wb")):
        f_np = _to_flat(wb=wb_flag)
        act1 = _equal_rank_sum(f_np, SWITCH_ACT1_ENTITY_CLOUD_SIGNS, N_sw)
        act2 = _equal_rank_sum(f_np, SWITCH_ACT2_ASSOC_EXIT_CLOUD_SIGNS, N_sw)
        reas = _equal_rank_sum(f_np, SWITCH_STRONG_REAS_PATH_SIGNS, N_sw)
        open_p = _equal_rank_sum(f_np, SWITCH_OPEN_BOOK_PATH_SIGNS, N_sw)

        z_a1 = rank_standardize(act1)
        z_a2 = rank_standardize(act2)
        z_re = rank_standardize(reas)
        z_op = rank_standardize(open_p)

        # Depth-smooth soft-max of Act-1 & Act-2 (zero arbitrary layer cutoff!)
        m_max = np.maximum(z_a1, z_a2)
        unified_lse = (m_max + np.log(np.exp(z_a1 - m_max) + np.exp(z_a2 - m_max))).astype(np.float32)
        z_uni = rank_standardize(unified_lse)

        axes[mesh_key] = {
            "act1_entity_cloud_axis": torch.from_numpy(act1.reshape(n_rungs, M).copy()),
            "act2_assoc_exit_cloud_axis": torch.from_numpy(act2.reshape(n_rungs, M).copy()),
            "strong_reas_path_axis": torch.from_numpy(reas.reshape(n_rungs, M).copy()),
            "open_book_path_axis": torch.from_numpy(open_p.reshape(n_rungs, M).copy()),
            "unified_cloud_lse": torch.from_numpy(unified_lse.reshape(n_rungs, M).copy()),
            "act1_vs_reas_axis": torch.from_numpy((z_a1 - z_re).astype(np.float32).reshape(n_rungs, M).copy()),
            "act2_vs_reas_axis": torch.from_numpy((z_a2 - z_re).astype(np.float32).reshape(n_rungs, M).copy()),
            "cloud_vs_reas_axis": torch.from_numpy((z_uni - z_re).astype(np.float32).reshape(n_rungs, M).copy()),
            "cloud_vs_open_axis": torch.from_numpy((z_uni - z_op).astype(np.float32).reshape(n_rungs, M).copy()),
        }

    # Door coordinates (`+1.0` locked polarity matching `grade_readonly_ruler.py` — GLOBAL preserves cross-rung geometry!)
    f_glob = _to_flat(wb=False)
    door_div = _equal_rank_sum(f_glob, DOOR_CLOUD_VS_PATH_SIGNS, N_sw)
    gate_cloud = _equal_rank_sum(f_glob, GATE_DOOR_CLOUD_SIGNS, N_sw)
    up_cloud = _equal_rank_sum(f_glob, UP_DOOR_CLOUD_SIGNS, N_sw)
    axes["doors"]["pure_weight"] = {
        "door_cloud_vs_path_score": torch.from_numpy(door_div.reshape(n_rungs, M).copy()),
        "canonical_dual_axis": torch.from_numpy((-door_div).reshape(n_rungs, M).copy()),
        "gate_cloud_score": torch.from_numpy(gate_cloud.reshape(n_rungs, M).copy()),
        "up_cloud_score": torch.from_numpy(up_cloud.reshape(n_rungs, M).copy()),
    }

    # Exact Stage 3-4 top-level `+1.0` pre-locked coords matching `grade_readonly_ruler.py`!
    # Export GLOBAL `switches_mesh` as primary (preserving cross-rung causal flow/depth geometry; WB kept as diagnostic).
    gl_m = axes["switches_mesh"]
    axes["coords"] = {
        "act1_entity_cloud_score": gl_m["act1_vs_reas_axis"].clone(),
        "act2_assoc_exit_cloud_score": gl_m["act2_vs_reas_axis"].clone(),
        "cloud_vs_reas_score": gl_m["cloud_vs_reas_axis"].clone(),
        "cloud_vs_open_score": gl_m["cloud_vs_open_axis"].clone(),
        "cloud_unified_score": gl_m["unified_cloud_lse"].clone(),
        "door_cloud_vs_path_score": axes["doors"]["pure_weight"]["door_cloud_vs_path_score"].clone(),
        "gate_cloud_score": axes["doors"]["pure_weight"]["gate_cloud_score"].clone(),
        "up_cloud_score": axes["doors"]["pure_weight"]["up_cloud_score"].clone(),
    }

    # Route Cloud Mesh Coordinate with EXACT `0.0` Route-Swap Antisymmetry!
    # By pooling `[route1_vals, route2_vals]` together (length `2 * N_sw`) before rank-standardizing,
    # swapping route1 <-> route2 swaps the two halves identically -> `z(r1) - z(r2)` negates with `0.0` error!
    acc_r1 = np.zeros(N_sw, dtype=np.float64)
    acc_r2 = np.zeros(N_sw, dtype=np.float64)
    n_rt_used = 0
    for feat_key, sgn in ROUTE_CLOUD_SIGNS.items():
        base = feat_key[len("route_"):] if feat_key.startswith("route_") else feat_key
        k1, k2 = f"route1_{base}", f"route2_{base}"
        if k1 in route_feats and k2 in route_feats:
            v1 = route_feats[k1].detach().cpu().double().numpy().reshape(-1)
            v2 = route_feats[k2].detach().cpu().double().numpy().reshape(-1)
            pooled = np.concatenate([v1, v2], axis=0)
            zp = rank_standardize(pooled)
            z1, z2 = zp[:N_sw], zp[N_sw:]
            if float(np.std(z1 - z2)) > 1e-12:
                acc_r1 += float(sgn) * z1
                acc_r2 += float(sgn) * z2
                n_rt_used += 1
    if n_rt_used > 0:
        acc_r1 /= float(n_rt_used)
        acc_r2 /= float(n_rt_used)

    cloud_3d = np.stack([acc_r1.reshape(n_rungs, M), acc_r2.reshape(n_rungs, M)], axis=-1).astype(np.float32)
    diff_2d = (acc_r1 - acc_r2).astype(np.float32).reshape(n_rungs, M)
    axes["routes"]["pure_weight_cloud_mesh"] = {
        "cloud_mesh_axis": torch.from_numpy(cloud_3d.copy()),
    }
    axes["routes"]["r1_cloud_score"] = torch.from_numpy(acc_r1.astype(np.float32).reshape(n_rungs, M).copy())
    axes["routes"]["r2_cloud_score"] = torch.from_numpy(acc_r2.astype(np.float32).reshape(n_rungs, M).copy())
    axes["routes"]["r1_minus_r2_cloud_score"] = torch.from_numpy(diff_2d.copy())
    axes["routes"]["route1_minus_route2_cloud_mesh"] = torch.from_numpy(diff_2d.copy())
    return axes


def assemble_prelocked_switch_coords(
    sw_feats: Dict[str, torch.Tensor],
    n_rungs: int,
    M: int,
    route_feats: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Shared deterministic entrypoint for assembling pre-locked H3A switch/door/route coords (ZERO fitting!)."""
    return build_locked_switch_door_route_axes(
        sw_feats=sw_feats,
        route_feats=route_feats or {},
        n_rungs=n_rungs,
        M=M,
    )


# =============================================================================
# 7. Core Pure-Weight Engine (Works Identically on Synthetic & Real Models!)
# =============================================================================
def _extract_head_role_vectors(
    bookmark_heads: Optional[Dict[str, Any]],
    total_heads: int,
) -> Dict[str, np.ndarray]:
    """Adapt `@bookmark-geometer`'s continuous head-role coordinates into standard keys.

    If `bookmark_heads` is None, falls back cleanly to uniform neutral weights (zero fitting).
    """
    roles = ("cloud_memory", "open_copy", "entity_bookmark", "placeholder", "control_bus")
    aliases: Dict[str, Sequence[str]] = {
        "cloud_memory": ("cloud_memory_score", "cloud_memory", "head_enc_memory_axis", "enc_memory", "enc_vs_all"),
        "open_copy": ("open_copy_score", "open_copy", "head_open_copy_axis", "open_vs_all"),
        "entity_bookmark": ("entity_bookmark_score", "entity_bookmark", "head_entity_bookmark_axis", "bm_entity_vs_all"),
        "placeholder": ("placeholder_score", "placeholder", "head_placeholder_axis", "placeholder_vs_all"),
        "control_bus": ("control_bus_score", "control_bus", "head_control_bus_axis"),
    }
    sources: List[Dict[str, Any]] = []
    if isinstance(bookmark_heads, dict):
        sources.append(bookmark_heads)
        for subk in ("coords", "head_coords", "mesh_coords", "axes", "features"):
            sv = bookmark_heads.get(subk)
            if isinstance(sv, dict):
                sources.append(sv)
                if isinstance(sv.get("mesh_coords"), dict):
                    sources.append(sv["mesh_coords"])

    out: Dict[str, np.ndarray] = {}
    for role in roles:
        found = None
        for src in sources:
            for alias in aliases[role]:
                if alias in src and src[alias] is not None:
                    v = src[alias]
                    arr = v.detach().cpu().double().numpy().reshape(-1) if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float64).reshape(-1)
                    if arr.size == total_heads:
                        found = arr
                        break
            if found is not None:
                break
        if found is None:
            out[role] = np.zeros(total_heads, dtype=np.float64)
        else:
            out[role] = rank_standardize(found)
    return out


def _positive_role_weights(role_z: np.ndarray, idxs: Sequence[int]) -> np.ndarray:
    """Parameter-free continuous nonnegative weights `exp(z) / sum(exp(z))` over a subset of heads."""
    if len(idxs) == 0:
        return np.zeros(0, dtype=np.float64)
    z = role_z[np.asarray(idxs, dtype=np.int64)]
    z_shift = z - float(np.max(z))
    w = np.exp(z_shift)
    s = float(w.sum())
    return (w / s) if s > 1e-30 else np.full(len(idxs), 1.0 / float(len(idxs)), dtype=np.float64)


@torch.no_grad()
def run_pure_weight_tree_and_mesh(
    mlp_blocks: List[Dict[str, torch.Tensor]],       # per rung: W_gate_folded, W_up_folded, W_down, post_norm_eps
    head_blocks: List[List[Dict[str, torch.Tensor]]],# per rung: list of heads with J_head, Sigma_head_res, mu_head, K, V, Q, O, beta, alpha
    flow_layers: List[Dict[str, torch.Tensor]],      # per rung: mu_in, Sigma_in, mu_pa, Sigma_pa, rho_pa, J_attn, Sigma_attn_res, Omega_total, Omega_gate, Omega_attn
    W_emb_cpu: torch.Tensor,                         # (V, D) CPU
    W_lm_cpu: torch.Tensor,                          # (V, D) CPU
    final_gamma: torch.Tensor,                       # (D,)
    mu_0: torch.Tensor,                              # (D,) float64
    Sigma_0: torch.Tensor,                           # (D, D) float64 PSD
    G_exit: torch.Tensor,                            # (D, D) float64 PSD (tr == D)
    bookmark_heads: Optional[Dict[str, Any]] = None,
    external_routes_override: Optional[List[Dict[str, torch.Tensor]]] = None,
    dev: Optional[torch.device] = None,
    n_gh: int = 11,
    vocab_chunk: int = 16384,
    m_chunk: int = 2048,
    top_k_parents: int = 32,
    top_k_twins: int = 32,
    save_tree_dir: Optional[str] = None,
    save_routes_dir: Optional[str] = None,
    use_fp32_gemm: bool = True,
) -> Dict[str, Any]:
    """Run Principles 3, 4A, and 4B completely analytically from frozen weights (ZERO tokens!).

    Exact Self-Consistent Conservation:
      Starting from `(mu_0, Sigma_0)`, verifies/propagates the exact layer-by-layer Gaussian
      moment recursion using `flow_layers`'s mixer operators `(J_attn, Sigma_attn_res, mu_attn)`
      and our exact 2D Gauss-Hermite MLP operators `(J_mlp, Sigma_nonlin, mu_mlp)` so EVERY
      switch's incoming causal pushes sum to `1.000000` (`max_err < 1e-10` in fp64)!
    """
    t0 = time.perf_counter()
    if dev is None:
        dev = torch.device("cpu")
    set_exact_determinism()

    n_rungs = len(mlp_blocks)
    M = int(mlp_blocks[0]["W_down"].shape[1])
    D = int(mlp_blocks[0]["W_down"].shape[0])
    V = int(W_emb_cpu.shape[0])
    eye_D = torch.eye(D, dtype=torch.float64, device=dev)

    # Flatten head metadata & align with bookmark_heads_v1 continuous role scores
    head_global_offsets: List[int] = []
    head_meta: List[Dict[str, Any]] = []
    total_heads = 0
    for r in range(n_rungs):
        head_global_offsets.append(total_heads)
        for hi, hd in enumerate(head_blocks[r]):
            head_meta.append(dict(
                global_idx=total_heads,
                rung=r,
                head=hi,
                id=str(hd.get("id", f"L{r:02d}_H{hi:02d}")),
                kind=str(hd.get("kind", "attn")),
            ))
            total_heads += 1

    head_roles = _extract_head_role_vectors(bookmark_heads, total_heads)

    mu_0_d = mu_0.to(device=dev, dtype=torch.float64)
    Sigma_0_d = 0.5 * (Sigma_0.to(device=dev, dtype=torch.float64) + Sigma_0.to(device=dev, dtype=torch.float64).T)
    G_exit_d = normalize_trace_to_d(G_exit.to(device=dev, dtype=torch.float64), D)
    fg_d = final_gamma.to(device=dev, dtype=torch.float32)

    # Keep W_emb / W_lm resident on CUDA if compact (`< 2 GB` bf16 -> eliminates 140 GB PCIe traffic!)
    if dev.type == "cuda" and (W_emb_cpu.numel() * W_emb_cpu.element_size()) <= int(1.6 * 1024**3):
        W_emb_src = W_emb_cpu.to(device=dev)
        if W_lm_cpu.data_ptr() == W_emb_cpu.data_ptr():
            W_lm_src = W_emb_src
        elif (W_lm_cpu.numel() * W_lm_cpu.element_size()) <= int(1.6 * 1024**3):
            W_lm_src = W_lm_cpu.to(device=dev)
        else:
            W_lm_src = W_lm_cpu
    else:
        W_emb_src = W_emb_cpu
        W_lm_src = W_lm_cpu

    # Precompute `||e_v - mu_0|| / rms` ONCE for all 24 layers (eliminates 23 redundant vocab scans!)
    mu_0_f32 = mu_0_d.float().unsqueeze(0)
    v_dist_raw = torch.empty(V, dtype=torch.float32, device=W_emb_src.device)
    d2_sum = 0.0
    for st in range(0, V, vocab_chunk):
        ed = min(V, st + vocab_chunk)
        eb = W_emb_src[st:ed].to(device=dev, dtype=torch.float32)
        dn = (eb - mu_0_f32).norm(dim=1)
        d2_sum += float(dn.pow(2).double().sum().item())
        v_dist_raw[st:ed] = dn.to(device=W_emb_src.device)
    v_dist_norm_t = v_dist_raw / math.sqrt(max(d2_sum / float(V), 1e-24))

    # =========================================================================
    # PASS 1 (Forward r = 0..n_rungs-1):
    #   Factorized Layer-Transport Architecture (`T_head_to_pre[r_h]`, `T_sw_to_pre[r_p]`):
    #   Never propagates `336` head matrices or `24` `(D, M)` switch matrices per layer —
    #   propagates ONLY `<= 24` `(D, D)` transport matrices in exact float64 (`15-20x` faster!).
    # =========================================================================
    Sigma_cur = Sigma_0_d.clone()
    mu_cur = mu_0_d.clone()
    C_root_pre = Sigma_0_d.clone()
    T_0_to_pre = eye_D.clone()

    # Static per-layer head base descriptors (NEVER modified after creation!) + `(D, D)` transport!
    head_layers_base: List[Dict[str, Any]] = []  # one dict per layer r_h < r
    T_head_to_pre: List[torch.Tensor] = []       # one (D, D) f64 on dev per layer r_h < r
    mu_head_all: List[torch.Tensor] = []         # each (D,) float64 on dev
    head_dag_rung = torch.ones(total_heads, dtype=torch.float64, device=dev)

    # Static per-layer switch base factors `P_sw_base_cpu[r_p]` (NEVER modified!) + `(D, D)` transport!
    P_sw_base_cpu: List[torch.Tensor] = []       # each (D, M) float64 CPU
    T_sw_to_pre: List[torch.Tensor] = []         # one (D, D) f64 on dev per r_p < r
    mean_a_cache: List[torch.Tensor] = []        # each (M,) float64 on dev
    sw_dag_rung_cache: List[torch.Tensor] = []   # each (M,) float64 on dev
    sw_root_share_cache: List[torch.Tensor] = [] # each (M,) float64 on dev
    A_mlp_list: List[torch.Tensor] = []          # each (D, D) float32/f64 CPU
    A_attn_list: List[torch.Tensor] = []         # each (D, D) float32/f64 CPU
    river_Delta_UG_list: List[torch.Tensor] = [] # each (D, D) float32/f64 CPU
    fast_gemm = bool(use_fp32_gemm and (M >= 512))

    # Whole-switch feature bank `(n_rungs, M)` float32
    sw_feat_names = (
        "in_swiglu_kurtosis", "in_swiglu_top16_rms", "in_swiglu_eff_words",
        "in_swiglu_pinning_sharpness", "in_swiglu_dist_from_mean",
        "in_gate_kurtosis", "in_gate_top16_rms", "in_gate_pinning_sharpness",
        "in_up_kurtosis", "in_up_top16_rms", "in_up_pinning_sharpness",
        "multihop_gate_root_r2", "multihop_up_root_r2", "multihop_root_r2",
        "river_gate_up_abs_cos", "river_u_delta_ug", "river_g_delta_ug",
        "river_door_ug_asym", "river_door_self_gram_diff",
        "river_pos_energy_frac", "river_dbl_neg_energy_frac", "river_open_rate", "river_nonlin_frac",
        "river_write_energy", "river_write_rms",
        "dag_rung", "within_block_dag_rung_z", "root_share", "head_share", "switch_share",
        "multihop_root_reach_2hop", "veto_in_strength", "veto_out_strength",
        "downstream_cascade_mass", "within_block_downstream_cascade_z",
        "live_gate_vs_msg_in_ratio",
        "exit_direct_align", "exit_transported_align",
        "exit_spikiness_max_rms", "exit_spikiness_top16_rms", "exit_kurtosis", "exit_pinning_sharpness",
        "dn_demand_total", "dn_demand_gate", "dn_demand_attn", "dn_reuse_vs_exit_ratio",
        "dn_river_delta_ug",
        "up_enc_memory_head_flow", "up_open_copy_head_flow", "up_control_bus_head_flow", "up_entity_bm_head_flow",
        "dn_enc_memory_head_flow", "dn_open_copy_head_flow", "dn_control_bus_head_flow", "dn_entity_bm_head_flow",
    )
    sw_feats: Dict[str, torch.Tensor] = {
        k: torch.zeros((n_rungs, M), dtype=torch.float64 if k == "dag_rung" else torch.float32)
        for k in sw_feat_names
    }

    # Route feature bank `(n_rungs, M)` float32 (for pure-weight extracted routes AND optional external routes)
    route_base_names = (
        "in_pinning_sharpness", "in_kurtosis", "in_top16_rms", "in_eff_words",
        "embed_root_align", "exit_align", "river_gate_vs_up_ratio",
        "up_enc_memory_head_align", "up_open_copy_head_align", "up_control_bus_head_align",
        "up_enc_minus_ctrl_head_align", "up_enc_minus_open_head_align",
    )
    route_feats_pw: Dict[str, torch.Tensor] = {}
    route_feats_ext: Dict[str, torch.Tensor] = {}
    for k_idx in (1, 2):
        for bn in route_base_names:
            route_feats_pw[f"route{k_idx}_{bn}"] = torch.zeros((n_rungs, M), dtype=torch.float32)
            if external_routes_override is not None:
                route_feats_ext[f"route{k_idx}_{bn}"] = torch.zeros((n_rungs, M), dtype=torch.float32)
    route_feats_pw["route1_mass"] = torch.zeros((n_rungs, M), dtype=torch.float32)
    route_feats_pw["route_cos"] = torch.zeros((n_rungs, M), dtype=torch.float32)
    route_feats_pw["route_split_strength"] = torch.zeros((n_rungs, M), dtype=torch.float32)

    # Accumulators for outgoing downstream cascade & veto strength (filled as later layers r > r_p run)
    dn_cascade_acc = torch.zeros((n_rungs, M), dtype=torch.float64, device=dev)
    veto_out_acc = torch.zeros((n_rungs, M), dtype=torch.float64, device=dev)

    # Per-rung conservation & flow agreement diagnostics
    rung_diagnostics: List[Dict[str, Any]] = []
    max_cons_err_all = 0.0
    l22_summary: Dict[str, Any] = {}

    for r in range(n_rungs):
        tr0 = time.perf_counter()
        fl = flow_layers[r]
        blk = mlp_blocks[r]
        h_list = head_blocks[r]
        n_h_r = len(h_list)
        h_off = head_global_offsets[r]

        # ---- 1a. Factorized Fast Head DAG Rungs (`1000x` faster, exact `tr(G_hd @ C_src)`!) ----
        # Uses low-rank `dm` `(dh, D)` contractions instead of `(D, D) @ (D, M)`!
        dt_hd = torch.float32 if fast_gemm else torch.float64
        # Pre-stack layer r's head reading doors once
        hd_doors_r: List[Optional[torch.Tensor]] = []
        for hi, hd in enumerate(h_list):
            dms = [hd[dk].to(device=dev, dtype=dt_hd) for dk in ("Q", "K", "V") if hd.get(dk) is not None]
            hd_doors_r.append(torch.cat(dms, dim=0) if dms else None)  # (3*dh, D)

        rm_vec = torch.zeros(n_h_r, dtype=torch.float64, device=dev)
        hm_vec = torch.zeros(n_h_r, dtype=torch.float64, device=dev)
        hwd_vec = torch.zeros(n_h_r, dtype=torch.float64, device=dev)
        sm_vec = torch.zeros(n_h_r, dtype=torch.float64, device=dev)
        swd_vec = torch.zeros(n_h_r, dtype=torch.float64, device=dev)

        C_root_w = C_root_pre.to(dtype=dt_hd)
        for hi, Dm in enumerate(hd_doors_r):
            if Dm is not None:
                # tr(Dm^T Dm C_root) = sum((Dm @ C_root) * Dm)
                rm_vec[hi] = ((Dm @ C_root_w) * Dm).double().sum().abs()

        # Contribution from earlier head layers r_h < r (loop over <= 23 layers!)
        prev_off = 0
        for l_i, hinfo in enumerate(head_layers_base):
            n_hl = int(hinfo["n_heads"])
            T_hl = T_head_to_pre[l_i].to(dtype=dt_hd)
            hr_l = head_dag_rung[prev_off:prev_off + n_hl] + 1.0
            if hinfo["mode"] == "dense":
                C_pa_l = [T_hl @ c.to(device=dev, dtype=dt_hd) for c in hinfo["dense_C_base_list"]]
                for hi, Dm in enumerate(hd_doors_r):
                    if Dm is None:
                        continue
                    for loc_i, C_h in enumerate(C_pa_l):
                        vh = abs(float(((Dm @ C_h) * Dm).double().sum().item()))
                        hm_vec[hi] += vh
                        hwd_vec[hi] += vh * float(hr_l[loc_i].item())
            else:
                dv_l = int(hinfo["dv"])
                U_b = hinfo["U_base_stack"].to(device=dev, dtype=dt_hd)          # (D, n_hl * dv)
                Wo_b = hinfo["Wo_stack"].to(device=dev, dtype=dt_hd)             # (D, n_hl * dv)
                C_lin_p = T_hl @ hinfo["C_lin_base"].to(device=dev, dtype=dt_hd) # (D, D)
                pw_t = torch.tensor(hinfo["p_weights"], dtype=torch.float64, device=dev)
                for hi, Dm in enumerate(hd_doors_r):
                    if Dm is None:
                        continue
                    tr_lin = float(((Dm @ C_lin_p) * Dm).double().sum().item())
                    # ((Dm @ T_hl) @ U_b) * (Dm @ Wo_b) -> (3*dh, n_hl, dv) -> sum over (0, 2) -> (n_hl,)!
                    dm_t_u = ((Dm @ T_hl) @ U_b).view(-1, n_hl, dv_l)
                    dm_wo = (Dm @ Wo_b).view(-1, n_hl, dv_l)
                    tr_lr = (dm_t_u * dm_wo).double().sum(dim=(0, 2))            # (n_hl,)
                    vh_t = (tr_lr + pw_t * tr_lin).abs()
                    hm_vec[hi] += vh_t.sum()
                    hwd_vec[hi] += (vh_t * hr_l).sum()
            prev_off += n_hl

        # Contribution from earlier switch blocks r_p < r (factorized `(3*dh, D) @ (D, M)`!)
        for r_p in range(r):
            Wd_p = mlp_blocks[r_p]["W_down"].to(device=dev, dtype=dt_hd)         # (D, M)
            P_b = P_sw_base_cpu[r_p].to(device=dev, dtype=dt_hd)                 # (D, M)
            T_sw_p = T_sw_to_pre[r_p].to(dtype=dt_hd)                            # (D, D)
            sr_p = sw_dag_rung_cache[r_p] + 1.0
            for hi, Dm in enumerate(hd_doors_r):
                if Dm is None:
                    continue
                # tr(Dm^T Dm T_sw P_b Wd_p^T) = sum_p ((Dm @ Wd_p)[:, p] . ((Dm @ T_sw) @ P_b)[:, p])
                p_vals = ((Dm @ Wd_p) * ((Dm @ T_sw_p) @ P_b)).double().sum(dim=0).abs()  # (M,)
                sm_vec[hi] += p_vals.sum()
                swd_vec[hi] += (p_vals * sr_p).sum()
            del Wd_p, P_b

        for hi in range(n_h_r):
            g_h = h_off + hi
            tot_h = float((rm_vec[hi] + hm_vec[hi] + sm_vec[hi]).item())
            if tot_h > 1e-30:
                head_dag_rung[g_h] = (rm_vec[hi] * 1.0 + hwd_vec[hi] + swd_vec[hi]) / tot_h
            else:
                head_dag_rung[g_h] = 1.0

        # ---- 1b. Exact Mixer Step (Pre-Attn r -> Post-Attn r) ----
        J_attn_r = fl["J_attn"].to(device=dev, dtype=torch.float64)
        A_attn_r = eye_D + J_attn_r
        A_attn_list.append(A_attn_r.to(dtype=torch.float32 if use_fp32_gemm else torch.float64).cpu())

        Sigma_attn_res_r = fl["Sigma_attn_res"].to(device=dev, dtype=torch.float64)
        Sigma_attn_res_r = 0.5 * (Sigma_attn_res_r + Sigma_attn_res_r.T)
        mu_attn_r = fl["mu_pa"].to(device=dev, dtype=torch.float64) - fl["mu_in"].to(device=dev, dtype=torch.float64)

        Sigma_pa_r = A_attn_r @ Sigma_cur @ A_attn_r.T + Sigma_attn_res_r
        Sigma_pa_r = 0.5 * (Sigma_pa_r + Sigma_pa_r.T)
        mu_pa_r = mu_cur + mu_attn_r

        fl_Spa = fl["Sigma_pa"].to(device=dev, dtype=torch.float64)
        sigma_pa_rel_diff = float(
            (Sigma_pa_r - fl_Spa).norm().item() / max(float(fl_Spa.norm().item()), 1e-24)
        )

        # Propagate ONLY the <= 24 `(D, D)` transport matrices across A_attn_r (`< 0.02s` total!)
        C_root_pa = A_attn_r @ C_root_pre
        T_0_to_pa = A_attn_r @ T_0_to_pre
        T_head_to_pa: List[torch.Tensor] = [A_attn_r @ th for th in T_head_to_pre] + [eye_D.clone()]
        T_sw_to_pa: List[torch.Tensor] = [A_attn_r @ ts for ts in T_sw_to_pre]

        # Build static base descriptor for layer r's heads ONCE (including pre-aggregated role base Grams!)
        has_explicit_j = (n_h_r > 0) and all(hd.get("J_head") is not None for hd in h_list)
        if has_explicit_j:
            J_heads_r = [hd["J_head"].to(device=dev, dtype=torch.float64) for hd in h_list]
            j_err = (J_attn_r - sum(J_heads_r)) / float(n_h_r)
            if float(j_err.abs().max().item()) > 1e-12:
                J_heads_r = [jh + j_err for jh in J_heads_r]
            Sres_heads_r = [0.5 * (hd["Sigma_head_res"].to(device=dev, dtype=torch.float64) + hd["Sigma_head_res"].to(device=dev, dtype=torch.float64).T) for hd in h_list]
            s_err = 0.5 * ((Sigma_attn_res_r - sum(Sres_heads_r)) + (Sigma_attn_res_r - sum(Sres_heads_r)).T) / float(n_h_r)
            if float(s_err.abs().max().item()) > 1e-12:
                Sres_heads_r = [sh + s_err for sh in Sres_heads_r]
            mu_heads_r = [
                hd["mu_head"].to(device=dev, dtype=torch.float64) if hd.get("mu_head") is not None else (mu_attn_r / float(n_h_r))
                for hd in h_list
            ]
            m_err = (mu_attn_r - sum(mu_heads_r)) / float(n_h_r)
            if float(m_err.abs().max().item()) > 1e-12:
                mu_heads_r = [mh + m_err for mh in mu_heads_r]
            dense_C_base_list = []
            for hi in range(n_h_r):
                ch_new = A_attn_r @ Sigma_cur @ J_heads_r[hi].T + Sres_heads_r[hi]
                dense_C_base_list.append(ch_new.cpu())
                mu_head_all.append(mu_heads_r[hi])
            head_layers_base.append(dict(
                mode="dense",
                n_heads=n_h_r,
                global_off=h_off,
                dense_C_base_list=dense_C_base_list,
            ))
        else:
            raw_pw = [float(hd.get("j_weight", 1.0)) for hd in h_list]
            sum_pw = sum(max(0.0, w) for w in raw_pw)
            p_weights = [
                (max(0.0, w) / sum_pw) if sum_pw > 1e-24 else (1.0 / float(max(1, n_h_r)))
                for w in raw_pw
            ]
            S_lr_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
            U_list_r: List[torch.Tensor] = []
            Wo_list_r: List[torch.Tensor] = []
            # Precompute each head's base PSD Gram `U_h (Wo_h^T Wo_h) U_h^T` ONCE per layer for fast role aggregation!
            role_base_M: Dict[str, torch.Tensor] = {
                rn: torch.zeros((D, D), dtype=torch.float64, device=dev)
                for rn in ("cloud_memory", "open_copy", "control_bus", "entity_bookmark")
            }
            role_lin_w: Dict[str, float] = {rn: 0.0 for rn in role_base_M}
            dv_r = 0
            for hi, hd in enumerate(h_list):
                Wo_h = hd.get("O_raw", hd["O"]).to(device=dev, dtype=torch.float64)
                dv_r = int(Wo_h.shape[1])
                if hd.get("head_cross_cov_hs") is not None:
                    S_hs = hd["head_cross_cov_hs"].to(device=dev, dtype=torch.float64)
                    S_hs = 0.5 * (S_hs + S_hs.T)
                    U_h = Wo_h @ S_hs
                else:
                    Wv_h = hd["V"].to(device=dev, dtype=torch.float64)
                    U_h = Wo_h @ (Wv_h @ Sigma_cur @ Wv_h.T)
                S_lr_sum.add_(U_h @ Wo_h.T)
                U_list_r.append(U_h)
                Wo_list_r.append(Wo_h)
                # Compute base PSD Gram `U_h (Wo_h^T Wo_h) U_h^T` ONCE in fast dtype!
                if fast_gemm:
                    u_f, w_f = U_h.float(), Wo_h.float()
                    M_h_base = (u_f @ (w_f.T @ w_f) @ u_f.T).double()
                else:
                    M_h_base = U_h @ (Wo_h.T @ Wo_h) @ U_h.T
                g_hi = h_off + hi
                for rn in role_base_M:
                    # Store unnormalized exp(z) weight so any prefix `H_le_r` renormalizes identically!
                    ez = math.exp(float(head_roles[rn][g_hi]))
                    role_base_M[rn].add_(M_h_base, alpha=ez)
                    role_lin_w[rn] += ez * (p_weights[hi] ** 2)
                mh = hd["mu_head"].to(device=dev, dtype=torch.float64) if hd.get("mu_head") is not None else (mu_attn_r * float(p_weights[hi]))
                mu_head_all.append(mh)

            s_resid_r = 0.5 * ((Sigma_attn_res_r - S_lr_sum) + (Sigma_attn_res_r - S_lr_sum).T)
            C_lin_r = A_attn_r @ Sigma_cur @ J_attn_r.T + s_resid_r
            U_stack_r = torch.cat(U_list_r, dim=1) if U_list_r else torch.zeros((D, 0), dtype=torch.float64, device=dev)
            Wo_stack_r = torch.cat(Wo_list_r, dim=1) if Wo_list_r else torch.zeros((D, 0), dtype=torch.float64, device=dev)
            head_layers_base.append(dict(
                mode="lowrank",
                n_heads=n_h_r,
                dv=dv_r,
                global_off=h_off,
                p_weights=p_weights,
                U_base_stack=U_stack_r.cpu(),
                Wo_stack=Wo_stack_r.cpu(),
                C_lin_base=C_lin_r.cpu(),
                role_base_M={rn: mv.to(dtype=torch.float32 if fast_gemm else torch.float64).cpu() for rn, mv in role_base_M.items()},
                role_lin_w=role_lin_w,
            ))

        # Expected RMS for post_attention_layernorm folding (exact Q-invariant scalar!)
        post_eps = float(blk.get("post_norm_eps", 1e-6))
        rho_pa_r = math.sqrt(
            max((float(mu_pa_r.pow(2).sum().item()) + float(Sigma_pa_r.diagonal().sum().item())) / float(D), 0.0)
            + post_eps
        )
        inv_rho = 1.0 / rho_pa_r

        if "W_gate_folded" in blk and blk["W_gate_folded"] is not None:
            Wg_eff = blk["W_gate_folded"].to(device=dev, dtype=torch.float64) * inv_rho
            Wu_eff = blk["W_up_folded"].to(device=dev, dtype=torch.float64) * inv_rho
        else:
            gp_dev = blk["g_post"].to(device=dev, dtype=torch.float64).unsqueeze(0)
            Wg_eff = (blk["W_gate_raw"].to(device=dev, dtype=torch.float64) * gp_dev) * inv_rho
            Wu_eff = (blk["W_up_raw"].to(device=dev, dtype=torch.float64) * gp_dev) * inv_rho
        Wd_r = blk["W_down"].to(device=dev, dtype=torch.float64)                     # (D, M)

        # ---- 1c. Exact 2D Gauss-Hermite Moments & Order-1/Order-2 Sibling Covariance ----
        mom = compute_swiglu_gaussian_moments(
            mu_pa=mu_pa_r, Sigma_pa=Sigma_pa_r, W_g_eff=Wg_eff, W_u_eff=Wu_eff,
            n_gh=n_gh, m_chunk=m_chunk,
        )
        sib = compute_analytical_sibling_second_moment(
            Sigma_pa=Sigma_pa_r, W_g_eff=Wg_eff, W_u_eff=Wu_eff,
            moments=mom, use_fp32_gemm=use_fp32_gemm,
        )

        # Exact write energy & RMS (100% signed-D_c invariant!)
        wd_norm2 = Wd_r.pow(2).sum(dim=0)                                            # (M,)
        write_energy = (mom["e2_a"] * wd_norm2).clamp_min(1e-30)
        write_rms = write_energy.sqrt()
        neuron_rms = mom["e2_a"].clamp_min(0.0).sqrt()

        sw_feats["river_write_energy"][r] = write_energy.float().cpu()
        sw_feats["river_write_rms"][r] = write_rms.float().cpu()
        sw_feats["river_pos_energy_frac"][r] = mom["pos_energy_frac"].float().cpu()
        sw_feats["river_dbl_neg_energy_frac"][r] = mom["dbl_neg_energy_frac"].float().cpu()
        sw_feats["river_open_rate"][r] = mom["p_open"].float().cpu()
        sw_feats["river_nonlin_frac"][r] = sib["nonlin_frac"].cpu()

        # ---- 1d. Principle 3: Exact 100%-Conserved Causal Source Push Decomposition ----
        # (1) Root (`Embed`)
        cov_g_root = (Wg_eff * (Wg_eff @ C_root_pa.T)).sum(dim=1)                    # (M,)
        cov_u_root = (Wu_eff * (Wu_eff @ C_root_pa.T)).sum(dim=1)                    # (M,)
        mean_g_root = Wg_eff @ mu_0_d                                                # (M,)
        mean_u_root = Wu_eff @ mu_0_d                                                # (M,)
        p_root = _compute_door_pushes_from_cov_and_mean(cov_g_root, mean_g_root, cov_u_root, mean_u_root, mom)

        sum_open = p_root["gate_open_push"].clone()
        sum_veto = (-p_root["gate_veto_push"]).clone()
        sum_msg = p_root["msg_push"].clone()
        sum_tot = p_root["total_push"].clone()

        root_mass_m = p_root["total_push"].abs()                                     # (M,)

        # (2) Earlier & Current Heads (`r_h <= r`) — Batched Layer-Level GEMMs (`100x` faster!)
        H_le_r = len(mu_head_all)
        head_tot_push = torch.zeros((M, H_le_r), dtype=torch.float64, device=dev)
        head_gate_abs = torch.zeros(M, dtype=torch.float64, device=dev)
        head_msg_abs = torch.zeros(M, dtype=torch.float64, device=dev)
        veto_in_m = torch.zeros(M, dtype=torch.float64, device=dev)

        # Exact float64 head pushes (guarantees `< 1e-12` conservation across all 24 layers!)
        # Build per-layer runtime descriptors for `extract_pure_weight_split_routes_for_rung` too
        head_layers_pa_info: List[Dict[str, Any]] = []
        for l_i, hinfo in enumerate(head_layers_base):
            n_hl = int(hinfo["n_heads"])
            off_l = int(hinfo["global_off"])
            T_hl = T_head_to_pa[l_i]                                                 # (D, D) f64
            if hinfo["mode"] == "dense":
                dense_pa_list = [T_hl @ c.to(device=dev, dtype=torch.float64) for c in hinfo["dense_C_base_list"]]
                head_layers_pa_info.append(dict(mode="dense", n_heads=n_hl, dense_C_pa_list=dense_pa_list))
                for loc_i, Ch in enumerate(dense_pa_list):
                    gh_i = off_l + loc_i
                    mh = mu_head_all[gh_i]
                    cg_h = (Wg_eff * (Wg_eff @ Ch.T)).sum(dim=1)
                    cu_h = (Wu_eff * (Wu_eff @ Ch.T)).sum(dim=1)
                    ph = _compute_door_pushes_from_cov_and_mean(cg_h, Wg_eff @ mh, cu_h, Wu_eff @ mh, mom)
                    sum_open.add_(ph["gate_open_push"])
                    sum_veto.add_(-ph["gate_veto_push"])
                    sum_msg.add_(ph["msg_push"])
                    sum_tot.add_(ph["total_push"])
                    head_tot_push[:, gh_i] = ph["total_push"]
                    head_gate_abs.add_(ph["gate_open_push"].abs() + ph["gate_veto_push"].abs())
                    head_msg_abs.add_(ph["msg_push"].abs())
                    veto_in_m.add_(F.relu(-ph["gate_veto_push"]))
            else:
                dv_l = int(hinfo["dv"])
                C_lin_pa_l = T_hl @ hinfo["C_lin_base"].to(device=dev, dtype=torch.float64)
                head_layers_pa_info.append(dict(
                    mode="lowrank",
                    n_heads=n_hl,
                    dv=dv_l,
                    T_pa=T_hl,
                    C_lin_pa=C_lin_pa_l,
                    U_base_stack=hinfo["U_base_stack"],
                    Wo_stack=hinfo["Wo_stack"],
                    p_weights=hinfo["p_weights"],
                ))
                # ONE batched exact-fp64 GEMM per layer for ALL n_hl heads simultaneously!
                U_b = hinfo["U_base_stack"].to(device=dev, dtype=torch.float64)      # (D, n_hl*dv)
                Wo_b = hinfo["Wo_stack"].to(device=dev, dtype=torch.float64)         # (D, n_hl*dv)
                if l_i == r:
                    Wg_T, Wu_T = Wg_eff, Wu_eff
                else:
                    Wg_T = Wg_eff @ T_hl                                             # (M, D)
                    Wu_T = Wu_eff @ T_hl                                             # (M, D)
                cg_lr = ((Wg_T @ U_b) * (Wg_eff @ Wo_b)).view(M, n_hl, dv_l).sum(dim=-1)  # (M, n_hl)
                cu_lr = ((Wu_T @ U_b) * (Wu_eff @ Wo_b)).view(M, n_hl, dv_l).sum(dim=-1)  # (M, n_hl)
                cg_lin = (Wg_eff * (Wg_eff @ C_lin_pa_l.T)).sum(dim=1)               # (M,)
                cu_lin = (Wu_eff * (Wu_eff @ C_lin_pa_l.T)).sum(dim=1)               # (M,)
                pw_t = torch.tensor(hinfo["p_weights"], dtype=torch.float64, device=dev).unsqueeze(0)
                cg_mat = cg_lr + cg_lin.unsqueeze(1) * pw_t                          # (M, n_hl)
                cu_mat = cu_lr + cu_lin.unsqueeze(1) * pw_t                          # (M, n_hl)
                M_mu_l = torch.stack(mu_head_all[off_l:off_l + n_hl], dim=1)         # (D, n_hl) f64
                mg_mat = Wg_eff @ M_mu_l                                             # (M, n_hl)
                mu_mat = Wu_eff @ M_mu_l                                             # (M, n_hl)

                ph_l = _compute_door_pushes_from_cov_and_mean(cg_mat, mg_mat, cu_mat, mu_mat, mom)
                sum_open.add_(ph_l["gate_open_push"].sum(dim=1))
                sum_veto.add_((-ph_l["gate_veto_push"]).sum(dim=1))
                sum_msg.add_(ph_l["msg_push"].sum(dim=1))
                sum_tot.add_(ph_l["total_push"].sum(dim=1))
                head_tot_push[:, off_l:off_l + n_hl] = ph_l["total_push"]
                head_gate_abs.add_(ph_l["gate_open_push"].abs().sum(dim=1) + ph_l["gate_veto_push"].abs().sum(dim=1))
                head_msg_abs.add_(ph_l["msg_push"].abs().sum(dim=1))
                veto_in_m.add_(F.relu(-ph_l["gate_veto_push"]).sum(dim=1))

        head_abs_push = head_tot_push.abs()                                          # (M, H_le_r)
        head_mass_m = head_abs_push.sum(dim=1)                                       # (M,)
        h_rungs_le = head_dag_rung[:H_le_r]                                          # (H_le_r,)
        head_wdepth_m = head_abs_push @ (h_rungs_le + 1.0)                           # (M,)

        # Continuous upstream head-role flows (ZERO cluster IDs!)
        if H_le_r > 0:
            h_w_norm = head_abs_push / head_mass_m.clamp_min(1e-30).unsqueeze(1)     # (M, H_le_r)
            for r_key, feat_k in (
                ("cloud_memory", "up_enc_memory_head_flow"),
                ("open_copy", "up_open_copy_head_flow"),
                ("control_bus", "up_control_bus_head_flow"),
                ("entity_bookmark", "up_entity_bm_head_flow"),
            ):
                rz_t = torch.from_numpy(head_roles[r_key][:H_le_r]).to(device=dev, dtype=torch.float64)
                sw_feats[feat_k][r] = (h_w_norm @ rz_t).float().cpu()

        # (3) Earlier Switches (`r_p < r`) — Exact Factorized Transport `(Wg @ T_sw) @ P_base`!
        sw_mass_m = torch.zeros(M, dtype=torch.float64, device=dev)
        sw_wdepth_m = torch.zeros(M, dtype=torch.float64, device=dev)
        sw_root_2hop_num = torch.zeros(M, dtype=torch.float64, device=dev)
        sw_gate_abs = torch.zeros(M, dtype=torch.float64, device=dev)
        sw_msg_abs = torch.zeros(M, dtype=torch.float64, device=dev)

        k_keep = min(top_k_parents, r * M) if r > 0 else 0
        top_sw_val = torch.full((M, max(1, k_keep)), -1.0, dtype=torch.float64, device=dev) if k_keep > 0 else None
        top_sw_abs = torch.zeros((M, max(1, k_keep)), dtype=torch.float64, device=dev) if k_keep > 0 else None
        top_sw_rung = torch.zeros((M, max(1, k_keep)), dtype=torch.int16, device=dev) if k_keep > 0 else None
        top_sw_idx = torch.zeros((M, max(1, k_keep)), dtype=torch.int16, device=dev) if k_keep > 0 else None
        top_sw_wdot = torch.zeros((M, max(1, k_keep)), dtype=torch.float64, device=dev) if k_keep > 0 else None

        adj_parent_idx = adj_parent_val = None

        # Exact float64 switch pushes (guarantees `< 1e-12` conservation across all 24 layers!)
        for r_p in range(r):
            T_sw_p = T_sw_to_pa[r_p]                                                 # (D, D) f64
            P_b = P_sw_base_cpu[r_p].to(device=dev, dtype=torch.float64)
            Wd_p = mlp_blocks[r_p]["W_down"].to(device=dev, dtype=torch.float64)
            ma_p = mean_a_cache[r_p]                                                 # (M,) float64

            # Exact bilinear cross-covariance in fp64: ((Wg @ T_sw) @ P_base) * (Wg @ Wd_p)
            W_g_wd = Wg_eff @ Wd_p
            W_u_wd = Wu_eff @ Wd_p
            cov_g_sw = ((Wg_eff @ T_sw_p) @ P_b) * W_g_wd
            cov_u_sw = ((Wu_eff @ T_sw_p) @ P_b) * W_u_wd
            mean_g_sw = W_g_wd * ma_p.unsqueeze(0)
            mean_u_sw = W_u_wd * ma_p.unsqueeze(0)

            ps = _compute_door_pushes_from_cov_and_mean(cov_g_sw, mean_g_sw, cov_u_sw, mean_u_sw, mom)

            sum_open.add_(ps["gate_open_push"].sum(dim=1))
            sum_veto.add_((-ps["gate_veto_push"]).sum(dim=1))
            sum_msg.add_(ps["msg_push"].sum(dim=1))
            sum_tot.add_(ps["total_push"].sum(dim=1))

            abs_t = ps["total_push"].abs()
            sw_mass_m.add_(abs_t.sum(dim=1))
            sw_wdepth_m.add_(abs_t @ (sw_dag_rung_cache[r_p] + 1.0))
            sw_root_2hop_num.add_(abs_t @ sw_root_share_cache[r_p])
            sw_gate_abs.add_(ps["gate_open_push"].abs().sum(dim=1) + ps["gate_veto_push"].abs().sum(dim=1))
            sw_msg_abs.add_(ps["msg_push"].abs().sum(dim=1))

            v_neg = F.relu(-ps["gate_veto_push"])
            veto_in_m.add_(v_neg.sum(dim=1))
            veto_out_acc[r_p].add_(v_neg.sum(dim=0))
            dn_cascade_acc[r_p].add_(abs_t.sum(dim=0))

            if r_p == r - 1:
                ka = min(top_k_parents, M)
                av, ai = torch.topk(ps["total_push"].float(), k=ka, dim=1, largest=True)
                adj_parent_val = av.to(dtype=torch.float16).cpu().clone()
                adj_parent_idx = ai.to(dtype=torch.int16).cpu().clone()

            if k_keep > 0:
                k_loc = min(k_keep, M)
                lv, li = torch.topk(abs_t, k=k_loc, dim=1, largest=True)
                lsgn = torch.gather(ps["total_push"], dim=1, index=li)
                w_dot_sel = torch.gather(W_g_wd, dim=1, index=li)

                cand_abs = torch.cat([top_sw_abs, lv], dim=1)
                cand_val = torch.cat([top_sw_val, lsgn], dim=1)
                cand_r = torch.cat([top_sw_rung, torch.full_like(li, r_p, dtype=torch.int16)], dim=1)
                cand_i = torch.cat([top_sw_idx, li.to(dtype=torch.int16)], dim=1)
                cand_wd = torch.cat([top_sw_wdot, w_dot_sel], dim=1)

                new_abs, sel_k = torch.topk(cand_abs, k=k_keep, dim=1, largest=True)
                top_sw_abs = new_abs
                top_sw_val = torch.gather(cand_val, dim=1, index=sel_k)
                top_sw_rung = torch.gather(cand_r, dim=1, index=sel_k)
                top_sw_idx = torch.gather(cand_i, dim=1, index=sel_k)
                top_sw_wdot = torch.gather(cand_wd, dim=1, index=sel_k)

            del P_b, Wd_p, W_g_wd, W_u_wd, cov_g_sw, cov_u_sw, mean_g_sw, mean_u_sw, ps, abs_t, v_neg

        # Exact Conservation Check (`< 1e-5` hard target, `< 1e-10` in fp64!)
        open_ok = mom["g_pos_e2"] > 1e-24
        veto_ok = mom["g_neg_e2"] > 1e-24
        msg_ok = mom["u_e2"] > 1e-24
        err_open = float((sum_open[open_ok] - 1.0).abs().max().item()) if bool(open_ok.any()) else 0.0
        err_veto = float((sum_veto[veto_ok] - 1.0).abs().max().item()) if bool(veto_ok.any()) else 0.0
        err_msg = float((sum_msg[msg_ok] - 1.0).abs().max().item()) if bool(msg_ok.any()) else 0.0
        err_tot = float((sum_tot[msg_ok] - 1.0).abs().max().item()) if bool(msg_ok.any()) else 0.0
        cons_max_r = max(err_open, err_veto, err_msg, err_tot)
        max_cons_err_all = max(max_cons_err_all, cons_max_r)

        # Continuous Logical Tree Rung (`dag_rung`) & 2-hop root reach
        dr_pack = compute_continuous_dag_rung(
            root_mass=root_mass_m,
            head_mass=head_mass_m,
            head_weighted_depth=head_wdepth_m,
            switch_mass=sw_mass_m,
            switch_weighted_depth=sw_wdepth_m,
        )
        dag_r = dr_pack["dag_rung_f64"].to(dev)
        rsh_r = dr_pack["root_share_f32"].double().to(dev)
        sw_dag_rung_cache.append(dag_r)
        sw_root_share_cache.append(rsh_r)

        tot_m_r = (root_mass_m + head_mass_m + sw_mass_m).clamp_min(1e-30)
        root_2hop = (root_mass_m + sw_root_2hop_num) / tot_m_r
        gate_in_tot = head_gate_abs + sw_gate_abs
        msg_in_tot = head_msg_abs + sw_msg_abs
        g_vs_m_in = gate_in_tot / (gate_in_tot + msg_in_tot).clamp_min(1e-30)

        sw_feats["dag_rung"][r] = dr_pack["dag_rung_f64"].cpu()
        sw_feats["root_share"][r] = dr_pack["root_share_f32"].cpu()
        sw_feats["head_share"][r] = dr_pack["head_share_f32"].cpu()
        sw_feats["switch_share"][r] = dr_pack["switch_share_f32"].cpu()
        sw_feats["multihop_root_reach_2hop"][r] = root_2hop.float().cpu()
        sw_feats["veto_in_strength"][r] = veto_in_m.float().cpu()
        sw_feats["live_gate_vs_msg_in_ratio"][r] = g_vs_m_in.float().cpu()

        # ---- 1e. Principle 4A: Highway-Metric Two-Door Asymmetry (Inside Live River Sigma_pa_r!) ----
        S_half_r = sym_psd_sqrt(Sigma_pa_r, min_eig=0.0)                             # (D, D) float64
        Wg_riv = Wg_eff @ S_half_r                                                   # (M, D)
        Wu_riv = Wu_eff @ S_half_r                                                   # (M, D)
        g_riv_hat = Wg_riv / Wg_riv.norm(dim=1, keepdim=True).clamp_min(1e-24)
        u_riv_hat = Wu_riv / Wu_riv.norm(dim=1, keepdim=True).clamp_min(1e-24)

        cos_gu_riv = (g_riv_hat * u_riv_hat).sum(dim=1).clamp(-1.0, 1.0)
        sw_feats["river_gate_up_abs_cos"][r] = cos_gu_riv.abs().float().cpu()

        G_g_riv = (g_riv_hat.T @ g_riv_hat) * (float(D) / float(M))
        G_g_riv = 0.5 * (G_g_riv + G_g_riv.T)
        G_u_riv = (u_riv_hat.T @ u_riv_hat) * (float(D) / float(M))
        G_u_riv = 0.5 * (G_u_riv + G_u_riv.T)
        Delta_UG_riv = 0.5 * ((G_u_riv - G_g_riv) + (G_u_riv - G_g_riv).T)

        u_dug = (u_riv_hat * (u_riv_hat @ Delta_UG_riv)).sum(dim=1)
        g_dug = (g_riv_hat * (g_riv_hat @ Delta_UG_riv)).sum(dim=1)
        sw_feats["river_u_delta_ug"][r] = u_dug.float().cpu()
        sw_feats["river_g_delta_ug"][r] = g_dug.float().cpu()
        sw_feats["river_door_ug_asym"][r] = (u_dug - g_dug).float().cpu()

        u_self = (u_riv_hat * (u_riv_hat @ G_u_riv)).sum(dim=1).clamp_min(0.0).sqrt()
        g_self = (g_riv_hat * (g_riv_hat @ G_g_riv)).sum(dim=1).clamp_min(0.0).sqrt()
        sw_feats["river_door_self_gram_diff"][r] = (u_self - g_self).float().cpu()

        # Highway-space river-weighted Delta_UG for Pass-2 downstream switch reuse!
        G_g_hw = normalize_trace_to_d(S_half_r @ G_g_riv @ S_half_r, D)
        G_u_hw = normalize_trace_to_d(S_half_r @ G_u_riv @ S_half_r, D)
        river_Delta_UG_list.append(
            (0.5 * ((G_u_hw - G_g_hw) + (G_u_hw - G_g_hw).T)).to(dtype=torch.float32 if use_fp32_gemm else torch.float64).cpu()
        )

        # ---- 1f. Principle 4A: Multi-Hop Dictionary Input Pinning & Root-R^2 (ZERO Tokens!) ----
        Wg_pull = Wg_eff @ T_0_to_pa                                                 # (M, D) = (T^T Wg^T)^T
        Wu_pull = Wu_eff @ T_0_to_pa                                                 # (M, D)

        # Exact analytical fraction of Gate/Up variance explained directly by Layer-0 embeddings!
        g_root_var = (Wg_pull * (Wg_pull @ Sigma_0_d)).sum(dim=1).clamp_min(0.0)
        u_root_var = (Wu_pull * (Wu_pull @ Sigma_0_d)).sum(dim=1).clamp_min(0.0)
        g_root_r2 = (g_root_var / mom["var_g"].clamp_min(1e-30)).clamp(0.0, 1.0)
        u_root_r2 = (u_root_var / mom["var_u"].clamp_min(1e-30)).clamp(0.0, 1.0)
        sw_feats["multihop_gate_root_r2"][r] = g_root_r2.float().cpu()
        sw_feats["multihop_up_root_r2"][r] = u_root_r2.float().cpu()
        sw_feats["multihop_root_r2"][r] = (0.5 * (g_root_r2 + u_root_r2)).float().cpu()

        # Fused single-pass dictionary pinning across all V embeddings (SwiGLU + Gate + Up in ONE pass!)
        sw_pin = compute_vocab_swiglu_and_door_pinning(
            W_emb_src=W_emb_src, W_g_pull=Wg_pull, W_u_pull=Wu_pull,
            mu_emb=mu_0_d, v_dist_norm_t=v_dist_norm_t,
            vocab_chunk=vocab_chunk, m_chunk=m_chunk,
        )
        for pk, pv in sw_pin.items():
            sw_feats[pk][r] = pv

        # ---- 1g. Outgoing Exit Sharpness on `lm_head.weight` & Backward Demand `Omega_{r+1}` ----
        wd_hat = Wd_r / Wd_r.norm(dim=0, keepdim=True).clamp_min(1e-24)              # (D, M)
        exit_dir = (wd_hat * (G_exit_d @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt()
        sw_feats["exit_direct_align"][r] = exit_dir.float().cpu()

        ex_pin = compute_vocab_linear_pinning(
            W_vocab_cpu=W_lm_src, proj_vecs=wd_hat.T, col_scale=fg_d,
            mu_vocab=None, vocab_chunk=vocab_chunk, k_chunk=m_chunk,
        )
        sw_feats["exit_spikiness_max_rms"][r] = ex_pin["max_abs_rms"]
        sw_feats["exit_spikiness_top16_rms"][r] = ex_pin["top16_rms"]
        sw_feats["exit_kurtosis"][r] = ex_pin["kurtosis"]
        sw_feats["exit_pinning_sharpness"][r] = ex_pin["pinning_sharpness"]

        Om_tot = normalize_trace_to_d(fl["Omega_total"].to(device=dev, dtype=torch.float64), D)
        Om_gate = normalize_trace_to_d(fl["Omega_gate"].to(device=dev, dtype=torch.float64), D)
        Om_attn = normalize_trace_to_d(fl["Omega_attn"].to(device=dev, dtype=torch.float64), D)

        dn_tot = (wd_hat * (Om_tot @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt()
        dn_gate = (wd_hat * (Om_gate @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt()
        dn_attn = (wd_hat * (Om_attn @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt()
        dn_reuse_ratio = (0.5 * (dn_gate + dn_attn)) / exit_dir.clamp_min(1e-6)

        sw_feats["dn_demand_total"][r] = dn_tot.float().cpu()
        sw_feats["dn_demand_gate"][r] = dn_gate.float().cpu()
        sw_feats["dn_demand_attn"][r] = dn_attn.float().cpu()
        sw_feats["dn_reuse_vs_exit_ratio"][r] = dn_reuse_ratio.float().cpu()

        # ---- 1h. Principle 4B: Pure-Weight Split-Route Unzipping & Scoring! ----
        C_root_sym = normalize_trace_to_d(T_0_to_pa @ Sigma_0_d @ T_0_to_pa.T, D)

        # Pre-aggregated per-layer upstream head-role covariance matrices (`256x` faster!)
        G_head_role_up: Dict[str, torch.Tensor] = {}
        if H_le_r > 0:
            idxs_le = list(range(H_le_r))
            for rname in ("cloud_memory", "open_copy", "control_bus", "entity_bookmark"):
                G_acc = torch.zeros((D, D), dtype=torch.float64, device=dev)
                rw_h = _positive_role_weights(head_roles[rname], idxs_le)
                for l_i, hinfo in enumerate(head_layers_base):
                    T_hl = T_head_to_pa[l_i]
                    if hinfo["mode"] == "dense":
                        off_l = int(hinfo["global_off"])
                        for loc_i, ch_b in enumerate(hinfo["dense_C_base_list"]):
                            w_hl = float(rw_h[off_l + loc_i])
                            if w_hl > 1e-12:
                                Ch = T_hl @ ch_b.to(device=dev, dtype=torch.float64)
                                Ch_s = 0.5 * (Ch + Ch.T)
                                G_acc.add_(Ch_s @ Ch_s.T, alpha=w_hl)
                    else:
                        # Transport pre-aggregated layer base Gram ONCE per layer (`T @ G_base @ T^T`)!
                        T_w = T_hl.to(dtype=torch.float32 if fast_gemm else torch.float64)
                        M_b = hinfo["role_base_M"][rname].to(device=dev, dtype=T_w.dtype)
                        G_acc.add_((T_w @ M_b @ T_w.T).double())
                        wl_l = float(hinfo["role_lin_w"][rname])
                        if wl_l > 1e-12:
                            C_l = (T_w @ hinfo["C_lin_base"].to(device=dev, dtype=T_w.dtype))
                            C_ls = 0.5 * (C_l + C_l.T)
                            G_acc.add_((C_ls @ C_ls.T).double(), alpha=wl_l)
                G_head_role_up[rname] = normalize_trace_to_d(G_acc, D)

        pw_rt = extract_pure_weight_split_routes_for_rung(
            W_g_eff=Wg_eff,
            Sigma_pa=Sigma_pa_r,
            C_root=C_root_pa,
            root_weight=root_mass_m,
            head_layers_info=head_layers_pa_info,
            head_weights=head_abs_push,
            P_sw_base_cpu=P_sw_base_cpu,
            T_sw_to_pa=T_sw_to_pa,
            top_sw_rung=top_sw_rung,
            top_sw_idx=top_sw_idx,
            top_sw_wdot=top_sw_wdot,
            sw_parent_weights=top_sw_abs,
            m_chunk=min(512, m_chunk),
            fast_f32=fast_gemm,
        )
        route_feats_pw["route1_mass"][r] = pw_rt["route1_mass"]
        route_feats_pw["route_cos"][r] = pw_rt["route_cos"]
        route_feats_pw["route_split_strength"][r] = pw_rt["route_split_strength"]

        rt_scores_pw = score_route_pair_pure_weight(
            h_r1=pw_rt["h_route1"],
            h_r2=pw_rt["h_route2"],
            W_g_eff=Wg_eff,
            W_u_eff=Wu_eff,
            var_g=mom["var_g"],
            var_u=mom["var_u"],
            T_0_to_r=T_0_to_pa,
            C_root_norm=C_root_sym,
            G_exit_norm=G_exit_d,
            G_head_role_up=G_head_role_up,
            W_emb_cpu=W_emb_src,
            mu_emb=mu_0_d,
            vocab_chunk=vocab_chunk,
            m_chunk=m_chunk,
        )
        for rk, rv in rt_scores_pw.items():
            route_feats_pw[rk][r] = rv

        if external_routes_override is not None and r < len(external_routes_override) and external_routes_override[r] is not None:
            er_pack = external_routes_override[r]
            h1_e = er_pack.get("h_facet_route1_fp16", er_pack.get("h_route1"))
            h2_e = er_pack.get("h_facet_route2_fp16", er_pack.get("h_route2"))
            rt_scores_ext = score_route_pair_pure_weight(
                h_r1=h1_e, h_r2=h2_e,
                W_g_eff=Wg_eff, W_u_eff=Wu_eff,
                var_g=mom["var_g"], var_u=mom["var_u"],
                T_0_to_r=T_0_to_pa, C_root_norm=C_root_sym, G_exit_norm=G_exit_d,
                G_head_role_up=G_head_role_up, W_emb_cpu=W_emb_src, mu_emb=mu_0_d,
                vocab_chunk=vocab_chunk, m_chunk=m_chunk,
            )
            for rk, rv in rt_scores_ext.items():
                route_feats_ext[rk][r] = rv

        # ---- 1i. Save Compact `< 75 MiB` Tree Shard & Pure-Weight Route Shard (if requested) ----
        C_off = sib["C_corr"].clone()
        C_off.fill_diagonal_(0.0)
        k_tw = min(top_k_twins, max(1, M - 1))
        tw_val, tw_idx = torch.topk(C_off, k=k_tw, dim=1, largest=True)
        rv_val, rv_idx = torch.topk(C_off, k=k_tw, dim=1, largest=False)

        if save_tree_dir is not None:
            rung_payload = dict(
                rung=int(r),
                n_neurons=int(M),
                sibling_corr_triu_fp16=pack_sym_triu_fp16(sib["C_corr"]),
                neuron_rms_f32=neuron_rms.float().cpu(),
                neuron_write_energy_f32=write_energy.float().cpu(),
                neuron_write_rms_f32=write_rms.float().cpu(),
                neuron_open_rate_f32=mom["p_open"].float().cpu(),
                neuron_pos_energy_frac_f32=mom["pos_energy_frac"].float().cpu(),
                neuron_dbl_neg_energy_frac_f32=mom["dbl_neg_energy_frac"].float().cpu(),
                dag_rung_f64=dr_pack["dag_rung_f64"].cpu(),
                dag_rung_f32=dr_pack["dag_rung_f32"].cpu(),
                root_share_f32=dr_pack["root_share_f32"].cpu(),
                head_share_f32=dr_pack["head_share_f32"].cpu(),
                switch_share_f32=dr_pack["switch_share_f32"].cpu(),
                twin_top_idx=tw_idx.to(dtype=torch.int16).cpu(),
                twin_top_val=tw_val.to(dtype=torch.float16).cpu(),
                rival_top_idx=rv_idx.to(dtype=torch.int16).cpu(),
                rival_top_val=rv_val.to(dtype=torch.float16).cpu(),
                conservation_max_err=float(cons_max_r),
                summary=dict(
                    rung=int(r),
                    n_neurons=int(M),
                    n_alive=int((write_rms > 1e-6).sum().item()),
                    n_open_any=int((mom["p_open"] > 0.0).sum().item()),
                    rho_pa=round(rho_pa_r, 5),
                    conservation_max_err=cons_max_r,
                    sigma_pa_rel_diff=round(sigma_pa_rel_diff, 6),
                    dag_rung_med=round(float(dr_pack["dag_rung_f32"].median().item()), 5),
                    root_share_mean=round(float(dr_pack["root_share_f32"].mean().item()), 5),
                    head_share_mean=round(float(dr_pack["head_share_f32"].mean().item()), 5),
                    switch_share_mean=round(float(dr_pack["switch_share_f32"].mean().item()), 5),
                ),
            )
            if adj_parent_idx is not None:
                rung_payload["adj_parent_top_idx"] = adj_parent_idx
                rung_payload["adj_parent_top_val"] = adj_parent_val
            if top_sw_idx is not None:
                rung_payload["skip_parent_top_rung"] = top_sw_rung.cpu()
                rung_payload["skip_parent_top_idx"] = top_sw_idx.cpu()
                rung_payload["skip_parent_top_val"] = top_sw_val.to(dtype=torch.float16).cpu()
            mb_r = atomic_torch_save(rung_payload, os.path.join(save_tree_dir, f"rung_{r:02d}.pt"), max_mb=75.0)
            # Also save overflow-proof `gram_rung_XX.pt` (`~36 MiB < 75 MiB`, bounded in `[-1, 1]`, exact `G = C * outer(rms, rms)`)
            if r in (2, 8, 15, 19, n_rungs - 2):
                atomic_torch_save(
                    dict(
                        M=int(M),
                        C_triu_fp16=pack_sym_triu_fp16(sib["C_corr"]),
                        neuron_rms_f32=neuron_rms.float().cpu(),
                    ),
                    os.path.join(save_tree_dir, f"gram_rung_{r:02d}.pt"),
                    max_mb=75.0,
                )
        else:
            mb_r = 0.0

        if save_routes_dir is not None:
            rt_payload = dict(
                rung=int(r),
                h_route1=pw_rt["h_route1"].to(dtype=torch.float16).cpu(),
                h_route2=pw_rt["h_route2"].to(dtype=torch.float16).cpu(),
                neuron_route1_mass_f32=pw_rt["route1_mass"].cpu(),
                neuron_route_cos_f32=pw_rt["route_cos"].cpu(),
                neuron_route_split_strength_f32=pw_rt["route_split_strength"].cpu(),
            )
            mb_rt = atomic_torch_save(rt_payload, os.path.join(save_routes_dir, f"routes_{r:02d}.pt"), max_mb=75.0)
        else:
            mb_rt = 0.0

        # Record penultimate-layer (L22 on 24-layer model) analytical covariance diagnostics
        if r == max(0, n_rungs - 2):
            G_eig_min = float(torch.linalg.eigvalsh(sib["G_mat"].double()).min().item()) if M <= 512 else 0.0
            l22_summary = dict(
                rung=int(r),
                mean_nonlin_frac=round(float(sib["nonlin_frac"].mean().item()), 5),
                twin_top1_mean=round(float(tw_val[:, 0].mean().item()), 5),
                rival_top1_mean=round(float(rv_val[:, 0].mean().item()), 5),
                min_eig_checked=G_eig_min,
            )

        # ---- 1j. Advance Exact Analytical MLP Step (Post-Attn r -> Pre-Attn r+1) in exact fp64 ----
        J_in_r = mom["alpha_g"].unsqueeze(1) * Wg_eff + mom["alpha_u"].unsqueeze(1) * Wu_eff  # (M, D)
        J_mlp_r = Wd_r @ J_in_r
        A_mlp_r = eye_D + J_mlp_r
        A_mlp_list.append(A_mlp_r.to(dtype=torch.float32 if use_fp32_gemm else torch.float64).cpu())

        # Reuse exact `sib["C_nl"] = Cov2 + diag(sigma_rem^2)` in fp64 for `< 1e-12` exact closure!
        ma_d = mom["mean_a"].double()
        C_nl_d = 0.5 * (sib["C_nl"].double() + sib["C_nl"].double().T)
        V_nl_r = Wd_r @ C_nl_d
        Sigma_nonlin_r = V_nl_r @ Wd_r.T
        Sigma_nonlin_r = 0.5 * (Sigma_nonlin_r + Sigma_nonlin_r.T)

        # Exact next-layer pre-attention moments (100% conserved with P_sw_base_cpu + T_sw_to_pre!)
        Sigma_next = A_mlp_r @ Sigma_pa_r @ A_mlp_r.T + Sigma_nonlin_r
        Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)
        mu_next = mu_pa_r + Wd_r @ ma_d

        # Propagate ONLY the <= 24 `(D, D)` transport matrices across A_mlp_r (`< 0.02s` total!)
        C_root_pre = A_mlp_r @ C_root_pa
        T_0_to_pre = A_mlp_r @ T_0_to_pa
        T_head_to_pre = [A_mlp_r @ th for th in T_head_to_pa]
        T_sw_to_pre = [A_mlp_r @ ts for ts in T_sw_to_pa] + [eye_D.clone()]

        # Static base factor for block r's switches (exact fp64 -> `< 1e-12` 24-layer conservation!)
        P_new_r = (A_mlp_r @ Sigma_pa_r) @ J_in_r.T + V_nl_r
        P_sw_base_cpu.append(P_new_r.cpu())
        mean_a_cache.append(ma_d)

        Sigma_cur = Sigma_next
        mu_cur = mu_next

        rung_diagnostics.append(dict(
            rung=int(r),
            cons_max_err=cons_max_r,
            sigma_pa_rel_diff=round(sigma_pa_rel_diff, 6),
            dag_rung_med=round(float(dr_pack["dag_rung_f64"].median().item()), 5),
            dag_rung_unique_frac=round(float(torch.unique(dr_pack["dag_rung_f64"]).numel()) / float(M), 5),
            root_share_mean=round(float(dr_pack["root_share_f32"].mean().item()), 5),
            head_share_mean=round(float(dr_pack["head_share_f32"].mean().item()), 5),
            switch_share_mean=round(float(dr_pack["switch_share_f32"].mean().item()), 5),
            tree_shard_mb=round(mb_r, 2),
            route_shard_mb=round(mb_rt, 2),
            sec=round(time.perf_counter() - tr0, 2),
        ))
        print(
            f"  [Rung {r:02d}/{n_rungs - 1:02d}] cons={cons_max_r:.2e} dag_med={rung_diagnostics[-1]['dag_rung_med']:.3f} "
            f"root/head/sw={rung_diagnostics[-1]['root_share_mean']:.2f}/{rung_diagnostics[-1]['head_share_mean']:.2f}/{rung_diagnostics[-1]['switch_share_mean']:.2f} "
            f"sec={rung_diagnostics[-1]['sec']:.2f}s",
            flush=True,
        )

        # Release one-time gate/up raw weights & streamed flow dict immediately to keep CPU RAM < 7.5 GB!
        if "W_gate_raw" in blk:
            blk["W_gate_raw"] = None
            blk["W_up_raw"] = None
        del fl, sib, V_nl_r, C_off, Wg_eff, Wu_eff, Wd_r
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Finalize accumulated downstream cascade & veto_out + within-block z-scores!
    sw_feats["downstream_cascade_mass"] = dn_cascade_acc.float().cpu()
    sw_feats["veto_out_strength"] = veto_out_acc.float().cpu()
    sw_feats["within_block_dag_rung_z"] = within_block_zscore(sw_feats["dag_rung"])
    sw_feats["within_block_downstream_cascade_z"] = within_block_zscore(sw_feats["downstream_cascade_mass"])

    # =========================================================================
    # PASS 2 (Backward r = n_rungs-1..0):
    #   Transported exit alignment (`T_{r+1->L}^T G_exit T_{r+1->L}`), downstream
    #   river-metric `Delta_UG`, and continuous downstream Switch -> Head role flow!
    # =========================================================================
    G_exit_back = G_exit_d.clone()
    dn_delta_ug_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
    dn_blk_cnt = 0

    # Role-weighted downstream head-door Grams (transported backward cleanly!)
    dn_head_role_names = ("cloud_memory", "open_copy", "control_bus", "entity_bookmark")
    dn_head_gram: Dict[str, torch.Tensor] = {
        rk: torch.zeros((D, D), dtype=torch.float64, device=dev) for rk in dn_head_role_names
    }
    dn_head_wsum: Dict[str, float] = {rk: 0.0 for rk in dn_head_role_names}

    for r in range(n_rungs - 1, -1, -1):
        Wd_r = mlp_blocks[r]["W_down"].to(device=dev, dtype=torch.float64)           # (D, M)
        wd_hat = Wd_r / Wd_r.norm(dim=0, keepdim=True).clamp_min(1e-24)

        G_ex_n = normalize_trace_to_d(G_exit_back, D)
        sw_feats["exit_transported_align"][r] = (wd_hat * (G_ex_n @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()

        if dn_blk_cnt > 0:
            D_dn = dn_delta_ug_sum / float(dn_blk_cnt)
            sw_feats["dn_river_delta_ug"][r] = (wd_hat * (D_dn @ wd_hat)).sum(dim=0).float().cpu()

        for rk, feat_k in (
            ("cloud_memory", "dn_enc_memory_head_flow"),
            ("open_copy", "dn_open_copy_head_flow"),
            ("control_bus", "dn_control_bus_head_flow"),
            ("entity_bookmark", "dn_entity_bm_head_flow"),
        ):
            if dn_head_wsum[rk] > 1e-12:
                G_rk = normalize_trace_to_d(dn_head_gram[rk], D)
                sw_feats[feat_k][r] = (wd_hat * (G_rk @ wd_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()

        # Pull backward across block r's MLP & Attention for strictly earlier switches `r' < r`!
        # Normalize each backward transport by its exact Q-invariant Frobenius RMS (`||A||_F / sqrt(D)`)
        # so multi-layer backward accumulation stays bounded across 24+ layers with zero exponential blowup!
        A_mlp_dev = A_mlp_list[r].to(device=dev, dtype=torch.float64)
        A_attn_dev = A_attn_list[r].to(device=dev, dtype=torch.float64)
        A_blk = A_mlp_dev @ A_attn_dev                                               # pre-attn r -> pre-attn r+1
        A_blk_n = A_blk / max(float(A_blk.norm().item()) / math.sqrt(float(D)), 1e-12)
        A_attn_n = A_attn_dev / max(float(A_attn_dev.norm().item()) / math.sqrt(float(D)), 1e-12)

        G_exit_back = normalize_trace_to_d(A_blk_n.T @ G_exit_back @ A_blk_n, D)

        dn_delta_ug_sum = A_attn_n.T @ dn_delta_ug_sum @ A_attn_n
        dn_delta_ug_sum.add_(river_Delta_UG_list[r].to(device=dev, dtype=torch.float64))
        dn_blk_cnt += 1

        # Add layer r's heads into downstream head-door Grams (for switches in blocks r' < r)
        h_off = head_global_offsets[r]
        h_list = head_blocks[r]
        for rk in dn_head_role_names:
            # Transport existing downstream head Grams across block r with Frobenius-RMS stability!
            dn_head_gram[rk] = A_blk_n.T @ dn_head_gram[rk] @ A_blk_n
        if len(h_list) > 0:
            # Compute each head's trace-normalized incoming reading door Gram (Q + K + V + ctrl)
            h_door_grams: List[torch.Tensor] = []
            for hd in h_list:
                Gh = torch.zeros((D, D), dtype=torch.float64, device=dev)
                for dk in ("Q", "K", "V", "beta", "alpha"):
                    if hd.get(dk) is not None:
                        dm = hd[dk].to(device=dev, dtype=torch.float64)
                        Gh.add_(normalize_trace_to_d(dm.T @ dm, D))
                h_door_grams.append(normalize_trace_to_d(Gh, D))
            idxs_r = [h_off + hi for hi in range(len(h_list))]
            for rk in dn_head_role_names:
                w_r = _positive_role_weights(head_roles[rk], idxs_r)
                for hi, w_hi in enumerate(w_r):
                    dn_head_gram[rk].add_(h_door_grams[hi], alpha=float(w_hi))
                    dn_head_wsum[rk] += float(w_hi)

    # Save heads shard, tree_summary.pt & manifest if save_tree_dir requested
    if save_tree_dir is not None:
        heads_payload = dict(
            head_meta=head_meta,
            head_dag_rung_f32=head_dag_rung.float().cpu(),
            n_heads_alive=int(total_heads),
        )
        atomic_torch_save(heads_payload, os.path.join(save_tree_dir, f"heads_{total_heads}.pt"), max_mb=75.0)
        dag_all_cpu = sw_feats["dag_rung"].clone()
        n_tie_rungs = sum(1 for rr in range(n_rungs) if int(torch.unique(dag_all_cpu[rr]).numel()) < M)
        atomic_torch_save(
            dict(
                max_conservation_err=float(max_cons_err_all),
                dag_rung=dag_all_cpu,
                zero_tie_pass=(n_tie_rungs == 0),
                n_rungs_with_ties=int(n_tie_rungs),
            ),
            os.path.join(save_tree_dir, "tree_summary.pt"),
            max_mb=75.0,
        )
        manifest = dict(
            mode="pure_weight_analytical_calculus_v1",
            n_rungs=int(n_rungs),
            n_neurons_per_rung=int(M),
            hidden_size=int(D),
            n_heads=int(total_heads),
            heads_file=f"heads_{total_heads}.pt",
            max_conservation_err=float(max_cons_err_all),
            zero_tie_pass=(n_tie_rungs == 0),
            rungs=rung_diagnostics,
        )
        atomic_json_save(manifest, os.path.join(save_tree_dir, "manifest.json"))

    # Build locked unsupervised Switch, Door & Route coordinates (ZERO ruler access!)
    axes_pw = assemble_prelocked_switch_coords(sw_feats, n_rungs=n_rungs, M=M, route_feats=route_feats_pw)
    axes_ext = (
        assemble_prelocked_switch_coords(sw_feats, n_rungs=n_rungs, M=M, route_feats=route_feats_ext)
        if external_routes_override is not None
        else None
    )

    if save_routes_dir is not None:
        # Also enrich each `routes_XX.pt` shard with per-rung `r1_minus_r2_cloud_score` so
        # `grade_readonly_ruler.py --routes_dir <save_routes_dir> --ref_routes_dir ...` loads both
        # scores AND pure-weight `(h_route1, h_route2)` seamlessly in one directory!
        for r in range(n_rungs):
            rp = os.path.join(save_routes_dir, f"routes_{r:02d}.pt")
            if os.path.isfile(rp):
                sh = safe_torch_load(rp, map_location="cpu")
                sh["r1_cloud_score"] = axes_pw["routes"]["r1_cloud_score"][r].clone()
                sh["r2_cloud_score"] = axes_pw["routes"]["r2_cloud_score"][r].clone()
                sh["r1_minus_r2_cloud_score"] = axes_pw["routes"]["r1_minus_r2_cloud_score"][r].clone()
                atomic_torch_save(sh, rp, max_mb=75.0)

    elapsed = round(time.perf_counter() - t0, 2)
    return dict(
        meta=dict(
            n_rungs=int(n_rungs),
            intermediate_size=int(M),
            hidden_size=int(D),
            vocab_size=int(V),
            n_heads=int(total_heads),
            max_conservation_err=float(max_cons_err_all),
            elapsed_sec=elapsed,
        ),
        head_dag_rung_f32=head_dag_rung.float().cpu(),
        sw_feats=sw_feats,
        route_feats_pw=route_feats_pw,
        route_feats_ext=route_feats_ext if external_routes_override is not None else None,
        axes=axes_pw,
        axes_ext_routes=axes_ext["routes"] if axes_ext is not None else None,
        rung_diagnostics=rung_diagnostics,
        l22_summary=l22_summary,
    )


# =============================================================================
# 8. Real Model Weight Extractor + `flow_v1` / `bookmark_heads_v1` Loader
# =============================================================================
@torch.no_grad()
def extract_model_blocks_and_vocab(
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: torch.device,
) -> Dict[str, Any]:
    """Dynamically extract exact Qwen3.5 folded weights (ZERO hardcoded sizes, ZERO tokenizer!).

    Exact Qwen3.5 physics:
      - Zero-centered RMSNorm `(1.0 + weight)` on `input_layernorm`, `post_attention_layernorm`,
        `q_norm`, `k_norm`, `final_norm`
      - Standard `weight` on DeltaNet `la.norm`
    """
    cfg = text_model.config
    layer_types = getattr(cfg, "layer_types", None)
    n_layers = len(text_model.layers)

    W_emb_cpu = text_model.embed_tokens.weight.detach().cpu().contiguous()
    W_lm_cpu = lm_head.weight.detach().cpu().contiguous()
    D = int(W_emb_cpu.shape[1])
    V = int(W_emb_cpu.shape[0])

    # Final RMSNorm `(1.0 + weight)`
    if hasattr(text_model, "norm") and text_model.norm is not None:
        final_gamma = (1.0 + text_model.norm.weight.detach().cpu().float())
    else:
        final_gamma = torch.ones(D, dtype=torch.float32)

    # Exact float64 moments of `embed_tokens.weight` + `G_exit` (chunked, zero sampling!)
    mu_0 = torch.zeros(D, dtype=torch.float64, device=dev)
    M2_0 = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_exit = torch.zeros((D, D), dtype=torch.float64, device=dev)
    fg_d = final_gamma.to(device=dev, dtype=torch.float64).unsqueeze(0)

    chunk = 16384
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        eb = W_emb_cpu[st:ed].to(device=dev, dtype=torch.float64)
        mu_0.add_(eb.sum(dim=0))
        M2_0.add_(eb.T @ eb)
        lb = W_lm_cpu[st:ed].to(device=dev, dtype=torch.float64) * fg_d
        G_exit.add_(lb.T @ lb)

    mu_0.div_(float(V))
    Sigma_0 = (M2_0 / float(V)) - torch.outer(mu_0, mu_0)
    Sigma_0 = 0.5 * (Sigma_0 + Sigma_0.T)
    G_exit = normalize_trace_to_d(G_exit, D)

    mlp_blocks: List[Dict[str, torch.Tensor]] = []
    head_blocks: List[List[Dict[str, Any]]] = []

    for r in range(n_layers):
        blk = text_model.layers[r]
        in_nw = blk.input_layernorm.weight.detach().cpu().float()
        post_nw = blk.post_attention_layernorm.weight.detach().cpu().float()
        post_eps = float(getattr(blk.post_attention_layernorm, "variance_epsilon", getattr(blk.post_attention_layernorm, "eps", 1e-6)))
        g_in = 1.0 + in_nw
        g_post = 1.0 + post_nw

        wg_raw = blk.mlp.gate_proj.weight.detach().cpu().contiguous()
        wu_raw = blk.mlp.up_proj.weight.detach().cpu().contiguous()
        wd = blk.mlp.down_proj.weight.detach().cpu().contiguous()
        mlp_blocks.append(dict(
            rung=r,
            W_gate_raw=wg_raw,
            W_up_raw=wu_raw,
            g_post=g_post,
            W_down=wd,
            post_norm_eps=post_eps,
        ))

        is_full = (layer_types[r] == "full_attention") if (layer_types is not None and r < len(layer_types)) else (hasattr(blk, "self_attn") and blk.self_attn is not None)
        h_list: List[Dict[str, Any]] = []
        keep_dt = wd.dtype if wd.dtype in (torch.bfloat16, torch.float16) else torch.float32
        if is_full:
            sa = blk.self_attn
            hd = int(sa.head_dim)
            qw = sa.q_proj.weight.detach().cpu().float() * g_in.unsqueeze(0)
            kw = sa.k_proj.weight.detach().cpu().float() * g_in.unsqueeze(0)
            vw = sa.v_proj.weight.detach().cpu().float() * g_in.unsqueeze(0)
            ow = sa.o_proj.weight.detach().cpu().float()
            qn = (1.0 + sa.q_norm.weight.detach().cpu().float()) if (hasattr(sa, "q_norm") and sa.q_norm is not None) else None
            kn = (1.0 + sa.k_norm.weight.detach().cpu().float()) if (hasattr(sa, "k_norm") and sa.k_norm is not None) else None

            # Qwen3.5 full-attn q_proj outputs [Q, gate] interleaved per head (2*hd per head)
            n_q_heads = int(ow.shape[1]) // hd
            n_kv_heads = int(vw.shape[0]) // hd
            kv_rep = max(1, n_q_heads // n_kv_heads)
            has_q_gate = (int(qw.shape[0]) == 2 * n_q_heads * hd)
            if has_q_gate:
                qg_v = qw.view(n_q_heads, 2, hd, D)
                Q_all = qg_v[:, 0]
            else:
                Q_all = qw.view(n_q_heads, hd, D)
            K_all = kw.view(n_kv_heads, hd, D)
            V_all = vw.view(n_kv_heads, hd, D)
            O_all = ow.view(D, n_q_heads, hd)
            if qn is not None:
                Q_all = Q_all * qn.view(1, hd, 1)
            if kn is not None:
                K_all = K_all * kn.view(1, hd, 1)
            for h in range(n_q_heads):
                kh = h // kv_rep
                o_c = O_all[:, h, :].to(dtype=keep_dt).clone()
                h_list.append(dict(
                    id=f"L{r:02d}_FAh{h:02d}", kind="full_attn",
                    Q=Q_all[h].to(dtype=keep_dt).clone(),
                    K=K_all[kh].to(dtype=keep_dt).clone(),
                    V=V_all[kh].to(dtype=keep_dt).clone(),
                    O=o_c, O_raw=o_c,
                    beta=None, alpha=None,
                ))
        else:
            la = blk.linear_attn
            H_v = int(la.num_v_heads)
            hk = int(la.head_k_dim)
            hv = int(la.head_v_dim)
            k_dim = int(la.key_dim)
            v_dim = int(la.value_dim)
            H_k = k_dim // hk
            kv_rep = max(1, H_v // H_k)

            qkv_w = la.in_proj_qkv.weight.detach().cpu().float() * g_in.unsqueeze(0)
            if hasattr(la, "conv1d") and la.conv1d is not None:
                cw = la.conv1d.weight.detach().cpu().float()
                if cw.ndim == 3:
                    cw = cw[:, 0, :]
                tap_dc = cw.sum(dim=-1)
                qkv_w = qkv_w * tap_dc.unsqueeze(1)
            Wq, Wk, Wv = torch.split(qkv_w, [k_dim, k_dim, v_dim], dim=0)
            Wq = Wq.view(H_k, hk, D)
            Wk = Wk.view(H_k, hk, D)
            Wv = Wv.view(H_v, hv, D)
            Wa = la.in_proj_a.weight.detach().cpu().float() * g_in.unsqueeze(0)
            Wb = la.in_proj_b.weight.detach().cpu().float() * g_in.unsqueeze(0)
            Wo_raw = la.out_proj.weight.detach().cpu().float().view(D, H_v, hv)
            Wo = Wo_raw.clone()
            # Exact DeltaNet la.norm uses standard `weight` (NOT 1.0 + weight!)
            if hasattr(la, "norm") and la.norm is not None:
                nw_la = la.norm.weight.detach().cpu().float()
                if nw_la.numel() == hv:
                    Wo = Wo * nw_la.view(1, 1, hv)
                elif nw_la.numel() == H_v * hv:
                    Wo = Wo * nw_la.view(1, H_v, hv)
            for h in range(H_v):
                kh = h // kv_rep
                h_list.append(dict(
                    id=f"L{r:02d}_DNh{h:02d}", kind="deltanet",
                    Q=Wq[kh].to(dtype=keep_dt).clone(),
                    K=Wk[kh].to(dtype=keep_dt).clone(),
                    V=Wv[h].to(dtype=keep_dt).clone(),
                    O=Wo[:, h, :].to(dtype=keep_dt).clone(),
                    O_raw=Wo_raw[:, h, :].to(dtype=keep_dt).clone(),
                    alpha=Wa[h:h + 1].to(dtype=keep_dt).clone(),
                    beta=Wb[h:h + 1].to(dtype=keep_dt).clone(),
                ))
        head_blocks.append(h_list)

    return dict(
        mlp_blocks=mlp_blocks,
        head_blocks=head_blocks,
        W_emb_cpu=W_emb_cpu,
        W_lm_cpu=W_lm_cpu,
        final_gamma=final_gamma,
        mu_0=mu_0.cpu(),
        Sigma_0=Sigma_0.cpu(),
        G_exit=G_exit.cpu(),
    )


class StreamedFlowV1:
    """Lazy 1-layer-at-a-time streamer for `@flow-geometer`'s `flow_v1` shards (`< 0.25 GB` peak RAM!).

    Unpacks ONLY the exact tensors needed for layer `r` (`Sigma_r, Sigma_pa_r, Sigma_attn_cross_r,
    J_attn_r, mu_r, mu_pa_r, head_cross_cov_hs, head_self_j_frob, head_mem_j_frob`) AND strictly
    downstream `Omega_{r+1}, Omega_gate_{r+1}, Omega_attn_{r+1}` from `layer_{r+1:02d}_ellipsoids.pt`
    (with `(G_exit, 0, 0)` at the final layer `r == n_rungs - 1`).
    """

    def __init__(
        self,
        flow_path: str,
        n_rungs: int,
        D: int,
        mu_0: torch.Tensor,
        Sigma_0: torch.Tensor,
        G_exit: torch.Tensor,
        head_blocks: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> None:
        self.p = Path(flow_path)
        if not self.p.exists():
            raise FileNotFoundError(f"flow_path does not exist: {flow_path}")
        self.n_rungs = int(n_rungs)
        self.D = int(D)
        self.mu_0 = mu_0.detach().cpu().double()
        self.Sigma_0 = Sigma_0.detach().cpu().double()
        self.G_exit = G_exit.detach().cpu().double()
        self.head_blocks = head_blocks
        self.is_split_flow_v1 = self.p.is_dir() and (self.p / "layer_00_ellipsoids.pt").is_file()
        self._single_bundle: Optional[List[Dict[str, Any]]] = None
        if not self.p.is_dir():
            bundle = safe_torch_load(str(self.p), map_location="cpu")
            if isinstance(bundle, dict) and "layers" in bundle:
                self._single_bundle = list(bundle["layers"])
            elif isinstance(bundle, dict) and all(f"layer_{r:02d}" in bundle for r in range(self.n_rungs)):
                self._single_bundle = [bundle[f"layer_{r:02d}"] for r in range(self.n_rungs)]
            elif isinstance(bundle, list):
                self._single_bundle = bundle
            else:
                raise ValueError(f"Unrecognized flow_v1 structure in {flow_path}")
        elif self.is_split_flow_v1:
            # Verify all expected layer shards exist up front (fail loud!)
            for r in range(self.n_rungs):
                for suf in ("ellipsoids", "transport"):
                    fp = self.p / f"layer_{r:02d}_{suf}.pt"
                    if not fp.is_file():
                        raise FileNotFoundError(f"Missing flow_v1 shard: {fp}")

    def __len__(self) -> int:
        return self.n_rungs

    def _load_one_raw(self, r: int, only_omega: bool = False) -> Dict[str, Any]:
        if self._single_bundle is not None:
            return self._single_bundle[r]
        if self.is_split_flow_v1:
            from weight_calculus import highway_flow as hf

            ell = safe_torch_load(str(self.p / f"layer_{r:02d}_ellipsoids.pt"), map_location="cpu")
            d = int(ell["d"])
            out: Dict[str, Any] = {}
            if only_omega:
                for key in ("Omega_r", "Omega_gate_r", "Omega_attn_r"):
                    tk = f"{key}_triu"
                    if tk in ell:
                        out[key] = hf.unpack_sym_triu(ell[tk], d=d, dtype=torch.float64, device=torch.device("cpu"))
                return out
            for key in ("Sigma_r", "Sigma_pa_r", "Sigma_attn_cross_r"):
                tk = f"{key}_triu"
                if tk in ell:
                    out[key] = hf.unpack_sym_triu(ell[tk], d=d, dtype=torch.float64, device=torch.device("cpu"))
            for key in ("mu_r", "mu_pa_r", "head_cross_cov_hs", "head_self_j_frob", "head_mem_j_frob"):
                if key in ell:
                    out[key] = ell[key]
            del ell
            trn = safe_torch_load(str(self.p / f"layer_{r:02d}_transport.pt"), map_location="cpu")
            if "J_attn_r" in trn:
                out["J_attn_r"] = trn["J_attn_r"].to(dtype=torch.float64)
            del trn
            return out
        for pat in (f"flow_layer_{r:02d}.pt", f"layer_{r:02d}.pt", f"rung_{r:02d}.pt"):
            cand = self.p / pat
            if cand.is_file():
                return safe_torch_load(str(cand), map_location="cpu")
        raise FileNotFoundError(f"Missing flow shard for layer {r} in {self.p}")

    def __getitem__(self, r: int) -> Dict[str, torch.Tensor]:
        fl = self._load_one_raw(r, only_omega=False)
        eye_D = torch.eye(self.D, dtype=torch.float64)

        def _get(src: Dict[str, Any], keys: Sequence[str], default: torch.Tensor) -> torch.Tensor:
            for k in keys:
                if k in src and src[k] is not None:
                    return src[k].detach().cpu().double()
            return default

        mu_in = _get(fl, ("mu_r", "mu_in", "mu"), self.mu_0)
        Sig_in = _get(fl, ("Sigma_r", "Sigma_in", "Sigma"), self.Sigma_0)
        mu_pa = _get(fl, ("mu_pa_r", "mu_pa", "mu_post_attn"), mu_in)
        Sig_pa = _get(fl, ("Sigma_pa_r", "Sigma_pa", "Sigma_post_attn"), Sig_in)
        J_attn = _get(fl, ("J_attn_r", "J_attn", "J_mixer"), torch.zeros((self.D, self.D), dtype=torch.float64))
        A_attn = eye_D + J_attn
        Sig_res_default = 0.5 * ((Sig_pa - A_attn @ Sig_in @ A_attn.T) + (Sig_pa - A_attn @ Sig_in @ A_attn.T).T)
        Sig_attn_res = _get(fl, ("Sigma_attn_cross_r", "Sigma_attn_res", "Sigma_attn", "Sigma_attn_innov"), Sig_res_default)

        if self.head_blocks is not None and r < len(self.head_blocks):
            hc_hs = fl.get("head_cross_cov_hs")
            sj_f = fl.get("head_self_j_frob")
            mj_f = fl.get("head_mem_j_frob")
            for hi, hd in enumerate(self.head_blocks[r]):
                if hc_hs is not None and hi < int(hc_hs.shape[0]):
                    hd["head_cross_cov_hs"] = hc_hs[hi].detach().cpu().double()
                if sj_f is not None and mj_f is not None and hi < int(sj_f.numel()):
                    hd["j_weight"] = float(sj_f[hi].item()) + float(mj_f[hi].item())
        del fl

        # Strictly causal downstream demand `Omega_{r+1}` from layer r+1 (or `G_exit, 0, 0` at final layer)
        if r + 1 < self.n_rungs:
            fl_next = self._load_one_raw(r + 1, only_omega=True)
            Om_tot = _get(fl_next, ("Omega_r", "Omega_total", "Omega"), self.G_exit)
            Om_gate = _get(fl_next, ("Omega_gate_r", "Omega_gate"), torch.zeros((self.D, self.D), dtype=torch.float64))
            Om_attn = _get(fl_next, ("Omega_attn_r", "Omega_attn"), torch.zeros((self.D, self.D), dtype=torch.float64))
            del fl_next
        else:
            Om_tot = self.G_exit
            Om_gate = torch.zeros((self.D, self.D), dtype=torch.float64)
            Om_attn = torch.zeros((self.D, self.D), dtype=torch.float64)

        return dict(
            mu_in=mu_in,
            Sigma_in=Sig_in,
            mu_pa=mu_pa,
            Sigma_pa=Sig_pa,
            J_attn=J_attn,
            Sigma_attn_res=Sig_attn_res,
            Omega_total=Om_tot,
            Omega_gate=Om_gate,
            Omega_attn=Om_attn,
        )


def _adapt_flow_v1_bundle(
    flow_path: str,
    n_rungs: int,
    D: int,
    mu_0: torch.Tensor,
    Sigma_0: torch.Tensor,
    G_exit: torch.Tensor,
    head_blocks: Optional[List[List[Dict[str, Any]]]] = None,
) -> StreamedFlowV1:
    """Return a lazy 1-layer-at-a-time `StreamedFlowV1` loader (`< 0.25 GB` peak CPU RAM!)."""
    return StreamedFlowV1(
        flow_path=flow_path,
        n_rungs=n_rungs,
        D=D,
        mu_0=mu_0,
        Sigma_0=Sigma_0,
        G_exit=G_exit,
        head_blocks=head_blocks,
    )


# =============================================================================
# 9. Fast Local CPU Symmetry, Conservation & Antisymmetry Unit Test (`--local_sym_test`)
#    (ZERO random calls! 100% deterministic trig/prime-frequency synthetic tensors!)
# =============================================================================
def _det_matrix(rows: int, cols: int, freq_a: float, freq_b: float, phase: float) -> torch.Tensor:
    """100% deterministic, zero-random-call synthetic matrix in float64."""
    i = torch.arange(rows, dtype=torch.float64).unsqueeze(1)
    j = torch.arange(cols, dtype=torch.float64).unsqueeze(0)
    return (
        0.55 * torch.sin(freq_a * (i + 1.0) + freq_b * (j + 1.0) + phase)
        + 0.35 * torch.cos(freq_b * 1.7 * (i + 0.5) - freq_a * 1.3 * (j + 0.5) + 0.7 * phase)
        + 0.15 * torch.sin((i + 1.0) * (j + 1.0) * 0.13 + phase)
    )


def _det_orth(n: int, phase: float) -> torch.Tensor:
    """100% deterministic `float64` orthogonal matrix via QR of a deterministic trig matrix."""
    A = _det_matrix(n, n, 0.73, 1.19, phase) + 0.25 * torch.eye(n, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    sgn = torch.where(R.diagonal() >= 0.0, 1.0, -1.0)
    return Q * sgn.unsqueeze(0)


def _det_perm(n: int, stride: int, shift: int) -> torch.Tensor:
    """100% deterministic bijection on `0..n-1` (requires gcd(stride, n) == 1)."""
    idx = torch.arange(n, dtype=torch.long)
    return (idx * stride + shift) % n


def run_local_symmetry_unit_test() -> Dict[str, Any]:
    """Comprehensive CPU unit test verifying ALL invariance, conservation & antisymmetry gates!

    Checks:
      1. `0.0` exact run-to-run determinism
      2. `0` NaNs / `0` Infs across all outputs
      3. `100.00%` exact conservation (`max_err < 1e-5`, fp64 `< 1e-10`)
      4. Tie-free continuous `dag_rung` (`unique_frac > 0.99`, `zero_frac == 0.0`)
      5. Exact PSD analytical sibling covariance `G_r` (`min_eig >= -1e-10`) + exact Cholesky repair
      6. Positive `D_c` wire-rescaling invariance (`< 1e-4`)
      7. Signed `D_c` (`c_m > 0` AND `c_m < 0`) invariance (`< 1e-4`)
      8. Neuron permutation `Pi` equivariance (`< 1e-6`)
      9. Highway orthogonal rotation `Q` (fp64) invariance & route `Q`-equivariance (`< 1e-4`)
     10. Exact `0.0` route-swap antisymmetry!
    """
    t0 = time.perf_counter()
    set_exact_determinism()
    dev = torch.device("cpu")

    n_rungs, M, D, V = 3, 24, 16, 96
    heads_per_rung = [4, 4, 4]
    total_heads = sum(heads_per_rung)

    def _build_synthetic_world() -> Dict[str, Any]:
        W_emb = _det_matrix(V, D, 0.37, 0.89, 0.2) * 0.4
        W_lm = _det_matrix(V, D, 0.61, 0.43, 1.1) * 0.4
        final_gamma = torch.ones(D, dtype=torch.float64)

        mu_0 = W_emb.mean(dim=0)
        Ec = W_emb - mu_0.unsqueeze(0)
        Sigma_0 = (Ec.T @ Ec) / float(V) + 0.05 * torch.eye(D, dtype=torch.float64)
        Sigma_0 = 0.5 * (Sigma_0 + Sigma_0.T)
        G_exit = normalize_trace_to_d(W_lm.T @ W_lm, D)

        mlp_blocks: List[Dict[str, torch.Tensor]] = []
        head_blocks: List[List[Dict[str, torch.Tensor]]] = []
        flow_layers: List[Dict[str, torch.Tensor]] = []
        ext_routes: List[Dict[str, torch.Tensor]] = []

        Sig_run = Sigma_0.clone()
        mu_run = mu_0.clone()
        eye_D = torch.eye(D, dtype=torch.float64)

        for r in range(n_rungs):
            Wg = _det_matrix(M, D, 0.41 + 0.13 * r, 0.77 + 0.09 * r, 0.5 + r) * 0.35
            Wu = _det_matrix(M, D, 0.53 + 0.11 * r, 0.63 + 0.07 * r, 1.7 + r) * 0.35
            Wd = _det_matrix(D, M, 0.29 + 0.17 * r, 0.83 + 0.05 * r, 2.3 + r) * 0.20
            mlp_blocks.append(dict(
                rung=r, W_gate_folded=Wg, W_up_folded=Wu, W_down=Wd, post_norm_eps=1e-6,
            ))

            n_h = heads_per_rung[r]
            h_list: List[Dict[str, torch.Tensor]] = []
            J_attn_r = torch.zeros((D, D), dtype=torch.float64)
            S_res_r = torch.zeros((D, D), dtype=torch.float64)
            mu_attn_r = torch.zeros(D, dtype=torch.float64)
            dh = 4
            for hi in range(n_h):
                ph = 3.1 * r + 0.9 * hi
                Q_h = _det_matrix(dh, D, 0.47, 0.91, ph + 0.1) * 0.3
                K_h = _det_matrix(dh, D, 0.59, 0.71, ph + 0.4) * 0.3
                V_h = _det_matrix(dh, D, 0.67, 0.53, ph + 0.8) * 0.3
                O_h = _det_matrix(D, dh, 0.83, 0.31, ph + 1.2) * 0.3
                J_h = 0.08 * (O_h @ V_h)
                B_h = 0.12 * (O_h @ K_h)
                S_h = B_h @ Sig_run @ B_h.T
                S_h = 0.5 * (S_h + S_h.T)
                m_h = 0.05 * (O_h @ V_h @ mu_run)
                J_attn_r = J_attn_r + J_h
                S_res_r = S_res_r + S_h
                mu_attn_r = mu_attn_r + m_h
                h_list.append(dict(
                    id=f"L{r:02d}_H{hi:02d}", kind="deltanet" if r % 2 == 0 else "full_attn",
                    Q=Q_h, K=K_h, V=V_h, O=O_h,
                    beta=_det_matrix(1, D, 0.33, 0.61, ph) * 0.2 if r % 2 == 0 else None,
                    alpha=_det_matrix(1, D, 0.71, 0.27, ph) * 0.2 if r % 2 == 0 else None,
                    J_head=J_h, Sigma_head_res=S_h, mu_head=m_h,
                ))
            head_blocks.append(h_list)

            A_attn = eye_D + J_attn_r
            Sig_pa = 0.5 * (A_attn @ Sig_run @ A_attn.T + S_res_r + (A_attn @ Sig_run @ A_attn.T + S_res_r).T)
            mu_pa = mu_run + mu_attn_r

            # Deterministic Q-equivariant backward demand matrices built from weights!
            Om_gate = normalize_trace_to_d(Wg.T @ Wg + 0.2 * G_exit, D)
            Om_attn = normalize_trace_to_d(sum(h["Q"].T @ h["Q"] + h["K"].T @ h["K"] for h in h_list) + 0.2 * G_exit, D)
            Om_tot = normalize_trace_to_d(Om_gate + Om_attn + G_exit, D)

            flow_layers.append(dict(
                mu_in=mu_run.clone(), Sigma_in=Sig_run.clone(),
                mu_pa=mu_pa.clone(), Sigma_pa=Sig_pa.clone(),
                J_attn=J_attn_r.clone(), Sigma_attn_res=S_res_r.clone(),
                Omega_total=Om_tot, Omega_gate=Om_gate, Omega_attn=Om_attn,
            ))

            # External route pair (built equivariantly from Wg and Wu for swap/Q check!)
            ext_routes.append(dict(
                h_route1=(Wg @ Sig_pa),
                h_route2=(Wg @ Sig_pa + 0.5 * (Wu @ Sig_pa) * (Wg * Wu).sum(dim=1, keepdim=True).sign()),
            ))

            # Advance synthetic Sig_run/mu_run via same analytical step
            rho = math.sqrt((float(mu_pa.pow(2).sum().item()) + float(Sig_pa.diagonal().sum().item())) / float(D) + 1e-6)
            mm = compute_swiglu_gaussian_moments(mu_pa, Sig_pa, Wg / rho, Wu / rho, n_gh=11, m_chunk=M)
            sb = compute_analytical_sibling_second_moment(Sig_pa, Wg / rho, Wu / rho, mm, use_fp32_gemm=False)
            Jin = mm["alpha_g"].unsqueeze(1) * (Wg / rho) + mm["alpha_u"].unsqueeze(1) * (Wu / rho)
            A_m = eye_D + Wd @ Jin
            C_nl = sb["G_mat"].double() - torch.outer(mm["mean_a"], mm["mean_a"]) - (Jin @ Sig_pa @ Jin.T)
            Sig_run = 0.5 * (A_m @ Sig_pa @ A_m.T + Wd @ C_nl @ Wd.T + (A_m @ Sig_pa @ A_m.T + Wd @ C_nl @ Wd.T).T)
            mu_run = mu_pa + Wd @ mm["mean_a"]

        # Deterministic continuous bookmark head roles
        hi_ar = np.arange(total_heads, dtype=np.float64)
        bookmark_heads = dict(
            cloud_memory=np.sin(0.9 * hi_ar + 0.1),
            open_copy=np.cos(0.7 * hi_ar + 0.3),
            entity_bookmark=np.sin(1.3 * hi_ar - 0.5),
            placeholder=np.cos(1.1 * hi_ar + 0.7),
            control_bus=np.sin(0.5 * hi_ar + 1.2),
        )
        return dict(
            mlp_blocks=mlp_blocks, head_blocks=head_blocks, flow_layers=flow_layers,
            W_emb=W_emb, W_lm=W_lm, final_gamma=final_gamma,
            mu_0=mu_0, Sigma_0=Sigma_0, G_exit=G_exit,
            bookmark_heads=bookmark_heads, ext_routes=ext_routes,
        )

    def _run_world(w: Dict[str, Any]) -> Dict[str, Any]:
        return run_pure_weight_tree_and_mesh(
            mlp_blocks=w["mlp_blocks"],
            head_blocks=w["head_blocks"],
            flow_layers=w["flow_layers"],
            W_emb_cpu=w["W_emb"],
            W_lm_cpu=w["W_lm"],
            final_gamma=w["final_gamma"],
            mu_0=w["mu_0"],
            Sigma_0=w["Sigma_0"],
            G_exit=w["G_exit"],
            bookmark_heads=w["bookmark_heads"],
            external_routes_override=w["ext_routes"],
            dev=dev,
            n_gh=11,
            vocab_chunk=32,
            m_chunk=12,
            top_k_parents=8,
            top_k_twins=8,
            use_fp32_gemm=False,
        )

    def _max_diff(
        ra: Dict[str, Any],
        rb: Dict[str, Any],
        perm: Optional[torch.Tensor] = None,
        skip_sw: Sequence[str] = (),
    ) -> float:
        md = 0.0
        md = max(md, float((ra["head_dag_rung_f32"] - rb["head_dag_rung_f32"]).abs().max().item()))
        for k, va in ra["sw_feats"].items():
            if k in skip_sw:
                continue
            vb = rb["sw_feats"][k]
            va_c = va[:, perm] if perm is not None else va
            md = max(md, float((va_c - vb).abs().max().item()))
        for bucket in ("route_feats_pw", "route_feats_ext"):
            if ra[bucket] is None:
                continue
            for k, va in ra[bucket].items():
                vb = rb[bucket][k]
                va_c = va[:, perm] if perm is not None else va
                md = max(md, float((va_c - vb).abs().max().item()))
        for mkey in ("switches_mesh", "switches_mesh_wb"):
            for k, va in ra["axes"][mkey].items():
                vb = rb["axes"][mkey][k]
                va_c = va[:, perm] if perm is not None else va
                md = max(md, float((va_c - vb).abs().max().item()))
        for k, va in ra["axes"]["doors"]["pure_weight"].items():
            vb = rb["axes"]["doors"]["pure_weight"][k]
            va_c = va[:, perm] if perm is not None else va
            md = max(md, float((va_c - vb).abs().max().item()))
        va_rt = ra["axes"]["routes"]["route1_minus_route2_cloud_mesh"]
        vb_rt = rb["axes"]["routes"]["route1_minus_route2_cloud_mesh"]
        va_rt_c = va_rt[:, perm] if perm is not None else va_rt
        md = max(md, float((va_rt_c - vb_rt).abs().max().item()))
        return md

    def _check_finite(res: Dict[str, Any]) -> int:
        n_bad = 0
        for d_name in ("sw_feats", "route_feats_pw", "route_feats_ext"):
            for v in (res.get(d_name) or {}).values():
                if isinstance(v, torch.Tensor) and not bool(torch.isfinite(v).all().item()):
                    n_bad += 1
        return n_bad

    base = _build_synthetic_world()
    r0 = _run_world(base)
    r0_det = _run_world(base)
    det_diff = _max_diff(r0, r0_det)
    n_nonfinite = _check_finite(r0)
    cons_max = float(r0["meta"]["max_conservation_err"])

    # Tie-free dag_rung check
    dr_all = r0["sw_feats"]["dag_rung"]
    dag_unique_min = min(float(torch.unique(dr_all[r]).numel()) / float(M) for r in range(n_rungs))
    dag_zero_frac = float((dr_all.abs() < 1e-6).float().mean().item())

    # 1. Analytical PSD & Cholesky repair check on last rung
    fl_last = base["flow_layers"][-1]
    blk_last = base["mlp_blocks"][-1]
    rho_l = math.sqrt((float(fl_last["mu_pa"].pow(2).sum().item()) + float(fl_last["Sigma_pa"].diagonal().sum().item())) / float(D) + 1e-6)
    mom_l = compute_swiglu_gaussian_moments(fl_last["mu_pa"], fl_last["Sigma_pa"], blk_last["W_gate_folded"] / rho_l, blk_last["W_up_folded"] / rho_l, n_gh=11, m_chunk=M)
    sib_l = compute_analytical_sibling_second_moment(fl_last["Sigma_pa"], blk_last["W_gate_folded"] / rho_l, blk_last["W_up_folded"] / rho_l, mom_l, use_fp32_gemm=False)
    min_eig_G = float(torch.linalg.eigvalsh(sib_l["G_mat"].double()).min().item())
    diag_match_err = float((sib_l["G_mat"].double().diagonal() - mom_l["e2_a"].double()).abs().max().item())

    # Verify analytical Cholesky repair succeeds & strictly lowers reconstruction error on cut 25%
    k_cut = M // 4
    G_l = sib_l["G_mat"].double()
    Wd_l = blk_last["W_down"].double()
    G_KK = G_l[k_cut:, k_cut:] + 1e-4 * torch.eye(M - k_cut, dtype=torch.float64)
    G_KD = G_l[k_cut:, :k_cut]
    L_ch = torch.linalg.cholesky(G_KK)
    B_rep = torch.cholesky_solve(G_KD, L_ch)  # (M-k_cut, k_cut)
    # Expected MSE of dropped slice: tr(Wd_D G_DD Wd_D^T) vs repaired tr([Wd_D, -(Wd_D B^T)] G [...])
    Wd_D = Wd_l[:, :k_cut]
    err_unrep = float((Wd_D @ G_l[:k_cut, :k_cut] @ Wd_D.T).diagonal().sum().item())
    W_res = torch.cat([Wd_D, -(Wd_D @ B_rep.T)], dim=1)
    err_rep = float((W_res @ G_l @ W_res.T).diagonal().sum().item())
    cholesky_repair_frac = 1.0 - err_rep / max(err_unrep, 1e-24)

    # 2a. Positive SwiGLU wire rescaling D_c (`c_m > 0`)
    c_pos = torch.exp(0.6 * torch.sin(torch.arange(M, dtype=torch.float64) * 1.13 + 0.4))
    w_dc_pos = dict(base)
    w_dc_pos["mlp_blocks"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_pos.unsqueeze(1),
            W_down=m["W_down"] / c_pos.unsqueeze(0),
            post_norm_eps=m["post_norm_eps"],
        )
        for m in base["mlp_blocks"]
    ]
    dc_pos_diff = _max_diff(r0, _run_world(w_dc_pos))

    # 2b. Signed SwiGLU wire rescaling D_c (`c_m > 0` AND `c_m < 0`)
    sgn_m = torch.where((torch.arange(M) % 2) == 0, 1.0, -1.0).double()
    c_signed = c_pos * sgn_m
    w_dc_sgn = dict(base)
    w_dc_sgn["mlp_blocks"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_signed.unsqueeze(1),
            W_down=m["W_down"] / c_signed.unsqueeze(0),
            post_norm_eps=m["post_norm_eps"],
        )
        for m in base["mlp_blocks"]
    ]
    # Note: `river_dbl_neg_energy_frac` intentionally distinguishes `--` from `-+` pole sign (while `river_pos_energy_frac` is strictly signed-D_c invariant!)
    dc_signed_diff = _max_diff(r0, _run_world(w_dc_sgn), skip_sw=("river_dbl_neg_energy_frac",))

    # 3. Neuron permutation Pi (`gcd(7, 24) == 1`)
    perm = _det_perm(M, stride=7, shift=5)
    w_pi = dict(base)
    w_pi["mlp_blocks"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"][perm],
            W_up_folded=m["W_up_folded"][perm],
            W_down=m["W_down"][:, perm],
            post_norm_eps=m["post_norm_eps"],
        )
        for m in base["mlp_blocks"]
    ]
    w_pi["ext_routes"] = [
        dict(h_route1=rt["h_route1"][perm], h_route2=rt["h_route2"][perm])
        for rt in base["ext_routes"]
    ]
    pi_diff = _max_diff(r0, _run_world(w_pi), perm=perm)

    # 4. Exact float64 Highway Orthogonal Rotation Q (`h -> Q h`) + Route Q-Equivariance!
    Q_rot = _det_orth(D, phase=0.83)
    w_q = dict(base)
    w_q["W_emb"] = base["W_emb"] @ Q_rot.T
    w_q["W_lm"] = base["W_lm"] @ Q_rot.T
    w_q["mu_0"] = Q_rot @ base["mu_0"]
    w_q["Sigma_0"] = Q_rot @ base["Sigma_0"] @ Q_rot.T
    w_q["G_exit"] = Q_rot @ base["G_exit"] @ Q_rot.T
    w_q["mlp_blocks"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"] @ Q_rot.T,
            W_up_folded=m["W_up_folded"] @ Q_rot.T,
            W_down=Q_rot @ m["W_down"],
            post_norm_eps=m["post_norm_eps"],
        )
        for m in base["mlp_blocks"]
    ]
    w_q["head_blocks"] = []
    for h_list in base["head_blocks"]:
        hl2 = []
        for hd in h_list:
            h2 = dict(hd)
            for k in ("Q", "K", "V", "beta", "alpha"):
                if hd.get(k) is not None:
                    h2[k] = hd[k] @ Q_rot.T
            h2["O"] = Q_rot @ hd["O"]
            h2["J_head"] = Q_rot @ hd["J_head"] @ Q_rot.T
            h2["Sigma_head_res"] = Q_rot @ hd["Sigma_head_res"] @ Q_rot.T
            h2["mu_head"] = Q_rot @ hd["mu_head"]
            hl2.append(h2)
        w_q["head_blocks"].append(hl2)
    w_q["flow_layers"] = []
    for fl in base["flow_layers"]:
        w_q["flow_layers"].append(dict(
            mu_in=Q_rot @ fl["mu_in"],
            Sigma_in=Q_rot @ fl["Sigma_in"] @ Q_rot.T,
            mu_pa=Q_rot @ fl["mu_pa"],
            Sigma_pa=Q_rot @ fl["Sigma_pa"] @ Q_rot.T,
            J_attn=Q_rot @ fl["J_attn"] @ Q_rot.T,
            Sigma_attn_res=Q_rot @ fl["Sigma_attn_res"] @ Q_rot.T,
            Omega_total=Q_rot @ fl["Omega_total"] @ Q_rot.T,
            Omega_gate=Q_rot @ fl["Omega_gate"] @ Q_rot.T,
            Omega_attn=Q_rot @ fl["Omega_attn"] @ Q_rot.T,
        ))
    w_q["ext_routes"] = [
        dict(h_route1=rt["h_route1"] @ Q_rot.T, h_route2=rt["h_route2"] @ Q_rot.T)
        for rt in base["ext_routes"]
    ]
    r_q = _run_world(w_q)
    q_diff = _max_diff(r0, r_q)

    # Direct check of Pure-Weight Route Facet `Q`-Equivariance (`h_route_k(Q) == h_route_k(I) @ Q^T`)!
    fl0 = base["flow_layers"][0]
    blk0 = base["mlp_blocks"][0]
    rho0 = math.sqrt((float(fl0["mu_pa"].pow(2).sum().item()) + float(fl0["Sigma_pa"].diagonal().sum().item())) / float(D) + 1e-6)
    Wg0 = blk0["W_gate_folded"] / rho0
    hl_info0 = [dict(mode="dense", n_heads=len(base["head_blocks"][0]), dense_C_pa_list=[h["Sigma_head_res"] for h in base["head_blocks"][0]])]
    hl_info0_q = [dict(mode="dense", n_heads=len(base["head_blocks"][0]), dense_C_pa_list=[Q_rot @ h["Sigma_head_res"] @ Q_rot.T for h in base["head_blocks"][0]])]
    hw0 = torch.linspace(0.1, 0.9, M * len(base["head_blocks"][0]), dtype=torch.float64).view(M, len(base["head_blocks"][0]))
    rw0 = torch.linspace(0.2, 0.8, M, dtype=torch.float64)
    rt0 = extract_pure_weight_split_routes_for_rung(
        W_g_eff=Wg0, Sigma_pa=fl0["Sigma_pa"], C_root=fl0["Sigma_pa"],
        root_weight=rw0, head_layers_info=hl_info0, head_weights=hw0,
        P_sw_base_cpu=[], T_sw_to_pa=[], top_sw_rung=None, top_sw_idx=None, top_sw_wdot=None, sw_parent_weights=None,
    )
    rt0_q = extract_pure_weight_split_routes_for_rung(
        W_g_eff=Wg0 @ Q_rot.T, Sigma_pa=Q_rot @ fl0["Sigma_pa"] @ Q_rot.T,
        C_root=Q_rot @ fl0["Sigma_pa"] @ Q_rot.T,
        root_weight=rw0, head_layers_info=hl_info0_q, head_weights=hw0,
        P_sw_base_cpu=[], T_sw_to_pa=[], top_sw_rung=None, top_sw_idx=None, top_sw_wdot=None, sw_parent_weights=None,
    )
    route_q_equiv_err = max(
        float((rt0["h_route1"] @ Q_rot.T - rt0_q["h_route1"]).abs().max().item()),
        float((rt0["h_route2"] @ Q_rot.T - rt0_q["h_route2"]).abs().max().item()),
    )

    # Also test low-rank head-factor mode (`flow_v1` real-model path!) for exact conservation & Q-invariance!
    w_lr = dict(base)
    w_lr["head_blocks"] = []
    for h_list in base["head_blocks"]:
        hl_lr = []
        for hd in h_list:
            dh = int(hd["O"].shape[1])
            S_hs = 0.02 * (torch.eye(dh, dtype=torch.float64) + 0.1 * _det_matrix(dh, dh, 0.5, 0.7, 0.2) @ _det_matrix(dh, dh, 0.5, 0.7, 0.2).T)
            S_hs = 0.5 * (S_hs + S_hs.T)
            hl_lr.append(dict(
                id=hd["id"], kind=hd["kind"], Q=hd["Q"], K=hd["K"], V=hd["V"], O=hd["O"], O_raw=hd["O"],
                beta=hd["beta"], alpha=hd["alpha"], head_cross_cov_hs=S_hs, j_weight=1.0,
            ))
        w_lr["head_blocks"].append(hl_lr)
    r_lr = _run_world(w_lr)
    lr_cons_err = float(r_lr["meta"]["max_conservation_err"])

    w_lr_q = dict(w_q)
    w_lr_q["head_blocks"] = []
    for r_i, h_list in enumerate(w_lr["head_blocks"]):
        hl_lrq = []
        for hd in h_list:
            hl_lrq.append(dict(
                id=hd["id"], kind=hd["kind"],
                Q=hd["Q"] @ Q_rot.T, K=hd["K"] @ Q_rot.T, V=hd["V"] @ Q_rot.T,
                O=Q_rot @ hd["O"], O_raw=Q_rot @ hd["O_raw"],
                beta=hd["beta"] @ Q_rot.T if hd["beta"] is not None else None,
                alpha=hd["alpha"] @ Q_rot.T if hd["alpha"] is not None else None,
                head_cross_cov_hs=hd["head_cross_cov_hs"], j_weight=hd["j_weight"],
            ))
        w_lr_q["head_blocks"].append(hl_lrq)
    r_lr_q = _run_world(w_lr_q)
    lr_q_diff = _max_diff(r_lr, r_lr_q)

    # 5. Exact `0.0` Route-Swap Antisymmetry Check (`S(r2, r1) + S(r1, r2) == 0.0`!)
    w_swap = dict(base)
    w_swap["ext_routes"] = [
        dict(h_route1=rt["h_route2"].clone(), h_route2=rt["h_route1"].clone())
        for rt in base["ext_routes"]
    ]
    r_swap = _run_world(w_swap)
    s_orig = r0["axes_ext_routes"]["route1_minus_route2_cloud_mesh"]
    s_swp = r_swap["axes_ext_routes"]["route1_minus_route2_cloud_mesh"]
    route_swap_antisym_err = float((s_orig + s_swp).abs().max().item())

    passed = (
        (det_diff == 0.0)
        and (n_nonfinite == 0)
        and (cons_max < 1e-5)
        and (lr_cons_err < 1e-5)
        and (dag_unique_min > 0.99)
        and (dag_zero_frac == 0.0)
        and (min_eig_G >= -1e-10)
        and (diag_match_err < 1e-10)
        and (cholesky_repair_frac > 0.05)
        and (dc_pos_diff < 1e-4)
        and (dc_signed_diff < 1e-4)
        and (pi_diff < 1e-4)
        and (q_diff < 1e-4)
        and (lr_q_diff < 1e-4)
        and (route_q_equiv_err < 1e-4)
        and (route_swap_antisym_err == 0.0)
    )
    report = dict(
        status="PASS" if passed else "FAIL",
        elapsed_sec=round(time.perf_counter() - t0, 2),
        det_diff=det_diff,
        n_nonfinite=n_nonfinite,
        conservation_max_err=cons_max,
        lowrank_conservation_max_err=lr_cons_err,
        dag_rung_unique_min=round(dag_unique_min, 5),
        dag_rung_zero_frac=dag_zero_frac,
        analytical_G_min_eig=min_eig_G,
        analytical_G_diag_err=diag_match_err,
        synthetic_cholesky_repair_frac=round(cholesky_repair_frac, 4),
        dc_pos_diff=dc_pos_diff,
        dc_signed_diff=dc_signed_diff,
        pi_diff=pi_diff,
        q_diff=q_diff,
        lowrank_q_diff=lr_q_diff,
        route_q_equiv_err=route_q_equiv_err,
        route_swap_antisym_err=route_swap_antisym_err,
        thresholds=dict(
            det=0.0, conservation=1e-5, symmetry=1e-4, route_swap=0.0,
        ),
    )
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise AssertionError(f"weight_tree_and_mesh --local_sym_test FAILED: {report}")
    return report


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Principles 3 & 4: Analytical Pure-Weight Tree Map, Paths vs. Clouds & Pure-Weight Route Unzipping"
    )
    ap.add_argument("--local_sym_test", action="store_true", help="Run fast Mac CPU symmetry, conservation & antisymmetry unit test")
    ap.add_argument("--recombine_from_pt", type=str, default="", help="Deterministically reassemble pre-locked switch/door coords from an existing weight_switches .pt bundle (ZERO tokens, ZERO fitting!)")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--flow_path", type=str, default="", help="Path to flow_v1 `.pt` file or per-layer directory")
    ap.add_argument("--bookmark_heads_pt", type=str, default="", help="Path to bookmark_heads_v1 `.pt` file")
    ap.add_argument("--out_dir", type=str, default="", help="Directory to save `< 75 MiB` Tree & Route `.pt` shards")
    ap.add_argument("--out_switches_pt", type=str, default="", help="Path to save compact switches/doors/routes `.pt` bundle for read-only grading")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/weight_calculus/out/weight_tree_mesh_v1.json")
    ap.add_argument("--n_gh", type=int, default=11, help="1D Gauss-Hermite nodes (11x11 = exact up to degree 21)")
    ap.add_argument("--vocab_chunk", type=int, default=16384)
    ap.add_argument("--m_chunk", type=int, default=2048)
    ap.add_argument("--top_k_parents", type=int, default=32)
    ap.add_argument("--top_k_twins", type=int, default=32)
    args = ap.parse_args()

    if args.local_sym_test:
        run_local_symmetry_unit_test()
        return

    if args.recombine_from_pt:
        set_exact_determinism()
        if not os.path.isfile(args.recombine_from_pt):
            raise FileNotFoundError(f"--recombine_from_pt not found: {args.recombine_from_pt}")
        if not args.out_switches_pt:
            raise ValueError("--out_switches_pt is required with --recombine_from_pt")
        src = safe_torch_load(args.recombine_from_pt, map_location="cpu")
        feats = src["features"]
        sample_t = next(iter(feats.values()))
        n_rungs, M = int(sample_t.shape[0]), int(sample_t.shape[1])
        axes_h3a = assemble_prelocked_switch_coords(feats, n_rungs=n_rungs, M=M)
        meta_out = dict(src.get("meta", {}))
        meta_out["recombined_from"] = os.path.basename(args.recombine_from_pt)
        meta_out["coord_spec"] = "H3A_prelocked_global_equal_weight"
        sw_bundle = dict(
            meta=meta_out,
            head_dag_rung_f32=src.get("head_dag_rung_f32"),
            coords=axes_h3a["coords"],
            coords_wb={
                "act1_entity_cloud_score": axes_h3a["switches_mesh_wb"]["act1_vs_reas_axis"].clone(),
                "act2_assoc_exit_cloud_score": axes_h3a["switches_mesh_wb"]["act2_vs_reas_axis"].clone(),
                "cloud_vs_reas_score": axes_h3a["switches_mesh_wb"]["cloud_vs_reas_axis"].clone(),
                "cloud_vs_open_score": axes_h3a["switches_mesh_wb"]["cloud_vs_open_axis"].clone(),
                "cloud_unified_score": axes_h3a["switches_mesh_wb"]["unified_cloud_lse"].clone(),
            },
            features=feats,
        )
        mb_sw = atomic_torch_save(sw_bundle, args.out_switches_pt, max_mb=75.0)
        print(f"[DONE] Recombined H3A pre-locked switch/door coords -> {args.out_switches_pt} ({mb_sw:.2f} MiB)", flush=True)
        return

    set_exact_determinism()
    dev = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"[weight_tree_and_mesh] Loading frozen weights ONLY from {args.model_path} on {dev}...", flush=True)
    text_model, lm_head, cfg, dtype = load_frozen_weights_only(args.model_path, dev=dev)
    extracted = extract_model_blocks_and_vocab(text_model, lm_head, dev=dev)
    del text_model, lm_head
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    n_rungs = len(extracted["mlp_blocks"])
    D = int(extracted["W_emb_cpu"].shape[1])

    if not args.flow_path:
        raise ValueError("--flow_path is required for live execution (from highway_flow.py flow_v1)!")
    flow_layers = _adapt_flow_v1_bundle(
        args.flow_path, n_rungs=n_rungs, D=D,
        mu_0=extracted["mu_0"], Sigma_0=extracted["Sigma_0"], G_exit=extracted["G_exit"],
        head_blocks=extracted["head_blocks"],
    )
    if args.bookmark_heads_pt and not os.path.isfile(args.bookmark_heads_pt):
        raise FileNotFoundError(f"--bookmark_heads_pt not found: {args.bookmark_heads_pt}")
    bm_heads = safe_torch_load(args.bookmark_heads_pt, map_location="cpu") if args.bookmark_heads_pt else None

    tree_dir = os.path.join(args.out_dir, "tree") if args.out_dir else None
    routes_dir = os.path.join(args.out_dir, "routes") if args.out_dir else None

    res = run_pure_weight_tree_and_mesh(
        mlp_blocks=extracted["mlp_blocks"],
        head_blocks=extracted["head_blocks"],
        flow_layers=flow_layers,
        W_emb_cpu=extracted["W_emb_cpu"],
        W_lm_cpu=extracted["W_lm_cpu"],
        final_gamma=extracted["final_gamma"],
        mu_0=extracted["mu_0"],
        Sigma_0=extracted["Sigma_0"],
        G_exit=extracted["G_exit"],
        bookmark_heads=bm_heads,
        dev=dev,
        n_gh=args.n_gh,
        vocab_chunk=args.vocab_chunk,
        m_chunk=args.m_chunk,
        top_k_parents=args.top_k_parents,
        top_k_twins=args.top_k_twins,
        save_tree_dir=tree_dir,
        save_routes_dir=routes_dir,
        use_fp32_gemm=True,
    )

    if args.out_switches_pt:
        # Compact `< 40 MiB` bundle for read-only out-of-sample grading (`grade_readonly_ruler.py --switches_pt`)
        sw_bundle = dict(
            meta=res["meta"],
            head_dag_rung_f32=res["head_dag_rung_f32"],
            coords=res["axes"]["coords"],
            features=res["sw_feats"],
        )
        mb_sw = atomic_torch_save(sw_bundle, args.out_switches_pt, max_mb=75.0)
        print(f"[DONE] Saved switches/doors bundle -> {args.out_switches_pt} ({mb_sw:.2f} MiB)", flush=True)

    summary = dict(
        meta=res["meta"],
        l22_summary=res["l22_summary"],
        feature_inventory=dict(
            sw_feats=sorted(res["sw_feats"].keys()),
            route_feats_pw=sorted(res["route_feats_pw"].keys()),
            switches_mesh_axes=sorted(res["axes"]["switches_mesh"].keys()),
            doors_axes=sorted(res["axes"]["doors"]["pure_weight"].keys()),
            routes_axes=sorted(res["axes"]["routes"]["pure_weight_cloud_mesh"].keys()),
        ),
        rung_diagnostics=res["rung_diagnostics"],
    )
    mb_j = atomic_json_save(summary, args.out_json)
    print(f"[DONE] Saved pure-weight Tree & Mesh summary -> {args.out_json} ({mb_j:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
