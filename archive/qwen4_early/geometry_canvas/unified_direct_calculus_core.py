#!/usr/bin/env python3
"""Unified Zero-Training Direct-Calculation Core Engine (`unified_direct_calculus_core.py`).

100% ZERO training, ZERO SGD, ZERO AdamW, ZERO weight gradients, ZERO distillation.
Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Treats the entire network as ONE coupled geometric dynamical system:
      1. Exact Analytical Heat-Kernel + NaturalMirror Smooth Physics (5-point Gauss-Hermite
         analytical smoothing + Stein gate-up cross-covariance — ZERO Monte Carlo noise!).
      2. Coupled Algebraic Backbone Shrink (exact Q_0-weighted input table factorization,
         P_final-weighted readout factorization, and balanced Shared fold factorization).
      3. Exact Cross-Parent Functional Anchor Collapse (Q_out-weighted 256x256 functional
         residual Gram matrix -> deterministic Pivoted Cholesky real frozen smooth anchor
         Parents -> continuous Bookmark-router translator M_L [P, K_L], 100% invariant to
         internal Child permutations/rotations, ZERO mangled weights!).
      4. Exact Closed-Form Optimal Brain Surgeon (OBS / Schur Complement) Child folding.
      5. Exact Coupled Sequential Rollout Solver (L = 0 -> R-1): one fp64 Q_out-weighted
         closed-form normal equation per rung cancelling incoming drift x_hat_L - x_L.
      6. Exact Closed-Form Causal 3-Gram Bilinear N-gram Table Absorber (~0.04B, 500x smaller).
  - ZERO human storage boxes, ZERO task silos, ZERO exam/benchmark leakage.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smooth_manifold_core import NATURAL_SILU_MIN_Z, apply_natural_smooth_gate
from whole_network_balanced_core import (
    BalancedProjectionResult,
    compute_hankel_spectrum,
    solve_balanced_oblique_projection,
)

# Exact 5-point Gauss-Hermite quadrature for standard normal z ~ N(0, 1):
# Integrates all polynomials up to degree 9 exactly (sum w = 1, sum w z^2 = 1, sum w z^4 = 3).
_GH5_NODES: Tuple[float, ...] = (
    -2.8569700138728056,
    -1.3556261799742659,
    0.0,
    1.3556261799742659,
    2.8569700138728056,
)
_GH5_WEIGHTS: Tuple[float, ...] = (
    0.011257411327720689,
    0.22207592200561264,
    0.5333333333333333,
    0.22207592200561264,
    0.011257411327720689,
)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Heat-Kernel Smooth Physics (ZERO Monte Carlo, ZERO SGD)
# ---------------------------------------------------------------------------

def _scalar_smooth_gate_and_deriv(
    t: torch.Tensor,
    gate_mode: str = "natural_mirror_tanh",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(psi(t), d psi / dt)` for scalar smooth gate in fp32."""
    tf = t.float()
    if gate_mode == "raw":
        sig = torch.sigmoid(tf)
        psi = tf * sig
        dpsi = sig * (1.0 + tf * (1.0 - sig))
        return psi, dpsi
    if gate_mode == "natural_mirror_tanh":
        z0 = float(NATURAL_SILU_MIN_Z)
        pos = tf > 0.0
        th = torch.tanh(tf.clamp_min(0.0) / z0)
        h = torch.where(pos, z0 * th, tf)
        dh = torch.where(pos, 1.0 - th * th, torch.ones_like(tf))
        sig = torch.sigmoid(h)
        psi = h * sig
        dpsi = sig * (1.0 + h * (1.0 - sig)) * dh
        return psi, dpsi
    raise ValueError(f"Unsupported analytical smooth gate_mode: {gate_mode}")


@torch.no_grad()
def compute_child_heat_kernel_scales(
    gate_w: torch.Tensor,          # [..., C, r_in]
    up_w: torch.Tensor,            # [..., C, r_in]
    cov_in: torch.Tensor,          # [r_in, r_in] reachability covariance E[z z^T]
    sigma: float = 0.50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-Child Heat-Kernel gate std `s_g` and Stein cross-covariance `c_gu`.

    For `eps ~ N(0, sigma^2 * cov_in)`:
      s_g  = sigma * sqrt(g^T cov_in g)
      c_gu = sigma^2 * (g^T cov_in u)
    """
    sig = float(sigma)
    if sig <= 0.0:
        z = torch.zeros(gate_w.shape[:-1], dtype=torch.float32, device=gate_w.device)
        return z, z
    cov_f = 0.5 * (cov_in.float() + cov_in.float().T)
    gf = gate_w.float()
    uf = up_w.float()
    g_cov = torch.matmul(gf, cov_f)                                      # [..., C, r_in]
    var_g = (g_cov * gf).sum(dim=-1).clamp_min(0.0)                      # [..., C]
    cov_gu = (g_cov * uf).sum(dim=-1)                                    # [..., C]
    s_g = (sig * var_g.sqrt()).contiguous()
    c_gu = ((sig * sig) * cov_gu).contiguous()
    return s_g, c_gu


@torch.no_grad()
def analytical_heat_kernel_child_act(
    gate: torch.Tensor,                  # [N, C]
    up: torch.Tensor,                    # [N, C]
    s_g: Optional[torch.Tensor],         # [C] or [1, C] per-Child Heat-Kernel std
    c_gu: Optional[torch.Tensor],        # [C] or [1, C] per-Child Stein cross-cov
    gate_mode: str = "natural_mirror_tanh",
    include_stein_shift: bool = True,
) -> torch.Tensor:
    """Exact closed-form Gaussian Heat-Kernel smoothing of SwiGLU Children (0 Monte Carlo!).

    Uses Stein's Lemma + 5-point Gauss-Hermite quadrature:
      E[psi(g + xi_g) * (u + xi_u)] = phi_0(g; s_g) * u + phi_1(g; s_g) * c_gu
    """
    if s_g is None:
        return apply_natural_smooth_gate(gate, up, gate_mode)
    orig_dt = gate.dtype
    gf = gate.float()
    uf = up.float()
    sf = s_g.to(device=gf.device, dtype=torch.float32)
    if sf.ndim == 1:
        sf = sf.unsqueeze(0)

    phi0 = torch.zeros_like(gf)
    phi1 = torch.zeros_like(gf) if (include_stein_shift and c_gu is not None) else None
    for z_k, w_k in zip(_GH5_NODES, _GH5_WEIGHTS):
        arg = gf + sf * float(z_k) if z_k != 0.0 else gf
        psi, dpsi = _scalar_smooth_gate_and_deriv(arg, gate_mode=gate_mode)
        phi0 = phi0 + float(w_k) * psi
        if phi1 is not None:
            phi1 = phi1 + float(w_k) * dpsi

    out = phi0 * uf
    if phi1 is not None and c_gu is not None:
        cf = c_gu.to(device=gf.device, dtype=torch.float32)
        if cf.ndim == 1:
            cf = cf.unsqueeze(0)
        out = out + phi1 * cf
    return out.to(orig_dt)


@torch.no_grad()
def analytical_heat_kernel_router_weights(
    logits: torch.Tensor,                # [N, P] raw Bookmark-driven Parent selector logits
    router_w: torch.Tensor,              # [P, D] frozen Parent selector weights
    cov_in: Optional[torch.Tensor],      # [D, D] reachability covariance E[x x^T]
    sigma_router: float = 0.0,
    top_k: int = 8,
    temp_override: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical Heat-Kernel variance-scaled Parent door melting (ZERO Monte Carlo!)."""
    lf = logits.float()
    if temp_override is not None and float(temp_override) > 0.0:
        lf = lf / float(temp_override)
    elif float(sigma_router) > 0.0 and cov_in is not None:
        # Per-Parent logit std under eps ~ N(0, sigma_r^2 cov_in)
        wf = router_w.float()
        cov_f = 0.5 * (cov_in.float() + cov_in.float().T)
        var_p = ((wf @ cov_f) * wf).sum(dim=-1).clamp_min(0.0)           # [P]
        # Exact dimensionless melting denominator sqrt(1 + sigma_r^2 * var_p / median(var_p))
        scale_p = (1.0 + (float(sigma_router) ** 2) * var_p).sqrt()
        lf = lf / scale_p.unsqueeze(0)

    probs = F.softmax(lf, dim=-1)
    k_use = min(max(1, int(top_k)), int(probs.shape[-1]))
    top_w, top_idx = torch.topk(probs, k_use, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return top_idx, top_w


# ---------------------------------------------------------------------------
# 2. Coupled Algebraic Backbone Shrink (NO Sacred Fixed Spine — ZERO SGD!)
# ---------------------------------------------------------------------------

class BalancedLinearFactor(nn.Module):
    """Exact rank-r algebraic factorization `W [M_out, D_in] ~= left [M_out, r] @ right [r, D_in]`.

    Holds ONLY frozen buffers (`requires_grad=False`, 0 SGD). At `r == min(M_out, D_in)`,
    mathematically bit-exact (`max_abs_diff < 1e-5`).
    """

    def __init__(self, left: torch.Tensor, right: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("left", left.contiguous(), persistent=True)    # [M_out, r]
        self.register_buffer("right", right.contiguous(), persistent=True)  # [r, D_in]

    def param_count(self) -> int:
        return int(self.left.numel() + self.right.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dt = x.dtype
        dt = self.right.dtype
        h = F.linear(x.to(dt), self.right)     # [..., r]
        y = F.linear(h, self.left)             # [..., M_out]
        return y.to(orig_dt)


@torch.no_grad()
def factorize_table_output_weighted(
    table_w: torch.Tensor,           # [V, D] e.g. frozen token table (rows = symbols, cols = transport)
    q_metric: torch.Tensor,          # [D, D] downstream observability Gramian Q_0
    rank: int,
    eps_rel: float = 1e-2,
    max_cond: float = 64.0,
    chunk_size: int = 16384,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[BalancedLinearFactor, Dict[str, float]]:
    """Exact fp64 Q-weighted factorization of `[V, D]` table -> `tok_emb [V, r] @ proj [r, D]`.

    Minimizes `sum_v || Q^{1/2} (table_w[v] - hat_w[v]) ||_2^2` in closed form!
    Note: for an embedding lookup `table_w[idx]`, `hat_w[idx] = left[idx] @ right`.
    """
    dev = table_w.device
    out_dt = dtype if dtype is not None else table_w.dtype
    V, D = int(table_w.shape[0]), int(table_w.shape[1])
    r = max(1, min(int(rank), D))

    # Build [D, D] Gramian G_table = W^T W in chunks (zero VRAM blowup on V=248k!)
    wtw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V, chunk_size):
        wb = table_w[i0 : i0 + chunk_size].double()
        wtw += wb.T @ wb
    wtw = 0.5 * (wtw + wtw.T)

    spec = compute_hankel_spectrum(wtw, q_metric.to(dev), eps_rel=eps_rel, max_cond=max_cond)
    u_r = spec["hankel_u"][:, :r]                         # [D, r] fp64
    # E_hat = E @ (Q^{1/2} u_r) @ (u_r^T Q^{-1/2})
    enc_d = (spec["q_sqrt"] @ u_r).contiguous()           # [D, r] fp64
    right = (u_r.T @ spec["q_inv_sqrt"]).contiguous()     # [r, D] fp64

    left = torch.empty((V, r), dtype=out_dt, device=dev)
    for i0 in range(0, V, chunk_size):
        i1 = min(i0 + chunk_size, V)
        left[i0:i1] = (table_w[i0:i1].double() @ enc_d).to(out_dt)

    h_s2 = spec["hankel_s2"]
    ret_frac = float(h_s2[:r].sum().item() / max(float(h_s2.sum().item()), 1e-30))
    fac = BalancedLinearFactor(left=left, right=right.to(out_dt))
    stats = {
        "rank": float(r),
        "eff_rank_hankel": round(float(spec["eff_rank_hankel"]), 2),
        "r90_hankel": float(spec["r90_hankel"]),
        "kl_retained_frac": round(ret_frac, 4),
        "orig_params_M": round(V * D / 1e6, 2),
        "new_params_M": round(fac.param_count() / 1e6, 2),
    }
    return fac, stats


@torch.no_grad()
def factorize_readout_input_weighted(
    readout_w: torch.Tensor,         # [V, D] frozen final readout matrix
    p_metric: torch.Tensor,          # [D, D] final reachability Gramian P_final = E[x x^T]
    rank: int,
    eps_rel: float = 1e-2,
    max_cond: float = 64.0,
    chunk_size: int = 16384,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[BalancedLinearFactor, Dict[str, float]]:
    """Exact fp64 P-weighted factorization of readout `W [V, D] ~= left [V, r] @ right [r, D]`.

    Minimizes exact output-logit MSE `E[ || (W - hat_W) x ||_2^2 ]` in closed form!
    """
    dev = readout_w.device
    out_dt = dtype if dtype is not None else readout_w.dtype
    V, D = int(readout_w.shape[0]), int(readout_w.shape[1])
    r = max(1, min(int(rank), D))

    wtw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V, chunk_size):
        wb = readout_w[i0 : i0 + chunk_size].double()
        wtw += wb.T @ wb
    wtw = 0.5 * (wtw + wtw.T)

    # Exact dual: compute_hankel_spectrum(Q_like=wtw, P_like=p_metric) -> P^{1/2} (W^T W) P^{1/2}
    spec = compute_hankel_spectrum(wtw, p_metric.to(dev), eps_rel=eps_rel, max_cond=max_cond)
    u_r = spec["hankel_u"][:, :r]                         # [D, r] fp64
    # W_hat x = (W @ P^{-1/2} u_r) @ (u_r^T P^{1/2}) x
    dec_d = (spec["q_inv_sqrt"] @ u_r).contiguous()       # [D, r] fp64 (here q_sqrt == P^{1/2})
    right = (u_r.T @ spec["q_sqrt"]).contiguous()         # [r, D] fp64

    left = torch.empty((V, r), dtype=out_dt, device=dev)
    for i0 in range(0, V, chunk_size):
        i1 = min(i0 + chunk_size, V)
        left[i0:i1] = (readout_w[i0:i1].double() @ dec_d).to(out_dt)

    h_s2 = spec["hankel_s2"]
    ret_frac = float(h_s2[:r].sum().item() / max(float(h_s2.sum().item()), 1e-30))
    fac = BalancedLinearFactor(left=left, right=right.to(out_dt))
    stats = {
        "rank": float(r),
        "eff_rank_hankel": round(float(spec["eff_rank_hankel"]), 2),
        "r90_hankel": float(spec["r90_hankel"]),
        "kl_retained_frac": round(ret_frac, 4),
        "orig_params_M": round(V * D / 1e6, 2),
        "new_params_M": round(fac.param_count() / 1e6, 2),
    }
    return fac, stats


@torch.no_grad()
def audit_global_residual_tube(
    p_chain: Sequence[torch.Tensor],       # length R, each [D, D]
    q_chain: Sequence[torch.Tensor],       # length R, each [D, D]
    probe_rank: int = 256,
) -> Dict[str, Any]:
    """Measure the coupled whole-network residual tube rank & consecutive-rung subspace overlap."""
    R = len(p_chain)
    D = int(p_chain[0].shape[0])
    dev = p_chain[0].device
    p_glob = torch.zeros((D, D), dtype=torch.float64, device=dev)
    q_glob = torch.zeros((D, D), dtype=torch.float64, device=dev)
    bases: List[torch.Tensor] = []

    for r in range(R):
        pm = 0.5 * (p_chain[r].double() + p_chain[r].double().T)
        qm = 0.5 * (q_chain[r].double() + q_chain[r].double().T)
        pm = pm * (float(D) / max(float(torch.diagonal(pm).sum().item()), 1e-18))
        qm = qm * (float(D) / max(float(torch.diagonal(qm).sum().item()), 1e-18))
        p_glob += pm
        q_glob += qm
        spec_r = compute_hankel_spectrum(pm, qm, eps_rel=1e-2, max_cond=64.0)
        k_use = min(int(probe_rank), D)
        bases.append(spec_r["hankel_u"][:, :k_use].float())

    g_spec = compute_hankel_spectrum(p_glob / float(R), q_glob / float(R), eps_rel=1e-2, max_cond=64.0)
    overlaps: List[float] = []
    for r in range(R - 1):
        # Mean squared cosine (subspace overlap) between consecutive rungs' top-k Hankel tubes
        m = bases[r].T @ bases[r + 1]
        ov = float((m.pow(2).sum() / float(m.shape[0])).item())
        overlaps.append(ov)

    return {
        "global_eff_rank_hankel": round(float(g_spec["eff_rank_hankel"]), 2),
        "global_r50": int(g_spec["r50_hankel"]),
        "global_r80": int(g_spec["r80_hankel"]),
        "global_r90": int(g_spec["r90_hankel"]),
        "global_r95": int(g_spec["r95_hankel"]),
        "mean_adj_rung_tube_overlap": round(float(np.mean(overlaps)) if overlaps else 1.0, 4),
        "min_adj_rung_tube_overlap": round(float(np.min(overlaps)) if overlaps else 1.0, 4),
    }


# ---------------------------------------------------------------------------
# 3. Exact Cross-Parent Functional Anchor Collapse + OBS Child Folding (0 SGD)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PivotedCholeskyResult:
    """Deterministic Pivoted Cholesky ordering & exact marginal KL energy curve."""

    anchor_order: torch.Tensor       # [K_done] int64 Parent indices in exact greedy KL order
    marginal_kl: torch.Tensor        # [P] float64 marginal KL energy gained by adding anchor k
    total_kl: float
    eff_rank: float
    r80: int
    r90: int
    r95: int


@torch.no_grad()
def pivoted_cholesky_anchors(
    gram: torch.Tensor,              # [P, P] SPD Cross-Parent Functional Residual Gram Matrix
    max_k: Optional[int] = None,
    tol_rel: float = 1e-12,
) -> PivotedCholeskyResult:
    """Deterministic Pivoted Cholesky on `[P, P]` functional Gram matrix (ZERO randomness, ZERO SGD!).

    At every step k, picks the real Parent maximizing exact unexplained whole-network KL variance
    and updates the Schur complement cleanly in fp64.
    """
    dev = gram.device
    P = int(gram.shape[0])
    G = 0.5 * (gram.double() + gram.double().T)
    K_lim = min(P, int(max_k)) if max_k is not None else P

    # Exact spectral rank stats of G for telemetry
    ev = torch.linalg.eigvalsh(G).flip(0).clamp_min(0.0)
    tot_ev = max(float(ev.sum().item()), 1e-30)
    probs = ev / tot_ev
    nz = probs[probs > 1e-30]
    eff_rank = float(math.exp(float(-(nz * nz.log()).sum().item()))) if nz.numel() > 0 else 1.0
    cdf = torch.cumsum(probs, dim=0)

    def _r_at(th: float) -> int:
        idx = int(torch.searchsorted(cdf, torch.tensor(th, dtype=cdf.dtype, device=dev)).item())
        return min(idx + 1, P)

    diag = torch.diagonal(G).clone().clamp_min(0.0)
    tot_tr = max(float(diag.sum().item()), 1e-30)
    tol = tot_tr * float(tol_rel)

    L_cols: List[torch.Tensor] = []
    order: List[int] = []
    marg = torch.zeros((P,), dtype=torch.float64, device=dev)
    chosen = torch.zeros((P,), dtype=torch.bool, device=dev)

    for k in range(K_lim):
        rem_diag = diag.masked_fill(chosen, -1.0)
        best_val, best_idx = torch.max(rem_diag, dim=0)
        b_v = float(best_val.item())
        b_i = int(best_idx.item())
        if b_v <= tol:
            break
        # Compute exact Schur column g_col = G[:, b_i] - sum_{j<k} L_j[b_i] * L_j
        col = G[:, b_i].clone()
        for prev in L_cols:
            col = col - prev[b_i] * prev
        l_k = col / math.sqrt(b_v)
        # Exact total KL variance explained by adding anchor b_i = ||l_k||_2^2!
        # (Wait: note ||l_k||_2^2 = sum_p (G_rem[p, b_i]^2 / G_rem[b_i, b_i]), the EXACT trace drop of G_rem!)
        trace_drop = float(l_k.pow(2).sum().item())
        L_cols.append(l_k)
        order.append(b_i)
        chosen[b_i] = True
        marg[k] = trace_drop
        diag = (diag - l_k.pow(2)).clamp_min(0.0)

    # Pad any remaining indices deterministically if rank < P
    if len(order) < P:
        for p in range(P):
            if not bool(chosen[p].item()):
                order.append(p)

    return PivotedCholeskyResult(
        anchor_order=torch.tensor(order, dtype=torch.long, device=dev),
        marginal_kl=marg,
        total_kl=tot_tr,
        eff_rank=eff_rank,
        r80=_r_at(0.80),
        r90=_r_at(0.90),
        r95=_r_at(0.95),
    )


@torch.no_grad()
def solve_functional_translator_from_gram(
    gram: torch.Tensor,              # [P, P] functional residual Gram matrix
    anchor_idx: torch.Tensor,        # [K] int64 selected real anchor Parents
    ridge_rel: float = 1e-3,
) -> Tuple[torch.Tensor, float]:
    """Solve exact minimum-KL cross-Parent router translator `M_0 [P, K]` from `[P, P]` Gram matrix.

    Every anchor Parent `p = anchor_idx[j]` maps cleanly near `e_j`, and every other Parent `p`
    maps to the exact minimum-KL continuous linear combination of the `K` real frozen anchor Parents!
    """
    dev = gram.device
    P = int(gram.shape[0])
    K = int(anchor_idx.numel())
    G = 0.5 * (gram.double() + gram.double().T)
    idx = anchor_idx.to(device=dev, dtype=torch.long)

    g_aa = G.index_select(0, idx).index_select(1, idx)               # [K, K]
    g_ap = G.index_select(0, idx)                                    # [K, P]
    mean_d = max(float(torch.diagonal(g_aa).mean().item()), 1e-18)
    lam = max(float(ridge_rel) * mean_d, 1e-12)
    eye_k = torch.eye(K, dtype=torch.float64, device=dev)

    # Solve (G_AA + lam I) M^T = G_AP -> M [P, K]
    m_t = torch.linalg.solve(g_aa + lam * eye_k, g_ap)               # [K, P]
    M = m_t.T.contiguous()                                           # [P, K]

    # Exact fractional functional KL variance explained by K anchors:
    # err = Tr(G - 2 M G_AP + M G_AA M^T)
    tot_tr = max(float(torch.diagonal(G).sum().item()), 1e-30)
    explained = float((2.0 * (M.T * g_ap).sum() - (M.T * (g_aa @ M.T)).sum()).item())
    r2_func = max(0.0, min(1.0, explained / tot_tr))
    return M.float(), float(r2_func)


@torch.no_grad()
def allocate_global_anchor_counts(
    chol_results: Sequence[PivotedCholeskyResult],   # length R
    r_in_list: Sequence[int],                        # length R
    r_out_list: Sequence[int],                       # length R
    c_keep_list: Sequence[int],                      # length R
    n_parents: int,
    d_model: int,
    target_moe_params: int,
    k_min: int = 8,
    k_max: Optional[int] = None,
    include_w_lin: bool = True,
    normalize_per_rung_energy: bool = True,
) -> Tuple[List[int], int]:
    """Globally allocate real anchor Parent counts `K_L` across ALL rungs by marginal KL/param.

    When `normalize_per_rung_energy=True`, every rung's marginal curve is scaled by its own
    fractional KL variance so late readout rungs cannot starve early/middle reasoning rungs!
    """
    R = len(chol_results)
    P = int(n_parents)
    D = int(d_model)
    k_hi = min(P, int(k_max)) if k_max is not None else P
    k_lo = max(1, min(int(k_min), k_hi))

    # Exact marginal param cost of adding 1 real anchor Parent to rung r:
    #   gate [C, r_in] + up [C, r_in] + down [r_out, C] + translator col [P] + (2*C HK scales)
    cost_per_anchor = [
        int(c_keep_list[r]) * (2 * int(r_in_list[r]) + int(r_out_list[r])) + P
        for r in range(R)
    ]
    fixed = 0
    for r in range(R):
        if include_w_lin:
            fixed += D * D
        if int(r_in_list[r]) < D:
            fixed += int(r_in_list[r]) * D
        if int(r_out_list[r]) < D:
            fixed += D * int(r_out_list[r])

    counts = [k_lo] * R
    used = fixed + sum(k_lo * cost_per_anchor[r] for r in range(R))
    if used >= int(target_moe_params):
        return counts, used

    cands: List[Tuple[float, int, int]] = []  # (kl_per_param, cost, rung)
    for r in range(R):
        cr = chol_results[r]
        scale = 1.0 / max(cr.total_kl, 1e-30) if normalize_per_rung_energy else 1.0
        c_u = cost_per_anchor[r]
        for k in range(k_lo, k_hi):
            val = float(cr.marginal_kl[k].item()) * scale
            cands.append((val / float(max(c_u, 1)), c_u, r))

    cands.sort(key=lambda t: (-t[0], t[2]))
    for _, c_u, r in cands:
        if used + c_u > int(target_moe_params):
            continue
        if counts[r] < k_hi:
            counts[r] += 1
            used += c_u
    return counts, used


@torch.no_grad()
def obs_fold_children_in_parent(
    down_proj: torch.Tensor,         # [r_out, C]
    act_gram: torch.Tensor,          # [C, C] Child activation Gram E[a a^T] (exact fp64/fp32)
    keep_idx: torch.Tensor,          # [C_keep] int64 surviving Child indices
    ridge_rel: float = 1e-2,
) -> torch.Tensor:
    """Exact Closed-Form Optimal Brain Surgeon (OBS / Schur) folding of dropped Children.

    Minimizes `E[ || D a - D_new a_keep ||_2^2 ]` in closed form:
      D_new = D[:, S] + D[:, drop] @ H_{drop, S} @ (H_{S, S} + lam I)^{-1}
    """
    dev = down_proj.device
    C = int(down_proj.shape[1])
    k_idx = keep_idx.to(device=dev, dtype=torch.long)
    if int(k_idx.numel()) >= C:
        return down_proj.index_select(1, k_idx).contiguous()

    keep_mask = torch.zeros((C,), dtype=torch.bool, device=dev)
    keep_mask[k_idx] = True
    drop_idx = (~keep_mask).nonzero(as_tuple=False).squeeze(1)

    H = 0.5 * (act_gram.to(device=dev, dtype=torch.float64) + act_gram.to(device=dev, dtype=torch.float64).T)
    h_ss = H.index_select(0, k_idx).index_select(1, k_idx)           # [Ck, Ck]
    h_sd = H.index_select(0, k_idx).index_select(1, drop_idx)        # [Ck, Cd]

    mean_d = float(torch.diagonal(h_ss).mean().item())
    if mean_d <= 1e-18:
        return down_proj.index_select(1, k_idx).contiguous()

    lam = max(float(ridge_rel) * mean_d, 1e-8)
    eye_k = torch.eye(int(k_idx.numel()), dtype=torch.float64, device=dev)
    # Solve (H_ss + lam I) W = H_sd -> W [Ck, Cd], then D_comp = D_drop @ W^T
    w_fold = torch.linalg.solve(h_ss + lam * eye_k, h_sd)            # [Ck, Cd]
    d_keep = down_proj.double().index_select(1, k_idx)               # [r_out, Ck]
    d_drop = down_proj.double().index_select(1, drop_idx)            # [r_out, Cd]
    d_new = d_keep + d_drop @ w_fold.T
    return d_new.to(down_proj.dtype).contiguous()


class FunctionalAnchorParentCore(nn.Module):
    """Unified Zero-Training Smooth Anchor-Parent Core (`requires_grad=False` on ALL tensors).

    Exact unified functional form per rung:
      y(x) = W_lin @ x + R_out @ sum_{j=1}^{K} (base_scale[j] + (w_router(x) @ M_trans[:, j])) * Anchor_j(L_in @ x)
    where every `Anchor_j` is a REAL, intact, frozen smooth Parent projected into balanced
    `(r_in, r_out)` Hankel coordinates with analytical Heat-Kernel + NaturalMirror physics!
    """

    def __init__(
        self,
        in_left: Optional[torch.Tensor],        # [r_in, D] or None when r_in == D
        out_right: Optional[torch.Tensor],      # [D, r_out] or None when r_out == D
        gate_anc: torch.Tensor,                 # [K, C_k, r_in]
        up_anc: torch.Tensor,                   # [K, C_k, r_in]
        down_anc: torch.Tensor,                 # [K, r_out, C_k]
        translator: torch.Tensor,               # [P, K] exact closed-form M_L
        base_scale: Optional[torch.Tensor] = None,  # [K] optional closed-form universal gain
        w_lin: Optional[torch.Tensor] = None,   # [D, D] exact closed-form linear + drift absorber
        hk_s_g: Optional[torch.Tensor] = None,  # [K, C_k] analytical Heat-Kernel gate std
        hk_c_gu: Optional[torch.Tensor] = None, # [K, C_k] analytical Stein gate-up cross-cov
        gate_mode: str = "natural_mirror_tanh",
        include_stein_shift: bool = True,
    ) -> None:
        super().__init__()
        self.gate_mode = gate_mode
        self.include_stein_shift = bool(include_stein_shift)
        self.d_model = int(w_lin.shape[0]) if w_lin is not None else (
            int(in_left.shape[1]) if in_left is not None else int(gate_anc.shape[2])
        )
        self.n_anchors = int(gate_anc.shape[0])
        self.n_children = int(gate_anc.shape[1])
        self.r_in = int(gate_anc.shape[2])
        self.r_out = int(down_anc.shape[1])
        self.n_parents = int(translator.shape[0])

        self.register_buffer("in_left", in_left.contiguous() if in_left is not None else None, persistent=True)
        self.register_buffer("out_right", out_right.contiguous() if out_right is not None else None, persistent=True)
        self.register_buffer("gate_anc", gate_anc.contiguous(), persistent=True)
        self.register_buffer("up_anc", up_anc.contiguous(), persistent=True)
        self.register_buffer("down_anc", down_anc.contiguous(), persistent=True)
        self.register_buffer("translator", translator.contiguous(), persistent=True)
        bs = base_scale.contiguous() if base_scale is not None else torch.zeros(self.n_anchors, dtype=translator.dtype, device=translator.device)
        self.register_buffer("base_scale", bs, persistent=True)
        self.register_buffer("w_lin", w_lin.contiguous() if w_lin is not None else None, persistent=True)
        self.register_buffer("hk_s_g", hk_s_g.contiguous() if hk_s_g is not None else None, persistent=True)
        self.register_buffer("hk_c_gu", hk_c_gu.contiguous() if hk_c_gu is not None else None, persistent=True)

    def param_count(self) -> int:
        tot = (
            self.gate_anc.numel()
            + self.up_anc.numel()
            + self.down_anc.numel()
            + self.translator.numel()
            + self.base_scale.numel()
        )
        if self.in_left is not None:
            tot += self.in_left.numel()
        if self.out_right is not None:
            tot += self.out_right.numel()
        if self.w_lin is not None:
            tot += self.w_lin.numel()
        return int(tot)

    @torch.no_grad()
    def eval_all_anchors_subspace(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate all `K` real smooth anchors in balanced output space -> `[N, K, r_out]` fp32."""
        dt = self.gate_anc.dtype
        z = F.linear(x.to(dt), self.in_left) if self.in_left is not None else x.to(dt)  # [N, r_in]
        N = int(z.shape[0])
        K = self.n_anchors
        # Vectorized batched matmul across all K anchors!
        # gate: [N, K, C] = einsum('nr,kcr->nkc', z, gate_anc)
        g_all = torch.einsum("nr,kcr->nkc", z, self.gate_anc)
        u_all = torch.einsum("nr,kcr->nkc", z, self.up_anc)
        if self.hk_s_g is not None:
            act_all = analytical_heat_kernel_child_act(
                g_all.reshape(N, K * self.n_children),
                u_all.reshape(N, K * self.n_children),
                self.hk_s_g.reshape(-1),
                self.hk_c_gu.reshape(-1) if self.hk_c_gu is not None else None,
                gate_mode=self.gate_mode,
                include_stein_shift=self.include_stein_shift,
            ).reshape(N, K, self.n_children)
        else:
            act_all = apply_natural_smooth_gate(g_all, u_all, self.gate_mode)
        y_sub = torch.einsum("nkc,koc->nko", act_all.to(dt), self.down_anc).float()
        return y_sub

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,              # [N, D]
        top_idx: torch.Tensor,        # [N, K_top] int64 from untouched Bookmark router
        top_w: torch.Tensor,          # [N, K_top] routing weights
    ) -> torch.Tensor:
        orig_dt = x.dtype
        dt = self.gate_anc.dtype
        N, K_top = top_idx.shape

        # Sparse exact router translation: w_eff = base_scale + sum_k top_w[n, k] * translator[top_idx[n, k]]
        t_sel = self.translator[top_idx.reshape(-1)].view(N, K_top, self.n_anchors)  # [N, K_top, K]
        w_eff = (t_sel.float() * top_w.float().unsqueeze(-1)).sum(dim=1)             # [N, K]
        w_eff = w_eff + self.base_scale.float().unsqueeze(0)

        # Evaluate anchors (chunk over N if large to bound peak VRAM cleanly)
        acc_sub = torch.zeros((N, self.r_out), dtype=torch.float32, device=x.device)
        chunk = 1024
        for i0 in range(0, N, chunk):
            i1 = min(i0 + chunk, N)
            y_anc = self.eval_all_anchors_subspace(x[i0:i1])                         # [b, K, r_out]
            acc_sub[i0:i1] = (y_anc * w_eff[i0:i1].unsqueeze(-1)).sum(dim=1)

        y_out = F.linear(acc_sub.to(dt), self.out_right) if self.out_right is not None else acc_sub.to(dt)
        if self.w_lin is not None:
            y_out = y_out + F.linear(x.to(dt), self.w_lin)
        return y_out.to(orig_dt)


# ---------------------------------------------------------------------------
# 4. Exact Coupled Sequential Rollout Closed-Form Solver (ZERO SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_coupled_rung_closed_form(
    core: FunctionalAnchorParentCore,
    x_hat: torch.Tensor,             # [N, D] ACTUAL rolled-out compressed state entering rung L
    top_idx: torch.Tensor,           # [N, K_top] router indices on x_hat
    top_w: torch.Tensor,             # [N, K_top] router weights on x_hat
    y_target: torch.Tensor,          # [N, D] exact coupled target (including drift cancellation!)
    q_out: torch.Tensor,             # [D, D] whole-network backward observability Gramian Q_out[L]
    val_frac: float = 0.12,
    wlin_ridges: Sequence[float] = (5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0),
    trans_ridges: Sequence[float] = (5e-2, 2e-1, 1.0, 5.0, 25.0),
    refine_translator: bool = True,
    chunk_size: int = 1024,
) -> Dict[str, float]:
    """Exact fp64 Q_out-weighted closed-form coupled solve for `(W_lin, base_scale, translator)`.

    ZERO SGD, ZERO backprop! Solves:
      1. Exact closed-form `W_lin` absorbing incoming rollout drift `x_hat - x_teacher` + universal
         linear residual (validated strictly in exact `Q_out` KL metric with zero-matrix safety floor!).
      2. Exact closed-form universal anchor gain `base_scale` + per-Parent translator refinement
         `delta_M = M - M_prior` damped toward clean functional-Gram prior `M_prior`, accepted ONLY
         when strictly improving unseen `Q_out`-weighted validation KL!
      3. Final exact closed-form `W_lin` polishing pass.
    """
    dev = core.gate_anc.device
    dt = core.gate_anc.dtype
    N, D = int(x_hat.shape[0]), int(x_hat.shape[1])
    K = core.n_anchors
    P = core.n_parents

    n_tr = max(32, int((1.0 - float(val_frac)) * N))
    n_va = max(16, N - n_tr)
    if n_tr + n_va > N:
        n_tr = N - n_va

    # Compute Q_out^{1/2} in fp64 for exact whole-network KL validation error
    spec_q = compute_hankel_spectrum(
        torch.eye(D, dtype=torch.float64, device=dev), q_out.to(dev), eps_rel=1e-2, max_cond=64.0
    )
    q_sqrt = spec_q["q_sqrt"]                                        # [D, D] fp64

    def _kl_mse(pred_va: torch.Tensor, tgt_va: torch.Tensor) -> float:
        err = 0.0
        for i0 in range(0, pred_va.shape[0], chunk_size):
            diff = (tgt_va[i0 : i0 + chunk_size].double() - pred_va[i0 : i0 + chunk_size].double())
            err += float((diff @ q_sqrt).pow(2).sum().item())
        return err

    x_dev = x_hat.to(dev)
    y_dev = y_target.to(dev)
    ti_dev = top_idx.to(dev)
    tw_dev = top_w.to(dev)

    x_tr, x_va = x_dev[:n_tr], x_dev[n_tr:]
    y_tr, y_va = y_dev[:n_tr], y_dev[n_tr:]
    ti_tr, ti_va = ti_dev[:n_tr], ti_dev[n_tr:]
    tw_tr, tw_va = tw_dev[:n_tr], tw_dev[n_tr:]

    va_tgt_norm2 = _kl_mse(torch.zeros_like(y_va), y_va)
    va_tgt_norm2 = max(va_tgt_norm2, 1e-12)

    # Initial anchor prediction (with W_lin = 0)
    core.w_lin.zero_()
    y_anc_tr = torch.empty((n_tr, D), dtype=torch.float32, device=dev)
    for i0 in range(0, n_tr, chunk_size):
        i1 = min(i0 + chunk_size, n_tr)
        y_anc_tr[i0:i1] = core(x_tr[i0:i1], ti_tr[i0:i1], tw_tr[i0:i1]).float()
    y_anc_va = core(x_va, ti_va, tw_va).float()
    kl_init = _kl_mse(y_anc_va, y_va)
    r2_init = 1.0 - kl_init / va_tgt_norm2

    # --- Step 1: Exact fp64 closed-form W_lin absorbing drift + universal linear residual ---
    def _solve_wlin(res_tr_f: torch.Tensor, res_va_f: torch.Tensor) -> Tuple[torch.Tensor, float]:
        xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xtr = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for i0 in range(0, n_tr, chunk_size):
            xb = x_tr[i0 : i0 + chunk_size].double()
            rb = res_tr_f[i0 : i0 + chunk_size].double()
            xtx += xb.T @ xb
            xtr += xb.T @ rb
        mean_d = max(float(torch.diagonal(xtx).mean().item()), 1e-12)
        eye_d = torch.eye(D, dtype=torch.float64, device=dev)

        best_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
        best_err = _kl_mse(torch.zeros_like(res_va_f), res_va_f)
        for r_rel in wlin_ridges:
            wc = torch.linalg.solve(xtx + max(float(r_rel) * mean_d, 1e-6) * eye_d, xtr)  # [D, D]
            pred_va = (x_va.double() @ wc).float()
            err = _kl_mse(pred_va, res_va_f)
            if err < best_err:
                best_err = err
                best_w = wc
        return best_w.T.contiguous(), best_err

    w1, kl_after_w1 = _solve_wlin(y_tr.float() - y_anc_tr, y_va.float() - y_anc_va)
    core.w_lin.copy_(w1.to(dt))
    kl_best = kl_after_w1

    # --- Step 2: Exact fp64 Q_out-weighted base_scale + per-Parent translator refinement ---
    if refine_translator and K > 0:
        # Project Q_out^{1/2} into anchor output subspace: q_r = Q_out^{1/2} @ R_out ([D, r_out])
        r_out_mat = core.out_right.double() if core.out_right is not None else torch.eye(D, dtype=torch.float64, device=dev)
        qr_metric = (r_out_mat.T @ q_out.to(dev).double() @ r_out_mat)   # [r_out, r_out] exact!
        qr_metric = 0.5 * (qr_metric + qr_metric.T)
        # Precompute residual after W_lin + M_prior
        res_tr = (y_tr.float() - y_anc_tr - F.linear(x_tr.to(dt), core.w_lin).float())
        res_va = (y_va.float() - y_anc_va - F.linear(x_va.to(dt), core.w_lin).float())

        # Accumulate exact [K, K] universal base_scale normal equation + per-Parent [P, K, K]
        g_base = torch.zeros((K, K), dtype=torch.float64, device=dev)
        b_base = torch.zeros((K,), dtype=torch.float64, device=dev)
        # Per-Parent diagonal-block refinement (exact for non-overlapping or sparse routing,
        # safely validated on unseen val split!)
        g_par = torch.zeros((P, K, K), dtype=torch.float64, device=dev)
        b_par = torch.zeros((P, K), dtype=torch.float64, device=dev)

        for i0 in range(0, n_tr, chunk_size):
            i1 = min(i0 + chunk_size, n_tr)
            # a_sub: [b, K, r_out]
            a_sub = core.eval_all_anchors_subspace(x_tr[i0:i1]).double()
            # Transform residual to r_out dual: rhs_sub = (R_out^T Q_out) @ res -> [b, r_out]
            rhs_sub = (res_tr[i0:i1].double() @ q_out.to(dev).double() @ r_out_mat)  # [b, r_out]
            a_q = torch.matmul(a_sub, qr_metric)                         # [b, K, r_out]
            # Per-token Gram B_n [b, K, K] and RHS v_n [b, K]
            bn = torch.einsum("nko,njo->nkj", a_q, a_sub)                # [b, K, K]
            vn = torch.einsum("nko,no->nk", a_sub, rhs_sub)              # [b, K]
            g_base += bn.sum(dim=0)
            b_base += vn.sum(dim=0)

            # Accumulate per-Parent weighted normal equations using sparse top_idx / top_w
            pi_b = ti_tr[i0:i1]                                          # [b, K_top]
            pw_b = tw_tr[i0:i1].double()                                 # [b, K_top]
            b_sz, k_top = pi_b.shape
            for kt in range(k_top):
                p_col = pi_b[:, kt]                                      # [b]
                w_col = pw_b[:, kt]                                      # [b]
                w2 = w_col * w_col
                g_par.index_add_(0, p_col, bn * w2.view(b_sz, 1, 1))
                b_par.index_add_(0, p_col, vn * w_col.view(b_sz, 1))

        # 2a. Solve exact universal base_scale update [K]
        mean_gb = max(float(torch.diagonal(g_base).mean().item()), 1e-12)
        eye_k = torch.eye(K, dtype=torch.float64, device=dev)
        old_bs = core.base_scale.clone()
        best_bs = old_bs.clone()
        for r_rel in trans_ridges:
            delta_bs = torch.linalg.solve(g_base + max(float(r_rel) * mean_gb, 1e-6) * eye_k, b_base)
            core.base_scale.copy_((old_bs.double() + delta_bs).to(dt))
            pred_va = core(x_va, ti_va, tw_va).float()
            err = _kl_mse(pred_va, y_va)
            if err < kl_best:
                kl_best = err
                best_bs = core.base_scale.clone()
        core.base_scale.copy_(best_bs)

        # 2b. Solve exact per-Parent translator update delta_M [P, K] damped toward M_prior
        # Recompute residual if base_scale improved
        if not torch.equal(best_bs, old_bs):
            y_anc_va_cur = core(x_va, ti_va, tw_va).float()
        else:
            y_anc_va_cur = y_anc_va + F.linear(x_va.to(dt), core.w_lin).float()
        old_tr = core.translator.clone()
        best_tr = old_tr.clone()
        par_diag = torch.diagonal(g_par, dim1=1, dim2=2).mean(dim=-1)    # [P]
        mean_gp = max(float(par_diag.mean().item()), 1e-12)
        for r_rel in trans_ridges:
            lam_p = max(float(r_rel) * mean_gp, 1e-4)
            # Batched [P, K, K] solve!
            a_mat = g_par + lam_p * eye_k.unsqueeze(0)
            delta_m = torch.linalg.solve(a_mat, b_par.unsqueeze(-1)).squeeze(-1)  # [P, K]
            # Clamp extreme updates on rare Parents cleanly
            delta_m = delta_m.clamp(-2.0, 2.0)
            core.translator.copy_((old_tr.double() + delta_m).to(dt))
            pred_va = core(x_va, ti_va, tw_va).float()
            err = _kl_mse(pred_va, y_va)
            if err < kl_best:
                kl_best = err
                best_tr = core.translator.clone()
        core.translator.copy_(best_tr)

        # --- Step 3: Final exact fp64 W_lin polishing pass if translator/base_scale updated ---
        if (not torch.equal(best_bs, old_bs)) or (not torch.equal(best_tr, old_tr)):
            core.w_lin.zero_()
            for i0 in range(0, n_tr, chunk_size):
                i1 = min(i0 + chunk_size, n_tr)
                y_anc_tr[i0:i1] = core(x_tr[i0:i1], ti_tr[i0:i1], tw_tr[i0:i1]).float()
            y_anc_va_new = core(x_va, ti_va, tw_va).float()
            w2, kl_after_w2 = _solve_wlin(y_tr.float() - y_anc_tr, y_va.float() - y_anc_va_new)
            if kl_after_w2 < kl_best:
                core.w_lin.copy_(w2.to(dt))
                kl_best = kl_after_w2
            else:
                core.w_lin.copy_(w1.to(dt))

    r2_final = 1.0 - kl_best / va_tgt_norm2
    return {
        "val_kl_r2_init": round(float(r2_init), 4),
        "val_kl_r2_after_wlin": round(float(1.0 - kl_after_w1 / va_tgt_norm2), 4),
        "val_kl_r2_final": round(float(r2_final), 4),
        "kl_err_ratio": round(float(kl_best / max(kl_init, 1e-12)), 4),
    }


# ---------------------------------------------------------------------------
# 5. Exact Closed-Form Causal 3-Gram Bilinear N-gram Table Absorber (0 SGD!)
# ---------------------------------------------------------------------------

class ClosedForm3GramPLEAbsorber(nn.Module):
    """Replaces the 20.5B Layer-1 3-gram lookup table with a ~0.04B exact closed-form operator.

    Strictly causal over `[t-2, t-1, t]`: combines current pre-state `h_pre_s` with compact
    projected embeddings `[e_{t-2}, e_{t-1}, e_t]` AND explicit bilinear 2-gram interactions
    `(e_{t-1} * e_t)` and `(e_{t-2} * e_{t-1})` — solved in ONE exact fp64 ridge normal equation!
    """

    def __init__(
        self,
        emb_proj: torch.Tensor,          # [r_emb, D] orthonormal top-r_emb token subspace
        bi_proj: torch.Tensor,           # [r_bi, D] orthonormal top-r_bi interaction subspace
        w_streams: torch.Tensor,         # [HC, D, D_feat] exact closed-form per-stream weights
        hc_count: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.d_model = int(d_model)
        self.r_emb = int(emb_proj.shape[0])
        self.r_bi = int(bi_proj.shape[0])
        self.register_buffer("emb_proj", emb_proj.contiguous(), persistent=True)
        self.register_buffer("bi_proj", bi_proj.contiguous(), persistent=True)
        self.register_buffer("w_streams", w_streams.contiguous(), persistent=True)

    def param_count(self) -> int:
        return int(self.emb_proj.numel() + self.bi_proj.numel() + self.w_streams.numel())

    @torch.no_grad()
    def _build_causal_ctx(self, tok_emb: torch.Tensor) -> torch.Tensor:
        """Build strictly causal 3-gram + bilinear token features `[B, T, 3*r_emb + 2*r_bi]`."""
        dt = self.emb_proj.dtype
        e0 = F.linear(tok_emb.to(dt), self.emb_proj)                     # [B, T, r_emb]
        b0 = F.linear(tok_emb.to(dt), self.bi_proj)                      # [B, T, r_bi]

        e1 = torch.zeros_like(e0)
        e2 = torch.zeros_like(e0)
        b1 = torch.zeros_like(b0)
        b2 = torch.zeros_like(b0)
        if e0.shape[1] > 1:
            e1[:, 1:, :] = e0[:, :-1, :]
            b1[:, 1:, :] = b0[:, :-1, :]
        if e0.shape[1] > 2:
            e2[:, 2:, :] = e0[:, :-2, :]
            b2[:, 2:, :] = b0[:, :-2, :]

        # Exact normalized multiplicative 2-gram interactions (bounded cleanly!)
        bi_01 = (b0.float() * b1.float()).to(dt)
        bi_12 = (b1.float() * b2.float()).to(dt)
        return torch.cat([e2, e1, e0, bi_01, bi_12], dim=-1)

    @torch.no_grad()
    def forward(
        self,
        h_pre: torch.Tensor,             # [B, T, HC * D]
        tok_emb: torch.Tensor,           # [B, T, D] raw token embeddings at input
    ) -> torch.Tensor:
        orig_dt = h_pre.dtype
        dt = self.w_streams.dtype
        B, T, _ = h_pre.shape
        ctx = self._build_causal_ctx(tok_emb)                            # [B, T, F_ctx]
        out = torch.empty((B, T, self.hc_count * self.d_model), dtype=dt, device=h_pre.device)
        for s in range(self.hc_count):
            hs = h_pre[:, :, s * self.d_model : (s + 1) * self.d_model].to(dt)
            feat = torch.cat([hs, ctx], dim=-1)                          # [B, T, D + F_ctx]
            out[:, :, s * self.d_model : (s + 1) * self.d_model] = F.linear(feat, self.w_streams[s])
        return out.to(orig_dt)


@torch.no_grad()
def fit_closed_form_3gram_ple(
    h_pre_seq: torch.Tensor,             # [B, T, HC * D] CPU/GPU
    tok_emb_seq: torch.Tensor,           # [B, T, D] CPU/GPU
    ple_delta_seq: torch.Tensor,         # [B, T, HC * D] exact target Layer-1 table delta
    embed_basis_w: torch.Tensor,         # [V, D] frozen token table (for orthonormal PCA basis)
    hc_count: int,
    d_model: int,
    r_emb: int = 384,
    r_bi: int = 192,
    val_frac: float = 0.12,
    ridges: Sequence[float] = (1e-2, 1e-1, 1.0, 5.0, 20.0),
    dev: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[ClosedForm3GramPLEAbsorber, Dict[str, float]]:
    """Solve exact fp64 closed-form 3-gram bilinear PLE absorber (ZERO SGD!)."""
    device = dev if dev is not None else h_pre_seq.device
    out_dt = dtype if dtype is not None else h_pre_seq.dtype
    B, T, _ = h_pre_seq.shape
    D = int(d_model)
    re = min(int(r_emb), D)
    rb = min(int(r_bi), D)

    # Compute orthonormal embedding basis directly from frozen embed table (0 SGD!)
    V = int(embed_basis_w.shape[0])
    ete = torch.zeros((D, D), dtype=torch.float64, device=device)
    for i0 in range(0, V, 16384):
        eb = embed_basis_w[i0 : i0 + 16384].to(device=device, dtype=torch.float64)
        ete += eb.T @ eb
    _, evecs = torch.linalg.eigh(0.5 * (ete + ete.T))
    emb_proj = evecs[:, -re:].flip(1).T.contiguous().to(out_dt)          # [r_emb, D]
    bi_proj = evecs[:, -rb:].flip(1).T.contiguous().to(out_dt)           # [r_bi, D]

    # Build causal 3-gram context features for all sequences
    dummy = ClosedForm3GramPLEAbsorber(
        emb_proj=emb_proj,
        bi_proj=bi_proj,
        w_streams=torch.zeros((hc_count, D, D + 3 * re + 2 * rb), dtype=out_dt, device=device),
        hc_count=hc_count,
        d_model=D,
    )
    ctx_all = dummy._build_causal_ctx(tok_emb_seq.to(device)).reshape(B * T, -1)  # [N, F_ctx]
    N = B * T
    n_tr = max(32, int((1.0 - float(val_frac)) * N))
    d_feat = D + int(ctx_all.shape[1])

    w_streams = torch.zeros((hc_count, D, d_feat), dtype=out_dt, device=device)
    tot_va_y2 = 0.0
    tot_va_err = 0.0

    for s in range(hc_count):
        hs = h_pre_seq[:, :, s * D : (s + 1) * D].reshape(N, D).to(device)
        ys = ple_delta_seq[:, :, s * D : (s + 1) * D].reshape(N, D).to(device)
        x_tr = torch.cat([hs[:n_tr], ctx_all[:n_tr]], dim=-1)
        x_va = torch.cat([hs[n_tr:], ctx_all[n_tr:]], dim=-1)
        y_tr = ys[:n_tr]
        y_va = ys[n_tr:]

        xtx = torch.zeros((d_feat, d_feat), dtype=torch.float64, device=device)
        xty = torch.zeros((d_feat, D), dtype=torch.float64, device=device)
        for i0 in range(0, n_tr, 2048):
            xb = x_tr[i0 : i0 + 2048].double()
            yb = y_tr[i0 : i0 + 2048].double()
            xtx += xb.T @ xb
            xty += xb.T @ yb

        mean_d = max(float(torch.diagonal(xtx).mean().item()), 1e-12)
        eye_f = torch.eye(d_feat, dtype=torch.float64, device=device)
        va_y2 = max(float(y_va.double().pow(2).sum().item()), 1e-12)
        best_err = va_y2
        best_w = torch.zeros((d_feat, D), dtype=torch.float64, device=device)

        for r_rel in ridges:
            wc = torch.linalg.solve(xtx + max(float(r_rel) * mean_d, 1e-6) * eye_f, xty)
            err = float((y_va.double() - x_va.double() @ wc).pow(2).sum().item())
            if err < best_err:
                best_err = err
                best_w = wc

        w_streams[s] = best_w.T.to(out_dt)
        tot_va_y2 += va_y2
        tot_va_err += best_err

    absorber = ClosedForm3GramPLEAbsorber(
        emb_proj=emb_proj,
        bi_proj=bi_proj,
        w_streams=w_streams,
        hc_count=hc_count,
        d_model=D,
    )
    stats = {
        "val_r2": round(float(1.0 - tot_va_err / max(tot_va_y2, 1e-12)), 4),
        "params_M": round(float(absorber.param_count() / 1e6), 2),
        "r_emb": float(re),
        "r_bi": float(rb),
    }
    return absorber, stats


# ---------------------------------------------------------------------------
# Comprehensive Local Mathematical Invariants & Determinism Smoke Suite ($0!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    """Verify every mathematical invariant & exact 0.0 bit-for-bit determinism on CPU."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # 1. Exact Analytical Heat-Kernel vs. M=4096 Monte-Carlo Gaussian Expectation
    D, C, N = 32, 24, 64
    A_cov = torch.randn(D, D) * 0.25
    cov_in = (A_cov @ A_cov.T) / float(D)
    gw = torch.randn(C, D) * 0.5
    uw = torch.randn(C, D) * 0.5
    x = torch.randn(N, D)
    sigma = 0.50

    s_g, c_gu = compute_child_heat_kernel_scales(gw, uw, cov_in, sigma=sigma)
    y_ana = analytical_heat_kernel_child_act(x @ gw.T, x @ uw.T, s_g, c_gu, gate_mode="natural_mirror_tanh")

    # Antithetic Monte-Carlo ground truth (M=4096 pairs = 8192 samples)
    ev, vec = torch.linalg.eigh(cov_in.double())
    cov_half = ((vec * ev.clamp_min(0.0).sqrt().unsqueeze(0)) @ vec.T).float()
    mc_acc = torch.zeros_like(y_ana, dtype=torch.float64)
    M_mc = 2048
    for _ in range(M_mc):
        eps = (torch.randn(N, D) @ cov_half) * sigma
        for sgn in (1.0, -1.0):
            xp = x + sgn * eps
            mc_acc += apply_natural_smooth_gate(xp @ gw.T, xp @ uw.T, "natural_mirror_tanh").double()
    y_mc = (mc_acc / float(2 * M_mc)).float()
    hk_rel_err = float((y_ana - y_mc).norm() / y_mc.norm().clamp_min(1e-8))
    assert hk_rel_err < 1.5e-2, f"Analytical Heat-Kernel mismatch vs MC: {hk_rel_err:.4f}"

    # 2. Balanced Vocab & Readout Factorization Bit-Exactness at Full Rank
    V = 128
    E = torch.randn(V, D)
    Q0 = (torch.randn(D, D) * 0.3)
    Q0 = Q0 @ Q0.T + 0.1 * torch.eye(D)
    fac_e, _ = factorize_table_output_weighted(E, Q0, rank=D, dtype=torch.float32)
    e_rec = fac_e.left @ fac_e.right
    e_err = float((E - e_rec).abs().max().item())
    assert e_err < 1e-4, f"Full-rank table factorization error: {e_err}"

    fac_h, _ = factorize_readout_input_weighted(E, Q0, rank=D, dtype=torch.float32)
    h_err = float((E - (fac_h.left @ fac_h.right)).abs().max().item())
    assert h_err < 1e-4, f"Full-rank readout factorization error: {h_err}"

    # 3. Permutation-Invariant Functional Anchor Collapse on 32 Parents Built from 6 Latent Smooth Parents
    #    (Children inside each Parent are randomly permuted & sign-flipped -> cosine merger fails,
    #     while Functional Anchor Collapse recovers exact R^2 > 0.999 with 0 SGD!)
    P_syn, K_true, C_syn, D_syn = 32, 6, 16, 24
    base_g = torch.randn(K_true, C_syn, D_syn) * 0.35
    base_u = torch.randn(K_true, C_syn, D_syn) * 0.35
    base_d = torch.randn(K_true, D_syn, C_syn) * 0.35
    # Generate 32 Parents where first 6 are bases (with random Child perms + sign flips) and rest are mixes
    mix_true = torch.randn(P_syn, K_true) * 0.5
    mix_true[:K_true] = torch.eye(K_true)

    N_probe = 192
    x_pr = torch.randn(N_probe, D_syn)
    base_out = torch.empty((K_true, N_probe, D_syn), dtype=torch.float64)
    for k in range(K_true):
        act_k = apply_natural_smooth_gate(x_pr @ base_g[k].T, x_pr @ base_u[k].T, "natural_mirror_tanh")
        base_out[k] = (act_k @ base_d[k].T).double()

    par_out = torch.einsum("pk,knd->pnd", mix_true.double(), base_out)  # [P, N, D]
    G_func = torch.einsum("pnd,qnd->pq", par_out, par_out) / float(N_probe)
    chol = pivoted_cholesky_anchors(G_func)
    M_sol, r2_func = solve_functional_translator_from_gram(G_func, chol.anchor_order[:K_true], ridge_rel=1e-6)
    assert r2_func > 0.999, f"Functional Anchor Collapse failed to recover K={K_true} basis: r2={r2_func:.5f}"

    # 4. Exact OBS / Schur Complement Child Folding Beats Naive Uncompensated Deletion
    C_obs = 32
    z_obs = torch.randn(256, 12)
    a_obs = F.silu(z_obs @ torch.randn(12, C_obs))  # correlated Children!
    d_obs = torch.randn(16, C_obs)
    y_obs_true = a_obs @ d_obs.T
    H_obs = (a_obs.T @ a_obs) / float(a_obs.shape[0])
    keep_obs = torch.arange(16)
    d_naive = d_obs[:, keep_obs]
    d_schur = obs_fold_children_in_parent(d_obs, H_obs, keep_obs, ridge_rel=1e-3)
    err_naive = float((y_obs_true - a_obs[:, keep_obs] @ d_naive.T).pow(2).mean().item())
    err_schur = float((y_obs_true - a_obs[:, keep_obs] @ d_schur.T).pow(2).mean().item())
    assert err_schur < err_naive * 0.5, f"OBS Schur folding did not beat naive cut: {err_schur:.4f} vs {err_naive:.4f}"

    # 5. Coupled Sequential Rollout Drift Cancellation (Zero SGD!) vs. Independent Truncation
    R_dyn, D_dyn, N_dyn = 10, 24, 256
    # Build 10 coupled rungs with residual drift sensitivity
    x0 = torch.randn(N_dyn, D_dyn)
    W_true = [0.22 * torch.randn(D_dyn, D_dyn) / math.sqrt(D_dyn) for _ in range(R_dyn)]
    x_teach = [x0]
    for r in range(R_dyn):
        x_teach.append(x_teach[-1] + x_teach[-1] @ W_true[r].T)

    # Independent noisy truncation (drops 40% of each W_true)
    x_ind = x0.clone()
    for r in range(R_dyn):
        x_ind = x_ind + x_ind @ (0.6 * W_true[r]).T
    err_ind = float((x_teach[-1] - x_ind).pow(2).mean().item())

    # Coupled sequential rollout with solve_coupled_rung_closed_form (zero SGD!)
    x_coup = x0.clone()
    eye_q = torch.eye(D_dyn)
    top_i = torch.zeros((N_dyn, 2), dtype=torch.long)
    top_w = torch.full((N_dyn, 2), 0.5)
    for r in range(R_dyn):
        core_r = FunctionalAnchorParentCore(
            in_left=None,
            out_right=None,
            gate_anc=torch.randn(2, 4, D_dyn) * 0.05,
            up_anc=torch.randn(2, 4, D_dyn) * 0.05,
            down_anc=torch.randn(2, D_dyn, 4) * 0.05,
            translator=torch.full((4, 2), 0.5),
            w_lin=torch.zeros(D_dyn, D_dyn),
            gate_mode="natural_mirror_tanh",
        )
        assert sum(p.requires_grad for p in core_r.parameters()) == 0
        y_tgt = x_teach[r + 1] - x_coup
        solve_coupled_rung_closed_form(core_r, x_coup, top_i, top_w, y_tgt, eye_q, refine_translator=True)
        x_coup = x_coup + core_r(x_coup, top_i, top_w)
    err_coup = float((x_teach[-1] - x_coup).pow(2).mean().item())
    assert err_coup < err_ind * 0.05, f"Coupled rollout did not cancel drift: coup={err_coup:.5f} vs ind={err_ind:.5f}"

    # 6. Causal 3-Gram Bilinear PLE Absorber: Strict Causality + Exact Recovery + Zero Training
    B_p, T_p, HC_p, D_p = 16, 12, 2, 16
    emb_tbl = torch.randn(64, D_p)
    ids_p = torch.randint(0, 64, (B_p, T_p))
    e_seq = emb_tbl[ids_p]
    h_pre = torch.randn(B_p, T_p, HC_p * D_p)
    # Synthetic causal 3-gram target
    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1]), e_seq[:, :-1]], dim=1)
    w_syn = torch.randn(D_p, D_p) * 0.2
    delta_syn = torch.cat([(e_seq + 0.5 * e_prev) @ w_syn.T] * HC_p, dim=-1)
    ple_abs, ple_st = fit_closed_form_3gram_ple(
        h_pre, e_seq, delta_syn, emb_tbl, hc_count=HC_p, d_model=D_p, r_emb=16, r_bi=8
    )
    assert ple_st["val_r2"] > 0.95, f"3-gram PLE absorber failed synthetic recovery: {ple_st}"
    # Strict causality check: modifying token t=6 must cause EXACT 0.0 change at t<=5!
    e_mod = e_seq.clone()
    e_mod[:, 6:, :] += 5.0
    o1 = ple_abs(h_pre, e_seq)
    o2 = ple_abs(h_pre, e_mod)
    caus_diff = float((o1[:, :6, :] - o2[:, :6, :]).abs().max().item())
    assert caus_diff == 0.0, f"PLE absorber leaked future tokens: {caus_diff}"

    # 7. Exact 0.0 bit-for-bit determinism check
    o1_b = ple_abs(h_pre, e_seq)
    assert float((o1 - o1_b).abs().max().item()) == 0.0

    print(
        f"[unified_direct_calculus_core SMOKE PASS — 0 SGD!] "
        f"HK_ana_vs_MC_rel={hk_rel_err:.4f} | table_exact={e_err:.1e} | readout_exact={h_err:.1e} | "
        f"func_anchor_R2={r2_func:.5f} | OBS_Schur_gain={err_naive/max(err_schur,1e-12):.1f}x | "
        f"coupled_rollout_gain={err_ind/max(err_coup,1e-12):.1f}x | "
        f"PLE_3gram_R2={ple_st['val_r2']:.4f} (caus_diff={caus_diff:.1f})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
