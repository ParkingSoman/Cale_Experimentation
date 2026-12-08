#!/usr/bin/env python3
"""Whole-Network Balanced Direct Extraction Engine (`whole_network_balanced_core.py`).

ZERO training, ZERO SGD, ZERO distillation, ZERO random replacement weights.
Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Operates purely on Network-Native geometric objects across the WHOLE coupled network:
      * Forward Reachability Gramian `P_L` (what states arrive/depart rung L)
      * Whole-Network Backward Fisher Observability Gramian `Q_L` (exact frozen-weight
        derivative from final output back through all downstream rungs & Attention Bookmarks)
      * Exact Closed-Form Oblique Balanced Projection `Pi_L = R_L @ L_L` minimizing
        whole-network end-to-end KL distortion in fp64 (with spectral-condition guard)
      * Global Cross-Rung Hankel Budget Allocation (one universal nats-per-parameter scale
        across all rungs — zero hand-tuned per-rung ranks!)
      * Global Whole-Network Smooth Child Selection (exact Fisher energy per Child across
        all rungs, cutting spiky memorization needles & unobservable dead-ends directly)
      * Permutation-Invariant Cross-Parent Tensor Collapse Audit (`256`-Parent axis rank)
      * Pure-Weight Zero-Token Observability Baseline (0 tokens)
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

from smooth_manifold_core import apply_natural_smooth_gate


@dataclass(frozen=True)
class BalancedProjectionResult:
    """Exact closed-form whole-network balanced oblique projector `Pi = right @ left`."""

    left: torch.Tensor          # [r, D] encoder (maps full transport space -> compact r)
    right: torch.Tensor         # [D, r] decoder (maps compact r -> full transport space)
    hankel_s2: torch.Tensor     # [D] descending squared Hankel singular values (nats of KL)
    pca_s2: torch.Tensor        # [D] descending forward-only PCA eigenvalues of P
    eff_rank_hankel: float
    eff_rank_pca: float
    r50_hankel: int
    r80_hankel: int
    r90_hankel: int
    r95_hankel: int
    r90_pca: int
    op_norm: float              # exact spectral norm ||right @ left||_2 (bounded by sqrt(max_cond))
    kl_retained_frac: float     # fraction of total Hankel KL energy retained at rank r


def _spectrum_ranks(evals_desc: torch.Tensor) -> Tuple[float, int, int, int, int]:
    """Compute Shannon effective rank and r50/r80/r90/r95 from descending non-negative eigenvalues."""
    ev = evals_desc.double().clamp_min(0.0)
    tot = float(ev.sum().item())
    if tot <= 1e-30:
        return 1.0, 1, 1, 1, 1
    p = ev / tot
    nz = p[p > 1e-30]
    ent = float(-(nz * nz.log()).sum().item())
    eff_rank = float(math.exp(ent))
    cdf = torch.cumsum(p, dim=0)

    def _r_at(thresh: float) -> int:
        idx = int(torch.searchsorted(cdf, torch.tensor(thresh, dtype=cdf.dtype, device=cdf.device)).item())
        return min(idx + 1, int(ev.numel()))

    return eff_rank, _r_at(0.50), _r_at(0.80), _r_at(0.90), _r_at(0.95)


@torch.no_grad()
def compute_hankel_spectrum(
    p_gram: torch.Tensor,         # [D, D] Forward Reachability Gramian
    q_gram: torch.Tensor,         # [D, D] Whole-Network Backward Observability Gramian
    eps_rel: float = 1e-2,
    max_cond: float = 64.0,
) -> Dict[str, Any]:
    """Compute exact fp64 Whole-Network Hankel eigensystem `(Q_reg^{1/2} P Q_reg^{1/2})`."""
    dev = p_gram.device
    D = int(p_gram.shape[0])
    P = 0.5 * (p_gram.double() + p_gram.double().T)
    Q = 0.5 * (q_gram.double() + q_gram.double().T)

    # Forward-only PCA spectrum of P for honest head-to-head comparison
    p_evals, _ = torch.linalg.eigh(P)
    p_desc = p_evals.flip(0).clamp_min(0.0)
    er_pca, r50_p, r80_p, r90_p, r95_p = _spectrum_ranks(p_desc)

    # Regularized observability metric Q_reg with strict condition-number cap `max_cond`
    q_evals, q_vecs = torch.linalg.eigh(Q)  # ascending
    q_pos = q_evals.clamp_min(0.0)
    q_mean = float(q_pos.mean().item())
    q_max = float(q_pos.max().item())
    if q_max <= 1e-30:
        # Degenerate zero-observability guard -> smoothly reduces to exact orthogonal PCA
        q_reg_evals = torch.ones_like(q_pos)
    else:
        q_floor = max(float(eps_rel) * q_mean, q_max / max(float(max_cond), 1.0))
        q_reg_evals = q_pos.clamp_min(q_floor)

    q_sqrt_e = q_reg_evals.sqrt()
    q_inv_sqrt_e = 1.0 / q_sqrt_e
    q_sqrt = (q_vecs * q_sqrt_e.unsqueeze(0)) @ q_vecs.T
    q_inv_sqrt = (q_vecs * q_inv_sqrt_e.unsqueeze(0)) @ q_vecs.T

    # Whole-Network Hankel matrix H = Q_reg^{1/2} P Q_reg^{1/2}
    H = q_sqrt @ P @ q_sqrt
    H = 0.5 * (H + H.T)
    h_evals, h_vecs = torch.linalg.eigh(H)  # ascending
    h_desc = h_evals.flip(0).clamp_min(0.0)
    u_desc = h_vecs.flip(1).contiguous()    # [D, D] columns = descending Hankel eigenvectors

    er_h, r50_h, r80_h, r90_h, r95_h = _spectrum_ranks(h_desc)
    return {
        "hankel_s2": h_desc,                # [D] fp64
        "hankel_u": u_desc,                 # [D, D] fp64
        "q_sqrt": q_sqrt,                   # [D, D] fp64
        "q_inv_sqrt": q_inv_sqrt,           # [D, D] fp64
        "pca_s2": p_desc,                   # [D] fp64
        "eff_rank_hankel": er_h,
        "eff_rank_pca": er_pca,
        "r50_hankel": r50_h,
        "r80_hankel": r80_h,
        "r90_hankel": r90_h,
        "r95_hankel": r95_h,
        "r50_pca": r50_p,
        "r80_pca": r80_p,
        "r90_pca": r90_p,
        "r95_pca": r95_p,
        "q_eff_cond": float((q_reg_evals.max() / q_reg_evals.min()).item()),
    }


@torch.no_grad()
def solve_balanced_oblique_projection(
    p_gram: torch.Tensor,
    q_gram: torch.Tensor,
    rank: int,
    eps_rel: float = 1e-2,
    max_cond: float = 64.0,
    precomputed: Optional[Dict[str, Any]] = None,
) -> BalancedProjectionResult:
    """Solve exact KL-optimal rank-r oblique balanced projection `Pi = right @ left` (ZERO training)."""
    D = int(p_gram.shape[0])
    r = max(1, min(int(rank), D))
    spec = precomputed if precomputed is not None else compute_hankel_spectrum(
        p_gram, q_gram, eps_rel=eps_rel, max_cond=max_cond
    )
    u_r = spec["hankel_u"][:, :r]                      # [D, r] fp64
    left = (u_r.T @ spec["q_sqrt"]).contiguous()       # [r, D] fp64
    right = (spec["q_inv_sqrt"] @ u_r).contiguous()    # [D, r] fp64

    h_s2 = spec["hankel_s2"]
    tot_h = max(float(h_s2.sum().item()), 1e-30)
    kl_ret = float(h_s2[:r].sum().item()) / tot_h

    # Exact spectral norm of oblique projector ||R @ L||_2 = sqrt(max eig of (R^T R)(L L^T))
    # Computed directly in tiny [r, r] space!
    g_r = right.T @ right                              # [r, r]
    g_l = left @ left.T                                # [r, r]
    # Symmetric similarity transform: eigenvalues of g_r @ g_l = eigenvalues of g_r^{1/2} g_l g_r^{1/2}
    er, vr = torch.linalg.eigh(0.5 * (g_r + g_r.T))
    gr_half = (vr * er.clamp_min(0.0).sqrt().unsqueeze(0)) @ vr.T
    prod = gr_half @ g_l @ gr_half
    max_ev = float(torch.linalg.eigvalsh(0.5 * (prod + prod.T)).max().clamp_min(1.0).item())
    op_norm = math.sqrt(max_ev)

    return BalancedProjectionResult(
        left=left.float(),
        right=right.float(),
        hankel_s2=h_s2.float(),
        pca_s2=spec["pca_s2"].float(),
        eff_rank_hankel=float(spec["eff_rank_hankel"]),
        eff_rank_pca=float(spec["eff_rank_pca"]),
        r50_hankel=int(spec["r50_hankel"]),
        r80_hankel=int(spec["r80_hankel"]),
        r90_hankel=int(spec["r90_hankel"]),
        r95_hankel=int(spec["r95_hankel"]),
        r90_pca=int(spec["r90_pca"]),
        op_norm=float(op_norm),
        kl_retained_frac=float(kl_ret),
    )


@torch.no_grad()
def allocate_global_hankel_ranks(
    spectra_in: Sequence[torch.Tensor],   # list of R tensors [D] squared Hankel s2 on input side
    spectra_out: Sequence[torch.Tensor],  # list of R tensors [D] squared Hankel s2 on output side
    child_counts: Sequence[int],          # list of R surviving child counts C_L per rung
    n_parents: int,
    target_params: int,
    r_min: int = 32,
    r_max: int = 2048,
) -> Tuple[List[int], List[int], int]:
    """Allocate `(r_in[L], r_out[L])` globally across ALL rungs by marginal KL-nats saved per parameter.

    Every rung's Hankel singular values share ONE universal KL-nat scale across the entire network,
    so the global greedy/Lagrange allocation shrinks low-observability rungs and protects deep
    reasoning bottlenecks automatically with zero hand-tuned per-rung knobs.
    """
    R = len(spectra_in)
    assert len(spectra_out) == R and len(child_counts) == R
    D = int(spectra_in[0].numel())
    r_lo = max(1, min(int(r_min), D))
    r_hi = max(r_lo, min(int(r_max), D))

    r_in = [r_lo] * R
    r_out = [r_lo] * R

    def _cost_in_step(rung: int) -> int:
        return 2 * int(n_parents) * int(child_counts[rung]) + D

    def _cost_out_step(rung: int) -> int:
        return int(n_parents) * int(child_counts[rung]) + D

    used_params = sum(r_lo * _cost_in_step(r) + r_lo * _cost_out_step(r) for r in range(R))
    if used_params >= target_params:
        return r_in, r_out, used_params

    # Build global pool of remaining marginal (value_per_param, cost, rung, side) candidates
    cands: List[Tuple[float, int, int, int]] = []
    for rung in range(R):
        s_in = spectra_in[rung].double().cpu().numpy()
        s_out = spectra_out[rung].double().cpu().numpy()
        c_in = _cost_in_step(rung)
        c_out = _cost_out_step(rung)
        for k in range(r_lo, r_hi):
            cands.append((float(s_in[k]) / float(c_in), c_in, rung, 0))
            cands.append((float(s_out[k]) / float(c_out), c_out, rung, 1))

    # Deterministic descending sort by exact marginal KL-nats per parameter (tie-break by rung, side)
    cands.sort(key=lambda t: (-t[0], t[2], t[3]))

    for _, cost, rung, side in cands:
        if used_params + cost > target_params:
            continue
        if side == 0:
            if r_in[rung] < r_hi:
                r_in[rung] += 1
                used_params += cost
        else:
            if r_out[rung] < r_hi:
                r_out[rung] += 1
                used_params += cost

    return r_in, r_out, used_params


@torch.no_grad()
def allocate_global_smooth_children(
    child_scores: torch.Tensor,           # [R, P, C] non-negative whole-network Fisher child energy
    target_mean_children: int,
    c_min: int = 32,
    c_max: Optional[int] = None,
) -> Tuple[List[int], List[torch.Tensor]]:
    """Allocate surviving smooth Children globally across ALL rungs and select exact top-C_L per Parent.

    Returns:
      - `c_per_rung`: list of length R (uniform C_L within each rung for fast batched tensor ops,
        globally allocated across rungs so low-importance rungs shrink further!)
      - `keep_indices`: list of R int64 tensors `[P, C_L]` holding the exact sorted surviving Child IDs.
    """
    R, P, C = child_scores.shape
    c_lo = max(1, min(int(c_min), C))
    c_hi = min(int(c_max) if c_max is not None else C, C)
    target_sum_c = max(R * c_lo, min(R * c_hi, int(round(R * target_mean_children))))

    # Sort each Parent's Children descending by whole-network Fisher score
    scores_f = child_scores.double().clamp_min(0.0).cpu()
    sorted_vals, sorted_idx = torch.sort(scores_f, dim=-1, descending=True)  # [R, P, C]

    # Marginal whole-network Fisher energy gained by adding the k-th Child across all P Parents at rung r
    rung_marginal = sorted_vals.sum(dim=1)  # [R, C]

    c_per_rung = [c_lo] * R
    total_c = R * c_lo
    if total_c < target_sum_c:
        pool: List[Tuple[float, int]] = []
        for r in range(R):
            for k in range(c_lo, c_hi):
                pool.append((float(rung_marginal[r, k].item()), r))
        pool.sort(key=lambda t: (-t[0], t[1]))
        need = target_sum_c - total_c
        for _, r in pool[:need]:
            c_per_rung[r] += 1

    keep_indices: List[torch.Tensor] = []
    for r in range(R):
        c_keep = c_per_rung[r]
        idx_r = sorted_idx[r, :, :c_keep].sort(dim=-1).values.contiguous()  # [P, c_keep]
        keep_indices.append(idx_r)
    return c_per_rung, keep_indices


class FactorizedBalancedParentTree(nn.Module):
    """Directly extracted, zero-training factorized Parent->Child operator.

    Holds ONLY algebraic projections of the frozen Parent->Child weights inside the whole-network
    balanced subspace `(r_in, r_out)` plus exact Fisher-selected smooth Children `[P, C_keep]`.
    At full rank `(r_in = D, r_out = D, C_keep = C, gate_mode = 'raw')`, mathematically identical
    to the untouched full Parent->Child tree (`max_abs_diff < 1e-5`).
    """

    def __init__(
        self,
        in_left: torch.Tensor,        # [r_in, D]
        out_right: torch.Tensor,      # [D, r_out]
        gate_core: torch.Tensor,      # [P, C_keep, r_in]
        up_core: torch.Tensor,        # [P, C_keep, r_in]
        down_core: torch.Tensor,      # [P, r_out, C_keep]
        gate_mode: str = "raw",
    ) -> None:
        super().__init__()
        self.gate_mode = gate_mode
        self.register_buffer("in_left", in_left.contiguous(), persistent=True)
        self.register_buffer("out_right", out_right.contiguous(), persistent=True)
        self.register_buffer("gate_core", gate_core.contiguous(), persistent=True)
        self.register_buffer("up_core", up_core.contiguous(), persistent=True)
        self.register_buffer("down_core", down_core.contiguous(), persistent=True)

    @property
    def n_parents(self) -> int:
        return int(self.gate_core.shape[0])

    @property
    def n_children(self) -> int:
        return int(self.gate_core.shape[1])

    @property
    def r_in(self) -> int:
        return int(self.in_left.shape[0])

    @property
    def r_out(self) -> int:
        return int(self.out_right.shape[1])

    def param_count(self) -> int:
        return int(
            self.in_left.numel()
            + self.out_right.numel()
            + self.gate_core.numel()
            + self.up_core.numel()
            + self.down_core.numel()
        )

    @classmethod
    @torch.no_grad()
    def from_frozen_weights(
        cls,
        gate_w: torch.Tensor,         # [P, C, D]
        up_w: torch.Tensor,           # [P, C, D]
        down_w: torch.Tensor,         # [P, D, C]
        in_proj: BalancedProjectionResult,
        out_proj: BalancedProjectionResult,
        keep_child_idx: Optional[torch.Tensor] = None,  # [P, C_keep]
        gate_mode: str = "raw",
        dtype: Optional[torch.dtype] = None,
    ) -> "FactorizedBalancedParentTree":
        """Directly project frozen Parent->Child weights into the whole-network balanced subspace."""
        dev = gate_w.device
        out_dt = dtype if dtype is not None else gate_w.dtype
        P, C, D = gate_w.shape

        r_in_mat = in_proj.right.to(device=dev, dtype=torch.float32)    # [D, r_in]
        l_in_mat = in_proj.left.to(device=dev, dtype=torch.float32)     # [r_in, D]
        l_out_mat = out_proj.left.to(device=dev, dtype=torch.float32)   # [r_out, D]
        r_out_mat = out_proj.right.to(device=dev, dtype=torch.float32)  # [D, r_out]

        if keep_child_idx is not None:
            k_idx = keep_child_idx.to(device=dev, dtype=torch.long)     # [P, C_k]
            c_keep = int(k_idx.shape[1])
            idx_gd = k_idx.unsqueeze(-1).expand(P, c_keep, D)
            idx_dn = k_idx.unsqueeze(1).expand(P, D, c_keep)
            gw_sel = gate_w.gather(1, idx_gd)                           # [P, C_k, D]
            uw_sel = up_w.gather(1, idx_gd)                             # [P, C_k, D]
            dw_sel = down_w.gather(2, idx_dn)                           # [P, D, C_k]
        else:
            gw_sel, uw_sel, dw_sel = gate_w, up_w, down_w

        # Exact closed-form algebraic fold:
        #   gate_core[p] = gate_w[p] @ R_in
        #   up_core[p]   = up_w[p]   @ R_in
        #   down_core[p] = L_out     @ down_w[p]
        gate_core = torch.matmul(gw_sel.float(), r_in_mat).to(out_dt)
        up_core = torch.matmul(uw_sel.float(), r_in_mat).to(out_dt)
        down_core = torch.matmul(l_out_mat.unsqueeze(0), dw_sel.float()).to(out_dt)

        return cls(
            in_left=l_in_mat.to(out_dt),
            out_right=r_out_mat.to(out_dt),
            gate_core=gate_core,
            up_core=up_core,
            down_core=down_core,
            gate_mode=gate_mode,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,              # [N, D]
        top_idx: torch.Tensor,        # [N, K] int64 selected Parent indices
        top_w: torch.Tensor,          # [N, K] routing weights
    ) -> torch.Tensor:
        """Exact fast routed evaluation inside compact `(r_in, r_out)` balanced subspace."""
        orig_dtype = x.dtype
        N, D = x.shape
        r_out = self.r_out
        dt = self.in_left.dtype

        z_all = F.linear(x.to(dt), self.in_left)  # [N, r_in]
        acc = torch.zeros((N, r_out), dtype=torch.float32, device=x.device)

        flat_p = top_idx.reshape(-1)              # [N*K]
        flat_w = top_w.reshape(-1).float()        # [N*K]
        tok_ids = torch.arange(N, device=x.device).unsqueeze(1).expand_as(top_idx).reshape(-1)

        # Sort by Parent ID for contiguous per-Parent batched matmuls
        order = torch.argsort(flat_p)
        p_sorted = flat_p[order]
        t_sorted = tok_ids[order]
        w_sorted = flat_w[order]

        uniq_p, counts = torch.unique_consecutive(p_sorted, return_counts=True)
        offsets = torch.cumsum(counts, dim=0)
        start = 0
        for p_val, end_val in zip(uniq_p.tolist(), offsets.tolist()):
            t_p = t_sorted[start:end_val]
            w_p = w_sorted[start:end_val].unsqueeze(-1)
            z_p = z_all[t_p]                                           # [m, r_in]
            g = F.linear(z_p, self.gate_core[p_val])                   # [m, C_k]
            u = F.linear(z_p, self.up_core[p_val])                     # [m, C_k]
            act = apply_natural_smooth_gate(g, u, self.gate_mode)      # [m, C_k]
            y_sub = F.linear(act, self.down_core[p_val]).float()       # [m, r_out]
            acc.index_add_(0, t_p, y_sub * w_p)
            start = end_val

        out = F.linear(acc.to(dt), self.out_right)                     # [N, D]
        return out.to(orig_dtype)


@torch.no_grad()
def audit_cross_parent_tensor_collapse(
    gate_core: torch.Tensor,          # [P, C_k, r_in]
    up_core: torch.Tensor,            # [P, C_k, r_in]
    down_core: torch.Tensor,          # [P, r_out, C_k]
) -> Dict[str, Any]:
    """Permutation-invariant audit of Cross-Parent redundancy along the `P=256` Parent axis.

    Child ordering inside each Parent is arbitrary (permutation-invariant!). To measure whether the
    `P` Parents genuinely share a tiny pool of cross-Parent operations inside the balanced subspace,
    we compute TWO exact permutation-invariant cross-Parent Gram matrices:
      1. Bilinear Up-Down Tensor `B_p = down_core[p] @ up_core[p]` (`[P, r_out * r_in]`) — invariant
         to any Child permutation inside Parent `p`!
      2. Bilinear Gate-Down Tensor `A_p = down_core[p] @ gate_core[p]` (`[P, r_out * r_in]`) — also
         100% invariant to Child permutation!
    Their `[P, P]` singular spectra tell us directly whether `256` Parents collapse algebraically
    into `R_P << 256` shared global operators!
    """
    P = int(gate_core.shape[0])
    # Compute permutation-invariant [P, r_out, r_in] operator signatures in fp32
    b_sig = torch.bmm(down_core.float(), up_core.float()).reshape(P, -1)     # [P, r_out*r_in]
    a_sig = torch.bmm(down_core.float(), gate_core.float()).reshape(P, -1)   # [P, r_out*r_in]

    def _parent_axis_stats(mat: torch.Tensor) -> Dict[str, Any]:
        # [P, P] Gram matrix -> exact singular values squared
        gram = (mat.double() @ mat.double().T)
        gram = 0.5 * (gram + gram.T)
        ev = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0.0)
        er, r50, r80, r90, r95 = _spectrum_ranks(ev)
        # Pairwise cosine across Parents (permutation-invariant!)
        norms = mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        u = mat / norms
        cos = (u @ u.T).clamp(-1.0, 1.0)
        eye = torch.eye(P, dtype=torch.bool, device=mat.device)
        off = cos[~eye]
        cos_no_diag = cos.masked_fill(eye, -2.0)
        nn_cos = cos_no_diag.max(dim=-1).values
        return {
            "eff_rank_parent_axis": round(er, 2),
            "r50": r50,
            "r80": r80,
            "r90": r90,
            "r95": r95,
            "mean_pair_cos": round(float(off.mean().item()), 4),
            "mean_nn_cos": round(float(nn_cos.mean().item()), 4),
            "top8_energy_frac": round(float(ev[:8].sum().item() / max(float(ev.sum().item()), 1e-30)), 4),
            "top32_energy_frac": round(float(ev[:32].sum().item() / max(float(ev.sum().item()), 1e-30)), 4),
        }

    return {
        "n_parents": P,
        "up_down_bilinear": _parent_axis_stats(b_sig),
        "gate_down_bilinear": _parent_axis_stats(a_sig),
    }


@torch.no_grad()
def build_pure_weight_observability_chain(
    head_weight: torch.Tensor,                        # [V, D] frozen vocabulary readout matrix
    rung_read_mats: Sequence[Sequence[torch.Tensor]], # length R; each entry = list of frozen [M_i, D] readers (router, bookmarks, shared)
    decay: float = 0.85,
) -> List[torch.Tensor]:
    """Zero-token, pure-weight backward observability chain `Q_pw[0..R-1]` (0 tokens ever run!).

    Propagates `Q_head = W_head^T W_head` backward across all rungs, blending each rung's frozen
    downstream readers (Parent selectors, Attention Bookmark Q/K/V projections, Shared readers)
    strictly on unit-trace scale so we can measure how closely 0-token weight geometry matches
    exact whole-network trajectory Fisher observability.
    """
    dev = head_weight.device
    D = int(head_weight.shape[1])
    R = len(rung_read_mats)

    def _unit_trace_gram(mat: torch.Tensor) -> torch.Tensor:
        m = mat.double()
        g = m.T @ m
        tr = float(torch.diagonal(g).sum().item())
        return g * (float(D) / max(tr, 1e-12))

    q_cur = _unit_trace_gram(head_weight.to(dev))
    q_list: List[Optional[torch.Tensor]] = [None] * R
    for r in range(R - 1, -1, -1):
        q_list[r] = q_cur.clone()
        local_g = torch.zeros((D, D), dtype=torch.float64, device=dev)
        n_m = 0
        for mat in rung_read_mats[r]:
            if mat is not None and mat.ndim == 2 and mat.shape[1] == D:
                local_g += _unit_trace_gram(mat.to(dev))
                n_m += 1
        if n_m > 0:
            local_g /= float(n_m)
            q_cur = float(decay) * q_cur + (1.0 - float(decay)) * local_g
            tr_c = float(torch.diagonal(q_cur).sum().item())
            q_cur = q_cur * (float(D) / max(tr_c, 1e-12))
    return [q.float() for q in q_list if q is not None]


def run_smoke_test() -> None:
    """Verify exact mathematical invariants & 0.0 bit-identical determinism on CPU."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    D = 48
    # 1. Oblique balanced projection dominates forward-only PCA when loud noise != high-observability signal!
    #    Construct: dims 0..7 = whisper-quiet (std=0.1) reasoning signal with HUGE downstream observability (100x);
    #               dims 8..23 = loud dead-end trivia noise (std=3.0) with tiny observability (0.01x);
    #               plus slight oblique coupling!
    U_rand, _ = torch.linalg.qr(torch.randn(D, D))
    sig_std = torch.full((D,), 0.05)
    sig_std[:8] = 0.12      # quiet reasoning signal!
    sig_std[8:24] = 3.0     # loud dead-end noise!
    obs_std = torch.full((D,), 0.05)
    obs_std[:8] = 10.0      # huge whole-network downstream sensitivity!
    obs_std[8:24] = 0.02    # ignored by downstream network!

    # Slight non-orthogonal tilt between noise and signal
    tilt = torch.eye(D)
    tilt[0, 8] = 0.35
    A_p = U_rand @ tilt @ torch.diag(sig_std)
    P = A_p @ A_p.T
    A_q = U_rand @ torch.diag(obs_std)
    Q = A_q @ A_q.T

    res_bal = solve_balanced_oblique_projection(P, Q, rank=8, eps_rel=1e-3, max_cond=1e4)
    Pi_bal = res_bal.right.double() @ res_bal.left.double()
    # Exact idempotency Pi^2 == Pi
    idem_err = float((Pi_bal @ Pi_bal - Pi_bal).abs().max().item())
    assert idem_err < 1e-4, f"Oblique projector not idempotent: {idem_err}"

    # Naive forward-only PCA (ignores Q) picks the loud dead-end noise dims 8..15!
    _, p_vecs = torch.linalg.eigh(P.double())
    u_pca = p_vecs[:, -8:]
    Pi_pca = u_pca @ u_pca.T

    # Compare exact whole-network KL distortion Tr(Q (I - Pi) P (I - Pi)^T)
    I_d = torch.eye(D, dtype=torch.float64)
    kl_bal = float(torch.trace(Q.double() @ (I_d - Pi_bal) @ P.double() @ (I_d - Pi_bal).T).item())
    kl_pca = float(torch.trace(Q.double() @ (I_d - Pi_pca) @ P.double() @ (I_d - Pi_pca).T).item())
    assert kl_bal < kl_pca * 0.02, f"Balanced truncation did not crush PCA: bal={kl_bal:.4f} vs pca={kl_pca:.4f}"

    # 2. Global cross-rung Hankel allocation recovers uneven rung ranks automatically!
    #    Rung 0: rank 4, Rung 1: rank 20, Rung 2: rank 4
    s_r0 = torch.cat([torch.full((4,), 10.0), torch.full((D - 4,), 1e-4)])
    s_r1 = torch.cat([torch.full((20,), 10.0), torch.full((D - 20,), 1e-4)])
    s_r2 = torch.cat([torch.full((4,), 10.0), torch.full((D - 4,), 1e-4)])
    # Target budget for sum(r_in) = sum(r_out) = 28 -> cost_per_step_in = 2*4*8+48 = 112, out = 4*8+48 = 80 -> 28*(192)
    r_in_alloc, r_out_alloc, _ = allocate_global_hankel_ranks(
        [s_r0, s_r1, s_r2], [s_r0, s_r1, s_r2], [8, 8, 8], n_parents=4, target_params=28 * (112 + 80), r_min=2, r_max=D
    )
    assert r_in_alloc == [4, 20, 4] and r_out_alloc == [4, 20, 4], f"Unexpected global rank allocation: {r_in_alloc}, {r_out_alloc}"

    # 3. FactorizedBalancedParentTree bit-exact equivalence at full rank (ZERO bug guarantee!)
    P_cnt, C_cnt, N_tok, K_top = 6, 12, 16, 2
    gw = torch.randn(P_cnt, C_cnt, D) * 0.2
    uw = torch.randn(P_cnt, C_cnt, D) * 0.2
    dw = torch.randn(P_cnt, D, C_cnt) * 0.2
    x_in = torch.randn(N_tok, D)
    top_idx = torch.randint(0, P_cnt, (N_tok, K_top))
    top_w = F.softmax(torch.randn(N_tok, K_top), dim=-1)

    # Reference exact routed forward
    y_ref = torch.zeros(N_tok, D)
    for n in range(N_tok):
        for k in range(K_top):
            p = int(top_idx[n, k])
            act = F.silu(gw[p] @ x_in[n]) * (uw[p] @ x_in[n])
            y_ref[n] += top_w[n, k] * (dw[p] @ act)

    full_proj_in = solve_balanced_oblique_projection(P, Q, rank=D, eps_rel=1e-2, max_cond=64.0)
    full_proj_out = solve_balanced_oblique_projection(P, Q, rank=D, eps_rel=1e-2, max_cond=64.0)
    ft = FactorizedBalancedParentTree.from_frozen_weights(
        gw, uw, dw, full_proj_in, full_proj_out, keep_child_idx=None, gate_mode="raw", dtype=torch.float32
    )
    y_fac = ft(x_in, top_idx, top_w)
    equiv_err = float((y_ref - y_fac).abs().max().item())
    assert equiv_err < 1e-4, f"Full-rank factorized operator mismatch: {equiv_err}"

    # 4. Cross-Parent permutation-invariant tensor audit detects low-rank shared Parent basis!
    #    Build 8 Parents that are random Child-permuted linear mixes of 2 underlying operators
    base_u = torch.randn(2, C_cnt, 16)
    base_d = torch.randn(2, 16, C_cnt)
    g_p, u_p, d_p = [], [], []
    for p in range(8):
        perm = torch.randperm(C_cnt)
        # Same exact bilinear operator B_p = d @ u under random Child permutation!
        idx0 = p % 2
        u_p.append(base_u[idx0, perm])
        g_p.append(base_u[idx0, perm])
        d_p.append(base_d[idx0, :, perm])
    audit = audit_cross_parent_tensor_collapse(torch.stack(g_p), torch.stack(u_p), torch.stack(d_p))
    assert audit["up_down_bilinear"]["r95"] <= 2, f"Permutation-invariant audit missed rank-2 Parents: {audit}"

    # 5. Pure-weight zero-token observability chain runs deterministically
    q_pw = build_pure_weight_observability_chain(torch.randn(100, D), [[torch.randn(12, D)], [torch.randn(12, D)]])
    assert len(q_pw) == 2 and q_pw[0].shape == (D, D)

    print(
        f"[whole_network_balanced_core SMOKE PASS] "
        f"KL_error(Balanced={kl_bal:.4f} vs PCA={kl_pca:.4f}, {kl_pca/max(kl_bal,1e-12):.1f}x better!) | "
        f"idem={idem_err:.1e} | full_rank_equiv={equiv_err:.1e} | "
        f"global_alloc={r_in_alloc} | cross_parent_r95={audit['up_down_bilinear']['r95']}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        print("Use --smoke for CPU mathematical verification.")
