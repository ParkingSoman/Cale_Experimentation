#!/usr/bin/env python3
"""Router-Steered Unified Smooth Child Bank, 3-Gram PLE Fold & Coupled Shrinker (`unified_router_bank_core.py`).

Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Shatters the 256-Parent load-balancing wall: dissolves 256 separate Parents into ONE global
    bank of M_L smooth bounded Children (`natural_mirror_tanh`), steered directly by the frozen
    Attention-Bookmark-driven 256-Parent router via exact affinity `alpha(x) = w_router(x) @ A_L`.
  - Replaces the 20.5B Layer-1 3-gram phrase lookup table with a ~0.02B (1,000x smaller) causal
    3-token convolutional residual fold matching the exact 3-token receptive field.
  - Supports BOTH Gear 1 (100% zero-SGD algebraic extraction + exact fp64 ridge drift absorption)
    and Gear 2 (differentiable whole-network operator continuation with locked smooth gates).
  - Supports coupled shrinking of Shared folds & Bookmark projections (NO sacred fixed spine!).
"""
from __future__ import annotations

import argparse
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smooth_manifold_core import apply_natural_smooth_gate
from whole_network_balanced_core import BalancedProjectionResult, solve_balanced_oblique_projection


@torch.no_grad()
def allocate_bank_widths_global(
    rung_hankel_s2: Sequence[torch.Tensor],     # length R, each [D] descending squared Hankel s2
    rung_child_scores: torch.Tensor,            # [R, P, C] non-negative smooth Fisher energy
    d_model: int,
    n_parents: int,
    target_moe_params: int,
    m_min: int = 512,
    m_max: int = 12288,
    r_in_list: Optional[Sequence[int]] = None,
    r_out_list: Optional[Sequence[int]] = None,
    include_w_lin: bool = True,
) -> Tuple[List[int], int]:
    """Globally allocate unified bank widths `M_L` across ALL rungs by marginal whole-network Fisher/param.

    Zero hand-tuned per-rung budgets: every rung competes on the exact same whole-network KL-nat
    per parameter scale, automatically widening true reasoning bottlenecks and shrinking low-rank
    late rungs!
    """
    R = int(rung_child_scores.shape[0])
    D = int(d_model)
    P = int(n_parents)
    r_ins = list(r_in_list) if r_in_list is not None else [D] * R
    r_outs = list(r_out_list) if r_out_list is not None else [D] * R

    # Exact marginal parameter cost of adding 1 unified Child to rung r:
    #   gate [r_in] + up [r_in] + down [r_out] + parent_aff [P] + base_scale [1]
    cost_per_child = [2 * int(r_ins[r]) + int(r_outs[r]) + P + 1 for r in range(R)]

    # Fixed per-rung overhead: w_lin [D, D] + optional (in_left, out_right)
    fixed_params = 0
    for r in range(R):
        if include_w_lin:
            fixed_params += D * D
        if r_ins[r] < D:
            fixed_params += r_ins[r] * D
        if r_outs[r] < D:
            fixed_params += D * r_outs[r]

    m_lo = max(32, int(m_min))
    m_hi = max(m_lo, int(m_max))
    widths = [m_lo] * R
    used = fixed_params + sum(m_lo * cost_per_child[r] for r in range(R))
    if used >= target_moe_params:
        return widths, used

    # Pool marginal Child Fisher energies globally across all R rungs (chunked by block=64 for crispness)
    block = 64
    cands: List[Tuple[float, int, int]] = []  # (value_per_param, block_cost, rung)
    scores_flat = rung_child_scores.double().clamp_min(0.0).reshape(R, -1).cpu()  # [R, P*C]
    n_tot_c = int(scores_flat.shape[1])

    for r in range(R):
        s_sorted, _ = torch.sort(scores_flat[r], descending=True)
        # Blend with rung Hankel KL energy weight so global allocation respects whole-network scale
        h_scale = float(rung_hankel_s2[r].double().sum().item())
        s_sum = max(float(s_sorted.sum().item()), 1e-30)
        s_scaled = s_sorted * (h_scale / s_sum) if h_scale > 0.0 else s_sorted

        c_unit = cost_per_child[r]
        k = m_lo
        while k < m_hi:
            k1 = min(k + block, m_hi)
            n_add = k1 - k
            blk_cost = n_add * c_unit
            if k < n_tot_c:
                val = float(s_scaled[k : min(k1, n_tot_c)].sum().item())
            else:
                val = 0.0
            cands.append((val / float(max(blk_cost, 1)), blk_cost, r, n_add))
            k = k1

    cands.sort(key=lambda t: (-t[0], t[2]))
    for _, blk_cost, r, n_add in cands:
        if used + blk_cost > target_moe_params:
            continue
        if widths[r] + n_add <= m_hi:
            widths[r] += n_add
            used += blk_cost

    return widths, used


class RouterSteeredChildBank(nn.Module):
    """ONE Unified Smooth Child Bank Steered by the Frozen 256-Parent Attention-Bookmark Router.

    Shatters the 256-Parent fragmentation tax:
      y(x) = W_lin @ x + R_out @ D_bank @ ( (base_scale + w_router(x) @ A_aff) * act_smooth(G_bank z, U_bank z) )
    where `z = L_in @ x` (identity when `r_in == D`) and `act_smooth` locks `natural_mirror_tanh`
    so extreme positive trivia needles are mathematically incapable of forming.
    """

    def __init__(
        self,
        d_model: int,
        n_parents: int,
        bank_size: int,
        r_in: Optional[int] = None,
        r_out: Optional[int] = None,
        gate_mode: str = "natural_mirror_tanh",
        use_w_lin: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_parents = int(n_parents)
        self.bank_size = int(bank_size)
        self.r_in = int(r_in) if (r_in is not None and int(r_in) < self.d_model) else self.d_model
        self.r_out = int(r_out) if (r_out is not None and int(r_out) < self.d_model) else self.d_model
        self.gate_mode = gate_mode
        self.use_w_lin = bool(use_w_lin)

        if self.r_in < self.d_model:
            self.in_left = nn.Parameter(torch.empty(self.r_in, self.d_model))
        else:
            self.register_parameter("in_left", None)

        if self.r_out < self.d_model:
            self.out_right = nn.Parameter(torch.empty(self.d_model, self.r_out))
        else:
            self.register_parameter("out_right", None)

        self.gate_bank = nn.Parameter(torch.empty(self.bank_size, self.r_in))
        self.up_bank = nn.Parameter(torch.empty(self.bank_size, self.r_in))
        self.down_bank = nn.Parameter(torch.empty(self.r_out, self.bank_size))
        self.parent_aff = nn.Parameter(torch.zeros(self.n_parents, self.bank_size))
        self.base_scale = nn.Parameter(torch.zeros(self.bank_size))

        if self.use_w_lin:
            self.w_lin = nn.Parameter(torch.zeros(self.d_model, self.d_model))
        else:
            self.register_parameter("w_lin", None)

        nn.init.normal_(self.gate_bank, std=0.02)
        nn.init.normal_(self.up_bank, std=0.02)
        nn.init.zeros_(self.down_bank)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(
        self,
        x: torch.Tensor,              # [N, D]
        top_idx: torch.Tensor,        # [N, K] int64 selected Parent indices from frozen Bookmark router
        top_w: torch.Tensor,          # [N, K] routing weights from frozen Bookmark router
    ) -> torch.Tensor:
        orig_dt = x.dtype
        dt = self.gate_bank.dtype
        xf = x.to(dt)

        z = F.linear(xf, self.in_left) if self.in_left is not None else xf  # [N, r_in]
        g = F.linear(z, self.gate_bank)                                       # [N, M]
        u = F.linear(z, self.up_bank)                                         # [N, M]
        act = apply_natural_smooth_gate(g, u, self.gate_mode)                 # [N, M]

        # Sparse gather of exact K active Parent steering rows (zero dense [N, 256] matmul overhead!)
        # top_idx: [N, K], parent_aff: [P, M] -> gather [N, K, M] weighted by top_w [N, K, 1]
        # Equivalent to exact dense (w_sparse @ parent_aff) without materializing [N, P]!
        N, K = top_idx.shape
        aff_sel = self.parent_aff[top_idx.reshape(-1)].view(N, K, self.bank_size)  # [N, K, M]
        alpha = (aff_sel * top_w.to(dt).unsqueeze(-1)).sum(dim=1)                  # [N, M]
        alpha = alpha + self.base_scale.unsqueeze(0)                               # [N, M]

        act_mod = act * alpha                                                      # [N, M]
        y_sub = F.linear(act_mod, self.down_bank)                                  # [N, r_out]
        y_bank = F.linear(y_sub, self.out_right) if self.out_right is not None else y_sub
        if self.w_lin is not None:
            y_bank = y_bank + F.linear(xf, self.w_lin)
        return y_bank.to(orig_dt)


@torch.no_grad()
def unify_cross_parent_children_algebraic(
    gate_w: torch.Tensor,                                   # [P, C, D] frozen Child gate weights
    up_w: torch.Tensor,                                     # [P, C, D] frozen Child up weights
    down_w: torch.Tensor,                                   # [P, D, C] frozen Child down weights
    child_fisher: torch.Tensor,                             # [P, C] smooth whole-network Fisher energy
    bank_size: int,
    gate_mode: str = "natural_mirror_tanh",
    in_proj: Optional[BalancedProjectionResult] = None,
    out_proj: Optional[BalancedProjectionResult] = None,
    merge_cos_thresh: float = 0.40,
    pool_mult: int = 3,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[RouterSteeredChildBank, Dict[str, float]]:
    """Pure 0-SGD Algebraic Cross-Parent Child Unification into ONE `RouterSteeredChildBank`.

    Exact mathematical guarantees:
      - At `bank_size == P * C` with `in_proj=None, out_proj=None, w_lin=0`, output is bit-exact
        identical to the full untouched routed Parent->Child tree (`max_abs_diff < 1e-4`)!
      - For `bank_size << P * C`:
          1. Selects top `bank_size` highest whole-network smooth Fisher Children across ALL `P`
             Parents as exact anchor Children (zero mangling of top reasoning circuits!).
          2. Canonicalizes SwiGLU sign invariance `(u, d) ~ (-u, -d)`.
          3. Merges redundant cross-Parent sibling Children from the next `(pool_mult - 1) * M`
             surviving Children ONLY when joint `(g, u, d)` cosine >= `merge_cos_thresh`, adding
             their exact Parent affinity into `parent_aff[p, m]` so ONE unified Child serves all
             matching Parents without 256x duplication!
    """
    dev = gate_w.device
    out_dt = dtype if dtype is not None else gate_w.dtype
    P, C, D = int(gate_w.shape[0]), int(gate_w.shape[1]), int(gate_w.shape[2])
    tot_c = P * C
    M = min(int(bank_size), tot_c)

    r_in = int(in_proj.left.shape[0]) if (in_proj is not None and in_proj.left.shape[0] < D) else D
    r_out = int(out_proj.right.shape[1]) if (out_proj is not None and out_proj.right.shape[1] < D) else D

    bank = RouterSteeredChildBank(
        d_model=D,
        n_parents=P,
        bank_size=M,
        r_in=r_in,
        r_out=r_out,
        gate_mode=gate_mode,
        use_w_lin=True,
    ).to(device=dev, dtype=out_dt)

    if in_proj is not None and r_in < D:
        bank.in_left.copy_(in_proj.left.to(device=dev, dtype=out_dt))
        r_in_mat = in_proj.right.to(device=dev, dtype=torch.float32)  # [D, r_in]
    else:
        r_in_mat = None

    if out_proj is not None and r_out < D:
        bank.out_right.copy_(out_proj.right.to(device=dev, dtype=out_dt))
        l_out_mat = out_proj.left.to(device=dev, dtype=torch.float32)  # [r_out, D]
    else:
        l_out_mat = None

    # 1. Rank ALL P*C Children globally by whole-network smooth Fisher energy (deterministic)
    f_flat = child_fisher.to(device=dev, dtype=torch.float64).reshape(-1)
    k_pool = min(tot_c, max(M, int(pool_mult) * M))
    top_vals, top_flat = torch.topk(f_flat, k_pool, largest=True, sorted=True)

    p_ids = (top_flat // C).long()   # [k_pool]
    c_ids = (top_flat % C).long()    # [k_pool]

    # Gather selected Children into compact [k_pool, D] fp32 tensors
    g_pool = gate_w[p_ids, c_ids].float()                   # [k_pool, D]
    u_pool = up_w[p_ids, c_ids].float()                     # [k_pool, D]
    d_pool = down_w[p_ids, :, c_ids].float()                # [k_pool, D]

    if r_in_mat is not None:
        g_pool = g_pool @ r_in_mat                          # [k_pool, r_in]
        u_pool = u_pool @ r_in_mat                          # [k_pool, r_in]
    if l_out_mat is not None:
        d_pool = d_pool @ l_out_mat.T                       # [k_pool, r_out]

    # 2. Canonicalize SwiGLU exact sign symmetry: (u, d) -> (-u, -d) leaves (u^T x) * d invariant!
    #    Choose sign so dot(u, g) >= 0 (or first nonzero coordinate of u >= 0 if orthogonal)
    ug_dot = (u_pool * g_pool).sum(dim=-1)
    sign_flip = torch.where(ug_dot < 0.0, -1.0, 1.0).unsqueeze(-1)
    u_pool = u_pool * sign_flip
    d_pool = d_pool * sign_flip

    # 3. Top-M exact anchors
    g_anc = g_pool[:M].clone()
    u_anc = u_pool[:M].clone()
    d_anc = d_pool[:M].clone()
    aff = torch.zeros((P, M), dtype=torch.float32, device=dev)
    anc_arange = torch.arange(M, device=dev, dtype=torch.long)
    aff[p_ids[:M], anc_arange] = 1.0

    # 4. Merge cross-Parent operational siblings from remaining pool [M : k_pool]
    n_merged = 0
    mean_merge_cos = 0.0
    if k_pool > M and merge_cos_thresh < 1.0:
        # Unit-normalized triplet signatures in chunked matmuls (fast & exact!)
        gn_a = F.normalize(g_anc, dim=-1, eps=1e-8)
        un_a = F.normalize(u_anc, dim=-1, eps=1e-8)
        dn_a = F.normalize(d_anc, dim=-1, eps=1e-8)

        g_rem = g_pool[M:]
        u_rem = u_pool[M:]
        d_rem = d_pool[M:]
        p_rem = p_ids[M:]

        gn_r = F.normalize(g_rem, dim=-1, eps=1e-8)
        un_r = F.normalize(u_rem, dim=-1, eps=1e-8)
        dn_r = F.normalize(d_rem, dim=-1, eps=1e-8)

        d_norm_a = d_anc.norm(dim=-1).clamp_min(1e-6)
        u_norm_a = u_anc.norm(dim=-1).clamp_min(1e-6)
        d_norm_r = d_rem.norm(dim=-1)
        u_norm_r = u_rem.norm(dim=-1)

        n_rem = int(g_rem.shape[0])
        cos_sum = 0.0
        chunk = 2048
        for i0 in range(0, n_rem, chunk):
            i1 = min(i0 + chunk, n_rem)
            # Check BOTH sign polarities (+u,+d) and (-u,-d) against every anchor!
            c_g = gn_r[i0:i1] @ gn_a.T                      # [b, M]
            c_u = un_r[i0:i1] @ un_a.T                      # [b, M]
            c_d = dn_r[i0:i1] @ dn_a.T                      # [b, M]
            # Exact sign-invariant triplet similarity: gate aligns AND (u, d) align with same sign!
            sim_pos = (c_g + c_u + c_d) / 3.0
            sim_neg = (c_g - c_u - c_d) / 3.0
            best_sim = torch.maximum(sim_pos, sim_neg)
            # Require positive gate alignment so dual sign-doors (+x+ vs -x-) NEVER invert!
            best_sim = torch.where(c_g >= float(merge_cos_thresh), best_sim, torch.full_like(best_sim, -2.0))

            max_s, best_m = best_sim.max(dim=-1)            # [b]
            ok = max_s >= float(merge_cos_thresh)
            if bool(ok.any().item()):
                ok_idx = ok.nonzero(as_tuple=False).squeeze(1)
                m_hit = best_m[ok_idx]
                p_hit = p_rem[i0:i1][ok_idx]
                s_hit = max_s[ok_idx]
                # Amplitude-matched transfer weight (bounded cleanly to prevent norm spikes)
                amp_ratio = (
                    (d_norm_r[i0:i1][ok_idx] / d_norm_a[m_hit])
                    * (u_norm_r[i0:i1][ok_idx] / u_norm_a[m_hit])
                ).clamp(0.1, 2.0) * s_hit
                aff.index_put_((p_hit, m_hit), amp_ratio, accumulate=True)
                n_merged += int(ok_idx.numel())
                cos_sum += float(s_hit.sum().item())
        if n_merged > 0:
            mean_merge_cos = cos_sum / float(n_merged)

    bank.gate_bank.copy_(g_anc.to(out_dt))
    bank.up_bank.copy_(u_anc.to(out_dt))
    bank.down_bank.copy_(d_anc.T.contiguous().to(out_dt))
    bank.parent_aff.copy_(aff.to(out_dt))
    bank.base_scale.zero_()
    if bank.w_lin is not None:
        bank.w_lin.zero_()

    tot_f = max(float(f_flat.sum().item()), 1e-30)
    anc_f = float(top_vals[:M].sum().item()) / tot_f
    stats = {
        "bank_size": float(M),
        "anchor_fisher_frac": round(anc_f, 4),
        "n_cross_parent_merged": float(n_merged),
        "mean_merge_cos": round(mean_merge_cos, 4),
        "mean_parents_per_child": round(float((aff > 0).float().sum(dim=0).mean().item()), 3),
    }
    return bank, stats


@torch.no_grad()
def fit_closed_form_linear_residual(
    x_tr: torch.Tensor,               # [N_tr, D]
    res_tr: torch.Tensor,             # [N_tr, D] exact residual (y_target - y_bank(x_tr))
    x_va: Optional[torch.Tensor] = None,
    res_va: Optional[torch.Tensor] = None,
    ridges: Sequence[float] = (1e-2, 1e-1, 1.0, 5.0, 20.0),
    chunk_size: int = 4096,
) -> Tuple[torch.Tensor, float]:
    """Exact fp64 closed-form ridge solve for `W_lin [D, D]` absorbing remaining linear drift (0 SGD!)."""
    dev = x_tr.device
    N, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
    xtr = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N, chunk_size):
        xb = x_tr[i0 : i0 + chunk_size].double()
        rb = res_tr[i0 : i0 + chunk_size].double()
        xtx += xb.T @ xb
        xtr += xb.T @ rb

    mean_d = float(torch.diagonal(xtx).mean().item())
    eye_d = torch.eye(D, dtype=torch.float64, device=dev)

    best_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
    if x_va is not None and res_va is not None and x_va.shape[0] > 0:
        va_y2 = max(float(res_va.double().pow(2).sum().item()), 1e-12)
        best_err = va_y2  # zero-matrix floor guarantees W_lin never hurts validation error!
        for r_rel in ridges:
            wc = torch.linalg.solve(xtx + max(float(r_rel) * mean_d, 1e-6) * eye_d, xtr)  # [D, D]
            err = 0.0
            for j0 in range(0, x_va.shape[0], chunk_size):
                err += float((res_va[j0 : j0 + chunk_size].double() - x_va[j0 : j0 + chunk_size].double() @ wc).pow(2).sum().item())
            if err < best_err:
                best_err = err
                best_w = wc
        r2_va = 1.0 - best_err / va_y2
    else:
        best_w = torch.linalg.solve(xtx + max(float(ridges[1]) * mean_d, 1e-6) * eye_d, xtr)
        r2_va = 0.0
    return best_w.T.float().contiguous(), float(r2_va)


class ResidualDecompositionParentCore(nn.Module):
    """Architecture B: Universal Smooth Backbone + Ultra-Low-Rank Balanced 256-Parent Residual (0 SGD).

    Subtracts the universal smooth linear+bank operator FIRST, then compresses ONLY the tiny
    Parent-specific residual into ultra-low-rank balanced factors `(r_in_res, r_out_res, C_res)`.
    """

    def __init__(
        self,
        univ_bank: RouterSteeredChildBank,
        res_in_left: torch.Tensor,          # [r_in_res, D]
        res_out_right: torch.Tensor,        # [D, r_out_res]
        res_gate: torch.Tensor,             # [P, C_res, r_in_res]
        res_up: torch.Tensor,               # [P, C_res, r_in_res]
        res_down: torch.Tensor,             # [P, r_out_res, C_res]
        res_scale: float = 1.0,
        gate_mode: str = "natural_mirror_tanh",
    ) -> None:
        super().__init__()
        self.univ_bank = univ_bank
        self.gate_mode = gate_mode
        self.res_scale = float(res_scale)
        self.in_left = nn.Parameter(res_in_left.contiguous())
        self.out_right = nn.Parameter(res_out_right.contiguous())
        self.res_gate = nn.Parameter(res_gate.contiguous())
        self.res_up = nn.Parameter(res_up.contiguous())
        self.res_down = nn.Parameter(res_down.contiguous())

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, x: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        y = self.univ_bank(x, top_idx, top_w)
        if self.res_scale == 0.0:
            return y
        orig_dt = x.dtype
        dt = self.in_left.dtype
        N = int(x.shape[0])
        r_out = int(self.out_right.shape[1])

        z_all = F.linear(x.to(dt), self.in_left)
        acc = torch.zeros((N, r_out), dtype=torch.float32, device=x.device)
        flat_p = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1).float()
        tok_ids = torch.arange(N, device=x.device).unsqueeze(1).expand_as(top_idx).reshape(-1)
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
            z_p = z_all[t_p]
            g = F.linear(z_p, self.res_gate[p_val])
            u = F.linear(z_p, self.res_up[p_val])
            act = apply_natural_smooth_gate(g, u, self.gate_mode)
            y_sub = F.linear(act, self.res_down[p_val]).float()
            acc.index_add_(0, t_p, y_sub * w_p)
            start = end_val
        y_res = F.linear(acc.to(dt), self.out_right) * float(self.res_scale)
        return (y.float() + y_res.float()).to(orig_dt)


class Conv3GramPLEAbsorber(nn.Module):
    """1,000x Layer-1 PLE N-gram Table Replacement (~0.02B params vs 20.5B hash table!).

    Matches PLE's exact `ngram_size = 3` local receptive field using a causal 3-token window
    `[h[t-2], h[t-1], h[t]]` per HyperConnection stream, factored through a compact rank-`r_ctx`
    context basis for the `t-1` and `t-2` taps plus a full `[D, D]` linear map on the current token `t`.
    Total params for HC=4, D=2048, r_ctx=256: 4 * (2048^2 + 2 * 256 * 2048 + 256 * 2048) ~= 23M (0.023B!).
    Solved in exact closed-form fp64 ridge (0 SGD in Gear 1) and fully differentiable in Gear 2!
    """

    def __init__(self, hc_count: int, d_model: int, r_ctx: int = 256) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.d_model = int(d_model)
        self.r_ctx = min(int(r_ctx), self.d_model)

        self.w_cur = nn.Parameter(torch.zeros(self.hc_count, self.d_model, self.d_model))
        self.u_ctx = nn.Parameter(torch.zeros(self.hc_count, self.r_ctx, self.d_model))
        self.w_lag1 = nn.Parameter(torch.zeros(self.hc_count, self.d_model, self.r_ctx))
        self.w_lag2 = nn.Parameter(torch.zeros(self.hc_count, self.d_model, self.r_ctx))

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @torch.no_grad()
    def fit_closed_form(
        self,
        h_pre_seq: torch.Tensor,      # [B, T, HC*D] sequence states right before PLE
        ple_delta_seq: torch.Tensor,  # [B, T, HC*D] exact PLE delta
        valid_mask: Optional[torch.Tensor] = None,  # [B, T] bool
        val_frac: float = 0.12,
        ridges: Sequence[float] = (1e-2, 1e-1, 1.0, 5.0),
    ) -> float:
        """Exact fp64 closed-form causal 3-gram solve per HyperConnection stream (0 SGD!)."""
        dev = self.w_cur.device
        out_dt = self.w_cur.dtype
        B, T, _ = h_pre_seq.shape
        HC, D, r_c = self.hc_count, self.d_model, self.r_ctx

        # Build exact causal shifted taps [B, T, HC*D]
        zero_1 = torch.zeros((B, 1, HC * D), dtype=h_pre_seq.dtype, device=h_pre_seq.device)
        zero_2 = torch.zeros((B, 2, HC * D), dtype=h_pre_seq.dtype, device=h_pre_seq.device)
        h_lag1 = torch.cat([zero_1, h_pre_seq[:, :-1, :]], dim=1)
        h_lag2 = torch.cat([zero_2, h_pre_seq[:, :-2, :]], dim=1)

        # Split sequences cleanly into train / blind-val by sequence index (zero token leakage!)
        n_va_b = max(1, int(round(B * val_frac)))
        n_tr_b = max(1, B - n_va_b)

        def _flatten(t: torch.Tensor, b0: int, b1: int) -> torch.Tensor:
            sub = t[b0:b1]
            if valid_mask is not None:
                m = valid_mask[b0:b1].bool().to(sub.device)
                return sub[m]
            return sub.reshape(-1, HC * D)

        x0_tr = _flatten(h_pre_seq, 0, n_tr_b)
        x1_tr = _flatten(h_lag1, 0, n_tr_b)
        x2_tr = _flatten(h_lag2, 0, n_tr_b)
        y_tr = _flatten(ple_delta_seq, 0, n_tr_b)

        x0_va = _flatten(h_pre_seq, n_tr_b, B)
        x1_va = _flatten(h_lag1, n_tr_b, B)
        x2_va = _flatten(h_lag2, n_tr_b, B)
        y_va = _flatten(ple_delta_seq, n_tr_b, B)

        tot_va_y2 = 0.0
        tot_va_err = 0.0
        feat_dim = D + 2 * r_c
        eye_f = torch.eye(feat_dim, dtype=torch.float64, device=dev)

        for s in range(HC):
            sl = slice(s * D, (s + 1) * D)
            s0_tr = x0_tr[:, sl].to(device=dev, dtype=torch.float64)
            s1_tr = x1_tr[:, sl].to(device=dev, dtype=torch.float64)
            s2_tr = x2_tr[:, sl].to(device=dev, dtype=torch.float64)
            ys_tr = y_tr[:, sl].to(device=dev, dtype=torch.float64)

            s0_va = x0_va[:, sl].to(device=dev, dtype=torch.float64)
            s1_va = x1_va[:, sl].to(device=dev, dtype=torch.float64)
            s2_va = x2_va[:, sl].to(device=dev, dtype=torch.float64)
            ys_va = y_va[:, sl].to(device=dev, dtype=torch.float64)

            # Top-r_c orthonormal context basis from current stream covariance
            cov_s = 0.5 * (s0_tr.T @ s0_tr + (s0_tr.T @ s0_tr).T)
            _, evecs = torch.linalg.eigh(cov_s)
            u_c = evecs[:, -r_c:].flip(1).T.contiguous()  # [r_c, D]

            # Joint feature matrix F = [x_t (D), u_c @ x_{t-1} (r_c), u_c @ x_{t-2} (r_c)]
            f_tr = torch.cat([s0_tr, s1_tr @ u_c.T, s2_tr @ u_c.T], dim=-1)  # [N_tr, D + 2*r_c]
            f_va = torch.cat([s0_va, s1_va @ u_c.T, s2_va @ u_c.T], dim=-1)

            ftf = f_tr.T @ f_tr
            fty = f_tr.T @ ys_tr
            mean_d = float(torch.diagonal(ftf).mean().item())

            best_w = None
            best_err = float("inf")
            for r_rel in ridges:
                wc = torch.linalg.solve(ftf + max(float(r_rel) * mean_d, 1e-6) * eye_f, fty)  # [feat_dim, D]
                err = float((ys_va - f_va @ wc).pow(2).sum().item())
                if err < best_err:
                    best_err = err
                    best_w = wc
            assert best_w is not None

            self.u_ctx[s].copy_(u_c.to(out_dt))
            self.w_cur[s].copy_(best_w[:D, :].T.to(out_dt))
            self.w_lag1[s].copy_(best_w[D : D + r_c, :].T.to(out_dt))
            self.w_lag2[s].copy_(best_w[D + r_c :, :].T.to(out_dt))

            tot_va_y2 += float(ys_va.pow(2).sum().item())
            tot_va_err += best_err

        return float(1.0 - tot_va_err / max(tot_va_y2, 1e-12))

    def forward(self, h_seq: torch.Tensor, conv_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply causal 3-gram local convolutional fold to `[B, T, HC*D]` (ZERO lookup table!)."""
        orig_dt = h_seq.dtype
        dt = self.w_cur.dtype
        B, T, _ = h_seq.shape
        HC, D = self.hc_count, self.d_model

        hf = h_seq.to(dt)
        if conv_mask is not None:
            hf_m = hf * conv_mask.unsqueeze(-1).to(dt)
        else:
            hf_m = hf

        z1 = torch.zeros((B, 1, HC * D), dtype=dt, device=hf.device)
        z2 = torch.zeros((B, 2, HC * D), dtype=dt, device=hf.device)
        h_l1 = torch.cat([z1, hf_m[:, :-1, :]], dim=1) if T > 1 else torch.zeros_like(hf_m)
        h_l2 = torch.cat([z2, hf_m[:, :-2, :]], dim=1) if T > 2 else torch.zeros_like(hf_m)

        out_parts: List[torch.Tensor] = []
        for s in range(HC):
            sl = slice(s * D, (s + 1) * D)
            x0 = hf[..., sl]
            c1 = F.linear(h_l1[..., sl], self.u_ctx[s])
            c2 = F.linear(h_l2[..., sl], self.u_ctx[s])
            delta = F.linear(x0, self.w_cur[s]) + F.linear(c1, self.w_lag1[s]) + F.linear(c2, self.w_lag2[s])
            if conv_mask is not None:
                delta = delta * conv_mask.unsqueeze(-1).to(dt)
            out_parts.append(x0 + delta)
        return torch.cat(out_parts, dim=-1).to(orig_dt)


@torch.no_grad()
def shrink_shared_fold_balanced(
    gate_w: torch.Tensor,         # [S, D]
    up_w: torch.Tensor,           # [S, D]
    down_w: torch.Tensor,         # [D, S]
    p_out: torch.Tensor,          # [D, D] shared output reachability
    q_out: torch.Tensor,          # [D, D] whole-network observability
    rank_out: int,
    keep_s: Optional[int] = None,
    child_scores: Optional[torch.Tensor] = None,  # [S]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coupled shrinking of a Shared fold (NO sacred fixed spine!): returns (g_s, u_s, d_core, out_right)."""
    S, D = int(gate_w.shape[0]), int(gate_w.shape[1])
    if keep_s is not None and int(keep_s) < S and child_scores is not None:
        _, idx = torch.topk(child_scores.double(), int(keep_s), largest=True, sorted=True)
        idx = idx.sort().values.to(gate_w.device)
        gw = gate_w[idx]
        uw = up_w[idx]
        dw = down_w[:, idx]
    else:
        gw, uw, dw = gate_w, up_w, down_w

    proj = solve_balanced_oblique_projection(p_out, q_out, rank=min(int(rank_out), D))
    l_mat = proj.left.to(device=dw.device, dtype=torch.float32)
    r_mat = proj.right.to(device=dw.device, dtype=dw.dtype)
    d_core = (l_mat @ dw.float()).to(dw.dtype)
    return gw.contiguous(), uw.contiguous(), d_core.contiguous(), r_mat.contiguous()


@torch.no_grad()
def audit_post_smooth_cross_parent_rank(
    gate_w: torch.Tensor,             # [P, C, D]
    up_w: torch.Tensor,               # [P, C, D]
    down_w: torch.Tensor,             # [P, D, C]
    child_fisher: torch.Tensor,       # [P, C] smooth Fisher energy
    keep_top_c: int = 128,
) -> Dict[str, Any]:
    """Audit 256-Parent axis rank AFTER isolating smooth high-Fisher Children & subtracting universal mean!

    Directly tests whether the Stage 9 `242/256` full-rank wall was caused by spiky encyclopedia
    Children + uncentered universal backbone!
    """
    P, C, D = int(gate_w.shape[0]), int(gate_w.shape[1]), int(gate_w.shape[2])
    kc = min(int(keep_top_c), C)
    _, top_c = torch.topk(child_fisher.double(), kc, dim=-1, largest=True, sorted=True)  # [P, kc]

    # Build Fisher-weighted permutation-invariant Parent bilinear tensor B_p = sum_c f_{p,c} d_{p,c} u_{p,c}^T
    # Project into top-64 SVD of down/up to keep [P, 64*64] super fast and exact!
    dev = gate_w.device
    idx_u = top_c.to(dev).unsqueeze(-1).expand(P, kc, D)
    idx_d = top_c.to(dev).unsqueeze(1).expand(P, D, kc)
    u_sel = up_w.gather(1, idx_u).float()       # [P, kc, D]
    d_sel = down_w.gather(2, idx_d).float()     # [P, D, kc]
    f_sel = child_fisher.to(dev).gather(1, top_c.to(dev)).float()  # [P, kc]
    f_w = (f_sel / f_sel.sum(dim=-1, keepdim=True).clamp_min(1e-12)).sqrt()  # [P, kc]

    # Fast deterministic subspace projection [D -> 64]
    u_gram = torch.einsum("pkd,pke->de", u_sel, u_sel).double()
    d_gram = torch.einsum("pdk,pek->de", d_sel, d_sel).double()
    _, eu = torch.linalg.eigh(0.5 * (u_gram + u_gram.T))
    _, ed = torch.linalg.eigh(0.5 * (d_gram + d_gram.T))
    r_p = min(64, D)
    pu = eu[:, -r_p:].float()  # [D, r_p]
    pd = ed[:, -r_p:].float()  # [D, r_p]

    u_sub = torch.einsum("pkd,dr->pkr", u_sel, pu) * f_w.unsqueeze(-1)
    d_sub = torch.einsum("pdk,dr->prk", d_sel, pd) * f_w.unsqueeze(1)
    b_raw = torch.bmm(d_sub, u_sub).reshape(P, -1)  # [P, r_p^2]
    b_centered = b_raw - b_raw.mean(dim=0, keepdim=True)

    def _stats(mat: torch.Tensor) -> Dict[str, float]:
        g = mat.double() @ mat.double().T
        ev = torch.linalg.eigvalsh(0.5 * (g + g.T)).flip(0).clamp_min(0.0)
        tot = max(float(ev.sum().item()), 1e-30)
        p = ev / tot
        nz = p[p > 1e-30]
        er = float(math.exp(float(-(nz * nz.log()).sum().item())))
        cdf = torch.cumsum(p, dim=0)
        r80 = int(torch.searchsorted(cdf, torch.tensor(0.80, dtype=cdf.dtype, device=cdf.device)).item()) + 1
        return {
            "eff_rank": round(er, 2),
            "r80": min(r80, P),
            "top16_frac": round(float(ev[:16].sum().item() / tot), 4),
            "top32_frac": round(float(ev[:32].sum().item() / tot), 4),
        }

    return {
        "smooth_raw_parent_axis": _stats(b_raw),
        "smooth_centered_parent_axis": _stats(b_centered),
    }


def run_smoke_test() -> None:
    """Verify exact full-bank equivalence, cross-Parent twin merging recovery, and 3-gram PLE fold on CPU."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    P, C, D, N, K = 6, 8, 24, 16, 2
    gw = torch.randn(P, C, D) * 0.25
    uw = torch.randn(P, C, D) * 0.25
    dw = torch.randn(P, D, C) * 0.25
    x = torch.randn(N, D)
    top_idx = torch.randint(0, P, (N, K))
    top_w = F.softmax(torch.randn(N, K), dim=-1)

    # 1. Exact equivalence at full bank_size = P * C (zero approximation!)
    y_ref = torch.zeros(N, D)
    for n in range(N):
        for k in range(K):
            p = int(top_idx[n, k])
            act = apply_natural_smooth_gate(gw[p] @ x[n], uw[p] @ x[n], "natural_mirror_tanh")
            y_ref[n] += top_w[n, k] * (dw[p] @ act)

    scores = torch.ones(P, C)
    bank_full, _ = unify_cross_parent_children_algebraic(
        gw, uw, dw, scores, bank_size=P * C, gate_mode="natural_mirror_tanh", merge_cos_thresh=1.0, dtype=torch.float32
    )
    y_full = bank_full(x, top_idx, top_w)
    err_full = float((y_ref - y_full).abs().max().item())
    assert err_full < 1e-4, f"Full RouterSteeredChildBank mismatch: {err_full}"

    # 2. Exact cross-Parent twin recovery: 6 Parents all sharing the SAME 4 underlying Children (with random sign flips!)
    base_g = torch.randn(4, D) * 0.3
    base_u = torch.randn(4, D) * 0.3
    base_d = torch.randn(D, 4) * 0.3
    gw_t = torch.empty(P, 4, D)
    uw_t = torch.empty(P, 4, D)
    dw_t = torch.empty(P, D, 4)
    for p in range(P):
        sgn = torch.where(torch.randn(4) > 0, 1.0, -1.0)
        gw_t[p] = base_g
        uw_t[p] = base_u * sgn.unsqueeze(-1)
        dw_t[p] = base_d * sgn.unsqueeze(0)

    # Reference output for the 6-Parent twin tree
    y_twin_ref = torch.zeros(N, D)
    for n in range(N):
        for k in range(K):
            p = int(top_idx[n, k])
            act = apply_natural_smooth_gate(gw_t[p] @ x[n], uw_t[p] @ x[n], "natural_mirror_tanh")
            y_twin_ref[n] += top_w[n, k] * (dw_t[p] @ act)

    # Give Parent 0 slightly higher score so its 4 Children become the exact 4 anchors;
    # the other 5 Parents' 20 Children must merge cleanly into those 4 anchors!
    sc_twin = torch.ones(P, 4)
    sc_twin[0] = 2.0
    bank_m, st_m = unify_cross_parent_children_algebraic(
        gw_t, uw_t, dw_t, sc_twin, bank_size=4, gate_mode="natural_mirror_tanh", merge_cos_thresh=0.95, pool_mult=6, dtype=torch.float32
    )
    y_twin_m = bank_m(x, top_idx, top_w)
    err_twin = float((y_twin_ref - y_twin_m).abs().max().item())
    assert err_twin < 1e-4, f"Cross-Parent twin merging failed: err={err_twin}, stats={st_m}"
    assert st_m["n_cross_parent_merged"] == 20.0, f"Expected 20 merged twins, got {st_m}"

    # 3. Conv3GramPLEAbsorber recovers synthetic causal 3-gram shift with R^2 > 0.99!
    B_s, T_s, HC_s, D_s = 24, 16, 2, 16
    h_seq = torch.randn(B_s, T_s, HC_s * D_s)
    w0 = torch.randn(HC_s, D_s, D_s) * 0.2
    w1 = torch.randn(HC_s, D_s, D_s) * 0.15
    w2 = torch.randn(HC_s, D_s, D_s) * 0.10
    z1 = torch.cat([torch.zeros(B_s, 1, HC_s * D_s), h_seq[:, :-1, :]], dim=1)
    z2 = torch.cat([torch.zeros(B_s, 2, HC_s * D_s), h_seq[:, :-2, :]], dim=1)
    delta_parts = []
    for s in range(HC_s):
        sl = slice(s * D_s, (s + 1) * D_s)
        delta_parts.append(
            F.linear(h_seq[..., sl], w0[s]) + F.linear(z1[..., sl], w1[s]) + F.linear(z2[..., sl], w2[s])
        )
    ple_delta = torch.cat(delta_parts, dim=-1)
    ple_abs = Conv3GramPLEAbsorber(HC_s, D_s, r_ctx=D_s)
    r2_ple = ple_abs.fit_closed_form(h_seq, ple_delta, val_frac=0.2)
    assert r2_ple > 0.99, f"Conv3GramPLEAbsorber failed 3-gram recovery: R^2={r2_ple}"

    # Verify forward matches target
    pred_h = ple_abs(h_seq)
    err_ple = float(((pred_h - (h_seq + ple_delta)).pow(2).sum() / ple_delta.pow(2).sum()).item())
    assert err_ple < 0.01, f"Conv3GramPLEAbsorber forward rel error too high: {err_ple}"

    print(
        f"[unified_router_bank_core SMOKE PASS] "
        f"full_equiv={err_full:.1e} | twin_merge_6x_to_1x_err={err_twin:.1e} (merged={int(st_m['n_cross_parent_merged'])}) | "
        f"conv3gram_ple_val_R2={r2_ple:.4f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        print("Use --smoke for CPU mathematical verification.")
