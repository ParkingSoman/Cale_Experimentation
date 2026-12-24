#!/usr/bin/env python3
"""Iteration 33 (10,000x Breakthrough Microscope!):
Static Lexical Identity vs Pure Contextual Reasoning Decomposition + Exact Zero-SGD Sobolev Contextual Jacobian Solver!

Directly tests the seismic physical discovery from Iteration 32:
  - In Iteration 32, `C0_UniSwiGLU` got uncentered `ReasDec R2 = +0.7115` on `L15`, YET **CENTERED `R2_J = -0.3492`**!
  - Why? Because `~90%` of variance across corpus tokens is **Static Lexical Identity** (`bar_y(tok_id)`), while the
    actual **Contextual Reasoning Answer Signal** (`y_t - bar_y(tok_id)`, e.g. `Ciro` vs `Bram` vs `14` at `\n` after `assistant`)
    is a small contextual delta `nabla F(x) * delta_ctx` that ordinary token-MSE completely ignores!

In ~5 minutes on A100 (strictly on 100% Public Clean River `alpaca-cleaned + TinyStories + Python stdlib`, ZERO puzzle cousins!):
  PART 1 — Exact Orthogonal Lexical vs Contextual Physics Decomposition (`L04, L15, L20, L28`):
    - Measures exact variance split `Var(bar_x(tok_id))` vs `Var(x - bar_x(tok_id))` and `Var(bar_y)` vs `Var(y - bar_y)`.
    - Measures effective rank of `x_lex -> y_lex` vs `delta_ctx -> delta_y_ctx`!
    - Checks **Oracle Smooth Targets (`Soft_T0.35`, `Soft_T0.50`, `Soft_T0.75`) vs Raw 35B** on **CENTERED `ReasDec`** vs **CENTERED `TrivDec`**!
  PART 2 — Exact Zero-SGD Sobolev Contextual Jacobian Solver Bake-Off (`L15` & `L28`, `<= 33M` params, `0` extra runtime params!):
    - `S0_Baseline_UniSwiGLU` (`33.0M`, standard token MSE, `beta = 0`)
    - `S1_Sobolev_Beta4_UniSwiGLU` (`33.0M`, `0` extra params! Minimizes `||e||^2 + 4.0 * ||C e||^2` EXACTLY across `W_0, D, G, U, R` + paired contextual-covariance Jacobian draws!)
    - `S2_Sobolev_Beta12_UniSwiGLU` (`33.0M`, `0` extra params! Aggressive `beta = 12.0` contextual Jacobian priority!)
    - `S3_Sobolev_Beta12_Plus_CtxCovPairs` (`33.0M`, `0` extra params! Adds paired antithetic draws `(x_i, x_i + 0.25 * delta_ctx)` along true within-token contextual covariance `Sigma_ctx`!)
    - `S4_DualInput_WlexEmb_Sobolev` (`33.0M` matched budget: `W_lex * embed_tokens[id]` soaks up static lexical identity + Sobolev `UniSwiGLU M=3904` handles contextual reasoning!)
    Evaluates ALL 5 on BOTH Uncentered AND **STRICTLY CENTERED** `CalOOD_Ctx`, `ReasBody_Ctx`, `ReasDec_Centered`, `ReasDec_J`, and `TrivDec_Centered`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter32_smooth_chart_atlas_and_causal_j_xray import eval_causal_and_euclid_metrics  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import PUBLIC_RIVER_CACHE, build_or_load_public_clean_river  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv, spectrum_summary_from_evals  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    capped_silu_and_deriv,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


# ---------------------------------------------------------------------------
# 1. Exact Orthogonal Within-Group Centering Operator `C` (`C^T = C, C^2 = C`)
# ---------------------------------------------------------------------------

class GroupCenterOp:
    """Exact orthogonal projection `C` subtracting per-group mean on groups with count >= 2 (`0` on singletons).

    Because `C^T = C` and `C^2 = C`:
      - `S = I + beta * C` is exact symmetric positive definite (`S >= I`).
      - `S^{1/2} = I + (sqrt(1 + beta) - 1) * C` is its exact symmetric square root!
      - Applying `C` to `[N, K]` takes < 0.5 ms on A100 via `index_add_`!
    """

    def __init__(self, group_ids: torch.Tensor) -> None:
        dev = group_ids.device
        uniq, inv, cnts = torch.unique(group_ids.long(), return_inverse=True, return_counts=True)
        self.N = int(group_ids.shape[0])
        self.G = int(uniq.shape[0])
        self.inv = inv.to(dev)                       # [N] in 0..G-1
        self.cnts = cnts.float().to(dev)             # [G]
        self.valid_g = (cnts >= 2).to(dev)           # [G] bool
        self.valid_tok = self.valid_g[self.inv]      # [N] bool
        self.inv_cnt = torch.where(self.valid_g, 1.0 / self.cnts.clamp_min(1.0), torch.zeros_like(self.cnts))
        self.n_multi = int(self.valid_g.sum().item())
        if self.n_multi > 0:
            remap = torch.full((self.G,), -1, dtype=torch.long, device=dev)
            remap[self.valid_g] = torch.arange(self.n_multi, dtype=torch.long, device=dev)
            self.multi_inv = remap[self.inv]         # [N] in -1..n_multi-1
            self.multi_inv_cnt = (1.0 / self.cnts[self.valid_g]).contiguous()
        else:
            self.multi_inv = torch.full((self.N,), -1, dtype=torch.long, device=dev)
            self.multi_inv_cnt = torch.empty((0,), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def apply_C(self, M: torch.Tensor) -> torch.Tensor:
        """Return `C @ M` (`[N, K]`): `M_i - mean_{j in g(i)} M_j` for groups with `count >= 2`, else `0`."""
        K = int(M.shape[1])
        sums = torch.zeros((self.G, K), dtype=torch.float32, device=M.device)
        sums.index_add_(0, self.inv, M.float())
        means = sums * self.inv_cnt.unsqueeze(1)
        out = M.float() - means[self.inv]
        return out * self.valid_tok.unsqueeze(1).float()

    @torch.no_grad()
    def apply_S(self, M: torch.Tensor, beta: float) -> torch.Tensor:
        """Return `(I + beta * C) @ M`."""
        if beta <= 0.0:
            return M.float()
        return M.float() + float(beta) * self.apply_C(M)

    @torch.no_grad()
    def apply_S_half(self, M: torch.Tensor, beta: float) -> torch.Tensor:
        """Return `(I + beta * C)^{1/2} @ M = M + (sqrt(1 + beta) - 1) * C(M)`."""
        if beta <= 0.0:
            return M.float()
        c = math.sqrt(1.0 + float(beta)) - 1.0
        return M.float() + c * self.apply_C(M)


@torch.no_grad()
def eval_centered_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, group_op: Optional[GroupCenterOp] = None) -> Dict[str, float]:
    """Evaluate BOTH uncentered R2 AND strictly centered contextual R2 (either global-mean or per-token-group centered!)."""
    m_raw = eval_field_metrics(y_true, y_pred)
    if group_op is not None:
        yt_c = group_op.apply_C(y_true)
        yp_c = group_op.apply_C(y_pred)
        m_ctx = eval_field_metrics(yt_c[group_op.valid_tok], yp_c[group_op.valid_tok])
        return {"r2": round(float(m_raw["r2"]), 4), "r2_ctx": round(float(m_ctx["r2"]), 4), "cos_ctx": round(float(m_ctx["cos"]), 4)}
    yt_c = y_true.float() - y_true.float().mean(dim=0, keepdim=True)
    yp_c = y_pred.float() - y_pred.float().mean(dim=0, keepdim=True)
    # Note: compare actual error (y_true - y_pred) against centered variance (y_true - mean(y_true))!
    err_sq = float((y_true.float() - y_pred.float()).pow(2).sum().item())
    err_c_sq = float((yt_c - yp_c).pow(2).sum().item())
    var_sq = max(float(yt_c.pow(2).sum().item()), 1e-12)
    cos_c = float(F.cosine_similarity(yt_c.reshape(-1), yp_c.reshape(-1), dim=0).item())
    return {
        "r2": round(float(m_raw["r2"]), 4),
        "r2_tot_vs_var": round(1.0 - err_sq / var_sq, 4),
        "r2_delta": round(1.0 - err_c_sq / var_sq, 4),
        "cos_delta": round(cos_c, 4),
    }


@torch.no_grad()
def build_contextual_pair_batch(
    x_tr: torch.Tensor,
    S_ctx_half: torch.Tensor,   # [D, D] exact sqrt of within-token contextual covariance Sigma_ctx!
    n_pairs: int = 20480,
    sigma_ctx: float = 0.25,
    seed: int = 33000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw `n_pairs` exact paired contextual perturbations `(x_i, x_i + sigma_ctx * delta_ctx)`!

    Returns `(x_cat [2*n_pairs, D], pair_group_ids [2*n_pairs])` where each pair shares one group ID,
    so `GroupCenterOp(pair_group_ids)` computes EXACT finite-difference directional derivatives `F(x') - F(x)`!
    """
    dev = x_tr.device
    N, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, N, (n_pairs,), generator=gen).to(dev)
    eps = torch.randn((n_pairs, D), generator=gen, dtype=torch.float32).to(dev)
    delta = (eps @ S_ctx_half.T) * float(sigma_ctx)
    x0 = x_tr[idx]
    x1 = x0 + delta
    x_cat = torch.cat([x0, x1], dim=0)
    gids = torch.cat([torch.arange(n_pairs, device=dev), torch.arange(n_pairs, device=dev)], dim=0)
    return x_cat, gids


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD Sobolev-Weighted `UniSwiGLU` Solver (`W_0, D, R, U, G_GN`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_D_sobolev(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, res_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, res_va: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor,
    g_op_tr: GroupCenterOp,
    g_op_va: GroupCenterOp,
    beta: float = 4.0,
    mirror_cap: float = 0.0,
    chunk_n: int = 8192,
    extra: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]] = None,
    fixed_rel: Optional[float] = None,
) -> Tuple[torch.Tensor, float, float]:
    """Exact streaming Sobolev closed-form solve for `D_mat [D, M]` minimizing `||e||^2 + beta ||C e||^2` (ZERO `[N, M]` alloc!)."""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(res_tr.shape[1])
    M = int(G.shape[0])
    dt_tc = torch.bfloat16 if dev.type == "cuda" else torch.float32
    Gb, Ub, Rb = G.to(dt_tc), U.to(dt_tc), R.to(dt_tc)

    def _accum_sobolev(
        xi: torch.Tensor, pri: torch.Tensor, yi: torch.Tensor, g_op: GroupCenterOp,
        Gram_acc: torch.Tensor, HtY_acc: torch.Tensor, col_scale: Optional[torch.Tensor] = None,
    ) -> None:
        Ni = int(xi.shape[0])
        has_m = (float(beta) > 0.0) and (g_op.n_multi > 0)
        sum_H = torch.zeros((g_op.n_multi, M), dtype=torch.float32, device=dev) if has_m else None
        sum_Y = torch.zeros((g_op.n_multi, D), dtype=torch.float32, device=dev) if has_m else None
        for i0 in range(0, Ni, chunk_n):
            i1 = min(i0 + chunk_n, Ni)
            xb, pb = xi[i0:i1].to(dt_tc), pri[i0:i1].to(dt_tc)
            hb = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
            if col_scale is not None:
                hb.mul_(col_scale.unsqueeze(0))
            yb = yi[i0:i1].float()
            Gram_acc.addmm_(hb.T, hb)
            HtY_acc.addmm_(hb.T, yb)
            if has_m:
                mi = g_op.multi_inv[i0:i1]
                mask = mi >= 0
                if bool(mask.any().item()):
                    mi_m = mi[mask]
                    hb_m = hb[mask]
                    yb_m = yb[mask]
                    Gram_acc.addmm_(hb_m.T, hb_m, alpha=float(beta))
                    HtY_acc.addmm_(hb_m.T, yb_m, alpha=float(beta))
                    sum_H.index_add_(0, mi_m, hb_m)
                    sum_Y.index_add_(0, mi_m, yb_m)
            del hb, yb
        if has_m:
            ws = g_op.multi_inv_cnt.sqrt().unsqueeze(1)
            sum_H.mul_(ws)
            sum_Y.mul_(ws)
            Gram_acc.addmm_(sum_H.T, sum_H, alpha=-float(beta))
            HtY_acc.addmm_(sum_H.T, sum_Y, alpha=-float(beta))
            del sum_H, sum_Y, ws

    Gram = torch.zeros((M, M), dtype=torch.float32, device=dev)
    HtY = torch.zeros((M, D), dtype=torch.float32, device=dev)
    _accum_sobolev(x_tr, pr_tr, res_tr, g_op_tr, Gram, HtY, col_scale=None)
    col_inv = 1.0 / (torch.diagonal(Gram).clamp_min(1e-10) / float(max(N_tr, 1))).sqrt().clamp_min(1e-5)
    Gram.mul_(col_inv.unsqueeze(1) * col_inv.unsqueeze(0))
    HtY.mul_(col_inv.unsqueeze(1))

    if extra is not None:
        xe, pre, re_e, g_op_e = extra
        _accum_sobolev(xe, pre, re_e, g_op_e, Gram, HtY, col_scale=col_inv)

    Gram = 0.5 * (Gram + Gram.T)
    md = max(float(torch.diagonal(Gram).mean().item()), 1e-8)

    # Validation Sobolev objective `||e||^2 + beta ||C e||^2` computed directly in [N_va, D] (ZERO [N_va, M] alloc!)
    N_va = int(x_va.shape[0])
    rels = (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0) if fixed_rel is None else (
        max(1e-5, fixed_rel * 0.1), max(1e-5, fixed_rel * 0.35), fixed_rel, min(5.0, fixed_rel * 3.0)
    )
    best_mse, best_rel, best_D = float("inf"), 1e-2, None
    rel_schedule = list(rels)
    for rel in rel_schedule:
        Gr = Gram.clone()
        Gr.diagonal().add_(rel * md)
        try:
            Lc = torch.linalg.cholesky(Gr)
            D_T = torch.cholesky_solve(HtY, Lc)
        except RuntimeError:
            del Gr
            continue
        del Gr, Lc
        D_cand = (D_T.T * col_inv.unsqueeze(0)).contiguous()
        del D_T
        if not torch.isfinite(D_cand).all():
            del D_cand
            continue
        err_va = torch.empty((N_va, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            xb, pb = x_va[i0:i1].to(dt_tc), pr_va[i0:i1].to(dt_tc)
            hb = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
            err_va[i0:i1] = res_va[i0:i1].float() - F.linear(hb, D_cand)
            del hb
        mse = float(err_va.pow(2).sum().item())
        if float(beta) > 0.0 and g_op_va.n_multi > 0:
            mse += float(beta) * float(g_op_va.apply_C(err_va).pow(2).sum().item())
        del err_va
        if math.isfinite(mse) and mse < best_mse:
            best_mse, best_rel, best_D = mse, rel, D_cand
    if best_D is None:
        # Escalating conservative ridge fallback in case fp32 Sobolev subtraction slightly perturbed smallest eigval
        for rel in (5e-2, 2e-1, 1.0, 5.0, 25.0):
            Gr = Gram.clone()
            Gr.diagonal().add_(rel * md)
            try:
                Lc = torch.linalg.cholesky(Gr)
                D_T = torch.cholesky_solve(HtY, Lc)
                D_cand = (D_T.T * col_inv.unsqueeze(0)).contiguous()
                del Gr, Lc, D_T
                if torch.isfinite(D_cand).all():
                    best_D, best_rel = D_cand, rel
                    break
            except RuntimeError:
                del Gr
                continue
    del Gram, HtY
    if best_D is None:
        best_D = torch.zeros((D, M), dtype=torch.float32, device=dev)
    return best_D, best_rel, best_mse


@torch.no_grad()
def _pcg_sobolev_tensorcore(
    mode: str,  # "R" | "U" | "G_GN"
    X_in: torch.Tensor,
    x_tr: torch.Tensor, pr_tr: torch.Tensor, res_tr: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor,
    cov_inv: torch.Tensor,
    g_op: GroupCenterOp,
    beta: float = 4.0,
    mirror_cap: float = 0.0,
    lam_rel: float = 1.5e-2,
    n_cg: int = 6,
    chunk_n: int = 8192,
) -> torch.Tensor:
    """Exact Sobolev-weighted `zb`-cached Tensor-Core PCG minimizing `<e, (I + beta C) e>`!"""
    N, Din = int(X_in.shape[0]), int(X_in.shape[1])
    M, Dout = int(G.shape[0]), int(D_mat.shape[0])
    inv_N = 1.0 / float(max(N, 1))
    dev = X_in.device
    use_tc = (dev.type == "cuda")
    tc_dt = torch.bfloat16 if use_tc else torch.float32
    d_sq = D_mat.pow(2).sum(dim=0).clamp_min(1e-10)
    is_gn = (mode == "G_GN")

    x_sc = float(X_in.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    X_tc = (X_in / x_sc).to(tc_dt)
    d_sc = float(D_mat.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    D_tc = (D_mat / d_sc).to(tc_dt)
    Gb, Ub, Rb = G.to(tc_dt), U.to(tc_dt), R.to(tc_dt)

    # First pass: compute zb cache + raw residual E_raw [N, Dout] -> apply exact S = (I + beta C) to E_raw!
    z_cache = torch.empty((N, M), dtype=tc_dt, device=dev)
    z_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
    E_raw = torch.empty((N, Dout), dtype=torch.float32, device=dev) if is_gn else res_tr

    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x_tr[i0:i1].to(tc_dt), pr_tr[i0:i1].to(tc_dt)
        gx = F.linear(xb, Gb).float()
        if mode == "R":
            zb = capped_silu(gx, mirror_cap) * F.linear(xb, Ub).float()
        elif mode == "U":
            zb = F.linear(pb, Rb).float() * capped_silu(gx, mirror_cap)
        else:
            cs, dcs = capped_silu_and_deriv(gx, mirror_cap)
            rp_u = F.linear(pb, Rb).float() * F.linear(xb, Ub).float()
            zb = rp_u * dcs
            E_raw[i0:i1] = res_tr[i0:i1] - F.linear((rp_u * cs).to(tc_dt), D_tc).float() * d_sc
            del cs, dcs, rp_u
        del gx
        z_sq.add_(zb.pow(2).sum(dim=0))
        rs = zb.abs().amax(dim=-1).clamp_min(1e-6) / 16.0 if use_tc else torch.ones((i1 - i0,), device=dev)
        z_sc[i0:i1] = rs
        z_cache[i0:i1] = (zb / rs.unsqueeze(1)).to(tc_dt)
        del zb
    z_sq.mul_(inv_N)

    # Apply exact S = I + beta * C to E_raw for RHS `b = A^T S E_raw`!
    E_w = g_op.apply_S(E_raw, beta)
    if is_gn:
        del E_raw
    b = torch.zeros((M, Din), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        eb = E_w[i0:i1]
        e_sc = float(eb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        ed = ((eb / e_sc).to(tc_dt) @ D_tc).float() * (e_sc * d_sc)
        zb = z_cache[i0:i1].float() * z_sc[i0:i1].unsqueeze(1)
        rd = ed * zb
        rd_sc = float(rd.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        b.add_(((rd / rd_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (rd_sc * x_sc))
        del eb, ed, zb, rd
    del E_w
    b.mul_(inv_N)

    # Scale diagonal preconditioner by effective Sobolev weight (1 + 0.5*beta)
    s_eff = 1.0 + 0.5 * float(beta)
    reg_m = (float(lam_rel) * s_eff * d_sq * z_sq).clamp_min(1e-8)
    pre_m = 1.0 / (s_eff * d_sq * z_sq + reg_m).clamp_min(1e-8)

    def _mv(V: torch.Tensor) -> torch.Tensor:
        out = V * reg_m.unsqueeze(1)
        v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
        V_tc = (V / v_sc).to(tc_dt)
        sc_in = v_sc * x_sc
        # Forward pass: compute `Y_v = A(V)` (`[N, Dout]`), apply exact `S = I + beta * C`, then adjoint `A^T`!
        Y_v = torch.empty((N, Dout), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            zc, rs = z_cache[i0:i1], z_sc[i0:i1].unsqueeze(1)
            hz_f = (F.linear(X_tc[i0:i1], V_tc).float() * zc.float()) * rs
            h_sc = float(hz_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            Y_v[i0:i1] = F.linear((hz_f / h_sc).to(tc_dt), D_tc).float() * (h_sc * d_sc * sc_in)
            del hz_f
        Y_w = g_op.apply_S(Y_v, beta)
        del Y_v
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            yw = Y_w[i0:i1]
            y_sc = float(yw.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            dh_f = ((yw / y_sc).to(tc_dt) @ D_tc).float() * (y_sc * d_sc) * (z_cache[i0:i1].float() * z_sc[i0:i1].unsqueeze(1))
            dh_sc = float(dh_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            out.add_(((dh_f / dh_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (dh_sc * x_sc * inv_N))
            del yw, dh_f
        del Y_w
        return out

    A = torch.zeros_like(G) if is_gn else (R.clone() if mode == "R" else U.clone())
    r = b if is_gn else (b - _mv(A))
    z = (r * pre_m.unsqueeze(1)) @ cov_inv
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 1e-16:
        del z_cache, z_sc
        return G.clone() if is_gn else A
    for _ in range(n_cg):
        Ap = _mv(p)
        pAp = float((p * Ap).sum().item())
        if pAp <= 1e-16:
            break
        alpha = rz / pAp
        A.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        z = (r * pre_m.unsqueeze(1)) @ cov_inv
        rz_new = float((r * z).sum().item())
        if rz_new <= 1e-16:
            break
        p.mul_(rz_new / rz).add_(z)
        rz = rz_new
    del z_cache, z_sc
    return (G + A) if is_gn else A


@torch.no_grad()
def fit_uniswiglu_sobolev(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor, g_op_tr: GroupCenterOp,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor, g_op_va: GroupCenterOp,
    G0: torch.Tensor, U0: torch.Tensor, R0: torch.Tensor,
    beta: float = 4.0,
    mirror_cap: float = 0.0,
    n_sweeps: int = 5,
    n_cg: int = 6,
    lam_rel: float = 1.5e-2,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]]] = None,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact `0`-SGD Sobolev-Weighted `UniSwiGLU` solver (optimizes BOTH token MSE AND `beta * within-token contextual MSE`)!"""
    dev = x_tr.device
    D, Rp = int(x_tr.shape[1]), int(pr_tr.shape[1])

    # Step 1: Exact Sobolev-weighted linear spine W_0!
    xw_tr, yw_tr = g_op_tr.apply_S_half(x_tr, beta), g_op_tr.apply_S_half(y_tr, beta)
    xw_va, yw_va = g_op_va.apply_S_half(x_va, beta), g_op_va.apply_S_half(y_va, beta)
    w0, _ = solve_ridge_eigen_cv(xw_tr, yw_tr, xw_va, yw_va)
    del xw_tr, yw_tr, xw_va, yw_va

    res_tr = y_tr - F.linear(x_tr, w0)
    res_va = y_va - F.linear(x_va, w0)

    # Sobolev-weighted input covariances for PCG preconditioners!
    xw_cov = g_op_tr.apply_S_half(x_tr, beta)
    pw_cov = g_op_tr.apply_S_half(pr_tr, beta)
    Cx = (xw_cov.T @ xw_cov) / float(max(int(x_tr.shape[0]), 1))
    Cp = (pw_cov.T @ pw_cov) / float(max(int(pr_tr.shape[0]), 1))
    del xw_cov, pw_cov
    Cx_inv = torch.linalg.inv(0.5 * (Cx + Cx.T) + 0.05 * float(torch.diagonal(Cx).mean().clamp_min(1e-6).item()) * torch.eye(D, device=dev))
    Cp_inv = torch.linalg.inv(0.5 * (Cp + Cp.T) + 0.05 * float(torch.diagonal(Cp).mean().clamp_min(1e-6).item()) * torch.eye(Rp, device=dev))

    G, U, R = G0.clone().float(), U0.clone().float(), R0.clone().float()

    def _get_extra(sw: int):
        if extra_batch_fn is None:
            return None
        xe, pre, ye, g_e = extra_batch_fn(sw)
        return xe, pre, ye - F.linear(xe, w0), g_e

    def _va_sob_mse(w0_c: torch.Tensor, G_c: torch.Tensor, U_c: torch.Tensor, R_c: torch.Tensor, D_c: torch.Tensor) -> float:
        pv = _eval_uniswiglu_chunks(x_va, pr_va, G_c, U_c, R_c, D_c, w0_c, mirror_cap=mirror_cap, chunk_n=chunk_n)
        ew = g_op_va.apply_S_half(y_va - pv, beta)
        return float(ew.pow(2).sum().item())

    ex0 = _get_extra(0)
    D_mat, best_rel, _ = _solve_D_sobolev(x_tr, pr_tr, res_tr, x_va, pr_va, res_va, G, U, R, g_op_tr, g_op_va, beta=beta, mirror_cap=mirror_cap, chunk_n=chunk_n, extra=ex0, fixed_rel=None)
    del ex0
    # Re-solve Sobolev W_0 jointly against y - nl0!
    nl_tr = _eval_uniswiglu_chunks(x_tr, pr_tr, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    w0, _ = solve_ridge_eigen_cv(
        g_op_tr.apply_S_half(x_tr, beta), g_op_tr.apply_S_half(y_tr - nl_tr, beta),
        g_op_va.apply_S_half(x_va, beta), g_op_va.apply_S_half(y_va - nl_va, beta),
    )
    del nl_tr, nl_va
    res_tr = y_tr - F.linear(x_tr, w0)
    res_va = y_va - F.linear(x_va, w0)
    best_mse = _va_sob_mse(w0, G, U, R, D_mat)
    best_state = (w0.clone(), G.clone(), U.clone(), R.clone(), D_mat.clone())
    fixed_rel: Optional[float] = best_rel

    for sw in range(n_sweeps):
        ex = _get_extra(sw + 1)
        if ex is not None:
            xe, pre, re_e, g_e = ex
            x_fit = torch.cat([x_tr, xe], dim=0)
            p_fit = torch.cat([pr_tr, pre], dim=0)
            r_fit = torch.cat([res_tr, re_e], dim=0)
            g_comb = GroupCenterOp(torch.cat([g_op_tr.inv, g_e.inv + g_op_tr.G], dim=0))
        else:
            x_fit, p_fit, r_fit, g_comb = x_tr, pr_tr, res_tr, g_op_tr

        R_try = _pcg_sobolev_tensorcore("R", p_fit, x_fit, p_fit, r_fit, G, U, R, D_mat, Cp_inv, g_comb, beta=beta, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        U_try = _pcg_sobolev_tensorcore("U", x_fit, x_fit, p_fit, r_fit, G, U, R_try, D_mat, Cx_inv, g_comb, beta=beta, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        r_norm = R_try.norm(dim=-1).clamp_min(1e-6)
        u_norm = U_try.norm(dim=-1).clamp_min(1e-6)
        R_n = R_try / r_norm.unsqueeze(1)
        U_n = U_try / u_norm.unsqueeze(1)
        D_eff = D_mat * (r_norm * u_norm).unsqueeze(0)

        G_raw = _pcg_sobolev_tensorcore("G_GN", x_fit, x_fit, p_fit, r_fit, G, U_n, R_n, D_eff, Cx_inv, g_comb, beta=beta, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        dG = G_raw - G
        best_g_cand, best_g_m = G, _va_sob_mse(w0, G, U_n, R_n, D_eff)
        for eta in (1.0, 0.5, 0.25):
            Gc = G + eta * dG
            mv = _va_sob_mse(w0, Gc, U_n, R_n, D_eff)
            if mv < best_g_m:
                best_g_m, best_g_cand = mv, Gc
        G_n = best_g_cand

        D_n, rel_c, _ = _solve_D_sobolev(x_tr, pr_tr, res_tr, x_va, pr_va, res_va, G_n, U_n, R_n, g_op_tr, g_op_va, beta=beta, mirror_cap=mirror_cap, chunk_n=chunk_n, extra=ex, fixed_rel=fixed_rel)
        nl_tr = _eval_uniswiglu_chunks(x_tr, pr_tr, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        w0_n, _ = solve_ridge_eigen_cv(
            g_op_tr.apply_S_half(x_tr, beta), g_op_tr.apply_S_half(y_tr - nl_tr, beta),
            g_op_va.apply_S_half(x_va, beta), g_op_va.apply_S_half(y_va - nl_va, beta),
        )
        del nl_tr, nl_va
        mse_c = _va_sob_mse(w0_n, G_n, U_n, R_n, D_n)
        if mse_c < best_mse * (1.0 - 1e-5):
            best_mse = mse_c
            fixed_rel = rel_c
            w0, G, U, R, D_mat = w0_n, G_n, U_n, R_n, D_n
            res_tr = y_tr - F.linear(x_tr, w0)
            res_va = y_va - F.linear(x_va, w0)
            best_state = (w0.clone(), G.clone(), U.clone(), R.clone(), D_mat.clone())
        else:
            lam_rel = min(lam_rel * 2.5, 1.0)
        del ex, x_fit, p_fit, r_fit, g_comb

    w0b, Gb, Ub, Rb, Db = best_state
    return {"w0": w0b, "G": Gb, "U": Ub, "R": Rb, "D_mat": Db}


# ---------------------------------------------------------------------------
# 3. Local Smoke Test (`--smoke`)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(33)
    N, D, M, Rp = 1600, 24, 16, 6
    # Verify exact GroupCenterOp idempotence, symmetry, and S^{1/2} @ S^{1/2} == S!
    gids = torch.randint(0, 40, (N,))
    gop = GroupCenterOp(gids)
    Z = torch.randn(N, D)
    CZ = gop.apply_C(Z)
    assert float((gop.apply_C(CZ) - CZ).abs().max().item()) < 1e-5, "C not idempotent!"
    beta = 6.0
    S1 = gop.apply_S(Z, beta)
    S2 = gop.apply_S_half(gop.apply_S_half(Z, beta), beta)
    assert float((S1 - S2).abs().max().item()) < 1e-4, f"S^{1/2}^2 != S: {(S1-S2).abs().max()}"

    # Construct synthetic problem where ~90% variance is lexical group mean & ~10% is contextual UniSwiGLU!
    N, D, M, Rp = 2400, 24, 16, 6
    gids = torch.randint(0, 40, (N,))
    lex_x = torch.randn(40, D) * 1.0
    x = lex_x[gids] + torch.randn(N, D) * 0.3
    pr = torch.cat([torch.ones(N, 1), torch.randn(N, Rp - 1) * 0.5], dim=-1)
    w0_t = torch.randn(D, D) * 0.15
    Gt = torch.randn(M, D) * 0.3
    Ut = torch.randn(M, D) * 0.3
    Rt = torch.randn(M, Rp) * 0.3
    Dt = torch.randn(D, M) * 0.3
    y = _eval_uniswiglu_chunks(x, pr, Gt, Ut, Rt, Dt, w0_t, mirror_cap=0.0)
    # Exact no_dc check
    assert float(_eval_uniswiglu_chunks(torch.zeros(2, D), pr[:2], Gt, Ut, Rt, Dt, w0_t).abs().max().item()) == 0.0

    n_tr = 2000
    gop_tr, gop_va = GroupCenterOp(gids[:n_tr]), GroupCenterOp(gids[n_tr:])
    fit = fit_uniswiglu_sobolev(
        x[:n_tr], pr[:n_tr], y[:n_tr], gop_tr, x[n_tr:], pr[n_tr:], y[n_tr:], gop_va,
        Gt + 0.08 * torch.randn_like(Gt), Ut + 0.08 * torch.randn_like(Ut), Rt + 0.08 * torch.randn_like(Rt),
        beta=6.0, n_sweeps=5, n_cg=6,
    )
    yp = _eval_uniswiglu_chunks(x[n_tr:], pr[n_tr:], fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
    mc = eval_centered_metrics(y[n_tr:], yp, gop_va)
    assert mc["r2_ctx"] > 0.96, f"Sobolev contextual recovery too low: {mc}"
    print(f"[iter33 SMOKE PASS — 0 SGD] GroupCenterOp S^0.5 exact | Sobolev recovery R2={mc['r2']:.5f}, R2_ctx={mc['r2_ctx']:.5f} | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 4. Main A100 Run: Part 1 (Lexical vs Contextual Physics) + Part 2 (Sobolev Bake-Off)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--j_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_sd = load_safetensors(str(args.j_path))
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B = int(ids_all.shape[0])

    # Probe tokens for strict OOD diagnostic (NEVER fed into ANY solver!)
    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 5:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True

    diag_layers = [4, 15, 20, 28]
    bake_layers = [15, 28]

    # Collect activations + token IDs across diag_layers ONCE (~30s!)
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in diag_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in diag_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in diag_layers}
    y_raw_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in diag_layers}
    tid_tr_list, tid_va_list, tid_od_list = [], [], []
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in diag_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in diag_layers}

    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=diag_layers)
        bm = ba.clone()
        bm[:, :4] = 0
        bm_cpu = bm.bool().cpu()
        tids_b = ids_all[i0:i1][bm_cpu]
        if i0 < n_tr_d:
            tid_tr_list.append(tids_b)
        elif i0 < n_tr_d + n_va_d:
            tid_va_list.append(tids_b)
        else:
            tid_od_list.append(tids_b)
        for L in diag_layers:
            mv = ro["m_in"][L][bm_cpu].float()
            if i0 < n_tr_d:
                x_tr_L[L].append(mv)
                if i0 < 64:
                    ym = ro["moe_out"][L][bm_cpu].float()
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
            elif i0 < n_tr_d + n_va_d:
                x_va_L[L].append(mv)
            else:
                x_od_L[L].append(mv)
                y_raw_od_L[L].append(ro["moe_out"][L][bm_cpu].float())
        del ro

    tid_tr = torch.cat(tid_tr_list, dim=0).to(dev)
    tid_va = torch.cat(tid_va_list, dim=0).to(dev)
    tid_od = torch.cat(tid_od_list, dim=0).to(dev)
    gop_tr = GroupCenterOp(tid_tr)
    gop_va = GroupCenterOp(tid_va)
    gop_od = GroupCenterOp(tid_od)

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=diag_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in diag_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in diag_layers}
    x_td_L = {L: ro_p["m_in"][L][is_triv_dec].float().to(dev) for L in diag_layers}
    y_raw_rd_L = {L: ro_p["moe_out"][L][is_reas_dec].float().to(dev) for L in diag_layers}
    y_raw_td_L = {L: ro_p["moe_out"][L][is_triv_dec].float().to(dev) for L in diag_layers}
    tid_rb = ids_p[is_reas_body.to(dev)]
    tid_rd = ids_p[is_reas_dec.to(dev)]
    tid_td = ids_p[is_triv_dec.to(dev)]
    del ro_p
    torch.cuda.empty_cache()

    print(
        f"\n[iter33] Public Clean River (skip_sink=4): N_tr={tid_tr.numel():,} (multi-occ={int(gop_tr.valid_tok.sum().item()):,} across {int(gop_tr.valid_g.sum().item()):,} vocab types!), "
        f"N_va={tid_va.numel():,}, N_od={tid_od.numel():,}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # PART 1: EXACT LEXICAL VS CONTEXTUAL PHYSICS DECOMPOSITION + SMOOTH ORACLE CENTERED CHECK!
    # -------------------------------------------------------------------------
    part1: Dict[str, Any] = {}
    print("\n=== PART 1: LEXICAL-IDENTITY vs PURE-CONTEXTUAL DECOMPOSITION & SMOOTH ORACLE CENTERED CHECK ===", flush=True)
    for L in diag_layers:
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        y_raw_od = torch.cat(y_raw_od_L[L], dim=0).to(dev)
        vm = gop_od.valid_tok
        xc = gop_od.apply_C(x_od)[vm]
        xl = x_od[vm] - xc
        yc = gop_od.apply_C(y_raw_od)[vm]
        yl = y_raw_od[vm] - yc
        x_ctx_frac = float(xc.pow(2).sum().item() / x_od[vm].pow(2).sum().clamp_min(1e-12).item())
        y_ctx_frac = float(yc.pow(2).sum().item() / y_raw_od[vm].pow(2).sum().clamp_min(1e-12).item())

        # Also check Decision Token centered-vs-mean energy!
        y_rd_raw, y_td_raw = y_raw_rd_L[L], y_raw_td_L[L]
        rd_var_frac = float((y_rd_raw - y_rd_raw.mean(0, keepdim=True)).pow(2).sum().item() / y_rd_raw.pow(2).sum().clamp_min(1e-12).item())
        td_var_frac = float((y_td_raw - y_td_raw.mean(0, keepdim=True)).pow(2).sum().item() / y_td_raw.pow(2).sum().clamp_min(1e-12).item())

        # Smooth Oracle centered ReasDec & TrivDec vs Raw 35B!
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        x_tr_tmp = torch.cat(x_tr_L[L][:2], dim=0).to(dev)[:4096]
        r_raw = math.sqrt(max(raw_sq_L[L] / max(raw_cnt_L[L], 1), 1e-12))
        ora_chk = {}
        for oname, tp, mc in (("Soft_T0.35_NoCap", 0.35, None), ("Soft_T0.50_NoCap", 0.50, None), ("Soft_T0.75_Mir128", 0.75, 1.28)):
            sc = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr_tmp, rw_L, "soft", tp, mc, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
            y_rd_s = eval_chunks_mode(chunks_L, x_rd_L[L], rw_L, "soft", tp, mc, sc)
            y_td_s = eval_chunks_mode(chunks_L, x_td_L[L], rw_L, "soft", tp, mc, sc)
            m_rd = eval_centered_metrics(y_rd_raw, y_rd_s)
            m_td = eval_centered_metrics(y_td_raw, y_td_s)
            ora_chk[oname] = {"rd_r2_delta": m_rd["r2_delta"], "rd_cos_delta": m_rd["cos_delta"], "td_r2_delta": m_td["r2_delta"], "td_cos_delta": m_td["cos_delta"]}
        del chunks_L, x_tr_tmp, x_od, y_raw_od

        part1[f"L{L:02d}"] = {
            "x_ctx_energy_frac": round(x_ctx_frac, 4), "y_ctx_energy_frac": round(y_ctx_frac, 4),
            "rd_delta_energy_frac": round(rd_var_frac, 4), "td_delta_energy_frac": round(td_var_frac, 4),
            "oracle_vs_raw_centered": ora_chk,
        }
        print(
            f"  [L{L:02d}] River CtxFrac: x={x_ctx_frac*100:4.1f}%, y={y_ctx_frac*100:4.1f}% | "
            f"DecTok DeltaFrac: Reas={rd_var_frac*100:4.1f}%, Triv={td_var_frac*100:4.1f}% | "
            f"Oracle Centered cos_delta (Reas/Triv): "
            f"T0.35=({ora_chk['Soft_T0.35_NoCap']['rd_cos_delta']:.3f}/{ora_chk['Soft_T0.35_NoCap']['td_cos_delta']:.3f}) "
            f"T0.50=({ora_chk['Soft_T0.50_NoCap']['rd_cos_delta']:.3f}/{ora_chk['Soft_T0.50_NoCap']['td_cos_delta']:.3f}) "
            f"T0.75=({ora_chk['Soft_T0.75_Mir128']['rd_cos_delta']:.3f}/{ora_chk['Soft_T0.75_Mir128']['td_cos_delta']:.3f})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # PART 2: SOBOLEV CONTEXTUAL JACOBIAN SOLVER BAKE-OFF (`L15` & `L28`)!
    # -------------------------------------------------------------------------
    part2: Dict[str, Any] = {}
    emb_w = engine.embed_tokens.weight.float().to(dev)
    for L in bake_layers:
        tp_L, mc_L = (0.50, 0.0) if L < 25 else (0.75, 1.28)
        mc_opt = None if mc_L <= 0.0 else mc_L
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        x_rb, x_rd, x_td = x_rb_L[L], x_rd_L[L], x_td_L[L]

        Jm = j_sd["J_mlp"][L].double().to(dev)
        ev_j, ec_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
        lam_J = ev_j.flip(0).clamp_min(0.0).float()
        U_J = ec_j.flip(1).float().contiguous()
        del Jm, ev_j, ec_j

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        r_raw = math.sqrt(max(raw_sq_L[L] / max(raw_cnt_L[L], 1), 1e-12))
        sc_L = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", tp_L, mc_opt, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        tfn = lambda x, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, x, rw_L, "soft", _tp, _mc, _sc)

        p_tr = F.softmax(F.linear(x_tr, rw_f) / tp_L, dim=-1)
        p_va = F.softmax(F.linear(x_va, rw_f) / tp_L, dim=-1)
        p_od = F.softmax(F.linear(x_od, rw_f) / tp_L, dim=-1)
        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=96)
        pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            pp = F.softmax(F.linear(xi, rw_f) / tp_L, dim=-1)
            return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - pb_v.unsqueeze(0)) @ Cr_v) * inv_r], dim=-1)

        pr_rb, pr_rd, pr_td = _mk_pr(x_rb), _mk_pr(x_rd), _mk_pr(x_td)
        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd, y_td = tfn(x_rb), tfn(x_rd), tfn(x_td)

        # Build BOTH global river ellipsoid AND exact within-token contextual covariance Sigma_ctx^{1/2}!
        mu_L, S_half_L = build_river_geometry(x_tr)
        x_ctx_only = gop_tr.apply_C(x_tr)[gop_tr.valid_tok]
        C_ctx = (x_ctx_only.double().T @ x_ctx_only.double()) / float(max(int(x_ctx_only.shape[0]), 1))
        ev_c, ec_c = torch.linalg.eigh(0.5 * (C_ctx + C_ctx.T))
        S_ctx_half = (ec_c * ev_c.clamp_min(1e-8).sqrt().unsqueeze(0) @ ec_c.T).float().contiguous()
        del x_ctx_only, C_ctx, ev_c, ec_c

        def _st_std(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=33100 + L * 50 + sw)
            return xe, _mk_pr(xe), tfn(xe)

        def _st_sob_std(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
            # Unpaired global/local river draws -> singleton group IDs (pure global anchor!)
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=33100 + L * 50 + sw)
            return xe, _mk_pr(xe), tfn(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))

        def _st_sob_pairs(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
            # Exact paired contextual-covariance finite differences (x_i, x_i + 0.25 * delta_ctx)!
            xe, gids_e = build_contextual_pair_batch(x_tr, S_ctx_half, n_pairs=20480, sigma_ctx=0.25, seed=33300 + L * 50 + sw)
            return xe, _mk_pr(xe), tfn(xe), GroupCenterOp(gids_e)

        print(f"\n=== PART 2: SOBOLEV CONTEXTUAL JACOBIAN BAKE-OFF ON L{L:02d} (T={tp_L}, cap={mc_L}) ===", flush=True)

        def _rec(name: str, params_M: float, dt_s: float, po: torch.Tensor, prb: torch.Tensor, prd: torch.Tensor, ptd: torch.Tensor) -> None:
            od_c = eval_centered_metrics(y_od, po, gop_od)
            rb_e = eval_field_metrics(y_rb, prb)
            rd_c = eval_centered_metrics(y_rd, prd)
            rd_j = eval_causal_and_euclid_metrics(y_rd, prd, U_J, lam_J)
            td_c = eval_centered_metrics(y_td, ptd)
            part2[f"L{L:02d}_{name}"] = {
                "params_M": params_M, "time_s": round(dt_s, 1),
                "cal_ood_r2": od_c["r2"], "cal_ood_r2_ctx": od_c["r2_ctx"], "cal_ood_cos_ctx": od_c["cos_ctx"],
                "reas_body_r2": round(float(rb_e["r2"]), 4),
                "reas_dec_r2": rd_c["r2"], "reas_dec_r2_delta": rd_c["r2_delta"], "reas_dec_cos_delta": rd_c["cos_delta"],
                "reas_dec_r2_J": rd_j["r2_J"],
                "triv_dec_r2_delta": td_c["r2_delta"], "triv_dec_cos_delta": td_c["cos_delta"],
            }
            print(
                f"  [{name:34s} ({params_M:4.1f}M, {dt_s:4.1f}s)] "
                f"CalOOD(R2={od_c['r2']:.4f}, CtxR2={od_c['r2_ctx']:.4f}) | "
                f"ReasBody={rb_e['r2']:.4f} | "
                f"ReasDec(R2={rd_c['r2']:.4f}, DeltaR2={rd_c['r2_delta']:+.4f}, DeltaCos={rd_c['cos_delta']:.4f}, J={rd_j['r2_J']:+.4f}) | "
                f"TrivDec(DeltaCos={td_c['cos_delta']:.4f})",
                flush=True,
            )

        G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=4608, mirror_cap=mc_L)

        # S0: Standard Baseline (beta = 0)
        tc = time.time()
        r0 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_std, chunk_n=8192)
        _rec(
            "S0_Baseline_UniSwiGLU", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
        )
        del r0

        # S1: Sobolev beta=4.0 (standard anchor, exact within-token contextual emphasis!)
        tc = time.time()
        r1 = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va, G0, U0, R0, beta=4.0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_sob_std, chunk_n=8192)
        _rec(
            "S1_Sobolev_Beta4", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r1["G"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r1["G"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r1["G"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r1["G"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L),
        )
        del r1

        # S2: Sobolev beta=12.0 (aggressive contextual Jacobian emphasis!)
        tc = time.time()
        r2 = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va, G0, U0, R0, beta=12.0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_sob_std, chunk_n=8192)
        _rec(
            "S2_Sobolev_Beta12", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"], mirror_cap=mc_L),
        )
        del r2

        # S3: Sobolev beta=8.0 + EXACT Paired Contextual-Covariance Jacobian Perturbations `(x, x + 0.25 * delta_ctx)`!
        tc = time.time()
        r3 = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va, G0, U0, R0, beta=8.0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_sob_pairs, chunk_n=8192)
        _rec(
            "S3_Sobolev_Beta8_CtxPairs", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"], mirror_cap=mc_L),
        )
        del r3

        # S4: Dual-Input Lexical Highway `W_lex * embed_tokens[id]` (`4.2M`) + Sobolev `UniSwiGLU M=3904` (`28.6M`) = `32.8M`!
        tc = time.time()
        e_tr, e_va, e_od = emb_w[tid_tr], emb_w[tid_va], emb_w[tid_od]
        e_rb, e_rd, e_td = emb_w[tid_rb], emb_w[tid_rd], emb_w[tid_td]
        # Solve joint [W_0, W_lex] on raw [x, e] -> y via exact ridge CV!
        xe_tr_cat = torch.cat([x_tr, e_tr], dim=-1)
        xe_va_cat = torch.cat([x_va, e_va], dim=-1)
        W_dual, _ = solve_ridge_eigen_cv(xe_tr_cat, y_tr, xe_va_cat, y_va)
        w0_d, wlex_d = W_dual[:, :D].contiguous(), W_dual[:, D:].contiguous()
        del xe_tr_cat, xe_va_cat, W_dual

        # Residual after removing lexical highway `W_lex e_t` (still keep `w0` inside Sobolev UniSwiGLU!)
        y_tr_nl = y_tr - F.linear(e_tr, wlex_d)
        y_va_nl = y_va - F.linear(e_va, wlex_d)
        # Note: on contextual pairs `(x_i, x_i + delta_ctx)`, BOTH points have the SAME token `e_i`, so `W_lex e_i` cancels in C!
        def _st_dual(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
            gen = torch.Generator(device="cpu").manual_seed(33500 + L * 50 + sw)
            n_p = 20480
            idx = torch.randint(0, int(x_tr.shape[0]), (n_p,), generator=gen).to(dev)
            eps = torch.randn((n_p, D), generator=gen, dtype=torch.float32).to(dev)
            x0 = x_tr[idx]
            x1 = x0 + (eps @ S_ctx_half.T) * 0.25
            xc = torch.cat([x0, x1], dim=0)
            ec = torch.cat([e_tr[idx], e_tr[idx]], dim=0)
            yc = tfn(xc) - F.linear(ec, wlex_d)
            gids_e = torch.cat([torch.arange(n_p, device=dev), torch.arange(n_p, device=dev)], dim=0)
            return xc, _mk_pr(xc), yc, GroupCenterOp(gids_e)

        r4 = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr_nl, gop_tr, x_va, pr_va, y_va_nl, gop_va, G0[:3904].clone(), U0[:3904].clone(), R0[:3904].clone(), beta=8.0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_dual, chunk_n=8192)
        _rec(
            "S4_DualWlexEmb_Sobolev_M3904", 32.8, time.time() - tc,
            F.linear(e_od, wlex_d) + _eval_uniswiglu_chunks(x_od, pr_od, r4["G"], r4["U"], r4["R"], r4["D_mat"], r4["w0"], mirror_cap=mc_L),
            F.linear(e_rb, wlex_d) + _eval_uniswiglu_chunks(x_rb, pr_rb, r4["G"], r4["U"], r4["R"], r4["D_mat"], r4["w0"], mirror_cap=mc_L),
            F.linear(e_rd, wlex_d) + _eval_uniswiglu_chunks(x_rd, pr_rd, r4["G"], r4["U"], r4["R"], r4["D_mat"], r4["w0"], mirror_cap=mc_L),
            F.linear(e_td, wlex_d) + _eval_uniswiglu_chunks(x_td, pr_td, r4["G"], r4["U"], r4["R"], r4["D_mat"], r4["w0"], mirror_cap=mc_L),
        )
        del r4, w0_d, wlex_d, e_tr, e_va, e_od, e_rb, e_rd, e_td, chunks_L, G0, U0, R0, x_tr, x_va, x_od, y_tr, y_va, y_od, S_ctx_half
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter33_contextual_sobolev_and_lexical_split",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_lexical_vs_contextual": part1,
        "part2_sobolev_bakeoff": part2,
    }
    out_p = out_dir / "iter33_contextual_sobolev_and_lexical_split.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter33] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
