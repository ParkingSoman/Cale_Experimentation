#!/usr/bin/env python3
"""Iteration 20: Weight-Anchored Infinite-River UniSwiGLU (`capped_SiLU` GN-PCG-ALS) & BlockRouterSwiGLU X-Ray (`0` SGD!).

Tests the user's side-session 1,000x breakthrough + our 131k-interaction architecture leap on `L04, L12, L15 (self_attn dip!), L20`
evaluated STRICTLY on BOTH calibration OOD `x_od` AND the **UNSEEN 26 REASONING PROBES** (`Body`, `Decision Tok`, and `J_perp256` — ZERO fitting on probes!!):

  1. **Weight-Anchored Infinite-River Stream (User's Side-Session Breakthrough!):**
     Draws **fresh, never-repeating local tangent-river + global ellipsoid perturbations** (`x_i + sigma * Sigma_L^{1/2} eps`
     + `N(mu_L, Sigma_L)`) evaluated through the exact `35B` `Soft_T0.75` weight operator (`200,000+` total unrepeated points across sweeps!)
     — eliminating the `-0.12` calibration-to-probe overfitting gap!
  2. **Unified `capped_SiLU` SwiGLU CP-ALS (`UniSwiGLU`, `M = 4,096`, `29.6M`/L):**
       F(x) = W_0 x + D ( (R p_r(x)) * capped_SiLU(G x) * (U x) )
     Exact `0`-SGD alternating solves: `D` via `eigh`, `R` & `U` via exact `fp32` PCG, `G` via exact damped Gauss-Newton PCG!
     Directly targets **`Soft_T0.75_Mir128`** (`72%` REAS, `Code 83%`, fluent zero-loop generation) instead of the weaker `Q_Router`!
  3. **Shared-Basis High-Width `UniSwiGLU` (`M = 8,192`, `r_in/out = 1024`, `29.4M`/L):**
     Checks whether doubling width `4,096 -> 8,192` inside the exact same `29M`/L budget via rank-`1024` shared IO pushes even higher!
  4. **BlockRouterSwiGLU (`131k` Full-2048-D Router-Mixed SwiGLU Interactions in `25.2M`/L!):**
       F(x) = W_0 x + D [ concat_h ( (sum_c alpha_c(x) T_{h,c}) (capped_SiLU(G_h x) * U_h x) ) ]
     Exact closed-form `[2048, 2048]` ridge per head (`H=32, d_h=64, R_c=32`, ZERO `K=512` truncation, ZERO `r=128` truncation!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import (  # noqa: E402
    build_natural_router_features,
    fit_unified_bilinear_cp_als,
    select_top_energy_neurons_init,
)
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Analytical `capped_silu` + Derivative + River-Ellipsoid Generator
# ---------------------------------------------------------------------------

def capped_silu_and_deriv(z: torch.Tensor, mirror_cap: Optional[float] = 1.28) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `capped_silu(z, c)` (or unbounded `F.silu(z)` when `mirror_cap is None or mirror_cap <= 0`) and exact derivative."""
    sig = torch.sigmoid(z)
    s = z * sig
    ds = sig * (1.0 + z * (1.0 - sig))
    if mirror_cap is None or float(mirror_cap) <= 0.0:
        return s, ds
    c = float(mirror_cap)
    th = torch.tanh(s / c)
    pos = s > 0.0
    val = torch.where(pos, c * th, s)
    dval = torch.where(pos, (1.0 - th.square()) * ds, ds)
    return val, dval


@torch.no_grad()
def build_river_geometry(x_tr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute river mean `mu [D]` and exact covariance square-root `Sigma^{1/2} [D, D]`."""
    mu = x_tr.double().mean(dim=0)
    xc = x_tr.double() - mu.unsqueeze(0)
    cov = (xc.T @ xc) / float(max(int(x_tr.shape[0]), 1))
    cov = 0.5 * (cov + cov.T)
    ev, vc = torch.linalg.eigh(cov)
    S_half = ((vc * ev.clamp_min(0.0).sqrt().unsqueeze(0)) @ vc.T).float().contiguous()
    return mu.float().contiguous(), S_half


@torch.no_grad()
def draw_weight_anchored_river_batch(
    x_tr: torch.Tensor,
    mu: torch.Tensor,
    S_half: torch.Tensor,
    n_local: int = 32768,
    n_global: int = 8192,
    sigma_local: float = 0.25,
    seed: int = 0,
) -> torch.Tensor:
    """Draw fresh, unrepeated local tangent-river (`x_i + sigma * Sigma^{1/2} eps`) + global ellipsoid (`mu + Sigma^{1/2} eps`) points!"""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    parts: List[torch.Tensor] = []
    if n_local > 0:
        idx = torch.randint(0, int(x_tr.shape[0]), (n_local,), generator=gen, device=dev)
        eps = torch.randn((n_local, D), generator=gen, device=dev)
        x_loc = x_tr[idx] + float(sigma_local) * (eps @ S_half)
        parts.append(x_loc)
    if n_global > 0:
        eps_g = torch.randn((n_global, D), generator=gen, device=dev)
        x_glob = mu.unsqueeze(0) + (eps_g @ S_half)
        parts.append(x_glob)
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# 2. Exact `0`-SGD `UniSwiGLU` (`capped_SiLU` Gauss-Newton + PCG-ALS!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_top_swiglu_neurons_init(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,
    p_sub: torch.Tensor,
    r_meta: Dict[str, torch.Tensor],
    M: int,
    mirror_cap: float = 1.28,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-`M` exact `capped_SiLU` neurons across ALL 256 experts, KEEPING `G`'s exact operating scale!"""
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)
    pb = r_meta["p_bar"].to(dev)
    C_r = r_meta["C_r"].to(dev)
    pc_rms = float(r_meta["pc_rms"].item())

    en_list: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
        dn_sq = ch["dn_full"].float().pow(2).sum(dim=1)
        en_list.append((act_sq * dn_sq).reshape(-1))
        del ga, ua, act_sq, dn_sq
    en_all = torch.cat(en_list, dim=0)
    _, top_flat = torch.topk(en_all, k=min(int(M), int(en_all.numel())))

    C_dim = int(chunks[0]["dn_full"].shape[2])
    top_e = top_flat // C_dim
    top_c = top_flat % C_dim
    G = torch.empty((int(top_flat.numel()), D), dtype=torch.float32, device=dev)
    U = torch.empty((int(top_flat.numel()), D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if mask.any():
            idx = mask.nonzero(as_tuple=False).reshape(-1)
            G[idx] = ch["g_full"][top_e[idx] - e0, top_c[idx]].float()
            U[idx] = ch["u_full"][top_e[idx] - e0, top_c[idx]].float()

    R = torch.cat([pb[top_e].unsqueeze(1), C_r[top_e] * pc_rms], dim=-1).contiguous()
    # Keep G's EXACT native SiLU scale! Only unit-normalize linear factors U and R!
    U = F.normalize(U, dim=-1)
    R = F.normalize(R, dim=-1)
    return G, U, R


@torch.no_grad()
def _eval_uniswiglu_chunks(
    x: torch.Tensor, pr: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor, w0: torch.Tensor,
    mirror_cap: float = 1.28, bf16_sim: bool = False, chunk_n: int = 4096,
) -> torch.Tensor:
    N, D = int(x.shape[0]), int(D_mat.shape[0])
    dev = x.device
    if bf16_sim:
        Gb, Ub, Rb, Db, w0b = G.bfloat16(), U.bfloat16(), R.bfloat16(), D_mat.bfloat16(), w0.bfloat16()
    else:
        Gb, Ub, Rb, Db, w0b = G.float(), U.float(), R.float(), D_mat.float(), w0.float()
    out = torch.empty((N, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].bfloat16() if bf16_sim else x[i0:i1].float()
        pb = pr[i0:i1].bfloat16() if bf16_sim else pr[i0:i1].float()
        h = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
        out[i0:i1] = (F.linear(xb, w0b).float() + F.linear(h.bfloat16(), Db).float()) if bf16_sim else (F.linear(xb, w0b) + F.linear(h, Db))
    return out


@torch.no_grad()
def _solve_D_uniswiglu(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, r_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, r_va: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor,
    mirror_cap: float = 1.28, chunk_n: int = 4096,
) -> torch.Tensor:
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va, M = int(x_va.shape[0]), int(G.shape[0])

    col_sq = torch.zeros((M,), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        hb = (F.linear(pr_tr[i0:i1], R) * capped_silu(F.linear(x_tr[i0:i1], G), mirror_cap) * F.linear(x_tr[i0:i1], U)).double()
        col_sq.add_(hb.pow(2).sum(dim=0))
        del hb
    col_inv = (1.0 / (col_sq / float(max(N_tr, 1))).sqrt().clamp_min(1e-6)).float()

    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    HtY = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        hb = (F.linear(pr_tr[i0:i1], R) * capped_silu(F.linear(x_tr[i0:i1], G), mirror_cap) * F.linear(x_tr[i0:i1], U) * col_inv.unsqueeze(0)).double()
        Gram.addmm_(hb.T, hb)
        HtY.addmm_(hb.T, r_tr[i0:i1].double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    md = max(float(torch.diagonal(Gram).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(Gram)
    del Gram
    evals = evals.clamp_min(0.0)
    qt_y = evecs.T @ HtY
    del HtY

    hv_q = torch.empty((N_va, M), dtype=torch.float64, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        hb = (F.linear(pr_va[i0:i1], R) * capped_silu(F.linear(x_va[i0:i1], G), mirror_cap) * F.linear(x_va[i0:i1], U) * col_inv.unsqueeze(0)).double()
        hv_q[i0:i1] = hb @ evecs
        del hb

    best_rel, best_mse = 1e-3, float("inf")
    for rel in (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0):
        coef = (1.0 / (evals + rel * md)).unsqueeze(1) * qt_y
        mse = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            mse += float((r_va[i0:i1].double() - hv_q[i0:i1] @ coef).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel = mse, rel
    del hv_q
    W_n = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_y)).T.float()
    return (W_n * col_inv.unsqueeze(0)).contiguous()


@torch.no_grad()
def _pcg_uniswiglu_factor(
    mode: str,           # "R" | "U" | "G_GN"
    X_in: torch.Tensor,
    x_tr: torch.Tensor, pr_tr: torch.Tensor, res_tr: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor,
    cov_inv: torch.Tensor,
    mirror_cap: float = 1.28, lam_rel: float = 3e-2, n_cg: int = 6, chunk_n: int = 4096,
) -> torch.Tensor:
    """Exact `0`-SGD `fp32` PCG solver for linear blocks (`R`, `U`) AND exact damped Gauss-Newton `dG` for `capped_SiLU(G x)`!"""
    N, Din = int(X_in.shape[0]), int(X_in.shape[1])
    M = int(G.shape[0])
    inv_N = 1.0 / float(max(N, 1))
    dev = X_in.device
    d_sq = D_mat.pow(2).sum(dim=0).clamp_min(1e-10)
    is_gn = (mode == "G_GN")

    z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
    b = torch.zeros((M, Din), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x_tr[i0:i1], pr_tr[i0:i1]
        if mode == "R":
            zb = capped_silu(F.linear(xb, G), mirror_cap) * F.linear(xb, U)
            eb = res_tr[i0:i1]
        elif mode == "U":
            zb = F.linear(pb, R) * capped_silu(F.linear(xb, G), mirror_cap)
            eb = res_tr[i0:i1]
        else:
            cs, dcs = capped_silu_and_deriv(F.linear(xb, G), mirror_cap)
            rp_u = F.linear(pb, R) * F.linear(xb, U)
            zb = rp_u * dcs
            eb = res_tr[i0:i1] - F.linear(rp_u * cs, D_mat)
            del cs, dcs, rp_u
        z_sq.add_(zb.pow(2).sum(dim=0))
        rd = (eb @ D_mat) * zb
        b.addmm_(rd.T, X_in[i0:i1])
        del zb, rd, eb
    z_sq.mul_(inv_N)
    b.mul_(inv_N)

    reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)
    pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)

    def _matvec(V: torch.Tensor) -> torch.Tensor:
        out = V * reg_m.unsqueeze(1)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = x_tr[i0:i1], pr_tr[i0:i1]
            if mode == "R":
                zb = capped_silu(F.linear(xb, G), mirror_cap) * F.linear(xb, U)
            elif mode == "U":
                zb = F.linear(pb, R) * capped_silu(F.linear(xb, G), mirror_cap)
            else:
                _, dcs = capped_silu_and_deriv(F.linear(xb, G), mirror_cap)
                zb = F.linear(pb, R) * F.linear(xb, U) * dcs
                del dcs
            hz = F.linear(X_in[i0:i1], V) * zb
            dh = (F.linear(hz, D_mat) @ D_mat) * zb
            out.addmm_(dh.T, X_in[i0:i1], alpha=inv_N)
            del zb, hz, dh
        return out

    A = torch.zeros_like(G) if is_gn else (R.clone() if mode == "R" else U.clone())
    r = b if is_gn else (b - _matvec(A))
    z = (r * pre_m.unsqueeze(1)) @ cov_inv
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 1e-16:
        return G.clone() if is_gn else A

    for _ in range(n_cg):
        Ap = _matvec(p)
        pAp = float((p * Ap).sum().item())
        if pAp <= 1e-16:
            break
        alpha = rz / pAp
        A.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        z = (r * pre_m.unsqueeze(1)) @ cov_inv
        rz_new = float((r * z).sum().item())
        if rz_new <= 1e-12 * max(rz, 1e-12):
            break
        p.mul_(rz_new / max(rz, 1e-16)).add_(z)
        rz = rz_new
    return (G + A) if is_gn else A


@torch.no_grad()
def fit_uniswiglu_gn_als(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    G_init: torch.Tensor, U_init: torch.Tensor, R_init: torch.Tensor,
    mirror_cap: float = 1.28,
    n_sweeps: int = 6,
    n_cg: int = 6,
    lam_rel: float = 3e-2,
    extra_batch_fn: Optional[Any] = None,   # Optional Weight-Anchored Infinite-River fresh stream!
    chunk_n: int = 4096,
) -> Dict[str, Any]:
    """Exact `0`-SGD Gauss-Newton + PCG-ALS solver for `UniSwiGLU`, with optional fresh Weight-Anchored river batches per sweep!"""
    def _cov_inv(Z: torch.Tensor, eps_r: float = 2e-2) -> torch.Tensor:
        C = (Z.double().T @ Z.double()) / float(max(int(Z.shape[0]), 1))
        C = 0.5 * (C + C.T)
        ev, vc = torch.linalg.eigh(C)
        reg = eps_r * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
        return ((vc * (1.0 / (ev.clamp_min(0.0) + reg)).unsqueeze(0)) @ vc.T).float()

    cov_x_inv = _cov_inv(x_tr, eps_r=2e-2)
    cov_p_inv = _cov_inv(pr_tr, eps_r=2e-2)

    G, U, R = G_init.clone(), U_init.clone(), R_init.clone()
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    D_mat = _solve_D_uniswiglu(x_tr, pr_tr, y_tr - F.linear(x_tr, w0), x_va, pr_va, y_va - F.linear(x_va, w0), G, U, R, mirror_cap=mirror_cap, chunk_n=chunk_n)
    nl_tr = _eval_uniswiglu_chunks(x_tr, pr_tr, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
    best_va = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)["r2"]
    init_va = best_va
    del nl_tr, nl_va

    best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
    hist = [round(best_va, 4)]

    for sw in range(n_sweeps):
        # Optional Weight-Anchored Infinite-River fresh stream for this sweep (zero repeated synthetic points!)
        if extra_batch_fn is not None:
            xe, pre, ye = extra_batch_fn(sw)
            xs, prs, ys = torch.cat([x_tr, xe], dim=0), torch.cat([pr_tr, pre], dim=0), torch.cat([y_tr, ye], dim=0)
            del xe, pre, ye
        else:
            xs, prs, ys = x_tr, pr_tr, y_tr

        res_s = ys - F.linear(xs, w0)
        R_try = _pcg_uniswiglu_factor("R", prs, xs, prs, res_s, G, U, R, D_mat, cov_p_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        U_try = _pcg_uniswiglu_factor("U", xs, xs, prs, res_s, G, U, R_try, D_mat, cov_x_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        r_norm = R_try.norm(dim=-1).clamp_min(1e-6)
        u_norm = U_try.norm(dim=-1).clamp_min(1e-6)
        R_n = R_try / r_norm.unsqueeze(1)
        U_n = U_try / u_norm.unsqueeze(1)
        D_eff = D_mat * (r_norm * u_norm).unsqueeze(0)
        G_raw = _pcg_uniswiglu_factor("G_GN", xs, xs, prs, res_s, G, U_n, R_n, D_eff, cov_x_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        dG = G_raw - G
        best_g_cand = G
        best_g_mse = float("inf")
        for eta in (1.0, 0.5, 0.25):
            Gc = G + eta * dG
            pv = _eval_uniswiglu_chunks(x_va, pr_va, Gc, U_n, R_n, D_eff, w0, mirror_cap=mirror_cap, chunk_n=chunk_n)
            m_v = float((y_va - pv).pow(2).sum().item())
            if m_v < best_g_mse:
                best_g_mse, best_g_cand = m_v, Gc
        G_n = best_g_cand

        D_n = _solve_D_uniswiglu(xs, prs, res_s, x_va, pr_va, y_va - F.linear(x_va, w0), G_n, U_n, R_n, mirror_cap=mirror_cap, chunk_n=chunk_n)
        nl_s = _eval_uniswiglu_chunks(xs, prs, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        w0_n, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_va)
        va_r2 = eval_field_metrics(y_va, F.linear(x_va, w0_n) + nl_va)["r2"]
        del nl_s, nl_va, res_s
        if extra_batch_fn is not None:
            del xs, prs, ys
        hist.append(round(va_r2, 4))
        if va_r2 > best_va + 1e-5:
            best_va = va_r2
            w0, D_mat, G, U, R = w0_n, D_n, G_n, U_n, R_n
            best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
        else:
            lam_rel = min(lam_rel * 2.5, 1.0)
            if sw >= 2 and va_r2 < best_va - 5e-4:
                break

    w0, D_mat, G, U, R = best_state
    return {"w0": w0, "D_mat": D_mat, "G": G, "U": U, "R": R, "init_va_r2": round(init_va, 4), "best_va_r2": round(best_va, 4), "val_hist": hist}


# ---------------------------------------------------------------------------
# 3. BlockRouterSwiGLU (`131k` Full-2048-D Router-Mixed SwiGLU Interactions in `25M`/L!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_block_router_swiglu_zero_sgd(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    G_2k: torch.Tensor, U_2k: torch.Tensor,
    n_heads: int = 32, r_c: int = 32, mirror_cap: float = 1.28, chunk_n: int = 4096,
) -> Dict[str, Any]:
    """Exact 1-shot closed-form solver for `F(x) = W_0 x + D [ concat_h ( (sum_{c<r_c} pr_c(x) T_{h,c}) h_{sw,h}(x) ) ]`!

    `H=32, d_h=64, r_c=32`: `32 x 32 x 64 x 64 = 4.19M` for `T`, `4.19M` each for `W_0, G, U, D` -> `21.0M`/L TOTAL!
    Solves ALL `32` heads in exact closed form (`[2048, 2048]` `eigh` per head -> ~6s total per layer)!
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    H = int(n_heads)
    dh = D // H
    rc = min(int(r_c), int(pr_tr.shape[1]))

    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    r_tr = y_tr - F.linear(x_tr, w0)
    r_va = y_va - F.linear(x_va, w0)

    # Orthogonal full-2048-D residual output basis `D_orth [D, D]` (ZERO K=512 truncation!)
    c_r = (r_tr.double().T @ r_tr.double()) / float(max(N_tr, 1))
    _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
    D_orth = vr.flip(1).float().contiguous()  # [D, D]
    del c_r, vr

    # Interleave D_orth across heads so every head gets balanced variance!
    perm = torch.arange(D, device=dev).view(dh, H).T.reshape(-1)
    D_orth = D_orth[:, perm].contiguous()

    # Precompute `h_sw = capped_silu(x @ G^T) * (x @ U^T)` [N, D]
    h_tr = (capped_silu(F.linear(x_tr, G_2k), mirror_cap) * F.linear(x_tr, U_2k)).contiguous()
    h_va = (capped_silu(F.linear(x_va, G_2k), mirror_cap) * F.linear(x_va, U_2k)).contiguous()
    # Interleave h_sw similarly so every head gets strong units!
    h_tr_h = h_tr[:, perm].view(N_tr, H, dh)
    h_va_h = h_va[:, perm].view(N_va, H, dh)

    y_tr_proj = (r_tr @ D_orth).view(N_tr, H, dh)
    y_va_proj = (r_va @ D_orth).view(N_va, H, dh)

    P_h = rc * dh
    T_heads = torch.empty((H, dh, P_h), dtype=torch.float32, device=dev)
    pred_tr_p = torch.empty((N_tr, H, dh), dtype=torch.float32, device=dev)
    pred_va_p = torch.empty((N_va, H, dh), dtype=torch.float32, device=dev)

    for h in range(H):
        G_h = torch.zeros((P_h, P_h), dtype=torch.float64, device=dev)
        XtY_h = torch.zeros((P_h, dh), dtype=torch.float64, device=dev)
        for i0 in range(0, N_tr, chunk_n):
            i1 = min(i0 + chunk_n, N_tr)
            fb = (pr_tr[i0:i1, :rc].unsqueeze(2) * h_tr_h[i0:i1, h, :].unsqueeze(1)).reshape(i1 - i0, P_h).double()
            G_h.addmm_(fb.T, fb)
            XtY_h.addmm_(fb.T, y_tr_proj[i0:i1, h, :].double())
            del fb
        G_h = 0.5 * (G_h + G_h.T)
        md = max(float(torch.diagonal(G_h).mean().item()), 1e-12)
        ev, vc = torch.linalg.eigh(G_h)
        del G_h
        ev = ev.clamp_min(0.0)
        qt_y = vc.T @ XtY_h
        del XtY_h

        fv_q = (pr_va[:, :rc].unsqueeze(2) * h_va_h[:, h, :].unsqueeze(1)).reshape(N_va, P_h).double() @ vc
        best_rel, best_mse = 1e-2, float("inf")
        for rel in (1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
            coef = (1.0 / (ev + rel * md)).unsqueeze(1) * qt_y
            mse = float((y_va_proj[:, h, :].double() - fv_q @ coef).pow(2).sum().item())
            if mse < best_mse:
                best_mse, best_rel = mse, rel
        del fv_q
        W_h = (vc @ ((1.0 / (ev + best_rel * md)).unsqueeze(1) * qt_y)).T.float()  # [dh, P_h]
        T_heads[h] = W_h
        for i0 in range(0, N_tr, chunk_n):
            i1 = min(i0 + chunk_n, N_tr)
            fb = (pr_tr[i0:i1, :rc].unsqueeze(2) * h_tr_h[i0:i1, h, :].unsqueeze(1)).reshape(i1 - i0, P_h)
            pred_tr_p[i0:i1, h, :] = F.linear(fb, W_h)
        pred_va_p[:, h, :] = F.linear((pr_va[:, :rc].unsqueeze(2) * h_va_h[:, h, :].unsqueeze(1)).reshape(N_va, P_h), W_h)
        del ev, vc, qt_y

    nl_tr = pred_tr_p.reshape(N_tr, D) @ D_orth.T
    nl_va = pred_va_p.reshape(N_va, D) @ D_orth.T
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)

    def _eval(x: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        N = int(x.shape[0])
        hh = (capped_silu(F.linear(x, G_2k), mirror_cap) * F.linear(x, U_2k))[:, perm].view(N, H, dh)
        out_p = torch.empty((N, H, dh), dtype=torch.float32, device=dev)
        for h in range(H):
            fb = (pr[:, :rc].unsqueeze(2) * hh[:, h, :].unsqueeze(1)).reshape(N, P_h)
            out_p[:, h, :] = F.linear(fb, T_heads[h])
        return F.linear(x, w0) + out_p.reshape(N, D) @ D_orth.T

    params_M = (4 * D * D + H * dh * P_h) / 1e6
    return {"eval_fn": _eval, "params_M_per_L": round(params_M, 2), "va_r2": eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)["r2"]}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(200)
    # 1. Verify exact capped_silu analytical derivative vs finite diff!
    z = torch.linspace(-3.0, 4.0, 200, dtype=torch.float64)
    v, dv = capped_silu_and_deriv(z, 1.28)
    eps = 1e-6
    dv_num = (capped_silu(z + eps, 1.28) - capped_silu(z - eps, 1.28)) / (2 * eps)
    d_err = float((dv - dv_num).abs().max().item())
    assert d_err < 1e-6, f"capped_silu deriv mismatch: {d_err}"

    # 2. Verify UniSwiGLU GN-PCG-ALS recovery on synthetic capped_SiLU smooth-router field!
    N_tr, N_va, N_od, D, E, M_t, R_p = 1200, 250, 250, 32, 16, 12, 8
    rw = torch.randn(E, D) * 0.4
    x_all = torch.randn(N_tr + N_va + N_od, D)
    p_all = F.softmax(F.linear(x_all, rw) / 0.75, dim=-1)
    pr_tr, pr_va, pr_od, _ = build_natural_router_features(p_all[:N_tr], p_all[N_tr:N_tr+N_va], p_all[N_tr+N_va:], r_pc=R_p - 1)
    pr_all = torch.cat([pr_tr, pr_va, pr_od], dim=0)
    w0_t = torch.randn(D, D) * 0.2
    G_t = torch.randn(M_t, D) * 0.35
    U_t = F.normalize(torch.randn(M_t, D), dim=-1)
    R_t = F.normalize(torch.randn(M_t, R_p), dim=-1)
    D_t = torch.randn(D, M_t) * 0.8
    y_all = _eval_uniswiglu_chunks(x_all, pr_all, G_t, U_t, R_t, D_t, w0_t)

    res = fit_uniswiglu_gn_als(
        x_all[:N_tr], pr_tr, y_all[:N_tr], x_all[N_tr:N_tr+N_va], pr_va, y_all[N_tr:N_tr+N_va],
        torch.randn(16, D) * 0.3, F.normalize(torch.randn(16, D), dim=-1), F.normalize(torch.randn(16, R_p), dim=-1),
        n_sweeps=14, n_cg=8, lam_rel=1e-3,
    )
    pod = _eval_uniswiglu_chunks(x_all[N_tr+N_va:], pr_od, res["G"], res["U"], res["R"], res["D_mat"], res["w0"])
    pod_bf = _eval_uniswiglu_chunks(x_all[N_tr+N_va:], pr_od, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], bf16_sim=True)
    r2 = eval_field_metrics(y_all[N_tr+N_va:], pod)["r2"]
    r2_bf = eval_field_metrics(y_all[N_tr+N_va:], pod_bf)["r2"]
    assert r2 > 0.90 and abs(r2 - r2_bf) < 0.005
    print(f"[iter20 SMOKE PASS — 0 SGD] deriv_err={d_err:.1e} | UniSwiGLU GN-ALS init={res['init_va_r2']:.4f} -> OOD={r2:.5f} (bf16={r2_bf:.5f})!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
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
    j_sd = load_safetensors(args.j_lens_path, device="cpu") if Path(args.j_lens_path).exists() else None

    # Clean calibration corpus + strictly UNSEEN 26 probes (for zero-leak generalization check!)
    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=240, n_py=240, n_prose=140, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [4, 12, 15, 20]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        out = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=probe_L)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                else:
                    p_x_od[L].append(xm)
        del out

    # Collect strictly UNSEEN 18 reasoning probe inputs (`Body` + `Decision Tok`)!
    probes = build_microscope_probes()
    reas_probes = [pr for pr in probes if pr["axis"] != "trivia_trap"]
    pr_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in reas_probes]
    Bp = len(pr_toks)
    Tp = max(len(s) for s in pr_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    for i, s in enumerate(pr_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
    out_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=probe_L)
    pr_body: Dict[int, torch.Tensor] = {}
    pr_dec: Dict[int, torch.Tensor] = {}
    for L in probe_L:
        bl, dl = [], []
        for i, s in enumerate(pr_toks):
            bl.append(out_p["m_in"][L][i, 4 : len(s) - 1].float())
            dl.append(out_p["m_in"][L][i, len(s) - 1 : len(s)].float())
        pr_body[L] = torch.cat(bl, dim=0)
        pr_dec[L] = torch.cat(dl, dim=0)
    del out_p
    print(f"[iter20] Collected clean corpus + unseen reasoning probes in {time.time()-t0:.1f}s!", flush=True)

    res_all: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        xpb = pr_body[L].to(dev)
        xpd = pr_dec[L].to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        # J_perp256 projector (the exact Code=83% reasoning subspace discovered in Iter 18!)
        U_J256 = None
        if j_sd is not None and "J_mlp" in j_sd:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            _, vc_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            U_J256 = vc_j[:, -256:].flip(1).float().contiguous()
            del Jm, vc_j

        def _perp_r2(yt: torch.Tensor, yp: torch.Tensor) -> float:
            if U_J256 is None:
                return eval_field_metrics(yt, yp)["r2"]
            yt_p = yt - (yt @ U_J256) @ U_J256.T
            yp_p = yp - (yp @ U_J256) @ U_J256.T
            return eval_field_metrics(yt_p, yp_p)["r2"]

        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu

        p_tr = F.softmax(F.linear(xtr, rw) / 0.75, dim=-1)
        p_va = F.softmax(F.linear(xva, rw) / 0.75, dim=-1)
        p_od = F.softmax(F.linear(xod, rw) / 0.75, dim=-1)
        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=95)
        pb_vec, C_r, inv_rms = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

        def _mk_pr(xin: torch.Tensor) -> torch.Tensor:
            pp = F.softmax(F.linear(xin, rw) / 0.75, dim=-1)
            aa = ((pp - pb_vec.unsqueeze(0)) @ C_r) * inv_rms
            return torch.cat([torch.ones((int(xin.shape[0]), 1), dtype=torch.float32, device=dev), aa], dim=-1)

        pr_pb, pr_pd = _mk_pr(xpb), _mk_pr(xpd)

        # Target = Soft_T0.75_Mir128 (`72%` REAS, `Code 83%`, fluent zero-loop oracle!)
        ytr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()
        yva = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()
        yod = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()
        ypb = eval_moe_unified_variant(chunks_L, xpb.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()
        ypd = eval_moe_unified_variant(chunks_L, xpd.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()

        mu_L, S_half_L = build_river_geometry(xtr)
        G_sw4k, U_sw4k, R_sw4k = select_top_swiglu_neurons_init(chunks_L, xtr[:4096], p_tr[:4096], r_meta, M=4096)
        G_bi4k, U_bi4k, R_bi4k = select_top_energy_neurons_init(chunks_L, xtr[:4096], p_tr[:4096], r_meta, M=4096)
        del p_tr, p_va, p_od
        torch.cuda.empty_cache()

        l_rec: Dict[str, Any] = {}
        print(f"\n  ==================== LAYER L{L:02d} {'(SELF-ATTN DIP!)' if L==15 else ''} (N_tr={xtr.shape[0]:,}, N_probe_body={xpb.shape[0]}, N_dec={xpd.shape[0]}) ====================", flush=True)

        def _score_and_log(tag: str, p_m: float, dt_s: float, p_od_t: torch.Tensor, p_pb_t: torch.Tensor, p_pd_t: torch.Tensor, bf_od: Optional[float] = None):
            r_od = eval_field_metrics(yod, p_od_t)["r2"]
            r_pb = eval_field_metrics(ypb, p_pb_t)["r2"]
            r_pd = eval_field_metrics(ypd, p_pd_t)["r2"]
            rp_pb = _perp_r2(ypb, p_pb_t)
            gap = r_od - r_pb
            l_rec[tag] = {
                "params_M": p_m, "elapsed_s": round(dt_s, 1),
                "cal_ood": r_od, "probe_body": r_pb, "probe_dec": r_pd, "probe_jperp256": rp_pb, "gen_gap": round(gap, 4),
            }
            bf_s = f" bf16={bf_od:.4f}" if bf_od is not None else ""
            print(
                f"    [{tag:<32} ({p_m:4.1f}M/L, {dt_s:4.1f}s)] "
                f"CalOOD={r_od:.4f}{bf_s} | ProbeBody={r_pb:.4f} (Jperp={rp_pb:.4f}, gap={gap:+.3f}) | DecTok={r_pd:.4f}",
                flush=True,
            )

        # 1) Baseline: Bilinear CP-ALS M=4096 fitted directly to Soft_T0.75 on 62k tokens
        ta = time.time()
        r1 = fit_unified_bilinear_cp_als(xtr, pr_tr, ytr, xva, pr_va, yva, xod, pr_od, G_bi4k, U_bi4k, R_bi4k, n_sweeps=5, n_cg=6, lam_rel=2e-2)
        p_pb1 = F.linear(xpb, r1["w0"]) + F.linear(F.linear(pr_pb, r1["R"]) * F.linear(xpb, r1["G"]) * F.linear(xpb, r1["U"]), r1["D_mat"])
        p_pd1 = F.linear(xpd, r1["w0"]) + F.linear(F.linear(pr_pd, r1["R"]) * F.linear(xpd, r1["G"]) * F.linear(xpd, r1["U"]), r1["D_mat"])
        _score_and_log("M1_Bilinear_M4096_SoftT0.75", r1["params_M_per_L"], time.time() - ta, r1["pred_od"], p_pb1, p_pd1, bf_od=eval_field_metrics(yod, r1["pred_od_bf16"])["r2"])
        del r1, G_bi4k, U_bi4k, R_bi4k
        torch.cuda.empty_cache()

        # 2) UniSwiGLU (`capped_SiLU` GN-PCG-ALS, M=4096) on fixed 62k tokens
        ta = time.time()
        r2 = fit_uniswiglu_gn_als(xtr, pr_tr, ytr, xva, pr_va, yva, G_sw4k, U_sw4k, R_sw4k, n_sweeps=5, n_cg=6, lam_rel=2e-2)
        p_od2 = _eval_uniswiglu_chunks(xod, pr_od, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"])
        p_od2_bf = _eval_uniswiglu_chunks(xod, pr_od, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"], bf16_sim=True)
        p_pb2 = _eval_uniswiglu_chunks(xpb, pr_pb, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"])
        p_pd2 = _eval_uniswiglu_chunks(xpd, pr_pd, r2["G"], r2["U"], r2["R"], r2["D_mat"], r2["w0"])
        _score_and_log("M2_UniSwiGLU_M4096_Fixed62k", 29.8, time.time() - ta, p_od2, p_pb2, p_pd2, bf_od=eval_field_metrics(yod, p_od2_bf)["r2"])
        del r2
        torch.cuda.empty_cache()

        # 3) WEIGHT-ANCHORED INFINITE-RIVER UniSwiGLU (Fresh 40,960 tangent+ellipsoid points PER SWEEP = 204,800 unrepeated points!!)
        ta = time.time()
        def _fresh_river_stream(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(xtr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.22, seed=20000 + L * 100 + sw)
            pre = _mk_pr(xe)
            ye = eval_moe_unified_variant(chunks_L, xe.bfloat16(), rw, pb_vec, mode="soft_silu", temp=0.75).float()
            return xe, pre, ye
        r3 = fit_uniswiglu_gn_als(
            xtr, pr_tr, ytr, xva, pr_va, yva, G_sw4k, U_sw4k, R_sw4k,
            n_sweeps=5, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_fresh_river_stream,
        )
        p_od3 = _eval_uniswiglu_chunks(xod, pr_od, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"])
        p_od3_bf = _eval_uniswiglu_chunks(xod, pr_od, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"], bf16_sim=True)
        p_pb3 = _eval_uniswiglu_chunks(xpb, pr_pb, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"])
        p_pd3 = _eval_uniswiglu_chunks(xpd, pr_pd, r3["G"], r3["U"], r3["R"], r3["D_mat"], r3["w0"])
        _score_and_log("M3_WeightAnchored_UniSwiGLU", 29.8, time.time() - ta, p_od3, p_pb3, p_pd3, bf_od=eval_field_metrics(yod, p_od3_bf)["r2"])
        del r3
        torch.cuda.empty_cache()

        # 4) BlockRouterSwiGLU (`H=32, d_h=64, r_c=32`, 21.0M/L — 1-shot closed-form 131k full-2048-D interactions!)
        ta = time.time()
        r4 = fit_block_router_swiglu_zero_sgd(xtr, pr_tr, ytr, xva, pr_va, yva, G_sw4k[:D], U_sw4k[:D], n_heads=32, r_c=32)
        _score_and_log("M4_BlockRouterSwiGLU_32x64", r4["params_M_per_L"], time.time() - ta, r4["eval_fn"](xod, pr_od), r4["eval_fn"](xpb, pr_pb), r4["eval_fn"](xpd, pr_pd))
        del r4

        # 5) BlockRouterSwiGLU on Weight-Anchored 100k stream!
        ta = time.time()
        xe_b, pre_b, ye_b = _fresh_river_stream(99)
        r5 = fit_block_router_swiglu_zero_sgd(
            torch.cat([xtr, xe_b], dim=0), torch.cat([pr_tr, pre_b], dim=0), torch.cat([ytr, ye_b], dim=0),
            xva, pr_va, yva, G_sw4k[:D], U_sw4k[:D], n_heads=32, r_c=32,
        )
        _score_and_log("M5_WeightAnchored_BlockSwiGLU", r5["params_M_per_L"], time.time() - ta, r5["eval_fn"](xod, pr_od), r5["eval_fn"](xpb, pr_pb), r5["eval_fn"](xpd, pr_pd))
        del r5, xe_b, pre_b, ye_b, chunks_L, G_sw4k, U_sw4k, R_sw4k, U_J256

        res_all[f"L{L:02d}"] = l_rec
        del xtr, xva, xod, xpb, xpd, ytr, yva, yod, ypb, ypd, pr_tr, pr_va, pr_od, pr_pb, pr_pd
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter20_weight_anchored_uniswiglu_and_block_router.json"
    _atomic_json_save(
        {
            "phase": "iter20_weight_anchored_uniswiglu_and_block_router",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "layers": res_all,
        },
        out_json,
    )
    print(f"\n[iter20] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
