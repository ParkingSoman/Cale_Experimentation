#!/usr/bin/env python3
"""Iteration 15: Zero-SiLU + RouterRank96 Live 40L Grand Slam + Full-2048-D Unified Bilinear CP-ALS (`0` SGD!).

Follows directly from Iteration 14's breakthroughs:
  1. `V1_W0_Plus_Q_Router` (ZERO `SiLU` across all 40 layers!) matched `100%` of oracle reasoning (`67%` REAS,
     boosting `CF: 50% -> 67%`!) while slashing trivia `-81%` (`prob: 0.52 -> 0.10`, `margin: +5.36 -> -1.22`)!
  2. `V1_W0_Plus_Q_Router` is algebraically a **Pure Full-2048-D Smooth-Router Bilinear 4-Tensor**:
         F(x) = W_0 x + D ( (R p_r(x)) * (G x) * (U x) )
     where EVERY block `(D, R, G, U)` is STRICTLY LINEAR LEAST SQUARES (`0` SGD, exact normal equations via
     `eigh` + exact `fp32` Preconditioned Conjugate Gradient `PCG`)!

PART 1 (~55s on A100 — Pillar-1 Grand Slam: Zero-SiLU + RouterRank96 Live 40L + Socratic Replies!):
  - `P0_QRouter_Full256`       (Iter 14 champ: `67%` REAS / `12%` Triv)
  - `P1_QRouter_Rank96`        (**BOTH zero-label trivia killers combined: Zero-SiLU + RouterRank96!**)
  - `P2_QRouter_Rank64`        (Zero-SiLU + RouterRank64!)
  - `P3_QRouter_T1.0_Rank96`   (Zero-SiLU + T=1.0 + RouterRank96!)

PART 2 (~4 min on A100 — Exact `0`-SGD Full-2048-D Unified Bilinear CP-ALS on `L04, L12, L20, L28`!):
  Initialized from the top-`M` exact manifold-energy neurons across ALL 256 experts (zero random drift!),
  then refined with exact `0`-SGD Alternating Linear Least Squares (`D` via `eigh`, `R/G/U` via exact `fp32` PCG,
  strictly validation-gated on `x_va`, evaluated OOD on `x_od` against BOTH `Q_Router` AND `Soft_T0.75`!):
    - `C0_Init_M4096_ExactD`     (0 ALS sweeps — top-4096 exact neurons + exact closed-form `D`!)
    - `C1_CPALS_M1024`           (10.6M/L -> `0.42B` across 40L -> **`2.49B` total RCM!**)
    - `C2_CPALS_M2048`           (17.0M/L -> `0.68B` across 40L -> **`2.75B` total RCM!**)
    - `C3_CPALS_M4096`           (29.8M/L -> `0.60B` on `L00..L19` + `0.18B` on `L20..L39` -> **`2.85B` total RCM!**)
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

from full2048_router_bilinear_and_quad_oracle_xray import fit_router_pca_basis  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from surgical_autopsy_and_jspace_attn_poly_xray import eval_j_r2  # noqa: E402
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Router SVD Rank Truncation + Natural Smooth Router Basis
# ---------------------------------------------------------------------------

@torch.no_grad()
def svd_truncate_matrix(W: torch.Tensor, rank: int) -> torch.Tensor:
    if rank >= min(int(W.shape[0]), int(W.shape[1])):
        return W
    u, s, vh = torch.linalg.svd(W.float(), full_matrices=False)
    return ((u[:, :rank] * s[:rank].unsqueeze(0)) @ vh[:rank, :]).to(W.dtype).contiguous()


@torch.no_grad()
def build_natural_router_features(
    p_tr: torch.Tensor,     # [N_tr, E]
    p_va: torch.Tensor,
    p_od: torch.Tensor,
    r_pc: int = 63,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Build natural-scale router basis `p_r(x) = [1.0, ((p(x) - p_bar) @ C_r) / pc_rms]` `[N, 1 + r_pc]`.

    Natural SVD scaling (single global scalar `pc_rms`, no amplifying tiny noise PCs!) keeps ridge well-conditioned!
    """
    pb = p_tr.double().mean(dim=0)  # [E]
    pc_tr = p_tr.double() - pb.unsqueeze(0)
    cov = (pc_tr.T @ pc_tr) / float(max(int(p_tr.shape[0]), 1))
    cov = 0.5 * (cov + cov.T)
    _, evecs = torch.linalg.eigh(cov)
    r = min(int(r_pc), int(p_tr.shape[1]))
    C = evecs[:, -r:].flip(1).float().contiguous()  # [E, r]
    # Single global RMS scale so ||alpha||_2 ~ O(1) matching the leading constant 1.0!
    proj_tr = (p_tr.float() - pb.float().unsqueeze(0)) @ C
    pc_rms = float(proj_tr.pow(2).sum(dim=-1).mean().sqrt().clamp_min(1e-6).item())
    inv_rms = 1.0 / pc_rms

    def _mk(p: torch.Tensor) -> torch.Tensor:
        a = ((p.float() - pb.float().unsqueeze(0)) @ C) * inv_rms
        return torch.cat([torch.ones((int(p.shape[0]), 1), dtype=torch.float32, device=p.device), a], dim=-1)

    return _mk(p_tr), _mk(p_va), _mk(p_od), {"p_bar": pb.float(), "C_r": C, "pc_rms": torch.tensor(pc_rms)}


# ---------------------------------------------------------------------------
# 2. Exact `0`-SGD Full-2048-D Unified Bilinear CP-ALS Solver (`eigh` + `fp32 PCG`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_top_energy_neurons_init(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,        # [N_sub, D] (e.g. 4096 tokens)
    p_sub: torch.Tensor,        # [N_sub, E] smooth router probs
    r_meta: Dict[str, torch.Tensor],
    M: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the top-`M` exact bilinear neurons across ALL 256 experts by manifold output energy,
    mapping each neuron's parent expert `e` smoothly onto `p_r(x)` -> `(G [M, D], U [M, D], R [M, R_p])`!"""
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)
    pb = r_meta["p_bar"].to(dev)       # [E]
    C_r = r_meta["C_r"].to(dev)        # [E, r_pc]
    pc_rms = float(r_meta["pc_rms"].item())

    all_e: List[torch.Tensor] = []
    # Collect per-chunk energies first to avoid keeping all 131k G/U copies
    en_list: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (0.5 * ga * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)  # [be, C]
        dn_sq = ch["dn_full"].float().pow(2).sum(dim=1)                             # [be, C]
        en_list.append((act_sq * dn_sq).reshape(-1))
        del ga, ua, act_sq, dn_sq
    en_all = torch.cat(en_list, dim=0)  # [E*C]
    _, top_flat = torch.topk(en_all, k=min(int(M), int(en_all.numel())))

    # Gather exact G, U, parent_e for top_flat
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
            le = top_e[idx] - e0
            lc = top_c[idx]
            G[idx] = ch["g_full"][le, lc].float()
            U[idx] = ch["u_full"][le, lc].float()

    # Exact smooth projection of one-hot `p_{e}(x)` onto `[1, ((p - p_bar) @ C_r) / pc_rms]`:
    # p_e(x) = p_bar[e] + (p(x) - p_bar) @ e_e ~= p_bar[e] * 1 + ((p - p_bar) @ C_r / pc_rms) @ (pc_rms * C_r[e])!
    R = torch.cat([pb[top_e].unsqueeze(1), C_r[top_e] * pc_rms], dim=-1).contiguous()  # [M, 1 + r_pc]
    # Unit-normalize rows of G, U, R (clean conditioning before exact closed-form D solve!)
    G = F.normalize(G, dim=-1)
    U = F.normalize(U, dim=-1)
    R = F.normalize(R, dim=-1)
    return G, U, R


@torch.no_grad()
def _eval_bilinear_chunks(
    x: torch.Tensor,
    pr: torch.Tensor,
    G: torch.Tensor,    # [M, D]
    U: torch.Tensor,    # [M, D]
    R: torch.Tensor,    # [M, R_p]
    D_mat: torch.Tensor,# [D, M]
    w0: torch.Tensor,   # [D, D]
    bf16_sim: bool = False,
    chunk_n: int = 4096,
) -> torch.Tensor:
    N, D = int(x.shape[0]), int(x.shape[1])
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
        h = (F.linear(pb, Rb).float() * F.linear(xb, Gb).float() * F.linear(xb, Ub).float())
        if bf16_sim:
            out[i0:i1] = F.linear(xb, w0b).float() + F.linear(h.bfloat16(), Db).float()
        else:
            out[i0:i1] = F.linear(xb, w0b) + F.linear(h, Db)
    return out


@torch.no_grad()
def _solve_D_exact_ridge(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, r_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, r_va: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, float]:
    """Exact closed-form `fp64` ridge CV solving for `D_mat [D, M]` across ALL 2,048 output dims!"""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    M = int(G.shape[0])

    # Column RMS normalization for exact conditioning
    col_sq = torch.zeros((M,), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        hb = (F.linear(pr_tr[i0:i1], R) * F.linear(x_tr[i0:i1], G) * F.linear(x_tr[i0:i1], U)).double()
        col_sq.add_(hb.pow(2).sum(dim=0))
        del hb
    col_inv = (1.0 / (col_sq / float(max(N_tr, 1))).sqrt().clamp_min(1e-6)).float()

    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    HtY = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        hb = (F.linear(pr_tr[i0:i1], R) * F.linear(x_tr[i0:i1], G) * F.linear(x_tr[i0:i1], U) * col_inv.unsqueeze(0)).double()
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
        hb = (F.linear(pr_va[i0:i1], R) * F.linear(x_va[i0:i1], G) * F.linear(x_va[i0:i1], U) * col_inv.unsqueeze(0)).double()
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
    W_n = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_y)).T.float()  # [D, M]
    D_mat = (W_n * col_inv.unsqueeze(0)).contiguous()
    del evals, evecs, qt_y
    return D_mat, best_rel


@torch.no_grad()
def _pcg_solve_factor(
    mode: str,           # "G" | "U" | "R"
    X_in: torch.Tensor,  # [N, Din] (x_tr for G/U, pr_tr for R)
    x_tr: torch.Tensor,
    pr_tr: torch.Tensor,
    res_tr: torch.Tensor,# [N, D_out] = y_tr - W0 x_tr
    G: torch.Tensor,
    U: torch.Tensor,
    R: torch.Tensor,
    D_mat: torch.Tensor, # [D_out, M]
    cov_inv: torch.Tensor,# [Din, Din] regularized inverse covariance preconditioner
    lam_rel: float = 2e-2,
    n_cg: int = 8,
    chunk_n: int = 4096,
) -> torch.Tensor:
    """Exact `0`-SGD Preconditioned Conjugate Gradient (`fp32`) solving the strictly convex quadratic normal equations:

        min_A  (1/N) || res_tr - D_mat (Z * (X_in A^T)) ||_F^2 + lam * sum_m ||d_m||^2 z_m_rms^2 ||A_m||^2

    Updates ALL `M x Din` parameters simultaneously with exact CG step sizes (ZERO learning rates, ZERO SGD!).
    """
    N = int(X_in.shape[0])
    M = int(G.shape[0])
    Din = int(X_in.shape[1])
    inv_N = 1.0 / float(max(N, 1))
    dev = X_in.device

    A0 = G if mode == "G" else (U if mode == "U" else R)
    d_sq = D_mat.pow(2).sum(dim=0).clamp_min(1e-10)  # [M]

    # Precompute scalar multiplier stats `z_sq_mean [M]` AND RHS `b = (1/N) ((res_tr @ D_mat) * Z)^T @ X_in`
    z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
    b = torch.zeros((M, Din), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x_tr[i0:i1], pr_tr[i0:i1]
        if mode == "G":
            zb = F.linear(pb, R) * F.linear(xb, U)
        elif mode == "U":
            zb = F.linear(pb, R) * F.linear(xb, G)
        else:
            zb = F.linear(xb, G) * F.linear(xb, U)
        z_sq.add_(zb.pow(2).sum(dim=0))
        rd = (res_tr[i0:i1] @ D_mat) * zb  # [nb, M]
        b.addmm_(rd.T, X_in[i0:i1])
        del zb, rd
    z_sq.mul_(inv_N)
    b.mul_(inv_N)

    # Scale-invariant ridge per unit `m`: `reg_m = lam_rel * d_sq * z_sq`
    reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)  # [M]
    # Exact diagonal-Kronecker preconditioner: `pre_m * (V @ cov_inv)`
    pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)     # [M]

    def _matvec(V: torch.Tensor) -> torch.Tensor:
        out = V * reg_m.unsqueeze(1)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = x_tr[i0:i1], pr_tr[i0:i1]
            if mode == "G":
                zb = F.linear(pb, R) * F.linear(xb, U)
            elif mode == "U":
                zb = F.linear(pb, R) * F.linear(xb, G)
            else:
                zb = F.linear(xb, G) * F.linear(xb, U)
            hz = F.linear(X_in[i0:i1], V) * zb       # [nb, M]
            # (hz @ D^T) @ D is O(N * M * D_out), optimal when M >= D_out!
            dh = (F.linear(hz, D_mat) @ D_mat) * zb  # [nb, M]
            out.addmm_(dh.T, X_in[i0:i1], alpha=inv_N)
            del zb, hz, dh
        return out

    # Standard Preconditioned Conjugate Gradient starting from warm start A0!
    A = A0.clone()
    r = b - _matvec(A)
    z = (r * pre_m.unsqueeze(1)) @ cov_inv
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 1e-16:
        return A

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
        beta = rz_new / max(rz, 1e-16)
        p.mul_(beta).add_(z)
        rz = rz_new
    return A


@torch.no_grad()
def fit_unified_bilinear_cp_als(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    x_od: torch.Tensor, pr_od: torch.Tensor,
    G_init: torch.Tensor, U_init: torch.Tensor, R_init: torch.Tensor,
    n_sweeps: int = 8,
    n_cg: int = 6,
    lam_rel: float = 3e-2,
    chunk_n: int = 4096,
) -> Dict[str, Any]:
    """Full `0`-SGD Unified Bilinear CP-ALS (`eigh` for `W_0, D`; `fp32 PCG` for `R, G, U`; strict `val` gating!)."""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    M = int(G_init.shape[0])
    R_p = int(R_init.shape[1])

    # Precompute regularized inverse covariances for exact PCG preconditioning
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
    D_mat, _ = _solve_D_exact_ridge(x_tr, pr_tr, y_tr - F.linear(x_tr, w0), x_va, pr_va, y_va - F.linear(x_va, w0), G, U, R, chunk_n=chunk_n)

    # Re-center W0 once after init D
    nl_tr = _eval_bilinear_chunks(x_tr, pr_tr, G, U, R, D_mat, torch.zeros_like(w0), chunk_n=chunk_n)
    nl_va = _eval_bilinear_chunks(x_va, pr_va, G, U, R, D_mat, torch.zeros_like(w0), chunk_n=chunk_n)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
    best_va = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)["r2"]
    init_va = best_va
    init_od = _eval_bilinear_chunks(x_od, pr_od, G, U, R, D_mat, w0, chunk_n=chunk_n)
    del nl_tr, nl_va

    best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
    hist = [round(best_va, 4)]

    for sw in range(n_sweeps):
        res_tr = y_tr - F.linear(x_tr, w0)
        # 1) Exact PCG solve for R
        R_try = _pcg_solve_factor("R", pr_tr, x_tr, pr_tr, res_tr, G, U, R, D_mat, cov_p_inv, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        # 2) Exact PCG solve for G
        G_try = _pcg_solve_factor("G", x_tr, x_tr, pr_tr, res_tr, G, U, R_try, D_mat, cov_x_inv, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        # 3) Exact PCG solve for U
        U_try = _pcg_solve_factor("U", x_tr, x_tr, pr_tr, res_tr, G_try, U, R_try, D_mat, cov_x_inv, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        # Unit-normalize G, U, R before exact closed-form D solve (guarantees bf16 conditioning!)
        G_n = F.normalize(G_try, dim=-1)
        U_n = F.normalize(U_try, dim=-1)
        R_n = F.normalize(R_try, dim=-1)
        # 4) Exact closed-form ridge CV for D + W0 re-centering
        D_n, _ = _solve_D_exact_ridge(x_tr, pr_tr, res_tr, x_va, pr_va, y_va - F.linear(x_va, w0), G_n, U_n, R_n, chunk_n=chunk_n)
        nl_tr = _eval_bilinear_chunks(x_tr, pr_tr, G_n, U_n, R_n, D_n, torch.zeros_like(w0), chunk_n=chunk_n)
        nl_va = _eval_bilinear_chunks(x_va, pr_va, G_n, U_n, R_n, D_n, torch.zeros_like(w0), chunk_n=chunk_n)
        w0_n, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
        va_r2 = eval_field_metrics(y_va, F.linear(x_va, w0_n) + nl_va)["r2"]
        del nl_tr, nl_va, res_tr
        hist.append(round(va_r2, 4))
        if va_r2 > best_va + 1e-5:
            best_va = va_r2
            w0, D_mat, G, U, R = w0_n, D_n, G_n, U_n, R_n
            best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
        else:
            # Increase damping slightly if val stalled; stop if no progress
            lam_rel = min(lam_rel * 2.5, 1.0)
            if sw >= 2 and va_r2 < best_va - 5e-4:
                break

    w0, D_mat, G, U, R = best_state
    pred_od = _eval_bilinear_chunks(x_od, pr_od, G, U, R, D_mat, w0, bf16_sim=False, chunk_n=chunk_n)
    pred_od_bf16 = _eval_bilinear_chunks(x_od, pr_od, G, U, R, D_mat, w0, bf16_sim=True, chunk_n=chunk_n)
    params_M = (D * D + 3 * M * D + M * R_p + 256 * R_p) / 1e6
    return {
        "w0": w0, "D_mat": D_mat, "G": G, "U": U, "R": R,
        "init_va_r2": round(init_va, 4),
        "best_va_r2": round(best_va, 4),
        "val_hist": hist,
        "init_od": init_od,
        "pred_od": pred_od,
        "pred_od_bf16": pred_od_bf16,
        "params_M_per_L": round(params_M, 2),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(91)
    N_tr, N_va, N_od, D, E, M_t, R_p = 1500, 300, 300, 32, 16, 12, 8
    rw = torch.randn(E, D) * 0.4
    x_all = torch.randn(N_tr + N_va + N_od, D)
    p_all = F.softmax(F.linear(x_all, rw) / 0.75, dim=-1)
    pr_tr, pr_va, pr_od, _ = build_natural_router_features(p_all[:N_tr], p_all[N_tr:N_tr+N_va], p_all[N_tr+N_va:], r_pc=R_p - 1)
    pr_all = torch.cat([pr_tr, pr_va, pr_od], dim=0)

    # Ground truth rank-M_t smooth-router bilinear tensor
    w0_t = torch.randn(D, D) * 0.2
    G_t = F.normalize(torch.randn(M_t, D), dim=-1)
    U_t = F.normalize(torch.randn(M_t, D), dim=-1)
    R_t = F.normalize(torch.randn(M_t, R_p), dim=-1)
    D_t = torch.randn(D, M_t) * 0.8
    y_all = _eval_bilinear_chunks(x_all, pr_all, G_t, U_t, R_t, D_t, w0_t)

    # Random init -> exact 0-SGD CP-ALS MUST recover near-1.000!
    M_fit = 16
    G0 = F.normalize(torch.randn(M_fit, D), dim=-1)
    U0 = F.normalize(torch.randn(M_fit, D), dim=-1)
    R0 = F.normalize(torch.randn(M_fit, R_p), dim=-1)
    res = fit_unified_bilinear_cp_als(
        x_all[:N_tr], pr_tr, y_all[:N_tr],
        x_all[N_tr:N_tr+N_va], pr_va, y_all[N_tr:N_tr+N_va],
        x_all[N_tr+N_va:], pr_od,
        G0, U0, R0, n_sweeps=10, n_cg=8, lam_rel=1e-3,
    )
    r2_fp32 = eval_field_metrics(y_all[N_tr+N_va:], res["pred_od"])["r2"]
    r2_bf16 = eval_field_metrics(y_all[N_tr+N_va:], res["pred_od_bf16"])["r2"]
    # Exact det & no_dc check
    y0 = _eval_bilinear_chunks(torch.zeros(2, D), pr_od[:2], res["G"], res["U"], res["R"], res["D_mat"], res["w0"])
    y_det1 = _eval_bilinear_chunks(x_all[N_tr+N_va:], pr_od, res["G"], res["U"], res["R"], res["D_mat"], res["w0"])
    y_det2 = _eval_bilinear_chunks(x_all[N_tr+N_va:], pr_od, res["G"], res["U"], res["R"], res["D_mat"], res["w0"])
    assert r2_fp32 > 0.96, f"Expected near-exact CP-ALS recovery, got {r2_fp32} (hist={res['val_hist']})"
    assert abs(r2_fp32 - r2_bf16) < 0.005, f"bf16 parity drift: {r2_fp32} vs {r2_bf16}"
    assert float(y0.abs().max()) == 0.0
    assert float((y_det1 - y_det2).abs().max()) == 0.0
    print(f"[iter15 SMOKE PASS — 0 SGD] Unified Bilinear CP-ALS init={res['init_va_r2']:.4f} -> OOD_R2={r2_fp32:.5f} | bf16={r2_bf16:.5f} | det=0.0 | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 3. Main A100 Iteration-15 Experiment
# ---------------------------------------------------------------------------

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

    j_lens_p = Path(args.j_lens_path)
    j_sd = load_safetensors(str(j_lens_p), device="cpu") if j_lens_p.exists() else None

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

    probe_L = [4, 12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq = [0.0] * R
    tcnt = [0] * R

    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 64 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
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
        if i0 < 64:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    cal_x_L[L].append(out["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del out, ids_b, am_b
    print(f"[iter15] Collected states in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: PILLAR-1 GRAND SLAM — ZERO-SiLU + ROUTER-RANK-96 LIVE 40L!
    # -------------------------------------------------------------------------
    print("\n=== PART 1: PILLAR-1 GRAND SLAM (ZERO-SiLU `W0 + Q_Router` + RouterRank SVD!) ===", flush=True)
    tp1 = time.time()
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)

    p1_specs = [
        ("P0_QRouter_Full256_T0.75", 256, 0.75),
        ("P1_QRouter_Rank96_T0.75",   96, 0.75),
        ("P2_QRouter_Rank64_T0.75",   64, 0.75),
        ("P3_QRouter_Rank96_T1.00",   96, 1.00),
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {s[0]: h_init.clone() for s in p1_specs}
    r2_avg: Dict[str, List[float]] = {s[0]: [] for s in p1_specs}

    for L in range(R):
        layer = engine.layers[L]
        rw_full = layer.mlp.gate.weight
        moe = engine.moe_nf4[L]
        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu

        xc = torch.cat(cal_x_L[L], dim=0)[:6144].float().to(dev)
        n_c_tr = int(0.82 * int(xc.shape[0]))
        xc_tr, xc_va = xc[:n_c_tr], xc[n_c_tr:]
        p_bar_L = F.softmax(F.linear(xc_tr, rw_full.float()) / 0.75, dim=-1).mean(dim=0)

        y_s_all = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw_full, p_bar_L, mode="soft_silu", temp=0.75).float()
        r_raw = math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12))
        sc_soft = min(7.0, max(0.5, r_raw / float(y_s_all.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_s_tr, y_s_va = y_s_all[:n_c_tr] * sc_soft, y_s_all[n_c_tr:] * sc_soft
        del y_s_all

        w0_y, _ = solve_ridge_eigen_cv(xc_tr, y_s_tr, xc_va, y_s_va)
        r_va = y_s_va - F.linear(xc_va, w0_y)

        rw_cache = {256: rw_full, 96: svd_truncate_matrix(rw_full, 96), 64: svd_truncate_matrix(rw_full, 64)}
        for pname, r_rk, r_t in p1_specs:
            rw_u = rw_cache[r_rk]
            z_all = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw_u, p_bar_L, mode="soft_quad", temp=r_t).float()
            wz, _ = solve_ridge_eigen_cv(xc_tr, z_all[:n_c_tr], xc_va, z_all[n_c_tr:])
            rz_va = z_all[n_c_tr:] - F.linear(xc_va, wz)
            a = float((rz_va * r_va).sum() / rz_va.pow(2).sum().clamp_min(1e-12))
            w_eff = (w0_y - a * wz).contiguous()
            r2_avg[pname].append(eval_field_metrics(y_s_va, F.linear(xc_va, w_eff) + a * z_all[n_c_tr:])["r2"])
            del z_all, wz, rz_va

            h = h_vars[pname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            y_m = F.linear(m_flat.float(), w_eff) + a * eval_moe_unified_variant(chunks_L, m_flat, rw_u, p_bar_L, mode="soft_quad", temp=r_t).float()
            m_out = (y_m + sh_o.float()).to(engine.dtype).view(Bp, Tp, D)
            h_vars[pname] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del chunks_L, xc, w0_y, rw_cache
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [Part 1 layer-major] L{L:02d}/39 done ({time.time()-tp1:.1f}s)", flush=True)

    p1_res: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for pname, r_rk, r_t in p1_specs:
        h_fin = engine.final_mixer(h_vars[pname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        mr2 = sum(r2_avg[pname]) / max(len(r2_avg[pname]), 1)
        print(
            f"  [{pname:<26} (40L_R2={mr2:.3f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p1_res[pname] = {"router_rank": r_rk, "temp": r_t, "mean_40L_val_r2": round(mr2, 4), "four_axis": ev}

    del h_vars, h_init, ids_p, am_p, pe_p, idx_p, conv_p, cal_x_L
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: EXACT `0`-SGD FULL-2048-D UNIFIED BILINEAR CP-ALS (`M = 1024, 2048, 4096`)!
    # -------------------------------------------------------------------------
    print("\n=== PART 2: EXACT `0`-SGD FULL-2048-D UNIFIED BILINEAR CP-ALS ON L04, L12, L20, L28 ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        J_mlp_half = None
        if j_sd is not None and "J_mlp" in j_sd:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_mlp_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            del Jm, ev_jm, vc_jm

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
        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=63)
        p_bar = r_meta["p_bar"]

        # Targets: BOTH `Soft_T0.75_Mir128` AND our new Zero-SiLU `W0 + Q_Router`!
        ys_tr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        ys_va = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        ys_od = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()

        qr_tr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()
        qr_va = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()
        qr_od = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()

        # Construct exact `W0 + a * Q_Router` target (the 67% REAS / 12% Triv Zero-SiLU target!)
        w0_s, _ = solve_ridge_eigen_cv(xtr, ys_tr, xva, ys_va)
        w0_q, _ = solve_ridge_eigen_cv(xtr, qr_tr, xva, qr_va)
        rs_va, rq_va = ys_va - F.linear(xva, w0_s), qr_va - F.linear(xva, w0_q)
        a_q = float((rq_va * rs_va).sum() / rq_va.pow(2).sum().clamp_min(1e-12))
        w_eff_q = w0_s - a_q * w0_q
        yq_tr = F.linear(xtr, w_eff_q) + a_q * qr_tr
        yq_va = F.linear(xva, w_eff_q) + a_q * qr_va
        yq_od = F.linear(xod, w_eff_q) + a_q * qr_od
        del qr_tr, qr_va, qr_od, w0_q, rs_va, rq_va

        # Top-4096 exact manifold-energy neurons init (used as nested prefixes M=1024, 2048, 4096!)
        G4k, U4k, R4k = select_top_energy_neurons_init(chunks_L, xtr[:4096], p_tr[:4096], r_meta, M=4096)
        del chunks_L, p_tr, p_va, p_od
        torch.cuda.empty_cache()

        l_rec: Dict[str, Any] = {}
        print(f"\n  ==================== LAYER L{L:02d} (N_tr={xtr.shape[0]:,}, N_ood={xod.shape[0]:,}) ====================", flush=True)
        print(f"    [Oracle Q_Router vs SoftT0.75] Euc={eval_field_metrics(ys_od, yq_od)['r2']:.4f} | J_OOD={eval_j_r2(ys_od, yq_od, J_mlp_half):.4f}", flush=True)
        print(f"    [W0_Linear (4.2M/L)          ] vs_Soft={eval_field_metrics(ys_od, F.linear(xod, w0_s))['r2']:.4f} | vs_QRouter={eval_field_metrics(yq_od, F.linear(xod, w0_s))['r2']:.4f}", flush=True)

        for M, n_sw in [(1024, 8), (2048, 8), (4096, 6)]:
            ta = time.time()
            # Fit directly to the clean Zero-SiLU `yq` target (and score against BOTH `yq_od` and `ys_od`!)
            res = fit_unified_bilinear_cp_als(
                xtr, pr_tr, yq_tr, xva, pr_va, yq_va, xod, pr_od,
                G4k[:M], U4k[:M], R4k[:M],
                n_sweeps=n_sw, n_cg=6, lam_rel=3e-2, chunk_n=4096,
            )
            init_q = eval_field_metrics(yq_od, res["init_od"])["r2"]
            init_s = eval_field_metrics(ys_od, res["init_od"])["r2"]
            fin_q = eval_field_metrics(yq_od, res["pred_od"])["r2"]
            fin_q_bf = eval_field_metrics(yq_od, res["pred_od_bf16"])["r2"]
            fin_s = eval_field_metrics(ys_od, res["pred_od"])["r2"]
            fin_js = eval_j_r2(ys_od, res["pred_od"], J_mlp_half)
            fin_jq = eval_j_r2(yq_od, res["pred_od"], J_mlp_half)
            l_rec[f"CPALS_M{M}"] = {
                "M": M, "params_M_per_L": res["params_M_per_L"], "elapsed_s": round(time.time() - ta, 1),
                "init_vs_q": init_q, "init_vs_soft": init_s,
                "vs_q": fin_q, "vs_q_bf16": fin_q_bf, "j_vs_q": fin_jq,
                "vs_soft": fin_s, "j_vs_soft": fin_js, "val_hist": res["val_hist"],
            }
            print(
                f"    [CPALS_M{M:<4} ({res['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] "
                f"vs_QRouter: {init_q:.4f} -> {fin_q:.4f} (bf16={fin_q_bf:.4f}, J={fin_jq:.4f}) | "
                f"vs_Soft: {init_s:.4f} -> {fin_s:.4f} (J={fin_js:.4f}) | hist={res['val_hist']}",
                flush=True,
            )
            del res
            torch.cuda.empty_cache()

        p2_res[f"L{L:02d}"] = l_rec
        del xtr, xva, xod, pr_tr, pr_va, pr_od, ys_tr, ys_va, ys_od, yq_tr, yq_va, yq_od, G4k, U4k, R4k, J_mlp_half
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter15_unified_bilinear_cp_als.json"
    _atomic_json_save(
        {
            "phase": "iter15_unified_bilinear_cp_als",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_zero_silu_router_rank_40L": p1_res,
            "part2_unified_bilinear_cp_als": p2_res,
        },
        out_json,
    )
    print(f"\n[iter15] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
