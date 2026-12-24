#!/usr/bin/env python3
r"""
Unified Experiment U11A: 90-Second Strict Held-Out Geometry Tournament at `27M`/Layer (`1.08B` MoE -> `2.97B < 3B` Total!) (`exp_u11a_geometry_tournament_bf16.py`)
====================================================================================================================================================================
Co-designed with Astra at 30,000ft to shatter the `mean_rel = 0.535` ceiling of hard-deleting 81% of experts (`E=48/256`)!
Uses strictly **80% Train / 20% Unseen Held-Out Sequence Split** on `_u10_shfixonly_ultragen_cal_v1.pt` (folded `T35B_ShFix_Only`,
`0` PLE, `0` SGD, `0` quant, pure BF16 storage!) across the 6 decisive layers `[0, 3, 25, 28, 34, 39]`:

  1. Exact Output Spectral Floor `eps_floor(r)` at `r in {384, 512, 768, 1024}` on `R = Y - F_sh(X) - X W_0^T`.
  2. Strict Held-Out Pure-BF16 Relative Error Shootout at MATCHED `~27.0M`/layer (`1.08B` MoE total):
     - `Ctrl_U10_Matched27M`   : Current U10 `CoopPrune` (`E=128` early / `E=48` deep, full `2048`-D)
     - `A1_PCA_512_512_E256`   : Bilateral `P_in [512, 2048]`, `P_out [2048, 512]` (RRR!), ALL `E=256`, `C=52`
     - `A2_PCA_384_768_E256`   : Astra #1 Asymmetric `384/768` (RRR!), ALL `E=256`, `C=51`
     - `A2s_Sens_384_768_E256` : Sensitivity-weighted `P_in` + `384/768` RRR, ALL `E=256`, `C=51`
     - `A3_PCA_384_1024_E256`  : Asymmetric `384/1024` (RRR!), ALL `E=256`, `C=43`
     - `A4_In512_FullOut_E256` : Input-only `P_in [512, 2048]`, FULL `2048`-D output (`0` output rank floor!), ALL `E=256`, `C=27`
     - `A2_Plus_Wup_E256`      : Exact same params as `A2` + 1 zero-SGD closed-form PCG proximal `W_up` refit + final `W_down`!
     - `A4_Plus_Wup_E256`      : Exact same params as `A4` + 1 zero-SGD closed-form PCG proximal `W_up` refit + final `W_down`!
     - `B_FiLM_M3563_E256`     : Shared full-2048-D `M=3563` SwiGLU dictionary + expert diagonal `gamma[256, M]` (2-pass closed-form PCG!)
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from exp_u5_atlas_pcg_unified_bf16 import _pre_mlp_layer  # noqa: E402
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u9b_unified_champion_sub3b_bf16 as u9b  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402

PHASE_TAG = "exp_u11a_geometry_tournament_bf16"
TARGET_LAYERS = [0, 3, 25, 28, 34, 39]
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16)


@torch.no_grad()
def _topk_route(x: torch.Tensor, rw: torch.Tensor, k: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    rp = F.softmax(F.linear(x.float(), rw.float()), dim=-1)
    tv, ti = torch.topk(rp, k=k, dim=-1)
    tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
    return ti, tw


@torch.no_grad()
def _compute_pca_basis(X: torch.Tensor, W: torch.Tensor, r: int) -> torch.Tensor:
    """Weighted uncentered PCA of `X [N, D]` -> orthonormal `P_in [r, D]` fp32."""
    sw = W.float().sqrt().unsqueeze(1)
    Xw = X.float() * sw
    G = Xw.T @ Xw
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)
    return evecs[:, -r:].flip(1).T.contiguous()  # [r, D]


@torch.no_grad()
def _compute_sensitivity_pin(
    X: torch.Tensor, W: torch.Tensor, rw: torch.Tensor, gu_full: torch.Tensor, dn_full: torch.Tensor, r: int
) -> torch.Tensor:
    """
    Astra's exact Sensitivity-Weighted Input Basis:
      J_{ej} = SiLU'(g) u w_g + SiLU(g) w_u
      S = sum_t w_t sum_{e in top8} a_{te}^2 sum_j ||d_{ej}||^2 J_{ej} J_{ej}^T
      Eigendecompose Sigma_x^{1/2} S Sigma_x^{1/2} -> P_in = orth(V_r^T Sigma_x^{-1/2})!
    """
    dev = rw.device
    N, D = int(X.shape[0]), int(X.shape[1])
    E, C = int(dn_full.shape[0]), int(dn_full.shape[2])
    dn_n2 = dn_full.float().pow(2).sum(dim=1)  # [E, C]
    S_mat = torch.zeros((D, D), device=dev, dtype=torch.float32)
    Sig_x = torch.zeros((D, D), device=dev, dtype=torch.float32)

    # Subsample up to 4096 tokens for super-fast ~0.6s exact sensitivity accumulation!
    step = max(1, N // 4096)
    idx_sub = torch.arange(0, N, step, device=X.device)[:4096]
    Xs = X.index_select(0, idx_sub).to(dev)
    Ws = W.index_select(0, idx_sub).to(dev).float()

    for c0 in range(0, int(Xs.shape[0]), 512):
        xc = Xs[c0 : c0 + 512]
        wc = Ws[c0 : c0 + 512]
        nc = int(xc.shape[0])
        Sig_x.add_((xc.float() * wc.sqrt().unsqueeze(1)).T @ (xc.float() * wc.sqrt().unsqueeze(1)))
        ti, tw = _topk_route(xc, rw, 8)
        # Process grouped by expert
        fe = ti.reshape(-1)
        ft = torch.arange(nc, device=dev).unsqueeze(1).expand(nc, 8).reshape(-1)
        fw = tw.reshape(-1)
        ord_i = torch.argsort(fe, stable=True)
        tok_s = ft.index_select(0, ord_i)
        e_s = fe.index_select(0, ord_i)
        w_s = fw.index_select(0, ord_i)
        cnts = torch.bincount(fe, minlength=E)
        offs_cpu = [0] + torch.cumsum(cnts, dim=0).cpu().tolist()
        offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
        gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), gu_full.transpose(1, 2), offs=offs)
        gp, up = gu_h.chunk(2, dim=-1)
        gf, uf = gp.float(), up.float()
        sig = torch.sigmoid(gf)
        silu_g = gf * sig
        dsilu_g = sig * (1.0 + gf * (1.0 - sig))
        # Per-expert contribution: sum_j c_{tj} * (a_g w_g + a_u w_u)(...)^T = W_g^T diag(sum_t coeff_gg) W_g + ...
        wt_tok = wc.index_select(0, tok_s) * w_s.pow(2)  # [M]
        for e in range(E):
            s0, s1 = offs_cpu[e], offs_cpu[e + 1]
            if s1 <= s0:
                continue
            we = wt_tok[s0:s1].unsqueeze(1) * dn_n2[e].unsqueeze(0)  # [m, C]
            ag = dsilu_g[s0:s1] * uf[s0:s1]
            au = silu_g[s0:s1]
            c_gg = (we * ag * ag).sum(dim=0)  # [C]
            c_uu = (we * au * au).sum(dim=0)  # [C]
            c_gu = (we * ag * au).sum(dim=0)  # [C]
            Wg = gu_full[e, :C, :].float()     # [C, D]
            Wu = gu_full[e, C:, :].float()     # [C, D]
            S_mat.add_((Wg * c_gg.unsqueeze(1)).T @ Wg)
            S_mat.add_((Wu * c_uu.unsqueeze(1)).T @ Wu)
            M_gu = (Wg * c_gu.unsqueeze(1)).T @ Wu
            S_mat.add_(M_gu + M_gu.T)

    Sig_x = 0.5 * (Sig_x + Sig_x.T)
    lam_x = 1e-3 * float(torch.trace(Sig_x).item()) / D
    ev_x, Q_x = torch.linalg.eigh(Sig_x + lam_x * torch.eye(D, device=dev, dtype=torch.float32))
    ev_x = ev_x.clamp_min(1e-8)
    S_half = Q_x @ (ev_x.sqrt().unsqueeze(1) * Q_x.T)
    S_invh = Q_x @ (ev_x.rsqrt().unsqueeze(1) * Q_x.T)

    S_mat = 0.5 * (S_mat + S_mat.T)
    M_w = S_half @ S_mat @ S_half
    M_w = 0.5 * (M_w + M_w.T)
    _, V_w = torch.linalg.eigh(M_w)
    P_raw = (V_w[:, -r:].flip(1).T @ S_invh)  # [r, D]
    # Orthonormalize rows of P_in so `P_in P_in^T = I_r` cleanly!
    Q_orth, _ = torch.linalg.qr(P_raw.T, mode="reduced")  # [D, r]
    return Q_orth.T.contiguous()


@torch.no_grad()
def _solve_joint_down_pcg(
    X_tr: torch.Tensor,          # [N, D] GPU bf16
    Y_tr: torch.Tensor,          # [N, D] GPU bf16
    W_tr: torch.Tensor,          # [N] GPU fp32
    rw_eff: torch.Tensor,        # [E_eff, D] GPU
    P_in: Optional[torch.Tensor],# [r_in, D] GPU fp32 or None
    gu_lat: torch.Tensor,        # [E_eff, 2*C_k, r_in_or_D] GPU bf16
    dn_init_full: torch.Tensor,  # [E_eff, D, C_k] GPU bf16 (always full D for init residual!)
    sh_gate: torch.Tensor,       # [F_sh, D] GPU bf16
    sh_up: torch.Tensor,         # [F_sh, D] GPU bf16
    r_out: int = 2048,           # If < 2048, computes exact Astra Reduced-Rank Ridge `P_out [D, r_out]`!
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    n_pcg: int = 12,
    do_wup_refit: bool = False,
) -> Dict[str, Any]:
    """
    Exact FP32 Matrix-Free Block-Cholesky PCG Solver supporting:
      - Full `2048`-D OR Bilateral `(P_in, P_out)` Reduced-Rank Ridge (RRR)!
      - Optional Astra Zero-Param Proximal Closed-Form `W_up` Refit (`do_wup_refit=True`) + final `W_down` refit!
    All inference weights are cast to pure BF16 before returning!
    """
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    F_sh = int(sh_gate.shape[0])
    E_eff, C_k = int(dn_init_full.shape[0]), int(dn_init_full.shape[2])
    K = min(8, E_eff)
    sw = W_tr.sqrt().unsqueeze(1)  # [N, 1]

    # Precompute routing & compressed input `Z_in [N, r_in_or_D]`
    ti, tw = _topk_route(X_tr, rw_eff, K)
    fe = ti.reshape(-1)
    ft = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    fw = tw.reshape(-1)
    ord_i = torch.argsort(fe, stable=True)
    tok_s = ft.index_select(0, ord_i)
    w_s = fw.index_select(0, ord_i)
    sw_s = sw.squeeze(1).index_select(0, tok_s)
    cnts = torch.bincount(fe, minlength=E_eff)
    offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
    offs_cpu = [0] + cnts.cumsum(0).cpu().tolist()
    nonempty_e = [(e, offs_cpu[e], offs_cpu[e + 1]) for e in range(E_eff) if offs_cpu[e + 1] > offs_cpu[e]]

    Z_in = _bf16(F.linear(X_tr.float(), P_in)) if P_in is not None else X_tr
    z_s = Z_in.index_select(0, tok_s).contiguous()

    # Fixed full-2048-D dense basis `[X_w, Phi_sh_w]`
    phi_sh = (F.silu(F.linear(X_tr, sh_gate).float()) * F.linear(X_tr, sh_up).float())
    X0_w = torch.cat([X_tr.float() * sw, phi_sh * sw], dim=1)  # [N, D + F_sh]
    D0 = int(X0_w.shape[1])
    G0 = X0_w.T @ X0_w
    G0 = 0.5 * (G0 + G0.T)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    for s0_b, s1_b, a_b in ((0, D, alpha_0), (D, D0, alpha_sh)):
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-6
    G0.diagonal().add_(lam0)
    L0 = torch.linalg.cholesky(G0)

    def _fit_down_given_gu(gu_cur: torch.Tensor, dn_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solves coupled `(W_0, W_sh, Delta_W_down)` in full D, returning full-D solutions + weighted acts."""
        gu_h = F.grouped_mm(z_s, gu_cur.transpose(1, 2), offs=offs)
        gp, up = gu_h.chunk(2, dim=-1)
        act_raw = (F.silu(gp.float()) * up.float())  # [N*K, C_k] fp32
        y_init_s = F.grouped_mm(_bf16(act_raw).contiguous(), dn_base.transpose(1, 2), offs=offs)
        y_slots = torch.empty((N * K, D), device=dev, dtype=torch.float32)
        y_slots.index_copy_(0, ord_i, y_init_s.float() * w_s.unsqueeze(-1))
        y_init = y_slots.view(N, K, D).sum(dim=1)

        R_w = (Y_tr.float() - y_init) * sw
        act_w = act_raw * (w_s * sw_s).unsqueeze(-1)  # [N*K, C_k] fp32

        B0 = X0_w.T @ R_w
        G_ee = torch.zeros((E_eff, C_k, C_k), device=dev, dtype=torch.float32)
        Be = torch.zeros((E_eff, C_k, D), device=dev, dtype=torch.float32)
        for e, s0, s1 in nonempty_e:
            ae = act_w[s0:s1]
            G_ee[e] = ae.T @ ae
            Be[e] = ae.T @ R_w.index_select(0, tok_s[s0:s1])
        de = G_ee.diagonal(dim1=1, dim2=2).clone().clamp_min(0.0)
        pose = de[de > 1e-12]
        taue = max(1e-6, 0.20 * (float(pose.median().item()) if pose.numel() > 0 else 1.0))
        lame = alpha_e * torch.maximum(de, torch.full_like(de, taue)) + 1e-6
        G_ee = 0.5 * (G_ee + G_ee.transpose(1, 2))
        G_ee.diagonal(dim1=1, dim2=2).add_(lame)
        L_ee = torch.linalg.cholesky(G_ee)

        def _apply_A(p0: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            U = X0_w @ p0
            for e, s0, s1 in nonempty_e:
                U.index_add_(0, tok_s[s0:s1], act_w[s0:s1] @ pe[e])
            Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
            Ape = lame.unsqueeze(-1) * pe
            for e, s0, s1 in nonempty_e:
                Ape[e].add_(act_w[s0:s1].T @ U.index_select(0, tok_s[s0:s1]))
            return Ap0, Ape

        x0 = torch.zeros_like(B0)
        xe = torch.zeros_like(Be)
        r0, re_v = B0.clone(), Be.clone()
        z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
        p0, pe = z0.clone(), ze.clone()
        rz = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))
        for _ in range(n_pcg):
            Ap0, Ape = _apply_A(p0, pe)
            pAp = (p0 * Ap0).sum(dim=0) + (pe * Ape).sum(dim=(0, 1))
            step = torch.where(pAp > 1e-12, rz / pAp.clamp_min(1e-12), torch.zeros_like(rz))
            x0.add_(p0 * step.unsqueeze(0))
            xe.add_(pe * step.view(1, 1, D))
            r0.sub_(Ap0 * step.unsqueeze(0))
            re_v.sub_(Ape * step.view(1, 1, D))
            z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
            rz_new = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))
            beta = torch.where(rz > 1e-12, rz_new / rz.clamp_min(1e-12), torch.zeros_like(rz))
            p0 = z0 + p0 * beta.unsqueeze(0)
            pe = ze + pe * beta.view(1, 1, D)
            rz = rz_new

        W0_full = x0[:D, :].T.contiguous()
        W_sh_dn = x0[D:, :].T.contiguous()
        d_dn = xe.transpose(1, 2).contiguous()  # [E_eff, D, C_k]
        dn_new = dn_base.float() + d_dn
        return W0_full, W_sh_dn, dn_new, gp.float(), act_w

    # Pass 1: Joint full-D PCG fit
    W0_full, W_sh_dn, dn_full_fit, gp_tr, _ = _fit_down_given_gu(gu_lat, dn_init_full)

    # Optional Astra Exact Reduced-Rank Ridge Output Projection `P_out [D, r_out]`!
    P_out: Optional[torch.Tensor] = None
    if r_out < D:
        # Compute predicted routed output `Y_routed_w [N, D]` on train set -> top-`r_out` SVD = exact RRR basis!
        gu_h1 = F.grouped_mm(z_s, gu_lat.transpose(1, 2), offs=offs)
        g1, u1 = gu_h1.chunk(2, dim=-1)
        act1 = (F.silu(g1.float()) * u1.float()) * (w_s * sw_s).unsqueeze(-1)
        Y_r_w = torch.zeros((N, D), device=dev, dtype=torch.float32)
        for e, s0, s1 in nonempty_e:
            Y_r_w.index_add_(0, tok_s[s0:s1], act1[s0:s1] @ dn_full_fit[e].T)
        K_out = Y_r_w.T @ Y_r_w
        K_out = 0.5 * (K_out + K_out.T)
        _, ev_o = torch.linalg.eigh(K_out)
        P_out = ev_o[:, -r_out:].flip(1).contiguous()  # [D, r_out] orthonormal!
        # Project `dn_full_fit` onto `P_out`, then refit `(W_0, W_sh)` to absorb the orthogonal residual!
        C_dn = torch.einsum("dr,edc->erc", P_out, dn_full_fit)
        dn_full_fit = torch.einsum("dr,erc->edc", P_out, C_dn).contiguous()

    gu_final = gu_lat.clone()

    # Optional Astra Section 6: Zero-Param Closed-Form Proximal `W_up` Refit + Final `W_down` Refit!
    if do_wup_refit:
        r_in_eff = int(gu_final.shape[2])
        # Compute current residual `R_cur_w [N, D]` after W_0, W_sh, and current routed MoE!
        gu_h = F.grouped_mm(z_s, gu_final.transpose(1, 2), offs=offs)
        g_c, u_c = gu_h.chunk(2, dim=-1)
        q_s = F.silu(g_c.float()) * (w_s * sw_s).unsqueeze(-1)  # [N*K, C_k] weighted gate activation!
        act_c = (F.silu(g_c.float()) * u_c.float()) * (w_s * sw_s).unsqueeze(-1)
        Y_cur_w = (X0_w @ torch.cat([W0_full.T, W_sh_dn.T], dim=0))
        for e, s0, s1 in nonempty_e:
            Y_cur_w.index_add_(0, tok_s[s0:s1], act_c[s0:s1] @ dn_full_fit[e].T)
        R_cur_w = Y_tr.float() * sw - Y_cur_w  # [N, D]

        # Matrix-free PCG for `min_{dU} ||A(dU) - R_cur_w||_F^2 + lam_u ||dU||_F^2`, dU: [E_eff, C_k, r_in_eff]
        z_sf = z_s.float()
        D_e = dn_full_fit.float()  # [E_eff, D, C_k]
        # Scale-matched proximal ridge on dU (relative to mean per-expert Hessian trace)
        def _fwd_A(dU: torch.Tensor) -> torch.Tensor:
            out_U = torch.zeros((N, D), device=dev, dtype=torch.float32)
            for e, s0, s1 in nonempty_e:
                # [m, C_k] = (z_e @ dU[e].T) * q_e
                h_e = (z_sf[s0:s1] @ dU[e].T) * q_s[s0:s1]
                out_U.index_add_(0, tok_s[s0:s1], h_e @ D_e[e].T)
            return out_U

        def _adj_A(V: torch.Tensor) -> torch.Tensor:
            out_G = torch.zeros((E_eff, C_k, r_in_eff), device=dev, dtype=torch.float32)
            for e, s0, s1 in nonempty_e:
                v_e = V.index_select(0, tok_s[s0:s1])  # [m, D]
                # [m, C_k] = (v_e @ D_e[e]) * q_e
                hq = (v_e @ D_e[e]) * q_s[s0:s1]
                out_G[e] = hq.T @ z_sf[s0:s1]
            return out_G

        # Compute exact diagonal preconditioner / scale `lam_u`
        rhs_u = _adj_A(R_cur_w)
        diag_u = torch.zeros((E_eff, C_k, r_in_eff), device=dev, dtype=torch.float32)
        d_col2 = D_e.pow(2).sum(dim=1)  # [E_eff, C_k]
        for e, s0, s1 in nonempty_e:
            q2_d2 = q_s[s0:s1].pow(2) * d_col2[e].unsqueeze(0)  # [m, C_k]
            diag_u[e] = q2_d2.T @ z_sf[s0:s1].pow(2)
        pos_du = diag_u[diag_u > 1e-12]
        tau_u = max(1e-6, 0.25 * (float(pos_du.median().item()) if pos_du.numel() > 0 else 1.0))
        lam_u = 0.25 * torch.maximum(diag_u, torch.full_like(diag_u, tau_u)) + 1e-5
        inv_M = 1.0 / (diag_u + lam_u)

        dU = torch.zeros_like(rhs_u)
        r_u = rhs_u.clone()
        z_u = r_u * inv_M
        p_u = z_u.clone()
        rz_u = float((r_u * z_u).sum().item())
        for _ in range(10):
            Ap_u = _adj_A(_fwd_A(p_u)) + lam_u * p_u
            pAp_u = float((p_u * Ap_u).sum().item())
            if pAp_u <= 1e-12:
                break
            alp = rz_u / pAp_u
            dU.add_(p_u, alpha=alp)
            r_u.sub_(Ap_u, alpha=alp)
            z_u = r_u * inv_M
            rz_new = float((r_u * z_u).sum().item())
            p_u = z_u + p_u * (rz_new / max(rz_u, 1e-12))
            rz_u = rz_new

        # Cap proximal step norm per expert at 0.5x original W_up norm to prevent any OOD overshoot!
        w_up_orig = gu_final[:, C_k:, :].float()
        up_n = w_up_orig.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        du_n = dU.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        dU = dU * (0.50 * up_n / du_n).clamp_max(1.0)
        gu_final = torch.cat([gu_final[:, :C_k, :], _bf16(w_up_orig + dU)], dim=1).contiguous()

        # Final joint W_down/W_0/W_sh refit after W_up update!
        W0_full, W_sh_dn, dn_full_fit, _, _ = _fit_down_given_gu(gu_final, _bf16(dn_full_fit))
        if r_out < D:
            gu_h2 = F.grouped_mm(z_s, gu_final.transpose(1, 2), offs=offs)
            g2, u2 = gu_h2.chunk(2, dim=-1)
            act2 = (F.silu(g2.float()) * u2.float()) * (w_s * sw_s).unsqueeze(-1)
            Y_r_w = torch.zeros((N, D), device=dev, dtype=torch.float32)
            for e, s0, s1 in nonempty_e:
                Y_r_w.index_add_(0, tok_s[s0:s1], act2[s0:s1] @ dn_full_fit[e].T)
            K_out = Y_r_w.T @ Y_r_w
            K_out = 0.5 * (K_out + K_out.T)
            _, ev_o = torch.linalg.eigh(K_out)
            P_out = ev_o[:, -r_out:].flip(1).contiguous()
            C_dn = torch.einsum("dr,edc->erc", P_out, dn_full_fit)
            dn_full_fit = torch.einsum("dr,erc->edc", P_out, C_dn).contiguous()

    # If P_out < D, do ONE final 0.01s solve for `(W_0, W_sh)` absorbing the orthogonal residual of `P_out`!
    if P_out is not None:
        gu_h = F.grouped_mm(z_s, gu_final.transpose(1, 2), offs=offs)
        g_f, u_f = gu_h.chunk(2, dim=-1)
        act_f = (F.silu(g_f.float()) * u_f.float()) * (w_s * sw_s).unsqueeze(-1)
        Y_r_w = torch.zeros((N, D), device=dev, dtype=torch.float32)
        for e, s0, s1 in nonempty_e:
            Y_r_w.index_add_(0, tok_s[s0:s1], act_f[s0:s1] @ dn_full_fit[e].T)
        B0_f = X0_w.T @ (Y_tr.float() * sw - Y_r_w)
        x0_f = torch.cholesky_solve(B0_f, L0)
        W0_full = x0_f[:D, :].T.contiguous()
        W_sh_dn = x0_f[D:, :].T.contiguous()

    # SVD W_0 to rank-128 & cast ALL stored weights to pure BF16!
    u0, s0, vh0 = torch.linalg.svd(W0_full.float(), full_matrices=False)
    k0 = min(128, int(s0.numel()))
    w0_B = _bf16(u0[:, :k0] * s0[:k0].sqrt().unsqueeze(0))
    w0_A = _bf16(s0[:k0].sqrt().unsqueeze(1) * vh0[:k0, :])

    P_in_bf = _bf16(P_in) if P_in is not None else None
    P_out_bf = _bf16(P_out) if P_out is not None else None
    gu_bf = _bf16(gu_final)
    if P_out_bf is not None:
        C_dn_bf = _bf16(torch.einsum("dr,edc->erc", P_out_bf.float(), dn_full_fit))
    else:
        C_dn_bf = _bf16(dn_full_fit)
    W_sh_bf = _bf16(W_sh_dn)

    # Exact parameter count
    n_p = int(w0_A.numel() + w0_B.numel() + sh_gate.numel() + sh_up.numel() + W_sh_bf.numel() + gu_bf.numel() + C_dn_bf.numel())
    if P_in_bf is not None:
        n_p += int(P_in_bf.numel())
    if P_out_bf is not None:
        n_p += int(P_out_bf.numel())

    return {
        "P_in": P_in_bf, "P_out": P_out_bf, "gu": gu_bf, "dn": C_dn_bf,
        "sh_gate": sh_gate, "sh_up": sh_up, "sh_down": W_sh_bf,
        "w0_A": w0_A, "w0_B": w0_B, "rw_eff": rw_eff, "params": n_p,
    }


@torch.no_grad()
def _eval_model_bf16(m: Dict[str, Any], X: torch.Tensor, Y: torch.Tensor) -> float:
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    ti, tw = _topk_route(X, m["rw_eff"], min(8, int(m["rw_eff"].shape[0])))
    K = int(ti.shape[1])
    fe = ti.reshape(-1)
    ft = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    fw = tw.reshape(-1)
    ord_i = torch.argsort(fe, stable=True)
    tok_s = ft.index_select(0, ord_i)
    w_s = fw.index_select(0, ord_i)
    cnts = torch.bincount(fe, minlength=int(m["gu"].shape[0]))
    offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
    Z = F.linear(X, m["P_in"]) if m["P_in"] is not None else X
    gu_h = F.grouped_mm(Z.index_select(0, tok_s).contiguous(), m["gu"].transpose(1, 2), offs=offs)
    gp, up = gu_h.chunk(2, dim=-1)
    act = _bf16(F.silu(gp.float()) * up.float()).contiguous()
    y_s = F.grouped_mm(act, m["dn"].transpose(1, 2), offs=offs)
    d_lat = int(m["dn"].shape[1])
    y_slots = torch.empty((N * K, d_lat), device=dev, dtype=torch.float32)
    y_slots.index_copy_(0, ord_i, y_s.float() * w_s.unsqueeze(-1))
    y_lat = y_slots.view(N, K, d_lat).sum(dim=1)
    acc = F.linear(_bf16(y_lat), m["P_out"]).float() if m["P_out"] is not None else y_lat
    d_act = _bf16(F.silu(F.linear(X, m["sh_gate"]).float()) * F.linear(X, m["sh_up"]).float())
    acc.add_(F.linear(d_act, m["sh_down"]).float())
    acc.add_(F.linear(F.linear(X, m["w0_A"]), m["w0_B"]).float())
    return float((Y.float() - acc).norm().item() / (Y.float().norm().item() + 1e-12))


@torch.no_grad()
def _fit_and_eval_film_bf16(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, W_tr: torch.Tensor,
    X_va: torch.Tensor, Y_va: torch.Tensor,
    rw: torch.Tensor, sh_gate_M: torch.Tensor, sh_up_M: torch.Tensor,
    sh_gate_0: torch.Tensor, sh_up_0: torch.Tensor,
) -> Tuple[float, float, int]:
    """Astra Section 5 FiLM Shared Full-2048-D SwiGLU Dictionary + Per-Expert Diagonal `gamma[256, M]` (2-pass closed-form PCG!)."""
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    M = int(sh_gate_M.shape[0])
    E = int(rw.shape[0])
    sw = W_tr.sqrt().unsqueeze(1)

    # First remove W_0 linear skip so FiLM fits the pure nonlinear residual!
    Xw = X_tr.float() * sw
    G0 = Xw.T @ Xw; G0 = 0.5 * (G0 + G0.T)
    G0.diagonal().add_(0.25 * G0.diagonal().clamp_min(1e-6) + 1e-4)
    W0 = torch.linalg.solve(G0, Xw.T @ (Y_tr.float() * sw)).T
    u0, s0, vh0 = torch.linalg.svd(W0, full_matrices=False)
    w0_B = _bf16(u0[:, :128] * s0[:128].sqrt().unsqueeze(0))
    w0_A = _bf16(s0[:128].sqrt().unsqueeze(1) * vh0[:128, :])

    R_tr = Y_tr.float() - F.linear(F.linear(X_tr, w0_A), w0_B).float()
    Phi_tr = F.silu(F.linear(X_tr, sh_gate_M).float()) * F.linear(X_tr, sh_up_M).float()  # [N, M]
    ti_tr, tw_tr = _topk_route(X_tr, rw, 8)
    # Build sparse routing matrix A [N, E] (dense 256 cols is only 18 MB!)
    A_tr = torch.zeros((N, E), device=dev, dtype=torch.float32)
    A_tr.scatter_(1, ti_tr, tw_tr)

    # Init Gamma = ones([E, M]) -> Pass 1: solve D [D, M]
    Gamma = torch.ones((E, M), device=dev, dtype=torch.float32)
    def _solve_D(G_cur: torch.Tensor) -> torch.Tensor:
        Z = (Phi_tr * (A_tr @ G_cur)) * sw  # [N, M]
        Gz = Z.T @ Z; Gz = 0.5 * (Gz + Gz.T)
        dz = Gz.diagonal().clamp_min(0.0)
        tz = max(1e-6, 0.20 * float(dz[dz > 1e-12].median().item()))
        Gz.diagonal().add_(0.10 * torch.maximum(dz, torch.full_like(dz, tz)) + 1e-5)
        L_z = torch.linalg.cholesky(Gz)
        return torch.cholesky_solve(Z.T @ (R_tr * sw), L_z).T.contiguous()  # [D, M]

    D_mat = _solve_D(Gamma)

    # Pass 2: Matrix-free PCG for `Gamma = 1 + dG`: min ||((Phi * (A dG)) D^T - R_rem) * sw||^2 + lam ||dG||^2
    R_rem_w = (R_tr - (Phi_tr * (A_tr @ Gamma)) @ D_mat.T) * sw  # [N, D]
    Phi_w = Phi_tr * sw  # [N, M]
    d_n2 = D_mat.pow(2).sum(dim=0)  # [M]
    # Forward: V [N, D] = (Phi_w * (A_tr @ dG)) @ D_mat.T; Adjoint: A_tr.T @ ((V @ D_mat) * Phi_w)
    rhs_g = A_tr.T @ ((R_rem_w @ D_mat) * Phi_w)  # [E, M]
    diag_g = (A_tr.pow(2).T @ Phi_w.pow(2)) * d_n2.unsqueeze(0)  # [E, M]
    pos_dg = diag_g[diag_g > 1e-12]
    tau_g = max(1e-6, 0.25 * (float(pos_dg.median().item()) if pos_dg.numel() > 0 else 1.0))
    lam_g = 0.25 * torch.maximum(diag_g, torch.full_like(diag_g, tau_g)) + 1e-5
    inv_Mg = 1.0 / (diag_g + lam_g)

    dG = torch.zeros_like(rhs_g)
    r_g = rhs_g.clone()
    z_g = r_g * inv_Mg
    p_g = z_g.clone()
    rz_g = float((r_g * z_g).sum().item())
    for _ in range(12):
        V_p = (Phi_w * (A_tr @ p_g)) @ D_mat.T
        Ap_g = A_tr.T @ ((V_p @ D_mat) * Phi_w) + lam_g * p_g
        pAp_g = float((p_g * Ap_g).sum().item())
        if pAp_g <= 1e-12:
            break
        alp = rz_g / pAp_g
        dG.add_(p_g, alpha=alp)
        r_g.sub_(Ap_g, alpha=alp)
        z_g = r_g * inv_Mg
        rz_new = float((r_g * z_g).sum().item())
        p_g = z_g + p_g * (rz_new / max(rz_g, 1e-12))
        rz_g = rz_new
    Gamma = (Gamma + dG.clamp(-2.0, 2.0)).contiguous()
    D_mat = _solve_D(Gamma)

    Gamma_bf, D_bf = _bf16(Gamma), _bf16(D_mat)

    def _eval(X_e: torch.Tensor, Y_e: torch.Tensor) -> float:
        Ne = int(X_e.shape[0])
        ti_e, tw_e = _topk_route(X_e, rw, 8)
        Ae = torch.zeros((Ne, E), device=dev, dtype=torch.float32)
        Ae.scatter_(1, ti_e, tw_e)
        Phie = _bf16(F.silu(F.linear(X_e, sh_gate_M).float()) * F.linear(X_e, sh_up_M).float())
        mod = _bf16(Ae @ Gamma_bf.float())
        y_hat = F.linear(_bf16(Phie.float() * mod.float()), D_bf).float() + F.linear(F.linear(X_e, w0_A), w0_B).float()
        return float((Y_e.float() - y_hat).norm().item() / (Y_e.float().norm().item() + 1e-12))

    n_p = int(sh_gate_M.numel() + sh_up_M.numel() + D_bf.numel() + Gamma_bf.numel() + w0_A.numel() + w0_B.numel())
    return _eval(X_tr, Y_tr), _eval(X_va, Y_va), n_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u9b.U9B_DOMAIN_BUDGET)

    cal = torch.load(out_dir / "_u10_shfixonly_ultragen_cal_v1.pt", map_location="cpu", weights_only=False)
    # Deterministic stratified 80% train / 20% UNSEEN held-out sequence split!
    tr_idx, va_idx = [], []
    dom_seen: Dict[str, int] = {}
    for i, d in enumerate(cal["dom_tags"]):
        c = dom_seen.get(d, 0)
        dom_seen[d] = c + 1
        if c % 5 == 4:
            va_idx.append(i)
        else:
            tr_idx.append(i)
    print(f"[SPLIT] Train={len(tr_idx)} seqs, Held-Out Val={len(va_idx)} seqs (strictly disjoint sequences!)", flush=True)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    report: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)

        # Capture exact `(X, Y, Q, Dom)` on Teacher `T35B_ShFix_Only` at TARGET_LAYERS in ONE pass!
        dev = engine.device
        D, HC = int(engine.D), int(engine.HC)

        def _capture_split(indices: List[int]) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
            s_sub = [cal["seqs"][i] for i in indices]
            q_sub = [cal["q_weights"][i] for i in indices]
            d_sub = [cal["dom_tags"][i] for i in indices]
            batches, dom_names = u8._pack_u8_batches(engine, s_sub, q_sub, d_sub, batch_sz=16)
            caps: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = {
                L: ([], [], [], []) for L in TARGET_LAYERS
            }
            for L in range(int(engine.R)):
                lay = engine.layers[L]
                mm = engine.moe_bf16[L]
                rw = lay.mlp.gate.weight.detach()
                for b in batches:
                    B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
                    valid = b["act_bt"].reshape(-1)
                    m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
                    xT_v = m_T.reshape(-1, D)[valid]
                    y_sh = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
                    y_moe = mm(xT_v, rw, exact_m1=False)
                    if L in caps:
                        caps[L][0].append(xT_v.cpu())
                        caps[L][1].append(y_moe.cpu())
                        caps[L][2].append(b["qt"].reshape(-1)[valid].cpu())
                        caps[L][3].append(b["dt"].reshape(-1)[valid].cpu())
                    yt = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                    yt[valid] = (y_sh.float() + y_moe.float()).to(engine.dtype)
                    b["h_T"] = (hm_T + (yt.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()
            out_d = {}
            for L in TARGET_LAYERS:
                Xc = torch.cat(caps[L][0], dim=0)
                Yc = torch.cat(caps[L][1], dim=0)
                Qc = torch.cat(caps[L][2], dim=0)
                Dc = torch.cat(caps[L][3], dim=0)
                Wc = u8.compute_gram_balanced_weights(Xc, Qc, Dc, dom_names)
                out_d[L] = (Xc, Yc, Wc)
            return out_d

        t_c = time.time()
        tr_data = _capture_split(tr_idx)
        va_data = _capture_split(va_idx)
        print(f"[CAPTURED 6 LAYERS] train_N={tr_data[0][0].shape[0]}, val_N={va_data[0][0].shape[0]} in {time.time()-t_c:.1f}s!", flush=True)

        # Tournament across the 6 decisive layers!
        for L in TARGET_LAYERS:
            t_l = time.time()
            mm = engine.moe_bf16[L]
            rw = engine.layers[L].mlp.gate.weight.detach()
            E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
            X_tr = tr_data[L][0].to(dev)
            Y_tr = tr_data[L][1].to(dev)
            W_tr = tr_data[L][2].to(dev)
            X_va = va_data[L][0].to(dev)
            Y_va = va_data[L][1].to(dev)

            # 1. Neuron saliency on train split (`F_sh = 512` universal dense doors)
            act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, int(X_tr.shape[0]), 2048):
                xc = X_tr[c0 : c0 + 2048]
                wc = W_tr[c0 : c0 + 2048]
                ti, tw = _topk_route(xc, rw, 8)
                fe = ti.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xc.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = F.silu(gp.float()) * up.float()
                act_sq.index_add_(0, fe.index_select(0, ord_i), act.pow(2) * (fw.index_select(0, ord_i).pow(2) * wc.index_select(0, ft.index_select(0, ord_i))).unsqueeze(-1))
            score_ec = act_sq.sqrt() * mm.down_proj.float().norm(dim=1)

            flat_512 = torch.topk(score_ec.reshape(-1), k=512, dim=0).indices
            sh_gate = mm.gate_up_proj[flat_512 // C, flat_512 % C, :].contiguous()
            sh_up = mm.gate_up_proj[flat_512 // C, C + (flat_512 % C), :].contiguous()

            # 2. Spectral floor on `R = Y_va - F_sh(X_va) - X_va W_0^T` (using train-fitted W_0 + F_sh!)
            sw_tr = W_tr.sqrt().unsqueeze(1)
            phi_tr = F.silu(F.linear(X_tr, sh_gate).float()) * F.linear(X_tr, sh_up).float()
            X0w = torch.cat([X_tr.float() * sw_tr, phi_tr * sw_tr], dim=1)
            G0 = X0w.T @ X0w; G0 = 0.5 * (G0 + G0.T)
            G0.diagonal().add_(0.15 * G0.diagonal().clamp_min(1e-6) + 1e-4)
            W0sh = torch.linalg.solve(G0, X0w.T @ (Y_tr.float() * sw_tr))
            phi_va = F.silu(F.linear(X_va, sh_gate).float()) * F.linear(X_va, sh_up).float()
            R_va = Y_va.float() - (X_va.float() @ W0sh[:D] + phi_va @ W0sh[D:])
            y_va_n2 = float(Y_va.float().pow(2).sum().item()) + 1e-12
            s_R = torch.linalg.svdvals(R_va)
            s_R2 = s_R.pow(2)
            floors = {r: round(math.sqrt(max(0.0, float(s_R2[r:].sum().item()) / y_va_n2)), 4) for r in (384, 512, 768, 1024)}
            base_sh_w0_err = round(math.sqrt(float(s_R2.sum().item()) / y_va_n2), 4)

            # Precompute PCA & Sensitivity input bases!
            P_in_512 = _compute_pca_basis(X_tr, W_tr, 512)
            P_in_384 = _compute_pca_basis(X_tr, W_tr, 384)
            P_in_384_sens = _compute_sensitivity_pin(X_tr, W_tr, rw, mm.gate_up_proj, mm.down_proj, 384)

            def _select_full_ec(E_k: int, C_k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                exp_sc = torch.topk(score_ec, k=C_k, dim=1).values.sum(dim=1)
                kept = torch.sort(torch.topk(exp_sc, k=E_k, dim=0).indices).values
                rw_e = rw.index_select(0, kept)
                idx_c = torch.sort(torch.topk(score_ec.index_select(0, kept), k=C_k, dim=1).indices, dim=1).values
                idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
                gu_k = mm.gate_up_proj.index_select(0, kept).gather(1, idx_gu.unsqueeze(-1).expand(E_k, 2 * C_k, D)).contiguous()
                dn_k = mm.down_proj.index_select(0, kept).gather(2, idx_c.unsqueeze(1).expand(E_k, D, C_k)).contiguous()
                return rw_e, gu_k, dn_k

            def _project_gu(gu_k: torch.Tensor, P_in: Optional[torch.Tensor]) -> torch.Tensor:
                if P_in is None:
                    return gu_k
                return _bf16(torch.einsum("ecd,rd->ecr", gu_k.float(), P_in)).contiguous()

            l_res: Dict[str, Any] = {"base_Fsh512_W0_val": base_sh_w0_err, "spectral_floor_val": floors, "arms": {}}
            print(f"\n=== LAYER L{L:02d} | Base(Fsh512+W0) val_rel={base_sh_w0_err:.4f} | SpectralFloor(384/512/768/1024)={floors} ===", flush=True)

            # Run matched ~25–28M/layer tournament (all `C_k` exact multiples of 8 for Tensor Core `grouped_mm`!)
            E_ctrl, C_ctrl = (128, 32) if L <= 5 else (48, 80)  # Exact 27.3–28.8M budget!
            specs = [
                ("Ctrl_U10_Matched27M",    E_ctrl, C_ctrl, None,          2048, False),
                ("A1_PCA_512_512_E256",       256,     56, P_in_512,       512, False),
                ("A2_PCA_384_768_E256",       256,     56, P_in_384,       768, False),
                ("A2s_Sens_384_768_E256",     256,     56, P_in_384_sens,  768, False),
                ("A3_PCA_384_1024_E256",      256,     40, P_in_384,      1024, False),
                ("A4_In512_FullOut_E256",     256,     24, P_in_512,      2048, False),
                ("A2_Plus_Wup_E256",          256,     56, P_in_384,       768, True),
                ("A4_Plus_Wup_E256",          256,     24, P_in_512,      2048, True),
            ]
            for name, Ek, Ck, pin_m, rout, do_wup in specs:
                ts = time.time()
                rw_e, gu_k, dn_k = _select_full_ec(Ek, Ck)
                gu_lat = _project_gu(gu_k, pin_m)
                mod = _solve_joint_down_pcg(
                    X_tr, Y_tr, W_tr, rw_e, pin_m, gu_lat, dn_k, sh_gate, sh_up,
                    r_out=rout, do_wup_refit=do_wup,
                )
                tr_e = _eval_model_bf16(mod, X_tr, Y_tr)
                va_e = _eval_model_bf16(mod, X_va, Y_va)
                l_res["arms"][name] = {"params_M": round(mod["params"] / 1e6, 2), "tr_rel": round(tr_e, 4), "val_rel": round(va_e, 4), "s": round(time.time() - ts, 2)}
                print(f"  [{name:24s}] {mod['params']/1e6:5.2f}M | train_rel={tr_e:.4f} | HELD_OUT_VAL_REL={va_e:.4f} ({time.time()-ts:.1f}s)", flush=True)
                del mod

            # Candidate B: FiLM Shared Full-2048-D SwiGLU (`M=3563`, ~27M exact!)
            ts = time.time()
            flat_M = torch.topk(score_ec.reshape(-1), k=3563, dim=0).indices
            sh_gM = mm.gate_up_proj[flat_M // C, flat_M % C, :].contiguous()
            sh_uM = mm.gate_up_proj[flat_M // C, C + (flat_M % C), :].contiguous()
            tr_f, va_f, p_f = _fit_and_eval_film_bf16(X_tr, Y_tr, W_tr, X_va, Y_va, rw, sh_gM, sh_uM, sh_gate, sh_up)
            l_res["arms"]["B_FiLM_M3563_E256"] = {"params_M": round(p_f / 1e6, 2), "tr_rel": round(tr_f, 4), "val_rel": round(va_f, 4), "s": round(time.time() - ts, 2)}
            print(f"  [{'B_FiLM_M3563_E256':24s}] {p_f/1e6:5.2f}M | train_rel={tr_f:.4f} | HELD_OUT_VAL_REL={va_f:.4f} ({time.time()-ts:.1f}s)", flush=True)

            report[f"L{L:02d}"] = l_res
            torch.cuda.empty_cache()

        # Print clean 6-layer mean summary!
        print("\n================ [U11A 6-LAYER MEAN HELD-OUT RELATIVE ERROR AT 27M/LAYER (2.97B TOTAL)] ================", flush=True)
        arm_names = list(report[f"L{TARGET_LAYERS[0]:02d}"]["arms"].keys())
        for an in arm_names:
            m_tr = sum(report[f"L{L:02d}"]["arms"][an]["tr_rel"] for L in TARGET_LAYERS) / len(TARGET_LAYERS)
            m_va = sum(report[f"L{L:02d}"]["arms"][an]["val_rel"] for L in TARGET_LAYERS) / len(TARGET_LAYERS)
            m_p = sum(report[f"L{L:02d}"]["arms"][an]["params_M"] for L in TARGET_LAYERS) / len(TARGET_LAYERS)
            print(f"  {an:26s} | avg_params={m_p:5.2f}M | mean_tr={m_tr:.4f} | MEAN_HELD_OUT_VAL={m_va:.4f}", flush=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U11A RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, {"phase": PHASE_TAG, "elapsed_s": round(time.time() - t_all, 1), "layers": report})
    print(f"\n[U11A DONE] Saved -> {out_p} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
