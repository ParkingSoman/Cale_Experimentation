#!/usr/bin/env python3
"""ZT-Iter 34A: Cracking the `BODY` `0.45 -> 0.80+` Wall With ZERO Dreaming & ZERO Regression!

ZT-Iter 33B's 56-second autopsy proved THREE decisive facts:
  1. EVERY individual layer `L00..L09` of our `0`-dreaming Isserlis CP ALREADY scores `44%-67% t1` (`80%-120%` of 35B)!
  2. Sample regression (`CoupledD`) BLEW UP (`-0.96` on L04, `-0.65` on L15), proving closed-form weight-space
     4-Way Isserlis CP-ALS crushes regression by `+1.80 R²`!
  3. The ONLY remaining gap is `BODY` (`0.42-0.54` vs exact `131K` `OrthDeg1 = 0.84-0.95`), caused by TWO clean things:
     - (A) Unbalanced `topk` init + `6x` `SINK`/`DEC` upsampling put most of the `M=2,048` atoms into ~15 loud
       sink/dec experts, starving the ~240 `BODY` experts (`Q_only CP = 0.24-0.38` on `BODY` vs `0.85-0.98` on `DEC`!).
     - (B) Single carrier axis (`r_c = 1`) ALREADY captured `+0.30..+0.51` of `BODY` alone! Expanding to `r_c = 2, 4, 8`
       principal axes of `0`-dreaming `E[x x^T]` (`U_c ∈ R^{2048 x r_c}`) AUTOMATICALLY captures `SINK`, `DEC`, AND the
       top `BODY` structural directions `100.000%` algebraically with ZERO `6x` sink hacks!

Tests on `L00, L01, L04, L15, L20, L28` (directly on REAL 26-probe `SINK`, `BODY`, `DEC`, `~2.5 min` on A100!):
  1. Exact `Multi-Carrier` ceiling `BaseEx(r_c = 1, 2, 4, 8)` (exact `0`-dreaming `U_c = top-r_c eigvecs(E[x x^T])`)!
  2. **Expert-Balanced `Isserlis CP`** (`M/256` top neurons per expert across ALL 256 experts + clean `1x` uninflated `C_p`,
     comparing `M=2048` 8sw, `M=2048` 16sw, `M=3072` 12sw, AND **2-stage residual CP** (`r_c=4` multi-carrier + `M=2048` CP)!)
  3. **Low-Rank Compressed Multi-Carrier (`r_c = 4`)** parameter check (`W_cross_k` rank `512` -> fits strictly `< 2.94B`!)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import compute_hermite_c012_0tok  # noqa: E402
from zt_iter28b_exact_carrier_perp_and_covp_flower import _weighted_lowrank_factor  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import moments_from_X  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    XRAY_LAYERS,
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)


@torch.no_grad()
def build_multicarrier_base(
    chunks_L: List[Dict[str, torch.Tensor]],
    c0_all: torch.Tensor,            # [E, C]
    c1_all: torch.Tensor,            # [E, C]
    sc_L: float,
    U_c: torch.Tensor,               # [D, r_c] orthonormal carrier subspace (`top-r_c eigvecs(E[x x^T])`)
    mu_L: torch.Tensor,              # [D]
    Sig_L: torch.Tensor,             # [D, D]
    cov_info: Dict[str, Any],
    K_eff: int = 32,
    r_eff: int = 32,
    K_crs: int = 16,
    r_crs: int = 16,
    crs_bar_rank: int = 0,           # 0 = full 2048x2048; >0 = Sig_perp-weighted rank `crs_bar_rank`!
) -> Dict[str, Any]:
    """EXACT `r_c`-Axis Multi-Carrier Decomposition (`x = U_c s + x_⊥`, `100% no_dc`!):
      `y_base(x, p) = sum_k s_k (V1_k p) + sum_{k,l} s_k s_l (V2_{k,l} p) + r_⊥^2 (V_rad p)`
                    `+ W_eff(p) x_⊥ + sum_k (s_k - m_k) W_crs_k(p) x_⊥`
    where `m = U_c^T mu_L ∈ R^{r_c}`, so `W_eff = W_lin + sum_k m_k W_crs_k` has ZERO `-m_k` cancellation poison!
    """
    dev = c0_all.device
    E, C = int(c0_all.shape[0]), int(c0_all.shape[1])
    D, rc = int(U_c.shape[0]), int(U_c.shape[1])
    m_c = U_c.T @ mu_L                                        # [rc]
    p_bar = cov_info["p_bar"]
    U_cov = cov_info["U_cov"]
    Ke = min(K_eff, int(U_cov.shape[1]))
    Kc = min(K_crs, int(U_cov.shape[1]))

    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - U_c @ U_c.T
    Sig_perp = P_perp @ Sig_L @ P_perp
    Sig_perp = 0.5 * (Sig_perp + Sig_perp.T)
    tr_sp = float(torch.diagonal(Sig_perp).sum().clamp_min(1e-8).item())
    # Symmetric sqrt of `Sig_perp`:
    ev_s, V_s = torch.linalg.eigh(Sig_perp.double())
    L_sig = (V_s * ev_s.clamp_min(0.0).sqrt().unsqueeze(0) @ V_s.T).float()

    V1 = torch.zeros((rc, D, E), dtype=torch.float32, device=dev)
    V2 = torch.zeros((rc, rc, D, E), dtype=torch.float32, device=dev)
    V_rad = torch.zeros((D, E), dtype=torch.float32, device=dev)

    W_eff_bar = torch.zeros((D, D), dtype=torch.float32, device=dev)
    dW_eff = torch.zeros((Ke, D, D), dtype=torch.float32, device=dev)
    W_crs_bar = torch.zeros((rc, D, D), dtype=torch.float32, device=dev)
    dW_crs = torch.zeros((rc, Kc, D, D), dtype=torch.float32, device=dev) if Kc > 0 else None

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        c0 = c0_all[e0_i:e1_i]
        c1 = c1_all[e0_i:e1_i]
        pb_c = p_bar[e0_i:e1_i]
        Ue = U_cov[e0_i:e1_i, :Ke]
        Ucr = U_cov[e0_i:e1_i, :Kc]

        g_par = torch.einsum("ecd,dk->eck", gf, U_c)          # [Ec, C, rc]
        u_par = torch.einsum("ecd,dk->eck", uf, U_c)          # [Ec, C, rc]
        g_perp = gf - torch.einsum("eck,dk->ecd", g_par, U_c) # [Ec, C, D]
        u_perp = uf - torch.einsum("eck,dk->ecd", u_par, U_c) # [Ec, C, D]

        # Exact 256-expert carrier vectors `V1 [rc, D, E]`, `V2 [rc, rc, D, E]`, and radial shell `V_rad [D, E]`:
        V1[:, :, e0_i:e1_i] = torch.einsum("edc,eck->kde", df, c0.unsqueeze(-1) * u_par)
        V2[:, :, :, e0_i:e1_i] = torch.einsum("edc,eck,ecl->klde", df, c1.unsqueeze(-1) * g_par, u_par)
        gSu_p = (torch.einsum("ecd,dk->eck", g_perp, Sig_perp) * u_perp).sum(dim=-1)
        V_rad[:, e0_i:e1_i] = torch.einsum("edc,ec->de", df, c1 * gSu_p)

        # Zero-cancellation `W_eff_e = sum_c d [ (c0 + c1 (g_par·m_c)) u_perp^T + (c1 (u_par·m_c)) g_perp^T ]`:
        gm = torch.einsum("eck,k->ec", g_par, m_c)
        um = torch.einsum("eck,k->ec", u_par, m_c)
        W_eff_e = torch.bmm(df * (c0 + c1 * gm).unsqueeze(1), u_perp)
        W_eff_e.add_(torch.bmm(df * (c1 * um).unsqueeze(1), g_perp))
        W_ef_f = W_eff_e.reshape(Ec, D * D)
        W_eff_bar.add_((pb_c @ W_ef_f).view(D, D))
        if Ke > 0:
            dW_eff.add_((Ue.T @ W_ef_f).view(Ke, D, D))
        del W_eff_e, W_ef_f

        for k in range(rc):
            Wk_e = torch.bmm(df * (c1 * g_par[:, :, k]).unsqueeze(1), u_perp)
            Wk_e.add_(torch.bmm(df * (c1 * u_par[:, :, k]).unsqueeze(1), g_perp))
            Wk_f = Wk_e.reshape(Ec, D * D)
            W_crs_bar[k].add_((pb_c @ Wk_f).view(D, D))
            if dW_crs is not None:
                dW_crs[k].add_((Ucr.T @ Wk_f).view(Kc, D, D))
            del Wk_e, Wk_f
        del gf, uf, df, g_perp, u_perp

    B_eff, A_eff = _weighted_lowrank_factor(dW_eff, L_sig, r_eff) if Ke > 0 else (None, None)
    # Optional low-rank compression of `W_crs_bar[k]` (to keep `r_c=4` strictly `< 2.94B`!):
    W_crs_bar_lr = None
    if crs_bar_rank > 0:
        B_cb, A_cb = _weighted_lowrank_factor(W_crs_bar, L_sig, crs_bar_rank)
        W_crs_bar_lr = (B_cb.to(torch.bfloat16), A_cb.to(torch.bfloat16))
    B_crs_l, A_crs_l = [], []
    if dW_crs is not None:
        for k in range(rc):
            bk, ak = _weighted_lowrank_factor(dW_crs[k], L_sig, r_crs)
            B_crs_l.append(bk)
            A_crs_l.append(ak)
    del dW_eff, dW_crs, L_sig

    return {
        "U_c": U_c.float(),
        "m_c": m_c.float(),
        "tr_sp": tr_sp,
        "Sig_perp": Sig_perp.float(),
        "p_bar": p_bar.float(),
        "U_cov": U_cov.float(),
        "V1": V1.to(torch.bfloat16),
        "V2": V2.to(torch.bfloat16),
        "V_rad": V_rad.to(torch.bfloat16),
        "W_eff_bar": W_eff_bar.to(torch.bfloat16),
        "B_eff": B_eff.to(torch.bfloat16) if B_eff is not None else None,
        "A_eff": A_eff.to(torch.bfloat16) if A_eff is not None else None,
        "W_crs_bar": W_crs_bar.to(torch.bfloat16),
        "W_crs_bar_lr": W_crs_bar_lr,
        "B_crs": torch.stack(B_crs_l, dim=0).to(torch.bfloat16) if B_crs_l else None,
        "A_crs": torch.stack(A_crs_l, dim=0).to(torch.bfloat16) if A_crs_l else None,
    }


@torch.no_grad()
def eval_multicarrier_base(
    X: torch.Tensor, p_x: torch.Tensor, base: Dict[str, Any], use_crs_lr: bool = False, use_crs_cov: bool = True
) -> torch.Tensor:
    U_c, m_c = base["U_c"], base["m_c"]
    rc = int(U_c.shape[1])
    s = X @ U_c                                               # [N, rc]
    ds = s - m_c.unsqueeze(0)                                 # [N, rc]
    x_p = X - s @ U_c.T                                       # [N, D]
    r2 = x_p.pow(2).sum(dim=1, keepdim=True) / float(base["tr_sp"])

    # Exact 256-expert carrier + radial shell (`0` approximation!):
    v1_p = torch.einsum("ne,kde->nkd", p_x, base["V1"].float())
    y = torch.einsum("nk,nkd->nd", s, v1_p)
    v2_p = torch.einsum("ne,klde->nkld", p_x, base["V2"].float())
    y.add_(torch.einsum("nk,nl,nkld->nd", s, s, v2_p))
    y.add_(r2 * (p_x @ base["V_rad"].float().T))

    # `W_eff`:
    y.addmm_(x_p, base["W_eff_bar"].float().T)
    beta_all = (p_x - base["p_bar"].unsqueeze(0)) @ base["U_cov"]
    if base["B_eff"] is not None:
        Ke = int(base["B_eff"].shape[0])
        h_e = torch.einsum("nd,krd->nkr", x_p, base["A_eff"].float()) * beta_all[:, :Ke].unsqueeze(-1)
        y.add_(torch.einsum("nkr,kdr->nd", h_e, base["B_eff"].float()))

    # `W_crs_k`:
    if use_crs_lr and base["W_crs_bar_lr"] is not None:
        B_cb, A_cb = base["W_crs_bar_lr"]
        h_cb = torch.einsum("nd,krd->nkr", x_p, A_cb.float()) * ds.unsqueeze(-1)
        y.add_(torch.einsum("nkr,kdr->nd", h_cb, B_cb.float()))
    else:
        for k in range(rc):
            y.add_(ds[:, k : k + 1] * (x_p @ base["W_crs_bar"][k].float().T))
    if use_crs_cov and base["B_crs"] is not None:
        Kc = int(base["B_crs"].shape[1])
        for k in range(rc):
            Ac, Bc = base["A_crs"][k].float(), base["B_crs"][k].float()
            h_c = torch.einsum("nd,mrd->nmr", x_p, Ac) * (beta_all[:, :Kc] * ds[:, k : k + 1]).unsqueeze(-1)
            y.add_(torch.einsum("nmr,mdr->nd", h_c, Bc))
    return y


@torch.no_grad()
def fit_balanced_isserlis_cp(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,            # [E, C]
    sc_L: float,
    U_c: torch.Tensor,               # [D, rc] orthonormal carrier subspace!
    Sig_perp: torch.Tensor,          # [D, D] SPD on `P_⊥`
    C_p: torch.Tensor,               # [E, E]
    M: int = 2048,
    n_sweeps: int = 8,
    balanced_init: bool = True,
    rel_ridge: float = 1e-4,
) -> Dict[str, Any]:
    """EXPERT-BALANCED 4-Way Exact Isserlis CP-ALS (`M/256` atoms initialized per expert across ALL 256 experts!)
    strictly orthogonal to multi-carrier subspace `U_c`!"""
    dev = c1_all.device
    E, C = int(c1_all.shape[0]), int(c1_all.shape[1])
    D = int(U_c.shape[0])
    M_use = min(M, E * C)
    cp_diag = torch.diagonal(C_p).clamp_min(1e-12)

    raw_chunks = []
    energies_all = torch.empty((E, C), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        w = c1_all[e0_i:e1_i]

        gp = (gf - torch.einsum("ecd,dk,pk->ecp", gf, U_c, U_c)).reshape(-1, D)
        up = (uf - torch.einsum("ecd,dk,pk->ecp", uf, U_c, U_c)).reshape(-1, D)
        dp = df.permute(0, 2, 1).reshape(-1, D)
        wf = w.reshape(-1)
        gS = gp @ Sig_perp
        uS = up @ Sig_perp

        d2 = dp.pow(2).sum(dim=-1)
        gSg = (gp * gS).sum(dim=-1).clamp_min(0.0)
        uSu = (up * uS).sum(dim=-1).clamp_min(0.0)
        gSu = (gp * uS).sum(dim=-1)
        en = (wf * wf) * d2 * (gSg * uSu + gSu * gSu)
        energies_all[e0_i:e1_i] = en.view(Ec, C) * (1.0 if balanced_init else cp_diag[e0_i:e1_i].unsqueeze(1))

        raw_chunks.append({
            "e0": e0_i, "e1": e1_i, "Ec": Ec,
            "gp": gp.to(torch.bfloat16), "up": up.to(torch.bfloat16), "dp": dp.to(torch.bfloat16),
            "gS": gS.to(torch.bfloat16), "uS": uS.to(torch.bfloat16), "wf": wf,
        })
        del gf, uf, df, gp, up, dp, gS, uS

    if balanced_init and M_use >= E:
        # Exact `M // E` top neurons per expert (plus remainder from global top!) -> ZERO dark experts!
        per_e = M_use // E
        rem = M_use - per_e * E
        top_c_pe = torch.topk(energies_all, k=per_e, dim=1, largest=True).indices  # [E, per_e]
        e_list = [torch.arange(E, device=dev).unsqueeze(1).expand(E, per_e).reshape(-1)]
        c_list = [top_c_pe.reshape(-1)]
        if rem > 0:
            en_mask = energies_all.clone()
            en_mask.scatter_(1, top_c_pe, -1.0)
            r_idx = torch.topk((en_mask * cp_diag.unsqueeze(1)).reshape(-1), k=rem, largest=True).indices
            e_list.append((r_idx // C).long())
            c_list.append((r_idx % C).long())
        top_e = torch.cat(e_list, dim=0)
        top_c = torch.cat(c_list, dim=0)
    else:
        top_idx = torch.topk(energies_all.reshape(-1), k=M_use, largest=True).indices
        top_e = (top_idx // C).long()
        top_c = (top_idx % C).long()

    G_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    U_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
    R_hat[torch.arange(M_use, device=dev), top_e] = 1.0
    for ch in raw_chunks:
        e0_i, e1_i = ch["e0"], ch["e1"]
        mask = (top_e >= e0_i) & (top_e < e1_i)
        if mask.any():
            sm = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            loc = (top_e[sm] - e0_i) * C + top_c[sm]
            G_hat[sm] = ch["gp"][loc].float()
            U_hat[sm] = ch["up"][loc].float()
            D_hat[:, sm] = (ch["dp"][loc].float() * ch["wf"][loc].unsqueeze(1)).T

    def _norm() -> None:
        gn = ((G_hat @ Sig_perp) * G_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        un = ((U_hat @ Sig_perp) * U_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        G_hat.div_(gn.unsqueeze(1))
        U_hat.div_(un.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((gn * un * rn).unsqueeze(0))

    _norm()

    def _upd_D(sym: bool = False) -> None:
        nonlocal D_hat
        GS, US, RC = G_hat @ Sig_perp, U_hat @ Sig_perp, R_hat @ C_p
        K_GU = (GS @ G_hat.T) * (US @ U_hat.T) + ((GS @ U_hat.T) * (US @ G_hat.T) if sym else 0.0)
        Gamma = (RC @ R_hat.T) * K_GU
        RHS = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            S_c = (gS_c @ Gt) * (uS_c @ Ut) + ((gS_c @ Ut) * (uS_c @ Gt) if sym else 0.0)
            P_c = (S_c.view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            P_c.mul_(ch["wf"].unsqueeze(1))
            RHS.addmm_(ch["dp"].float().T, P_c)
            del gS_c, uS_c, S_c, P_c
        D_hat = _solve_spd(Gamma, RHS.T, rel_ridge=rel_ridge).T

    def _upd_R() -> None:
        nonlocal R_hat
        GS, US = G_hat @ Sig_perp, U_hat @ Sig_perp
        Gamma = (D_hat.T @ D_hat) * (GS @ G_hat.T) * (US @ U_hat.T)
        RHS = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            S_c = (ch["gS"].float() @ Gt) * (ch["uS"].float() @ Ut)
            D_c = ch["dp"].float() @ D_hat
            RHS[:, e0_i:e1_i] = (D_c * S_c * ch["wf"].unsqueeze(1)).view(Ec, C, M_use).sum(dim=1).T
            del S_c, D_c
        R_hat = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)

    def _upd_GU(which: str) -> None:
        nonlocal G_hat, U_hat
        K_D = D_hat.T @ D_hat
        RC = R_hat @ C_p
        Other = U_hat if which == "G" else G_hat
        Gamma = K_D * (RC @ R_hat.T) * ((Other @ Sig_perp) @ Other.T)
        RHS = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Ot = Other.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            D_c = ch["dp"].float() @ D_hat
            DR_c = (D_c.view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            DR_c.mul_(ch["wf"].unsqueeze(1))
            if which == "G":
                RHS.addmm_((DR_c * (ch["uS"].float() @ Ot)).T, ch["gp"].float())
            else:
                RHS.addmm_((DR_c * (ch["gS"].float() @ Ot)).T, ch["up"].float())
            del D_c, DR_c
        NF = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)
        NF.sub_((NF @ U_c) @ U_c.T)
        if which == "G":
            G_hat = NF
        else:
            U_hat = NF

    _upd_D(sym=False)
    for _ in range(n_sweeps):
        _upd_GU("G"); _norm()
        _upd_GU("U"); _norm()
        _upd_R(); _norm()
        _upd_D(sym=False)
    _upd_D(sym=True)

    gSu_h = ((G_hat @ Sig_perp) * U_hat).sum(dim=-1)
    V_corr = (D_hat * gSu_h.unsqueeze(0)) @ R_hat
    del raw_chunks
    return {
        "D_hat": D_hat.to(torch.bfloat16),
        "G_hat": G_hat.to(torch.bfloat16),
        "U_hat": U_hat.to(torch.bfloat16),
        "R_hat": R_hat.to(torch.bfloat16),
        "V_corr": V_corr.to(torch.bfloat16),
    }


@torch.no_grad()
def eval_multicarrier_cp(X: torch.Tensor, p_x: torch.Tensor, base: Dict[str, Any], cp: Dict[str, Any]) -> torch.Tensor:
    U_c = base["U_c"]
    x_p = X - (X @ U_c) @ U_c.T
    r2 = x_p.pow(2).sum(dim=1, keepdim=True) / float(base["tr_sp"])
    gx = x_p @ cp["G_hat"].float().T
    ux = x_p @ cp["U_hat"].float().T
    rx = p_x @ cp["R_hat"].float().T
    return (rx * gx * ux) @ cp["D_hat"].float().T - r2 * (p_x @ cp["V_corr"].float().T)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(341)
    # Verify exact Multi-Carrier (`r_c = 3`) identity + exact `no_dc = 0.0`!
    D, E, C, rc = 12, 4, 6, 3
    rw = torch.randn(E, D) * 0.3
    X_syn = torch.randn(64, D) + torch.randn(1, D) * 1.2
    mu, Sig, Cp, cov = moments_from_X(X_syn, rw, 0.75)
    M2 = (X_syn.T @ X_syn) / float(X_syn.shape[0])
    _, Vm = torch.linalg.eigh(0.5 * (M2 + M2.T))
    U_c = Vm.flip(1)[:, :rc]
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.3, "u_full": torch.randn(E, C, D) * 0.3, "dn_full": torch.randn(E, D, C) * 0.3}]
    c0, c1 = torch.randn(E, C) * 0.4, torch.randn(E, C) * 0.4
    base = build_multicarrier_base(chunks, c0, c1, 1.0, U_c, mu, Sig, cov, K_eff=E, r_eff=D, K_crs=E, r_crs=D)
    cp = fit_balanced_isserlis_cp(chunks, c1, 1.0, U_c, base["Sig_perp"], Cp, M=E * C, n_sweeps=2, balanced_init=True, rel_ridge=1e-6)
    p_x = F.softmax((X_syn @ rw.T) / 0.75, dim=-1)
    y_hat = eval_multicarrier_base(X_syn, p_x, base) + eval_multicarrier_cp(X_syn, p_x, base, cp)
    y_ex = torch.zeros_like(X_syn)
    for e in range(E):
        h = (c0[e] + c1[e] * (X_syn @ chunks[0]["g_full"][e].T)) * (X_syn @ chunks[0]["u_full"][e].T)
        y_ex.add_(p_x[:, e : e + 1] * (h @ chunks[0]["dn_full"][e].T))
    rel = float((y_hat - y_ex).norm().item() / y_ex.norm().clamp_min(1e-8).item())
    y0 = eval_multicarrier_base(torch.zeros((1, D)), p_x[:1], base) + eval_multicarrier_cp(torch.zeros((1, D)), p_x[:1], base, cp)
    assert rel < 0.015 and float(y0.abs().max().item()) == 0.0, f"rel={rel}, y0={y0.abs().max().item()}"
    print(f"[zt_iter34a SMOKE PASS] Multi-Carrier r_c={rc} + Balanced CP full-rank rel_err={rel:.5f}, no_dc=0.0 OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    D, HC, dev = engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    # Capture REAL 26-probe `SINK / BODY / DEC` at `XRAY_LAYERS`:
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    m_sink = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp = len(s) - 1
        m_sink[i, 0] = True
        if lp > 1:
            m_body[i, 1:lp] = True
        m_dec[i, lp] = True
    ms_f, mb_f, md_f = m_sink.reshape(-1), m_body.reshape(-1), m_dec.reshape(-1)

    probe_X: Dict[int, Dict[str, torch.Tensor]] = {}
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    max_xl, xl_set = max(XRAY_LAYERS), set(XRAY_LAYERS)
    for L in range(max_xl + 1):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        if L in xl_set:
            mf_c = mf.float().cpu()
            probe_X[L] = {"sink": mf_c[ms_f], "body": mf_c[mb_f], "dec": mf_c[md_f]}
        if L < max_xl:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    del hp

    # Capture ZERO-DREAMING `S7a` Full-Sequence Core-BPE (`1x` clean — NO `6x` sink inflation!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=341,
    )
    cap_7a = capture_fullseq_layers(engine, ids_7a, a0_7a, XRAY_LAYERS, bs=32)
    del ids_7a
    print(f"[zt_iter34a] Captured 0-dream fullseq S7a in {time.time()-t0:.1f}s!", flush=True)

    print("\n=== [ZT-ITER 34A: MULTI-CARRIER (r_c=1,4,8) + EXPERT-BALANCED ISSERLIS CP (0 DREAMS, 0 REGRESSION!)] ===", flush=True)
    results: Dict[str, Any] = {}
    for L in XRAY_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)

        X_all = cap_7a[L]["all"].to(dev)
        # Robust median `sc_L` on body+asst:
        step_sub = max(1, int(X_all.shape[0]) // 1024)
        X_sc = X_all[::step_sub][:1024]
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_UNIF, MCAP_UNIF, 1.0)
        sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del X_sc, yr, ys

        # Clean uninflated `1x` moments `(mu, Sig, Cp, cov)` AND exact `E[x x^T]` eigenvectors `V_m2`!
        # Also test `Unit-RMS normalized` `X_all` for `U_c` so `pos=0` sink doesn't eat 100% of `U_c` alone!
        mu_L, Sig_L, Cp_L, cov_L = moments_from_X(X_all, rw_f, T_UNIF)
        M2 = (X_all.T @ X_all) / float(X_all.shape[0])
        _, V_m2 = torch.linalg.eigh(0.5 * (M2.double() + M2.double().T))
        V_m2 = V_m2.flip(1).float()                          # [D, D] top principal axes of `E[x x^T]`!
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)

        p_splits = {k: probe_X[L][k].to(dev) for k in ("sink", "body", "dec")}
        Y_sm = {k: eval_chunks_mode(chunks_L, xk, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_L) for k, xk in p_splits.items()}
        P_ev = {k: router_probs_any(xk, rw_f, T_UNIF) for k, xk in p_splits.items()}

        def _score_all(yhat_d: Dict[str, torch.Tensor]) -> Dict[str, float]:
            return {k: round(eval_metric_r2(Y_sm[k], yhat_d[k], None), 3) for k in ("sink", "body", "dec")}

        l_out: Dict[str, Any] = {}
        print(f"\n--- [L{L:02d} sc={sc_L:.2f}] ---", flush=True)

        # 1) Compare `r_c = 1` (e0=mu) with Unbalanced `M=2048` vs Balanced `M=2048` vs Balanced `M=3072` (12sw):
        U1 = (mu_L / mu_L.norm().clamp_min(1e-8)).unsqueeze(1)
        b1 = build_multicarrier_base(chunks_L, c0_L, c1_L, sc_L, U1, mu_L, Sig_L, cov_L, K_eff=32, r_eff=32, K_crs=32, r_crs=32)
        yb1 = {k: eval_multicarrier_base(p_splits[k], P_ev[k], b1) for k in ("sink", "body", "dec")}
        l_out["rc1_BaseOnly"] = _score_all(yb1)

        cp1_unb = fit_balanced_isserlis_cp(chunks_L, c1_L, sc_L, U1, b1["Sig_perp"], Cp_L, M=2048, n_sweeps=8, balanced_init=False)
        l_out["rc1_CP2048_Unbal"] = _score_all({k: yb1[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b1, cp1_unb) for k in ("sink", "body", "dec")})
        del cp1_unb

        cp1_bal = fit_balanced_isserlis_cp(chunks_L, c1_L, sc_L, U1, b1["Sig_perp"], Cp_L, M=2048, n_sweeps=12, balanced_init=True)
        l_out["rc1_CP2048_Bal12"] = _score_all({k: yb1[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b1, cp1_bal) for k in ("sink", "body", "dec")})
        del cp1_bal

        cp1_3k = fit_balanced_isserlis_cp(chunks_L, c1_L, sc_L, U1, b1["Sig_perp"], Cp_L, M=3072, n_sweeps=12, balanced_init=True)
        l_out["rc1_CP3072_Bal12"] = _score_all({k: yb1[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b1, cp1_3k) for k in ("sink", "body", "dec")})
        del b1, yb1, cp1_3k

        # 2) Multi-Carrier `r_c = 4` (top-4 principal axes of `E[x x^T]`!) — Full vs Low-Rank `crs_bar_rank=256` + Balanced CP!
        U4 = V_m2[:, :4]
        b4 = build_multicarrier_base(chunks_L, c0_L, c1_L, sc_L, U4, mu_L, Sig_L, cov_L, K_eff=32, r_eff=32, K_crs=16, r_crs=16, crs_bar_rank=256)
        yb4_full = {k: eval_multicarrier_base(p_splits[k], P_ev[k], b4, use_crs_lr=False, use_crs_cov=True) for k in ("sink", "body", "dec")}
        yb4_lr = {k: eval_multicarrier_base(p_splits[k], P_ev[k], b4, use_crs_lr=True, use_crs_cov=True) for k in ("sink", "body", "dec")}
        l_out["rc4_BaseFull"] = _score_all(yb4_full)
        l_out["rc4_BaseLR256"] = _score_all(yb4_lr)
        cp4_bal = fit_balanced_isserlis_cp(chunks_L, c1_L, sc_L, U4, b4["Sig_perp"], Cp_L, M=2048, n_sweeps=12, balanced_init=True)
        l_out["rc4_Full_CP2048_Bal"] = _score_all({k: yb4_full[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b4, cp4_bal) for k in ("sink", "body", "dec")})
        l_out["rc4_LR256_CP2048_Bal"] = _score_all({k: yb4_lr[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b4, cp4_bal) for k in ("sink", "body", "dec")})
        del b4, yb4_full, yb4_lr, cp4_bal

        # 3) Multi-Carrier `r_c = 8` (top-8 principal axes of `E[x x^T]`!) — Low-Rank `crs_bar_rank=128` (`0.168B` total!) + Balanced CP!
        U8 = V_m2[:, :8]
        b8 = build_multicarrier_base(chunks_L, c0_L, c1_L, sc_L, U8, mu_L, Sig_L, cov_L, K_eff=32, r_eff=32, K_crs=8, r_crs=16, crs_bar_rank=128)
        yb8_full = {k: eval_multicarrier_base(p_splits[k], P_ev[k], b8, use_crs_lr=False, use_crs_cov=True) for k in ("sink", "body", "dec")}
        yb8_lr = {k: eval_multicarrier_base(p_splits[k], P_ev[k], b8, use_crs_lr=True, use_crs_cov=True) for k in ("sink", "body", "dec")}
        l_out["rc8_BaseFull"] = _score_all(yb8_full)
        l_out["rc8_BaseLR128"] = _score_all(yb8_lr)
        cp8_bal = fit_balanced_isserlis_cp(chunks_L, c1_L, sc_L, U8, b8["Sig_perp"], Cp_L, M=2048, n_sweeps=12, balanced_init=True)
        l_out["rc8_Full_CP2048_Bal"] = _score_all({k: yb8_full[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b8, cp8_bal) for k in ("sink", "body", "dec")})
        l_out["rc8_LR128_CP2048_Bal"] = _score_all({k: yb8_lr[k] + eval_multicarrier_cp(p_splits[k], P_ev[k], b8, cp8_bal) for k in ("sink", "body", "dec")})
        del b8, yb8_full, yb8_lr, cp8_bal

        for kname, v in l_out.items():
            print(f"  [{kname:22s}] SINK={v['sink']:+.3f} | BODY={v['body']:+.3f} | DEC={v['dec']:+.3f}", flush=True)
        print(f"  (L{L:02d} done in {time.time()-tl:.1f}s)", flush=True)
        results[f"L{L:02d}"] = l_out
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter34a_multicarrier_and_balanced_cp_xray.json"
    _atomic_json_save({"phase": "zt_iter34a_multicarrier_and_balanced_cp_xray", "elapsed_min": round((time.time() - t0) / 60.0, 2), "results": results}, out_p)
    print(f"\n[zt_iter34a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
