#!/usr/bin/env python3
"""ZT-Iter 53B: `Soft-Start` Early-Layer Unification + Pure-Geometry Dual-Subspace SVD `(P_in, P_out)` on `CUR-Only` & `IndSiLU` (`0` Dreams, `0` Target Regression, `0` SGD -> `< 2.94B`)!

Two massive pure-geometry insights straight from `52A` + `53A`:
  1. `53A` proved the chat-template/turn-control tokens in `52A`'s `S9 (u_len=4, a_len=28)` are Qwen4's assistant-mode OS
     (removing them crashed `L15 DEC: 0.90 -> 0.00` and `OraEarly+K12: 55.6% -> 16.7%`), AND pure operator Gram `A_glob`
     (`0` target `Y_t` regression!) beat `A_joint`!
  2. Why was `52A`'s `F9` (`44.4% t1, TRIV = 0.0%`) at `3.81B` instead of `< 2.94B`?
     (a) `L00–05` (`6` layers) stayed at sharp `Top-8` (`1.088B` = `5×` cost/layer of `L06–24`'s smooth `CUR-Only`!)
         — we NEVER checked how early smooth `Soft T + mcap` can start (`L00..05`) when `L25–39 = ZERO`!
     (b) Every kept neuron stored full unfactored `3 × 2048 = 6,144` weights — whereas exact closed-form
         `(Σ_x, G_sys)` Dual-Subspace SVD `(P_in [2048, r_in], P_out [2048, r_out])` shrinks EVERY neuron by
         `2.0×–3.0×` (`6,144 -> 2,048–3,072` params/neuron!) with `0` dreams, `0` target regression, `0` SGD —
         instantly unlocking `K = 24–32` `CUR-Only` on `L06–24` AND `32K` switches (or `Soft + CUR`) on `L00–05` INSIDE `< 2.94B`!

3 Fast Surgical Parts (~5 min on A100):
  - Part 1 (40s): Exact `Soft-Start` Oracle sweep (`L_soft = 0, 1, 2, 3, 4, 5, 6` at `T = 0.50` & `0.65`, `L25–39 = ZERO`)
                  + Live Socratic verification of `OraEarly + CUR-Only K16 & K24` (proving `CUR-Only` live dialogue quality!).
  - Part 2 (40s): Dual-Subspace `(P_in, P_out)` SVD X-ray on `L03, L05, L09, L15, L21` (testing orthonormal vs `Σ_x/G_sys`-oblique
                  and `(r_in, r_out)` grid + `G_sys`-weighted CUR Gram!).
  - Part 3 (3m):  Build & live-interview `< 2.94B` `Full_40L` Pure-Geometry Dual-Subspace `CUR-Only` Champions (with intrinsic
                  error-allocated `K_L` + best `Soft-Start` + EnCons) and AUTO-SAVE IMMUTABLE checkpoint on pass!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import GSYS_44A_CACHE  # noqa: E402
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import (  # noqa: E402
    _cent_r2,
    build_total_energy_ind_silu_op,
)

IMMUTABLE_53B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_53B.pt")
OPS_53B_CACHE = Path("/content/cache/zt_iter53b_best_40L_ops.pt")


@torch.no_grad()
def _sym_sqrt_invsqrt(M: torch.Tensor, alpha: float = 0.03) -> Tuple[torch.Tensor, torch.Tensor]:
    """Well-conditioned symmetric `(M_reg^{1/2}, M_reg^{-1/2})` in fp64 (`cond <= 1/alpha`, zero blowup!)."""
    Md = 0.5 * (M.double() + M.double().T)
    tr = float(torch.diagonal(Md).mean().clamp_min(1e-12).item())
    Md = Md / tr + float(alpha) * torch.eye(Md.shape[0], dtype=torch.float64, device=Md.device)
    ev, V = torch.linalg.eigh(Md)
    ev = ev.clamp_min(float(alpha) * 0.5)
    S = (V * ev.sqrt().unsqueeze(0)) @ V.T
    Sinv = (V * ev.rsqrt().unsqueeze(0)) @ V.T
    return S, Sinv


@torch.no_grad()
def factor_op_dual_subspace(
    op: Dict[str, Any],
    X_cal: torch.Tensor,            # [N_x, D] fp32 on dev
    G_sys_L: Optional[torch.Tensor] = None,  # [D, D] or None
    r_in: int = 1024,
    r_out: int = 512,
    mode_in: str = "oblique",       # "ortho_x" | "oblique" | "full"
    mode_out: str = "gsys",         # "euclid" | "gsys" | "full"
    alpha_reg: float = 0.03,
) -> Dict[str, Any]:
    """EXACT Pure-Geometry Dual-Subspace SVD Compression of ANY `CUR-Only` or `IndSiLU` operator (`0` dreams, `0` target regression, `0` SGD!).

    Compresses `(G, U, D)` from `3 * D = 6,144` params/neuron down to `2 * r_in + r_out` params/neuron
    via closed-form `(Σ_x, G_sys)`-weighted projections `(P_in [D, r_in], P_out [D, r_out])`!
    """
    if op.get("is_zero", False):
        return dict(op)
    op2 = dict(op)
    dev = X_cal.device
    D = int(X_cal.shape[-1])

    has_cur = int(op.get("K_exp", 0)) > 0
    has_ind = ("keep_e" in op) and int(op["keep_e"].numel()) > 0
    if not has_cur and not has_ind:
        return op2

    # Stack whichever `(G, U, D)` weight banks exist (`CUR` or `IndSiLU`, never both in our ops, but handle cleanly):
    if has_cur:
        Gf, Uf, Df = op["G_basis"].to(dev).float(), op["U_basis"].to(dev).float(), op["D_basis"].to(dev).float()
        tag = "basis"
    else:
        Gf, Uf, Df = op["G_keep"].to(dev).float(), op["U_keep"].to(dev).float(), op["D_keep"].to(dev).float()
        tag = "keep"
    M = int(Gf.shape[0])

    # Neuron activity RMS weights `w_c = sqrt(E[h_c^2])` strictly from `X_cal` (0 target labels!):
    st = max(1, int(X_cal.shape[0]) // 512)
    Xs = X_cal[::st][:512]
    mc = float(op.get("mcap", 0.0))
    gx = F.linear(Xs, Gf)
    ux = F.linear(Xs, Uf)
    ga = capped_silu(gx, mc) if mc > 0.0 else F.silu(gx)
    h_act = ga * ux  # [Ns, M]
    w_h = h_act.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)  # [M]
    d_norm = Df.norm(dim=0).clamp_min(1e-4)                # [M]
    del gx, ux, ga, h_act

    # --- 1. INPUT SUBSPACE `P_in ∈ R^{D × r_in}` ---
    if mode_in != "full" and r_in < D:
        Sig_x = (Xs.double().T @ Xs.double()) / float(Xs.shape[0])
        Sig_x = 0.5 * (Sig_x + Sig_x.T)
        if mode_in == "ortho_x":
            # Pure orthonormal top-`r_in` eigenvectors of `Σ_x` (`||P_in||_2 = 1.0`, zero amplification possible!):
            _, Vx = torch.linalg.eigh(Sig_x)
            Q_in = Vx[:, -r_in:]  # [D, r_in] fp64
            P_in = Q_in.to(torch.bfloat16)
            G_r = (Gf.double() @ Q_in).to(torch.bfloat16)
            U_r = (Uf.double() @ Q_in).to(torch.bfloat16)
        else:
            # Exact `Σ_x`-oblique weighted reader projection minimizing `E[||d_c||^2 (||g_c·x - g_hat_c·x||^2 + ||u_c·x - u_hat_c·x||^2)]`!
            S_x, S_x_inv = _sym_sqrt_invsqrt(Sig_x, alpha=alpha_reg)
            # Neuron weights `w_in = d_norm * w_h / (||g||+||u||)` (capped so no single spike dominates):
            w_in = (d_norm * w_h).double()
            w_in = (w_in / w_in.mean().clamp_min(1e-12)).clamp(0.05, 25.0)
            GS = (Gf.double() * w_in.sqrt().unsqueeze(1)) @ S_x
            US = (Uf.double() * w_in.sqrt().unsqueeze(1)) @ S_x
            M_in = GS.T @ GS + US.T @ US
            M_in = 0.5 * (M_in + M_in.T)
            _, Vm = torch.linalg.eigh(M_in)
            V_r = Vm[:, -r_in:]  # [D, r_in]
            P_in = (S_x_inv @ V_r).to(torch.bfloat16)     # [D, r_in]
            SV = S_x @ V_r                                 # [D, r_in]
            G_r = (Gf.double() @ SV).to(torch.bfloat16)    # [M, r_in]
            U_r = (Uf.double() @ SV).to(torch.bfloat16)    # [M, r_in]
            del S_x, S_x_inv, GS, US, M_in, Vm, V_r, SV
        op2["P_in"] = P_in
        op2[f"G_{tag}"] = G_r
        op2[f"U_{tag}"] = U_r
        op2["r_in"] = int(r_in)
    else:
        op2.pop("P_in", None)
        op2["r_in"] = D

    # --- 2. OUTPUT SUBSPACE `P_out ∈ R^{D × r_out}` ---
    if mode_out != "full" and r_out < D:
        w_out = w_h.double()
        w_out = (w_out / w_out.mean().clamp_min(1e-12)).clamp(0.05, 25.0)
        Dw = Df.double() * w_out.unsqueeze(0)  # [D, M]
        if mode_out == "gsys" and G_sys_L is not None:
            Sg, Sg_inv = _sym_sqrt_invsqrt(G_sys_L.to(dev), alpha=alpha_reg)
            MD = Sg @ Dw
            C_out = MD @ MD.T
            C_out = 0.5 * (C_out + C_out.T)
            _, Vg = torch.linalg.eigh(C_out)
            U_g = Vg[:, -r_out:]  # [D, r_out]
            P_out = (Sg_inv @ U_g).to(torch.bfloat16)              # [D, r_out]
            D_r = ((U_g.T @ Sg) @ Df.double()).to(torch.bfloat16)  # [r_out, M]
            del Sg, Sg_inv, MD, C_out, Vg, U_g
        else:
            C_out = Dw @ Dw.T
            C_out = 0.5 * (C_out + C_out.T)
            _, Vo = torch.linalg.eigh(C_out)
            Q_out = Vo[:, -r_out:]  # [D, r_out]
            P_out = Q_out.to(torch.bfloat16)
            D_r = (Q_out.T @ Df.double()).to(torch.bfloat16)
            del C_out, Vo, Q_out
        op2["P_out"] = P_out
        op2[f"D_{tag}"] = D_r
        op2["r_out"] = int(r_out)
        del Dw
    else:
        op2.pop("P_out", None)
        op2["r_out"] = D

    del Gf, Uf, Df
    return op2


@torch.no_grad()
def eval_factored_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward supporting BOTH unfactored AND Dual-Subspace Factored `(P_in, P_out)` `CUR-Only` / `IndSiLU` (`no_dc = 0.0`)!"""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    xf, pf = x.float(), p.float()
    xb_full = xf.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)

    if op.get("cur_only", False) or op.get("no_vor", False):
        y = torch.zeros_like(xf, dtype=torch.float32)
    else:
        e0 = op["e0"]
        xs = xf @ e0
        x_perp = xf - torch.outer(xs, e0)
        xn = xf.norm(dim=-1, keepdim=True)
        y = xn * F.linear(pb, op["V0"]).float()
        y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
        y.add_(F.linear(x_perp.to(torch.bfloat16), op["J_bar"]).float())

    z_in = F.linear(xb_full, op["P_in"].T) if ("P_in" in op and op["P_in"] is not None) else xb_full
    mc = float(op.get("mcap", 0.0))

    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        p_eff = torch.matmul(pf, op["A_mix"].float())
        gk = F.linear(z_in, op["G_basis"]).float()
        uk = F.linear(z_in, op["U_basis"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        h = ((ga * uk).view(int(xf.shape[0]), K, C_sub) * p_eff.unsqueeze(-1)).reshape(int(xf.shape[0]), K * C_sub).to(torch.bfloat16)
        yc = F.linear(h, op["D_basis"])
        if "P_out" in op and op["P_out"] is not None:
            yc = F.linear(yc, op["P_out"])
        y.add_(yc.float())

    if "keep_e" in op and int(op["keep_e"].numel()) > 0:
        gk = F.linear(z_in, op["G_keep"]).float()
        uk = F.linear(z_in, op["U_keep"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]
        yi = F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"])
        if "P_out" in op and op["P_out"] is not None:
            yi = F.linear(yi, op["P_out"])
        y.add_(yi.float())

    osc = float(op.get("out_scale", 1.0))
    if osc != 1.0:
        y.mul_(osc)
    return y


def est_params_B_factored(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    """Exact honest parameter count for Dual-Subspace Factored `CUR-Only` + `IndSiLU` + `ZERO` layers!"""
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        K = int(op.get("K_exp", 0))
        C_sub = int(op.get("C_sub", 512))
        M_ex = int(op["keep_e"].numel()) if "keep_e" in op else 0
        r_in = int(op["P_in"].shape[1]) if ("P_in" in op and op["P_in"] is not None) else D
        r_out = int(op["P_out"].shape[1]) if ("P_out" in op and op["P_out"] is not None) else D
        tot += (K * C_sub + M_ex) * (2 * r_in + r_out) + K * 256
        if "P_in" in op and op["P_in"] is not None:
            tot += D * r_in
        if "P_out" in op and op["P_out"] is not None:
            tot += D * r_out
        if not op.get("cur_only", False) and not op.get("no_vor", False):
            tot += D * 256 * 2 + D * D
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def build_gsys_cur_only_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    K_exp: int,
    G_sys_L: Optional[torch.Tensor] = None,
    lam_cur: float = 0.02,
    n_gram: int = 448,
) -> Dict[str, Any]:
    """Pure-Geometry `G_sys`-Weighted `CUR-Only` (`0` dreams, `0` target `Y_t` regression, `0` VorStein, `no_dc = 0.0`)!
    Measures the `256 × 256` functional Gram `K[a,b] = E[<f_a(x), G_reg f_b(x)>]` directly in the 40-layer highway read metric!
    """
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    st = max(1, int(X_body.shape[0]) // n_gram)
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    X_g = torch.cat([X_body[::st][:n_gram], x_sink, x_sink], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    Sg_f = None
    if G_sys_L is not None:
        Sg_d, _ = _sym_sqrt_invsqrt(G_sys_L.to(dev), alpha=0.05)
        Sg_f = Sg_d.float()

    F_all = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        if Sg_f is not None:
            df = torch.einsum("ij,ejc->eic", Sg_f, df)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            F_all[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df[b0:b1], ga * ux).to(torch.bfloat16)
            del gx, ux, ga
        del gf, uf, df

    F_flat = F_all.view(E, Ng * D)
    K_gram = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fc = F_flat[:, c0:c1].float()
        K_gram.addmm_(fc.double(), fc.double().T)
        del fc
    K_gram.div_(float(Ng))
    K_gram = 0.5 * (K_gram + K_gram.T)

    P_b = P_g[:n_gram]
    w_r = 0.5 * P_b.mean(0).clamp_min(1e-12).double() + 0.5 * P_b.pow(2).mean(0).clamp_min(1e-12).sqrt().double()
    K_w = (w_r.unsqueeze(1) * K_gram) * w_r.unsqueeze(0)
    S_idx = _pivoted_cholesky_select(K_w, K_exp)
    S_t = torch.tensor(S_idx, dtype=torch.long, device=dev)
    K_act = len(S_idx)

    K_ss = K_gram[S_t][:, S_t]
    tr_ss = float(torch.diagonal(K_ss).mean().clamp_min(1e-12).item())
    A_mix = torch.linalg.solve(
        K_ss + (lam_cur * tr_ss) * torch.eye(K_act, dtype=torch.float64, device=dev),
        K_gram[S_t, :],
    ).T.float()
    A_mix[S_t] = 0.0
    A_mix[S_t, torch.arange(K_act, device=dev)] = 1.0

    # Compute exact `CUR` residual variance captured (for intrinsic per-layer `K_L` allocation!):
    ep2 = P_b.pow(2).mean(0).double()
    K_res = (torch.diagonal(K_gram) - 2.0 * (A_mix.double() * K_gram[:, S_t]).sum(-1) + ((A_mix.double() @ K_ss) * A_mix.double()).sum(-1)).clamp_min(0.0)
    cur_var_cap = float(1.0 - (ep2 * K_res).sum().item() / (ep2 * torch.diagonal(K_gram)).sum().clamp_min(1e-12).item())

    G_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    U_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    D_basis = torch.empty((D, K_act * 512), dtype=torch.bfloat16, device=dev)
    s_to_pos = {int(s): idx for idx, s in enumerate(S_idx)}
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        for s in range(e0_i, e1_i):
            if s in s_to_pos:
                k = s_to_pos[s]
                le = s - e0_i
                G_basis[k * 512 : (k + 1) * 512] = ch["g_full"][le].to(torch.bfloat16)
                U_basis[k * 512 : (k + 1) * 512] = ch["u_full"][le].to(torch.bfloat16)
                D_basis[:, k * 512 : (k + 1) * 512] = (ch["dn_full"][le].float() * float(sc_L)).to(torch.bfloat16)

    zero_v = torch.zeros((D, E), dtype=torch.bfloat16, device=dev)
    zero_j = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
    op: Dict[str, Any] = {
        "is_zero": False,
        "cur_only": True,
        "mcap": float(mcap_v),
        "cur_var_cap": round(cur_var_cap, 4),
        "e0": torch.zeros((D,), dtype=torch.float32, device=dev),
        "K_exp": K_act,
        "C_sub": 512,
        "A_mix": A_mix.to(torch.bfloat16),
        "G_basis": G_basis,
        "U_basis": U_basis,
        "D_basis": D_basis,
        "keep_e": torch.empty(0, dtype=torch.long, device=dev),
        "G_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "U_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "D_keep": torch.empty((D, 0), dtype=torch.bfloat16, device=dev),
        "V0": zero_v,
        "V1": zero_v,
        "J_bar": zero_j,
        "out_scale": 1.0,
    }
    xb_chk, pb_chk = X_g[:256], P_g[:256]
    mc_opt = mcap_v if mcap_v > 0.0 else None
    yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    yp_chk = eval_factored_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    del F_all, K_gram, K_w, yt_chk, yp_chk
    return op


@torch.no_grad()
def eval_40L_factored(
    engine: Any,
    ops_40L: List[Optional[Dict[str, Any]]],  # `None` = Oracle NF4/Soft MoE on that layer (for diagnostic OraEarly Socratic!)
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = False,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Exact 40L evaluation supporting factored `(P_in, P_out)` ops AND optional Oracle layers (`None`), plus KV-cached Socratic!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40L[L]
        if op is None:
            if T_list[L] < 0.0 and mc_list[L] <= 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft" if T_list[L] > 0.0 else "top8", abs(T_list[L]), mc_list[L] if mc_list[L] > 0.0 else None, sc_list[L]).to(engine.dtype)
                del chunks_L
        elif op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_factored_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_ref_40 is not None and L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, nr = [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1].reshape(-1)
                b_t = hr[i, 1 : lp_list[i] + 1].reshape(-1)
                cs.append(float(F.cosine_similarity(a_t.unsqueeze(0), b_t.unsqueeze(0)).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/len(cs):.2f}({sum(nr)/len(nr):.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDynamicCache
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = Qwen3_5MoeDynamicCache(engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40L[L]
                    if op is None:
                        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                    elif op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_factored_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, K, N = 64, 4, 32
        X = torch.randn(N, D)
        P = F.softmax(torch.randn(N, 8), dim=-1)
        op_raw = {
            "is_zero": False, "cur_only": True, "mcap": 1.28, "K_exp": K, "C_sub": 16,
            "A_mix": torch.randn(8, K).to(torch.bfloat16),
            "G_basis": torch.randn(K * 16, D).to(torch.bfloat16),
            "U_basis": torch.randn(K * 16, D).to(torch.bfloat16),
            "D_basis": torch.randn(D, K * 16).to(torch.bfloat16),
            "out_scale": 1.0,
        }
        y_raw = eval_factored_op(X, P, op_raw)
        op_fac = factor_op_dual_subspace(op_raw, X, G_sys_L=torch.eye(D), r_in=D, r_out=D, mode_in="full", mode_out="full")
        y_f1 = eval_factored_op(X, P, op_fac)
        assert float((y_raw - y_f1).abs().max().item()) < 1e-4
        op_fac2 = factor_op_dual_subspace(op_raw, X, G_sys_L=torch.eye(D), r_in=32, r_out=24, mode_in="oblique", mode_out="gsys")
        y_f2 = eval_factored_op(X, P, op_fac2)
        assert y_f2.shape == y_raw.shape and torch.isfinite(y_f2).all()
        # Verify exact budget math for 25 layers factored:
        b_test = 1.690 + (6 * (28672 * (2 * 1024 + 512) + 2048 * 1536 + 5242880) + 19 * (22 * 512 * (2 * 1024 + 512) + 2048 * 1536 + 22 * 256)) / 1e9
        assert b_test < 2.94, f"Over budget: {b_test}"
        print(f"[zt_iter53b SMOKE PASS] Dual-Subspace SVD factored CUR exactness + budget ({b_test:.3f}B < 2.94B) verified!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    G_sys_40: Optional[List[torch.Tensor]] = None
    if GSYS_44A_CACHE.exists():
        G_sys_40 = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]
        print(f"  [G_sys] Loaded cached 40L Floor-39 sensitivity ({len(G_sys_40)} layers)", flush=True)

    # Proven `52A` `0`-dreaming `S9` stream (`u_len=4, a_len=28` — preserves assistant-mode OS!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    dec_pos = int(dec_s9)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Compute exact intrinsic median scale `sc_050[L]` & `sc_065[L]` for ALL `L = 0..24` ONCE (~15s!):
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_050, sc_065 = [1.0] * R, [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys5 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
        ys6 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_050[L] = min(10.0, max(0.5, float(torch.median(yn / ys5.norm(dim=-1).clamp_min(1e-6)).item())))
        sc_065[L] = min(10.0, max(0.5, float(torch.median(yn / ys6.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys5, ys6
    del m_s9_t8
    z_25_39 = set(range(25, 40))

    # =========================================================================
    # PART 1 (40s): EXACT `Soft-Start` ORACLE SWEEP (`L_soft = 0..6`) + `OraEarly + CUR-Only K16/K24` SOCRATIC!
    # =========================================================================
    print("\n=== [PART 1: `Soft-Start` ORACLE SWEEP (`L_soft = 0..6`, `L25–39 = ZERO`) + `OraEarly + CUR` SOCRATIC] ===", flush=True)
    p1_oracle: Dict[str, Any] = {}
    zero_15 = [_make_zero_op(D, dev) for _ in range(15)]

    for L_soft, Tv_early in [(6, 0.65), (4, 0.50), (4, 0.65), (3, 0.50), (3, 0.65), (2, 0.50), (1, 0.50), (0, 0.50), (0, 0.65)]:
        Tl = [-1.0 if L < L_soft else (Tv_early if L < 6 else 0.65) for L in range(R)]
        mcl = [0.0 if L < L_soft else 1.28 for L in range(R)]
        scl = [1.0 if L < L_soft else (sc_050[L] if (L < 6 and Tv_early == 0.50) else sc_065[L]) for L in range(R)]
        ops_o: List[Optional[Dict[str, Any]]] = [None] * 25 + zero_15
        ev_o = eval_40L_factored(engine, ops_o, Tl, mcl, scl, probes, ids_p, am_p, lp_list, run_socratic=False)
        ov, tr = ev_o["probes"]["overall_reasoning"], ev_o["probes"]["trivia_trap"]
        tag = f"SoftStart_L{L_soft:02d}_T{int(100*Tv_early)}"
        p1_oracle[tag] = ev_o["probes"]
        print(f"  [{tag:<22}] ch={100*ov['choice_acc']:5.1f}% t1={100*ov['top1_acc']:5.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:4.1f}%", flush=True)

    # Capture standard `L00–05 Top-8, L06–24 Soft 0.65` Oracle states for Part 2 X-ray + `OraEarly+CUR` Socratic check!
    T_base = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_base = [0.0 if L < 6 else 1.28 for L in range(R)]
    sc_base = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    m_s9_base = capture_oracle_s_traj(engine, ids_s9, T_base, mc_base, sc_base, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif T_base[L] < 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_base[L], mc_base[L], sc_base[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 2 (40s): PURE-GEOMETRY DUAL-SUBSPACE SVD `(P_in, P_out)` X-RAY (`L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 2: DUAL-SUBSPACE SVD `(P_in, P_out)` + `G_sys`-CUR X-RAY (`L03, L05, L09, L15, L21`)] ===", flush=True)
    p2_xray: Dict[str, Any] = {}
    for L in (3, 5, 9, 15, 21):
        Tv, mc, sc = T_base[L], mc_base[L], sc_base[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_true_top8_chunks(chunks_L, x_b, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_true_top8_chunks(chunks_L, x_d, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)
        X_cal = m_s9_base[L][:, 1:, :].to(dev).float().reshape(-1, D)
        Gs_L = G_sys_40[L] if G_sys_40 is not None else None

        def _ev(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_factored_op(x_b, p_b, op_l), eval_factored_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}

        row: Dict[str, Any] = {}
        if L < 6:
            op_raw = build_total_energy_ind_silu_op(chunks_L, m_s9_base[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=28672, keep_vor_stein=True)
            row["Raw_Tot28K"] = _ev(op_raw)
            row["Obl_1024_512_Gsys"] = _ev(factor_op_dual_subspace(op_raw, X_cal, Gs_L, 1024, 512, "oblique", "gsys"))
            row["Obl_1024_512_Euc"] = _ev(factor_op_dual_subspace(op_raw, X_cal, None, 1024, 512, "oblique", "euclid"))
            row["Ort_1024_512_Euc"] = _ev(factor_op_dual_subspace(op_raw, X_cal, None, 1024, 512, "ortho_x", "euclid"))
            row["Obl_768_384_Euc"] = _ev(factor_op_dual_subspace(op_raw, X_cal, None, 768, 384, "oblique", "euclid"))
            row["FullIn_512_Euc"] = _ev(factor_op_dual_subspace(op_raw, X_cal, None, 2048, 512, "full", "euclid"))
            # Also check `Soft T=0.50` CUR-Only K=24 on `L03, L05`!
            op_s50 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, 0.50, 1.28, sc_050[L], K_exp=24, G_sys_L=None)
            p_b5, p_d5 = router_probs_any(x_b, rw_f, 0.50), router_probs_any(x_d, rw_f, 0.50)
            yt_b5 = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", 0.50, 1.28, sc_050[L])
            yt_d5 = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", 0.50, 1.28, sc_050[L])
            yp_b5, yp_d5 = eval_factored_op(x_b, p_b5, op_s50), eval_factored_op(x_d, p_d5, op_s50)
            rb5, rmb5 = _r2(yt_b5, yp_b5)
            rd5, _ = _r2(yt_d5, yp_d5)
            row["Soft50_CUR24_Raw"] = {"B_unc": rb5, "B_cent": _cent_r2(yt_b5, yp_b5), "B_rms": rmb5, "D": rd5}
        else:
            op_euc24 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, Tv, mc, sc, K_exp=24, G_sys_L=None)
            op_gs24 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, Tv, mc, sc, K_exp=24, G_sys_L=Gs_L)
            row["CUR24_Euc_Raw"] = _ev(op_euc24)
            row["CUR24_Gsys_Raw"] = _ev(op_gs24)
            row["CUR24_Obl_1024_512_Euc"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, None, 1024, 512, "oblique", "euclid"))
            row["CUR24_Obl_1024_512_Gsys"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, Gs_L, 1024, 512, "oblique", "gsys"))
            row["CUR24_Ort_1024_512_Euc"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, None, 1024, 512, "ortho_x", "euclid"))
            row["CUR24_Obl_768_384_Euc"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, None, 768, 384, "oblique", "euclid"))
            row["CUR24_Obl_1280_512_Euc"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, None, 1280, 512, "oblique", "euclid"))
            row["CUR24_FullIn_512_Euc"] = _ev(factor_op_dual_subspace(op_euc24, X_cal, None, 2048, 512, "full", "euclid"))
        p2_xray[f"L{L:02d}"] = row
        print(f"  L{L:02d}:", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<26} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L
    torch.cuda.empty_cache()

    # Auto-pick the cleanest Dual-Subspace mode (`oblique` vs `ortho_x` and `euclid` vs `gsys`) strictly by mean `L09,L15,L21` `B_cent` retention!
    def _mean_bc(key: str) -> float:
        return sum(p2_xray[f"L{L:02d}"][key]["B_cent"] for L in (9, 15, 21)) / 3.0

    best_in_mode = "oblique" if _mean_bc("CUR24_Obl_1024_512_Euc") >= _mean_bc("CUR24_Ort_1024_512_Euc") else "ortho_x"
    best_out_mode = "gsys" if _mean_bc("CUR24_Obl_1024_512_Gsys") > _mean_bc("CUR24_Obl_1024_512_Euc") else "euclid"
    best_cur_gsys = _mean_bc("CUR24_Gsys_Raw") > _mean_bc("CUR24_Euc_Raw")
    print(f"\n  [Auto-Selected Dual-Subspace Winner] mode_in={best_in_mode}, mode_out={best_out_mode}, cur_gsys={best_cur_gsys}", flush=True)

    # =========================================================================
    # PART 3 (3m): BUILD & LIVE-INTERVIEW `< 2.94B` DUAL-SUBSPACE PURE-GEOMETRY CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 3: `< 2.94B` DUAL-SUBSPACE `CUR-Only` + `Soft-Start` `FULL_40L` + LIVE SOCRATIC] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [_to_cpu(op) for op in zero_15]

    # Step 3A: Build `L06..24` `CUR-Only` (`K=24` raw + factored `(1024,512)` & `(768,384)`, plus `K=32` factored `(768,384)`!)
    # AND test `OraEarly + CUR24_Raw` & `OraEarly + CUR24_Factored` live Socratic FIRST so we see exact Socratic quality!
    mid_k24_raw: List[Dict[str, Any]] = []
    mid_k24_f1024: List[Dict[str, Any]] = []
    mid_k32_f768: List[Dict[str, Any]] = []
    mid_k20_f1024: List[Dict[str, Any]] = []
    for L in range(6, 25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        X_cal = m_s9_base[L][:, 1:, :].to(dev).float().reshape(-1, D)
        Gs_L = G_sys_40[L] if (G_sys_40 is not None and (best_cur_gsys or best_out_mode == "gsys")) else None
        o24 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, T_base[L], mc_base[L], sc_base[L], K_exp=24, G_sys_L=Gs_L if best_cur_gsys else None)
        o32 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, T_base[L], mc_base[L], sc_base[L], K_exp=32, G_sys_L=Gs_L if best_cur_gsys else None)
        o20 = build_gsys_cur_only_op(chunks_L, m_s9_base[L], rw_f, T_base[L], mc_base[L], sc_base[L], K_exp=20, G_sys_L=Gs_L if best_cur_gsys else None)
        mid_k24_raw.append(_to_cpu(o24))
        mid_k24_f1024.append(_to_cpu(factor_op_dual_subspace(o24, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
        mid_k32_f768.append(_to_cpu(factor_op_dual_subspace(o32, X_cal, Gs_L, 768, 384, best_in_mode, best_out_mode)))
        mid_k20_f1024.append(_to_cpu(factor_op_dual_subspace(o20, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
        del o24, o32, o20, chunks_L
    torch.cuda.empty_cache()

    # Check LIVE SOCRATIC on `OraEarly + CUR24_Raw` vs `OraEarly + CUR24_Factored(1024,512)` vs `OraEarly + CUR32_Factored(768,384)`!
    p3_diag: Dict[str, Any] = {}
    for dname, mid_d in (
        ("OraEarly + CUR24_Raw_EnC", apply_energy_conservation(mid_k24_raw, 0.5, 1.15)),
        ("OraEarly + CUR24_Fac1024_512_EnC", apply_energy_conservation(mid_k24_f1024, 0.5, 1.15)),
        ("OraEarly + CUR32_Fac768_384_EnC", apply_energy_conservation(mid_k32_f768, 0.5, 1.15)),
    ):
        ops_g: List[Optional[Dict[str, Any]]] = [None] * 6 + [_to_gpu(o) for o in mid_d] + [_to_gpu(o) for o in zero_15_cpu]
        ev_d = eval_40L_factored(engine, ops_g, T_base, mc_base, sc_base, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev_d["probes"]["overall_reasoning"], ev_d["probes"]["trivia_trap"]
        p3_diag[dname] = ev_d
        print(f"\n  [DIAG {dname}] ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% | traj={ev_d['traj']}", flush=True)
        for sk, sv in ev_d["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)

    # Step 3B: Build Factored `L00–05` Early Banks (`TotEn 32K/40K` factored `(1024,512)` & `(768,384)`!)
    early_32k_f1024: List[Dict[str, Any]] = []
    early_40k_f768: List[Dict[str, Any]] = []
    early_28k_f1024: List[Dict[str, Any]] = []
    for L in range(6):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        X_cal = m_s9_base[L][:, 1:, :].to(dev).float().reshape(-1, D)
        Gs_L = G_sys_40[L] if (G_sys_40 is not None and best_out_mode == "gsys") else None
        o28 = build_total_energy_ind_silu_op(chunks_L, m_s9_base[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=28672, keep_vor_stein=True)
        o32 = build_total_energy_ind_silu_op(chunks_L, m_s9_base[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=32768, keep_vor_stein=True)
        o40 = build_total_energy_ind_silu_op(chunks_L, m_s9_base[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=40960, keep_vor_stein=True)
        early_28k_f1024.append(_to_cpu(factor_op_dual_subspace(o28, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
        early_32k_f1024.append(_to_cpu(factor_op_dual_subspace(o32, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
        early_40k_f768.append(_to_cpu(factor_op_dual_subspace(o40, X_cal, Gs_L, 768, 384, best_in_mode, best_out_mode)))
        del o28, o32, o40, chunks_L
    torch.cuda.empty_cache()

    # Step 3C: Also build the BEST `Soft-Start` (`L_soft < 6` if Oracle >= 61.1% t1!) full-40L candidate using `CUR-Only` on `L_soft..24`!
    best_soft_L = 6
    best_soft_T = 0.50
    for L_s in (0, 1, 2, 3, 4):
        for Tv_s in (0.50, 0.65):
            k_tag = f"SoftStart_L{L_s:02d}_T{int(100*Tv_s)}"
            if k_tag in p1_oracle and p1_oracle[k_tag]["overall_reasoning"]["top1_acc"] >= 0.61:
                best_soft_L = L_s
                best_soft_T = Tv_s
                break
        if best_soft_L < 6:
            break

    soft_candidates: List[Tuple[str, List[Dict[str, Any]], List[float], List[float], List[float]]] = []
    if best_soft_L < 6:
        print(f"\n  [Soft-Start WIN!] Oracle held >=61% at L_soft=L{best_soft_L:02d} (T={best_soft_T}) — forging ALL-CUR Soft-Start candidate!", flush=True)
        Tl_s = [-1.0 if L < best_soft_L else (best_soft_T if L < 6 else 0.65) for L in range(R)]
        mcl_s = [0.0 if L < best_soft_L else 1.28 for L in range(R)]
        scl_s = [1.0 if L < best_soft_L else (sc_050[L] if (L < 6 and best_soft_T == 0.50) else sc_065[L]) for L in range(R)]
        m_s9_soft = capture_oracle_s_traj(engine, ids_s9, Tl_s, mcl_s, scl_s, zero_set=z_25_39, max_L=25)
        ops_soft_f1024: List[Dict[str, Any]] = []
        ops_soft_f768: List[Dict[str, Any]] = []
        for L in range(25):
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            X_cal = m_s9_soft[L][:, 1:, :].to(dev).float().reshape(-1, D)
            Gs_L = G_sys_40[L] if (G_sys_40 is not None and (best_cur_gsys or best_out_mode == "gsys")) else None
            if L < best_soft_L:
                o_e = build_total_energy_ind_silu_op(chunks_L, m_s9_soft[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=40960, keep_vor_stein=True)
                ops_soft_f1024.append(_to_cpu(factor_op_dual_subspace(o_e, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
                ops_soft_f768.append(_to_cpu(factor_op_dual_subspace(o_e, X_cal, Gs_L, 768, 384, best_in_mode, best_out_mode)))
                del o_e
            else:
                k_a = 32 if L < 6 else 24
                k_b = 40 if L < 6 else 32
                oa = build_gsys_cur_only_op(chunks_L, m_s9_soft[L], rw_f, Tl_s[L], mcl_s[L], scl_s[L], K_exp=k_a, G_sys_L=Gs_L if best_cur_gsys else None)
                ob = build_gsys_cur_only_op(chunks_L, m_s9_soft[L], rw_f, Tl_s[L], mcl_s[L], scl_s[L], K_exp=k_b, G_sys_L=Gs_L if best_cur_gsys else None)
                ops_soft_f1024.append(_to_cpu(factor_op_dual_subspace(oa, X_cal, Gs_L, 1024, 512, best_in_mode, best_out_mode)))
                ops_soft_f768.append(_to_cpu(factor_op_dual_subspace(ob, X_cal, Gs_L, 768, 384, best_in_mode, best_out_mode)))
                del oa, ob
            del chunks_L
        del m_s9_soft
        torch.cuda.empty_cache()
        soft_candidates.append((f"S4_SoftL{best_soft_L:02d}_Fac1024_512_EnC", apply_energy_conservation(ops_soft_f1024, 0.5, 1.15) + zero_15_cpu, Tl_s, mcl_s, scl_s))
        soft_candidates.append((f"S5_SoftL{best_soft_L:02d}_Fac768_384_EnC", apply_energy_conservation(ops_soft_f768, 0.5, 1.15) + zero_15_cpu, Tl_s, mcl_s, scl_s))

    candidates: List[Tuple[str, List[Dict[str, Any]], List[float], List[float], List[float]]] = [
        ("S1_Tot28K_F1024 + CUR20_F1024_EnC", apply_energy_conservation(early_28k_f1024, 0.5, 1.18) + apply_energy_conservation(mid_k20_f1024, 0.5, 1.15) + zero_15_cpu, T_base, mc_base, sc_base),
        ("S2_Tot32K_F1024 + CUR24_F1024_EnC", apply_energy_conservation(early_32k_f1024, 0.5, 1.18) + apply_energy_conservation(mid_k24_f1024, 0.5, 1.15) + zero_15_cpu, T_base, mc_base, sc_base),
        ("S3_Tot40K_F768  + CUR32_F768_EnC", apply_energy_conservation(early_40k_f768, 0.5, 1.18) + apply_energy_conservation(mid_k32_f768, 0.5, 1.15) + zero_15_cpu, T_base, mc_base, sc_base),
    ] + soft_candidates

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_base
    verified_saved = False

    for cname, ops_c, Tl_c, mcl_c, scl_c in candidates:
        est_B = est_params_B_factored(ops_c, D=D, base_B=1.690)
        ops_g: List[Optional[Dict[str, Any]]] = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_factored(engine, ops_g, Tl_c, mcl_c, scl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev['traj']}",
            flush=True,
        )
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        k_sc = (ov["top1_acc"], ov["mean_margin"])
        if est_B <= 2.94 and k_sc > best_key:
            best_key = k_sc
            best_name = cname
            best_ops = ops_c
            best_T = Tl_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_53B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_53B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_53B_CACHE))

    out = {
        "phase": "zt_iter53b_soft_start_and_dual_subspace_cur_2p9B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_in_mode": best_in_mode,
        "best_out_mode": best_out_mode,
        "best_cur_gsys": best_cur_gsys,
        "best_soft_L": best_soft_L,
        "best_soft_T": best_soft_T,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_oracle": p1_oracle,
        "p2_xray": p2_xray,
        "p3_diag": p3_diag,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter53b_soft_start_and_dual_subspace_cur_2p9B.json")
    print(f"\n[DONE] ZT-Iter 53B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
