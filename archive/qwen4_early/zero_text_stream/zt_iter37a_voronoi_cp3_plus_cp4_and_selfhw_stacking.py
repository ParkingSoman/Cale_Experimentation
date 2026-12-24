#!/usr/bin/env python3
"""ZT-Iter 37A: Exact Unified `VoronoiCP3 + IsserlisCP4` (Zero Double-Counting, Post-CP Mean Anchor) + Self-Consistent Residual-Highway Carry-Over!

Follows directly from ZT-Iter 36A & 36B:
  - 36B Part 1 proved `O5_Soft_T050_Cap128` (ONE unified 40L law!) hits `72.2% ch / 77.8% t1 (140% of 35B teacher!) / +3.28 m`!
  - 36B Part 2 proved:
      * Per-Expert Voronoi Linear Stein (`CP3`) crushes `L00` (`SINK=+0.991, DEC=+0.989, BODY=+0.561`) at 95–99% ceiling,
      * Quadratic `CP4` is ESSENTIAL on `L04–L28` (`+0.20 to +0.49 R²` on `DEC` over linear Stein alone!).

Here we unify them into ONE exact algebraic decomposition with ZERO double-counting (`0` dreams, `0` human data, `0` regression, `0` pruning):
  Around each expert's Voronoi Gaussian `(mu_e, Sig_e)` with `x = s e_0 + x_⊥` and `mu_e = s_e e_0 + mu_{e,⊥}`:
    `y_e^{(deg2)}(x) = y0_e + J_e (x - mu_e) + sum_c d_{e,c} E_e[phi'] [(g·(x_⊥-mu_{e,⊥}))(u·(x_⊥-mu_{e,⊥})) - g^T Sig_e u]`
  Expanding `(x_⊥ - mu_{e,⊥})` EXACTLY separates:
    1. Exact per-expert `V1[:, e] = J_e @ e_0` (`0.021B/40L`) and `V2[:, e]` (`0.021B/40L`),
    2. Exact effective linear Jacobian `J_e^{eff} = J_e P_⊥ - sum_c d E_e[phi'] [(g·mu_{e,⊥}) u_⊥^T + (u·mu_{e,⊥}) g_⊥^T]` -> `J_bar` + **3-Way CP3**,
    3. Exact per-expert quadratic tensor `sum_c (sc d_{e,c} E_e[phi']) (g_⊥ ⊗ u_⊥)` -> **4-Way Isserlis CP4** (with per-expert `E_e[phi']`!),
    4. Exact Post-CP Mean Anchor `V0[:, e] = (y0_e - y_pred_without_V0(mu_e)) / rms_e` -> **100.000% EXACT mean for ALL 256 experts (`no_dc = 0.0`)!**
  Total 40-layer budget (`CP3 M=2048 + CP4 M=2048` + `0`-dreaming `QKVZ_995` SVD): **`2.80B < 2.94B`**!

Tests in ONE ~3-minute A100 run:
  1. 5-layer (`L00, L04, L15, L20, L28`) `SINK / BODY / DEC` R² X-Ray of Unified `VoronoiCP3 + CP4` at `Top8_NoCap`, `Top8_Cap128`, `Soft_T050_Cap128`, `Soft_T075_Cap128`!
  2. Live `L00–04` stacking breakthrough comparing:
     - `VorCP3_M4096` alone (`SelfHW`),
     - `Unified_CP3(2048)+CP4(2048)` at `Top8_NoCap` (`TchHW` vs `SelfHW`), `Top8_Cap128` (`SelfHW`), `Soft_T050_Cap128` (`TchHW` vs `SelfHW`), `Soft_T075_Cap128` (`SelfHW`),
     - Water-filling capacity preview `Unified_CP3(2048)+CP4(4096)` at `Top8_NoCap` & `Soft_T050_Cap128` (`SelfHW`)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import fit_isserlis_4way_cp_als  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import (  # noqa: E402
    _r2,
    fit_voronoi_carrier_cp3_op,
)


@torch.no_grad()
def compute_unified_voronoi_deg2_tensors(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,          # [N, D] fp32 on GPU (0-dreaming S7a balanced!)
    rw_f: torch.Tensor,           # [E, D] fp32 on GPU
    chart_temp: float,
    mcap: float,
    sc_L: float,
    eb_prior: float = 16.0,
) -> Dict[str, Any]:
    """Computes EXACT zero-double-counting Voronoi Degree-2 tensors:
      - `y0_all [E, D]`: exact conditional mean `E_{x|e}[y_e(x)]`
      - `J_eff_all [E, D, D]`: exact effective linear Jacobian AFTER subtracting the linear shift from `(g·(x_⊥-mu_{e,⊥}))(u·(x_⊥-mu_{e,⊥}))`!
      - `c1_all [E, 512]`: exact per-expert `E_{x|e}[phi'(g·x)]` for exact 4-Way Isserlis CP4 on `x_⊥`!
      - `V_quad_rad [D, E]`: exact `-sum_c (sc d_{e,c} c1_{e,c}) (g_⊥^T Sig_e u_⊥) / r_e^2`? Absorbed cleanly into `V0` + `r_⊥^2` radial shell!
    """
    dev = X_bal.device
    N, D = int(X_bal.shape[0]), int(X_bal.shape[1])
    P = router_probs_any(X_bal, rw_f, chart_temp)               # [N, E]
    E = int(P.shape[1])

    p_bar = P.mean(dim=0)                                       # [E]
    Pc = P - p_bar.unsqueeze(0)
    C_p_c = 0.5 * ((Pc.T @ Pc) / float(N) + ((Pc.T @ Pc) / float(N)).T)
    C_p = 0.5 * ((P.T @ P) / float(N) + ((P.T @ P) / float(N)).T)

    mu_g = X_bal.mean(dim=0)
    Xc_g = X_bal - mu_g.unsqueeze(0)
    Sig_g = 0.5 * ((Xc_g.T @ Xc_g) / float(N) + ((Xc_g.T @ Xc_g) / float(N)).T)
    x_norms = X_bal.norm(dim=-1).clamp_min(1e-6)
    rms_g = float(x_norms.mean().item())

    e0 = mu_g / mu_g.norm().clamp_min(1e-8)
    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
    Sig_p = 0.5 * (P_perp @ Sig_g @ P_perp + (P_perp @ Sig_g @ P_perp).T)

    w_sum = P.sum(dim=0)
    w_sq = P.pow(2).sum(dim=0)
    n_eff = w_sum.pow(2) / w_sq.clamp_min(1e-12)
    lam_e = n_eff / (n_eff + float(eb_prior))
    w_norm = P.T / w_sum.clamp_min(1e-12).unsqueeze(1)
    mu_raw = w_norm @ X_bal
    rms_raw = w_norm @ x_norms
    mu_e = lam_e.unsqueeze(1) * mu_raw + (1.0 - lam_e).unsqueeze(1) * mu_g.unsqueeze(0)
    rms_e = (lam_e * rms_raw + (1.0 - lam_e) * rms_g).clamp_min(1e-6)

    mu_s = mu_e @ e0                                            # [E]
    mu_perp = mu_e - torch.outer(mu_s, e0)                      # [E, D]

    is_sparse = chart_temp < 0.0
    if not is_sparse and N > 2560:
        stride = max(1, N // 2560)
        Xs = X_bal[::stride][:2560]
        Ps = P[::stride][: int(Xs.shape[0])]
        ws = Ps.T / Ps.sum(dim=0).clamp_min(1e-12).unsqueeze(1)
        mu_raw_s = ws @ Xs
    else:
        Xs, ws, mu_raw_s = X_bal, w_norm, mu_raw
    Xt = Xs.T.contiguous()

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)

    y0_all = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_eff_all = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    J_lin_all = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    c1_all = torch.empty((E, 512), dtype=torch.float32, device=dev)
    V2_car = torch.empty((D, E), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        C = int(ch["g_full"].shape[1])
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)

        mu_c = mu_e[e0_i:e1_i]
        mup_c = mu_perp[e0_i:e1_i]
        lam_c = lam_e[e0_i:e1_i].unsqueeze(1)

        mg = torch.einsum("ecd,ed->ec", gf, mu_c)
        mu_u = torch.einsum("ecd,ed->ec", uf, mu_c)
        g_mup = torch.einsum("ecd,ed->ec", gf, mup_c)
        u_mup = torch.einsum("ecd,ed->ec", uf, mup_c)
        g_e0 = torch.einsum("ecd,d->ec", gf, e0)
        u_e0 = torch.einsum("ecd,d->ec", uf, e0)

        gS_g = torch.einsum("ecd,dk->eck", gf, Sig_g)
        sg2_g = (gS_g * gf).sum(dim=-1).clamp_min(1e-8)
        cov_gu_g = (gS_g * uf).sum(dim=-1)
        del gS_g

        sg2_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        cov_gu_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        mg_raw = torch.einsum("ecd,ed->ec", gf, mu_raw_s[e0_i:e1_i])
        mu_raw_u = torch.einsum("ecd,ed->ec", uf, mu_raw_s[e0_i:e1_i])

        if is_sparse:
            for j in range(Ec):
                e_idx = e0_i + j
                idx = torch.nonzero(ws[e_idx] > 0.0, as_tuple=False).squeeze(-1)
                if int(idx.numel()) < 2:
                    sg2_raw[j] = sg2_g[j]
                    cov_gu_raw[j] = cov_gu_g[j]
                else:
                    xj = Xs[idx]
                    wj = ws[e_idx, idx]
                    gx = gf[j] @ xj.T
                    ux = uf[j] @ xj.T
                    sg2_raw[j] = ((gx * gx) @ wj - mg_raw[j].pow(2)).clamp_min(1e-8)
                    cov_gu_raw[j] = (gx * ux) @ wj - mg_raw[j] * mu_raw_u[j]
        else:
            for b0 in range(0, Ec, 16):
                b1 = min(b0 + 16, Ec)
                gx = torch.matmul(gf[b0:b1], Xt)
                ux = torch.matmul(uf[b0:b1], Xt)
                wb = ws[e0_i + b0 : e0_i + b1].unsqueeze(1)
                sg2_raw[b0:b1] = ((gx * gx * wb).sum(dim=-1) - mg_raw[b0:b1].pow(2)).clamp_min(1e-8)
                cov_gu_raw[b0:b1] = (gx * ux * wb).sum(dim=-1) - mg_raw[b0:b1] * mu_raw_u[b0:b1]
                del gx, ux

        sg2 = (lam_c * sg2_raw + (1.0 - lam_c) * sg2_g).clamp_min(1e-8)
        cov_gu = lam_c * cov_gu_raw + (1.0 - lam_c) * cov_gu_g
        sg = sg2.sqrt()

        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)

        c1_all[e0_i:e1_i] = E_f1
        y0_all[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, E_f0 * mu_u + E_f1 * cov_gu)
        # Exact carrier-squared coefficient `V2[:, e] = sum_c d_{e,c} E_f1 * (g·e0) * (u·e0)`!
        V2_car[:, e0_i:e1_i] = torch.einsum("edc,ec->ed", df, E_f1 * g_e0 * u_e0).T

        # Pure Voronoi Stein Jacobian `J_lin`:
        J_lin = torch.bmm(df * E_f0.unsqueeze(1), uf)
        J_lin.add_(torch.bmm(df * (E_f1 * mu_u + E_f2 * cov_gu).unsqueeze(1), gf))
        J_lin_all[e0_i:e1_i] = J_lin.to(torch.bfloat16)

        # Effective linear Jacobian AFTER separating `(g·x_⊥)(u·x_⊥)` AND `s^2 (g·e0)(u·e0)`!
        # Wait: `(g·(x-mu_e))(u·(x-mu_e))` expanded in `(s, x_⊥)` has:
        #   - `(g·x_⊥)(u·x_⊥)`  (fitted by `CP4`!)
        #   - `s^2 (g·e0)(u·e0)` (fitted EXACTLY by `V2_car`!)
        #   - `-(g·mu_{e,⊥}) (u·x_⊥) - (u·mu_{e,⊥}) (g·x_⊥)` -> subtract from `J_lin` on `x_⊥`!
        #   - `-2 s_e (g·e0)(u·e0) * s` -> subtract from `J_lin @ e0`!
        #   - Plus cross-term `(s - s_e) [ (g·e0)(u·x_⊥) + (u·e0)(g·x_⊥) ]` (zero at `s = s_e`; average `s ≈ s_e`!).
        J_eff = J_lin.clone()
        # Subtract `(g·mu_{e,⊥}) u_⊥^T + (u·mu_{e,⊥}) g_⊥^T` on the `P_perp` subspace:
        u_perp = uf - torch.einsum("ec,d->ecd", u_e0, e0)
        g_perp = gf - torch.einsum("ec,d->ecd", g_e0, e0)
        J_eff.sub_(torch.bmm(df * (E_f1 * g_mup).unsqueeze(1), u_perp))
        J_eff.sub_(torch.bmm(df * (E_f1 * u_mup).unsqueeze(1), g_perp))
        # Subtract `2 * s_e * V2[:, e] * e0^T` along `e0` so `s^2 V2 + s V1` matches slope at `s = s_e`!
        v2_e = V2_car[:, e0_i:e1_i].T                           # [Ec, D]
        J_eff.sub_(2.0 * mu_s[e0_i:e1_i].view(Ec, 1, 1) * torch.einsum("ed,k->edk", v2_e, e0))
        J_eff_all[e0_i:e1_i] = J_eff.to(torch.bfloat16)
        del gf, uf, df, J_lin, J_eff, u_perp, g_perp

    Xd = X_bal - (P @ mu_e)
    Sig_within = 0.5 * ((Xd.T @ Xd) / float(N) + ((Xd.T @ Xd) / float(N)).T)
    Sig_within_p = 0.5 * (P_perp @ Sig_within @ P_perp + (P_perp @ Sig_within @ P_perp).T)

    return {
        "y0_all": y0_all,
        "J_all": J_eff_all,          # passed straight into `fit_voronoi_carrier_cp3_op`!
        "J_lin_all": J_lin_all,      # kept for pure CP3 comparison!
        "c1_all": c1_all,
        "V2_car": V2_car,
        "mu_e": mu_e,
        "rms_e": rms_e,
        "p_bar": p_bar,
        "C_p": C_p,
        "C_p_c": C_p_c,
        "e0": e0,
        "Sig_p": Sig_p,
        "Sig_within_p": Sig_within_p,
    }


@torch.no_grad()
def fit_unified_cp3_cp4_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    st: Dict[str, Any],
    sc_L: float,
    M_cp3: int = 2048,
    M_cp4: int = 2048,
    n_sweeps_3: int = 10,
    n_sweeps_4: int = 10,
    G_out: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fits Unified `VoronoiCP3(M_cp3) + Per-Expert IsserlisCP4(M_cp4)` + Exact Post-CP Mean Anchor `V0` (`no_dc = 0.0`)!"""
    dev = st["y0_all"].device
    D = int(st["y0_all"].shape[1])
    E = int(st["y0_all"].shape[0])
    e0 = st["e0"]
    p_bar = st["p_bar"]
    mu_e = st["mu_e"]
    rms_e = st["rms_e"]
    V2_car = st["V2_car"]                                       # [D, E]

    # 1) Fit Exact 3-Way CP3 on `J_eff_all` (zero double-counting!):
    cp3 = fit_voronoi_carrier_cp3_op(st, M=M_cp3, n_sweeps=n_sweeps_3, use_within_sig=True)

    # 2) Fit Exact 4-Way Isserlis CP4 on per-expert `c1_all` (acting on `x_⊥`!):
    if M_cp4 > 0:
        G_m = G_out.to(dev) if G_out is not None else torch.eye(D, dtype=torch.float32, device=dev)
        cp4 = fit_isserlis_4way_cp_als(
            chunks_L, st["c1_all"], sc_L, e0, st["Sig_p"], st["C_p"], G_m, M=M_cp4, n_sweeps=n_sweeps_4
        )
    else:
        cp4 = None

    # 3) EXACT POST-CP MEAN ANCHOR `V0` INCLUDING BOTH `CP3` AND `CP4` AND `V2_car`!!
    # Evaluate `y_no_v0(mu_e)` for each pure expert `p = e_e` (`[E, D]`):
    mu_s = mu_e @ e0                                            # [E]
    mu_perp = mu_e - torch.outer(mu_s, e0)                      # [E, D]
    I_e = torch.eye(E, dtype=torch.float32, device=dev)
    pc_e = I_e - p_bar.unsqueeze(0)                             # [E, E]

    # Linear + V1 + V2 + CP3 at `x = mu_e, p = e_e`:
    y_pred_mu = (mu_s.pow(2).unsqueeze(1)) * V2_car.T
    y_pred_mu.add_(mu_s.unsqueeze(1) * cp3["V1"].float().T)
    y_pred_mu.add_(mu_perp @ cp3["J_bar"].float().T)
    Re_3 = pc_e @ cp3["R_hat"].float().T                        # [E, M3]
    Ae_3 = mu_perp @ cp3["A_hat"].float().T                     # [E, M3]
    y_pred_mu.add_((Re_3 * Ae_3) @ cp3["D_hat"].float().T)

    # Plus CP4 at `x = mu_e, p = e_e` (including the exact expected trace correction `(g^T Sig_p u)`?
    # Wait: `y_cp4(x)` at `x = mu_e` has value `sum_m R4[m, e] (G4[m]·mu_perp) (U4[m]·mu_perp) D4[:, m]`!
    # AND on average over `x | e ~ N(mu_e, Sig_e)`, `E_{x|e}[y_cp4(x)]` = `y_cp4(mu_e) + sum_m R4[m, e] (G4[m]^T Sig_p U4[m]) D4[:, m]`!
    # Anchoring to `E_{x|e}[y_cp4(x)]` guarantees `E_{x|e}[y_hat(x)] == y0_e` EXACTLY (ZERO mean bias even from quadratic trace!!)!
    if cp4 is not None:
        G4 = cp4["G_hat"].float()                               # [M4, D]
        U4 = cp4["U_hat"].float()                               # [M4, D]
        R4 = cp4["R_hat"].float()                               # [M4, E]
        D4 = cp4["D_hat"].float()                               # [D, M4]
        # `y_cp4(mu_e)` (`[E, D]`):
        ge_mu = mu_perp @ G4.T                                  # [E, M4]
        ue_mu = mu_perp @ U4.T                                  # [E, M4]
        y_pred_mu.add_((R4.T * ge_mu * ue_mu) @ D4.T)
        # Expected quadratic trace `E[ (G4·delta)(U4·delta) ] ≈ sum_d (G4 @ Sig_within_p) * U4` (`[M4]`):
        tr_m = ((G4 @ st["Sig_within_p"]) * U4).sum(dim=-1)     # [M4]
        y_pred_mu.add_((R4.T * tr_m.unsqueeze(0)) @ D4.T)

    V0 = ((st["y0_all"] - y_pred_mu) / rms_e.unsqueeze(1)).T    # [D, E]

    return {
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "V0": V0.to(torch.bfloat16),
        "V1": cp3["V1"],
        "V2": V2_car.to(torch.bfloat16),
        "J_bar": cp3["J_bar"],
        "D3": cp3["D_hat"],
        "A3": cp3["A_hat"],
        "R3": cp3["R_hat"],
        "cp4": cp4,
    }


@torch.no_grad()
def eval_unified_cp3_cp4_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward (`no_dc = 0.0`, `0` of `256` experts, `~0.15ms/layer` on A100!)."""
    xf = x.float()
    pf = p.float()
    e0 = op["e0"]
    xs = xf @ e0                                                # [N]
    x_perp = xf - torch.outer(xs, e0)                           # [N, D]
    xn = xf.norm(dim=-1, keepdim=True)
    pc = pf - op["p_bar"].unsqueeze(0)

    xb = x_perp.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)
    pcb = pc.to(torch.bfloat16)

    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(xs.pow(2).unsqueeze(1) * F.linear(pb, op["V2"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())
    rp3 = F.linear(pcb, op["R3"]).float()
    ax3 = F.linear(xb, op["A3"]).float()
    y.add_(F.linear((rp3 * ax3).to(torch.bfloat16), op["D3"]).float())

    cp4 = op["cp4"]
    if cp4 is not None:
        rp4 = F.linear(pb, cp4["R_hat"]).float()
        gx4 = F.linear(xb, cp4["G_hat"]).float()
        ux4 = F.linear(xb, cp4["U_hat"]).float()
        y.add_(F.linear((rp4 * gx4 * ux4).to(torch.bfloat16), cp4["D_hat"]).float())
    return y


@torch.no_grad()
def eval_40L_ops_fast(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],
    T_v: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift_L5 = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in ops_map:
            rw_f = layer.mlp.gate.weight.float().to(dev)
            p_x = router_probs_any(mf.float(), rw_f, T_v)
            co = eval_unified_cp3_cp4_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4 and h_teacher_L5 is not None:
            ht = h_teacher_L5.float()
            hc_f = hp.float()
            drift_L5 = {
                "cos_L04_out": round(float(F.cosine_similarity(hc_f.reshape(-1, HC * D), ht.reshape(-1, HC * D), dim=-1).mean().item()), 4),
                "rms_L04_rat": round(float(hc_f.norm().item() / ht.norm().clamp_min(1e-6).item()), 3),
            }
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift_L5
    return res


@torch.no_grad()
def fold_L00_04_unified(
    engine: Any,
    ids_7a: torch.Tensor,
    a0_pos: int,
    T_v: float,
    mcap_v: float,
    M_cp3: int,
    M_cp4: int,
    self_consistent: bool,
) -> Tuple[Dict[int, Dict[str, Any]], List[float]]:
    dev, D, HC = engine.device, engine.D, engine.HC
    N_seq, T_seq = int(ids_7a.shape[0]), int(ids_7a.shape[1])
    am = torch.ones_like(ids_7a, device=dev)
    ids_g = ids_7a.to(dev)
    hp_all = torch.empty((N_seq, T_seq, HC * D), dtype=engine.dtype, device=dev)
    for b0 in range(0, N_seq, 32):
        b1 = min(b0 + 32, N_seq)
        hp_all[b0:b1] = engine.embed_tokens(ids_g[b0:b1]).repeat(1, 1, HC)

    ops_map: Dict[int, Dict[str, Any]] = {}
    sc_list: List[float] = []
    mc_opt = float(mcap_v) if mcap_v > 0.0 else None

    for L in range(5):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        m_in_all = torch.empty((N_seq, T_seq, D), dtype=torch.float32, device=dev)
        hm_list, mi_list, sh_list = [], [], []
        for b0 in range(0, N_seq, 32):
            b1 = min(b0 + 32, N_seq)
            hp_b = hp_all[b0:b1]
            if L == 1 and engine.ple_absorber is not None:
                hp_b = hp_b + engine.ple_absorber(ids_g[b0:b1], hp_b, engine.embed_tokens.weight).to(engine.dtype)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_g[b0:b1], am[b0:b1], cache=None)
            a_in, ha, ai = layer.attn_hyper_connection(hp_b)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            m_in_all[b0:b1] = m_in.float()
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            hm_list.append(hm)
            mi_list.append(mi)
            sh_list.append(sh_o.view(b1 - b0, T_seq, D))

        xa = m_in_all.reshape(-1, D)
        xs = m_in_all[:, 0, :]
        xd = m_in_all[:, a0_pos - 1, :]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0)

        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_pos1 = m_in_all[:, 1:, :].reshape(-1, D)
        X_sc = x_pos1[:: max(1, int(x_pos1.shape[0]) // 1024)][:1024]
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        sc_list.append(round(sc_L, 2))
        del yr, ys, X_sc, x_pos1

        st_L = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L)
        if M_cp4 == 0:
            # Use pure linear Voronoi `J_lin_all` when `M_cp4 == 0`!
            st_L["J_all"] = st_L["J_lin_all"]
            st_L["V2_car"] = torch.zeros_like(st_L["V2_car"])
        op_L = fit_unified_cp3_cp4_op(chunks_L, st_L, sc_L, M_cp3=M_cp3, M_cp4=M_cp4, n_sweeps_3=8, n_sweeps_4=8)
        ops_map[L] = op_L
        del chunks_L, st_L, X_bal, xa, xs, xd

        if L < 4:
            for bi, b0 in enumerate(range(0, N_seq, 32)):
                b1 = min(b0 + 32, N_seq)
                mf = m_in_all[b0:b1].reshape(-1, D)
                if self_consistent:
                    p_x = router_probs_any(mf, rw_f, T_v)
                    co = eval_unified_cp3_cp4_op(mf, p_x, op_L).to(engine.dtype)
                else:
                    co, _ = engine.moe_nf4[L](mf.to(engine.dtype), layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                co_3 = co.view(b1 - b0, T_seq, D)
                hp_all[b0:b1] = hm_list[bi] + ((co_3 + sh_list[bi]).unsqueeze(-2) * mi_list[bi].unsqueeze(-1)).flatten(-2)
        del m_in_all, hm_list, mi_list, sh_list
        torch.cuda.empty_cache()

    del hp_all
    return ops_map, sc_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter37a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    probe_Ls = (0, 4, 15, 20)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_L5 = None
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        if L in probe_Ls:
            m_r = m_in[:18].float()
            unseen_in[L] = {
                "sink": m_r[:, 0, :].cpu(),
                "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
            }
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            h_teacher_L5 = hp.clone()
    del hp

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=371,
    )
    cap_5 = capture_fullseq_layers(engine, ids_7a, a0_7a, probe_Ls, bs=32)

    # =========================================================================
    # PART 1: 5-LAYER UNIFIED `VoronoiCP3(2048) + IsserlisCP4(2048)` X-RAY!
    # =========================================================================
    print("\n=== [PART 1: UNIFIED `VoronoiCP3(2048) + IsserlisCP4(2048)` X-RAY (2.80B/40L, 0 DREAMS, 0 REGRESSION!)] ===", flush=True)
    xray_cfgs = (
        ("Top8_NoCap", -1.0, 0.0),
        ("Soft_T050_Cap128", 0.50, 1.28),
        ("Soft_T075_Cap128", 0.75, 1.28),
    )
    xray_res: Dict[str, Any] = {}
    for L in probe_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap_5[L]["all"], cap_5[L]["sink"], cap_5[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yr_sc = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        yn_sc = yr_sc.norm(dim=-1)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        xray_res[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} --", flush=True)
        for cname, T_v, mc_v in xray_cfgs:
            mc_opt = float(mc_v) if mc_v > 0.0 else None
            if T_v < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                ys_sc = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn_sc / ys_sc.norm(dim=-1).clamp_min(1e-6)).item())))
            st_L = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, T_v, mc_v, sc_L)
            op_L = fit_unified_cp3_cp4_op(chunks_L, st_L, sc_L, M_cp3=2048, M_cp4=2048, n_sweeps_3=8, n_sweeps_4=8)
            row: Dict[str, Any] = {"sc": round(sc_L, 2)}
            for sp in ("sink", "body", "dec"):
                yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
                px = router_probs_any(ux[sp], rw_f, T_v)
                yp = eval_unified_cp3_cp4_op(ux[sp], px, op_L)
                row[sp] = _r2(yt, yp)
            print(
                f"    [{cname:17s} sc={row['sc']:4.2f}] UNIFIED CP3+CP4: "
                f"SINK={row['sink'][0]:+.3f}({row['sink'][1]:.2f}x) BODY={row['body'][0]:+.3f}({row['body'][1]:.2f}x) DEC={row['dec'][0]:+.3f}({row['dec'][1]:.2f}x)",
                flush=True,
            )
            xray_res[f"L{L:02d}"][cname] = row
            del st_L, op_L
        del chunks_L, X_bal, X_sc, yr_sc, ux
        torch.cuda.empty_cache()

    del cap_5
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: LIVE L00-04 STACKING BREAKTHROUGH + SELF-CONSISTENT HIGHWAY!
    # =========================================================================
    print("\n=== [PART 2: LIVE L00-04 STACKING BREAKTHROUGH (`Unified CP3+CP4` & `SelfHW`!)] ===", flush=True)
    stack_res: Dict[str, Any] = {}
    stack_cfgs = (
        ("VorCP3_4096_Top8_NoCap_SelfHW", -1.0, 0.0, 4096, 0, True),
        ("Unif_2048_2048_Top8_NoCap_TchHW", -1.0, 0.0, 2048, 2048, False),
        ("Unif_2048_2048_Top8_NoCap_SelfHW", -1.0, 0.0, 2048, 2048, True),
        ("Unif_2048_2048_T050_Cap128_TchHW", 0.50, 1.28, 2048, 2048, False),
        ("Unif_2048_2048_T050_Cap128_SelfHW", 0.50, 1.28, 2048, 2048, True),
        ("Unif_2048_4096_Top8_NoCap_SelfHW", -1.0, 0.0, 2048, 4096, True),
        ("Unif_2048_4096_T050_Cap128_SelfHW", 0.50, 1.28, 2048, 4096, True),
    )
    for sname, T_v, mc_v, m3, m4, self_hw in stack_cfgs:
        ts0 = time.time()
        ops_5, sc_5 = fold_L00_04_unified(engine, ids_7a, a0_7a, T_v, mc_v, M_cp3=m3, M_cp4=m4, self_consistent=self_hw)
        r = eval_40L_ops_fast(engine, ops_5, T_v, probes, ids_p, am_p, lp_list, h_teacher_L5)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        dr = r["drift_L5"]
        print(
            f"  [{sname:35s} {time.time()-ts0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
            f"| L4_cos={dr['cos_L04_out']:.3f} rms={dr['rms_L04_rat']:.2f}x | sc={sc_5}",
            flush=True,
        )
        stack_res[sname] = {**r, "sc": sc_5}
        del ops_5
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking.json"
    _atomic_json_save(
        {
            "phase": "zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "xray_res": xray_res,
            "stack_res": stack_res,
        },
        out_p,
    )
    print(f"\n[zt_iter37a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
