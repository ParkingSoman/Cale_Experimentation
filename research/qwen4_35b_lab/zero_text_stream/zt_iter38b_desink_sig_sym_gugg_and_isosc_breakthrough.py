#!/usr/bin/env python3
"""ZT-Iter 38B: Fixing BOTH Nuclear `CP4` Bugs (De-Sinking `Sig_p/C_p` + Exact Symmetric `g⊗u + g⊗g`) Under `IsoSC_3.0` & `Top-8`!

Follows directly from ZT-Iter 38A's 3 breakthroughs + code audit of `fit_isserlis_4way_cp_als`:
  1. `L03` (which dropped to `0.23` in 37B) ACTUALLY HAS A **`97.6%` EXACT DEGREE-2 CEILING (`vorGUGG`)**!
  2. Why did `CP4` miss `L03` (`97.6% -> 23%`)? TWO NUCLEAR BUGS found in `zt_iter30` / `zt_iter37`:
     - **Bug #1 (SINK Hijack of `Sig_p`, `C_p`, and `topk` init!):** `X_bal` repeated `pos=0` SINK `6x`! Since `pos=0` SINK has
       `10x–30x` larger norm, it hijacked `~90%` of `Sig_p`, `C_p`, and `torch.topk(flat_en)`, dumping nearly ALL 2,048 atoms
       into 8 sink experts (`L03 SINK=0.999`!) while starving `BODY` (`0.230`)!
       FIX: Compute `(e0, Sig_p, Sig_within_p, C_p)` for `CP3`/`CP4` STRICTLY on `pos >= 1` (`BODY + DEC`, ZERO SINK hijack!)
       + balanced per-expert CP4 initialization (`per_e = M // 256`), while `V0` (with 1x SINK in `y0_e`) still anchors `pos=0` SINK!
     - **Bug #2 (Asymmetric Skew-Ghost Waste + Missing `g⊗g`!):** All 8 sweeps of `fit_isserlis_4way_cp_als` matched asymmetric `g⊗u`
       (wasting 50% of tensor norm on the invisible skew-symmetric ghost `0.5(g⊗u - u⊗g)`!) and dropped `0.5 c2 (u·μ_e) (g⊗g)`
       (`+7.7%` on L20, `+13.3%` on L28, `+2.7%` on L03!).
       FIX: Optimize `CP4` directly against the exact symmetric tensor `T_sym = 0.5 c1 (g⊗u + u⊗g) + 0.5 c2 (u·μ_e) (g⊗g)` (`0.000B` extra params!).
  3. **Scale-Invariant Unified 40L Law (`IsoSC_3.0_Cap128`):** `38A` proved `sc_L(T_L) = 3.0` (`T=[0.35, 0.49, 0.61]`) scores
     **`66.7% ch / 66.7% t1 / +4.50 m` (120% teacher, 2x margin!)** across all 40L without overheating `L00` (`sc=3.0` vs `5.03`)!

Tests in ONE ~4-minute A100 run (`0` dreams, `0` human data, `0` regression, `0` pruning, `0` band splits!):
  - Part 1: 6-Layer (`L00, L03, L04, L15, L20, L28`) X-Ray comparing Old vs **De-Sunk + SymGUGG (`SymGU 2048` vs `SymV2 3072`)**!
  - Part 2: Live `L00–04` Stacking Breakthrough under **`Top8_NoCap`**, **`IsoSC_2.5_Cap128`**, AND **`IsoSC_3.0_Cap128`**!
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
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import fit_voronoi_carrier_cp3_G  # noqa: E402


@torch.no_grad()
def compute_desunk_voronoi_gugg_tensors(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_pos1: torch.Tensor,         # [N1, D] fp32 strictly `pos >= 1` (`BODY + DEC`, ZERO SINK hijack!)
    X_sink: torch.Tensor,         # [Ns, D] fp32 `pos == 0` SINK (included 1x ONLY in per-expert `y0/mu` anchor!)
    rw_f: torch.Tensor,
    chart_temp: float,
    mcap: float,
    sc_L: float,
    eb_prior: float = 16.0,
) -> Dict[str, Any]:
    """De-Sunk Per-Expert Voronoi Degree-2 (`g⊗u + g⊗g`):
      - Global carrier `e0`, `Sig_p`, `Sig_within_p`, `C_p`, `C_p_c` are computed STRICTLY on `X_pos1` (`pos >= 1`, ZERO SINK hijack!).
      - Per-expert `(mu_e, rms_e, y0_e, J_eff_e, c1_e, c2u_e)` include `X_sink` at natural `1x` weight so `V0` anchors SINK at 99%!
      - Includes EXACT `g ⊗ g` SiLU self-curvature `c2u_all = 0.5 * E_e[phi''] * (u · mu_e)` AND subtracts its linear shift `2 c2u (g·mu_{e,⊥}) g_⊥^T` from `J_eff`!
    """
    dev = X_pos1.device
    N1, D = int(X_pos1.shape[0]), int(X_pos1.shape[1])
    P1 = router_probs_any(X_pos1, rw_f, chart_temp)             # [N1, E]
    E = int(P1.shape[1])

    # Strictly `pos >= 1` geometry for CP3/CP4 (ZERO `pos=0` SINK norm explosion!)
    p_bar = P1.mean(dim=0)
    Pc1 = P1 - p_bar.unsqueeze(0)
    C_p_c = 0.5 * ((Pc1.T @ Pc1) / float(N1) + ((Pc1.T @ Pc1) / float(N1)).T)
    C_p = 0.5 * ((P1.T @ P1) / float(N1) + ((P1.T @ P1) / float(N1)).T)

    mu_g = X_pos1.mean(dim=0)
    Xc1 = X_pos1 - mu_g.unsqueeze(0)
    Sig_g = 0.5 * ((Xc1.T @ Xc1) / float(N1) + ((Xc1.T @ Xc1) / float(N1)).T)
    rms_g = float(X_pos1.norm(dim=-1).clamp_min(1e-6).mean().item())

    e0 = mu_g / mu_g.norm().clamp_min(1e-8)
    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
    Sig_p = 0.5 * (P_perp @ Sig_g @ P_perp + (P_perp @ Sig_g @ P_perp).T)

    # Full `X_all = cat([X_pos1, X_sink])` (natural 1x sink, NOT 6x!) for per-expert `(mu_e, rms_e, y0_e)`!
    X_all = torch.cat([X_pos1, X_sink], dim=0)
    P_all = router_probs_any(X_all, rw_f, chart_temp)
    N_all = int(X_all.shape[0])
    x_norms = X_all.norm(dim=-1).clamp_min(1e-6)

    w_sum = P_all.sum(dim=0)
    n_eff = w_sum.pow(2) / P_all.pow(2).sum(dim=0).clamp_min(1e-12)
    lam_e = n_eff / (n_eff + float(eb_prior))
    w_norm = P_all.T / w_sum.clamp_min(1e-12).unsqueeze(1)
    mu_raw = w_norm @ X_all
    rms_raw = w_norm @ x_norms
    mu_e = lam_e.unsqueeze(1) * mu_raw + (1.0 - lam_e).unsqueeze(1) * mu_g.unsqueeze(0)
    rms_e = (lam_e * rms_raw + (1.0 - lam_e) * rms_g).clamp_min(1e-6)

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)

    is_sparse = chart_temp < 0.0
    if not is_sparse and N_all > 2560:
        stride = max(1, N_all // 2560)
        Xs = X_all[::stride][:2560]
        Ps = P_all[::stride][: int(Xs.shape[0])]
        ws = Ps.T / Ps.sum(dim=0).clamp_min(1e-12).unsqueeze(1)
        mu_raw_s = ws @ Xs
    else:
        Xs, ws, mu_raw_s = X_all, w_norm, mu_raw
    Xt = Xs.T.contiguous()

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)

    y0_all = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_eff_all = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    c1_all = torch.empty((E, 512), dtype=torch.float32, device=dev)
    c2u_all = torch.empty((E, 512), dtype=torch.float32, device=dev)
    V2_car = torch.empty((D, E), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec, C = e1_i - e0_i, int(ch["g_full"].shape[1])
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
                ei = e0_i + j
                idx = torch.nonzero(ws[ei] > 0.0, as_tuple=False).squeeze(-1)
                if int(idx.numel()) < 2:
                    sg2_raw[j], cov_gu_raw[j] = sg2_g[j], cov_gu_g[j]
                else:
                    xj, wj = Xs[idx], ws[ei, idx]
                    gx, ux_j = gf[j] @ xj.T, uf[j] @ xj.T
                    sg2_raw[j] = ((gx * gx) @ wj - mg_raw[j].pow(2)).clamp_min(1e-8)
                    cov_gu_raw[j] = (gx * ux_j) @ wj - mg_raw[j] * mu_raw_u[j]
        else:
            for b0 in range(0, Ec, 16):
                b1 = min(b0 + 16, Ec)
                gx = torch.matmul(gf[b0:b1], Xt)
                ux_b = torch.matmul(uf[b0:b1], Xt)
                wb = ws[e0_i + b0 : e0_i + b1].unsqueeze(1)
                sg2_raw[b0:b1] = ((gx * gx * wb).sum(-1) - mg_raw[b0:b1].pow(2)).clamp_min(1e-8)
                cov_gu_raw[b0:b1] = (gx * ux_b * wb).sum(-1) - mg_raw[b0:b1] * mu_raw_u[b0:b1]
                del gx, ux_b

        sg2 = (lam_c * sg2_raw + (1.0 - lam_c) * sg2_g).clamp_min(1e-8)
        cov_gu = lam_c * cov_gu_raw + (1.0 - lam_c) * cov_gu_g
        zg = mg.unsqueeze(-1) + sg2.sqrt().unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        E0 = (f0 * w16).sum(-1)
        E1 = (f1 * w16).sum(-1)
        E2 = (f2 * w16).sum(-1)
        c2u = 0.5 * E2 * mu_u

        c1_all[e0_i:e1_i] = E1
        c2u_all[e0_i:e1_i] = c2u
        y0_all[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, E0 * mu_u + E1 * cov_gu)
        # Exact carrier-squared coefficient INCLUDING BOTH `g⊗u` AND `g⊗g`!
        V2_car[:, e0_i:e1_i] = torch.einsum("edc,ec->ed", df, E1 * g_e0 * u_e0 + c2u * g_e0 * g_e0).T

        # Pure Voronoi Stein Jacobian `J_lin`:
        J_lin = torch.bmm(df * E0.unsqueeze(1), uf)
        J_lin.add_(torch.bmm(df * (E1 * mu_u + E2 * cov_gu).unsqueeze(1), gf))

        # Subtract exact linear shifts from BOTH `E1 (g·(x_⊥-mup))(u·(x_⊥-mup))` AND `c2u (g·(x_⊥-mup))^2`!
        u_perp = uf - torch.einsum("ec,d->ecd", u_e0, e0)
        g_perp = gf - torch.einsum("ec,d->ecd", g_e0, e0)
        J_eff = J_lin
        J_eff.sub_(torch.bmm(df * (E1 * g_mup).unsqueeze(1), u_perp))
        J_eff.sub_(torch.bmm(df * (E1 * u_mup + 2.0 * c2u * g_mup).unsqueeze(1), g_perp))
        v2_e = V2_car[:, e0_i:e1_i].T
        J_eff.sub_(2.0 * mu_s[e0_i:e1_i].view(Ec, 1, 1) * torch.einsum("ed,k->edk", v2_e, e0))
        J_eff_all[e0_i:e1_i] = J_eff.to(torch.bfloat16)
        del gf, uf, df, J_eff, u_perp, g_perp

    Xd1 = X_pos1 - (P1 @ mu_e)
    Sig_within = 0.5 * ((Xd1.T @ Xd1) / float(N1) + ((Xd1.T @ Xd1) / float(N1)).T)
    Sig_within_p = 0.5 * (P_perp @ Sig_within @ P_perp + (P_perp @ Sig_within @ P_perp).T)

    return {
        "y0_all": y0_all,
        "J_all": J_eff_all,
        "c1_all": c1_all,
        "c2u_all": c2u_all,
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
def fit_sym_gugg_cp4_als(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,         # [E, C]
    c2u_all: torch.Tensor,        # [E, C]  (= 0.5 * E2 * (u·mu_e))
    sc_L: float,
    e0: torch.Tensor,
    Sig_perp: torch.Tensor,
    C_p: torch.Tensor,
    G_hw: torch.Tensor,
    M: int = 2048,
    n_sweeps: int = 8,
    rel_ridge: float = 1e-4,
    mode: str = "sym_gu",         # "sym_gu" (G, U) | "sym_v2" (V^2, 1.47x more atoms for same bytes!)
) -> Dict[str, Any]:
    """Exact Symmetric-Target 4-Way Isserlis CP-ALS on `T_sym = 0.5 c1 (g⊗u + u⊗g) + c2u (g⊗g)`!
    Fixes BOTH Nuclear Bugs:
      1. Balanced per-expert + energy init (NO SINK expert monopoly!),
      2. Targets the EXACT symmetric quadratic tensor `T_sym` on EVERY sweep (ZERO 50% skew-ghost waste + includes `g⊗g`!)!
    """
    dev = e0.device
    E, C = int(c1_all.shape[0]), int(c1_all.shape[1])
    D = int(e0.shape[0])
    M_use = int(M)

    raw_chunks = []
    cp_diag = torch.diagonal(C_p).clamp_min(1e-12)
    energies_all = torch.empty((E, C), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        w1 = c1_all[e0_i:e1_i]
        w2 = c2u_all[e0_i:e1_i]

        gp = (gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
        up = (uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
        dp = df.permute(0, 2, 1).reshape(-1, D)
        w1f = w1.reshape(-1)
        w2f = w2.reshape(-1)

        gS = gp @ Sig_perp
        uS = up @ Sig_perp
        dG = dp @ G_hw

        dGd = (dp * dG).sum(dim=-1).clamp_min(0.0)
        gSg = (gp * gS).sum(dim=-1).clamp_min(0.0)
        uSu = (up * uS).sum(dim=-1).clamp_min(0.0)
        gSu = (gp * uS).sum(dim=-1)
        en = dGd * (0.5 * (w1f * w1f) * (gSg * uSu + gSu * gSu) + (w2f * w2f) * (gSg * gSg))
        energies_all[e0_i:e1_i] = en.view(Ec, C) * cp_diag[e0_i:e1_i].unsqueeze(1)

        raw_chunks.append({
            "e0": e0_i, "e1": e1_i, "Ec": Ec,
            "gp": gp.to(torch.bfloat16), "up": up.to(torch.bfloat16), "dp": dp.to(torch.bfloat16),
            "gS": gS.to(torch.bfloat16), "uS": uS.to(torch.bfloat16), "dG": dG.to(torch.bfloat16),
            "w1": w1f, "w2": w2f,
        })
        del gf, uf, df, gp, up, dp, gS, uS, dG

    # Balanced initialization: at least `min_per_e = M // (2*E)` per expert across ALL 256 experts + remaining by global energy!
    min_per_e = max(1, M_use // (2 * E))
    sel_e_list, sel_c_list = [], []
    used = torch.zeros((E, C), dtype=torch.bool, device=dev)
    top_e_c = torch.topk(energies_all, k=min_per_e, dim=1, largest=True).indices  # [E, min_per_e]
    for e_i in range(E):
        sel_e_list.append(torch.full((min_per_e,), e_i, dtype=torch.long, device=dev))
        sel_c_list.append(top_e_c[e_i])
        used[e_i, top_e_c[e_i]] = True
    rem = M_use - E * min_per_e
    if rem > 0:
        en_rem = energies_all.masked_fill(used, -1.0).reshape(-1)
        idx_rem = torch.topk(en_rem, k=rem, largest=True).indices
        sel_e_list.append((idx_rem // C).long())
        sel_c_list.append((idx_rem % C).long())
    top_e = torch.cat(sel_e_list, dim=0)
    top_c = torch.cat(sel_c_list, dim=0)

    G_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    U_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
    R_hat[torch.arange(M_use, device=dev), top_e] = 1.0

    for ch in raw_chunks:
        e0_i, e1_i = ch["e0"], ch["e1"]
        mask = (top_e >= e0_i) & (top_e < e1_i)
        if mask.any():
            sel_m = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            loc = (top_e[sel_m] - e0_i) * C + top_c[sel_m]
            g_sel = ch["gp"][loc].float()
            u_sel = ch["up"][loc].float()
            if mode == "sym_v2":
                # Initialize `V` along `g + u` (normalized) so `(V·x)^2` catches the dominant symmetric eigenvector!
                v_sel = g_sel + u_sel
                G_hat[sel_m] = v_sel
                U_hat[sel_m] = v_sel
            else:
                G_hat[sel_m] = g_sel
                U_hat[sel_m] = u_sel
            D_hat[:, sel_m] = (ch["dp"][loc].float() * (ch["w1"][loc] + ch["w2"][loc]).unsqueeze(1)).T

    def _norm_factors() -> None:
        nonlocal G_hat, U_hat, R_hat, D_hat
        gn = ((G_hat @ Sig_perp) * G_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        un = ((U_hat @ Sig_perp) * U_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        G_hat.div_(gn.unsqueeze(1))
        U_hat.div_(un.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((gn * un * rn).unsqueeze(0))

    _norm_factors()

    def _update_D(sym_gram: bool = True) -> None:
        nonlocal D_hat
        GS = G_hat @ Sig_perp
        US = U_hat @ Sig_perp
        RC = R_hat @ C_p
        K_R = RC @ R_hat.T
        if sym_gram:
            # Exact symmetric Isserlis Gram: `0.5 * [ (GS G^T)(US U^T) + (GS U^T)(US G^T) ]`!
            K_GU = 0.5 * ((GS @ G_hat.T) * (US @ U_hat.T) + (GS @ U_hat.T) * (US @ G_hat.T))
        else:
            K_GU = (GS @ G_hat.T) * (US @ U_hat.T)
        Gamma_D = K_R * K_GU
        RHS_D = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            gG = gS_c @ Gt
            uU = uS_c @ Ut
            if mode == "sym_v2":
                S_c = ch["w1"].unsqueeze(1) * (gG * uU) + ch["w2"].unsqueeze(1) * (gG * gG)
            else:
                gU = gS_c @ Ut
                uG = uS_c @ Gt
                S_c = 0.5 * ch["w1"].unsqueeze(1) * (gG * uU + gU * uG) + ch["w2"].unsqueeze(1) * (gG * gU)
            RC_c = RC[:, e0_i:e1_i].T
            P_c = (S_c.view(Ec, C, M_use) * RC_c.unsqueeze(1)).reshape(-1, M_use)
            RHS_D.addmm_(ch["dp"].float().T, P_c)
            del gS_c, uS_c, gG, uU, S_c, P_c
        D_hat = _solve_spd(Gamma_D, RHS_D.T, rel_ridge=rel_ridge).T

    def _update_R() -> None:
        nonlocal R_hat
        GS = G_hat @ Sig_perp
        US = U_hat @ Sig_perp
        K_D = (D_hat.T @ G_hw) @ D_hat
        K_GU = 0.5 * ((GS @ G_hat.T) * (US @ U_hat.T) + (GS @ U_hat.T) * (US @ G_hat.T))
        Gamma_R = K_D * K_GU
        RHS_R = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            gG = gS_c @ Gt
            uU = uS_c @ Ut
            if mode == "sym_v2":
                S_c = ch["w1"].unsqueeze(1) * (gG * uU) + ch["w2"].unsqueeze(1) * (gG * gG)
            else:
                gU = gS_c @ Ut
                uG = uS_c @ Gt
                S_c = 0.5 * ch["w1"].unsqueeze(1) * (gG * uU + gU * uG) + ch["w2"].unsqueeze(1) * (gG * gU)
            D_c = ch["dG"].float() @ D_hat
            P_c = (D_c * S_c).view(Ec, C, M_use).sum(dim=1)
            RHS_R[:, e0_i:e1_i] = P_c.T
            del gS_c, uS_c, gG, uU, S_c, D_c, P_c
        R_hat = _solve_spd(Gamma_R, RHS_R, rel_ridge=rel_ridge)

    def _update_GU_sym(which: str) -> None:
        nonlocal G_hat, U_hat
        K_D = (D_hat.T @ G_hw) @ D_hat
        RC = R_hat @ C_p
        K_R = RC @ R_hat.T
        Other = U_hat if which == "G" else G_hat
        OS = Other @ Sig_perp
        K_O = OS @ Other.T
        Gamma = K_D * K_R * K_O
        RHS = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Ot = Other.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            D_c = ch["dG"].float() @ D_hat
            RC_c = RC[:, e0_i:e1_i].T
            DR_c = (D_c.view(Ec, C, M_use) * RC_c.unsqueeze(1)).reshape(-1, M_use)
            # Match against EXACT symmetric target `T_sym = 0.5 c1 (g⊗u + u⊗g) + c2u (g⊗g)`!
            a_u = ch["uS"].float() @ Ot
            a_g = ch["gS"].float() @ Ot
            w_gp = DR_c * (0.5 * ch["w1"].unsqueeze(1) * a_u + ch["w2"].unsqueeze(1) * a_g)
            w_up = DR_c * (0.5 * ch["w1"].unsqueeze(1) * a_g)
            RHS.addmm_(w_gp.T, ch["gp"].float())
            RHS.addmm_(w_up.T, ch["up"].float())
            del D_c, DR_c, a_u, a_g, w_gp, w_up
        NewF = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)
        NewF.sub_(torch.outer(NewF @ e0, e0))
        if mode == "sym_v2":
            # Symmetric square update: keep `G_hat == U_hat`!
            nf_n = ((NewF @ Sig_perp) * NewF).sum(dim=-1).clamp_min(1e-12).sqrt()
            NewF = NewF / nf_n.unsqueeze(1)
            G_hat = 0.5 * G_hat + 0.5 * NewF
            U_hat = G_hat.clone()
        elif which == "G":
            G_hat = NewF
        else:
            U_hat = NewF

    _update_D(sym_gram=True)
    for _ in range(n_sweeps):
        if mode == "sym_v2":
            _update_GU_sym("G")
            _norm_factors()
            _update_R()
            _norm_factors()
            _update_D(sym_gram=True)
        else:
            _update_GU_sym("G")
            _norm_factors()
            _update_GU_sym("U")
            _norm_factors()
            _update_R()
            _norm_factors()
            _update_D(sym_gram=True)

    return {
        "mode": mode,
        "D_hat": D_hat.to(torch.bfloat16),
        "G_hat": G_hat.to(torch.bfloat16),
        "U_hat": U_hat.to(torch.bfloat16),
        "R_hat": R_hat.to(torch.bfloat16),
    }


@torch.no_grad()
def fit_unified_v3_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    st: Dict[str, Any],
    sc_L: float,
    G_out: Optional[torch.Tensor],
    M_cp3: int = 2048,
    M_cp4: int = 2048,
    cp4_mode: str = "sym_gu",
    n_sweeps: int = 8,
) -> Dict[str, Any]:
    dev = st["y0_all"].device
    D, E = int(st["y0_all"].shape[1]), int(st["y0_all"].shape[0])
    e0, p_bar, mu_e, rms_e, V2_car, Sig_p = st["e0"], st["p_bar"], st["mu_e"], st["rms_e"], st["V2_car"], st["Sig_p"]
    tr_sig_p = float(torch.trace(Sig_p).clamp_min(1e-8).item())

    cp3 = fit_voronoi_carrier_cp3_G(st, G_out, M=M_cp3, n_sweeps=n_sweeps)
    G_m = G_out.to(dev).float() if G_out is not None else torch.eye(D, dtype=torch.float32, device=dev)
    cp4 = fit_sym_gugg_cp4_als(
        chunks_L, st["c1_all"], st["c2u_all"], sc_L, e0, Sig_p, st["C_p"], G_m, M=M_cp4, n_sweeps=n_sweeps, mode=cp4_mode
    )

    G4, U4, R4, D4 = cp4["G_hat"].float(), cp4["U_hat"].float(), cp4["R_hat"].float(), cp4["D_hat"].float()
    tr_m = ((G4 @ Sig_p) * U4).sum(dim=-1)
    V_rad = (D4 * tr_m.unsqueeze(0)) @ R4

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    I_e = torch.eye(E, dtype=torch.float32, device=dev)
    pc_e = I_e - p_bar.unsqueeze(0)

    y_pred_mu = (mu_s.pow(2).unsqueeze(1)) * V2_car.T
    y_pred_mu.add_(mu_s.unsqueeze(1) * cp3["V1"].float().T)
    y_pred_mu.add_(mu_perp @ cp3["J_bar"].float().T)
    y_pred_mu.add_(((pc_e @ cp3["R3"].float().T) * (mu_perp @ cp3["A3"].float().T)) @ cp3["D3"].float().T)
    y_pred_mu.add_((R4.T * (mu_perp @ G4.T) * (mu_perp @ U4.T)) @ D4.T)
    r2_mu = mu_perp.pow(2).sum(dim=-1) / tr_sig_p
    y_pred_mu.sub_(r2_mu.unsqueeze(1) * V_rad.T)
    V0 = ((st["y0_all"] - y_pred_mu) / rms_e.unsqueeze(1)).T

    return {
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "tr_sig_p": tr_sig_p,
        "V0": V0.to(torch.bfloat16),
        "V1": cp3["V1"],
        "V2": V2_car.to(torch.bfloat16),
        "V_rad": V_rad.to(torch.bfloat16),
        "J_bar": cp3["J_bar"],
        "D3": cp3["D3"],
        "A3": cp3["A3"],
        "R3": cp3["R3"],
        "cp4": cp4,
    }


@torch.no_grad()
def eval_v3_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    r2_perp = (x_perp.pow(2).sum(dim=-1, keepdim=True)) / float(op["tr_sig_p"])
    pc = pf - op["p_bar"].unsqueeze(0)

    xb, pb, pcb = x_perp.to(torch.bfloat16), pf.to(torch.bfloat16), pc.to(torch.bfloat16)
    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(xs.pow(2).unsqueeze(1) * F.linear(pb, op["V2"]).float())
    y.sub_(r2_perp * F.linear(pb, op["V_rad"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())
    y.add_(F.linear((F.linear(pcb, op["R3"]).float() * F.linear(xb, op["A3"]).float()).to(torch.bfloat16), op["D3"]).float())
    cp4 = op["cp4"]
    rp4 = F.linear(pb, cp4["R_hat"]).float()
    gx4 = F.linear(xb, cp4["G_hat"]).float()
    ux4 = gx4 if cp4["mode"] == "sym_v2" else F.linear(xb, cp4["U_hat"]).float()
    y.add_(F.linear((rp4 * gx4 * ux4).to(torch.bfloat16), cp4["D_hat"]).float())
    return y


@torch.no_grad()
def eval_40L_v3_Tmap(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],
    T_map: Dict[int, float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: torch.Tensor,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift = {}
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
            p_x = router_probs_any(mf.float(), rw_f, float(T_map[L]))
            co = eval_v3_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            ht, hc_f = h_teacher_L5[:18].float(), hp[:18].float()
            hs_c, hs_t = hc_f[:, 0, :], ht[:, 0, :]
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hd_c = torch.stack([hc_f[i, lp_list[i]] for i in range(18)], dim=0)
            hd_t = torch.stack([ht[i, lp_list[i]] for i in range(18)], dim=0)
            drift = {
                "sink_cos": round(float(F.cosine_similarity(hs_c, hs_t, dim=-1).mean().item()), 4),
                "sink_rms": round(float(hs_c.norm().item() / hs_t.norm().clamp_min(1e-6).item()), 3),
                "body_cos": round(float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()), 4),
                "body_rms": round(float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item()), 3),
                "dec_cos": round(float(F.cosine_similarity(hd_c, hd_t, dim=-1).mean().item()), 4),
                "dec_rms": round(float(hd_c.norm().item() / hd_t.norm().clamp_min(1e-6).item()), 3),
            }
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter38b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    G_hw_exp = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)["G_hw_exp"]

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

    target_Ls = (0, 1, 2, 3, 4, 15, 20, 28)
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
        if L in target_Ls:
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

    # Capture 0-dreaming `S7a` keeping `pos >= 1` cleanly separated from `pos == 0` SINK!
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=382,
    )
    # Direct clean capture keeping `pos1` (`pos >= 1`, NO SINK!), `sink` (`pos == 0`), and `dec` (`a0_7a - 1`)!
    N_seq, T_seq = int(ids_7a.shape[0]), int(ids_7a.shape[1])
    cap_clean: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"pos1": [], "sink": [], "dec": []} for L in target_Ls}
    tset = set(target_Ls)
    for b0 in range(0, N_seq, 32):
        b1 = min(b0 + 32, N_seq)
        bi = ids_7a[b0:b1].to(dev)
        ba = torch.ones_like(bi)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
        hb = engine.embed_tokens(bi).repeat(1, 1, HC)
        for L in range(max(target_Ls) + 1):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hb = hb + engine.ple_absorber(bi, hb, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hb)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in tset:
                mf3 = m_in.float()
                cap_clean[L]["sink"].append(mf3[:, 0, :].cpu())
                cap_clean[L]["pos1"].append(mf3[:, 1:, :].reshape(-1, D).cpu())
                cap_clean[L]["dec"].append(mf3[:, a0_7a - 1, :].cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hb = hm + ((co + sh_o).view(b1 - b0, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hb
    cap_d = {L: {k: torch.cat(v, dim=0) for k, v in cap_clean[L].items()} for L in target_Ls}
    del cap_clean

    # Solve exact `IsoSC_3.0` and `IsoSC_2.5` temperatures on `target_Ls` (`5s`!)
    T_grid = (0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.90)
    T_iso25: Dict[int, float] = {}
    T_iso30: Dict[int, float] = {}
    for L in target_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xp1 = cap_d[L]["pos1"]
        X_sc = xp1[:: max(1, int(xp1.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        pts = []
        for Tv in T_grid:
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
            pts.append((min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))), Tv))
        del chunks_L, X_sc, yn
        def _solve(tgt: float) -> float:
            if tgt <= pts[0][0]:
                return pts[0][1]
            if tgt >= pts[-1][0]:
                return pts[-1][1]
            for i in range(len(pts) - 1):
                if pts[i][0] <= tgt <= pts[i + 1][0] and pts[i + 1][0] > pts[i][0] + 1e-6:
                    a = (tgt - pts[i][0]) / (pts[i + 1][0] - pts[i][0])
                    return pts[i][1] + a * (pts[i + 1][1] - pts[i][1])
            return 0.45
        T_iso25[L] = _solve(2.5)
        T_iso30[L] = _solve(3.0)

    # =========================================================================
    # PART 1: DE-SUNK + SYM_GUGG (`SymGU 2048` vs `SymV2 3072`) ON `L03, L04, L15, L20, L28`!
    # =========================================================================
    print("\n=== [PART 1: DE-SUNK `Sig_p` + SYMMETRIC `g⊗u + g⊗g` (`SymGU 2k` vs `SymV2 3k` SAME BYTES!)] ===", flush=True)
    xray_p1: Dict[str, Any] = {}
    for L in (3, 4, 15, 20, 28):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xp1 = cap_d[L]["pos1"]
        X_pos1 = torch.cat([xp1, cap_d[L]["dec"].repeat(4, 1)], dim=0).to(dev)
        X_sink = cap_d[L]["sink"].to(dev)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        G_L = G_hw_exp[L].to(dev)
        xray_p1[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} (T_iso30={T_iso30[L]:.2f}) --", flush=True)
        for tag, T_v, mc_v, cp_mode, m4 in (
            ("Top8_SymGU_2k", -1.0, 0.0, "sym_gu", 2048),
            ("Top8_SymV2_3k", -1.0, 0.0, "sym_v2", 3072),
            ("Iso30_SymGU_2k", T_iso30[L], 1.28, "sym_gu", 2048),
            ("Iso30_SymV2_3k", T_iso30[L], 1.28, "sym_v2", 3072),
        ):
            mc_opt = float(mc_v) if mc_v > 0.0 else None
            if T_v < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                X_sc = xp1[:: max(1, int(xp1.shape[0]) // 512)][:512].to(dev)
                yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                del X_sc, yn, ys
            st_L = compute_desunk_voronoi_gugg_tensors(chunks_L, X_pos1, X_sink, rw_f, T_v, mc_v, sc_L)
            op_L = fit_unified_v3_op(chunks_L, st_L, sc_L, G_L, M_cp3=2048, M_cp4=m4, cp4_mode=cp_mode, n_sweeps=8)
            row: Dict[str, Any] = {"sc": round(sc_L, 2)}
            for sp in ("sink", "body", "dec"):
                yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
                px = router_probs_any(ux[sp], rw_f, T_v)
                yp = eval_v3_op(ux[sp], px, op_L)
                row[f"euc_{sp}"] = _r2(yt, yp)
                row[f"hw_{sp}"] = round(float(eval_metric_r2(yt, yp, G_L)), 4)
            print(
                f"    [{tag:15s} sc={row['sc']:4.2f}] EUC[S={row['euc_sink'][0]:+.3f} B={row['euc_body'][0]:+.3f}({row['euc_body'][1]:.2f}x) D={row['euc_dec'][0]:+.3f}] "
                f"| HW[S={row['hw_sink']:+.3f} B={row['hw_body']:+.3f} D={row['hw_dec']:+.3f}]",
                flush=True,
            )
            xray_p1[f"L{L:02d}"][tag] = row
            del st_L, op_L
        del chunks_L, X_pos1, X_sink, ux, G_L
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: LIVE L00–04 STACKING BREAKTHROUGH (`V3 De-Sunk + SymGUGG + G_hw`)!
    # =========================================================================
    print("\n=== [PART 2: LIVE L00–04 STACKING (`V3 De-Sunk + SymGUGG + G_hw` — `Top8` vs `IsoSC 2.5` vs `IsoSC 3.0`!)] ===", flush=True)
    stack_p2: Dict[str, Any] = {}
    stack_cfgs = (
        ("V3_Top8_NoCap_SymGU_2k2k", {L: -1.0 for L in range(5)}, 0.0, "sym_gu", 2048),
        ("V3_Iso25_Cap128_SymGU_2k2k", {L: T_iso25[L] for L in range(5)}, 1.28, "sym_gu", 2048),
        ("V3_Iso30_Cap128_SymGU_2k2k", {L: T_iso30[L] for L in range(5)}, 1.28, "sym_gu", 2048),
        ("V3_Iso30_Cap128_SymV2_2k3k", {L: T_iso30[L] for L in range(5)}, 1.28, "sym_v2", 3072),
    )
    for sname, T_map, mc_v, cp_mode, m4 in stack_cfgs:
        ts0 = time.time()
        ops_5: Dict[int, Dict[str, Any]] = {}
        mc_opt = float(mc_v) if mc_v > 0.0 else None
        for L in range(5):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            xp1 = cap_d[L]["pos1"]
            X_pos1 = torch.cat([xp1, cap_d[L]["dec"].repeat(4, 1)], dim=0).to(dev)
            X_sink = cap_d[L]["sink"].to(dev)
            T_v = float(T_map[L])
            if T_v < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                X_sc = xp1[:: max(1, int(xp1.shape[0]) // 512)][:512].to(dev)
                yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                del X_sc, yn, ys
            st_L = compute_desunk_voronoi_gugg_tensors(chunks_L, X_pos1, X_sink, rw_f, T_v, mc_v, sc_L)
            ops_5[L] = fit_unified_v3_op(chunks_L, st_L, sc_L, G_hw_exp[L].to(dev), M_cp3=2048, M_cp4=m4, cp4_mode=cp_mode, n_sweeps=8)
            del chunks_L, st_L, X_pos1, X_sink
        r = eval_40L_v3_Tmap(engine, ops_5, T_map, probes, ids_p, am_p, lp_list, h_teacher_L5)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        dr = r["drift_L5"]
        print(
            f"  [{sname:28s} {time.time()-ts0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
            f"| L4_drift: S={dr['sink_cos']:.3f}({dr['sink_rms']:.2f}x) B={dr['body_cos']:.3f}({dr['body_rms']:.2f}x) D={dr['dec_cos']:.3f}({dr['dec_rms']:.2f}x)",
            flush=True,
        )
        stack_p2[sname] = r
        del ops_5
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter38b_desink_sig_sym_gugg_and_isosc_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter38b_desink_sig_sym_gugg_and_isosc_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "T_iso25": {str(k): round(v, 3) for k, v in T_iso25.items()},
            "T_iso30": {str(k): round(v, 3) for k, v in T_iso30.items()},
            "xray_p1": xray_p1,
            "stack_p2": stack_p2,
        },
        out_p,
    )
    print(f"\n[zt_iter38b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
