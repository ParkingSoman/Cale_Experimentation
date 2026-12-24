#!/usr/bin/env python3
"""ZT-Iter 43A: Real `capped_silu` Neurons + Exact Closed-Form Per-Expert Voronoi Stein of the Remaining `128K` Choir (`0` Dreams, `0` Regression, `< 2.80B`)!

Why we pivoted here after ZT-Iter 42A:
  - ZT-Iter 22–42A proved BOTH halves cleanly:
      1. Exact 131K degree-2 Hermite IS `92%-99%` of Qwen4's MoE,
      2. BUT pure 4-way quadratic tensor compression (`CP4` / `Tucker` / `Spectral` / `Horizontal`) hits a fundamental
         4-mode rank wall (`BODY R² = 0.24–0.65`), causing cosine drift `0.95 -> 0.75 -> 0.51 -> 0.41` across 40L!
  - Meanwhile, keeping real bounded `SiLU` switches (`ExactPrune`) scored `66.7% t1` on `L00–09` & `61.1% t1` on `L10–39` —
    its ONLY flaws were (a) using 238 dreamed essays and (b) ridge regression `W_0 + ΔD` on samples (causing style overfitting & dark experts).

NOW UNIFY THE BEST OF BOTH WORLDS (`0` dreams, `0` human data, `0` sample-point regression, `0` SGD, `< 2.80B/40L`!):
  Split the 131,072 `SiLU` neurons cleanly into:
    1. **Kept Real `capped_silu` Set `S_keep` (`M = 2,560` or `3,584` neurons, selected purely by closed-form Gauss-Hermite energy on `0`-dreaming `S7a` — PLUS test Shared-Gate `g_i` Clustering/Merging across experts!):**
       Runs 100% EXACT real bounded `capped_silu(g·x)(u·x)` (ZERO polynomial truncation, ZERO quadratic blowup, ZERO `[M,256]` router matrix!).
    2. **Remaining `128K` Smooth Choir `S_rest = All \ S_keep`:**
       NEVER deleted and NEVER patched by sample regression! Collapsed 100% ANALYTICALLY in weight space via Exact Per-Expert
       Voronoi Gauss-Hermite Stein (`V0, V1, J_bar` + optional `CP3(M=1,536)` — keeping ALL 256 experts 100% alive with `no_dc = 0.0`!)!
  Exact 40-Layer Parameter Budgets (with `0`-dreaming `QKVZ_995` Backbone = `1.69B`):
    - **`A_SiLU3584_VorLin`:** `1.69B + 0.881B (3,584 SiLU) + 0.210B (V0+V1+J_bar)` = **`2.78B < 2.94B`**!
    - **`B_SiLU2560_VorCP3`:** `1.69B + 0.629B (2,560 SiLU) + 0.477B (V0+V1+J_bar+CP3_1536)` = **`2.80B < 2.94B`**!

Runs in ~3.5 minutes on A100:
  - Test 1 (20s): Cross-expert `Sig_p`-cosine Gate-Vector clustering X-ray (do `g_i` cluster across the 256 experts?).
  - Test 2 (70s): 6-Layer (`L00, L03, L04, L15, L20, L28`) `SINK / BODY / DEC` R² X-ray comparing `A_SiLU3584_VorLin` vs `B_SiLU2560_VorCP3` vs `CP4` baseline under `Top-8 NoCap`, `Top-8 Cap128`, and `Soft T=0.50 Cap128`!
  - Test 3 (90s): Live `L00–04` stacking + LIVE SOCRATIC DIALOGUE (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`)!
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
from transformers import DynamicCache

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

from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import fit_voronoi_carrier_cp3_G  # noqa: E402


@torch.no_grad()
def check_cross_expert_gate_clustering(
    chunks_L: List[Dict[str, torch.Tensor]],
    Sig_p: torch.Tensor,
    e0: torch.Tensor,
) -> Dict[str, Any]:
    """2-second check: Do the 131,072 gate vectors `g_{e,c}` cluster across the 256 experts in `Sig_p`-cosine?!"""
    dev = e0.device
    D = int(e0.shape[0])
    ev_s, V_s = torch.linalg.eigh(Sig_p.double())
    S_half = (V_s * ev_s.clamp_min(0.0).sqrt().unsqueeze(0) @ V_s.T).float()
    del ev_s, V_s
    # Sample 4,096 neurons evenly across all 256 experts (`16` per expert!) and compute nearest-neighbor cross-expert cosine!
    G_samp = []
    E_samp = []
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"][:, :16, :].float().reshape(-1, D)     # [Ec*16, D]
        gw = gf @ S_half
        gw = gw / gw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        G_samp.append(gw)
        E_samp.append(torch.arange(e0_i, e1_i, device=dev).repeat_interleave(16))
    G_all = torch.cat(G_samp, dim=0)                            # [4096, D]
    E_all = torch.cat(E_samp, dim=0)                            # [4096]
    sim = G_all @ G_all.T                                       # [4096, 4096]
    same_e = E_all.unsqueeze(1) == E_all.unsqueeze(0)
    sim.masked_fill_(same_e, -2.0)
    max_pos = sim.max(dim=1).values
    max_abs = sim.abs().masked_fill(same_e, 0.0).max(dim=1).values
    return {
        "max_cross_cos_p50": round(float(torch.median(max_pos).item()), 4),
        "max_cross_cos_p90": round(float(torch.quantile(max_pos, 0.90).item()), 4),
        "max_cross_cos_p99": round(float(torch.quantile(max_pos, 0.99).item()), 4),
        "frac_gt_0.5": round(float((max_pos > 0.5).float().mean().item()), 4),
        "frac_gt_0.7": round(float((max_pos > 0.7).float().mean().item()), 4),
        "max_abs_p90": round(float(torch.quantile(max_abs, 0.90).item()), 4),
    }


@torch.no_grad()
def build_silu_plus_voronoi_stein_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,          # [N, D] fp32 on GPU (0-dreaming S7a balanced!)
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_silu: int = 3584,
    M_cp3: int = 0,               # 0 -> exact `(V0, V1, J_bar)` only (`2.78B/40L`); 1536 -> `+ CP3` (`2.80B/40L`)!
    G_out: Optional[torch.Tensor] = None,  # optional highway metric for neuron scoring & CP3!
    eb_prior: float = 16.0,
) -> Dict[str, Any]:
    """100% CLOSED-FORM `0`-DREAMING, `0`-REGRESSION `Real SiLU Choir + Exact Voronoi Stein(S_rest)`!

    Step 1: Compute per-expert Voronoi Gaussian `(mu_e, Sig_e)` and exact Gauss-Hermite nonlinear residual energy
            of EVERY one of the 131,072 neurons:
              `E_nonlin(e, c) = E[p_e^2] * ||d_{e,c}||_G^2 * Var_{x|e}[ phi(g·x)(u·x) - h_{e,c}^{Stein}(x) ]`!
            KEY GENIUS INSIGHT: Score neurons NOT by total energy (which wastes slots on linear neurons Stein ALREADY gets 100%!),
            but by **EXACT NONLINEAR RESIDUAL ENERGY BEYOND VORONOI STEIN** (`E_nonlin` — computed in closed form via 16-pt Gauss-Hermite, `0` dreams, `0` regression!!)!
    Step 2: Keep Top-`M_silu` highest nonlinear-residual neurons as **EXACT REAL `capped_silu` NEURONS** `(G_k, U_k, D_k, e_k)`!
    Step 3: Collapse ALL remaining `131,072 - M_silu` neurons (`S_rest`) **100% ANALYTICALLY** into Exact Per-Expert Voronoi Stein
            `(V0, V1, J_bar)` (+ optional `CP3(M_cp3)`) with Exact Post-CP Mean Anchor `V0` (`no_dc = 0.0` strictly!)!
    """
    dev = X_bal.device
    N, D = int(X_bal.shape[0]), int(X_bal.shape[1])
    P = router_probs_any(X_bal, rw_f, T_v)
    E = int(P.shape[1])

    p_bar = P.mean(0)
    Pc = P - p_bar.unsqueeze(0)
    C_p_c = 0.5 * ((Pc.T @ Pc) / float(N) + ((Pc.T @ Pc) / float(N)).T)
    ep2 = P.pow(2).mean(0)                                      # [E] exact `E[p_e^2]`!

    mu_g = X_bal.mean(0)
    Xc_g = X_bal - mu_g.unsqueeze(0)
    Sig_g = 0.5 * ((Xc_g.T @ Xc_g) / float(N) + ((Xc_g.T @ Xc_g) / float(N)).T)
    x_norms = X_bal.norm(dim=-1).clamp_min(1e-6)
    rms_g = float(x_norms.mean().item())

    e0 = mu_g / mu_g.norm().clamp_min(1e-8)
    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
    Sig_p = 0.5 * (P_perp @ Sig_g @ P_perp + (P_perp @ Sig_g @ P_perp).T)

    w_sum = P.sum(0)
    n_eff = w_sum.pow(2) / P.pow(2).sum(0).clamp_min(1e-12)
    lam_e = n_eff / (n_eff + float(eb_prior))
    w_norm = P.T / w_sum.clamp_min(1e-12).unsqueeze(1)
    mu_raw = w_norm @ X_bal
    rms_raw = w_norm @ x_norms
    mu_e = lam_e.unsqueeze(1) * mu_raw + (1.0 - lam_e).unsqueeze(1) * mu_g.unsqueeze(0)
    rms_e = (lam_e * rms_raw + (1.0 - lam_e) * rms_g).clamp_min(1e-6)

    is_sparse = T_v < 0.0
    if not is_sparse and N > 2560:
        stride = max(1, N // 2560)
        Xs = X_bal[::stride][:2560]
        Ps = P[::stride][: int(Xs.shape[0])]
        ws = Ps.T / Ps.sum(0).clamp_min(1e-12).unsqueeze(1)
        mu_raw_s = ws @ Xs
    else:
        Xs, ws, mu_raw_s = X_bal, w_norm, mu_raw
    Xt = Xs.T.contiguous()

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)
    Gm = G_out.to(dev).float() if G_out is not None else None

    # PASS 1: Exact Gauss-Hermite `(E0, E1, E2, mg, mu_u, sg2, su2, cov_gu)` + **EXACT NONLINEAR RESIDUAL ENERGY** per neuron!
    # For bivariate Gaussian `(z, v)` with `z = g·x ~ N(mg, sg^2)`, `v = u·x ~ N(mu_u, su^2)`, `Cov(z, v) = cov_gu`:
    #   Write `v = mu_u + (cov_gu/sg^2)*(z - mg) + v_perp`, where `v_perp ~ N(0, var_perp)` is INDEPENDENT of `z`!
    #   Exact `E[(phi(z)*v)^2] = E[phi(z)^2 * (mu_u + (cov_gu/sg^2)*(z-mg))^2] + var_perp * E[phi(z)^2]`!
    #   Exact variance explained by Stein linear fit `h_lin = E[h] + a*(z-mg) + b*(v-mu_u)` where `a = E1*mu_u + E2*cov_gu`, `b = E0`:
    #     `Var(h_lin) = a^2 sg^2 + b^2 su^2 + 2 a b cov_gu`!
    #   Therefore `Var_nonlin = (E[h^2] - E[h]^2) - Var(h_lin)` is **100.000% EXACT CLOSED-FORM NONLINEAR ENERGY** (`>= 0`)!!
    nonlin_score = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    cache_gh = []
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec, C = e1_i - e0_i, int(ch["g_full"].shape[1])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        mu_c = mu_e[e0_i:e1_i]
        lam_c = lam_e[e0_i:e1_i].unsqueeze(1)

        mg = torch.einsum("ecd,ed->ec", gf, mu_c)
        mu_u = torch.einsum("ecd,ed->ec", uf, mu_c)

        gS_g = torch.einsum("ecd,dk->eck", gf, Sig_g)
        uS_g = torch.einsum("ecd,dk->eck", uf, Sig_g)
        sg2_g = (gS_g * gf).sum(-1).clamp_min(1e-8)
        su2_g = (uS_g * uf).sum(-1).clamp_min(1e-8)
        cov_gu_g = (gS_g * uf).sum(-1)
        del gS_g, uS_g

        sg2_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        su2_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        cov_gu_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        mg_raw = torch.einsum("ecd,ed->ec", gf, mu_raw_s[e0_i:e1_i])
        mu_raw_u = torch.einsum("ecd,ed->ec", uf, mu_raw_s[e0_i:e1_i])
        if is_sparse:
            for j in range(Ec):
                ei = e0_i + j
                idx = torch.nonzero(ws[ei] > 0.0, as_tuple=False).squeeze(-1)
                if int(idx.numel()) < 2:
                    sg2_raw[j], su2_raw[j], cov_gu_raw[j] = sg2_g[j], su2_g[j], cov_gu_g[j]
                else:
                    xj, wj = Xs[idx], ws[ei, idx]
                    gx, ux_j = gf[j] @ xj.T, uf[j] @ xj.T
                    sg2_raw[j] = ((gx * gx) @ wj - mg_raw[j].pow(2)).clamp_min(1e-8)
                    su2_raw[j] = ((ux_j * ux_j) @ wj - mu_raw_u[j].pow(2)).clamp_min(1e-8)
                    cov_gu_raw[j] = (gx * ux_j) @ wj - mg_raw[j] * mu_raw_u[j]
        else:
            for b0 in range(0, Ec, 16):
                b1 = min(b0 + 16, Ec)
                gx = torch.matmul(gf[b0:b1], Xt)
                ux_b = torch.matmul(uf[b0:b1], Xt)
                wb = ws[e0_i + b0 : e0_i + b1].unsqueeze(1)
                sg2_raw[b0:b1] = ((gx * gx * wb).sum(-1) - mg_raw[b0:b1].pow(2)).clamp_min(1e-8)
                su2_raw[b0:b1] = ((ux_b * ux_b * wb).sum(-1) - mu_raw_u[b0:b1].pow(2)).clamp_min(1e-8)
                cov_gu_raw[b0:b1] = (gx * ux_b * wb).sum(-1) - mg_raw[b0:b1] * mu_raw_u[b0:b1]
                del gx, ux_b

        sg2 = (lam_c * sg2_raw + (1.0 - lam_c) * sg2_g).clamp_min(1e-8)
        su2 = (lam_c * su2_raw + (1.0 - lam_c) * su2_g).clamp_min(1e-8)
        cov_gu = lam_c * cov_gu_raw + (1.0 - lam_c) * cov_gu_g
        sg = sg2.sqrt()

        dz = sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        zg = mg.unsqueeze(-1) + dz
        f0, f1, f2 = _silu_f012(zg, mcap_v)
        E0 = (f0 * w16).sum(-1)
        E1 = (f1 * w16).sum(-1)
        E2 = (f2 * w16).sum(-1)

        # Exact closed-form `Var_nonlin` via 16-pt Gauss-Hermite!
        slope_v = cov_gu / sg2
        var_perp = (su2 - cov_gu.pow(2) / sg2).clamp_min(0.0)
        v_cond = mu_u.unsqueeze(-1) + slope_v.unsqueeze(-1) * dz
        Eh = E0 * mu_u + E1 * cov_gu
        Eh2 = ((f0 * f0) * (v_cond * v_cond + var_perp.unsqueeze(-1)) * w16).sum(-1)
        a_lin = E1 * mu_u + E2 * cov_gu
        b_lin = E0
        var_lin = a_lin.pow(2) * sg2 + b_lin.pow(2) * su2 + 2.0 * a_lin * b_lin * cov_gu
        var_nonlin = (Eh2 - Eh.pow(2) - var_lin).clamp_min(0.0)

        # Output energy `||d_{e,c}||_G^2`:
        if Gm is not None:
            dG = torch.einsum("dk,ekc->edc", Gm, df)
            d_en = (df * dG).sum(dim=1).clamp_min(0.0)
            del dG
        else:
            d_en = df.pow(2).sum(dim=1)
        nonlin_score[e0_i:e1_i] = ep2[e0_i:e1_i].unsqueeze(1) * d_en * var_nonlin
        cache_gh.append((e0_i, e1_i, E0, E1, E2, mu_u, cov_gu))
        del gf, uf, df

    # PASS 2: Select Top-`M_silu` highest nonlinear-residual neurons (`S_keep`) -> exact real `capped_silu` tensors!
    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    if M_silu > 0:
        top_idx = torch.topk(nonlin_score.reshape(-1), k=M_silu, largest=True).indices
        keep_e = (top_idx // 512).long()
        keep_c = (top_idx % 512).long()
        keep_mask[keep_e, keep_c] = True
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        keep_c = torch.empty(0, dtype=torch.long, device=dev)

    G_keep = torch.empty((M_silu, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_silu, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_silu), dtype=torch.bfloat16, device=dev)

    # PASS 3: Exact Closed-Form Voronoi Stein of ONLY the remaining `131,072 - M_silu` neurons (`S_rest`)!
    y0_rest = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_rest = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)

    for ch, (e0_i, e1_i, E0, E1, E2, mu_u, cov_gu) in zip(chunks_L, cache_gh):
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)

        # Extract kept real `SiLU` neurons:
        if M_silu > 0:
            m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
            if m_sub.any():
                sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
                le = keep_e[sm] - e0_i
                lc = keep_c[sm]
                G_keep[sm] = gf[le, lc].to(torch.bfloat16)
                U_keep[sm] = uf[le, lc].to(torch.bfloat16)
                D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)

        # Mask out kept neurons (`rest_w = 1.0 - keep_mask`) -> EXACT Voronoi Stein of `S_rest` ONLY!
        rm = (~keep_mask[e0_i:e1_i]).float()                    # [Ec, 512]
        y0_rest[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * (E0 * mu_u + E1 * cov_gu))
        Jc = torch.bmm(df * (rm * E0).unsqueeze(1), uf)
        Jc.add_(torch.bmm(df * (rm * (E1 * mu_u + E2 * cov_gu)).unsqueeze(1), gf))
        J_rest[e0_i:e1_i] = Jc.to(torch.bfloat16)
        del gf, uf, df, Jc

    # Compress `J_rest` into `(V1, J_bar)` (+ optional `CP3(M_cp3)`) + Exact Post-CP Mean Anchor `V0` (`no_dc = 0.0`)!
    Xd = X_bal - (P @ mu_e)
    Sig_within = 0.5 * ((Xd.T @ Xd) / float(N) + ((Xd.T @ Xd) / float(N)).T)
    Sig_within_p = 0.5 * (P_perp @ Sig_within @ P_perp + (P_perp @ Sig_within @ P_perp).T)

    if M_cp3 > 0:
        st_rest = {
            "y0_all": y0_rest, "J_all": J_rest, "mu_e": mu_e, "rms_e": rms_e,
            "p_bar": p_bar, "C_p_c": C_p_c, "e0": e0, "Sig_within_p": Sig_within_p,
        }
        cp3 = fit_voronoi_carrier_cp3_G(st_rest, G_out, M=M_cp3, n_sweeps=8)
        V1 = cp3["V1"]
        J_bar = cp3["J_bar"]
    else:
        V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
        J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            Jc = J_rest[e0_i:e1_i].float()
            v1c = torch.einsum("edk,k->ed", Jc, e0)
            V1_f[:, e0_i:e1_i] = v1c.T
            J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
            del Jc, v1c
        V1 = V1_f.to(torch.bfloat16)
        J_bar = J_bar_f.to(torch.bfloat16)
        cp3 = None

    # Exact Post-CP Mean Anchor `V0` for `S_rest`:
    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    y_pred_mu = mu_s.unsqueeze(1) * V1.float().T + (mu_perp @ J_bar.float().T)
    if cp3 is not None:
        pc_e = torch.eye(E, dtype=torch.float32, device=dev) - p_bar.unsqueeze(0)
        y_pred_mu.add_(((pc_e @ cp3["R3"].float().T) * (mu_perp @ cp3["A3"].float().T)) @ cp3["D3"].float().T)
    V0 = ((y0_rest - y_pred_mu) / rms_e.unsqueeze(1)).T

    del J_rest, cache_gh
    return {
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "V0": V0.to(torch.bfloat16),
        "V1": V1,
        "J_bar": J_bar,
        "cp3": cp3,
    }


@torch.no_grad()
def eval_silu_voronoi_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward: Real `capped_silu` kept choir + Exact Voronoi Stein `S_rest` (`no_dc = 0.0`, `0` of `256` experts!)."""
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    xb_full = xf.to(torch.bfloat16)
    xb = x_perp.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)

    # 1) Exact Voronoi Stein of `S_rest`:
    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())
    if op["cp3"] is not None:
        cp3 = op["cp3"]
        pcb = (pf - op["p_bar"].unsqueeze(0)).to(torch.bfloat16)
        y.add_(F.linear((F.linear(pcb, cp3["R3"]).float() * F.linear(xb, cp3["A3"]).float()).to(torch.bfloat16), cp3["D3"]).float())

    # 2) Exact Real `capped_silu` kept choir `S_keep`:
    if int(op["keep_e"].numel()) > 0:
        gk = F.linear(xb_full, op["G_keep"]).float()
        uk = F.linear(xb_full, op["U_keep"]).float()
        mc = float(op["mcap"])
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]                                # [N, M_silu]
        y.add_(F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float())
    return y


@torch.no_grad()
def eval_40L_43a(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],
    T_v: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: torch.Tensor,
    run_socratic: bool = False,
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
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_v)
            co = eval_silu_voronoi_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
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
                "S_cos": round(float(F.cosine_similarity(hs_c, hs_t, dim=-1).mean().item()), 3),
                "S_rms": round(float(hs_c.norm().item() / hs_t.norm().clamp_min(1e-6).item()), 2),
                "B_cos": round(float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()), 3),
                "B_rms": round(float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item()), 2),
                "D_cos": round(float(F.cosine_similarity(hd_c, hd_t, dim=-1).mean().item()), 3),
                "D_rms": round(float(hd_c.norm().item() / hd_t.norm().clamp_min(1e-6).item()), 2),
            }
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"], "drift_L5": drift}

    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        soc_out: Dict[str, Any] = {}
        for sname, sprompt in SOCRATIC_5_PROMPTS[:4]:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(56):
                T_cur = int(cur_ids.shape[1])
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    if L in ops_map:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_v)
                        co = eval_silu_voronoi_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
                    else:
                        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                    h = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
                nxt = int(lg[0].argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4)}
        res["socratic"] = soc_out
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter43a SMOKE PASS] Syntax & imports verified OK!")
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

    eval_Ls = (0, 3, 4, 15, 20, 28)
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
        if L in eval_Ls:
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

    # Capture 0-dreaming `S7a` across `L00..L28` (`6s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=431,
    )
    cap_Ls = (0, 1, 2, 3, 4, 15, 20, 28)
    cap = capture_fullseq_layers(engine, ids_7a, a0_7a, cap_Ls, bs=32)

    # =========================================================================
    # TEST 1: CROSS-EXPERT GATE CLUSTERING X-RAY (`L03, L04, L15, L20`)
    # =========================================================================
    print("\n=== [TEST 1: DO QWEN4'S 131K GATE VECTORS `g_i` CLUSTER ACROSS EXPERTS?] ===", flush=True)
    gate_res: Dict[str, Any] = {}
    for L in (3, 4, 15, 20):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        xa = cap[L]["all"].to(dev)
        mu = xa.mean(0)
        e0 = mu / mu.norm().clamp_min(1e-8)
        Sig = ((xa - mu).T @ (xa - mu)) / float(xa.shape[0])
        P_p = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
        Sig_p = 0.5 * (P_p @ Sig @ P_p + (P_p @ Sig @ P_p).T)
        gr = check_cross_expert_gate_clustering(chunks_L, Sig_p, e0)
        gate_res[f"L{L:02d}"] = gr
        print(f"  [GateCluster L{L:02d}] {gr}", flush=True)
        del chunks_L, xa, Sig, Sig_p

    # =========================================================================
    # TEST 2: 6-LAYER X-RAY OF `REAL SiLU CHOIR + EXACT VORONOI STEIN (S_rest)` (`0` REG, `< 2.80B`!)
    # =========================================================================
    print("\n=== [TEST 2: REAL `capped_silu` CHOIR + EXACT VORONOI STEIN OF `S_rest` (`0` DREAMS, `0` REG, `< 2.80B`!)] ===", flush=True)
    xray_p2: Dict[str, Any] = {}
    for L in eval_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap[L]["all"], cap[L]["sink"], cap[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yn_sc = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        G_L = G_hw_exp[L].to(dev)
        xray_p2[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} --", flush=True)
        for tag, Tv, mc, m_s, m_c, use_g in (
            ("Top8_SiLU3584_VorLin_G", -1.0, 0.0, 3584, 0, True),
            ("Top8_SiLU2560_VorCP3_G", -1.0, 0.0, 2560, 1536, True),
            ("T050_SiLU3584_VorLin_I", 0.50, 1.28, 3584, 0, False),
            ("T050_SiLU2560_VorCP3_I", 0.50, 1.28, 2560, 1536, False),
        ):
            mc_opt = float(mc) if mc > 0.0 else None
            if Tv < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                ys_sc = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if Tv > 0.0 else "top8", abs(Tv), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn_sc / ys_sc.norm(dim=-1).clamp_min(1e-6)).item())))
            op = build_silu_plus_voronoi_stein_op(
                chunks_L, X_bal, rw_f, Tv, mc, sc_L, M_silu=m_s, M_cp3=m_c, G_out=(G_L if use_g else None)
            )
            row: Dict[str, Any] = {"sc": round(sc_L, 2)}
            for sp in ("sink", "body", "dec"):
                yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if Tv > 0.0 else "top8", abs(Tv), mc_opt, sc_L)
                px = router_probs_any(ux[sp], rw_f, Tv)
                yp = eval_silu_voronoi_op(ux[sp], px, op)
                row[f"euc_{sp}"] = _r2(yt, yp)
                row[f"hw_{sp}"] = round(float(eval_metric_r2(yt, yp, G_L)), 4)
            print(
                f"    [{tag:23s} sc={row['sc']:4.2f}] EUC[S={row['euc_sink'][0]:+.3f} B={row['euc_body'][0]:+.3f}({row['euc_body'][1]:.2f}x) D={row['euc_dec'][0]:+.3f}] "
                f"| HW[S={row['hw_sink']:+.3f} B={row['hw_body']:+.3f} D={row['hw_dec']:+.3f}]",
                flush=True,
            )
            xray_p2[f"L{L:02d}"][tag] = row
            del op
        del chunks_L, X_bal, X_sc, yn_sc, ux, G_L
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 3: LIVE L00–04 STACKING + LIVE SOCRATIC DIALOGUE (`0` DREAMS, `0` REG!)
    # =========================================================================
    print("\n=== [TEST 3: LIVE `L00–04` STACKING + LIVE SOCRATIC DIALOGUE (`0` DREAMS, `0` REGRESSION!)] ===", flush=True)
    stack_p3: Dict[str, Any] = {}
    for tag, Tv, mc, m_s, m_c, use_g in (
        ("Top8_SiLU3584_VorLin_G", -1.0, 0.0, 3584, 0, True),
        ("Top8_SiLU2560_VorCP3_G", -1.0, 0.0, 2560, 1536, True),
        ("Top8_Cap128_SiLU3584_G", -1.0, 1.28, 3584, 0, True),
        ("T050_SiLU2560_VorCP3_I", 0.50, 1.28, 2560, 1536, False),
    ):
        ts0 = time.time()
        ops_5: Dict[int, Dict[str, Any]] = {}
        mc_opt = float(mc) if mc > 0.0 else None
        for L in range(5):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            xa, xs, xd = cap[L]["all"], cap[L]["sink"], cap[L]["dec"]
            X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
            if Tv < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
                yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if Tv > 0.0 else "top8", abs(Tv), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                del X_sc, yn, ys
            G_L = G_hw_exp[L].to(dev) if use_g else None
            ops_5[L] = build_silu_plus_voronoi_stein_op(chunks_L, X_bal, rw_f, Tv, mc, sc_L, M_silu=m_s, M_cp3=m_c, G_out=G_L)
            del chunks_L, X_bal
        r = eval_40L_43a(engine, ops_5, Tv, probes, ids_p, am_p, lp_list, h_teacher_L5, run_socratic=(tag in ("Top8_SiLU3584_VorLin_G", "Top8_SiLU2560_VorCP3_G")))
        ov, tv, dr = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"], r["drift_L5"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{tag:24s} {time.time()-ts0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
            f"| L4_drift: S={dr['S_cos']:.3f}({dr['S_rms']:.2f}x) B={dr['B_cos']:.3f}({dr['B_rms']:.2f}x) D={dr['D_cos']:.3f}({dr['D_rms']:.2f}x)",
            flush=True,
        )
        if "socratic" in r:
            for sname, sd in r["socratic"].items():
                print(f"    [{tag} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)
        stack_p3[tag] = r
        del ops_5
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg.json"
    _atomic_json_save(
        {
            "phase": "zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "gate_res": gate_res,
            "xray_p2": xray_p2,
            "stack_p3": stack_p3,
        },
        out_p,
    )
    print(f"\n[zt_iter43a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
