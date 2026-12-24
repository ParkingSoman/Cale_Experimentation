#!/usr/bin/env python3
"""ZT-Iter 29A: Exact 256-Expert Radial Shell (`V_rad`, `0.021B/40L`) + Traceless Perp×Perp Global Flower
+ Self-Consistent 40-Layer Residual-Highway Flow (`0` Tokens, `0` Dreams, `0` Regression, `0` Pruning, `0` Band Splits)!

Solves the MASSIVE `-3.016 (L04) / -2.145 (L15) / -0.639 (L20)` missing-energy discovery from ZT-Iter 28B:
  In ZT-Iter 28B, `Cov(p)` (`K=32, r=32`) ALREADY matched `96%-100%` of ALL 256 experts on `Car1`,
  and `L20-39` ALREADY hit `61.1% ch (110% teacher) / 50.0% t1 / 0.542 p / +2.59 m` with 0 tokens!
  Why did `Car1Ex256` score `-3.016` on `L04` while `OrthDeg1 = Car1 + Q_⊥` scored `+0.938`?
  BECAUSE on RMSNorm'd inputs (`||x||^2 = s^2 + ||x_⊥||^2 = const`), the perpendicular quadratic
  `Q_⊥(x_⊥) = sum c1 d (g_⊥^T x_⊥)(u_⊥^T x_⊥)` has a GIGANTIC NON-ZERO RADIAL SHELL MEAN
  `E[Q_⊥(x_⊥) | p] = sum c1 d (g_⊥^T Σ_⊥ u_⊥)` (`~200%` of total layer output energy!) that cancels against `s^2 V2`!

EXACT ZERO-DC ALGEBRAIC DECOMPOSITION (`0.021B/40L` FOR ALL 256 EXPERTS!):
  `Q_⊥(x_⊥) = r^2(x) * (V_rad @ p_L(x))  +  Q̃_⊥(x_⊥)`
  where:
    - `V_rad_Sig[:, e] = sum_c s_L c1[e,c] d[e,c] (g_⊥^T Σ_⊥ u_⊥)` (exact `N(0, Σ_⊥)` radial shell, ALL 256 experts exact!)
    - `V_rad_Iso[:, e] = sum_c s_L c1[e,c] d[e,c] (g_⊥^T u_⊥) / (D-1)` (exact isotropic sphere shell, pure weights!)
    - `r_full^2(x) = ||x||^2 / (||μ_L||^2 + tr(Σ_⊥))` (`= 1.0` on RMSNorm sphere, `= 0.0` at `x = 0` -> 100% `no_dc`!)
    - `r_perp^2(x) = ||x_⊥||^2 / tr(Σ_⊥)` (`= 0.0` at `x = 0` -> 100% `no_dc`!)
    - `Q̃_⊥(x_⊥)` is the PURE ZERO-MEAN TRACELESS perpendicular quadratic projected onto our Global Highway Flower!

PLUS Shonu's Residual-Highway Unification:
  - Step A (20s): 4-layer exact autopsy (`L04, L15, L20, L28`) verifying `V_rad_Sig` vs `V_rad_Iso`, `r_full^2` vs `r_perp^2`,
    and Traceless Perp×Perp Flower (`K=1` AND `K_q=16` centered `Cov(p)` router modes on petals!).
  - Step B (90s): Full 40-layer end-to-end build & eval (`< 2.81B` with ZERO backbone SVD!) comparing:
    (1) Isolated `G0_T16` Teacher-Highway moments vs
    (2) **TRUE SELF-CONSISTENT COMPRESSED RESIDUAL-HIGHWAY FLOW (`L = 0 -> 39`)**, where Layer `L` is computed
        inside the ACTUAL 4-lane residual highway state `H_L` produced by compressed layers `0..L-1`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter12_autopsy_iter11_and_soft050_oracle import QUICK_SOCRATIC_PROMPTS  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter23a_algebraic_deg2_choir_compression_xray import build_zero_token_continuous_t16_flows  # noqa: E402
from zt_iter27b_40L_full2048_global_highway_flower_eval import (  # noqa: E402
    G0_40L_MOMENTS_CACHE,
    compute_petal_gram,
)
from zt_iter28a_40L_full256_router_gated_global_flower import (  # noqa: E402
    GLOBAL_FLOWER_CACHE,
    compute_hermite_c012_0tok,
)
from zt_iter28b_exact_carrier_perp_and_covp_flower import (  # noqa: E402
    _sig_perp_sqrt,
    _weighted_lowrank_factor,
    compute_0tok_centered_covp,
)


@torch.no_grad()
def build_layer_radial_carrier_flower_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    c0_all: torch.Tensor,            # [E, C] fp32
    c1_all: torch.Tensor,            # [E, C] fp32
    sc_L: float,
    mu_L: torch.Tensor,              # [D] fp32
    Sig_L: torch.Tensor,             # [D, D] fp32
    cov_info: Dict[str, Any],        # from `compute_0tok_centered_covp`
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],
    G_tab: List[List[torch.Tensor]],
    K_r: int = 32,
    r_m: int = 32,
    n_petals: int = 4,
    K_q: int = 16,
    r_q: int = 16,
    store_on_gpu: bool = True,
) -> Dict[str, Any]:
    """Build exact 0-token Carrier-Perp + Exact-256 `(V1, V2, V_rad_sig, V_rad_iso)` + Centered `Cov(p)`
    + Traceless Perp×Perp Global Flower (`K_q` router modes!) for Layer `L`!"""
    dev = c0_all.device
    E, C = int(c0_all.shape[0]), int(c0_all.shape[1])
    D = int(mu_L.shape[0])
    B = min(n_petals, len(AB_global))
    mu_norm = float(mu_L.norm().clamp_min(1e-8).item())
    e0 = mu_L / mu_norm
    p_bar = cov_info["p_bar"]
    U_cov = cov_info["U_cov"][:, : max(K_r, K_q)]
    K_use = min(K_r, int(U_cov.shape[1]))
    Kq_use = min(K_q, int(U_cov.shape[1]))

    # Exact `Sig_⊥ = P_⊥ Sig_L P_⊥` and its trace `tr_sig_perp = E[||x_⊥||^2]` and `E[||x||^2]`:
    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
    Sig_perp = P_perp @ Sig_L @ P_perp
    Sig_perp = 0.5 * (Sig_perp + Sig_perp.T)
    tr_sig_perp = float(torch.diagonal(Sig_perp).sum().clamp_min(1e-8).item())
    e_x2_full = float(mu_norm * mu_norm + tr_sig_perp)

    V1 = torch.zeros((D, E), dtype=torch.float32, device=dev)
    V2 = torch.zeros((D, E), dtype=torch.float32, device=dev)
    V_rad_sig = torch.zeros((D, E), dtype=torch.float32, device=dev)  # exact `E[Q_⊥ | p]` under `N(0, Σ_⊥)`!
    V_rad_iso = torch.zeros((D, E), dtype=torch.float32, device=dev)  # exact sphere trace `sum c1 d (g_⊥·u_⊥) / (D-1)`!

    W_eff_bar = torch.zeros((D, D), dtype=torch.float32, device=dev)
    W_crs_bar = torch.zeros((D, D), dtype=torch.float32, device=dev)
    dW_eff = torch.zeros((K_use, D, D), dtype=torch.float32, device=dev)
    dW_crs = torch.zeros((K_use, D, D), dtype=torch.float32, device=dev)

    Y_perp_bar = torch.zeros((B, D, D), dtype=torch.float32, device=dev)
    Y_perp_cov = torch.zeros((B, Kq_use, D, D), dtype=torch.float32, device=dev) if (B > 0 and Kq_use > 0) else None

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        c0 = c0_all[e0_i:e1_i]
        c1 = c1_all[e0_i:e1_i]
        pb_c = p_bar[e0_i:e1_i]
        Uc = U_cov[e0_i:e1_i, :K_use]
        Ucq = U_cov[e0_i:e1_i, :Kq_use]

        g_par = torch.einsum("ecd,d->ec", gf, e0)
        u_par = torch.einsum("ecd,d->ec", uf, e0)
        g_perp = gf - g_par.unsqueeze(-1) * e0.view(1, 1, D)
        u_perp = uf - u_par.unsqueeze(-1) * e0.view(1, 1, D)

        # 1) EXACT 256-expert Carrier `(V1, V2)` AND Radial Shell `(V_rad_sig, V_rad_iso)`!
        V1[:, e0_i:e1_i] = torch.einsum("edc,ec->de", df, c0 * u_par)
        V2[:, e0_i:e1_i] = torch.einsum("edc,ec->de", df, c1 * g_par * u_par)
        gSu_perp = (torch.einsum("ecd,dk->eck", g_perp, Sig_perp) * u_perp).sum(dim=-1)  # [Ec, C]
        gu_perp = (g_perp * u_perp).sum(dim=-1)                                          # [Ec, C]
        V_rad_sig[:, e0_i:e1_i] = torch.einsum("edc,ec->de", df, c1 * gSu_perp)
        V_rad_iso[:, e0_i:e1_i] = torch.einsum("edc,ec->de", df, c1 * gu_perp) * (tr_sig_perp / max(float(D - 1), 1.0))

        # 2) EXACT per-expert `W_eff_e` & `W_crs_e` -> `p_bar` + `K_use` centered `Cov(p)` modes:
        c_ef0 = c0 + mu_norm * c1 * g_par
        W_eff_e = torch.bmm(df * c_ef0.unsqueeze(1), u_perp)
        W_eff_e.add_(torch.bmm(df * (mu_norm * c1 * u_par).unsqueeze(1), g_perp))
        W_crs_e = torch.bmm(df * (c1 * g_par).unsqueeze(1), u_perp)
        W_crs_e.add_(torch.bmm(df * (c1 * u_par).unsqueeze(1), g_perp))

        W_eff_flat = W_eff_e.reshape(Ec, D * D)
        W_crs_flat = W_crs_e.reshape(Ec, D * D)
        W_eff_bar.add_((pb_c @ W_eff_flat).view(D, D))
        W_crs_bar.add_((pb_c @ W_crs_flat).view(D, D))
        dW_eff.add_((Uc.T @ W_eff_flat).view(K_use, D, D))
        dW_crs.add_((Uc.T @ W_crs_flat).view(K_use, D, D))
        del W_eff_e, W_crs_e, W_eff_flat, W_crs_flat

        # 3) Raw Perp×Perp Flower projection (`p_bar` + `Kq_use` centered `Cov(p)` router modes!)
        if B > 0:
            gp_f = g_perp.reshape(-1, D)
            up_f = u_perp.reshape(-1, D)
            df_flat = df.permute(0, 2, 1).reshape(-1, D)
            for b in range(B):
                Ab, Bb = AB_global[b]
                zb = (gp_f @ Ab.T) * (up_f @ Bb.T)  # [Ec*C, D]
                w_bar = (pb_c.unsqueeze(1) * c1).reshape(-1)
                Y_perp_bar[b].addmm_((df_flat * w_bar.unsqueeze(1)).T, zb)
                if Y_perp_cov is not None:
                    # Fast batched per-expert contraction `M_e = bmm(df, zb_e * c1_e)` -> `Ucq.T @ M_e` (`0.02s`!)
                    zb_e = zb.view(Ec, C, D) * c1.unsqueeze(-1)
                    M_e = torch.bmm(df, zb_e).reshape(Ec, D * D)
                    Y_perp_cov[b].add_((Ucq.T @ M_e).view(Kq_use, D, D))
                    del zb_e, M_e
                del zb
            del gp_f, up_f, df_flat
        del gf, uf, df, g_perp, u_perp

    # Exact `Sig_⊥`-weighted low-rank compression of `dW_eff`, `dW_crs`:
    L_sig = _sig_perp_sqrt(Sig_L, e0)
    B_eff, A_eff = _weighted_lowrank_factor(dW_eff, L_sig, r_m)
    B_crs, A_crs = _weighted_lowrank_factor(dW_crs, L_sig, r_m)
    del dW_eff, dW_crs, L_sig

    # EXACT TRACELESS SUBTRACTION + Block Petal Gram Deflation for `Q̃_⊥(x_⊥) = Q_⊥(x_⊥) - (||x_⊥||^2 / tr_sig_perp) V_rad_sig p`:
    # Projection of `(v_rad / tr_sig_perp) * (x_⊥^T P_⊥ x_⊥)` onto petal `b` is `(v_rad / tr_sig_perp) * diag(A_b P_⊥ B_b^T)^T`!
    D_perp_bar = torch.empty((B, D, D), dtype=torch.float32, device=dev)
    B_pet_cov: List[torch.Tensor] = []
    A_pet_cov: List[torch.Tensor] = []
    vrad_bar = V_rad_sig @ p_bar                                # [D]
    vrad_cov = V_rad_sig @ U_cov[:, :Kq_use]                    # [D, Kq_use]

    # Store full-precision `D_cov_full` only across `b = 0..B-1` for exact deflation, then low-rank to `r_q`!
    D_cov_prev: List[torch.Tensor] = []
    for b in range(B):
        Ab, Bb = AB_global[b]
        # Exact `diag(A_b P_⊥ B_b^T)` = `sum_d A_b[i,d] B_b[i,d] - (A_b e0)[i] * (B_b e0)[i]`:
        diag_ab_perp = (Ab * Bb).sum(dim=1) - (Ab @ e0) * (Bb @ e0)  # [D]
        Db = Y_perp_bar[b] - torch.outer(vrad_bar / tr_sig_perp, diag_ab_perp)
        for j in range(b):
            Db.sub_(D_perp_bar[j] @ G_tab[b][j].T)
        D_perp_bar[b] = Db

        if Y_perp_cov is not None:
            Dk = Y_perp_cov[b] - torch.einsum("dk,a->kda", vrad_cov / tr_sig_perp, diag_ab_perp)
            for j in range(b):
                Gt = G_tab[b][j].T
                for k in range(Kq_use):
                    Dk[k].sub_(D_cov_prev[j][k] @ Gt)
            D_cov_prev.append(Dk)
            # Compress each centered petal router mode `k` to rank `r_q` via fast `svd_lowrank`!
            r_qu = min(r_q, D)
            qq = min(D, r_qu + 8)
            Bk_all = torch.empty((Kq_use, D, r_qu), dtype=torch.float32, device=dev)
            Ak_all = torch.empty((Kq_use, r_qu, D), dtype=torch.float32, device=dev)
            for k in range(Kq_use):
                U, S, V = torch.svd_lowrank(Dk[k], q=qq, niter=2)
                Bk_all[k] = U[:, :r_qu] * S[:r_qu].unsqueeze(0)
                Ak_all[k] = V[:, :r_qu].T
            B_pet_cov.append(Bk_all)
            A_pet_cov.append(Ak_all)
    del Y_perp_bar, Y_perp_cov, D_cov_prev

    tgt = dev if store_on_gpu else torch.device("cpu")
    return {
        "e0": e0.to(dtype=torch.float32, device=tgt),
        "mu_norm": mu_norm,
        "tr_sig_perp": tr_sig_perp,
        "e_x2_full": e_x2_full,
        "p_bar": p_bar.to(dtype=torch.float32, device=tgt),
        "U_cov": U_cov.to(dtype=torch.float32, device=tgt),
        "V1": V1.to(dtype=torch.bfloat16, device=tgt),
        "V2": V2.to(dtype=torch.bfloat16, device=tgt),
        "V_rad_sig": V_rad_sig.to(dtype=torch.bfloat16, device=tgt),
        "V_rad_iso": V_rad_iso.to(dtype=torch.bfloat16, device=tgt),
        "W_eff_bar": W_eff_bar.to(dtype=torch.bfloat16, device=tgt),
        "W_crs_bar": W_crs_bar.to(dtype=torch.bfloat16, device=tgt),
        "B_eff": B_eff.to(dtype=torch.bfloat16, device=tgt),
        "A_eff": A_eff.to(dtype=torch.bfloat16, device=tgt),
        "B_crs": B_crs.to(dtype=torch.bfloat16, device=tgt),
        "A_crs": A_crs.to(dtype=torch.bfloat16, device=tgt),
        "D_perp_bar": D_perp_bar.to(dtype=torch.bfloat16, device=tgt),
        "B_pet_cov": torch.stack(B_pet_cov, dim=0).to(dtype=torch.bfloat16, device=tgt) if B_pet_cov else None,
        "A_pet_cov": torch.stack(A_pet_cov, dim=0).to(dtype=torch.bfloat16, device=tgt) if A_pet_cov else None,
    }


@torch.no_grad()
def eval_radial_carrier_flower_forward(
    x_flat: torch.Tensor,            # [N, D] fp32 on GPU
    p_x: torch.Tensor,               # [N, E] fp32 on GPU
    op: Dict[str, Any],
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],
    K_eff: int,
    K_crs: int,
    r_use: int,
    n_petals: int,
    K_q: int = 0,
    rad_mode: str = "sig_perp",      # "none", "sig_perp", "sig_full", "iso_perp"
    exact_v: bool = True,
) -> torch.Tensor:
    """Blazing-fast 100% GPU-resident Exact Radial-Shell + Carrier-Perp + `Cov(p)` + Traceless Perp×Perp Flower!"""
    e0 = op["e0"]
    mu_norm = float(op["mu_norm"])
    s = x_flat @ e0
    s_col = s.unsqueeze(1)
    ds_col = (s - mu_norm).unsqueeze(1)
    x_perp = x_flat - s_col * e0.unsqueeze(0)

    p_v = p_x if exact_v else op["p_bar"].unsqueeze(0).expand_as(p_x)
    y = s_col * (p_v @ op["V1"].float().T) + (s_col * s_col) * (p_v @ op["V2"].float().T)

    # EXACT 256-expert Radial Shell `r^2(x) * (V_rad @ p(x))` (`100% no_dc` since `r^2(0) == 0`!)
    if rad_mode == "sig_perp":
        r2 = (x_perp.pow(2).sum(dim=1, keepdim=True)) / float(op["tr_sig_perp"])
        y.add_(r2 * (p_v @ op["V_rad_sig"].float().T))
    elif rad_mode == "sig_full":
        r2 = (x_flat.pow(2).sum(dim=1, keepdim=True)) / float(op["e_x2_full"])
        y.add_(r2 * (p_v @ op["V_rad_sig"].float().T))
    elif rad_mode == "iso_perp":
        r2 = (x_perp.pow(2).sum(dim=1, keepdim=True)) / float(op["tr_sig_perp"])
        y.add_(r2 * (p_v @ op["V_rad_iso"].float().T))

    # Exact `p_bar` full-rank `W_eff_bar x_⊥ + (s - ||μ||) W_crs_bar x_⊥`:
    y.addmm_(x_perp, op["W_eff_bar"].float().T)
    y.add_(ds_col * (x_perp @ op["W_crs_bar"].float().T))

    # Centered `Cov(p)` router modes on `W_eff` & `W_crs`:
    K_max_need = max(K_eff, K_crs, K_q if n_petals > 0 else 0)
    beta = None
    if K_max_need > 0:
        beta = (p_x - op["p_bar"].unsqueeze(0)) @ op["U_cov"][:, :K_max_need]
        if K_eff > 0 and r_use > 0:
            Ae = op["A_eff"][:K_eff, :r_use, :].float()
            Be = op["B_eff"][:K_eff, :, :r_use].float()
            h_e = torch.einsum("nd,krd->nkr", x_perp, Ae) * beta[:, :K_eff].unsqueeze(-1)
            y.add_(torch.einsum("nkr,kdr->nd", h_e, Be))
        if K_crs > 0 and r_use > 0:
            Ac = op["A_crs"][:K_crs, :r_use, :].float()
            Bc = op["B_crs"][:K_crs, :, :r_use].float()
            h_c = torch.einsum("nd,krd->nkr", x_perp, Ac) * (beta[:, :K_crs] * ds_col).unsqueeze(-1)
            y.add_(torch.einsum("nkr,kdr->nd", h_c, Bc))

    # Pure Traceless Perp×Perp Global Flower petals (`b = 0..n_petals-1`, `p_bar` + `K_q` router modes!):
    for b in range(n_petals):
        Ab, Bb = AB_global[b]
        zb = (x_perp @ Ab.T) * (x_perp @ Bb.T)
        y.addmm_(zb, op["D_perp_bar"][b].float().T)
        if K_q > 0 and op["B_pet_cov"] is not None and beta is not None:
            Aq = op["A_pet_cov"][b, :K_q].float()              # [Kq, rq, D]
            Bq = op["B_pet_cov"][b, :K_q].float()              # [Kq, D, rq]
            hq = torch.einsum("nd,krd->nkr", zb, Aq) * beta[:, :K_q].unsqueeze(-1)
            y.add_(torch.einsum("nkr,kdr->nd", hq, Bq))
    return y


@torch.no_grad()
def eval_40L_e2e(
    engine: Any,
    ops: List[Dict[str, Any]],
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],
    replace_layers: Set[int],
    K_eff: int,
    K_crs: int,
    r_use: int,
    n_petals: int,
    K_q: int,
    rad_mode: str,
    exact_v: bool,
    T_unif: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    run_socratic: bool = False,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    for L in range(R):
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
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in replace_layers:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_unif)
            co = eval_radial_carrier_flower_forward(
                mf.float(), p_x, ops[L], AB_global, K_eff, K_crs, r_use, n_petals, K_q, rad_mode, exact_v
            ).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"]}

    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        soc_out: Dict[str, Any] = {}
        for sname, sprompt in QUICK_SOCRATIC_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(48):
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
                    ao = (
                        layer.linear_attn(a_in, cache=cache, attention_mask=conv_s)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    if L in replace_layers:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_unif)
                        co = eval_radial_carrier_flower_forward(
                            mf.float(), p_x, ops[L], AB_global, K_eff, K_crs, r_use, n_petals, K_q, rad_mode, exact_v
                        ).to(engine.dtype)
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
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            soc_out[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4), "n_tok": len(gen_ids)}
        res["socratic"] = soc_out
    return res


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(291)
    # Verify: (1) Exact `no_dc = 0.0` for all `rad_mode`s;
    #         (2) Exact `E[r_perp^2 * V_rad_sig] == E[Q_⊥(x_⊥)]` on Gaussian `x_⊥ ~ N(0, Σ_⊥)`;
    #         (3) Exact Traceless Perp×Perp subtraction `diag(A_b P_⊥ B_b^T)` matches brute-force tensor subtraction!
    D, E, C, B = 12, 6, 8, 2
    rw = torch.randn(E, D) * 0.3
    mu = torch.randn(D) * 1.5
    A_s = torch.randn(D, D) * 0.3
    Sig = A_s @ A_s.T + 0.2 * torch.eye(D)
    cov = compute_0tok_centered_covp(rw, mu, Sig, T_unif=0.75, K_max=E, n_samples=4096, seed=291)
    AB_list = [(torch.linalg.qr(torch.randn(D, D))[0], torch.linalg.qr(torch.randn(D, D))[0]) for _ in range(B)]
    G_tab = compute_petal_gram(AB_list)
    chunks = [{
        "e0": 0, "e1": E,
        "g_full": torch.randn(E, C, D) * 0.3,
        "u_full": torch.randn(E, C, D) * 0.3,
        "dn_full": torch.randn(E, D, C) * 0.3,
    }]
    c0 = torch.randn(E, C) * 0.5
    c1 = torch.randn(E, C) * 0.5
    op = build_layer_radial_carrier_flower_op(
        chunks, c0, c1, 1.0, mu, Sig, cov, AB_list, G_tab, K_r=E, r_m=D, n_petals=B, K_q=E, r_q=D, store_on_gpu=False
    )

    # 1) Check exact `no_dc = 0.0`!
    p0 = torch.full((1, E), 1.0 / E)
    for rm in ("none", "sig_perp", "sig_full", "iso_perp"):
        y0 = eval_radial_carrier_flower_forward(torch.zeros((1, D)), p0, op, AB_list, E, E, D, B, E, rad_mode=rm)
        assert float(y0.abs().max().item()) == 0.0, f"no_dc violated for {rm}"

    # 2) Check exact traceless subtraction `D_perp_bar[0]` matches brute-force `(T_bar - T_rad_bar)` projected onto `AB_list[0]`!
    e0 = mu / mu.norm()
    P_perp = torch.eye(D) - torch.outer(e0, e0)
    Sig_p = P_perp @ Sig @ P_perp
    tr_sp = float(torch.diagonal(Sig_p).sum().item())
    T_bar = torch.zeros((D, D, D))
    for e in range(E):
        pb = float(cov["p_bar"][e].item())
        for c in range(C):
            gp = P_perp @ chunks[0]["g_full"][e, c]
            up = P_perp @ chunks[0]["u_full"][e, c]
            T_bar.add_(pb * c1[e, c] * torch.einsum("o,i,j->oij", chunks[0]["dn_full"][e, :, c], gp, up))
    vrad_b = op["V_rad_sig"].float() @ cov["p_bar"]
    T_traceless = T_bar - torch.einsum("o,ij->oij", vrad_b / tr_sp, P_perp)
    A0, B0 = AB_list[0]
    D0_brute = (torch.matmul(A0.unsqueeze(0), T_traceless) * B0.unsqueeze(0)).sum(dim=-1)
    rel_err = float((D0_brute - op["D_perp_bar"][0].float()).norm().item() / D0_brute.norm().clamp_min(1e-8).item())
    assert rel_err < 0.01, f"Traceless subtraction mismatch: {rel_err}"
    print(f"[zt_iter29a SMOKE PASS] Exact Radial-Shell Traceless Flower rel_err={rel_err:.5f}, no_dc=0.0 OK!")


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
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    m40 = torch.load(str(G0_40L_MOMENTS_CACHE), map_location="cpu", weights_only=False)
    mu_by_L, Sig_by_L, sc_by_L = m40["mu_by_L"], m40["Sig_by_L"], m40["sc_by_L"]
    gf_cache = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)
    AB_global = [(a.to(dev), b.to(dev)) for a, b in gf_cache["AB_global"]]
    G_hw_exp = gf_cache["G_hw_exp"]
    G_tab = compute_petal_gram(AB_global)
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False) if BENCH_4L_CACHE.exists() else None
    print(f"[zt_iter29a] Loaded caches in {time.time()-t0:.1f}s!", flush=True)

    # =========================================================================
    # STEP A (20s): 4-LAYER EXACT RADIAL-SHELL AUTOPSY (`L04, L15, L20, L28`) — ZERO TOKENS!
    # =========================================================================
    micro_4L: Dict[str, Any] = {}
    if bench4 is not None:
        print("\n=== [STEP A: 4-LAYER EXACT RADIAL-SHELL AUTOPSY (V_rad + CARRIER-PERP + TRACELESS FLOWER!)] ===", flush=True)
        for L in PROBE_LAYERS:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            mu_L, Sig_L, G_hw_L = mu_by_L[L].to(dev), Sig_by_L[L].to(dev), G_hw_exp[L].to(dev)
            L_hw = metric_sqrt(G_hw_L, eps_rel=1e-4)
            c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
            cov_L = compute_0tok_centered_covp(rw_f, mu_L, Sig_L, T_UNIF, K_max=64, seed=291 + L)
            op_L = build_layer_radial_carrier_flower_op(
                chunks_L, c0_L, c1_L, sc_by_L[L], mu_L, Sig_L, cov_L, AB_global, G_tab,
                K_r=64, r_m=64, n_petals=4, K_q=16, r_q=16, store_on_gpu=True,
            )

            ev_L = bench4["eval_by_L"][L]
            bsplits = {"ReasBody": ev_L["x_reas_body"], "ReasDec": ev_L["x_reas_dec"], "SealedDec": ev_L["x_sealed_dec"]}
            splits_L = {}
            for sname, xv_cpu in bsplits.items():
                X_ev = xv_cpu.float().to(dev)
                Y_sm = eval_chunks_mode(chunks_L, X_ev, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_by_L[L])
                p_ev = router_probs_any(X_ev, rw_f, T_UNIF)

                y_norad = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 0, 0, "none", True)
                y_sp = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 0, 0, "sig_perp", True)
                y_sf = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 0, 0, "sig_full", True)
                y_ip = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 0, 0, "iso_perp", True)
                y_k1_sf = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 0, 0, 0, 0, 0, "sig_full", False)
                y_sf_b4 = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 4, 0, "sig_full", True)
                y_sf_b4q = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 4, 16, "sig_full", True)
                y_sp_b4q = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 32, 32, 32, 4, 16, "sig_perp", True)
                y_c64_b4q = eval_radial_carrier_flower_forward(X_ev, p_ev, op_L, AB_global, 64, 64, 64, 4, 16, "sig_full", True)

                splits_L[sname] = {
                    "NoRad_hw": round(eval_metric_r2(Y_sm, y_norad, L_hw), 4),
                    "SigPerp_hw": round(eval_metric_r2(Y_sm, y_sp, L_hw), 4),
                    "SigFull_hw": round(eval_metric_r2(Y_sm, y_sf, L_hw), 4),
                    "SigFull_I": round(eval_metric_r2(Y_sm, y_sf, None), 4),
                    "IsoPerp_hw": round(eval_metric_r2(Y_sm, y_ip, L_hw), 4),
                    "K1_SigFull_hw": round(eval_metric_r2(Y_sm, y_k1_sf, L_hw), 4),
                    "SigFull_B4_hw": round(eval_metric_r2(Y_sm, y_sf_b4, L_hw), 4),
                    "SigFull_B4q16_hw": round(eval_metric_r2(Y_sm, y_sf_b4q, L_hw), 4),
                    "SigFull_B4q16_I": round(eval_metric_r2(Y_sm, y_sf_b4q, None), 4),
                    "SigPerp_B4q16_hw": round(eval_metric_r2(Y_sm, y_sp_b4q, L_hw), 4),
                    "Cov64_B4q16_hw": round(eval_metric_r2(Y_sm, y_c64_b4q, L_hw), 4),
                }
            micro_4L[f"L{L:02d}"] = splits_L
            sb, sd = splits_L["ReasBody"], splits_L["SealedDec"]
            print(
                f"  [L{L:02d}] ReasBody(hw): NoRad={sb['NoRad_hw']:+.3f} -> "
                f"SigPerp={sb['SigPerp_hw']:+.3f} SigFull={sb['SigFull_hw']:+.3f} (I={sb['SigFull_I']:+.3f}) "
                f"IsoPerp={sb['IsoPerp_hw']:+.3f} K1_SF={sb['K1_SigFull_hw']:+.3f} | "
                f"+B4={sb['SigFull_B4_hw']:+.3f} +B4q16={sb['SigFull_B4q16_hw']:+.3f} (I={sb['SigFull_B4q16_I']:+.3f}) "
                f"C64+B4q16={sb['Cov64_B4q16_hw']:+.3f} | "
                f"SD: SF={sd['SigFull_hw']:+.3f} +B4q16={sd['SigFull_B4q16_hw']:+.3f} SP+B4q16={sd['SigPerp_B4q16_hw']:+.3f}",
                flush=True,
            )
            del chunks_L, op_L
        torch.cuda.empty_cache()

    # Pick cleanest winning radial mode purely by 0-token geometry? No — test BOTH `sig_full` and `sig_perp` cleanly!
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

    eval_table: Dict[str, Any] = {}

    def _run_log(cname: str, ops: List[Dict[str, Any]], rep_set: Set[int], ke: int, kc: int, ru: int, npet: int, kq: int, rmode: str, exv: bool, do_soc: bool) -> None:
        tc = time.time()
        r = eval_40L_e2e(
            engine, ops, AB_global, rep_set, ke, kc, ru, npet, kq, rmode, exv, T_UNIF,
            probes, ids_p, am_p, lp_list, run_socratic=do_soc,
        )
        ov = r["probes"]["overall_reasoning"]
        tv = r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{cname:42s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(Ded={de['top1_acc']:.2f} CF={cf['top1_acc']:.2f} CS={cs['top1_acc']:.2f}) "
            f"| TRIV: t1={tv['top1_acc']:.3f} p={tv['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
            flush=True,
        )
        if do_soc and "socratic" in r:
            for sn, sv in r["socratic"].items():
                print(f"      [Socratic {sn:14s} rep4={sv['rep4']:.2f}] {sv['text'][:140]!r}", flush=True)
        eval_table[cname] = r

    # =========================================================================
    # STEP B1 (~45s): ISOLATED TEACHER-HIGHWAY MOMENTS BUILD ACROSS ALL 40 LAYERS (`K=32, r=32, B=4, Kq=16`)!
    # =========================================================================
    print("\n=== [STEP B1: BUILDING ALL 40 LAYERS — RADIAL SHELL + CARRIER-PERP + Cov(p) + TRACELESS FLOWER (ISOLATED MOMENTS)] ===", flush=True)
    tb1 = time.time()
    ops_iso: List[Dict[str, Any]] = []
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        mu_L, Sig_L = mu_by_L[L].to(dev), Sig_by_L[L].to(dev)
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
        cov_L = compute_0tok_centered_covp(rw_f, mu_L, Sig_L, T_UNIF, K_max=32, seed=291 + L)
        ops_iso.append(
            build_layer_radial_carrier_flower_op(
                chunks_L, c0_L, c1_L, sc_by_L[L], mu_L, Sig_L, cov_L, AB_global, G_tab,
                K_r=32, r_m=32, n_petals=4, K_q=16, r_q=16, store_on_gpu=True,
            )
        )
        del chunks_L, c0_L, c1_L
        if (L + 1) % 10 == 0:
            print(f"  [StepB1 Isolated 40L] L{L:02d}/39 built | vram={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-tb1:.1f}s)", flush=True)

    print("\n--- [STEP B1 END-TO-END 40L EVALS (EXACT RADIAL SHELL V_rad + Cov(p) + TRACELESS FLOWER!)] ---", flush=True)
    _run_log("B1_L20_39_RadSF_Cov32_2.43B_eq", ops_iso, set(range(20, 40)), 32, 32, 32, 0, 0, "sig_full", True, False)
    _run_log("B2_L10_39_RadSF_Cov32", ops_iso, set(range(10, 40)), 32, 32, 32, 0, 0, "sig_full", True, False)
    _run_log("B3_L10_39_RadSF_Cov32_B4q16", ops_iso, set(range(10, 40)), 32, 32, 32, 4, 16, "sig_full", True, False)
    _run_log("B4_L00_09_RadSF_Cov32", ops_iso, set(range(0, 10)), 32, 32, 32, 0, 0, "sig_full", True, False)
    _run_log("B5_L00_09_RadSF_Cov32_B4q16", ops_iso, set(range(0, 10)), 32, 32, 32, 4, 16, "sig_full", True, False)
    _run_log("B6_Full40L_RadSF_K1_2.47B", ops_iso, set(range(40)), 0, 0, 0, 0, 0, "sig_full", False, False)
    _run_log("B7_Full40L_RadSF_Cov32_2.80B", ops_iso, set(range(40)), 32, 32, 32, 0, 0, "sig_full", True, True)
    _run_log("B8_Full40L_RadSP_Cov32_2.80B", ops_iso, set(range(40)), 32, 32, 32, 0, 0, "sig_perp", True, False)
    _run_log("B9_Full40L_RadIso_Cov32_2.80B", ops_iso, set(range(40)), 32, 32, 32, 0, 0, "iso_perp", True, False)
    _run_log("B10_Full40L_RadSF_Cov32_B2q16_3.24B", ops_iso, set(range(40)), 32, 32, 32, 2, 16, "sig_full", True, True)
    _run_log("B11_Full40L_RadSF_Cov32_B4q16_3.66B", ops_iso, set(range(40)), 32, 32, 32, 4, 16, "sig_full", True, True)

    del ops_iso
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP B2 (~65s): SHONU'S TRUE SELF-CONSISTENT RESIDUAL-HIGHWAY FLOW (`L = 0 -> 39`, `0` TOKENS!)
    # Each layer L is calculated inside the ACTUAL 4-lane residual highway state `H_L` produced by compressed `0..L-1`!
    # =========================================================================
    print("\n=== [STEP B2: TRUE SELF-CONSISTENT COMPRESSED RESIDUAL-HIGHWAY FLOW (L = 0 -> 39, 0 TOKENS!)] ===", flush=True)
    tb2 = time.time()
    n_seqs = 128
    X_t16 = build_zero_token_continuous_t16_flows(engine.embed_tokens.weight.data, n_seqs=n_seqs, seq_len=16, rho=0.5, seed=291)
    bs = 32
    hc_buf = [X_t16[i0 : min(i0 + bs, n_seqs)].repeat(1, 1, HC).to(torch.float16).cpu() for i0 in range(0, n_seqs, bs)]
    ops_sc: List[Dict[str, Any]] = []
    hw_drift_log: List[Dict[str, Any]] = []

    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)

        # 1) Pass the ACTUAL compressed 4-lane highway state `hc_buf` through Layer L's Attention + MLP HC!
        m_cap = []
        step_cache = []
        for k, i0 in enumerate(range(0, n_seqs, bs)):
            i1 = min(i0 + bs, n_seqs)
            bs_k = i1 - i0
            bi = torch.zeros((bs_k, 16), dtype=torch.long, device=dev)
            ba = torch.ones((bs_k, 16), dtype=torch.long, device=dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            h = hc_buf[k].to(dev, dtype=engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            m_cap.append(m_in[:, 1:, :].reshape(-1, D).float())
            step_cache.append((bs_k, m_in.cpu(), hm.cpu(), mi.cpu()))
            del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa

        # 2) Compute TRUE self-consistent 0-token `(mu_sc, Sig_sc, sc_sc, Cov_p_sc)` directly on the compressed highway!
        xg = torch.cat(m_cap, dim=0)
        mu_sc = xg.mean(dim=0)
        xc = xg - mu_sc.unsqueeze(0)
        Sig_sc = (xc.T @ xc) / float(xg.shape[0])
        yr = eval_true_top8_chunks(chunks_L, xg[:768], rw_f)
        ys = eval_chunks_mode(chunks_L, xg[:768], rw_f, "soft", T_UNIF, MCAP_UNIF, 1.0)
        sc_sc = min(10.0, max(0.5, float(yr.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        cos_mu = float(F.cosine_similarity(mu_sc.unsqueeze(0), mu_by_L[L].to(dev).unsqueeze(0)).item())

        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_sc, Sig_sc, MCAP_UNIF)
        cov_L = compute_0tok_centered_covp(rw_f, mu_sc, Sig_sc, T_UNIF, K_max=32, seed=291 + L)
        op_L = build_layer_radial_carrier_flower_op(
            chunks_L, c0_L, c1_L, sc_sc, mu_sc, Sig_sc, cov_L, AB_global, G_tab,
            K_r=32, r_m=32, n_petals=4, K_q=16, r_q=16, store_on_gpu=True,
        )
        ops_sc.append(op_L)

        # 3) Advance the 4-lane highway state `hc_buf` using OUR COMPRESSED OPERATOR `op_L` (`B=2, Kq=16, sig_full`)!
        if L < R - 1:
            for k, (bs_k, m_in_c, hm_c, mi_c) in enumerate(step_cache):
                m_in = m_in_c.to(dev)
                hm = hm_c.to(dev)
                mi = mi_c.to(dev)
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                p_x = router_probs_any(mf.float(), rw_f, T_UNIF)
                co = eval_radial_carrier_flower_forward(
                    mf.float(), p_x, op_L, AB_global, 32, 32, 32, 2, 16, "sig_full", True
                ).to(engine.dtype)
                hc_buf[k] = (hm + ((co + sh_o).view(bs_k, 16, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del m_in, hm, mi, mf, sh_o, p_x, co

        hw_drift_log.append({"L": L, "cos_mu_vs_teacher": round(cos_mu, 4), "sc_sc": round(sc_sc, 3), "sc_teacher": sc_by_L[L]})
        del chunks_L, xg, xc, m_cap, step_cache, yr, ys, c0_L, c1_L
        if (L + 1) % 10 == 0:
            print(f"  [StepB2 SelfConsistent 40L] L{L:02d}/39 cos_mu={cos_mu:.3f} sc={sc_sc:.2f} ({time.time()-tb2:.1f}s)", flush=True)
    del hc_buf, X_t16

    print("\n--- [STEP B2 END-TO-END 40L EVALS (SELF-CONSISTENT COMPRESSED RESIDUAL-HIGHWAY FLOW!)] ---", flush=True)
    _run_log("SC1_Full40L_RadSF_Cov32_2.80B", ops_sc, set(range(40)), 32, 32, 32, 0, 0, "sig_full", True, True)
    _run_log("SC2_Full40L_RadSF_Cov32_B2q16_3.24B", ops_sc, set(range(40)), 32, 32, 32, 2, 16, "sig_full", True, True)
    _run_log("SC3_Full40L_RadSF_Cov32_B4q16_3.66B", ops_sc, set(range(40)), 32, 32, 32, 4, 16, "sig_full", True, True)

    out_p = out_dir / "zt_iter29a_radial_shell_and_highway_flow.json"
    _atomic_json_save(
        {
            "phase": "zt_iter29a_radial_shell_and_highway_flow",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "band_splits_used": 0,
            "unified_law": {"T": T_UNIF, "mirror_cap": MCAP_UNIF},
            "micro_4L": micro_4L,
            "hw_drift_log": hw_drift_log,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "eval_table": eval_table,
        },
        out_p,
    )
    print(f"\n[zt_iter29a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
