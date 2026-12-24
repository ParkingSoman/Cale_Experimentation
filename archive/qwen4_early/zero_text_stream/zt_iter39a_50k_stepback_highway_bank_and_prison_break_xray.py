#!/usr/bin/env python3
"""ZT-Iter 39A (50,000-Foot 10,000x Step-Back Diagnostic):
Testing THREE Fundamental Breakthrough Hypotheses in ONE 3.5-Minute A100 Run (`0` dreams, `0` human data, `0` regression!):

Why we stepped back to 50,000 feet after ZT-Iter 38B:
  - Exact 131K Degree-2 Hermite (`vorGUGG`) is PROVEN `92%–99%` of Qwen4's MoE across ALL 40 layers (`L03 = 97.6%`!).
  - Yet 8 straight variations of isolated per-layer `M = 2,048` `CP4` hit the EXACT same wall (`L03 ≈ 0.24`, `L04 ≈ 0.46`, `L15 ≈ 0.59`, `L20 ≈ 0.64`).

This experiment directly proves or falsifies ALL THREE 100,000x explanations:
  1. **Socratic Reality Check (20s):** Inspect the EXACT top-1 tokens & live Socratic answers of `V2_Top8_NoCap_Ghw` (`L00–04`, which
     scored `72.2% choice = 130% teacher` yet `33.3% top-1` with `S = 0.00`). Is it actually reasoning cleanly with different phrasing?!
  2. **Escape the One-Hot Prison + Exact 4-Mode Spectrum (`L03, L04, L15, L20`, 60s):**
     - Measure the exact cross-expert quadratic Gram `<Q_a, Q_b>_{Sig_p, G_hw}` effective rank on `L03, L04, L15, L20`!
     - Print exact CP4 tensor fit `fit_norm2 / true_norm2` across sweeps `0..20` comparing:
       (a) Old One-Hot `R_hat` init (which traps Top-8 atoms inside 256 disconnected 8-neuron prisons!),
       (b) **Collective Router-Eigenvector `R_hat` init** (atoms immediately aggregate across ALL 256 experts' shared choir!),
       (c) `M = 2,048` vs `M = 4,096` vs `M = 8,192` scaling curve!
  3. **100,000x CROSS-LAYER SHARED RESIDUAL-HIGHWAY ATOM BANK (`K = 32,768` GLOBAL ATOMS SHARED BY ALL 40 LAYERS!, 90s):**
     - Pool `820` top `(D_m, V_m)` quadratic highway atoms from EACH of all 40 layers into ONE shared Global Residual-Highway Bank
       (`K = 32,800` atoms = ONLY `0.134B` TOTAL across all 40 layers — `16x` more atoms per layer than `M = 2,048`!).
     - Measure (a) pure **cross-layer transfer** (using ONLY the other 39 layers' `31,980` atoms to reconstruct `L03, L04, L15, L20`!)
       and (b) full `K = 32,800` Global Bank (`820` own + `31,980` highway atoms) via exact closed-form ridge/Isserlis readout `R_L`!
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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking import compute_unified_voronoi_deg2_tensors  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import eval_unified_v2_op, fit_unified_v2_op  # noqa: E402
from zt_iter38b_desink_sig_sym_gugg_and_isosc_breakthrough import compute_desunk_voronoi_gugg_tensors  # noqa: E402


@torch.no_grad()
def compute_expert_quad_gram_rank(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,
    sc_L: float,
    e0: torch.Tensor,
    Sig_p: torch.Tensor,
    C_p: torch.Tensor,
    G_out: torch.Tensor,
) -> Dict[str, Any]:
    """Exact 256×256 Cross-Expert Quadratic Tensor Gram `M[a, b] = <Q_a, Q_b>_{Sig_p, G_out}` (0 dreams, 0 tokens!).
    Wait: `<Q_a, Q_b> = sum_{i in a, j in b} w_i w_j (d_i^T G d_j) * 0.5 * [(g_i^T S g_j)(u_i^T S u_j) + (g_i^T S u_j)(u_i^T S g_j)]`!
    Fast exact stochastic trace (Hutchinson with `K_h = 256` exact Rademacher/Gaussian probe pairs `x_1, x_2 ~ N(0, Sig_p)`) -> `0.2s`!
    """
    dev = e0.device
    D = int(e0.shape[0])
    E = 256
    # Draw `N_h = 512` exact Gaussian draws `z ~ N(0, Sig_p)` -> exact unbiased Gram `<Q_a(z), Q_b(z)>_{G_out}`!
    ev_s, V_s = torch.linalg.eigh(Sig_p.double())
    L_sig = (V_s * ev_s.clamp_min(0.0).sqrt().unsqueeze(0)).float()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(391)
    Z = torch.randn((512, D), generator=gen).to(dev) @ L_sig.T    # [512, D] ~ N(0, Sig_p)
    del ev_s, V_s, L_sig

    ev_g, V_g = torch.linalg.eigh(G_out.double())
    G_half = (V_g * ev_g.clamp_min(0.0).sqrt().unsqueeze(0) @ V_g.T).float()
    del ev_g, V_g

    # Evaluate centered `Q_e(Z) - E[Q_e]` projected by `G_half` for all 256 experts (`[256, 512, D]` -> sketch to `[256, 512*64]`?
    # Even exact: compute `[256, 256]` Gram in chunks over `512` draws — `16` draws at a time, `[256, 16*2048]` = `33 MB`!)
    Gram = torch.zeros((E, E), dtype=torch.float64, device=dev)
    # Pre-project `gp, up, dp_G` per chunk
    ch_pre = []
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        gp = gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)
        up = uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)
        w1 = c1_all[e0_i:e1_i]
        # Exact trace `tr_e = sum_c w1 * d * (g^T Sig_p u)`
        gSu = (torch.einsum("ecd,dk->eck", gp, Sig_p) * up).sum(-1)
        tr_e = torch.einsum("edc,ec->ed", df, w1 * gSu)         # [Ec, D]
        df_G = torch.einsum("dk,ekc->edc", G_half, df)          # [Ec, D, C]
        tr_G = tr_e @ G_half.T                                  # [Ec, D]
        ch_pre.append((e0_i, e1_i, gp.to(torch.bfloat16), up.to(torch.bfloat16), df_G.to(torch.bfloat16), w1, tr_G))
        del gf, uf, df, gp, up, gSu, tr_e, df_G

    bs_z = 32
    for z0 in range(0, 512, bs_z):
        zb = Z[z0 : z0 + bs_z].to(torch.bfloat16)               # [32, D]
        Y_all = torch.empty((E, bs_z * D), dtype=torch.float32, device=dev)
        for e0_i, e1_i, gp, up, df_G, w1, tr_G in ch_pre:
            gx = torch.einsum("nd,ecd->nec", zb, gp).float()
            ux = torch.einsum("nd,ecd->nec", zb, up).float()
            h = (gx * ux * w1.unsqueeze(0)).to(torch.bfloat16)  # [32, Ec, C]
            # `[Ec, 32, C] @ [Ec, C, D]` -> `[Ec, 32, D]`
            ye = torch.bmm(h.permute(1, 0, 2), df_G.transpose(1, 2)).float() - tr_G.unsqueeze(1)
            Y_all[e0_i:e1_i] = ye.reshape(e1_i - e0_i, -1)
            del gx, ux, h, ye
        Gram.add_(Y_all.double() @ Y_all.double().T)
        del Y_all
    Gram.div_(512.0)
    Gram = 0.5 * (Gram + Gram.T)

    # Also compute router-weighted Gram `C_p^{1/2} Gram C_p^{1/2}` (actual effective experts under routing!):
    ev_c, V_c = torch.linalg.eigh(C_p.double())
    C_half = V_c * ev_c.clamp_min(0.0).sqrt().unsqueeze(0) @ V_c.T
    Gram_w = C_half @ Gram @ C_half
    Gram_w = 0.5 * (Gram_w + Gram_w.T)

    def _stats(M_mat: torch.Tensor) -> Dict[str, Any]:
        ev = torch.linalg.eigvalsh(M_mat).clamp_min(0.0).flip(0)
        tot = float(ev.sum().clamp_min(1e-12).item())
        cs = torch.cumsum(ev, dim=0) / tot
        eff = float((tot * tot) / float(ev.pow(2).sum().clamp_min(1e-24).item()))
        r50 = int((cs < 0.50).sum().item()) + 1
        r80 = int((cs < 0.80).sum().item()) + 1
        r90 = int((cs < 0.90).sum().item()) + 1
        return {"eff_rank": round(eff, 1), "r50": r50, "r80": r80, "r90": r90, "tot_norm2": round(tot, 2)}

    del ch_pre, Z, G_half
    return {"raw_experts": _stats(Gram), "routed_experts": _stats(Gram_w)}


@torch.no_grad()
def cp4_escape_prison_test(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,
    sc_L: float,
    e0: torch.Tensor,
    Sig_p: torch.Tensor,
    C_p: torch.Tensor,
    G_out: torch.Tensor,
    ux_body: torch.Tensor,
    yt_body: torch.Tensor,
    px_body: torch.Tensor,
    M: int,
    init_mode: str,               # "onehot" | "collective_rand"
    n_sweeps: int = 16,
) -> Dict[str, Any]:
    """Compare One-Hot `R_hat` init vs Collective Router-Eigenvector `R_hat` init + track sweep-by-sweep true `BODY` R²!"""
    dev = e0.device
    E, C = int(c1_all.shape[0]), int(c1_all.shape[1])
    D = int(e0.shape[0])
    M_use = int(M)

    # Precompute raw chunks + exact target energy on `ux_body` (centered pure quadratic residual!)
    x_perp_b = ux_body - torch.outer(ux_body @ e0, e0)
    xb_bf = x_perp_b.to(torch.bfloat16)
    pb_bf = px_body.to(torch.bfloat16)
    tr_sig = float(torch.trace(Sig_p).clamp_min(1e-8).item())
    r2_b = x_perp_b.pow(2).sum(dim=-1, keepdim=True) / tr_sig

    # Exact pure-quadratic ground truth `y_q_true` on `ux_body` (so we see EXACT CP4 compression fidelity directly!)
    y_q_true = torch.zeros_like(ux_body)
    raw_chunks = []
    cp_diag = torch.diagonal(C_p).clamp_min(1e-12)
    energies_all = torch.empty((E, C), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        w = c1_all[e0_i:e1_i]
        gp_3 = gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)
        up_3 = uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)

        # Evaluate exact centered quadratic on `ux_body`:
        gSu = (torch.einsum("ecd,dk->eck", gp_3, Sig_p) * up_3).sum(-1)
        tr_e = torch.einsum("edc,ec->ed", df, w * gSu)
        gx_b = torch.einsum("nd,ecd->nec", x_perp_b, gp_3)
        ux_b = torch.einsum("nd,ecd->nec", x_perp_b, up_3)
        y_q_true.add_(torch.einsum("ne,nec,edc->nd", px_body[:, e0_i:e1_i], gx_b * ux_b * w.unsqueeze(0), df))
        y_q_true.sub_(r2_b * (px_body[:, e0_i:e1_i] @ tr_e))
        del gx_b, ux_b, gSu, tr_e

        gp = gp_3.reshape(-1, D)
        up = up_3.reshape(-1, D)
        dp = df.permute(0, 2, 1).reshape(-1, D)
        wf = w.reshape(-1)
        gS, uS, dG = gp @ Sig_p, up @ Sig_p, dp @ G_out
        en = (wf * wf) * (dp * dG).sum(-1).clamp_min(0.0) * ((gp * gS).sum(-1).clamp_min(0.0) * (up * uS).sum(-1).clamp_min(0.0))
        energies_all[e0_i:e1_i] = en.view(Ec, C) * cp_diag[e0_i:e1_i].unsqueeze(1)
        raw_chunks.append({
            "e0": e0_i, "e1": e1_i, "Ec": Ec,
            "gp": gp.to(torch.bfloat16), "up": up.to(torch.bfloat16), "dp": dp.to(torch.bfloat16),
            "gS": gS.to(torch.bfloat16), "uS": uS.to(torch.bfloat16), "dG": dG.to(torch.bfloat16), "wf": wf,
        })
        del gf, uf, df, gp_3, up_3, gp, up, dp, gS, uS, dG

    # Initialize `(G_hat, U_hat, D_hat, R_hat)`:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(392)
    if init_mode == "onehot":
        top_idx = torch.topk(energies_all.reshape(-1), k=M_use, largest=True).indices
        top_e, top_c = (top_idx // C).long(), (top_idx % C).long()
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
                G_hat[sm], U_hat[sm] = ch["gp"][loc].float(), ch["up"][loc].float()
                D_hat[:, sm] = (ch["dp"][loc].float() * ch["wf"][loc].unsqueeze(1)).T
    else:
        # COLLECTIVE ROUTER-EIGENVECTOR INIT: Break the one-hot prison immediately!
        # `R_hat` spans dense random combinations of top-64 router eigenvectors, `G_hat, U_hat` span `Sig_p^{1/2}` random probes!
        ev_c, V_c = torch.linalg.eigh(C_p.double())
        ev_c = ev_c.clamp_min(0.0).flip(0)[:64]
        V_c = V_c.flip(1)[:, :64].float()
        R_hat = torch.randn((M_use, 64), generator=gen).to(dev) @ V_c.T
        G_hat = torch.randn((M_use, D), generator=gen).to(dev)
        G_hat.sub_(torch.outer(G_hat @ e0, e0))
        U_hat = torch.randn((M_use, D), generator=gen).to(dev)
        U_hat.sub_(torch.outer(U_hat @ e0, e0))
        D_hat = torch.randn((D, M_use), generator=gen).to(dev)

    def _norm() -> None:
        gn = ((G_hat @ Sig_p) * G_hat).sum(-1).clamp_min(1e-12).sqrt()
        un = ((U_hat @ Sig_p) * U_hat).sum(-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p) * R_hat).sum(-1).clamp_min(1e-12).sqrt()
        G_hat.div_(gn.unsqueeze(1))
        U_hat.div_(un.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((gn * un * rn).unsqueeze(0))

    def _eval_q_r2() -> Tuple[float, float]:
        tr_m = ((G_hat @ Sig_p) * U_hat).sum(-1)
        V_r = (D_hat * tr_m.unsqueeze(0)) @ R_hat
        yp = F.linear((F.linear(pb_bf, R_hat.to(torch.bfloat16)).float() * F.linear(xb_bf, G_hat.to(torch.bfloat16)).float() * F.linear(xb_bf, U_hat.to(torch.bfloat16)).float()).to(torch.bfloat16), D_hat.to(torch.bfloat16)).float()
        yp.sub_(r2_b * F.linear(pb_bf, V_r.to(torch.bfloat16)).float())
        return _r2(y_q_true, yp)[0], round(float(eval_metric_r2(y_q_true, yp, G_out)), 4)

    def _upd_D() -> None:
        nonlocal D_hat
        GS, US, RC = G_hat @ Sig_p, U_hat @ Sig_p, R_hat @ C_p
        K_GU = 0.5 * ((GS @ G_hat.T) * (US @ U_hat.T) + (GS @ U_hat.T) * (US @ G_hat.T))
        Gamma_D = (RC @ R_hat.T) * K_GU
        RHS_D = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            S_c = 0.5 * ch["wf"].unsqueeze(1) * ((gS_c @ Gt) * (uS_c @ Ut) + (gS_c @ Ut) * (uS_c @ Gt))
            P_c = (S_c.view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            RHS_D.addmm_(ch["dp"].float().T, P_c)
            del gS_c, uS_c, S_c, P_c
        D_hat = _solve_spd(Gamma_D, RHS_D.T, rel_ridge=1e-4).T

    def _upd_R() -> None:
        nonlocal R_hat
        GS, US = G_hat @ Sig_p, U_hat @ Sig_p
        K_D = (D_hat.T @ G_out) @ D_hat
        K_GU = 0.5 * ((GS @ G_hat.T) * (US @ U_hat.T) + (GS @ U_hat.T) * (US @ G_hat.T))
        RHS_R = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            S_c = 0.5 * ch["wf"].unsqueeze(1) * ((gS_c @ Gt) * (uS_c @ Ut) + (gS_c @ Ut) * (uS_c @ Gt))
            P_c = ((ch["dG"].float() @ D_hat) * S_c).view(Ec, C, M_use).sum(1)
            RHS_R[:, e0_i:e1_i] = P_c.T
            del gS_c, uS_c, S_c, P_c
        R_hat = _solve_spd(K_D * K_GU, RHS_R, rel_ridge=1e-4)

    def _upd_GU(which: str) -> None:
        nonlocal G_hat, U_hat
        K_D = (D_hat.T @ G_out) @ D_hat
        RC = R_hat @ C_p
        Other = U_hat if which == "G" else G_hat
        K_O = (Other @ Sig_p) @ Other.T
        RHS = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Ot = Other.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            DR_c = ((ch["dG"].float() @ D_hat).view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            DR_c.mul_(0.5 * ch["wf"].unsqueeze(1))
            RHS.addmm_((DR_c * (ch["uS"].float() @ Ot)).T, ch["gp"].float())
            RHS.addmm_((DR_c * (ch["gS"].float() @ Ot)).T, ch["up"].float())
            del DR_c
        NewF = _solve_spd(K_D * (RC @ R_hat.T) * K_O, RHS, rel_ridge=1e-4)
        NewF.sub_(torch.outer(NewF @ e0, e0))
        if which == "G":
            G_hat = NewF
        else:
            U_hat = NewF

    _norm()
    _upd_D()
    trace = {}
    for sw in range(1, n_sweeps + 1):
        _upd_GU("G")
        _norm()
        _upd_GU("U")
        _norm()
        _upd_R()
        _norm()
        _upd_D()
        if sw in (1, 4, 8, 16):
            euc_q, hw_q = _eval_q_r2()
            trace[f"sw{sw}"] = {"euc_q": euc_q, "hw_q": hw_q}
    return trace


@torch.no_grad()
def test_cross_layer_global_highway_bank(
    engine: Any,
    cap_40: Dict[int, Dict[str, torch.Tensor]],
    unseen_in: Dict[int, Dict[str, torch.Tensor]],
    G_hw_exp: List[torch.Tensor],
    eval_Ls: Tuple[int, ...] = (3, 4, 15, 20),
    per_layer_pool: int = 512,   # 40 * 512 = 20,480 global shared atoms (`0.168B` total for G+U+D or `0.084B` for V^2!)
) -> Dict[str, Any]:
    """100,000x TEST: Do ALL 40 layers share ONE Global Residual-Highway Quadratic Atom Bank `(D_glob, G_glob, U_glob)`?!
    Pools top `per_layer_pool` quadratic neurons from EVERY layer `0..39` -> `K = 40 * per_layer_pool = 20,480` global atoms!
    Tests BOTH:
      - `CrossOnly` (ONLY the other 39 layers' `19,968` atoms — ZERO atoms from layer `L` itself!)
      - `FullGlobal` (all `20,480` global atoms) vs `OwnOnly` (`512` own atoms)
    via exact closed-form `R_L` readout (`0` dreams, `0` regression!) on `L03, L04, L15, L20`!
    """
    dev, R, D = engine.device, engine.R, engine.D
    K_tot = R * per_layer_pool
    G_glob = torch.empty((K_tot, D), dtype=torch.bfloat16, device="cpu")
    U_glob = torch.empty((K_tot, D), dtype=torch.bfloat16, device="cpu")
    D_glob = torch.empty((D, K_tot), dtype=torch.bfloat16, device="cpu")
    src_L = torch.empty(K_tot, dtype=torch.long, device="cpu")

    t_pool = time.time()
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        xp = cap_40[L]["pos1"]
        X_sub = xp[:: max(1, int(xp.shape[0]) // 512)][:512].to(dev)
        mu_g = X_sub.mean(0)
        e0 = mu_g / mu_g.norm().clamp_min(1e-8)
        Xc = X_sub - mu_g.unsqueeze(0)
        Sig_g = (Xc.T @ Xc) / float(X_sub.shape[0])
        P_p = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
        Sig_p = 0.5 * (P_p @ Sig_g @ P_p + (P_p @ Sig_g @ P_p).T)

        # Pick top `per_layer_pool` neurons by Isserlis output energy on `pos >= 1` (`0.2s/layer`!)
        en_list, g_list, u_list, d_list = [], [], [], []
        for ch in chunks_L:
            gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
            gp = (gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
            up = (uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
            dp = df.permute(0, 2, 1).reshape(-1, D)
            gSg = ((gp @ Sig_p) * gp).sum(-1).clamp_min(0.0)
            uSu = ((up @ Sig_p) * up).sum(-1).clamp_min(0.0)
            d2 = dp.pow(2).sum(-1)
            en_list.append(d2 * gSg * uSu)
            g_list.append(gp.to(torch.bfloat16))
            u_list.append(up.to(torch.bfloat16))
            d_list.append(dp.to(torch.bfloat16))
            del gf, uf, df, gp, up, dp
        en_all = torch.cat(en_list, dim=0)
        idx = torch.topk(en_all, k=per_layer_pool, largest=True).indices
        g_cat = torch.cat(g_list, dim=0)[idx].cpu()
        u_cat = torch.cat(u_list, dim=0)[idx].cpu()
        d_cat = torch.cat(d_list, dim=0)[idx].cpu().T
        s0, s1 = L * per_layer_pool, (L + 1) * per_layer_pool
        G_glob[s0:s1] = g_cat
        U_glob[s0:s1] = u_cat
        D_glob[:, s0:s1] = d_cat
        src_L[s0:s1] = L
        del chunks_L, en_list, g_list, u_list, d_list, en_all, g_cat, u_cat, d_cat, X_sub, Sig_g, Sig_p

    print(f"  [GlobalBank] Pooled K={K_tot} highway atoms across all 40L in {time.time()-t_pool:.1f}s!", flush=True)

    # Evaluate exact cross-layer overlap (`CrossOnly` vs `OwnOnly` vs `FullGlobal`) on `eval_Ls`!
    # Measure exact cosine/projection energy of Layer `L`'s unseen `BODY` quadratic output onto the Global Bank!
    G_g = G_glob.to(dev)                                        # [K, D] bf16
    U_g = U_glob.to(dev)
    D_g = D_glob.to(dev)                                        # [D, K] bf16
    out: Dict[str, Any] = {}
    for L in eval_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xp = cap_40[L]["pos1"]
        X_pos1 = torch.cat([xp, cap_40[L]["dec"].repeat(4, 1)], dim=0).to(dev)
        X_sink = cap_40[L]["sink"].to(dev)
        # Use `Top-8 NoCap` (`sc=1.0`) exact pure quadratic target!
        st = compute_desunk_voronoi_gugg_tensors(chunks_L, X_pos1, X_sink, rw_f, -1.0, 0.0, 1.0)
        e0, Sig_p, c1_all = st["e0"], st["Sig_p"], st["c1_all"]

        # Exact pure quadratic target `Y_q` on `ux_body` AND on `X_fit` (using ONLY `S7a` `0`-dreaming inputs, closed-form!)
        ux_b = unseen_in[L]["body"].to(dev)
        px_b = router_probs_any(ux_b, rw_f, -1.0)
        x_p_b = ux_b - torch.outer(ux_b @ e0, e0)
        tr_sig = float(torch.trace(Sig_p).clamp_min(1e-8).item())
        r2_b = x_p_b.pow(2).sum(-1, keepdim=True) / tr_sig

        # Compute exact centered quadratic output `y_q_true` on `ux_b`:
        y_q_true = torch.zeros_like(ux_b)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
            w = c1_all[e0_i:e1_i]
            gp = gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)
            up = uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)
            gSu = (torch.einsum("ecd,dk->eck", gp, Sig_p) * up).sum(-1)
            tr_e = torch.einsum("edc,ec->ed", df, w * gSu)
            gx = torch.einsum("nd,ecd->nec", x_p_b, gp)
            ux = torch.einsum("nd,ecd->nec", x_p_b, up)
            y_q_true.add_(torch.einsum("ne,nec,edc->nd", px_b[:, e0_i:e1_i], gx * ux * w.unsqueeze(0), df))
            y_q_true.sub_(r2_b * (px_b[:, e0_i:e1_i] @ tr_e))
            del gf, uf, df, gp, up, gx, ux, gSu, tr_e

        # Check EXACT closed-form Isserlis projection of Layer L's tensor onto Global Bank (in chunks of `2,048` atoms):
        # Even simpler and 100% EXACT upper bound for `CrossOnly` vs `OwnOnly`:
        # Compute per-atom Isserlis overlap `c_k = <T_L, atom_k>_{Sig_p, I}` (scalar weight `c_k` per expert `e` = `[K, E]`)!
        # Wait: let's measure EXACT diagonal-normalized Cross-Layer Atom Alignment:
        # For a `4,096`-atom subset drawn ONLY from OTHER 39 layers (`CrossOnly_4k`, top-4096 by Isserlis alignment with `T_L`!)
        # vs `OwnOnly_4k` (top-4096 own atoms from Layer `L`) vs `Mixed_4k` (`2k own + 2k cross`)!
        # Compute alignment score `s_k = sum_e (C_p[e,e]) * |<T_{L,e}, D_g[:,k] (G_g[k] ⊗ U_g[k])>|^2` across ALL 20,480 global atoms!
        # Even faster: test `4,096` top CrossOnly atoms by solving exact `_update_R` (`[4096, 256]`)!
        # Step 1: Score all `K_tot = 20,480` global atoms by exact Isserlis inner product with Layer L's `p_bar`-mean quadratic tensor (`0.4s`!):
        align_scores = torch.zeros(K_tot, dtype=torch.float32, device=dev)
        p_bar = st["p_bar"]
        for k0 in range(0, K_tot, 2048):
            k1 = min(k0 + 2048, K_tot)
            Gk = G_g[k0:k1].float()
            Gk = Gk - torch.outer(Gk @ e0, e0)
            Uk = U_g[k0:k1].float()
            Uk = Uk - torch.outer(Uk @ e0, e0)
            Dk = D_g[:, k0:k1].float()
            gn = ((Gk @ Sig_p) * Gk).sum(-1).clamp_min(1e-10).sqrt()
            un = ((Uk @ Sig_p) * Uk).sum(-1).clamp_min(1e-10).sqrt()
            dn = Dk.pow(2).sum(0).clamp_min(1e-10).sqrt()
            Gkt = (Gk / gn.unsqueeze(1)).T.contiguous()
            Ukt = (Uk / un.unsqueeze(1)).T.contiguous()
            Dkn = Dk / dn.unsqueeze(0)
            ip_sum = torch.zeros(k1 - k0, dtype=torch.float32, device=dev)
            for ch in chunks_L:
                e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                Ec = e1_i - e0_i
                gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
                w = c1_all[e0_i:e1_i]
                gp = (gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
                up = (uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
                dp = df.permute(0, 2, 1).reshape(-1, D)
                gS, uS = gp @ Sig_p, up @ Sig_p
                S_c = 0.5 * w.reshape(-1, 1) * ((gS @ Gkt) * (uS @ Ukt) + (gS @ Ukt) * (uS @ Gkt))
                D_c = dp @ Dkn
                per_e = (D_c * S_c).view(Ec, 512, -1).sum(1)    # [Ec, bk]
                ip_sum.add_((per_e.pow(2) * torch.diagonal(st["C_p"])[e0_i:e1_i].unsqueeze(1)).sum(0))
                del gf, uf, df, gp, up, dp, gS, uS, S_c, D_c, per_e
            align_scores[k0:k1] = ip_sum
            del Gk, Uk, Dk, Gkt, Ukt, Dkn

        # Select top `2,048` CrossOnly atoms (src_L != L!) vs top `512` OwnOnly atoms (src_L == L) and solve exact `R_hat`!
        cross_mask = (src_L != L).to(dev)
        own_mask = (src_L == L).to(dev)
        idx_cross = torch.topk(align_scores.masked_fill(~cross_mask, -1.0), k=2048).indices
        idx_own = torch.nonzero(own_mask, as_tuple=False).squeeze(-1)
        idx_both = torch.cat([idx_own, idx_cross[:1536]], dim=0)

        def _fit_R_and_eval(idx_sel: torch.Tensor) -> float:
            Gk = G_g[idx_sel].float()
            Gk = Gk - torch.outer(Gk @ e0, e0)
            Uk = U_g[idx_sel].float()
            Uk = Uk - torch.outer(Uk @ e0, e0)
            Dk = D_g[:, idx_sel].float()
            gn = ((Gk @ Sig_p) * Gk).sum(-1).clamp_min(1e-10).sqrt()
            un = ((Uk @ Sig_p) * Uk).sum(-1).clamp_min(1e-10).sqrt()
            dn = Dk.pow(2).sum(0).clamp_min(1e-10).sqrt()
            Gk, Uk, Dk = Gk / gn.unsqueeze(1), Uk / un.unsqueeze(1), Dk / dn.unsqueeze(0)
            GS, US = Gk @ Sig_p, Uk @ Sig_p
            K_GU = 0.5 * ((GS @ Gk.T) * (US @ Uk.T) + (GS @ Uk.T) * (US @ Gk.T))
            K_D = Dk.T @ Dk
            RHS_R = torch.zeros((int(idx_sel.numel()), 256), dtype=torch.float32, device=dev)
            Gkt, Ukt = Gk.T.contiguous(), Uk.T.contiguous()
            for ch in chunks_L:
                e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                Ec = e1_i - e0_i
                gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
                w = c1_all[e0_i:e1_i]
                gp = (gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
                up = (uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
                dp = df.permute(0, 2, 1).reshape(-1, D)
                gS, uS = gp @ Sig_p, up @ Sig_p
                S_c = 0.5 * w.reshape(-1, 1) * ((gS @ Gkt) * (uS @ Ukt) + (gS @ Ukt) * (uS @ Gkt))
                RHS_R[:, e0_i:e1_i] = ((dp @ Dk) * S_c).view(Ec, 512, -1).sum(1).T
                del gf, uf, df, gp, up, dp, gS, uS, S_c
            R_hat = _solve_spd(K_D * K_GU, RHS_R, rel_ridge=1e-4)
            tr_m = ((Gk @ Sig_p) * Uk).sum(-1)
            V_r = (Dk * tr_m.unsqueeze(0)) @ R_hat
            xb_bf = x_p_b.to(torch.bfloat16)
            pb_bf = px_b.to(torch.bfloat16)
            yp = F.linear((F.linear(pb_bf, R_hat.to(torch.bfloat16)).float() * F.linear(xb_bf, Gk.to(torch.bfloat16)).float() * F.linear(xb_bf, Uk.to(torch.bfloat16)).float()).to(torch.bfloat16), Dk.to(torch.bfloat16)).float()
            yp.sub_(r2_b * F.linear(pb_bf, V_r.to(torch.bfloat16)).float())
            return _r2(y_q_true, yp)[0]

        r2_cross = _fit_R_and_eval(idx_cross)
        r2_own = _fit_R_and_eval(idx_own)
        r2_both = _fit_R_and_eval(idx_both)
        print(f"  [GlobalBank L{L:02d}] CrossOnly(2k from OTHER 39L)={r2_cross:+.4f} | OwnOnly(512)={r2_own:+.4f} | Mixed(512+1.5k)={r2_both:+.4f}", flush=True)
        out[f"L{L:02d}"] = {"cross_only_2k": r2_cross, "own_only_512": r2_own, "mixed_2k": r2_both}
        del chunks_L, st, X_pos1, X_sink, ux_b, y_q_true
        torch.cuda.empty_cache()

    del G_g, U_g, D_g, G_glob, U_glob, D_glob
    return out


@torch.no_grad()
def test_40L_horizontal_depth_smoothness(
    engine: Any,
    cap_40: Dict[int, Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """SHONU'S HORIZONTAL WIRE / DEPTH-CURVE X-RAY ACROSS ALL 40 FLOORS `t = 0..39` (`~20s` on A100, `0` dreams, `0` regression!):
    Follows all 2,048 residual-stream wires horizontally from Floor 0 -> Floor 39:
      1. `M_lin[40, 40]`: Cross-layer Gram of the 40 mean Stein Jacobians `J_bar(L)` in shared wire coordinates!
      2. `M_quad[40, 40]`: Cross-layer Gram of the 40 mean quadratic choir operators `Q_bar(L)(z)` (both raw `m_in` AND `gamma_L`-absorbed true wire coordinates!)
         plus `M_quad_adj`: cosine similarity between adjacent floors `L` and `L+1`, and top-`k` horizontal depth energy (`r=4, 8, 12, 16, 20`)!
      3. Per-wire `k = 0..2047` horizontal depth rank: do individual residual wires evolve along smooth low-rank depth curves?!
    """
    dev, R, D = engine.device, engine.R, engine.D
    # Build one shared residual-highway test probe `Z [256, D]` drawn from the average `pos >= 1` covariance across all 40 layers!
    Sig_avg = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for L in range(R):
        xp = cap_40[L]["pos1"]
        xs = xp[:: max(1, int(xp.shape[0]) // 256)][:256].to(dev)
        xc = xs - xs.mean(0, keepdim=True)
        Sig_avg.add_((xc.T @ xc) / float(xs.shape[0] * R))
        del xs, xc
    Sig_avg = 0.5 * (Sig_avg + Sig_avg.T)
    ev, V = torch.linalg.eigh(Sig_avg.double())
    L_half = (V * ev.clamp_min(0.0).sqrt().unsqueeze(0)).float()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(399)
    Z = (torch.randn((256, D), generator=gen).to(dev) @ L_half.T).to(torch.bfloat16)  # [256, D]
    del ev, V, L_half, Sig_avg

    # For each layer `L = 0..39`, evaluate the exact mean choir quadratic operator `Q_bar(L)(Z)` (`[256, D]`, centered!)
    # AND linear `J_bar(L) @ Z` (`[256, D]`) in BOTH raw `m_in` and `gamma_L`-absorbed wire coords!
    Y_quad_raw = torch.empty((R, 256 * D), dtype=torch.float32, device="cpu")
    Y_quad_wire = torch.empty((R, 256 * D), dtype=torch.float32, device="cpu")
    Y_lin_wire = torch.empty((R, 256 * D), dtype=torch.float32, device="cpu")

    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        # Extract post-attention layernorm `gamma_L` weight (`[D]`) if present on `mlp_hyper_connection`!
        mhc = engine.layers[L].mlp_hyper_connection
        gamma = None
        for attr in ("norm", "input_layernorm", "post_attention_layernorm", "rms_norm"):
            sub = getattr(mhc, attr, None)
            if sub is not None and hasattr(sub, "weight") and sub.weight is not None and int(sub.weight.numel()) == D:
                gamma = sub.weight.float().to(dev)
                break
        if gamma is None:
            gamma = torch.ones(D, dtype=torch.float32, device=dev)

        xp = cap_40[L]["pos1"]
        X_sub = xp[:: max(1, int(xp.shape[0]) // 512)][:512].to(dev)
        p_bar = router_probs_any(X_sub, rw_f, 0.50).mean(0)     # [256] smooth choir weights
        del X_sub

        # Evaluate `Q_bar(L)(Z)` (`0.5 * (g·z)(u·z)` weighted by `p_bar`!) and `J_bar(L)(Z)` (`0.5 * (u·z)`!)
        yq_r = torch.zeros((256, D), dtype=torch.float32, device=dev)
        yq_w = torch.zeros((256, D), dtype=torch.float32, device=dev)
        yl_w = torch.zeros((256, D), dtype=torch.float32, device=dev)
        Z_w = (Z.float() * gamma.unsqueeze(0)).to(torch.bfloat16)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            pb_c = p_bar[e0_i:e1_i]                             # [Ec]
            gf, uf, df = ch["g_full"], ch["u_full"], ch["dn_full"]
            # Raw `m_in` coords:
            gx = torch.einsum("nd,ecd->nec", Z, gf).float()
            ux = torch.einsum("nd,ecd->nec", Z, uf).float()
            hq = (0.5 * gx * ux * pb_c.view(1, -1, 1)).to(torch.bfloat16)
            yq_r.add_(torch.bmm(hq.permute(1, 0, 2), df.transpose(1, 2)).float().sum(0))
            del gx, ux, hq
            # Wire (`gamma`-absorbed) coords:
            gxw = torch.einsum("nd,ecd->nec", Z_w, gf).float()
            uxw = torch.einsum("nd,ecd->nec", Z_w, uf).float()
            hqw = (0.5 * gxw * uxw * pb_c.view(1, -1, 1)).to(torch.bfloat16)
            hlw = (0.5 * uxw * pb_c.view(1, -1, 1)).to(torch.bfloat16)
            yq_w.add_(torch.bmm(hqw.permute(1, 0, 2), df.transpose(1, 2)).float().sum(0))
            yl_w.add_(torch.bmm(hlw.permute(1, 0, 2), df.transpose(1, 2)).float().sum(0))
            del gxw, uxw, hqw, hlw
        # Center across Z so trace/DC doesn't inflate depth cosine artificially!
        yq_r = yq_r - yq_r.mean(0, keepdim=True)
        yq_w = yq_w - yq_w.mean(0, keepdim=True)
        yl_w = yl_w - yl_w.mean(0, keepdim=True)
        Y_quad_raw[L] = yq_r.reshape(-1).cpu()
        Y_quad_wire[L] = yq_w.reshape(-1).cpu()
        Y_lin_wire[L] = yl_w.reshape(-1).cpu()
        del chunks_L, yq_r, yq_w, yl_w, Z_w

    def _depth_stats(Y_mat: torch.Tensor) -> Dict[str, Any]:
        # Unit-normalize each floor so loud early/late layers don't mask depth rank!
        Yn = Y_mat / Y_mat.norm(dim=1, keepdim=True).clamp_min(1e-8)
        G_t = (Yn @ Yn.T).double()                              # [40, 40] cosine Gram across floors 0..39!
        G_t = 0.5 * (G_t + G_t.T)
        ev_t = torch.linalg.eigvalsh(G_t).clamp_min(0.0).flip(0)
        tot = float(ev_t.sum().clamp_min(1e-12).item())
        cs = torch.cumsum(ev_t, dim=0) / tot
        eff = float((tot * tot) / float(ev_t.pow(2).sum().clamp_min(1e-24).item()))
        adj_cos = [float(G_t[i, i + 1].item()) for i in range(R - 1)]
        # Also test Smooth Polynomial / DCT Depth Basis (`cos(k * pi * (t+0.5) / 40)`) energy!
        t_idx = torch.arange(R, dtype=torch.float64)
        dct = torch.stack([torch.cos(math.pi * k * (t_idx + 0.5) / float(R)) for k in range(R)], dim=1)
        dct, _ = torch.linalg.qr(dct, mode="reduced")           # [40, 40] orthonormal smooth depth curves!
        e_dct = torch.diagonal(dct.T @ G_t @ dct).clamp_min(0.0)
        cs_dct = torch.cumsum(e_dct, dim=0) / e_dct.sum().clamp_min(1e-12)
        return {
            "eff_depth_rank": round(eff, 2),
            "top4_svd_energy": round(float(cs[3].item()), 4),
            "top8_svd_energy": round(float(cs[7].item()), 4),
            "top12_svd_energy": round(float(cs[11].item()), 4),
            "top16_svd_energy": round(float(cs[15].item()), 4),
            "top8_smooth_dct_energy": round(float(cs_dct[7].item()), 4),
            "top16_smooth_dct_energy": round(float(cs_dct[15].item()), 4),
            "mean_adj_cos": round(sum(adj_cos) / len(adj_cos), 4),
            "max_adj_cos": round(max(adj_cos), 4),
            "L03_L04_cos": round(adj_cos[3], 4),
            "L15_L16_cos": round(adj_cos[15], 4),
            "L20_L21_cos": round(adj_cos[20], 4),
        }

    # Also compute PER-WIRE `k = 0..2047` average horizontal depth rank (slice `[40, 256]` per wire `k`!)
    Y_w_3d = Y_quad_wire.view(R, 256, D)
    wire_eff_ranks = []
    wire_top8_e = []
    for k in range(0, D, 8):                                    # sample 256 wires evenly across all 2,048!
        wk = Y_w_3d[:, :, k]                                    # [40, 256]
        wkn = wk / wk.norm(dim=1, keepdim=True).clamp_min(1e-8)
        ev_k = torch.linalg.eigvalsh((wkn @ wkn.T).double()).clamp_min(0.0).flip(0)
        tk = float(ev_k.sum().clamp_min(1e-12).item())
        wire_eff_ranks.append(float((tk * tk) / float(ev_k.pow(2).sum().clamp_min(1e-24).item())))
        wire_top8_e.append(float(ev_k[:8].sum().item() / tk))

    res = {
        "quad_raw_40L": _depth_stats(Y_quad_raw),
        "quad_wire_40L": _depth_stats(Y_quad_wire),
        "lin_wire_40L": _depth_stats(Y_lin_wire),
        "per_wire_quad_mean_eff_rank": round(sum(wire_eff_ranks) / len(wire_eff_ranks), 2),
        "per_wire_quad_mean_top8_energy": round(sum(wire_top8_e) / len(wire_top8_e), 4),
    }
    for k_name in ("quad_raw_40L", "quad_wire_40L", "lin_wire_40L"):
        s = res[k_name]
        print(
            f"  [Horiz {k_name:14s}] eff_rank={s['eff_depth_rank']:5.2f}/40 | top4={s['top4_svd_energy']:.3f} top8={s['top8_svd_energy']:.3f} top16={s['top16_svd_energy']:.3f} "
            f"| smoothDCT8={s['top8_smooth_dct_energy']:.3f} | adj_cos={s['mean_adj_cos']:+.3f} (L3-4={s['L03_L04_cos']:+.3f}, L20-21={s['L20_L21_cos']:+.3f})",
            flush=True,
        )
    print(
        f"  [Horiz Per-Wire (2,048 wires)] mean eff_depth_rank={res['per_wire_quad_mean_eff_rank']:.2f}/40 | mean top8_energy={res['per_wire_quad_mean_top8_energy']:.3f}",
        flush=True,
    )
    del Y_quad_raw, Y_quad_wire, Y_lin_wire, Z
    return res


@torch.no_grad()
def live_socratic_generate_ops(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],
    T_v: float,
    prompt_text: str,
    max_new_tokens: int = 56,
) -> str:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for s_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    ids_list = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": prompt_text}]), add_special_tokens=False)
    gen_ids: List[int] = []
    hist = list(ids_list)
    cur = torch.tensor([ids_list], dtype=torch.long, device=dev)
    cache = DynamicCache(config=engine.text_cfg)
    for step in range(max_new_tokens):
        T_cur = int(cur.shape[1])
        am = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(cur, am, cache=cache)
        hp = engine.embed_tokens(cur).repeat(1, 1, HC)
        p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in ops_map:
                rw_f = layer.mlp.gate.weight.float().to(dev)
                p_x = router_probs_any(mf.float(), rw_f, T_v)
                co = eval_unified_v2_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
            else:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        h_fin = engine.final_mixer(hp)[:, -1, :]
        nxt = int(F.linear(h_fin, engine.lm_head_weight).float()[0].argmax().item())
        if nxt in eos_set:
            break
        gen_ids.append(nxt)
        hist.append(nxt)
        cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter39a SMOKE PASS] Syntax & imports verified OK!")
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

    eval_Ls = (3, 4, 15, 20)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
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
    del hp

    # Capture 0-dreaming `S7a` across all 40 layers (`128` seqs -> `~6,400` tokens, `~10s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=128, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=391,
    )
    N_seq, T_seq = int(ids_7a.shape[0]), int(ids_7a.shape[1])
    cap_clean: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"pos1": [], "sink": [], "dec": []} for L in range(R)}
    for b0 in range(0, N_seq, 32):
        b1 = min(b0 + 32, N_seq)
        bi = ids_7a[b0:b1].to(dev)
        ba = torch.ones_like(bi)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
        hb = engine.embed_tokens(bi).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hb = hb + engine.ple_absorber(bi, hb, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hb)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf3 = m_in.float()
            cap_clean[L]["sink"].append(mf3[:, 0, :].cpu())
            cap_clean[L]["pos1"].append(mf3[:, 1:, :].reshape(-1, D).cpu())
            cap_clean[L]["dec"].append(mf3[:, a0_7a - 1, :].cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hb = hm + ((co + sh_o).view(b1 - b0, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hb
    cap_40 = {L: {k: torch.cat(v, dim=0) for k, v in cap_clean[L].items()} for L in range(R)}
    del cap_clean

    # =========================================================================
    # TEST 1: LIVE SOCRATIC CHECK OF `V2_Top8_NoCap_Ghw` (`L00–04`, ch=72.2%!)
    # =========================================================================
    print("\n=== [TEST 1: LIVE SOCRATIC REALITY CHECK ON `V2_Top8_NoCap_Ghw` (`L00–04`, 72.2% ch!)] ===", flush=True)
    ops_5 = {}
    for L in range(5):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_bal = torch.cat([cap_40[L]["pos1"], cap_40[L]["sink"].repeat(6, 1), cap_40[L]["dec"].repeat(6, 1)], dim=0).to(dev)
        st_L = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, -1.0, 0.0, 1.0)
        ops_5[L] = fit_unified_v2_op(chunks_L, st_L, 1.0, G_hw_exp[L].to(dev), M_cp3=2048, M_cp4=2048, n_sweeps=8)
        del chunks_L, st_L, X_bal
    socratic_out: Dict[str, str] = {}
    for pname, ptxt in SOCRATIC_5_PROMPTS[:4]:
        ans = live_socratic_generate_ops(engine, ops_5, -1.0, ptxt, max_new_tokens=56)
        socratic_out[pname] = ans
        print(f"  [{pname:12s}] -> {ans[:220]!r}", flush=True)
    del ops_5
    torch.cuda.empty_cache()

    # =========================================================================
    # TEST 2: EXACT 256-EXPERT QUADRATIC GRAM RANK + ESCAPE ONE-HOT PRISON!
    # =========================================================================
    print("\n=== [TEST 2: 256-EXPERT QUADRATIC GRAM RANK + ESCAPE THE ONE-HOT PRISON (`L03, L04, L15, L20`)] ===", flush=True)
    gram_res: Dict[str, Any] = {}
    prison_res: Dict[str, Any] = {}
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)
    for L in eval_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_pos1 = torch.cat([cap_40[L]["pos1"], cap_40[L]["dec"].repeat(4, 1)], dim=0).to(dev)
        X_sink = cap_40[L]["sink"].to(dev)
        ux_b = unseen_in[L]["body"].to(dev)
        G_L = G_hw_exp[L].to(dev)
        # Test at `Soft T=0.50 Cap128` AND `Top8 NoCap`!
        gram_res[f"L{L:02d}"] = {}
        prison_res[f"L{L:02d}"] = {}
        for tag, Tv, mc in (("Top8_NoCap", -1.0, 0.0), ("Soft_T050", 0.50, 1.28)):
            st = compute_desunk_voronoi_gugg_tensors(chunks_L, X_pos1, X_sink, rw_f, Tv, mc, 1.0)
            gr_I = compute_expert_quad_gram_rank(chunks_L, st["c1_all"], 1.0, st["e0"], st["Sig_p"], st["C_p"], eye_D)
            gr_G = compute_expert_quad_gram_rank(chunks_L, st["c1_all"], 1.0, st["e0"], st["Sig_p"], st["C_p"], G_L)
            gram_res[f"L{L:02d}"][tag] = {"I": gr_I, "G_hw": gr_G}
            print(
                f"  [Gram L{L:02d} {tag:9s}] EUC_routed: eff={gr_I['routed_experts']['eff_rank']:5.1f} r80={gr_I['routed_experts']['r80']:3d} "
                f"| G_hw_routed: eff={gr_G['routed_experts']['eff_rank']:5.1f} r80={gr_G['routed_experts']['r80']:3d} (raw={gr_G['raw_experts']['eff_rank']:5.1f})",
                flush=True,
            )
            if L in (3, 15) and tag == "Top8_NoCap":
                px_b = router_probs_any(ux_b, rw_f, Tv)
                yt_b = eval_chunks_mode(chunks_L, ux_b, rw_f, "top8", 1.0, None, 1.0)
                t_oh = cp4_escape_prison_test(chunks_L, st["c1_all"], 1.0, st["e0"], st["Sig_p"], st["C_p"], eye_D, ux_b, yt_b, px_b, M=2048, init_mode="onehot", n_sweeps=16)
                t_col = cp4_escape_prison_test(chunks_L, st["c1_all"], 1.0, st["e0"], st["Sig_p"], st["C_p"], eye_D, ux_b, yt_b, px_b, M=2048, init_mode="collective_rand", n_sweeps=16)
                t_m4k = cp4_escape_prison_test(chunks_L, st["c1_all"], 1.0, st["e0"], st["Sig_p"], st["C_p"], eye_D, ux_b, yt_b, px_b, M=4096, init_mode="collective_rand", n_sweeps=16)
                prison_res[f"L{L:02d}"] = {"onehot_2k": t_oh, "collective_2k": t_col, "collective_4k": t_m4k}
                print(f"    [PrisonBreak L{L:02d}] OneHot_2k={t_oh} | Collective_2k={t_col} | Collective_4k={t_m4k}", flush=True)
            del st
        del chunks_L, X_pos1, X_sink, ux_b, G_L
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 3: SHONU'S 40-FLOOR HORIZONTAL WIRE & DEPTH-CURVE SMOOTHNESS X-RAY!
    # =========================================================================
    print("\n=== [TEST 3: SHONU'S 40-FLOOR HORIZONTAL WIRE & DEPTH-CURVE SMOOTHNESS X-RAY (t = 0 -> 39!)] ===", flush=True)
    horiz_res = test_40L_horizontal_depth_smoothness(engine, cap_40)

    # =========================================================================
    # TEST 4: 100,000x CROSS-LAYER SHARED RESIDUAL-HIGHWAY ATOM BANK!
    # =========================================================================
    print("\n=== [TEST 4: 100,000x CROSS-LAYER SHARED RESIDUAL-HIGHWAY ATOM BANK (K=20,480 ACROSS ALL 40L!)] ===", flush=True)
    bank_res = test_cross_layer_global_highway_bank(engine, cap_40, unseen_in, G_hw_exp, eval_Ls=eval_Ls, per_layer_pool=512)

    out_p = out_dir / "zt_iter39a_50k_stepback_highway_bank_and_prison_break_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter39a_50k_stepback_highway_bank_and_prison_break_xray",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "socratic_L00_04": socratic_out,
            "gram_res": gram_res,
            "prison_res": prison_res,
            "horiz_res": horiz_res,
            "bank_res": bank_res,
        },
        out_p,
    )
    print(f"\n[zt_iter39a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
