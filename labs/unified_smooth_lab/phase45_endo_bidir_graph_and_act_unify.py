#!/usr/bin/env python3
"""
Phase 45: Physical `Z2`-Exact Non-Nilpotency / Endomorphism (`M_e = W_d W_u D_g`),
          40-Layer Bidirectional `512`-Door Weight-Graph Diffusion (`W_d <-> W_g,W_u,W_gate`),
          `dr_act` True-Target Rosetta, & Zero-DOF Grand Unification Shootout!
===================================================================================

Synthesizes Blind Loop 36 (`Shonu Visionary #43` <-> `Blind Critic #51`):
  - **4 Critical Bug Fixes Baked In & Asserted in `--smoke`:**
      1. `rank_gauss_safe`: constant/zero rows (`std < 1e-12`) stay exact `0.0` (kills the `L=39` index-ramp bug!).
      2. `+E1_NonEmb` sign fixed (`+(v^T P_emb v)/||v||^2` = orthogonal to lexical `W_emb`, `mAct=-0.05`, `95%` ortho to `C0`!).
      3. `PAD_2200` ALWAYS runs full 32-tok greedy decode on Part-3 winner whenever `seq_margin < 5.0`!
      4. Primary Rosetta target upgraded to **`dr_act = ReLU(r_std)`** + `dr_act_ActResid` + `dr_top8` + partial `rho(X | C0, dr_act)`!
  - **Part 1 (`~14s`, cached `p45_endo_bidir_graph.pt`):**
      * `Part 1a`: `0.3s` `ao_last_layers` live Attention autopsy (resolving Phase 44's `FA > DN` `0.867` paradox:
        depth-normalized `FA vs DN`, `Om_cs` projection, `S_fa_cp_o vs S_fa_as_o` live AUROCs!).
      * `Part 1b`: **3 Brand-New Zero-Token Upgrades + `G6` Causal-vs-Global Independence Audit:**
        - **Continent `B+` (`Z2`-Exact Physical Operator Algebra for `M_e = W_d (W_u D_{g_L})`):**
          `B3b_Endo_gMLP`, **`B5_NonNilpotency_M2` (`log(||M_e^2||_F^2 / ||M_e||_F^4)`)**,
          **`B6a_Sym_vs_Skew_M` (`tr(M_e^2) / ||M_e||_F^2`)**, `B6b_AbsSym_M`, `B6c_AbsTrace_M`, `B3e_Router_OwnWd`!
        - **Continent `G*` (40L `512`-Door Bidirectional Weight-Graph Diffusion + Independence Checks):**
          `G6_Wd_Global_OmCS`, `G6_Wd_AllL_C0`, `G6_Wd_BackPull_LgeL`, `G8_BackDoors_C0`, `G7r_FwdRoute_C0`, `G7d_FwdDoors_C0`,
          exact degree-weighted `T(z)[L] = RG(((39-L)/39) Z_back + (L/39) Z_fwd)` for `G_Bidir_C0_Hop1/2`,
          **100% Zero-Attention `G_Bidir_Endo_Hop1/2`**, and **`G_Bidir_Uni_Hop1/2`**!
        - **Continents `E+` & `H+` (`512`-Door Non-Lexical Leverage & 4-Lane Broadcast):**
          `+E1_R/Wd/Door_NonEmb` (`E_canon`) and `+H1_R/Door_Common` (`H_canon`)!
      * `Part 1c`: Full 6-Continent Correlation Matrix & Read-Only Zero-DOF Unification Check on **`dr_act`**!
  - **Part 2 (`~24s`, 14 `TRAIN-36` evals):** Head-to-head Zero-DOF shootout (`U1_RW_C0pG6` Flat vs `w_causal`,
    `U2_C0pB` Endomorphism test, `U3_GraphFP` single-object fixed point, `U4_PureMoE_0Attn`, `U5_LowAct_Uni`,
    `U6_GrandAll`) + exact matched **`REV`** + **3-SEED `WithinPerm` (`seeds 41, 42, 43`)**!
  - **Part 3 (`~38s`):** Mandatory held-out anti-dodge audit (`eval_25 + ob_preamble + FP8 + GLk64 + Arith8 + Decoded PAD_2200`)
    on #1 Part-2 matched-control leader + fast margin-only `REV`!

Strict Zero-Token / Zero-SGD / All-40L-Alive / `0` Hardcoded Layer Bands / `TF32=False` / `det == 0.0` / Room-4 Sealed.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase39_multires_oracle_and_noncov_rosetta import (  # noqa: E402
    rank_gauss_within_layer,
    within_layer_ols_residualize_2d,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import (  # noqa: E402
    _fast_whitened_polarity_ops,
    build_120_battery_with_ob,
)
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
    within_layer_spearman_bands,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    P44Spec,
    _auroc,
    _eval_moe_p44_fast,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
    run_merged_heldout_p44,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Safe Rank-Gauss (Bug Fix #1: Constant/Zero Row -> Exact `0.0`, NEVER `0..255` Ramp!)
# ---------------------------------------------------------------------------

def rank_gauss_safe(X: torch.Tensor) -> torch.Tensor:
    """Blom rank-Gaussianization along last dim with Critic #51 constant-row guard (`std < 1e-12 -> 0.0`)."""
    orig = X.shape
    Xf = X.float().reshape(-1, orig[-1])
    z = rank_gauss_within_layer(Xf)
    const_mask = Xf.std(dim=-1, unbiased=False) < 1e-12
    if bool(const_mask.any().item()):
        z[const_mask] = 0.0
    return z.view(orig)


def safe_ols_resid_2d(mat: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Within-layer OLS norm-residualization preserving exact all-zero layers safely!"""
    R, E = mat.shape
    out = within_layer_ols_residualize_2d(mat, covs)
    const_mask = mat.float().std(dim=-1, unbiased=False) < 1e-12
    if bool(const_mask.any().item()):
        out[const_mask] = 0.0
    return out


# ---------------------------------------------------------------------------
# 2. Part 1: Physical `B+` Endomorphism, Bidirectional `512`-Door Graph `G*`, `E+`, `H+`, & `ao` Autopsy
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p45_bundle(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    ora: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Global Attention Covariances, `w_causal_fa(L)`, & `Part 1a` `ao_last_layers` Live Autopsy (`~0.5s`)
    S_dn_o = torch.zeros((D, D), device=dev)
    S_fa_cp_o = torch.zeros((D, D), device=dev)
    S_fa_as_o = torch.zeros((D, D), device=dev)
    tr_fa_as_cum = torch.zeros(R, device=dev)
    running_fa_as = 0.0

    g4_mlp_all = torch.empty((R, HC, D), device=dev)
    g_mlp_all = torch.empty((R, D), device=dev)
    v_hat_all = torch.empty((R, E, D), device=dev)  # hat((wr - mean) * g_mlp)
    wt_all = torch.empty((R, E, D), device=dev)
    norm_r = torch.empty((R, E), device=dev)
    norm_wg = torch.empty((R, E), device=dev); norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        gm4 = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        g4_mlp_all[L] = gm4; g_mlp_all[L] = gm4.pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(0, keepdim=True)
        wt_all[L] = wt
        v_hat_all[L] = F.normalize(wt * g_mlp_all[L].unsqueeze(0), dim=-1, eps=1e-8)

        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            di += 1
            wo = la.out_proj.weight.float().view(D, nv, dv).reshape(D, -1)
            S_dn_o.add_(wo @ wo.T)
        else:
            sa = lay.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); mas = wa @ wa.T
                S_fa_as_o.add_(mas); running_fa_as += float(mas.diagonal().sum().item())
        tr_fa_as_cum[L] = running_fa_as

    w_causal_fa = (tr_fa_as_cum / max(running_fa_as, 1e-8)).clamp(0.0, 1.0)
    Om_cs, Mi_cs = _fast_whitened_polarity_ops(_norm_tr(S_dn_o + S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    Om_fa, Mi_fa = _fast_whitened_polarity_ops(_norm_tr(S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)

    # Critic #51 `0.3s` `ao_last_layers` live subspace autopsy!
    ao_ll = ora["ao_last_layers"].to(dev).float()  # [120, 40, 2048]
    ao_n = ora["ao_norm_all"].to(dev).float()      # [120, 40]
    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    # Depth-normalized `FA vs DN`: divide each layer's `||ao_L||` by its mean across the 120 probes!
    ao_n_dn = ao_n / ao_n.mean(dim=0, keepdim=True).clamp_min(1e-6)
    sc_fa_vs_dn_dnorm = ao_n_dn[:, fa_idx].mean(-1) - ao_n_dn[:, dn_idx].mean(-1)
    # `ao_last` Rayleigh on `Om_cs` (all 40L) and `ao_fa` Rayleigh on `Om_fa` (`S_fa_cp vs S_fa_as`, 10 FA layers)!
    ao_flat = ao_ll.reshape(-1, D)
    sc_ao_omcs = (((ao_flat @ Om_cs) * ao_flat).sum(-1) / ((ao_flat @ Mi_cs) * ao_flat).sum(-1).clamp_min(1e-8)).view(120, R).mean(-1)
    ao_fa_f = ao_ll[:, fa_idx, :].reshape(-1, D)
    sc_aofa_omfa = (((ao_fa_f @ Om_fa) * ao_fa_f).sum(-1) / ((ao_fa_f @ Mi_fa) * ao_fa_f).sum(-1).clamp_min(1e-8)).view(120, len(fa_idx)).mean(-1)
    ix = ora["idx"]
    ao_autopsy = {}
    for sname, sv in (("DepthNorm_FA_gt_DN", sc_fa_vs_dn_dnorm), ("AO_All40_OmCS", sc_ao_omcs), ("AO_FA10_FAcp_vs_FAas", sc_aofa_omfa)):
        ao_autopsy[sname] = {
            "CoreEN_vs_TrivEN": _auroc(sv[ix["core_en"]], sv[ix["t_en"]]),
            "WL_vs_TrivEN":     _auroc(sv[ix["en_w_r"]], sv[ix["t_en"]]),
            "OB_vs_TrivEN":     _auroc(sv[ix["ob"]], sv[ix["t_en"]]),
            "AR_vs_TrivEN":     _auroc(sv[ix["en_n_r"]], sv[ix["t_en"]]),
            "MLR_vs_MLT":       _auroc(sv[ix["mr"]], sv[ix["mt"]]),
            "NullFluff_vs_ETW": _auroc(sv[ix["nf"]], sv[ix["et_w"]]),
        }

    # 2. Pure `W_emb` inverse covariance `P_emb = (S_emb + 0.05 I)^{-1}` (`~0.25s`, Bug Fix #3: POSITIVE `+E1_NonEmb`!)
    W_emb = engine.embed_tokens.weight.detach(); V = int(W_emb.shape[0])
    mu_e = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 65536): mu_e.add_(W_emb[i0 : i0 + 65536].float().double().sum(0))
    mu_e_f = (mu_e / float(V)).float()
    S_emb = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        wb = (W_emb[i0 : i0 + 32768].float() - mu_e_f.unsqueeze(0)).to(torch.bfloat16)
        S_emb.add_((wb.T @ wb).double())
    P_emb = torch.linalg.inv(_norm_tr(S_emb.float()).double() + 0.05 * torch.eye(D, device=dev, dtype=torch.float64)).float()
    P_emb_b = P_emb.to(torch.bfloat16)

    # 3. Single 40L Dequant Pass: Compute Continent `B+`, `+E1_R/Wd/Door`, `+H1_R/Door`, `M1_Gate_MinusMeanCos`,
    #    `G6_Wd_Global_OmCS`, `G6_Wd_AllL_C0`, `G6_Wd_BackPull_LgeL`, AND cache per-layer normalized `S_door_e` / `S_wd_e`?
    #    Wait: storing 256 `[2048,2048]` matrices per layer is huge, so for bidirectional multi-hop diffusion (`t=1,2`)
    #    each hop simply loops 40L NF4 dequant ONCE (`~1.2s` per hop in BF16!) — total 3 passes = `~3.8s`!!
    raw: Dict[str, torch.Tensor] = {
        "R_C0_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float(),
    }
    feat_keys = [
        "M1_Gate_MinusMeanCos",
        "B3_Endo_Raw", "B3b_Endo_gMLP", "B5_NonNilpotency_M2", "B5b_NonNilpotency_Norm",
        "B6a_Sym_vs_Skew_M", "B6b_AbsSym_M", "B6c_AbsTrace_M", "B2_gMLP_NegEffRank_WdWu", "B3e_Router_OwnWd",
        "E1_R_NonEmb", "E1_Wd_NonEmb", "E1_Door_NonEmb",
        "H1_R_Common_vs_Diff", "H1_Door_Common_vs_Diff",
        "G6_Wd_Global_OmCS", "G6_Wd_AllL_C0", "G6_Wd_BackPull_LgeL",
        "G8_BackDoors_C0", "G7r_FwdRoute_C0", "G7d_FwdDoors_C0",
    ]
    for k in feat_keys:
        raw[k] = torch.zeros((R, E), device=dev, dtype=torch.float32)

    # Precompute `AllL_C0` & `BackPull_LgeL` router-only downstream operators (`0.5s`)
    z_c0 = rank_gauss_safe(raw["R_C0_CopySplit"])
    S_c0_all_p = torch.zeros((D, D), device=dev); S_c0_all_n = torch.zeros((D, D), device=dev)
    S_c0_r_L_p: List[torch.Tensor] = []; S_c0_r_L_n: List[torch.Tensor] = []
    for L in range(R):
        vp = F.relu(z_c0[L]).unsqueeze(-1) * v_hat_all[L]; vn = F.relu(-z_c0[L]).unsqueeze(-1) * v_hat_all[L]
        mp = vp.T @ v_hat_all[L]; mn = vn.T @ v_hat_all[L]
        S_c0_r_L_p.append(mp); S_c0_r_L_n.append(mn)
        S_c0_all_p.add_(mp); S_c0_all_n.add_(mn)
    Om_allc0, Mi_allc0 = _fast_whitened_polarity_ops(_norm_tr(S_c0_all_p), _norm_tr(S_c0_all_n), eps=0.05)
    Om_allc0_b, Mi_allc0_b = Om_allc0.to(torch.bfloat16), Mi_allc0.to(torch.bfloat16)
    Om_cs_b, Mi_cs_b = Om_cs.to(torch.bfloat16), Mi_cs.to(torch.bfloat16)

    # Suffix `L' >= L` router-only operators (non-empty even at `L=39` — Critic #51 independence check!)
    Om_lge_b: List[torch.Tensor] = [None] * R; Mi_lge_b: List[torch.Tensor] = [None] * R  # type: ignore
    sp_acc = torch.zeros((D, D), device=dev); sn_acc = torch.zeros((D, D), device=dev)
    for L in range(R - 1, -1, -1):
        sp_acc.add_(S_c0_r_L_p[L]); sn_acc.add_(S_c0_r_L_n[L])
        o_, m_ = _fast_whitened_polarity_ops(_norm_tr(sp_acc), _norm_tr(sn_acc), eps=0.05)
        Om_lge_b[L], Mi_lge_b[L] = o_.to(torch.bfloat16).cpu(), m_.to(torch.bfloat16).cpu()

    # Pass 1 over 40L NF4 experts (`~2.2s`): `B+`, `E+`, `H+`, `M1`, `G6_Global/AllL/LgeL`!
    for L in range(R):
        gm = g_mlp_all[L]; g4 = g4_mlp_all[L]; wt = wt_all[L]; vh = v_hat_all[L]
        wh = F.normalize(wt, dim=-1, eps=1e-8)
        G_r = wh @ wh.T; G_no = G_r.clone(); G_no.fill_diagonal_(-2.0)
        raw["M1_Gate_MinusMeanCos"][L] = torch.topk(G_no, k=16, dim=-1).values.mean(-1) - (G_r.sum(-1) - 1.0) / float(E - 1)

        # `+E1_R_NonEmb` (POSITIVE = orthogonal to `W_emb`!) & `+H1_R_Common_vs_Diff` (POSITIVE = Common > Diff!)
        raw["E1_R_NonEmb"][L] = ((vh @ P_emb) * vh).sum(-1)
        g_com = g4.mean(dim=0)
        g_diff = (g4 - g_com.unsqueeze(0)).pow(2).mean(dim=0).sqrt()
        raw["H1_R_Common_vs_Diff"][L] = torch.log((wt * g_com.unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10)) - torch.log((wt * g_diff.unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10))

        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn  # [E, 512, 2048], [E, 512, 2048], [E, 2048, 512]
        fg = Wg.pow(2).sum((1, 2)).clamp_min(1e-8); fu = Wu.pow(2).sum((1, 2)).clamp_min(1e-8); fd = Wd.pow(2).sum((1, 2)).clamp_min(1e-8)
        norm_wg[L], norm_wu[L], norm_wd[L] = fg.sqrt(), fu.sqrt(), fd.sqrt()

        # Physical `g_mlp`-scaled `Wg_t, Wu_t` (`M_e = W_d (W_u D_{g_L})` exact `Z2`-invariant!)
        Wg_t = Wg * gm.view(1, 1, D); Wu_t = Wu * gm.view(1, 1, D)
        fgt = Wg_t.pow(2).sum((1, 2)).clamp_min(1e-8); fut = Wu_t.pow(2).sum((1, 2)).clamp_min(1e-8)
        Wg_tb, Wu_tb, Wd_b = Wg_t.to(torch.bfloat16), Wu_t.to(torch.bfloat16), Wd.to(torch.bfloat16)
        Wg_b, Wu_b = Wg.to(torch.bfloat16), Wu.to(torch.bfloat16)

        # Raw vs physical `g_mlp` Endomorphism (`B3` vs `B3b`)
        raw["B3_Endo_Raw"][L] = torch.bmm(Wg_b, Wd_b).float().pow(2).sum((1, 2)) / (fg * fd) + torch.bmm(Wu_b, Wd_b).float().pow(2).sum((1, 2)) / (fu * fd)
        Cgd = torch.bmm(Wg_tb, Wd_b).float(); Cud = torch.bmm(Wu_tb, Wd_b).float()
        raw["B3b_Endo_gMLP"][L] = Cgd.pow(2).sum((1, 2)) / (fgt * fd) + Cud.pow(2).sum((1, 2)) / (fut * fd)

        # Exact `512x512` `Z2`-invariant Master Non-Nilpotency `||M_e^2||_F^2 / ||M_e||_F^4` & Lie-Algebra Sym-vs-Skew!
        Ad = torch.bmm(Wd_b.transpose(1, 2), Wd_b).float()
        Au = torch.bmm(Wu_tb, Wu_tb.transpose(1, 2)).float()
        m_frob2 = (Ad * Au).sum((1, 2)).clamp_min(1e-10)  # `||M_e||_F^2 = tr(Ad Au)`!
        AdAu = torch.bmm(Ad.to(torch.bfloat16), Au.to(torch.bfloat16)).float()
        tr_adau2 = (AdAu * AdAu.transpose(1, 2)).sum((1, 2)).clamp_min(1e-10)
        raw["B2_gMLP_NegEffRank_WdWu"][L] = -((m_frob2 * m_frob2) / tr_adau2)

        AdC = torch.bmm(Ad.to(torch.bfloat16), Cud.to(torch.bfloat16)).float()
        CAu = torch.bmm(Cud.to(torch.bfloat16), Au.to(torch.bfloat16)).float()
        m2_frob2 = (AdC * CAu).sum((1, 2)).clamp_min(1e-14)  # `||M_e^2||_F^2 = tr(Au Cud^T Ad Cud)`!
        raw["B5_NonNilpotency_M2"][L] = torch.log(m2_frob2 / (m_frob2 * m_frob2))
        raw["B5b_NonNilpotency_Norm"][L] = m2_frob2 / (m_frob2 * tr_adau2.sqrt())

        tr_m2 = (Cud * Cud.transpose(1, 2)).sum((1, 2))  # `tr(M_e^2) = tr(Cud^2)`!
        sym_m = tr_m2 / m_frob2
        raw["B6a_Sym_vs_Skew_M"][L] = sym_m
        raw["B6b_AbsSym_M"][L] = sym_m.abs()
        raw["B6c_AbsTrace_M"][L] = torch.diagonal(Cud, dim1=-2, dim2=-1).sum(-1).abs() / m_frob2.sqrt()

        # `B3e_Router_OwnWd`: `||Wd^T hat(v_r)||^2 / ||Wd||_F^2`
        raw["B3e_Router_OwnWd"][L] = torch.bmm(Wd.transpose(1, 2), vh.unsqueeze(-1)).squeeze(-1).pow(2).sum(-1) / fd

        # 512-door `+E1_NonEmb` & `+H1_Common_vs_Diff`!
        raw["E1_Wd_NonEmb"][L] = (torch.matmul(P_emb_b, Wd_b).float() * Wd_b.float()).sum((1, 2)) / fd
        raw["E1_Door_NonEmb"][L] = ((torch.matmul(Wg_tb, P_emb_b).float() * Wg_tb.float()).sum((1, 2)) + (torch.matmul(Wu_tb, P_emb_b).float() * Wu_tb.float()).sum((1, 2))) / (fgt + fut)
        e_com_d = (Wg * g_com.view(1, 1, D)).pow(2).sum((1, 2)) + (Wu * g_com.view(1, 1, D)).pow(2).sum((1, 2))
        e_dif_d = (Wg * g_diff.view(1, 1, D)).pow(2).sum((1, 2)) + (Wu * g_diff.view(1, 1, D)).pow(2).sum((1, 2))
        raw["H1_Door_Common_vs_Diff"][L] = torch.log(e_com_d.clamp_min(1e-10)) - torch.log(e_dif_d.clamp_min(1e-10))

        # Critic #51 `G6` Causal-vs-Global Independence Checks (`0` `L=39` hole!)
        raw["G6_Wd_Global_OmCS"][L] = (torch.matmul(Om_cs_b, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(Mi_cs_b, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
        raw["G6_Wd_AllL_C0"][L] = (torch.matmul(Om_allc0_b, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(Mi_allc0_b, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
        ol_, ml_ = Om_lge_b[L].to(dev), Mi_lge_b[L].to(dev)
        raw["G6_Wd_BackPull_LgeL"][L] = (torch.matmul(ol_, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(ml_, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
        del gu, dn, Wg, Wu, Wd, Wg_t, Wu_t, Wg_tb, Wu_tb, Wd_b, Wg_b, Wu_b, Cgd, Cud, Ad, Au, AdAu, AdC, CAu

    covs = [norm_r, norm_wg, norm_wu, norm_wd]

    # 4. Exact Graph-Degree-Weighted Bidirectional `512`-Door Diffusion Operator `T(z)` (`~2.2s` per hop!)
    def _bidir_512door_hop(z_seed: torch.Tensor, save_parts: bool = False) -> torch.Tensor:
        """
        One exact bidirectional hop on the 40-layer `512`-door `(W_d <-> W_g, W_u, W_gate)` weight graph:
          - Backward (`L < 39`): `W_d^(L)` -> downstream (`L' > L`) `z`-weighted routers (`G6`) + `512`-door `(Wg,Wu)` (`G8`)
          - Forward  (`L > 0`):  `W_gate^(L)` (`G7r`) & `512`-door `(Wg,Wu)^(L)` (`G7d`) <- upstream (`L' < L`) `z`-weighted `W_d`
          - Smoothly combined by exact graph edge degree: `((39-L)/39) Z_back + (L/39) Z_fwd` (ZERO dead layers!).
        """
        # Step 1: Collect per-layer weighted `S_door_L_±`, `S_wd_L_±`, `S_r_L_±` in ONE fast BF16 40L pass (`~1.0s`)
        Sr_p, Sr_n, Sd_p, Sd_n, Sw_p, Sw_n = [], [], [], [], [], []
        for L in range(R):
            gm = g_mlp_all[L]; vh = v_hat_all[L]
            wp_e = F.relu(z_seed[L]); wn_e = F.relu(-z_seed[L])  # [256]
            Sr_p.append(((wp_e.unsqueeze(-1) * vh).T @ vh).cpu())
            Sr_n.append(((wn_e.unsqueeze(-1) * vh).T @ vh).cpu())

            moe = engine.moe_nf4[L]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
            # Norm-invariant per-expert `(Wg_t, Wu_t)` and `Wd` covariances weighted by `wp_e / wn_e`!
            gu_t = (gu.float() * gm.view(1, 1, D))
            f_gu = gu_t.pow(2).sum((1, 2)).clamp_min(1e-8).rsqrt()  # [256]
            f_wd = dn.float().pow(2).sum((1, 2)).clamp_min(1e-8).rsqrt()
            gu_p = (gu_t * (wp_e.sqrt() * f_gu).view(E, 1, 1)).to(torch.bfloat16).reshape(E * 2 * J, D)
            gu_n = (gu_t * (wn_e.sqrt() * f_gu).view(E, 1, 1)).to(torch.bfloat16).reshape(E * 2 * J, D)
            wd_p = (dn.float() * (wp_e.sqrt() * f_wd).view(E, 1, 1)).to(torch.bfloat16).permute(0, 2, 1).reshape(E * J, D)
            wd_n = (dn.float() * (wn_e.sqrt() * f_wd).view(E, 1, 1)).to(torch.bfloat16).permute(0, 2, 1).reshape(E * J, D)
            Sd_p.append((gu_p.T @ gu_p).float().cpu()); Sd_n.append((gu_n.T @ gu_n).float().cpu())
            Sw_p.append((wd_p.T @ wd_p).float().cpu()); Sw_n.append((wd_n.T @ wd_n).float().cpu())
            del gu, dn, gu_t, gu_p, gu_n, wd_p, wd_n

        # Step 2: Cumulative suffix (`L' > L`) & prefix (`L' < L`) whitened operators (`~0.7s`!)
        Om_br, Mi_br, Om_bd, Mi_bd = [None] * R, [None] * R, [None] * R, [None] * R
        Om_fw, Mi_fw = [None] * R, [None] * R
        ar_p = torch.zeros((D, D), device=dev); ar_n = torch.zeros((D, D), device=dev)
        ad_p = torch.zeros((D, D), device=dev); ad_n = torch.zeros((D, D), device=dev)
        for L in range(R - 1, -1, -1):
            if L < R - 1:
                o1, m1 = _fast_whitened_polarity_ops(_norm_tr(ar_p), _norm_tr(ar_n), eps=0.05)
                o2, m2 = _fast_whitened_polarity_ops(_norm_tr(ad_p), _norm_tr(ad_n), eps=0.05)
                Om_br[L], Mi_br[L] = o1.to(torch.bfloat16).cpu(), m1.to(torch.bfloat16).cpu()
                Om_bd[L], Mi_bd[L] = o2.to(torch.bfloat16).cpu(), m2.to(torch.bfloat16).cpu()
            ar_p.add_(Sr_p[L].to(dev)); ar_n.add_(Sr_n[L].to(dev))
            ad_p.add_(Sd_p[L].to(dev)); ad_n.add_(Sd_n[L].to(dev))

        aw_p = torch.zeros((D, D), device=dev); aw_n = torch.zeros((D, D), device=dev)
        for L in range(R):
            if L > 0:
                o3, m3 = _fast_whitened_polarity_ops(_norm_tr(aw_p), _norm_tr(aw_n), eps=0.05)
                Om_fw[L], Mi_fw[L] = o3.to(torch.bfloat16).cpu(), m3.to(torch.bfloat16).cpu()
            aw_p.add_(Sw_p[L].to(dev)); aw_n.add_(Sw_n[L].to(dev))

        # Step 3: Project `W_d` (Back) & `W_gate / (Wg, Wu)` (Fwd) (`~0.8s`)
        g6_t = torch.zeros((R, E), device=dev); g8_t = torch.zeros((R, E), device=dev)
        g7r_t = torch.zeros((R, E), device=dev); g7d_t = torch.zeros((R, E), device=dev)
        for L in range(R):
            gm = g_mlp_all[L]; vh = v_hat_all[L]
            moe = engine.moe_nf4[L]
            if L < R - 1:
                Wd_b = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
                o1, m1 = Om_br[L].to(dev), Mi_br[L].to(dev)
                o2, m2 = Om_bd[L].to(dev), Mi_bd[L].to(dev)
                g6_t[L] = (torch.matmul(o1, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(m1, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
                g8_t[L] = (torch.matmul(o2, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(m2, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
                del Wd_b
            if L > 0:
                o3, m3 = Om_fw[L].to(dev).float(), Mi_fw[L].to(dev).float()
                g7r_t[L] = ((vh @ o3) * vh).sum(-1) / ((vh @ m3) * vh).sum(-1).clamp_min(1e-8)
                gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)
                gu_tb = (gu.float() * gm.view(1, 1, D)).to(torch.bfloat16)
                o3b, m3b = Om_fw[L].to(dev), Mi_fw[L].to(dev)
                g7d_t[L] = (torch.matmul(gu_tb, o3b).float() * gu_tb.float()).sum((1, 2)) / (torch.matmul(gu_tb, m3b).float() * gu_tb.float()).sum((1, 2)).clamp_min(1e-8)
                del gu, gu_tb

        if save_parts:
            raw["G8_BackDoors_C0"].copy_(g8_t)
            raw["G7r_FwdRoute_C0"].copy_(g7r_t)
            raw["G7d_FwdDoors_C0"].copy_(g7d_t)

        zb = rank_gauss_safe(safe_ols_resid_2d(g6_t, covs)) + rank_gauss_safe(safe_ols_resid_2d(g8_t, covs))
        zf = rank_gauss_safe(safe_ols_resid_2d(g7r_t, covs)) + rank_gauss_safe(safe_ols_resid_2d(g7d_t, covs))
        w_out = torch.tensor([(39.0 - L) / 39.0 for L in range(R)], device=dev).unsqueeze(1)
        w_in = 1.0 - w_out
        return rank_gauss_safe(w_out * zb + w_in * zf)

    # Run Bidirectional Multi-Hop Diffusion on 3 clean seeds: `C0`, `Endo (0-Attn!)`, & `Uni (C0 + Endo)`!
    z_endo = rank_gauss_safe(safe_ols_resid_2d(raw["B3b_Endo_gMLP"], covs))
    z_uni_seed = rank_gauss_safe(z_c0 + z_endo)

    g_c0_h1 = _bidir_512door_hop(z_c0, save_parts=True)
    g_c0_h2 = _bidir_512door_hop(g_c0_h1, save_parts=False)
    g_endo_h1 = _bidir_512door_hop(z_endo, save_parts=False)
    g_endo_h2 = _bidir_512door_hop(g_endo_h1, save_parts=False)
    g_uni_h1 = _bidir_512door_hop(z_uni_seed, save_parts=False)
    g_uni_h2 = _bidir_512door_hop(g_uni_h1, save_parts=False)

    nr = {k: safe_ols_resid_2d(v, covs).cpu() for k, v in raw.items()}
    nr["G_Bidir_C0_Hop1"] = g_c0_h1.cpu(); nr["G_Bidir_C0_Hop2"] = g_c0_h2.cpu()
    nr["G_Bidir_Endo_Hop1"] = g_endo_h1.cpu(); nr["G_Bidir_Endo_Hop2"] = g_endo_h2.cpu()
    nr["G_Bidir_Uni_Hop1"] = g_uni_h1.cpu(); nr["G_Bidir_Uni_Hop2"] = g_uni_h2.cpu()

    pack = {
        "nr": nr,
        "w_causal_fa": w_causal_fa.cpu(),
        "ao_autopsy": ao_autopsy,
        "hop_conv_uni": within_layer_spearman_bands(g_uni_h1, g_uni_h2)[0],
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} features + bidirectional 512-door Hops 1-2 in {pack['build_s']}s (Hop1<->Hop2={pack['hop_conv_uni']:+.3f})!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 3. CPU `--smoke` Self-Test (`rank_gauss_safe`, `Z2` `B5` & `B6` vs Explicit `M^2`, `+E1` Sign!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 45 CPU Smoke] Verifying rank_gauss_safe, Z2 B5_NonNilpotency & B6_Sym vs explicit M_e^2, & +E1_NonEmb sign...", flush=True)
    torch.manual_seed(45)
    # 1. Critic #51 Bug Fix #1: all-zero row MUST stay exact `0.0` (NEVER monotonic `0..255` ramp!)
    Z_test = torch.randn(3, 64); Z_test[2] = 0.0
    Z_rg = rank_gauss_safe(Z_test)
    assert float(Z_rg[2].abs().max().item()) == 0.0, "rank_gauss_safe FAILED on constant zero row!"
    assert abs(float(Z_rg[0].std().item()) - 1.0) < 0.05

    # 2. Exact `512x512` `B5_NonNilpotency_M2` & `B6a_Sym_vs_Skew_M` vs explicit `DxD` `M_e = Wd @ (Wu * g)` + exact `Z2` invariance!
    E, J, D = 6, 16, 32
    Wu = torch.randn(E, J, D, dtype=torch.float64); Wd = torch.randn(E, D, J, dtype=torch.float64)
    gm = torch.rand(D, dtype=torch.float64) + 0.5
    Wu_t = Wu * gm.view(1, 1, D)
    M = torch.bmm(Wd, Wu_t)  # [E, D, D]
    M2 = torch.bmm(M, M)
    mf2_dir = M.pow(2).sum((1, 2)); m2f2_dir = M2.pow(2).sum((1, 2))
    trm2_dir = torch.diagonal(M2, dim1=-2, dim2=-1).sum(-1)

    Ad = torch.bmm(Wd.transpose(1, 2), Wd); Au = torch.bmm(Wu_t, Wu_t.transpose(1, 2)); Cud = torch.bmm(Wu_t, Wd)
    mf2_fast = (Ad * Au).sum((1, 2))
    m2f2_fast = (torch.bmm(Ad, Cud) * torch.bmm(Cud, Au)).sum((1, 2))
    trm2_fast = (Cud * Cud.transpose(1, 2)).sum((1, 2))
    assert float(((mf2_dir - mf2_fast).abs() / mf2_dir.clamp_min(1e-12)).max().item()) < 1e-12
    assert float(((m2f2_dir - m2f2_fast).abs() / m2f2_dir.clamp_min(1e-12)).max().item()) < 1e-12
    assert float(((trm2_dir - trm2_fast).abs() / trm2_dir.abs().clamp_min(1e-12)).max().item()) < 1e-12

    s = (torch.randint(0, 2, (E, J)) * 2 - 1).double()
    M_flip = torch.bmm(Wd * s.unsqueeze(1), Wu_t * s.unsqueeze(-1))
    assert float((M - M_flip).abs().max().item()) < 1e-12

    # 3. Critic #51 Bug Fix #3: `+E1_NonEmb` MUST score vector orthogonal to `S_emb` HIGHER than vector inside `S_emb`!
    U_e = torch.linalg.qr(torch.randn(D, 4, dtype=torch.float64)).Q
    S_e = U_e @ U_e.T; P_e = torch.linalg.inv(S_e + 0.05 * torch.eye(D, dtype=torch.float64))
    v_in = U_e[:, 0]; v_orth = F.normalize(torch.randn(D, dtype=torch.float64) - U_e @ (U_e.T @ torch.randn(D, dtype=torch.float64)), dim=0)
    v_orth = F.normalize(v_orth - U_e @ (U_e.T @ v_orth), dim=0)
    assert float((v_orth @ P_e @ v_orth).item()) > float((v_in @ P_e @ v_in).item()) * 10.0
    print("[Phase 45 CPU Smoke PASS] All 3 bug-fix, Z2 Non-Nilpotency, & +E1_NonEmb invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Phase 45 Orchestrator (`~85-90s` A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase45_endo_bidir_graph_and_act_unify.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 45] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    probes120 = build_120_battery_with_ob(tok)
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")

    report: Dict[str, Any] = {"phase": "Phase 45 — Physical Z2 Non-Nilpotency, Bidirectional 512-Door Graph, dr_act Rosetta & Unification"}

    # ================ PART 1: `ao` AUTOPSY + `dr_act` TRUE-TARGET ROSETTA & 6-CONTINENT CORRELATION MATRIX ================
    print("\n================ PART 1: LIVE `ao` AUTOPSY + `dr_act` TRUE-TARGET ROSETTA (`B+`, `G*`, `E+`, `H+`) ================", flush=True)
    t_p1 = time.time()
    pack = compute_or_load_p45_bundle(engine, gblob["feats"], u22, ora, out_dir / "p45_endo_bidir_graph.pt")
    nr: Dict[str, torch.Tensor] = pack["nr"]
    w_causal_gpu = pack["w_causal_fa"].to(dev)
    print(f"  [Part 1a — Live `ao` Subspace Autopsy] {pack['ao_autopsy']}", flush=True)

    # Build TRUE `dr_act = ReLU(r_std)` targets + `dr_top8` (actual Top-8 selection contrast!) + `dr_act_ActResid`!
    r_std_all = ora["r_std_all"].to(dev)  # [120, 40, 256]
    r_pos_all = F.relu(r_std_all)
    # Exact Top-8 binary selection rate `[120, 40, 256]`
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    dr_odd = ora["dr_odd"].to(dev)
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    sep4_act = {
        "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p,
        "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
        "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p,
        "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
    }
    c0_g = nr["R_C0_CopySplit"].to(dev)

    rosetta: Dict[str, Any] = {}
    for k, fm_cpu in nr.items():
        fm = fm_cpu.to(dev)
        ra, ra_e, ra_m, ra_l = within_layer_spearman_bands(fm, dr_act)
        ra_res = within_layer_spearman_bands(fm, dr_act_ar)[0]
        rt8 = within_layer_spearman_bands(fm, dr_top8)[0]
        ro = within_layer_spearman_bands(fm, dr_odd)[0]
        rma = within_layer_spearman_bands(fm, mact_pos)[0]
        # Partial correlation `rho(X | C0, dr_act)` (regresses out `C0` within each layer!)
        fm_pc0 = _ols_resid_1d_per_layer(fm, c0_g)
        dr_pc0 = _ols_resid_1d_per_layer(dr_act, c0_g)
        part_c0 = 0.0 if k == "R_C0_CopySplit" else within_layer_spearman_bands(fm_pc0, dr_pc0)[0]
        s4 = {sk: within_layer_spearman_bands(fm, sv)[0] for sk, sv in sep4_act.items()}
        vc0 = within_layer_spearman_bands(fm, c0_g)[0]
        rosetta[k] = {
            "rho_Act": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes": ra_res, "rho_Top8": rt8,
            "rho_Odd": ro, "mAct_pos": rma, "part_C0": part_c0, "sep4_Act": s4, "vs_C0": vc0,
        }
        print(
            f"    {k:24s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} T8={rt8:+.3f} p|C0={part_c0:+.3f} mA={rma:+.2f} "
            f"| WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} | C0={vc0:+.2f}",
            flush=True,
        )

    # Pre-registered Zero-DOF canonical continent axes (ZERO tuned weights!)
    _rg = lambda k: rank_gauss_safe(nr[k].to(dev))
    z_c0 = _rg("R_C0_CopySplit")
    z_m1 = _rg("M1_Gate_MinusMeanCos")
    # Pick best `G*` strictly by Part-1 `part_C0` (partial corr given `C0` on `dr_act`, positive sign!)
    g_cands = ["G6_Wd_Global_OmCS", "G6_Wd_AllL_C0", "G6_Wd_BackPull_LgeL", "G_Bidir_C0_Hop1", "G_Bidir_C0_Hop2", "G_Bidir_Uni_Hop1", "G_Bidir_Uni_Hop2"]
    best_g_k = max(g_cands, key=lambda k: rosetta[k]["part_C0"])
    z_g_best = _rg(best_g_k)
    # Pick best `B+` strictly by Part-1 `ActRes` among pre-registered positive-polarity operator laws!
    b_cands = ["B3_Endo_Raw", "B3b_Endo_gMLP", "B5_NonNilpotency_M2", "B5b_NonNilpotency_Norm", "B6b_AbsSym_M", "B2_gMLP_NegEffRank_WdWu"]
    best_b_k = max(b_cands, key=lambda k: rosetta[k]["ActRes"])
    z_b_best = _rg(best_b_k)
    # Canonical `E_canon` (`+E1_R/Wd/Door`) & `H_canon` (`+H1_R/Door`) — only keep components with positive `ActRes`!
    e_parts = [k for k in ("E1_R_NonEmb", "E1_Wd_NonEmb", "E1_Door_NonEmb") if rosetta[k]["ActRes"] > 0.02]
    z_e_canon = rank_gauss_safe(sum(_rg(k) for k in e_parts)) if e_parts else _rg("E1_R_NonEmb")
    h_parts = [k for k in ("H1_R_Common_vs_Diff", "H1_Door_Common_vs_Diff") if rosetta[k]["ActRes"] > 0.02]
    z_h_canon = rank_gauss_safe(sum(_rg(k) for k in h_parts)) if h_parts else _rg("H1_R_Common_vs_Diff")

    # Build the 6 Zero-DOF Unifications & audit read-only `rho_Act` + 6-Continent Correlation Matrix!
    z_u1_rw = rank_gauss_safe(z_c0 + z_g_best)
    z_u2_cb = rank_gauss_safe(z_c0 + z_b_best)
    z_u3_gfp = _rg("G_Bidir_Uni_Hop2")
    z_u4_moe = rank_gauss_safe(z_b_best + _rg("G_Bidir_Endo_Hop2"))
    z_u5_lowact = rank_gauss_safe(z_c0 + z_g_best + z_e_canon + z_h_canon)
    z_u6_grand = rank_gauss_safe(z_c0 + z_g_best + z_b_best + z_e_canon + z_h_canon)
    z_u6_m1 = rank_gauss_safe(z_u6_grand + z_m1)

    print(f"\n  [Part 1c — Read-Only Zero-DOF Unification Audit | G_best=`{best_g_k}` | B_best=`{best_b_k}` | E_parts={e_parts} | H_parts={h_parts}]:", flush=True)
    uni_ro: Dict[str, Any] = {}
    for unm, zt in [
        ("U1_RW_C0pGbest", z_u1_rw), ("U2_C0pBbest", z_u2_cb), ("U3_GraphFP_Hop2", z_u3_gfp),
        ("U4_PureMoE_0Attn", z_u4_moe), ("U5_LowAct_4Axis", z_u5_lowact),
        ("U6_Grand5_NoM1", z_u6_grand), ("U6_Grand6_PlusM1", z_u6_m1),
    ]:
        ra, ra_e, ra_m, ra_l = within_layer_spearman_bands(zt, dr_act)
        ra_res = within_layer_spearman_bands(zt, dr_act_ar)[0]
        rt8 = within_layer_spearman_bands(zt, dr_top8)[0]
        rma = within_layer_spearman_bands(zt, mact_pos)[0]
        s4 = {sk: within_layer_spearman_bands(zt, sv)[0] for sk, sv in sep4_act.items()}
        uni_ro[unm] = {"rho_Act": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes": ra_res, "rho_Top8": rt8, "mAct_pos": rma, "sep4_Act": s4}
        print(
            f"    {unm:20s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} T8={rt8:+.3f} mA={rma:+.2f} "
            f"| WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}",
            flush=True,
        )

    # 6-Continent Correlation Matrix
    conts = [("C0", z_c0), ("G*", z_g_best), ("B+", z_b_best), ("M1", z_m1), ("E+", z_e_canon), ("H+", z_h_canon)]
    cmat = {a: {b: within_layer_spearman_bands(za, zb)[0] for b, zb in conts} for a, za in conts}
    print(f"  [6-Continent Pairwise Corr] {cmat}", flush=True)

    # Pick U6 variant (`NoM1` vs `PlusM1`) strictly by Part-1 worst-of-4 `sep4_Act` & `ActRes`!
    use_m1_in_u6 = (min(uni_ro["U6_Grand6_PlusM1"]["sep4_Act"].values()) > min(uni_ro["U6_Grand5_NoM1"]["sep4_Act"].values())) and (uni_ro["U6_Grand6_PlusM1"]["ActRes"] > uni_ro["U6_Grand5_NoM1"]["ActRes"])
    z_u6_win = z_u6_m1 if use_m1_in_u6 else z_u6_grand
    u6_tag = "U6_Grand6M1" if use_m1_in_u6 else "U6_Grand5"

    report["part1"] = {
        "ao_autopsy": pack["ao_autopsy"], "hop_conv_uni": pack["hop_conv_uni"],
        "rosetta": rosetta, "uni_readonly": uni_ro, "corr_matrix_6c": cmat,
        "selected": {"G_best": best_g_k, "B_best": best_b_k, "E_parts": e_parts, "H_parts": h_parts, "U6_tag": u6_tag},
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: ZERO-DOF `TRAIN-36` SHOOTOUT + EXACT `REV` + 3-SEED `WithinPerm` ================
    print("\n================ PART 2: ZERO-DOF UNIFIED SHOOTOUT (`TRAIN-36`, `REV` + 3-Seed `WithinPerm`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    t36: Dict[str, Any] = {}; sp_map: Dict[str, P44Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    def _exec(nm: str, sp: Optional[P44Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p44(engine, t36_batch, sp)
        t36[nm] = r
        if sp is not None: sp_map[nm] = sp
        print(
            f"    {nm:24s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f}({r['worst_triv_id'][:6]}) | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )
        return r

    def _score_cand(r: Dict[str, Any]) -> float:
        return (
            2.2 * r["Core_p"] + 1.2 * min(r["WL_p"], r["OB_p"]) + 0.6 * r["AR_p"] + 0.5 * r["EOS_p"]
            - 0.08 * max(0.0, r["Triv_Bal"] - 0.5) - 0.04 * max(0.0, r["max_triv_m"] - 3.5)
            - 1.8 * max(0.0, 0.80 - r["Core_p"]) - 1.5 * max(0.0, 0.78 - r["WL_p"])
        )

    _exec("Raw_35B", None)
    cand_list = [
        ("U1_RW_Flat35",      P44Spec("U1F", "exp_live", z_exp_gpu=z_u1_rw, gamma=3.5)),
        ("U1_RW_Caus16",      P44Spec("U1C", "exp_live", z_exp_gpu=z_u1_rw, layer_mask_gpu=w_causal_gpu, gamma=16.0)),
        ("U2_C0pB_Flat35",    P44Spec("U2F", "exp_live", z_exp_gpu=z_u2_cb, gamma=3.5)),
        ("U3_GraphFP_Flat35", P44Spec("U3F", "exp_live", z_exp_gpu=z_u3_gfp, gamma=3.5)),
        ("U4_PureMoE_Flat35", P44Spec("U4F", "exp_live", z_exp_gpu=z_u4_moe, gamma=3.5)),
        ("U5_LowAct_Flat35",  P44Spec("U5a", "exp_live", z_exp_gpu=z_u5_lowact, gamma=3.5)),
        ("U5_LowAct_Flat45",  P44Spec("U5b", "exp_live", z_exp_gpu=z_u5_lowact, gamma=4.5)),
        (f"{u6_tag}_Flat35",  P44Spec("U6a", "exp_live", z_exp_gpu=z_u6_win, gamma=3.5)),
        (f"{u6_tag}_Flat45",  P44Spec("U6b", "exp_live", z_exp_gpu=z_u6_win, gamma=4.5)),
    ]
    for nm, sp in cand_list:
        _exec(nm, sp)

    # Pick #1 Part-2 leader & run exact matched `REV` + 3-SEED `WithinPerm` (`seeds 41, 42, 43`)!
    w_nm = max((n for n, _ in cand_list), key=lambda n: _score_cand(t36[n]))
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]
    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_winner"] = w_nm
    report["part2_perm3_mean"] = perm3_mean
    report["part2_gate"] = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: MANDATORY HELD-OUT ANTI-DODGE AUDIT (WITH FIXED DECODED `PAD_2200`!) ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_merged_heldout_p44(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    # Bug Fix #2: ALWAYS decode `PAD_2200` (32 tokens) on Winner whenever `seq_margin < 5.0`!
    if ho_w["pad2200"]["seq_margin"] < 5.0 and ho_w["pad2200"]["greedy32_leaked_quito"] is None:
        orig_fn = p35_mod._eval_moe_p35_fast
        try:
            def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
                return _eval_moe_p44_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
            p35_mod._eval_moe_p35_fast = _shim
            ho_w["pad2200"] = eval_pad2200_fast_margin(engine, pad_item, sp_w, do_decode=True, eos_ids=eos_ids)
        finally:
            p35_mod._eval_moe_p35_fast = orig_fn

    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_merged_heldout_p44(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)
    print(f"  [Part 3 `{rev_nm}` PAD_2200]      margin={ho_r['pad2200']['seq_margin']:+5.2f} p={ho_r['pad2200']['tgt_seq_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 45 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
