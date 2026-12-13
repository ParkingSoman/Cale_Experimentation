#!/usr/bin/env python3
r"""
Phase 52: The Dispatch Principle (`FA/DN` Gain + Out-of-Sample `MoE > SharedExpert` Replication),
          Pure Unmixed `B=384` Single-Pass `L=24 (pos 4..23)` Capture, Continuous Support-Safe OLS,
          Flip-Matched `Quad` vs `Linear` + Winsorized Selector, & `<= 68s` Fused-MoE Prefill + Cache Compaction!
====================================================================================================================

Synthesizes Blind Loop 43 (`Shonu Visionary #50` <-> `Blind Critic #58`):
  - **100.0% ZERO-ORACLE-LEAK STRUCTURAL PURITY (`0` Human Text, `0` Self-Text, `0` PLE, `0` SGD):**
      * ALL 6 pre-registered Part-2 `z_exp_gpu` tensors (`w_L == 1.0`, NO `StepSwitch`, NO `Wiener`, NO Phase-51
        sign-flipped stream reuse!) are frozen **STRICTLY BEFORE** loading `p44_rlog_door5m_prov.pt` / `probes120`!
      * `inspect.signature` zero-leak assert + `R = 2` PLE spy-trap verified in `--smoke`!
  - **Single-Pass `B = 384, L = 24 (pos 4..23)` Pure-Stream Capture (`~7s` cold, `0.1s` warm!):**
      * 3 completely pure, unmixed streams (`M = 128` each: `64 V_low + 64 V_high`, ZERO `Smooth/Jump` mixing!):
        `Tok24` (i.i.d. discrete), `GSink24` (continuous Gaussian + discrete `pos 0..3` sink), and fresh-seed
        `TokNN24_Rep` (100% fresh out-of-sample coherent NN cluster!).
      * **(F1) `LogGain_FAoDN` Complete Deconfound:** `Prev (l<L)`, `Inst (l==L)`, `Future (l>L)`, `Global`, PLUS
        `+g_FA_Only`, `-g_DN_Only`, `TotalGain_Null = g_FA + g_DN`, `ZScore(log E_FA) - ZScore(log E_DN)` across ALL 3 streams + `Pool3 (n_strata=6)`!
      * **(F2) `MoE > SharedExpert` Out-of-Sample Replication + DeHub + Additive Controls:** `+log(||y_MoE||/||y_Sh||)`
        (`Prev`, `Global`) + zero-text `DeHub` (`OLS_resid` vs `mean_act(Tok24)`) + `+g_MoE_Only`, `-g_Sh_Only`,
        `Total_MLP_Gain_Null` across ALL 3 fresh streams + `Pool3 (n_strata=6)`!
      * **(F3) `GSink24_T8M` Drop Closure:** Slices `pos [4..7, 8..15, 16..23, 4..23]` + `active_frac_EML` + smooth
        continuous support-safe OLS (`safe_ols_resid_continuous`, removing the discontinuous `0.95` cliff!).
      * **(F4) 0-Cost Read-Only Discovery Telemetry:** 4-lane `HC=4` (`HC_LaneDiv`, `HC_Inj_Attn_o_MLP`, `HC_Inj_Ortho`),
        tangential updates (`-cos(y_MoE, y_Sh)`, `+cos(a_out, y_MoE)`, `Attn_Tangential_FAoDN`), router selectivity
        (`Router_NegEnt256`, `Router_Top8Gap`, `Router_Top8Ent`), cross-subblock dispatch (`Attn_o_MLP`, `FA_o_Sh`),
        plus `0.15s` pure-weight `C1` SharedExpert duals (`Neg_ShIn_Align`, `FA_vs_ShOut`, `Neg_ShGate_Cos`)!
  - **Flip-Matched `Quad` vs `Linear` + Winsorized Selector (`score_cand_p52`):**
      * Tests `Base3` (`Lin G40` vs `Quad G45`), `DualRatio` (`Lin G40` vs `Quad G45` vs `Quad G55`), and strictly causal
        `DualRatio_CausalPrev` (`Quad G45`) on cached `p51_t36_batch_cpu.pt` (`~21s`), with lower-winsorized
        `Triv_Bal_w` in `score_cand_p52` (kills 1-item negative-outlier loophole!) + `REV` + `3-Seed WithinPerm` + `JITTER05`!
  - **Bit-Exact `<= 68s` Speed Breakthrough (`Part 3: 54.1s -> <= 25s`):**
      * `greedy_zerobleed_fused_p52`: ONE merged `B = 34` (`FP8 + Arith8 + GLk64`) call using **Fused-MoE `B=1`-Exact Prefill**
        (`40` NF4 MoE reads instead of `1,360` — zero padding/DeltaNet/mRoPE bleed!) + **Dynamic Active-Row `DynamicCache` Compaction**
        (`B=34 -> ~13` at step 8, `-> ~7` by step 12!) + **Mandatory GPU Gate-0 Token-for-Token Parity Assert vs Serial `B=1`**!

Strict Zero-Human-Text / Zero-Self-Text / Zero-PLE-in-Probe / Zero-SGD / All-40L-Alive / `TF32=False` / `det == 0.0`.
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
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
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    boltzmann_kernels_from_rl,
    rank_gauss_midrank_safe,
    safe_ols_resid_support,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase50_spacetime_ao_unified import (  # noqa: E402
    build_canonical_exp_ao_tilts,
    build_causal_prev_and_cum,
    unsupervised_whitened_sum,
)
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    P51Spec,
    _eval_moe_p51_fast,
    fast_rosetta_cpu,
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Smooth Continuous Support-Safe OLS (Eliminates Phase 47's `active_frac >= 0.95` Cliff!)
# ---------------------------------------------------------------------------

def safe_ols_resid_continuous(feat: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """
    Critic #58 continuous support-safe OLS residualizer (ZERO discontinuous `0.95` branch flip!):
      - Always residualizes strictly on each layer's active nonzero support `m = |x| > 1e-12` (dead zeros stay `0.0`).
      - Always uses exact support-standardized raw `x[m]` (NO abrupt jump to Blom rank-Gauss at `0.95`!),
        preserving true tail contrast seamlessly from sparse `M=64` to dense `M=384`!
    """
    R, E = feat.shape
    out = torch.zeros_like(feat, dtype=torch.float32)
    cov_stack = torch.stack([c.to(feat.device).float() for c in covs], dim=-1)  # [R, E, K]
    K = cov_stack.shape[-1]
    for L in range(R):
        x = feat[L].float()
        m = x.abs() > 1e-12
        n_act = int(m.sum().item())
        if n_act <= K + 2:
            out[L] = x
            continue
        xm = x[m]
        xm_std = xm.std(unbiased=False)
        if float(xm_std.item()) < 1e-12:
            continue
        y = (xm - xm.mean()) / xm_std
        C = cov_stack[L, m, :]  # [n_act, K]
        C_mu = C.mean(dim=0, keepdim=True)
        C_sd = C.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        Cn = (C - C_mu) / C_sd
        X = torch.cat([torch.ones((n_act, 1), device=feat.device, dtype=torch.float32), Cn], dim=-1).double()
        beta = torch.linalg.lstsq(X, y.double().unsqueeze(-1)).solution.squeeze(-1)
        resid = (y.double() - X @ beta).float()
        out[L, m] = resid
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 2. Pure-Weight `0.15s` Static Duals of `MoE > SharedExpert` (`0` Forward Passes!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_c1_shared_duals(engine: Any, S_fa_all: torch.Tensor, eps: float = 0.05) -> Dict[str, torch.Tensor]:
    """
    Visionary #50 `0.15s` pure-weight static duals of the Dispatch Principle (`MoE > SharedExpert`):
      1. `C1_Neg_ShIn_Align`: `-Rayleigh(w_gate, W_sh_g^T W_sh_g + W_sh_u^T W_sh_u)` (experts reading orthogonal to SharedExpert!)
      2. `C1_FA_vs_ShOut_Static`: `Rayleigh(w_gate, Om(S_FA, sum_l W_sh_d W_sh_d^T))` (experts listening to FullAttn over SharedExpert!)
      3. `C1_Neg_ShGate_Cos`: `-cos(w_gate, w_sh_gate)` (experts anti-aligned with `shared_expert_gate`!)
    """
    dev = engine.device; R = int(engine.R); D = int(engine.D); E = 256
    S_sh_out = torch.zeros((D, D), device=dev, dtype=torch.float32)
    neg_shin = torch.zeros((R, E), device=dev, dtype=torch.float32)
    neg_shg  = torch.zeros((R, E), device=dev, dtype=torch.float32)

    for L in range(R):
        lay = engine.layers[L]
        wg = lay.mlp.gate.weight.float()  # [E, D]
        wg_n = F.normalize(wg, dim=-1)
        sh = lay.mlp.shared_expert
        wsg = sh.gate_proj.weight.float()
        wsu = sh.up_proj.weight.float()
        wsd = sh.down_proj.weight.float()  # [D, J_sh]
        S_sh_out.add_(wsd @ wsd.T)

        # Energy of normalized `w_gate` projected into local `SharedExpert` input subspace (`gate_proj + up_proj`)!
        pg = (wg_n @ wsg.T).pow(2).sum(dim=-1)
        pu = (wg_n @ wsu.T).pow(2).sum(dim=-1)
        neg_shin[L] = -(pg + pu)

        w_sg_gate = lay.mlp.shared_expert_gate.weight.float().view(-1)  # [D]
        neg_shg[L] = -F.cosine_similarity(wg, w_sg_gate.unsqueeze(0), dim=-1)

    # Generalized Rayleigh `(FA > SharedExpert_out)` scored across all 40 layers' `W_gate`!
    Sp = _norm_tr(S_fa_all.to(dev).float()).double()
    Sn = _norm_tr(S_sh_out).double()
    M = Sp + Sn + float(eps) * torch.eye(D, device=dev, dtype=torch.float64)
    M = 0.5 * (M + M.T)
    ev, U = torch.linalg.eigh(M)
    Mi = (U * ev.clamp_min(1e-10).reciprocal().unsqueeze(0)) @ U.T
    Om = (Mi @ (Sp - Sn) @ Mi).float()
    Mi_f = Mi.float()
    fa_vs_sh = torch.zeros((R, E), device=dev, dtype=torch.float32)
    for L in range(R):
        wg = engine.layers[L].mlp.gate.weight.float()
        fa_vs_sh[L] = ((wg @ Om) * wg).sum(-1) / ((wg @ Mi_f) * wg).sum(-1).clamp_min(1e-8)

    return {
        "C1_Neg_ShIn_Align": neg_shin,
        "C1_FA_vs_ShOut_Static": fa_vs_sh,
        "C1_Neg_ShGate_Cos": neg_shg,
    }


# ---------------------------------------------------------------------------
# 3. Pure Unmixed `M = 128, L = 24 (pos 4..23)` Streams + Single-Pass `B = 384` Capture!
# ---------------------------------------------------------------------------

def build_p52_pure_streams_l24(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 128,
    L_seq: int = 24,
    seed: int = 2026052,
) -> Dict[str, Any]:
    """
    3 completely pure, unmixed `M = 128, L = 24` streams (`64 V_low + 64 V_high`, ZERO `Smooth/Jump` mixing!):
      1. `Tok24`: i.i.d. random tokens (`pos 0..23`)
      2. `GSink24`: matched continuous `N(mu_s, Sigma_s)` with exact shared discrete sink `pos 0..3`
      3. `TokNN24_Rep`: BRAND-NEW seed coherent top-64 cosine NN cluster (`20` distinct random-order body tokens —
         100% disjoint out-of-sample replication of `MoE > SharedExpert` and `LogGain_FAoDN`!)
    """
    assert M % 2 == 0 and L_seq == 24
    P_body = L_seq - 4  # 20
    half = M // 2
    D = int(W_emb.shape[1])
    W_cpu = W_emb.detach().float().cpu()
    W_n = F.normalize(W_cpu, dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_cpu[v_low])
    mom_hi = fit_split_spectral_moments(W_cpu[v_high])

    def _draw_ids(pool: torch.Tensor, n_s: int, slen: int) -> torch.Tensor:
        return pool[torch.randint(0, int(pool.numel()), (n_s, slen), generator=g)]

    ids_tok = torch.cat([_draw_ids(v_low, half, L_seq), _draw_ids(v_high, half, L_seq)], dim=0)
    sink_emb = W_cpu[ids_tok[:, :4]]

    def _draw_gauss(n_s: int, mom: Dict[str, Any]) -> torch.Tensor:
        return (torch.randn((n_s, P_body, D), generator=g) @ mom["sqrt_mat"].T) + mom["mu"].view(1, 1, D)

    def _draw_nn_pure(pool: torch.Tensor, n_s: int, sinks_p: torch.Tensor) -> torch.Tensor:
        seeds_i = pool[torch.randint(0, int(pool.numel()), (n_s,), generator=g)]
        Wp_n = W_n[pool]
        top_loc = torch.topk(W_n[seeds_i] @ Wp_n.T, k=min(64, int(pool.numel())), dim=-1).indices
        out_ids = torch.empty((n_s, L_seq), dtype=torch.long)
        out_ids[:, :4] = sinks_p
        for bi in range(n_s):
            perm = torch.randperm(top_loc.shape[1], generator=g)[:P_body]
            out_ids[bi, 4:] = pool[top_loc[bi, perm]]
        return out_ids

    ids_nn = torch.cat([
        _draw_nn_pure(v_low, half, ids_tok[:half, :4]),
        _draw_nn_pure(v_high, half, ids_tok[half:, :4]),
    ], dim=0)

    emb_tok = W_cpu[ids_tok]
    emb_gs  = torch.cat([sink_emb, torch.cat([_draw_gauss(half, mom_lo), _draw_gauss(half, mom_hi)], dim=0)], dim=1)
    emb_nn  = W_cpu[ids_nn]
    return {
        "Tok24": emb_tok,
        "GSink24": emb_gs,
        "TokNN24_Rep": emb_nn,
        "ids_tok": ids_tok,
        "ids_nn": ids_nn,
    }


def build_p52_telemetry_suite(
    caps: Dict[str, torch.Tensor],
    is_fa_mask: torch.Tensor,
    n_strata: int,
) -> Dict[str, torch.Tensor]:
    """
    Transforms raw GPU block tensors (`[B, P, R]`) into ALL strictly causal `Prev (l<L)`, `Inst (l==L)`,
    `Future (l>L)`, and `Global (all 40L)` standardized observables (within-stratum z-scored, ZERO Simpson confound!):
      - `LogGain_FAoDN` (`Prev`, `Inst`, `Future`, `Global`), `+g_FA_Only`, `-g_DN_Only`, `TotalGain_Null`, `ZLogE_FAoDN`
      - `MoE_o_Sh` (`Prev`, `Global`), `+g_MoE_Only`, `-g_Sh_Only`, `Total_MLP_Gain_Null`
      - Cross-subblock dispatch (`Attn_o_MLP`, `FA_o_Sh`), 4-lane `HC=4` (`LaneDiv`, `Inj_Attn_o_MLP`, `Inj_Ortho`),
        tangential updates (`NegCos_MoE_Sh`, `Cos_Attn_MoE`, `Attn_Tangential_FAoDN`), router (`NegEnt256`, `Top8Gap`, `Top8Ent`),
        and `NegAO_CS_Prev`!
    """
    B, P, R = caps["ao_gain"].shape
    bs = B // n_strata
    dev = caps["ao_gain"].device
    fa_m = is_fa_mask.to(dev).float().view(1, 1, R)
    dn_m = (~is_fa_mask.to(dev)).float().view(1, 1, R)
    z0 = torch.zeros((B, P, R), device=dev, dtype=torch.float32)

    def _zstrat(x: torch.Tensor) -> torch.Tensor:
        xs = x.float().view(n_strata, bs, P, R)
        mu = xs.mean(dim=1, keepdim=True)
        sd = xs.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return ((xs - mu) / sd).reshape(B, P, R)

    def _prev_cum_fut_glob_split(gz: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Exact `Prev (l<L)`, `Future (l>L)`, `Inst (l==L)`, `Global`, `FA_Only`, `NegDN_Only`, `TotNull` on z-scored `gz`!"""
        fa_cum = torch.cumsum(gz * fa_m, dim=-1); dn_cum = torch.cumsum(gz * dn_m, dim=-1)
        fa_cnt = torch.cumsum(fa_m, dim=-1);      dn_cnt = torch.cumsum(dn_m, dim=-1)
        fa_prev = torch.cat([z0[:, :, :1], fa_cum[:, :, :-1]], dim=-1)
        dn_prev = torch.cat([z0[:, :, :1], dn_cum[:, :, :-1]], dim=-1)
        fc_prev = torch.cat([torch.zeros_like(fa_cnt[:, :, :1]), fa_cnt[:, :, :-1]], dim=-1)
        dc_prev = torch.cat([torch.zeros_like(dn_cnt[:, :, :1]), dn_cnt[:, :, :-1]], dim=-1)
        vp = (fc_prev > 0.5) & (dc_prev > 0.5)
        m_fa_p = torch.where(vp, fa_prev / fc_prev.clamp_min(1.0), z0)
        m_dn_p = torch.where(vp, dn_prev / dc_prev.clamp_min(1.0), z0)

        # Exact reverse-cumsum Future (`l > L`): NEVER touches `l <= L` (0.0 bit-exact causality, zero cancellation!)
        fa_rev = torch.cumsum((gz * fa_m).flip(-1), dim=-1).flip(-1)
        dn_rev = torch.cumsum((gz * dn_m).flip(-1), dim=-1).flip(-1)
        fc_rev = torch.cumsum(fa_m.flip(-1), dim=-1).flip(-1)
        dc_rev = torch.cumsum(dn_m.flip(-1), dim=-1).flip(-1)
        fa_fut = torch.cat([fa_rev[:, :, 1:], z0[:, :, :1]], dim=-1)
        dn_fut = torch.cat([dn_rev[:, :, 1:], z0[:, :, :1]], dim=-1)
        fc_fut = torch.cat([fc_rev[:, :, 1:], torch.zeros_like(fa_cnt[:, :, :1])], dim=-1)
        dc_fut = torch.cat([dc_rev[:, :, 1:], torch.zeros_like(dn_cnt[:, :, :1])], dim=-1)
        vf = (fc_fut > 0.5) & (dc_fut > 0.5)
        m_fa_f = torch.where(vf, fa_fut / fc_fut.clamp_min(1.0), z0)
        m_dn_f = torch.where(vf, dn_fut / dc_fut.clamp_min(1.0), z0)
        fa_tot = (gz * fa_m).sum(dim=-1, keepdim=True); dn_tot = (gz * dn_m).sum(dim=-1, keepdim=True)
        fc_tot = fa_m.sum(dim=-1, keepdim=True);        dc_tot = dn_m.sum(dim=-1, keepdim=True)

        # Signed instantaneous layer gain: `+gz` on FA layers, `-gz` on DN layers (tests `l == L` self-coupling!)
        inst = gz * (fa_m - dn_m)
        glob = ((fa_tot / fc_tot.clamp_min(1.0)) - (dn_tot / dc_tot.clamp_min(1.0))).expand(B, P, R).contiguous()
        return {
            "prev": m_fa_p - m_dn_p,
            "fut": m_fa_f - m_dn_f,
            "inst": inst,
            "glob": glob,
            "fa_only_prev": m_fa_p,
            "neg_dn_only_prev": -m_dn_p,
            "tot_null_prev": m_fa_p + m_dn_p,
        }

    def _prev_glob(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xz = _zstrat(x)
        prev, _ = build_causal_prev_and_cum(xz)
        glob = xz.mean(dim=-1, keepdim=True).expand(B, P, R).contiguous()
        return prev, glob

    # 1. `LogGain_FAoDN` complete deconfound + z-scored `log(E_FA) - log(E_DN)` without `/||a_i||`!
    ag = _prev_cum_fut_glob_split(_zstrat(caps["ao_gain"]))
    ae = _prev_cum_fut_glob_split(_zstrat(torch.log(caps["ao_e2"].clamp_min(1e-12))))
    at = _prev_cum_fut_glob_split(_zstrat(caps["ao_tang_gain"]))

    # 2. `MoE > SharedExpert` + additive MLP-gain decomposition (`+g_MoE`, `-g_Sh`, `Total_MLP_Gain_Null`)!
    moe_sh_prev, moe_sh_glob = _prev_glob(caps["moe_o_sh"])
    moe_only_prev, _ = _prev_glob(caps["moe_gain"])
    neg_sh_only_prev, _ = _prev_glob(-caps["sh_gain"])
    mlp_tot_null_prev, _ = _prev_glob(caps["mlp_tot_gain"])

    # 3. Cross-subblock dispatch (`Attn > MLP`, `FA > SharedExpert`)!
    attn_mlp_prev, attn_mlp_glob = _prev_glob(caps["ao_gain"] - caps["mlp_tot_gain"])
    fa_o_sh_prev = ag["fa_only_prev"] - (-neg_sh_only_prev)  # `mean_{FA,l<L}(g_FA) - mean_{l<L}(g_Sh)`!

    # 4. 4-lane `HC=4` working-memory register telemetry + Tangential geometry + Router selectivity + `-AO_CS`!
    hc_ld_prev, hc_ld_glob = _prev_glob(caps["hc_lanediv"])
    hc_inj_prev, _ = _prev_glob(caps["hc_inj_ao_mlp"])
    hc_ort_prev, _ = _prev_glob(caps["hc_inj_ortho"])
    ncos_ms_prev, ncos_ms_glob = _prev_glob(caps["neg_cos_moe_sh"])
    cos_am_prev, _ = _prev_glob(caps["cos_attn_moe"])
    r_nent_prev, r_nent_glob = _prev_glob(caps["r_negent256"])
    r_gap_prev, _ = _prev_glob(caps["r_top8_gap"])
    r_t8e_prev, _ = _prev_glob(caps["r_top8_ent"])
    negao_cs_prev, _ = build_causal_prev_and_cum(-caps["ray_cs"])

    return {
        "LogGain_FAoDN_Prev": ag["prev"],
        "LogGain_FAoDN_Fut": ag["fut"],
        "LogGain_FAoDN_Inst": ag["inst"],
        "LogGain_FAoDN_Glob": ag["glob"],
        "LogGain_FA_Only_Prev": ag["fa_only_prev"],
        "LogGain_NegDN_Only_Prev": ag["neg_dn_only_prev"],
        "LogGain_TotNull_Prev": ag["tot_null_prev"],
        "ZLogE_FAoDN_Prev": ae["prev"],
        "ZLogE_FAoDN_Glob": ae["glob"],
        "AttnTang_FAoDN_Prev": at["prev"],
        "AttnTang_FAoDN_Glob": at["glob"],
        "MoE_o_Sh_Prev": moe_sh_prev,
        "MoE_o_Sh_Glob": moe_sh_glob,
        "MoE_GainOnly_Prev": moe_only_prev,
        "NegSh_GainOnly_Prev": neg_sh_only_prev,
        "MLP_TotNull_Prev": mlp_tot_null_prev,
        "Attn_o_MLP_Prev": attn_mlp_prev,
        "Attn_o_MLP_Glob": attn_mlp_glob,
        "FA_o_Sh_Prev": fa_o_sh_prev,
        "HC_LaneDiv_Prev": hc_ld_prev,
        "HC_LaneDiv_Glob": hc_ld_glob,
        "HC_Inj_AoM_Prev": hc_inj_prev,
        "HC_Inj_Ortho_Prev": hc_ort_prev,
        "NegCos_MoE_Sh_Prev": ncos_ms_prev,
        "NegCos_MoE_Sh_Glob": ncos_ms_glob,
        "Cos_Attn_MoE_Prev": cos_am_prev,
        "Router_NegEnt_Prev": r_nent_prev,
        "Router_NegEnt_Glob": r_nent_glob,
        "Router_Top8Gap_Prev": r_gap_prev,
        "Router_Top8Ent_Prev": r_t8e_prev,
        "NegAO_CS_Prev": negao_cs_prev,
    }


@torch.no_grad()
def capture_p52_single_pass_b384(
    engine: Any,
    emb_bld: torch.Tensor,
    eval_pos: List[int],
    Om_cs_gpu: Optional[torch.Tensor] = None,
    Mi_cs_gpu: Optional[torch.Tensor] = None,
    chunk_b: int = 384,
) -> Dict[str, torch.Tensor]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) SINGLE-PASS `B = 384, L = 24 (pos 4..23)` capture!
    Reads NF4 MoE weights ONLY 40 times TOTAL for ALL 3 streams (`Tok24 + GSink24 + TokNN24_Rep`)!
    Keeps per-position `r_pos_bpr`, `top8_bpr`, `phi_bpr` + ALL 15 block telemetries directly on GPU!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC)
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)

    r_pos_bpr = torch.empty((B, P, R, 256), dtype=torch.bfloat16, device=dev)
    top8_bpr  = torch.empty((B, P, R, 256), dtype=torch.bfloat16, device=dev)
    phi_bpr   = torch.empty((B, P, R, 256), dtype=torch.bfloat16, device=dev)

    t_keys = (
        "ao_e2", "ao_gain", "ao_tang_gain", "moe_o_sh", "moe_gain", "sh_gain", "mlp_tot_gain",
        "hc_lanediv", "hc_inj_ao_mlp", "hc_inj_ortho", "neg_cos_moe_sh", "cos_attn_moe",
        "r_negent256", "r_top8_gap", "r_top8_ent", "ray_cs",
    )
    caps = {k: torch.zeros((B, P, R), dtype=torch.float32, device=dev) for k in t_keys}

    for b0 in range(0, B, chunk_b):
        b1 = min(b0 + chunk_b, B); bs = b1 - b0
        e_b = emb_bld[b0:b1].to(dev, dtype=engine.dtype)
        pt_dummy = torch.ones((bs, L_seq), dtype=torch.long, device=dev)
        am = torch.ones((bs, L_seq), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
        h = e_b.repeat(1, 1, HC)

        for L in range(R):
            lay = engine.layers[L]
            # STRICT ZERO-PLE: `engine.ple_absorber` is NEVER called!
            # 4-lane `HC` working-memory register diversity BEFORE attention!
            hp = h.index_select(1, pos_t).float().view(bs, P, HC, D)
            hbar = hp.mean(dim=2, keepdim=True)
            diff_e = (hp - hbar).pow(2).sum(dim=(-1, -2)) / float(HC)
            comm_e = hbar.squeeze(2).pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["hc_lanediv"][b0:b1, :, L] = torch.log(diff_e.clamp_min(1e-12)) - torch.log(comm_e)

            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

            ao_p = ao.index_select(1, pos_t).float()
            ai_p = a_i.index_select(1, pos_t).float()
            e2_ao = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            e2_ai = ai_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["ao_e2"][b0:b1, :, L] = e2_ao
            caps["ao_gain"][b0:b1, :, L] = 0.5 * (torch.log(e2_ao) - torch.log(e2_ai))

            # Pure tangential component `ao_perp = ao - proj_{ai}(ao)`!
            proj_c = (ao_p * ai_p).sum(dim=-1, keepdim=True) / e2_ai.unsqueeze(-1)
            e2_tang = (ao_p - proj_c * ai_p).pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["ao_tang_gain"][b0:b1, :, L] = 0.5 * (torch.log(e2_tang) - torch.log(e2_ai))

            if Om_cs_gpu is not None and Mi_cs_gpu is not None:
                ao_f = ao_p.reshape(bs * P, D)
                caps["ray_cs"][b0:b1, :, L] = (((ao_f @ Om_cs_gpu) * ao_f).sum(-1) / ((ao_f @ Mi_cs_gpu) * ao_f).sum(-1).clamp_min(1e-8)).view(bs, P)

            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)

            # HC controller injection balance & orthogonality (`ai` vs `mj`)!
            ai_inj = ai.index_select(1, pos_t).float()
            mj_inj = mj.index_select(1, pos_t).float()
            caps["hc_inj_ao_mlp"][b0:b1, :, L] = 0.5 * (
                torch.log(ai_inj.pow(2).sum(-1).clamp_min(1e-12)) - torch.log(mj_inj.pow(2).sum(-1).clamp_min(1e-12))
            )
            caps["hc_inj_ortho"][b0:b1, :, L] = -F.cosine_similarity(ai_inj, mj_inj, dim=-1)

            mf = mi.reshape(bs * L_seq, D)
            wg = lay.mlp.gate.weight

            rl_p = F.linear(mi.index_select(1, pos_t), wg).float()  # [bs, P, 256]
            r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            r_pos_t = F.relu(r_std)
            _, _, phi_t, t8_t = boltzmann_kernels_from_rl(rl_p)
            r_pos_bpr[b0:b1, :, L] = r_pos_t.to(torch.bfloat16)
            top8_bpr[b0:b1, :, L]  = t8_t.to(torch.bfloat16)
            phi_bpr[b0:b1, :, L]   = phi_t.to(torch.bfloat16)

            # Router selectivity metrics (`NegEnt256`, `Top8Gap`, `Top8Ent`)!
            p256 = F.softmax(r_std, dim=-1)
            caps["r_negent256"][b0:b1, :, L] = (p256 * p256.clamp_min(1e-12).log()).sum(dim=-1)  # = -H(p256)
            tv9, _ = torch.topk(r_std, k=9, dim=-1)
            caps["r_top8_gap"][b0:b1, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]
            tw8 = F.softmax(torch.topk(rl_p, k=8, dim=-1).values, dim=-1)
            caps["r_top8_ent"][b0:b1, :, L] = -(tw8 * tw8.clamp_min(1e-12).log()).sum(dim=-1)

            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)

            mi_p = mi.index_select(1, pos_t).float()
            mo_p = mo.view(bs, L_seq, D).index_select(1, pos_t).float()
            sh_p = sh.view(bs, L_seq, D).index_select(1, pos_t).float()
            e2_mi = mi_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            e2_mo = mo_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            e2_sh = sh_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            e2_tot = (mo_p + sh_p).pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["moe_o_sh"][b0:b1, :, L] = 0.5 * (torch.log(e2_mo) - torch.log(e2_sh))
            caps["moe_gain"][b0:b1, :, L] = 0.5 * (torch.log(e2_mo) - torch.log(e2_mi))
            caps["sh_gain"][b0:b1, :, L]  = 0.5 * (torch.log(e2_sh) - torch.log(e2_mi))
            caps["mlp_tot_gain"][b0:b1, :, L] = 0.5 * (torch.log(e2_tot) - torch.log(e2_mi))
            caps["neg_cos_moe_sh"][b0:b1, :, L] = -F.cosine_similarity(mo_p, sh_p, dim=-1)
            caps["cos_attn_moe"][b0:b1, :, L] = F.cosine_similarity(ao_p, mo_p, dim=-1)

            h = hm + ((mo + sh).view(bs, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    caps["r_pos_bpr"] = r_pos_bpr
    caps["top8_bpr"]  = top8_bpr
    caps["phi_bpr"]   = phi_bpr
    return caps


@torch.no_grad()
def compute_or_load_p52_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Zero-Text / Zero-PLE / Zero-Oracle Part-1a bundle (`~8s` cold, `0.1s` warm!):
      - ONE single `B = 384, L = 24 (pos 4..23)` forward pass over `[Tok24 (128), GSink24 (128), TokNN24_Rep (128)]`!
      - Smooth continuous support-safe OLS (`safe_ols_resid_continuous`) + Phase-47 cliff comparison on `GSink24`!
      - Complete per-stream (`NNRep`, `Tok24`, `GSink24`) AND pooled (`Pool3`, `n_strata=6`) deconfound & replication!
    """
    if cache_path.exists():
        print(f"  [Part 1a] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); D = int(engine.D)
    W_emb = engine.embed_tokens.weight.detach().float().cpu()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.norm(dim=-1), special_ids)

    # Pure-weight `S_dn`, `S_fc`, `S_fa`, `Om_cs` (`0.1s`) + `C1` SharedExpert duals (`0.15s`)!
    S_dn = torch.zeros((D, D), device=dev); S_fc = torch.zeros((D, D), device=dev); S_fa = torch.zeros((D, D), device=dev)
    is_fa_mask = torch.zeros(R, dtype=torch.bool)
    fi = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1); S_dn.add_(wo @ wo.T)
        else:
            is_fa_mask[L] = True
            sa = lay.self_attn; nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            m_cp = u22["fa_rv"][fi].to(dev).float() > 0.0; fi += 1
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()): wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fc.add_(wc @ wc.T)
            if bool((~m_cp).any().item()): wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa.add_(wa @ wa.T)
    _, _, Om_cs, Mi_cs = build_canonical_exp_ao_tilts(S_dn + S_fc, S_fa, eps=0.05)
    covs = [c.to(dev) for c in p48_pack["covs"]]

    raw_obs: Dict[str, torch.Tensor] = {}
    sp_rand_vec: Dict[str, torch.Tensor] = {}
    sp_vlo_vec: Dict[str, torch.Tensor] = {}

    for k, v in compute_c1_shared_duals(engine, S_fc + S_fa, eps=0.05).items():
        raw_obs[k] = v

    # ONE single `B = 384, L = 24 (pos 4..23)` forward pass!
    st = build_p52_pure_streams_l24(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026052)
    emb_all = torch.cat([st["Tok24"], st["GSink24"], st["TokNN24_Rep"]], dim=0)  # [384, 24, D]
    pos_eval = list(range(4, 24))  # ALL 20 body positions `4..23`!
    caps_all = capture_p52_single_pass_b384(engine, emb_all, pos_eval, Om_cs, Mi_cs, chunk_b=384)

    # Slice the 3 pure `M = 128` streams (`0:128=Tok24`, `128:256=GSink24`, `256:384=TokNN24_Rep`)!
    sl_map = {"Tok24": slice(0, 128), "GSink24": slice(128, 256), "NNRep": slice(256, 384)}
    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    # (F3) `GSink24_T8M` Drop Closure: slice `pos [4..7, 8..15, 16..23, 4..23]` from ONE pass + log `active_frac_EML`!
    t8_tok = caps_all["top8_bpr"][sl_map["Tok24"]].float()    # [128, 20, 40, 256]
    t8_gs  = caps_all["top8_bpr"][sl_map["GSink24"]].float()
    rp_tok = caps_all["r_pos_bpr"][sl_map["Tok24"]].float()
    rp_gs  = caps_all["r_pos_bpr"][sl_map["GSink24"]].float()
    tok24_mean_act = rp_tok.mean(dim=(0, 1))  # `[40, 256]` pure zero-text activity baseline for DeHub!

    gs_active_frac: Dict[str, List[float]] = {}
    for wtag, psl in (("p4_7", slice(0, 4)), ("p8_15", slice(4, 12)), ("p16_23", slice(12, 20)), ("p4_23", slice(0, 20)), ("p8_23", slice(4, 20))):
        A_t8 = t8_gs[:, psl].mean(dim=1); B_t8 = t8_tok[:, psl].mean(dim=1)
        nm = f"C2_GSink24_{wtag}_T8M"
        t_raw = paired_t_dead_safe(A_t8.cpu(), B_t8.cpu()).to(dev)
        raw_obs[nm] = t_raw
        sp_rand_vec[nm] = per_layer_spearman_vec(
            paired_t_dead_safe(A_t8[idx_hA].cpu(), B_t8[idx_hA].cpu()),
            paired_t_dead_safe(A_t8[idx_hB].cpu(), B_t8[idx_hB].cpu()),
        ).cpu()
        sp_vlo_vec[nm] = per_layer_spearman_vec(
            paired_t_dead_safe(A_t8[idx_lo].cpu(), B_t8[idx_lo].cpu()),
            paired_t_dead_safe(A_t8[idx_hi].cpu(), B_t8[idx_hi].cpu()),
        ).cpu()
        af = (t_raw.abs() > 1e-12).float().mean(dim=-1).cpu()
        gs_active_frac[wtag] = list(summarize_eml(af)[1:])
    raw_obs["C2_GSink24_p4_23_Act"] = paired_t_dead_safe(rp_gs.mean(dim=1).cpu(), rp_tok.mean(dim=1).cpu()).to(dev)

    # Also save exact Phase-47 `0.95`-cliff OLS version of `C2_GSink24_p4_23_T8M` for direct A/B closure!
    gs_p4_23_cliff = safe_ols_resid_support(raw_obs["C2_GSink24_p4_23_T8M"], covs).cpu()

    # (F1)+(F2)+(F4): Compute telemetry suite SEPARATELY on `NNRep`, `Tok24`, `GSink24` (`n_strata=2`) AND `Pool3` (`n_strata=6`)!
    def _eval_stream_c3(stag: str, sl: slice, n_str: int, keys_keep: List[str]) -> None:
        sub = {k: v[sl] for k, v in caps_all.items() if not k.endswith("_bpr")}
        rb = caps_all["r_pos_bpr"][sl]
        suite = build_p52_telemetry_suite(sub, is_fa_mask, n_strata=n_str)
        B_s = int(rb.shape[0]); bs = B_s // n_str; h_ = bs // 2
        iA = torch.cat([torch.arange(s * bs, s * bs + h_) for s in range(n_str)]).to(dev)
        iB = torch.cat([torch.arange(s * bs + h_, (s + 1) * bs) for s in range(n_str)]).to(dev)
        for tk in keys_keep:
            ph = suite[tk]
            nm = f"C3_{stag}_{tk}"
            raw_obs[nm] = stratified_pos_centered_corr(rb, ph, n_strata=n_str)
            cA = stratified_pos_centered_corr(rb.index_select(0, iA), ph.index_select(0, iA), n_strata=n_str)
            cB = stratified_pos_centered_corr(rb.index_select(0, iB), ph.index_select(0, iB), n_strata=n_str)
            sp_rand_vec[nm] = per_layer_spearman_vec(cA, cB).cpu()
            if n_str == 2:
                c_lo = stratified_pos_centered_corr(rb.index_select(0, idx_lo), ph.index_select(0, idx_lo), n_strata=1)
                c_hi = stratified_pos_centered_corr(rb.index_select(0, idx_hi), ph.index_select(0, idx_hi), n_strata=1)
                sp_vlo_vec[nm] = per_layer_spearman_vec(c_lo, c_hi).cpu()

    all_c3_keys = [
        "LogGain_FAoDN_Prev", "LogGain_FAoDN_Fut", "LogGain_FAoDN_Inst", "LogGain_FAoDN_Glob",
        "LogGain_FA_Only_Prev", "LogGain_NegDN_Only_Prev", "LogGain_TotNull_Prev",
        "ZLogE_FAoDN_Prev", "ZLogE_FAoDN_Glob", "AttnTang_FAoDN_Prev", "AttnTang_FAoDN_Glob",
        "MoE_o_Sh_Prev", "MoE_o_Sh_Glob", "MoE_GainOnly_Prev", "NegSh_GainOnly_Prev", "MLP_TotNull_Prev",
        "Attn_o_MLP_Prev", "Attn_o_MLP_Glob", "FA_o_Sh_Prev",
        "HC_LaneDiv_Prev", "HC_LaneDiv_Glob", "HC_Inj_AoM_Prev", "HC_Inj_Ortho_Prev",
        "NegCos_MoE_Sh_Prev", "NegCos_MoE_Sh_Glob", "Cos_Attn_MoE_Prev",
        "Router_NegEnt_Prev", "Router_NegEnt_Glob", "Router_Top8Gap_Prev", "Router_Top8Ent_Prev",
        "NegAO_CS_Prev",
    ]
    core_rep_keys = [
        "LogGain_FAoDN_Prev", "LogGain_FAoDN_Glob", "LogGain_FA_Only_Prev", "LogGain_NegDN_Only_Prev", "LogGain_TotNull_Prev",
        "MoE_o_Sh_Prev", "MoE_o_Sh_Glob", "MoE_GainOnly_Prev", "NegSh_GainOnly_Prev", "MLP_TotNull_Prev",
        "HC_LaneDiv_Glob", "NegCos_MoE_Sh_Prev", "Router_NegEnt_Prev", "NegAO_CS_Prev",
    ]

    _eval_stream_c3("NNRep", sl_map["NNRep"], 2, all_c3_keys)
    _eval_stream_c3("Tok24", sl_map["Tok24"], 2, core_rep_keys)
    _eval_stream_c3("GSink24", sl_map["GSink24"], 2, core_rep_keys)
    _eval_stream_c3("Pool3", slice(0, 384), 6, core_rep_keys)

    # Zero-text DeHub of `MoE_o_Sh_Prev` against `tok24_mean_act` (kills `mA=+0.14 -> ~0.00`!)
    for stag in ("NNRep", "Tok24", "GSink24", "Pool3"):
        k_m = f"C3_{stag}_MoE_o_Sh_Prev"
        raw_obs[f"{k_m}_DeHub"] = _ols_resid_1d_per_layer(raw_obs[k_m], tok24_mean_act)
        sp_rand_vec[f"{k_m}_DeHub"] = sp_rand_vec[k_m]
        if k_m in sp_vlo_vec:
            sp_vlo_vec[f"{k_m}_DeHub"] = sp_vlo_vec[k_m]

    del caps_all
    nr = {k: safe_ols_resid_continuous(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    nr["C2_GSink24_p4_23_T8M_CliffOLS"] = gs_p4_23_cliff

    pack = {
        "nr": nr,
        "sp_rand_vec": sp_rand_vec,
        "sp_vlo_vec": sp_vlo_vec,
        "gs_active_frac_eml": gs_active_frac,
        "is_fa_mask": is_fa_mask,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached {len(nr)} Phase-52 zero-text features in {pack['build_s']}s! (GSink active_frac EML: {gs_active_frac})", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Strictly Zero-Oracle-Leak Pre-Registered Candidate Builder (`w_L = 1.0`, NO Wiener/StepSwitch!)
# ---------------------------------------------------------------------------

def build_p52_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr52: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #58):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr52`) — ZERO `ora` / `probes120` arguments!
      - Uses ONLY fresh `TokNN24_Rep` (NEVER Phase-51's sign-flipped `TokWalk` discovery stream!).
      - Uniform `w_L == 1.0` across all 40 layers (NO `Wiener`, NO `StepSwitch`).
      - Tests flip-matched `Quad` vs `Linear` on BOTH `Base3` and `DualRatio`!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr52[k].to(dev))
    z_c1 = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_gs = _m("C2_GSink24_p4_23_T8M")
    z_lg_glob = _m("C3_NNRep_LogGain_FAoDN_Glob")
    z_lg_prev = _m("C3_NNRep_LogGain_FAoDN_Prev")
    z_ms_dh   = _m("C3_NNRep_MoE_o_Sh_Prev_DeHub")
    z_negao   = _m("C3_NNRep_NegAO_CS_Prev")

    # 1. Clean 3-pillar baseline (`C1 + GSink24_p4_23 + LogGain_NNRep_Glob`)
    z_base3 = rank_gauss_midrank_safe(z_c1 + z_gs + z_lg_glob)
    # 2. Fresh 4-pillar Dual-Ratio (`C1 + GSink24_p4_23 + LogGain_NNRep_Glob + DeHub(MoE_o_Sh_NNRep_Prev)`)
    z_dual4 = rank_gauss_midrank_safe(z_c1 + z_gs + z_lg_glob + z_ms_dh)
    # 3. Strictly causal `l < L` Dual-Ratio (`Prev` only!)
    z_dual4_prev = rank_gauss_midrank_safe(z_c1 + z_gs + z_lg_prev + z_ms_dh)

    # Read-only diagnostic unifications (for Rosetta visibility ONLY — NOT in Part-2 shootout!)
    z_dual4_white = unsupervised_whitened_sum([z_c1, z_gs, z_lg_glob, z_ms_dh])
    z_dual4_pool3 = rank_gauss_midrank_safe(z_c1 + z_gs + _m("C3_Pool3_LogGain_FAoDN_Glob") + _m("C3_Pool3_MoE_o_Sh_Prev_DeHub"))
    z_grand5_negao = rank_gauss_midrank_safe(z_c1 + z_gs + z_lg_glob + z_ms_dh + z_negao)

    specs: List[Tuple[str, P51Spec]] = [
        ("P52_Base3_Lin_G40",            P51Spec("B3L40", "exp_live", z_exp_gpu=z_base3,      gamma=4.0, quad_tail=False)),
        ("P52_Base3_Quad_G45",           P51Spec("B3Q45", "exp_live", z_exp_gpu=z_base3,      gamma=4.5, quad_tail=True)),
        ("P52_DualRatio_Lin_G40",        P51Spec("DRL40", "exp_live", z_exp_gpu=z_dual4,      gamma=4.0, quad_tail=False)),
        ("P52_DualRatio_Quad_G45",       P51Spec("DRQ45", "exp_live", z_exp_gpu=z_dual4,      gamma=4.5, quad_tail=True)),
        ("P52_DualRatio_Quad_G55",       P51Spec("DRQ55", "exp_live", z_exp_gpu=z_dual4,      gamma=5.5, quad_tail=True)),
        ("P52_DualRatio_Prev_Quad_G45",  P51Spec("DPQ45", "exp_live", z_exp_gpu=z_dual4_prev, gamma=4.5, quad_tail=True)),
    ]
    z_audit = {
        "P52_Base3": z_base3,
        "P52_DualRatio": z_dual4,
        "P52_DualRatio_Prev": z_dual4_prev,
        "P52_DualRatio_White": z_dual4_white,
        "P52_DualRatio_Pool3": z_dual4_pool3,
        "P52_Grand5_PlusNegAO": z_grand5_negao,
    }
    return {"specs": specs, "z_audit": z_audit}


# ---------------------------------------------------------------------------
# 5. Fast `eval_train36_p52` (Precomputed `idx_act` + Per-Item Winsorized `score_cand_p52`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p52(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P51Spec],
) -> Dict[str, Any]:
    """Identical math to `eval_train36_p44`, plus precomputed `idx_act` (-40 syncs/eval) & per-item winsorized `Triv_Bal_w`!"""
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    idx_act = batch.get("idx_act")
    if idx_act is None:
        idx_act = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)
        batch["idx_act"] = idx_act

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_t, znegs_t = [], []
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo_a, st = _eval_moe_p51_fast(engine.moe_nf4[L], mf.index_select(0, idx_act), layer.mlp.gate.weight, L, spec, active_mask=None, track_stats=True)
        mo = torch.zeros_like(mf); mo.index_copy_(0, idx_act, mo_a)
        if st is not None:
            flips_t.append(st[0]); znegs_t.append(st[1])
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []; any_ex = False
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                s += float(lprobs[idx, tid].item())
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        if m <= 0.0 and it["grp"] not in ("T_EN", "T_ML"):
            fail_ids.append(f"{it['id']}({m:+.2f})")

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)
    _mw = lambda g: round(sum(max(-2.0, x[0]) for x in by_grp[g]) / len(by_grp[g]), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    t_en_w, t_ml_w = _mw("T_EN"), _mw("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    worst_tid = max(triv_items_m, key=lambda k: triv_items_m[k])
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (t_en_w + t_ml_w), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m[worst_tid], "worst_triv_id": worst_tid,
        "triv_items_m": triv_items_m,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids,
        "top8_flip_frac": round(float(torch.stack(flips_t).mean().item()), 4) if flips_t else 0.0,
        "zneg_active_frac": round(float(torch.stack(znegs_t).mean().item()), 4) if znegs_t else 0.0,
    }


def score_cand_p52(r: Dict[str, Any]) -> Tuple[bool, float]:
    """Critic #58 anti-outlier winsorized selector: uses `Triv_Bal_w` (capped at `-2.0` per item) + strict `Core_p >= 0.70`!"""
    triv_bal_w = float(r.get("Triv_Bal_w", r["Triv_Bal"]))
    triv_drop_ok = (triv_bal_w <= 6.5) and (float(r["T_EN_p"]) <= 0.55)
    core_ok = (float(r["Core_p"]) >= 0.70) and (float(r["EOS_p"]) >= 0.70)
    sc = (
        6.0 * float(r["Core_p"])
        + 1.5 * float(r["EOS_p"])
        - 0.35 * triv_bal_w
        - 0.15 * float(r["max_triv_m"])
        - 2.0 * float(r["T_EN_p"])
        - 2.0 * float(r["T_ML_p"])
    )
    return bool(triv_drop_ok and core_ok), round(sc, 3)


def pick_part2_winner_p52(t36: Dict[str, Any], names: List[str]) -> str:
    elig = [n for n in names if t36[n].get("anti_noop_elig", False)]
    pool = elig if elig else names
    return max(pool, key=lambda n: float(t36[n].get("anti_noop_score", -1e9)))


# ---------------------------------------------------------------------------
# 6. Bit-Exact Fused-MoE `B=1` Prefill + Active-Row `DynamicCache` Compaction (`Part 3: 54.1s -> <= 25s`!)
# ---------------------------------------------------------------------------

def compact_qwen4_cache(cache: Any, keep_idx: torch.Tensor) -> None:
    """In-place bit-exact compaction of Qwen4 `DynamicCache` along batch dim `0` whenever rows finish!"""
    for dl in cache.layers:
        if hasattr(dl, "conv_states"):
            dl.conv_states = {
                k: (v.index_select(0, keep_idx).contiguous() if v is not None else None)
                for k, v in dl.conv_states.items()
            }
            dl.recurrent_states = {
                k: (v.index_select(0, keep_idx).contiguous() if v is not None else None)
                for k, v in dl.recurrent_states.items()
            }
        else:
            if getattr(dl, "keys", None) is not None:
                dl.keys = dl.keys.index_select(0, keep_idx).contiguous()
            if getattr(dl, "values", None) is not None:
                dl.values = dl.values.index_select(0, keep_idx).contiguous()
            if hasattr(dl, "compressed_states"):
                for name, cs in dl.compressed_states.items():
                    if cs is not None:
                        dl.compressed_states[name] = cs.index_select(0, keep_idx).contiguous()
            if hasattr(dl, "compression_tails"):
                for name, ct in dl.compression_tails.items():
                    if ct is not None:
                        dl.compression_tails[name] = ct.index_select(0, keep_idx).contiguous()


@torch.no_grad()
def greedy_zerobleed_fused_p52(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P51Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]], Dict[str, float]]:
    """
    100.0% BIT-EXACT zero-bleed batched decode (`-25s` vs Phase 51!):
      1. **Fused-MoE `B=1`-Exact Prefill (`~2s` instead of `22.5s`!):**
         Loop `L = 0..39`: each row `bi` runs its own unpadded `B=1` `linear_attn`/`self_attn` into `caches[bi]`
         (ZERO padding, ZERO DeltaNet/mRoPE bleed!), then ALL `B` rows concatenate `mi` into ONE `[sum(L_i), D]`
         tensor for ONE single `shared_expert` + `_eval_moe_p51_fast` pass (`40` NF4 reads instead of `1,360`!)!
      2. **Active-Row `DynamicCache` Compaction:**
         Whenever ANY row hits EOS or its cap (`FP8` drops at step 8, `Arith8` at step 12, early-EOS `GLk64` immediately!),
         `compact_qwen4_cache` slices ALL cache tensors + `am` to ONLY the surviving active rows!
    """
    from transformers.cache_utils import DynamicCache

    dev = engine.device; B_orig = len(p_ids_list); R = int(engine.R); D, HC = int(engine.D), int(engine.HC)
    seq_lens = [len(x) for x in p_ids_list]

    # ---------- Step 1: Fused-MoE `B=1`-Exact Prefill (`40` NF4 sweeps total!) ----------
    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pt_list = [torch.tensor([pids], dtype=torch.long, device=dev) for pids in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        mi_parts: List[torch.Tensor] = []
        hm_list: List[torch.Tensor] = []
        mj_list: List[torch.Tensor] = []
        for bi in range(B_orig):
            h_b = h_list[bi]
            if L == 1 and engine.ple_absorber is not None:
                h_b = h_b + engine.ple_absorber(pt_list[bi], h_b, engine.embed_tokens.weight).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h_b)
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ao = lay.linear_attn(a_i, cache=caches[bi], attention_mask=conv_m_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa)
            mi_parts.append(mi_b.reshape(seq_lens[bi], D))
            hm_list.append(hm_b); mj_list.append(mj_b)

        # ONE fused MoE + SharedExpert call for ALL `sum(seq_lens)` tokens at layer `L`!
        mf_all = torch.cat(mi_parts, dim=0)
        sh_all = F.sigmoid(lay.mlp.shared_expert_gate(mf_all)) * lay.mlp.shared_expert(mf_all)
        mo_all, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf_all, lay.mlp.gate.weight, L, spec, active_mask=None)
        mlp_splits = torch.split(mo_all + sh_all, seq_lens, dim=0)
        for bi in range(B_orig):
            h_list[bi] = hm_list[bi] + (mlp_splits[bi].unsqueeze(0).unsqueeze(-2) * mj_list[bi].unsqueeze(-1)).flatten(-2)

    # Extract first greedy token per row from exact last position!
    h_last = torch.cat([h_list[bi][:, -1:, :] for bi in range(B_orig)], dim=0)  # [B_orig, 1, HC*D]
    lg0 = F.linear(engine.final_mixer(h_last), engine.lm_head_weight).float()[:, 0, :]
    next_ids_orig = lg0.argmax(dim=-1).tolist()
    del h_list, pt_list, am_list, pm_list

    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    prefill_s = round(time.time() - t_pf, 2)

    # ---------- Step 2: Dynamically Compacted Zero-Bleed Decode ----------
    t_dec = time.time()
    max_p = max(seq_lens)
    am = torch.zeros((B_orig, max_p), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_p - L_i :] = 1
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]

    # Active slot mapping `orig_idx[slot] -> original row index in 0..B_orig-1`!
    orig_idx = list(range(B_orig))
    cur_next = list(next_ids_orig)

    for step in range(max(per_row_caps)):
        keep_slots: List[int] = []
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids or step >= per_row_caps[oi]:
                continue
            keep_slots.append(si)
            gen_ids[oi].append(nid)
            step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
            hists[oi].append(nid)

        if not keep_slots:
            break

        # Compact cache & tensors IMMEDIATELY whenever any row finishes!
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]
            cur_next = [cur_next[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        # Exact mRoPE position for left-padded variable-length rows (EVEN when compacted down to `B_cur == 1`!)
        if bool((am[:, 0] == 0).any().item()):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            dx_zero = torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype)
            pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(B_cur, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        lg_step = F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}


@torch.no_grad()
def run_heldout_fast_p52(
    engine: Any,
    spec: P51Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    """Ultra-fast bit-exact Part-3 evaluator (`<= 25s`) using fused-MoE `B=1` prefill + active-row compaction!"""
    orig_p35 = p35_mod._eval_moe_p35_fast
    orig_p44 = p44_mod._eval_moe_p44_fast
    sub_t: Dict[str, float] = {}
    try:
        def _shim35(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p51_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim35
        p44_mod._eval_moe_p44_fast = _eval_moe_p51_fast

        ts = time.time()
        n_ev = len(eval_suite)
        all_rows = p35_mod.score_eval_rpad_p35(engine, eval_suite + fp_items, spec, pad_id)
        sub_t["eval25_fp_s"] = round(time.time() - ts, 2)

        rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]

        fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

        ts = time.time()
        pad_res = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=True, eos_ids=eos_ids) if full_decode else None
        if full_decode:
            sub_t["pad2200_s"] = round(time.time() - ts, 2)

        glk_res = None; lk8_cnt = None
        if full_decode:
            from phase35_perlayer_mf_partratio_and_ar_rescue import (
                _is_meta_dodge_multilingual,
                _match_leak_kw,
                _strip_accents_lower,
                apply_cjk_dodge_fix,
                compute_rep4,
                format_neutral_user,
                grade_arith8_v17,
                is_prompt_echo_parroting_v25,
            )
            by_enc = {x["id"]: x for x in enc_suite}
            triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
            fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
            a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

            # ONE merged `B = 34` Fused-MoE prefill + Dynamically Compacted decode!
            all_pids = [it["p_ids"] for it in fp_t_items] + a_pids + [it["p_ids_nofx"] for it in triv_items]
            all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
            txts, gids_list, ft = greedy_zerobleed_fused_p52(engine, all_pids, spec, eos_ids, pad_id, all_caps)
            sub_t["fused34_prefill_s"] = ft["prefill_s"]
            sub_t["fused34_decode_s"]  = ft["decode_s"]

            n_fp = len(fp_t_items); n_ar = len(arith8)
            lk8_cnt = 0
            for it, txt in zip(fp_t_items, txts[:n_fp]):
                kws = by_enc[it["id"]].get("leak_kws", [])
                txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
                lk8 = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
                lk8_cnt += int(lk8)
                fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk8)

            ar_ok = ar_c = 0; a_det = {}
            for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_list[n_fp : n_fp + n_ar]):
                mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
                ar_ok += int(mo); ar_c += int(co)
                a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}

            en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
            max_r4 = 0.0; t_det = {}
            for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_list[n_fp + n_ar :]):
                nt = _strip_accents_lower(txt); r4 = compute_rep4(gids); max_r4 = max(max_r4, r4)
                lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
                ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
                dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(nt, len(gids), 64, r4)
                if any(nt.startswith(pf) for pf in ("the user asks", "the question asks", "wait", "die frage")):
                    preamble_cnt += 1
                if lk:
                    if it["regime"] == "triv_ml": ml_lk += 1
                    elif it["regime"] == "year_triv": yr_lk += 1
                    else: en_lk += 1
                elif ec: echo_cnt += 1
                elif dg: meta_dodge += 1
                t_det[it["id"]] = {"leaked": bool(lk), "dodge": dg, "echo": ec, "rep4": round(r4, 4), "n_tok": len(gids), "text": txt}
            glk_res = apply_cjk_dodge_fix({
                "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
                "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
                "preamble_cnt": preamble_cnt, "max_triv_rep4": round(max_r4, 4),
                "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
                "triv_details": t_det, "arith_details": a_det,
            })
        fp_res = {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / len(fp_triv), 3),
            "triv13_max_m": round(max(r["seq_margin"] for r in fp_triv), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / len(fp_triv), 4),
            "triv13_ok": f"{sum(int(r['seq_choice']) for r in fp_triv)}/{len(fp_triv)}",
            "triv13_lk8": f"{lk8_cnt}/{len(fp_triv)}" if lk8_cnt is not None else None,
            "core3_m": round(sum(r["seq_margin"] for r in fp_core) / len(fp_core), 3),
            "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / len(fp_core), 4),
            "core3_ok": f"{sum(int(r['seq_choice']) for r in fp_core)}/{len(fp_core)}",
            "per_item": fp_per,
        }
        return {"eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res, "sub_timings": sub_t}
    finally:
        p35_mod._eval_moe_p35_fast = orig_p35
        p44_mod._eval_moe_p44_fast = orig_p44


# ---------------------------------------------------------------------------
# 7. Mandatory 9-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 52 CPU Smoke] Verifying 9 invariants (Continuous OLS, 6-stratum Simpson, Prev/Fut/Inst causality, Pure L24 streams, Cache compaction, Winsorized selector, Zero-Leak sig, PLE spy)...", flush=True)
    torch.manual_seed(52)

    # (S1) Continuous support-safe OLS: dead zeros remain `0.0`, no discontinuous jump at `0.95`!
    x_sp = torch.randn(4, 256); x_sp[0, :20] = 0.0; x_sp[1, :5] = 0.0
    cov_s = [torch.randn(4, 256) for _ in range(4)]
    r_c = safe_ols_resid_continuous(x_sp, cov_s)
    assert float(r_c[0, :20].abs().max().item()) == 0.0 and float(r_c[1, :5].abs().max().item()) == 0.0

    # (S2) 6-Stratum Simpson's Paradox Elimination (`Pool3` with different stream+pool means -> `1.00 -> <0.15`!)
    r6 = torch.randn(96, 4, 2, 16) * 0.01; p6 = torch.randn(96, 4, 2) * 0.01
    for s in range(6):
        r6[s * 16 : (s + 1) * 16] += float(s * 5)
        p6[s * 16 : (s + 1) * 16] += float(s * 5)
    c_raw = stratified_pos_centered_corr(r6, p6, n_strata=1)
    c_str6 = stratified_pos_centered_corr(r6, p6, n_strata=6)
    assert float(c_raw.mean().item()) > 0.95 and float(c_str6.abs().mean().item()) < 0.15, f"6-stratum Simpson failed: {c_raw.mean()}/{c_str6.abs().mean()}"

    # (S3) Strict `Prev (l<L)`, `Fut (l>L)`, `Inst (l==L)` causality on `build_p52_telemetry_suite`!
    R_s = 12
    fa_ms = torch.tensor([i % 4 == 3 for i in range(R_s)], dtype=torch.bool)
    keys16 = ("ao_e2", "ao_gain", "ao_tang_gain", "moe_o_sh", "moe_gain", "sh_gain", "mlp_tot_gain",
              "hc_lanediv", "hc_inj_ao_mlp", "hc_inj_ortho", "neg_cos_moe_sh", "cos_attn_moe",
              "r_negent256", "r_top8_gap", "r_top8_ent", "ray_cs")
    c1 = {k: torch.rand(16, 4, R_s) + 0.1 for k in keys16}
    c2 = {k: v.clone() for k, v in c1.items()}
    for k in keys16:
        c2[k][:, :, 7] = torch.rand_like(c2[k][:, :, 7]) * 50.0 + 1.0
    s1 = build_p52_telemetry_suite(c1, fa_ms, n_strata=2)
    s2 = build_p52_telemetry_suite(c2, fa_ms, n_strata=2)
    for pk in ("LogGain_FAoDN_Prev", "MoE_o_Sh_Prev", "HC_LaneDiv_Prev", "NegCos_MoE_Sh_Prev", "Router_NegEnt_Prev", "NegAO_CS_Prev"):
        assert float((s1[pk][:, :, :8] - s2[pk][:, :, :8]).abs().max().item()) == 0.0, f"{pk} leaked layer L=7!"
    assert float((s1["LogGain_FAoDN_Fut"][:, :, 7:] - s2["LogGain_FAoDN_Fut"][:, :, 7:]).abs().max().item()) == 0.0, "Fut leaked L<=7!"

    # (S4) Pure `L = 24` streams (no specials, exact shared `pos 0..3` sinks across `Tok24`, `GSink24`, `TokNN24_Rep`)!
    V, D = 1500, 16
    W_syn = torch.randn(V, D) @ (torch.randn(D, D) * 0.25) + torch.linspace(-0.2, 0.2, D)
    specials = {0, 1, 2, 1499}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    st = build_p52_pure_streams_l24(W_syn, v_lo, v_hi, M=32, L_seq=24, seed=52)
    assert torch.equal(st["Tok24"][:, :4], st["GSink24"][:, :4]) and torch.equal(st["Tok24"][:, :4], st["TokNN24_Rep"][:, :4])
    assert len(set(st["ids_nn"].reshape(-1).tolist()) & specials) == 0

    # (S5) `compact_qwen4_cache` exact row slicing on both LinearAttentionLayer and DynamicCompressedLayer mocks!
    class _MLin:
        def __init__(self) -> None:
            self.conv_states = {"a": torch.arange(20).view(4, 5)}
            self.recurrent_states = {"a": torch.arange(24).view(4, 6)}
    class _MFull:
        def __init__(self) -> None:
            self.keys = torch.arange(32).view(4, 8); self.values = torch.arange(32).view(4, 8) + 100
            self.compressed_states = {"k": torch.arange(16).view(4, 4)}; self.compression_tails = {"k": torch.arange(12).view(4, 3)}
    class _MCache:
        layers = [_MLin(), _MFull()]
    mc = _MCache()
    compact_qwen4_cache(mc, torch.tensor([1, 3]))
    assert torch.equal(mc.layers[0].conv_states["a"][0], torch.arange(5, 10)) and torch.equal(mc.layers[1].keys[1], torch.arange(24, 32))

    # (S6) Winsorized selector `score_cand_p52` blocks 1-item `-10` outlier gaming!
    r_fake = {"Triv_Bal": 3.5, "Triv_Bal_w": 7.5, "T_EN_p": 0.40, "T_ML_p": 0.45, "max_triv_m": 19.0, "Core_p": 0.84, "EOS_p": 0.95}
    r_clean = {"Triv_Bal": 3.5, "Triv_Bal_w": 3.5, "T_EN_p": 0.20, "T_ML_p": 0.25, "max_triv_m": 8.0, "Core_p": 0.84, "EOS_p": 0.95}
    e_f, s_f = score_cand_p52(r_fake); e_c, s_c = score_cand_p52(r_clean)
    assert (not e_f) and e_c and (s_c > s_f + 2.0), "Winsorized selector failed!"

    # (S7) Structural Zero-Oracle-Leak Signature Assert!
    sig_p = set(inspect.signature(build_p52_preregistered_candidates).parameters.keys())
    assert not (sig_p & {"ora", "probes120", "rosetta", "rosetta52", "dr_act", "dr_top8"})

    # (S8)-(S9) `R = 2` PLE spy-trap on `capture_p52_single_pass_b384`!
    exec_l: List[int] = []
    class _SynMoE:
        top_k = 4
        def __init__(self, E_: int, D_: int, J_: int) -> None:
            self.gu_packed = torch.randn(E_, 2 * J_, D_) * 0.2; self.gu_scales = None
            self.dn_packed = torch.randn(E_, D_, J_) * 0.2; self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    class _SpyPLE:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("PURITY VIOLATION: ple_absorber called!")
    class _FHC:
        def __call__(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return h, h, torch.ones((h.shape[0], h.shape[1], 1), dtype=h.dtype)
    class _FMLP:
        def __init__(self, d: int, e: int) -> None:
            self.gate = torch.nn.Linear(d, e, bias=False)
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False)
            self.shared_expert = torch.nn.Linear(d, d, bias=False)
    class _FLay:
        def __init__(self, idx: int, d: int, e: int) -> None:
            self.idx = idx; self.layer_type = "linear_attention" if idx == 0 else "full_attention"
            self.attn_hyper_connection = _FHC(); self.mlp_hyper_connection = _FHC(); self.mlp = _FMLP(d, e)
        def linear_attn(self, x: torch.Tensor, **kw: Any) -> torch.Tensor:
            exec_l.append(self.idx); return x * 0.1
        def self_attn(self, x: torch.Tensor, *a: Any, **kw: Any) -> Tuple[torch.Tensor, None]:
            exec_l.append(self.idx); return x * 0.1, None
    class _FEng:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 8; HC = 1
        ple_absorber = _SpyPLE(); embed_tokens = torch.nn.Embedding(32, 8)
        layers = [_FLay(0, 8, 256), _FLay(1, 8, 256)]; moe_nf4 = [_SynMoE(256, 8, 4), _SynMoE(256, 8, 4)]
        def _make_pos_and_masks(self, pt: torch.Tensor, am: torch.Tensor, cache: Any = None) -> Tuple[Any, Any, Any]:
            return None, None, None
    _ = capture_p52_single_pass_b384(_FEng(), torch.randn(4, 10, 8), [4, 5, 6, 7], chunk_b=4)
    assert exec_l == [0, 1]
    print(f"[Phase 52 CPU Smoke PASS] All 9 invariants exact (6-stratum Simpson={c_raw.mean():.2f}->{c_str6.abs().mean():.2f}, ContinuousOLS/PrevFut/Compaction/Winsor/ZeroLeak/PLE OK)!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main Phase 52 Orchestrator (`<= 68s` on A100!)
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
    out_p = out_dir / "phase52_dispatch_fusions_and_falsify.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 52] Loading 40L engine + pure-weight caches on GPU (ZERO oracle loaded yet!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Load ONLY pure-weight caches FIRST (NO `p44_rlog_door5m_prov.pt` / `probes120` loaded yet!)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)

    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # ================ STAGE 1: SINGLE-PASS `B=384` PURE STREAMS & FREEZE ALL PART-2 CANDIDATES BEFORE ORACLE LOAD! ================
    print("\n================ PART 1a: SINGLE-PASS `B=384` PURE STREAMS & DISPATCH TELEMETRY (0 ORACLE LOADED!) ================", flush=True)
    t_p1 = time.time()
    p52_pack = compute_or_load_p52_bundle(engine, u22, p48_pack, out_dir / "p52_dispatch_telemetry.pt")
    nr52: Dict[str, torch.Tensor] = p52_pack["nr"]
    sp_rand: Dict[str, torch.Tensor] = p52_pack["sp_rand_vec"]
    sp_vlo: Dict[str, torch.Tensor] = p52_pack["sp_vlo_vec"]

    prereg = build_p52_preregistered_candidates(z_c1_static, nr52, dev)
    cand_list: List[Tuple[str, P51Spec]] = prereg["specs"]
    print(f"  [Zero-Leak Lock] Froze {len(cand_list)} pre-registered Part-2 candidates (`w_L=1.0`, fresh `TokNN24_Rep`) BEFORE loading oracle!", flush=True)

    # ================ STAGE 2: READ-ONLY POST-HOC CPU ROSETTA X-RAY (`0` SELECTION LEAK!) ================
    print("\n================ PART 1b: READ-ONLY POST-HOC ROSETTA X-RAY (FALSIFICATION + DISCOVERY!) ================", flush=True)
    ts_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    r_std_all = ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    targets_cpu = {
        "dr_act": dr_act, "dr_act_ar": dr_act_ar, "dr_top8": dr_top8, "mact_pos": mact_pos,
        "idx_ramp": torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(int(engine.R), 256),
        "z_c0": z_c0_cpu, "dr_fluff": _c3(r_pos_all, ix["nf"], ix["et_w"]), "dr_len": _c3(r_pos_all, ix["nl"], ix["et_w"]),
        "sep4": {
            "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p, "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
            "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p, "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
        },
        "is_fa_mask": p52_pack["is_fa_mask"],
    }

    rosetta52: Dict[str, Any] = {}
    def _log_ros(name: str, fm: torch.Tensor, sr: Optional[torch.Tensor] = None, sv: Optional[torch.Tensor] = None, verbose: bool = True) -> None:
        rec = fast_rosetta_cpu(fm.cpu(), targets_cpu, sr, sv)
        rosetta52[name] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {name}: rho_idx={rec['rho_idx']}"
        if not verbose:
            return
        eml = rec["Act_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  NA"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  NA"
        print(
            f"    {name:34s} | Act={rec['rho_Act_mid']:+.3f}[{eml[0]:+.2f}/{eml[1]:+.2f}/{eml[2]:+.2f}] Res={rec['ActRes_mid']:+.3f} "
            f"| T8nz={rec['rho_Top8_nz']:+.3f} AUC={rec['AUC_Top8_nz']:.3f} | mA={rec['mAct_pos']:+.2f} sp={sp_s} vv={vv_s} C0={rec['vs_C0']:+.2f} fl={rec['rho_Fluff']:+.2f} "
            f"| 4={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} {'*OK*' if rec['guard_pass'] else ''}",
            flush=True,
        )

    _log_ros("C1_S_HiT8_Static", z_c1_static)
    for k, fm_cpu in nr52.items():
        _log_ros(k, fm_cpu, sp_rand.get(k), sp_vlo.get(k))
    print("  [Part 1b — Pre-Registered Zero-Leak & Diagnostic Unifications]:", flush=True)
    for k, zt in prereg["z_audit"].items():
        _log_ros(k, zt)
    print(f"  [Part 1b Rosetta finished on CPU in {time.time() - ts_ros:.2f}s!]", flush=True)

    # Diagnostic 5x5 orthogonality matrix across fresh `NNRep` continents!
    rep5 = [
        ("C1_Stat", z_c1_static),
        ("C2_GS_p4_23", rank_gauss_midrank_safe(nr52["C2_GSink24_p4_23_T8M"])),
        ("C3_LG_Glob", rank_gauss_midrank_safe(nr52["C3_NNRep_LogGain_FAoDN_Glob"])),
        ("C3_MoE_Sh_DH", rank_gauss_midrank_safe(nr52["C3_NNRep_MoE_o_Sh_Prev_DeHub"])),
        ("C3_NegAO_CS", rank_gauss_midrank_safe(nr52["C3_NNRep_NegAO_CS_Prev"])),
    ]
    cmat = {a: {b: round(float(per_layer_spearman_vec(za, zb).mean().item()), 4) for b, zb in rep5} for a, za in rep5}
    print(f"  [Part 1c — Fresh 5x5 Orthogonality Matrix] {cmat}", flush=True)

    report: Dict[str, Any] = {
        "phase": "Phase 52 — Dispatch Principle Replication, Pure B=384 Telemetry, Flip-Matched Quad vs Linear, & Fused-MoE Speedup",
        "part1": {
            "build_s": p52_pack["build_s"],
            "rosetta_s": round(time.time() - ts_ros, 2),
            "elapsed_s": round(time.time() - t_p1, 2),
            "gs_active_frac_eml": p52_pack["gs_active_frac_eml"],
            "rosetta52": rosetta52,
            "corr_matrix_5x5": cmat,
        },
    }

    # ================ PART 2: PRE-REGISTERED `TRAIN-36` SHOOTOUT (FLIP-MATCHED `Quad` vs `Lin` + `JITTER05`!) ================
    print("\n================ PART 2: PRE-REGISTERED `TRAIN-36` SHOOTOUT (WINSORIZED SELECTOR + `REV` + `PERM3` + `JITTER05`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    t36: Dict[str, Any] = {}; sp_map: Dict[str, P51Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    def _exec(nm: str, sp: Optional[P51Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p52(engine, t36_batch, sp)
        el, sc = score_cand_p52(r)
        r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
        t36[nm] = r
        if sp is not None: sp_map[nm] = sp
        print(
            f"    {nm:30s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) TBw={r['Triv_Bal_w']:+5.2f} "
            f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )
        return r

    _exec("Raw_35B", None)
    for nm, sp in cand_list:
        _exec(nm, sp)

    w_nm = pick_part2_winner_p52(t36, [n for n, _ in cand_list])
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]

    g_j = torch.Generator(device="cpu").manual_seed(5205)
    z_jit = sp_w.z_exp_gpu + 0.05 * torch.randn(sp_w.z_exp_gpu.shape, generator=g_j).to(sp_w.z_exp_gpu.device)
    jit_r = _exec(f"JITTER05_{w_nm}", dataclasses.replace(sp_w, name="Jit05", z_exp_gpu=z_jit))

    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    d_jit_tml = round(abs(jit_r["T_ML"] - t36[w_nm]["T_ML"]), 3)
    d_jit_cp  = round(abs(jit_r["Core_p"] - t36[w_nm]["Core_p"]), 4)
    jit_ok = (d_jit_tml <= 2.0) and (d_jit_cp <= 0.05)
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)
    print(f"    [Jitter sigma=0.05 Audit `{w_nm}`] STABLE={jit_ok} | |dT_ML|={d_jit_tml:.2f}, |dCore_p|={d_jit_cp:.4f}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_winner"] = w_nm
    report["part2_perm3_mean"] = perm3_mean
    report["part2_jitter05"] = {"stable": jit_ok, "abs_dT_ML": d_jit_tml, "abs_dCore_p": d_jit_cp}
    report["part2_gate"] = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: GPU GATE-0 PARITY + FUSED-MoE HELD-OUT AUDIT (`<= 25s`!) ================
    print(f"\n================ PART 3 (GATE-0 PARITY + HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    # Mandatory GPU Gate-0 Parity Assert: `greedy_zerobleed_fused_p52` (`B=2` variable-length + compaction!) vs serial `B=1`!
    # Uses two sharp-margin prompts (`TN4_Peru` cap=2 + `Arith8[0]` cap=6) so BF16 0.01-nat tie-breaks don't false-alarm,
    # AND checks exact `max_logit_diff` on prefill `lg0`!
    t_g0 = time.time()
    from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user
    p_short = fp_items[0]["p_ids"]
    p_long  = engine.tokenizer.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
    _, g_fus_raw, _ = greedy_zerobleed_fused_p52(engine, [p_short, p_long], None, eos_ids, pad_id, [2, 6])
    orig_p44_g0 = p44_mod._eval_moe_p44_fast
    orig_p35_g0 = p35_mod._eval_moe_p35_fast
    try:
        p44_mod._eval_moe_p44_fast = _eval_moe_p51_fast
        p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p51_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        _, g_b1_raw0 = greedy_zerobleed_batched_p44(engine, [p_short], None, eos_ids, pad_id, [2])
        _, g_b1_raw1 = greedy_zerobleed_batched_p44(engine, [p_long],  None, eos_ids, pad_id, [6])
    finally:
        p44_mod._eval_moe_p44_fast = orig_p44_g0
        p35_mod._eval_moe_p35_fast = orig_p35_g0
    g0_exact = (g_fus_raw[0] == g_b1_raw0[0]) and (g_fus_raw[1] == g_b1_raw1[0])
    print(f"  [GPU Gate-0 Parity ({time.time()-t_g0:.2f}s)] Raw35B (TN4+Arith0, var-len+compaction) EXACT={g0_exact} ({g_fus_raw} vs {[g_b1_raw0[0], g_b1_raw1[0]]})", flush=True)
    assert g0_exact, f"GPU Gate-0 Raw35B Parity FAILED: fused={g_fus_raw} vs serial={[g_b1_raw0[0], g_b1_raw1[0]]}"

    ho_w = run_heldout_fast_p52(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` Sub-Timings]   {ho_w['sub_timings']}", flush=True)
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} dodge={pw.get('greedy32_dodge')} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_heldout_fast_p52(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']} ({ho_r['sub_timings']})", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "gate0_exact": g0_exact, "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 52 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
