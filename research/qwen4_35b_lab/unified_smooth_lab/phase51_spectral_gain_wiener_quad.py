#!/usr/bin/env python3
r"""
Phase 51: L=24 Spectral Band-Pass / StepSwitch / TokWalk Real-Token Frequency,
          Stratified Simpson-Free Live FA/DN Gain & SharedExpert Telemetry,
          0-Knob Quadratic Tail (`ReLU(-z)^2`) + Unsupervised Wiener Reliability,
          Zero-Oracle-Leak Pre-Registration, & `<= 72s` Zero-Sync Speed Fix!
======================================================================================

Synthesizes Blind Loop 42 (`Shonu Visionary #49` <-> `Blind Critic #57`):
  - **100.0% ZERO-ORACLE-LEAK STRUCTURAL PURITY (`0` Human Text, `0` Self-Text, `0` PLE, `0` SGD):**
      * ALL Part-2 `z_exp_gpu` tensors AND unsupervised Wiener layer weights `w_L` are constructed from
        pre-registered zero-text formulas **STRICTLY BEFORE** loading `p44_rlog_door5m_prov.pt` / `probes120`!
      * `rosetta51` is strictly a post-hoc read-only X-ray (zero `_pick_guarded`, zero feature shopping!).
      * `R = 2` PLE spy-trap + signature leak assertion verified in `--smoke`!
  - **Restores `L = 24` (`pos 8..23`, skipping sink-contaminated `pos 4..7`) & Fixes Simpson's Paradox:**
      * 7 lean `M = 128, L = 24` (`64 V_low + 64 V_high`, `chunk_b = 128`, 1 NF4 read/stream!) zero-text streams:
        `Tok24`, `GSink24`, `LowFreq24` ($k \in \{1,2\}$, `DC=0`), `HighFreq24` ($k \in \{8,9\}$, exact rank-4 `DC=0` mirror),
        `StepSwitch24` (4 states x 5 tokens, `DC=0`, `OB/WL` override model), `TokWalk_Smooth24` (PC1-sorted 20-tok NN cluster),
        & `TokWalk_Jump24` (EXACT SAME 20 tokens antipodally interleaved -> 0 Gaussian-vs-Token artifact + `4,096` pooled C3 slots!).
      * `C1_Om_SpecTime_Tau` & `C1_Om_SpecTime_Conv` (`0.2s`, `0` forward passes): splits DeltaNet heads by intrinsic
        retention `log_tau` and 4-tap `conv1d` low-pass vs high-pass filter response!
      * **Stratified within-pool centering** (`V_low` and `V_high` centered separately -> kills Simpson's paradox!) +
        strictly causal `Prev (l < L)` + scale-invariant standardized `LogGain_FAoDN` (`Prev`, `Global`, `Block`) +
        `LogE_Sh_o_MoE` (`SharedExpert > MoE`), `ShGate`, `ResTempCoh`, `NegAO_P4L_Prev`, PLUS mandatory additive/null controls
        (`+log(E_FA)`, `-log(E_DN)`, `Total_Energy_Null`, `BetweenPool_Null`) and `r_split_Rand50_EML` / `r_split_VloVhi_EML`!
  - **Two 0-Knob Static Operator Upgrades + Knife-Edge Jitter Audit:**
      * 0-knob **Quadratic Tail Potential** `ReLU(-z)^2` (`6x` gentler on neutral Core/EOS/Arith experts, `2.2x` harder on trivia tail!).
      * 0-knob **Unsupervised Wiener Split-Half Reliability** both across continents (`sum_k max(0, r_split_k(L)) Z_k`) and across
        depth (`w_L = bar_r_L / mean(bar_r)`, zero hardcoded layer bands, all 40 layers alive!).
      * Mandatory `sigma = 0.05` Gaussian-jitter stability audit on Winner alongside `REV` and 3-seed `WithinPerm`!
  - **Surgical `146.3s -> <= 72s` Speed Fix (Bit-Exact, Zero Sync Stalls!):**
      * `_eval_moe_p51_fast`: `N <= 16` zero-sync `unique` path + `N >= 17` bucketed path (`bucket=64/128`) with ONE single
        `cnts_ord.cpu().tolist()` before the loop (kills `~30,000` blocking `.item()` CUDA syncs!).
      * Cached `prepare_train36_fullseq_batch` (`p51_t36_batch_cpu.pt`) + split `B=21 (FP8+Arith8, cap=12)` & `B=13 (GLk64, cap=64)`
        so `GLk64` stays 100% inside zero-sync `N <= 16` without carrying 21 dead rows through 52 steps of `causal_conv1d_update`!
      * CPU-vectorized Rosetta audit (`< 0.5s`) + explicit Part-3 sub-timing telemetry!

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

import phase28_3d_forensic_and_signfixed_ops as p28_mod  # noqa: E402
import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    P44Spec,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
    greedy_zerobleed_batched_p44,
)
from phase45_endo_bidir_graph_and_act_unify import compute_or_load_p45_bundle  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    _midrank_rows,
    boltzmann_kernels_from_rl,
    pick_part2_winner_p47,
    rank_gauss_midrank_safe,
    safe_ols_resid_support,
    score_cand_p47,
    within_layer_spearman_tieproof,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase49_nnmelt_posao_aores_and_stein import pos_centered_causal_corr  # noqa: E402
from phase50_spacetime_ao_unified import (  # noqa: E402
    build_canonical_exp_ao_tilts,
    build_causal_prev_and_cum,
    passes_hard_confound_guard,
    unsupervised_whitened_sum,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-Sync Bit-Exact MoE Kernel (`N <= 16` Zero-Sync + Hoisted Bucket + `ReLU(-z)^2`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P51Spec(P44Spec):
    quad_tail: bool = False  # 0-knob quadratic tail potential `ReLU(-z)^2` vs linear `ReLU(-z)`!


def _eval_moe_p51_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P44Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Zero-sync bit-exact MoE kernel:
      - `N == 1`: single-token fast path (0 syncs).
      - `2 <= N <= 16`: deduplicated `torch.unique` + `index_select` path (0 CPU syncs — runs ALL `GLk64` `B=13` steps!).
      - `N >= 17`: zero-copy bucketed path (`bucket=64` for `N<512`, `128` for `N>=512`) with ONE hoisted
        `cnts_ord.cpu().tolist()` before the bucket loop (eliminates `~30,000` blocking `.item()` CUDA syncs!).
      - Supports 0-knob quadratic tail `F.relu(-z_L).pow(2)` when `getattr(spec, "quad_tail", False)` is True.
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p51_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw
    d_scale_L = None
    if spec is not None:
        if spec.mode == "exp_live":
            assert spec.z_exp_gpu is not None
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            w_L = spec.layer_mask_gpu[L] if spec.layer_mask_gpu is not None else 1.0
            s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            neg_z = F.relu(-z_L)
            pen = (neg_z * neg_z) if getattr(spec, "quad_tail", False) else neg_z
            rl = rl_raw - (float(spec.gamma) * w_L * s_live) * pen.unsqueeze(0)
        elif spec.mode == "door_scale":
            assert spec.door_scale_gpu is not None
            d_scale_L = spec.door_scale_gpu[L]

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        if spec.mode == "exp_live":
            _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
            flip_t = 1.0 - (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
            z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            zneg_t = (z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean()
            stats = (flip_t, zneg_t)
        else:
            sc_a = d_scale_L.index_select(0, ti.reshape(-1)).float()
            stats = (torch.zeros((), device=mf.device), (1.0 - sc_a).mean())

    if N == 1:
        e1 = ti[0]
        gu1 = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e1, out_dtype)
        dn1 = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e1, out_dtype)
        gp, up = torch.bmm(mf.expand(K, D).unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if d_scale_L is not None:
            act = act * d_scale_L.index_select(0, e1).to(act.dtype)
        y1 = torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float()
        return (y1 * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(out_dtype), stats

    flat_e = ti.reshape(-1)
    if N <= 16:
        uniq_e, inv = torch.unique(flat_e, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        gu_d = gu_u.index_select(0, inv)
        dn_d = dn_u.index_select(0, inv)
        x_d = mf.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        gp, up = torch.bmm(x_d, gu_d.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if d_scale_L is not None:
            act = act * d_scale_L.index_select(0, flat_e).to(act.dtype)
        y_d = torch.bmm(act.unsqueeze(1), dn_d.transpose(1, 2)).squeeze(1).float()
        return (y_d.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1).to(out_dtype), stats

    # Zero-copy bucketed path for `N >= 17` with ONE hoisted `.cpu().tolist()`!
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

    order = torch.argsort(flat_e, stable=True)
    e_s, w_s, tok_s, slot_s = flat_e[order], flat_w[order], flat_tok[order], flat_slot[order]
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    ds_sub = d_scale_L.index_select(0, uniq_e).to(out_dtype) if d_scale_L is not None else None

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act1 = F.silu(gp) * up
        if ds_sub is not None:
            act1 = act1 * ds_sub.index_select(0, idx_c1)
        ys_list.append(torch.bmm(act1.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
        sl_list.append(slot_s[pos1])

    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        cnts_m = cnts_t[idx_cm]
        ord_m = torch.argsort(cnts_m, descending=True, stable=True)
        e_ord_m = idx_cm[ord_m]
        cnts_ord_list = cnts_m[ord_m].cpu().tolist()  # SINGLE sync for ALL buckets!
        bucket = 128 if N >= 512 else 64
        n_total = int(tok_s.numel())
        n_m = len(cnts_ord_list)
        for b0 in range(0, n_m, bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]
            b_cnts = cnts_t[b_ids]
            max_c = int(cnts_ord_list[b0])
            b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
            x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            act_b = F.silu(gp) * up
            if ds_sub is not None:
                act_b = act_b * ds_sub.index_select(0, b_ids).unsqueeze(1)
            y_pad = torch.bmm(act_b, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype), stats


# ---------------------------------------------------------------------------
# 2. Pure-Math Operators: Stratified Simpson-Free Corr, Wiener Reliability, Vectorized CPU Rosetta, & `C1_Om_SpecTime`
# ---------------------------------------------------------------------------

def stratified_pos_centered_corr(
    r_bpr: torch.Tensor,
    phi_bpl: torch.Tensor,
    n_strata: int = 2,
) -> torch.Tensor:
    """
    Critic #57 Simpson-paradox-free causal correlation (`[B, P, R, E]` vs `[B, P, R]`):
      Centers `r_bpr` and `phi_bpl` **SEPARATELY** within each contiguous stratum (`V_low` vs `V_high`)
      for every `(pos, layer)` BEFORE computing Pearson correlation across `(B, P)`!
      Eliminates between-pool `(mu_r(V_low) - mu_r(V_high)) * (mu_phi(V_low) - mu_phi(V_high))` confounding!
    """
    B, P, R, E = r_bpr.shape
    assert B % n_strata == 0, f"B={B} must be divisible by n_strata={n_strata}"
    bs = B // n_strata
    r_s = r_bpr.float().view(n_strata, bs, P, R, E)
    p_s = phi_bpl.float().view(n_strata, bs, P, R)
    rc = (r_s - r_s.mean(dim=1, keepdim=True)).reshape(B * P, R, E)
    pc = (p_s - p_s.mean(dim=1, keepdim=True)).reshape(B * P, R)
    num = (rc * pc.unsqueeze(-1)).sum(dim=0)
    den = (rc.pow(2).sum(dim=0).sqrt() * pc.pow(2).sum(dim=0, keepdim=True).T.sqrt()).clamp_min(1e-12)
    out = torch.where(den > 1e-10, num / den, torch.zeros_like(num))
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_strict_prev_gain_and_energy(
    e2_bpl: torch.Tensor,
    gain_bpl: torch.Tensor,
    is_fa_mask: torch.Tensor,
    n_strata: int = 2,
) -> Dict[str, torch.Tensor]:
    """
    Zero-knob architectural telemetry transforms (`[B, P, R]`):
      - `log_e_faodn_cum`: Phase-50 `l <= L` baseline (diagnostic comparison ONLY!)
      - `log_e_faodn_prev`: Strictly causal `l < L` `log(mean_{FA,l<L} E) - log(mean_{DN,l<L} E)` (`L <= 3` exact `0.0`!)
      - `log_e_fa_prev`, `neg_log_e_dn_prev`, `log_e_tot_prev`: Critic #57 additive decomposition & total-energy null!
      - `log_gain_faodn_prev`, `log_gain_faodn_global`, `log_gain_faodn_block`: Visionary #49 scale-invariant
        within-stratum z-scored dimensionless gain `g_l = log(||a_out,l|| / ||a_in,l||)` (eliminates 100x late-norm domination!).
    """
    B, P, R = e2_bpl.shape
    bs = B // n_strata
    dev = e2_bpl.device
    fa_m = is_fa_mask.to(dev).float().view(1, 1, R)
    dn_m = (~is_fa_mask.to(dev)).float().view(1, 1, R)
    e2 = e2_bpl.float().clamp_min(1e-12)

    # 1. Raw energy cumsum (`l <= L` and strictly causal `l < L`!)
    fa_cum = torch.cumsum(e2 * fa_m, dim=-1); dn_cum = torch.cumsum(e2 * dn_m, dim=-1)
    fa_cnt = torch.cumsum(fa_m, dim=-1);      dn_cnt = torch.cumsum(dn_m, dim=-1)
    z0 = torch.zeros_like(e2)
    valid_cum = (fa_cnt > 0.5) & (dn_cnt > 0.5)
    log_e_faodn_cum = torch.where(
        valid_cum,
        torch.log((fa_cum / fa_cnt.clamp_min(1.0)).clamp_min(1e-8)) - torch.log((dn_cum / dn_cnt.clamp_min(1.0)).clamp_min(1e-8)),
        z0,
    )

    fa_prev = torch.cat([z0[:, :, :1], fa_cum[:, :, :-1]], dim=-1)
    dn_prev = torch.cat([z0[:, :, :1], dn_cum[:, :, :-1]], dim=-1)
    fc_prev = torch.cat([torch.zeros_like(fa_cnt[:, :, :1]), fa_cnt[:, :, :-1]], dim=-1)
    dc_prev = torch.cat([torch.zeros_like(dn_cnt[:, :, :1]), dn_cnt[:, :, :-1]], dim=-1)
    valid_prev = (fc_prev > 0.5) & (dc_prev > 0.5)
    m_fa_p = (fa_prev / fc_prev.clamp_min(1.0)).clamp_min(1e-8)
    m_dn_p = (dn_prev / dc_prev.clamp_min(1.0)).clamp_min(1e-8)
    log_e_fa_prev = torch.where(valid_prev, torch.log(m_fa_p), z0)
    neg_log_e_dn_prev = torch.where(valid_prev, -torch.log(m_dn_p), z0)
    log_e_faodn_prev = torch.where(valid_prev, torch.log(m_fa_p) - torch.log(m_dn_p), z0)
    log_e_tot_prev = torch.where(valid_prev, torch.log(m_fa_p + m_dn_p), z0)

    # 2. Scale-invariant within-stratum z-scored dimensionless attention gain `g_l = log(||a_out,l|| / ||a_in,l||)`!
    g_s = gain_bpl.float().view(n_strata, bs, P, R)
    g_mu = g_s.mean(dim=1, keepdim=True)
    g_sd = g_s.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
    gz = ((g_s - g_mu) / g_sd).reshape(B, P, R)

    g_fa_cum = torch.cumsum(gz * fa_m, dim=-1); g_dn_cum = torch.cumsum(gz * dn_m, dim=-1)
    g_fa_prev = torch.cat([z0[:, :, :1], g_fa_cum[:, :, :-1]], dim=-1)
    g_dn_prev = torch.cat([z0[:, :, :1], g_dn_cum[:, :, :-1]], dim=-1)
    log_gain_faodn_prev = torch.where(valid_prev, (g_fa_prev / fc_prev.clamp_min(1.0)) - (g_dn_prev / dc_prev.clamp_min(1.0)), z0)

    # Global 40-layer trajectory regime verdict (same `[B, P]` scalar broadcast across all `R` layers — Early/Mid unlock!)
    n_fa_tot = fa_m.sum().clamp_min(1.0); n_dn_tot = dn_m.sum().clamp_min(1.0)
    glob_scalar = (gz * fa_m).sum(dim=-1, keepdim=True) / n_fa_tot - (gz * dn_m).sum(dim=-1, keepdim=True) / n_dn_tot
    log_gain_faodn_global = glob_scalar.expand(B, P, R).contiguous()

    # Local 4-layer macro-period ratio (each 4-layer block `[3 DN + 1 FA]` computes its own `g_FA - mean(g_DN)`!)
    if R % 4 == 0 and int(fa_m.sum().item()) == R // 4:
        nb = R // 4
        gz_b = gz.view(B, P, nb, 4)
        fm_b = is_fa_mask.to(dev).view(nb, 4)
        fa_b = (gz_b * fm_b.float().view(1, 1, nb, 4)).sum(dim=-1) / fm_b.float().sum(dim=-1).clamp_min(1.0).view(1, 1, nb)
        dn_b = (gz_b * (~fm_b).float().view(1, 1, nb, 4)).sum(dim=-1) / (~fm_b).float().sum(dim=-1).clamp_min(1.0).view(1, 1, nb)
        log_gain_faodn_block = (fa_b - dn_b).unsqueeze(-1).expand(B, P, nb, 4).reshape(B, P, R).contiguous()
    else:
        log_gain_faodn_block = log_gain_faodn_global.clone()

    return {
        "log_e_faodn_cum": log_e_faodn_cum,
        "log_e_faodn_prev": log_e_faodn_prev,
        "log_e_fa_prev": log_e_fa_prev,
        "neg_log_e_dn_prev": neg_log_e_dn_prev,
        "log_e_tot_prev": log_e_tot_prev,
        "log_gain_faodn_prev": log_gain_faodn_prev,
        "log_gain_faodn_global": log_gain_faodn_global,
        "log_gain_faodn_block": log_gain_faodn_block,
    }


def per_layer_spearman_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fast vectorized per-layer tie-proof Spearman correlation `[R]` (zero Python loops, zero syncs!)."""
    ra = _midrank_rows(a.float())
    rb = _midrank_rows(b.float())
    xa = ra - ra.mean(dim=-1, keepdim=True)
    xb = rb - rb.mean(dim=-1, keepdim=True)
    den = (xa.pow(2).sum(dim=-1).sqrt() * xb.pow(2).sum(dim=-1).sqrt())
    out = torch.where(den > 1e-12, (xa * xb).sum(dim=-1) / den.clamp_min(1e-12), torch.zeros_like(den))
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def summarize_eml(v: torch.Tensor) -> Tuple[float, float, float, float]:
    """Summarize `[R]` per-layer correlation tensor into `(mean, E, M, L)`."""
    R = int(v.shape[0])
    e1, e2 = R // 3, (2 * R) // 3
    return (
        round(float(v.mean().item()), 4),
        round(float(v[:e1].mean().item()), 4),
        round(float(v[e1:e2].mean().item()), 4),
        round(float(v[e2:].mean().item()), 4),
    )


def fast_rosetta_cpu(
    fm_cpu: torch.Tensor,
    targets_cpu: Dict[str, Any],
    r_sp_rand: Optional[torch.Tensor] = None,
    r_sp_vlo: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Ultra-fast CPU-vectorized Rosetta audit (`< 5 ms` per feature, zero GPU `.item()` sync stalls!).
    Produces exact tie-proof metrics identical to `phase47`/`phase50`, plus `Act_FA10`/`Act_DN30` & `r_split_EML`!
    """
    fm = fm_cpu.float()
    R, E = fm.shape
    v_act = per_layer_spearman_vec(fm, targets_cpu["dr_act"])
    ra, ra_e, ra_m, ra_l = summarize_eml(v_act)
    fa_m = targets_cpu["is_fa_mask"]
    ra_fa = round(float(v_act[fa_m].mean().item()), 4) if bool(fa_m.any()) else 0.0
    ra_dn = round(float(v_act[~fa_m].mean().item()), 4) if bool((~fa_m).any()) else 0.0

    ra_res = round(float(per_layer_spearman_vec(fm, targets_cpu["dr_act_ar"]).mean().item()), 4)
    v_t8 = per_layer_spearman_vec(fm, targets_cpu["dr_top8"])
    rt8, rt8_e, rt8_m, rt8_l = summarize_eml(v_t8)

    # Exact target-nonzero Spearman and AUROC on CPU (zero GPU sync!)
    dr_t8 = targets_cpu["dr_top8"]
    nz_vals, auc_vals = [], []
    for L in range(R):
        tL = dr_t8[L]; xL = fm[L]
        m = tL.abs() > 1e-9
        if int(m.sum().item()) >= 4:
            xm, tm = xL[m], tL[m]
            r_xm = _midrank_rows(xm.unsqueeze(0))[0]; r_tm = _midrank_rows(tm.unsqueeze(0))[0]
            dx = r_xm - r_xm.mean(); dt = r_tm - r_tm.mean()
            dn = float((dx.pow(2).sum().sqrt() * dt.pow(2).sum().sqrt()).item())
            if dn > 1e-12:
                nz_vals.append(float((dx * dt).sum().item() / dn))
        mp = tL > 1e-9; mn = tL < -1e-9
        np_, nn_ = int(mp.sum().item()), int(mn.sum().item())
        if np_ >= 1 and nn_ >= 1:
            xs = torch.cat([xL[mp], xL[mn]], dim=0)
            rk = _midrank_rows(xs.unsqueeze(0))[0] + 1.0  # 1-indexed midranks -> exact Mann-Whitney U!
            u = float(rk[:np_].sum().item()) - 0.5 * np_ * (np_ + 1)
            auc_vals.append(u / float(np_ * nn_))
        else:
            auc_vals.append(0.5)
    rt8_nz = round(sum(nz_vals) / max(len(nz_vals), 1), 4)
    auc_nz = round(sum(auc_vals) / max(len(auc_vals), 1), 4)

    rma = round(float(per_layer_spearman_vec(fm, targets_cpu["mact_pos"]).mean().item()), 4)
    r_idx = round(float(per_layer_spearman_vec(fm, targets_cpu["idx_ramp"]).mean().item()), 4)
    vc0 = round(float(per_layer_spearman_vec(fm, targets_cpu["z_c0"]).mean().item()), 4)
    rfl = round(float(per_layer_spearman_vec(fm, targets_cpu["dr_fluff"]).mean().item()), 4)
    rln = round(float(per_layer_spearman_vec(fm, targets_cpu["dr_len"]).mean().item()), 4)
    s4 = {sk: round(float(per_layer_spearman_vec(fm, sv).mean().item()), 4) for sk, sv in targets_cpu["sep4"].items()}

    sp_r_all = sp_r_eml = None
    if r_sp_rand is not None:
        m_r, e_r, m2_r, l_r = summarize_eml(r_sp_rand)
        sp_r_all = m_r; sp_r_eml = [e_r, m2_r, l_r]
    sp_v_all = sp_v_eml = None
    if r_sp_vlo is not None:
        m_v, e_v, m2_v, l_v = summarize_eml(r_sp_vlo)
        sp_v_all = m_v; sp_v_eml = [e_v, m2_v, l_v]

    rec = {
        "rho_Act_mid": ra, "Act_EML": [ra_e, ra_m, ra_l], "Act_FA10": ra_fa, "Act_DN30": ra_dn,
        "ActRes_mid": ra_res, "rho_Top8_mid": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l],
        "rho_Top8_nz": rt8_nz, "AUC_Top8_nz": auc_nz, "mAct_pos": rma, "rho_idx": r_idx,
        "vs_C0": vc0, "r_split_mid": sp_r_all, "r_split_Rand50_EML": sp_r_eml,
        "r_split_VloVhi": sp_v_all, "r_split_VloVhi_EML": sp_v_eml,
        "rho_Fluff": rfl, "rho_Len": rln, "sep4_Act": s4,
    }
    rec["guard_pass"] = passes_hard_confound_guard(rec)
    return rec


def unsupervised_wiener_unify(
    pillars: List[Tuple[torch.Tensor, Optional[torch.Tensor]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Visionary #49 0-knob Unsupervised Wiener Split-Half Reliability Unification (ZERO oracle labels!):
      Each pillar `(Z_k [R, E], r_split_vec_k [R] or None)`:
        - Dynamic pillars (`r_split_vec_k` is `[R]`): per-layer reliability weight `alpha_k[L] = max(0, r_split_k[L])`.
          Automatically assigns weight `~0` to noisy layers (e.g., Early `L0..5` of `LogGain`) and full weight to high-SNR layers!
        - Deterministic static pillars (`r_split_vec_k is None`): weighted by per-layer mean dynamic reliability
          `bar_r[L]` (clamped `>= 0.25`) so static weights and dynamic pillars stay balanced without hardcoding!
      Also returns natural 0-knob unsupervised Wiener layer amplitude `w_L = bar_r_L / mean(bar_r)` (all 40 layers alive,
      `mean(w_L) == 1.0`, `w_L >= 0.25` floor so no layer can ever be chopped/zeroed!).
    """
    dev = pillars[0][0].device
    R, E = pillars[0][0].shape
    dyn_rs = [rs.to(dev).float().clamp_min(0.0) for _, rs in pillars if rs is not None]
    if dyn_rs:
        bar_r = torch.stack(dyn_rs, dim=0).mean(dim=0)  # [R]
    else:
        bar_r = torch.ones(R, device=dev, dtype=torch.float32)

    # Smooth 0-knob floor at 25% of mean reliability (guarantees ALL 40 layers stay alive, zero layer-chopping!)
    r_floor = 0.25 * bar_r.mean().clamp_min(1e-4)
    w_L = bar_r.clamp_min(float(r_floor.item()))
    w_L = w_L / w_L.mean().clamp_min(1e-8)

    # Combine rank-gauss standardized pillars using unsupervised per-layer reliability weights!
    comb = torch.zeros((R, E), device=dev, dtype=torch.float32)
    static_w = bar_r.clamp_min(0.25)
    for z_k, rs_k in pillars:
        zk_rg = rank_gauss_midrank_safe(z_k.to(dev))
        ak = rs_k.to(dev).float().clamp_min(0.0) if rs_k is not None else static_w
        comb = comb + ak.unsqueeze(-1) * zk_rg
    return rank_gauss_midrank_safe(comb), w_L


@torch.no_grad()
def compute_c1_om_spectime(engine: Any, S_fa_all: torch.Tensor, eps: float = 0.05) -> Dict[str, torch.Tensor]:
    """
    Visionary #49 0-forward-pass (`0.2s`) Weight-Space Dual of Temporal Frequency (`C1_Om_SpecTime`):
      Splits Qwen4-35B's 960 DeltaNet heads strictly from checkpoint weights by:
        (a) Intrinsic retention timescale `log_tau_h = -log(exp(A_log) * softplus(dt_bias))` (Slow half vs Fast half),
        (b) 4-tap causal `conv1d` low-pass vs high-pass energy ratio `rho_LP(h)` (Low-Pass half vs High-Pass half).
      Computes 0-knob generalized Rayleigh operator `Om_SpecTime = M^{-1}(S_slow - S_fast)M^{-1}` where
      `S_slow = S_fa + S_dn_slow` and `S_fast = S_dn_fast`, scored on `W_gate` (`[40, 256]`)!
      Pre-registered sign: `+` = `(FA + Slow/LP DN) > Fast/HP DN` = Reasoning!
    """
    dev = engine.device; R = int(engine.R); D = int(engine.D)
    S_fa = S_fa_all.to(dev).float()

    # Collect per-head `(wo_h [nv, D, dv], log_tau [nv], rho_lp [nv])` across all 30 DeltaNet layers!
    tau_all: List[torch.Tensor] = []
    lp_all: List[torch.Tensor] = []
    dn_blocks: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        la = lay.linear_attn
        nv = int(la.num_v_heads); dv = int(la.head_v_dim)
        wo = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
        # Intrinsic retention half-life `log_tau = -log(exp(A_log) * softplus(dt_bias))`
        decay = (la.A_log.float().exp() * F.softplus(la.dt_bias.float())).clamp_min(1e-8)
        log_tau = -torch.log(decay)  # [nv], larger = slower retention!
        tau_all.append(log_tau.detach().cpu())

        rho_lp = None
        if hasattr(la, "conv1d") and hasattr(la.conv1d, "weight"):
            cw = la.conv1d.weight.float().squeeze(1)  # [C_conv, K_conv]
            kd = int(la.key_dim); vd = int(la.value_dim)
            if cw.shape[0] >= 2 * kd + vd and cw.shape[1] >= 4:
                cv = cw[2 * kd : 2 * kd + vd, :4].view(nv, dv, 4)
                e_lp = (cv[:, :, 0] + cv[:, :, 1] + cv[:, :, 2] + cv[:, :, 3]).pow(2).sum(dim=-1)
                e_hp = (cv[:, :, 0] - cv[:, :, 1] + cv[:, :, 2] - cv[:, :, 3]).pow(2).sum(dim=-1)
                rho_lp = (e_lp - e_hp) / (e_lp + e_hp).clamp_min(1e-12)
                lp_all.append(rho_lp.detach().cpu())
        dn_blocks.append((wo, log_tau, rho_lp))

    med_tau = float(torch.cat(tau_all, dim=0).median().item()) if tau_all else 0.0
    med_lp = float(torch.cat(lp_all, dim=0).median().item()) if lp_all else 0.0

    S_dn_slow_tau = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_dn_fast_tau = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_dn_lp = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_dn_hp = torch.zeros((D, D), device=dev, dtype=torch.float32)

    for wo, log_tau, rho_lp in dn_blocks:
        m_slow = (log_tau >= med_tau)
        if bool(m_slow.any()):
            w_s = wo[m_slow].permute(1, 0, 2).reshape(D, -1)
            S_dn_slow_tau += w_s @ w_s.T
        if bool((~m_slow).any()):
            w_f = wo[~m_slow].permute(1, 0, 2).reshape(D, -1)
            S_dn_fast_tau += w_f @ w_f.T
        if rho_lp is not None:
            m_lp = (rho_lp >= med_lp)
            if bool(m_lp.any()):
                w_l = wo[m_lp].permute(1, 0, 2).reshape(D, -1)
                S_dn_lp += w_l @ w_l.T
            if bool((~m_lp).any()):
                w_h = wo[~m_lp].permute(1, 0, 2).reshape(D, -1)
                S_dn_hp += w_h @ w_h.T

    def _score_om(S_pos_r: torch.Tensor, S_neg_t: torch.Tensor) -> torch.Tensor:
        Sp = _norm_tr(S_pos_r).double(); Sn = _norm_tr(S_neg_t).double()
        M = 0.5 * ((Sp + Sn + eps * torch.eye(D, device=dev, dtype=torch.float64)) + (Sp + Sn + eps * torch.eye(D, device=dev, dtype=torch.float64)).T)
        ev, U = torch.linalg.eigh(M)
        Mi = (U * ev.clamp_min(1e-10).reciprocal().unsqueeze(0)) @ U.T
        Om = (Mi @ (Sp - Sn) @ Mi).float()
        Mi_f = Mi.float()
        out = torch.zeros((R, 256), device=dev, dtype=torch.float32)
        for L in range(R):
            wg = engine.layers[L].mlp.gate.weight.float()  # [256, D]
            num = ((wg @ Om) * wg).sum(dim=-1)
            den = ((wg @ Mi_f) * wg).sum(dim=-1).clamp_min(1e-8)
            out[L] = num / den
        return out

    res = {
        "C1_Om_SpecTime_Tau": _score_om(0.5 * (_norm_tr(S_fa) + _norm_tr(S_dn_slow_tau)), S_dn_fast_tau),
        "C1_Om_DN_SlowVsFast_Tau": _score_om(S_dn_slow_tau, S_dn_fast_tau),
    }
    if lp_all:
        res["C1_Om_SpecTime_Conv"] = _score_om(0.5 * (_norm_tr(S_fa) + _norm_tr(S_dn_lp)), S_dn_hp)
        res["C1_Om_DN_LPvsHP_Conv"] = _score_om(S_dn_lp, S_dn_hp)
    return res


# ---------------------------------------------------------------------------
# 3. `L = 24` (`pos 8..23`) Zero-Text / Zero-PLE Streams (`Tok24`, `GSink24`, `LowFreq24`, `HighFreq24`, `StepSwitch24`, `TokWalk`)
# ---------------------------------------------------------------------------

def build_p51_streams_l24(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 128,
    L_seq: int = 24,
    seed: int = 2026051,
) -> Dict[str, Any]:
    r"""
    Constructs ALL 7 pure zero-text, zero-PLE, sink-matched (`pos 0..3`), per-split moment-matched `L = 24` streams
    (`M = 128`: `64 V_low + 64 V_high`, body `P_body = 20` tokens `pos 4..23`, audited strictly on `pos 8..23`!):
      1. `Tok24`: i.i.d. random tokens from `V_low / V_high`
      2. `GSink24`: exact sink-matched i.i.d. `N(mu_s, Sigma_s)`
      3. `LowFreq24`: exact `DC == 0`, 4-harmonic $C^\infty$ ($k \in \{1, 2\}$ of $P=20$), exact `N(mu_s, Sigma_s)`!
      4. `HighFreq24`: exact `DC == 0`, 4-harmonic near-Nyquist ($k \in \{8, 9\}$ of $P=20$), EXACT rank-4 twin of `LowFreq24`!
      5. `StepSwitch24`: piecewise-constant 4 states x 5 tokens over `pos 4..23`, exact `DC == 0`, exact `N(mu_s, Sigma_s)`!
      6. `TokWalk_Smooth24`: coherent 20-token `W_emb` cosine-NN cluster sorted monotonically along its 1st PC!
      7. `TokWalk_Jump24`: EXACT SAME 20 tokens antipodally interleaved `[0, 19, 1, 18, ...]` (0 Gaussian-vs-Token artifact!).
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

    def _draw_ids(pool: torch.Tensor, n_seq: int, slen: int) -> torch.Tensor:
        return pool[torch.randint(0, int(pool.numel()), (n_seq, slen), generator=g)]

    ids_tok = torch.cat([_draw_ids(v_low, half, L_seq), _draw_ids(v_high, half, L_seq)], dim=0)
    sink_emb = W_cpu[ids_tok[:, :4]]  # shared exact discrete sinks `pos 0..3`!

    def _draw_gauss(n_s: int, p_len: int, mom: Dict[str, Any]) -> torch.Tensor:
        z = torch.randn((n_s, p_len, D), generator=g)
        return (z @ mom["sqrt_mat"].T) + mom["mu"].view(1, 1, D)

    def _make_harmonic_wave(n_s: int, mom: Dict[str, Any], freqs: Tuple[int, int]) -> torch.Tensor:
        """Exact `DC == 0`, exact pointwise `N(mu_s, Sigma_s)`, rank-4 harmonic wave for ANY integer pair `freqs` (`1..9`)."""
        c = torch.randn((n_s, 4, D), generator=g) @ mom["sqrt_mat"].T  # [n_s, 4, D]
        t_g = torch.arange(P_body, dtype=torch.float32) * (2.0 * math.pi / float(P_body))
        k1, k2 = freqs
        # Normalized so `sum_j basis_j(t)^2 == 1.0` for EVERY `t` AND `sum_t basis_j(t) == 0.0`!
        s_f = 1.0 / math.sqrt(2.0)
        B4 = torch.stack([
            s_f * torch.cos(k1 * t_g), s_f * torch.sin(k1 * t_g),
            s_f * torch.cos(k2 * t_g), s_f * torch.sin(k2 * t_g),
        ], dim=0)  # [4, 20]
        return torch.einsum("jt,njd->ntd", B4, c) + mom["mu"].view(1, 1, D)

    def _make_stepswitch(n_s: int, mom: Dict[str, Any]) -> torch.Tensor:
        """Exact `DC == 0`, exact pointwise `N(mu_s, Sigma_s)` piecewise-constant 4 states x 5 tokens!"""
        u = torch.randn((n_s, 4, D), generator=g) @ mom["sqrt_mat"].T
        # Exact zero-mean across 4 states with exact marginal covariance `Sigma_s`: `Var(u_k - bar_u) = (3/4) Sigma_s`!
        s = math.sqrt(4.0 / 3.0) * (u - u.mean(dim=1, keepdim=True))  # [n_s, 4, D]
        return s.repeat_interleave(P_body // 4, dim=1) + mom["mu"].view(1, 1, D)  # [n_s, 20, D]

    def _build_tokwalk_pair(pool: torch.Tensor, n_s: int, sinks_p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Coherent 20-token NN cluster sorted along PC1 (`Smooth`) vs antipodally interleaved (`Jump`) — EXACT same 20 tokens!"""
        seeds_i = pool[torch.randint(0, int(pool.numel()), (n_s,), generator=g)]
        Wp_n = W_n[pool]  # [|pool|, D]
        # Top-64 cosine neighbors of each random seed, draw 20 distinct tokens without replacement!
        sims = W_n[seeds_i] @ Wp_n.T  # [n_s, |pool|]
        top_loc = torch.topk(sims, k=min(64, int(pool.numel())), dim=-1).indices  # [n_s, 64]
        ids_sm = torch.empty((n_s, L_seq), dtype=torch.long)
        ids_jp = torch.empty((n_s, L_seq), dtype=torch.long)
        ids_sm[:, :4] = sinks_p; ids_jp[:, :4] = sinks_p

        # Antipodal interleaving index `[0, 19, 1, 18, 2, 17, ...]`!
        interleave = []
        for i in range(P_body // 2):
            interleave.extend([i, P_body - 1 - i])
        jp_perm = torch.tensor(interleave, dtype=torch.long)

        for bi in range(n_s):
            perm64 = torch.randperm(top_loc.shape[1], generator=g)[:P_body]
            toks20 = pool[top_loc[bi, perm64]]  # [20] distinct real tokens in coherent cluster!
            X20 = W_cpu[toks20]
            Xc = X20 - X20.mean(dim=0, keepdim=True)
            # 1st principal axis via SVD of `[20, D]` (instant!)
            _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
            proj1 = Xc @ Vh[0]  # [20]
            ord_sm = torch.argsort(proj1, stable=True)
            t_sm = toks20[ord_sm]
            ids_sm[bi, 4:] = t_sm
            ids_jp[bi, 4:] = t_sm[jp_perm]
        return ids_sm, ids_jp

    ids_tw_sm_lo, ids_tw_jp_lo = _build_tokwalk_pair(v_low, half, ids_tok[:half, :4])
    ids_tw_sm_hi, ids_tw_jp_hi = _build_tokwalk_pair(v_high, half, ids_tok[half:, :4])
    ids_tw_sm = torch.cat([ids_tw_sm_lo, ids_tw_sm_hi], dim=0)
    ids_tw_jp = torch.cat([ids_tw_jp_lo, ids_tw_jp_hi], dim=0)

    def _cat_sink(lo_b: torch.Tensor, hi_b: torch.Tensor) -> torch.Tensor:
        return torch.cat([sink_emb, torch.cat([lo_b, hi_b], dim=0)], dim=1)

    streams = {
        "Tok24":            W_cpu[ids_tok],
        "GSink24":          _cat_sink(_draw_gauss(half, P_body, mom_lo), _draw_gauss(half, P_body, mom_hi)),
        "LowFreq24":        _cat_sink(_make_harmonic_wave(half, mom_lo, (1, 2)), _make_harmonic_wave(half, mom_hi, (1, 2))),
        "HighFreq24":       _cat_sink(_make_harmonic_wave(half, mom_lo, (8, 9)), _make_harmonic_wave(half, mom_hi, (8, 9))),
        "StepSwitch24":     _cat_sink(_make_stepswitch(half, mom_lo), _make_stepswitch(half, mom_hi)),
        "TokWalk_Smooth24": W_cpu[ids_tw_sm],
        "TokWalk_Jump24":   W_cpu[ids_tw_jp],
    }
    return {
        "streams": streams,
        "ids_tok": ids_tok,
        "ids_tw_sm": ids_tw_sm,
        "ids_tw_jp": ids_tw_jp,
        "mom_lo": mom_lo,
        "mom_hi": mom_hi,
    }


# ---------------------------------------------------------------------------
# 4. Ultra-Fast Single-Pass Zero-PLE Capture (`chunk_b = 128`, GPU-Resident `bpr`, Full C3 Telemetry!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_p51_raw_only(
    engine: Any,
    emb_bld: torch.Tensor,
    eval_pos: List[int],
    Om_cs_gpu: Optional[torch.Tensor] = None,
    Mi_cs_gpu: Optional[torch.Tensor] = None,
    Om_p4l_gpu: Optional[torch.Tensor] = None,
    Mi_p4l_gpu: Optional[torch.Tensor] = None,
    keep_bpr_gpu: bool = False,
    chunk_b: int = 128,
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) 40-layer capture at `chunk_b = 128` (1 NF4 read/stream!).
    When `keep_bpr_gpu=True`, keeps `r_pos_bpr` (`[B, P, R, E]`, ~60 MB) and ALL 0-knob internal architectural
    telemetries (`ao_e2`, `ao_gain`, `sh_o_moe`, `sh_gate`, `res_coh`, `ray_cs`, `ray_p4l`) strictly on GPU!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC)
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)
    pos_prev_t = (pos_t - 1).clamp_min(0)

    r_pos_out = torch.empty((B, R, 256), dtype=torch.float32)
    phi_k8_out = torch.empty((B, R, 256), dtype=torch.float32)
    top8_m_out = torch.empty((B, R, 256), dtype=torch.float32)

    r_pos_bpr = torch.empty((B, P, R, 256), dtype=torch.bfloat16, device=dev) if keep_bpr_gpu else None
    top8_bpr  = torch.empty((B, P, R, 256), dtype=torch.bfloat16, device=dev) if keep_bpr_gpu else None
    ao_e2_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if keep_bpr_gpu else None
    ao_gain_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if keep_bpr_gpu else None
    sh_o_moe_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if keep_bpr_gpu else None
    sh_gate_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if keep_bpr_gpu else None
    res_coh_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if keep_bpr_gpu else None
    ray_cs_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if (keep_bpr_gpu and Om_cs_gpu is not None) else None
    ray_p4l_bpl = torch.empty((B, P, R), dtype=torch.float32, device=dev) if (keep_bpr_gpu and Om_p4l_gpu is not None) else None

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
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

            if keep_bpr_gpu:
                ao_p = ao.index_select(1, pos_t).float()
                ai_p = a_i.index_select(1, pos_t).float()
                e2_p = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
                ai2_p = ai_p.pow(2).sum(dim=-1).clamp_min(1e-12)
                ao_e2_bpl[b0:b1, :, L] = e2_p
                ao_gain_bpl[b0:b1, :, L] = 0.5 * (torch.log(e2_p) - torch.log(ai2_p))
                if ray_cs_bpl is not None:
                    ao_f = ao_p.reshape(bs * P, D)
                    ray_cs_bpl[b0:b1, :, L] = (((ao_f @ Om_cs_gpu) * ao_f).sum(-1) / ((ao_f @ Mi_cs_gpu) * ao_f).sum(-1).clamp_min(1e-8)).view(bs, P)
                if ray_p4l_bpl is not None:
                    ao_f = ao_p.reshape(bs * P, D)
                    ray_p4l_bpl[b0:b1, :, L] = (((ao_f @ Om_p4l_gpu) * ao_f).sum(-1) / ((ao_f @ Mi_p4l_gpu) * ao_f).sum(-1).clamp_min(1e-8)).view(bs, P)

            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(bs * L_seq, D)
            wg = lay.mlp.gate.weight

            rl_p = F.linear(mi.index_select(1, pos_t), wg).float()  # [bs, P, 256]
            r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            r_pos_t = F.relu(r_std)
            _, _, phi_t, t8_t = boltzmann_kernels_from_rl(rl_p)

            r_pos_out[b0:b1, L]  = r_pos_t.mean(dim=1).cpu()
            phi_k8_out[b0:b1, L] = phi_t.mean(dim=1).cpu()
            top8_m_out[b0:b1, L] = t8_t.mean(dim=1).cpu()

            sh_gate_full = F.sigmoid(lay.mlp.shared_expert_gate(mf))
            sh = sh_gate_full * lay.mlp.shared_expert(mf)
            mo, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)

            if keep_bpr_gpu:
                r_pos_bpr[b0:b1, :, L] = r_pos_t.to(torch.bfloat16)
                top8_bpr[b0:b1, :, L]  = t8_t.to(torch.bfloat16)
                sh_p = sh.view(bs, L_seq, D).index_select(1, pos_t).float()
                mo_p = mo.view(bs, L_seq, D).index_select(1, pos_t).float()
                sh_o_moe_bpl[b0:b1, :, L] = 0.5 * (
                    torch.log(sh_p.pow(2).sum(dim=-1).clamp_min(1e-12)) - torch.log(mo_p.pow(2).sum(dim=-1).clamp_min(1e-12))
                )
                sh_gate_bpl[b0:b1, :, L] = sh_gate_full.view(bs, L_seq).index_select(1, pos_t).float()
                mi_cur = mi.index_select(1, pos_t).float()
                mi_prv = mi.index_select(1, pos_prev_t).float()
                res_coh_bpl[b0:b1, :, L] = F.cosine_similarity(mi_cur, mi_prv, dim=-1)

            h = hm + ((mo + sh).view(bs, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, Any] = {"r_pos": r_pos_out, "phi_k8": phi_k8_out, "top8_m": top8_m_out}
    if keep_bpr_gpu:
        out.update({
            "r_pos_bpr": r_pos_bpr, "top8_bpr": top8_bpr, "ao_e2_bpl": ao_e2_bpl,
            "ao_gain_bpl": ao_gain_bpl, "sh_o_moe_bpl": sh_o_moe_bpl, "sh_gate_bpl": sh_gate_bpl,
            "res_coh_bpl": res_coh_bpl, "ray_cs_bpl": ray_cs_bpl, "ray_p4l_bpl": ray_p4l_bpl,
        })
    return out


@torch.no_grad()
def compute_or_load_p51_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Zero-text / Zero-PLE / Zero-Oracle Part-1 bundle (`~13s` cold, `0.1s` warm!).
    Computes ALL features + BOTH `r_split_Rand50_vec [40]` (balanced 50/50 within both pools!)
    and `r_split_VloVhi_vec [40]` (cross-norm-pool!) strictly without loading ANY human text!
    """
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); D = int(engine.D)
    W_emb = engine.embed_tokens.weight.detach().float().cpu()
    special_ids = set(getattr(engine.tokenizer, "all_special_ids", []) or [])
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.norm(dim=-1), special_ids)

    # Pure-weight `S_dn`, `S_fc`, `S_fa`, `Om_cs`, `Om_p4l` (identical to Phase 50, zero labels!)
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
    _, _, Om_p4l, Mi_p4l = build_canonical_exp_ao_tilts(S_dn, S_fc + S_fa, eps=0.05)

    covs = [c.to(dev) for c in p48_pack["covs"]]

    raw_obs: Dict[str, torch.Tensor] = {}
    sp_rand_vec: Dict[str, torch.Tensor] = {}
    sp_vlo_vec: Dict[str, torch.Tensor] = {}

    # 1. `0.2s` 0-forward-pass `C1_Om_SpecTime` (DeltaNet `log_tau` & `conv1d` spectral weight split!)
    c1_st = compute_c1_om_spectime(engine, S_fc + S_fa, eps=0.05)
    for k, v in c1_st.items():
        raw_obs[k] = v

    # 2. Build & run 7 lean `M = 128, L = 24` (`pos 8..23`, `chunk_b = 128`) streams!
    b51 = build_p51_streams_l24(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026051)
    st = b51["streams"]
    pos_eval = list(range(8, 24))  # skip sink `0..3` & sink-heavy `4..7`!

    cap_tok = capture_p51_raw_only(engine, st["Tok24"], pos_eval, keep_bpr_gpu=False, chunk_b=128)
    cap_gs  = capture_p51_raw_only(engine, st["GSink24"], pos_eval, keep_bpr_gpu=False, chunk_b=128)
    cap_lf  = capture_p51_raw_only(engine, st["LowFreq24"], pos_eval, keep_bpr_gpu=False, chunk_b=128)
    cap_hf  = capture_p51_raw_only(engine, st["HighFreq24"], pos_eval, keep_bpr_gpu=False, chunk_b=128)
    cap_sw  = capture_p51_raw_only(engine, st["StepSwitch24"], pos_eval, keep_bpr_gpu=False, chunk_b=128)
    cap_ts  = capture_p51_raw_only(engine, st["TokWalk_Smooth24"], pos_eval, Om_cs, Mi_cs, Om_p4l, Mi_p4l, keep_bpr_gpu=True, chunk_b=128)
    cap_tj  = capture_p51_raw_only(engine, st["TokWalk_Jump24"],   pos_eval, Om_cs, Mi_cs, Om_p4l, Mi_p4l, keep_bpr_gpu=True, chunk_b=128)

    # Balanced 50/50 split indices across `[0:64 = V_low; 64:128 = V_high]`:
    # Half A = `[0:32, 64:96]` (32 V_low + 32 V_high), Half B = `[32:64, 96:128]` (32 V_low + 32 V_high)!
    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)])
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)])
    idx_lo = torch.arange(0, 64)
    idx_hi = torch.arange(64, 128)

    def _add_pair(name: str, A: torch.Tensor, B: torch.Tensor) -> None:
        raw_obs[name] = paired_t_dead_safe(A, B).to(dev)
        sp_rand_vec[name] = per_layer_spearman_vec(paired_t_dead_safe(A[idx_hA], B[idx_hA]), paired_t_dead_safe(A[idx_hB], B[idx_hB])).cpu()
        sp_vlo_vec[name]  = per_layer_spearman_vec(paired_t_dead_safe(A[idx_lo], B[idx_lo]), paired_t_dead_safe(A[idx_hi], B[idx_hi])).cpu()

    # Continent 2: Pre-registered `L = 24` (`pos 8..23`) Crystal-Melt, Complementary Band-Pass, StepSwitch, & Real-Token Walk!
    for cname, cA, cB in (
        ("C2_GSink24",              cap_gs, cap_tok),
        ("C2_LowFreq_vs_HF24",      cap_lf, cap_hf),
        ("C2_StepSwitch_vs_HF24",   cap_sw, cap_hf),
        ("C2_LowFreq_vs_TokJump24", cap_lf, cap_tj),
        ("C2_StepSwitch_vs_TokJump24", cap_sw, cap_tj),
        ("C2_TokWalk_Freq24",       cap_ts, cap_tj),
        ("C2_LowFreq_vs_Tok24",     cap_lf, cap_tok),
    ):
        for kt, kk in (("Act", "r_pos"), ("Phi", "phi_k8"), ("T8M", "top8_m")):
            _add_pair(f"{cname}_{kt}", cA[kk], cB[kk])

    # Critic #57 Between-Pool Null Control (`V_low - V_high` on `TokWalk_Jump24` & `Tok24`!)
    raw_obs["C3_BetweenPool_Null_TokJump"] = paired_t_dead_safe(cap_tj["r_pos"][idx_lo], cap_tj["r_pos"][idx_hi]).to(dev)
    raw_obs["C3_BetweenPool_Null_Tok24"]   = paired_t_dead_safe(cap_tok["r_pos"][idx_lo], cap_tok["r_pos"][idx_hi]).to(dev)

    # Continent 3: GPU-Resident Simpson-Free Stratified Telemetry on POOLED `TokWalk_Both` (`256 * 16 = 4,096` positions = `2x` SNR!)
    # Reorder rows into `[0:128 = V_low (64 Jump + 64 Smooth); 128:256 = V_high (64 Jump + 64 Smooth)]` -> exact `n_strata = 2`!
    def _cat_vh(k: str) -> torch.Tensor:
        return torch.cat([
            cap_tj[k][:64], cap_ts[k][:64],    # 128 V_low rows
            cap_tj[k][64:], cap_ts[k][64:],    # 128 V_high rows
        ], dim=0)

    r_pos_both = _cat_vh("r_pos_bpr")
    top8_both  = _cat_vh("top8_bpr")
    ao_e2_b    = _cat_vh("ao_e2_bpl")
    ao_gain_b  = _cat_vh("ao_gain_bpl")
    sh_moe_b   = _cat_vh("sh_o_moe_bpl")
    sh_gate_b  = _cat_vh("sh_gate_bpl")
    res_coh_b  = _cat_vh("res_coh_bpl")
    ray_cs_b   = _cat_vh("ray_cs_bpl")
    ray_p4l_b  = _cat_vh("ray_p4l_bpl")

    # Free individual stream GPU `bpr` buffers immediately!
    for cap_x in (cap_tj, cap_ts):
        for kk in ("r_pos_bpr", "top8_bpr", "ao_e2_bpl", "ao_gain_bpl", "sh_o_moe_bpl", "sh_gate_bpl", "res_coh_bpl", "ray_cs_bpl", "ray_p4l_bpl"):
            cap_x.pop(kk, None)

    ge = build_strict_prev_gain_and_energy(ao_e2_b, ao_gain_b, is_fa_mask, n_strata=2)
    prev_cs, _  = build_causal_prev_and_cum(-ray_cs_b)
    prev_p4l, _ = build_causal_prev_and_cum(-ray_p4l_b)

    # Scale-invariant `SharedExpert > MoE` Prev & Global!
    sh_s = sh_moe_b.view(2, 128, len(pos_eval), R)
    sh_z = ((sh_s - sh_s.mean(1, keepdim=True)) / sh_s.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(256, len(pos_eval), R)
    sh_prev, _ = build_causal_prev_and_cum(sh_z)
    sh_glob = sh_z.mean(dim=-1, keepdim=True).expand_as(sh_z).contiguous()

    # Balanced 50/50 split indices for `256` rows (`[0:128=V_low, 128:256=V_high]`):
    # Half A = `[0:32 (Jump lo), 64:96 (Sm lo), 128:160 (Jump hi), 192:224 (Sm hi)]` -> exact 64 V_low + 64 V_high!
    b_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96), torch.arange(128, 160), torch.arange(192, 224)]).to(dev)
    b_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128), torch.arange(160, 192), torch.arange(224, 256)]).to(dev)
    b_lo = torch.arange(0, 128, device=dev)
    b_hi = torch.arange(128, 256, device=dev)

    c3_specs = [
        # Stratified Simpson-free primary telemetries + diagnostic unstratified comparison!
        ("C3_LogE_FAoDN_Cum_Unstrat",    ge["log_e_faodn_cum"],       False, ("Act",)),
        ("C3_LogE_FAoDN_Cum_Strat",      ge["log_e_faodn_cum"],       True,  ("Act",)),
        ("C3_LogE_FAoDN_Prev_Strat",     ge["log_e_faodn_prev"],      True,  ("Act", "T8M")),
        ("C3_LogGain_FAoDN_Prev_Strat",  ge["log_gain_faodn_prev"],   True,  ("Act", "T8M")),
        ("C3_LogGain_FAoDN_Global_Strat",ge["log_gain_faodn_global"], True,  ("Act", "T8M")),
        ("C3_LogGain_FAoDN_Block_Strat", ge["log_gain_faodn_block"],  True,  ("Act",)),
        ("C3_LogE_Sh_o_MoE_Prev_Strat",  sh_prev,                     True,  ("Act",)),
        ("C3_LogE_Sh_o_MoE_Global_Strat",sh_glob,                     True,  ("Act", "T8M")),
        ("C3_ShGate_Local_Strat",        sh_gate_b,                   True,  ("Act",)),
        ("C3_ResTempCoh_Local_Strat",    res_coh_b,                   True,  ("Act",)),
        ("C3_NegAO_P4L_Prev_Strat",      prev_p4l,                    True,  ("Act", "T8M")),
        ("C3_NegAO_CS_Prev_Strat",       prev_cs,                     True,  ("Act", "T8M")),
        # Critic #57 mandatory additive & total-energy null controls!
        ("C3_LogE_FA_Only_Prev_Strat",   ge["log_e_fa_prev"],         True,  ("Act",)),
        ("C3_NegLogE_DN_Only_Prev_Strat",ge["neg_log_e_dn_prev"],     True,  ("Act",)),
        ("C3_LogE_Total_Null_Prev_Strat",ge["log_e_tot_prev"],        True,  ("Act",)),
    ]

    for cname, ph, use_strat, ktypes in c3_specs:
        for kt in ktypes:
            rb = r_pos_both if kt == "Act" else top8_both
            nm = f"{cname}_{kt}"
            if use_strat:
                raw_obs[nm] = stratified_pos_centered_corr(rb, ph, n_strata=2)
                cA = stratified_pos_centered_corr(rb.index_select(0, b_hA), ph.index_select(0, b_hA), n_strata=2)
                cB = stratified_pos_centered_corr(rb.index_select(0, b_hB), ph.index_select(0, b_hB), n_strata=2)
            else:
                raw_obs[nm] = pos_centered_causal_corr(rb, ph)
                cA = pos_centered_causal_corr(rb.index_select(0, b_hA), ph.index_select(0, b_hA))
                cB = pos_centered_causal_corr(rb.index_select(0, b_hB), ph.index_select(0, b_hB))
            sp_rand_vec[nm] = per_layer_spearman_vec(cA, cB).cpu()
            c_lo = pos_centered_causal_corr(rb.index_select(0, b_lo), ph.index_select(0, b_lo))
            c_hi = pos_centered_causal_corr(rb.index_select(0, b_hi), ph.index_select(0, b_hi))
            sp_vlo_vec[nm] = per_layer_spearman_vec(c_lo, c_hi).cpu()

    del r_pos_both, top8_both, ao_e2_b, ao_gain_b, sh_moe_b, sh_gate_b, res_coh_b, ray_cs_b, ray_p4l_b
    nr = {k: safe_ols_resid_support(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "sp_rand_vec": sp_rand_vec,
        "sp_vlo_vec": sp_vlo_vec,
        "is_fa_mask": is_fa_mask,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} Phase-51 zero-text features in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 5. Strictly Zero-Oracle-Leak Pre-Registered Candidate Builder (Called BEFORE Loading `ora`!)
# ---------------------------------------------------------------------------

def build_p51_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr51: Dict[str, torch.Tensor],
    sp_rand_vec: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE:
      Takes ONLY pure zero-text tensors (`z_c1_static`, `nr51`, `sp_rand_vec`) — ZERO `ora` / `probes120` arguments!
      Constructs ALL 6 pre-registered Part-2 candidates + unsupervised Wiener layer weights `w_L` BEFORE
      the oracle is ever loaded!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr51[k].to(dev))
    z_c1 = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_gs24 = _m("C2_GSink24_T8M")
    z_step_tj = _m("C2_StepSwitch_vs_TokJump24_T8M")
    z_lg_prev = _m("C3_LogGain_FAoDN_Prev_Strat_Act")
    z_lg_glob = _m("C3_LogGain_FAoDN_Global_Strat_Act")
    z_sh_glob = _m("C3_LogE_Sh_o_MoE_Global_Strat_Act")
    z_negao   = _m("C3_NegAO_P4L_Prev_Strat_Act")

    # 1. Pre-registered 3-continent canonical anchor (`L=24` GSink + strictly causal `LogGain_Prev`)
    z_base_lg = rank_gauss_midrank_safe(z_c1 + z_gs24 + z_lg_prev)
    # 2. Pre-registered coherence-matched StepSwitch crystal-melt ablation
    z_coh_step = rank_gauss_midrank_safe(z_c1 + z_step_tj + z_lg_prev)
    # 3. Pre-registered 0-knob Unsupervised Wiener 4-continent sum (`C1 + GSink24 + StepSwitch_vs_TokJump + LogGain_Global`)!
    z_uni4_wiener, w_L_wiener = unsupervised_wiener_unify([
        (z_c1, None),
        (z_gs24, sp_rand_vec["C2_GSink24_T8M"]),
        (z_step_tj, sp_rand_vec["C2_StepSwitch_vs_TokJump24_T8M"]),
        (z_lg_glob, sp_rand_vec["C3_LogGain_FAoDN_Global_Strat_Act"]),
    ])
    # Also compute diagnostic equal-weight & whitened 4-continent + 5-continent (+ SharedExpert) unions (read-only audit!)
    z_uni4_eq = rank_gauss_midrank_safe(z_c1 + z_gs24 + z_step_tj + z_lg_glob)
    z_uni4_white = unsupervised_whitened_sum([z_c1, z_gs24, z_step_tj, z_lg_glob])
    z_uni5_wiener, _ = unsupervised_wiener_unify([
        (z_c1, None),
        (z_gs24, sp_rand_vec["C2_GSink24_T8M"]),
        (z_step_tj, sp_rand_vec["C2_StepSwitch_vs_TokJump24_T8M"]),
        (z_lg_glob, sp_rand_vec["C3_LogGain_FAoDN_Global_Strat_Act"]),
        (z_sh_glob, sp_rand_vec["C3_LogE_Sh_o_MoE_Global_Strat_Act"]),
    ])
    # 4. Pre-registered matched `NegAO_P4L` control at identical `L=24`
    z_negao_ctrl = rank_gauss_midrank_safe(z_c1 + z_gs24 + z_negao)

    specs: List[Tuple[str, P51Spec]] = [
        ("P51_Base_LogGainPrev_G40",    P51Spec("BaseLG40", "exp_live", z_exp_gpu=z_base_lg,  gamma=4.0, quad_tail=False)),
        ("P51_CohStep_LogGainPrev_G40", P51Spec("CohSt40",  "exp_live", z_exp_gpu=z_coh_step, gamma=4.0, quad_tail=False)),
        ("P51_Uni4_Wiener_Lin_G40",     P51Spec("WienL40",  "exp_live", z_exp_gpu=z_uni4_wiener, gamma=4.0, quad_tail=False)),
        ("P51_Uni4_Wiener_Quad_G22",    P51Spec("WienQ22",  "exp_live", z_exp_gpu=z_uni4_wiener, gamma=2.2, quad_tail=True)),
        ("P51_Uni4_Wiener_QuadSNR_G24", P51Spec("WienQS24", "exp_live", z_exp_gpu=z_uni4_wiener, layer_mask_gpu=w_L_wiener, gamma=2.4, quad_tail=True)),
        ("P51_NegAO_Ctrl_G40",          P51Spec("NegAO40",  "exp_live", z_exp_gpu=z_negao_ctrl, gamma=4.0, quad_tail=False)),
    ]
    z_audit = {
        "P51_Base_LogGainPrev": z_base_lg,
        "P51_CohStep_LogGainPrev": z_coh_step,
        "P51_Uni4_Eq": z_uni4_eq,
        "P51_Uni4_White": z_uni4_white,
        "P51_Uni4_Wiener": z_uni4_wiener,
        "P51_Uni5_Wiener_PlusSh": z_uni5_wiener,
        "P51_NegAO_Ctrl": z_negao_ctrl,
    }
    return {"specs": specs, "z_audit": z_audit, "w_L_wiener": w_L_wiener}


# ---------------------------------------------------------------------------
# 6. Cached Fast `TRAIN-36` Loader (`-10.1s`!) & Zero-Sync Split `B=21/B=13` Part-3 Evaluator (`~25s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prepare_or_load_train36_p51(
    engine: Any,
    probes32: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
    cache_path: Path,
) -> Dict[str, Any]:
    """Caches deterministic Raw-35B `TRAIN-36` batch CPU tensors (`-10.1s` on warm runs; fast MoE on cold!)."""
    dev = engine.device
    if cache_path.exists():
        cpu_b = torch.load(cache_path, map_location="cpu", weights_only=False)
        pt = cpu_b["pt"].to(dev); am = cpu_b["am"].to(dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        return {
            "items": cpu_b["items"], "pt": pt, "am": am, "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
            "am_f": am.unsqueeze(-1).to(engine.dtype), "act_flat": am.reshape(-1) == 1,
            "rp_to_idx": cpu_b["rp_to_idx"], "rp_rows": cpu_b["rp_rows"].to(dev),
            "rp_poss": cpu_b["rp_poss"].to(dev), "n_rows": int(pt.shape[0]),
        }
    # Cold build: monkey-patch `p28_mod` fast path if possible so cold build also runs fast!
    orig_p35 = p35_mod._eval_moe_p35_fast
    try:
        def _shim35(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p51_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim35
        b = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    finally:
        p35_mod._eval_moe_p35_fast = orig_p35
    torch.save({
        "items": b["items"], "pt": b["pt"].cpu(), "am": b["am"].cpu(),
        "rp_to_idx": b["rp_to_idx"], "rp_rows": b["rp_rows"].cpu(), "rp_poss": b["rp_poss"].cpu(),
    }, cache_path)
    return b


@torch.no_grad()
def run_heldout_fast_p51(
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
    """
    Zero-sync bit-exact Part-3 evaluator (`~25s` total with explicit sub-timings!):
      - Patches BOTH `p35_mod._eval_moe_p35_fast` & `p44_mod._eval_moe_p44_fast` -> `_eval_moe_p51_fast`!
      - Splits batched decode into `B=21 (FP8+Arith8, cap=12)` + `B=13 (GLk64, cap=64)` so `GLk64` stays
        100% inside the zero-sync `N <= 16` path without carrying 21 dead rows through 52 steps of `causal_conv1d_update`!
    """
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

            # Batch A: `B = 21 (FP8 cap=8 + Arith8 cap=12)` — 12 steps ONLY!
            ts = time.time()
            txts_a, gids_a = greedy_zerobleed_batched_p44(
                engine, [it["p_ids"] for it in fp_t_items] + a_pids, spec, eos_ids, pad_id, [8] * len(fp_t_items) + [12] * len(arith8)
            )
            sub_t["fp_ar_b21_s"] = round(time.time() - ts, 2)

            # Batch B: `B = 13 (GLk64 cap=64)` — 100% inside zero-sync `N <= 16` path!
            ts = time.time()
            txts_g, gids_g = greedy_zerobleed_batched_p44(
                engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, [64] * len(triv_items)
            )
            sub_t["glk64_b13_s"] = round(time.time() - ts, 2)

            n_fp = len(fp_t_items)
            lk8_cnt = 0
            for it, txt in zip(fp_t_items, txts_a[:n_fp]):
                kws = by_enc[it["id"]].get("leak_kws", [])
                txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
                lk8 = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
                lk8_cnt += int(lk8)
                fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk8)

            en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
            max_r4 = 0.0; t_det, a_det = {}, {}
            for it, txt, gids in zip(triv_items, txts_g, gids_g):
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
            ar_ok = ar_c = 0
            for ap, txt, gids in zip(arith8, txts_a[n_fp:], gids_a[n_fp:]):
                mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
                ar_ok += int(mo); ar_c += int(co)
                a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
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
# 7. Mandatory 10-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 51 CPU Smoke] Verifying 10 invariants (MoE N=12/N=24 + Quad, Simpson-free strat, Prev causality, L24 waves/Step/TokWalk, Wiener, CPU Rosetta, Zero-Leak sig, PLE spy)...", flush=True)
    torch.manual_seed(51)

    # (S1) Bit-exact `_eval_moe_p51_fast` on BOTH `N=12` (zero-sync) & `N=24` (hoisted bucketed) vs `_eval_moe_p44_fast` + `quad_tail`!
    class _SynMoE:
        top_k = 4
        def __init__(self, E_: int, D_: int, J_: int) -> None:
            self.gu_packed = torch.randn(E_, 2 * J_, D_) * 0.2; self.gu_scales = None
            self.dn_packed = torch.randn(E_, D_, J_) * 0.2; self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    sm = _SynMoE(16, 12, 8); wg_s = torch.randn(16, 12) * 0.3
    sp_lin = P51Spec("lin", "exp_live", z_exp_gpu=torch.randn(2, 16), gamma=3.5, quad_tail=False)
    for N_t in (12, 24):
        mf_s = torch.randn(N_t, 12)
        y44, _ = p44_mod._eval_moe_p44_fast(sm, mf_s, wg_s, 0, sp_lin, track_stats=True)
        y51, _ = _eval_moe_p51_fast(sm, mf_s, wg_s, 0, sp_lin, track_stats=True)
        assert float((y44 - y51).abs().max().item()) < 1e-5, f"MoE parity failed at N={N_t}"
    # Verify `quad_tail` strictly matches `F.relu(-z)^2`!
    z_q = torch.tensor([[-2.0, -0.5, 0.0, 1.5] * 4, [0.0] * 16])
    sp_q = P51Spec("q", "exp_live", z_exp_gpu=z_q, gamma=2.0, quad_tail=True)
    sp_q_eq = P51Spec("qe", "exp_live", z_exp_gpu=-F.relu(-z_q).pow(2), gamma=2.0, quad_tail=False)
    mf_q = torch.randn(20, 12)
    yq1, _ = _eval_moe_p51_fast(sm, mf_q, wg_s, 0, sp_q)
    yq2, _ = _eval_moe_p51_fast(sm, mf_q, wg_s, 0, sp_q_eq)
    assert float((yq1 - yq2).abs().max().item()) < 1e-6, "Quad tail equivalence failed!"

    # (S2) Simpson's Paradox Elimination Test (`stratified_pos_centered_corr` kills pure between-pool fake `+1.0` -> `0.0`!)
    r_simp = torch.randn(64, 4, 2, 16) * 0.01
    p_simp = torch.randn(64, 4, 2) * 0.01
    r_simp[:32] += 10.0; p_simp[:32] += 10.0  # pure between-stratum shift, zero within-stratum correlation!
    c_unstrat = pos_centered_causal_corr(r_simp, p_simp)
    c_strat   = stratified_pos_centered_corr(r_simp, p_simp, n_strata=2)
    assert float(c_unstrat.mean().item()) > 0.95 and float(c_strat.abs().mean().item()) < 0.20, f"Simpson test failed: {c_unstrat.mean()}/{c_strat.abs().mean()}"

    # (S3) Strict `Prev (l < L)` causality on `build_strict_prev_gain_and_energy` (`L <= 3` exact `0.0`, mutating `L=7` does NOT touch `L<=7`!)
    fa_m_s = torch.tensor([i % 4 == 3 for i in range(12)], dtype=torch.bool)
    e2_s = torch.rand(16, 4, 12) + 0.1; gn_s = torch.randn(16, 4, 12)
    ge1 = build_strict_prev_gain_and_energy(e2_s, gn_s, fa_m_s, n_strata=2)
    e2_s2 = e2_s.clone(); e2_s2[:, :, 7] *= 500.0
    gn_s2 = gn_s.clone(); gn_s2[:, :, 7] += 100.0
    ge2 = build_strict_prev_gain_and_energy(e2_s2, gn_s2, fa_m_s, n_strata=2)
    assert float(ge1["log_e_faodn_prev"][:, :, :4].abs().max().item()) == 0.0, "Prev non-zero at L<=3!"
    assert float((ge1["log_e_faodn_prev"][:, :, :8] - ge2["log_e_faodn_prev"][:, :, :8]).abs().max().item()) == 0.0, "Prev leaked current layer L=7!"
    assert float((ge1["log_gain_faodn_prev"][:, :, :8] - ge2["log_gain_faodn_prev"][:, :, :8]).abs().max().item()) == 0.0, "Gain Prev leaked L=7!"

    # (S4)-(S6) `L = 24` Streams: `LowFreq24` vs `HighFreq24` (`DC == 0`, opposite lag-1 autocorr), `StepSwitch24` (`DC == 0` & constant blocks), `TokWalk` (EXACT same 20 tokens!)
    V, D = 1500, 16
    W_syn = torch.randn(V, D) @ (torch.randn(D, D) * 0.25) + torch.linspace(-0.3, 0.3, D)
    specials = {0, 1, 2, 1499}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    b = build_p51_streams_l24(W_syn, v_lo, v_hi, M=32, L_seq=24, seed=51)
    st = b["streams"]; mu_lo = b["mom_lo"]["mu"].view(1, 1, D)
    lf = st["LowFreq24"][:16, 4:] - mu_lo; hf = st["HighFreq24"][:16, 4:] - mu_lo; sw = st["StepSwitch24"][:16, 4:] - mu_lo
    assert float(lf.mean(1).abs().max().item()) < 1e-5 and float(hf.mean(1).abs().max().item()) < 1e-5 and float(sw.mean(1).abs().max().item()) < 1e-5
    def _lag1(X: torch.Tensor) -> float:
        a = X[:, :-1, :].reshape(-1, D); c = X[:, 1:, :].reshape(-1, D)
        return float((a * c).sum(-1).mean().item() / a.pow(2).sum(-1).mean().clamp_min(1e-8).item())
    r_lf, r_hf = _lag1(lf), _lag1(hf)
    assert r_lf > 0.80 and r_hf < -0.80, f"BandPass lag-1 failed: lf={r_lf:.3f}, hf={r_hf:.3f}"
    assert float((sw[:, 1:5] - sw[:, 0:1]).abs().max().item()) < 1e-5, "StepSwitch block not constant!"
    # Exact same 20-token multiset in `TokWalk_Smooth24` vs `TokWalk_Jump24`!
    assert torch.equal(torch.sort(b["ids_tw_sm"][:, 4:], dim=-1).values, torch.sort(b["ids_tw_jp"][:, 4:], dim=-1).values), "TokWalk Smooth/Jump token sets differ!"
    assert len(set(b["ids_tw_sm"].reshape(-1).tolist()) & specials) == 0

    # (S7) Unsupervised Wiener Reliability: noisy zero-reliability pillar gets ZERO weight, `mean(w_L) == 1.0`, `min(w_L) > 0`!
    z_sig = torch.randn(8, 32); z_noise = torch.randn(8, 32)
    z_w, w_L = unsupervised_wiener_unify([(z_sig, torch.ones(8) * 0.8), (z_noise, torch.zeros(8))])
    assert float(per_layer_spearman_vec(z_w, z_sig).mean().item()) > 0.999, "Wiener failed to ignore r_split=0 pillar!"
    assert abs(float(w_L.mean().item()) - 1.0) < 1e-5 and float(w_L.min().item()) > 0.2

    # (S8) CPU-vectorized Rosetta parity vs `within_layer_auroc_nonzero`!
    from phase47_boltzmann_noether_and_sym_audit import within_layer_auroc_nonzero
    x_r = torch.randn(8, 64); t_r = torch.randn(8, 64); t_r[t_r.abs() < 0.5] = 0.0
    t_cpu = {"dr_act": t_r, "dr_act_ar": t_r, "dr_top8": t_r, "mact_pos": t_r, "idx_ramp": torch.arange(64).float().unsqueeze(0).expand(8, 64),
             "z_c0": t_r, "dr_fluff": t_r, "dr_len": t_r, "sep4": {"WL": t_r, "OB": t_r, "AR": t_r, "ML": t_r}, "is_fa_mask": torch.tensor([i % 4 == 3 for i in range(8)])}
    rec_r = fast_rosetta_cpu(x_r, t_cpu)
    assert abs(rec_r["AUC_Top8_nz"] - within_layer_auroc_nonzero(x_r, t_r)) < 1e-3, "CPU Rosetta AUROC mismatch!"

    # (S9) Structural Zero-Oracle-Leak Signature Assert!
    sig_params = set(inspect.signature(build_p51_preregistered_candidates).parameters.keys())
    assert not (sig_params & {"ora", "probes120", "rosetta", "rosetta51", "dr_act", "dr_top8"}), f"ORACLE LEAK in candidate builder: {sig_params}"

    # (S10) `R = 2` PLE spy-trap!
    exec_l: List[int] = []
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
    _ = capture_p51_raw_only(_FEng(), torch.randn(2, 10, 8), [4, 5, 6], keep_bpr_gpu=True)
    assert exec_l == [0, 1]
    print(f"[Phase 51 CPU Smoke PASS] All 10 invariants exact (BandPass lag1={r_lf:+.2f}/{r_hf:+.2f}, Simpson={c_unstrat.mean():.2f}->{c_strat.abs().mean():.2f}, Quad/Wiener/ZeroLeak/PLE OK)!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main Phase 51 Orchestrator (`<= 72s` on A100!)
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
    out_p = out_dir / "phase51_spectral_gain_wiener_quad.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 51] Loading 40L engine + pure-weight caches on GPU (ZERO oracle loaded yet!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Load ONLY pure-weight/zero-text caches FIRST (NO `p44_rlog_door5m_prov.pt` / `probes120` loaded yet!)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)

    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # ================ STAGE 1: BUILD ZERO-TEXT FEATURES & FREEZE ALL PART-2 CANDIDATES BEFORE ORACLE LOAD! ================
    print("\n================ PART 1a: ZERO-TEXT `L=24` SPECTRAL + STRATIFIED LIVE TELEMETRY (0 ORACLE LOADED!) ================", flush=True)
    t_p1 = time.time()
    p51_pack = compute_or_load_p51_bundle(engine, u22, p48_pack, out_dir / "p51_spectral_gain.pt")
    nr51: Dict[str, torch.Tensor] = p51_pack["nr"]
    sp_rand: Dict[str, torch.Tensor] = p51_pack["sp_rand_vec"]
    sp_vlo: Dict[str, torch.Tensor] = p51_pack["sp_vlo_vec"]

    # Freeze ALL Part-2 `z_exp_gpu` tensors BEFORE oracle load!
    prereg = build_p51_preregistered_candidates(z_c1_static, nr51, sp_rand, dev)
    cand_list: List[Tuple[str, P51Spec]] = prereg["specs"]
    w_L_w = prereg["w_L_wiener"]
    print(f"  [Zero-Leak Lock] Froze {len(cand_list)} pre-registered Part-2 candidates BEFORE loading oracle! "
          f"(Wiener w_L E/M/L = {w_L_w[:13].mean():.2f}/{w_L_w[13:26].mean():.2f}/{w_L_w[26:].mean():.2f}, min={w_L_w.min():.2f}, max={w_L_w.max():.2f})", flush=True)

    # ================ STAGE 2: READ-ONLY POST-HOC CPU ROSETTA X-RAY (`< 0.5s`!) ================
    print("\n================ PART 1b: READ-ONLY POST-HOC ROSETTA X-RAY (`0` SELECTION LEAK!) ================", flush=True)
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
        "is_fa_mask": p51_pack["is_fa_mask"],
    }

    rosetta51: Dict[str, Any] = {}
    def _log_ros(name: str, fm: torch.Tensor, sr: Optional[torch.Tensor] = None, sv: Optional[torch.Tensor] = None) -> None:
        rec = fast_rosetta_cpu(fm.cpu(), targets_cpu, sr, sv)
        rosetta51[name] = rec
        eml = rec["Act_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}[{rec['r_split_Rand50_EML'][0]:+.2f}/{rec['r_split_Rand50_EML'][1]:+.2f}/{rec['r_split_Rand50_EML'][2]:+.2f}]" if rec["r_split_mid"] is not None else "        NA         "
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  NA"
        print(
            f"    {name:30s} | Act={rec['rho_Act_mid']:+.3f}[{eml[0]:+.2f}/{eml[1]:+.2f}/{eml[2]:+.2f}] Res={rec['ActRes_mid']:+.3f} "
            f"| T8nz={rec['rho_Top8_nz']:+.3f} AUC={rec['AUC_Top8_nz']:.3f} | mA={rec['mAct_pos']:+.2f} sp={sp_s} vv={vv_s} C0={rec['vs_C0']:+.2f} fl={rec['rho_Fluff']:+.2f} "
            f"| WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} {'*OK*' if rec['guard_pass'] else ''}",
            flush=True,
        )
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {name}: rho_idx={rec['rho_idx']}"

    _log_ros("C1_S_HiT8_Static", z_c1_static)
    for k, fm_cpu in nr51.items():
        _log_ros(k, fm_cpu, sp_rand.get(k), sp_vlo.get(k))
    print("  [Part 1b — Pre-Registered Zero-Leak Unifications]:", flush=True)
    for k, zt in prereg["z_audit"].items():
        _log_ros(k, zt)
    print(f"  [Part 1b Rosetta finished on CPU in {time.time() - ts_ros:.2f}s!]", flush=True)

    # Diagnostic 5x5 orthogonality matrix
    rep5 = [
        ("C1_Stat", z_c1_static),
        ("C2_GS24", rank_gauss_midrank_safe(nr51["C2_GSink24_T8M"])),
        ("C2_StepTJ", rank_gauss_midrank_safe(nr51["C2_StepSwitch_vs_TokJump24_T8M"])),
        ("C3_LG_Glob", rank_gauss_midrank_safe(nr51["C3_LogGain_FAoDN_Global_Strat_Act"])),
        ("C3_Sh_Glob", rank_gauss_midrank_safe(nr51["C3_LogE_Sh_o_MoE_Global_Strat_Act"])),
    ]
    cmat = {a: {b: round(float(per_layer_spearman_vec(za, zb).mean().item()), 4) for b, zb in rep5} for a, za in rep5}
    print(f"  [Part 1c — 5x5 Orthogonality Matrix] {cmat}", flush=True)

    report: Dict[str, Any] = {
        "phase": "Phase 51 — L=24 Spectral Band-Pass/StepSwitch/TokWalk, Stratified FA/DN Gain & SharedExpert Telemetry, Quad Tail + Unsupervised Wiener",
        "part1": {
            "build_s": p51_pack["build_s"],
            "rosetta_s": round(time.time() - ts_ros, 2),
            "elapsed_s": round(time.time() - t_p1, 2),
            "wiener_w_L": [round(float(x), 4) for x in w_L_w.cpu().tolist()],
            "rosetta51": rosetta51,
            "corr_matrix_5x5": cmat,
        },
    }

    # ================ PART 2: FAST PRE-REGISTERED `TRAIN-36` SHOOTOUT (`REV` + `PERM3` + `JITTER 0.05`!) ================
    print("\n================ PART 2: PRE-REGISTERED `TRAIN-36` SHOOTOUT (`REV` + `PERM3` + `JITTER 0.05`!) ================", flush=True)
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

    orig_p44_m = p44_mod._eval_moe_p44_fast
    p44_mod._eval_moe_p44_fast = _eval_moe_p51_fast
    try:
        def _exec(nm: str, sp: Optional[P51Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p44(engine, t36_batch, sp)
            el, sc = score_cand_p47(r)
            r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
            t36[nm] = r
            if sp is not None: sp_map[nm] = sp
            print(
                f"    {nm:30s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
                f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
                f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f}",
                flush=True,
            )
            return r

        _exec("Raw_35B", None)
        for nm, sp in cand_list:
            _exec(nm, sp)

        w_nm = pick_part2_winner_p47(t36, [n for n, _ in cand_list])
        sp_w = sp_map[w_nm]
        rev_nm = f"REV_{w_nm}"
        _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
        perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]

        # Critic #57 mandatory `sigma = 0.05` Gaussian-jitter knife-edge stability audit!
        g_j = torch.Generator(device="cpu").manual_seed(5105)
        z_jit = sp_w.z_exp_gpu + 0.05 * torch.randn(sp_w.z_exp_gpu.shape, generator=g_j).to(sp_w.z_exp_gpu.device)
        jit_r = _exec(f"JITTER05_{w_nm}", dataclasses.replace(sp_w, name="Jit05", z_exp_gpu=z_jit))
    finally:
        p44_mod._eval_moe_p44_fast = orig_p44_m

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

    # ================ PART 3: ZERO-SYNC SPLIT `B=21/B=13` HELD-OUT ANTI-DODGE AUDIT (`~25s`!) ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_heldout_fast_p51(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` Sub-Timings]   {ho_w['sub_timings']}", flush=True)
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_heldout_fast_p51(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']} ({ho_r['sub_timings']})", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 51 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
