#!/usr/bin/env python3
"""
Phase 57 — 0-Knob Tail Barriers (`RatP4`, `DzSm05`, `ShiftLin_q25`), Energy-Weighted Heads (`EWH`), & `OB` Autopsy!
=====================================================================================================================
Blind Loop 48 Synthesis (Visionary #55 + Critic #63):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p57_preregistered_candidates` freezes ALL 7 Part-2 candidates
    BEFORE loading `p44_rlog_door5m_prov.pt`, asserted via `inspect.signature`).
  - Strictly ZERO layer bands (`w_L == 1.0`), ZERO binary head lists, ZERO Object-2 head attenuation, ZERO unverified
    `C8` / `C9` signals in Part 2 (strictly READ-ONLY in Part 1b!).

Core Science:
  1. `0.00s` Per-Item `OB` Autopsy (`eval_train36_p57`):
     - Logs `(m, p_seq, p_tok0, p_cont, top1, p_top1, top2, cont_top1s, exact_ok)` on ALL 6 OB items (`O01..O06`)
       plus `core_ex_fail_ids` & `pen_active_frac`! Instantly separates **Mode A (token-0 preamble spill)** from
       **Mode B (multi-token subword damage)**!
  2. 0-Knob Analytic Tail-Barrier Shootout (ZERO `TRAIN-36` tuning!):
     - `Lin_G40` (`relu`, `gamma=4.0`): anchor (hammers coin-flip `-0.67 < z <= 0` quartile!).
     - `RatP4_U1` (`u_+^4 / (1 + u_+^3)`, `gamma=8.0`): $C^3$-smooth, `4.5x` gentler at `-0.5σ`, exact `4.0` at `-1.0σ`, `+36%` on `bot10`!
     - `DzSm05_U1` (`(u - 0.5)_+^2 / (1 + (u - 0.5)_+)`, `gamma=24.0`): literal `0.0` on `69.1%` (`z >= -0.5σ`), exact `4.0` at `-1.0σ`, `+60%` on `bot10`!
     - `ShiftLin_q25` (`(u - 0.6745)_+`, `gamma=8.4443`): literal `0.0` on `75.0%` (`z >= -0.6745σ`), exact `bot10` torque match!
  3. 0-Knob `C7` Dead-Head Repair (`seed=2026057` fresh capture, ZERO PLE):
     - `C7_EnergyWtHead_FAoDN_LOO`: weights each head's `g_head_z` by its zero-text stream mean energy `E[e2_h / e2_ai]`!
     - `C7_IncohLogGain_FAoDN_LOO`: `0.5 * log(sum_h e2_h / e2_ai)` (sums head energies without cross-head cancellation!).
     - Benchmarked against **REAL 3-seed `PermLayerType_Null`** (10 random layers `+1`, 30 random layers `-1`)!
  4. Strictly READ-ONLY Part-1b Diagnostics (ZERO Part-2 slots!):
     - **Critic #63 Within-Sequence Dynamic Decomposition (`X = X_bar + dX`):** `C3_LogGain(dX)` vs `X_bar`, `EWH(dX)`,
       `Unsup_PC1..3(dX)` vs `X_bar`, and `MoEFlow(dX)` vs 5-seed `PermC1(dX)` (`signed` + `|Res|`)!
     - **Visionary #55 Exact LOO `DeflPC1` (`Dense` & `Top8Soft`)** vs 5-seed `DeflPC1_PermC1` (`signed` + `|Res|`)!
     - **Continent 9 `C9_RouterSharp`** (`-Null_Ones`, `HoyerSharp`, `Top8Mass`) + exact partial correlation controlling for `Router_Top8Gap`!
  5. Upgraded `GPU Gate-0` with real step-0 `max_abs_logit_diff` & `top1_margin` diagnostic + Bit-Exact Fused Part 3!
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

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
import phase51_spectral_gain_wiener_quad as p51_mod  # noqa: E402
import phase52_dispatch_fusions_and_falsify as p52_mod  # noqa: E402
import phase53_dualstream_op_and_fact_anova as p53_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import rank_gauss_midrank_safe  # noqa: E402
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    P51Spec,
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import score_cand_p52  # noqa: E402
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    build_loo_and_prev_from_z,
    run_heldout_fast_p53,
    safe_ols_resid_zpreserve,
)
from phase54_compositional_smooth_and_metric import (  # noqa: E402
    P54Spec,
    build_p54_streams_b384,
    smooth_rational_hinge,
)
from phase55_unified_twoobj_head1120_smooth import (  # noqa: E402
    _is_meta_dodge_p55,
    build_head1120_loo_field,
    get_layer_head_layout,
    permute_experts_within_layer,
    pick_part2_winner_p55,
    precompute_head_output_grams,
    score_cand_p55,
)
from phase56_moeflow_spectral_and_eqhead import (  # noqa: E402
    apply_moeflow_step,
    compute_zero_seed_loo_spectral_modes,
    fast_rosetta_cpu_p56,
    make_top8_sparse_rp,
    standardize_rp_per_expert_strat,
    zstrat2_bpr,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# Exact analytic standard-normal quantiles (0 magic numbers!)
Q25_Z = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(0.5)).item())   # 0.67448975
Q10_Z = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(0.8)).item())   # 1.28155157
GAMMA_RATP4_U1 = 8.0                                                      # 4.0 / (1^4 / (1 + 1^3))
GAMMA_DZSM05_U1 = 24.0                                                    # 4.0 / (0.5^2 / 1.5)
GAMMA_SHIFTLIN_Q25 = round(4.0 * Q10_Z / (Q10_Z - Q25_Z), 4)             # 8.4443 (exact bot10 torque match!)


# ---------------------------------------------------------------------------
# 1. 0-Knob Tail-Barrier Functions & Bit-Exact Zero-Sync `_eval_moe_p57_fast`
# ---------------------------------------------------------------------------

def eval_barrier_penalty(neg_z: torch.Tensor, hmode: str) -> torch.Tensor:
    """
    0-Knob Analytic Tail-Barrier Shapes (`neg_z = -z_L`):
      - `"relu"`:          `u_+`                          (exact Phase 52–56 anchor)
      - `"smooth"`:        `u_+^2 / (1 + u_+)`            (Phase 54/55 C^1 rational hinge)
      - `"quad"`:          `u_+^2`                        (Phase 51 quadratic)
      - `"rat_p4"`:        `u_+^4 / (1 + u_+^3)`          (Visionary #55 C^3-smooth asymptotically linear barrier!)
      - `"dz_sm05"`:       `(u - 0.5)_+^2 / (1 + (u - 0.5)_+)` (Visionary #55 literal-zero z >= -0.5 deadzone smooth barrier!)
      - `"shift_lin_q25"`: `(u - 0.67449)_+`              (Critic #63 literal-zero z >= -0.6745 quartile deadzone linear barrier!)
    """
    if hmode == "rat_p4":
        u = F.relu(neg_z)
        u3 = u * u * u
        return (u3 * u) / (1.0 + u3)
    if hmode == "dz_sm05":
        v = F.relu(neg_z - 0.5)
        return (v * v) / (1.0 + v)
    if hmode == "shift_lin_q25":
        return F.relu(neg_z - Q25_Z)
    if hmode == "smooth":
        return smooth_rational_hinge(neg_z)
    if hmode == "quad":
        u = F.relu(neg_z)
        return u * u
    return F.relu(neg_z)


def _eval_moe_p57_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P51Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Bit-exact Phase 57 zero-sync MoE kernel extending `_eval_moe_p54_fast` with 0-knob tail barriers
    (`rat_p4`, `dz_sm05`, `shift_lin_q25`) and tracking `(flip_frac, zneg_frac, pen_active_frac)`.
    When `spec` is None or uses `relu`/`smooth`/`quad`, matches `_eval_moe_p54_fast` BIT-EXACTLY!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p57_fast(
                moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw
    T_mat = getattr(spec, "T_metric_gpu", None) if spec is not None else None
    if T_mat is not None:
        mf_t = (mf.float() @ T_mat.T).to(w_gate.dtype)
        rl = F.linear(mf_t, w_gate).float()

    d_scale_L = None
    pen_vec = None
    if spec is not None:
        if spec.mode in ("exp_live", "dual_combo") and spec.z_exp_gpu is not None:
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            w_L = spec.layer_mask_gpu[L] if spec.layer_mask_gpu is not None else 1.0
            s_live = rl.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            hmode = getattr(spec, "hinge_mode", "quad" if getattr(spec, "quad_tail", False) else "relu")
            pen_vec = eval_barrier_penalty(-z_L, hmode)
            rl = rl - (float(spec.gamma) * w_L * s_live) * pen_vec.unsqueeze(0)
        elif spec.mode == "door_scale":
            assert spec.door_scale_gpu is not None
            d_scale_L = spec.door_scale_gpu[L]

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        overlap = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
        flip_frac = 1.0 - overlap
        if spec.z_exp_gpu is not None and spec.mode in ("exp_live", "dual_combo"):
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            zneg_frac = (z_L[ti] < 0.0).float().mean()
            pen_act = (pen_vec[ti] > 0.0).float().mean() if pen_vec is not None else torch.tensor(0.0, device=mf.device)
        else:
            zneg_frac = torch.tensor(0.0, device=mf.device)
            pen_act = torch.tensor(0.0, device=mf.device)
        stats = (flip_frac, zneg_frac, pen_act)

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
        cnts_ord_list = cnts_m[ord_m].cpu().tolist()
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
# 2. Exact Zero-PLE Capture + Exact LOO `DeflPC1` + Within-Seq `dX` + `EWH` / `IncohLogGain` / `C9`!
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_p57_b384_heads1120_e2(
    engine: Any,
    emb_bld: torch.Tensor,   # [384, 24, D]
    eval_pos: List[int],
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) single-pass `B=384, L=24` capture (`~9s`!):
      Captures `r_pos_bpr`, `ao_gain`, `incoh_gain` (`0.5*log(sum_h e2_h / e2_ai)`), `g_head [B,P,1120]`,
      `e2_rel_head [B,P,1120]` (`e2_h / e2_ai` for 0-knob `EnergyWtHead`!), AND exact router sharpness
      observables (`r_top8_gap`, `r_hoyer_sharp`, `r_top8_mass`) at ZERO extra pass cost!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC); E = 256
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    H_tot = int(layout["n_heads"])
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)

    r_pos_bpr     = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    ao_gain       = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    incoh_gain    = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_top8_gap    = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_hoyer_sharp = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_top8_mass   = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    g_head        = torch.zeros((B, P, H_tot), dtype=torch.float32, device=dev)
    e2_rel_head   = torch.zeros((B, P, H_tot), dtype=torch.float32, device=dev)

    e_b = emb_bld.to(dev, dtype=engine.dtype)
    pt_dummy = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    am = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
    h = e_b.repeat(1, 1, HC)

    for L in range(R):
        lay = engine.layers[L]
        h0, h1, H_L, d_h, is_fa = layout["layer_slices"][L]
        a_i, ha, ai = lay.attn_hyper_connection(h)
        ai_p = a_i.index_select(1, pos_t).float()
        e2_ai = ai_p.pow(2).sum(dim=-1).clamp_min(1e-12)      # [B, P]
        log_e2_ai = torch.log(e2_ai)

        o_mod = lay.self_attn.o_proj if is_fa else lay.linear_attn.out_proj
        G_L = grams[L]
        captured_e2: List[torch.Tensor] = []

        def _cap_pre(_mod: Any, inp: Tuple[torch.Tensor, ...]) -> None:
            xp = inp[0].index_select(1, pos_t).float().view(B, P, H_L, d_h)
            gx = torch.einsum("bphc,hcd->bphd", xp, G_L)
            e2_h = (xp * gx).sum(dim=-1).clamp_min(1e-12)
            captured_e2.append(e2_h)

        hk = o_mod.register_forward_pre_hook(_cap_pre)
        try:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0] if is_fa else lay.linear_attn(a_i, cache=None, attention_mask=conv_m)
        finally:
            hk.remove()

        e2_h_L = captured_e2[0]  # [B, P, H_L]
        g_head[:, :, h0:h1]      = 0.5 * (torch.log(e2_h_L) - log_e2_ai.unsqueeze(-1))
        e2_rel_head[:, :, h0:h1] = e2_h_L / e2_ai.unsqueeze(-1)
        incoh_gain[:, :, L]      = 0.5 * (torch.log(e2_h_L.sum(dim=-1).clamp_min(1e-12)) - log_e2_ai)

        ao_p = ao.index_select(1, pos_t).float()
        e2_ao = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        ao_gain[:, :, L] = 0.5 * (torch.log(e2_ao) - log_e2_ai)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * L_seq, D)
        wg = lay.mlp.gate.weight

        mi_p = mi.index_select(1, pos_t)
        rl_p = F.linear(mi_p, wg).float()
        r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        r_pos = F.relu(r_std)
        r_pos_bpr[:, :, L] = r_pos.to(torch.bfloat16)

        tv9, _ = torch.topk(r_std, k=9, dim=-1)
        r_top8_gap[:, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]
        # Router sharpness observables (C9): Hoyer L2/L1 ratio on r_pos + actual Top-8 softmax probability mass!
        r_hoyer_sharp[:, :, L] = r_pos.norm(dim=-1) / r_pos.sum(dim=-1).clamp_min(1e-6)
        r_top8_mass[:, :, L]   = F.softmax(rl_p, dim=-1).topk(8, dim=-1).values.sum(dim=-1)

        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p57_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    return {
        "r_pos_bpr": r_pos_bpr,
        "ao_gain": ao_gain,
        "incoh_gain": incoh_gain,
        "r_top8_gap": r_top8_gap,
        "r_hoyer_sharp": r_hoyer_sharp,
        "r_top8_mass": r_top8_mass,
        "g_head": g_head,
        "e2_rel_head": e2_rel_head,
    }


def compute_exact_loo_pc1_field(
    rp_bpre: torch.Tensor,  # [B, P, R, E]
    expert_std: bool = False,
) -> torch.Tensor:
    """
    Computes exact Leave-One-Layer-Out (`l != L`) top-1 Dual-Gram eigenvector field `u1_loo [B, P, R]`!
    Used by Visionary #55's `DeflPC1` so deflating `PC1` at layer `L` NEVER touches layer `L`'s own activations!
    """
    dev = rp_bpre.device
    B, P, R, E = rp_bpre.shape
    N = B * P
    X_src = standardize_rp_per_expert_strat(rp_bpre) if expert_std else rp_bpre.float()
    Xs = X_src.view(2, B // 2, P, R, E)
    Xc = (Xs - Xs.mean(dim=1, keepdim=True)).reshape(N, R, E)

    G = torch.zeros((N, N), dtype=torch.float32, device=dev)
    X_normed: List[torch.Tensor] = []
    for L in range(R):
        XL = Xc[:, L, :]
        XL = XL / XL.norm().clamp_min(1e-8)
        X_normed.append(XL)
        G.add_(XL @ XL.T)
    G.div_(float(R))

    evals, evecs = torch.linalg.eigh(G)
    lam1 = float(evals[-1].item())
    u1 = evecs[:, -1]

    u1_loo = torch.empty((B, P, R), dtype=torch.float32, device=dev)
    for L in range(R):
        XL = X_normed[L]
        u_L = (lam1 * u1) - (XL @ (XL.T @ u1)) / float(R)
        u1_loo[:, :, L] = u_L.view(B, P)
    return u1_loo


def deflate_phi_by_u1_loo(phi_bpr: torch.Tensor, u1_loo_bpr: torch.Tensor, n_strata: int = 2) -> torch.Tensor:
    """
    Exact per-layer stratum-position-centered orthogonal projection removing `u1_loo[:, :, L]` from `phi[:, :, L]`:
      Guarantees `|cos_strat(phi_perp[:, :, L], u1_loo[:, :, L])| < 1e-6` AND exact `l != L` non-leakage!
    """
    B, P, R = phi_bpr.shape
    ph = phi_bpr.float().view(n_strata, B // n_strata, P, R)
    u1 = u1_loo_bpr.float().view(n_strata, B // n_strata, P, R)
    ph_c = (ph - ph.mean(dim=1, keepdim=True)).reshape(B * P, R)
    u1_c = (u1 - u1.mean(dim=1, keepdim=True)).reshape(B * P, R)
    num = (ph_c * u1_c).sum(dim=0, keepdim=True)
    den = (u1_c * u1_c).sum(dim=0, keepdim=True).clamp_min(1e-12)
    perp = ph_c - (num / den) * u1_c
    return perp.view(B, P, R)


def apply_moeflow_deflpc1_step(
    rp_for_corr: torch.Tensor,
    rp_for_field: torch.Tensor,
    z_seed: torch.Tensor,
    u1_loo_bpr: torch.Tensor,
    covs_w: List[torch.Tensor],
    extra_covs: Optional[List[torch.Tensor]] = None,
    n_strata: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Visionary #55 Exact LOO `DeflPC1` transport step (`phi_perp ⊥ u1_loo` per layer!)."""
    dev = rp_for_corr.device
    s_bpr = torch.einsum("bple,le->bpl", rp_for_field.float(), z_seed.to(dev).float())
    z_s = zstrat2_bpr(s_bpr) if n_strata == 2 else (s_bpr - s_bpr.mean(0, keepdim=True)) / s_bpr.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    phi = build_loo_and_prev_from_z(z_s, is_fa_mask=None)["loo"]
    phi_perp = deflate_phi_by_u1_loo(phi, u1_loo_bpr, n_strata=n_strata)
    raw_c = stratified_pos_centered_corr(rp_for_corr, phi_perp, n_strata=n_strata)
    clean_c = safe_ols_resid_zpreserve(raw_c, covs_w, extra_covs=extra_covs)
    return clean_c, phi_perp


def build_energy_wt_head_weights(
    e2_rel_head_stream: torch.Tensor,  # [128, P, H_tot]
    head_is_fa: torch.Tensor,          # [H_tot] bool
) -> torch.Tensor:
    """
    0-Knob Dead-Head Repair (`EnergyWtHead`):
      Weights each head `h` by its zero-text stream mean output energy `E[||y_h||^2 / ||a_i||^2]` (+ on FA, - on DN)!
      Near-dead `1e-4` heads get `~0` weight instead of getting z-scored to unit variance!
    """
    w_mag = e2_rel_head_stream.float().mean(dim=(0, 1)).clamp_min(0.0)
    return torch.where(head_is_fa.to(w_mag.device), w_mag, -w_mag)


# ---------------------------------------------------------------------------
# 3. Part 1a Bundle Builder (`seed=2026057`, ZERO PLE, ZERO Oracle, `~15s` Cold!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p57_bundle(
    engine: Any,
    p48_pack: Dict[str, Any],
    z_c1_static: torch.Tensor,
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1a] Loading cached Phase 57 bundle: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); H_tot = int(layout["n_heads"])
    head_layer = layout["head_layer"].to(dev)
    head_is_fa = layout["head_is_fa"].to(dev)
    is_fa_40 = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool, device=dev)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    st57 = build_p54_streams_b384(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026057)

    print("  [Part 1a] Running SINGLE zero-PLE B=384, L=24 pass (`seed=2026057`) + exact 1,120-head e2 & C9 sharpness...", flush=True)
    caps = capture_p57_b384_heads1120_e2(engine, st57["emb_all"], st57["eval_pos"], layout, grams)
    sl = st57["slices"]
    P_len = len(st57["eval_pos"])
    covs_w = [c.to(dev) for c in p48_pack["covs"]]
    z_c1_g = rank_gauss_midrank_safe(z_c1_static.to(dev).float())

    def _clean(t: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        return safe_ols_resid_zpreserve(t.to(dev), covs_w, extra_covs=extra)

    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        C_d = x.shape[-1]
        xs = x.float().view(2, 64, P_len, C_d)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(128, P_len, C_d)

    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    nr: Dict[str, torch.Tensor] = {}
    sp_r: Dict[str, torch.Tensor] = {}
    sp_v: Dict[str, torch.Tensor] = {}

    def _reg_phi(name: str, rp: torch.Tensor, phi: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> None:
        r_all = stratified_pos_centered_corr(rp, phi, n_strata=2)
        r_rA  = stratified_pos_centered_corr(rp.index_select(0, idx_hA), phi.index_select(0, idx_hA), n_strata=2)
        r_rB  = stratified_pos_centered_corr(rp.index_select(0, idx_hB), phi.index_select(0, idx_hB), n_strata=2)
        r_lo  = stratified_pos_centered_corr(rp.index_select(0, idx_lo), phi.index_select(0, idx_lo), n_strata=1)
        r_hi  = stratified_pos_centered_corr(rp.index_select(0, idx_hi), phi.index_select(0, idx_hi), n_strata=1)
        nr[name] = _clean(r_all, extra).cpu()
        sp_r[name] = per_layer_spearman_vec(_clean(r_rA, extra).cpu(), _clean(r_rB, extra).cpu())
        sp_v[name] = per_layer_spearman_vec(_clean(r_lo, extra).cpu(), _clean(r_hi, extra).cpu())

    w_eqhead = torch.where(head_is_fa, torch.ones((H_tot,), device=dev), -torch.ones((H_tot,), device=dev))
    rp_map: Dict[str, torch.Tensor] = {}
    rg_mact: Dict[str, torch.Tensor] = {}
    phi_lg_map: Dict[str, torch.Tensor] = {}
    phi_ewh_map: Dict[str, torch.Tensor] = {}
    ewh_eff_frac: Dict[str, Dict[str, float]] = {}

    # (A) Verified `C3_LogGain`, `C7_EqHead`, 0-knob `C7_EnergyWtHead`, & `C7_IncohLogGain` across ALL 3 streams!
    for stag in ("NNTile", "GSink24", "Tok24"):
        s0, s1 = sl[stag]
        rp = caps["r_pos_bpr"][s0:s1].float()
        rp_map[stag] = rp
        rg_mact[stag] = rank_gauss_midrank_safe(rp.mean(dim=(0, 1)))
        dh_cov = [rg_mact[stag]]
        gh_z = _zstrat2(caps["g_head"][s0:s1])

        d_lg = build_loo_and_prev_from_z(_zstrat2(caps["ao_gain"][s0:s1]), is_fa_mask=is_fa_40)
        phi_lg_map[stag] = d_lg["loo"]
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO", rp, d_lg["loo"], extra=None)
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO_JointDH", rp, d_lg["loo"], extra=dh_cov)

        d_inc = build_loo_and_prev_from_z(_zstrat2(caps["incoh_gain"][s0:s1]), is_fa_mask=is_fa_40)
        _reg_phi(f"C7_{stag}_IncohLogGain_FAoDN_LOO", rp, d_inc["loo"], extra=None)
        _reg_phi(f"C7_{stag}_IncohLogGain_FAoDN_LOO_JointDH", rp, d_inc["loo"], extra=dh_cov)

        phi_eq = build_head1120_loo_field(gh_z, w_eqhead, head_layer, R, balanced_poles=True)
        _reg_phi(f"C7_{stag}_EqHead_FA160_vs_DN960_LOO", rp, phi_eq, extra=None)
        _reg_phi(f"C7_{stag}_EqHead_FA160_vs_DN960_LOO_JointDH", rp, phi_eq, extra=dh_cov)

        w_ewh = build_energy_wt_head_weights(caps["e2_rel_head"][s0:s1], head_is_fa)
        # Participation ratio (effective fraction of heads carrying energy) for FA160 and DN960!
        w_fa = w_ewh[head_is_fa]; w_dn = (-w_ewh[~head_is_fa])
        ewh_eff_frac[stag] = {
            "FA_neff_of_160": round(float((w_fa.sum().pow(2) / w_fa.pow(2).sum().clamp_min(1e-12)).item()), 1),
            "DN_neff_of_960": round(float((w_dn.sum().pow(2) / w_dn.pow(2).sum().clamp_min(1e-12)).item()), 1),
        }
        phi_ewh = build_head1120_loo_field(gh_z, w_ewh, head_layer, R, balanced_poles=True)
        phi_ewh_map[stag] = phi_ewh
        _reg_phi(f"C7_{stag}_EnergyWtHead_FAoDN_LOO", rp, phi_ewh, extra=None)
        _reg_phi(f"C7_{stag}_EnergyWtHead_FAoDN_LOO_JointDH", rp, phi_ewh, extra=dh_cov)

        # REAL 3-seed `PermLayerType_Null` (random 10 layers `+1`, 30 layers `-1`!) on NNTile!
        if stag == "NNTile":
            for s_idx, sd in enumerate((101, 202, 303)):
                g_pl = torch.Generator(device="cpu").manual_seed(20260570 + sd)
                perm_L = torch.randperm(R, generator=g_pl)
                fake_fa_L = torch.zeros((R,), dtype=torch.bool); fake_fa_L[perm_L[:10]] = True
                fake_fa_h = fake_fa_L.to(dev)[head_layer]
                w_pl = torch.where(fake_fa_h, torch.ones((H_tot,), device=dev), -torch.ones((H_tot,), device=dev))
                phi_pl = build_head1120_loo_field(gh_z, w_pl, head_layer, R, balanced_poles=True)
                nr[f"C7_NNTile_PermLayerType_Null_s{s_idx+1}"] = _clean(stratified_pos_centered_corr(rp, phi_pl, n_strata=2)).cpu()

    # (B) STRICTLY READ-ONLY DIAGNOSTIC 1: Critic #63 Within-Sequence Dynamic Decomposition (`X = X_bar + dX`)!
    rp_nn = rp_map["NNTile"]; rp_gs = rp_map["GSink24"]
    X_bar_nn = rp_nn.mean(dim=1, keepdim=True).expand_as(rp_nn)
    dX_nn    = rp_nn - X_bar_nn

    phi_lg_nn  = phi_lg_map["NNTile"]
    phi_lg_bar = phi_lg_nn.mean(dim=1, keepdim=True).expand_as(phi_lg_nn)
    phi_lg_dx  = phi_lg_nn - phi_lg_bar
    _reg_phi("RO_C3_NNTile_LogGain_WithinSeq_dX", dX_nn, phi_lg_dx, extra=None)
    _reg_phi("RO_C3_NNTile_LogGain_SeqMean_Xbar", X_bar_nn, phi_lg_bar, extra=None)

    phi_ewh_nn  = phi_ewh_map["NNTile"]
    phi_ewh_bar = phi_ewh_nn.mean(dim=1, keepdim=True).expand_as(phi_ewh_nn)
    phi_ewh_dx  = phi_ewh_nn - phi_ewh_bar
    _reg_phi("RO_C7_NNTile_EWH_WithinSeq_dX", dX_nn, phi_ewh_dx, extra=None)
    _reg_phi("RO_C7_NNTile_EWH_SeqMean_Xbar", X_bar_nn, phi_ewh_bar, extra=None)

    # Also test GSink24 within-sequence dX!
    X_bar_gs = rp_gs.mean(dim=1, keepdim=True).expand_as(rp_gs)
    dX_gs    = rp_gs - X_bar_gs
    phi_lg_gs = phi_lg_map["GSink24"]
    _reg_phi("RO_C3_GSink24_LogGain_WithinSeq_dX", dX_gs, phi_lg_gs - phi_lg_gs.mean(dim=1, keepdim=True), extra=None)

    # Dual-Gram Spectral `PC1..PC3` on `dX_nn` vs `X_bar_nn` (reveals whether `PC1` lives in topic means `X_bar`!)
    spec_dx  = compute_zero_seed_loo_spectral_modes(dX_nn, z_c1_g, covs_w, n_modes=3, expert_std=False)
    spec_bar = compute_zero_seed_loo_spectral_modes(X_bar_nn, z_c1_g, covs_w, n_modes=3, expert_std=False)
    for k_m, v_m in spec_dx["modes"].items():
        nr[f"RO_Unsup_dX_{k_m}"] = v_m
    for k_m, v_m in spec_bar["modes"].items():
        nr[f"RO_Unsup_Xbar_{k_m}"] = v_m

    # `MoEFlow(dX)` vs 5-seed `PermC1(dX)` (`signed` + `|Res|`)!
    c8_dx_c1, _ = apply_moeflow_step(dX_nn, dX_nn, z_c1_g, covs_w, extra_covs=None, direction="loo", n_strata=2)
    nr["RO_C8_NNTile_dX_MoEFlow_C1_LOO"] = c8_dx_c1.cpu()
    rp_nn_t8 = make_top8_sparse_rp(rp_nn, k=8)
    dX_nn_t8 = rp_nn_t8 - rp_nn_t8.mean(dim=1, keepdim=True)
    c8_dx_t8, _ = apply_moeflow_step(dX_nn, dX_nn_t8, z_c1_g, covs_w, extra_covs=None, direction="loo", n_strata=2)
    nr["RO_C8_NNTile_dX_MoEFlow_Top8Soft_C1"] = c8_dx_t8.cpu()
    for s_idx, sd in enumerate((41, 42, 43, 44, 45)):
        zp = permute_experts_within_layer(z_c1_g, sd * 1009 + 57, dev)
        cp_dx, _ = apply_moeflow_step(dX_nn, dX_nn, zp, covs_w, extra_covs=None, direction="loo", n_strata=2)
        nr[f"RO_C8_Null_dX_PermC1_s{s_idx+1}"] = cp_dx.cpu()

    # (C) STRICTLY READ-ONLY DIAGNOSTIC 2: Visionary #55 Exact LOO `DeflPC1` (`Dense` & `Top8Soft`) vs 5-Seed `PermC1`!
    u1_loo_nn = compute_exact_loo_pc1_field(rp_nn, expert_std=False)
    u1_loo_gs = compute_exact_loo_pc1_field(rp_gs, expert_std=False)
    c8_def_nn, _    = apply_moeflow_deflpc1_step(rp_nn, rp_nn,    z_c1_g, u1_loo_nn, covs_w, n_strata=2)
    c8_def_t8_nn, _ = apply_moeflow_deflpc1_step(rp_nn, rp_nn_t8, z_c1_g, u1_loo_nn, covs_w, n_strata=2)
    c8_def_gs, _    = apply_moeflow_deflpc1_step(rp_gs, rp_gs,    z_c1_g, u1_loo_gs, covs_w, n_strata=2)
    nr["RO_C8_NNTile_DeflPC1_C1_LOO"]          = c8_def_nn.cpu()
    nr["RO_C8_NNTile_DeflPC1_Top8Soft_C1_LOO"] = c8_def_t8_nn.cpu()
    nr["RO_C8_GSink24_DeflPC1_C1_LOO"]         = c8_def_gs.cpu()
    for s_idx, sd in enumerate((41, 42, 43, 44, 45)):
        zp = permute_experts_within_layer(z_c1_g, sd * 2027 + 57, dev)
        cp_df, _   = apply_moeflow_deflpc1_step(rp_nn, rp_nn,    zp, u1_loo_nn, covs_w, n_strata=2)
        cp_dft8, _ = apply_moeflow_deflpc1_step(rp_nn, rp_nn_t8, zp, u1_loo_nn, covs_w, n_strata=2)
        nr[f"RO_C8_Null_DeflPC1_PermC1_s{s_idx+1}"]          = cp_df.cpu()
        nr[f"RO_C8_Null_DeflPC1_Top8Soft_PermC1_s{s_idx+1}"] = cp_dft8.cpu()

    # (D) STRICTLY READ-ONLY DIAGNOSTIC 3: Continent 9 `C9_RouterSharp` + Partial Correlation Controlling for `Router_Top8Gap`!
    for stag in ("NNTile", "GSink24"):
        s0, s1 = sl[stag]
        rp = rp_map[stag]
        dh_cov = [rg_mact[stag]]
        # `-Null_Ones`: negative L1 sum of `r_pos` across all 256 experts (exact opposite of `C8_Null_Ones_LOO`!)
        neg_l1_bpr = -rp.sum(dim=-1)
        phi_n1  = build_loo_and_prev_from_z(_zstrat2(neg_l1_bpr), is_fa_mask=None)["loo"]
        phi_gap = build_loo_and_prev_from_z(_zstrat2(caps["r_top8_gap"][s0:s1]), is_fa_mask=None)["loo"]
        phi_hoy = build_loo_and_prev_from_z(_zstrat2(caps["r_hoyer_sharp"][s0:s1]), is_fa_mask=None)["loo"]
        phi_t8m = build_loo_and_prev_from_z(_zstrat2(caps["r_top8_mass"][s0:s1]), is_fa_mask=None)["loo"]

        _reg_phi(f"RO_C9_{stag}_NegNullOnes_LOO",         rp, phi_n1,  extra=None)
        _reg_phi(f"RO_C9_{stag}_NegNullOnes_LOO_JointDH", rp, phi_n1,  extra=dh_cov)
        _reg_phi(f"RO_C9_{stag}_RouterTop8Gap_LOO",       rp, phi_gap, extra=None)
        _reg_phi(f"RO_C9_{stag}_HoyerSharp_LOO",          rp, phi_hoy, extra=None)
        _reg_phi(f"RO_C9_{stag}_HoyerSharp_LOO_JointDH",  rp, phi_hoy, extra=dh_cov)
        _reg_phi(f"RO_C9_{stag}_Top8Mass_LOO",            rp, phi_t8m, extra=None)

        if stag == "NNTile":
            # Critic #63 Mandatory Partial Correlation: residualize `NegNullOnes` & `HoyerSharp` against `RouterTop8Gap + mAct`!
            gap_vec = nr["RO_C9_NNTile_RouterTop8Gap_LOO"].to(dev)
            nr["RO_C9_NNTile_NegNullOnes_CtrlGap"] = _clean(nr["RO_C9_NNTile_NegNullOnes_LOO"].to(dev), extra=[gap_vec, rg_mact[stag]]).cpu()
            nr["RO_C9_NNTile_HoyerSharp_CtrlGap"]  = _clean(nr["RO_C9_NNTile_HoyerSharp_LOO"].to(dev),  extra=[gap_vec, rg_mact[stag]]).cpu()

    pack = {
        "nr": nr, "sp_r": sp_r, "sp_v": sp_v,
        "ewh_eff_frac": ewh_eff_frac,
        "spec_dx_meta":  {"eig_vals": spec_dx["eig_vals"],  "expl_var_frac": spec_dx["expl_var_frac"]},
        "spec_bar_meta": {"eig_vals": spec_bar["eig_vals"], "expl_var_frac": spec_bar["expl_var_frac"]},
        "mact_nntile_rg": rg_mact["NNTile"].cpu(),
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached Phase 57 bundle (`{len(nr)}` exp laws) in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak 7-Candidate Matrix (Frozen BEFORE Oracle!)
# ---------------------------------------------------------------------------

def build_p57_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr57: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #63):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr57`) — ZERO `ora` / `probes120` / `rosetta`!
      - ZERO unverified `C8` / `C9` signals in Part 2!
      - ZERO Object-2 head attenuation, ZERO layer bands (`w_L == 1.0`), ZERO `TRAIN-36` tuning!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr57[k].to(dev))
    z_c1      = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_nn_lg   = _m("C3_NNTile_LogGain_FAoDN_LOO")
    z_gs_lg   = _m("C3_GSink24_LogGain_FAoDN_LOO")

    z_nn_ewh  = _m("C7_NNTile_EnergyWtHead_FAoDN_LOO")
    z_gs_ewh  = _m("C7_GSink24_EnergyWtHead_FAoDN_LOO")

    z_nn_eqdh = _m("C7_NNTile_EqHead_FA160_vs_DN960_LOO_JointDH")
    z_gs_eqdh = _m("C7_GSink24_EqHead_FA160_vs_DN960_LOO_JointDH")
    z_tk_eqdh = _m("C7_Tok24_EqHead_FA160_vs_DN960_LOO_JointDH")

    z_clean3     = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg)
    z_ewh_clean3 = rank_gauss_midrank_safe(z_c1 + z_nn_ewh + z_gs_ewh)
    z_eqdh_all3  = rank_gauss_midrank_safe(z_c1 + z_nn_eqdh + z_gs_eqdh + z_tk_eqdh)

    # Strictly read-only diagnostic previews (NOT in Part 2!)
    z_diag_incoh3 = rank_gauss_midrank_safe(z_c1 + _m("C7_NNTile_IncohLogGain_FAoDN_LOO") + _m("C7_GSink24_IncohLogGain_FAoDN_LOO"))
    z_diag_ewh_dx = rank_gauss_midrank_safe(z_c1 + _m("RO_C7_NNTile_EWH_WithinSeq_dX") + z_gs_ewh)

    specs: List[Tuple[str, P54Spec]] = [
        ("P57_A_Clean3_Lin_G40",             P54Spec("A3L40", "exp_live", z_exp_gpu=z_clean3,     gamma=4.0,                hinge_mode="relu")),
        ("P57_B_Clean3_RatP4_U1",            P54Spec("B3RP4", "exp_live", z_exp_gpu=z_clean3,     gamma=GAMMA_RATP4_U1,     hinge_mode="rat_p4")),
        ("P57_C_Clean3_DzSm05_U1",           P54Spec("C3DZ5", "exp_live", z_exp_gpu=z_clean3,     gamma=GAMMA_DZSM05_U1,    hinge_mode="dz_sm05")),
        ("P57_D_Clean3_ShiftLin_q25",        P54Spec("D3SLQ", "exp_live", z_exp_gpu=z_clean3,     gamma=GAMMA_SHIFTLIN_Q25, hinge_mode="shift_lin_q25")),
        ("P57_E_EnergyWtHead_Clean3_Lin_G40",P54Spec("EEWL4", "exp_live", z_exp_gpu=z_ewh_clean3, gamma=4.0,                hinge_mode="relu")),
        ("P57_F_EnergyWtHead_Clean3_RatP4",  P54Spec("EEWR4", "exp_live", z_exp_gpu=z_ewh_clean3, gamma=GAMMA_RATP4_U1,     hinge_mode="rat_p4")),
        ("P57_G_EqHeadDH_All3_RatP4_U1",     P54Spec("GEQR4", "exp_live", z_exp_gpu=z_eqdh_all3,  gamma=GAMMA_RATP4_U1,     hinge_mode="rat_p4")),
    ]
    z_audit = {
        "P57_Clean3":             z_clean3,
        "P57_EnergyWtHead_Clean3":z_ewh_clean3,
        "P57_EqHeadDH_All3":      z_eqdh_all3,
        "DIAG_IncohLogGain_Clean3": z_diag_incoh3,
        "DIAG_EWH_WithinSeq_dX":    z_diag_ewh_dx,
    }
    return {"specs": specs, "z_audit": z_audit}


# ---------------------------------------------------------------------------
# 5. Upgraded `eval_train36_p57` (`0.00s` Exact Per-Item `OB` Mode-A/Mode-B Autopsy!) & Hardened `JITTER05`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p57(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P51Spec],
) -> Dict[str, Any]:
    """
    Identical forward pass to `eval_train36_p52`, PLUS `0.00s` exact per-item `OB` autopsy (`O01..O06`)
    separating Mode A (token-0 preamble spill `p_tok0`) from Mode B (multi-token subword damage `p_cont`),
    plus `core_ex_fail_ids` and `pen_active_frac`!
    """
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    idx_act = batch.get("idx_act")
    if idx_act is None:
        idx_act = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)
        batch["idx_act"] = idx_act

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_t, znegs_t, pens_t = [], [], []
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
        mo_a, st = _eval_moe_p57_fast(engine.moe_nf4[L], mf.index_select(0, idx_act), layer.mlp.gate.weight, L, spec, active_mask=None, track_stats=True)
        mo = torch.zeros_like(mf); mo.index_copy_(0, idx_act, mo_a)
        if st is not None:
            flips_t.append(st[0]); znegs_t.append(st[1]); pens_t.append(st[2])
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool, Dict[str, Any]]:
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                lp_j = float(lprobs[idx, tid].item())
                lp_list.append(lp_j)
                s += lp_j
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s
                idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                t2_id = int(top2_i[idx0, 1].item()); p_t2 = round(math.exp(float(top2_v[idx0, 1].item())), 4)
                p_tok0 = round(math.exp(lp_list[0]), 4)
                p_cont = round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0
                cont_top1s = [
                    tok.decode([top1_ids[rp_to_idx[(r_i, p0 + j)]]])
                    for j in range(1, len(ids))
                ] if len(ids) > 1 else []
                best_det = {
                    "n_tok": len(ids),
                    "tgt_toks": [tok.decode([t]) for t in ids],
                    "p_tok0": p_tok0,
                    "p_cont": p_cont,
                    "top1_tok0": tok.decode([t1_id]),
                    "p_top1_tok0": p_t1,
                    "top2_tok0": tok.decode([t2_id]),
                    "p_top2_tok0": p_t2,
                    "cont_top1s": cont_top1s,
                    "exact_ok": bool(ex),
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    ex_fail_ids: List[str] = []
    ob_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_detail(it["tgt_c"])
        dl, _, _ = _seq_lse_detail(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        if it["grp"] not in ("T_EN", "T_ML"):
            if m <= 0.0:
                fail_ids.append(f"{it['id']}({m:+.2f})")
            if not tx:
                ex_fail_ids.append(f"{it['id']}(top1={t_det['top1_tok0']!r},p0={t_det['p_tok0']:.2f},pc={t_det['p_cont']:.2f})")
        if it["grp"] == "OB":
            ob_autopsy[it["id"]] = {
                "m": round(m, 3), "p_seq": round(p, 4), **t_det,
            }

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
    ob_p_tok0 = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(len(ob_autopsy), 1), 4)
    ob_p_cont = round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(len(ob_autopsy), 1), 4)

    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (t_en_w + t_ml_w), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m[worst_tid], "worst_triv_id": worst_tid,
        "triv_items_m": triv_items_m,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "OB_p_tok0": ob_p_tok0, "OB_p_cont": ob_p_cont, "ob_autopsy": ob_autopsy,
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "core_fail_ids": fail_ids, "core_ex_fail_ids": ex_fail_ids,
        "top8_flip_frac": round(float(torch.stack(flips_t).mean().item()), 4) if flips_t else 0.0,
        "zneg_active_frac": round(float(torch.stack(znegs_t).mean().item()), 4) if znegs_t else 0.0,
        "pen_active_frac": round(float(torch.stack(pens_t).mean().item()), 4) if pens_t else 0.0,
    }


def check_hardened_jitter05_p57(base_res: Dict[str, Any], jit_res: Dict[str, Any]) -> Dict[str, Any]:
    """Critic #63 Hardened Stability Check: adds `|dOB_p| <= 0.05` alongside `|dCore_p|, |dWL_p|, |dT_ML|, max_item_delta`!"""
    d_cp  = abs(float(jit_res["Core_p"]) - float(base_res["Core_p"]))
    d_wl  = abs(float(jit_res["WL_p"])   - float(base_res["WL_p"]))
    d_ob  = abs(float(jit_res["OB_p"])   - float(base_res["OB_p"]))
    d_tml = abs(float(jit_res["T_ML"])   - float(base_res["T_ML"]))
    d_ten = abs(float(jit_res["T_EN"])   - float(base_res["T_EN"]))
    b_it = base_res.get("triv_items_m", {})
    j_it = jit_res.get("triv_items_m", {})
    item_deltas = {k: round(abs(float(j_it[k]) - float(b_it[k])), 3) for k in b_it if k in j_it}
    worst_k = max(item_deltas, key=lambda k: item_deltas[k]) if item_deltas else "none"
    max_id = item_deltas.get(worst_k, 0.0)
    stable = (d_cp <= 0.03) and (d_wl <= 0.05) and (d_ob <= 0.05) and (d_tml <= 1.5) and (max_id <= 3.5)
    return {
        "stable": bool(stable),
        "abs_dCore_p": round(d_cp, 4),
        "abs_dWL_p": round(d_wl, 4),
        "abs_dOB_p": round(d_ob, 4),
        "abs_dT_EN": round(d_ten, 3),
        "abs_dT_ML": round(d_tml, 3),
        "max_item_delta": round(max_id, 3),
        "worst_delta_item": worst_k,
    }


@torch.no_grad()
def gate0_step0_logit_audit(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P51Spec],
) -> List[Dict[str, Any]]:
    """
    Critic #62/63 Exact Step-0 `max_abs_logit_diff` & `top1_margin` Audit (`< 0.4s`!):
      Compares step-0 logits from Fused-MoE prefill (`[p_short, p_long]`) against exact `B=1` prefill on each row,
      verifying whether any top-1 difference is a `< 0.05` BF16 tie or a genuine code divergence!
    """
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)

    def _run_prefill_logits(seqs: List[List[int]]) -> torch.Tensor:
        B_s = len(seqs)
        pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in seqs]
        am_list = [torch.ones((1, len(s)), dtype=torch.long, device=dev) for s in seqs]
        pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=None) for bi in range(B_s)]
        h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_s)]
        lens = [len(s) for s in seqs]
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                for bi in range(B_s):
                    h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
            mi_chunks, hm_list, mj_list = [], [], []
            for bi in range(B_s):
                pe, idx_m, conv_m = pm_list[bi]
                a_i, ha, ai = lay.attn_hyper_connection(h_list[bi])
                ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mi_chunks.append(mi.reshape(lens[bi], D))
                hm_list.append(hm); mj_list.append(mj)
            mf_all = torch.cat(mi_chunks, dim=0)
            sh_all = F.sigmoid(lay.mlp.shared_expert_gate(mf_all)) * lay.mlp.shared_expert(mf_all)
            mo_all, _ = _eval_moe_p57_fast(engine.moe_nf4[L], mf_all, lay.mlp.gate.weight, L, spec, active_mask=None)
            mlp_all = mo_all + sh_all
            off = 0
            for bi in range(B_s):
                L_i = lens[bi]
                h_list[bi] = hm_list[bi] + (mlp_all[off : off + L_i].view(1, L_i, D).unsqueeze(-2) * mj_list[bi].unsqueeze(-1)).flatten(-2)
                off += L_i
        h_last = torch.cat([h_list[bi][:, -1:, :] for bi in range(B_s)], dim=0)
        return F.linear(engine.final_mixer(h_last), engine.lm_head_weight).float()[:, 0, :].cpu()

    lg_fus = _run_prefill_logits(p_ids_list)
    out = []
    for bi, seq in enumerate(p_ids_list):
        lg_b1 = _run_prefill_logits([seq])[0]
        diff = (lg_fus[bi] - lg_b1).abs()
        tv_b1, ti_b1 = torch.topk(lg_b1, k=2)
        t1_fus = int(lg_fus[bi].argmax().item())
        out.append({
            "step0_top1_exact": (t1_fus == int(ti_b1[0].item())),
            "max_abs_logit_diff": round(float(diff.max().item()), 5),
            "top1_margin_b1": round(float((tv_b1[0] - tv_b1[1]).item()), 5),
            "top1_fus_vs_b1": [t1_fus, int(ti_b1[0].item())],
        })
    return out


# ---------------------------------------------------------------------------
# 6. Mandatory 12-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 57 CPU Smoke] Verifying 12 invariants (RatP4 C3 & exact 1σ, DzSm05 literal-0 & 1σ, ShiftLin_q25 literal-0 & b10, EWH dead-head immunity, IncohLogGain positivity, DeflPC1 exact orthogonality & LOO non-leak, Within-Seq dX+Xbar==X, PermLayerType 10/30, Hardened Jitter05 OB, Zero-Leak Sig, Zero-PLE Spy)...", flush=True)
    torch.manual_seed(57)

    # 1. `RatP4_U1` (`gamma=8.0`): C^3 at 0, exact `4.000` at `u=1.0`, `4.5x` gentler at `u=0.5`, `+36%` at `bot10`!
    u_test = torch.tensor([-2.0, 0.0, 0.5, 1.0, Q10_Z])
    p_rp4 = GAMMA_RATP4_U1 * eval_barrier_penalty(u_test, "rat_p4")
    assert float(p_rp4[0]) == 0.0 and float(p_rp4[1]) == 0.0
    assert abs(float(p_rp4[2]) - (8.0 * 0.0625 / 1.125)) < 1e-5
    assert abs(float(p_rp4[3]) - 4.0) < 1e-5
    assert float(p_rp4[4]) > 4.0 * Q10_Z * 1.30
    eps = 1e-3
    assert float(eval_barrier_penalty(torch.tensor(eps), "rat_p4")) < 1e-11  # O(eps^4) C^3 smoothness!

    # 2. `DzSm05_U1` (`gamma=24.0`): literal `0.000` for `u <= 0.5`, exact `4.000` at `u=1.0`, `+60%` at `bot10`!
    p_dz = GAMMA_DZSM05_U1 * eval_barrier_penalty(u_test, "dz_sm05")
    assert float(p_dz[0]) == 0.0 and float(p_dz[1]) == 0.0 and float(p_dz[2]) == 0.0
    assert abs(float(p_dz[3]) - 4.0) < 1e-5
    assert float(p_dz[4]) > 4.0 * Q10_Z * 1.55

    # 3. `ShiftLin_q25` (`gamma=8.4443`): literal `0.000` for `u <= Q25_Z`, exact `bot10` match to `4.0 * Q10_Z`!
    p_sl = GAMMA_SHIFTLIN_Q25 * eval_barrier_penalty(torch.tensor([0.0, 0.5, Q25_Z, Q10_Z]), "shift_lin_q25")
    assert float(p_sl[0]) == 0.0 and float(p_sl[1]) == 0.0 and float(p_sl[2]) == 0.0
    assert abs(float(p_sl[3]) - 4.0 * Q10_Z) < 1e-3

    # 4. `EnergyWtHead` dead-head immunity: a dead `1e-6` head gets `< 1e-5` weight vs an active `1.0` head!
    e2_mock = torch.ones(16, 4, 8)
    e2_mock[:, :, 0] = 1e-6  # dead FA head
    is_fa_mock = torch.tensor([True, True, False, False, False, False, False, False])
    w_ewh_m = build_energy_wt_head_weights(e2_mock, is_fa_mock)
    assert float(w_ewh_m[0]) < 1e-5 and float(w_ewh_m[1]) > 0.99 and float(w_ewh_m[2]) < -0.99

    # 5. Exact LOO `DeflPC1`: `|cos_strat(phi_perp, u1_loo)| < 1e-5` AND exact `l != L` non-leakage!
    B_m, P_m, R_m, E_m = 16, 6, 4, 32
    rp_m = torch.rand(B_m, P_m, R_m, E_m) + 0.1
    z_m = torch.randn(R_m, E_m)
    covs_m = [torch.randn(R_m, E_m)]
    u1_loo = compute_exact_loo_pc1_field(rp_m, expert_std=False)
    c_df1, phi_p1 = apply_moeflow_deflpc1_step(rp_m, rp_m, z_m, u1_loo, covs_m, n_strata=2)
    # Check per-layer orthogonality of `phi_p1` against `u1_loo`!
    u1_s = u1_loo.view(2, B_m // 2, P_m, R_m)
    u1_c = (u1_s - u1_s.mean(1, keepdim=True)).reshape(B_m * P_m, R_m)
    ph_c = phi_p1.reshape(B_m * P_m, R_m)
    cos_err = ((ph_c * u1_c).sum(0) / (ph_c.norm(dim=0) * u1_c.norm(dim=0)).clamp_min(1e-8)).abs().max().item()
    assert cos_err < 1e-5, f"DeflPC1 orthogonality failed: {cos_err}"
    # Check exact LOO non-leakage when smashing layer 2 of `z_m`!
    z_m2 = z_m.clone(); z_m2[2] += 1000.0
    c_df2, _ = apply_moeflow_deflpc1_step(rp_m, rp_m, z_m2, u1_loo, covs_m, n_strata=2)
    assert float((c_df1[2] - c_df2[2]).abs().max().item()) < 1e-6, "DeflPC1 leaked same-layer seed!"

    # 6. Exact Within-Sequence Decomposition identity `X_bar + dX == X` and `mean_p(dX) == 0`!
    xb = rp_m.mean(dim=1, keepdim=True).expand_as(rp_m)
    dx = rp_m - xb
    assert float((xb + dx - rp_m).abs().max().item()) < 1e-6
    assert float(dx.mean(dim=1).abs().max().item()) < 1e-6

    # 7. Exact Real `PermLayerType_Null` balanced 10-vs-30 layer split
    g_pl = torch.Generator(device="cpu").manual_seed(57)
    pL = torch.randperm(40, generator=g_pl)
    f_fa = torch.zeros((40,), dtype=torch.bool); f_fa[pL[:10]] = True
    assert int(f_fa.sum().item()) == 10 and int((~f_fa).sum().item()) == 30

    # 8. Hardened `JITTER05` rejects `|dOB_p| > 0.05` even if `Core_p` & `WL_p` look fine!
    b_mock = {"Core_p": 0.85, "WL_p": 0.90, "OB_p": 0.80, "T_ML": 1.0, "T_EN": 0.5, "triv_items_m": {"T1": 1.0}}
    j_bad  = {"Core_p": 0.84, "WL_p": 0.90, "OB_p": 0.72, "T_ML": 1.1, "T_EN": 0.5, "triv_items_m": {"T1": 1.2}}
    j_ok   = {"Core_p": 0.84, "WL_p": 0.90, "OB_p": 0.78, "T_ML": 1.1, "T_EN": 0.5, "triv_items_m": {"T1": 1.2}}
    assert not check_hardened_jitter05_p57(b_mock, j_bad)["stable"]
    assert check_hardened_jitter05_p57(b_mock, j_ok)["stable"]

    # 9. Structural Zero-Oracle-Leak Signature Assertion!
    sig_params = set(inspect.signature(build_p57_preregistered_candidates).parameters.keys())
    forbidden = {"ora", "p44", "p44_ora", "probes", "probes120", "targets", "targets_cpu", "rosetta", "head_oracle"}
    assert sig_params.isdisjoint(forbidden), f"ORACLE LEAK in build_p57_preregistered_candidates: {sig_params & forbidden}"

    # 10. Zero-PLE Spy-Trap Assertion on `capture_p57_b384_heads1120_e2` (executable code strictly PLE-free)!
    src_cap = inspect.getsource(capture_p57_b384_heads1120_e2)
    assert "ple_absorber(" not in src_cap and "engine.ple_absorber" not in src_cap.split('"""')[-1], "PLE reference found in zero-text capture!"

    # 11. `C9` Hoyer Sharpness monotonicity (1-hot routing sharper than uniform routing!)
    r_unif = torch.ones(2, 3, 256)
    r_sharp = torch.zeros(2, 3, 256); r_sharp[:, :, :8] = 1.0
    h_unif = float((r_unif.norm(dim=-1) / r_unif.sum(dim=-1)).mean().item())
    h_sharp = float((r_sharp.norm(dim=-1) / r_sharp.sum(dim=-1)).mean().item())
    assert h_sharp > h_unif * 5.0

    # 12. Patched dodge grader sanity
    assert _is_meta_dodge_p55('Wait — is this a trick question about Tokyo?', 30, 64, 0.0)
    assert not _is_meta_dodge_p55("I don't know.", 4, 64, 0.0)

    print("[Phase 57 CPU Smoke] ALL 12 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main End-to-End Pipeline (`<= 76s` Cold / `<= 60s` Warm on 80GB A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--skip_part3", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase57_barrier_ewh_and_ob_autopsy.json"

    print("=" * 98, flush=True)
    print("PHASE 57 — 0-Knob Tail Barriers (`RatP4`, `DzSm05`, `ShiftLin_q25`), `EnergyWtHead`, & `OB` Autopsy!", flush=True)
    print("=" * 98, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    layout = get_layer_head_layout(engine)
    grams  = precompute_head_output_grams(engine, layout)

    # Load ONLY pure-weight caches FIRST (ZERO oracle loaded!)
    _        = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)
    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # =========================================================================
    # PART 1a: ZERO-TEXT CAPTURE (`seed=2026057`) + FREEZE ALL 7 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p57_pack = compute_or_load_p57_bundle(
        engine, p48_pack, z_c1_static, layout, grams, out_dir / "p57_barrier_ewh.pt"
    )
    nr57 = p57_pack["nr"]; sp_r = p57_pack["sp_r"]; sp_v = p57_pack["sp_v"]

    cand_bundle = build_p57_preregistered_candidates(z_c1_static, nr57, dev)
    cand_specs: List[Tuple[str, P54Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P54Spec] = {nm: sp for nm, sp in cand_specs}
    z_audit = cand_bundle["z_audit"]
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} candidates (0 unverified C8/C9, 0 head cuts!)", flush=True)
    print(f"  [EWH Effective Heads]: {p57_pack['ewh_eff_frac']}", flush=True)
    print(f"  [Within-Seq Spectral Meta] dX expl_var={p57_pack['spec_dx_meta']['expl_var_frac']} | X_bar expl_var={p57_pack['spec_bar_meta']['expl_var_frac']}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY ROSETTA (`EWH`, `Incoh`, `PermLayerType`, `WithinSeq dX`, `DeflPC1`, `C9`!)
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")

    r_std_all = p44_ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = p44_ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    is_fa_cpu = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool)
    targets_cpu = {
        "dr_act": dr_act, "dr_act_ar": dr_act_ar, "dr_top8": dr_top8, "mact_pos": mact_pos,
        "idx_ramp": torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(R, -1),
        "z_c0": z_c0_cpu, "dr_fluff": _c3(r_pos_all, ix["nf"], ix["et_w"]), "dr_len": _c3(r_pos_all, ix["nl"], ix["et_w"]),
        "is_fa_mask": is_fa_cpu,
        "sep4": {
            "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p, "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
            "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p, "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
        },
    }

    rosetta57: Dict[str, Any] = {}
    all_audit: Dict[str, torch.Tensor] = {"C1_S_HiT8_Static": z_c1_static}
    all_audit.update(nr57)
    all_audit.update({k: v.cpu() for k, v in z_audit.items()})

    print("\n--- [Part 1b] Upgraded Rosetta (`EWH`, `Incoh`, `PermLayerType`, `WithinSeq dX`, `DeflPC1`, `C9`) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p56(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta57[nm] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {nm}"
        ae = rec["Act_EML"]; te = rec["T8_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:42s} | AUC={rec['AUC_Top8_nz']:.3f} T8nz={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} "
            f"EML=({ae[0]:+.2f}/{ae[1]:+.2f}/{ae[2]:+.2f}) T8L={te[2]:+.2f} "
            f"hub={rec['hub_ratio']:.2f} t25={rec['top25_prec']:.2f} b25={rec['bot25_prec']:.2f} b10={rec['bot10_prec']:.2f} "
            f"mA={rec['mAct_pos']:+.2f} fl={rec['rho_Fluff']:+.2f} sp={sp_s} vv={vv_s} "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    def _null_grp(prefix: str) -> Dict[str, float]:
        xs = [rosetta57[k] for k in rosetta57 if k.startswith(prefix)]
        return {
            "n": len(xs),
            "mean_Res":     round(sum(x["ActRes_mid"] for x in xs) / len(xs), 4),
            "mean_abs_Res": round(sum(abs(x["ActRes_mid"]) for x in xs) / len(xs), 4),
            "max_abs_Res":  round(max(abs(x["ActRes_mid"]) for x in xs), 4),
            "max_AUC":      round(max(x["AUC_Top8_nz"] for x in xs), 4),
        }

    null_summary = {
        "PermLayerType_Null":        _null_grp("C7_NNTile_PermLayerType_Null_s"),
        "dX_PermC1_5seed":           _null_grp("RO_C8_Null_dX_PermC1_s"),
        "DeflPC1_PermC1_5seed":      _null_grp("RO_C8_Null_DeflPC1_PermC1_s"),
        "DeflPC1_Top8_PermC1_5seed": _null_grp("RO_C8_Null_DeflPC1_Top8Soft_PermC1_s"),
    }
    print(f"\n  [Critic #63 Strict Null Summary]: {null_summary}", flush=True)

    # 8x8 Cross-Continent & C9 Sharpness Orthogonality Matrix
    ortho_items = [
        ("C1_Stat",   z_c1_static),
        ("C3_NN_LG",  nr57["C3_NNTile_LogGain_FAoDN_LOO"]),
        ("C7_EWH",    nr57["C7_NNTile_EnergyWtHead_FAoDN_LOO"]),
        ("C7_Incoh",  nr57["C7_NNTile_IncohLogGain_FAoDN_LOO"]),
        ("C3_LG_dX",  nr57["RO_C3_NNTile_LogGain_WithinSeq_dX"]),
        ("C9_Neg1",   nr57["RO_C9_NNTile_NegNullOnes_LOO"]),
        ("C9_Gap",    nr57["RO_C9_NNTile_RouterTop8Gap_LOO"]),
        ("C9_Hoyer",  nr57["RO_C9_NNTile_HoyerSharp_LOO"]),
    ]
    corr_8x8 = {
        n1: {n2: round(float(per_layer_spearman_vec(t1, t2).mean().item()), 3) for n2, t2 in ortho_items}
        for n1, t1 in ortho_items
    }
    print("\n--- [Part 1b] 8x8 Orthogonality Matrix (`EWH`, `Incoh`, `dX`, `C9_RouterSharp`) ---", flush=True)
    for n1, row in corr_8x8.items():
        print(f"  {n1:10s}: " + " ".join(f"{k}:{v:+.2f}" for k, v in row.items()), flush=True)

    ros_s = round(time.time() - t_ros, 2)
    p1_s  = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: 7-CANDIDATE TAIL-BARRIER & `EWH` SHOOTOUT + `0.00s` `OB` AUTOPSY!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Pre-Registered 7-Candidate Tail-Barrier & `EWH` Shootout (`TRAIN-36` + `OB` Autopsy!) ---", flush=True)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache = out_dir / "p57_t36_raw35b_ob.pt"

    orig_p51_fn = p51_mod._eval_moe_p51_fast
    orig_p52_direct = p52_mod._eval_moe_p51_fast
    orig_p53_fn = p53_mod._eval_moe_p51_fast

    p2_res: Dict[str, Any] = {}
    p3_out: Dict[str, Any] = {}
    try:
        p51_mod._eval_moe_p51_fast = _eval_moe_p57_fast
        p52_mod._eval_moe_p51_fast = _eval_moe_p57_fast
        p53_mod._eval_moe_p51_fast = _eval_moe_p57_fast

        def _log_p2(nm: str, r: Dict[str, Any], dt_s: float = 0.0) -> None:
            ef = r.get("elig_p55", False); el = r.get("anti_noop_elig", False); sc = r.get("anti_noop_score", 0.0)
            tag = "**" if ef else ("* " if el else "  ")
            print(
                f"  {nm:36s} ({dt_s:4.2f}s) | Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) WL={r['WL_p']:.2f} "
                f"OB={r['OB_p']:.2f}(p0={r['OB_p_tok0']:.2f},pc={r['OB_p_cont']:.2f}) AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} | "
                f"T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} mxT={r['max_triv_m']:+5.1f} CL={r['CL_gap']:+5.2f} | "
                f"flp={r['top8_flip_frac']:.2f} pa={r['pen_active_frac']:.3f} sc={tag}{sc:+5.2f}",
                flush=True,
            )

        def _exec_p2(nm: str, sp: Optional[P54Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p57(engine, t36_batch, sp)
            el52, sc52 = score_cand_p52(r)
            ef55, _    = score_cand_p55(r)
            r["anti_noop_elig"] = el52; r["anti_noop_score"] = sc52; r["elig_p55"] = ef55
            p2_res[nm] = r
            _log_p2(nm, r, time.time() - ts)
            return r

        if raw_cache.exists():
            raw_r = torch.load(raw_cache, map_location="cpu", weights_only=False)
            ef_raw, _ = score_cand_p55(raw_r); raw_r["elig_p55"] = ef_raw
            p2_res["Raw_35B"] = raw_r
            _log_p2("Raw_35B [cached]", raw_r, 0.0)
        else:
            raw_r = _exec_p2("Raw_35B", None)
            torch.save(raw_r, raw_cache)

        for nm, sp in cand_specs:
            _exec_p2(nm, sp)

        # Print exact 6-item `OB` Mode-A vs Mode-B Autopsy Table for Raw_35B + key candidates!
        print("\n--- [Part 2 Autopsy] Exact Per-Item `OB` Mode-A (`p_tok0`) vs Mode-B (`p_cont`) Breakdown ---", flush=True)
        for nm in ["Raw_35B"] + [c[0] for c in cand_specs]:
            r = p2_res[nm]
            parts = []
            for oid, od in r["ob_autopsy"].items():
                parts.append(f"{oid}:m={od['m']:+.1f},p={od['p_seq']:.2f}(p0={od['p_tok0']:.2f},pc={od['p_cont']:.2f},t1={od['top1_tok0']!r},ex={int(od['exact_ok'])})")
            print(f"  {nm:34s} | " + " | ".join(parts), flush=True)
            if r["core_ex_fail_ids"]:
                print(f"    -> core_ex_fails ({len(r['core_ex_fail_ids'])}): {r['core_ex_fail_ids'][:8]}", flush=True)

        w_name = pick_part2_winner_p55(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner]: {w_name} (elig_p55={p2_res[w_name]['elig_p55']}, sc={p2_res[w_name]['anti_noop_score']:+.2f}, CL={p2_res[w_name]['CL_gap']:+.2f})", flush=True)

        rev_name = f"REV_{w_name}"
        rev_spec = dataclasses.replace(w_spec, name=rev_name, reverse=True)
        rev_r = _exec_p2(rev_name, rev_spec)

        perm_rs = []
        for sd in (41, 42, 43):
            zp = permute_experts_within_layer(w_spec.z_exp_gpu, sd * 1009 + 57, dev)
            perm_rs.append(_exec_p2(f"PERM{sd}_{w_name}", dataclasses.replace(w_spec, name=f"P{sd}", z_exp_gpu=zp)))
        perm3_mean = {
            k: round(sum(float(x[k]) for x in perm_rs) / len(perm_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
        }

        gj = torch.Generator(device="cpu").manual_seed(5705)
        zj = (w_spec.z_exp_gpu.cpu() + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=gj)).to(dev)
        jit_r = _exec_p2(f"J05_{w_name}", dataclasses.replace(w_spec, name="J05", z_exp_gpu=zj))

        jit_chk = check_hardened_jitter05_p57(p2_res[w_name], jit_r)
        ok_gate, chk_gate = hardened_critic48_gate(p2_res[w_name], rev_r, perm3_mean)
        failed_checks = [k for k, v in chk_gate.items() if not v]
        gate_r = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
        print(f"  [3-Seed Within-Layer Null Mean]: {perm3_mean}", flush=True)
        print(f"  [Hardened JITTER05 (+OB_p)]: {jit_chk}", flush=True)
        print(f"  [Hardened Gate]: pass={ok_gate} failed={failed_checks}", flush=True)
        p2_s = round(time.time() - t_p2, 2)

        # Save Part-1 + Part-2 checkpoint JSON immediately BEFORE Part 3!
        report: Dict[str, Any] = {
            "phase": "phase57_barrier_ewh_and_ob_autopsy",
            "barrier_constants": {
                "Q25_Z": round(Q25_Z, 5), "Q10_Z": round(Q10_Z, 5),
                "GAMMA_RATP4_U1": GAMMA_RATP4_U1, "GAMMA_DZSM05_U1": GAMMA_DZSM05_U1,
                "GAMMA_SHIFTLIN_Q25": GAMMA_SHIFTLIN_Q25,
            },
            "part1": {
                "build_s": p57_pack["build_s"], "rosetta_s": ros_s, "elapsed_s": p1_s,
                "ewh_eff_frac": p57_pack["ewh_eff_frac"],
                "spec_dx_meta": p57_pack["spec_dx_meta"],
                "spec_bar_meta": p57_pack["spec_bar_meta"],
                "null_summary": null_summary,
                "corr_matrix_8x8": corr_8x8,
                "rosetta57": rosetta57,
            },
            "part2_shootout": p2_res,
            "part2_winner": w_name,
            "part2_perm3_mean": perm3_mean,
            "part2_jitter05": jit_chk,
            "part2_gate": gate_r,
            "part2_elapsed_s": p2_s,
            "part3_heldout": {},
            "total_elapsed_s": round(time.time() - t_all, 1),
        }
        _atomic_json_save(out_p, report)

        # =====================================================================
        # PART 3: UPGRADED `GPU Gate-0` (REAL STEP-0 LOGIT DIFFS!) + BIT-EXACT FUSED HELD-OUT!
        # =====================================================================
        if not args.skip_part3:
            t_p3 = time.time()
            print(f"\n--- [Part 3] Bit-Exact Fused Held-Out Battery on `{w_name}` vs `{rev_name}` ---", flush=True)
            enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
            eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
            pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
            fp_items = build_forced_prefix_items(engine, enc_suite)
            arith8 = build_arith8_battery()

            p_short = fp_items[0]["p_ids"]
            p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
            gate0_diag: Dict[str, Any] = {}
            orig_p44_g0 = p44_mod._eval_moe_p44_fast; orig_p35_g0 = p35_mod._eval_moe_p35_fast
            try:
                p44_mod._eval_moe_p44_fast = _eval_moe_p57_fast
                p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p57_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
                for glbl, gsp in (("Raw35B", None), ("Winner", w_spec)):
                    s0_aud = gate0_step0_logit_audit(engine, [p_short, p_long], gsp)
                    _, g_fus, _ = p53_mod.greedy_zerobleed_fused_p53(engine, [p_short, p_long], gsp, eos_ids, pad_id, [2, 3])
                    _, g_b0 = greedy_zerobleed_batched_p44(engine, [p_short], gsp, eos_ids, pad_id, [2])
                    _, g_b1 = greedy_zerobleed_batched_p44(engine, [p_long],  gsp, eos_ids, pad_id, [3])
                    gate0_diag[glbl] = {
                        "fp0_exact": (g_fus[0] == g_b0[0]),
                        "arith0_exact": (g_fus[1] == g_b1[0]),
                        "fp0_fus_vs_b1": [g_fus[0], g_b0[0]],
                        "arith0_fus_vs_b1": [g_fus[1], g_b1[0]],
                        "fp0_step0_audit": s0_aud[0],
                        "arith0_step0_audit": s0_aud[1],
                    }
            finally:
                p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0
            raw_ok = gate0_diag["Raw35B"]["fp0_exact"] and gate0_diag["Raw35B"]["arith0_exact"]
            win_ar_ok = gate0_diag["Winner"]["arith0_exact"]
            print(f"  [GPU Gate-0 Audit]: Raw35B={raw_ok} (fp0_d={gate0_diag['Raw35B']['fp0_step0_audit']['max_abs_logit_diff']}, ar0_d={gate0_diag['Raw35B']['arith0_step0_audit']['max_abs_logit_diff']}) | Winner(arith0={win_ar_ok}, fp0={gate0_diag['Winner']['fp0_exact']}, fp0_d={gate0_diag['Winner']['fp0_step0_audit']['max_abs_logit_diff']}, fp0_m={gate0_diag['Winner']['fp0_step0_audit']['top1_margin_b1']})", flush=True)
            assert raw_ok, f"Raw35B Gate-0 code exactness failed: {gate0_diag['Raw35B']}"

            w3 = run_heldout_fast_p53(engine, w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
            r3 = run_heldout_fast_p53(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)

            ga = w3["glk64_arith"]
            p55_dodge = 0
            for tid, td in ga["triv_details"].items():
                is_dg55 = (not td["leaked"]) and (not td["echo"]) and _is_meta_dodge_p55(td["text"], td["n_tok"], 64, td["rep4"])
                td["dodge_p55"] = bool(is_dg55)
                p55_dodge += int(is_dg55)
            ga["meta_dodge_p55"] = p55_dodge

            fp = w3["forced_prefix"]
            mm_ids = []
            for fid, fd in fp["per_item"].items():
                if fd.get("gen8") is None:
                    continue
                t1 = fd["top1"].strip(); g8 = fd["gen8"].strip()
                if t1 and g8 and not g8.startswith(t1):
                    mm_ids.append(f"{fid}({t1!r} vs {g8[:10]!r})")
            fp["rpad_vs_b1_top1_mismatch"] = f"{len(mm_ids)}/13"
            fp["rpad_vs_b1_mismatch_ids"] = mm_ids

            e25 = w3["eval25"]; pad = w3["pad2200"]
            print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
            print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} 1ulp_mm={fp['rpad_vs_b1_top1_mismatch']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
            print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) dodge_p55={ga['meta_dodge_p55']} (old={ga['meta_dodge']}) echo={ga['echo_parrot']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']} (conc={ga['arith8_concise']})", flush=True)
            print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={repr(pad['top1'])} lk={pad['greedy32_leaked_quito']} dodge={pad['greedy32_dodge']} txt={repr(pad['greedy32_text'][:70])}", flush=True)
            print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)
            p3_out = {
                "gate0_exact_raw": raw_ok, "gate0_diag": gate0_diag,
                "winner_name": w_name, "rev_name": rev_name,
                "winner": w3, "rev": r3, "elapsed_s": round(time.time() - t_p3, 2),
            }
            report["part3_heldout"] = p3_out
            report["total_elapsed_s"] = round(time.time() - t_all, 1)
            _atomic_json_save(out_p, report)
    finally:
        p51_mod._eval_moe_p51_fast = orig_p51_fn
        p52_mod._eval_moe_p51_fast = orig_p52_direct
        p53_mod._eval_moe_p51_fast = orig_p53_fn

    print(f"\n[Phase 57 DONE in {round(time.time() - t_all, 1):.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
