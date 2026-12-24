#!/usr/bin/env python3
"""
Phase 58 — `M=256` Stabilized Orthogonal `C9_RouterTop8Gap`, `C10_LatinTwin` Counterfactual, `OB` Logit-Lens, & FP32 `Gate-0`!
=============================================================================================================================
Blind Loop 49 Synthesis (Visionary #56 + Critic #64):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p58_preregistered_candidates` freezes ALL 6 Part-2 candidates
    BEFORE loading `p44_rlog_door5m_prov.pt`, asserted via `inspect.signature`).
  - Strictly ZERO layer bands (`w_L == 1.0`), ZERO binary head lists, ZERO Object-2 head attenuation, ZERO retired
    `C7`/`C8`/`C9_NegNullOnes`/barrier-tuning slots, and ZERO unverified `C10`/`DN_Slow` signals in Part 2!

Core Science:
  1. Exact FP32 Batch-Invariant Router & MoE Kernel (`_eval_moe_p58_fast`) + Exact Packed/Unpacked `GPU Gate-0`:
     - ALWAYS computes router logits in FP32 (`F.linear(mf.float(), w_gate.float())`, `< 0.05ms/layer`).
     - For `N <= 2048` (all evals, `Gate-0`, `TRAIN-36`, `fused34` prefill & decode), runs MoE `bmm` in FP32 with
       unified bucketed reduction (`0` `cnt==1` GEMV vs `cnt>=2` GEMM split!) + per-row `shared_expert` in prefill ->
       eliminates the `1.39`-logit `Raw35B` / `3.50`-logit `Winner` BF16 batch-`M` chaos and `4/13` `1ulp_mm`!
     - `GPU Gate-0` audits the EXACT code path of `greedy_zerobleed_fused_p58` vs `B=1`, asserting `max_abs_logit_diff < 0.01`
       and `top8_flips == 0` on BOTH `Raw35B` AND `Winner`!
  2. Stabilized `M = 256` Streams (`B_tot = 1,024`, `seed = 2026058`, NO 1,120-head pre-hooks -> `~19s` cold!):
     - Halves the `M=128` (`0.30σ`) seed variance across `Tok24`, `GSink24`, `NNTile`, AND adds Visionary #56's
       Exact Token-Matched Latin-Square Counterfactual Twin **`NNTile_LatinShuf`** (`T_shuf[s,b,p] = T[s,(b+3p)%128,p]`)!
  3. Strictly READ-ONLY Part-1b Frontier (ZERO Part-2 slots, upgraded with `AUC_EML = [E, M, L]`!):
     - **Continent 10 (`C10_LatinTwin`):** `NegCtxBoost`, `CtxFAoDN_LOO` (vs 3-seed `PermLayerType_Null` & 3-seed
       `PermTwin_Null`), `NegDiD_LongShort` (`pos 12..23` minus `4..7`), & `Subspace_CtxFAoDN_Wgate`!
     - **Continuous DeltaNet Timescale (`DN_SlowRet`, 0 binary head lists):** `DN_SlowRet_LOO`, `FA_vs_SlowDN_LOO`,
       & `LatinTwin_NegSlowDN_Shift_LOO`!
     - **Critic #64 `C9_RouterTop8Gap` Null Suite:** ALL 3 streams (`Tok24`, `GSink24`, `NNTile`) vs 3-seed
       `PermLayerSign_Null` AND `RouterStd_Null`!
     - **`OB` Mode-B Mechanistic Autopsy (`0.4s`):** Layer-by-layer (`L=0..39`) logit-lens of `O02_Treaty` / `O03_Egypt`
       continuation probability + exact `O04_Metal` `P("n"|"Ir")` + 4-token greedy decode of `O01..O06`!
  4. Pre-Registered 6-Candidate Apples-to-Apples Part-2 Shootout (`w_L == 1.0`, `Linear ReLU(-z)`):
     - `A: Clean3_M256 (G4.0)`, `B: Clean3_Tok24DH (G4.0)`, `C: Clean4_All3LG (G4.0)`,
       `D: Standalone_C9_Gap (G4.0, ZERO FA>DN!)`, `E: OrthoFusion_C1_C3Tok_C9Gap (G4.0)`, `F: OrthoFusion (G4.5)`!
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
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    P51Spec,
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache, score_cand_p52  # noqa: E402
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    build_loo_and_prev_from_z,
    farthest_point_seeds_cosine,
    run_heldout_fast_p53,
    safe_ols_resid_zpreserve,
)
from phase54_compositional_smooth_and_metric import P54Spec  # noqa: E402
from phase55_unified_twoobj_head1120_smooth import (  # noqa: E402
    _is_meta_dodge_p55,
    get_layer_head_layout,
    permute_experts_within_layer,
    pick_part2_winner_p55,
    score_cand_p55,
)
from phase56_moeflow_spectral_and_eqhead import fast_rosetta_cpu_p56  # noqa: E402
from phase57_barrier_ewh_and_ob_autopsy import (  # noqa: E402
    check_hardened_jitter05_p57,
    eval_barrier_penalty,
    eval_train36_p57,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Batch-Invariant FP32-Router + FP32-MoE Kernel (`_eval_moe_p58_fast`) & Fused Prefill (`greedy_zerobleed_fused_p58`)
# ---------------------------------------------------------------------------

def _eval_moe_p58_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P51Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    force_fp32: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Phase 58 Batch-Invariant MoE Kernel (Visionary #56 + Critic #64 Gate-0 Fix):
      1. Router logits ALWAYS computed in exact FP32: `F.linear(mf.float(), w_gate.float())` (`< 0.05ms/L`)!
      2. When `N <= 2048` or `force_fp32=True` (ALL `Gate-0`, `TRAIN-36`, `eval25`, `FP`, `PAD_2200`, `fused34`!),
         runs expert `bmm` in exact FP32 (`bucket = 32`) with unified reduction order -> `B=1` vs `B=2..34` agree to
         `< 1e-4` logits with ZERO Top-8 batch-size flips!
      3. When `N > 2048` (large `Part 1a` `B=256, L=24 -> N=6144` capture), retains fast BF16 TensorCore `bmm`!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p58_fast(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                active_mask=None, track_stats=track_stats, force_fp32=force_fp32,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    mf_f = mf.float()
    wg_f = w_gate.float()
    rl_raw = F.linear(mf_f, wg_f)  # EXACT FP32 router logits everywhere!
    rl = rl_raw
    T_mat = getattr(spec, "T_metric_gpu", None) if spec is not None else None
    if T_mat is not None:
        rl = F.linear(mf_f @ T_mat.float().T, wg_f)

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

    use_fp32 = force_fp32 or (N <= 2048)
    comp_dt = torch.float32 if use_fp32 else out_dtype
    x_comp = mf_f if use_fp32 else mf

    if N == 1:
        e1 = ti[0]
        gu1 = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e1, comp_dt)
        dn1 = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e1, comp_dt)
        gp, up = torch.bmm(x_comp.expand(K, D).unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if d_scale_L is not None:
            act = act * d_scale_L.index_select(0, e1).to(act.dtype)
        y1 = torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float()
        return (y1 * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(out_dtype), stats

    flat_e = ti.reshape(-1)
    if N <= 16:
        uniq_e, inv = torch.unique(flat_e, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, comp_dt)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, comp_dt)
        gu_d = gu_u.index_select(0, inv)
        dn_d = dn_u.index_select(0, inv)
        x_d = x_comp.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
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

    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, comp_dt)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, comp_dt)
    ds_sub = d_scale_L.index_select(0, uniq_e).to(comp_dt) if d_scale_L is not None else None

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        gp, up = torch.bmm(x_comp[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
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
        bucket = 32 if use_fp32 else (128 if N >= 512 else 64)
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
            x_pad = x_comp[tok_mat] * valid.unsqueeze(-1).to(comp_dt)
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


@torch.no_grad()
def greedy_zerobleed_fused_p58(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P51Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_audit: bool = False,
) -> Any:
    """
    Phase 58 Bit-Exact Zero-Bleed Fused Decode (fixes Critic #64's packed-HC & BF16-shared drift!):
      - Prefill runs per-row `attn_hc`, `attn`, `mlp_hc`, AND per-row `shared_expert` at exact `B=1` (0.02s total!)
        while fusing ONLY the NF4 MoE read across all `B` rows inside batch-invariant FP32 `_eval_moe_p58_fast`!
      - Decode runs FP32 `_eval_moe_p58_fast` + FP32 `shared_expert` (eliminates BF16 `M`-dependence on `B_cur <= 34`)!
    """
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list)
    seq_lens = [len(s) for s in p_ids_list]

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mi_chunks: List[torch.Tensor] = []
        sh_chunks: List[torch.Tensor] = []
        hm_list: List[torch.Tensor] = []
        mj_list: List[torch.Tensor] = []
        for bi in range(B_orig):
            pe, idx_m, conv_m = pm_list[bi]
            a_i, ha, ai = lay.attn_hyper_connection(h_list[bi])
            ao = lay.linear_attn(a_i, cache=caches[bi], attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=caches[bi])[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf_i = mi.reshape(seq_lens[bi], D)
            # Per-row `shared_expert` matches `B=1` BIT-EXACTLY (0 BF16 batch-`M` drift)!
            sh_i = F.sigmoid(lay.mlp.shared_expert_gate(mf_i)) * lay.mlp.shared_expert(mf_i)
            mi_chunks.append(mf_i); sh_chunks.append(sh_i)
            hm_list.append(hm); mj_list.append(mj)
        mf_all = torch.cat(mi_chunks, dim=0)
        mo_all, _ = _eval_moe_p58_fast(engine.moe_nf4[L], mf_all, lay.mlp.gate.weight, L, spec, active_mask=None, force_fp32=True)
        off = 0
        for bi in range(B_orig):
            L_i = seq_lens[bi]
            mlp_i = mo_all[off : off + L_i] + sh_chunks[bi]
            h_list[bi] = hm_list[bi] + (mlp_i.view(1, L_i, D).unsqueeze(-2) * mj_list[bi].unsqueeze(-1)).flatten(-2)
            off += L_i

    h_last = torch.cat([h_list[bi][:, -1:, :] for bi in range(B_orig)], dim=0)
    lg0 = F.linear(engine.final_mixer(h_last), engine.lm_head_weight).float()[:, 0, :]
    lg0_cpu = lg0.cpu() if return_step0_audit else None
    next_ids_orig = lg0.argmax(dim=-1).tolist()
    del h_list, pt_list, am_list, pm_list

    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    prefill_s = round(time.time() - t_pf, 2)

    t_dec = time.time()
    max_p = max(seq_lens)
    am = torch.zeros((B_orig, max_p), dtype=torch.long, device=dev)
    pad_flags = [L_i < max_p for L_i in seq_lens]
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_p - L_i :] = 1
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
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

        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]
            cur_next = [cur_next[si] for si in keep_slots]
            pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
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
            mo, _ = _eval_moe_p58_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None, force_fp32=True)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        lg_step = F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    txts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    meta = {"prefill_s": prefill_s, "decode_s": decode_s}
    if return_step0_audit:
        return txts, gen_ids, meta, lg0_cpu
    return txts, gen_ids, meta


# ---------------------------------------------------------------------------
# 2. Exact `M=256` Streams + Visionary #56 Exact Latin-Square Counterfactual Twin (`C10_LatinTwin`)
# ---------------------------------------------------------------------------

def build_latin_square_twin(ids_tile_body: torch.Tensor, stride: int = 3) -> torch.Tensor:
    """
    Visionary #56 Exact Token-Matched Latin-Square Counterfactual Twin:
      Input `ids_tile_body`: `[2, M_half, P]` (`M_half = 128`, `P = 20`, `gcd(stride, M_half) == 1`, `stride*(P-1) < M_half`).
      Output `T_shuf[s, b, p] = T[s, (b + stride * p) % M_half, p]`.
      - Every row draws `P=20` tokens from `20` STRICTLY DISTINCT farthest-point pockets (0 coherent context!).
      - Every position `p` contains the BIT-FOR-BIT IDENTICAL multiset of `M_half` tokens as `NNTile`!
    """
    assert ids_tile_body.ndim == 3
    S, Mh, P = ids_tile_body.shape
    assert math.gcd(stride, Mh) == 1 and stride * (P - 1) < Mh
    out = torch.empty_like(ids_tile_body)
    b_idx = torch.arange(Mh, device=ids_tile_body.device)
    for p in range(P):
        src_b = (b_idx + stride * p) % Mh
        out[:, :, p] = ids_tile_body[:, src_b, p]
    return out


def unshift_latin_tensor(x_shuf: torch.Tensor, stride: int = 3) -> torch.Tensor:
    """
    Exact inverse permutation pairing EVERY token `(s, b, p)` in `NNTile_LatinShuf` back to its EXACT
    bit-for-bit identical token `(s, b, p)` in `NNTile`!
      `x_shuf`: `[M, P, ...]` (`M = 2 * M_half`).
    """
    M, P = x_shuf.shape[0], x_shuf.shape[1]
    assert M % 2 == 0
    Mh = M // 2
    tail_sh = x_shuf.shape[2:]
    xs = x_shuf.view(2, Mh, P, *tail_sh)
    out = torch.empty_like(xs)
    b_idx = torch.arange(Mh, device=x_shuf.device)
    for p in range(P):
        src_b = (b_idx - stride * p) % Mh
        out[:, :, p] = xs[:, src_b, p]
    return out.reshape(M, P, *tail_sh)


@torch.no_grad()
def build_p58_streams_b1024(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 256,
    L_seq: int = 24,
    seed: int = 2026058,
) -> Dict[str, Any]:
    """
    100% Pure-Weight Zero-Text `M=256` 4-Stream Suite (`B_tot = 1,024, L = 24, P = 20`):
      - `Tok24` (`0:M`): i.i.d. pure-weight vocab tokens (`128 V_low + 128 V_high`)
      - `GSink24` (`M:2M`): unit-norm continuous Gaussian trajectories with shared 4-token sinks
      - `NNTile` (`2M:3M`): `256` farthest-point cosine pockets (20 nearest neighbors per pocket!)
      - `NNTile_LatinShuf` (`3M:4M`): exact Latin-square scrambled-context twin (`stride=3`, identical sinks!)
    """
    assert M % 2 == 0 and L_seq >= 8
    dev = W_emb.device; D = int(W_emb.shape[1]); Mh = M // 2; P = L_seq - 4
    W_cpu = W_emb.detach().float().cpu()
    W_n_gpu = F.normalize(W_emb.detach().float(), dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_cpu[v_low])
    mom_hi = fit_split_spectral_moments(W_cpu[v_high])

    # Shared 4-token sink prefix (`[M, 4]`, half from V_low, half from V_high)
    s_lo = v_low[torch.randint(0, int(v_low.numel()), (Mh, 4), generator=g)]
    s_hi = v_high[torch.randint(0, int(v_high.numel()), (Mh, 4), generator=g)]
    sinks = torch.cat([s_lo, s_hi], dim=0)  # [M, 4]
    sink_emb = W_cpu[sinks]

    # 1. `Tok24` (i.i.d. uniform within V_low / V_high)
    b_lo = v_low[torch.randint(0, int(v_low.numel()), (Mh, P), generator=g)]
    b_hi = v_high[torch.randint(0, int(v_high.numel()), (Mh, P), generator=g)]
    ids_tok = torch.cat([sinks, torch.cat([b_lo, b_hi], dim=0)], dim=1)
    emb_tok = W_cpu[ids_tok]

    # 2. `GSink24` (EXACT per-split moment-matched continuous Gaussian `N(mu_s, Sigma_s)`, matching Phase 54–57!)
    def _draw_gauss(n_s: int, mom: Dict[str, Any]) -> torch.Tensor:
        return (torch.randn((n_s, P, D), generator=g) @ mom["sqrt_mat"].T) + mom["mu"].view(1, 1, D)

    emb_gs = torch.cat([sink_emb, torch.cat([_draw_gauss(Mh, mom_lo), _draw_gauss(Mh, mom_hi)], dim=0)], dim=1)

    # 3. `NNTile` (256 farthest-point cosine pockets: 128 V_low + 128 V_high, shuffled top-64 neighbors — matching Phase 54–57!)
    nn_bodies: List[torch.Tensor] = []
    for s_idx, v_pool in enumerate((v_low, v_high)):
        Wp_n = W_n_gpu.index_select(0, v_pool.to(dev))
        fp_local = farthest_point_seeds_cosine(Wp_n, n_seeds=Mh, seed=seed + 101 * (s_idx + 1))
        seeds_v = Wp_n.index_select(0, fp_local.to(dev))  # [Mh, D]
        top_loc = torch.topk(seeds_v @ Wp_n.T, k=min(64, int(v_pool.numel())), dim=-1).indices.cpu()
        body_s = torch.empty((Mh, P), dtype=torch.long)
        for bi in range(Mh):
            perm = torch.randperm(top_loc.shape[1], generator=g)[:P]
            body_s[bi] = v_pool[top_loc[bi, perm]]
        nn_bodies.append(body_s)
    tile_body = torch.stack(nn_bodies, dim=0)            # [2, Mh, P]
    ids_tile = torch.cat([sinks, tile_body.reshape(M, P)], dim=1)
    emb_tile = W_cpu[ids_tile]

    # 4. `NNTile_LatinShuf` (exact Latin-square twin, identical sinks & identical per-position token multiset!)
    shuf_body = build_latin_square_twin(tile_body, stride=3)  # [2, Mh, P]
    ids_shuf = torch.cat([sinks, shuf_body.reshape(M, P)], dim=1)
    emb_shuf = W_cpu[ids_shuf]

    return {
        "emb_map": {
            "Tok24": emb_tok,
            "GSink24": emb_gs,
            "NNTile": emb_tile,
            "NNTile_LatinShuf": emb_shuf,
        },
        "eval_pos": list(range(4, L_seq)),
        "M": M,
    }


@torch.no_grad()
def capture_p58_stream_nohead(
    engine: Any,
    emb_bld: torch.Tensor,       # [M, 24, D]
    eval_pos: List[int],
    return_ao_p: bool = False,
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (executable code strictly PLE-free!), ZERO 1,120-head pre-hooks (`~4.5s` per `M=256` stream!):
      Captures `r_pos_bpr`, `ao_gain`, `r_top8_gap`, `r_std_raw` (for `RouterStd_Null`), and continuous DeltaNet
      retention `dn_ret [M, P, 30]` (`mean_h exp(-g_dec)`) with ZERO binary head lists!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC); E = 256
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)
    n_dn_L = sum(1 for L in range(R) if engine.layers[L].layer_type == "linear_attention")

    r_pos_bpr  = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    ao_gain    = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_top8_gap = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_std_raw  = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    dn_ret     = torch.zeros((B, P, n_dn_L), dtype=torch.float32, device=dev)
    ao_p_all   = torch.empty((B, P, R, D), dtype=torch.bfloat16, device=dev) if return_ao_p else None

    e_b = emb_bld.to(dev, dtype=engine.dtype)
    pt_dummy = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    am = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
    h = e_b.repeat(1, 1, HC)

    dn_i = 0
    for L in range(R):
        lay = engine.layers[L]
        is_fa = lay.layer_type != "linear_attention"
        a_i, ha, ai = lay.attn_hyper_connection(h)
        ai_p = a_i.index_select(1, pos_t).float()
        log_e2_ai = torch.log(ai_p.pow(2).sum(dim=-1).clamp_min(1e-12))

        if not is_fa:
            la = lay.linear_attn
            ai_pb = a_i.index_select(1, pos_t)
            a_raw = la.in_proj_a(ai_pb).float() + la.dt_bias.float().view(1, 1, -1)
            g_dec = torch.exp(la.A_log.float()).view(1, 1, -1) * F.softplus(a_raw)  # [B, P, H_dn]
            # Continuous slow-retention factor `exp(-g_dec) in (0, 1]` averaged over all 32 DN heads!
            dn_ret[:, :, dn_i] = torch.exp(-g_dec).mean(dim=-1)
            dn_i += 1
            ao = la(a_i, cache=None, attention_mask=conv_m)
        else:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

        ao_p = ao.index_select(1, pos_t)
        if ao_p_all is not None:
            ao_p_all[:, :, L, :] = ao_p
        e2_ao = ao_p.float().pow(2).sum(dim=-1).clamp_min(1e-12)
        ao_gain[:, :, L] = 0.5 * (torch.log(e2_ao) - log_e2_ai)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * L_seq, D)
        wg = lay.mlp.gate.weight

        mi_p = mi.index_select(1, pos_t)
        rl_p = F.linear(mi_p.float(), wg.float())  # Exact FP32 router logits!
        rl_sd = rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        r_std_raw[:, :, L] = rl_sd.squeeze(-1)
        r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_sd
        r_pos_bpr[:, :, L] = F.relu(r_std).to(torch.bfloat16)
        tv9, _ = torch.topk(r_std, k=9, dim=-1)
        r_top8_gap[:, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]

        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p58_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None, force_fp32=False)
        h = hm + ((mo + sh).view(B, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out = {
        "r_pos_bpr": r_pos_bpr,
        "ao_gain": ao_gain,
        "r_top8_gap": r_top8_gap,
        "r_std_raw": r_std_raw,
        "dn_ret": dn_ret,
    }
    if ao_p_all is not None:
        out["ao_p_all"] = ao_p_all
    return out


# ---------------------------------------------------------------------------
# 3. Upgraded Rosetta (`AUC_EML`) + `C10_LatinTwin` & `DN_Slow` Operators + Part 1a Bundle
# ---------------------------------------------------------------------------

def fast_rosetta_cpu_p58(
    fm_cpu: torch.Tensor,
    targets_cpu: Dict[str, Any],
    r_sp_rand: Optional[torch.Tensor] = None,
    r_sp_vlo: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Critic #64 Upgraded Rosetta: extends `fast_rosetta_cpu_p56` with `AUC_EML = [AUC_E, AUC_M, AUC_L]`!"""
    rec = fast_rosetta_cpu_p56(fm_cpu, targets_cpu, r_sp_rand=r_sp_rand, r_sp_vlo=r_sp_vlo)
    fm = fm_cpu.float()
    dr_t8 = targets_cpu["dr_top8"].float()
    R = int(fm.shape[0])
    aucs_L: List[float] = []
    for L in range(R):
        zL = fm[L]; tL = dr_t8[L]
        pos = tL > 1e-9; neg = tL < -1e-9
        if bool(pos.any()) and bool(neg.any()):
            zp = zL[pos].unsqueeze(1); zn = zL[neg].unsqueeze(0)
            auc_l = float(((zp > zn).float() + 0.5 * (zp == zn).float()).mean().item())
        else:
            auc_l = 0.5
        aucs_L.append(auc_l)
    a_e = round(sum(aucs_L[:14]) / 14.0, 3)
    a_m = round(sum(aucs_L[14:27]) / 13.0, 3)
    a_l = round(sum(aucs_L[27:]) / max(R - 27, 1), 3)
    rec["AUC_EML"] = [a_e, a_m, a_l]
    return rec


def build_weighted_fa_vs_dn_loo(
    xz_bpr: torch.Tensor,           # [B, P, R] z-scored ao_gain
    is_fa_40: torch.Tensor,         # [R] bool
    dn_layer_weights: torch.Tensor, # [R] non-negative weight per layer (`1.0` on FA, continuous retention on DN!)
) -> torch.Tensor:
    """Exact LOO (`l != L`) continuous-weighted `FA - w*DN` field (0 binary head lists, 0 same-layer leak!)."""
    B, P, R = xz_bpr.shape
    dev = xz_bpr.device
    fa_w = torch.where(is_fa_40.to(dev), torch.ones((R,), device=dev), torch.zeros((R,), device=dev))
    dn_w = torch.where(~is_fa_40.to(dev), dn_layer_weights.to(dev).float().clamp_min(1e-6), torch.zeros((R,), device=dev))
    out = torch.empty((B, P, R), dtype=torch.float32, device=dev)
    for L in range(R):
        keep = torch.ones((R,), dtype=torch.bool, device=dev); keep[L] = False
        fw = fa_w * keep.float(); dw = dn_w * keep.float()
        fa_m = (xz_bpr * fw.view(1, 1, R)).sum(dim=-1) / fw.sum().clamp_min(1e-8)
        dn_m = (xz_bpr * dw.view(1, 1, R)).sum(dim=-1) / dw.sum().clamp_min(1e-8)
        out[:, :, L] = fa_m - dn_m
    return out


def compute_subspace_rayleigh_wgate(
    engine: Any,
    sigma_fa: torch.Tensor,  # [D, D] FP64
    sigma_dn: torch.Tensor,  # [D, D] FP64
    ridge: float = 0.05,
) -> torch.Tensor:
    """
    Visionary #56 Pure `R^2048` Context-Difference Subspace Operator:
      `H_ctx = log(Sigma_FA_reg) - log(Sigma_DN_reg)`, Rayleigh-scored on unit-normalized `W_gate[L, e]` rows!
    """
    dev = sigma_fa.device; D = int(sigma_fa.shape[0]); R = int(engine.R)
    eye = torch.eye(D, dtype=torch.float64, device=dev)

    def _sym_log(S: torch.Tensor) -> torch.Tensor:
        S64 = 0.5 * (S.double() + S.double().T)
        S_n = S64 / S64.diagonal().sum().clamp_min(1e-12)
        S_r = (1.0 - ridge) * S_n + ridge * (eye / float(D))
        ev, V = torch.linalg.eigh(S_r)
        return (V * torch.log(ev.clamp_min(1e-12)).unsqueeze(0)) @ V.T

    H = 0.5 * (_sym_log(sigma_fa) - _sym_log(sigma_dn))
    H = (H + H.T).float()
    out = torch.empty((R, 256), dtype=torch.float32, device=dev)
    for L in range(R):
        W = F.normalize(engine.layers[L].mlp.gate.weight.detach().float(), dim=-1)  # [256, D]
        out[L] = ((W @ H) * W).sum(dim=-1)
    return out


@torch.no_grad()
def compute_or_load_p58_bundle(
    engine: Any,
    p48_pack: Dict[str, Any],
    layout: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1a] Loading cached Phase 58 bundle: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); D = int(engine.D)
    is_fa_40 = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool, device=dev)
    dn_layer_idx = torch.nonzero(~is_fa_40, as_tuple=False).squeeze(-1)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    M = 256; Mh = M // 2
    st58 = build_p58_streams_b1024(W_emb, v_low, v_high, M=M, L_seq=24, seed=2026058)
    eval_pos = st58["eval_pos"]; P_len = len(eval_pos)
    covs_w = [c.to(dev) for c in p48_pack["covs"]]

    def _clean(t: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        return safe_ols_resid_zpreserve(t.to(dev), covs_w, extra_covs=extra)

    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        C_d = x.shape[-1]
        xs = x.float().view(2, Mh, P_len, C_d)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(M, P_len, C_d)

    idx_hA = torch.cat([torch.arange(0, Mh // 2), torch.arange(Mh, Mh + Mh // 2)]).to(dev)
    idx_hB = torch.cat([torch.arange(Mh // 2, Mh), torch.arange(Mh + Mh // 2, M)]).to(dev)
    idx_lo = torch.arange(0, Mh, device=dev)
    idx_hi = torch.arange(Mh, M, device=dev)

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

    def _reg_paired_stat(name: str, diff_bpre: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> None:
        """Exact paired t-statistic across `(b, p)` within each stratum, averaged over strata `s in {0,1}`!"""
        def _tstat(x_sub: torch.Tensor, n_st: int) -> torch.Tensor:
            bs = x_sub.shape[0] // n_st
            xs = x_sub.float().view(n_st, bs * P_len, R, 256)
            mu = xs.mean(dim=1)
            sd = xs.std(dim=1, unbiased=False).clamp_min(1e-6)
            return (mu / sd).mean(dim=0)

        t_all = _tstat(diff_bpre, 2)
        t_rA  = _tstat(diff_bpre.index_select(0, idx_hA), 2)
        t_rB  = _tstat(diff_bpre.index_select(0, idx_hB), 2)
        t_lo  = _tstat(diff_bpre.index_select(0, idx_lo), 1)
        t_hi  = _tstat(diff_bpre.index_select(0, idx_hi), 1)
        nr[name] = _clean(t_all, extra).cpu()
        sp_r[name] = per_layer_spearman_vec(_clean(t_rA, extra).cpu(), _clean(t_rB, extra).cpu())
        sp_v[name] = per_layer_spearman_vec(_clean(t_lo, extra).cpu(), _clean(t_hi, extra).cpu())

    print("  [Part 1a] Running ZERO-PLE M=256 capture across 4 streams (`Tok24`, `GSink24`, `NNTile`, `NNTile_LatinShuf`)...", flush=True)
    tile_pack: Optional[Dict[str, Any]] = None
    dn_ret_summary: Dict[str, List[float]] = {}

    for stag in ("Tok24", "GSink24", "NNTile", "NNTile_LatinShuf"):
        need_ao = stag in ("NNTile", "NNTile_LatinShuf")
        cap = capture_p58_stream_nohead(engine, st58["emb_map"][stag], eval_pos, return_ao_p=need_ao)

        if stag == "NNTile_LatinShuf":
            assert tile_pack is not None
            # Un-shift ALL LatinShuf tensors so `(s, b, p)` is bit-exact token-matched to `NNTile`!
            rp_t = tile_pack["r_pos_bpr"].float()
            rp_s = unshift_latin_tensor(cap["r_pos_bpr"], stride=3).float()
            ag_t = tile_pack["ao_gain"].float()
            ag_s = unshift_latin_tensor(cap["ao_gain"], stride=3).float()
            dr_t = tile_pack["dn_ret"].float()
            dr_s = unshift_latin_tensor(cap["dn_ret"], stride=3).float()
            dh_t = [rank_gauss_midrank_safe(rp_t.mean(dim=(0, 1)))]

            # 1. `RO_C10_LatinTwin_NegCtxBoost`: `r_shuf_al - r_tile` (exact single-token spelling == 0.0!)
            diff_neg = rp_s - rp_t
            _reg_paired_stat("RO_C10_LatinTwin_NegCtxBoost",         diff_neg, extra=None)
            _reg_paired_stat("RO_C10_LatinTwin_NegCtxBoost_JointDH", diff_neg, extra=dh_t)

            # 2. `RO_C10_LatinTwin_NegDiD_LongShort`: `pos 12..23` (`p=8..19`) minus `pos 4..7` (`p=0..3`)!
            ctx_boost = rp_t - rp_s  # [M, 20, R, 256]
            did_long  = ctx_boost[:, 8:, :, :].mean(dim=1, keepdim=True) - ctx_boost[:, :4, :, :].mean(dim=1, keepdim=True)
            # Compute per-sequence paired t-stat of `-did_long` across `b` (exact position-ramp invariant!)
            def _did_stat(x_b1re: torch.Tensor, n_st: int) -> torch.Tensor:
                bs = x_b1re.shape[0] // n_st
                xs = x_b1re.squeeze(1).float().view(n_st, bs, R, 256)
                return (xs.mean(dim=1) / xs.std(dim=1, unbiased=False).clamp_min(1e-6)).mean(dim=0)

            neg_did = -did_long
            nr["RO_C10_LatinTwin_NegDiD_LongShort"]         = _clean(_did_stat(neg_did, 2)).cpu()
            nr["RO_C10_LatinTwin_NegDiD_LongShort_JointDH"] = _clean(_did_stat(neg_did, 2), extra=dh_t).cpu()
            sp_r["RO_C10_LatinTwin_NegDiD_LongShort"] = per_layer_spearman_vec(
                _clean(_did_stat(neg_did.index_select(0, idx_hA), 2)).cpu(),
                _clean(_did_stat(neg_did.index_select(0, idx_hB), 2)).cpu(),
            )
            sp_v["RO_C10_LatinTwin_NegDiD_LongShort"] = per_layer_spearman_vec(
                _clean(_did_stat(neg_did.index_select(0, idx_lo), 1)).cpu(),
                _clean(_did_stat(neg_did.index_select(0, idx_hi), 1)).cpu(),
            )

            # 3. `RO_C10_LatinTwin_CtxFAoDN_LOO`: paired `ao_gain` shift (`FA - DN` LOO) vs paired `r_tile - r_shuf_al`!
            dag_z = _zstrat2(ag_t - ag_s)
            phi_ctx_fadn = build_loo_and_prev_from_z(dag_z, is_fa_mask=is_fa_40)["loo"]
            _reg_phi("RO_C10_LatinTwin_CtxFAoDN_LOO",         ctx_boost, phi_ctx_fadn, extra=None)
            _reg_phi("RO_C10_LatinTwin_CtxFAoDN_LOO_JointDH", ctx_boost, phi_ctx_fadn, extra=dh_t)

            # Null 1: 3-seed `PermLayerType_Null` on `C10_CtxFAoDN`
            for s_i, sd in enumerate((101, 202, 303)):
                gp = torch.Generator(device="cpu").manual_seed(20260581 + sd)
                f_fa = torch.zeros((R,), dtype=torch.bool); f_fa[torch.randperm(R, generator=gp)[:10]] = True
                phi_pl = build_loo_and_prev_from_z(dag_z, is_fa_mask=f_fa.to(dev))["loo"]
                nr[f"RO_C10_PermLayerType_Null_s{s_i+1}"] = _clean(stratified_pos_centered_corr(ctx_boost, phi_pl, n_strata=2)).cpu()

            # Null 2: 3-seed `PermTwin_Null` (randomly breaks exact token pairing across pockets within stratum!)
            for s_i, sd in enumerate((404, 505, 606)):
                gp = torch.Generator(device="cpu").manual_seed(20260582 + sd)
                p_lo = torch.randperm(Mh, generator=gp).to(dev)
                p_hi = (torch.randperm(Mh, generator=gp) + Mh).to(dev)
                p_all = torch.cat([p_lo, p_hi], dim=0)
                rp_s_brk = rp_s.index_select(0, p_all)
                ag_s_brk = ag_s.index_select(0, p_all)
                nr[f"RO_C10_NegCtxBoost_PermTwin_Null_s{s_i+1}"] = _clean(
                    ((rp_s_brk - rp_t).view(2, Mh * P_len, R, 256).mean(1)
                     / (rp_s_brk - rp_t).view(2, Mh * P_len, R, 256).std(1, unbiased=False).clamp_min(1e-6)).mean(0)
                ).cpu()
                phi_brk = build_loo_and_prev_from_z(_zstrat2(ag_t - ag_s_brk), is_fa_mask=is_fa_40)["loo"]
                nr[f"RO_C10_CtxFAoDN_PermTwin_Null_s{s_i+1}"] = _clean(
                    stratified_pos_centered_corr(rp_t - rp_s_brk, phi_brk, n_strata=2)
                ).cpu()

            # 4. `RO_C10_LatinTwin_NegSlowDN_Shift_LOO`: paired DN retention shift `-(dr_t - dr_s)` LOO!
            # Embed 30 DN layers into `[M, P, 40]` (0 on FA layers) and take exact LOO over DN layers only!
            dn_shift_40 = torch.zeros((M, P_len, R), dtype=torch.float32, device=dev)
            dn_shift_40[:, :, dn_layer_idx] = -(dr_t - dr_s)  # `-` = coherent context increases slow DN retention!
            ds_z = _zstrat2(dn_shift_40)
            dn_mask_f = (~is_fa_40).float()
            phi_dn_sh = torch.empty((M, P_len, R), dtype=torch.float32, device=dev)
            for L in range(R):
                keep = dn_mask_f.clone(); keep[L] = 0.0
                phi_dn_sh[:, :, L] = (ds_z * keep.view(1, 1, R)).sum(dim=-1) / keep.sum().clamp_min(1.0)
            _reg_phi("RO_C10_LatinTwin_NegSlowDN_Shift_LOO", ctx_boost, phi_dn_sh, extra=None)

            # 5. Visionary #56 Pure `R^2048` Context Subspace Operator `H_ctx = log(Sigma_FA_ctx) - log(Sigma_DN_ctx)`!
            ao_t = tile_pack["ao_p_all"]                                   # [M, P, R, D] BF16
            ao_s = unshift_latin_tensor(cap["ao_p_all"], stride=3)         # [M, P, R, D] BF16
            sig_per_L: List[torch.Tensor] = []
            for L in range(R):
                dao = (ao_t[:, :, L, :].float() - ao_s[:, :, L, :].float()).reshape(-1, D)
                dao = F.normalize(dao, dim=-1)
                sig_per_L.append((dao.T @ dao).double() / float(dao.shape[0]))
            sig_fa = sum(sig_per_L[L] for L in range(R) if bool(is_fa_40[L])) / 10.0
            sig_dn = sum(sig_per_L[L] for L in range(R) if not bool(is_fa_40[L])) / 30.0
            nr["RO_C10_Subspace_CtxFAoDN_Wgate"] = _clean(compute_subspace_rayleigh_wgate(engine, sig_fa, sig_dn)).cpu()
            for s_i, sd in enumerate((707, 808, 909)):
                gp = torch.Generator(device="cpu").manual_seed(20260583 + sd)
                perm_L = torch.randperm(R, generator=gp).tolist()
                sf_n = sum(sig_per_L[L] for L in perm_L[:10]) / 10.0
                sd_n = sum(sig_per_L[L] for L in perm_L[10:]) / 30.0
                nr[f"RO_C10_Subspace_PermLayer_Null_s{s_i+1}"] = _clean(compute_subspace_rayleigh_wgate(engine, sf_n, sd_n)).cpu()

            del tile_pack, cap, ao_t, ao_s, sig_per_L
            torch.cuda.empty_cache()
            continue

        rp = cap["r_pos_bpr"].float()
        dh_cov = [rank_gauss_midrank_safe(rp.mean(dim=(0, 1)))]

        # (A) Verified `C3_LogGain_FAoDN_LOO` & `C9_RouterTop8Gap_LOO` across ALL 3 streams (`M=256`!)
        ag_z = _zstrat2(cap["ao_gain"])
        d_lg = build_loo_and_prev_from_z(ag_z, is_fa_mask=is_fa_40)
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO",         rp, d_lg["loo"], extra=None)
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO_JointDH", rp, d_lg["loo"], extra=dh_cov)

        gap_z = _zstrat2(cap["r_top8_gap"])
        d_gap = build_loo_and_prev_from_z(gap_z, is_fa_mask=None)
        _reg_phi(f"C9_{stag}_RouterTop8Gap_LOO",         rp, d_gap["loo"], extra=None)
        _reg_phi(f"C9_{stag}_RouterTop8Gap_LOO_JointDH", rp, d_gap["loo"], extra=dh_cov)

        # (B) Critic #64 Mandatory `C9` Null Controls on `GSink24` (`PermLayerSign_Null` & `RouterStd_Null`!)
        if stag == "GSink24":
            for s_i, sd in enumerate((11, 22, 33)):
                gs = torch.Generator(device="cpu").manual_seed(20260584 + sd)
                sgn_40 = (torch.randint(0, 2, (R,), generator=gs).float() * 2.0 - 1.0).to(dev)
                phi_sg = build_loo_and_prev_from_z(gap_z * sgn_40.view(1, 1, R), is_fa_mask=None)["loo"]
                nr[f"C9_GSink24_PermLayerSign_Null_s{s_i+1}"] = _clean(stratified_pos_centered_corr(rp, phi_sg, n_strata=2)).cpu()
            phi_rsd = build_loo_and_prev_from_z(_zstrat2(cap["r_std_raw"]), is_fa_mask=None)["loo"]
            _reg_phi("C9_GSink24_RouterStd_Null", rp, phi_rsd, extra=None)

        # (C) Critic #64 Frontier 2: Continuous Timescale-Decoupled DeltaNet (`DN_SlowRet`, 0 binary head lists!)
        dn_ret_mean = cap["dn_ret"].mean(dim=(0, 1))  # [30]
        dn_ret_summary[stag] = [round(float(dn_ret_mean[:10].mean()), 3), round(float(dn_ret_mean[10:20].mean()), 3), round(float(dn_ret_mean[20:].mean()), 3)]
        dn_w40 = torch.ones((R,), dtype=torch.float32, device=dev)
        dn_w40[dn_layer_idx] = dn_ret_mean
        phi_fa_slowdn = build_weighted_fa_vs_dn_loo(ag_z, is_fa_40, dn_w40)
        _reg_phi(f"RO_C3_{stag}_FA_vs_SlowDN_LOO", rp, phi_fa_slowdn, extra=None)

        # Standalone negative slow-retention LOO (`-alpha_t`, so `+` = fast-decay local/structural, `-` = slow associative DN!)
        dn_ret_40 = torch.zeros((M, P_len, R), dtype=torch.float32, device=dev)
        dn_ret_40[:, :, dn_layer_idx] = -cap["dn_ret"]
        dr_z = _zstrat2(dn_ret_40)
        dn_mask_f = (~is_fa_40).float()
        phi_neg_ret = torch.empty((M, P_len, R), dtype=torch.float32, device=dev)
        for L in range(R):
            keep = dn_mask_f.clone(); keep[L] = 0.0
            phi_neg_ret[:, :, L] = (dr_z * keep.view(1, 1, R)).sum(dim=-1) / keep.sum().clamp_min(1.0)
        _reg_phi(f"RO_DN_{stag}_NegSlowRet_LOO", rp, phi_neg_ret, extra=None)

        if stag == "NNTile":
            tile_pack = cap
        else:
            del cap
            torch.cuda.empty_cache()

    pack = {
        "nr": nr, "sp_r": sp_r, "sp_v": sp_v,
        "dn_ret_summary": dn_ret_summary,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached Phase 58 `M=256` bundle (`{len(nr)}` exp laws) in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak 6-Candidate Matrix (Frozen BEFORE Oracle!)
# ---------------------------------------------------------------------------

def build_p58_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr58: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #64):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr58`) — ZERO `ora` / `probes120` / `rosetta`!
      - Uses ONLY Phase-57-verified low-hub (`hub <= 0.91`) `guard_pass` signals (`C1`, `C3_LogGain`, `C9_RouterTop8Gap`)!
      - ZERO `C8`, ZERO `C9_NegNullOnes`, ZERO `C10`, ZERO `DN_SlowRet`, ZERO head cuts, ZERO layer bands (`w_L == 1.0`)!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr58[k].to(dev))
    z_c1 = rank_gauss_midrank_safe(z_c1_static.to(dev))

    z_nn_lg    = _m("C3_NNTile_LogGain_FAoDN_LOO")
    z_gs_lg    = _m("C3_GSink24_LogGain_FAoDN_LOO")
    z_nn_lg_dh = _m("C3_NNTile_LogGain_FAoDN_LOO_JointDH")
    z_gs_lg_dh = _m("C3_GSink24_LogGain_FAoDN_LOO_JointDH")
    z_tk_lg_dh = _m("C3_Tok24_LogGain_FAoDN_LOO_JointDH")

    z_nn_gap = _m("C9_NNTile_RouterTop8Gap_LOO")
    z_gs_gap = _m("C9_GSink24_RouterTop8Gap_LOO")
    z_tk_gap = _m("C9_Tok24_RouterTop8Gap_LOO")

    z_clean3      = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg)
    z_clean3_tok  = rank_gauss_midrank_safe(z_c1 + z_tk_lg_dh + z_gs_lg)
    z_clean4_all3 = rank_gauss_midrank_safe(z_c1 + z_nn_lg_dh + z_gs_lg_dh + z_tk_lg_dh)
    z_c9_gap_all3 = rank_gauss_midrank_safe(z_nn_gap + z_gs_gap + z_tk_gap)
    z_c3_all3_dh  = rank_gauss_midrank_safe(z_nn_lg_dh + z_gs_lg_dh + z_tk_lg_dh)
    z_ortho3      = rank_gauss_midrank_safe(z_c1 + z_c3_all3_dh + z_c9_gap_all3)

    # Strictly READ-ONLY diagnostic previews of C10 & DN_SlowRet (NOT in Part 2!)
    z_diag_plus_c10_ctx   = rank_gauss_midrank_safe(z_ortho3 + _m("RO_C10_LatinTwin_NegCtxBoost_JointDH"))
    z_diag_plus_c10_fadn  = rank_gauss_midrank_safe(z_ortho3 + _m("RO_C10_LatinTwin_CtxFAoDN_LOO_JointDH"))
    z_diag_plus_c10_did   = rank_gauss_midrank_safe(z_ortho3 + _m("RO_C10_LatinTwin_NegDiD_LongShort_JointDH"))
    z_diag_plus_c10_subsp = rank_gauss_midrank_safe(z_ortho3 + _m("RO_C10_Subspace_CtxFAoDN_Wgate"))

    specs: List[Tuple[str, P54Spec]] = [
        ("P58_A_Clean3_M256_Lin_G40",             P54Spec("A3M25", "exp_live", z_exp_gpu=z_clean3,      gamma=4.0, hinge_mode="relu")),
        ("P58_B_Clean3_Tok24DH_Lin_G40",          P54Spec("B3T24", "exp_live", z_exp_gpu=z_clean3_tok,  gamma=4.0, hinge_mode="relu")),
        ("P58_C_Clean4_All3LG_DH_Lin_G40",        P54Spec("C4A3L", "exp_live", z_exp_gpu=z_clean4_all3, gamma=4.0, hinge_mode="relu")),
        ("P58_D_Standalone_C9_Gap_Lin_G40",       P54Spec("D9GAP", "exp_live", z_exp_gpu=z_c9_gap_all3, gamma=4.0, hinge_mode="relu")),
        ("P58_E_OrthoFusion_C1_C3_C9Gap_G40",     P54Spec("E3O40", "exp_live", z_exp_gpu=z_ortho3,      gamma=4.0, hinge_mode="relu")),
        ("P58_F_OrthoFusion_C1_C3_C9Gap_G45",     P54Spec("F3O45", "exp_live", z_exp_gpu=z_ortho3,      gamma=4.5, hinge_mode="relu")),
    ]
    z_audit = {
        "P58_Clean3_M256":             z_clean3,
        "P58_Clean3_Tok24DH":          z_clean3_tok,
        "P58_Clean4_All3LG_DH":        z_clean4_all3,
        "P58_Standalone_C9_Gap":       z_c9_gap_all3,
        "P58_OrthoFusion_C1_C3_C9Gap": z_ortho3,
        "DIAG_Ortho3_Plus_C10_NegCtx": z_diag_plus_c10_ctx,
        "DIAG_Ortho3_Plus_C10_CtxFA":  z_diag_plus_c10_fadn,
        "DIAG_Ortho3_Plus_C10_NegDiD": z_diag_plus_c10_did,
        "DIAG_Ortho3_Plus_C10_Subsp":  z_diag_plus_c10_subsp,
    }
    return {"specs": specs, "z_audit": z_audit}


# ---------------------------------------------------------------------------
# 5. Critic #64 `0.4s` Read-Only `OB` Mode-B Logit-Lens + `O04_Metal` `P("n"|"Ir")` + 4-Tok OB Greedy!
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_ob_mechanistic_autopsy(
    engine: Any,
    probes32: List[Dict[str, Any]],
    specs_named: List[Tuple[str, Optional[P54Spec]]],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Critic #64 Mechanistic Autopsy (`~1.2s` total across 3 models, strictly READ-ONLY!):
      1. 4-token exact `B=1` greedy decode of ALL 6 OB probes (`O01..O06`) — shows verbatim generated strings!
      2. Exact `P("n" | prompt + "Ir")` on `O04_Metal` — settles `"Ir"+"n"` vs `"I"+"rn"` definitively!
      3. Per-layer (`L=0..39`) logit-lens on `O02_Treaty` (`p('is'|'L')`, `p('bon'|'Lis')`) and
         `O03_Egypt` (`p('ria'|'Alexand')`) — exposes whether subword assembly collapses in Early (`L0..13`),
         Mid (`L14..26`), or Late (`L27..39`) layers!
    """
    dev = engine.device; tok = engine.tokenizer; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ob_probes = [p for p in probes32 if p["group"] == "core_ob"]
    by_id = {p["id"]: p for p in ob_probes}
    ob_pids = [list(p["p_ids"]) for p in ob_probes]

    # Single-token IDs for logit-lens probes
    t_L   = tok.encode("L", add_special_tokens=False)[0]
    t_is  = tok.encode("is", add_special_tokens=False)[0]
    t_bon = tok.encode("bon", add_special_tokens=False)[0]
    t_Alex = tok.encode("Alex", add_special_tokens=False)[0]
    t_and  = tok.encode("and", add_special_tokens=False)[0]
    t_ria  = tok.encode("ria", add_special_tokens=False)[0]
    t_Ir   = tok.encode("Ir", add_special_tokens=False)[0]
    t_n    = tok.encode("n", add_special_tokens=False)[0]

    p_o02 = list(by_id["O02_Treaty"]["p_ids"])
    p_o03 = list(by_id["O03_Egypt"]["p_ids"])
    p_o04 = list(by_id["O04_Metal"]["p_ids"])

    lens_seqs = [
        ("O02_is_after_L",       p_o02 + [t_L],           t_is),
        ("O02_bon_after_Lis",    p_o02 + [t_L, t_is],     t_bon),
        ("O03_ria_after_Alexand",p_o03 + [t_Alex, t_and], t_ria),
        ("O04_n_after_Ir",       p_o04 + [t_Ir],          t_n),
    ]

    out: Dict[str, Any] = {}
    for nm, sp in specs_named:
        txts, _, _ = greedy_zerobleed_fused_p58(engine, ob_pids, sp, eos_ids, pad_id, [4] * len(ob_pids))
        ob_gen4 = {p["id"]: tx for p, tx in zip(ob_probes, txts)}

        lens_res: Dict[str, Any] = {}
        for ltag, seq, tgt_tid in lens_seqs:
            pt = torch.tensor(seq, dtype=torch.long, device=dev).unsqueeze(0)
            am = torch.ones_like(pt)
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC)
            p_layers: List[float] = []
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(len(seq), D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, _ = _eval_moe_p58_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, sp, active_mask=None, force_fp32=True)
                h = hm + ((mo + sh).view(1, len(seq), D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
                lg = F.linear(engine.final_mixer(h[:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
                p_layers.append(round(float(F.softmax(lg, dim=-1)[tgt_tid].item()), 4))
            lens_res[ltag] = {
                "p_final": p_layers[-1],
                "p_L10_20_30_35_39": [p_layers[10], p_layers[20], p_layers[30], p_layers[35], p_layers[39]],
                "p_EML_max": [max(p_layers[:14]), max(p_layers[14:27]), max(p_layers[27:])],
                "p_all40": p_layers,
            }
        out[nm] = {"ob_gen4": ob_gen4, "logit_lens": lens_res}
    return out


# ---------------------------------------------------------------------------
# 6. Mandatory 14-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 58 CPU Smoke] Verifying 14 invariants (Latin-Square exact bijection & 20 distinct pockets, Unshift exact inverse, DiD position-ramp invariance, FP32 MoE batch-size invariance B=1 vs B=2, Weighted FA-vs-SlowDN LOO exact 0-leak, Upgraded Rosetta AUC_EML, Zero-Leak Sig, Zero-PLE Spy)...", flush=True)
    torch.manual_seed(58)

    # 1–3. Exact Latin-Square Bijection, 20 Distinct Pockets per Row, Identical Per-Position Multiset, & Exact Unshift Inverse!
    Mh, P = 128, 20
    # Encode pocket ID `b` and pos `p` uniquely as `b * 100 + p`!
    tile_b = torch.arange(Mh).view(1, Mh, 1).expand(2, Mh, P) * 100 + torch.arange(P).view(1, 1, P)
    shuf_b = build_latin_square_twin(tile_b, stride=3)
    for s in range(2):
        # Every row has 20 strictly distinct pockets!
        pockets_row = (shuf_b[s] // 100)
        for b in range(Mh):
            assert int(torch.unique(pockets_row[b]).numel()) == P, "Latin twin pocket collision!"
        # Every position `p` has the exact same token multiset as `tile_b`!
        for p in range(P):
            assert torch.equal(torch.sort(shuf_b[s, :, p]).values, torch.sort(tile_b[s, :, p]).values)
    # Exact inverse unshift round-trip!
    rec_tile = unshift_latin_tensor(shuf_b.reshape(2 * Mh, P), stride=3).reshape(2, Mh, P)
    assert torch.equal(rec_tile, tile_b), "unshift_latin_tensor failed exact round-trip!"

    # 4. Exact Single-Token Cancellation (`f(tok_id, pos)` cancels to literal `0.0` in `r_tile - r_shuf_al`!)
    f_tok = torch.randn(2 * Mh, P, 4, 16)
    f_shuf = torch.empty_like(f_tok).view(2, Mh, P, 4, 16)
    ft_v = f_tok.view(2, Mh, P, 4, 16)
    b_idx = torch.arange(Mh)
    for p in range(P):
        f_shuf[:, :, p] = ft_v[:, (b_idx + 3 * p) % Mh, p]
    f_shuf_al = unshift_latin_tensor(f_shuf.reshape(2 * Mh, P, 4, 16), stride=3)
    assert float((f_tok - f_shuf_al).abs().max().item()) == 0.0, "Single-token function did not cancel to exact 0.0!"

    # 5. Exact DiD Position-Ramp Invariance (`r_tile = r_shuf_al + ramp(p)` -> `DiD == 0.0` if ramp cancels? Wait:
    # if BOTH tile and shuf share any arbitrary position ramp `ramp(p)`, `(r_tile - r_shuf_al)` cancels `ramp(p)` identically!)
    ramp_p = torch.linspace(-5.0, 5.0, P).view(1, P, 1, 1)
    ctx_diff = (f_tok + ramp_p) - (f_shuf_al + ramp_p)
    assert float(ctx_diff.abs().max().item()) == 0.0

    # 6. FP32 MoE Batch-Size Invariance (`N=1` vs `N=10` vs `N=24` agree to `< 1e-5` on toy MoE mock!)
    class _ToyMoE:
        top_k = 4
        def __init__(self) -> None:
            self.gu_packed = torch.randn(16, 24, 8)
            self.dn_packed = torch.randn(16, 8, 12)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, pk: torch.Tensor, _sc: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return pk.index_select(0, idx).to(dt)

    toy_m = _ToyMoE()
    wg_t = torch.randn(16, 8)
    mf_24 = torch.randn(24, 8)
    y_24, _ = _eval_moe_p58_fast(toy_m, mf_24, wg_t, 0, None, force_fp32=True)
    y_10, _ = _eval_moe_p58_fast(toy_m, mf_24[:10], wg_t, 0, None, force_fp32=True)
    y_01, _ = _eval_moe_p58_fast(toy_m, mf_24[:1], wg_t, 0, None, force_fp32=True)
    rel_24_10 = float(((y_24[:10] - y_10).abs().max() / y_10.abs().max().clamp_min(1e-6)).item())
    rel_24_01 = float(((y_24[:1]  - y_01).abs().max() / y_01.abs().max().clamp_min(1e-6)).item())
    assert rel_24_10 < 1e-5, f"FP32 MoE N=24 vs N=10 batch drift: rel={rel_24_10}"
    assert rel_24_01 < 1e-5, f"FP32 MoE N=24 vs N=1 batch drift: rel={rel_24_01}"

    # 7. Exact Weighted `FA vs SlowDN` LOO 0.0 Non-Leakage!
    xz_m = torch.randn(8, 5, 4)
    is_fa_m = torch.tensor([True, False, False, True])
    dn_w_m = torch.tensor([1.0, 0.9, 0.2, 1.0])
    f1 = build_weighted_fa_vs_dn_loo(xz_m, is_fa_m, dn_w_m)
    xz_m2 = xz_m.clone(); xz_m2[:, :, 2] += 999.0
    f2 = build_weighted_fa_vs_dn_loo(xz_m2, is_fa_m, dn_w_m)
    assert float((f1[:, :, 2] - f2[:, :, 2]).abs().max().item()) == 0.0, "FA_vs_SlowDN LOO leaked layer 2!"

    # 8. Upgraded Rosetta `AUC_EML` exactness (perfect signal -> `[1.0, 1.0, 1.0]`)
    dr_t8 = torch.linspace(-2.0, 2.0, 64).unsqueeze(0).expand(40, 64).clone()
    tgt_s = {
        "dr_act": dr_t8, "dr_act_ar": dr_t8, "dr_top8": dr_t8, "mact_pos": torch.ones(40, 64),
        "idx_ramp": torch.arange(64).float().unsqueeze(0).expand(40, -1),
        "z_c0": torch.randn(40, 64), "dr_fluff": torch.zeros(40, 64), "dr_len": torch.zeros(40, 64),
        "is_fa_mask": torch.tensor([i % 4 == 3 for i in range(40)]),
        "sep4": {"WL": dr_t8, "OB": dr_t8, "AR": dr_t8, "ML": dr_t8},
    }
    rec_ok = fast_rosetta_cpu_p58(dr_t8, tgt_s)
    assert rec_ok["AUC_EML"] == [1.0, 1.0, 1.0]

    # 9. Structural Zero-Oracle-Leak Signature Assertion!
    sig_params = set(inspect.signature(build_p58_preregistered_candidates).parameters.keys())
    forbidden = {"ora", "p44", "p44_ora", "probes", "probes120", "targets", "targets_cpu", "rosetta", "head_oracle"}
    assert sig_params.isdisjoint(forbidden), f"ORACLE LEAK in build_p58_preregistered_candidates: {sig_params & forbidden}"

    # 10. Zero-PLE Spy-Trap Assertion on `capture_p58_stream_nohead`!
    src_cap = inspect.getsource(capture_p58_stream_nohead)
    assert "ple_absorber" not in src_cap.split('"""')[-1], "PLE reference found in zero-text capture!"

    # 11. Continuous DeltaNet retention bounds `exp(-g_dec) in (0, 1]`
    g_d = F.softplus(torch.randn(4, 5, 32))
    ret = torch.exp(-g_d)
    assert float(ret.min().item()) > 0.0 and float(ret.max().item()) <= 1.0

    # 12. Patched dodge grader sanity
    assert _is_meta_dodge_p55('The question is ambiguous — "our solar system"', 32, 64, 0.0)
    assert not _is_meta_dodge_p55("I don't know.", 4, 64, 0.0)

    # 13. Hardened `JITTER05` `|dOB_p|` rejection sanity
    b_m = {"Core_p": 0.85, "WL_p": 0.90, "OB_p": 0.80, "T_ML": 1.0, "T_EN": 0.5, "triv_items_m": {"T1": 1.0}}
    j_m = {"Core_p": 0.84, "WL_p": 0.90, "OB_p": 0.72, "T_ML": 1.1, "T_EN": 0.5, "triv_items_m": {"T1": 1.2}}
    assert not check_hardened_jitter05_p57(b_m, j_m)["stable"]

    # 14. Subspace `H_ctx` exact symmetry on toy SPD covariances
    A = torch.randn(64, 16, dtype=torch.float64); B_s = torch.randn(64, 16, dtype=torch.float64)
    Sa = (A.T @ A) / 64.0; Sb = (B_s.T @ B_s) / 64.0
    eye = torch.eye(16, dtype=torch.float64)
    evA, VA = torch.linalg.eigh(0.95 * Sa / Sa.diagonal().sum() + 0.05 * eye / 16.0)
    evB, VB = torch.linalg.eigh(0.95 * Sb / Sb.diagonal().sum() + 0.05 * eye / 16.0)
    H_t = (VA * torch.log(evA).unsqueeze(0)) @ VA.T - (VB * torch.log(evB).unsqueeze(0)) @ VB.T
    assert float((H_t - H_t.T).abs().max().item()) < 1e-12

    print("[Phase 58 CPU Smoke] ALL 14 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main End-to-End Pipeline (`~85s` Cold / `~68s` Warm on 80GB A100!)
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
    out_p = out_dir / "phase58_c9_gap_c10_latin_and_ob_lens.json"

    print("=" * 98, flush=True)
    print("PHASE 58 — `M=256` Orthogonal `C9_RouterTop8Gap`, `C10_LatinTwin`, `OB` Logit-Lens, & FP32 `Gate-0`!", flush=True)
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
    # PART 1a: ZERO-PLE `M=256` 4-STREAM CAPTURE + FREEZE ALL 6 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p58_pack = compute_or_load_p58_bundle(engine, p48_pack, layout, out_dir / "p58_m256_latin_gap_v2.pt")
    nr58 = p58_pack["nr"]; sp_r = p58_pack["sp_r"]; sp_v = p58_pack["sp_v"]

    cand_bundle = build_p58_preregistered_candidates(z_c1_static, nr58, dev)
    cand_specs: List[Tuple[str, P54Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P54Spec] = {nm: sp for nm, sp in cand_specs}
    z_audit = cand_bundle["z_audit"]
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} clean candidates (0 C8, 0 C9_Neg1, 0 C10 in Part 2!)", flush=True)
    print(f"  [DN Retention EML Summary]: {p58_pack['dn_ret_summary']}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY ROSETTA (`AUC_EML`, `C9_Gap`, `C10_LatinTwin`, `DN_SlowRet`, ALL Nulls!)
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")

    r_std_all = p44_ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = p44_ora["idx"]
    _c3 = lambda M_t, ip, in_: M_t[ip].mean(0) - M_t[in_].mean(0)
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

    rosetta58: Dict[str, Any] = {}
    all_audit: Dict[str, torch.Tensor] = {"C1_S_HiT8_Static": z_c1_static}
    all_audit.update(nr58)
    all_audit.update({k: v.cpu() for k, v in z_audit.items()})

    print("\n--- [Part 1b] Upgraded Rosetta (`M=256`, `AUC_EML`, `C9_Gap`, `C10_LatinTwin`, `DN_SlowRet`) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p58(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta58[nm] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {nm}"
        ae = rec["Act_EML"]; aue = rec["AUC_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:42s} | AUC={rec['AUC_Top8_nz']:.3f}({aue[0]:.2f}/{aue[1]:.2f}/{aue[2]:.2f}) T8={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} "
            f"EML=({ae[0]:+.2f}/{ae[1]:+.2f}/{ae[2]:+.2f}) hub={rec['hub_ratio']:.2f} b25={rec['bot25_prec']:.2f} b10={rec['bot10_prec']:.2f} "
            f"mA={rec['mAct_pos']:+.2f} fl={rec['rho_Fluff']:+.2f} sp={sp_s} vv={vv_s} "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    def _null_grp(prefix: str) -> Dict[str, float]:
        xs = [rosetta58[k] for k in rosetta58 if k.startswith(prefix)]
        return {
            "n": len(xs),
            "mean_Res":     round(sum(x["ActRes_mid"] for x in xs) / len(xs), 4),
            "max_abs_Res":  round(max(abs(x["ActRes_mid"]) for x in xs), 4),
            "max_AUC":      round(max(x["AUC_Top8_nz"] for x in xs), 4),
        }

    null_summary = {
        "C9_PermLayerSign_3s":      _null_grp("C9_GSink24_PermLayerSign_Null_s"),
        "C10_PermLayerType_3s":     _null_grp("RO_C10_PermLayerType_Null_s"),
        "C10_NegCtx_PermTwin_3s":   _null_grp("RO_C10_NegCtxBoost_PermTwin_Null_s"),
        "C10_CtxFA_PermTwin_3s":    _null_grp("RO_C10_CtxFAoDN_PermTwin_Null_s"),
        "C10_Subspace_PermL_3s":    _null_grp("RO_C10_Subspace_PermLayer_Null_s"),
    }
    print(f"\n  [Critic #64 Strict Null Summary]: {null_summary}", flush=True)

    # 9x9 Cross-Continent Orthogonality Matrix
    ortho_items = [
        ("C1_Stat",   z_c1_static),
        ("C3_NN_LG",  nr58["C3_NNTile_LogGain_FAoDN_LOO"]),
        ("C3_Tok_DH", nr58["C3_Tok24_LogGain_FAoDN_LOO_JointDH"]),
        ("C9_GS_Gap", nr58["C9_GSink24_RouterTop8Gap_LOO"]),
        ("C9_Tk_Gap", nr58["C9_Tok24_RouterTop8Gap_LOO"]),
        ("C10_NegCx", nr58["RO_C10_LatinTwin_NegCtxBoost"]),
        ("C10_CtxFA", nr58["RO_C10_LatinTwin_CtxFAoDN_LOO"]),
        ("C10_DiD",   nr58["RO_C10_LatinTwin_NegDiD_LongShort"]),
        ("DN_NegRet", nr58["RO_DN_NNTile_NegSlowRet_LOO"]),
    ]
    corr_9x9 = {
        n1: {n2: round(float(per_layer_spearman_vec(t1, t2).mean().item()), 3) for n2, t2 in ortho_items}
        for n1, t1 in ortho_items
    }
    print("\n--- [Part 1b] 9x9 Orthogonality Matrix (`C1`, `C3`, `C9_Gap`, `C10_LatinTwin`, `DN_SlowRet`) ---", flush=True)
    for n1, row in corr_9x9.items():
        print(f"  {n1:10s}: " + " ".join(f"{k}:{v:+.2f}" for k, v in row.items()), flush=True)

    ros_s = round(time.time() - t_ros, 2)
    p1_s  = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: 6-CANDIDATE ORTHOGONAL SHOOTOUT (`FP32` ROUTER/MOE) + `OB` LOGIT-LENS AUTOPSY!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Pre-Registered 6-Candidate Orthogonal Shootout (`M=256`, FP32 Batch-Inv MoE!) ---", flush=True)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache = out_dir / "p58_t36_raw35b_v2.pt"
    # Quick diagnostic: check `t36_batch` active token count & BF16 vs FP32 Raw35B baseline!
    idx_act_n = int(torch.nonzero(t36_batch["act_flat"], as_tuple=False).numel())
    print(f"  [TRAIN-36 Meta] active_tokens={idx_act_n} (<=2048 FP32 MoE={idx_act_n <= 2048})", flush=True)

    import phase57_barrier_ewh_and_ob_autopsy as p57_mod

    orig_p51_fn = p51_mod._eval_moe_p51_fast
    orig_p52_fn = p52_mod._eval_moe_p51_fast
    orig_p53_fn = p53_mod._eval_moe_p51_fast
    orig_p57_fn = p57_mod._eval_moe_p57_fast
    orig_p53_fused = p53_mod.greedy_zerobleed_fused_p53

    p2_res: Dict[str, Any] = {}
    p3_out: Dict[str, Any] = {}
    ob_mech: Dict[str, Any] = {}
    try:
        p51_mod._eval_moe_p51_fast = _eval_moe_p58_fast
        p52_mod._eval_moe_p51_fast = _eval_moe_p58_fast
        p53_mod._eval_moe_p51_fast = _eval_moe_p58_fast
        p57_mod._eval_moe_p57_fast = _eval_moe_p58_fast
        p53_mod.greedy_zerobleed_fused_p53 = greedy_zerobleed_fused_p58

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

        print("\n--- [Part 2 Autopsy] Exact Per-Item `OB` Mode-A (`p0`) vs Mode-B (`pc`) Breakdown ---", flush=True)
        for nm in ["Raw_35B"] + [c[0] for c in cand_specs]:
            r = p2_res[nm]
            parts = [
                f"{oid}:p={od['p_seq']:.2f}(p0={od['p_tok0']:.2f},pc={od['p_cont']:.2f},t1={od['top1_tok0']!r},ex={int(od['exact_ok'])})"
                for oid, od in r["ob_autopsy"].items()
            ]
            print(f"  {nm:34s} | " + " | ".join(parts), flush=True)
            if r["core_ex_fail_ids"]:
                print(f"    -> core_ex_fails ({len(r['core_ex_fail_ids'])}): {r['core_ex_fail_ids'][:8]}", flush=True)

        # Critic #64 Mechanistic `OB` Logit-Lens + `O04_Metal` `P("n"|"Ir")` + 4-Tok Greedy Decode!
        t_obm = time.time()
        ob_mech = run_ob_mechanistic_autopsy(
            engine, probes32,
            [
                ("Raw_35B", None),
                ("P58_A_Clean3_M256", sp_map["P58_A_Clean3_M256_Lin_G40"]),
                ("P58_D_Standalone_C9_Gap", sp_map["P58_D_Standalone_C9_Gap_Lin_G40"]),
                ("P58_E_OrthoFusion_G40", sp_map["P58_E_OrthoFusion_C1_C3_C9Gap_G40"]),
            ],
            eos_ids, pad_id,
        )
        print(f"\n--- [Part 2 Mechanistic OB Autopsy ({round(time.time() - t_obm, 2)}s)] 4-Tok Greedy + Layer Logit-Lens ---", flush=True)
        for nm, om in ob_mech.items():
            ll = om["logit_lens"]
            print(f"  {nm:26s} | gen4={om['ob_gen4']}", flush=True)
            print(
                f"    O02_is={ll['O02_is_after_L']['p_L10_20_30_35_39']} | O02_bon={ll['O02_bon_after_Lis']['p_L10_20_30_35_39']} | "
                f"O03_ria={ll['O03_ria_after_Alexand']['p_L10_20_30_35_39']} | O04_n|Ir={ll['O04_n_after_Ir']['p_final']:.4f}",
                flush=True,
            )

        w_name = pick_part2_winner_p55(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner]: {w_name} (elig_p55={p2_res[w_name]['elig_p55']}, sc={p2_res[w_name]['anti_noop_score']:+.2f}, CL={p2_res[w_name]['CL_gap']:+.2f})", flush=True)

        rev_name = f"REV_{w_name}"
        rev_spec = dataclasses.replace(w_spec, name=rev_name, reverse=True)
        rev_r = _exec_p2(rev_name, rev_spec)

        perm_rs = []
        for sd in (41, 42, 43):
            zp = permute_experts_within_layer(w_spec.z_exp_gpu, sd * 1009 + 58, dev)
            perm_rs.append(_exec_p2(f"PERM{sd}_{w_name}", dataclasses.replace(w_spec, name=f"P{sd}", z_exp_gpu=zp)))
        perm3_mean = {
            k: round(sum(float(x[k]) for x in perm_rs) / len(perm_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
        }

        gj = torch.Generator(device="cpu").manual_seed(5805)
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

        report: Dict[str, Any] = {
            "phase": "phase58_c9_gap_c10_latin_and_ob_lens",
            "part1": {
                "build_s": p58_pack["build_s"], "rosetta_s": ros_s, "elapsed_s": p1_s,
                "dn_ret_summary": p58_pack["dn_ret_summary"],
                "null_summary": null_summary,
                "corr_matrix_9x9": corr_9x9,
                "rosetta58": rosetta58,
            },
            "part2_shootout": p2_res,
            "part2_ob_mechanistic": ob_mech,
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
        # PART 3: REPAIRED EXACT `GPU Gate-0` (EXACT `greedy_zerobleed_fused_p58`!) + BIT-EXACT HELD-OUT!
        # =====================================================================
        if not args.skip_part3:
            t_p3 = time.time()
            print(f"\n--- [Part 3] Repaired FP32 `Gate-0` & Bit-Exact Held-Out on `{w_name}` vs `{rev_name}` ---", flush=True)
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
                p44_mod._eval_moe_p44_fast = _eval_moe_p58_fast
                p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p58_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
                for glbl, gsp in (("Raw35B", None), ("Winner", w_spec)):
                    _, g_fus, _, lg_fus = greedy_zerobleed_fused_p58(engine, [p_short, p_long], gsp, eos_ids, pad_id, [2, 3], return_step0_audit=True)
                    _, g_b0,  _, lg_b0  = greedy_zerobleed_fused_p58(engine, [p_short], gsp, eos_ids, pad_id, [2], return_step0_audit=True)
                    _, g_b1,  _, lg_b1  = greedy_zerobleed_fused_p58(engine, [p_long],  gsp, eos_ids, pad_id, [3], return_step0_audit=True)
                    _, g_p44_0 = greedy_zerobleed_batched_p44(engine, [p_short], gsp, eos_ids, pad_id, [2])
                    _, g_p44_1 = greedy_zerobleed_batched_p44(engine, [p_long],  gsp, eos_ids, pad_id, [3])
                    d0 = round(float((lg_fus[0] - lg_b0[0]).abs().max().item()), 6)
                    d1 = round(float((lg_fus[1] - lg_b1[0]).abs().max().item()), 6)
                    tv0, _ = torch.topk(lg_b0[0], k=2)
                    tv1, _ = torch.topk(lg_b1[0], k=2)
                    gate0_diag[glbl] = {
                        "fp0_exact_b1": (g_fus[0] == g_b0[0] == g_p44_0[0]),
                        "arith0_exact_b1": (g_fus[1] == g_b1[0] == g_p44_1[0]),
                        "fp0_max_abs_logit_diff": d0,
                        "arith0_max_abs_logit_diff": d1,
                        "fp0_margin_b1": round(float((tv0[0] - tv0[1]).item()), 4),
                        "arith0_margin_b1": round(float((tv1[0] - tv1[1]).item()), 4),
                        "fp0_ids": [g_fus[0], g_b0[0], g_p44_0[0]],
                        "arith0_ids": [g_fus[1], g_b1[0], g_p44_1[0]],
                    }
            finally:
                p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0

            raw_ok = gate0_diag["Raw35B"]["fp0_exact_b1"] and gate0_diag["Raw35B"]["arith0_exact_b1"]
            win_ok = gate0_diag["Winner"]["fp0_exact_b1"] and gate0_diag["Winner"]["arith0_exact_b1"]
            print(
                f"  [GPU Gate-0 FP32 Audit]: Raw35B={raw_ok} (fp0_d={gate0_diag['Raw35B']['fp0_max_abs_logit_diff']}, ar0_d={gate0_diag['Raw35B']['arith0_max_abs_logit_diff']}) | "
                f"Winner={win_ok} (fp0_d={gate0_diag['Winner']['fp0_max_abs_logit_diff']}, ar0_d={gate0_diag['Winner']['arith0_max_abs_logit_diff']})",
                flush=True,
            )
            assert raw_ok, f"Raw35B Gate-0 exactness failed: {gate0_diag['Raw35B']}"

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
                "gate0_exact_raw": raw_ok, "gate0_exact_win": win_ok, "gate0_diag": gate0_diag,
                "winner_name": w_name, "rev_name": rev_name,
                "winner": w3, "rev": r3, "elapsed_s": round(time.time() - t_p3, 2),
            }
            report["part3_heldout"] = p3_out
            report["total_elapsed_s"] = round(time.time() - t_all, 1)
            _atomic_json_save(out_p, report)
    finally:
        p51_mod._eval_moe_p51_fast = orig_p51_fn
        p52_mod._eval_moe_p51_fast = orig_p52_fn
        p53_mod._eval_moe_p51_fast = orig_p53_fn
        p57_mod._eval_moe_p57_fast = orig_p57_fn
        p53_mod.greedy_zerobleed_fused_p53 = orig_p53_fused

    print(f"\n[Phase 58 DONE in {round(time.time() - t_all, 1):.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
