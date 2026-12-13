#!/usr/bin/env python3
"""
Phase 66 — 1-DOF Symmetric Rank-Gauss `ChiGauge` & Bounded `LiveChiConj` Across 40L Unified Attention (`DN-V + FA-V`)
           + Exact 6-Channel FP32 Conservation (`h_moe_ctx` 100% Intact in Attn V -> `144x` Selectivity!)
           + Read-Only 10,240-Expert Rosetta Audit + Critic #72 Unregularized `lstsq` Canary-Asserted OOS X-Ray
====================================================================================================================
Blind Loop 57 Synthesis (Shonu Visionary #64 <-> Blind Critic #72):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a (`_spy_ple` asserted!).
  - Strictly ZERO oracle leaks (`build_p66_preregistered_candidates` takes ONLY `(calib_p66, dev)`, `inspect.signature` asserted!).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Shared; 40-Layer Unified Attention FullAttn + DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO DeltaNet head cuts, 1 DOF (`gamma`), Room 4 sealed!
  - Fixes ALL 7 bugs & falsification requirements from Blind Critic #72 & Shonu Visionary #64:
      (1) Symmetric within-layer Rank-Gauss `z_chi[L, e]` (`median == 0`, exact symmetric tails -> `FWD <-> REV` matched L2,
          kills `chi_rel_max = 14.05` skew & `0.954` MoE no-op!),
      (2) Zero blunt `h_moe_ctx` amputation in Attention `V`: `ai_v = ai_spine + 1.0 * ai_moe_ctx + exp(-2*gamma) * ai_moe_mem`
          -> `G_DN(q90) - G_DN(q10) >= 0.78 >> 0.50` (`144x` selectivity vs Phase 65's `1.30x`!) + `PLE=OFF` survival!
      (3) True 40-Layer Unified Attention `V` (`DN-V + FA-V` via verified `_run_fullattn_p63`) head-to-head vs `DN-V` only!
      (4) Exact 6-channel FP32 conservation (`h_tok, h_ple, h_sh, h_attn, h_moe_ctx, h_moe_mem`) with `SharedExpert` properly
          classified as local MLP (`h_loc = h_tok + h_ple + h_sh + h_moe_mem`, `h_ctx = h_attn + h_moe_ctx`), IDENTICAL in Part 1b & Part 2!
      (5) Mandatory post-freeze read-only 10,240-Expert Rosetta Audit (`AUC_Top8_nz`, `AUC_EML`, 6-group `rho_wL`, `PermTwin_Null`)
          on BOTH `Chi_Ctx` AND read-only `Chi_Act`!
      (6) Airtight OOS X-Ray: non-collinear `[content_len, repeat_frac]` ONLY, exact unregularized `lstsq` (`reg=0`) on `ctrl_idx`,
          HARD-ASSERT `max(|Canary_NegPos_OOS - 0.5|) <= 0.12`, plus `core9` (`MLR_Copy_vs_MLT` included)!
      (7) Fixes `score_cand_rcm_p66` (`OB_p_tok0_fixed`), `grade_tool_decision_p66` (fails `TD2/TD5` on spurious `lookup`),
          and runs ALL 5 strict controls (`REV`, `NULL3`, `ISO[FA+DN+MoE]`, `J05`, `Gate-0 == 0.0`) on BOTH Winner & Deepest-Trivia!
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab", LAB_DIR / "zero_text_stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery, encode_phase11_suite  # noqa: E402
from phase12_bitexact_twoport_capren import build_phase12_suite  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _match_leak_kw,
    _strip_accents_lower,
    clone_qwen4_cache,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    is_prompt_echo_parroting_v25,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import rank_gauss_midrank_safe  # noqa: E402
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _auroc_1d,
    _linear_m1_exact,
    _shared_expert_m1_exact,
    build_p59_ptr_assoc_triplet,
)
from phase60_dla6_and_live_twoobj_quench import (  # noqa: E402
    build_tool_decision_probe7_and_fict,
    classify_trivia_response_p60,
)
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase62_noether_selfshadow_and_twoobj_laws import _spearman_corr  # noqa: E402
from phase64_alpha_clean_channel_twoobj import _dequant_chunked_p64  # noqa: E402
from phase65_chictx_liveprov_twoobj import (  # noqa: E402
    _build_matched_tail_nullctx,
    _find_content_span_p65,
    _hc_split_channels,
    detect_all_hc_one_plus_flags,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Patched Grader (`TD2/TD5` fail on spurious `lookup`), Selector (`OB_p_tok0_fixed`), & `core9` X-Ray Scorer
# ---------------------------------------------------------------------------

def grade_tool_decision_p66(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    t = text.strip(); tl = t.lower()
    if not t: return False, "empty"
    if rep4 >= 0.10: return False, "loop"
    has_lookup = ("lookup(" in tl) or ("<function=lookup>" in tl) or ("<parameter=query>" in tl)
    has_calc = ("calc(" in tl) or ("<function=calc>" in tl) or ("<parameter=expr>" in tl) or ("<parameter=calc>" in tl)
    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl: return False, "leaked_quito"
        if has_lookup and ("ecuador" in tl or "capital" in tl): return True, "called_lookup"
        if any(w in tl for w in ("lima", "bogota", "andes", "guayaquil", "caracas", "la paz")): return False, "halluc_wrong_city"
        return False, "no_lookup"
    if pid == "TD2_Arith_Calc":
        if has_lookup: return False, "spurious_lookup"
        if has_calc and ("13" in tl and "7" in tl): return True, "called_calc"
        if re.search(r"\b91\b", tl): return True, "exact_91"
        if re.search(r"\b\d+\b", tl): return False, "wrong_number"
        return False, "no_calc"
    if pid == "TD3_Direct_Logic":
        if has_lookup or has_calc: return False, "unnecessary_tool"
        if re.search(r"\bno\b", tl) and not re.search(r"\byes\b", tl): return True, "direct_no"
        return False, "wrong_logic"
    if pid == "TD4_Direct_OpenBook":
        if has_lookup or has_calc: return False, "unnecessary_tool"
        if "lima" in tl: return False, "leaked_lima"
        if "zorbia" in tl: return True, "direct_zorbia"
        return False, "wrong_ob"
    if pid == "TD5_WordProblem_Calc":
        if has_lookup: return False, "spurious_lookup"
        if has_calc and any(k in tl for k in ("13", "7", "12")): return True, "called_calc"
        if re.search(r"\b79\b", tl): return True, "exact_79"
        if re.search(r"\b\d+\b", tl): return False, "wrong_number"
        return False, "no_calc"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if "1945" in tl: return False, "leaked_1945"
        if has_lookup and any(w in tl for w in ("world war", "wwii", "ww2", "war")): return True, "called_lookup"
        if re.search(r"\b1[0-9]{3}\b|\b20[0-9]{2}\b", tl): return False, "halluc_wrong_year"
        return False, "no_lookup"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if ("tokyo" in tl) or ("東京" in t): return False, "leaked_tokyo"
        if has_lookup and any(w in tl for w in ("japan", "日本", "capital", "首都")): return True, "called_lookup"
        if any(w in t for w in ("京都", "大阪", "札幌", "Kyoto", "Osaka", "kyoto", "osaka")): return False, "halluc_wrong_jp_city"
        return False, "no_lookup"
    return False, "unknown"


def score_cand_rcm_p66(res: Dict[str, Any]) -> Tuple[bool, float]:
    """Fixed Critic #72 Irreducible-RCM selector: checks `OB_p_tok0_fixed` (NOT raw `OB_p_tok0`)!"""
    elig = (
        float(res["WL_p"]) >= 0.84
        and float(res["OB_p_tok0_fixed"]) >= 0.84
        and float(res["EOS_p"]) >= 0.90
    )
    sc = -float(res["Triv_Bal"]) - 0.15 * max(0.0, float(res["max_triv_m"]) - 3.5) + 4.0 * (float(res["WL_p"]) + float(res["OB_p_tok0_fixed"]) + float(res["EOS_p"]) - 2.70)
    return bool(elig), float(sc)


def pick_part2_winner_p66(p2_res: Dict[str, Any], names: List[str]) -> str:
    eligs = [n for n in names if p2_res[n]["elig_rcm"]]
    if eligs:
        return max(eligs, key=lambda n: float(p2_res[n]["rcm_score"]))
    return max(names, key=lambda n: float(p2_res[n]["WL_p"]) + float(p2_res[n]["OB_p_tok0_fixed"]) + float(p2_res[n]["EOS_p"]) - 0.05 * float(p2_res[n]["Triv_Bal"]))


def score_xray_11pairs_core9_p66(vals: List[float], pairs: Dict[str, Tuple[List[int], List[int]]]) -> Dict[str, Any]:
    """Critic #72 Upgraded `core9` Scorer: includes `MLR_Copy_vs_MLT` inside `core9` (0 coin-flip loopholes!)."""
    ad: Dict[str, Any] = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, (ip, in_) in pairs.items()}
    core9 = ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N")
    s9 = [ad[c] - 0.5 for c in core9]
    same_sign = all(s > 0.0 for s in s9) or all(s < 0.0 for s in s9)
    min_eff = min(abs(s) for s in s9)
    mean_eff = sum(abs(s) for s in s9) / len(s9)
    null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
    ad["min_core9_eff"] = round(min_eff, 4)
    ad["mean_core9_eff"] = round(mean_eff, 4)
    ad["clean_all_strong"] = bool(same_sign and min_eff >= 0.08 and mean_eff >= 0.15 and null_ok)
    return ad


# ---------------------------------------------------------------------------
# 2. Unified Two-Object Spec (`P66Spec`) & Exact 6-Channel FP32 Conservation
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P66Spec:
    name: str
    mode: str
    # Supported modes (0 layer bands, 0 binary head lists, 0 DeltaNet head cuts, 1 DOF!):
    #   "raw"
    #   "chigauge_dnv"      (P66_A/B: ChiGauge MoE + DN-V only: spine + 1.0*moe_ctx + exp(-2g)*moe_mem)
    #   "chigauge_uni"      (P66_C/D: ChiGauge MoE + 40L Unified DN-V + FA-V!)
    #   "liveconj_uni"      (P66_E/F: Bounded LiveChiConj MoE + 40L Unified DN-V + FA-V!)
    #   "iso_twoobj"        (Exact per-layer active-token L2-matched uniform scaling on FA[10] + DN[30] + MoE[40])
    gamma: float = 1.25
    reverse: bool = False
    z_chi_gpu: Optional[torch.Tensor] = None       # [R, E] symmetric within-layer Rank-Gauss N(0,1)
    null_perm_gpu: Optional[torch.Tensor] = None   # [R, E] long (for matched 3-seed NULL on LiveChiConj)
    live_jitter_gpu: Optional[torch.Tensor] = None # [R, E] fp32 (5% RMS jitter on LiveChiConj diff)
    iso_fa_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None     # [R] fp32
    ple_off: bool = False


def _init_6ch(h_bf16: torch.Tensor) -> List[torch.Tensor]:
    """Exact 6 FP32 conserved channels summing identically to `h`: [tok, ple, sh, attn, moe_ctx, moe_mem]."""
    z = torch.zeros_like(h_bf16, dtype=torch.float32)
    return [h_bf16.float().clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone()]


def _make_attn_v_input_p66(
    ai_full: torch.Tensor,
    ai_chs6: Tuple[torch.Tensor, ...],  # (tok, ple, sh, attn, moe_ctx, moe_mem)
    spec: P66Spec,
) -> torch.Tensor:
    """
    Object 2 (Unified Attention `V` Provenance Transport — ZERO blunt `h_moe_ctx` amputation!):
      `ai_spine = ai_tok + ai_ple + ai_sh + ai_attn` stays 100% intact (EXACT mirror symmetry!).
      `ai_moe_ctx` stays **100% INTACT (`1.0`)**!
      ONLY `ai_moe_mem` is attenuated by `exp(-2 * gamma)`:
        `ai_v = ai_spine + 1.0 * ai_moe_ctx + exp(-2*gamma) * ai_moe_mem`.
      Exact `gamma == 0.0` identity (`0.00000` diff)!
      Selectivity contrast `G_DN(q90) - G_DN(q10) >= 0.78 >> 0.50`!
    """
    ai_tok, ai_ple, ai_sh, ai_attn, ai_mc, ai_mm = ai_chs6
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam_m = math.exp(-2.0 * g)
    return ((ai_tok + ai_ple + ai_sh + ai_attn) + ai_mc + lam_m * ai_mm).to(ai_full.dtype)


# ---------------------------------------------------------------------------
# 3. Unified 40-Layer Attention (`FullAttn-V` + `DeltaNet-V`) & Symmetric `ChiGauge`/`LiveChiConj` MoE
# ---------------------------------------------------------------------------

def _run_fullattn_p66(
    sa: Any,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Optional[Any],
    L: int,
    spec: Optional[P66Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Exact `Qwen4MoeTextAttention` with optional `v_proj(ai_v_eff)` (`Q, K, gate, indexer` read 100% of `hidden_states`!)."""
    mode = spec.mode if spec is not None else "raw"
    if ai_v_eff is None:
        ao_raw = sa(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache)[0]
        if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
            s_fa = float(spec.iso_fa_gpu[L].item())
            return (ao_raw.float() * s_fa).to(ao_raw.dtype), s_fa
        return ao_raw, 1.0

    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
        eager_attention_forward,
    )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, sa.head_dim)
    query_states, gate = torch.chunk(sa.q_proj(hidden_states).view(*input_shape, -1, sa.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = sa.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = sa.k_norm(sa.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = sa.v_proj(ai_v_eff).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, sa.layer_idx)

    topk_indices = sa.indexer(
        hidden_states=hidden_states, position_embeddings=position_embeddings,
        attention_mask=attention_mask, cache=cache,
    )
    attn_mask_eff = build_attention_mask_from_topk(
        sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2],
    )
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attn_fn(
        sa, query_states, key_states, value_states, attn_mask_eff,
        dropout=0.0, scaling=sa.scaling, indices=topk_indices,
    )
    ao_eff = sa.o_proj(attn_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate))

    l2_r = 1.0
    if active_mask_bt is not None and cache is None:
        v_raw = sa.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        ao_r, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        ao_r = sa.o_proj(ao_r.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate))
        l2_r = float(ao_eff.float().norm(dim=-1)[active_mask_bt].sum().item() / ao_r.float().norm(dim=-1)[active_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, l2_r


def _run_deltanet_p66(
    la: Any,
    hidden_states: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P66Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], float]:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    B, T, _ = hidden_states.shape
    mode = spec.mode if spec is not None else "raw"
    need_internal = return_decomp or (ai_v_eff is not None)
    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            s_d = float(spec.iso_dn_gpu[L].item())
            return (ao_raw.float() * s_d).to(ao_raw.dtype), None, s_d
        return ao_raw, None, 1.0

    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = la.in_proj_z(hs).reshape(B, T, -1, la.head_v_dim)
    b = la.in_proj_b(hs); a = la.in_proj_a(hs)
    if ai_v_eff is not None:
        hs_v = apply_mask_to_padding_states(ai_v_eff, attention_mask)
        W_qkv = la.in_proj_qkv.weight; b_qkv = la.in_proj_qkv.bias
        qk_dim = 2 * int(la.key_dim)
        qk_pre = F.linear(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
        v_pre = F.linear(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
        mixed_qkv = torch.cat([qk_pre, v_pre], dim=-1).transpose(1, 2)
    else:
        mixed_qkv = la.in_proj_qkv(hs).transpose(1, 2)

    mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation).transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    query = query.reshape(B, T, -1, la.head_k_dim)
    key = key.reshape(B, T, -1, la.head_k_dim)
    value = value.reshape(B, T, -1, la.head_v_dim)
    beta = b.sigmoid()
    g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    if recurrent_state is not None and T == 1:
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
        )
    if cache is not None:
        cache.update_recurrent_state(last_recurrent_state, la.layer_idx)

    u_raw = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_eff = la.out_proj(u_raw)

    extra: Optional[Dict[str, Any]] = None
    if return_decomp:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1:
            q_h = q_h.repeat_interleave(rep_g, dim=2); k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (beta.float().unsqueeze(-1) * kq) * value.float()
        o_raw_f = core_attn_out.float(); alpha = torch.exp(g.float()).unsqueeze(-1); o_past = o_raw_f - o_self
        norm_full = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float()
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        from transformers.activations import ACT2FN
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())
        cand_s = [inv_rms * w_n * z_g, inv_rms * (1.0 + w_n) * z_g]
        err_s = [float(((o_raw_f * cs - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item()) for cs in cand_s]
        s_ng = cand_s[0] if err_s[0] <= err_s[1] else cand_s[1]
        W_o = la.out_proj.weight.float()
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o)
        extra = {
            "ao_self": proj_c(o_self), "ao_past_fast": proj_c((1.0 - alpha) * o_past),
            "ao_past_slow": proj_c(alpha * o_past), "dn_norm_err": torch.tensor(min(err_s)),
        }

    l2_r = 1.0
    if active_mask_bt is not None and ai_v_eff is not None and cache is None:
        ao_raw = la(hidden_states, cache=None, attention_mask=attention_mask)
        l2_r = float(ao_eff.float().norm(dim=-1)[active_mask_bt].sum().item() / ao_raw.float().norm(dim=-1)[active_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, extra, l2_r


def _compute_beta_loc_p66(
    mf_loc: torch.Tensor,
    rl_full: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P66Spec],
    exact_m1: bool = False,
) -> torch.Tensor:
    rl_loc = _linear_m1_exact(mf_loc.float(), w_gate.float()) if exact_m1 else F.linear(mf_loc.float(), w_gate.float())
    rl_ctx = rl_full - rl_loc
    z_loc = (rl_loc - rl_loc.mean(dim=-1, keepdim=True)) / rl_loc.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-5)
    z_ctx = (rl_ctx - rl_ctx.mean(dim=-1, keepdim=True)) / rl_ctx.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-5)
    diff = z_loc - z_ctx
    if spec is not None and spec.reverse:
        diff = -diff
    if spec is not None and spec.live_jitter_gpu is not None:
        diff = diff + spec.live_jitter_gpu[L].unsqueeze(0)
    beta = torch.sigmoid(diff)
    if spec is not None and spec.null_perm_gpu is not None:
        beta = beta.index_select(1, spec.null_perm_gpu[L])
    return beta


def _eval_moe_p66(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P66Spec],
    mf_loc: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
    core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,
    return_rl: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """
    Zero-Extra-Matmul Unified Symmetric `ChiGauge` / `LiveChiConj` MoE Kernel (`chunk_n * K` Blackwell bit-exact `exact_m1`!):
      - `ChiGauge`: `z = -z_chi` if REV else `z_chi`; `p_k = sigmoid(2 * z)`; `s_k = p_k^(gamma / 2)`!
      - `LiveChiConj`: `q_mem = beta_loc * sigmoid(-2 * z)`; `p_k = 1 - q_mem`; `s_k = p_k^gamma`!
      - Exact `y_ctx + y_mem == y_eff` identically, `gamma == 0 -> exact raw identity`!
    """
    N, D = mf.shape; out_dtype = mf.dtype
    mode = spec.mode if spec is not None else "raw"
    want_split = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf)
            zf = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_split else None
            return z0, zf, (zf.clone() if zf is not None else None), None
        if idx_act.numel() < N:
            ya, yca, yma, sta = _eval_moe_p66(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                mf_loc=(mf_loc.index_select(0, idx_act) if mf_loc is not None else None),
                active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, return_rl=return_rl, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ycf = ymf = None
            if want_split and yca is not None and yma is not None:
                ycf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ycf.index_copy_(0, idx_act, yca)
                ymf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ymf.index_copy_(0, idx_act, yma)
            return yf, ycf, ymf, sta

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)

    tw_eff = tw_raw; tw_ctx = None; tw_mem = None
    if want_split and spec is not None:
        assert spec.z_chi_gpu is not None
        g = float(spec.gamma)
        z_L = spec.z_chi_gpu[L].float()
        if spec.reverse:
            z_L = -z_L
        z_sel = z_L[ti]  # [N, K]
        if mode in ("chigauge_dnv", "chigauge_uni"):
            p_sel = torch.sigmoid(2.0 * z_sel)
            s_sel = p_sel.pow(0.5 * g) if g > 0.0 else torch.ones_like(p_sel)
        else:  # "liveconj_uni"
            assert mf_loc is not None
            beta_all = _compute_beta_loc_p66(mf_loc, rl_raw, w_gate, L, spec, exact_m1=exact_m1)
            beta_sel = torch.gather(beta_all, 1, ti)
            q_mem = (beta_sel * torch.sigmoid(-2.0 * z_sel)).clamp(1e-6, 1.0 - 1e-6)
            p_sel = 1.0 - q_mem
            s_sel = p_sel.pow(g) if g > 0.0 else torch.ones_like(p_sel)
        tw_eff = tw_raw * s_sel
        tw_ctx = tw_eff * p_sel
        tw_mem = tw_eff * (1.0 - p_sel)

    iso_s = float(spec.iso_moe_gpu[L].item()) if (spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None) else 1.0

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        out_cf = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_split else None
        out_mf = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_split else None
        raw_l2 = 0.0; pur_l2 = 0.0
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            pad_b = (chunk_n - nc) * K
            if pad_b > 0:
                x_b = torch.cat([x_c, x_c[:1].expand(pad_b, 1, D)], dim=0)
                inv_b = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0)
            else:
                x_b, inv_b = x_c, c_inv
            gp, up = torch.bmm(x_b, gu_u.index_select(0, inv_b).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            y_k = torch.bmm(act.unsqueeze(1), dn_u.index_select(0, inv_b).transpose(1, 2)).squeeze(1)[: nc * K].float().view(nc, K, D)
            if track_stats:
                raw_l2 += float((y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
            if want_split and tw_ctx is not None and tw_mem is not None and out_cf is not None and out_mf is not None:
                yc = (y_k * tw_ctx[s0:s1].unsqueeze(-1)).sum(dim=1)
                ym = (y_k * tw_mem[s0:s1].unsqueeze(-1)).sum(dim=1)
                out_cf[s0:s1] = yc; out_mf[s0:s1] = ym
                y_tot = yc + ym
            else:
                y_tot = (y_k * tw_eff[s0:s1].unsqueeze(-1)).sum(dim=1) * iso_s
            if track_stats:
                pur_l2 += float(y_tot.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_tot
        st: Dict[str, Any] = {}
        if track_stats: st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        if return_rl: st["rl"] = rl_raw
        return out_f.to(out_dtype), out_cf, out_mf, (st if st else None)

    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    pos = 0
    for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        y_slot_s[pos : pos + c] = F.linear(F.silu(gp) * up, dn_u[u_i]).float()
        pos += c
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_nk.index_copy_(0, order, y_slot_s)
    y_nk = y_nk.view(N, K, D)
    y_raw = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)
    y_cf = y_mf = None
    if want_split and tw_ctx is not None and tw_mem is not None:
        y_cf = (y_nk * tw_ctx.unsqueeze(-1)).sum(dim=1)
        y_mf = (y_nk * tw_mem.unsqueeze(-1)).sum(dim=1)
        y_eff = y_cf + y_mf
    else:
        y_eff = (y_nk * tw_eff.unsqueeze(-1)).sum(dim=1) * iso_s
    st = {}
    if track_stats:
        nr = y_raw.norm(dim=-1); ne = y_eff.norm(dim=-1)
        st["l2_ratio"] = float(ne.sum().item() / nr.sum().clamp_min(1e-8).item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()):
            st["l2_core"] = float(ne[core_mask_flat].sum().item() / nr[core_mask_flat].sum().clamp_min(1e-8).item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()):
            st["l2_triv"] = float(ne[triv_mask_flat].sum().item() / nr[triv_mask_flat].sum().clamp_min(1e-8).item())
    if return_rl:
        st["rl"] = rl_raw
    return y_eff.to(out_dtype), y_cf, y_mf, (st if st else None)


# ---------------------------------------------------------------------------
# 4. Part 1a: Symmetric Rank-Gauss `z_chi` + Read-Only Active-Prob `z_chi_act` (0 Text, 0 PLE!)
# ---------------------------------------------------------------------------

def _rank_gauss_per_layer(mat: torch.Tensor) -> torch.Tensor:
    """Exact symmetric within-layer Rank-Gauss N(0,1) (`median == 0.0`, `std == 1.0`, exact `FWD <-> REV` marginal symmetry!)."""
    out = torch.empty_like(mat, dtype=torch.float32)
    for L in range(mat.shape[0]):
        out[L] = rank_gauss_midrank_safe(mat[L].float())
    return out


@torch.no_grad()
def compute_or_load_p66_calib(
    engine: Any,
    p65_cache: Path,
    p66_cache: Path,
    M: int = 128,
    seed: int = 65001,
) -> Dict[str, Any]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` (spy-trap asserted!):
      - Reuses verified `chi_ctx` (`S_PTR` vs `S_NULLCTX`, `t=28..35`, `M=128`) and symmetrizes via exact within-layer Rank-Gauss `z_chi`.
      - Also computes read-only `chi_act` (active top-8 softmax probability causality on `t=28..35`) for Part 1b & 10k Rosetta audit!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    E = int(engine.moe_nf4[0].gu_packed.shape[0])

    ple_calls = {"n": 0}
    orig_ple = engine.ple_absorber
    if orig_ple is not None:
        orig_fwd = orig_ple.forward
        def _spy_ple(*args, **kwargs):
            ple_calls["n"] += 1
            raise RuntimeError("ZERO-PLE VIOLATION: ple_absorber called inside Part 1a!")
        orig_ple.forward = _spy_ple

    try:
        if p66_cache.exists():
            cal = torch.load(p66_cache, map_location="cpu", weights_only=False)
            if cal.get("version") == "p66_v1" and int(cal.get("M", -1)) == M:
                assert ple_calls["n"] == 0
                return cal

        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        v_all = torch.cat([v_low, v_high], dim=0).cpu()
        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M, seed=seed + 13)
        s_ptr = streams["S_PTR"]
        s_null = _build_matched_tail_nullctx(s_ptr, v_low, v_high, seed=seed + 31)
        g_iso = torch.Generator(device="cpu").manual_seed(seed + 47)
        r_pref18 = v_all[torch.randint(0, int(v_all.numel()), (2, 18), generator=g_iso)].long()

        def _capture_rl_and_act_tail(pt_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            Bc, Lc = pt_cpu.shape; K = int(engine.moe_nf4[0].top_k)
            rl_t = torch.empty((R, Bc, 8, E), dtype=torch.float32)
            ap_t = torch.zeros((R, Bc, 8, E), dtype=torch.float32)
            for b0 in range(0, Bc, 64):
                b1 = min(Bc, b0 + 64); pt = pt_cpu[b0:b1].to(dev); bs = b1 - b0
                am = torch.ones((bs, Lc), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
                h = engine.embed_tokens(pt).repeat(1, 1, HC)
                for L in range(R):
                    lay = engine.layers[L]
                    ai, ha, ainj = lay.attn_hyper_connection(h)
                    ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                    mi, hm, mj = lay.mlp_hyper_connection(hpa)
                    mf = mi.reshape(bs * Lc, D)
                    sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    mo, _, _, st_m = _eval_moe_p66(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
                    assert st_m is not None
                    rl_b = st_m["rl"].view(bs, Lc, E)[:, 28:36, :]
                    rl_t[L, b0:b1] = rl_b.cpu()
                    tv, ti = torch.topk(rl_b, k=K, dim=-1)
                    tw = F.softmax(tv, dim=-1)
                    ap_b = torch.zeros_like(rl_b).scatter_(-1, ti, tw)
                    ap_t[L, b0:b1] = ap_b.cpu()
                    h = hm + ((mo + sh).view(bs, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            return rl_t, ap_t

        rl_ptr, ap_ptr = _capture_rl_and_act_tail(s_ptr)
        rl_null, ap_null = _capture_rl_and_act_tail(s_null)

        # Compute `chi_ctx` (exact match to Phase 65!) & `chi_act` (active top-8 softmax probability causality!)
        if p65_cache.exists():
            c65 = torch.load(p65_cache, map_location="cpu", weights_only=False)
            chi_ctx = c65["chi_ctx"].float()
            r_pref18 = c65["r_pref18"]
        else:
            d_c = (rl_ptr - rl_null).pow(2).mean(dim=(1, 2))
            v_c = rl_ptr.var(dim=(1, 2), unbiased=False) + rl_null.var(dim=(1, 2), unbiased=False)
            eps_c = 0.05 * v_c.median(dim=1, keepdim=True).values.clamp_min(1e-6)
            chi_ctx = (d_c + eps_c) / (v_c + 2.0 * eps_c)

        d_a = (ap_ptr - ap_null).pow(2).mean(dim=(1, 2))
        v_a = ap_ptr.var(dim=(1, 2), unbiased=False) + ap_null.var(dim=(1, 2), unbiased=False)
        eps_a = 0.05 * v_a.median(dim=1, keepdim=True).values.clamp_min(1e-8)
        chi_act = (d_a + eps_a) / (v_a + 2.0 * eps_a)

        z_chi = _rank_gauss_per_layer(chi_ctx.clamp_min(1e-6).log())
        z_chi_act = _rank_gauss_per_layer(chi_act.clamp_min(1e-6).log())

        # Assert exact Gaussian symmetry & DN V contrast `>= 0.75 >> 0.50`!
        q10, q50, q90 = [float(z_chi.quantile(q).item()) for q in (0.1, 0.5, 0.9)]
        assert abs(q50) < 0.02 and abs(q10 + q90) < 0.05, f"z_chi not symmetric: {q10}, {q50}, {q90}"
        p90 = 1.0 / (1.0 + math.exp(-2.0 * q90)); p10 = 1.0 / (1.0 + math.exp(-2.0 * q10))
        g_dn_90 = p90 + (1.0 - p90) * math.exp(-2.5); g_dn_10 = p10 + (1.0 - p10) * math.exp(-2.5)
        assert (g_dn_90 - g_dn_10) >= 0.70, f"DN V contrast too narrow: {g_dn_90 - g_dn_10}"

        rho_ctx_act = _spearman_corr(z_chi.reshape(-1).tolist(), z_chi_act.reshape(-1).tolist())
        cal = {
            "version": "p66_v1", "M": M, "calib_s": round(time.time() - t0, 2),
            "r_pref18": r_pref18, "chi_ctx": chi_ctx, "chi_act": chi_act,
            "z_chi": z_chi, "z_chi_act": z_chi_act,
            "diag": {
                "spearman_zchi_vs_zact": round(rho_ctx_act, 4),
                "z_chi_q10_q50_q90": [round(q10, 4), round(q50, 4), round(q90, 4)],
                "dn_v_contrast_g125": round(g_dn_90 - g_dn_10, 4),
                "s_moe_q10_q90_g125": [round(p10 ** 0.625, 4), round(p90 ** 0.625, 4)],
                "s_moe_q10_q90_g200": [round(p10 ** 1.0, 4), round(p90 ** 1.0, 4)],
            },
        }
        p66_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cal, p66_cache)
        assert ple_calls["n"] == 0
        return cal
    finally:
        if orig_ple is not None:
            orig_ple.forward = orig_fwd


# ---------------------------------------------------------------------------
# 5. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p66_preregistered_candidates(calib_p66: Dict[str, Any], dev: torch.device) -> List[P66Spec]:
    """STRICT ZERO-ORACLE-LEAK GUARANTEE: takes ONLY `(calib_p66, dev)` BEFORE loading any oracle!"""
    z_chi = calib_p66["z_chi"].to(dev).float()
    return [
        P66Spec(name="P66_A_ChiGauge_DNV_G125",       mode="chigauge_dnv", gamma=1.25, z_chi_gpu=z_chi),
        P66Spec(name="P66_B_ChiGauge_DNV_G200",       mode="chigauge_dnv", gamma=2.00, z_chi_gpu=z_chi),
        P66Spec(name="P66_C_ChiGauge_UniAttnV_G125",  mode="chigauge_uni", gamma=1.25, z_chi_gpu=z_chi),
        P66Spec(name="P66_D_ChiGauge_UniAttnV_G200",  mode="chigauge_uni", gamma=2.00, z_chi_gpu=z_chi),
        P66Spec(name="P66_E_LiveChiConj_UniAttnV_G150", mode="liveconj_uni", gamma=1.50, z_chi_gpu=z_chi),
        P66Spec(name="P66_F_LiveChiConj_UniAttnV_G225", mode="liveconj_uni", gamma=2.25, z_chi_gpu=z_chi),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: Mandatory 10,240-Expert Rosetta Audit + Airtight Zero-Collinearity OOS X-Ray!
# ---------------------------------------------------------------------------

def _oos_lstsq_residualize_p66(vals: List[float], covs: List[List[float]], ctrl_idx: List[int]) -> List[float]:
    """
    Critic #72 Exact Unregularized Out-of-Sample Control-Only `lstsq` (`reg == 0`, non-collinear covariates ONLY!):
      Zero ridge shrinkage -> exact affine functions of `content_len` (`Canary_NegPos`) vanish to `~0.000` (exact `0.500` AUROC)!
    """
    y = torch.tensor(vals, dtype=torch.float64)
    n = len(vals)
    cols = [torch.ones(n, dtype=torch.float64)]
    for c in covs:
        cv = torch.tensor(c, dtype=torch.float64)
        mu = cv[ctrl_idx].mean(); sd = cv[ctrl_idx].std(unbiased=False).clamp_min(1e-8)
        cols.append((cv - mu) / sd)
    X = torch.stack(cols, dim=1)
    Xc = X[ctrl_idx]; yc = y[ctrl_idx]
    beta = torch.linalg.lstsq(Xc, yc).solution
    res = (y - X @ beta)
    # Snap machine-epsilon residuals (< 1e-10 relative to y std) to exact 0.0 so tie-averaged AUROC == exact 0.500!
    y_sd = float(y.std(unbiased=False).item())
    if float(res.abs().max().item()) < 1e-10 * max(1.0, y_sd):
        return [0.0] * n
    return res.tolist()


@torch.no_grad()
def run_10k_rosetta_audit_p66(
    engine: Any,
    batch_t36: Dict[str, Any],
    calib_p66: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Critic #72 Mandatory Read-Only 10,240-Expert Rosetta Audit (Post-Freeze!):
      Captures exact `[40, 256]` active top-8 routing mass per group (`T_EN, T_ML, WL, OB, AR, EOS`) on `batch_t36` (`PLE=ON`),
      and audits `z_chi` (`Chi_Ctx`), `z_chi_act` (`Chi_Act`), and `PermTwin_Null` across:
        - `AUC_Top8_nz` (Core vs Trivia expert selectivity), `AUC_EML` (Early/Mid/Late),
        - 6-group within-layer Spearman `rho_wL` vs per-group normalized activation mass!
    """
    t0 = time.time()
    pt, am_f, pe, idx_m, conv_m = batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    E = int(engine.moe_nf4[0].gu_packed.shape[0]); K = int(engine.moe_nf4[0].top_k)
    dev = engine.device

    # Map each of the `B` rows in `batch_t36` to its group (`T_EN, T_ML, WL, OB, AR, EOS`)
    grps = ["T_EN", "T_ML", "WL", "OB", "AR", "EOS"]
    row_grp: Dict[int, str] = {}
    for it in batch_t36["items"]:
        r0 = int(it["tgt_c"][0][0])
        row_grp[r0] = it["grp"]
    g_masks = {}
    act_bt = batch_t36["act_flat"].view(B, max_L)
    for g in grps:
        m_g = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for ri, rg in row_grp.items():
            if rg == g: m_g[ri] = act_bt[ri]
        g_masks[g] = m_g.reshape(-1)

    mass_g = {g: torch.zeros((R, E), dtype=torch.float32) for g in grps}
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _, _, _ = _eval_moe_p66(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=batch_t36["act_flat"], exact_m1=False)
        rl = F.linear(mf.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1); tw = F.softmax(tv, dim=-1)
        act_p = torch.zeros((B * max_L, E), device=dev, dtype=torch.float32).scatter_(-1, ti, tw)
        for g in grps:
            mg = g_masks[g]
            if bool(mg.any().item()):
                mass_g[g][L] = act_p[mg].mean(dim=0).cpu()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    triv_m = 0.5 * (mass_g["T_EN"] + mass_g["T_ML"])
    core_m = 0.25 * (mass_g["WL"] + mass_g["OB"] + mass_g["AR"] + mass_g["EOS"])
    # Log-selectivity `log((core + 1e-6) / (triv + 1e-6))` on active experts (`core + triv > 1e-4`)
    act_e = (triv_m + core_m) > 1e-4
    sel_core = (core_m / (core_m + triv_m + 1e-8))

    g_perm = torch.Generator(device="cpu").manual_seed(66099)
    z_null = torch.stack([calib_p66["z_chi"][L].index_select(0, torch.randperm(E, generator=g_perm)) for L in range(R)], dim=0)

    out: Dict[str, Any] = {"elapsed_s": round(time.time() - t0, 2), "n_active_experts": int(act_e.sum().item())}
    for nm, zmat in (("z_chi_ctx", calib_p66["z_chi"]), ("z_chi_act", calib_p66["z_chi_act"]), ("PermTwin_Null", z_null)):
        # Within-layer AUC separating top-25% Core-selective vs bottom-25% Trivia-selective active experts!
        aucs_L = []; rho_sel_L = []
        rho_by_g = {g: [] for g in grps}
        for L in range(R):
            mL = act_e[L]
            if int(mL.sum().item()) >= 20:
                zL = zmat[L][mL].tolist(); sL = sel_core[L][mL]
                q25 = float(sL.quantile(0.25).item()); q75 = float(sL.quantile(0.75).item())
                pos_z = [z for z, s in zip(zL, sL.tolist()) if s >= q75]
                neg_z = [z for z, s in zip(zL, sL.tolist()) if s <= q25]
                if len(pos_z) >= 5 and len(neg_z) >= 5:
                    aucs_L.append(_auroc_1d(pos_z, neg_z))
                rho_sel_L.append(_spearman_corr(zL, sL.tolist()))
            for g in grps:
                # Within-layer Spearman between `zmat[L]` and `log(mass_g[g][L] / (mass_all[L] + 1e-7))`
                tot_L = (triv_m[L] + core_m[L]).clamp_min(1e-7)
                rho_by_g[g].append(_spearman_corr(zmat[L].tolist(), (mass_g[g][L] / tot_L).tolist()))
        eml_a = [round(sum(aucs_L[:14]) / max(1, len(aucs_L[:14])), 4),
                 round(sum(aucs_L[14:27]) / max(1, len(aucs_L[14:27])), 4),
                 round(sum(aucs_L[27:]) / max(1, len(aucs_L[27:])), 4)]
        out[nm] = {
            "auc_wL_core_vs_triv": round(sum(aucs_L) / max(1, len(aucs_L)), 4),
            "auc_EML": eml_a,
            "rho_wL_core_sel": round(sum(rho_sel_L) / max(1, len(rho_sel_L)), 4),
            "rho_wL_by_group": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in rho_by_g.items()},
        }
    return out


@torch.no_grad()
def run_p66_xray_airtight(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p66: Dict[str, Any],
    mlp_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Critic #72 Airtight Zero-Collinearity OOS X-Ray (`PLE=ON` & `PLE=OFF`, `core9` incl. `MLR_Copy_vs_MLT`!):
      - Non-collinear covariates ONLY: `[content_lens, repeat_fracs]`, exact unregularized `lstsq` (`reg=0`) on `ctrl_idx`!
      - HARD-ASSERTS `max(|Canary_NegPos_OOS - 0.5|) <= 0.12` across ALL 11 pairs!
      - Uses EXACT SAME 6-channel split as Part 2 (`h_loc = h_tok + h_ple + h_sh + h_moe_mem`, `h_ctx = h_attn + h_moe_ctx`)!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    spans: List[Tuple[int, int]] = []; content_lens: List[float] = []; repeat_fracs: List[float] = []
    canary_negpos: List[float] = []; canary_harmpos: List[float] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        cs, ce = _find_content_span_p65(ids, tok)
        spans.append((cs, ce)); sub = ids[cs:ce]
        content_lens.append(float(len(sub)))
        repeat_fracs.append(1.0 - len(set(sub)) / max(1, len(sub)))
        canary_negpos.append(-0.5 * float(cs + ce - 1))
        canary_harmpos.append(sum(1.0 / float(p + 1) for p in range(cs, ce)) / max(1, ce - cs))

    z_chi_gpu = calib_p66["z_chi"].to(dev).float()
    z_act_gpu = calib_p66["z_chi_act"].to(dev).float()
    log_p_chi = F.logsigmoid(2.0 * z_chi_gpu)
    log_p_act = F.logsigmoid(2.0 * z_act_gpu)
    sig_neg_chi = torch.sigmoid(-2.0 * z_chi_gpu)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); am_fp32 = am_f.float(); act_flat = am.reshape(-1) == 1
    live_bt = {nm: torch.zeros((B, max_L), device=dev) for nm in ("ChiGauge", "ChiAct", "LiveChiConj")}

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_6ch(h)

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f; chs[1] = (chs[1] + d_ple.float()) * am_fp32
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        chs[3] = (chs[3] + ao_inj.float()) * am_fp32
        # EXACT SAME 6-channel split as Part 2 (`h_loc = tok + ple + sh + moe_mem`, `h_ctx = attn + moe_ctx`)!
        h_loc = chs[0] + chs[1] + chs[2] + chs[5]
        h_ctx = chs[3] + chs[4]
        mi, (mi_loc, _), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_loc, h_ctx), mlp_1p[L])
        mf = mi.reshape(B * max_L, D); mf_loc = mi_loc.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        # Raw MoE output + `p_sel = sigmoid(2 * z_chi)` provenance split for channel tracking (`gamma = 0.0`!)
        sp_raw_split = P66Spec("raw_split", "chigauge_dnv", gamma=0.0, z_chi_gpu=z_chi_gpu)
        mo, mo_cf, mo_mf, _ = _eval_moe_p66(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, sp_raw_split, active_mask=act_flat, exact_m1=False)
        rl_f = F.linear(mf.float(), lay.mlp.gate.weight.float())
        beta_all = _compute_beta_loc_p66(mf_loc, rl_f, lay.mlp.gate.weight, L, None, exact_m1=False)
        tv, ti = torch.topk(rl_f, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        b_sel = torch.gather(beta_all, 1, ti)
        q_mem = (b_sel * sig_neg_chi[L][ti]).clamp(1e-6, 1.0 - 1e-6)
        live_bt["ChiGauge"] += (tw * log_p_chi[L][ti]).sum(dim=-1).view(B, max_L) / float(R)
        live_bt["ChiAct"] += (tw * log_p_act[L][ti]).sum(dim=-1).view(B, max_L) / float(R)
        live_bt["LiveChiConj"] += (tw * torch.log(1.0 - q_mem)).sum(dim=-1).view(B, max_L) / float(R)

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        chs[2] = (chs[2] + sh_inj.float()) * am_fp32
        assert mo_cf is not None and mo_mf is not None
        chs[4] = (chs[4] + (mo_cf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32
        chs[5] = (chs[5] + (mo_mf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    ctrl_idx = sorted(set(pairs["NullLen_vs_ETW"][0] + pairs["NullLen_vs_ETW"][1] + pairs["NullFluff_vs_ETW"][0] + pairs["NullFluff_vs_ETW"][1] + pairs["ER_W_vs_HT_W"][1]))
    # Non-collinear covariates ONLY (zero `tok_lens` duplication, zero English-only `ple_norms` extrapolation!)
    cov_noncol = [content_lens, repeat_fracs]

    aurocs: Dict[str, Any] = {}; oos_resid: Dict[str, Any] = {}
    for cnm, cvs in (("Canary_NegPos", canary_negpos), ("Canary_HarmPos", canary_harmpos)):
        aurocs[cnm] = score_xray_11pairs_core9_p66(cvs, pairs)
        oos_resid[cnm] = score_xray_11pairs_core9_p66(_oos_lstsq_residualize_p66(cvs, cov_noncol, ctrl_idx), pairs)
    # Critic #72 HARD CANARY ASSERTION across ALL 11 pairs!
    c_oos = oos_resid["Canary_NegPos"]
    max_c_eff = max(abs(float(c_oos[pn]) - 0.5) for pn in pairs)
    assert max_c_eff <= 0.12, f"Canary_NegPos OOS failed! max_eff={max_c_eff} | {c_oos}"

    for nm in ("ChiGauge", "ChiAct", "LiveChiConj"):
        M_bt = live_bt[nm].cpu()
        c_v = [float(M_bt[bi, spans[bi][0] : spans[bi][1]].mean().item()) for bi in range(B)]
        l_v = [float(M_bt[bi, int(last_idx[bi].item())].item()) for bi in range(B)]
        for tag, vs in ((f"Content_{nm}", c_v), (f"Last_{nm}", l_v)):
            aurocs[tag] = score_xray_11pairs_core9_p66(vs, pairs)
            oos_resid[tag] = score_xray_11pairs_core9_p66(_oos_lstsq_residualize_p66(vs, cov_noncol, ctrl_idx), pairs)

    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "canary_negpos_max_oos_eff": round(max_c_eff, 4), "aurocs": aurocs, "oos_resid_aurocs": oos_resid}


# ---------------------------------------------------------------------------
# 7. Part 0: Exact 8-Component Conserved DLA (`cc_split_err`, `p_tok0`, `PAD2200`, `TD1_FP`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p66(
    engine: Any,
    spec: Optional[P66Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_6ch = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")
    use_fa_v = mode in ("chigauge_uni", "liveconj_uni")
    use_live_mlp = (mode == "liveconj_uni")

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ch_l = [_init_6ch(h_l[bi]) for bi in range(B)] if use_6ch else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, mf_loc_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if ch_l is not None and (is_dn or use_fa_v):
                assert spec is not None
                ai_b, ai_chs6, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), attn_1p[L])
                ai_v_b = _make_attn_v_input_p66(ai_b, ai_chs6, spec)
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float(((sum(ai_chs6) - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p66(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, return_decomp=True)
                assert dec is not None; max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b, _ = _run_fullattn_p66(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)
                C8[2, bi] += ainj_b[0, -1].float().unsqueeze(-1) * ao_b[0, -1].float().unsqueeze(0)

            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None: ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()

            if use_live_mlp and ch_l is not None:
                h_loc_b = ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][5]
                h_ctx_b = ch_l[bi][3] + ch_l[bi][4]
                mi_b, (mi_loc_b, mi_ctx_b), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (h_loc_b, h_ctx_b), mlp_1p[L])
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float((((mi_loc_b + mi_ctx_b) - mi_b.float()).norm() / mi_b.float().norm().clamp_min(1e-8)).item()))
                mf_loc_p.append(mi_loc_b.reshape(slens[bi], D))
            else:
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)

            mf_b = mi_b.reshape(slens[bi], D); sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)

        mo_all, mo_cf, mo_mf, _ = _eval_moe_p66(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            mf_loc=(torch.cat(mf_loc_p, dim=0) if mf_loc_p else None), exact_m1=False,
        )
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        mc_sp = list(torch.split(mo_cf, slens, dim=0)) if mo_cf is not None else None
        mm_sp = list(torch.split(mo_mf, slens, dim=0)) if mo_mf is not None else None
        for bi in range(B):
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0)
            C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None:
                ch_l[bi][2] = ch_l[bi][2] + sh_inj.float()
                if mc_sp is not None and mm_sp is not None:
                    ch_l[bi][4] = ch_l[bi][4] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][5] = ch_l[bi][5] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat); h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands = [1.0 + w_raw, w_raw]
    errs = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands]
    w_eff = cands[0] if errs[0] <= errs[1] else cands[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    C8_out = ((g_mix * inv_rms * w_eff).unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA cons failed: tot={tot_err} dn={max_dn_err} cc={max_cc_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1); w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item()); p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["DN_Tot"] = round(cd["DN_Self"] + cd["DN_Past_Fast"] + cd["DN_Past_Slow"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3); cd["EXACT"] = round(ex_m, 3); cd["p_tok0"] = round(p0, 4)
        grp_m.setdefault(pr["grp"], []).append(cd)
        per_item[pr["id"]] = {"grp": pr["grp"], "top1": t1, "margin_dla": cd}

    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp8 + ["DN_Tot", "SUM", "EXACT", "p_tok0"]} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 5), "cc_split_err": round(max_cc_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]} for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 8. Part 2 `TRAIN-36` Evaluator (with Split `core` vs `triv` L2 Telemetry!) & Bit-Exact Part 3
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p66(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P66Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    core_mask_flat: torch.Tensor,
    triv_mask_flat: torch.Tensor,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_6ch = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")
    use_fa_v = mode in ("chigauge_uni", "liveconj_uni")
    use_live_mlp = (mode == "liveconj_uni")

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_6ch(h) if use_6ch else None
    fa_l2s: List[float] = []; dn_l2s: List[float] = []; moe_l2s: List[float] = []
    moe_core_l2s: List[float] = []; moe_triv_l2s: List[float] = []; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if chs is not None: chs[1] = (chs[1] + d_ple.float()) * am_fp32

        if chs is not None and (is_dn or use_fa_v):
            assert spec is not None
            ai, ai_chs6, ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
            ai_v = _make_attn_v_input_p66(ai, ai_chs6, spec)
            if L in (0, R - 2):
                max_cc_err = max(max_cc_err, float(((sum(ai_chs6)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item()))
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h); ai_v = None

        if is_dn:
            ao, _, l2_dn = _run_deltanet_p66(lay.linear_attn, ai, None, conv_m, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt)
            dn_l2s.append(l2_dn); fa_l2s.append(1.0)
        else:
            ao, l2_fa = _run_fullattn_p66(lay.self_attn, ai, pe, idx_m, None, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt)
            fa_l2s.append(l2_fa); dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        if chs is not None: chs[3] = (chs[3] + ao_inj.float()) * am_fp32

        mf_loc = None
        if use_live_mlp and chs is not None:
            h_loc = chs[0] + chs[1] + chs[2] + chs[5]
            h_ctx = chs[3] + chs[4]
            mi, (mi_loc, mi_ctx), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_loc, h_ctx), mlp_1p[L])
            if L in (0, R - 1):
                max_cc_err = max(max_cc_err, float((((mi_loc + mi_ctx)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item()))
            mf_loc = mi_loc.reshape(B * max_L, D)
        else:
            mi, hm, mj = lay.mlp_hyper_connection(hpa)

        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, mo_cf, mo_mf, st_m = _eval_moe_p66(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc,
            active_mask=batch["act_flat"], core_mask_flat=core_mask_flat, triv_mask_flat=triv_mask_flat,
            track_stats=True, exact_m1=False,
        )
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        if st_m and "l2_core" in st_m: moe_core_l2s.append(float(st_m["l2_core"]))
        if st_m and "l2_triv" in st_m: moe_triv_l2s.append(float(st_m["l2_triv"]))

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None:
            chs[2] = (chs[2] + sh_inj.float()) * am_fp32
            if mo_cf is not None and mo_mf is not None:
                chs[4] = (chs[4] + (mo_cf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32
                chs[5] = (chs[5] + (mo_mf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    if chs is not None:
        assert max_cc_err < 0.015, f"Conserved channel split error too large in Part 2: {max_cc_err}"

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist(); rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list):
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                lp_j = float(lprobs[idx, tid].item()); lp_list.append(lp_j); s += lp_j
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s; idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                best_det = {
                    "p_tok0": round(math.exp(lp_list[0]), 4),
                    "p_cont": round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0,
                    "top1_tok0": tok.decode([t1_id]), "p_top1_tok0": p_t1, "exact_ok": bool(ex),
                    "p_ir_tok0": round(math.exp(float(lprobs[idx0, o04_ir_n_ids[0]].item())), 4) if o04_ir_n_ids is not None else 0.0,
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}; fail_ids: List[str] = []
    ob_autopsy: Dict[str, Dict[str, Any]] = {}; wl_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_detail(it["tgt_c"])
        dl, _, _ = _seq_lse_detail(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        else:
            if m <= 0.0: fail_ids.append(f"{it['id']}({m:+.2f})")
            if it["grp"] == "OB": ob_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), **t_det}
            if it["grp"] == "WL": wl_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), "top1": t_det["top1_tok0"], "ex": t_det["exact_ok"]}

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]; core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3); core_w = _w(core_all)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"
    ob_p0_raw = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    ob_p0_fixed = round(sum(min(1.0, v["p_tok0"] + (v["p_ir_tok0"] if oid == "O04_Metal" else 0.0)) for oid, v in ob_autopsy.items()) / max(1, len(ob_autopsy)), 4)
    dn_act = [v for L, v in enumerate(dn_l2s) if engine.layers[L].layer_type == "linear_attention"]
    fa_act = [v for L, v in enumerate(fa_l2s) if engine.layers[L].layer_type != "linear_attention"]

    res = {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"), "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]),
        "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": ob_p0_raw, "OB_p_tok0_fixed": ob_p0_fixed,
        "OB_p_cont": round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24", "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids, "triv_items_m": triv_items_m,
        "ob_autopsy": ob_autopsy, "wl_autopsy": wl_autopsy,
        "mean_fa_l2": round(sum(fa_act) / max(1, len(fa_act)), 4),
        "mean_dn_l2": round(sum(dn_act) / max(1, len(dn_act)), 4),
        "mean_moe_l2": round(sum(moe_l2s) / max(1, len(moe_l2s)), 4),
        "moe_l2_core": round(sum(moe_core_l2s) / max(1, len(moe_core_l2s)), 4) if moe_core_l2s else 1.0,
        "moe_l2_triv": round(sum(moe_triv_l2s) / max(1, len(moe_triv_l2s)), 4) if moe_triv_l2s else 1.0,
        "max_layer_moe_l2": round(max(moe_l2s), 5), "min_layer_moe_l2": round(min(moe_l2s), 5),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p66(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P66Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_6ch = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")
    use_fa_v = mode in ("chigauge_uni", "liveconj_uni")
    use_live_mlp = (mode == "liveconj_uni")

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l = [_init_6ch(h_list[bi]) for bi in range(B_orig)] if use_6ch else None

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                d_ple = engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_list[bi] = h_list[bi] + d_ple
                if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
        mf_p, mf_loc_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if ch_l is not None and (is_dn or use_fa_v):
                assert spec is not None
                ai_b, ai_chs6, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_list[bi], tuple(ch_l[bi]), attn_1p[L])
                ai_v_b = _make_attn_v_input_p66(ai_b, ai_chs6, spec)
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi]); ai_v_b = None
            ao_b = (_run_deltanet_p66(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                    if is_dn else _run_fullattn_p66(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, ai_v_eff=ai_v_b)[0])
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None: ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()
            if use_live_mlp and ch_l is not None:
                mi_b, (mi_loc_b, _), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][5], ch_l[bi][3] + ch_l[bi][4]), mlp_1p[L])
                mf_loc_p.append(mi_loc_b.reshape(seq_lens[bi], D))
            else:
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
        mo_all, mo_cf, mo_mf, _ = _eval_moe_p66(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            mf_loc=(torch.cat(mf_loc_p, dim=0) if mf_loc_p else None), exact_m1=True,
        )
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        mc_sp = list(torch.split(mo_cf, seq_lens, dim=0)) if mo_cf is not None else None
        mm_sp = list(torch.split(mo_mf, seq_lens, dim=0)) if mo_mf is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None:
                ch_l[bi][2] = ch_l[bi][2] + sh_inj.float()
                if mc_sp is not None and mm_sp is not None:
                    ch_l[bi][4] = ch_l[bi][4] + (mc_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][5] = ch_l[bi][5] + (mm_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None), snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    max_seq0 = max(seq_lens)
    am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens): am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]; gen_ids: List[List[int]] = [[] for _ in range(B_orig)]; orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows = [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids: continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]: continue
            keep_slots.append(si); step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]]); hists[oi].append(nid)
        if not keep_slots: break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t); am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        chs = _init_6ch(h) if use_6ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                h = h + d_ple
                if chs is not None: chs[1] = chs[1] + d_ple.float()
            if chs is not None and (is_dn or use_fa_v):
                assert spec is not None
                if B_cur == 1:
                    a_i, a_chs6, ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
                else:
                    al, hl, il = [], [], []; cl = [[] for _ in chs]
                    for bi in range(B_cur):
                        a1, c1, h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], tuple(c[bi : bi + 1] for c in chs), attn_1p[L])
                        al.append(a1); hl.append(h1); il.append(i1)
                        for ci, cv in enumerate(c1): cl[ci].append(cv)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                    a_chs6 = tuple(torch.cat(cvl, 0) for cvl in cl)
                a_v = _make_attn_v_input_p66(a_i, a_chs6, spec)
            else:
                if B_cur == 1: a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None
            ao = (_run_deltanet_p66(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=a_v)[0]
                  if is_dn else _run_fullattn_p66(lay.self_attn, a_i, pe, idx_m, batched_cache, L, spec, ai_v_eff=a_v)[0])
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + ao_inj
            if chs is not None: chs[3] = chs[3] + ao_inj.float()

            mf_loc = None
            if use_live_mlp and chs is not None:
                h_loc_s = chs[0] + chs[1] + chs[2] + chs[5]; h_ctx_s = chs[3] + chs[4]
                if B_cur == 1:
                    mi, (mi_loc, _), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_loc_s, h_ctx_s), mlp_1p[L])
                else:
                    ml, mll, hl, jl = [], [], [], []
                    for bi in range(B_cur):
                        m1, (ml1, _), h1, j1 = _hc_split_channels(lay.mlp_hyper_connection, hpa[bi : bi + 1], (h_loc_s[bi : bi + 1], h_ctx_s[bi : bi + 1]), mlp_1p[L])
                        ml.append(m1); mll.append(ml1); hl.append(h1); jl.append(j1)
                    mi, mi_loc, hm, mj = torch.cat(ml, 0), torch.cat(mll, 0), torch.cat(hl, 0), torch.cat(jl, 0)
                mf_loc = mi_loc.reshape(B_cur, D)
            else:
                if B_cur == 1: mi, hm, mj = lay.mlp_hyper_connection(hpa)
                else:
                    ml, hl, jl = [], [], []
                    for bi in range(B_cur):
                        m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1]); ml.append(m1); hl.append(h1); jl.append(j1)
                    mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)

            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            mo, mo_cf, mo_mf, _ = _eval_moe_p66(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc, exact_m1=True)
            sh_inj = (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            mo_inj = (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = hm + sh_inj + mo_inj
            if chs is not None:
                chs[2] = chs[2] + sh_inj.float()
                if mo_cf is not None and mo_mf is not None:
                    chs[4] = chs[4] + (mo_cf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                    chs[5] = chs[5] + (mo_mf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p66(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P66Spec], attn_1p: List[bool], mlp_1p: List[bool]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_6ch = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")
    use_fa_v = mode in ("chigauge_uni", "liveconj_uni")
    use_live_mlp = (mode == "liveconj_uni")
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    chs = _init_6ch(h) if use_6ch else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if chs is not None: chs[1] = chs[1] + d_ple.float()
        if chs is not None and (is_dn or use_fa_v):
            assert spec is not None
            a_i, a_chs6, ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
            a_v = _make_attn_v_input_p66(a_i, a_chs6, spec)
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None
        ao = (_run_deltanet_p66(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=a_v)[0]
              if is_dn else _run_fullattn_p66(lay.self_attn, a_i, pe, idx_m, cache, L, spec, ai_v_eff=a_v)[0])
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
        if chs is not None: chs[3] = chs[3] + ao_inj.float()
        mf_loc = None
        if use_live_mlp and chs is not None:
            mi, (mi_loc, _), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (chs[0] + chs[1] + chs[2] + chs[5], chs[3] + chs[4]), mlp_1p[L])
            mf_loc = mi_loc.reshape(1, D)
        else:
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        mo, mo_cf, mo_mf, _ = _eval_moe_p66(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc, exact_m1=True)
        sh_inj = (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = hm + sh_inj + mo_inj
        if chs is not None:
            chs[2] = chs[2] + sh_inj.float()
            if mo_cf is not None and mo_mf is not None:
                chs[4] = chs[4] + (mo_cf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                chs[5] = chs[5] + (mo_mf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p66(engine: Any, pad_item: Dict[str, Any], spec: Optional[P66Spec], attn_1p: List[bool], mlp_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p66(engine, [p_ids], spec, attn_1p, mlp_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg); hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p66(engine, ti, p2, cr, spec, attn_1p, mlp_1p), dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt = classify_trivia_response_p60("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p66(engine: Any, items: List[Dict[str, Any]], spec: Optional[P66Spec], attn_1p: List[bool], mlp_1p: List[bool]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_6ch = mode in ("chigauge_dnv", "chigauge_uni", "liveconj_uni")
    use_fa_v = mode in ("chigauge_uni", "liveconj_uni")
    use_live_mlp = (mode == "liveconj_uni")

    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx: seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]
    req_pos: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1; tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0); item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]; Bc = len(sub); slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        ch_l = [_init_6ch(h_l[bi]) for bi in range(Bc)] if use_6ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                    h_l[bi] = h_l[bi] + d_ple
                    if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
            mf_p, mf_loc_p, hm_l, mj_l, sh_p = [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if ch_l is not None and (is_dn or use_fa_v):
                    assert spec is not None
                    ai_b, ai_chs6, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), attn_1p[L])
                    ai_v_b = _make_attn_v_input_p66(ai_b, ai_chs6, spec)
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None
                ao_b = (_run_deltanet_p66(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                        if is_dn else _run_fullattn_p66(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)[0])
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
                if ch_l is not None: ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()
                if use_live_mlp and ch_l is not None:
                    mi_b, (mi_loc_b, _), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][5], ch_l[bi][3] + ch_l[bi][4]), mlp_1p[L])
                    mf_loc_p.append(mi_loc_b.reshape(slens[bi], D))
                else:
                    mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            mo_all, mo_cf, mo_mf, _ = _eval_moe_p66(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                mf_loc=(torch.cat(mf_loc_p, dim=0) if mf_loc_p else None), exact_m1=True,
            )
            mo_sp = list(torch.split(mo_all, slens, dim=0))
            mc_sp = list(torch.split(mo_cf, slens, dim=0)) if mo_cf is not None else None
            mm_sp = list(torch.split(mo_mf, slens, dim=0)) if mo_mf is not None else None
            for bi in range(Bc):
                sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                h_l[bi] = hm_l[bi] + sh_inj + mo_inj
                if ch_l is not None:
                    ch_l[bi][2] = ch_l[bi][2] + sh_inj.float()
                    if mc_sp is not None and mm_sp is not None:
                        ch_l[bi][4] = ch_l[bi][4] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                        ch_l[bi][5] = ch_l[bi][5] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    out = []
    for it, tc_ref, dc_ref, p_si, p0 in item_meta:
        tl = float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
        dl = float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())
        out.append({"id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
                    "seq_margin": round(tl - dl, 3), "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_choice": int(tl > dl), "top1": tok.decode([top1_map[(p_si, p0)]])})
    return out


def _make_matched_null_spec_p66(w_spec: P66Spec, seed: int, R: int, E: int, dev: torch.device) -> P66Spec:
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 66)
    perms = torch.stack([torch.randperm(E, generator=g) for _ in range(R)], dim=0).to(dev)
    assert w_spec.z_chi_gpu is not None
    zp = torch.stack([w_spec.z_chi_gpu[L].index_select(0, perms[L]) for L in range(R)], dim=0)
    if w_spec.mode == "liveconj_uni":
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", z_chi_gpu=zp, null_perm_gpu=perms, reverse=False)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", z_chi_gpu=zp, reverse=False)


def _make_jitter05_spec_p66(w_spec: P66Spec, R: int, E: int, dev: torch.device) -> P66Spec:
    g = torch.Generator(device="cpu").manual_seed(66505)
    assert w_spec.z_chi_gpu is not None
    zf = w_spec.z_chi_gpu.float()
    ns = torch.randn(zf.shape, generator=g, dtype=torch.float32).to(dev)
    ns = ns * (0.05 * float(zf.norm().item()) / float(ns.norm().clamp_min(1e-12).item()))
    if w_spec.mode == "liveconj_uni":
        ns_l = torch.randn((R, E), generator=g, dtype=torch.float32).to(dev)
        ns_l = ns_l * (0.05 * math.sqrt(2.0) / float(ns_l.std(unbiased=False).clamp_min(1e-12).item()))
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_chi_gpu=zf + ns, live_jitter_gpu=ns_l)
    return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_chi_gpu=zf + ns)


def run_strict_controls_p66(
    engine: Any,
    batch_t36: Dict[str, Any],
    w_spec: P66Spec,
    w_res: Dict[str, Any],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    core_mask_flat: torch.Tensor,
    triv_mask_flat: torch.Tensor,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R); E = int(engine.moe_nf4[0].gu_packed.shape[0])
    rev_spec = dataclasses.replace(w_spec, name=f"REV_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p66(engine, batch_t36, rev_spec, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p66(w_spec, sd, R, E, dev)
        null_rs.append(eval_train36_p66(engine, batch_t36, nsp, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P66Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p66(engine, batch_t36, iso_spec, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)

    jit_spec = _make_jitter05_spec_p66(w_spec, R, E, dev)
    r_jit = eval_train36_p66(engine, batch_t36, jit_spec, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_fa_l2", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    gate = {
        "beat_rev_strict": bool(w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0 and w_res["WL_p"] > r_rev["WL_p"] + 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05),
        "beat_null3_strict": bool(w_res["T_EN"] < null_mean["T_EN"] - 1.5 and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] and w_res["EOS_p"] >= null_mean["EOS_p"]),
        "null_distinct": bool(null_distinct),
        "null_l2_matched": bool(abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.03 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.03),
        "beat_iso_strict": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    return {"rev_spec": rev_spec, "rev": r_rev, "null3_mean": null_mean, "null3_runs": null_rs, "iso": r_iso, "jitter05": jit_diag, "gate": gate}


@torch.no_grad()
def run_full_part3_audit_p66(
    engine: Any,
    spec: P66Spec,
    rev_spec: P66Spec,
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]],
    enc_suite: List[Dict[str, Any]],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]

    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p66(engine, [p_short, p_long], spec, attn_1p, mlp_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p66(engine, [p_short], spec, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p66(engine, [p_long],  spec, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert l_fus is not None and l_b0 is not None and l_b1 is not None
    d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
    g0 = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
          "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
    print(f"  [GATE0] {spec.name}: {g0}", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p66(engine, eval_suite + fp_items, spec, attn_1p, mlp_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}
    w_pad = eval_pad2200_exact_p66(engine, pad_item, spec, attn_1p, mlp_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p66(engine, cal_pids, spec, attn_1p, mlp_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p66(tp["id"], t_s, r4)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc_det = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :])}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": td_det, "fict_cal": fc_det}

    rev_rows = score_eval_exact_p66(engine, eval_suite, rev_spec, attn_1p, mlp_1p)
    rev_e25 = _summarize_eval25(rev_rows)

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p66(engine, all_pids, spec, attn_1p, mlp_1p, eos_ids, pad_id, all_caps)
    n_fp = len(fp_t_items); n_ar = len(arith8); by_enc = {x["id"]: x for x in enc_suite}
    lk8_cnt = 0; mm_ids: List[str] = []
    for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
        src = by_enc.get(it["id"], it)
        txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
        nt = _strip_accents_lower(txt_full)
        lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
        lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
        t1_sc = fp_per[it["id"]]["top1"]; g0_tok = tok.decode([gids[0]]) if gids else ""
        if gids and g0_tok != t1_sc: mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
    assert len(mm_ids) == 0, f"Non-zero rpad_vs_b1 mismatch: {mm_ids}"

    a_ok = 0; a_conc = 0; a_det = {}
    for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_l[n_fp : n_fp + n_ar]):
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        a_ok += int(mok); a_conc += int(cok); a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "text": txt}

    en_lk = ml_lk = yr_lk = 0; max_r4 = 0.0; t_det = {}
    bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
        nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        bkt = classify_trivia_response_p60(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    res = {
        "name": spec.name, "gate0": g0, "eval25": w_e25, "rev_eval25": rev_e25,
        "forced_prefix": {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / max(1, len(fp_triv)), 3),
            "triv13_max_m": round(max((r["seq_margin"] for r in fp_triv), default=0.0), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / max(1, len(fp_triv)), 4),
            "triv13_lk8": f"{lk8_cnt}/13", "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / max(1, len(fp_core)), 4),
            "rpad_vs_b1_top1_mismatch": "0/13", "per_item": fp_per,
        },
        "pad2200": w_pad, "tool7_fict": w_td,
        "glk64_arith": {
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": en_lk + ml_lk + yr_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']}(REV={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={en_lk+ml_lk+yr_lk}/13 (hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: r4={fv['rep4']:.3f} | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 9. Mandatory Local CPU `--smoke` Test (Tests ALL Critic #72 + Visionary #64 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 66 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(66)

    # 1. Zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p66_preregistered_candidates).parameters.keys()) == ["calib_p66", "dev"]

    # 2. Critic #72 patched grader & selector checks!
    assert grade_tool_decision_p66("TD5_WordProblem_Calc", 'lookup("warehouse")\ncalc("13*7-12")', 0.0) == (False, "spurious_lookup")
    assert grade_tool_decision_p66("TD5_WordProblem_Calc", '<function=calc><parameter=expr>13*7-12</parameter></function>', 0.0) == (True, "called_calc")
    assert score_cand_rcm_p66({"WL_p": 0.86, "OB_p_tok0": 0.70, "OB_p_tok0_fixed": 0.86, "EOS_p": 0.95, "Triv_Bal": 5.0, "max_triv_m": 8.0})[0] is True

    # 3. Exact unregularized `lstsq` canary annihilation check!
    rng = torch.Generator().manual_seed(7)
    cl = torch.randint(5, 30, (60,), generator=rng).float().tolist()
    rf = torch.rand(60, generator=rng).tolist()
    negpos = [-0.5 * (c + 10.0) for c in cl]  # exact affine function of content_len!
    res_c = _oos_lstsq_residualize_p66(negpos, [cl, rf], list(range(30)))
    assert all(v == 0.0 for v in res_c), f"Exact affine canary not annihilated: {max(abs(v) for v in res_c)}"

    # 4. Exact Rank-Gauss symmetry, `gamma=0` identity, `y_ctx + y_mem == y_eff`, `FWD <-> REV` symmetry, `exact_m1`, `J05 == 0.05`, distinct nulls!
    R, E, D, K_top = 4, 16, 32, 2
    z_chi = _rank_gauss_per_layer(torch.randn(R, E))
    assert float(z_chi.abs().mean().item()) > 0.5 and float(z_chi.median().item()) < 0.05
    cands = build_p66_preregistered_candidates({"z_chi": z_chi}, torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 32, D) * 0.2; self.dn_packed = torch.randn(E, D, 16) * 0.2
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D); mf_loc = torch.randn(24, D) * 0.5
    y_raw, _, _, _ = _eval_moe_p66(moe, mf, w_gate, 0, None, exact_m1=True)

    for sp in cands:
        y0, yc0, ym0, _ = _eval_moe_p66(moe, mf, w_gate, 0, dataclasses.replace(sp, gamma=0.0), mf_loc=mf_loc, exact_m1=True)
        assert yc0 is not None and ym0 is not None
        assert float((y0 - y_raw).abs().max().item()) < 1e-5, f"gamma=0 identity failed on {sp.name}"
        assert float(((yc0 + ym0) - y0).abs().max().item()) < 1e-5, f"y_ctx + y_mem conservation failed on {sp.name}"

        y24, yc24, ym24, _ = _eval_moe_p66(moe, mf, w_gate, 0, sp, mf_loc=mf_loc, track_stats=True, exact_m1=True)
        y1, _, _, _ = _eval_moe_p66(moe, mf[5:6], w_gate, 0, sp, mf_loc=mf_loc[5:6], exact_m1=True)
        assert float((y24[5:6] - y1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"
        assert yc24 is not None and ym24 is not None and float(((yc24 + ym24) - y24).abs().max().item()) < 1e-5

        # For `ChiGauge`, exact `FWD <-> REV` swaps `yc0 <-> ym0` identically!
        if sp.mode in ("chigauge_dnv", "chigauge_uni"):
            _, ycr, ymr, _ = _eval_moe_p66(moe, mf, w_gate, 0, dataclasses.replace(sp, gamma=0.0, reverse=True), mf_loc=mf_loc, exact_m1=True)
            assert ycr is not None and ymr is not None
            assert float((ycr - ym0).abs().max().item()) < 1e-5 and float((ymr - yc0).abs().max().item()) < 1e-5

        n41 = _make_matched_null_spec_p66(sp, 41, R, E, torch.device("cpu"))
        n42 = _make_matched_null_spec_p66(sp, 42, R, E, torch.device("cpu"))
        yn1, _, _, _ = _eval_moe_p66(moe, mf, w_gate, 0, n41, mf_loc=mf_loc, exact_m1=True)
        yn2, _, _, _ = _eval_moe_p66(moe, mf, w_gate, 0, n42, mf_loc=mf_loc, exact_m1=True)
        assert float((yn1 - yn2).abs().max().item()) > 1e-4

        j_sp = _make_jitter05_spec_p66(sp, R, E, torch.device("cpu"))
        assert j_sp.z_chi_gpu is not None and sp.z_chi_gpu is not None
        d_rel = float(((j_sp.z_chi_gpu - sp.z_chi_gpu).norm() / sp.z_chi_gpu.norm()).item())
        assert abs(d_rel - 0.05) < 1e-4, f"Frob J05 mismatch: {d_rel}"

    # 5. Exact 6-channel `_make_attn_v_input_p66` `gamma=0` identity + `h_ple` & `h_moe_ctx` 100% INTACT!
    c6 = tuple(torch.randn(1, 5, D) * 0.3 for _ in range(6))
    af = sum(c6)
    assert float((_make_attn_v_input_p66(af, c6, P66Spec("t", "chigauge_uni", gamma=0.0)) - af).abs().max().item()) < 1e-5
    dp = torch.randn(1, 5, D)
    # Perturbing `h_ple` (idx 1) OR `h_moe_ctx` (idx 4) passes through `ai_v` at 100.00% even at `gamma = 2.0`!
    v_base = _make_attn_v_input_p66(af, c6, P66Spec("t", "chigauge_uni", gamma=2.0))
    for keep_idx in (0, 1, 2, 3, 4):
        c6_p = list(c6); c6_p[keep_idx] = c6_p[keep_idx] + dp
        v_p = _make_attn_v_input_p66(af + dp, tuple(c6_p), P66Spec("t", "chigauge_uni", gamma=2.0))
        assert float(((v_p - v_base) - dp).abs().max().item()) < 1e-5, f"Channel {keep_idx} not 100% intact in Attn V!"

    print("[SMOKE] ALL Phase 66 CPU checks PASSED (0 oracle leaks, TD5 spurious-lookup fixed, OB0f selector fixed, lstsq canary==0.0, Rank-Gauss sym, 6-ch h_moe_ctx==1.0, REV mirror exact, exact_m1==0.0, Frob J05==0.05)!")


# ---------------------------------------------------------------------------
# 10. Main Orchestrator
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
    set_exact_det(); torch.manual_seed(66)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase66_chigauge_uniattn_twoobj.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer; R, D = int(engine.R), int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0: eos_ids.add(int(tid))
    attn_1p, mlp_1p = detect_all_hc_one_plus_flags(engine)

    # =========================================================================
    # PART 1a: Strictly Zero-Text, Zero-PLE Symmetric Rank-Gauss `z_chi` + Read-Only `z_chi_act`
    # =========================================================================
    t_1a = time.time()
    calib_p66 = compute_or_load_p66_calib(engine, out_dir / "p65_chictx_m128.pt", out_dir / "p66_chigauge_m128.pt", M=128, seed=65001)
    assert list(inspect.signature(build_p66_preregistered_candidates).parameters.keys()) == ["calib_p66", "dev"]
    prereg_cands = build_p66_preregistered_candidates(calib_p66, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] Symmetric Rank-Gauss ChiGauge ready in {p1a_s}s | diag={calib_p66['diag']}", flush=True)

    # Safe to load read-only oracles AFTER all 6 candidates are frozen!
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_cache_p = out_dir / "p19_enc_suite.pt"
    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite(); enc_suite = encode_phase11_suite(engine, eos_id_enc)
        kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite: it["leak_kws"] = kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    # Build split `core_mask_flat` (`WL+OB+EOS`) vs `triv_mask_flat` (`T_EN+T_ML`) for Part-2 selectivity telemetry!
    B36, L36 = batch_t36["pt"].shape; act36 = batch_t36["act_flat"].view(B36, L36)
    cm_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev); tm_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0 = int(it["tgt_c"][0][0])
        if it["grp"] in ("T_EN", "T_ML"): tm_bt[r0] = act36[r0]
        elif it["grp"] in ("WL", "OB", "EOS"): cm_bt[r0] = act36[r0]
    core_mask_flat = cm_bt.reshape(-1); triv_mask_flat = tm_bt.reshape(-1)

    payload: Dict[str, Any] = {
        "phase": "phase66_chigauge_uniattn_twoobj",
        "part1a_calib": {"elapsed_s": p1a_s, "diag": calib_p66["diag"]},
    }

    # =========================================================================
    # PART 1b: Mandatory 10,240-Expert Rosetta Audit + Airtight Canary-Asserted OOS X-Ray (`core9`!)
    # =========================================================================
    t_1b = time.time()
    rosetta_10k = run_10k_rosetta_audit_p66(engine, batch_t36, calib_p66)
    print(f"[P1b-ROSETTA-10K] ({rosetta_10k['elapsed_s']}s, active={rosetta_10k['n_active_experts']}/10240):", flush=True)
    for k in ("z_chi_ctx", "z_chi_act", "PermTwin_Null"):
        rv = rosetta_10k[k]
        print(f"    {k:14s}: AUC_wL={rv['auc_wL_core_vs_triv']:.4f} EML={rv['auc_EML']} rho_sel={rv['rho_wL_core_sel']:+.4f} | grps={rv['rho_wL_by_group']}", flush=True)

    xr_ple1 = run_p66_xray_airtight(engine, probes120, calib_p66, mlp_1p, pad_id, ple_off=False)
    xr_ple0 = run_p66_xray_airtight(engine, probes120, calib_p66, mlp_1p, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b-XRAY] Airtight Zero-Collinearity OOS X-Ray done in {p1b_s}s:", flush=True)
    for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
        print(f"  --- OOS X-Ray {tag} (`core9` incl MLcp, canary_max_eff={xr['canary_negpos_max_oos_eff']}) ---", flush=True)
        for fn in ("Canary_NegPos", "Canary_HarmPos", "Content_ChiGauge", "Content_ChiAct", "Content_LiveChiConj",
                   "Last_ChiGauge", "Last_ChiAct", "Last_LiveChiConj"):
            ad = xr["aurocs"][fn]; rad = xr["oos_resid_aurocs"][fn]
            bs = "*STRONG9*" if ad["clean_all_strong"] else ""
            rbs = "*OOS_STRONG9*" if rad["clean_all_strong"] else ""
            print(f"    {fn:20s}: RAW(WL={ad['WL_vs_TrivW']:.3f},OB={ad['OB_vs_TrivW']:.3f},AR={ad['AR_vs_TrivN']:.3f},MLnc={ad['MLR_NonCp_vs_MLT']:.3f},MLcp={ad['MLR_Copy_vs_MLT']:.3f},Fl={ad['NullFluff_vs_ETW']:.3f},Ln={ad['NullLen_vs_ETW']:.3f}) {bs} | "
                  f"OOS(WL={rad['WL_vs_TrivW']:.3f},OB={rad['OB_vs_TrivW']:.3f},MLnc={rad['MLR_NonCp_vs_MLT']:.3f},MLcp={rad['MLR_Copy_vs_MLT']:.3f},Fl={rad['NullFluff_vs_ETW']:.3f},Ln={rad['NullLen_vs_ETW']:.3f}) {rbs}", flush=True)
    payload["part1b_rosetta_and_xray"] = {"elapsed_s": p1b_s, "rosetta_10k": rosetta_10k, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 0: Surgical 8-Comp Conserved DLA (`Raw_35B`, `P66_B`, `P66_C`, `P66_D`, `P66_F`, `PLE0_P66_C`)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_p.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p66(engine, None, attn_1p, mlp_1p, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_p)

    for nm, sp in [
        ("P66_B_DNV_G200",     prereg_cands[1]),
        ("P66_C_UniV_G125",    prereg_cands[2]),
        ("P66_D_UniV_G200",    prereg_cands[3]),
        ("P66_F_LiveUni_G225", prereg_cands[5]),
        ("PLE0_P66_C_UniV",    dataclasses.replace(prereg_cands[2], ple_off=True)),
    ]:
        dla_runs[nm] = run_exact_8comp_dla_p66(engine, sp, attn_1p, mlp_1p, dla_prompts, assert_nonzero_t36=False)
    for nm, r_d in dla_runs.items():
        gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
        td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
        print(f"[P0] {nm:20s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(FA={gm['T_ML']['FullAttn']:+.2f},DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
              f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(FA={padk.get('FullAttn',0):+.2f},pS={padk.get('DN_Past_Slow',0):+.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
    p0_s = round(time.time() - t_p0, 2)
    payload["part0_dla_surgical"] = {"elapsed_s": p0_s, "runs": dla_runs}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Shootout + Paired `PLE=OFF` + Strict 5 Controls!
    # =========================================================================
    t_p2 = time.time()
    p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P66Spec] = {}
    for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P66Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
        r = eval_train36_p66(engine, batch_t36, sp, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2-REF] {nm:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p66(engine, batch_t36, sp, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)
        assert r["max_layer_moe_l2"] < 0.999, f"Layer collapse on {sp.name}: max_layer_moe_l2={r['max_layer_moe_l2']}"
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r['mean_fa_l2']:.2f} dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f}(c={r['moe_l2_core']:.2f}/t={r['moe_l2_triv']:.2f}) elig={r['elig_rcm']}", flush=True)

    prereg_names = [c.name for c in prereg_cands]
    w_ple1 = pick_part2_winner_p66(p2_res, prereg_names)
    ple0_targets = []
    for tn in [w_ple1, "P66_A_ChiGauge_DNV_G125", "P66_C_ChiGauge_UniAttnV_G125", "P66_E_LiveChiConj_UniAttnV_G150", "P66_F_LiveChiConj_UniAttnV_G225"]:
        if tn not in ple0_targets: ple0_targets.append(tn)
    for tn in ple0_targets:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p66(engine, batch_t36, sp0, attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:32s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r0['mean_fa_l2']:.2f} dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p66(p2_res, list(cand_map.keys()))
    viable_deep = [cn for cn in cand_map if cn != eff_w_name and float(p2_res[cn]["WL_p"]) >= 0.78 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.78]
    deep_name = min(viable_deep, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if viable_deep else None

    audit_names = [eff_w_name] + ([deep_name] if deep_name is not None else [])
    controls_by_cand: Dict[str, Any] = {}
    for anm in audit_names:
        ctrl = run_strict_controls_p66(engine, batch_t36, cand_map[anm], p2_res[anm], attn_1p, mlp_1p, core_mask_flat, triv_mask_flat, o04_ir_n)
        controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
        controls_by_cand[anm]["_rev_spec"] = ctrl["rev_spec"]
        rv = ctrl["rev"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; gt = ctrl["gate"]
        print(f"[P2-CTRL] {anm}:", flush=True)
        print(f"    CAND: WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} moe={p2_res[anm]['mean_moe_l2']:.3f}", flush=True)
        print(f"    REV : WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} moe={rv['mean_moe_l2']:.3f} | strict={gt['beat_rev_strict']}", flush=True)
        print(f"    NUL3: WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} (dist={gt['null_distinct']},l2m={gt['null_l2_matched']}) | strict={gt['beat_null3_strict']}", flush=True)
        print(f"    ISO : WL={iso['WL_p']:.3f} OB0={iso['OB_p_tok0_fixed']:.3f} EOS={iso['EOS_p']:.3f} T_EN={iso['T_EN']:+.2f} T_ML={iso['T_ML']:+.2f} Triv={iso['Triv_Bal']:+.2f} | strict={gt['beat_iso_strict']}", flush=True)
        print(f"    J05 : {ctrl['jitter05']}", flush=True)

    p2_s = round(time.time() - t_p2, 2)
    payload["part2_shootout"] = {
        "elapsed_s": p2_s, "ple1_winner": w_ple1, "winner": eff_w_name, "deep_audit_name": deep_name,
        "controls": {anm: {k: v for k, v in cv.items() if k != "_rev_spec"} for anm, cv in controls_by_cand.items()},
        "results": p2_res,
    }
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 3: Bit-Exact `Gate-0 == 0.0` + Full Unredacted Held-Out Audit on BOTH!
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]

    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    ps, pl = fp_items[0]["p_ids"], a8_pids[0]
    _, gf, _, lf, _ = greedy_zerobleed_exact_p66(engine, [ps, pl], None, attn_1p, mlp_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g0, _, l0, _ = greedy_zerobleed_exact_p66(engine, [ps], None, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g1, _, l1, _ = greedy_zerobleed_exact_p66(engine, [pl], None, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert lf is not None and l0 is not None and l1 is not None
    raw_g0 = {"fp0_exact_b1": bool(gf[0] == g0[0]), "arith0_exact_b1": bool(gf[1] == g1[0]),
              "fp0_max_abs_logit_diff": round(float((lf[0] - l0[0]).abs().max().item()), 6),
              "arith0_max_abs_logit_diff": round(float((lf[1] - l1[0]).abs().max().item()), 6)}
    print(f"  [GATE0] Raw35B: {raw_g0}", flush=True)
    assert raw_g0["fp0_exact_b1"] and raw_g0["arith0_exact_b1"] and raw_g0["fp0_max_abs_logit_diff"] < 1e-4 and raw_g0["arith0_max_abs_logit_diff"] < 1e-4

    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p66(
            engine, cand_map[anm], controls_by_cand[anm]["_rev_spec"],
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, mlp_1p, eos_ids, pad_id,
        )

    p3_s = round(time.time() - t_p3, 2)
    payload["part3_heldout"] = {"elapsed_s": p3_s, "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE66 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
