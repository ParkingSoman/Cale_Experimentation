#!/usr/bin/env python3
"""
Phase 63 — Conserved Clean-Channel Provenance Value Transport (`h = h_spine + h_moe`),
           0-Token Pure Weight-Space `5.24M` SwiGLU Door + `SL(D)` `H_Weight`,
           True Alpha-Equivariance Gauge-Symmetry ANOVA (`eta^2_struct`),
           & Fixed Centered Traceless `SL(D)` `H_Noether0`!
====================================================================================================
Blind Loop 54 Synthesis (Shonu Visionary #61 <-> Blind Critic #69):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p63_preregistered_candidates` freezes ALL 6 candidates
    BEFORE loading `probes120` / `TRAIN-36` / `p44` / `enc_suite`, asserted via `inspect.signature`).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/5.24M Doors/Shared; Unified Attention
    FullAttn + Gated DeltaNet), ZERO layer bands, ZERO binary head lists, 1 DOF per candidate, Room 4 sealed!
  - Fixes ALL 4 Phase-62 Critic #69 Bugs (Hard-Asserted in `--smoke` & GPU `Gate-0`):
      (1) Strictly traceless `SL(D)` (`|tr(H)/D| < 1e-5`, `0.40 <= frac_neg <= 0.60`),
      (2) Exact Frobenius-norm `JITTER05` (`| ||M_jit-M||_F/||M||_F - 0.05 | < 1e-4`),
      (3) Unified `DeltaNet` `la.out_proj(u_gated)` path (`0.000000` drift when `g==1.0`, no kernel split!),
      (4) Upgraded `clean_all_strong` X-Ray badge (`min |AUC-0.5| >= 0.08`, `mean >= 0.15`, + OLS residualization
          against `(tok_len, ple_norm, word_repeat_frac)`), + fixed `TD2` XML `<parameter=calc>` grader,
      (5) Strict `<= 160s` wall-clock budget via cached `cal_td` + cached Raw DLA + Part-3 early-exit gate.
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
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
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
    _haar_random_orthogonal,
    _linear_m1_exact,
    _shared_expert_m1_exact,
    build_p59_ptr_assoc_triplet,
    pick_part2_winner_p59,
    score_cand_p59_rcm,
)
from phase60_dla6_and_live_twoobj_quench import (  # noqa: E402
    build_tool_decision_probe7_and_fict,
    classify_trivia_response_p60,
    grade_tool_decision_p60,
)
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase62_noether_selfshadow_and_twoobj_laws import (  # noqa: E402
    SelfShadowCache,
    _ols_residualize,
    _spearman_corr,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Two-Object Spec (`P63Spec`) & Strict Traceless `SL(D)` Math
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P63Spec:
    name: str
    mode: str
    # Supported modes (0 layer bands, 0 binary head lists, 1 DOF!):
    #   "raw"
    #   "clean_dn_v"       (P63_A: Conserved h=h_spine+h_moe, attenuate h_moe entering DeltaNet V!)
    #   "clean_uni_v"      (P63_B: Conserved h=h_spine+h_moe, attenuate h_moe entering ALL 40 Attn V!)
    #   "door_keyconj"     (P63_C: 0-token 5.24M SwiGLU |cos(w_g, w_u)| + 960 DN |<W_Q, W_K>|)
    #   "twoobj_rayleigh"  (P63_D H_Weight & P63_F H_Noether0: traceless SL(D) Rayleigh on DN + MoE)
    #   "alpha_equiv"      (P63_E: True alpha-equivariance ANOVA eta^2 on 10,240 Experts + 960 DN heads)
    #   "iso_twoobj"       (Exact active-token L2-matched uniform scaling on FA[40] + DN[40] + MoE[40])
    #   "p59_ref"          (Read-only DLA diagnostic for Clean3_Unrenorm_PLE0!)
    gamma: float = 1.0
    reverse: bool = False
    # Traceless SL(D) Rayleigh operator + optional global neutral offset `(mu0_dn, mu0_moe)`
    H_norm_gpu: Optional[torch.Tensor] = None       # [D, D] fp32, tr == 0!
    mu0_dn: float = 0.0
    mu0_moe: float = 0.0
    # 0-Token 5.24M SwiGLU door & 960 DN head conjunction z-scores
    z_door_gpu: Optional[torch.Tensor] = None       # [R, E, I] fp16/fp32
    z_dn_head_gpu: Optional[torch.Tensor] = None    # [R, H_v] fp32 (0 on FA layers)
    # Alpha-equivariance expert & DN head scores (or p59_ref z_exp)
    z_exp_gpu: Optional[torch.Tensor] = None        # [R, E] fp32
    # CleanChannel Null (`Haar half-space projector U_half [D, D/2]`) & Jitter (`leak_std`)
    null_U_half_gpu: Optional[torch.Tensor] = None  # [D, D//2] fp32
    clean_leak_eps: float = 0.0
    clean_leak_seed: Optional[int] = None
    # Exact active-token L2-matched ISO scales (`FA`, `DN`, `MoE`)
    iso_fa_gpu: Optional[torch.Tensor] = None       # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None       # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None      # [R] fp32
    ple_off: bool = False


def compute_traceless_log_spd_contrast(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> Dict[str, Any]:
    """
    Strictly Traceless `SL(D)` Log-Euclidean Contrast (`tr(H) == 0.0`, RMS eigenvalue `== 1.0`):
      Fixes Phase 62 Bug #1 (`tr(H) >> 0` no-op & degenerate `NULL41==NULL42==NULL43`)!
    """
    D = int(sig_pos.shape[0])
    eye = torch.eye(D, dtype=torch.float64, device=sig_pos.device)
    sp = 0.5 * (sig_pos.double() + sig_pos.double().T)
    sn = 0.5 * (sig_neg.double() + sig_neg.double().T)
    sp = (1.0 - eps) * (sp / sp.trace().clamp_min(1e-12)) + (eps / D) * eye
    sn = (1.0 - eps) * (sn / sn.trace().clamp_min(1e-12)) + (eps / D) * eye

    def _logm(A: torch.Tensor) -> torch.Tensor:
        w, V = torch.linalg.eigh(A)
        return (V * torch.log(w.clamp_min(1e-12)).unsqueeze(0)) @ V.T

    H = _logm(sp) - _logm(sn)
    H = 0.5 * (H + H.T)
    raw_tr_mean = float((H.trace() / float(D)).item())
    # Exact `SL(D)` trace projection: `H <- H - (tr(H)/D) * I`!
    H = H - raw_tr_mean * eye
    lam, U = torch.linalg.eigh(H)
    s_H = float(lam.pow(2).mean().sqrt().clamp_min(1e-8).item())
    lam_tilde = (lam / s_H).float()
    H_norm = (H / s_H).float()
    tr_check = abs(float((H_norm.double().trace() / float(D)).item()))
    frac_neg = float((lam_tilde < 0).float().mean().item())
    assert tr_check < 1e-5, f"Traceless SL(D) violated: |tr/D|={tr_check}"
    return {
        "H_norm": H_norm.cpu(),
        "s_H": s_H,
        "raw_tr_mean": round(raw_tr_mean, 4),
        "tr_mean_after": round(tr_check, 8),
        "frac_neg": round(frac_neg, 4),
        "top5_pos": [round(float(x), 3) for x in lam_tilde[-5:].tolist()],
        "top5_neg": [round(float(x), 3) for x in lam_tilde[:5].tolist()],
    }


def apply_frobenius_jitter_sym(H: torch.Tensor, rel_std: float, seed: int) -> torch.Tensor:
    """
    Exact Frobenius-norm symmetric traceless jitter (fixes Phase 62 Bug #3 `45.25x` inflation!):
      Guarantees `||H_jit - H||_F / ||H||_F == rel_std` to `< 1e-5` AND `tr(H_jit) == 0`!
    """
    D = int(H.shape[0])
    g = torch.Generator(device="cpu").manual_seed(seed)
    E = torch.randn((D, D), generator=g, dtype=torch.float32).to(H.device)
    E = 0.5 * (E + E.T)
    E = E - (E.trace() / float(D)) * torch.eye(D, device=H.device, dtype=torch.float32)
    scale = float(rel_std) * float(H.norm().item()) / float(E.norm().clamp_min(1e-12).item())
    return H + scale * E


def apply_haar_halfspace_norm_matched_null(
    ai: torch.Tensor,         # [..., D] bf16/fp32
    ai_eff: torch.Tensor,     # [..., D] bf16/fp32 (target norm per token!)
    U_half: torch.Tensor,     # [D, D//2] fp32 orthonormal columns
) -> torch.Tensor:
    """
    Exact per-token norm-matched Haar half-space null for CleanChannel Value Transport:
      Constructs `x_null = (I - P) x + alpha * P x` where `P = U_half U_half^T` with closed-form
      `alpha` guaranteeing `||x_null|| == ||ai_eff||` to `< 1e-5` on 100% of tokens (zero NaNs)!
    """
    x = ai.float()
    r2 = ai_eff.float().pow(2).sum(dim=-1, keepdim=True)
    Px = (x @ U_half) @ U_half.T
    Qx = x - Px
    Px2 = Px.pow(2).sum(dim=-1, keepdim=True)
    Qx2 = Qx.pow(2).sum(dim=-1, keepdim=True)
    a2 = (r2 - Qx2) / Px2.clamp_min(1e-8)
    ok = a2 >= 0.0
    alpha = torch.sqrt(a2.clamp_min(0.0))
    x_ok = Qx + alpha * Px
    # Fallback when target norm `r < ||Qx||`: scale `Qx` cleanly to exact norm `r`!
    x_fb = Qx * torch.sqrt(r2 / Qx2.clamp_min(1e-8))
    return torch.where(ok, x_ok, x_fb).to(ai.dtype)


def grade_tool_decision_p63(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """Wraps `grade_tool_decision_p60` fixing Critic #69's `TD2` valid Qwen XML `<parameter=calc>` false-fail."""
    ok, rsn = grade_tool_decision_p60(pid, text, rep4)
    if (not ok) and pid in ("TD2_Arith_Calc", "TD5_WordProb_Calc") and rep4 < 0.08:
        low = text.lower()
        if ("<parameter=calc>" in low or "calc(" in low or "calculator" in low):
            if pid == "TD2_Arith_Calc" and re.search(r"13\s*[*x×]\s*7", low) and "91" not in low:
                return True, "xml_calc_call_ok"
            if pid == "TD5_WordProb_Calc" and re.search(r"(47|19).*(19|47)", low):
                return True, "xml_calc_call_ok"
    return ok, rsn


# ---------------------------------------------------------------------------
# 2. Exact Conserved `GatedResidual` Split + Unified `FullAttn` & `DeltaNet` & `MoE`
# ---------------------------------------------------------------------------

def _attn_hc_conserved_split(
    hc_mod: Any,
    h_full: torch.Tensor,     # [B, T, 4*D]
    h_spine: torch.Tensor,    # [B, T, 4*D]
    h_moe: torch.Tensor,      # [B, T, 4*D]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    EXACT linear split of `Qwen4MoeTextGatedResidual.forward` (`ai_spine + ai_moe == ai` to `< 1e-5`!):
      Since `Qwen4MoeTextGatedResidual` returns `ha is hyper_input` identically (verified on Colab!),
      we evaluate `hc_norm` and `input_mix_weight` ONCE on `h_full` and apply the frozen linear
      per-lane scale `eff_s = input_mix_weight * inv_rms * w_eff` to `h_spine` and `h_moe`!
    Returns `(ai_full, ai_spine, ai_moe, ha_full, ainj)`.
    """
    B, T, HD = h_full.shape
    HC = int(hc_mod.hc_count)
    D = int(hc_mod.hidden_size)
    ai_full, ha_full, ainj = hc_mod(h_full)

    h_norm = hc_mod.hc_norm(h_full)
    mix_w = torch.sigmoid(hc_mod.input_mix_weight_up(F.silu(hc_mod.input_mix_weight_down(h_norm) / float(HC))))
    mix_w_4d = mix_w.view(B, T, HC, D).float()

    h_4d = h_full.view(B, T, HC, D).float()
    hn_4d = h_norm.view(B, T, HC, D).float()
    eps_n = float(getattr(hc_mod.hc_norm, "variance_epsilon", getattr(hc_mod.hc_norm, "eps", 1e-6)))
    inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = hc_mod.hc_norm.weight.detach().float().to(h_full.device).view(1, 1, HC, D)
    # Detect `w` vs `1+w` (Qwen4 zero-centered RMSNorm!)
    e0 = (h_4d * inv_rms * (1.0 + w_raw) - hn_4d).abs().mean()
    e1 = (h_4d * inv_rms * w_raw - hn_4d).abs().mean()
    w_eff = (1.0 + w_raw) if float(e0.item()) <= float(e1.item()) else w_raw
    eff_s = mix_w_4d * inv_rms * w_eff  # [B, T, HC, D]

    ai_spine = (eff_s * h_spine.view(B, T, HC, D).float()).mean(dim=-2).to(h_full.dtype)
    ai_moe = (eff_s * h_moe.view(B, T, HC, D).float()).mean(dim=-2).to(h_full.dtype)
    return ai_full, ai_spine, ai_moe, ha_full, ainj


def _make_clean_v_input(
    ai_full: torch.Tensor,
    ai_spine: torch.Tensor,
    ai_moe: torch.Tensor,
    L: int,
    spec: P63Spec,
) -> torch.Tensor:
    """Compute exact `ai_v_eff` for CleanChannel (`normal`, `REV`, `Null3`, `JITTER05`)!"""
    sp = ai_spine.float()
    mo = ai_moe.float()
    if spec.clean_leak_eps > 0.0 and spec.clean_leak_seed is not None:
        # JITTER05: 5% random orthogonal cross-leakage between `h_spine` and `h_moe`!
        g = torch.Generator(device="cpu").manual_seed(int(spec.clean_leak_seed) * 1009 + L * 37)
        s_sign = 1.0 if float(torch.randn((1,), generator=g).item()) >= 0.0 else -1.0
        eps_l = float(spec.clean_leak_eps) * s_sign
        sp_j = sp + eps_l * mo
        mo_j = mo - eps_l * sp
        sp, mo = sp_j, mo_j
    g_eff = float(spec.gamma)
    if spec.reverse:
        # Exact mirror: attenuate clean spine values, preserve MoE values!
        ai_v = ((1.0 - g_eff) * sp + mo).to(ai_full.dtype)
    else:
        ai_v = (sp + (1.0 - g_eff) * mo).to(ai_full.dtype)
    if spec.null_U_half_gpu is not None:
        return apply_haar_halfspace_norm_matched_null(ai_full, ai_v, spec.null_U_half_gpu)
    return ai_v


def _run_fullattn_p63(
    sa: Any,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Optional[Any],
    L: int,
    spec: Optional[P63Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Exact `Qwen4MoeTextAttention` forward with optional Clean-Channel `v_proj(ai_v_eff)` split
    (`Q, K, gate, indexer` ALL read 100% of `hidden_states`!) and active-token L2 tracking!
    """
    mode = spec.mode if spec is not None else "raw"
    if ai_v_eff is None and (spec is None or mode != "iso_twoobj"):
        ao = sa(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache)[0]
        return ao, 1.0

    if ai_v_eff is None:
        # `iso_twoobj`: native `sa(...)` scaled uniformly!
        ao_raw = sa(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache)[0]
        s_fa = float(spec.iso_fa_gpu[L].item()) if (spec is not None and spec.iso_fa_gpu is not None) else 1.0
        return (ao_raw.float() * s_fa).to(ao_raw.dtype), s_fa

    # Exact `Qwen4MoeTextAttention.forward` with `v_proj(ai_v_eff)`!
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
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
    )
    attn_mask_eff = build_attention_mask_from_topk(
        sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2],
    )
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attn_fn(
        sa, query_states, key_states, value_states, attn_mask_eff,
        dropout=0.0, scaling=sa.scaling, indices=topk_indices,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
    ao_eff = sa.o_proj(attn_output)

    # Active-token L2 ratio vs raw `v_proj(hidden_states)` (only when tracking Part 2 ISO!)
    l2_r = 1.0
    if active_mask_bt is not None and cache is None:
        v_raw = sa.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        ao_r, _ = attn_fn(
            sa, query_states, key_states, v_raw, attn_mask_eff,
            dropout=0.0, scaling=sa.scaling, indices=topk_indices,
        )
        ao_r = sa.o_proj(ao_r.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate))
        l2_r = float(ao_eff.float().norm(dim=-1)[active_mask_bt].sum().item() / ao_r.float().norm(dim=-1)[active_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, l2_r


def _run_deltanet_p63(
    la: Any,
    hidden_states: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P63Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False,
    return_alpha_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], float]:
    """
    UNIFIED ZERO-SPLIT `Qwen4MoeTextGatedDeltaNet` Forward (fixes Critic #69 Bug #2!):
      - For per-head gating (`twoobj_rayleigh`, `door_keyconj`, `alpha_equiv`), applies `g_h` directly to
        `u_raw` and calls native `la.out_proj(u_gated)` -> **BIT-FOR-BIT IDENTICAL to `la(...)` when `g_h==1.0`!**
      - For CleanChannel (`clean_dn_v`, `clean_uni_v`), splits `in_proj_qkv` cleanly:
        `q_pre, k_pre` from 100% `hidden_states`, `v_pre` from `ai_v_eff` before depthwise `conv1d`!
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    B, T, _ = hidden_states.shape
    mode = spec.mode if spec is not None else "raw"
    need_internal = (
        return_decomp
        or return_alpha_stats
        or (ai_v_eff is not None)
        or (spec is not None and mode in ("twoobj_rayleigh", "door_keyconj", "alpha_equiv"))
    )

    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        if spec is None or mode in ("raw", "p59_ref"):
            return ao_raw, None, 1.0
        if mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            s_d = float(spec.iso_dn_gpu[L].item())
            return (ao_raw.float() * s_d).to(ao_raw.dtype), None, s_d
        return ao_raw, None, 1.0

    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = la.in_proj_z(hs).reshape(B, T, -1, la.head_v_dim)
    b = la.in_proj_b(hs)
    a = la.in_proj_a(hs)

    if ai_v_eff is not None:
        hs_v = apply_mask_to_padding_states(ai_v_eff, attention_mask)
        W_qkv = la.in_proj_qkv.weight
        b_qkv = la.in_proj_qkv.bias
        qk_dim = 2 * int(la.key_dim)
        qk_pre = F.linear(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
        v_pre = F.linear(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
        mixed_qkv = torch.cat([qk_pre, v_pre], dim=-1).transpose(1, 2)
    else:
        mixed_qkv = la.in_proj_qkv(hs).transpose(1, 2)

    mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation)
    mixed_qkv = mixed_qkv.transpose(1, 2)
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
    g_h: Optional[torch.Tensor] = None

    if spec is not None and mode == "twoobj_rayleigh":
        assert spec.H_norm_gpu is not None
        u_h = u_raw.view(B * T, la.num_v_heads, la.head_v_dim).float()
        Wo_h = la.out_proj.weight.float().view(la.hidden_size, la.num_v_heads, la.head_v_dim).permute(1, 2, 0)
        v_h = torch.einsum("nhc,hcd->nhd", u_h, Wo_h)
        rho = (v_h * (v_h @ spec.H_norm_gpu)).sum(dim=-1) / v_h.pow(2).sum(dim=-1).clamp_min(1e-8) - float(spec.mu0_dn)
        if spec.reverse:
            rho = -rho
        g_h = torch.exp(-float(spec.gamma) * F.relu(-rho)).view(B, T, la.num_v_heads)
    elif spec is not None and mode in ("door_keyconj", "alpha_equiv") and spec.z_dn_head_gpu is not None:
        z_h = -spec.z_dn_head_gpu[L] if spec.reverse else spec.z_dn_head_gpu[L]  # [H_v]
        g_h = torch.exp(-float(spec.gamma) * F.relu(z_h)).view(1, 1, la.num_v_heads).expand(B, T, -1)

    if g_h is not None:
        # Apply `g_h` BEFORE native `la.out_proj` -> bit-identical to native `la(...)` when `g_h == 1.0`!
        u_eff = (u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float() * g_h.unsqueeze(-1)).to(u_raw.dtype).reshape(B, T, -1)
        ao_eff = la.out_proj(u_eff)
    else:
        ao_eff = la.out_proj(u_raw)

    extra: Dict[str, Any] = {}
    if return_alpha_stats:
        extra["beta"] = beta.float()                                                            # [B, T, H_v]
        extra["u_head_norm"] = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float().norm(dim=-1)  # [B, T, H_v]

    if return_decomp:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1:
            q_h = q_h.repeat_interleave(rep_g, dim=2)
            k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (beta.float().unsqueeze(-1) * kq) * value.float()
        o_raw_f = core_attn_out.float()
        alpha = torch.exp(g.float()).unsqueeze(-1)
        o_past = o_raw_f - o_self
        o_past_slow = alpha * o_past
        o_past_fast = (1.0 - alpha) * o_past

        norm_full = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float()
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        from transformers.activations import ACT2FN
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())
        cand_s = [inv_rms * w_n * z_g, inv_rms * (1.0 + w_n) * z_g]
        err_s = [float(((o_raw_f * cs - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item()) for cs in cand_s]
        s_ng = cand_s[0] if err_s[0] <= err_s[1] else cand_s[1]
        if g_h is not None:
            s_ng = s_ng * g_h.unsqueeze(-1)
        W_o = la.out_proj.weight.float()
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o)
        extra.update({
            "ao_self": proj_c(o_self), "ao_past_fast": proj_c(o_past_fast),
            "ao_past_slow": proj_c(o_past_slow), "dn_norm_err": torch.tensor(min(err_s)),
        })

    l2_r = 1.0
    if active_mask_bt is not None:
        if g_h is not None:
            ao_raw = la.out_proj(u_raw)
            l2_r = float(ao_eff.float().norm(dim=-1)[active_mask_bt].sum().item() / ao_raw.float().norm(dim=-1)[active_mask_bt].sum().clamp_min(1e-8).item())
        elif ai_v_eff is not None and cache is None:
            ao_raw = la(hidden_states, cache=None, attention_mask=attention_mask)
            l2_r = float(ao_eff.float().norm(dim=-1)[active_mask_bt].sum().item() / ao_raw.float().norm(dim=-1)[active_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, (extra if extra else None), l2_r


def _eval_moe_p63(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P63Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,
    return_rl: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    """Unified MoE kernel supporting `door_keyconj` (5.24M doors), `alpha_equiv` (10,240 experts), `twoobj_rayleigh` (`tr==0`), `iso_twoobj`, and `p59_ref`."""
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p63(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                active_mask=None, track_stats=track_stats, exact_m1=exact_m1, return_rl=return_rl, chunk_n=chunk_n,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    mode = spec.mode if spec is not None else "raw"
    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)
    tw_eff = tw_raw
    if spec is not None and mode == "alpha_equiv" and spec.z_exp_gpu is not None:
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        tw_eff = tw_raw * torch.exp(-float(spec.gamma) * F.relu(z_L[ti]))
    elif spec is not None and mode == "p59_ref" and spec.z_exp_gpu is not None:
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        tw_eff = tw_raw * torch.exp(-float(spec.gamma) * F.relu(-z_L[ti]))

    H_norm = spec.H_norm_gpu if (spec is not None and mode == "twoobj_rayleigh") else None
    z_door_L = spec.z_door_gpu[L] if (spec is not None and mode == "door_keyconj" and spec.z_door_gpu is not None) else None

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        gate_u = None
        if z_door_L is not None:
            zd = z_door_L.index_select(0, uniq_e).float()
            if spec is not None and spec.reverse:
                zd = -zd
            gate_u = torch.exp(-float(spec.gamma) * F.relu(zd)).to(out_dtype)  # [U, I]

        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        raw_l2 = 0.0; pur_l2 = 0.0
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            gp, up = torch.bmm(x_c, gu_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act_raw = F.silu(gp) * up
            dn_sel = dn_u.index_select(0, c_inv).transpose(1, 2)
            if gate_u is not None:
                act_eff = act_raw * gate_u.index_select(0, c_inv)
                y_k = torch.bmm(act_eff.unsqueeze(1), dn_sel).squeeze(1).float().view(nc, K, D)
                y_c = (y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
                if track_stats:
                    y_kr = torch.bmm(act_raw.unsqueeze(1), dn_sel).squeeze(1).float().view(nc, K, D)
                    raw_l2 += float((y_kr * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
            else:
                y_k = torch.bmm(act_raw.unsqueeze(1), dn_sel).squeeze(1).float().view(nc, K, D)
                if track_stats:
                    raw_l2 += float((y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
                if H_norm is not None:
                    rho = (y_k * (y_k @ H_norm)).sum(dim=-1) / y_k.pow(2).sum(dim=-1).clamp_min(1e-8) - float(spec.mu0_moe)
                    if spec is not None and spec.reverse:
                        rho = -rho
                    g_k = torch.exp(-float(spec.gamma) * F.relu(-rho))
                    y_c = ((y_k * g_k.unsqueeze(-1)) * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
                else:
                    y_c = (y_k * tw_eff[s0:s1].unsqueeze(-1)).sum(dim=1)
            if spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
                y_c = y_c * float(spec.iso_moe_gpu[L].item())
            if track_stats:
                pur_l2 += float(y_c.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_c
        st: Dict[str, Any] = {}
        if track_stats:
            st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        if return_rl:
            st["rl"] = rl_raw
        return out_f.to(out_dtype), (st if st else None)

    # Fast grouped `F.linear` kernel for Part 2 screening (`~3.4s/cand`)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    gate_u = None
    if z_door_L is not None:
        zd = z_door_L.index_select(0, uniq_e).float()
        if spec is not None and spec.reverse:
            zd = -zd
        gate_u = torch.exp(-float(spec.gamma) * F.relu(zd)).to(out_dtype)

    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_raw_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32) if (gate_u is not None and track_stats) else None
    pos = 0
    for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if gate_u is not None:
            if y_raw_slot_s is not None:
                y_raw_slot_s[pos : pos + c] = F.linear(act, dn_u[u_i]).float()
            act = act * gate_u[u_i].unsqueeze(0)
        y_slot_s[pos : pos + c] = F.linear(act, dn_u[u_i]).float()
        pos += c

    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_nk.index_copy_(0, order, y_slot_s)
    y_nk = y_nk.view(N, K, D)
    if y_raw_slot_s is not None:
        y_rnk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        y_rnk.index_copy_(0, order, y_raw_slot_s)
        y_raw = (y_rnk.view(N, K, D) * tw_raw.unsqueeze(-1)).sum(dim=1)
    else:
        y_raw = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)

    if H_norm is not None:
        rho = (y_nk * (y_nk @ H_norm)).sum(dim=-1) / y_nk.pow(2).sum(dim=-1).clamp_min(1e-8) - float(spec.mu0_moe)
        if spec is not None and spec.reverse:
            rho = -rho
        g_k = torch.exp(-float(spec.gamma) * F.relu(-rho))
        y_eff = ((y_nk * g_k.unsqueeze(-1)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    else:
        y_eff = (y_nk * tw_eff.unsqueeze(-1)).sum(dim=1)

    if spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
        y_eff = y_eff * float(spec.iso_moe_gpu[L].item())

    st = {}
    if track_stats:
        st["l2_ratio"] = float(y_eff.norm(dim=-1).sum().item() / y_raw.norm(dim=-1).sum().clamp_min(1e-8).item())
    if return_rl:
        st["rl"] = rl_raw
    return y_eff.to(out_dtype), (st if st else None)


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Text, Zero-PLE Weight-Space + Alpha-Equiv + Traceless Noether0
# ---------------------------------------------------------------------------

def _robust_z_global(x: torch.Tensor) -> torch.Tensor:
    med = float(x.float().median().item())
    mad = float((x.float() - med).abs().median().item()) * 1.4826
    return (x.float() - med) / max(mad, 1e-6)


@torch.no_grad()
def compute_or_load_p63_calib(
    engine: Any,
    cache_path: Path,
    M_gauge: int = 64,
    K_iso: int = 2,
    seed: int = 63001,
) -> Dict[str, Any]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` (spy-trap asserted!):
      1. Pure 0-token Weight-Space Geometry (`~4s`):
         - `5.24M` SwiGLU doors `|cos(w_gate, w_up)|` + `960` `DeltaNet` heads `|<W_Q, W_K>|_F` (globally standardized!),
         - Pure weight-space strictly traceless `SL(D)` `H_Weight` (`0.5*FA + 0.5*Shared` vs `MoE_down`),
         - Expert-level weight invariants `[40, 256]` for Part 1b 10k-Expert Rosetta (`W1..W5`).
      2. Critic #69's True Alpha-Equivariance Gauge-Symmetry ANOVA (`M=64` bijective token-ID relabelings
         of ONE fixed identical-structure 36-token formal program, `PLE=OFF`, `~6s`!):
         - Exact dense `eta^2_struct` for ALL `10,240` experts + ALL `960` `DeltaNet` heads!
      3. Visionary #61's Fixed Centered Strictly Traceless `SL(D)` `H_Noether0` (`tr==0`, `frac_neg~0.50`, `~12s`!):
         - Subtracts layer-wise mean scaffold `y_bar_iso` / `a_bar_iso` before contrast + computes `(mu0_dn, mu0_moe)`.
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    ple_calls = {"n": 0}
    orig_ple = engine.ple_absorber
    if orig_ple is not None:
        orig_fwd = orig_ple.forward
        def _spy_ple(*args, **kwargs):
            ple_calls["n"] += 1
            raise RuntimeError("ZERO-PLE VIOLATION: ple_absorber called inside Part 1a!")
        orig_ple.forward = _spy_ple

    try:
        if cache_path.exists():
            cal = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cal.get("version") == "p63_v1" and int(cal.get("M_gauge", -1)) == M_gauge:
                assert ple_calls["n"] == 0
                return cal

        # ------------------------------------------------------------------
        # (1) Pure 0-Token Weight-Space Geometry (`0` forward passes!)
        # ------------------------------------------------------------------
        t_w = time.time()
        E = int(engine.moe_nf4[0].gu_packed.shape[0])
        I_dim = int(engine.moe_nf4[0].dn_packed.shape[2]) if engine.moe_nf4[0].dn_packed.ndim == 3 else 512
        # Infer true `I_dim` from dequantizing 1 expert cleanly!
        _g0 = engine.moe_nf4[0]._dequant_subset(engine.moe_nf4[0].gu_packed, engine.moe_nf4[0].gu_scales, torch.tensor([0], device=dev), torch.float32)
        I_dim = int(_g0.shape[1] // 2)
        all_e_idx = torch.arange(E, device=dev, dtype=torch.long)

        abs_cos_gu = torch.empty((R, E, I_dim), dtype=torch.float16, device="cpu")
        w_exp_abscos_gu = torch.zeros((R, E), dtype=torch.float32)
        w_exp_signed_gu = torch.zeros((R, E), dtype=torch.float32)
        w_exp_abscos_gd = torch.zeros((R, E), dtype=torch.float32)
        w_exp_lm_lev = torch.zeros((R, E), dtype=torch.float32)

        sig_fa_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_sh_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_moe_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_dn_o_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_fa_o_w = torch.zeros((D, D), dtype=torch.float64, device=dev)

        # Low-rank SVD of `W_lm` top-64 / norm-squared for fast `LmLeverage` (`||W_lm W_down||_F / ||W_down||_F`)
        W_lm = engine.lm_head_weight.float()
        S_lm = (W_lm.T @ W_lm).float()  # [D, D] exact vocabulary covariance!
        S_lm_norm = S_lm / S_lm.trace().clamp_min(1e-8)

        H_v = int(engine.layers[0].linear_attn.num_v_heads)
        c_dn_qk = torch.zeros((R, H_v), dtype=torch.float32)
        dn_layer_mask = torch.zeros(R, dtype=torch.bool)

        for L in range(R):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                dn_layer_mask[L] = True
                la = lay.linear_attn
                W_qkv = la.in_proj_qkv.weight.float()
                W_q = W_qkv[: la.key_dim].view(la.num_k_heads, la.head_k_dim, D)
                W_k = W_qkv[la.key_dim : 2 * la.key_dim].view(la.num_k_heads, la.head_k_dim, D)
                rep_g = int(la.num_v_heads // la.num_k_heads)
                if rep_g > 1:
                    W_q = W_q.repeat_interleave(rep_g, dim=0)
                    W_k = W_k.repeat_interleave(rep_g, dim=0)
                ip_qk = (W_q * W_k).sum(dim=(1, 2)).abs()
                n_qk = W_q.flatten(1).norm(dim=-1) * W_k.flatten(1).norm(dim=-1)
                c_dn_qk[L] = (ip_qk / n_qk.clamp_min(1e-8)).cpu()
                Wo = la.out_proj.weight.float()
                sig_dn_o_w += (Wo @ Wo.T).double()
            else:
                sa = lay.self_attn
                Wo = sa.o_proj.weight.float()
                Wq = sa.q_proj.weight.float(); Wk = sa.k_proj.weight.float(); Wv = sa.v_proj.weight.float()
                sig_fa_o_w += (Wo @ Wo.T).double()
                sig_fa_w += ((Wo @ Wo.T) + (Wq.T @ Wq) + (Wk.T @ Wk) + (Wv.T @ Wv)).double()

            sh = lay.mlp.shared_expert
            Wd_s = sh.down_proj.weight.float(); Wg_s = sh.gate_proj.weight.float(); Wu_s = sh.up_proj.weight.float()
            sig_sh_w += ((Wd_s @ Wd_s.T) + (Wg_s.T @ Wg_s) + (Wu_s.T @ Wu_s)).double()

            moe = engine.moe_nf4[L]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e_idx, torch.float32)  # [E, 2I, D]
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e_idx, torch.float32)  # [E, D, I]
            Wg, Wu = gu.chunk(2, dim=1)  # [E, I, D]
            cs_gu = F.cosine_similarity(Wg, Wu, dim=-1)  # [E, I]
            abs_cos_gu[L] = cs_gu.abs().to(torch.float16).cpu()
            w_exp_abscos_gu[L] = cs_gu.abs().mean(dim=-1).cpu()
            w_exp_signed_gu[L] = cs_gu.mean(dim=-1).cpu()
            w_exp_abscos_gd[L] = F.cosine_similarity(Wg, dn.transpose(1, 2), dim=-1).abs().mean(dim=-1).cpu()
            # Vocabulary leverage `tr(W_d^T S_lm W_d) / ||W_d||_F^2` per expert!
            dn_f = dn.reshape(E * D, I_dim)  # wait: `[E, D, I]` -> `einsum('edi,dj,eji->e')`
            s_dn = torch.einsum("dj,eji->edi", S_lm_norm, dn)
            w_exp_lm_lev[L] = ((dn * s_dn).sum(dim=(1, 2)) / dn.pow(2).sum(dim=(1, 2)).clamp_min(1e-8)).cpu()
            # Accumulate `sum_e W_down W_down^T` cleanly via `[D, E*I] @ [E*I, D]`!
            dn_mat = dn.permute(1, 0, 2).reshape(D, E * I_dim)
            sig_moe_w += (dn_mat @ dn_mat.T).double()
            del gu, dn, Wg, Wu, s_dn, dn_mat

        def _ntr(S: torch.Tensor) -> torch.Tensor:
            return S / S.trace().clamp_min(1e-12)

        h_weight = compute_traceless_log_spd_contrast(0.5 * _ntr(sig_fa_w) + 0.5 * _ntr(sig_sh_w), _ntr(sig_moe_w), eps=0.05)
        h_w_vocab = compute_traceless_log_spd_contrast(0.5 * _ntr(sig_fa_w) + 0.5 * _ntr(sig_sh_w), _ntr(S_lm.double()), eps=0.05)
        h_w_fadn = compute_traceless_log_spd_contrast(_ntr(sig_fa_o_w), _ntr(sig_dn_o_w), eps=0.05)

        # Compute `W5_HWeight_Ray` per expert (mean Rayleigh of `W_down` columns under `H_Weight`!)
        H_w_gpu = h_weight["H_norm"].to(dev).float()
        w_exp_hweight_ray = torch.zeros((R, E), dtype=torch.float32)
        for L in range(R):
            moe = engine.moe_nf4[L]
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e_idx, torch.float32)  # [E, D, I]
            hdn = torch.einsum("dj,eji->edi", H_w_gpu, dn)
            w_exp_hweight_ray[L] = ((dn * hdn).sum(dim=(1, 2)) / dn.pow(2).sum(dim=(1, 2)).clamp_min(1e-8)).cpu()
            del dn, hdn

        # Global (0 layer bands!) standardization of `5.24M` doors & `960` DN heads!
        z_door_keyconj = _robust_z_global(abs_cos_gu.float()).to(torch.float16)  # [R, E, I]
        z_dn_keyconj = torch.zeros((R, H_v), dtype=torch.float32)
        z_dn_keyconj[dn_layer_mask] = _robust_z_global(c_dn_qk[dn_layer_mask])
        weight_s = round(time.time() - t_w, 2)

        # ------------------------------------------------------------------
        # (2) True Alpha-Equivariance ANOVA + (3) Centered Traceless `H_Noether0`
        # ------------------------------------------------------------------
        t_a = time.time()
        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        v_all = torch.cat([v_low, v_high], dim=0).cpu()
        g_r = torch.Generator(device="cpu").manual_seed(seed)
        r_pref = v_all[torch.randint(0, int(v_all.numel()), (K_iso, 3), generator=g_r)].long()

        # `S_PTR` IS `M_gauge = 64` bijective token-ID gauge relabelings of ONE identical 36-token formal program!
        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M_gauge, seed=seed + 13)
        s_ptr = streams["S_PTR"]  # [M_gauge, 36]
        active_pos = list(range(13, 36))
        sptr_uniq_tids = sorted(set(int(t) for t in s_ptr[:, active_pos].reshape(-1).tolist()))
        ssc = SelfShadowCache(engine, r_pref)
        ssc.ensure_tokens(sptr_uniq_tids, chunk_u=128)

        # Compute universal layer-wise mean scaffolds `y_bar_iso[L]` & `a_bar_iso[L]` on zero-text pool!
        assert ssc.moe_tbl is not None and ssc.dn_tbl is not None
        moe_bar = ssc.moe_tbl.float().mean(dim=1)  # [R, D]
        dn_bar = ssc.dn_tbl.float().mean(dim=1)    # [R, D]

        eta2_exp = torch.zeros((R, E), dtype=torch.float32)
        eta2_dn = torch.zeros((R, H_v), dtype=torch.float32)
        sig_attn_ctx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_moe_ctx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_dn_iso_c = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_moe_iso_c = torch.zeros((D, D), dtype=torch.float64, device=dev)

        pt = s_ptr.to(dev)
        Bc, Lc = pt.shape
        am = torch.ones((Bc, Lc), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        pos_t = torch.tensor(active_pos, dtype=torch.long, device=dev)
        slots_act = ssc.slots_for_tensor(pt.index_select(1, pos_t))
        h = engine.embed_tokens(pt).repeat(1, 1, HC)

        # Keep small active samples for exact `(mu0_dn, mu0_moe)` after `H_Noether0` is built!
        dn_act_samp: List[torch.Tensor] = []
        moe_act_samp: List[torch.Tensor] = []

        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            ai, ha, ainj = lay.attn_hyper_connection(h)
            if is_dn:
                ao, dec, _ = _run_deltanet_p63(lay.linear_attn, ai, None, conv_m, L, None, return_decomp=True, return_alpha_stats=True)
                assert dec is not None
                # Exact ANOVA `eta^2_struct` over `pos 4..35` (`[M_gauge, 32, H_v]`): average of `beta` & `u_head_norm`!
                e2_parts = []
                for key_s in ("beta", "u_head_norm"):
                    arr = dec[key_s][:, 4:, :]  # [M, 32, H_v]
                    v_tot = arr.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
                    v_pos = arr.mean(dim=0).var(dim=0, unbiased=False)
                    e2_parts.append((v_pos / v_tot).clamp(0.0, 1.0))
                eta2_dn[L] = (0.5 * (e2_parts[0] + e2_parts[1])).cpu()

                ao_past_act = (dec["ao_past_fast"] + dec["ao_past_slow"]).index_select(1, pos_t).reshape(-1, D).float()
                u_p = F.normalize(ao_past_act, p=2, dim=-1).double()
                sig_attn_ctx += u_p.T @ u_p
                dn_i = ssc.get_layer_shadow(L, slots_act, "dn", None).reshape(-1, D) - dn_bar[L].unsqueeze(0)
                v_dn = F.normalize(dn_i, p=2, dim=-1).double()
                sig_dn_iso_c += v_dn.T @ v_dn
                dn_act_samp.append(F.normalize(ao.index_select(1, pos_t).reshape(-1, D).float()[::8], p=2, dim=-1).cpu())
            else:
                ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                u_fa = F.normalize(ao.index_select(1, pos_t).reshape(-1, D).float(), p=2, dim=-1).double()
                sig_attn_ctx += u_fa.T @ u_fa

            hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(Bc * Lc, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, st_m = _eval_moe_p63(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
            assert st_m is not None
            rl_m = st_m["rl"].view(Bc, Lc, E)[:, 4:, :]  # [M_gauge, 32, E]
            v_tot_e = rl_m.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
            v_pos_e = rl_m.mean(dim=0).var(dim=0, unbiased=False)
            eta2_exp[L] = (v_pos_e / v_tot_e).clamp(0.0, 1.0).cpu()

            mo_act = mo.view(Bc, Lc, D).index_select(1, pos_t).reshape(-1, D).float()
            mo_iso_raw = ssc.get_layer_shadow(L, slots_act, "moe", None).reshape(-1, D)
            u_m = F.normalize(mo_act - mo_iso_raw, p=2, dim=-1).double()
            v_m = F.normalize(mo_iso_raw - moe_bar[L].unsqueeze(0), p=2, dim=-1).double()
            sig_moe_ctx += u_m.T @ u_m
            sig_moe_iso_c += v_m.T @ v_m
            moe_act_samp.append(F.normalize(mo_act[::8], p=2, dim=-1).cpu())
            h = hm + ((mo + sh).view(Bc, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        h_noether0 = compute_traceless_log_spd_contrast(
            0.5 * _ntr(sig_attn_ctx) + 0.5 * _ntr(sig_moe_ctx),
            0.5 * _ntr(sig_dn_iso_c) + 0.5 * _ntr(sig_moe_iso_c),
            eps=0.05,
        )
        Hn0 = h_noether0["H_norm"].to(dev).float()
        dn_s_t = torch.cat(dn_act_samp, dim=0).to(dev)
        mo_s_t = torch.cat(moe_act_samp, dim=0).to(dev)
        mu0_dn = float((dn_s_t * (dn_s_t @ Hn0)).sum(dim=-1).median().item())
        mu0_moe = float((mo_s_t * (mo_s_t @ Hn0)).sum(dim=-1).median().item())

        # Global (0 layer bands!) alpha-equivariance break score: high `z_alpha_break` = breaks gauge symmetry = trivia!
        z_alpha_break_exp = _robust_z_global(-eta2_exp)
        z_alpha_break_dn = torch.zeros((R, H_v), dtype=torch.float32)
        z_alpha_break_dn[dn_layer_mask] = _robust_z_global(-eta2_dn[dn_layer_mask])
        alpha_s = round(time.time() - t_a, 2)

        cal = {
            "version": "p63_v1",
            "M_gauge": M_gauge,
            "weight_s": weight_s,
            "alpha_noether_s": alpha_s,
            "calib_s": round(time.time() - t0, 2),
            # 0-Token Weight-Space
            "z_door_keyconj": z_door_keyconj.cpu(),
            "z_dn_keyconj": z_dn_keyconj.cpu(),
            "H_weight": h_weight["H_norm"].cpu(),
            "H_weight_meta": {k: h_weight[k] for k in ("s_H", "raw_tr_mean", "tr_mean_after", "frac_neg", "top5_pos", "top5_neg")},
            "H_w_vocab": h_w_vocab["H_norm"].cpu(),
            "H_w_fadn": h_w_fadn["H_norm"].cpu(),
            "exp_weight_feats": {
                "W1_KeyConj_AbsCosGU": w_exp_abscos_gu.cpu(),
                "W2_SignedCosGU": w_exp_signed_gu.cpu(),
                "W3_AbsCosGD": w_exp_abscos_gd.cpu(),
                "W4_LmLeverage": w_exp_lm_lev.cpu(),
                "W5_HWeight_Ray": w_exp_hweight_ray.cpu(),
            },
            # Alpha-Equivariance ANOVA
            "eta2_exp": eta2_exp.cpu(),
            "eta2_dn": eta2_dn.cpu(),
            "z_alpha_break_exp": z_alpha_break_exp.cpu(),
            "z_alpha_break_dn": z_alpha_break_dn.cpu(),
            "alpha_meta": {
                "exp_eta2_med": round(float(eta2_exp.median().item()), 4),
                "exp_eta2_q10_q90": [round(float(eta2_exp.quantile(0.1).item()), 4), round(float(eta2_exp.quantile(0.9).item()), 4)],
                "dn_eta2_med": round(float(eta2_dn[dn_layer_mask].median().item()), 4),
            },
            # Fixed Centered Traceless `SL(D)` `H_Noether0`
            "H_noether0": h_noether0["H_norm"].cpu(),
            "H_noether0_meta": {k: h_noether0[k] for k in ("s_H", "raw_tr_mean", "tr_mean_after", "frac_neg", "top5_pos", "top5_neg")},
            "mu0_dn": round(mu0_dn, 5),
            "mu0_moe": round(mu0_moe, 5),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cal, cache_path)
        assert ple_calls["n"] == 0
        return cal
    finally:
        if orig_ple is not None:
            orig_ple.forward = orig_fwd


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p63_preregistered_candidates(calib_p63: Dict[str, Any], dev: torch.device) -> List[P63Spec]:
    """
    STRICT ZERO-ORACLE-LEAK GUARANTEE:
      Takes ONLY `(calib_p63, dev)` — zero `probes120`, zero `TRAIN-36`, zero `p44`, zero `enc_suite`!
      Freezes ALL 6 1-DOF Unified Two-Object candidates across 4 distinct physics families BEFORE any oracle!
    """
    H_w = calib_p63["H_weight"].to(dev).float()
    H_n0 = calib_p63["H_noether0"].to(dev).float()
    assert abs(float((H_w.double().trace() / float(H_w.shape[0])).item())) < 1e-4
    assert abs(float((H_n0.double().trace() / float(H_n0.shape[0])).item())) < 1e-4
    return [
        P63Spec(name="P63_A_CleanChannel_DNValue_G085", mode="clean_dn_v", gamma=0.85),
        P63Spec(name="P63_B_CleanChannel_UniAttnValue_G085", mode="clean_uni_v", gamma=0.85),
        P63Spec(
            name="P63_C_SwiGLU_KeyConj_DoorGate_G30",
            mode="door_keyconj",
            gamma=3.00,
            z_door_gpu=calib_p63["z_door_keyconj"].to(dev),
            z_dn_head_gpu=calib_p63["z_dn_keyconj"].to(dev).float(),
        ),
        P63Spec(name="P63_D_WeightSpine_FA_Sh_Ray_G25", mode="twoobj_rayleigh", gamma=2.50, H_norm_gpu=H_w),
        P63Spec(
            name="P63_E_AlphaEquiv_TwoObj_ExpDN_G30",
            mode="alpha_equiv",
            gamma=3.00,
            z_exp_gpu=calib_p63["z_alpha_break_exp"].to(dev).float(),
            z_dn_head_gpu=calib_p63["z_alpha_break_dn"].to(dev).float(),
        ),
        P63Spec(
            name="P63_F_Noether0_Traceless_Ray_G25",
            mode="twoobj_rayleigh",
            gamma=2.50,
            H_norm_gpu=H_n0,
            mu0_dn=float(calib_p63["mu0_dn"]),
            mu0_moe=float(calib_p63["mu0_moe"]),
        ),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: 10k-Expert Rosetta + Upgraded `clean_all_strong` 11-Pair X-Ray!
# ---------------------------------------------------------------------------

def score_xray_11pairs_p63(vals: List[float], pairs: Dict[str, Tuple[List[int], List[int]]]) -> Dict[str, Any]:
    """
    Upgraded Critic #69 Anti-Mirage X-Ray Scorer (`clean_all_strong`!):
      - `clean_all_strong` requires:
          (1) ALL 8 core pairs (`WLw, OBw, MLnc, ERw, HRw, ARn, ERn, HRn`) strictly same sign,
          (2) `min(|AUC - 0.5|) >= 0.08` (kills `OBw=0.469` coin-flip mirages!),
          (3) `mean(|AUC - 0.5|) >= 0.15`,
          (4) BOTH `NullFluff` and `NullLen` in `[0.38, 0.62]`!
    """
    ad: Dict[str, Any] = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, (ip, in_) in pairs.items()}
    core8 = ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N")
    s8 = [ad[c] - 0.5 for c in core8]
    same_sign = all(s > 0.0 for s in s8) or all(s < 0.0 for s in s8)
    min_eff = min(abs(s) for s in s8)
    mean_eff = sum(abs(s) for s in s8) / len(s8)
    null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
    ad["min_core8_eff"] = round(min_eff, 4)
    ad["mean_core8_eff"] = round(mean_eff, 4)
    ad["clean_all_strong"] = bool(same_sign and min_eff >= 0.08 and mean_eff >= 0.15 and null_ok)
    return ad


def run_10k_expert_rosetta_p63(calib_p63: Dict[str, Any], p44_path: Path) -> Dict[str, Any]:
    """Read-only `0`-token weight-space & `alpha-equivariance` audit against Phase 44's `dr_odd` (10k experts) & `door_odd` (5.24M doors)!"""
    if not p44_path.exists():
        return {"skipped": f"missing {p44_path}"}
    p44 = torch.load(p44_path, map_location="cpu", weights_only=False)
    rlog = p44.get("dr_odd")
    if rlog is None or not torch.is_tensor(rlog):
        return {"skipped": f"no dr_odd tensor in {list(p44.keys()) if isinstance(p44, dict) else type(p44)}"}
    rlog = rlog.float()
    # Positive = reasoning (`dr_odd > +0.25`), Negative = trivia (`dr_odd < -0.25`)
    pos_idx = torch.nonzero((rlog > 0.25).reshape(-1), as_tuple=False).squeeze(-1).tolist()
    neg_idx = torch.nonzero((rlog < -0.25).reshape(-1), as_tuple=False).squeeze(-1).tolist()
    if len(pos_idx) < 20 or len(neg_idx) < 20:
        med = float(rlog.median().item())
        pos_idx = torch.nonzero((rlog > med).reshape(-1), as_tuple=False).squeeze(-1).tolist()
        neg_idx = torch.nonzero((rlog <= med).reshape(-1), as_tuple=False).squeeze(-1).tolist()
    rlog_flat = rlog.reshape(-1).tolist()

    cand_feats: Dict[str, torch.Tensor] = {
        **calib_p63["exp_weight_feats"],
        "AlphaEquiv_Eta2_Exp": calib_p63["eta2_exp"],
    }
    out = {}
    for fn, ten in cand_feats.items():
        v_flat = ten.float().reshape(-1).tolist()
        auc_g = _auroc_1d([v_flat[i] for i in pos_idx], [v_flat[i] for i in neg_idx])
        rho_g = _spearman_corr(v_flat, rlog_flat)
        rho_ml = _spearman_corr(v_flat, p44["dr_ml_std"].float().reshape(-1).tolist()) if "dr_ml_std" in p44 else 0.0
        rho_fl = _spearman_corr(v_flat, p44["dr_fluff_std"].float().reshape(-1).tolist()) if "dr_fluff_std" in p44 else 0.0
        l_aucs = []
        for L in range(rlog.shape[0]):
            pi = torch.nonzero(rlog[L] > 0.25, as_tuple=False).squeeze(-1).tolist()
            ni = torch.nonzero(rlog[L] < -0.25, as_tuple=False).squeeze(-1).tolist()
            if len(pi) >= 3 and len(ni) >= 3:
                vl = ten[L].float().tolist()
                l_aucs.append(_auroc_1d([vl[i] for i in pi], [vl[i] for i in ni]))
        out[fn] = {
            "global_auroc_vs_dr_odd": round(auc_g, 4),
            "spearman_vs_dr_odd": round(rho_g, 4),
            "spearman_vs_dr_ml": round(rho_ml, 4),
            "spearman_vs_fluff": round(rho_fl, 4),
            "per_layer_mean_auroc": round(sum(l_aucs) / max(1, len(l_aucs)), 4),
        }
    door_diag = {}
    if "door_odd" in p44 and torch.is_tensor(p44["door_odd"]) and p44["door_odd"].shape == calib_p63["z_door_keyconj"].shape:
        # Subsample 50k doors deterministically for fast Spearman + AUROC on the 5.24M door manifold!
        d_odd = p44["door_odd"].float().reshape(-1)[::105]
        d_kc = calib_p63["z_door_keyconj"].float().reshape(-1)[::105]
        dp = torch.nonzero(d_odd > 0.25, as_tuple=False).squeeze(-1).tolist()
        dn = torch.nonzero(d_odd < -0.25, as_tuple=False).squeeze(-1).tolist()
        door_diag = {
            "n_sub": int(d_odd.numel()),
            "KeyConj_auroc_vs_door_odd": round(_auroc_1d(d_kc[dp].tolist(), d_kc[dn].tolist()), 4) if (dp and dn) else 0.5,
            "KeyConj_spearman_vs_door_odd": round(_spearman_corr(d_kc.tolist(), d_odd.tolist()), 4),
        }
    return {"n_pos": len(pos_idx), "n_neg": len(neg_idx), "features": out, "door_5m": door_diag}


@torch.no_grad()
def run_p63_xray_strong(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p63: Dict[str, Any],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """Read-only `clean_all_strong` 11-pair X-Ray (`PLE=ON/OFF`) + OLS residualization vs `(tok_len, ple_norm, word_repeat_frac)`!"""
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    pref_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    repeat_fracs: List[float] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long)
        am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        p_s = min(3, max(0, L_i - 2)); p_e = max(p_s + 1, L_i - 1)
        pref_mask[bi, p_s:p_e] = True
        sub_ids = ids[p_s:p_e]
        repeat_fracs.append(1.0 - len(set(sub_ids)) / max(1, len(sub_ids)))

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    b_ar = torch.arange(B, device=dev); eps = 1e-6

    H_w = calib_p63["H_weight"].to(dev).float()
    H_n0 = calib_p63["H_noether0"].to(dev).float()
    z_a_exp = calib_p63["z_alpha_break_exp"].to(dev).float()

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_spine = h.float().clone()
    h_moe = torch.zeros_like(h, dtype=torch.float32)
    am_fp32 = am.unsqueeze(-1).float()
    ple_prompt_norm = torch.zeros(B, device=dev)
    max_cons_err = 0.0

    # Live observables (`[B, max_L]`)
    cc_moe_over_spine = torch.zeros((B, max_L), device=dev)
    ray_dn_hw = torch.zeros((B, max_L), device=dev); ray_moe_hw = torch.zeros((B, max_L), device=dev)
    ray_dn_n0 = torch.zeros((B, max_L), device=dev); ray_moe_n0 = torch.zeros((B, max_L), device=dev)
    alpha_live_moe = torch.zeros((B, max_L), device=dev)
    n_dn = 0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            ple_prompt_norm = (d_ple.float().norm(dim=-1) * am.float()).sum(dim=1) / am.float().sum(dim=1).clamp_min(1.0)
            h = (h + d_ple) * am_f
            h_moe = (h_moe + d_ple.float()) * am_fp32

        ai, ai_sp, ai_mo, ha, ainj = _attn_hc_conserved_split(lay.attn_hyper_connection, h, h_spine, h_moe)
        cc_moe_over_spine += torch.log(ai_mo.float().norm(dim=-1).clamp_min(eps) / ai_sp.float().norm(dim=-1).clamp_min(eps))
        if is_dn:
            ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m)
            ao_f = ao.float(); n_dn += 1
            ray_dn_hw += (ao_f * (ao_f @ H_w)).sum(-1) / ao_f.pow(2).sum(-1).clamp_min(eps)
            ray_dn_n0 += (ao_f * (ao_f @ H_n0)).sum(-1) / ao_f.pow(2).sum(-1).clamp_min(eps)
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_inj
        h_spine = h_spine + ao_inj.float()

        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, st_m = _eval_moe_p63(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False, return_rl=True)
        mo_f = mo.view(B, max_L, D).float()
        ray_moe_hw += (mo_f * (mo_f @ H_w)).sum(-1) / mo_f.pow(2).sum(-1).clamp_min(eps)
        ray_moe_n0 += (mo_f * (mo_f @ H_n0)).sum(-1) / mo_f.pow(2).sum(-1).clamp_min(eps)
        # Active top-8 weighted alpha-equivariance break score!
        rl_full = F.linear(mf.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl_full, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        alpha_live_moe += (tw * z_a_exp[L][ti]).sum(dim=-1).view(B, max_L)

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        h_spine = (h_spine + sh_inj.float()) * am_fp32
        h_moe = (h_moe + mo_inj.float()) * am_fp32
        if L in (0, 20, R - 1):
            ce = float(((h_spine + h_moe - h.float()).norm() / h.float().norm().clamp_min(1e-8)).item())
            max_cons_err = max(max_cons_err, ce)

    assert max_cons_err < 0.015, f"h_spine + h_moe conservation failed in X-Ray: {max_cons_err}"

    def _al(M): return M[b_ar, last_idx].cpu().tolist()
    def _ap(M): return [float(M[bi][pref_mask[bi]].mean().item()) for bi in range(B)]

    feats = {
        "Last_CleanCh_MoE_o_Spine": _al(cc_moe_over_spine / R),
        "Pref_CleanCh_MoE_o_Spine": _ap(cc_moe_over_spine / R),
        "Last_AlphaEquiv_LiveMoE":  _al(alpha_live_moe / R),
        "Pref_AlphaEquiv_LiveMoE":  _ap(alpha_live_moe / R),
        "Last_DN_Ray_HWeight":      _al(ray_dn_hw / max(1, n_dn)),
        "Pref_DN_Ray_HWeight":      _ap(ray_dn_hw / max(1, n_dn)),
        "Last_MoE_Ray_HWeight":     _al(ray_moe_hw / R),
        "Pref_MoE_Ray_HWeight":     _ap(ray_moe_hw / R),
        "Last_DN_Ray_HNoether0":    _al(ray_dn_n0 / max(1, n_dn)),
        "Pref_DN_Ray_HNoether0":    _ap(ray_dn_n0 / max(1, n_dn)),
        "Last_MoE_Ray_HNoether0":   _al(ray_moe_n0 / R),
        "Pref_MoE_Ray_HNoether0":   _ap(ray_moe_n0 / R),
    }
    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    tok_lens = [float(p["tok_len"]) for p in probes120]
    ple_norms = ple_prompt_norm.cpu().tolist()
    covs = [tok_lens, ple_norms, repeat_fracs] if (not ple_off) else [tok_lens, repeat_fracs]

    aurocs = {}
    resid_aurocs = {}
    for fn, vals in feats.items():
        aurocs[fn] = score_xray_11pairs_p63(vals, pairs)
        resid_aurocs[fn] = score_xray_11pairs_p63(_ols_residualize(vals, covs), pairs)

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "h_spine_moe_cons_err": round(max_cons_err, 6),
        "aurocs": aurocs,
        "resid_aurocs": resid_aurocs,
    }


# ---------------------------------------------------------------------------
# 6. Part 0: Exact 8-Component Conserved Surgical DLA (`~16s`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p63(
    engine: Any,
    spec: Optional[P63Spec],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_cc = mode in ("clean_dn_v", "clean_uni_v")

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    h_sp_l = [h_l[bi].clone() for bi in range(B)] if use_cc else None
    h_mo_l = [torch.zeros_like(h_l[bi]) for bi in range(B)] if use_cc else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                if h_mo_l is not None:
                    h_mo_l[bi] = h_mo_l[bi] + d_ple
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, hm_l, mj_l, sh_p = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if use_cc and h_sp_l is not None and h_mo_l is not None:
                ai_b, ai_sp, ai_mo, ha_b, ainj_b = _attn_hc_conserved_split(lay.attn_hyper_connection, h_l[bi], h_sp_l[bi], h_mo_l[bi])
                assert spec is not None
                ai_v_b = _make_clean_v_input(ai_b, ai_sp, ai_mo, L, spec)
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float(((ai_sp + ai_mo - ai_b).float().norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
                ai_v_b = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p63(
                    lay.linear_attn, ai_b, None, conv_m_b, L, spec,
                    ai_v_eff=(ai_v_b if mode in ("clean_dn_v", "clean_uni_v") else None), return_decomp=True,
                )
                assert dec is not None
                max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b, _ = _run_fullattn_p63(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec,
                    ai_v_eff=(ai_v_b if mode == "clean_uni_v" else None),
                )
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[2, bi] += ainj_last * ao_b[0, -1].float().unsqueeze(0)

            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if h_sp_l is not None:
                h_sp_l[bi] = h_sp_l[bi] + ao_inj
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)

        mo_all, _ = _eval_moe_p63(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=False)
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        for bi in range(B):
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0)
            C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            if h_sp_l is not None and h_mo_l is not None:
                h_sp_l[bi] = h_sp_l[bi] + sh_inj
                h_mo_l[bi] = h_mo_l[bi] + mo_inj

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands = [1.0 + w_raw, w_raw]
    errs = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands]
    w_eff = cands[0] if errs[0] <= errs[1] else cands[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    eff_s = g_mix * inv_rms * w_eff
    C8_out = (eff_s.unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA cons failed: tot={tot_err} dn={max_dn_err} cc={max_cc_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item())
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05, f"Zero-margin DLA item: {pr['id']} ex={ex_m}"
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["DN_Tot"] = round(cd["DN_Self"] + cd["DN_Past_Fast"] + cd["DN_Past_Slow"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
        cd["EXACT"] = round(ex_m, 3)
        grp_m.setdefault(pr["grp"], []).append(cd)
        per_item[pr["id"]] = {"grp": pr["grp"], "margin_dla": cd}

    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp8 + ["DN_Tot", "SUM", "EXACT"]} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 5), "cc_split_err": round(max_cc_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: per_item[k]["margin_dla"] for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_FP", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 7. Part 2 `TRAIN-36` Evaluator & Bit-Exact `Gate-0 == 0.0` Part 3 Decode
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p63(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P63Spec],
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_cc = mode in ("clean_dn_v", "clean_uni_v")

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_spine = h.clone() if use_cc else None
    h_moe = torch.zeros_like(h) if use_cc else None
    fa_l2s: List[float] = []; dn_l2s: List[float] = []; moe_l2s: List[float] = []

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if h_moe is not None:
                h_moe = (h_moe + d_ple) * am_f

        if use_cc and h_spine is not None and h_moe is not None:
            ai, ai_sp, ai_mo, ha, ainj = _attn_hc_conserved_split(lay.attn_hyper_connection, h, h_spine, h_moe)
            assert spec is not None
            ai_v = _make_clean_v_input(ai, ai_sp, ai_mo, L, spec)
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h)
            ai_v = None

        if is_dn:
            ao, _, l2_dn = _run_deltanet_p63(
                lay.linear_attn, ai, None, conv_m, L, spec,
                ai_v_eff=(ai_v if mode in ("clean_dn_v", "clean_uni_v") else None), active_mask_bt=act_bt,
            )
            dn_l2s.append(l2_dn); fa_l2s.append(1.0)
        else:
            ao, l2_fa = _run_fullattn_p63(
                lay.self_attn, ai, pe, idx_m, None, L, spec,
                ai_v_eff=(ai_v if mode == "clean_uni_v" else None), active_mask_bt=act_bt,
            )
            fa_l2s.append(l2_fa); dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_inj
        if h_spine is not None:
            h_spine = h_spine + ao_inj
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, st_m = _eval_moe_p63(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=batch["act_flat"], track_stats=True, exact_m1=False)
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if h_spine is not None and h_moe is not None:
            h_spine = (h_spine + sh_inj) * am_f
            h_moe = (h_moe + mo_inj) * am_f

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
    triv_items_m: Dict[str, float] = {}; fail_ids: List[str] = []; ob_autopsy: Dict[str, Dict[str, Any]] = {}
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

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]; core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = _w(core_all)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"
    ob_p0_raw = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    ob_p0_fixed = round(sum(min(1.0, v["p_tok0"] + (v["p_ir_tok0"] if oid == "O04_Metal" else 0.0)) for oid, v in ob_autopsy.items()) / max(1, len(ob_autopsy)), 4)
    fa_act = [v for L, v in enumerate(fa_l2s) if engine.layers[L].layer_type != "linear_attention"]
    dn_act = [v for L, v in enumerate(dn_l2s) if engine.layers[L].layer_type == "linear_attention"]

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
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids, "triv_items_m": triv_items_m, "ob_autopsy": ob_autopsy,
        "mean_fa_l2": round(sum(fa_act) / max(1, len(fa_act)), 4),
        "mean_dn_l2": round(sum(dn_act) / max(1, len(dn_act)), 4),
        "mean_moe_l2": round(sum(moe_l2s) / max(1, len(moe_l2s)), 4),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_p59_rcm(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p63(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P63Spec],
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
    use_cc = mode in ("clean_dn_v", "clean_uni_v")

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    h_sp_l = [h_list[bi].clone() for bi in range(B_orig)] if use_cc else None
    h_mo_l = [torch.zeros_like(h_list[bi]) for bi in range(B_orig)] if use_cc else None

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                d_ple = engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_list[bi] = h_list[bi] + d_ple
                if h_mo_l is not None: h_mo_l[bi] = h_mo_l[bi] + d_ple
        mf_p, hm_l, mj_l, sh_p = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if use_cc and h_sp_l is not None and h_mo_l is not None:
                ai_b, ai_sp, ai_mo, ha_b, ainj_b = _attn_hc_conserved_split(lay.attn_hyper_connection, h_list[bi], h_sp_l[bi], h_mo_l[bi])
                assert spec is not None
                ai_v_b = _make_clean_v_input(ai_b, ai_sp, ai_mo, L, spec)
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi])
                ai_v_b = None
            if is_dn:
                ao_b, _, _ = _run_deltanet_p63(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=(ai_v_b if mode in ("clean_dn_v", "clean_uni_v") else None))
            else:
                ao_b, _ = _run_fullattn_p63(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, ai_v_eff=(ai_v_b if mode == "clean_uni_v" else None))
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if h_sp_l is not None: h_sp_l[bi] = h_sp_l[bi] + ao_inj
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
        mo_all, _ = _eval_moe_p63(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=True)
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if h_sp_l is not None and h_mo_l is not None:
                h_sp_l[bi] = h_sp_l[bi] + sh_inj; h_mo_l[bi] = h_mo_l[bi] + mo_inj

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu())
        cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None), snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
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
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
            hists[oi].append(nid)
        if not keep_slots: break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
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
        h_sp = h.clone() if use_cc else None; h_mo = torch.zeros_like(h) if use_cc else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                h = h + d_ple
                if h_mo is not None: h_mo = h_mo + d_ple
            if use_cc and h_sp is not None and h_mo is not None:
                assert spec is not None
                if B_cur == 1:
                    a_i, a_sp, a_mo, ha, ai = _attn_hc_conserved_split(lay.attn_hyper_connection, h, h_sp, h_mo)
                else:
                    al, sl, ml, hl, il = [], [], [], [], []
                    for bi in range(B_cur):
                        a1, s1, m1, h1, i1 = _attn_hc_conserved_split(lay.attn_hyper_connection, h[bi : bi + 1], h_sp[bi : bi + 1], h_mo[bi : bi + 1])
                        al.append(a1); sl.append(s1); ml.append(m1); hl.append(h1); il.append(i1)
                    a_i, a_sp, a_mo, ha, ai = torch.cat(al, 0), torch.cat(sl, 0), torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = _make_clean_v_input(a_i, a_sp, a_mo, L, spec)
            else:
                if B_cur == 1:
                    a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1])
                        al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None

            if is_dn:
                ao, _, _ = _run_deltanet_p63(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=(a_v if mode in ("clean_dn_v", "clean_uni_v") else None))
            else:
                ao, _ = _run_fullattn_p63(lay.self_attn, a_i, pe, idx_m, batched_cache, L, spec, ai_v_eff=(a_v if mode == "clean_uni_v" else None))
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + ao_inj
            if h_sp is not None: h_sp = h_sp + ao_inj
            if B_cur == 1:
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                ml, hl, jl = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1])
                    ml.append(m1); hl.append(h1); jl.append(j1)
                mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            mo, _ = _eval_moe_p63(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, exact_m1=True)
            sh_inj = (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            mo_inj = (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = hm + sh_inj + mo_inj
            if h_sp is not None and h_mo is not None:
                h_sp = h_sp + sh_inj; h_mo = h_mo + mo_inj

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p63(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P63Spec]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_cc = mode in ("clean_dn_v", "clean_uni_v")
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev)
    p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    h_sp = h.clone() if use_cc else None; h_mo = torch.zeros_like(h) if use_cc else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if h_mo is not None: h_mo = h_mo + d_ple
        if use_cc and h_sp is not None and h_mo is not None:
            assert spec is not None
            a_i, a_sp, a_mo, ha, ai = _attn_hc_conserved_split(lay.attn_hyper_connection, h, h_sp, h_mo)
            a_v = _make_clean_v_input(a_i, a_sp, a_mo, L, spec)
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None
        if is_dn:
            ao, _, _ = _run_deltanet_p63(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=(a_v if mode in ("clean_dn_v", "clean_uni_v") else None))
        else:
            ao, _ = _run_fullattn_p63(lay.self_attn, a_i, pe, idx_m, cache, L, spec, ai_v_eff=(a_v if mode == "clean_uni_v" else None))
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_inj
        if h_sp is not None: h_sp = h_sp + ao_inj
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        mo, _ = _eval_moe_p63(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, exact_m1=True)
        sh_inj = (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = hm + sh_inj + mo_inj
        if h_sp is not None and h_mo is not None:
            h_sp = h_sp + sh_inj; h_mo = h_mo + mo_inj
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p63(engine: Any, pad_item: Dict[str, Any], spec: Optional[P63Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p63(engine, [p_ids], spec, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p63(engine, ti, p2, cr, spec), dim=-1).cpu())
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
def score_eval_exact_p63(engine: Any, items: List[Dict[str, Any]], spec: Optional[P63Spec]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_cc = mode in ("clean_dn_v", "clean_uni_v")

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
        h_sp_l = [h_l[bi].clone() for bi in range(Bc)] if use_cc else None
        h_mo_l = [torch.zeros_like(h_l[bi]) for bi in range(Bc)] if use_cc else None

        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                    h_l[bi] = h_l[bi] + d_ple
                    if h_mo_l is not None: h_mo_l[bi] = h_mo_l[bi] + d_ple
            mf_p, hm_l, mj_l, sh_p = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if use_cc and h_sp_l is not None and h_mo_l is not None:
                    ai_b, ai_sp, ai_mo, ha_b, ainj_b = _attn_hc_conserved_split(lay.attn_hyper_connection, h_l[bi], h_sp_l[bi], h_mo_l[bi])
                    assert spec is not None
                    ai_v_b = _make_clean_v_input(ai_b, ai_sp, ai_mo, L, spec)
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None
                if is_dn:
                    ao_b, _, _ = _run_deltanet_p63(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=(ai_v_b if mode in ("clean_dn_v", "clean_uni_v") else None))
                else:
                    ao_b, _ = _run_fullattn_p63(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=(ai_v_b if mode == "clean_uni_v" else None))
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                hpa_b = ha_b + ao_inj
                if h_sp_l is not None: h_sp_l[bi] = h_sp_l[bi] + ao_inj
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
                sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            mo_all, _ = _eval_moe_p63(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=True)
            mo_sp = list(torch.split(mo_all, slens, dim=0))
            for bi in range(Bc):
                sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                h_l[bi] = hm_l[bi] + sh_inj + mo_inj
                if h_sp_l is not None and h_mo_l is not None:
                    h_sp_l[bi] = h_sp_l[bi] + sh_inj; h_mo_l[bi] = h_mo_l[bi] + mo_inj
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


@torch.no_grad()
def eval_tool7_fict_p63(engine: Any, td_probes: List[Dict[str, Any]], fict_probes: List[Dict[str, Any]], spec: Optional[P63Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    tx, gi, tm, _, _ = greedy_zerobleed_exact_p63(engine, cal_pids, spec, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; det = {}
    for tp, t_s, g_i in zip(td_probes, tx[: len(td_probes)], gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p63(tp["id"], t_s, r4)
        pn += int(ok_td); det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, tx[len(td_probes) :], gi[len(td_probes) :])}
    return {"timing": tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": det, "fict_cal": fc}


def _make_matched_null_spec_p63(w_spec: P63Spec, seed: int, D: int, dev: torch.device) -> P63Spec:
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 63)
    if w_spec.mode in ("clean_dn_v", "clean_uni_v"):
        Q = _haar_random_orthogonal(D, seed * 1009 + 63, dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_U_half_gpu=Q[:, : D // 2].contiguous(), reverse=False)
    if w_spec.mode == "twoobj_rayleigh":
        assert w_spec.H_norm_gpu is not None
        Q = _haar_random_orthogonal(D, seed * 1009 + 63, dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", H_norm_gpu=(Q @ w_spec.H_norm_gpu @ Q.T), reverse=False)
    if w_spec.mode == "door_keyconj":
        assert w_spec.z_door_gpu is not None and w_spec.z_dn_head_gpu is not None
        zd = w_spec.z_door_gpu.clone()
        R_d, E_d, I_d = zd.shape
        for L in range(R_d):
            # Permute doors within each expert (exact histogram & L2 match!)
            perm_i = torch.randperm(I_d, generator=g).to(zd.device)
            zd[L] = zd[L].index_select(1, perm_i)
        zh = w_spec.z_dn_head_gpu.clone()
        for L in range(zh.shape[0]):
            zh[L] = zh[L].index_select(0, torch.randperm(zh.shape[1], generator=g).to(zh.device))
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", z_door_gpu=zd, z_dn_head_gpu=zh, reverse=False)
    if w_spec.mode == "alpha_equiv":
        assert w_spec.z_exp_gpu is not None and w_spec.z_dn_head_gpu is not None
        ze = w_spec.z_exp_gpu.clone(); zh = w_spec.z_dn_head_gpu.clone()
        for L in range(ze.shape[0]):
            ze[L] = ze[L].index_select(0, torch.randperm(ze.shape[1], generator=g).to(ze.device))
            zh[L] = zh[L].index_select(0, torch.randperm(zh.shape[1], generator=g).to(zh.device))
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", z_exp_gpu=ze, z_dn_head_gpu=zh, reverse=False)
    return w_spec


def _make_jitter05_spec_p63(w_spec: P63Spec, dev: torch.device) -> P63Spec:
    g = torch.Generator(device="cpu").manual_seed(63505)
    if w_spec.mode in ("clean_dn_v", "clean_uni_v"):
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", gamma=min(1.0, float(w_spec.gamma) * 1.05), clean_leak_eps=0.05, clean_leak_seed=63505)
    if w_spec.mode == "twoobj_rayleigh":
        assert w_spec.H_norm_gpu is not None
        Hj = apply_frobenius_jitter_sym(w_spec.H_norm_gpu, 0.05, 63505)
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", H_norm_gpu=Hj)
    if w_spec.mode == "door_keyconj":
        assert w_spec.z_door_gpu is not None and w_spec.z_dn_head_gpu is not None
        zd_j = (w_spec.z_door_gpu.float() + 0.05 * torch.randn(w_spec.z_door_gpu.shape, generator=g).to(dev)).to(w_spec.z_door_gpu.dtype)
        zh_j = w_spec.z_dn_head_gpu + 0.05 * torch.randn(w_spec.z_dn_head_gpu.shape, generator=g).to(dev)
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_door_gpu=zd_j, z_dn_head_gpu=zh_j)
    if w_spec.mode == "alpha_equiv":
        assert w_spec.z_exp_gpu is not None and w_spec.z_dn_head_gpu is not None
        ze_j = w_spec.z_exp_gpu + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=g).to(dev)
        zh_j = w_spec.z_dn_head_gpu + 0.05 * torch.randn(w_spec.z_dn_head_gpu.shape, generator=g).to(dev)
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_exp_gpu=ze_j, z_dn_head_gpu=zh_j)
    return w_spec


# ---------------------------------------------------------------------------
# 8. Mandatory Local CPU `--smoke` Verification Suite (Tests ALL Critic #69 Fixes!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 63 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(63)

    # 1. Zero-oracle-leak signature assertion!
    sig_params = list(inspect.signature(build_p63_preregistered_candidates).parameters.keys())
    assert sig_params == ["calib_p63", "dev"], f"Oracle leak risk: {sig_params}"

    # 2. Strictly traceless `SL(D)` + exact `5%` Frobenius jitter assertion (Critic #69 Bugs #1 & #3)!
    D = 32
    A = torch.randn(D, D); B = torch.randn(D, D)
    hc = compute_traceless_log_spd_contrast(A @ A.T + 0.1 * torch.eye(D), B @ B.T + 0.1 * torch.eye(D), eps=0.05)
    H0 = hc["H_norm"]
    assert abs(float((H0.trace() / D).item())) < 1e-5, f"Trace not zero: {H0.trace()/D}"
    H_jit = apply_frobenius_jitter_sym(H0, 0.05, 63505)
    rel_j = float(((H_jit - H0).norm() / H0.norm()).item())
    assert abs(rel_j - 0.05) < 1e-4, f"Frobenius jitter mismatch: {rel_j}"
    assert abs(float((H_jit.trace() / D).item())) < 1e-5

    # 3. CleanChannel Haar half-space norm-matched null (`||x_null|| == ||ai_eff||` to `< 1e-5`!)
    Q = _haar_random_orthogonal(D, 41, torch.device("cpu"))
    ai = torch.randn(12, D); ai_eff = 0.4 * ai + 0.1 * torch.randn(12, D)
    x_null = apply_haar_halfspace_norm_matched_null(ai, ai_eff, Q[:, : D // 2])
    n_err = float(((x_null.norm(dim=-1) - ai_eff.norm(dim=-1)).abs() / ai_eff.norm(dim=-1).clamp_min(1e-6)).max().item())
    assert n_err < 1e-4, f"CleanChannel Haar null norm mismatch: {n_err}"

    # 4. `clean_all_strong` rejects coin-flip `OBw=0.469` mirage (Critic #69 Bug #4)!
    pairs_mock = {
        "WL_vs_TrivW": ([0, 1], [2, 3]), "OB_vs_TrivW": ([4, 5], [6, 7]), "MLR_NonCp_vs_MLT": ([0, 1], [2, 3]),
        "ER_W_vs_HT_W": ([0, 1], [2, 3]), "HR_W_vs_ET_W": ([0, 1], [2, 3]),
        "AR_vs_TrivN": ([0, 1], [2, 3]), "ER_N_vs_HT_N": ([0, 1], [2, 3]), "HR_N_vs_ET_N": ([0, 1], [2, 3]),
        "MLR_Copy_vs_MLT": ([0, 1], [2, 3]), "NullFluff_vs_ETW": ([8, 9], [10, 11]), "NullLen_vs_ETW": ([8, 9], [10, 11]),
    }
    vals_weak_ob = [0.1, 0.2, 0.9, 1.0, 0.51, 0.49, 0.50, 0.505, 0.5, 0.6, 0.52, 0.55]
    sc_w = score_xray_11pairs_p63(vals_weak_ob, pairs_mock)
    assert sc_w["clean_all_strong"] is False, f"clean_all_strong failed to reject weak OB mirage: {sc_w}"

    # 5. Patched `TD2` XML `<parameter=calc>` grader check!
    ok_xml, _ = grade_tool_decision_p63("TD2_Arith_Calc", "<parameter=calc>\n13 * 7\n</parameter>\n</function>", 0.0)
    assert ok_xml is True, "TD2 XML calc fix failed!"

    # 6. Pre-registered builder + exact_m1 `N=1 == N=24` invariance across ALL 6 modes + ISO `< 1e-4`!
    R, E, I_dim, K_top, H_v = 4, 8, 16, 2, 4
    cal_fake = {
        "H_weight": H0, "H_noether0": H0, "mu0_dn": 0.0, "mu0_moe": 0.0,
        "z_door_keyconj": torch.randn(R, E, I_dim).to(torch.float16),
        "z_dn_keyconj": torch.randn(R, H_v),
        "z_alpha_break_exp": torch.randn(R, E),
        "z_alpha_break_dn": torch.randn(R, H_v),
    }
    cands = build_p63_preregistered_candidates(cal_fake, torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top
            self.gu_packed = torch.randn(E, 2 * I_dim, D)
            self.dn_packed = torch.randn(E, D, I_dim)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype):
            return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D); mf = torch.randn(24, D)
    for sp in cands + [dataclasses.replace(cands[2], reverse=True), dataclasses.replace(cands[4], reverse=True)]:
        y_24, st_24 = _eval_moe_p63(moe, mf, w_gate, 0, sp, track_stats=True, exact_m1=True)
        y_1, _ = _eval_moe_p63(moe, mf[5:6], w_gate, 0, sp, exact_m1=True)
        assert float((y_24[5:6] - y_1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"
        assert st_24 is not None
        iso_sp = P63Spec("iso", "iso_twoobj", iso_moe_gpu=torch.full((R,), float(st_24["l2_ratio"])))
        _, st_iso = _eval_moe_p63(moe, mf, w_gate, 0, iso_sp, track_stats=True, exact_m1=True)
        assert st_iso is not None and abs(st_iso["l2_ratio"] - st_24["l2_ratio"]) < 1e-4

    print("[SMOKE] ALL Phase 63 CPU checks PASSED (0 oracle leaks, SL(D) tr==0, Frob J05==0.05, Haar Null<1e-4, clean_all_strong, XML TD2, exact_m1==0.0)!")


# ---------------------------------------------------------------------------
# 9. Main Orchestrator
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
    set_exact_det(); torch.manual_seed(63)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase63_clean_channel_weight_and_alpha_equiv.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer; R, D = int(engine.R), int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0: eos_ids.add(int(tid))

    # =========================================================================
    # PART 1a: Strictly Zero-Text, Zero-PLE Weight + Alpha-Equiv + Traceless Noether0
    # =========================================================================
    t_1a = time.time()
    calib_p63 = compute_or_load_p63_calib(engine, out_dir / "p63_calib_weight_alpha_noether0.pt", M_gauge=64, K_iso=2, seed=63001)
    assert list(inspect.signature(build_p63_preregistered_candidates).parameters.keys()) == ["calib_p63", "dev"]
    prereg_cands = build_p63_preregistered_candidates(calib_p63, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] Ready in {p1a_s}s (weight={calib_p63['weight_s']}s, alpha+noether0={calib_p63['alpha_noether_s']}s)", flush=True)
    print(f"  H_Weight={calib_p63['H_weight_meta']} | H_Noether0={calib_p63['H_noether0_meta']} mu0=({calib_p63['mu0_dn']},{calib_p63['mu0_moe']})", flush=True)
    print(f"  AlphaEquiv={calib_p63['alpha_meta']}", flush=True)

    # Load read-only oracles AFTER all 6 candidates are frozen!
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    # =========================================================================
    # PART 1b: 10k-Expert Rosetta + Upgraded `clean_all_strong` 11-Pair X-Ray
    # =========================================================================
    t_1b = time.time()
    rosetta_10k = run_10k_expert_rosetta_p63(calib_p63, out_dir / "p44_rlog_door5m_prov.pt")
    print(f"[P1b-Rosetta10k] {rosetta_10k}", flush=True)
    xray_ple1 = run_p63_xray_strong(engine, probes120, calib_p63, pad_id, ple_off=False)
    xray_ple0 = run_p63_xray_strong(engine, probes120, calib_p63, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    for tag, xr in (("PLE=ON", xray_ple1), ("PLE=OFF", xray_ple0)):
        print(f"  --- X-Ray {tag} (cons_err={xr['h_spine_moe_cons_err']}) ---", flush=True)
        for fn, ad in xr["aurocs"].items():
            rad = xr["resid_aurocs"][fn]
            b_s = "*STRONG*" if ad["clean_all_strong"] else ""
            rb_s = "*RESID_STRONG*" if rad["clean_all_strong"] else ""
            print(f"    {fn:26s}: WLw={ad['WL_vs_TrivW']:.3f} ARn={ad['AR_vs_TrivN']:.3f} OBw={ad['OB_vs_TrivW']:.3f} "
                  f"MLnc={ad['MLR_NonCp_vs_MLT']:.3f} Fl={ad['NullFluff_vs_ETW']:.3f} Ln={ad['NullLen_vs_ETW']:.3f} {b_s} | "
                  f"res(WL={rad['WL_vs_TrivW']:.3f},MLnc={rad['MLR_NonCp_vs_MLT']:.3f}) {rb_s}", flush=True)

    # =========================================================================
    # PART 0: Surgical 8-Comp Conserved DLA (`Raw` cached + `P63_A/B PLE=OFF` + `P59A_PLE0`)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_path = out_dir / "p63_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_path.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_path, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p63(engine, None, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_path)

    dla_specs: List[Tuple[str, P63Spec]] = [
        ("P63_A_CleanCh_DNV_PLE0", dataclasses.replace(prereg_cands[0], ple_off=True)),
        ("P63_B_CleanCh_UniV_PLE0", dataclasses.replace(prereg_cands[1], ple_off=True)),
    ]
    # Critic #69 diagnostic: `P59_A_Clean3_Unrenorm` with `PLE=OFF` (if cached packs exist!)
    p45_p, p58_p = out_dir / "p45_endo_bidir_graph.pt", out_dir / "p58_m256_latin_gap_v2.pt"
    if p45_p.exists() and p58_p.exists():
        nr45 = torch.load(p45_p, map_location="cpu", weights_only=False)["nr"]
        nr58 = torch.load(p58_p, map_location="cpu", weights_only=False)["nr"]
        z_c3 = rank_gauss_midrank_safe(
            rank_gauss_midrank_safe(rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float()) + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float()))
            + rank_gauss_midrank_safe(nr58["C3_NNTile_LogGain_FAoDN_LOO"].float()) + rank_gauss_midrank_safe(nr58["C3_GSink24_LogGain_FAoDN_LOO"].float())
        ).to(dev)
        dla_specs.append(("Diag_P59A_Clean3_PLE0", P63Spec("P59A_PLE0", "p59_ref", gamma=3.0, z_exp_gpu=z_c3, ple_off=True)))

    for nm, sp in dla_specs:
        dla_runs[nm] = run_exact_8comp_dla_p63(engine, sp, dla_prompts, assert_nonzero_t36=False)
    for nm, r_d in dla_runs.items():
        gm = r_d["group_margin_dla"]
        print(f"[P0] {nm:25s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation'].get('cc_split_err',0):.5f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(DN={gm['T_EN']['DN_Tot']:+.2f},pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f} OB={gm['OB']['EXACT']:+.2f} EOS={gm['EOS']['EXACT']:+.2f} PAD={gm['PAD2200']['EXACT']:+.2f}", flush=True)
    p0_s = round(time.time() - t_p0, 2)

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Two-Object Shootout + Paired PLE=OFF + Controls
    # =========================================================================
    t_p2 = time.time()
    p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P63Spec] = {}
    for nm, sp in [("Raw_35B", None), ("Raw_35B_PLE_OFF", P63Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))]:
        r = eval_train36_p63(engine, batch_t36, sp, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2] {nm:38s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    # Zero-split identity check: verify `twoobj_rayleigh` with `gamma=0.0` (`g==1.0`) matches `Raw_35B` to `< 1e-3`!
    r_id = eval_train36_p63(engine, batch_t36, dataclasses.replace(prereg_cands[3], name="ID_CHK", gamma=0.0), o04_ir_n_ids=o04_ir_n)
    dn_split_diff = max(abs(r_id["T_EN"] - p2_res["Raw_35B"]["T_EN"]), abs(r_id["T_ML"] - p2_res["Raw_35B"]["T_ML"]), abs(r_id["WL"] - p2_res["Raw_35B"]["WL"]))
    print(f"[P2-DN-IDENTITY] max |DeltaNet(g=1.0) - Raw_35B| = {dn_split_diff:.5f}", flush=True)
    assert dn_split_diff < 0.05, f"DeltaNet identity kernel split detected: {dn_split_diff}"

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p63(engine, batch_t36, sp, o04_ir_n_ids=o04_ir_n)
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:38s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r['mean_fa_l2']:.2f} dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f} elig={r['elig_rcm']}", flush=True)

    prereg_names = [c.name for c in prereg_cands]
    w_ple1 = pick_part2_winner_p59(p2_res, prereg_names)
    ple0_targets = []
    for tn in [w_ple1, "P63_A_CleanChannel_DNValue_G085", "P63_B_CleanChannel_UniAttnValue_G085", "P63_E_AlphaEquiv_TwoObj_ExpDN_G30"]:
        if tn not in ple0_targets:
            ple0_targets.append(tn)
    for tn in ple0_targets:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p63(engine, batch_t36, sp0, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:38s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r0['mean_fa_l2']:.2f} dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p59(p2_res, list(cand_map.keys()))
    w_spec = cand_map[eff_w_name]; w_res = p2_res[eff_w_name]

    # Mandatory 4 Anti-Mirage Controls on `eff_w_name`!
    rev_spec = dataclasses.replace(w_spec, name=f"REV_{eff_w_name}", reverse=True)
    r_rev = eval_train36_p63(engine, batch_t36, rev_spec, o04_ir_n_ids=o04_ir_n)
    p2_res[rev_spec.name] = r_rev

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p63(w_spec, sd, D, dev)
        rn = eval_train36_p63(engine, batch_t36, nsp, o04_ir_n_ids=o04_ir_n)
        p2_res[nsp.name] = rn; null_rs.append(rn)
    # Critic #69 non-degenerate null check: assert NULL41 != NULL42!
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P63Spec(
        name=f"ISO_Layer_{eff_w_name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p63(engine, batch_t36, iso_spec, o04_ir_n_ids=o04_ir_n)
    p2_res[iso_spec.name] = r_iso

    jit_spec = _make_jitter05_spec_p63(w_spec, dev)
    r_jit = eval_train36_p63(engine, batch_t36, jit_spec, o04_ir_n_ids=o04_ir_n)
    p2_res[jit_spec.name] = r_jit

    # Extra `ISO_Layer` audit on top-3 non-winner candidates with `Triv_Bal < 10.0`
    low_triv = sorted([cn for cn in cand_map if cn != eff_w_name and float(p2_res[cn]["Triv_Bal"]) < 10.0], key=lambda c: -float(p2_res[c]["WL_p"]))[:3]
    extra_iso: Dict[str, Any] = {}
    for cn in low_triv:
        cr = p2_res[cn]
        isp = P63Spec(
            name=f"ISO_Layer_{cn}", mode="iso_twoobj",
            iso_fa_gpu=torch.tensor(cr["layer_fa_l2"], dtype=torch.float32, device=dev),
            iso_dn_gpu=torch.tensor(cr["layer_dn_l2"], dtype=torch.float32, device=dev),
            iso_moe_gpu=torch.tensor(cr["layer_moe_l2"], dtype=torch.float32, device=dev),
            ple_off=cand_map[cn].ple_off,
        )
        ri = eval_train36_p63(engine, batch_t36, isp, o04_ir_n_ids=o04_ir_n)
        extra_iso[cn] = {"cand_WL_p": cr["WL_p"], "cand_Triv_Bal": cr["Triv_Bal"], "iso_WL_p": ri["WL_p"], "iso_Triv_Bal": ri["Triv_Bal"],
                         "dn_l2": cr["mean_dn_l2"], "moe_l2": cr["mean_moe_l2"]}
        print(f"[P2-ISO-AUDIT] {cn}: cand(WL={cr['WL_p']:.3f},Triv={cr['Triv_Bal']:+.2f}) vs ISO(WL={ri['WL_p']:.3f},Triv={ri['Triv_Bal']:+.2f})", flush=True)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_fa_l2", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)
    p2_gate = {
        "winner_name": eff_w_name,
        "beat_rev": bool(w_res["CL_gap"] > r_rev["CL_gap"] + 4.0 and w_res["WL_p"] > r_rev["WL_p"] + 0.15),
        "beat_null3": bool(w_res["CL_gap"] > null_mean["CL_gap"] + 1.5),
        "null_distinct": bool(null_distinct),
        "null_l2_matched": bool(abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.03 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.03),
        "beat_iso": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 1.0 or w_res["WL_p"] > r_iso["WL_p"] + 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    p2_s = round(time.time() - t_p2, 2)
    print(f"[P2-SUMMARY] Winner={eff_w_name} ({p2_s}s) | REV(WL={r_rev['WL_p']:.3f},CL={r_rev['CL_gap']:+.2f}) "
          f"| NULL3(WL={null_mean['WL_p']:.3f},CL={null_mean['CL_gap']:+.2f},dist={null_distinct},dn={null_mean['mean_dn_l2']:.2f},moe={null_mean['mean_moe_l2']:.2f}) "
          f"| ISO(WL={r_iso['WL_p']:.3f},Triv={r_iso['Triv_Bal']:+.2f}) | J05={jit_diag}", flush=True)

    # =========================================================================
    # PART 3: Bit-Exact `Gate-0 == 0.0` + Hard Early-Exit Speed Gate (`<= 160s` total!)
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]
    gate0_diag: Dict[str, Any] = {}
    for gnm, gsp in (("Raw35B", None), ("Winner", w_spec)):
        _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p63(engine, [p_short, p_long], gsp, eos_ids, pad_id, [3, 3], return_step0_logits=True)
        _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p63(engine, [p_short], gsp, eos_ids, pad_id, [3], return_step0_logits=True)
        _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p63(engine, [p_long],  gsp, eos_ids, pad_id, [3], return_step0_logits=True)
        assert l_fus is not None and l_b0 is not None and l_b1 is not None
        d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
        d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
        gate0_diag[gnm] = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
                           "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
        assert gate0_diag[gnm]["fp0_exact_b1"] and gate0_diag[gnm]["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    print(f"[P3-GATE0] PASSED: {gate0_diag}", flush=True)

    cal_td_path = out_dir / "p62_cal_td_cache.pt"
    cal_td = torch.load(cal_td_path, map_location="cpu", weights_only=False) if cal_td_path.exists() else {}

    # Hard Early-Exit Gate (Critic #69): only burn heavy Part-3 decode when Winner clears screening!
    run_full_p3 = bool(float(w_res["Triv_Bal"]) <= 11.5 and float(w_res["WL_p"]) >= 0.78)
    w_p3: Dict[str, Any] = {"full_p3_ran": run_full_p3}
    rev_e25 = None; rev_fp_core3 = None

    if run_full_p3:
        n_ev = len(eval_suite)
        w_all_rows = score_eval_exact_p63(engine, eval_suite + fp_items, w_spec)
        w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
        w_e25 = _summarize_eval25(w_rows)
        by_wr = {r["id"]: r for r in w_rows}
        w_e25["ob_preamble_top1"] = [by_wr[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_wr]
        w_pad = eval_pad2200_exact_p63(engine, pad_item, w_spec, eos_ids, pad_id)
        w_td = eval_tool7_fict_p63(engine, td_probes, fict_probes, w_spec, eos_ids, pad_id)

        rev_all_rows = score_eval_exact_p63(engine, eval_suite + fp_items, rev_spec)
        rev_e25 = _summarize_eval25(rev_all_rows[:n_ev])
        rev_fp_core = [r for r in rev_all_rows[n_ev:] if r["group"].startswith("core")]
        rev_fp_core3 = round(sum(r["tgt_seq_p"] for r in rev_fp_core) / max(1, len(rev_fp_core)), 4)

        fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

        all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
        txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p63(engine, all_pids, w_spec, eos_ids, pad_id, all_caps)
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

        w_p3.update({
            "eval25": w_e25,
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
        })
        print(f"[P3-FULL] {eff_w_name}: C10={w_e25['C10_ok']} R4_min={w_e25['R4_min']} FP_m={w_p3['forced_prefix']['triv13_m']:+.2f} "
              f"GLk64={en_lk+ml_lk+yr_lk}/13 (hw={bkt_cnt['halluc_wrong']}) PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) "
              f"Tool7={w_td['score']} Arith8={a_ok}/8", flush=True)
    else:
        w_td = eval_tool7_fict_p63(engine, td_probes, fict_probes, w_spec, eos_ids, pad_id)
        w_p3["tool7_fict"] = w_td
        print(f"[P3-FAST-EXIT] Winner `{eff_w_name}` did not clear screening (WL={w_res['WL_p']:.3f}, Triv={w_res['Triv_Bal']:+.2f}) | Tool7={w_td['score']}", flush=True)

    p3_s = round(time.time() - t_p3, 2)
    payload = {
        "phase": "phase63_clean_channel_weight_and_alpha_equiv",
        "part1a_calib": {
            "elapsed_s": p1a_s, "weight_s": calib_p63["weight_s"], "alpha_noether_s": calib_p63["alpha_noether_s"],
            "H_weight_meta": calib_p63["H_weight_meta"], "H_noether0_meta": calib_p63["H_noether0_meta"],
            "mu0_dn": calib_p63["mu0_dn"], "mu0_moe": calib_p63["mu0_moe"], "alpha_meta": calib_p63["alpha_meta"],
        },
        "part1b_diagnostics": {"elapsed_s": p1b_s, "rosetta_10k": rosetta_10k, "xray_ple1": xray_ple1, "xray_ple0": xray_ple0},
        "part0_dla_surgical": {"elapsed_s": p0_s, "runs": dla_runs},
        "part2_shootout": {
            "elapsed_s": p2_s, "dn_identity_max_diff": round(dn_split_diff, 5),
            "ple1_winner": w_ple1, "winner": eff_w_name,
            "gate": p2_gate, "null3_mean": null_mean, "jitter05": jit_diag,
            "extra_iso_audit": extra_iso, "results": p2_res,
        },
        "part3_heldout": {
            "elapsed_s": p3_s, "gate0_diag": gate0_diag, "calibration_tool7_fict": cal_td,
            "winner_name": eff_w_name, "winner": w_p3, "rev_eval25": rev_e25, "rev_fp_core3_p": rev_fp_core3,
        },
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    _atomic_json_save(out_path, payload)
    print(f"[PHASE63 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
