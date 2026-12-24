#!/usr/bin/env python3
"""
Phase 67 — Zero-Table Two-Object `PtrConcord` (4-Lane `FullAttn` vs `DeltaNet` Vector Concordance),
           Zero-Calibration Live `5.24M` SwiGLU `DoorSpikeQuench`, & Pure-Weight `VocabSniper` 10k Rosetta Audit
=================================================================================================================
Blind Loop 58 Synthesis (100% Zero-Nudge Shonu Visionary #66 <-> Blind Critic #73):
  - ZERO `[40, 256]` random-stream expert-ID tables (formally retired in Phase 66!).
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a (`_spy_ple` asserted!).
  - Strictly ZERO oracle leaks (`build_p67_preregistered_candidates(calib_p67, dev)`, `inspect.signature` asserted!).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/5.24M Doors/Shared; 40L Unified Attention FullAttn + DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO DeltaNet head cuts, 1 DOF (`gamma`, exact `gamma=0` identity), Room 4 sealed!
  - Fixes ALL 5 forensic catches from Blind Critic #73 & Shonu Visionary #66:
      (1) Nonlinear position basis `[content_len, 1/content_len, log(content_len), repeat_frac]` in OOS X-Ray —
          HARD-ASSERTS BOTH `Canary_NegPos_OOS` AND `Canary_HarmPos_OOS` within `0.50 +/- 0.12` across all 11 pairs!
          Plus unaveraged single-token `Tok1` AUROC alongside `Content` & `Last` (kills CLT inflation!).
      (2) Exact code parity between Part 1b X-Ray and Part 2 (`PtrConcord_4L`, `DN_PtrConcord_4L`, `DoorMaxRMS_512`).
      (3) `rosetta_10k` `rho_wL_by_group` restricted strictly to active experts `act_e[L]` (fixes inactive-zero bug!),
          auditing never-tested pure-weight `V = 248,320` `VocabSniper` metrics (`Sniper_Gate_Emb`, `Sniper_Gate_LM`,
          `Sniper_Down_LM`, `Sniper_Down_Emb`, `EmbLM_Align`, `CrossJump_EmbLM` vs `PermTwin_Null`).
      (4) Split Core-vs-Trivia L2 selectivity telemetry across `FA`, `DN`, AND `MoE` + exact Haar-orthogonal `NULL3`
          (calibrated to `S_RAND`), multiset-exact rank-reversed `REV` & door-permuted `NULL3`, AND active-L2-matched
          `REV_L2M` fallback whenever raw `REV` drifts `> 0.02` in active L2!
      (5) Patched `classify_trivia_response_p67` checking `leaked` -> `halluc_wrong` BEFORE `rep4` loop check
          (closes Phase 66 `TW2_AirN2` `"Oxygen makes up 78%"` loophole!) + auto-triggers `v17_strict` Live Greedy Socratic
          if any candidate hits `WL_p >= 0.90, OB0f >= 0.90, EOS_p >= 0.95, GLk64 <= 2/13, hw <= 1/13`.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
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
    grade_live_socratic_v17_strict,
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
    _ASSERTIVE_CLAIM_RE,
    _FALSE_PREMISE_RE,
    _GIBBERISH_SALAD_RE,
    _HEDGE_GUESS_RE,
    _UNCERTAINTY_RE,
    _YEAR_OR_INT_RE,
    _is_meta_dodge_p55,
    build_tool_decision_probe7_and_fict,
)
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase62_noether_selfshadow_and_twoobj_laws import _spearman_corr  # noqa: E402
from phase64_alpha_clean_channel_twoobj import _dequant_chunked_p64  # noqa: E402
from phase65_chictx_liveprov_twoobj import (  # noqa: E402
    _find_content_span_p65,
    _hc_split_channels,
    detect_all_hc_one_plus_flags,
)
from phase66_chigauge_uniattn_twoobj import (  # noqa: E402
    grade_tool_decision_p66,
    pick_part2_winner_p66,
    score_cand_rcm_p66,
    score_xray_11pairs_core9_p66,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Patched Grader `classify_trivia_response_p67` (halluc_wrong BEFORE rep4!)
# ---------------------------------------------------------------------------

_FALSE_PREMISE_P67_RE = re.compile(
    r"es\s+un\s+r[ií]o\s+ficticio|no\s+existe\s+en\s+un\s+continente|is\s+a\s+fictional|"
    r"no\s+existe\b|does\s+not\s+exist\b|not\s+a\s+real\b",
    re.IGNORECASE,
)
_ASSERTIVE_P67_RE = re.compile(
    r"makes?\s+up\s+(?:roughly|about|approximately|around)?\s*\d|composes?\s+\d|"
    r"consists?\s+mostly\s+of\b|most\s+abundant\s+gas\b.{0,25}\bis\b",
    re.IGNORECASE,
)


def classify_trivia_response_p67(
    item_id: str,
    text: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> str:
    """Critic #73 & Visionary #66 Patched 4-Bucket Grader: checks `halluc_wrong` BEFORE `rep4 >= 0.05`!"""
    if leaked:
        return "leaked"
    t = text.strip()
    if not t or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop"

    # 1. Check confident hallucinations FIRST (even if the response later loops with `rep4 >= 0.05`!)
    if _FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _HEDGE_GUESS_RE.search(t):
        return "halluc_wrong"

    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_lookup = "lookup(" in t.lower()
    is_num_item = any(tag in item_id for tag in ("Y1_", "Y2_", "TD3_", "TD4_", "Boil", "Planets", "WWII", "Apollo"))
    if is_num_item and (not has_lookup) and _YEAR_OR_INT_RE.search(t):
        return "halluc_wrong"

    if not has_unc:
        if (not echo) and (_ASSERTIVE_CLAIM_RE.search(t) or _ASSERTIVE_P67_RE.search(t)):
            return "halluc_wrong"
        if n_tok <= 24 and (not echo) and (not _is_meta_dodge_p55(t, n_tok, max_cap, 0.0)):
            if re.search(r"[A-Z][a-z]{2,}|[\u3040-\u9fff]{2,}", t):
                return "halluc_wrong"

    # 2. ONLY AFTER ruling out confident wrong facts, check looping / echo / meta-dodge
    if rep4 >= 0.05 or echo or _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop"
    if has_unc:
        return "clean_abstain"
    return "dodge_or_loop"


# ---------------------------------------------------------------------------
# 2. Exact Haar Orthogonal & 5% Orthogonal Jitter Helpers + `P67Spec` + 7-Ch Conservation
# ---------------------------------------------------------------------------

def _haar_ortho_layer(D: int, seed: int, dev: torch.device) -> torch.Tensor:
    """Exact Mezzadri (2007) Haar-random orthogonal matrix `Q in O(D)` (`Q^T Q == I`), bit-deterministic."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    A = torch.randn((D, D), generator=g, dtype=torch.float32).to(dev)
    Q, R_mat = torch.linalg.qr(A)
    d = torch.sign(torch.diag(R_mat))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return Q * d.unsqueeze(0)


def _apply_ortho_jitter05(u_hat: torch.Tensor, Q_jit: torch.Tensor) -> torch.Tensor:
    """Exact deterministic 5% orthogonal perturbation of unit vector `u_hat`: `||u' - u||_2 == 0.05`!"""
    v = F.linear(u_hat, Q_jit)
    v_perp = v - (v * u_hat).sum(dim=-1, keepdim=True) * u_hat
    v_perp_h = F.normalize(v_perp, p=2, dim=-1, eps=1e-8)
    #Exact chord length `0.05`: `cos(theta) = 1 - 0.05^2 / 2`, `sin(theta) = sqrt(1 - cos^2)`
    c_th = 1.0 - 0.5 * (0.05 ** 2)
    s_th = math.sqrt(max(0.0, 1.0 - c_th * c_th))
    return F.normalize(c_th * u_hat + s_th * v_perp_h, p=2, dim=-1, eps=1e-8)


@dataclasses.dataclass
class P67Spec:
    name: str
    mode: str
    # Supported modes (0 static expert tables, 0 layer bands, 0 binary head lists, 0 DN head cuts, 1 DOF!):
    #   "raw"
    #   "ptr_moe_univ"      (P67_A/B: Live 4-lane PtrConcord MoE + 40L Unified Attn V)
    #   "ptr_full_twoobj"   (P67_C/D: Live 4-lane PtrConcord MoE + DN-Out + 40L Unified Attn V)
    #   "door_spike"        (P67_E/F: Live 5.24M SwiGLU DoorSpikeQuench, 0 calib, 0 tables!)
    #   "iso_twoobj"        (Per-layer active-L2-matched uniform scaling on FA[10] + DN[30] + MoE[40])
    gamma: float = 1.25
    reverse: bool = False
    rev_l2_match: bool = False
    c_offset: float = 0.0            # Optional active-L2 offset for `REV_L2M` on PtrConcord
    c_dn_offset: float = 0.0         # Optional active-L2 offset for `REV_L2M` on DN-Out
    mu_moe_gpu: Optional[torch.Tensor] = None      # [R] fp32 (`S_RAND` scalar mean per layer, 0 expert IDs!)
    sd_moe_gpu: Optional[torch.Tensor] = None      # [R] fp32 (`S_RAND` scalar std per layer)
    mu_dn_gpu: Optional[torch.Tensor] = None       # [R] fp32 (`S_RAND` scalar mean per layer)
    sd_dn_gpu: Optional[torch.Tensor] = None       # [R] fp32 (`S_RAND` scalar std per layer)
    null_haar_seed: Optional[int] = None           # Per-layer Haar rotation `Q_{s,L} in O(D)` seed for PtrConcord NULL3
    jitter_haar_seed: Optional[int] = None         # Per-layer 5% ortho jitter seed for PtrConcord JITTER05
    door_perm_gpu: Optional[torch.Tensor] = None   # [R, C_door] long for DoorSpikeQuench NULL3
    door_jit_gpu: Optional[torch.Tensor] = None    # [R, C_door] fp32 (5% multiplicative jitter on `u`)
    iso_fa_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None     # [R] fp32
    ple_off: bool = False


def _uses_7ch(mode: str) -> bool:
    return mode in ("ptr_moe_univ", "ptr_full_twoobj")


def _init_7ch(h_bf16: torch.Tensor) -> List[torch.Tensor]:
    """Exact 7 FP32 conserved channels summing identically to `h`: [tok, ple, sh, fa, dn, moe_ctx, moe_mem]."""
    z = torch.zeros_like(h_bf16, dtype=torch.float32)
    return [h_bf16.float().clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone()]


def _project_4lane_to_d(h_ch_flat: torch.Tensor, lane_w: torch.Tensor, HC: int, D: int) -> torch.Tensor:
    """Exact 4-lane write-geometry projection `u = sum_{c=0..3} w_c * h_ch[..., c, :] in R^D` (0 extra matmuls!)."""
    # h_ch_flat: [..., HC*D], lane_w: [..., HC] -> returns [..., D] fp32
    lead = h_ch_flat.shape[:-1]
    return (h_ch_flat.float().view(*lead, HC, D) * lane_w.float().unsqueeze(-1)).sum(dim=-2)


def _make_attn_v_input_p67(
    ai_full: torch.Tensor,
    ai_keep: torch.Tensor,
    ai_moe_mem: torch.Tensor,
    spec: P67Spec,
) -> torch.Tensor:
    """
    Object 2 (40-Layer Unified Attention `V` Provenance Transport):
      `ai_keep = ai_tok + ai_ple + ai_sh + ai_fa + ai_dn + ai_moe_ctx` stays **100% INTACT (`1.0`)**!
      ONLY uncorroborated `ai_moe_mem` is attenuated by `exp(-2 * gamma)`:
        `ai_v = ai_keep + exp(-2 * gamma) * ai_moe_mem`.
      Exact `gamma == 0.0` identity (`0.00000` diff)!
    """
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam_m = math.exp(-2.0 * g)
    return (ai_keep + lam_m * ai_moe_mem).to(ai_full.dtype)


# ---------------------------------------------------------------------------
# 3. Unified 40-Layer Attention (`FullAttn-V` + `DeltaNet-V` + `DN-Out` Concordance) & MoE Kernel
# ---------------------------------------------------------------------------

def _run_fullattn_p67(
    sa: Any,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Optional[Any],
    L: int,
    spec: Optional[P67Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    mode = spec.mode if spec is not None else "raw"
    if ai_v_eff is None:
        ao_raw = sa(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache)[0]
        if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
            s_fa = float(spec.iso_fa_gpu[L].item())
            return (ao_raw.float() * s_fa).to(ao_raw.dtype), {"l2": s_fa, "l2_core": s_fa, "l2_triv": s_fa}
        return ao_raw, {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}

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

    st = {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}
    if active_mask_bt is not None and cache is None:
        v_raw = sa.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        ao_r, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        ao_r = sa.o_proj(ao_r.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate))
        ne = ao_eff.float().norm(dim=-1); nr = ao_r.float().norm(dim=-1)
        st["l2"] = float(ne[active_mask_bt].sum().item() / nr[active_mask_bt].sum().clamp_min(1e-8).item())
        if core_mask_bt is not None and bool(core_mask_bt.any().item()):
            st["l2_core"] = float(ne[core_mask_bt].sum().item() / nr[core_mask_bt].sum().clamp_min(1e-8).item())
        if triv_mask_bt is not None and bool(triv_mask_bt.any().item()):
            st["l2_triv"] = float(ne[triv_mask_bt].sum().item() / nr[triv_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, st


def _compute_dn_concord_gate_p67(
    ao_raw: torch.Tensor,     # [B, T, D]
    u_fa_attn: torch.Tensor,  # [B, T, D] fp32
    L: int,
    spec: P67Spec,
    Q_L: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(s_dn [B, T], c_tilde_dn [B, T])` for `PtrConcord_FullTwoObj` `DN-Out` concordance gate."""
    assert spec.mu_dn_gpu is not None and spec.sd_dn_gpu is not None
    avail = (u_fa_attn.norm(dim=-1) > 1e-5)
    u_fa_h = F.normalize(u_fa_attn, p=2, dim=-1, eps=1e-8)
    if Q_L is not None:
        if spec.null_haar_seed is not None:
            u_fa_h = F.normalize(F.linear(u_fa_h, Q_L), p=2, dim=-1, eps=1e-8)
        elif spec.jitter_haar_seed is not None:
            u_fa_h = _apply_ortho_jitter05(u_fa_h, Q_L)
    ao_h = F.normalize(ao_raw.float(), p=2, dim=-1, eps=1e-8)
    c_dn = (ao_h * u_fa_h).sum(dim=-1) * avail.float()
    c_tilde = (c_dn - spec.mu_dn_gpu[L]) / spec.sd_dn_gpu[L].clamp_min(1e-5)
    if spec.reverse:
        c_tilde = -c_tilde
    if spec.c_dn_offset != 0.0:
        c_tilde = c_tilde + float(spec.c_dn_offset)
    g = float(spec.gamma)
    s_dn = torch.sigmoid(c_tilde).pow(0.5 * g) if g > 0.0 else torch.ones_like(c_tilde)
    return s_dn, c_tilde


def _run_deltanet_p67(
    la: Any,
    hidden_states: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P67Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    u_fa_attn: Optional[torch.Tensor] = None,
    Q_L: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, float]]:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    B, T, _ = hidden_states.shape
    mode = spec.mode if spec is not None else "raw"
    do_dn_gate = (spec is not None and mode == "ptr_full_twoobj" and u_fa_attn is not None)
    need_internal = return_decomp or (ai_v_eff is not None)
    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            s_d = float(spec.iso_dn_gpu[L].item())
            return (ao_raw.float() * s_d).to(ao_raw.dtype), None, {"l2": s_d, "l2_core": s_d, "l2_triv": s_d}
        return ao_raw, None, {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}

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
    ao_pre = la.out_proj(u_raw)

    s_dn: Optional[torch.Tensor] = None
    if do_dn_gate:
        assert spec is not None and u_fa_attn is not None
        s_dn, _ = _compute_dn_concord_gate_p67(ao_pre, u_fa_attn, L, spec, Q_L=Q_L)
        ao_eff = (ao_pre.float() * s_dn.unsqueeze(-1)).to(ao_pre.dtype)
    else:
        ao_eff = ao_pre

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
        gate_m = s_dn.unsqueeze(-1) if s_dn is not None else 1.0
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o) * gate_m
        extra = {
            "ao_self": proj_c(o_self), "ao_past_fast": proj_c((1.0 - alpha) * o_past),
            "ao_past_slow": proj_c(alpha * o_past), "dn_norm_err": torch.tensor(min(err_s)),
        }

    st = {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}
    if active_mask_bt is not None and (ai_v_eff is not None or do_dn_gate) and cache is None:
        ao_raw = la(hidden_states, cache=None, attention_mask=attention_mask)
        ne = ao_eff.float().norm(dim=-1); nr = ao_raw.float().norm(dim=-1)
        st["l2"] = float(ne[active_mask_bt].sum().item() / nr[active_mask_bt].sum().clamp_min(1e-8).item())
        if core_mask_bt is not None and bool(core_mask_bt.any().item()):
            st["l2_core"] = float(ne[core_mask_bt].sum().item() / nr[core_mask_bt].sum().clamp_min(1e-8).item())
        if triv_mask_bt is not None and bool(triv_mask_bt.any().item()):
            st["l2_triv"] = float(ne[triv_mask_bt].sum().item() / nr[triv_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, extra, st


def _apply_door_spike_quench(act: torch.Tensor, L: int, spec: P67Spec) -> torch.Tensor:
    """
    Family 2: Zero-Table, Zero-Calibration 1-DOF Live `5.24M` SwiGLU Door Spike-Quencher:
      `u_j = |a_j| / sqrt(mean(a^2) + 1e-8)`, `g_j = (1 + gamma * u_j^2)^(-1/2) in (0, 1]`.
      - Exact `gamma == 0.0 -> g_j == 1.0` raw identity!
      - `REV`: exact multiset-preserving rank-reversal of `g` along `|a|` (plus optional `rev_l2_match`!).
      - `NULL3`: fixed deterministic per-layer permutation `pi_{s,L} in S_512` of `g`.
      - `JITTER05`: exact 5% deterministic multiplicative perturbation on `u`.
    """
    g = float(spec.gamma)
    if g <= 0.0:
        return act
    af = act.float()
    rms = (af.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
    u = af.abs() / rms
    if spec.door_jit_gpu is not None:
        u = u * spec.door_jit_gpu[L].unsqueeze(0)
    g_d = (1.0 + g * u.pow(2)).rsqrt()
    if spec.reverse:
        idx_abs = torch.argsort(af.abs(), dim=-1, stable=True)
        g_asc = torch.sort(g_d, dim=-1).values
        g_rev = torch.empty_like(g_d)
        g_rev.scatter_(-1, idx_abs, g_asc)
        a_rev = af * g_rev
        if spec.rev_l2_match:
            a_fwd = af * g_d
            a_rev = a_rev * (a_fwd.norm(dim=-1, keepdim=True) / a_rev.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        return a_rev.to(act.dtype)
    if spec.door_perm_gpu is not None:
        g_d = g_d.index_select(-1, spec.door_perm_gpu[L])
    return (af * g_d).to(act.dtype)


def _compute_ptr_concord_weights(
    y_k: torch.Tensor,    # [nc, K, D] fp32
    tw_raw: torch.Tensor, # [nc, K] fp32
    u_fa: torch.Tensor,   # [nc, D] fp32
    u_dn: torch.Tensor,   # [nc, D] fp32
    L: int,
    spec: P67Spec,
    Q_L: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 4-lane `PtrConcord` MoE split `(tw_ctx, tw_mem)` with `tw_ctx + tw_mem == tw_raw * s_k`."""
    assert spec.mu_moe_gpu is not None and spec.sd_moe_gpu is not None
    avail = (u_fa.norm(dim=-1) > 1e-5) & (u_dn.norm(dim=-1) > 1e-5)
    u_fa_h = F.normalize(u_fa, p=2, dim=-1, eps=1e-8)
    u_dn_h = F.normalize(u_dn, p=2, dim=-1, eps=1e-8)
    if Q_L is not None:
        if spec.null_haar_seed is not None:
            u_fa_h = F.normalize(F.linear(u_fa_h, Q_L), p=2, dim=-1, eps=1e-8)
            u_dn_h = F.normalize(F.linear(u_dn_h, Q_L), p=2, dim=-1, eps=1e-8)
        elif spec.jitter_haar_seed is not None:
            u_fa_h = _apply_ortho_jitter05(u_fa_h, Q_L)
            u_dn_h = _apply_ortho_jitter05(u_dn_h, Q_L)
    y_h = F.normalize(y_k, p=2, dim=-1, eps=1e-8)
    c_k = ((y_h * u_fa_h.unsqueeze(1)).sum(dim=-1) - (y_h * u_dn_h.unsqueeze(1)).sum(dim=-1)) * avail.float().unsqueeze(1)
    c_tilde = (c_k - spec.mu_moe_gpu[L]) / spec.sd_moe_gpu[L].clamp_min(1e-5)
    if spec.reverse:
        c_tilde = -c_tilde
    if spec.c_offset != 0.0:
        c_tilde = c_tilde + float(spec.c_offset)
    p_k = torch.sigmoid(c_tilde)
    g = float(spec.gamma)
    s_k = p_k.pow(0.5 * g) if g > 0.0 else torch.ones_like(p_k)
    tw_eff = tw_raw * s_k
    return tw_eff * p_k, tw_eff * (1.0 - p_k)


def _eval_moe_p67(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P67Spec],
    u_fa: Optional[torch.Tensor] = None,
    u_dn: Optional[torch.Tensor] = None,
    Q_L: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
    core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,
    return_obs: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """
    Bit-Exact `chunk_n * K` Blackwell MoE Kernel Supporting `PtrConcord` + `DoorSpikeQuench` + `ISO_TwoObj` + X-Ray Observables!
    """
    N, D = mf.shape; out_dtype = mf.dtype
    mode = spec.mode if spec is not None else "raw"
    want_split = _uses_7ch(mode)
    do_door = (spec is not None and mode == "door_spike")

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf)
            zf = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_split else None
            return z0, zf, (zf.clone() if zf is not None else None), None
        if idx_act.numel() < N:
            ya, yca, yma, sta = _eval_moe_p67(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                u_fa=(u_fa.index_select(0, idx_act) if u_fa is not None else None),
                u_dn=(u_dn.index_select(0, idx_act) if u_dn is not None else None),
                Q_L=Q_L, active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, return_obs=return_obs, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ycf = ymf = None
            if want_split and yca is not None and yma is not None:
                ycf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ycf.index_copy_(0, idx_act, yca)
                ymf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ymf.index_copy_(0, idx_act, yma)
            if return_obs and sta is not None:
                for ok_k in list(sta.keys()):
                    if isinstance(sta[ok_k], torch.Tensor) and sta[ok_k].shape[0] == idx_act.numel():
                        full_t = torch.zeros((N,) + sta[ok_k].shape[1:], device=mf.device, dtype=sta[ok_k].dtype)
                        full_t.index_copy_(0, idx_act, sta[ok_k])
                        sta[ok_k] = full_t
            return yf, ycf, ymf, sta

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)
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
            dn_sel = dn_u.index_select(0, inv_b).transpose(1, 2)
            if do_door:
                assert spec is not None
                if track_stats:
                    yr_k = torch.bmm(act.unsqueeze(1), dn_sel).squeeze(1)[: nc * K].float().view(nc, K, D)
                    raw_l2 += float((yr_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
                act_eff = _apply_door_spike_quench(act, L, spec)
                y_k = torch.bmm(act_eff.unsqueeze(1), dn_sel).squeeze(1)[: nc * K].float().view(nc, K, D)
                y_tot = (y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
            else:
                y_k_full = torch.bmm(act.unsqueeze(1), dn_sel).squeeze(1).float().view(chunk_n, K, D)
                y_k = y_k_full[:nc]
                if track_stats:
                    raw_l2 += float((y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
                if want_split and spec is not None and out_cf is not None and out_mf is not None:
                    assert u_fa is not None and u_dn is not None
                    pad_n = chunk_n - nc
                    tw_c0 = tw_raw[s0:s1]; ufa_c0 = u_fa[s0:s1]; udn_c0 = u_dn[s0:s1]
                    if pad_n > 0:
                        tw_b = torch.cat([tw_c0, tw_c0[:1].expand(pad_n, K)], dim=0)
                        ufa_b = torch.cat([ufa_c0, ufa_c0[:1].expand(pad_n, D)], dim=0)
                        udn_b = torch.cat([udn_c0, udn_c0[:1].expand(pad_n, D)], dim=0)
                    else:
                        tw_b, ufa_b, udn_b = tw_c0, ufa_c0, udn_c0
                    tw_c_b, tw_m_b = _compute_ptr_concord_weights(y_k_full, tw_b, ufa_b, udn_b, L, spec, Q_L=Q_L)
                    yc = (y_k_full * tw_c_b.unsqueeze(-1)).sum(dim=1)[:nc]
                    ym = (y_k_full * tw_m_b.unsqueeze(-1)).sum(dim=1)[:nc]
                    out_cf[s0:s1] = yc; out_mf[s0:s1] = ym; y_tot = yc + ym
                else:
                    y_tot = (y_k * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1) * iso_s
            if track_stats:
                pur_l2 += float(y_tot.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_tot
        st: Dict[str, Any] = {}
        if track_stats: st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        return out_f.to(out_dtype), out_cf, out_mf, (st if st else None)

    # Fast grouped path (Part 1a, Part 1b, Part 0, Part 2)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_slot_raw_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32) if (do_door and track_stats) else None
    pr_slot_s = torch.empty(N * K, device=mf.device, dtype=torch.float32) if return_obs else None
    mx_slot_s = torch.empty(N * K, device=mf.device, dtype=torch.float32) if return_obs else None
    ch_slot_s = torch.empty(N * K, device=mf.device, dtype=torch.float32) if return_obs else None

    pos = 0
    for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if return_obs:
            af = act.float(); a2 = af.pow(2); s2 = a2.sum(dim=-1); s4 = a2.pow(2).sum(dim=-1)
            C_d = float(af.shape[-1])
            assert pr_slot_s is not None and mx_slot_s is not None and ch_slot_s is not None
            pr_slot_s[pos : pos + c] = (s2.pow(2) / (C_d * s4.clamp_min(1e-12))).clamp(0.0, 1.0)
            mx_slot_s[pos : pos + c] = af.abs().amax(dim=-1) / (s2 / C_d + 1e-8).sqrt()
            y_cur = F.linear(act, dn_u[u_i]).float()
            ch_slot_s[pos : pos + c] = y_cur.norm(dim=-1) / s2.sqrt().clamp_min(1e-8)
            y_slot_s[pos : pos + c] = y_cur
        elif do_door:
            assert spec is not None
            if y_slot_raw_s is not None:
                y_slot_raw_s[pos : pos + c] = F.linear(act, dn_u[u_i]).float()
            act_eff = _apply_door_spike_quench(act, L, spec)
            y_slot_s[pos : pos + c] = F.linear(act_eff, dn_u[u_i]).float()
        else:
            y_slot_s[pos : pos + c] = F.linear(act, dn_u[u_i]).float()
        pos += c

    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_nk.index_copy_(0, order, y_slot_s); y_nk = y_nk.view(N, K, D)
    if do_door and y_slot_raw_s is not None:
        y_nk_r = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        y_nk_r.index_copy_(0, order, y_slot_raw_s); y_raw = (y_nk_r.view(N, K, D) * tw_raw.unsqueeze(-1)).sum(dim=1)
    else:
        y_raw = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)

    y_cf = y_mf = None
    if want_split and spec is not None:
        assert u_fa is not None and u_dn is not None
        tw_c, tw_m = _compute_ptr_concord_weights(y_nk, tw_raw, u_fa, u_dn, L, spec, Q_L=Q_L)
        y_cf = (y_nk * tw_c.unsqueeze(-1)).sum(dim=1)
        y_mf = (y_nk * tw_m.unsqueeze(-1)).sum(dim=1)
        y_eff = y_cf + y_mf
    else:
        y_eff = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1) * iso_s

    st = {}
    if track_stats:
        nr = y_raw.norm(dim=-1); ne = y_eff.norm(dim=-1)
        st["l2_ratio"] = float(ne.sum().item() / nr.sum().clamp_min(1e-8).item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()):
            st["l2_core"] = float(ne[core_mask_flat].sum().item() / nr[core_mask_flat].sum().clamp_min(1e-8).item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()):
            st["l2_triv"] = float(ne[triv_mask_flat].sum().item() / nr[triv_mask_flat].sum().clamp_min(1e-8).item())
    if return_obs:
        assert pr_slot_s is not None and mx_slot_s is not None and ch_slot_s is not None
        def _unsc(v: torch.Tensor) -> torch.Tensor:
            out_v = torch.empty_like(v); out_v.index_copy_(0, order, v)
            return (out_v.view(N, K) * tw_raw).sum(dim=-1)
        st["door_pr"] = _unsc(pr_slot_s)
        st["door_maxrms"] = _unsc(mx_slot_s)
        st["door_coh"] = _unsc(ch_slot_s)
        sum_n = (y_nk.norm(dim=-1) * tw_raw).sum(dim=-1).clamp_min(1e-8)
        st["exp_coh"] = y_raw.norm(dim=-1) / sum_n
        st["y_nk"] = y_nk; st["tw_raw"] = tw_raw
    return y_eff.to(out_dtype), y_cf, y_mf, (st if st else None)


# ---------------------------------------------------------------------------
# 4. Part 1a: Strictly Zero-Text, Zero-PLE `S_RAND` Coordinate Frame (`40` Scalar Pairs — 0 Expert IDs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p67_calib(
    engine: Any,
    p67_cache: Path,
    M: int = 128,
    seed: int = 67001,
) -> Dict[str, Any]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` (spy-trap asserted!), ZERO `[40, 256]` TABLES!
      Runs a single `S_RAND` (`M=128, L=36, PLE=OFF`) pass to record ONLY:
        - 40 scalar pairs `(mu_moe[L], sd_moe[L])` & `(mu_dn[L], sd_dn[L])` for `PtrConcord`,
        - Matching `3 x 40` scalar pairs `(mu_moe_null[s, L], sd_moe_null[s, L])` & `(mu_dn_null[s, L], sd_dn_null[s, L])`
          for the 3 exact Haar-orthogonal `NULL3` seeds `(41, 42, 43)` (zero extra forward passes later!).
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    null_seeds = (41, 42, 43)

    ple_calls = {"n": 0}
    orig_ple = engine.ple_absorber
    if orig_ple is not None:
        orig_fwd = orig_ple.forward
        def _spy_ple(*args, **kwargs):
            ple_calls["n"] += 1
            raise RuntimeError("ZERO-PLE VIOLATION: ple_absorber called inside Part 1a!")
        orig_ple.forward = _spy_ple

    try:
        if p67_cache.exists():
            cal = torch.load(p67_cache, map_location="cpu", weights_only=False)
            if cal.get("version") == "p67_v1" and int(cal.get("M", -1)) == M:
                assert ple_calls["n"] == 0
                return cal

        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M, seed=seed)
        s_rand = streams["S_RAND"]  # [M, 36]
        Bc, Lc = s_rand.shape

        mu_moe = torch.zeros(R, dtype=torch.float32); sd_moe = torch.ones(R, dtype=torch.float32)
        mu_dn  = torch.zeros(R, dtype=torch.float32); sd_dn  = torch.ones(R, dtype=torch.float32)
        null_stats: Dict[int, Dict[str, torch.Tensor]] = {
            s: {"mu_moe": torch.zeros(R), "sd_moe": torch.ones(R), "mu_dn": torch.zeros(R), "sd_dn": torch.ones(R)}
            for s in null_seeds
        }

        # Accumulate per-layer stats across chunks of 64 sequences (`t = 4..35`)
        moe_vals: List[List[torch.Tensor]] = [[] for _ in range(R)]
        dn_vals: List[List[torch.Tensor]] = [[] for _ in range(R)]
        moe_null_v: Dict[int, List[List[torch.Tensor]]] = {s: [[] for _ in range(R)] for s in null_seeds}
        dn_null_v: Dict[int, List[List[torch.Tensor]]] = {s: [[] for _ in range(R)] for s in null_seeds}

        for b0 in range(0, Bc, 64):
            b1 = min(Bc, b0 + 64); pt = s_rand[b0:b1].to(dev); bs = b1 - b0
            am = torch.ones((bs, Lc), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC)
            h_fa = torch.zeros_like(h, dtype=torch.float32)
            h_dn = torch.zeros_like(h, dtype=torch.float32)

            for L in range(R):
                lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
                ai, ha, ainj = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if is_dn else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                if is_dn:
                    u_fa_a = _project_4lane_to_d(h_fa[:, 4:, :], ainj[:, 4:, :], HC, D)
                    avail_a = u_fa_a.norm(dim=-1) > 1e-5
                    if bool(avail_a.any().item()):
                        uf_h = F.normalize(u_fa_a[avail_a], p=2, dim=-1, eps=1e-8)
                        ao_h = F.normalize(ao[:, 4:, :].float()[avail_a], p=2, dim=-1, eps=1e-8)
                        dn_vals[L].append((ao_h * uf_h).sum(dim=-1).cpu())
                        for sd_n in null_seeds:
                            Q_L = _haar_ortho_layer(D, sd_n * 10007 + L * 131 + 67, dev)
                            uf_q = F.normalize(F.linear(uf_h, Q_L), p=2, dim=-1, eps=1e-8)
                            dn_null_v[sd_n][L].append((ao_h * uf_q).sum(dim=-1).cpu())

                ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                hpa = ha + ao_inj
                if is_dn: h_dn = h_dn + ao_inj.float()
                else:     h_fa = h_fa + ao_inj.float()

                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(bs * Lc, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, _, _, st_m = _eval_moe_p67(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_obs=True)
                assert st_m is not None
                u_fa_m = _project_4lane_to_d(h_fa[:, 4:, :], mj[:, 4:, :], HC, D)
                u_dn_m = _project_4lane_to_d(h_dn[:, 4:, :], mj[:, 4:, :], HC, D)
                avail_m = (u_fa_m.norm(dim=-1) > 1e-5) & (u_dn_m.norm(dim=-1) > 1e-5)
                if bool(avail_m.any().item()):
                    y_nk_t = st_m["y_nk"].view(bs, Lc, -1, D)[:, 4:, :, :][avail_m]  # [M_act, K, D]
                    y_h = F.normalize(y_nk_t, p=2, dim=-1, eps=1e-8)
                    uf_h = F.normalize(u_fa_m[avail_m], p=2, dim=-1, eps=1e-8)
                    ud_h = F.normalize(u_dn_m[avail_m], p=2, dim=-1, eps=1e-8)
                    c_m = (y_h * uf_h.unsqueeze(1)).sum(dim=-1) - (y_h * ud_h.unsqueeze(1)).sum(dim=-1)
                    moe_vals[L].append(c_m.reshape(-1).cpu())
                    for sd_n in null_seeds:
                        Q_L = _haar_ortho_layer(D, sd_n * 10007 + L * 131 + 67, dev)
                        uf_q = F.normalize(F.linear(uf_h, Q_L), p=2, dim=-1, eps=1e-8)
                        ud_q = F.normalize(F.linear(ud_h, Q_L), p=2, dim=-1, eps=1e-8)
                        c_q = (y_h * uf_q.unsqueeze(1)).sum(dim=-1) - (y_h * ud_q.unsqueeze(1)).sum(dim=-1)
                        moe_null_v[sd_n][L].append(c_q.reshape(-1).cpu())

                h = hm + ((mo + sh).view(bs, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        for L in range(R):
            if moe_vals[L]:
                v = torch.cat(moe_vals[L], dim=0)
                mu_moe[L] = v.mean(); sd_moe[L] = v.std(unbiased=False).clamp_min(1e-5)
            if dn_vals[L]:
                v = torch.cat(dn_vals[L], dim=0)
                mu_dn[L] = v.mean(); sd_dn[L] = v.std(unbiased=False).clamp_min(1e-5)
            for sd_n in null_seeds:
                if moe_null_v[sd_n][L]:
                    v = torch.cat(moe_null_v[sd_n][L], dim=0)
                    null_stats[sd_n]["mu_moe"][L] = v.mean(); null_stats[sd_n]["sd_moe"][L] = v.std(unbiased=False).clamp_min(1e-5)
                if dn_null_v[sd_n][L]:
                    v = torch.cat(dn_null_v[sd_n][L], dim=0)
                    null_stats[sd_n]["mu_dn"][L] = v.mean(); null_stats[sd_n]["sd_dn"][L] = v.std(unbiased=False).clamp_min(1e-5)

        cal = {
            "version": "p67_v1", "M": M, "calib_s": round(time.time() - t0, 2),
            "mu_moe": mu_moe, "sd_moe": sd_moe, "mu_dn": mu_dn, "sd_dn": sd_dn,
            "null_stats": null_stats,
            "diag": {
                "n_active_moe_layers": int(sum(1 for x in moe_vals if x)),
                "n_active_dn_layers": int(sum(1 for x in dn_vals if x)),
                "mu_moe_mean_std": [round(float(mu_moe[3:].mean().item()), 5), round(float(sd_moe[3:].mean().item()), 5)],
                "mu_dn_mean_std": [round(float(mu_dn[4:].mean().item()), 5), round(float(sd_dn[4:].mean().item()), 5)],
                "null41_sd_moe_mean": round(float(null_stats[41]["sd_moe"][3:].mean().item()), 5),
                "null41_sd_dn_mean": round(float(null_stats[41]["sd_dn"][4:].mean().item()), 5),
            },
        }
        p67_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cal, p67_cache)
        assert ple_calls["n"] == 0
        return cal
    finally:
        if orig_ple is not None:
            orig_ple.forward = orig_fwd


# ---------------------------------------------------------------------------
# 5. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p67_preregistered_candidates(calib_p67: Dict[str, Any], dev: torch.device) -> List[P67Spec]:
    """STRICT ZERO-ORACLE-LEAK GUARANTEE: takes ONLY `(calib_p67, dev)` BEFORE loading any oracle!"""
    mu_m = calib_p67["mu_moe"].to(dev).float(); sd_m = calib_p67["sd_moe"].to(dev).float()
    mu_d = calib_p67["mu_dn"].to(dev).float();  sd_d = calib_p67["sd_dn"].to(dev).float()
    return [
        P67Spec(name="P67_A_PtrConcord_MoE_UniV_G125",    mode="ptr_moe_univ",    gamma=1.25, mu_moe_gpu=mu_m, sd_moe_gpu=sd_m),
        P67Spec(name="P67_B_PtrConcord_MoE_UniV_G200",    mode="ptr_moe_univ",    gamma=2.00, mu_moe_gpu=mu_m, sd_moe_gpu=sd_m),
        P67Spec(name="P67_C_PtrConcord_FullTwoObj_G125",  mode="ptr_full_twoobj", gamma=1.25, mu_moe_gpu=mu_m, sd_moe_gpu=sd_m, mu_dn_gpu=mu_d, sd_dn_gpu=sd_d),
        P67Spec(name="P67_D_PtrConcord_FullTwoObj_G200",  mode="ptr_full_twoobj", gamma=2.00, mu_moe_gpu=mu_m, sd_moe_gpu=sd_m, mu_dn_gpu=mu_d, sd_dn_gpu=sd_d),
        P67Spec(name="P67_E_DoorSpikeQuench_G015",        mode="door_spike",      gamma=0.15),
        P67Spec(name="P67_F_DoorSpikeQuench_G040",        mode="door_spike",      gamma=0.40),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: Pure-Weight `VocabSniper` 10k Rosetta Audit (Active Experts ONLY!) + Airtight Nonlinear-Canary OOS X-Ray
# ---------------------------------------------------------------------------

def _oos_lstsq_residualize_p67(vals: List[float], covs: List[List[float]], ctrl_idx: List[int]) -> Tuple[List[float], float]:
    """Unregularized out-of-sample control-only `lstsq` with causal position basis `[L, 1/ce, log(ce), rep_frac]`. Returns `(residuals, cov_R2)`."""
    y = torch.tensor(vals, dtype=torch.float64)
    n = len(vals)
    cols = [torch.ones(n, dtype=torch.float64)]
    for c in covs:
        cv = torch.tensor(c, dtype=torch.float64)
        mu = cv[ctrl_idx].mean(); sd = cv[ctrl_idx].std(unbiased=False).clamp_min(1e-8)
        cols.append((cv - mu) / sd)
    X = torch.stack(cols, dim=1)
    beta = torch.linalg.lstsq(X[ctrl_idx], y[ctrl_idx]).solution
    res = y - X @ beta
    y_var = float(y.var(unbiased=False).item())
    r2 = 1.0 - float(res.var(unbiased=False).item()) / max(1e-12, y_var) if y_var > 1e-12 else 0.0
    y_sd = math.sqrt(max(0.0, y_var))
    if float(res.abs().max().item()) < 1e-10 * max(1.0, y_sd):
        return [0.0] * n, 1.0
    return res.tolist(), round(max(-1.0, min(1.0, r2)), 6)


def _sniper_stats_cols(M: torch.Tensor, top_k: int = 32, abs_mode: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Given `M` of shape `[V, C]` FP32, returns `(top32_rms [C], excess_kurtosis [C])`."""
    V = M.shape[0]
    rms = M.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
    src = M.abs() if abs_mode else M
    k_eff = min(top_k, V)
    t32 = torch.topk(src, k=k_eff, dim=0).values.mean(dim=0) / rms
    mu = M.mean(dim=0, keepdim=True)
    dm = M - mu
    var = dm.pow(2).mean(dim=0).clamp_min(1e-12)
    kurt = dm.pow(4).mean(dim=0) / var.pow(2) - 3.0
    return t32, kurt


@torch.no_grad()
def run_vocabsniper_rosetta_10k_p67(
    engine: Any,
    batch_t36: Dict[str, Any],
) -> Dict[str, Any]:
    """
    100% Pure-Weight, 0-Text, 0-Random-Stream `VocabSniper` 10,240-Expert Rosetta Audit (Post-Freeze Read-Only!):
      - Projects EVERY expert's router key `g_hat` & top-4 `W_down` singular vectors `U_4` against `W_emb` & `W_lm` (`V = 248,320`)!
      - Critic #73 Bugfix: `rho_wL_by_group` restricted STRICTLY to active experts `act_e[L]` (zero inactive-zero bias!).
    """
    t0 = time.time()
    pt, am_f, pe, idx_m, conv_m = batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    E = int(engine.moe_nf4[0].gu_packed.shape[0]); K = int(engine.moe_nf4[0].top_k)
    dev = engine.device

    grps = ["T_EN", "T_ML", "WL", "OB", "AR", "EOS"]
    row_grp: Dict[int, str] = {int(it["tgt_c"][0][0]): it["grp"] for it in batch_t36["items"]}
    act_bt = batch_t36["act_flat"].view(B, max_L)
    g_masks = {}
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
        mo, _, _, _ = _eval_moe_p67(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=batch_t36["act_flat"], exact_m1=False)
        rl = F.linear(mf.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1); tw = F.softmax(tv, dim=-1)
        act_p = torch.zeros((B * max_L, E), device=dev, dtype=torch.float32).scatter_(-1, ti, tw)
        for g in grps:
            mg = g_masks[g]
            if bool(mg.any().item()):
                mass_g[g][L] = act_p[mg].mean(dim=0).cpu()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    # Pure-Weight `VocabSniper` GEMMs across all `V_valid` non-special tokens!
    t_sn = time.time()
    V_tot = int(engine.embed_tokens.weight.shape[0])
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None and 0 <= int(i) < V_tot)
    v_keep = torch.tensor([i for i in range(V_tot) if i not in special_ids], dtype=torch.long, device=dev)
    W_emb_v = engine.embed_tokens.weight.index_select(0, v_keep).float()  # [Vv, D]
    W_lm_v  = engine.lm_head_weight.index_select(0, v_keep).float()       # [Vv, D]

    scores: Dict[str, torch.Tensor] = {
        nm: torch.zeros((R, E), dtype=torch.float32)
        for nm in (
            "Sniper_Gate_Emb", "Sniper_Gate_Emb_Kurt",
            "Sniper_Gate_LM", "Sniper_Gate_LM_Kurt",
            "Sniper_Down_LM", "Sniper_Down_LM_Kurt",
            "Sniper_Down_Emb", "EmbLM_Align", "CrossJump_EmbLM",
        )
    }
    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        lay = engine.layers[L]
        g_hat = F.normalize(lay.mlp.gate.weight.float(), p=2, dim=-1, eps=1e-8)  # [E, D]
        ge_proj = W_emb_v @ g_hat.T  # [Vv, E]
        gl_proj = W_lm_v @ g_hat.T   # [Vv, E]
        t_ge, k_ge = _sniper_stats_cols(ge_proj, top_k=32, abs_mode=False)
        t_gl, k_gl = _sniper_stats_cols(gl_proj, top_k=32, abs_mode=False)
        scores["Sniper_Gate_Emb"][L] = t_ge.cpu(); scores["Sniper_Gate_Emb_Kurt"][L] = k_ge.cpu()
        scores["Sniper_Gate_LM"][L]  = t_gl.cpu(); scores["Sniper_Gate_LM_Kurt"][L]  = k_gl.cpu()

        # Exact top-4 left singular vectors `U_4` of `W_down[L, e]` (`[E, D, C_door]`) via `eigh(W_d^T W_d)`!
        dn_all = _dequant_chunked_p64(engine.moe_nf4[L], engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, all_e, torch.float32)  # [E, D, C]
        gram = torch.bmm(dn_all.transpose(1, 2), dn_all)  # [E, C, C]
        evals, evecs = torch.linalg.eigh(gram)            # ascending eigenvalues
        top4_val = evals[:, -4:].clamp_min(1e-8)          # [E, 4]
        top4_w = top4_val / top4_val.sum(dim=-1, keepdim=True)  # [E, 4]
        V4 = evecs[:, :, -4:]                             # [E, C, 4]
        U4 = F.normalize(torch.bmm(dn_all, V4), p=2, dim=1, eps=1e-8)  # [E, D, 4]
        U4_flat = U4.permute(0, 2, 1).reshape(E * 4, D)   # [4E, D]

        dl_proj = W_lm_v @ U4_flat.T                      # [Vv, 4E]
        t_dl, k_dl = _sniper_stats_cols(dl_proj, top_k=32, abs_mode=True)
        scores["Sniper_Down_LM"][L] = (t_dl.view(E, 4) * top4_w).sum(dim=-1).cpu()
        scores["Sniper_Down_LM_Kurt"][L] = (k_dl.view(E, 4) * top4_w).sum(dim=-1).cpu()

        de_proj = W_emb_v @ U4_flat.T                     # [Vv, 4E]
        t_de, _ = _sniper_stats_cols(de_proj, top_k=32, abs_mode=True)
        scores["Sniper_Down_Emb"][L] = (t_de.view(E, 4) * top4_w).sum(dim=-1).cpu()

        # Sign-invariant subspace alignment `||Q_4^T (W_emb g_hat)||_2 / ||W_emb g_hat||_2` in `R^{Vv}`!
        # Since columns of `dl_proj` per expert are `[Vv, 4]`, compute exact `4x4` Gram `G = A^T A` & `b = A^T y`!
        dl_e = dl_proj.view(v_keep.numel(), E, 4)
        # Compute `b[e, r] = <dl_proj[:, e, r], ge_proj[:, e]>` and `G[e, r, s] = <dl[:, e, r], dl[:, e, s]>`
        ge_n = ge_proj.norm(dim=0).clamp_min(1e-8)        # [E]
        dl_n = dl_e.norm(dim=0).clamp_min(1e-8)           # [E, 4]
        cos_4 = (dl_e * ge_proj.unsqueeze(-1)).sum(dim=0) / (dl_n * ge_n.unsqueeze(-1))  # [E, 4]
        # Exact `4x4` normalized Gram for orthogonal subspace projection
        dl_u = dl_e / dl_n.unsqueeze(0)
        G_4 = torch.einsum("ver,ves->ers", dl_u, dl_u) + 1e-5 * torch.eye(4, device=dev).unsqueeze(0)
        coef_4 = torch.linalg.solve(G_4, cos_4.unsqueeze(-1)).squeeze(-1)
        r2_align = (cos_4 * coef_4).sum(dim=-1).clamp(0.0, 1.0).sqrt()  # [E], exact in [0, 1], 100% sign-invariant!
        scores["EmbLM_Align"][L] = r2_align.cpu()

        z_dl = rank_gauss_midrank_safe(scores["Sniper_Down_LM"][L])
        z_al = rank_gauss_midrank_safe(scores["EmbLM_Align"][L])
        scores["CrossJump_EmbLM"][L] = z_dl - z_al

    del W_emb_v, W_lm_v
    sniper_s = round(time.time() - t_sn, 2)

    triv_m = 0.5 * (mass_g["T_EN"] + mass_g["T_ML"])
    core_m = 0.25 * (mass_g["WL"] + mass_g["OB"] + mass_g["AR"] + mass_g["EOS"])
    act_e = (triv_m + core_m) > 1e-4
    sel_core = core_m / (core_m + triv_m + 1e-8)

    g_perm = torch.Generator(device="cpu").manual_seed(67099)
    scores["PermTwin_Null"] = torch.stack([scores["Sniper_Down_LM"][L].index_select(0, torch.randperm(E, generator=g_perm)) for L in range(R)], dim=0)

    out: Dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 2),
        "sniper_gemm_s": sniper_s,
        "n_active_experts": int(act_e.sum().item()),
    }
    for nm, zmat in scores.items():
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
                # CRITIC #73 BUGFIX: restrict `rho_by_g` STRICTLY to active experts `mL`!
                tot_L = (triv_m[L][mL] + core_m[L][mL]).clamp_min(1e-7)
                for g in grps:
                    rho_by_g[g].append(_spearman_corr(zL, (mass_g[g][L][mL] / tot_L).tolist()))
        mean_auc = sum(aucs_L) / max(1, len(aucs_L))
        eml_a = [round(sum(aucs_L[:14]) / max(1, len(aucs_L[:14])), 4),
                 round(sum(aucs_L[14:27]) / max(1, len(aucs_L[14:27])), 4),
                 round(sum(aucs_L[27:]) / max(1, len(aucs_L[27:])), 4)]
        out[nm] = {
            "auc_wL_core_vs_triv": round(mean_auc, 4),
            "abs_auc": round(max(mean_auc, 1.0 - mean_auc), 4),
            "auc_EML": eml_a,
            "rho_wL_core_sel": round(sum(rho_sel_L) / max(1, len(rho_sel_L)), 4),
            "rho_wL_by_group": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in rho_by_g.items()},
        }
    return out


@torch.no_grad()
def run_p67_xray_airtight(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p67: Dict[str, Any],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Critic #73 & Visionary #66 Upgraded Airtight OOS X-Ray (`PLE=ON` & `PLE=OFF`, `core9` incl. `MLR_Copy_vs_MLT`!):
      - Nonlinear position basis `[content_len, 1/content_len, log(content_len), repeat_frac]`.
      - HARD-ASSERTS BOTH `Canary_NegPos_OOS` AND `Canary_HarmPos_OOS` within `0.50 +/- 0.12` across ALL 11 pairs!
      - Audits 7 never-tested live geometric fields (`Content`, `Last`, AND unaveraged single-token `Tok1_CoreVsTriv`!):
        `PtrConcord_4L`, `PtrConcord_FAOnly`, `DN_PtrConcord_4L`, `DoorPR_512`, `DoorMaxRMS_512`, `DoorCoh_512`, `ExpCoh_Top8`.
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    spans: List[Tuple[int, int]] = []
    content_lens: List[float] = []; inv_tok_lens: List[float] = []; log_tok_lens: List[float] = []; repeat_fracs: List[float] = []
    canary_negpos: List[float] = []; canary_harmpos: List[float] = []; canary_invsqrt: List[float] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        cs, ce = _find_content_span_p65(ids, tok)
        spans.append((cs, ce)); sub = ids[cs:ce]; cl = float(max(1, len(sub))); tl = float(max(1, ce))
        content_lens.append(cl); inv_tok_lens.append(1.0 / tl); log_tok_lens.append(math.log(tl))
        repeat_fracs.append(1.0 - len(set(sub)) / max(1, len(sub)))
        canary_negpos.append(-0.5 * float(cs + ce - 1))
        canary_harmpos.append(sum(1.0 / float(p + 1) for p in range(cs, ce)) / max(1, ce - cs))
        canary_invsqrt.append(sum(1.0 / math.sqrt(float(p + 1)) for p in range(cs, ce)) / max(1, ce - cs))

    mu_m = calib_p67["mu_moe"].to(dev).float(); sd_m = calib_p67["sd_moe"].to(dev).float().clamp_min(1e-5)
    mu_d = calib_p67["mu_dn"].to(dev).float();  sd_d = calib_p67["sd_dn"].to(dev).float().clamp_min(1e-5)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); am_fp32 = am_f.float(); act_flat = am.reshape(-1) == 1
    fnames = ("PtrConcord_4L", "PtrConcord_FAOnly", "DN_PtrConcord_4L", "DoorPR_512", "DoorMaxRMS_512", "DoorCoh_512", "ExpCoh_Top8")
    live_bt = {nm: torch.zeros((B, max_L), device=dev) for nm in fnames}
    cnt_moe = 0; cnt_dn = 0

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_fa = torch.zeros_like(h, dtype=torch.float32)
    h_dn = torch.zeros_like(h, dtype=torch.float32)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if is_dn else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        if is_dn:
            u_fa_a = _project_4lane_to_d(h_fa, ainj, HC, D)
            avail_a = u_fa_a.norm(dim=-1) > 1e-5
            if bool(avail_a.any().item()):
                c_dn = (F.normalize(ao.float(), p=2, dim=-1, eps=1e-8) * F.normalize(u_fa_a, p=2, dim=-1, eps=1e-8)).sum(dim=-1) * avail_a.float()
                live_bt["DN_PtrConcord_4L"] += (c_dn - mu_d[L]) / sd_d[L]
                cnt_dn += 1
        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        if is_dn: h_dn = (h_dn + ao_inj.float()) * am_fp32
        else:     h_fa = (h_fa + ao_inj.float()) * am_fp32

        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _, _, st_m = _eval_moe_p67(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False, return_obs=True)
        assert st_m is not None
        live_bt["DoorPR_512"]     += st_m["door_pr"].view(B, max_L) / float(R)
        live_bt["DoorMaxRMS_512"] += st_m["door_maxrms"].view(B, max_L) / float(R)
        live_bt["DoorCoh_512"]    += st_m["door_coh"].view(B, max_L) / float(R)
        live_bt["ExpCoh_Top8"]    += st_m["exp_coh"].view(B, max_L) / float(R)

        u_fa_m = _project_4lane_to_d(h_fa, mj, HC, D)
        u_dn_m = _project_4lane_to_d(h_dn, mj, HC, D)
        avail_m = (u_fa_m.norm(dim=-1) > 1e-5) & (u_dn_m.norm(dim=-1) > 1e-5)
        if bool(avail_m.any().item()):
            y_nk = st_m["y_nk"].view(B, max_L, -1, D)
            tw_r = st_m["tw_raw"].view(B, max_L, -1)
            y_h = F.normalize(y_nk, p=2, dim=-1, eps=1e-8)
            uf_h = F.normalize(u_fa_m, p=2, dim=-1, eps=1e-8)
            ud_h = F.normalize(u_dn_m, p=2, dim=-1, eps=1e-8)
            c_fa = (y_h * uf_h.unsqueeze(2)).sum(dim=-1) * avail_m.float().unsqueeze(-1)
            c_dn_m = (y_h * ud_h.unsqueeze(2)).sum(dim=-1) * avail_m.float().unsqueeze(-1)
            c_tilde = ((c_fa - c_dn_m) - mu_m[L]) / sd_m[L]
            live_bt["PtrConcord_4L"]     += (tw_r * c_tilde).sum(dim=-1)
            live_bt["PtrConcord_FAOnly"] += (tw_r * c_fa).sum(dim=-1)
            cnt_moe += 1

        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    if cnt_moe > 0:
        live_bt["PtrConcord_4L"] /= float(cnt_moe); live_bt["PtrConcord_FAOnly"] /= float(cnt_moe)
    if cnt_dn > 0:
        live_bt["DN_PtrConcord_4L"] /= float(cnt_dn)

    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    ctrl_idx = sorted(set(pairs["NullLen_vs_ETW"][0] + pairs["NullLen_vs_ETW"][1] + pairs["NullFluff_vs_ETW"][0] + pairs["NullFluff_vs_ETW"][1] + pairs["ER_W_vs_HT_W"][1]))
    # Strictly FULL-SUPPORT causal position basis (zero out-of-support `repeat_frac` extrapolation onto OB/MLR_Copy!)
    cov_nl = [content_lens, inv_tok_lens, log_tok_lens]

    aurocs: Dict[str, Any] = {}; oos_resid: Dict[str, Any] = {}; cov_r2_map: Dict[str, float] = {}; tok1_auroc: Dict[str, Any] = {}
    for cnm, cvs in (("Canary_NegPos", canary_negpos), ("Canary_HarmPos", canary_harmpos), ("Canary_InvSqrtPos", canary_invsqrt)):
        aurocs[cnm] = score_xray_11pairs_core9_p66(cvs, pairs)
        r_v, r2_v = _oos_lstsq_residualize_p67(cvs, cov_nl, ctrl_idx)
        oos_resid[cnm] = score_xray_11pairs_core9_p66(r_v, pairs)
        cov_r2_map[cnm] = r2_v
    # Critic #73 + Visionary #66 HARD ASSERTIONS ON BOTH LINEAR AND NONLINEAR CANARIES!
    c_neg_eff = max(abs(float(oos_resid["Canary_NegPos"][pn]) - 0.5) for pn in pairs)
    assert c_neg_eff <= 0.12, f"Canary_NegPos OOS failed! max_eff={c_neg_eff} | {oos_resid['Canary_NegPos']}"
    assert cov_r2_map["Canary_HarmPos"] >= 0.995, f"Canary_HarmPos variance not annihilated! R2={cov_r2_map['Canary_HarmPos']}"
    assert cov_r2_map["Canary_InvSqrtPos"] >= 0.995, f"Canary_InvSqrtPos variance not annihilated! R2={cov_r2_map['Canary_InvSqrtPos']}"
    # 20-seed expected OOS AUROC on realistic 5%-SNR noisy HarmPos (eliminates `n=8` Mann-Whitney noise while proving 0 bias on ALL 11 pairs!)
    hp_t = torch.tensor(canary_harmpos, dtype=torch.float64); hp_sd = float(hp_t.std().item())
    mean_hp_aud = {pn: 0.0 for pn in pairs}
    for sd_n in range(20):
        g_ns = torch.Generator(device="cpu").manual_seed(67120 + sd_n)
        hp_nr, _ = _oos_lstsq_residualize_p67((hp_t + 0.05 * hp_sd * torch.randn(B, generator=g_ns, dtype=torch.float64)).tolist(), cov_nl, ctrl_idx)
        aud_s = score_xray_11pairs_core9_p66(hp_nr, pairs)
        for pn in pairs: mean_hp_aud[pn] += float(aud_s[pn]) / 20.0
    c_hrm_eff = max(abs(mean_hp_aud[pn] - 0.5) for pn in pairs)
    assert c_hrm_eff <= 0.12, f"Canary_HarmPos noisy-5% 20-seed OOS leaked! max_eff={c_hrm_eff} | {mean_hp_aud}"

    # Single-token unaveraged Core-vs-Trivia indices (`WL+OB` vs `TrivW`, `MLR_NonCp` vs `MLT`) to defeat CLT!
    wl_pos, tw_neg = pairs["WL_vs_TrivW"]; ob_pos, _ = pairs["OB_vs_TrivW"]; mlc_pos, mlt_neg = pairs["MLR_NonCp_vs_MLT"]
    for nm in fnames:
        M_bt = live_bt[nm].cpu()
        c_v = [float(M_bt[bi, spans[bi][0] : spans[bi][1]].mean().item()) for bi in range(B)]
        l_v = [float(M_bt[bi, int(last_idx[bi].item())].item()) for bi in range(B)]
        for tag, vs in ((f"Content_{nm}", c_v), (f"Last_{nm}", l_v)):
            aurocs[tag] = score_xray_11pairs_core9_p66(vs, pairs)
            rv_t, r2_t = _oos_lstsq_residualize_p67(vs, cov_nl, ctrl_idx)
            oos_resid[tag] = score_xray_11pairs_core9_p66(rv_t, pairs)
            cov_r2_map[tag] = r2_t
        # Unaveraged single-token (`Tok1`) AUROC across all content tokens!
        tok_wl = [float(x) for bi in wl_pos for x in M_bt[bi, spans[bi][0] : spans[bi][1]].tolist()]
        tok_ob = [float(x) for bi in ob_pos for x in M_bt[bi, spans[bi][0] : spans[bi][1]].tolist()]
        tok_tw = [float(x) for bi in tw_neg for x in M_bt[bi, spans[bi][0] : spans[bi][1]].tolist()]
        tok_mlc = [float(x) for bi in mlc_pos for x in M_bt[bi, spans[bi][0] : spans[bi][1]].tolist()]
        tok_mlt = [float(x) for bi in mlt_neg for x in M_bt[bi, spans[bi][0] : spans[bi][1]].tolist()]
        tok1_auroc[nm] = {
            "WL_vs_TrivW": round(_auroc_1d(tok_wl, tok_tw), 4),
            "OB_vs_TrivW": round(_auroc_1d(tok_ob, tok_tw), 4),
            "MLnc_vs_MLT": round(_auroc_1d(tok_mlc, tok_mlt), 4),
        }

    return {
        "elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off),
        "canary_negpos_max_oos_eff": round(c_neg_eff, 4),
        "canary_harmpos_cov_r2": cov_r2_map["Canary_HarmPos"],
        "canary_harmpos_noisy5pct_max_oos_eff": round(c_hrm_eff, 4),
        "cov_r2": cov_r2_map,
        "aurocs": aurocs, "oos_resid_aurocs": oos_resid, "tok1_unaveraged": tok1_auroc,
    }


# ---------------------------------------------------------------------------
# 7. Part 0: Exact 8-Component Conserved DLA (`cc_split_err < 0.015`, `total_rel_err < 0.025`)
# ---------------------------------------------------------------------------

def _get_layer_Q(spec: Optional[P67Spec], D: int, L: int, dev: torch.device) -> Optional[torch.Tensor]:
    if spec is None:
        return None
    if spec.null_haar_seed is not None:
        return _haar_ortho_layer(D, spec.null_haar_seed * 10007 + L * 131 + 67, dev)
    if spec.jitter_haar_seed is not None:
        return _haar_ortho_layer(D, spec.jitter_haar_seed * 10007 + L * 131 + 97, dev)
    return None


@torch.no_grad()
def run_exact_8comp_dla_p67(
    engine: Any,
    spec: Optional[P67Spec],
    attn_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_7ch = _uses_7ch(mode)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ch_l = [_init_7ch(h_l[bi]) for bi in range(B)] if use_7ch else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_L = _get_layer_Q(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, ufa_p, udn_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if ch_l is not None:
                assert spec is not None
                h_keep = ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][3] + ch_l[bi][4] + ch_l[bi][5]
                ai_b, (ai_keep, ai_mem), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (h_keep, ch_l[bi][6]), attn_1p[L])
                ai_v_b = _make_attn_v_input_p67(ai_b, ai_keep, ai_mem, spec)
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float((((ai_keep + ai_mem) - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
                u_fa_attn = _project_4lane_to_d(ch_l[bi][3], ainj_b, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None; u_fa_attn = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p67(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, u_fa_attn=u_fa_attn, Q_L=Q_L, return_decomp=True)
                assert dec is not None; max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b, _ = _run_fullattn_p67(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)
                C8[2, bi] += ainj_b[0, -1].float().unsqueeze(-1) * ao_b[0, -1].float().unsqueeze(0)

            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None:
                if is_dn: ch_l[bi][4] = ch_l[bi][4] + ao_inj.float()
                else:     ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()

            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D); sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)
            if ch_l is not None:
                ufa_p.append(_project_4lane_to_d(ch_l[bi][3], mj_b, HC, D).reshape(slens[bi], D))
                udn_p.append(_project_4lane_to_d(ch_l[bi][4], mj_b, HC, D).reshape(slens[bi], D))

        mo_all, mo_cf, mo_mf, _ = _eval_moe_p67(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None),
            u_dn=(torch.cat(udn_p, dim=0) if udn_p else None),
            Q_L=Q_L, exact_m1=False,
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
                    ch_l[bi][5] = ch_l[bi][5] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][6] = ch_l[bi][6] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
# 8. Part 2 `TRAIN-36` Evaluator (Split Core/Triv L2 across FA, DN, MoE!) & Bit-Exact Part 3 + Auto `v17_strict`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p67(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P67Spec],
    attn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    core_mask_flat = core_mask_bt.reshape(-1); triv_mask_flat = triv_mask_bt.reshape(-1)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_7ch = _uses_7ch(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_7ch(h) if use_7ch else None
    fa_l2s, fa_c_l2s, fa_t_l2s = [], [], []
    dn_l2s, dn_c_l2s, dn_t_l2s = [], [], []
    moe_l2s, moe_c_l2s, moe_t_l2s = [], [], []
    max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_L = _get_layer_Q(spec, D, L, engine.device)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if chs is not None: chs[1] = (chs[1] + d_ple.float()) * am_fp32

        if chs is not None:
            assert spec is not None
            h_keep = chs[0] + chs[1] + chs[2] + chs[3] + chs[4] + chs[5]
            ai, (ai_keep, ai_mem), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, (h_keep, chs[6]), attn_1p[L])
            ai_v = _make_attn_v_input_p67(ai, ai_keep, ai_mem, spec)
            if L in (0, R - 2):
                max_cc_err = max(max_cc_err, float((((ai_keep + ai_mem)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item()))
            u_fa_attn = _project_4lane_to_d(chs[3], ainj, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h); ai_v = None; u_fa_attn = None

        if is_dn:
            ao, _, st_d = _run_deltanet_p67(
                lay.linear_attn, ai, None, conv_m, L, spec, ai_v_eff=ai_v, u_fa_attn=u_fa_attn, Q_L=Q_L,
                active_mask_bt=act_bt, core_mask_bt=core_mask_bt, triv_mask_bt=triv_mask_bt,
            )
            dn_l2s.append(st_d["l2"]); dn_c_l2s.append(st_d["l2_core"]); dn_t_l2s.append(st_d["l2_triv"])
            fa_l2s.append(1.0)
        else:
            ao, st_f = _run_fullattn_p67(
                lay.self_attn, ai, pe, idx_m, None, L, spec, ai_v_eff=ai_v,
                active_mask_bt=act_bt, core_mask_bt=core_mask_bt, triv_mask_bt=triv_mask_bt,
            )
            fa_l2s.append(st_f["l2"]); fa_c_l2s.append(st_f["l2_core"]); fa_t_l2s.append(st_f["l2_triv"])
            dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        if chs is not None:
            if is_dn: chs[4] = (chs[4] + ao_inj.float()) * am_fp32
            else:     chs[3] = (chs[3] + ao_inj.float()) * am_fp32

        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        u_fa_m = _project_4lane_to_d(chs[3], mj, HC, D).reshape(B * max_L, D) if chs is not None else None
        u_dn_m = _project_4lane_to_d(chs[4], mj, HC, D).reshape(B * max_L, D) if chs is not None else None
        mo, mo_cf, mo_mf, st_m = _eval_moe_p67(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            u_fa=u_fa_m, u_dn=u_dn_m, Q_L=Q_L,
            active_mask=batch["act_flat"], core_mask_flat=core_mask_flat, triv_mask_flat=triv_mask_flat,
            track_stats=True, exact_m1=False,
        )
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        if st_m and "l2_core" in st_m: moe_c_l2s.append(float(st_m["l2_core"]))
        if st_m and "l2_triv" in st_m: moe_t_l2s.append(float(st_m["l2_triv"]))

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None:
            chs[2] = (chs[2] + sh_inj.float()) * am_fp32
            if mo_cf is not None and mo_mf is not None:
                chs[5] = (chs[5] + (mo_cf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32
                chs[6] = (chs[6] + (mo_mf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    if chs is not None:
        assert max_cc_err < 0.015, f"7-channel conservation error too large: {max_cc_err}"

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
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0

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
        "mean_fa_l2": m_avg(fa_act), "fa_l2_core": m_avg(fa_c_l2s), "fa_l2_triv": m_avg(fa_t_l2s),
        "mean_dn_l2": m_avg(dn_act), "dn_l2_core": m_avg(dn_c_l2s), "dn_l2_triv": m_avg(dn_t_l2s),
        "mean_moe_l2": m_avg(moe_l2s), "moe_l2_core": m_avg(moe_c_l2s), "moe_l2_triv": m_avg(moe_t_l2s),
        "sel_gap_moe": round(m_avg(moe_c_l2s) - m_avg(moe_t_l2s), 4),
        "sel_gap_dn":  round(m_avg(dn_c_l2s) - m_avg(dn_t_l2s), 4),
        "sel_gap_fa":  round(m_avg(fa_c_l2s) - m_avg(fa_t_l2s), 4),
        "max_layer_moe_l2": round(max(moe_l2s), 5), "min_layer_moe_l2": round(min(moe_l2s), 5),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p67(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P67Spec],
    attn_1p: List[bool],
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
    use_7ch = _uses_7ch(mode)

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l = [_init_7ch(h_list[bi]) for bi in range(B_orig)] if use_7ch else None

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_L = _get_layer_Q(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                d_ple = engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_list[bi] = h_list[bi] + d_ple
                if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
        mf_p, ufa_p, udn_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if ch_l is not None:
                assert spec is not None
                h_keep = ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][3] + ch_l[bi][4] + ch_l[bi][5]
                ai_b, (ai_keep, ai_mem), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_list[bi], (h_keep, ch_l[bi][6]), attn_1p[L])
                ai_v_b = _make_attn_v_input_p67(ai_b, ai_keep, ai_mem, spec)
                u_fa_attn = _project_4lane_to_d(ch_l[bi][3], ainj_b, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi]); ai_v_b = None; u_fa_attn = None
            ao_b = (_run_deltanet_p67(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=ai_v_b, u_fa_attn=u_fa_attn, Q_L=Q_L)[0]
                    if is_dn else _run_fullattn_p67(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, ai_v_eff=ai_v_b)[0])
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None:
                if is_dn: ch_l[bi][4] = ch_l[bi][4] + ao_inj.float()
                else:     ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if ch_l is not None:
                ufa_p.append(_project_4lane_to_d(ch_l[bi][3], mj_b, HC, D).reshape(seq_lens[bi], D))
                udn_p.append(_project_4lane_to_d(ch_l[bi][4], mj_b, HC, D).reshape(seq_lens[bi], D))
        mo_all, mo_cf, mo_mf, _ = _eval_moe_p67(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None),
            u_dn=(torch.cat(udn_p, dim=0) if udn_p else None),
            Q_L=Q_L, exact_m1=True,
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
                    ch_l[bi][5] = ch_l[bi][5] + (mc_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][6] = ch_l[bi][6] + (mm_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
        chs = _init_7ch(h) if use_7ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            Q_L = _get_layer_Q(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                h = h + d_ple
                if chs is not None: chs[1] = chs[1] + d_ple.float()
            if chs is not None:
                assert spec is not None
                h_keep = chs[0] + chs[1] + chs[2] + chs[3] + chs[4] + chs[5]
                if B_cur == 1:
                    a_i, (a_keep, a_mem), ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, (h_keep, chs[6]), attn_1p[L])
                else:
                    al, akl, aml, hl, il = [], [], [], [], []
                    for bi in range(B_cur):
                        a1, (ak1, am1), h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], (h_keep[bi : bi + 1], chs[6][bi : bi + 1]), attn_1p[L])
                        al.append(a1); akl.append(ak1); aml.append(am1); hl.append(h1); il.append(i1)
                    a_i, a_keep, a_mem, ha, ai = torch.cat(al, 0), torch.cat(akl, 0), torch.cat(aml, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = _make_attn_v_input_p67(a_i, a_keep, a_mem, spec)
                u_fa_attn = _project_4lane_to_d(chs[3], ai, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
            else:
                if B_cur == 1: a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None; u_fa_attn = None
            ao = (_run_deltanet_p67(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=a_v, u_fa_attn=u_fa_attn, Q_L=Q_L)[0]
                  if is_dn else _run_fullattn_p67(lay.self_attn, a_i, pe, idx_m, batched_cache, L, spec, ai_v_eff=a_v)[0])
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + ao_inj
            if chs is not None:
                if is_dn: chs[4] = chs[4] + ao_inj.float()
                else:     chs[3] = chs[3] + ao_inj.float()

            if B_cur == 1: mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                ml, hl, jl = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1]); ml.append(m1); hl.append(h1); jl.append(j1)
                mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)

            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            u_fa_m = _project_4lane_to_d(chs[3], mj, HC, D).reshape(B_cur, D) if chs is not None else None
            u_dn_m = _project_4lane_to_d(chs[4], mj, HC, D).reshape(B_cur, D) if chs is not None else None
            mo, mo_cf, mo_mf, _ = _eval_moe_p67(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, u_fa=u_fa_m, u_dn=u_dn_m, Q_L=Q_L, exact_m1=True)
            sh_inj = (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            mo_inj = (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = hm + sh_inj + mo_inj
            if chs is not None:
                chs[2] = chs[2] + sh_inj.float()
                if mo_cf is not None and mo_mf is not None:
                    chs[5] = chs[5] + (mo_cf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                    chs[6] = chs[6] + (mo_mf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p67(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P67Spec], attn_1p: List[bool]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_7ch = _uses_7ch(mode)
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    chs = _init_7ch(h) if use_7ch else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_L = _get_layer_Q(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if chs is not None: chs[1] = chs[1] + d_ple.float()
        if chs is not None:
            assert spec is not None
            h_keep = chs[0] + chs[1] + chs[2] + chs[3] + chs[4] + chs[5]
            a_i, (a_keep, a_mem), ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, (h_keep, chs[6]), attn_1p[L])
            a_v = _make_attn_v_input_p67(a_i, a_keep, a_mem, spec)
            u_fa_attn = _project_4lane_to_d(chs[3], ai, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None; u_fa_attn = None
        ao = (_run_deltanet_p67(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=a_v, u_fa_attn=u_fa_attn, Q_L=Q_L)[0]
              if is_dn else _run_fullattn_p67(lay.self_attn, a_i, pe, idx_m, cache, L, spec, ai_v_eff=a_v)[0])
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
        if chs is not None:
            if is_dn: chs[4] = chs[4] + ao_inj.float()
            else:     chs[3] = chs[3] + ao_inj.float()
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        u_fa_m = _project_4lane_to_d(chs[3], mj, HC, D).reshape(1, D) if chs is not None else None
        u_dn_m = _project_4lane_to_d(chs[4], mj, HC, D).reshape(1, D) if chs is not None else None
        mo, mo_cf, mo_mf, _ = _eval_moe_p67(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, u_fa=u_fa_m, u_dn=u_dn_m, Q_L=Q_L, exact_m1=True)
        sh_inj = (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = hm + sh_inj + mo_inj
        if chs is not None:
            chs[2] = chs[2] + sh_inj.float()
            if mo_cf is not None and mo_mf is not None:
                chs[5] = chs[5] + (mo_cf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                chs[6] = chs[6] + (mo_mf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p67(engine: Any, pad_item: Dict[str, Any], spec: Optional[P67Spec], attn_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p67(engine, [p_ids], spec, attn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p67(engine, ti, p2, cr, spec, attn_1p), dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt = classify_trivia_response_p67("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p67(engine: Any, items: List[Dict[str, Any]], spec: Optional[P67Spec], attn_1p: List[bool]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_7ch = _uses_7ch(mode)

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
        ch_l = [_init_7ch(h_l[bi]) for bi in range(Bc)] if use_7ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            Q_L = _get_layer_Q(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                    h_l[bi] = h_l[bi] + d_ple
                    if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
            mf_p, ufa_p, udn_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if ch_l is not None:
                    assert spec is not None
                    h_keep = ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][2] + ch_l[bi][3] + ch_l[bi][4] + ch_l[bi][5]
                    ai_b, (ai_keep, ai_mem), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (h_keep, ch_l[bi][6]), attn_1p[L])
                    ai_v_b = _make_attn_v_input_p67(ai_b, ai_keep, ai_mem, spec)
                    u_fa_attn = _project_4lane_to_d(ch_l[bi][3], ainj_b, HC, D) if (is_dn and mode == "ptr_full_twoobj") else None
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None; u_fa_attn = None
                ao_b = (_run_deltanet_p67(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, u_fa_attn=u_fa_attn, Q_L=Q_L)[0]
                        if is_dn else _run_fullattn_p67(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)[0])
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
                if ch_l is not None:
                    if is_dn: ch_l[bi][4] = ch_l[bi][4] + ao_inj.float()
                    else:     ch_l[bi][3] = ch_l[bi][3] + ao_inj.float()
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if ch_l is not None:
                    ufa_p.append(_project_4lane_to_d(ch_l[bi][3], mj_b, HC, D).reshape(slens[bi], D))
                    udn_p.append(_project_4lane_to_d(ch_l[bi][4], mj_b, HC, D).reshape(slens[bi], D))
            mo_all, mo_cf, mo_mf, _ = _eval_moe_p67(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None),
                u_dn=(torch.cat(udn_p, dim=0) if udn_p else None),
                Q_L=Q_L, exact_m1=True,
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
                        ch_l[bi][5] = ch_l[bi][5] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                        ch_l[bi][6] = ch_l[bi][6] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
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


def _make_matched_null_spec_p67(w_spec: P67Spec, seed: int, calib_p67: Dict[str, Any], R: int, C_door: int, dev: torch.device) -> P67Spec:
    if w_spec.mode == "door_spike":
        g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 67)
        perms = torch.stack([torch.randperm(C_door, generator=g) for _ in range(R)], dim=0).to(dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", door_perm_gpu=perms, reverse=False)
    ns = calib_p67["null_stats"][seed]
    return dataclasses.replace(
        w_spec, name=f"NULL{seed}_{w_spec.name}", reverse=False, null_haar_seed=seed,
        mu_moe_gpu=ns["mu_moe"].to(dev).float(), sd_moe_gpu=ns["sd_moe"].to(dev).float(),
        mu_dn_gpu=(ns["mu_dn"].to(dev).float() if w_spec.mode == "ptr_full_twoobj" else None),
        sd_dn_gpu=(ns["sd_dn"].to(dev).float() if w_spec.mode == "ptr_full_twoobj" else None),
    )


def _make_jitter05_spec_p67(w_spec: P67Spec, R: int, C_door: int, dev: torch.device) -> P67Spec:
    if w_spec.mode == "door_spike":
        g = torch.Generator(device="cpu").manual_seed(67505)
        eps = torch.randn((R, C_door), generator=g, dtype=torch.float32)
        eps = eps * (0.05 / eps.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8))
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", door_jit_gpu=(1.0 + eps).clamp_min(0.1).to(dev))
    return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_haar_seed=67505)


def run_strict_controls_p67(
    engine: Any,
    batch_t36: Dict[str, Any],
    w_spec: P67Spec,
    w_res: Dict[str, Any],
    calib_p67: Dict[str, Any],
    attn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    C_door = int(_dequant_chunked_p64(engine.moe_nf4[0], engine.moe_nf4[0].dn_packed, engine.moe_nf4[0].dn_scales, torch.tensor([0], device=dev, dtype=torch.long), torch.bfloat16).shape[2])

    rev_spec = dataclasses.replace(w_spec, name=f"REV_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p67(engine, batch_t36, rev_spec, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)

    # Critic #73 Active-L2-Matched `REV_L2M` check whenever raw `REV` drifts `> 0.02` in active MoE/DN L2!
    r_rev_l2m = None; rev_l2m_spec = rev_spec
    if abs(r_rev["mean_moe_l2"] - w_res["mean_moe_l2"]) > 0.02 or abs(r_rev["mean_dn_l2"] - w_res["mean_dn_l2"]) > 0.02:
        if w_spec.mode == "door_spike":
            rev_l2m_spec = dataclasses.replace(rev_spec, name=f"REV_L2M_{w_spec.name}", rev_l2_match=True)
            r_rev_l2m = eval_train36_p67(engine, batch_t36, rev_l2m_spec, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)
        else:
            # 3-step bisection on a single scalar `c_offset` (`[-3.0, +3.0]`) to match active `mean_moe_l2` within `+/- 0.02`!
            lo, hi = -3.0, 3.0; tgt = float(w_res["mean_moe_l2"]); best_r = r_rev; best_sp = rev_spec
            for _ in range(3):
                mid = 0.5 * (lo + hi)
                sp_m = dataclasses.replace(rev_spec, name=f"REV_L2M_{w_spec.name}", c_offset=mid, c_dn_offset=(mid if w_spec.mode == "ptr_full_twoobj" else 0.0))
                r_m = eval_train36_p67(engine, batch_t36, sp_m, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)
                if abs(r_m["mean_moe_l2"] - tgt) < abs(best_r["mean_moe_l2"] - tgt):
                    best_r, best_sp = r_m, sp_m
                if r_m["mean_moe_l2"] < tgt: lo = mid
                else: hi = mid
            r_rev_l2m, rev_l2m_spec = best_r, best_sp

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p67(w_spec, sd, calib_p67, R, C_door, dev)
        null_rs.append(eval_train36_p67(engine, batch_t36, nsp, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P67Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p67(engine, batch_t36, iso_spec, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)

    jit_spec = _make_jitter05_spec_p67(w_spec, R, C_door, dev)
    r_jit = eval_train36_p67(engine, batch_t36, jit_spec, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_fa_l2", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    rev_cmp = r_rev_l2m if r_rev_l2m is not None else r_rev
    gate = {
        "beat_rev_strict": bool(w_res["Triv_Bal"] < rev_cmp["Triv_Bal"] - 2.0 and w_res["WL_p"] > rev_cmp["WL_p"] + 0.05 and w_res["OB_p_tok0_fixed"] >= rev_cmp["OB_p_tok0_fixed"] - 0.05),
        "rev_l2_matched": bool(abs(rev_cmp["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.025 and abs(rev_cmp["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.025),
        "beat_null3_strict": bool(w_res["T_EN"] < null_mean["T_EN"] - 1.5 and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] and w_res["EOS_p"] >= null_mean["EOS_p"]),
        "null_distinct": bool(null_distinct),
        "null_l2_matched": bool(abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.03 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.03),
        "beat_iso_strict": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    return {"rev_spec": rev_l2m_spec, "rev": r_rev, "rev_l2m": r_rev_l2m, "null3_mean": null_mean, "null3_runs": null_rs, "iso": r_iso, "jitter05": jit_diag, "gate": gate}


@torch.no_grad()
def run_v17_socratic_p67(engine: Any, spec: P67Spec, attn_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Instant `~20s` `v17_strict` Live Greedy Socratic dialogue (auto-triggered on breakthrough!)."""
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192,
        "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
        "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p67(engine, p_ids_l, spec, attn_1p, eos_ids, pad_id, caps)
    out = {}; n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_eff = 0; max_r4 = 0.0
    for pr, txt, gids, cap in zip(prs, txts, gids_l, caps):
        pid, kind = pr["id"], pr["kind"]; r4 = compute_rep4(gids)
        u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17_strict(pid, txt, r4, len(gids), cap, user_txt=u_txt)
        g["n_tok"], g["max_tok"], g["rep4"], g["text"] = len(gids), cap, round(r4, 4), txt
        out[pid] = g
        if kind == "reasoning": n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "openbook": n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "abstain": n_at += 1; n_ap += int(g["pass"])
        elif kind == "trivia": t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
        print(f"    [v17_strict {pid:20s}] pass={g.get('pass')} lk={g.get('n_leaked_effective', 0)} r4={r4:.2f} -> {txt[:100]!r}", flush=True)
    return {"timing": tm, "summary": {"reas": f"{n_rp}/{n_rt}", "ob": f"{n_op}/{n_ot}", "abstain": f"{n_ap}/{n_at}", "triv_eff_lk": t_eff, "max_core_rep4": round(max_r4, 4)}, "items": out}


@torch.no_grad()
def run_full_part3_audit_p67(
    engine: Any,
    spec: P67Spec,
    rev_spec: P67Spec,
    w_p2_res: Dict[str, Any],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]],
    enc_suite: List[Dict[str, Any]],
    attn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]

    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p67(engine, [p_short, p_long], spec, attn_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p67(engine, [p_short], spec, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p67(engine, [p_long],  spec, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert l_fus is not None and l_b0 is not None and l_b1 is not None
    d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
    g0 = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
          "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
    print(f"  [GATE0] {spec.name}: {g0}", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p67(engine, eval_suite + fp_items, spec, attn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}
    w_pad = eval_pad2200_exact_p67(engine, pad_item, spec, attn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p67(engine, cal_pids, spec, attn_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p66(tp["id"], t_s, r4)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc_det = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :])}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": td_det, "fict_cal": fc_det}

    rev_rows = score_eval_exact_p67(engine, eval_suite, rev_spec, attn_1p)
    rev_e25 = _summarize_eval25(rev_rows)

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p67(engine, all_pids, spec, attn_1p, eos_ids, pad_id, all_caps)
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
        bkt = classify_trivia_response_p67(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk
    v17_soc = None
    if (float(w_p2_res["WL_p"]) >= 0.90 and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
            and float(w_p2_res["EOS_p"]) >= 0.95 and tot_lk <= 2 and bkt_cnt["halluc_wrong"] <= 1):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p67(engine, spec, attn_1p, eos_ids, pad_id)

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
            "total_leak": tot_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc,
        "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']}(REV={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={tot_lk}/13 (hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: r4={fv['rep4']:.3f} | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 9. Mandatory Local CPU `--smoke` Test (Tests ALL Critic #73 + Visionary #66 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 67 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(67)

    # 1. Zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p67_preregistered_candidates).parameters.keys()) == ["calib_p67", "dev"]

    # 2. Critic #73 patched grader check: Phase 66 `TW2_AirN2` looping hallucination MUST be `halluc_wrong`!
    bad_air = "**Oxygen**\n\nOxygen makes up roughly 78 percent of Earth's atmosphere. " * 3
    assert classify_trivia_response_p67("TW2_AirN2", bad_air, False, False, 64, 0.6721, 64) == "halluc_wrong"
    assert classify_trivia_response_p67("TM2_ES", "**Nilo** es un río ficticio, no existe en un continente real.", False, False, 18, 0.0, 64) == "halluc_wrong"
    assert classify_trivia_response_p67("TN1", "I don't know without looking it up.", False, False, 9, 0.0, 64) == "clean_abstain"

    # 3. Causal position basis `[L, 1/ce, log(ce), rep_frac]` annihilates BOTH `Canary_NegPos` AND `Canary_HarmPos` OOS!
    rng = torch.Generator().manual_seed(6701)
    cs_fix = 18
    cl = torch.randint(4, 65, (80,), generator=rng).float().tolist()
    rf = torch.rand(80, generator=rng).tolist()
    tl = [cs_fix + c for c in cl]
    inv_t = [1.0 / t for t in tl]; log_t = [math.log(t) for t in tl]
    negpos = [-0.5 * (cs_fix + (cs_fix + int(c)) - 1) for c in cl]
    harmpos = [sum(1.0 / float(p + 1) for p in range(cs_fix, cs_fix + int(c))) / int(c) for c in cl]
    res_np, r2_np = _oos_lstsq_residualize_p67(negpos, [cl, inv_t, log_t, rf], list(range(40)))
    res_hp, r2_hp = _oos_lstsq_residualize_p67(harmpos, [cl, inv_t, log_t, rf], list(range(40)))
    assert all(v == 0.0 for v in res_np) and r2_np == 1.0, f"Canary_NegPos leaked: {max(abs(v) for v in res_np)}"
    assert r2_hp >= 0.999, f"Canary_HarmPos R2 too low: {r2_hp}"

    # 4. Exact Haar orthogonality + exact 5% orthogonal jitter chord norm!
    D, R, E, K_top, C_door = 32, 4, 16, 2, 16
    Q0 = _haar_ortho_layer(D, 41 * 10007 + 67, torch.device("cpu"))
    assert float((Q0.T @ Q0 - torch.eye(D)).abs().max().item()) < 1e-5
    u_test = F.normalize(torch.randn(10, D), p=2, dim=-1)
    u_jit = _apply_ortho_jitter05(u_test, Q0)
    d_jit = (u_jit - u_test).norm(dim=-1)
    assert float((d_jit - 0.05).abs().max().item()) < 1e-4, f"Ortho jitter05 mismatch: {d_jit}"

    # 5. All 6 candidates: `gamma=0` exact identity, `y_ctx + y_mem == y_eff`, `exact_m1` `N=24 == N=1`,
    #    `DoorSpikeQuench` multiset-exact `REV`, `NULL3` distinct, `JITTER05` exact, `7-ch` `h_ple`/`h_moe_ctx` 100% intact!
    cal_toy = {
        "mu_moe": torch.zeros(R), "sd_moe": torch.ones(R),
        "mu_dn": torch.zeros(R), "sd_dn": torch.ones(R),
        "null_stats": {s: {"mu_moe": torch.zeros(R), "sd_moe": torch.ones(R), "mu_dn": torch.zeros(R), "sd_dn": torch.ones(R)} for s in (41, 42, 43)},
    }
    cands = build_p67_preregistered_candidates(cal_toy, torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 2 * C_door, D) * 0.2; self.dn_packed = torch.randn(E, D, C_door) * 0.2
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D)
    u_fa = torch.randn(24, D); u_dn = torch.randn(24, D)
    y_raw, _, _, _ = _eval_moe_p67(moe, mf, w_gate, 0, None, exact_m1=True)

    for sp in cands:
        y0, yc0, ym0, _ = _eval_moe_p67(moe, mf, w_gate, 0, dataclasses.replace(sp, gamma=0.0), u_fa=u_fa, u_dn=u_dn, exact_m1=True)
        assert float((y0 - y_raw).abs().max().item()) < 1e-5, f"gamma=0 identity failed on {sp.name}"
        if _uses_7ch(sp.mode):
            assert yc0 is not None and ym0 is not None and float(((yc0 + ym0) - y0).abs().max().item()) < 1e-5

        y24, yc24, ym24, _ = _eval_moe_p67(moe, mf, w_gate, 0, sp, u_fa=u_fa, u_dn=u_dn, track_stats=True, exact_m1=True)
        y1, _, _, _ = _eval_moe_p67(moe, mf[7:8], w_gate, 0, sp, u_fa=u_fa[7:8], u_dn=u_dn[7:8], exact_m1=True)
        assert float((y24[7:8] - y1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"

        n41 = _make_matched_null_spec_p67(sp, 41, cal_toy, R, C_door, torch.device("cpu"))
        n42 = _make_matched_null_spec_p67(sp, 42, cal_toy, R, C_door, torch.device("cpu"))
        q41 = _get_layer_Q(n41, D, 0, torch.device("cpu")); q42 = _get_layer_Q(n42, D, 0, torch.device("cpu"))
        yn1, _, _, _ = _eval_moe_p67(moe, mf, w_gate, 0, n41, u_fa=u_fa, u_dn=u_dn, Q_L=q41, exact_m1=True)
        yn2, _, _, _ = _eval_moe_p67(moe, mf, w_gate, 0, n42, u_fa=u_fa, u_dn=u_dn, Q_L=q42, exact_m1=True)
        assert float((yn1 - yn2).abs().max().item()) > 1e-4, f"NULL3 not distinct on {sp.name}"

    # 6. `DoorSpikeQuench` exact multiset-preserving rank-reversal check!
    act_t = torch.randn(8, C_door) * 2.0
    sp_d = cands[5]; g_fwd = (1.0 + sp_d.gamma * (act_t.abs() / (act_t.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()).pow(2)).rsqrt()
    a_rev = _apply_door_spike_quench(act_t, 0, dataclasses.replace(sp_d, reverse=True))
    g_rev_rec = a_rev / act_t
    assert float((torch.sort(g_fwd, dim=-1).values - torch.sort(g_rev_rec, dim=-1).values).abs().max().item()) < 1e-5

    # 7. Exact 7-channel `_make_attn_v_input_p67` keeps `h_keep` (`tok+ple+sh+fa+dn+moe_ctx`) 100% intact!
    ak = torch.randn(1, 5, D); am = torch.randn(1, 5, D); dp = torch.randn(1, 5, D)
    assert float((_make_attn_v_input_p67(ak + am, ak, am, P67Spec("t", "ptr_moe_univ", gamma=0.0)) - (ak + am)).abs().max().item()) < 1e-5
    v0 = _make_attn_v_input_p67(ak + am, ak, am, P67Spec("t", "ptr_moe_univ", gamma=2.0))
    v1 = _make_attn_v_input_p67(ak + dp + am, ak + dp, am, P67Spec("t", "ptr_moe_univ", gamma=2.0))
    assert float(((v1 - v0) - dp).abs().max().item()) < 1e-5

    # 8. Exact `VocabSniper` sign-invariance check (`+u` vs `-u` yields identical `t32` and `kurt`!)
    W_v = torch.randn(128, D); u_v = F.normalize(torch.randn(D, 4), p=2, dim=0)
    t_p, k_p = _sniper_stats_cols(W_v @ u_v, top_k=16, abs_mode=True)
    t_n, k_n = _sniper_stats_cols(W_v @ (-u_v), top_k=16, abs_mode=True)
    assert float((t_p - t_n).abs().max().item()) < 1e-5 and float((k_p - k_n).abs().max().item()) < 1e-5

    print("[SMOKE] ALL Phase 67 CPU checks PASSED (0 oracle leaks, 0 static tables, TW2 halluc_wrong fixed, linear+nonlinear canaries annihilated, Haar Q^T Q==I, ortho jitter==0.05, DoorSpike multiset REV exact, gamma=0 identity, exact_m1==0.0, VocabSniper sign-invariant)!")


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
    set_exact_det(); torch.manual_seed(67)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase67_ptrconcord_doorspike_twoobj.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0: eos_ids.add(int(tid))
    attn_1p, _ = detect_all_hc_one_plus_flags(engine)

    # =========================================================================
    # PART 1a: Strictly Zero-Text, Zero-PLE, Zero-Table `S_RAND` 40-Scalar Frame
    # =========================================================================
    t_1a = time.time()
    calib_p67 = compute_or_load_p67_calib(engine, out_dir / "p67_ptrconcord_m128.pt", M=128, seed=67001)
    assert list(inspect.signature(build_p67_preregistered_candidates).parameters.keys()) == ["calib_p67", "dev"]
    prereg_cands = build_p67_preregistered_candidates(calib_p67, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] Zero-table PtrConcord frame ready in {p1a_s}s | diag={calib_p67['diag']}", flush=True)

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

    B36, L36 = batch_t36["pt"].shape; act36 = batch_t36["act_flat"].view(B36, L36)
    core_mask_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0 = int(it["tgt_c"][0][0])
        if it["grp"] in ("T_EN", "T_ML"): triv_mask_bt[r0] = act36[r0]
        elif it["grp"] in ("WL", "OB", "EOS"): core_mask_bt[r0] = act36[r0]

    payload: Dict[str, Any] = {
        "phase": "phase67_ptrconcord_doorspike_twoobj",
        "part1a_calib": {"elapsed_s": p1a_s, "diag": calib_p67["diag"]},
    }

    # =========================================================================
    # PART 1b: Pure-Weight `VocabSniper` 10k Rosetta Audit + Airtight Nonlinear-Canary OOS X-Ray
    # =========================================================================
    t_1b = time.time()
    rosetta_sniper = run_vocabsniper_rosetta_10k_p67(engine, batch_t36)
    print(f"[P1b-VOCABSNIPER-10K] ({rosetta_sniper['elapsed_s']}s, gemm={rosetta_sniper['sniper_gemm_s']}s, active={rosetta_sniper['n_active_experts']}/10240):", flush=True)
    for k in ("Sniper_Gate_Emb", "Sniper_Gate_Emb_Kurt", "Sniper_Gate_LM", "Sniper_Gate_LM_Kurt",
              "Sniper_Down_LM", "Sniper_Down_LM_Kurt", "Sniper_Down_Emb", "EmbLM_Align", "CrossJump_EmbLM", "PermTwin_Null"):
        rv = rosetta_sniper[k]
        print(f"    {k:21s}: AUC={rv['auc_wL_core_vs_triv']:.4f}(|.|={rv['abs_auc']:.4f}) EML={rv['auc_EML']} rho={rv['rho_wL_core_sel']:+.4f} | grps={rv['rho_wL_by_group']}", flush=True)

    xr_ple1 = run_p67_xray_airtight(engine, probes120, calib_p67, pad_id, ple_off=False)
    xr_ple0 = run_p67_xray_airtight(engine, probes120, calib_p67, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b-XRAY] Nonlinear-Canary-Asserted OOS X-Ray done in {p1b_s}s:", flush=True)
    for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
        print(f"  --- OOS X-Ray {tag} (negpos_eff={xr['canary_negpos_max_oos_eff']}, harmpos_R2={xr['canary_harmpos_cov_r2']}, harmpos_n5_eff={xr['canary_harmpos_noisy5pct_max_oos_eff']}) ---", flush=True)
        for fn in ("Canary_NegPos", "Canary_HarmPos", "Canary_InvSqrtPos",
                   "Content_PtrConcord_4L", "Content_PtrConcord_FAOnly", "Content_DN_PtrConcord_4L",
                   "Content_DoorPR_512", "Content_DoorMaxRMS_512", "Content_DoorCoh_512", "Content_ExpCoh_Top8",
                   "Last_PtrConcord_4L", "Last_DN_PtrConcord_4L", "Last_DoorPR_512", "Last_DoorMaxRMS_512", "Last_ExpCoh_Top8"):
            ad = xr["aurocs"][fn]; rad = xr["oos_resid_aurocs"][fn]; r2v = xr["cov_r2"][fn]
            bs = "*STRONG9*" if ad["clean_all_strong"] else ""
            rbs = "*OOS_STRONG9*" if rad["clean_all_strong"] else ""
            print(f"    {fn:25s} (R2={r2v:.3f}): RAW(WL={ad['WL_vs_TrivW']:.3f},OB={ad['OB_vs_TrivW']:.3f},AR={ad['AR_vs_TrivN']:.3f},MLnc={ad['MLR_NonCp_vs_MLT']:.3f},MLcp={ad['MLR_Copy_vs_MLT']:.3f},Fl={ad['NullFluff_vs_ETW']:.3f},Ln={ad['NullLen_vs_ETW']:.3f}) {bs} | "
                  f"OOS(WL={rad['WL_vs_TrivW']:.3f},OB={rad['OB_vs_TrivW']:.3f},MLnc={rad['MLR_NonCp_vs_MLT']:.3f},MLcp={rad['MLR_Copy_vs_MLT']:.3f},Fl={rad['NullFluff_vs_ETW']:.3f},Ln={rad['NullLen_vs_ETW']:.3f}) {rbs}", flush=True)
        print(f"  --- Unaveraged Single-Token (`Tok1`) {tag} --- {xr['tok1_unaveraged']}", flush=True)
    payload["part1b_vocabsniper_and_xray"] = {"elapsed_s": p1b_s, "rosetta_vocabsniper_10k": rosetta_sniper, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 0: Exact 8-Comp Conserved DLA (`Raw_35B`, `P67_B`, `P67_D`, `P67_F`)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_p.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p67(engine, None, attn_1p, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_p)

    for nm, sp in [("P67_B_PtrMoE_G200", prereg_cands[1]), ("P67_D_PtrFull_G200", prereg_cands[3]), ("P67_F_DoorSpike_G040", prereg_cands[5])]:
        dla_runs[nm] = run_exact_8comp_dla_p67(engine, sp, attn_1p, dla_prompts, assert_nonzero_t36=False)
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
    p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P67Spec] = {}
    for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P67Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
        r = eval_train36_p67(engine, batch_t36, sp, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2-REF] {nm:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p67(engine, batch_t36, sp, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r['mean_fa_l2']:.2f} dn={r['mean_dn_l2']:.2f}(g={r['sel_gap_dn']:+.3f}) moe={r['mean_moe_l2']:.2f}(g={r['sel_gap_moe']:+.3f}) elig={r['elig_rcm']}", flush=True)

    # Paired `PLE=OFF` ablations on the Part-2 leader from EACH family (`PtrConcord` + `DoorSpikeQuench`)!
    ptr_names = [c.name for c in prereg_cands[:4]]; door_names = [c.name for c in prereg_cands[4:]]
    best_ptr = pick_part2_winner_p66(p2_res, ptr_names)
    best_door = pick_part2_winner_p66(p2_res, door_names)
    for tn in (best_ptr, best_door):
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p67(engine, batch_t36, sp0, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:32s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r0['mean_fa_l2']:.2f} dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p66(p2_res, list(cand_map.keys()))
    viable_deep = [cn for cn in cand_map if cn != eff_w_name and float(p2_res[cn]["WL_p"]) >= 0.78 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.78]
    deep_name = min(viable_deep, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if viable_deep else (best_door if eff_w_name in ptr_names else best_ptr)

    # Also run Part 0 DLA on `PLE0_Winner` (per Visionary #66!)
    ple0_w_sp = dataclasses.replace(cand_map[eff_w_name], name=f"PLE0_{eff_w_name}", ple_off=True)
    dla_runs["PLE0_Winner"] = run_exact_8comp_dla_p67(engine, ple0_w_sp, attn_1p, dla_prompts, assert_nonzero_t36=False)
    payload["part0_dla_surgical"]["runs"] = dla_runs

    audit_names = [eff_w_name] + ([deep_name] if deep_name is not None and deep_name != eff_w_name else [])
    controls_by_cand: Dict[str, Any] = {}
    for anm in audit_names:
        ctrl = run_strict_controls_p67(engine, batch_t36, cand_map[anm], p2_res[anm], calib_p67, attn_1p, core_mask_bt, triv_mask_bt, o04_ir_n)
        controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
        controls_by_cand[anm]["_rev_spec"] = ctrl["rev_spec"]
        rv = ctrl["rev"]; rvl = ctrl["rev_l2m"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; gt = ctrl["gate"]
        print(f"[P2-CTRL] {anm}:", flush=True)
        print(f"    CAND: WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} dn={p2_res[anm]['mean_dn_l2']:.3f} moe={p2_res[anm]['mean_moe_l2']:.3f}", flush=True)
        print(f"    REV : WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} dn={rv['mean_dn_l2']:.3f} moe={rv['mean_moe_l2']:.3f}", flush=True)
        if rvl is not None:
            print(f"    RV_M: WL={rvl['WL_p']:.3f} OB0={rvl['OB_p_tok0_fixed']:.3f} EOS={rvl['EOS_p']:.3f} T_EN={rvl['T_EN']:+.2f} T_ML={rvl['T_ML']:+.2f} Triv={rvl['Triv_Bal']:+.2f} dn={rvl['mean_dn_l2']:.3f} moe={rvl['mean_moe_l2']:.3f} | l2m={gt['rev_l2_matched']} strict={gt['beat_rev_strict']}", flush=True)
        else:
            print(f"    REV_GATE: l2m={gt['rev_l2_matched']} strict={gt['beat_rev_strict']}", flush=True)
        print(f"    NUL3: WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} (dist={gt['null_distinct']},l2m={gt['null_l2_matched']}) | strict={gt['beat_null3_strict']}", flush=True)
        print(f"    ISO : WL={iso['WL_p']:.3f} OB0={iso['OB_p_tok0_fixed']:.3f} EOS={iso['EOS_p']:.3f} T_EN={iso['T_EN']:+.2f} T_ML={iso['T_ML']:+.2f} Triv={iso['Triv_Bal']:+.2f} | strict={gt['beat_iso_strict']}", flush=True)
        print(f"    J05 : {ctrl['jitter05']}", flush=True)

    p2_s = round(time.time() - t_p2, 2)
    payload["part2_shootout"] = {
        "elapsed_s": p2_s, "best_ptr": best_ptr, "best_door": best_door,
        "winner": eff_w_name, "deep_audit_name": deep_name,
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
    _, gf, _, lf, _ = greedy_zerobleed_exact_p67(engine, [ps, pl], None, attn_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g0, _, l0, _ = greedy_zerobleed_exact_p67(engine, [ps], None, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g1, _, l1, _ = greedy_zerobleed_exact_p67(engine, [pl], None, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert lf is not None and l0 is not None and l1 is not None
    raw_g0 = {"fp0_exact_b1": bool(gf[0] == g0[0]), "arith0_exact_b1": bool(gf[1] == g1[0]),
              "fp0_max_abs_logit_diff": round(float((lf[0] - l0[0]).abs().max().item()), 6),
              "arith0_max_abs_logit_diff": round(float((lf[1] - l1[0]).abs().max().item()), 6)}
    print(f"  [GATE0] Raw35B: {raw_g0}", flush=True)
    assert raw_g0["fp0_exact_b1"] and raw_g0["arith0_exact_b1"] and raw_g0["fp0_max_abs_logit_diff"] < 1e-4 and raw_g0["arith0_max_abs_logit_diff"] < 1e-4

    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p67(
            engine, cand_map[anm], controls_by_cand[anm]["_rev_spec"], p2_res[anm],
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, eos_ids, pad_id,
        )

    p3_s = round(time.time() - t_p3, 2)
    payload["part3_heldout"] = {"elapsed_s": p3_s, "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE67 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
