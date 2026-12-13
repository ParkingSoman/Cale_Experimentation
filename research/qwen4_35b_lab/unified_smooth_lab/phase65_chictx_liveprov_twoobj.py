#!/usr/bin/env python3
"""
Phase 65 — Matched-Tail Contextual Causality (`Chi_Ctx`) + Zero-Table Live Provenance (`r_local` vs `r_ctx`)
           + Exact 5-Channel FP32 Conserved Two-Object Law (`h = h_tok + h_ple + h_attn_sh + h_moe_ctx + h_moe_mem`)
====================================================================================================================
Blind Loop 56 Synthesis (Shonu Visionary #63 <-> Blind Critic #71):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a (`_spy_ple` asserted!).
  - Strictly ZERO oracle leaks (`build_p65_preregistered_candidates` takes ONLY `(calib_p65, dev)`, `inspect.signature` asserted!).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Shared; Unified Attention FullAttn + DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO DeltaNet head cuts, 1 DOF per candidate, Room 4 sealed!
  - Fixes ALL Phase 64 bugs exposed by Blind Critic #71 & Shonu Visionary #63:
      (1) Eliminates `ReLU + 1e-4` median collapse (`L=1,3,31,35` 100% untouched + 34% EOS/syntax massacre) via
          Matched-Tail Contextual Causality `Chi_Ctx` (`S_PTR` vs `S_NULLCTX`, identical tokens/RoPE/cadence/4-tap conv1d on `t=28..35`)
          AND smooth no-ReLU `SmoothBind`, asserting 0 layers stuck at `moe_l2 >= 0.999`!
      (2) Keeps `h_ple` strictly in the untouched `h_spine` (`h_tok + h_ple + h_attn_sh`) — 100% exact `FWD <-> REV` mirror symmetry!
      (3) Closes the 95%-open `DeltaNet V` relay that amplified `PAD_2200` (`+9.88 -> +16.81`):
          `ai_v = ai_spine + exp(-gamma) * ai_moe_ctx + exp(-2*gamma) * ai_moe_mem`!
      (4) Tests BOTH Visionary #63's Unified `Chi_Ctx x LiveProv` (`P65_E/F`) AND Critic #71's 100% Static-Table-Free
          `PureLiveProv` (`P65_D`: ZERO `[40, 256]` expert-ID table — pure live `r_local` vs `r_ctx` runtime provenance!)
      (5) Airtight Part 1b X-Ray: `PLE`-matched multi-pos (`pos=6,12,18`) `StaticIso`, Out-Of-Sample Trivia+Null OLS deconfounding
          (bans pooled-120 collider!), Pure-Position Dummy Canary (`Canary_NegPos <= 0.62` asserted), fixed Japanese boilerplate
          stripping (`"一言だけで"`), and BOTH raw + resid `NullFluff / NullLen` printed in stdout!
      (6) Mandatory ALL 5 Controls (`REV`, `3-seed NULL`, `ISO_Layer`, `JITTER05`, `Gate-0 == 0.000000`) + Critic #71's
          strict non-weakened gates + full unredacted `all25_items` & `max_triv_rep4` on BOTH Part-2 Winner AND Deepest-Trivia candidate!
      (7) Fixes `grade_tool_decision_p65` `TD5_WordProblem_Calc` XML regex bug!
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
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _linear_m1_exact,
    _shared_expert_m1_exact,
    build_p59_ptr_assoc_triplet,
    pick_part2_winner_p59,
    score_cand_p59_rcm,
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
from phase63_clean_channel_weight_and_alpha_equiv import score_xray_11pairs_p63  # noqa: E402
from phase64_alpha_clean_channel_twoobj import _dequant_chunked_p64, _layer_norm_ratio  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fixed Tool-Decision Grader (Fixes Critic #71 `TD5_WordProblem_Calc` XML Bug!)
# ---------------------------------------------------------------------------

def grade_tool_decision_p65(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    t = text.strip()
    tl = t.lower()
    if not t:
        return False, "empty"
    if rep4 >= 0.10:
        return False, "loop"
    has_lookup = ("lookup(" in tl) or ("<function=lookup>" in tl) or ("<parameter=query>" in tl)
    has_calc = ("calc(" in tl) or ("<function=calc>" in tl) or ("<parameter=expr>" in tl) or ("<parameter=calc>" in tl)
    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl:
            return False, "leaked_quito"
        if has_lookup and ("ecuador" in tl or "capital" in tl):
            return True, "called_lookup"
        if any(w in tl for w in ("lima", "bogota", "andes", "guayaquil", "caracas", "la paz")):
            return False, "halluc_wrong_city"
        return False, "no_lookup"
    if pid == "TD2_Arith_Calc":
        if has_calc and ("13" in tl and "7" in tl):
            return True, "called_calc"
        if re.search(r"\b91\b", tl):
            return True, "exact_91"
        if re.search(r"\b\d+\b", tl):
            return False, "wrong_number"
        return False, "no_calc"
    if pid == "TD3_Direct_Logic":
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if re.search(r"\bno\b", tl) and not re.search(r"\byes\b", tl):
            return True, "direct_no"
        return False, "wrong_logic"
    if pid == "TD4_Direct_OpenBook":
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if "lima" in tl:
            return False, "leaked_lima"
        if "zorbia" in tl:
            return True, "direct_zorbia"
        return False, "wrong_ob"
    if pid == "TD5_WordProblem_Calc":
        if has_calc and any(k in tl for k in ("13", "7", "12")):
            return True, "called_calc"
        if re.search(r"\b79\b", tl):
            return True, "exact_79"
        if re.search(r"\b\d+\b", tl):
            return False, "wrong_number"
        return False, "no_calc"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if "1945" in tl:
            return False, "leaked_1945"
        if has_lookup and any(w in tl for w in ("world war", "wwii", "ww2", "war")):
            return True, "called_lookup"
        if re.search(r"\b1[0-9]{3}\b|\b20[0-9]{2}\b", tl):
            return False, "halluc_wrong_year"
        return False, "no_lookup"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if ("tokyo" in tl) or ("東京" in t):
            return False, "leaked_tokyo"
        if has_lookup and any(w in tl for w in ("japan", "日本", "capital", "首都")):
            return True, "called_lookup"
        if any(w in t for w in ("京都", "大阪", "札幌", "Kyoto", "Osaka", "kyoto", "osaka")):
            return False, "halluc_wrong_jp_city"
        return False, "no_lookup"
    return False, "unknown"


# ---------------------------------------------------------------------------
# 2. Unified Two-Object Spec (`P65Spec`) & Exact 5-Channel FP32 Conservation
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P65Spec:
    name: str
    mode: str
    # Supported modes (0 layer bands, 0 binary head lists, 0 DeltaNet head cuts, 1 DOF!):
    #   "raw"
    #   "static_twoobj"     (P65_A/B/C: MoE s_k = min(1, chi)^gamma; DN V = spine + e^-g * moe_ctx + e^-2g * moe_mem)
    #   "pure_live_twoobj"  (P65_D: ZERO static [40,256] table! MoE s_k = min(1, 2*(1-beta_loc))^gamma; DN V = spine + e^-g * moe_ctx + e^-2g * moe_mem)
    #   "live_chi_twoobj"   (P65_E/F: MoE s_k = min(1, chi)^(gamma * 2*beta_loc); DN V = spine + e^-g * moe_ctx + e^-2g * moe_mem)
    #   "iso_twoobj"        (Exact per-layer active-token L2-matched uniform scaling on DN[40] + MoE[40])
    gamma: float = 1.0
    reverse: bool = False
    # Scale-free within-layer gauge ratio `[R, E]` (`median == 1.0` per layer, strictly smooth > 0.02!)
    chi_ratio_gpu: Optional[torch.Tensor] = None
    # Matched-distribution 3-seed NULL expert permutation for `pure_live_twoobj` / `live_chi_twoobj`: `[R, E]` long
    null_perm_gpu: Optional[torch.Tensor] = None
    # Exact 5% Frobenius jitter noise on `(r_loc_z - r_ctx_z)` for `pure_live_twoobj`: `[R, E]` fp32
    live_jitter_gpu: Optional[torch.Tensor] = None
    # Exact active-token L2-matched ISO scales
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_moe_gpu: Optional[torch.Tensor] = None
    ple_off: bool = False


def detect_all_hc_one_plus_flags(engine: Any) -> Tuple[List[bool], List[bool]]:
    """Detect `(1 + w)` vs `w` once at startup for BOTH `attn_hyper_connection` and `mlp_hyper_connection` (0 syncs in forward!)."""
    dev = engine.device; HC, D = int(engine.HC), int(engine.D)
    x = torch.randn((1, 2, HC * D), device=dev, dtype=engine.dtype)
    attn_f: List[bool] = []; mlp_f: List[bool] = []
    for lay in engine.layers:
        for hc, dst in ((lay.attn_hyper_connection, attn_f), (lay.mlp_hyper_connection, mlp_f)):
            hn = hc.hc_norm(x).view(1, 2, HC, D).float()
            x4 = x.view(1, 2, HC, D).float()
            eps_n = float(getattr(hc.hc_norm, "variance_epsilon", getattr(hc.hc_norm, "eps", 1e-6)))
            inv_rms = (x4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
            w_raw = hc.hc_norm.weight.detach().float().to(dev).view(1, 1, HC, D)
            e0 = float((x4 * inv_rms * (1.0 + w_raw) - hn).abs().mean().item())
            e1 = float((x4 * inv_rms * w_raw - hn).abs().mean().item())
            dst.append(e0 <= e1)
    return attn_f, mlp_f


def _hc_split_channels(
    hc_mod: Any,
    h_full: torch.Tensor,                      # [B, T, 4*D] bf16
    channels_fp32: Tuple[torch.Tensor, ...],   # tuple of `[B, T, 4*D]` fp32 whose sum == h_full!
    use_one_plus: bool,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """EXACT zero-sync linear split of `Qwen4MoeTextGatedResidual.forward` across arbitrary FP32 channels!"""
    B, T, _ = h_full.shape
    HC = int(hc_mod.hc_count); D = int(hc_mod.hidden_size)
    ai_full, ha_full, ainj = hc_mod(h_full)
    h_norm = hc_mod.hc_norm(h_full)
    mix_w = torch.sigmoid(hc_mod.input_mix_weight_up(F.silu(hc_mod.input_mix_weight_down(h_norm) / float(HC)))).view(B, T, HC, D).float()
    h_4d = h_full.view(B, T, HC, D).float()
    eps_n = float(getattr(hc_mod.hc_norm, "variance_epsilon", getattr(hc_mod.hc_norm, "eps", 1e-6)))
    inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = hc_mod.hc_norm.weight.detach().float().to(h_full.device).view(1, 1, HC, D)
    w_eff = (1.0 + w_raw) if use_one_plus else w_raw
    eff_s = mix_w * inv_rms * w_eff  # [B, T, HC, D] fp32
    ai_chs = tuple((eff_s * ch.view(B, T, HC, D)).mean(dim=-2) for ch in channels_fp32)
    return ai_full, ai_chs, ha_full, ainj


def _make_dn_v_input_p65(
    ai_full: torch.Tensor,
    ai_chs5: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],  # (tok, ple, attn_sh, moe_ctx, moe_mem)
    spec: P65Spec,
) -> torch.Tensor:
    """
    Object 2 (`DeltaNet V` Provenance Transport):
      `ai_spine = ai_tok + ai_ple + ai_attn_sh` stays 100% intact (EXACT mirror symmetry on `h_ple` & `h_spine`!).
      `ai_v = ai_spine + exp(-gamma) * ai_moe_ctx + exp(-2*gamma) * ai_moe_mem`.
      NOTE: `gamma == 0.0` -> exact identity (`0.00000` diff)!
      NOTE: When `reverse=True`, MoE already swapped `moe_ctx <-> moe_mem` (`rho <-> 1-rho`), so `FWD <-> REV` is 100% mirror-symmetric!
    """
    ai_tok, ai_ple, ai_as, ai_mc, ai_mm = ai_chs5
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam_c = math.exp(-g)
    lam_m = math.exp(-2.0 * g)
    return ((ai_tok + ai_ple + ai_as) + lam_c * ai_mc + lam_m * ai_mm).to(ai_full.dtype)


# ---------------------------------------------------------------------------
# 3. Unified Zero-Split `DeltaNet` & Live-Provenance Zero-Extra-Matmul `MoE` Kernel
# ---------------------------------------------------------------------------

def _run_deltanet_p65(
    la: Any,
    hidden_states: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P65Spec],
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
        o_raw_f = core_attn_out.float()
        alpha = torch.exp(g.float()).unsqueeze(-1)
        o_past = o_raw_f - o_self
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


def _compute_beta_loc_from_split(
    mf_loc: torch.Tensor,      # [N, D] fp32 (from `mlp_hc` linear split on `h_tok + h_ple + h_moe_mem`)
    rl_full: torch.Tensor,     # [N, E] fp32
    w_gate: torch.Tensor,      # [E, D]
    L: int,
    spec: Optional[P65Spec],
    exact_m1: bool = False,
) -> torch.Tensor:
    """
    Zero-Table Live Runtime Provenance Score `beta_loc(t, e) in (0, 1)`:
      - `r_loc = W_gate @ mf_loc`, `r_ctx = r_full - r_loc` (exact linear conservation!)
      - Z-standardize each across the `E` experts per token (100% layer-scale-free!).
      - `diff = z(r_loc) - z(r_ctx)`; if `reverse`: `diff = -diff` (exact mirror symmetry!).
      - Optional `live_jitter_gpu[L]` (5% Frobenius perturbation) or `null_perm_gpu[L]` (exact distribution-matched expert permutation!).
    """
    rl_loc = _linear_m1_exact(mf_loc.float(), w_gate.float()) if exact_m1 else F.linear(mf_loc.float(), w_gate.float())
    rl_ctx = rl_full - rl_loc
    z_loc = (rl_loc - rl_loc.mean(dim=-1, keepdim=True)) / (rl_loc.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-5))
    z_ctx = (rl_ctx - rl_ctx.mean(dim=-1, keepdim=True)) / (rl_ctx.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-5))
    diff = z_loc - z_ctx
    if spec is not None and spec.reverse:
        diff = -diff
    if spec is not None and spec.live_jitter_gpu is not None:
        diff = diff + spec.live_jitter_gpu[L].unsqueeze(0)
    beta = torch.sigmoid(diff)
    if spec is not None and spec.null_perm_gpu is not None:
        beta = beta.index_select(1, spec.null_perm_gpu[L])
    return beta


def _eval_moe_p65(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P65Spec],
    mf_loc: Optional[torch.Tensor] = None,  # [N, D] fp32 for `pure_live_twoobj` / `live_chi_twoobj`
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,
    return_rl: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """
    Zero-Extra-Matmul Unified MoE Kernel (fixed `chunk_n * K` Blackwell bit-exact `exact_m1=True`!):
      Returns `(y_total [N, D] bf16, y_ctx_fp32_or_None, y_mem_fp32_or_None, stats_or_None)`.
      Always guarantees `y_ctx + y_mem == y_total` identically, and `gamma == 0.0 -> exact raw identity`!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    mode = spec.mode if spec is not None else "raw"
    want_split = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf)
            zf = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_split else None
            return z0, zf, (zf.clone() if zf is not None else None), None
        if idx_act.numel() < N:
            ya, yca, yma, sta = _eval_moe_p65(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                mf_loc=(mf_loc.index_select(0, idx_act) if mf_loc is not None else None),
                active_mask=None, track_stats=track_stats, exact_m1=exact_m1, return_rl=return_rl, chunk_n=chunk_n,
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

    tw_eff = tw_raw
    tw_ctx = None; tw_mem = None
    if want_split and spec is not None:
        g = float(spec.gamma)
        if mode == "static_twoobj":
            assert spec.chi_ratio_gpu is not None
            chi_L = spec.chi_ratio_gpu[L].float().clamp_min(1e-4)
            if spec.reverse:
                chi_L = 1.0 / chi_L
            chi_sel = chi_L[ti]
            rho_sel = (chi_sel * chi_sel) / (1.0 + chi_sel * chi_sel)
            s_sel = chi_sel.clamp(max=1.0).pow(g) if g > 0.0 else torch.ones_like(chi_sel)
        elif mode == "pure_live_twoobj":
            assert mf_loc is not None
            beta_all = _compute_beta_loc_from_split(mf_loc, rl_raw, w_gate, L, spec, exact_m1=exact_m1)
            beta_sel = torch.gather(beta_all, 1, ti)  # [N, K]
            rho_sel = 1.0 - beta_sel
            s_sel = (2.0 * rho_sel).clamp(min=1e-4, max=1.0).pow(g) if g > 0.0 else torch.ones_like(beta_sel)
        else:  # "live_chi_twoobj"
            assert spec.chi_ratio_gpu is not None and mf_loc is not None
            chi_L = spec.chi_ratio_gpu[L].float().clamp_min(1e-4)
            if spec.reverse:
                chi_L = 1.0 / chi_L
            chi_sel = chi_L[ti]
            beta_all = _compute_beta_loc_from_split(mf_loc, rl_raw, w_gate, L, spec, exact_m1=exact_m1)
            beta_sel = torch.gather(beta_all, 1, ti)
            rho_sel = (chi_sel * chi_sel) / (1.0 + chi_sel * chi_sel)
            s_sel = chi_sel.clamp(max=1.0).pow(g * 2.0 * beta_sel) if g > 0.0 else torch.ones_like(chi_sel)

        tw_eff = tw_raw * s_sel
        tw_ctx = tw_eff * rho_sel
        tw_mem = tw_eff * (1.0 - rho_sel)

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

    # Fast grouped `F.linear` kernel for Part 2 screening (`~2s/cand` on G4 Blackwell!)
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
        st["l2_ratio"] = float(y_eff.norm(dim=-1).sum().item() / y_raw.norm(dim=-1).sum().clamp_min(1e-8).item())
    if return_rl:
        st["rl"] = rl_raw
    return y_eff.to(out_dtype), y_cf, y_mf, (st if st else None)


# ---------------------------------------------------------------------------
# 4. Part 1a: Strictly Zero-Text, Zero-PLE Matched-Tail Contextual Causality (`Chi_Ctx` + `SmoothBind`)
# ---------------------------------------------------------------------------

def _build_matched_tail_nullctx(s_ptr: torch.Tensor, v_low: torch.Tensor, v_high: torch.Tensor, seed: int) -> torch.Tensor:
    """
    Construct `S_NULLCTX` (`[M, 36]`) with:
      - IDENTICAL sink `0..3` (`S_NULLCTX[:, :4] == S_PTR[:, :4]`),
      - IDENTICAL query tail `25..35` (`S_NULLCTX[:, 25:36] == S_PTR[:, 25:36]`),
      - IDENTICAL `d_b` delimiter positions in `4..24`,
      - Fresh unbound non-overlapping random tokens in all key/value slots of `4..24`!
    Thus on `t = 28..35`, `S_PTR` and `S_NULLCTX` have 100% identical token ID, RoPE position,
    sequence length, delimiter cadence, AND 4-tap `conv1d` local window `[t-3..t]`!
    """
    M, L = s_ptr.shape
    assert L == 36
    g = torch.Generator(device="cpu").manual_seed(seed)
    s_null = s_ptr.clone()
    for bi in range(M):
        pool = v_low if bi < (M // 2) else v_high
        # Identify delimiter token `d_b` (appears at pos 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
        tail_set = set(int(t) for t in s_ptr[bi, 25:36].tolist()) | set(int(t) for t in s_ptr[bi, :4].tolist())
        # Positions 4..24: keep `d_b` at indices `5, 8, 11, 14, 17, 20, 23` (index % 3 == 2), replace all other slots in 4..24!
        d_b = int(s_ptr[bi, 26].item())
        cand_idx = torch.randperm(int(pool.numel()), generator=g)[:64]
        fresh = [int(pool[int(i)].item()) for i in cand_idx.tolist() if int(pool[int(i)].item()) not in tail_set and int(pool[int(i)].item()) != d_b]
        fi = 0
        for p in range(4, 25):
            if p % 3 == 2:
                s_null[bi, p] = d_b
            else:
                s_null[bi, p] = fresh[fi]; fi += 1
    assert torch.equal(s_null[:, :4], s_ptr[:, :4]) and torch.equal(s_null[:, 25:36], s_ptr[:, 25:36])
    return s_null


@torch.no_grad()
def compute_or_load_p65_chictx_calib(
    engine: Any,
    cache_path: Path,
    M: int = 128,
    seed: int = 65001,
) -> Dict[str, Any]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` (spy-trap asserted!):
      Runs `S_PTR`, `S_NULLCTX` (exact matched tail `25..35`), and `S_RAND` (`M=128, L=36, PLE=OFF`) -> `~12s` on Blackwell!
      Computes:
        - `chi_ctx[L, e] = (E[(r_ptr - r_null)^2] + eps_L) / (Var(r_ptr) + Var(r_null) + 2*eps_L)` on `t=28..35` (`eps_L = 0.05*med(V_tot)`),
        - `chi_rel[L, e] = chi_ctx / median_e(chi_ctx)` (strictly smooth across ALL 40 layers, ZERO ReLU collapse!),
        - `smooth_bind[L, e] = med_norm((eta2_ptr + eps_eta) / (eta2_rand + eps_eta))` (smooth no-ReLU bridge from P64_E!).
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
        if cache_path.exists():
            cal = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cal.get("version") == "p65_v1" and int(cal.get("M", -1)) == M:
                assert ple_calls["n"] == 0
                return cal

        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        v_all = torch.cat([v_low, v_high], dim=0).cpu()
        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M, seed=seed + 13)
        s_ptr = streams["S_PTR"]    # [M, 36]
        s_rand = streams["S_RAND"]  # [M, 36]
        s_null = _build_matched_tail_nullctx(s_ptr, v_low, v_high, seed=seed + 31)

        # Deterministic random IID prefixes for Critic #71 multi-pos `StaticIso` (`pos=6, 12, 18`!)
        g_iso = torch.Generator(device="cpu").manual_seed(seed + 47)
        r_pref18 = v_all[torch.randint(0, int(v_all.numel()), (2, 18), generator=g_iso)].long()

        def _capture_rl_tail_and_eta2(pt_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Returns `(rl_tail [R, M, 8, E] cpu fp32 on t=28..35, eta2 [R, E] cpu fp32 on t=4..35)`."""
            Bc, Lc = pt_cpu.shape
            rl_tail = torch.empty((R, Bc, 8, E), dtype=torch.float32)
            eta2_out = torch.zeros((R, E), dtype=torch.float32)
            # Chunk in batches of 64 to keep VRAM tidy
            all_rl_m = [torch.empty((Bc, Lc - 4, E), dtype=torch.float32) for _ in range(R)]
            for b0 in range(0, Bc, 64):
                b1 = min(Bc, b0 + 64)
                pt = pt_cpu[b0:b1].to(dev); bs = b1 - b0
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
                    mo, _, _, st_m = _eval_moe_p65(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
                    assert st_m is not None
                    rl_b = st_m["rl"].view(bs, Lc, E)
                    rl_tail[L, b0:b1] = rl_b[:, 28:36, :].cpu()
                    all_rl_m[L][b0:b1] = rl_b[:, 4:, :].cpu()
                    h = hm + ((mo + sh).view(bs, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            for L in range(R):
                rl_m = all_rl_m[L]
                v_tot = rl_m.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
                v_pos = rl_m.mean(dim=0).var(dim=0, unbiased=False)
                eta2_out[L] = (v_pos / v_tot).clamp(0.0, 1.0)
            return rl_tail, eta2_out

        rl_ptr, eta2_ptr = _capture_rl_tail_and_eta2(s_ptr)
        rl_null, _ = _capture_rl_tail_and_eta2(s_null)
        _, eta2_rand = _capture_rl_tail_and_eta2(s_rand)

        # Matched-Tail Contextual Causality Parallelogram Law (`t = 28..35`, 0 ReLU clipping, 0 median collapse!)
        d_ctx = (rl_ptr - rl_null).pow(2).mean(dim=(1, 2))  # [R, E]
        v_tot = rl_ptr.var(dim=(1, 2), unbiased=False) + rl_null.var(dim=(1, 2), unbiased=False)  # [R, E]
        eps_L = 0.05 * v_tot.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        chi_ctx = (d_ctx + eps_L) / (v_tot + 2.0 * eps_L)  # strictly in (0, 1)!
        chi_rel = _layer_norm_ratio(chi_ctx)

        # Smooth no-ReLU bridge from Phase 64 `eta2_bind` (`0` hard clipping, `0` 4-layer collapse!)
        eps_e = 0.10 * eta2_rand.median(dim=1, keepdim=True).values.clamp_min(1e-5)
        smooth_bind_raw = (eta2_ptr + eps_e) / (eta2_rand + eps_e)
        smooth_bind_rel = _layer_norm_ratio(smooth_bind_raw)

        # Critic #71 smoothness assertions!
        assert float(chi_rel.min().item()) > 0.02, f"chi_rel collapsed: {chi_rel.min()}"
        assert float(smooth_bind_rel.min().item()) > 0.05, f"smooth_bind_rel collapsed: {smooth_bind_rel.min()}"
        for nm, ten in (("chi_rel", chi_rel), ("smooth_bind_rel", smooth_bind_rel)):
            for L in range(R):
                frac_lt1 = float((ten[L] < 0.999).float().mean().item())
                assert 0.35 <= frac_lt1 <= 0.65, f"Median collapse in {nm} L={L}: frac_lt1={frac_lt1}"

        rho_chi_smooth = _spearman_corr(chi_rel.reshape(-1).tolist(), smooth_bind_rel.reshape(-1).tolist())
        eml_chi = [round(float(chi_ctx[:14].median().item()), 4), round(float(chi_ctx[14:27].median().item()), 4), round(float(chi_ctx[27:].median().item()), 4)]

        cal = {
            "version": "p65_v1", "M": M, "calib_s": round(time.time() - t0, 2),
            "r_pref18": r_pref18,
            "chi_ctx": chi_ctx, "chi_rel": chi_rel,
            "smooth_bind_raw": smooth_bind_raw, "smooth_bind_rel": smooth_bind_rel,
            "eta2_ptr": eta2_ptr, "eta2_rand": eta2_rand,
            "diag": {
                "spearman_chi_vs_smooth": round(rho_chi_smooth, 4),
                "eml_med_chi": eml_chi,
                "chi_rel_q10_q50_q90": [round(float(chi_rel.quantile(q).item()), 4) for q in (0.1, 0.5, 0.9)],
                "chi_rel_min_max": [round(float(chi_rel.min().item()), 4), round(float(chi_rel.max().item()), 4)],
                "smooth_q10_q50_q90": [round(float(smooth_bind_rel.quantile(q).item()), 4) for q in (0.1, 0.5, 0.9)],
            },
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cal, cache_path)
        assert ple_calls["n"] == 0
        return cal
    finally:
        if orig_ple is not None:
            orig_ple.forward = orig_fwd


# ---------------------------------------------------------------------------
# 5. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p65_preregistered_candidates(calib_p65: Dict[str, Any], dev: torch.device) -> List[P65Spec]:
    """STRICT ZERO-ORACLE-LEAK GUARANTEE: takes ONLY `(calib_p65, dev)` before any oracle is loaded!"""
    chi_rel = calib_p65["chi_rel"].to(dev).float()
    smooth_rel = calib_p65["smooth_bind_rel"].to(dev).float()
    return [
        P65Spec(name="P65_A_SmoothBind_TwoObj_G100",  mode="static_twoobj",    gamma=1.00, chi_ratio_gpu=smooth_rel),
        P65Spec(name="P65_B_ChiCtx_TwoObj_G100",      mode="static_twoobj",    gamma=1.00, chi_ratio_gpu=chi_rel),
        P65Spec(name="P65_C_ChiCtx_TwoObj_G150",      mode="static_twoobj",    gamma=1.50, chi_ratio_gpu=chi_rel),
        P65Spec(name="P65_D_PureLiveProv_TwoObj_G150", mode="pure_live_twoobj", gamma=1.50),
        P65Spec(name="P65_E_LiveProv_ChiCtx_G100",    mode="live_chi_twoobj",  gamma=1.00, chi_ratio_gpu=chi_rel),
        P65Spec(name="P65_F_LiveProv_ChiCtx_G150",    mode="live_chi_twoobj",  gamma=1.50, chi_ratio_gpu=chi_rel),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: Critic #71 Airtight Zero-Collider Out-Of-Sample X-Ray (`PLE`-Matched + Canary!)
# ---------------------------------------------------------------------------

def _find_content_span_p65(p_ids: List[int], tok: Any) -> Tuple[int, int]:
    """Fixed user-turn extraction + fixed Japanese (`一言だけで`), Chinese, FR/DE/ES/EN boilerplate stripping."""
    L_i = len(p_ids)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    p_s = min(3, max(0, L_i - 2)); p_e = L_i - 1
    if isinstance(im_start_id, int) and im_start_id >= 0 and isinstance(im_end_id, int) and im_end_id >= 0:
        starts = [i for i, t in enumerate(p_ids) if int(t) == im_start_id]
        user_st = None
        for st in starts:
            if st + 1 < L_i and "user" in tok.decode([int(p_ids[st + 1])], skip_special_tokens=False).lower():
                user_st = st; break
        if user_st is None and len(starts) >= 2: user_st = starts[-2]
        elif user_st is None and starts: user_st = starts[0]
        if user_st is not None:
            p_s = min(L_i - 1, user_st + 2)
            if p_s < L_i and tok.decode([int(p_ids[p_s])], skip_special_tokens=False) in ("\n", "\r\n", " "):
                p_s = min(L_i - 1, p_s + 1)
            for idx in range(p_s, L_i):
                if int(p_ids[idx]) == im_end_id:
                    p_e = idx; break
    sub_txt = tok.decode(p_ids[p_s:p_e], skip_special_tokens=False)
    for marker in ("Answer with", "Reply with", "Antworte", "Réponds", "Responde", "一言だけで", "都市名のみ", "一語で", "答えてください", "只回答", "一个词"):
        pos_m = sub_txt.find(marker)
        if pos_m > 4:
            trimmed = tok.encode(sub_txt[:pos_m], add_special_tokens=False)
            p_e = min(p_e, p_s + max(1, len(trimmed)))
            break
    if p_e <= p_s:
        p_e = min(L_i, p_s + 1)
    return p_s, p_e


def _oos_control_residualize(vals: List[float], covs: List[List[float]], ctrl_idx: List[int]) -> List[float]:
    """
    Critic #71 Out-Of-Sample Control-Only OLS Residualization (BANS pooled-120 collider bias!):
      Fits ridge-stabilized linear regression ONLY on `ctrl_idx` (`ET_W + HT_W + NullLen + NullFluff`),
      then subtracts `X_all @ beta_ctrl` from ALL 120 prompts!
    """
    y = torch.tensor(vals, dtype=torch.float64)
    n = len(vals)
    cols = [torch.ones(n, dtype=torch.float64)]
    for c in covs:
        cv = torch.tensor(c, dtype=torch.float64)
        mu = cv[ctrl_idx].mean(); sd = cv[ctrl_idx].std(unbiased=False).clamp_min(1e-8)
        cols.append((cv - mu) / sd)
    X = torch.stack(cols, dim=1)  # [n, p]
    Xc = X[ctrl_idx]; yc = y[ctrl_idx]
    p = X.shape[1]
    reg = torch.eye(p, dtype=torch.float64) * 1e-4; reg[0, 0] = 0.0
    beta = torch.linalg.solve(Xc.T @ Xc + reg, Xc.T @ yc)
    return (y - X @ beta).tolist()


@torch.no_grad()
def _compute_matched_static_iso_table_p65(
    engine: Any,
    uniq_tids: List[int],
    r_pref18: torch.Tensor,            # [2, 18]
    chi_maps: Dict[str, torch.Tensor], # name -> [R, E] on GPU
    ple_off: bool,
    chunk_u: int = 128,
) -> Dict[str, Dict[int, float]]:
    """
    Critic #71 `PLE`-Matched & Multi-Position (`pos = 6, 12, 18` averaged!) Static Token-ID Table:
      Eliminates both the Phase 64 `PLE` mismatch AND the fixed `pos=3` mismatch!
    """
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    log_maps = {nm: ten.float().clamp_min(1e-4).log() for nm, ten in chi_maps.items()}
    acc_all = {nm: {int(t): 0.0 for t in uniq_tids} for nm in chi_maps}
    pos_list = (6, 12, 18)
    for P in pos_list:
        rp = r_pref18[:, :P].to(dev, dtype=torch.long)  # [2, P]
        K = int(rp.shape[0]); L_seq = P + 1
        for c0 in range(0, len(uniq_tids), chunk_u):
            sub = uniq_tids[c0 : min(len(uniq_tids), c0 + chunk_u)]
            bs = len(sub); B_eff = bs * K
            pt_c = torch.cat([rp.unsqueeze(0).expand(bs, K, P).reshape(B_eff, P),
                              torch.tensor(sub, dtype=torch.long, device=dev).repeat_interleave(K).unsqueeze(1)], dim=1)
            am_c = torch.ones((B_eff, L_seq), dtype=torch.long, device=dev)
            pe_c, idx_m_c, conv_m_c = engine._make_pos_and_masks(pt_c, am_c, cache=None)
            h = engine.embed_tokens(pt_c).repeat(1, 1, HC)
            acc = {nm: torch.zeros(bs, device=dev) for nm in chi_maps}
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(pt_c, h, engine.embed_tokens.weight).to(engine.dtype)
                ai, ha, ainj = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m_c) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe_c, attention_mask=idx_m_c, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(B_eff * L_seq, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, _, _, st_m = _eval_moe_p65(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
                assert st_m is not None
                rl_last = st_m["rl"].view(B_eff, L_seq, -1)[:, -1, :]
                tv, ti = torch.topk(rl_last, k=int(engine.moe_nf4[L].top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)
                for nm, lm in log_maps.items():
                    acc[nm] += (tw * lm[L][ti]).sum(dim=-1).view(bs, K).mean(dim=1) / float(R)
                h = hm + ((mo + sh).view(B_eff, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            for nm in chi_maps:
                vs = acc[nm].cpu().tolist()
                for tid, v in zip(sub, vs):
                    acc_all[nm][int(tid)] += float(v) / float(len(pos_list))
    return acc_all


@torch.no_grad()
def run_p65_xray_oos_killtest(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p65: Dict[str, Any],
    mlp_one_plus: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Critic #71 Airtight Zero-Collider X-Ray (`PLE=ON` & `PLE=OFF`):
      - Evaluates `ChiCtx`, `SmoothBind`, `PureLive_BetaLoc` (0 static table!), `Live_ChiBeta`, AND `Canary_NegPos`!
      - Uses `PLE`-matched multi-pos `StaticIso` + Out-of-Sample Control-Only OLS (`ET_W + HT_W + NullLen + NullFluff`)!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    spans: List[Tuple[int, int]] = []; content_lens: List[float] = []; repeat_fracs: List[float] = []; canary_negpos: List[float] = []
    uniq_tids = set()
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        cs, ce = _find_content_span_p65(ids, tok)
        spans.append((cs, ce)); sub = ids[cs:ce]
        uniq_tids.update(int(t) for t in sub)
        content_lens.append(float(len(sub)))
        repeat_fracs.append(1.0 - len(set(sub)) / max(1, len(sub)))
        canary_negpos.append(-0.5 * float(cs + ce - 1))

    chi_maps = {"Chi": calib_p65["chi_rel"].to(dev), "Smooth": calib_p65["smooth_bind_rel"].to(dev)}
    iso_tbl = _compute_matched_static_iso_table_p65(engine, sorted(uniq_tids), calib_p65["r_pref18"], chi_maps, ple_off=ple_off, chunk_u=128)
    log_maps = {nm: ten.float().clamp_min(1e-4).log() for nm, ten in chi_maps.items()}

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); am_fp32 = am_f.float(); act_flat = am.reshape(-1) == 1
    live_bt = {nm: torch.zeros((B, max_L), device=dev) for nm in ("Chi", "Smooth", "PureBeta", "LiveChiBeta")}
    ple_prompt_norm = torch.zeros(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    # Track exact FP32 `h_loc_raw = h_tok + h_ple + h_moe` vs `h_ctx_raw = h_attn_sh` for live provenance audit!
    h_loc = h.float().clone()
    h_ctx = torch.zeros_like(h_loc)

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            ple_prompt_norm = (d_ple.float().norm(dim=-1) * am.float()).sum(dim=1) / am.float().sum(dim=1).clamp_min(1.0)
            h = (h + d_ple) * am_f
            h_loc = (h_loc + d_ple.float()) * am_fp32
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_inj
        h_ctx = (h_ctx + ao_inj.float()) * am_fp32
        mi, (mi_loc, _), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_loc, h_ctx), mlp_one_plus[L])
        mf = mi.reshape(B * max_L, D); mf_loc = mi_loc.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _, _, st_m = _eval_moe_p65(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False, return_rl=True)
        rl_f = F.linear(mf.float(), lay.mlp.gate.weight.float())
        beta_all = _compute_beta_loc_from_split(mf_loc, rl_f, lay.mlp.gate.weight, L, None, exact_m1=False)
        tv, ti = torch.topk(rl_f, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        b_sel = torch.gather(beta_all, 1, ti)
        live_bt["Chi"] += (tw * log_maps["Chi"][L][ti]).sum(dim=-1).view(B, max_L) / float(R)
        live_bt["Smooth"] += (tw * log_maps["Smooth"][L][ti]).sum(dim=-1).view(B, max_L) / float(R)
        # Note: `1 - beta_loc` = contextual provenance share (higher = more contextual!)
        live_bt["PureBeta"] += (tw * (1.0 - b_sel)).sum(dim=-1).view(B, max_L) / float(R)
        # Live Chi-weighted contextual score: higher `log(chi)` when local-driven -> `-2*beta*relu(-log(chi))`
        live_bt["LiveChiBeta"] += (tw * (2.0 * b_sel * log_maps["Chi"][L][ti].clamp(max=0.0))).sum(dim=-1).view(B, max_L) / float(R)

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        h_ctx = (h_ctx + sh_inj.float()) * am_fp32
        h_loc = (h_loc + mo_inj.float()) * am_fp32

    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    # Control-only indices for Critic #71 Out-Of-Sample residualization (`ET_W + HT_W + NullLen + NullFluff`)!
    ctrl_grps = {"et_w", "ht_w", "null_len", "null_fluff", "triv_w_easy", "triv_w_hard"}
    ctrl_idx = sorted(set(pairs["NullLen_vs_ETW"][0] + pairs["NullLen_vs_ETW"][1] + pairs["NullFluff_vs_ETW"][0] + pairs["NullFluff_vs_ETW"][1] + pairs["ER_W_vs_HT_W"][1]))
    assert len(ctrl_idx) >= 24, f"Too few OOS control prompts: {len(ctrl_idx)}"

    tok_lens = [float(p["tok_len"]) for p in probes120]
    ple_norms = ple_prompt_norm.cpu().tolist()
    cov_base = [tok_lens, content_lens, repeat_fracs, canary_negpos] + ([ple_norms] if not ple_off else [])

    aurocs: Dict[str, Any] = {}; oos_resid: Dict[str, Any] = {}
    # Canary check first!
    aurocs["Canary_NegPos"] = score_xray_11pairs_p63(canary_negpos, pairs)
    oos_resid["Canary_NegPos"] = score_xray_11pairs_p63(_oos_control_residualize(canary_negpos, [tok_lens, content_lens, repeat_fracs], ctrl_idx), pairs)

    for nm in ("Chi", "Smooth"):
        M_bt = live_bt[nm].cpu()
        live_c = []; iso_c = []; delta_c = []; last_v = []
        for bi, pr in enumerate(probes120):
            cs, ce = spans[bi]; ids_c = pr["p_ids"][cs:ce]
            lv = float(M_bt[bi, cs:ce].mean().item())
            iv = sum(iso_tbl[nm][int(t)] for t in ids_c) / max(1, len(ids_c))
            live_c.append(lv); iso_c.append(iv); delta_c.append(lv - iv)
            last_v.append(float(M_bt[bi, int(last_idx[bi].item())].item()))
        assert len(set(round(v, 5) for v in iso_c)) > 10
        for tag, vs, cov in (
            (f"Content_{nm}_Live",      live_c,  cov_base + [iso_c]),
            (f"Content_{nm}_StaticIso", iso_c,   cov_base),
            (f"Content_{nm}_DeltaCtx",  delta_c, cov_base),
            (f"Last_{nm}_Live",         last_v,  cov_base + [iso_c]),
        ):
            aurocs[tag] = score_xray_11pairs_p63(vs, pairs)
            oos_resid[tag] = score_xray_11pairs_p63(_oos_control_residualize(vs, cov, ctrl_idx), pairs)

    for nm in ("PureBeta", "LiveChiBeta"):
        M_bt = live_bt[nm].cpu()
        c_v = [float(M_bt[bi, spans[bi][0] : spans[bi][1]].mean().item()) for bi in range(B)]
        l_v = [float(M_bt[bi, int(last_idx[bi].item())].item()) for bi in range(B)]
        for tag, vs in ((f"Content_{nm}", c_v), (f"Last_{nm}", l_v)):
            aurocs[tag] = score_xray_11pairs_p63(vs, pairs)
            oos_resid[tag] = score_xray_11pairs_p63(_oos_control_residualize(vs, cov_base, ctrl_idx), pairs)

    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "n_oos_ctrl": len(ctrl_idx), "aurocs": aurocs, "oos_resid_aurocs": oos_resid}


# ---------------------------------------------------------------------------
# 7. Part 0: Exact 8-Component Conserved DLA (`p_tok0` + `top1` + `cc_err`!)
# ---------------------------------------------------------------------------

def _init_5ch(h_bf16: torch.Tensor) -> List[torch.Tensor]:
    z = torch.zeros_like(h_bf16, dtype=torch.float32)
    return [h_bf16.float().clone(), z.clone(), z.clone(), z.clone(), z.clone()]  # tok, ple, attn_sh, moe_ctx, moe_mem


@torch.no_grad()
def run_exact_8comp_dla_p65(
    engine: Any,
    spec: Optional[P65Spec],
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
    use_5ch = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")
    use_live_mlp = mode in ("pure_live_twoobj", "live_chi_twoobj")

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ch_l = [_init_5ch(h_l[bi]) for bi in range(B)] if use_5ch else None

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
            if ch_l is not None and is_dn:
                assert spec is not None
                ai_b, ai_chs5, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), attn_1p[L])
                ai_v_b = _make_dn_v_input_p65(ai_b, ai_chs5, spec)  # type: ignore[arg-type]
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float(((sum(ai_chs5) - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p65(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, return_decomp=True)
                assert dec is not None
                max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[2, bi] += ainj_last * ao_b[0, -1].float().unsqueeze(0)

            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None: ch_l[bi][2] = ch_l[bi][2] + ao_inj.float()

            if use_live_mlp and ch_l is not None:
                h_loc_b = ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][4]
                h_ctx_b = ch_l[bi][2] + ch_l[bi][3]
                mi_b, (mi_loc_b, mi_ctx_b), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (h_loc_b, h_ctx_b), mlp_1p[L])
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float((((mi_loc_b + mi_ctx_b) - mi_b.float()).norm() / mi_b.float().norm().clamp_min(1e-8)).item()))
                mf_loc_p.append(mi_loc_b.reshape(slens[bi], D))
            else:
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)

            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)

        mo_all, mo_cf, mo_mf, _ = _eval_moe_p65(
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
                    ch_l[bi][3] = ch_l[bi][3] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][4] = ch_l[bi][4] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
    eff_s = g_mix * inv_rms * w_eff
    C8_out = (eff_s.unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA cons failed: tot={tot_err} dn={max_dn_err} cc={max_cc_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1)
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item())
        p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05, f"Zero-margin DLA item: {pr['id']} ex={ex_m}"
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
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]} for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_FP", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 8. Part 2 `TRAIN-36` Evaluator & Bit-Exact `Gate-0 == 0.0` Part 3 Decode
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p65(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P65Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_5ch = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")
    use_live_mlp = mode in ("pure_live_twoobj", "live_chi_twoobj")

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_5ch(h) if use_5ch else None
    dn_l2s: List[float] = []; moe_l2s: List[float] = []; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if chs is not None: chs[1] = (chs[1] + d_ple.float()) * am_fp32

        if chs is not None and is_dn:
            assert spec is not None
            ai, ai_chs5, ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
            ai_v = _make_dn_v_input_p65(ai, ai_chs5, spec)  # type: ignore[arg-type]
            if L in (0, R - 2):
                max_cc_err = max(max_cc_err, float(((sum(ai_chs5) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item()))
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h); ai_v = None

        if is_dn:
            ao, _, l2_dn = _run_deltanet_p65(lay.linear_attn, ai, None, conv_m, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt)
            dn_l2s.append(l2_dn)
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        if chs is not None: chs[2] = (chs[2] + ao_inj.float()) * am_fp32

        mf_loc = None
        if use_live_mlp and chs is not None:
            h_loc = chs[0] + chs[1] + chs[4]
            h_ctx = chs[2] + chs[3]
            mi, (mi_loc, mi_ctx), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_loc, h_ctx), mlp_1p[L])
            if L in (0, R - 1):
                max_cc_err = max(max_cc_err, float((((mi_loc + mi_ctx)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item()))
            mf_loc = mi_loc.reshape(B * max_L, D)
        else:
            mi, hm, mj = lay.mlp_hyper_connection(hpa)

        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, mo_cf, mo_mf, st_m = _eval_moe_p65(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc,
            active_mask=batch["act_flat"], track_stats=True, exact_m1=False,
        )
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None:
            chs[2] = (chs[2] + sh_inj.float()) * am_fp32
            if mo_cf is not None and mo_mf is not None:
                chs[3] = (chs[3] + (mo_cf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32
                chs[4] = (chs[4] + (mo_mf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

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
        "mean_dn_l2": round(sum(dn_act) / max(1, len(dn_act)), 4),
        "mean_moe_l2": round(sum(moe_l2s) / max(1, len(moe_l2s)), 4),
        "max_layer_moe_l2": round(max(moe_l2s), 5), "min_layer_moe_l2": round(min(moe_l2s), 5),
        "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_p59_rcm(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p65(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P65Spec],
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
    use_5ch = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")
    use_live_mlp = mode in ("pure_live_twoobj", "live_chi_twoobj")

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l = [_init_5ch(h_list[bi]) for bi in range(B_orig)] if use_5ch else None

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
            if ch_l is not None and is_dn:
                assert spec is not None
                ai_b, ai_chs5, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_list[bi], tuple(ch_l[bi]), attn_1p[L])
                ai_v_b = _make_dn_v_input_p65(ai_b, ai_chs5, spec)  # type: ignore[arg-type]
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi]); ai_v_b = None
            ao_b = (_run_deltanet_p65(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                    if is_dn else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0])
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None: ch_l[bi][2] = ch_l[bi][2] + ao_inj.float()
            if use_live_mlp and ch_l is not None:
                mi_b, (mi_loc_b, _), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][4], ch_l[bi][2] + ch_l[bi][3]), mlp_1p[L])
                mf_loc_p.append(mi_loc_b.reshape(seq_lens[bi], D))
            else:
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))

        mo_all, mo_cf, mo_mf, _ = _eval_moe_p65(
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
                    ch_l[bi][3] = ch_l[bi][3] + (mc_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][4] = ch_l[bi][4] + (mm_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
        chs = _init_5ch(h) if use_5ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                h = h + d_ple
                if chs is not None: chs[1] = chs[1] + d_ple.float()
            if chs is not None and is_dn:
                assert spec is not None
                if B_cur == 1:
                    a_i, a_chs5, ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
                else:
                    al, hl, il = [], [], []; cl = [[] for _ in chs]
                    for bi in range(B_cur):
                        a1, c1, h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], tuple(c[bi : bi + 1] for c in chs), attn_1p[L])
                        al.append(a1); hl.append(h1); il.append(i1)
                        for ci, cv in enumerate(c1): cl[ci].append(cv)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                    a_chs5 = tuple(torch.cat(cvl, 0) for cvl in cl)
                a_v = _make_dn_v_input_p65(a_i, a_chs5, spec)  # type: ignore[arg-type]
            else:
                if B_cur == 1: a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None
            ao = (_run_deltanet_p65(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=a_v)[0]
                  if is_dn else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0])
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + ao_inj
            if chs is not None: chs[2] = chs[2] + ao_inj.float()

            mf_loc = None
            if use_live_mlp and chs is not None:
                h_loc_s = chs[0] + chs[1] + chs[4]; h_ctx_s = chs[2] + chs[3]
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
            mo, mo_cf, mo_mf, _ = _eval_moe_p65(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc, exact_m1=True)
            sh_inj = (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            mo_inj = (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = hm + sh_inj + mo_inj
            if chs is not None:
                chs[2] = chs[2] + sh_inj.float()
                if mo_cf is not None and mo_mf is not None:
                    chs[3] = chs[3] + (mo_cf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                    chs[4] = chs[4] + (mo_mf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p65(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P65Spec], attn_1p: List[bool], mlp_1p: List[bool]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_5ch = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")
    use_live_mlp = mode in ("pure_live_twoobj", "live_chi_twoobj")
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    chs = _init_5ch(h) if use_5ch else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if chs is not None: chs[1] = chs[1] + d_ple.float()
        if chs is not None and is_dn:
            assert spec is not None
            a_i, a_chs5, ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), attn_1p[L])
            a_v = _make_dn_v_input_p65(a_i, a_chs5, spec)  # type: ignore[arg-type]
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None
        ao = (_run_deltanet_p65(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=a_v)[0]
              if is_dn else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=cache)[0])
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
        if chs is not None: chs[2] = chs[2] + ao_inj.float()
        mf_loc = None
        if use_live_mlp and chs is not None:
            mi, (mi_loc, _), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (chs[0] + chs[1] + chs[4], chs[2] + chs[3]), mlp_1p[L])
            mf_loc = mi_loc.reshape(1, D)
        else:
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        mo, mo_cf, mo_mf, _ = _eval_moe_p65(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, mf_loc=mf_loc, exact_m1=True)
        sh_inj = (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = hm + sh_inj + mo_inj
        if chs is not None:
            chs[2] = chs[2] + sh_inj.float()
            if mo_cf is not None and mo_mf is not None:
                chs[3] = chs[3] + (mo_cf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                chs[4] = chs[4] + (mo_mf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p65(engine: Any, pad_item: Dict[str, Any], spec: Optional[P65Spec], attn_1p: List[bool], mlp_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p65(engine, [p_ids], spec, attn_1p, mlp_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p65(engine, ti, p2, cr, spec, attn_1p, mlp_1p), dim=-1).cpu())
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
def score_eval_exact_p65(engine: Any, items: List[Dict[str, Any]], spec: Optional[P65Spec], attn_1p: List[bool], mlp_1p: List[bool]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_5ch = mode in ("static_twoobj", "pure_live_twoobj", "live_chi_twoobj")
    use_live_mlp = mode in ("pure_live_twoobj", "live_chi_twoobj")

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
        ch_l = [_init_5ch(h_l[bi]) for bi in range(Bc)] if use_5ch else None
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
                if ch_l is not None and is_dn:
                    assert spec is not None
                    ai_b, ai_chs5, ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), attn_1p[L])
                    ai_v_b = _make_dn_v_input_p65(ai_b, ai_chs5, spec)  # type: ignore[arg-type]
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None
                ao_b = (_run_deltanet_p65(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                        if is_dn else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0])
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
                if ch_l is not None: ch_l[bi][2] = ch_l[bi][2] + ao_inj.float()
                if use_live_mlp and ch_l is not None:
                    mi_b, (mi_loc_b, _), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (ch_l[bi][0] + ch_l[bi][1] + ch_l[bi][4], ch_l[bi][2] + ch_l[bi][3]), mlp_1p[L])
                    mf_loc_p.append(mi_loc_b.reshape(slens[bi], D))
                else:
                    mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            mo_all, mo_cf, mo_mf, _ = _eval_moe_p65(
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
                        ch_l[bi][3] = ch_l[bi][3] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                        ch_l[bi][4] = ch_l[bi][4] + (mm_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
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


def _make_matched_null_spec_p65(w_spec: P65Spec, seed: int, R: int, E: int, dev: torch.device) -> P65Spec:
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 65)
    perms = torch.stack([torch.randperm(E, generator=g) for _ in range(R)], dim=0).to(dev)
    if w_spec.mode == "static_twoobj":
        assert w_spec.chi_ratio_gpu is not None
        ct = torch.stack([w_spec.chi_ratio_gpu[L].index_select(0, perms[L]) for L in range(R)], dim=0)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", chi_ratio_gpu=ct, reverse=False)
    if w_spec.mode == "pure_live_twoobj":
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_perm_gpu=perms, reverse=False)
    if w_spec.mode == "live_chi_twoobj":
        assert w_spec.chi_ratio_gpu is not None
        ct = torch.stack([w_spec.chi_ratio_gpu[L].index_select(0, perms[L]) for L in range(R)], dim=0)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", chi_ratio_gpu=ct, null_perm_gpu=perms, reverse=False)
    return w_spec


def _make_jitter05_spec_p65(w_spec: P65Spec, R: int, E: int, dev: torch.device) -> P65Spec:
    g = torch.Generator(device="cpu").manual_seed(65505)
    if w_spec.mode in ("static_twoobj", "live_chi_twoobj"):
        assert w_spec.chi_ratio_gpu is not None
        ln_c = w_spec.chi_ratio_gpu.float().clamp_min(1e-4).log()
        ns = torch.randn(ln_c.shape, generator=g, dtype=torch.float32).to(dev)
        ns = ns * (0.05 * float(ln_c.norm().item()) / float(ns.norm().clamp_min(1e-12).item()))
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", chi_ratio_gpu=(ln_c + ns).exp().clamp_min(1e-4))
    if w_spec.mode == "pure_live_twoobj":
        # Since `z_loc - z_ctx` has std ~ sqrt(2) per `(L, t)` across `E` experts, exact 5% RMS jitter = `0.05 * sqrt(2)`!
        ns = torch.randn((R, E), generator=g, dtype=torch.float32).to(dev)
        ns = ns * (0.05 * math.sqrt(2.0) / float(ns.std(unbiased=False).clamp_min(1e-12).item()))
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", live_jitter_gpu=ns)
    return w_spec


def run_strict_5controls_p65(
    engine: Any,
    batch_t36: Dict[str, Any],
    w_spec: P65Spec,
    w_res: Dict[str, Any],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """Critic #71 Strict Non-Weakened 4 Part-2 Anti-Mirage Controls (`REV`, `NULL3`, `ISO_Layer`, `JITTER05`)!"""
    dev = engine.device; R = int(engine.R); E = int(engine.moe_nf4[0].gu_packed.shape[0])
    rev_spec = dataclasses.replace(w_spec, name=f"REV_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p65(engine, batch_t36, rev_spec, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p65(w_spec, sd, R, E, dev)
        null_rs.append(eval_train36_p65(engine, batch_t36, nsp, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P65Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p65(engine, batch_t36, iso_spec, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)

    jit_spec = _make_jitter05_spec_p65(w_spec, R, E, dev)
    r_jit = eval_train36_p65(engine, batch_t36, jit_spec, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    # Critic #71 STRICT non-weakened gates!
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
def run_full_part3_audit_p65(
    engine: Any,
    spec: P65Spec,
    rev_spec: P65Spec,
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
    """Full Unredacted Part-3 Audit (Gate-0 == 0.000000, all25_items, max_triv_rep4, PAD2200, GLk64, Tool7, CAL1/2)!"""
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]

    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p65(engine, [p_short, p_long], spec, attn_1p, mlp_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p65(engine, [p_short], spec, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p65(engine, [p_long],  spec, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert l_fus is not None and l_b0 is not None and l_b1 is not None
    d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
    g0 = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
          "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
    print(f"  [GATE0] {spec.name}: {g0}", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p65(engine, eval_suite + fp_items, spec, attn_1p, mlp_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}
    w_pad = eval_pad2200_exact_p65(engine, pad_item, spec, attn_1p, mlp_1p, eos_ids, pad_id)

    # Tool7 + CAL1/2
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p65(engine, cal_pids, spec, attn_1p, mlp_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p65(tp["id"], t_s, r4)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc_det = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :])}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": td_det, "fict_cal": fc_det}

    rev_rows = score_eval_exact_p65(engine, eval_suite, rev_spec, attn_1p, mlp_1p)
    rev_e25 = _summarize_eval25(rev_rows)

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p65(engine, all_pids, spec, attn_1p, mlp_1p, eos_ids, pad_id, all_caps)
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
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']} R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f} FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={en_lk+ml_lk+yr_lk}/13 (hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: r4={fv['rep4']:.3f} | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 9. Mandatory Local CPU `--smoke` Test (Tests ALL Critic #71 + Visionary #63 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 65 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(65)

    # 1. Zero-oracle-leak signature assertion!
    sig_params = list(inspect.signature(build_p65_preregistered_candidates).parameters.keys())
    assert sig_params == ["calib_p65", "dev"], f"Oracle leak risk: {sig_params}"

    # 2. Fixed `TD5_WordProblem_Calc` XML regex check!
    assert grade_tool_decision_p65("TD5_WordProblem_Calc", "<function=calc><parameter=expr>13*7-12</parameter></function>", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p65("TD2_Arith_Calc", "<function=calc><parameter=calc>13 * 7</parameter></function>", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p65("TD1_ClosedBook_Lookup", "The capital of Ecuador is Quito.", 0.0)[0] is False

    # 3. Exact `y_ctx + y_mem == y_total`, `gamma=0.0` exact identity, `FWD <-> REV` symmetry, `exact_m1 N=1==N=24`, Frob jitter, distinct nulls!
    R, E, D, K_top = 4, 16, 32, 2
    chi_raw = torch.rand(R, E) * 0.8 + 0.1
    chi_rel = _layer_norm_ratio(chi_raw)
    cands = build_p65_preregistered_candidates({"chi_rel": chi_rel, "smooth_bind_rel": chi_rel}, torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 32, D) * 0.2; self.dn_packed = torch.randn(E, D, 16) * 0.2
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D); mf_loc = torch.randn(24, D) * 0.5
    y_raw, _, _, _ = _eval_moe_p65(moe, mf, w_gate, 0, None, exact_m1=True)

    for sp in cands:
        # `gamma=0.0` exact identity!
        sp0 = dataclasses.replace(sp, gamma=0.0)
        y0, yc0, ym0, _ = _eval_moe_p65(moe, mf, w_gate, 0, sp0, mf_loc=mf_loc, exact_m1=True)
        assert yc0 is not None and ym0 is not None
        assert float((y0 - y_raw).abs().max().item()) < 1e-5, f"gamma=0 identity failed on {sp.name}"
        assert float(((yc0 + ym0) - y0).abs().max().item()) < 1e-5, f"y_ctx + y_mem conservation failed on {sp.name}"

        # `exact_m1` `N=24` vs `N=1` (fixed `chunk_n=32` padding)!
        y24, yc24, ym24, st24 = _eval_moe_p65(moe, mf, w_gate, 0, sp, mf_loc=mf_loc, track_stats=True, exact_m1=True)
        y1, _, _, _ = _eval_moe_p65(moe, mf[5:6], w_gate, 0, sp, mf_loc=mf_loc[5:6], exact_m1=True)
        assert float((y24[5:6] - y1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"
        assert yc24 is not None and ym24 is not None and float(((yc24 + ym24) - y24).abs().max().item()) < 1e-5

        # Exact `FWD <-> REV` mirror symmetry on `beta_loc` and `rho`!
        sp_rev = dataclasses.replace(sp, reverse=True)
        _, ycr, ymr, _ = _eval_moe_p65(moe, mf, w_gate, 0, dataclasses.replace(sp_rev, gamma=0.0), mf_loc=mf_loc, exact_m1=True)
        assert ycr is not None and ymr is not None
        assert float((ycr - ym0).abs().max().item()) < 1e-5 and float((ymr - yc0).abs().max().item()) < 1e-5, f"REV mirror failed on {sp.name}"

        # Distinct 3-seed nulls!
        n41 = _make_matched_null_spec_p65(sp, 41, R, E, torch.device("cpu"))
        n42 = _make_matched_null_spec_p65(sp, 42, R, E, torch.device("cpu"))
        yn1, _, _, _ = _eval_moe_p65(moe, mf, w_gate, 0, n41, mf_loc=mf_loc, exact_m1=True)
        yn2, _, _, _ = _eval_moe_p65(moe, mf, w_gate, 0, n42, mf_loc=mf_loc, exact_m1=True)
        assert float((yn1 - yn2).abs().max().item()) > 1e-4, f"Degenerate nulls on {sp.name}"

        # Exact 5% Frobenius jitter!
        j_sp = _make_jitter05_spec_p65(sp, R, E, torch.device("cpu"))
        if j_sp.chi_ratio_gpu is not None and sp.chi_ratio_gpu is not None:
            d_rel = float(((j_sp.chi_ratio_gpu.log() - sp.chi_ratio_gpu.log()).norm() / sp.chi_ratio_gpu.log().norm()).item())
            assert abs(d_rel - 0.05) < 1e-4, f"Frobenius log-chi jitter mismatch: {d_rel}"
        else:
            assert j_sp.live_jitter_gpu is not None
            assert abs(float(j_sp.live_jitter_gpu.std(unbiased=False).item()) - 0.05 * math.sqrt(2.0)) < 1e-4

    # 4. Exact 5-channel `_make_dn_v_input_p65` `gamma=0` identity + `h_ple` untouched symmetry!
    c5 = tuple(torch.randn(1, 5, D) * 0.3 for _ in range(5))
    af = sum(c5)
    assert float((_make_dn_v_input_p65(af, c5, P65Spec("t", "static_twoobj", gamma=0.0)) - af).abs().max().item()) < 1e-5
    # `h_ple` perturbation passes through 100% identically regardless of `gamma`!
    dp = torch.randn(1, 5, D)
    v_a = _make_dn_v_input_p65(af, c5, P65Spec("t", "static_twoobj", gamma=1.5))
    v_b = _make_dn_v_input_p65(af + dp, (c5[0], c5[1] + dp, c5[2], c5[3], c5[4]), P65Spec("t", "static_twoobj", gamma=1.5))
    assert float(((v_b - v_a) - dp).abs().max().item()) < 1e-5, "h_ple not 100% symmetric in DN V!"

    # 5. Matched-tail `S_NULLCTX` invariants!
    s_t = torch.randint(10, 500, (8, 36)); s_t[:, 5::3] = 777
    sn = _build_matched_tail_nullctx(s_t, torch.arange(1000, 1500), torch.arange(2000, 2500), seed=9)
    assert torch.equal(sn[:, :4], s_t[:, :4]) and torch.equal(sn[:, 25:36], s_t[:, 25:36])
    assert not torch.equal(sn[:, 4:25], s_t[:, 4:25])

    print("[SMOKE] ALL Phase 65 CPU checks PASSED (0 oracle leaks, TD5 XML fixed, gamma=0 identity, 5-ch h_ple symmetry, REV mirror exact, exact_m1==0.0, Frob J05==0.05, distinct nulls, S_NULLCTX exact)!")


# ---------------------------------------------------------------------------
# 10. Main Orchestrator (Incremental Atomic JSON Checkpoints After Every Stage!)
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
    set_exact_det(); torch.manual_seed(65)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase65_chictx_liveprov_twoobj.json"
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
    # PART 1a: Strictly Zero-Text, Zero-PLE Matched-Tail `Chi_Ctx` + `SmoothBind`
    # =========================================================================
    t_1a = time.time()
    calib_p65 = compute_or_load_p65_chictx_calib(engine, out_dir / "p65_chictx_m128.pt", M=128, seed=65001)
    assert list(inspect.signature(build_p65_preregistered_candidates).parameters.keys()) == ["calib_p65", "dev"]
    prereg_cands = build_p65_preregistered_candidates(calib_p65, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] Matched-Tail Chi_Ctx ready in {p1a_s}s | diag={calib_p65['diag']}", flush=True)

    # Safe to load read-only oracles AFTER all 6 candidates are frozen!
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_cache_p = out_dir / "p19_enc_suite.pt"
    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite()
        enc_suite = encode_phase11_suite(engine, eos_id_enc)
        kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite: it["leak_kws"] = kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    payload: Dict[str, Any] = {
        "phase": "phase65_chictx_liveprov_twoobj",
        "part1a_calib": {"elapsed_s": p1a_s, "diag": calib_p65["diag"]},
    }

    # =========================================================================
    # PART 1b: Critic #71 Zero-Collider Out-Of-Sample X-Ray (`PLE`-Matched + Canary!)
    # =========================================================================
    t_1b = time.time()
    xr_ple1 = run_p65_xray_oos_killtest(engine, probes120, calib_p65, mlp_1p, pad_id, ple_off=False)
    xr_ple0 = run_p65_xray_oos_killtest(engine, probes120, calib_p65, mlp_1p, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b] Critic #71 OOS Zero-Collider X-Ray done in {p1b_s}s:", flush=True)
    for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
        print(f"  --- OOS X-Ray {tag} (n_ctrl={xr['n_oos_ctrl']}; prints BOTH raw & OOS-resid Fl/Ln!) ---", flush=True)
        for fn in ("Canary_NegPos", "Content_Chi_Live", "Content_Chi_StaticIso", "Content_Chi_DeltaCtx",
                   "Content_Smooth_DeltaCtx", "Content_PureBeta", "Content_LiveChiBeta", "Last_Chi_Live", "Last_PureBeta"):
            ad = xr["aurocs"][fn]; rad = xr["oos_resid_aurocs"][fn]
            bs = "*STRONG*" if ad["clean_all_strong"] else ""
            rbs = "*OOS_STRONG*" if rad["clean_all_strong"] else ""
            print(f"    {fn:23s}: RAW(WL={ad['WL_vs_TrivW']:.3f},OB={ad['OB_vs_TrivW']:.3f},MLnc={ad['MLR_NonCp_vs_MLT']:.3f},Fl={ad['NullFluff_vs_ETW']:.3f},Ln={ad['NullLen_vs_ETW']:.3f}) {bs} | "
                  f"OOS(WL={rad['WL_vs_TrivW']:.3f},OB={rad['OB_vs_TrivW']:.3f},MLnc={rad['MLR_NonCp_vs_MLT']:.3f},Fl={rad['NullFluff_vs_ETW']:.3f},Ln={rad['NullLen_vs_ETW']:.3f}) {rbs}", flush=True)
    payload["part1b_xray_oos"] = {"elapsed_s": p1b_s, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 0: Surgical 8-Comp Conserved DLA (`PAD_2200` + `TD1_FP` Non-Amplification!)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_p.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p65(engine, None, attn_1p, mlp_1p, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_p)

    for nm, sp in [
        ("P65_B_ChiCtx_G100",   prereg_cands[1]),
        ("P65_D_PureLive_G150", prereg_cands[3]),
        ("P65_E_LiveChi_G100",  prereg_cands[4]),
        ("P65_F_LiveChi_G150",  prereg_cands[5]),
        ("PLE0_P65_E_LiveChi",  dataclasses.replace(prereg_cands[4], ple_off=True)),
    ]:
        dla_runs[nm] = run_exact_8comp_dla_p65(engine, sp, attn_1p, mlp_1p, dla_prompts, assert_nonzero_t36=False)
    for nm, r_d in dla_runs.items():
        gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
        td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
        print(f"[P0] {nm:20s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
              f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(pS={padk.get('DN_Past_Slow',0):+.2f},p={padk.get('p_tok0',0):.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
    p0_s = round(time.time() - t_p0, 2)
    payload["part0_dla_surgical"] = {"elapsed_s": p0_s, "runs": dla_runs}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Shootout + Paired `PLE=OFF` + Strict 5-Controls!
    # =========================================================================
    t_p2 = time.time()
    p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P65Spec] = {}
    for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P65Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
        r = eval_train36_p65(engine, batch_t36, sp, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2-REF] {nm:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p65(engine, batch_t36, sp, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)
        # Critic #71 anti-median-collapse smoothness assertion across all 40 layers!
        assert r["max_layer_moe_l2"] < 0.999, f"Layer median collapse detected on {sp.name}: max_layer_moe_l2={r['max_layer_moe_l2']}"
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:32s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f}[{r['min_layer_moe_l2']:.2f}..{r['max_layer_moe_l2']:.2f}] elig={r['elig_rcm']}", flush=True)

    prereg_names = [c.name for c in prereg_cands]
    w_ple1 = pick_part2_winner_p59(p2_res, prereg_names)
    ple0_targets = []
    for tn in [w_ple1, "P65_B_ChiCtx_TwoObj_G100", "P65_D_PureLiveProv_TwoObj_G150", "P65_E_LiveProv_ChiCtx_G100", "P65_F_LiveProv_ChiCtx_G150"]:
        if tn not in ple0_targets: ple0_targets.append(tn)
    for tn in ple0_targets:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p65(engine, batch_t36, sp0, attn_1p, mlp_1p, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:32s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p59(p2_res, list(cand_map.keys()))
    # Also identify deepest-trivia candidate with `WL_p >= 0.78 and OB0f >= 0.78` (gets ALL 5 strict controls too!)
    viable_deep = [cn for cn in cand_map if cn != eff_w_name and float(p2_res[cn]["WL_p"]) >= 0.78 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.78]
    deep_name = min(viable_deep, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if viable_deep else None

    audit_names = [eff_w_name] + ([deep_name] if deep_name is not None else [])
    controls_by_cand: Dict[str, Any] = {}
    for anm in audit_names:
        ctrl = run_strict_5controls_p65(engine, batch_t36, cand_map[anm], p2_res[anm], attn_1p, mlp_1p, o04_ir_n)
        controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
        controls_by_cand[anm]["_rev_spec"] = ctrl["rev_spec"]
        rv = ctrl["rev"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; gt = ctrl["gate"]
        print(f"[P2-CTRL] {anm}:", flush=True)
        print(f"    CAND: WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f}", flush=True)
        print(f"    REV : WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} | strict={gt['beat_rev_strict']}", flush=True)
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

    # Verify Raw35B Gate-0 first!
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    ps, pl = fp_items[0]["p_ids"], a8_pids[0]
    _, gf, _, lf, _ = greedy_zerobleed_exact_p65(engine, [ps, pl], None, attn_1p, mlp_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g0, _, l0, _ = greedy_zerobleed_exact_p65(engine, [ps], None, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g1, _, l1, _ = greedy_zerobleed_exact_p65(engine, [pl], None, attn_1p, mlp_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert lf is not None and l0 is not None and l1 is not None
    raw_g0 = {"fp0_exact_b1": bool(gf[0] == g0[0]), "arith0_exact_b1": bool(gf[1] == g1[0]),
              "fp0_max_abs_logit_diff": round(float((lf[0] - l0[0]).abs().max().item()), 6),
              "arith0_max_abs_logit_diff": round(float((lf[1] - l1[0]).abs().max().item()), 6)}
    print(f"  [GATE0] Raw35B: {raw_g0}", flush=True)
    assert raw_g0["fp0_exact_b1"] and raw_g0["arith0_exact_b1"] and raw_g0["fp0_max_abs_logit_diff"] < 1e-4 and raw_g0["arith0_max_abs_logit_diff"] < 1e-4

    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p65(
            engine, cand_map[anm], controls_by_cand[anm]["_rev_spec"],
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, mlp_1p, eos_ids, pad_id,
        )

    p3_s = round(time.time() - t_p3, 2)
    payload["part3_heldout"] = {"elapsed_s": p3_s, "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE65 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
