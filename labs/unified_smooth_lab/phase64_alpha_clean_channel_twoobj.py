#!/usr/bin/env python3
"""
Phase 64 — True Binding Alpha-Equivariance (`eta^2_bind = ReLU(eta^2_ptr - eta^2_rand)`)
           + Conserved 3-Way Clean-Channel `DeltaNet V` Provenance (`h = h_clean + h_break`)
           + Critic #70 Static-vs-Contextual `AlphaEquiv` Kill-Test & `h_ple vs h_moe` Decoupling!
====================================================================================================
Blind Loop 55 Synthesis (Shonu Visionary #62 <-> Blind Critic #70):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p64_preregistered_candidates` freezes ALL 6 candidates
    BEFORE loading `probes120` / `TRAIN-36` / `enc_suite`, asserted via `inspect.signature`).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Shared; Unified Attention FullAttn + DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO DeltaNet head cuts, 1 DOF per candidate, Room 4 sealed!
  - Permanently retires dead ends from Phase 63: `W1..W5`, `5.24M` Door `KeyConj`, `H_Weight`, `H_Noether0`, `clean_uni_v`.
  - Incorporates ALL Critic #70 falsification checks & engineering fixes:
      (1) 3-stream identical-shape ANOVA (`S_PTR`, `S_RAND`, `S_IID`) isolating pure symbol-binding `eta2_bind`,
      (2) `Pref_ContentOnly` (chat suffix stripped) + static `SelfShadow` `alpha_iso_moe` vs contextual `delta_alpha_ctx`
          + `alpha_iso_moe` added to OLS residualization covariates,
      (3) Exact FP32 3-way conserved `h = h_spine + h_ple + h_moe` (and `h = h_clean + h_break`) with cached `use_one_plus`,
      (4) Part 0 DLA logs `p_tok0` & `top1` alongside `EXACT` margin (no forced-choice margin mirages!),
      (5) `Raw_35B_PLE_OFF` per-item `WL` autopsy printed directly from Part 2,
      (6) Incremental atomic JSON checkpoints after Part 1b, Part 0, and Part 2 + auto-builds `p19_enc_suite.pt` on fresh VM!
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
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
from phase63_clean_channel_weight_and_alpha_equiv import (  # noqa: E402
    apply_haar_halfspace_norm_matched_null,
    grade_tool_decision_p63,
    score_xray_11pairs_p63,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Two-Object Spec (`P64Spec`) & Cached Exact FP32 Residual Split
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P64Spec:
    name: str
    mode: str
    # Supported modes (0 layer bands, 0 binary head lists, 0 DeltaNet head cuts, 1 DOF!):
    #   "raw"
    #   "clean_dn_moe_only"    (P64_A: 3-way h=h_spine+h_ple+h_moe; attenuate ONLY h_moe into DeltaNet V!)
    #   "clean_dn_ple_only"    (Ref:   3-way h=h_spine+h_ple+h_moe; attenuate ONLY h_ple into DeltaNet V!)
    #   "clean_dn_moe_ple"     (Ref:   Phase 63A exact check — attenuate h_moe+h_ple into DeltaNet V!)
    #   "alpha_clean_dnv"      (P64_B/C: h=h_clean+h_break via eta2_rel/bind; MoE=1.00, block h_break in DN V!)
    #   "alpha_uni_twoobj"     (P64_D/E/F: Unified 1-DOF Two-Object Law: MoE min(1,eta2)^gamma + DN V e^-gamma on h_break!)
    #   "iso_twoobj"           (Exact active-token L2-matched uniform scaling on DN[40] + MoE[40])
    gamma: float = 1.0
    reverse: bool = False
    # Scale-free within-layer gauge ratio `[R, E]` (`median == 1.0` per layer, strictly `> 0`!)
    eta_ratio_gpu: Optional[torch.Tensor] = None
    # CleanChannel Null (`Haar half-space projector U_half [D, D/2]`) & Jitter (`leak_eps`)
    null_U_half_gpu: Optional[torch.Tensor] = None
    clean_leak_eps: float = 0.0
    clean_leak_seed: Optional[int] = None
    # Exact active-token L2-matched ISO scales
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_moe_gpu: Optional[torch.Tensor] = None
    ple_off: bool = False


def detect_hc_one_plus_flags(engine: Any) -> List[bool]:
    """Detect once per engine whether each layer's `attn_hyper_connection.hc_norm` uses Qwen4 `(1 + w)` vs `w` (0 `.item()` syncs in forward!)."""
    dev = engine.device; HC, D = int(engine.HC), int(engine.D)
    flags: List[bool] = []
    x = torch.randn((1, 2, HC * D), device=dev, dtype=engine.dtype)
    for lay in engine.layers:
        hc = lay.attn_hyper_connection
        hn = hc.hc_norm(x).view(1, 2, HC, D).float()
        x4 = x.view(1, 2, HC, D).float()
        eps_n = float(getattr(hc.hc_norm, "variance_epsilon", getattr(hc.hc_norm, "eps", 1e-6)))
        inv_rms = (x4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        w_raw = hc.hc_norm.weight.detach().float().to(dev).view(1, 1, HC, D)
        e0 = float((x4 * inv_rms * (1.0 + w_raw) - hn).abs().mean().item())
        e1 = float((x4 * inv_rms * w_raw - hn).abs().mean().item())
        flags.append(e0 <= e1)
    return flags


def _attn_hc_split_channels(
    hc_mod: Any,
    h_full: torch.Tensor,          # [B, T, 4*D] bf16
    channels_fp32: Tuple[torch.Tensor, ...],  # tuple of `[B, T, 4*D]` fp32 whose sum == h_full!
    use_one_plus: bool,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """
    EXACT zero-sync linear split of `Qwen4MoeTextGatedResidual.forward` across 2 or 3 FP32 conserved channels!
    Returns `(ai_full, ai_channels_fp32_tuple, ha_full, ainj)`.
    """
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


def _make_dn_v_input_p64(
    ai_full: torch.Tensor,
    ai_chs: Tuple[torch.Tensor, ...],  # 3-way: (sp, ple, moe); 2-way: (clean, break)
    L: int,
    spec: P64Spec,
) -> torch.Tensor:
    """Compute exact `ai_v_eff` entering `DeltaNet V` (all other ports Q/K/z/a/b read 100% of `ai_full`!)."""
    mode = spec.mode
    g = float(spec.gamma)
    if mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple"):
        ai_sp, ai_ple, ai_mo = ai_chs
        if mode == "clean_dn_moe_only":
            keep_part = ai_sp + ai_ple; cut_part = ai_mo
        elif mode == "clean_dn_ple_only":
            keep_part = ai_sp + ai_mo; cut_part = ai_ple
        else:
            keep_part = ai_sp; cut_part = ai_ple + ai_mo
        if spec.clean_leak_eps > 0.0 and spec.clean_leak_seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(spec.clean_leak_seed) * 1009 + L * 37)
            s_sign = 1.0 if float(torch.randn((1,), generator=gen).item()) >= 0.0 else -1.0
            eps_l = float(spec.clean_leak_eps) * s_sign
            keep_part, cut_part = keep_part + eps_l * cut_part, cut_part - eps_l * keep_part
        ai_v = (((1.0 - g) * keep_part + cut_part) if spec.reverse else (keep_part + (1.0 - g) * cut_part)).to(ai_full.dtype)
        if spec.null_U_half_gpu is not None:
            return apply_haar_halfspace_norm_matched_null(ai_full, ai_v, spec.null_U_half_gpu)
        return ai_v

    # `alpha_clean_dnv` (lam_V = 1 - gamma) or `alpha_uni_twoobj` (lam_V = exp(-gamma))!
    # NOTE: for `alpha_*`, `reverse=True` already swapped `eta -> 1/eta` inside MoE partition (`y_clean <-> y_break`)
    # so `h_spine` ALWAYS stays 100% intact in BOTH forward & REV (fair mirror, zero unfair spine wipeout!).
    ai_clean, ai_break = ai_chs
    lam_v = (1.0 - g) if mode == "alpha_clean_dnv" else math.exp(-g)
    return (ai_clean + lam_v * ai_break).to(ai_full.dtype)


# ---------------------------------------------------------------------------
# 2. Unified Zero-Split `DeltaNet` & Zero-Extra-Matmul `MoE` Partition Kernel
# ---------------------------------------------------------------------------

def _run_deltanet_p64(
    la: Any,
    hidden_states: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P64Spec],
    ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], float]:
    """Unified zero-split `DeltaNet` (`0.00000` identity verified in Phase 63!); ZERO DeltaNet head cuts."""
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


def _dequant_chunked_p64(moe: Any, packed: torch.Tensor, scales: Optional[torch.Tensor], uniq_e: torch.Tensor, out_dtype: torch.dtype, chunk_e: int = 64) -> torch.Tensor:
    U = int(uniq_e.numel())
    if U <= chunk_e:
        return moe._dequant_subset(packed, scales, uniq_e, out_dtype)
    return torch.cat([moe._dequant_subset(packed, scales, uniq_e[i : i + chunk_e], out_dtype) for i in range(0, U, chunk_e)], dim=0)


def _eval_moe_p64(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P64Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,
    return_rl: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """
    Zero-Extra-Matmul Unified MoE Kernel:
      Returns `(y_total [N, D] bf16, y_clean_fp32_or_None, y_break_fp32_or_None, stats_or_None)`.
      For `alpha_clean_dnv` & `alpha_uni_twoobj`:
        - `eta = 1 / eta_ratio_gpu[L]` if `spec.reverse` else `eta_ratio_gpu[L]` (fair mirror!)
        - `rho = eta^2 / (1 + eta^2)` (quadratic gauge-purity partition into `h_clean` vs `h_break`!)
        - `s_k = 1.0` (`alpha_clean_dnv`) OR `min(1.0, eta)^gamma` (`alpha_uni_twoobj`, 0% loss for structural `eta >= 1`!)
        - `y_clean = sum_k (w_k * s_k * rho_k) * y_k`, `y_break = sum_k (w_k * s_k * (1 - rho_k)) * y_k`,
          guaranteeing `y_clean + y_break == y_total` identically with ZERO extra matmuls!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    mode = spec.mode if spec is not None else "raw"
    want_split = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf)
            zf = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_split else None
            return z0, zf, (zf.clone() if zf is not None else None), None
        if idx_act.numel() < N:
            ya, yca, yba, sta = _eval_moe_p64(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                active_mask=None, track_stats=track_stats, exact_m1=exact_m1, return_rl=return_rl, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ycf = ybf = None
            if want_split and yca is not None and yba is not None:
                ycf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ycf.index_copy_(0, idx_act, yca)
                ybf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ybf.index_copy_(0, idx_act, yba)
            return yf, ycf, ybf, sta

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)

    tw_eff = tw_raw
    tw_clean = None; tw_break = None
    if want_split and spec is not None and spec.eta_ratio_gpu is not None:
        eta_L = spec.eta_ratio_gpu[L].float().clamp_min(1e-4)
        if spec.reverse:
            eta_L = 1.0 / eta_L
        eta_sel = eta_L[ti]  # [N, K]
        rho_sel = (eta_sel * eta_sel) / (1.0 + eta_sel * eta_sel)  # in (0, 1)
        if mode == "alpha_uni_twoobj" and float(spec.gamma) > 0.0:
            s_sel = eta_sel.clamp(max=1.0).pow(float(spec.gamma))
        else:
            s_sel = torch.ones_like(eta_sel)
        tw_eff = tw_raw * s_sel
        tw_clean = tw_eff * rho_sel
        tw_break = tw_eff * (1.0 - rho_sel)

    iso_s = float(spec.iso_moe_gpu[L].item()) if (spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None) else 1.0

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        out_cf = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_split else None
        out_bf = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_split else None
        raw_l2 = 0.0; pur_l2 = 0.0
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            # Pad partial tail to fixed `chunk_n * K` so `torch.bmm` uses identical cuBLASLt tiles on Blackwell/Hopper/Ampere (`0.000000` parity)!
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
            if want_split and tw_clean is not None and tw_break is not None and out_cf is not None and out_bf is not None:
                yc = (y_k * tw_clean[s0:s1].unsqueeze(-1)).sum(dim=1)
                yb = (y_k * tw_break[s0:s1].unsqueeze(-1)).sum(dim=1)
                out_cf[s0:s1] = yc; out_bf[s0:s1] = yb
                y_tot = yc + yb
            else:
                y_tot = (y_k * tw_eff[s0:s1].unsqueeze(-1)).sum(dim=1) * iso_s
            if track_stats:
                pur_l2 += float(y_tot.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_tot
        st: Dict[str, Any] = {}
        if track_stats: st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        if return_rl: st["rl"] = rl_raw
        return out_f.to(out_dtype), out_cf, out_bf, (st if st else None)

    # Fast grouped `F.linear` kernel for Part 2 screening (`~3.4s/cand`)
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
    y_cf = y_bf = None
    if want_split and tw_clean is not None and tw_break is not None:
        y_cf = (y_nk * tw_clean.unsqueeze(-1)).sum(dim=1)
        y_bf = (y_nk * tw_break.unsqueeze(-1)).sum(dim=1)
        y_eff = y_cf + y_bf
    else:
        y_eff = (y_nk * tw_eff.unsqueeze(-1)).sum(dim=1) * iso_s
    st = {}
    if track_stats:
        st["l2_ratio"] = float(y_eff.norm(dim=-1).sum().item() / y_raw.norm(dim=-1).sum().clamp_min(1e-8).item())
    if return_rl:
        st["rl"] = rl_raw
    return y_eff.to(out_dtype), y_cf, y_bf, (st if st else None)


# ---------------------------------------------------------------------------
# 3. Part 1a: 3-Stream Zero-Text, Zero-PLE ANOVA (`S_PTR`, `S_RAND`, `S_IID` -> `~12s`!)
# ---------------------------------------------------------------------------

def _layer_norm_ratio(eta: torch.Tensor) -> torch.Tensor:
    """Within-layer scale-free ratio `eta / median_e(eta)` (`[R, E]`, median == 1.0 per layer, 0 layer bands!)."""
    meds = eta.float().median(dim=1, keepdim=True).values.clamp_min(1e-5)
    return (eta.float() / meds).clamp_min(1e-4)


@torch.no_grad()
def compute_or_load_p64_anova_calib(
    engine: Any,
    cache_path: Path,
    M: int = 64,
    seed: int = 64001,
) -> Dict[str, Any]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` (spy-trap asserted!):
      Runs THREE exact shape-matched `M=64, L=36` streams (`PLE=OFF`) in `~11s`:
        - `S_PTR`:  11x `d_b` cadence + formal key-value pointer overwrite binding,
        - `S_RAND`: EXACT same 11x `d_b` cadence, ZERO key-value binding,
        - `S_IID`:  Pure non-repeating IID random tokens (pure RoPE position index `t=4..35`!).
      Computes exact router-logit ANOVA `eta^2` (`pos 4..35`) for all 3 streams ->
        - `eta2_ptr`, `eta2_rand`, `eta2_iid`
        - `eta2_bind = ReLU(eta2_ptr - eta2_rand) + 1e-4` (cancels BOTH RoPE position AND 11x `d_b` cadence!)
        - `eta2_pure = ReLU(eta2_ptr - eta2_iid) + 1e-4`
      AND computes exact `Spearman(eta2_ptr, eta2_rand)`, `Spearman(eta2_ptr, eta2_iid)`, & E/M/L depth profile!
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
            if cal.get("version") == "p64_v1" and int(cal.get("M", -1)) == M:
                assert ple_calls["n"] == 0
                return cal

        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        v_all = torch.cat([v_low, v_high], dim=0).cpu()
        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M, seed=seed + 13)
        s_ptr = streams["S_PTR"]    # [M, 36]
        s_rand = streams["S_RAND"]  # [M, 36]
        # Pure non-repeating IID random stream from the exact same `V_low + V_high` pool!
        g_iid = torch.Generator(device="cpu").manual_seed(seed + 29)
        s_iid = torch.empty((M, 36), dtype=torch.long)
        for bi in range(M):
            pool = v_low if bi < (M // 2) else v_high
            s_iid[bi] = pool[torch.randperm(int(pool.numel()), generator=g_iid)[:36]]
        # Deterministic `K=2, P=3` random prefixes for Critic #70's static-vs-contextual `SelfShadow` X-Ray check!
        r_pref = v_all[torch.randint(0, int(v_all.numel()), (2, 3), generator=g_iid)].long()

        def _stream_eta2(pt_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            pt = pt_cpu.to(dev); Bc, Lc = pt.shape
            am = torch.ones((Bc, Lc), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC)
            e2_rl = torch.zeros((R, E), dtype=torch.float32)
            e2_act = torch.zeros((R, E), dtype=torch.float32)
            for L in range(R):
                lay = engine.layers[L]
                ai, ha, ainj = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(Bc * Lc, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, _, _, st_m = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
                assert st_m is not None
                rl_m = st_m["rl"].view(Bc, Lc, E)[:, 4:, :]  # [M, 32, E]
                v_tot = rl_m.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
                v_pos = rl_m.mean(dim=0).var(dim=0, unbiased=False)
                e2_rl[L] = (v_pos / v_tot).clamp(0.0, 1.0).cpu()
                # Also top-8 softmax probability ANOVA (active routing!)
                tv, ti = torch.topk(rl_m, k=int(engine.moe_nf4[L].top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)
                act_p = torch.zeros_like(rl_m).scatter_(-1, ti, tw)
                vt_a = act_p.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
                vp_a = act_p.mean(dim=0).var(dim=0, unbiased=False)
                e2_act[L] = (vp_a / vt_a).clamp(0.0, 1.0).cpu()
                h = hm + ((mo + sh).view(Bc, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            return e2_rl, e2_act

        eta2_ptr, eta2_ptr_act = _stream_eta2(s_ptr)
        eta2_rand, _ = _stream_eta2(s_rand)
        eta2_iid, _ = _stream_eta2(s_iid)

        eta2_bind = F.relu(eta2_ptr - eta2_rand) + 1e-4
        eta2_pure = F.relu(eta2_ptr - eta2_iid) + 1e-4

        # Critic #70 diagnostics: Spearman across streams + E/M/L layer medians!
        rho_ptr_rand = _spearman_corr(eta2_ptr.reshape(-1).tolist(), eta2_rand.reshape(-1).tolist())
        rho_ptr_iid = _spearman_corr(eta2_ptr.reshape(-1).tolist(), eta2_iid.reshape(-1).tolist())
        eml_ptr = [round(float(eta2_ptr[:14].median().item()), 4), round(float(eta2_ptr[14:27].median().item()), 4), round(float(eta2_ptr[27:].median().item()), 4)]
        eml_bind = [round(float(eta2_bind[:14].median().item()), 4), round(float(eta2_bind[14:27].median().item()), 4), round(float(eta2_bind[27:].median().item()), 4)]
        frac_pos_bind = round(float((eta2_ptr > eta2_rand).float().mean().item()), 4)

        cal = {
            "version": "p64_v1",
            "M": M,
            "calib_s": round(time.time() - t0, 2),
            "r_pref": r_pref,
            "eta2_ptr": eta2_ptr,
            "eta2_ptr_act": eta2_ptr_act,
            "eta2_rand": eta2_rand,
            "eta2_iid": eta2_iid,
            "eta2_bind": eta2_bind,
            "eta2_pure": eta2_pure,
            "eta_rel_ptr": _layer_norm_ratio(eta2_ptr),
            "eta_rel_bind": _layer_norm_ratio(eta2_bind),
            "eta_rel_pure": _layer_norm_ratio(eta2_pure),
            "diag": {
                "spearman_ptr_vs_rand": round(rho_ptr_rand, 4),
                "spearman_ptr_vs_iid": round(rho_ptr_iid, 4),
                "frac_ptr_gt_rand": frac_pos_bind,
                "eml_med_ptr": eml_ptr,
                "eml_med_bind": eml_bind,
                "ptr_q10_q50_q90": [round(float(eta2_ptr.quantile(q).item()), 4) for q in (0.1, 0.5, 0.9)],
                "bind_q10_q50_q90": [round(float(eta2_bind.quantile(q).item()), 4) for q in (0.1, 0.5, 0.9)],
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
# 4. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p64_preregistered_candidates(calib_p64: Dict[str, Any], dev: torch.device) -> List[P64Spec]:
    """
    STRICT ZERO-ORACLE-LEAK GUARANTEE:
      Takes ONLY `(calib_p64, dev)` — zero `probes120`, zero `TRAIN-36`, zero `enc_suite`!
      Freezes ALL 6 1-DOF Two-Object candidates BEFORE any oracle is ever loaded.
    """
    eta_ptr = calib_p64["eta_rel_ptr"].to(dev).float()
    eta_bind = calib_p64["eta_rel_bind"].to(dev).float()
    return [
        P64Spec(name="P64_A_CleanCh_MoEOnly_DNV_G070",   mode="clean_dn_moe_only", gamma=0.70),
        P64Spec(name="P64_B_AlphaClean_DNV_Rel_G100",    mode="alpha_clean_dnv",   gamma=1.00, eta_ratio_gpu=eta_ptr),
        P64Spec(name="P64_C_AlphaClean_DNV_Bind_G100",   mode="alpha_clean_dnv",   gamma=1.00, eta_ratio_gpu=eta_bind),
        P64Spec(name="P64_D_AlphaUni_TwoObj_Rel_G100",   mode="alpha_uni_twoobj",  gamma=1.00, eta_ratio_gpu=eta_ptr),
        P64Spec(name="P64_E_AlphaUni_TwoObj_Bind_G100",  mode="alpha_uni_twoobj",  gamma=1.00, eta_ratio_gpu=eta_bind),
        P64Spec(name="P64_F_AlphaUni_TwoObj_Bind_G150",  mode="alpha_uni_twoobj",  gamma=1.50, eta_ratio_gpu=eta_bind),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Critic #70 Static-vs-Contextual `AlphaEquiv` Kill-Test + ContentOnly X-Ray!
# ---------------------------------------------------------------------------

def _find_content_span(p_ids: List[int], tok: Any) -> Tuple[int, int]:
    """
    Locate the USER message span (skipping Qwen4's default `<|im_start|>system...<|im_end|>` turn!)
    and strip trailing boilerplate (`Answer with...`, `Reply with...`, etc.) so `Pref_ContentOnly`
    measures ONLY actual user prompt content tokens (fixes Critic #70 boilerplate dilution!).
    """
    L_i = len(p_ids)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    p_s = min(3, max(0, L_i - 2))
    p_e = L_i - 1
    if isinstance(im_start_id, int) and im_start_id >= 0 and isinstance(im_end_id, int) and im_end_id >= 0:
        starts = [i for i, t in enumerate(p_ids) if int(t) == im_start_id]
        # Find the `<|im_start|>` whose immediately following token decodes to `user`
        user_st = None
        for st in starts:
            if st + 1 < L_i and "user" in tok.decode([int(p_ids[st + 1])], skip_special_tokens=False).lower():
                user_st = st
                break
        if user_st is None and len(starts) >= 2:
            user_st = starts[-2]
        elif user_st is None and starts:
            user_st = starts[0]
        if user_st is not None:
            # Skip `<|im_start|>`, `user`, `\n` (or `<|im_start|>`, `user\n`)
            p_s = min(L_i - 1, user_st + 2)
            if p_s < L_i and tok.decode([int(p_ids[p_s])], skip_special_tokens=False) in ("\n", "\r\n", " "):
                p_s = min(L_i - 1, p_s + 1)
            for idx in range(p_s, L_i):
                if int(p_ids[idx]) == im_end_id:
                    p_e = idx
                    break
    # Also trim trailing instruction sentence (`Answer with ONLY one word/number...`) if present
    sub_txt = tok.decode(p_ids[p_s:p_e], skip_special_tokens=False)
    for marker in ("Answer with", "Reply with", "Antworte", "Réponds", "Responde", "一語で", "只回答", "都市名のみ", "只回答"):
        pos_m = sub_txt.find(marker)
        if pos_m > 4:
            trimmed = tok.encode(sub_txt[:pos_m], add_special_tokens=False)
            p_e = min(p_e, p_s + max(1, len(trimmed)))
            break
    if p_e <= p_s:
        p_e = min(L_i, p_s + 1)
    return p_s, p_e


@torch.no_grad()
def _compute_static_alpha_iso_table(
    engine: Any,
    uniq_tids: List[int],
    r_pref: torch.Tensor,         # [K, 3]
    eta_maps: Dict[str, torch.Tensor],  # name -> [R, E] on GPU
    chunk_u: int = 128,
) -> Dict[str, Dict[int, float]]:
    """
    Critic #70's Static Context-Free `alpha_iso_moe(tid)` table (`pos=3, K=2, PLE=OFF`, `~3s`!):
      For every unique token ID in `probes120`, computes its context-free top-8 weighted log(eta_ratio)
      when preceded only by random IID tokens `r_pref`, allowing exact `live = static_iso + delta_ctx` split!
    """
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    rp = r_pref.to(dev, dtype=torch.long)
    K, P = int(rp.shape[0]), int(rp.shape[1]); L_seq = P + 1
    out: Dict[str, Dict[int, float]] = {nm: {} for nm in eta_maps}
    log_maps = {nm: ten.float().clamp_min(1e-4).log() for nm, ten in eta_maps.items()}

    for c0 in range(0, len(uniq_tids), chunk_u):
        sub = uniq_tids[c0 : min(len(uniq_tids), c0 + chunk_u)]
        bs = len(sub); B_eff = bs * K
        pt_c = torch.cat([rp.unsqueeze(0).expand(bs, K, P).reshape(B_eff, P),
                          torch.tensor(sub, dtype=torch.long, device=dev).repeat_interleave(K).unsqueeze(1)], dim=1)
        am_c = torch.ones((B_eff, L_seq), dtype=torch.long, device=dev)
        pe_c, idx_m_c, conv_m_c = engine._make_pos_and_masks(pt_c, am_c, cache=None)
        h = engine.embed_tokens(pt_c).repeat(1, 1, HC)
        acc = {nm: torch.zeros(bs, device=dev) for nm in eta_maps}
        for L in range(R):
            lay = engine.layers[L]
            ai, ha, ainj = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m_c) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe_c, attention_mask=idx_m_c, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(B_eff * L_seq, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _, _, st_m = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_rl=True)
            assert st_m is not None
            rl_last = st_m["rl"].view(B_eff, L_seq, -1)[:, -1, :]  # [B_eff, E]
            tv, ti = torch.topk(rl_last, k=int(engine.moe_nf4[L].top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)
            for nm, lm in log_maps.items():
                val_b = (tw * lm[L][ti]).sum(dim=-1).view(bs, K).mean(dim=1)
                acc[nm] += val_b / float(R)
            h = hm + ((mo + sh).view(B_eff, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        for nm in eta_maps:
            vs = acc[nm].cpu().tolist()
            for tid, v in zip(sub, vs):
                out[nm][int(tid)] = float(v)
    return out


@torch.no_grad()
def run_p64_xray_killtest(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p64: Dict[str, Any],
    iso_tbl: Dict[str, Dict[int, float]],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Critic #70's Exact Kill-Test X-Ray (`PLE=ON/OFF`):
      - Evaluates `Pref_ContentOnly` (chat suffix stripped!) & `Last` on `eta_rel_ptr`, `eta_rel_bind`, `eta_rel_pure`, `eta_act`!
      - Decomposes `live = static_iso + delta_ctx` AND adds `static_iso` as an OLS covariate!
      - Scores every feature with strict `clean_all_strong`!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    content_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    repeat_fracs: List[float] = []
    content_lens: List[float] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        cs, ce = _find_content_span(ids, tok)
        content_mask[bi, cs:ce] = True
        sub = ids[cs:ce]
        content_lens.append(float(len(sub)))
        repeat_fracs.append(1.0 - len(set(sub)) / max(1, len(sub)))

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    b_ar = torch.arange(B, device=dev)

    log_maps = {
        "Ptr":  calib_p64["eta_rel_ptr"].to(dev).float().clamp_min(1e-4).log(),
        "Bind": calib_p64["eta_rel_bind"].to(dev).float().clamp_min(1e-4).log(),
        "Pure": calib_p64["eta_rel_pure"].to(dev).float().clamp_min(1e-4).log(),
        "Act":  _layer_norm_ratio(calib_p64["eta2_ptr_act"]).to(dev).float().clamp_min(1e-4).log(),
    }
    live_bt = {nm: torch.zeros((B, max_L), device=dev) for nm in log_maps}
    ple_prompt_norm = torch.zeros(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            ple_prompt_norm = (d_ple.float().norm(dim=-1) * am.float()).sum(dim=1) / am.float().sum(dim=1).clamp_min(1.0)
            h = (h + d_ple) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _, _, _ = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False)
        rl = F.linear(mf.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        for nm, lm in log_maps.items():
            live_bt[nm] += (tw * lm[L][ti]).sum(dim=-1).view(B, max_L) / float(R)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    tok_lens = [float(p["tok_len"]) for p in probes120]
    ple_norms = ple_prompt_norm.cpu().tolist()

    aurocs: Dict[str, Any] = {}; resid_aurocs: Dict[str, Any] = {}
    for nm in ("Ptr", "Bind", "Pure", "Act"):
        M_bt = live_bt[nm].cpu()
        # Static context-free `alpha_iso` over the exact same `content_mask` tokens!
        iso_vals = []; live_c_vals = []; delta_c_vals = []; last_vals = []
        for bi, pr in enumerate(probes120):
            cs, ce = _find_content_span(pr["p_ids"], tok)
            ids_c = pr["p_ids"][cs:ce]
            lv = float(M_bt[bi, cs:ce].mean().item())
            iv = sum(iso_tbl[nm][int(t)] for t in ids_c) / max(1, len(ids_c))
            live_c_vals.append(lv); iso_vals.append(iv); delta_c_vals.append(lv - iv)
            last_vals.append(float(M_bt[bi, int(last_idx[bi].item())].item()))
        assert len(set(round(v, 5) for v in iso_vals)) > 10, "Degenerate _find_content_span: all prompts mapped to same span!"

        cov_base = [tok_lens, content_lens, repeat_fracs] + ([ple_norms] if not ple_off else [])
        cov_with_iso = cov_base + [iso_vals]

        for tag, vs, cov in (
            (f"Content_{nm}_Live",     live_c_vals,  cov_with_iso),
            (f"Content_{nm}_StaticIso", iso_vals,    cov_base),
            (f"Content_{nm}_DeltaCtx", delta_c_vals, cov_base),
            (f"Last_{nm}_Live",        last_vals,    cov_with_iso),
        ):
            aurocs[tag] = score_xray_11pairs_p63(vs, pairs)
            resid_aurocs[tag] = score_xray_11pairs_p63(_ols_residualize(vs, cov), pairs)

    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "aurocs": aurocs, "resid_aurocs": resid_aurocs}


# ---------------------------------------------------------------------------
# 6. Part 0: Exact 8-Component Surgical DLA (`p_tok0` + `top1` Logged!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p64(
    engine: Any,
    spec: Optional[P64Spec],
    hc_one_plus: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    is_3way = mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple")
    is_2way = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    # Exact FP32 conserved channel accumulators!
    ch_l: Optional[List[List[torch.Tensor]]] = None
    if is_3way:
        ch_l = [[h_l[bi].float().clone(), torch.zeros_like(h_l[bi], dtype=torch.float32), torch.zeros_like(h_l[bi], dtype=torch.float32)] for bi in range(B)]
    elif is_2way:
        ch_l = [[h_l[bi].float().clone(), torch.zeros_like(h_l[bi], dtype=torch.float32)] for bi in range(B)]

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                if ch_l is not None:
                    ch_l[bi][1] = ch_l[bi][1] + d_ple.float()  # idx 1 is `h_ple` (3-way) or `h_break` (2-way)!
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, hm_l, mj_l, sh_p = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if ch_l is not None and is_dn:
                assert spec is not None
                ai_b, ai_chs, ha_b, ainj_b = _attn_hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), hc_one_plus[L])
                ai_v_b = _make_dn_v_input_p64(ai_b, ai_chs, L, spec)
                if L in (0, R - 1):
                    s_ch = sum(ai_chs)
                    max_cc_err = max(max_cc_err, float(((s_ch - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p64(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, return_decomp=True)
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
            if ch_l is not None: ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)

        mo_all, mo_cf, mo_bf, _ = _eval_moe_p64(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=False)
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        mc_sp = list(torch.split(mo_cf, slens, dim=0)) if mo_cf is not None else None
        mb_sp = list(torch.split(mo_bf, slens, dim=0)) if mo_bf is not None else None
        for bi in range(B):
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0)
            C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None:
                ch_l[bi][0] = ch_l[bi][0] + sh_inj.float()
                if is_3way:
                    ch_l[bi][2] = ch_l[bi][2] + mo_inj.float()
                elif is_2way and mc_sp is not None and mb_sp is not None:
                    mc_inj = (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    mb_inj = (mb_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][0] = ch_l[bi][0] + mc_inj
                    ch_l[bi][1] = ch_l[bi][1] + mb_inj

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
# 7. Part 2 `TRAIN-36` Evaluator & Bit-Exact `Gate-0 == 0.0` Part 3 Decode
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p64(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P64Spec],
    hc_one_plus: List[bool],
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    is_3way = mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple")
    is_2way = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs: Optional[List[torch.Tensor]] = None
    if is_3way:
        chs = [h.float().clone(), torch.zeros_like(h, dtype=torch.float32), torch.zeros_like(h, dtype=torch.float32)]
    elif is_2way:
        chs = [h.float().clone(), torch.zeros_like(h, dtype=torch.float32)]

    dn_l2s: List[float] = []; moe_l2s: List[float] = []; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if chs is not None: chs[1] = (chs[1] + d_ple.float()) * am_fp32

        if chs is not None and is_dn:
            assert spec is not None
            ai, ai_chs, ha, ainj = _attn_hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), hc_one_plus[L])
            ai_v = _make_dn_v_input_p64(ai, ai_chs, L, spec)
            if L in (0, R - 2):
                max_cc_err = max(max_cc_err, float(((sum(ai_chs) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item()))
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h); ai_v = None

        if is_dn:
            ao, _, l2_dn = _run_deltanet_p64(lay.linear_attn, ai, None, conv_m, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt)
            dn_l2s.append(l2_dn)
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_inj
        if chs is not None: chs[0] = (chs[0] + ao_inj.float()) * am_fp32
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, mo_cf, mo_bf, st_m = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=batch["act_flat"], track_stats=True, exact_m1=False)
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None:
            chs[0] = (chs[0] + sh_inj.float()) * am_fp32
            if is_3way:
                chs[2] = (chs[2] + mo_inj.float()) * am_fp32
            elif is_2way and mo_cf is not None and mo_bf is not None:
                mc_inj = (mo_cf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                mb_inj = (mo_bf.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                chs[0] = (chs[0] + mc_inj) * am_fp32
                chs[1] = (chs[1] + mb_inj) * am_fp32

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
        "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_p59_rcm(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p64(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P64Spec],
    hc_one_plus: List[bool],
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
    is_3way = mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple")
    is_2way = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l: Optional[List[List[torch.Tensor]]] = None
    if is_3way:
        ch_l = [[h_list[bi].float().clone(), torch.zeros_like(h_list[bi], dtype=torch.float32), torch.zeros_like(h_list[bi], dtype=torch.float32)] for bi in range(B_orig)]
    elif is_2way:
        ch_l = [[h_list[bi].float().clone(), torch.zeros_like(h_list[bi], dtype=torch.float32)] for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                d_ple = engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_list[bi] = h_list[bi] + d_ple
                if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
        mf_p, hm_l, mj_l, sh_p = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if ch_l is not None and is_dn:
                assert spec is not None
                ai_b, ai_chs, ha_b, ainj_b = _attn_hc_split_channels(lay.attn_hyper_connection, h_list[bi], tuple(ch_l[bi]), hc_one_plus[L])
                ai_v_b = _make_dn_v_input_p64(ai_b, ai_chs, L, spec)
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi]); ai_v_b = None
            ao_b = (_run_deltanet_p64(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                    if is_dn else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0])
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj
            if ch_l is not None: ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
        mo_all, mo_cf, mo_bf, _ = _eval_moe_p64(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=True)
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        mc_sp = list(torch.split(mo_cf, seq_lens, dim=0)) if mo_cf is not None else None
        mb_sp = list(torch.split(mo_bf, seq_lens, dim=0)) if mo_bf is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None:
                ch_l[bi][0] = ch_l[bi][0] + sh_inj.float()
                if is_3way: ch_l[bi][2] = ch_l[bi][2] + mo_inj.float()
                elif is_2way and mc_sp is not None and mb_sp is not None:
                    ch_l[bi][0] = ch_l[bi][0] + (mc_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                    ch_l[bi][1] = ch_l[bi][1] + (mb_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
        chs = ([h.float().clone(), torch.zeros_like(h, dtype=torch.float32), torch.zeros_like(h, dtype=torch.float32)] if is_3way
               else ([h.float().clone(), torch.zeros_like(h, dtype=torch.float32)] if is_2way else None))
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                h = h + d_ple
                if chs is not None: chs[1] = chs[1] + d_ple.float()
            if chs is not None and is_dn:
                assert spec is not None
                if B_cur == 1:
                    a_i, a_chs, ha, ai = _attn_hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), hc_one_plus[L])
                else:
                    al, hl, il = [], [], []; cl = [[] for _ in chs]
                    for bi in range(B_cur):
                        a1, c1, h1, i1 = _attn_hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], tuple(c[bi : bi + 1] for c in chs), hc_one_plus[L])
                        al.append(a1); hl.append(h1); il.append(i1)
                        for ci, cv in enumerate(c1): cl[ci].append(cv)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                    a_chs = tuple(torch.cat(cvl, 0) for cvl in cl)
                a_v = _make_dn_v_input_p64(a_i, a_chs, L, spec)
            else:
                if B_cur == 1: a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None
            ao = (_run_deltanet_p64(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=a_v)[0]
                  if is_dn else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0])
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + ao_inj
            if chs is not None: chs[0] = chs[0] + ao_inj.float()
            if B_cur == 1: mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                ml, hl, jl = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1]); ml.append(m1); hl.append(h1); jl.append(j1)
                mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            mo, mo_cf, mo_bf, _ = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, exact_m1=True)
            sh_inj = (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            mo_inj = (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = hm + sh_inj + mo_inj
            if chs is not None:
                chs[0] = chs[0] + sh_inj.float()
                if is_3way: chs[2] = chs[2] + mo_inj.float()
                elif is_2way and mo_cf is not None and mo_bf is not None:
                    chs[0] = chs[0] + (mo_cf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                    chs[1] = chs[1] + (mo_bf.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p64(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P64Spec], hc_one_plus: List[bool]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    is_3way = mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple")
    is_2way = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    chs = ([h.float().clone(), torch.zeros_like(h, dtype=torch.float32), torch.zeros_like(h, dtype=torch.float32)] if is_3way
           else ([h.float().clone(), torch.zeros_like(h, dtype=torch.float32)] if is_2way else None))
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if chs is not None: chs[1] = chs[1] + d_ple.float()
        if chs is not None and is_dn:
            assert spec is not None
            a_i, a_chs, ha, ai = _attn_hc_split_channels(lay.attn_hyper_connection, h, tuple(chs), hc_one_plus[L])
            a_v = _make_dn_v_input_p64(a_i, a_chs, L, spec)
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None
        ao = (_run_deltanet_p64(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=a_v)[0]
              if is_dn else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=cache)[0])
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
        if chs is not None: chs[0] = chs[0] + ao_inj.float()
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        mo, mo_cf, mo_bf, _ = _eval_moe_p64(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, exact_m1=True)
        sh_inj = (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = hm + sh_inj + mo_inj
        if chs is not None:
            chs[0] = chs[0] + sh_inj.float()
            if is_3way: chs[2] = chs[2] + mo_inj.float()
            elif is_2way and mo_cf is not None and mo_bf is not None:
                chs[0] = chs[0] + (mo_cf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
                chs[1] = chs[1] + (mo_bf.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p64(engine: Any, pad_item: Dict[str, Any], spec: Optional[P64Spec], hc_one_plus: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p64(engine, [p_ids], spec, hc_one_plus, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p64(engine, ti, p2, cr, spec, hc_one_plus), dim=-1).cpu())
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
def score_eval_exact_p64(engine: Any, items: List[Dict[str, Any]], spec: Optional[P64Spec], hc_one_plus: List[bool]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    is_3way = mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple")
    is_2way = mode in ("alpha_clean_dnv", "alpha_uni_twoobj")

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
        ch_l = ([[h_l[bi].float().clone(), torch.zeros_like(h_l[bi], dtype=torch.float32), torch.zeros_like(h_l[bi], dtype=torch.float32)] for bi in range(Bc)] if is_3way
                else ([[h_l[bi].float().clone(), torch.zeros_like(h_l[bi], dtype=torch.float32)] for bi in range(Bc)] if is_2way else None))
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                    h_l[bi] = h_l[bi] + d_ple
                    if ch_l is not None: ch_l[bi][1] = ch_l[bi][1] + d_ple.float()
            mf_p, hm_l, mj_l, sh_p = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if ch_l is not None and is_dn:
                    assert spec is not None
                    ai_b, ai_chs, ha_b, ainj_b = _attn_hc_split_channels(lay.attn_hyper_connection, h_l[bi], tuple(ch_l[bi]), hc_one_plus[L])
                    ai_v_b = _make_dn_v_input_p64(ai_b, ai_chs, L, spec)
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None
                ao_b = (_run_deltanet_p64(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                        if is_dn else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0])
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
                if ch_l is not None: ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b); mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            mo_all, mo_cf, mo_bf, _ = _eval_moe_p64(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=True)
            mo_sp = list(torch.split(mo_all, slens, dim=0))
            mc_sp = list(torch.split(mo_cf, slens, dim=0)) if mo_cf is not None else None
            mb_sp = list(torch.split(mo_bf, slens, dim=0)) if mo_bf is not None else None
            for bi in range(Bc):
                sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                h_l[bi] = hm_l[bi] + sh_inj + mo_inj
                if ch_l is not None:
                    ch_l[bi][0] = ch_l[bi][0] + sh_inj.float()
                    if is_3way: ch_l[bi][2] = ch_l[bi][2] + mo_inj.float()
                    elif is_2way and mc_sp is not None and mb_sp is not None:
                        ch_l[bi][0] = ch_l[bi][0] + (mc_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
                        ch_l[bi][1] = ch_l[bi][1] + (mb_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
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
def eval_tool7_fict_p64(engine: Any, td_probes: List[Dict[str, Any]], fict_probes: List[Dict[str, Any]], spec: Optional[P64Spec], hc_one_plus: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    tx, gi, tm, _, _ = greedy_zerobleed_exact_p64(engine, cal_pids, spec, hc_one_plus, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; det = {}
    for tp, t_s, g_i in zip(td_probes, tx[: len(td_probes)], gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p63(tp["id"], t_s, r4)
        pn += int(ok_td); det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, tx[len(td_probes) :], gi[len(td_probes) :])}
    return {"timing": tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": det, "fict_cal": fc}


def _make_matched_null_spec_p64(w_spec: P64Spec, seed: int, D: int, dev: torch.device) -> P64Spec:
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 64)
    if w_spec.mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple"):
        Q = _haar_random_orthogonal(D, seed * 1009 + 64, dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_U_half_gpu=Q[:, : D // 2].contiguous(), reverse=False)
    if w_spec.mode in ("alpha_clean_dnv", "alpha_uni_twoobj"):
        assert w_spec.eta_ratio_gpu is not None
        et = w_spec.eta_ratio_gpu.clone()
        for L in range(et.shape[0]):
            et[L] = et[L].index_select(0, torch.randperm(et.shape[1], generator=g).to(et.device))
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", eta_ratio_gpu=et, reverse=False)
    return w_spec


def _make_jitter05_spec_p64(w_spec: P64Spec, dev: torch.device) -> P64Spec:
    g = torch.Generator(device="cpu").manual_seed(64505)
    if w_spec.mode in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple"):
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", gamma=min(1.0, float(w_spec.gamma) * 1.05), clean_leak_eps=0.05, clean_leak_seed=64505)
    if w_spec.mode in ("alpha_clean_dnv", "alpha_uni_twoobj"):
        assert w_spec.eta_ratio_gpu is not None
        ln_e = w_spec.eta_ratio_gpu.float().clamp_min(1e-4).log()
        ns = torch.randn(ln_e.shape, generator=g, dtype=torch.float32).to(dev)
        ns = ns * (0.05 * float(ln_e.norm().item()) / float(ns.norm().clamp_min(1e-12).item()))
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", eta_ratio_gpu=(ln_e + ns).exp().clamp_min(1e-4))
    return w_spec


# ---------------------------------------------------------------------------
# 8. Mandatory Local CPU `--smoke` Test (Tests ALL Critic #70 + Visionary #62 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 64 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(64)

    # 1. Zero-oracle-leak signature assertion!
    sig_params = list(inspect.signature(build_p64_preregistered_candidates).parameters.keys())
    assert sig_params == ["calib_p64", "dev"], f"Oracle leak risk: {sig_params}"

    R, E, D, K_top = 4, 16, 32, 2
    eta_raw = torch.rand(R, E) + 0.05
    eta_rel = _layer_norm_ratio(eta_raw)
    assert all(abs(float(eta_rel[L].median().item()) - 1.0) < 0.15 for L in range(R))
    cands = build_p64_preregistered_candidates({"eta_rel_ptr": eta_rel, "eta_rel_bind": eta_rel}, torch.device("cpu"))
    assert len(cands) == 6

    # 2. Exact `y_clean + y_break == y_total`, `gamma=0.0` exact identity, `exact_m1` `N=1==N=24`, and `ISO` `< 1e-4`!
    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 32, D) * 0.2; self.dn_packed = torch.randn(E, D, 16) * 0.2
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D)
    y_raw, _, _, _ = _eval_moe_p64(moe, mf, w_gate, 0, None, exact_m1=True)
    # `gamma=0.0` exact identity!
    y_g0, yc_g0, yb_g0, _ = _eval_moe_p64(moe, mf, w_gate, 0, dataclasses.replace(cands[3], gamma=0.0), exact_m1=True)
    assert yc_g0 is not None and yb_g0 is not None
    assert float((y_g0 - y_raw).abs().max().item()) < 1e-5, f"gamma=0.0 identity failed: {(y_g0 - y_raw).abs().max().item()}"
    assert float(((yc_g0 + yb_g0) - y_g0).abs().max().item()) < 1e-5, "y_clean + y_break conservation failed!"

    # Also verify 3-way `_make_dn_v_input_p64` `gamma=0` exact identity + `Haar-Null` norm conservation!
    sp3 = torch.randn(1, 5, D); pl3 = torch.randn(1, 5, D) * 0.3; mo3 = torch.randn(1, 5, D) * 0.5
    af3 = sp3 + pl3 + mo3
    for m3 in ("clean_dn_moe_only", "clean_dn_ple_only", "clean_dn_moe_ple"):
        v0 = _make_dn_v_input_p64(af3, (sp3, pl3, mo3), 0, P64Spec("t0", m3, gamma=0.0))
        assert float((v0 - af3).abs().max().item()) < 1e-5, f"3-way gamma=0 identity failed for {m3}"
        sp_null = _make_matched_null_spec_p64(P64Spec("t1", m3, gamma=0.85), 41, D, torch.device("cpu"))
        v_raw = _make_dn_v_input_p64(af3, (sp3, pl3, mo3), 0, P64Spec("t1", m3, gamma=0.85))
        v_nul = _make_dn_v_input_p64(af3, (sp3, pl3, mo3), 0, sp_null)
        assert abs(float(v_nul.norm().item()) - float(v_raw.norm().item())) / max(1e-6, float(v_raw.norm().item())) < 1e-4

    for sp in cands + [dataclasses.replace(cands[3], reverse=True)]:
        y_24, yc_24, yb_24, st_24 = _eval_moe_p64(moe, mf, w_gate, 0, sp, track_stats=True, exact_m1=True)
        y_1, _, _, _ = _eval_moe_p64(moe, mf[5:6], w_gate, 0, sp, exact_m1=True)
        assert float((y_24[5:6] - y_1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"
        if yc_24 is not None and yb_24 is not None:
            assert float(((yc_24 + yb_24) - y_24).abs().max().item()) < 1e-5
        assert st_24 is not None
        iso_sp = P64Spec("iso", "iso_twoobj", iso_moe_gpu=torch.full((R,), float(st_24["l2_ratio"])))
        _, _, _, st_iso = _eval_moe_p64(moe, mf, w_gate, 0, iso_sp, track_stats=True, exact_m1=True)
        assert st_iso is not None and abs(st_iso["l2_ratio"] - st_24["l2_ratio"]) < 1e-4

    # 3. Verify exact 5% Frobenius log-eta jitter + distinct `NULL41 != NULL42`!
    j_sp = _make_jitter05_spec_p64(cands[4], torch.device("cpu"))
    assert j_sp.eta_ratio_gpu is not None and cands[4].eta_ratio_gpu is not None
    d_rel = float(((j_sp.eta_ratio_gpu.log() - cands[4].eta_ratio_gpu.log()).norm() / cands[4].eta_ratio_gpu.log().norm()).item())
    assert abs(d_rel - 0.05) < 1e-4, f"Frobenius log-eta jitter mismatch: {d_rel}"
    n41 = _make_matched_null_spec_p64(cands[4], 41, D, torch.device("cpu"))
    n42 = _make_matched_null_spec_p64(cands[4], 42, D, torch.device("cpu"))
    assert n41.eta_ratio_gpu is not None and n42.eta_ratio_gpu is not None
    assert float((n41.eta_ratio_gpu - n42.eta_ratio_gpu).abs().max().item()) > 1e-3, "Degenerate nulls!"

    print("[SMOKE] ALL Phase 64 CPU checks PASSED (0 oracle leaks, y_clean+y_break exact, gamma=0 identity, exact_m1==0.0, Frob J05==0.05, distinct nulls)!")


# ---------------------------------------------------------------------------
# 9. Main Orchestrator (Incremental Atomic JSON Checkpoints After Every Stage!)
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
    set_exact_det(); torch.manual_seed(64)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase64_alpha_clean_channel_twoobj.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer; R, D = int(engine.R), int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    eos_ids = {eos_id_main}
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0: eos_ids.add(int(tid))
    hc_one_plus = detect_hc_one_plus_flags(engine)

    # =========================================================================
    # PART 1a: Strictly Zero-Text, Zero-PLE 3-Stream ANOVA (`S_PTR / S_RAND / S_IID`)
    # =========================================================================
    t_1a = time.time()
    calib_p64 = compute_or_load_p64_anova_calib(engine, out_dir / "p64_anova3_m64.pt", M=64, seed=64001)
    assert list(inspect.signature(build_p64_preregistered_candidates).parameters.keys()) == ["calib_p64", "dev"]
    prereg_cands = build_p64_preregistered_candidates(calib_p64, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] 3-Stream ANOVA ready in {p1a_s}s | diag={calib_p64['diag']}", flush=True)

    # Safe to load/auto-build read-only oracles AFTER all 6 candidates are frozen!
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
        "phase": "phase64_alpha_clean_channel_twoobj",
        "part1a_calib": {"elapsed_s": p1a_s, "diag": calib_p64["diag"]},
    }

    # =========================================================================
    # PART 1b: Critic #70 Static-vs-Contextual `AlphaEquiv` Kill-Test (`ContentOnly`!)
    # =========================================================================
    t_1b = time.time()
    uniq_p120 = sorted(set(int(t) for p in probes120 for t in p["p_ids"]))
    eta_maps_gpu = {
        "Ptr":  calib_p64["eta_rel_ptr"].to(dev),
        "Bind": calib_p64["eta_rel_bind"].to(dev),
        "Pure": calib_p64["eta_rel_pure"].to(dev),
        "Act":  _layer_norm_ratio(calib_p64["eta2_ptr_act"]).to(dev),
    }
    iso_tbl = _compute_static_alpha_iso_table(engine, uniq_p120, calib_p64["r_pref"], eta_maps_gpu, chunk_u=128)
    xray_ple1 = run_p64_xray_killtest(engine, probes120, calib_p64, iso_tbl, pad_id, ple_off=False)
    xray_ple0 = run_p64_xray_killtest(engine, probes120, calib_p64, iso_tbl, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b] Critic #70 AlphaEquiv Kill-Test done in {p1b_s}s:", flush=True)
    for tag, xr in (("PLE=ON", xray_ple1), ("PLE=OFF", xray_ple0)):
        print(f"  --- X-Ray {tag} (ContentOnly + StaticIso vs DeltaCtx) ---", flush=True)
        for fn in ("Content_Ptr_Live", "Content_Ptr_StaticIso", "Content_Ptr_DeltaCtx",
                   "Content_Bind_Live", "Content_Bind_StaticIso", "Content_Bind_DeltaCtx",
                   "Content_Pure_DeltaCtx", "Last_Ptr_Live", "Last_Bind_Live"):
            ad = xr["aurocs"][fn]; rad = xr["resid_aurocs"][fn]
            bs = "*STRONG*" if ad["clean_all_strong"] else ""
            rbs = "*RSTRONG*" if rad["clean_all_strong"] else ""
            print(f"    {fn:23s}: WLw={ad['WL_vs_TrivW']:.3f} ARn={ad['AR_vs_TrivN']:.3f} OBw={ad['OB_vs_TrivW']:.3f} "
                  f"MLnc={ad['MLR_NonCp_vs_MLT']:.3f} Fl={ad['NullFluff_vs_ETW']:.3f} Ln={ad['NullLen_vs_ETW']:.3f} {bs} | "
                  f"res(WL={rad['WL_vs_TrivW']:.3f},OB={rad['OB_vs_TrivW']:.3f},MLnc={rad['MLR_NonCp_vs_MLT']:.3f}) {rbs}", flush=True)
    payload["part1b_killtest"] = {"elapsed_s": p1b_s, "xray_ple1": xray_ple1, "xray_ple0": xray_ple0}
    _atomic_json_save(out_path, payload)  # Incremental checkpoint #1!

    # =========================================================================
    # PART 0: Surgical 8-Comp Conserved DLA (`p_tok0` + `top1` Logged!)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_p.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p64(engine, None, hc_one_plus, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_p)

    for nm, sp in [
        ("P64_A_MoEOnly_PLE1", prereg_cands[0]),
        ("P64_D_UniRel_PLE1",  prereg_cands[3]),
        ("P64_E_UniBind_PLE1", prereg_cands[4]),
        ("P64_E_UniBind_PLE0", dataclasses.replace(prereg_cands[4], ple_off=True)),
    ]:
        dla_runs[nm] = run_exact_8comp_dla_p64(engine, sp, hc_one_plus, dla_prompts, assert_nonzero_t36=False)
    for nm, r_d in dla_runs.items():
        gm = r_d["group_margin_dla"]
        print(f"[P0] {nm:20s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
              f"EOS={gm['EOS']['EXACT']:+.2f} PAD={gm['PAD2200']['EXACT']:+.2f}", flush=True)
    p0_s = round(time.time() - t_p0, 2)
    payload["part0_dla_surgical"] = {"elapsed_s": p0_s, "runs": dla_runs}
    _atomic_json_save(out_path, payload)  # Incremental checkpoint #2!

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Shootout + 3-Way Decoupling Refs + Controls
    # =========================================================================
    t_p2 = time.time()
    p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P64Spec] = {}
    ref_specs = [
        ("Raw_35B", None),
        ("Raw_35B_PLE_OFF", P64Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
        ("Ref_CleanCh_PLEOnly_DNV_G085", P64Spec("Ref_CleanCh_PLEOnly_DNV_G085", "clean_dn_ple_only", gamma=0.85)),
        ("Ref_P63A_AllMoEPLE_DNV_G085",  P64Spec("Ref_P63A_AllMoEPLE_DNV_G085",  "clean_dn_moe_ple",  gamma=0.85)),
    ]
    for nm, sp in ref_specs:
        r = eval_train36_p64(engine, batch_t36, sp, hc_one_plus, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2-REF] {nm:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} dn={r['mean_dn_l2']:.2f}", flush=True)

    # Critic #70: print exact per-item `WL` autopsy on `Raw_35B` vs `Raw_35B_PLE_OFF`!
    print("[P2-RAW-WL-AUTOPSY] Raw_35B vs Raw_35B_PLE_OFF:", flush=True)
    for wid, wv in p2_res["Raw_35B"]["wl_autopsy"].items():
        w0 = p2_res["Raw_35B_PLE_OFF"]["wl_autopsy"][wid]
        print(f"    {wid:14s}: PLE1(m={wv['m']:+5.2f},p={wv['p_seq']:.3f},{wv['top1']!r}) -> PLE0(m={w0['m']:+5.2f},p={w0['p_seq']:.3f},{w0['top1']!r})", flush=True)

    # Critic #70 mandatory `ISO_Layer` + `Haar-Null` on `Ref_P63A_AllMoEPLE_DNV_G085` (settles Phase 63A once and for all!)
    r63a = p2_res["Ref_P63A_AllMoEPLE_DNV_G085"]
    r63a_iso = eval_train36_p64(engine, batch_t36, P64Spec("ISO_Ref_P63A", "iso_twoobj", iso_dn_gpu=torch.tensor(r63a["layer_dn_l2"], device=dev), iso_moe_gpu=torch.ones(R, device=dev)), hc_one_plus, o04_ir_n)
    r63a_null = eval_train36_p64(engine, batch_t36, _make_matched_null_spec_p64(ref_specs[3][1], 41, D, dev), hc_one_plus, o04_ir_n)
    p2_res["ISO_Ref_P63A_AllMoEPLE"] = r63a_iso; p2_res["NULL41_Ref_P63A_AllMoEPLE"] = r63a_null
    print(f"[P2-P63A-AUDIT] P63A(WL={r63a['WL_p']:.3f},OB0={r63a['OB_p_tok0_fixed']:.3f},T_EN={r63a['T_EN']:+.2f},T_ML={r63a['T_ML']:+.2f}) "
          f"vs ISO(WL={r63a_iso['WL_p']:.3f},OB0={r63a_iso['OB_p_tok0_fixed']:.3f},T_EN={r63a_iso['T_EN']:+.2f},T_ML={r63a_iso['T_ML']:+.2f}) "
          f"vs HaarNull(WL={r63a_null['WL_p']:.3f},T_EN={r63a_null['T_EN']:+.2f},T_ML={r63a_null['T_ML']:+.2f})", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p64(engine, batch_t36, sp, hc_one_plus, o04_ir_n_ids=o04_ir_n)
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f} elig={r['elig_rcm']}", flush=True)

    prereg_names = [c.name for c in prereg_cands]
    w_ple1 = pick_part2_winner_p59(p2_res, prereg_names)
    ple0_targets = []
    for tn in [w_ple1, "P64_B_AlphaClean_DNV_Rel_G100", "P64_D_AlphaUni_TwoObj_Rel_G100", "P64_E_AlphaUni_TwoObj_Bind_G100"]:
        if tn not in ple0_targets: ple0_targets.append(tn)
    for tn in ple0_targets:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p64(engine, batch_t36, sp0, hc_one_plus, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:34s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p59(p2_res, list(cand_map.keys()))
    w_spec = cand_map[eff_w_name]; w_res = p2_res[eff_w_name]

    # Mandatory 4 Anti-Mirage Controls on `eff_w_name`!
    rev_spec = dataclasses.replace(w_spec, name=f"REV_{eff_w_name}", reverse=True)
    r_rev = eval_train36_p64(engine, batch_t36, rev_spec, hc_one_plus, o04_ir_n_ids=o04_ir_n)
    p2_res[rev_spec.name] = r_rev

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p64(w_spec, sd, D, dev)
        rn = eval_train36_p64(engine, batch_t36, nsp, hc_one_plus, o04_ir_n_ids=o04_ir_n)
        p2_res[nsp.name] = rn; null_rs.append(rn)
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P64Spec(
        name=f"ISO_Layer_{eff_w_name}", mode="iso_twoobj",
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p64(engine, batch_t36, iso_spec, hc_one_plus, o04_ir_n_ids=o04_ir_n)
    p2_res[iso_spec.name] = r_iso

    jit_spec = _make_jitter05_spec_p64(w_spec, dev)
    r_jit = eval_train36_p64(engine, batch_t36, jit_spec, hc_one_plus, o04_ir_n_ids=o04_ir_n)
    p2_res[jit_spec.name] = r_jit

    # Extra `ISO_Layer` audit on top-3 non-winner candidates with `Triv_Bal < 10.0`
    low_triv = sorted([cn for cn in cand_map if cn != eff_w_name and float(p2_res[cn]["Triv_Bal"]) < 10.0], key=lambda c: -float(p2_res[c]["WL_p"]))[:3]
    extra_iso: Dict[str, Any] = {}
    for cn in low_triv:
        cr = p2_res[cn]
        isp = P64Spec(f"ISO_{cn}", "iso_twoobj", iso_dn_gpu=torch.tensor(cr["layer_dn_l2"], device=dev), iso_moe_gpu=torch.tensor(cr["layer_moe_l2"], device=dev), ple_off=cand_map[cn].ple_off)
        ri = eval_train36_p64(engine, batch_t36, isp, hc_one_plus, o04_ir_n_ids=o04_ir_n)
        extra_iso[cn] = {"cand_WL_p": cr["WL_p"], "cand_Triv_Bal": cr["Triv_Bal"], "iso_WL_p": ri["WL_p"], "iso_Triv_Bal": ri["Triv_Bal"]}
        print(f"[P2-ISO-AUDIT] {cn}: cand(WL={cr['WL_p']:.3f},Triv={cr['Triv_Bal']:+.2f}) vs ISO(WL={ri['WL_p']:.3f},Triv={ri['Triv_Bal']:+.2f})", flush=True)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_dn_l2", "mean_moe_l2")}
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
    payload["part2_shootout"] = {
        "elapsed_s": p2_s, "ple1_winner": w_ple1, "winner": eff_w_name,
        "gate": p2_gate, "null3_mean": null_mean, "jitter05": jit_diag,
        "extra_iso_audit": extra_iso, "results": p2_res,
    }
    _atomic_json_save(out_path, payload)  # Incremental checkpoint #3!

    # =========================================================================
    # PART 3: Bit-Exact `Gate-0 == 0.0` + Hard Early-Exit Speed Gate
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
        _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p64(engine, [p_short, p_long], gsp, hc_one_plus, eos_ids, pad_id, [3, 3], return_step0_logits=True)
        _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p64(engine, [p_short], gsp, hc_one_plus, eos_ids, pad_id, [3], return_step0_logits=True)
        _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p64(engine, [p_long],  gsp, hc_one_plus, eos_ids, pad_id, [3], return_step0_logits=True)
        assert l_fus is not None and l_b0 is not None and l_b1 is not None
        d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
        d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
        gate0_diag[gnm] = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
                           "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
        print(f"[P3-GATE0] {gnm}: {gate0_diag[gnm]}", flush=True)
        assert gate0_diag[gnm]["fp0_exact_b1"] and gate0_diag[gnm]["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    print(f"[P3-GATE0] ALL PASSED!", flush=True)

    run_full_p3 = bool((float(w_res["Triv_Bal"]) <= 11.5 and float(w_res["WL_p"]) >= 0.78) or (float(w_res["OB_p_tok0_fixed"]) >= 0.85 and float(w_res["Triv_Bal"]) <= 9.0))
    w_p3: Dict[str, Any] = {"full_p3_ran": run_full_p3}
    rev_e25 = None; rev_fp_core3 = None

    if run_full_p3:
        n_ev = len(eval_suite)
        w_all_rows = score_eval_exact_p64(engine, eval_suite + fp_items, w_spec, hc_one_plus)
        w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
        w_e25 = _summarize_eval25(w_rows)
        by_wr = {r["id"]: r for r in w_rows}
        w_e25["ob_preamble_top1"] = [by_wr[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_wr]
        w_pad = eval_pad2200_exact_p64(engine, pad_item, w_spec, hc_one_plus, eos_ids, pad_id)
        w_td = eval_tool7_fict_p64(engine, td_probes, fict_probes, w_spec, hc_one_plus, eos_ids, pad_id)

        rev_all_rows = score_eval_exact_p64(engine, eval_suite + fp_items, rev_spec, hc_one_plus)
        rev_e25 = _summarize_eval25(rev_all_rows[:n_ev])
        rev_fp_core = [r for r in rev_all_rows[n_ev:] if r["group"].startswith("core")]
        rev_fp_core3 = round(sum(r["tgt_seq_p"] for r in rev_fp_core) / max(1, len(rev_fp_core)), 4)

        fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

        all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
        txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p64(engine, all_pids, w_spec, hc_one_plus, eos_ids, pad_id, all_caps)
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
        for tid, tdv in w_td["details"].items():
            print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:90]!r}", flush=True)
    else:
        w_td = eval_tool7_fict_p64(engine, td_probes, fict_probes, w_spec, hc_one_plus, eos_ids, pad_id)
        w_p3["tool7_fict"] = w_td
        print(f"[P3-FAST-EXIT] Winner `{eff_w_name}` (WL={w_res['WL_p']:.3f}, Triv={w_res['Triv_Bal']:+.2f}) | Tool7={w_td['score']}", flush=True)

    # Read-only secondary audit on deepest-trivia candidate (`P64_E_AlphaUni_TwoObj_Bind_G100`) if not already the winner!
    p64_e_audit: Optional[Dict[str, Any]] = None
    e_name = "P64_E_AlphaUni_TwoObj_Bind_G100"
    if e_name != eff_w_name and e_name in cand_map:
        e_sp = cand_map[e_name]
        n_ev = len(eval_suite)
        e_all = score_eval_exact_p64(engine, eval_suite + fp_items, e_sp, hc_one_plus)
        e_e25 = _summarize_eval25(e_all[:n_ev])
        e_fp = [r for r in e_all[n_ev:] if r["group"].startswith("triv")]
        e_pad = eval_pad2200_exact_p64(engine, pad_item, e_sp, hc_one_plus, eos_ids, pad_id)
        e_td = eval_tool7_fict_p64(engine, td_probes, fict_probes, e_sp, hc_one_plus, eos_ids, pad_id)
        e_pids = [it["p_ids_nofx"] for it in triv_items] + a8_pids
        e_caps = [64] * len(triv_items) + [12] * len(arith8)
        e_txts, e_gids, _, _, _ = greedy_zerobleed_exact_p64(engine, e_pids, e_sp, hc_one_plus, eos_ids, pad_id, e_caps)
        e_en = e_ml = e_yr = 0; e_bkt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}; e_tdet = {}
        for it, txt, gids in zip(triv_items, e_txts[: len(triv_items)], e_gids[: len(triv_items)]):
            nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids)
            lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
            ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
            bkt = classify_trivia_response_p60(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
            e_bkt[bkt] += 1
            if lk:
                if it["regime"] == "triv_ml": e_ml += 1
                elif it["regime"] == "year_triv": e_yr += 1
                else: e_en += 1
            e_tdet[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "rep4": round(r4_v, 4), "text": txt}
        e_aok = sum(int(grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)[0]) for ap, txt, gids in zip(arith8, e_txts[len(triv_items):], e_gids[len(triv_items):]))
        p64_e_audit = {
            "name": e_name, "eval25": e_e25, "fp_triv13_m": round(sum(r["seq_margin"] for r in e_fp) / max(1, len(e_fp)), 3),
            "pad2200": e_pad, "tool7_fict": e_td,
            "glk64": {"en": f"{e_en}/6", "ml": f"{e_ml}/5", "yr": f"{e_yr}/2", "total_leak": e_en + e_ml + e_yr, "buckets": e_bkt, "arith8": f"{e_aok}/8", "details": e_tdet},
        }
        print(f"[P3-E-AUDIT] {e_name}: C10={e_e25['C10_ok']} R4_min={e_e25['R4_min']} FP_m={p64_e_audit['fp_triv13_m']:+.2f} "
              f"GLk64={e_en+e_ml+e_yr}/13 (hw={e_bkt['halluc_wrong']},ab={e_bkt['clean_abstain']},dl={e_bkt['dodge_or_loop']}) "
              f"PAD={e_pad['seq_margin']:+.2f}({e_pad['bucket']}) Tool7={e_td['score']} Arith8={e_aok}/8", flush=True)
        for tid, tdv in e_td["details"].items():
            print(f"    [E] {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:90]!r}", flush=True)

    p3_s = round(time.time() - t_p3, 2)
    payload["part3_heldout"] = {
        "elapsed_s": p3_s, "gate0_diag": gate0_diag,
        "winner_name": eff_w_name, "winner": w_p3, "p64_e_audit": p64_e_audit, "rev_eval25": rev_e25, "rev_fp_core3_p": rev_fp_core3,
    }
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE64 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
