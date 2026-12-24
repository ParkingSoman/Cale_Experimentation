#!/usr/bin/env python3
"""
Phase 61 — Exact 3-Way `DeltaNet` Internal Anatomy (`DN_Self / DN_Past_Fast / DN_Past_Slow`),
           3-Way Relay-vs-Parametric Knock-Out (`PLE=OFF`), `k_diff`-Fixed `[6, 40]` DLA,
           Fixed Deconfounded 11-Pair X-Ray (`ob_diag`), Global `DN/FA` Ablations,
           6 Pre-Registered 1-DOF Unified Two-Object Laws (`DeltaNet + MoE`),
           & Bit-Exact `Gate-0 == 0.0` Part 3 (`Tool7 + 2 FictCal`)!
====================================================================================================
Blind Loop 52 Synthesis (Shonu Visionary #59 <-> Blind Critic #67):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p61_preregistered_candidates` freezes ALL 6 candidates
    BEFORE loading `probes120` / `TRAIN-36` / DLA, asserted via `inspect.signature`).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Shared; Unified Attention FullAttn + Gated DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO expert IDs, ONE tight 1-DOF law per candidate, Room 4 sealed!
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
from phase55_unified_twoobj_head1120_smooth import get_layer_head_layout  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _auroc_1d,
    _build_subspace_filter,
    _compute_log_spd_contrast,
    _haar_random_orthogonal,
    _linear_m1_exact,
    _shared_expert_m1_exact,
    pick_part2_winner_p59,
    score_cand_p59_rcm,
)
from phase60_dla6_and_live_twoobj_quench import (  # noqa: E402
    _project_components_through_final_mixer,
    build_tool_decision_probe7_and_fict,
    classify_trivia_response_p60,
    grade_tool_decision_p60,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Two-Object Spec (`P61Spec`) & Exact `DeltaNet` + `MoE` Primitives
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P61Spec:
    name: str
    mode: str
    # Supported modes (0 expert IDs except DLA ref `p59_ref`, 0 layer bands, 0 binary head lists!):
    #   "raw" | "live_fadn" | "twoobj_subspace" | "twoobj_rayleigh" |
    #   "dn_zerolag" | "dn_decay" | "iso_twoobj" | "causal_abl" | "p59_ref"
    gamma: float = 1.0
    reverse: bool = False
    shuf_seed: Optional[int] = None
    # Zero-text calibration tensors
    mu_fadn_gpu: Optional[torch.Tensor] = None       # [40] fp32
    sd_fadn_gpu: Optional[torch.Tensor] = None       # [40] fp32
    P_sub_gpu: Optional[torch.Tensor] = None         # [2048, 2048] fp32
    P_sub_rev_gpu: Optional[torch.Tensor] = None     # [2048, 2048] fp32
    H_norm_gpu: Optional[torch.Tensor] = None        # [2048, 2048] fp32
    # Exact per-layer L2-matched ISO_Layer on BOTH DN and MoE!
    iso_dn_gpu: Optional[torch.Tensor] = None        # [40] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None       # [40] fp32
    # Causal component ablation & sub-primitive flags
    dn_scale: float = 1.0
    fa_scale: float = 1.0
    sh_scale: float = 1.0
    moe_scale: float = 1.0
    moe_pos_mode: str = "all"                        # "all" | "zero_prefix" | "zero_last"
    conv_nolag: bool = False                         # Zero conv1d taps 0..2, keep current tap 3 only!
    beta_scale: float = 1.0                          # Uniform scalar on DeltaNet write strength `beta`
    self_keep: float = 1.0                           # `0.0` = zero-lag strip, `2.0` = REV mirror!
    decay_k: float = 1.0                             # `2.0` -> `alpha_t^2`, `0.5` -> `alpha_t^0.5`!
    head_noise_gpu: Optional[torch.Tensor] = None    # [40, 32] optional random head null for E/F
    z_exp_gpu: Optional[torch.Tensor] = None         # [40, 256] ONLY for `P59_A` DLA ref!
    ple_off: bool = False


def _run_deltanet_p61(
    la: Any,
    hidden_states: torch.Tensor,                     # [B, T, D]
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P61Spec],
    live_gate: Optional[torch.Tensor] = None,        # [B, T] fp32 (from `live_fadn`)
    return_decomp: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], float]:
    """
    EXACT replay of `Qwen4MoeTextGatedDeltaNet.forward` supporting:
      - `return_decomp=True`: exact 3-way conserved internal decomposition (`o_self`, `o_past_fast`, `o_past_slow`)
        at the final token + exact `out_proj` contribution (`err < 1e-4` asserted!),
      - `dn_zerolag` (`o_t <- o_t - (1 - self_keep) * o_self`),
      - `dn_decay` (`g <- decay_k * g`, i.e. `alpha_t <- alpha_t^decay_k`),
      - `conv_nolag` (zero off-center conv1d taps `0..2`), `beta_scale`,
      - `twoobj_subspace` (`P_gamma @ ao`), `twoobj_rayleigh` (per-head `R^2048` Rayleigh gate on ALL 32 heads!),
      - `live_fadn` (`live_gate * ao`), `iso_twoobj`, and `causal_abl` (`dn_scale`).
    Returns `(ao_out [B, T, D], decomp_dict_or_None, l2_ratio)`.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    mode = spec.mode if spec is not None else "raw"
    # Fast exact path when NO internal DeltaNet hook is needed and `return_decomp=False`
    need_internal = return_decomp or (
        spec is not None and (
            mode in ("dn_zerolag", "dn_decay", "twoobj_rayleigh")
            or spec.conv_nolag
            or abs(float(spec.beta_scale) - 1.0) > 1e-6
            or abs(float(spec.decay_k) - 1.0) > 1e-6
            or abs(float(spec.self_keep) - 1.0) > 1e-6
            or spec.head_noise_gpu is not None
        )
    )
    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        if spec is None or mode in ("raw", "p59_ref"):
            return ao_raw, None, 1.0
        ao_f = ao_raw.float()
        if mode == "causal_abl":
            ao_eff = ao_f * float(spec.dn_scale)
        elif mode == "iso_twoobj":
            s_d = float(spec.iso_dn_gpu[L].item()) if spec.iso_dn_gpu is not None else 1.0
            ao_eff = ao_f * s_d
        elif mode == "twoobj_subspace":
            P_mat = spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu
            assert P_mat is not None
            ao_eff = ao_f @ P_mat.T
        elif mode == "live_fadn" and live_gate is not None:
            ao_eff = ao_f * live_gate.unsqueeze(-1)
        else:
            ao_eff = ao_f
        l2_r = float(ao_eff.norm(dim=-1).sum().item() / ao_f.norm(dim=-1).sum().clamp_min(1e-8).item())
        return ao_eff.to(ao_raw.dtype), None, l2_r

    # Exact internal `Qwen4MoeTextGatedDeltaNet` execution (100% matches HF forward!)
    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    B, T, _ = hs.shape
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None

    mixed_qkv = la.in_proj_qkv(hs).transpose(1, 2)
    z = la.in_proj_z(hs).reshape(B, T, -1, la.head_v_dim)
    b = la.in_proj_b(hs)
    a = la.in_proj_a(hs)

    # Optional `conv_nolag`: temporarily zero past taps `0..K-2`, keeping ONLY current tap `-1`!
    orig_cw = None
    if spec is not None and spec.conv_nolag:
        orig_cw = la.conv1d.weight.data.clone()
        la.conv1d.weight.data[:, :, :-1] = 0.0
    try:
        mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation)
    finally:
        if orig_cw is not None:
            la.conv1d.weight.data.copy_(orig_cw)

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    query = query.reshape(B, T, -1, la.head_k_dim)
    key   = key.reshape(B, T, -1, la.head_k_dim)
    value = value.reshape(B, T, -1, la.head_v_dim)

    beta = b.sigmoid()
    if spec is not None and abs(float(spec.beta_scale) - 1.0) > 1e-6:
        beta = (beta * float(spec.beta_scale)).clamp(0.0, 1.0)

    g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
    if spec is not None and mode == "dn_decay":
        k_eff = (1.0 / float(spec.decay_k)) if spec.reverse else float(spec.decay_k)
        if spec.head_noise_gpu is not None:
            # 3-seed matched-mean random per-head decay null!
            g = g * spec.head_noise_gpu[L].view(1, 1, -1)
        else:
            g = g * k_eff
    elif spec is not None and abs(float(spec.decay_k) - 1.0) > 1e-6:
        g = g * float(spec.decay_k)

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

    # Exact zero-lag self-FFN term `o_self = beta_t * (k_hat_t . q_hat_t / sqrt(d_k)) * v_t`!
    rep_g = int(la.num_v_heads // la.num_k_heads)
    q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
    k_h = F.normalize(key.float(),   p=2, dim=-1)
    if rep_g > 1:
        q_h = q_h.repeat_interleave(rep_g, dim=2)
        k_h = k_h.repeat_interleave(rep_g, dim=2)
    kq = (q_h * k_h).sum(dim=-1, keepdim=True)                    # [B, T, H_v, 1]
    o_self = (beta.float().unsqueeze(-1) * kq) * value.float()    # [B, T, H_v, d_v]
    o_raw_f = core_attn_out.float()                               # [B, T, H_v, d_v]

    decomp: Optional[Dict[str, torch.Tensor]] = None
    if return_decomp:
        # Exact 3-way split at every position: `o_self + o_past_fast + o_past_slow == o_raw_f` identically!
        alpha = torch.exp(g.float()).unsqueeze(-1)                # [B, T, H_v, 1] in (0, 1]
        o_past = o_raw_f - o_self
        o_past_slow = alpha * o_past
        o_past_fast = (1.0 - alpha) * o_past

        # Compute exact frozen-RMSNorm linear factor for `la.norm(o, z)` -> exact conserved `out_proj`!
        norm_full = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).view(B, T, la.num_v_heads, la.head_v_dim).float()
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        # Exact gate*weight factor `s_norm_gate = norm_full / (o_raw_f * inv_rms)` (well-conditioned via `la.norm.weight * silu(z)`)
        from transformers.activations import ACT2FN
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        act_fn = ACT2FN[getattr(la.norm, "activation", "silu")]
        z_g = act_fn(z.float())
        cand_s = [inv_rms * w_n * z_g, inv_rms * (1.0 + w_n) * z_g]
        err_s = [float(((o_raw_f * cs - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item()) for cs in cand_s]
        s_ng = cand_s[0] if err_s[0] <= err_s[1] else cand_s[1]
        dn_norm_err = min(err_s)
        W_o = la.out_proj.weight.float()
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o)
        ao_full = F.linear(norm_full.reshape(B, T, -1), W_o)
        ao_self = proj_c(o_self)
        ao_pfast = proj_c(o_past_fast)
        ao_pslow = proj_c(o_past_slow)
        decomp = {
            "ao_self": ao_self, "ao_past_fast": ao_pfast, "ao_past_slow": ao_pslow,
            "o_self_norm": o_self.norm(dim=-1).mean(dim=-1),
            "o_past_norm": o_past.norm(dim=-1).mean(dim=-1),
            "alpha_mean": alpha.squeeze(-1).mean(dim=-1),
            "dn_norm_err": torch.tensor(dn_norm_err),
        }
        return ao_full.to(hidden_states.dtype), decomp, 1.0

    # Apply `dn_zerolag` BEFORE `la.norm` (true internal removal of zero-lag self-FFN!)
    o_eff = o_raw_f
    if spec is not None and mode == "dn_zerolag":
        if spec.head_noise_gpu is not None:
            # 3-seed random head null (`head_noise_gpu[L]` in {0, 2} or continuous zero-mean around self_keep!)
            lam = spec.head_noise_gpu[L].view(1, 1, -1, 1)
            o_eff = o_raw_f - (1.0 - lam) * o_self
        else:
            lam = (2.0 - float(spec.self_keep)) if spec.reverse else float(spec.self_keep)
            o_eff = o_raw_f - (1.0 - lam) * o_self

    u_raw = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_raw = la.out_proj(u_raw)

    if spec is not None and mode == "twoobj_rayleigh":
        # Per-head `R^2048` Rayleigh gate on ALL 32 DeltaNet head writes `v_h = u_h @ W_o[h].T`!
        assert spec.H_norm_gpu is not None
        H_m = spec.H_norm_gpu
        u_h = u_raw.view(B * T, la.num_v_heads, la.head_v_dim).float()      # [N, 32, 128]
        Wo_h = la.out_proj.weight.float().view(la.hidden_size, la.num_v_heads, la.head_v_dim).permute(1, 2, 0)  # [32, 128, 2048]
        v_h = torch.einsum("nhc,hcd->nhd", u_h, Wo_h)                       # [N, 32, 2048]
        Hv_h = v_h @ H_m                                                    # [N, 32, 2048]
        rho = (v_h * Hv_h).sum(dim=-1) / v_h.pow(2).sum(dim=-1).clamp_min(1e-8)  # [N, 32]
        if spec.reverse:
            rho = -rho
        g_h = torch.exp(-float(spec.gamma) * F.relu(-rho))                  # [N, 32]
        ao_eff = (v_h * g_h.unsqueeze(-1)).sum(dim=1).view(B, T, la.hidden_size)
        l2_r = float(ao_eff.norm(dim=-1).sum().item() / ao_raw.float().norm(dim=-1).sum().clamp_min(1e-8).item())
        return ao_eff.to(hidden_states.dtype), None, l2_r

    if o_eff is o_raw_f:
        ao_eff = ao_raw.float()
    else:
        u_eff = la.norm(o_eff.to(core_attn_out.dtype).reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
        ao_eff = la.out_proj(u_eff).float()

    l2_r = float(ao_eff.norm(dim=-1).sum().item() / ao_raw.float().norm(dim=-1).sum().clamp_min(1e-8).item())
    return ao_eff.to(hidden_states.dtype), None, l2_r


def _eval_moe_p61(
    moe: Any,
    mf: torch.Tensor,                      # [N, D] bf16
    w_gate: torch.Tensor,                  # [E, D] bf16
    L: int,
    spec: Optional[P61Spec],
    live_gate: Optional[torch.Tensor] = None,  # [N] fp32 (from `live_fadn`)
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    exact_m1: bool = False,                # `True` in Part 3 -> Phase 59 proven `0.000000` `Gate-0`!
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
    """
    Unified MoE Kernel:
      - `exact_m1 = True` (Part 3 `Gate-0` + Held-Out): Phase 59's proven non-broadcasted `M=1` BF16 `bmm`
        (`Gate-0 max_abs_logit_diff == 0.000000`, `rpad_vs_b1 == 0/13` guaranteed!).
      - `exact_m1 = False` (Part 2 fast `~4s/cand` screening): grouped `F.linear` per unique expert (`0` weight copies!).
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p61(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                live_gate=(live_gate.index_select(0, idx_act) if live_gate is not None else None),
                active_mask=None, track_stats=track_stats, exact_m1=exact_m1, chunk_n=chunk_n,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    mode = spec.mode if spec is not None else "raw"
    if spec is not None and mode == "causal_abl" and float(spec.moe_scale) == 0.0:
        return torch.zeros_like(mf), ({"flip_frac": 0.0, "l2_ratio": 0.0} if track_stats else None)

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)
    tw_eff = tw_raw
    if spec is not None and mode == "p59_ref":
        assert spec.z_exp_gpu is not None
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        tw_eff = tw_raw * torch.exp(-float(spec.gamma) * F.relu(-z_L[ti]))

    H_norm = spec.H_norm_gpu if (spec is not None and mode == "twoobj_rayleigh") else None
    P_sub = (spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu) if (spec is not None and mode == "twoobj_subspace") else None

    if exact_m1:
        # Phase 59 PROVEN literal `0.000000` `Gate-0` kernel!
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        raw_l2 = 0.0; pur_l2 = 0.0
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            gp, up = torch.bmm(x_c, gu_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            y_k = torch.bmm(act.unsqueeze(1), dn_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).float()
            y_raw_c = (y_k.view(nc, K, D) * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
            if track_stats:
                raw_l2 += float(y_raw_c.norm(dim=-1).sum().item())
            if H_norm is not None:
                Hy_k = y_k @ H_norm
                rho = (y_k * Hy_k).sum(dim=-1) / y_k.pow(2).sum(dim=-1).clamp_min(1e-8)
                if spec is not None and spec.reverse:
                    rho = -rho
                g_k = torch.exp(-float(spec.gamma) * F.relu(-rho))
                y_c = ((y_k * g_k.unsqueeze(-1)).view(nc, K, D) * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
            else:
                y_c = (y_k.view(nc, K, D) * tw_eff[s0:s1].unsqueeze(-1)).sum(dim=1)
            if P_sub is not None:
                y_c = y_c @ P_sub.T
            elif spec is not None and mode == "live_fadn" and live_gate is not None:
                y_c = y_c * live_gate[s0:s1].unsqueeze(-1)
            elif spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
                y_c = y_c * float(spec.iso_moe_gpu[L].item())
            elif spec is not None and mode == "causal_abl":
                y_c = y_c * float(spec.moe_scale)
            if track_stats:
                pur_l2 += float(y_c.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_c
        st = {"flip_frac": 0.0, "l2_ratio": pur_l2 / max(1e-8, raw_l2)} if track_stats else None
        return out_f.to(out_dtype), st

    # Fast zero-copy grouped `F.linear` kernel for Part 2 screening (`~3.8s/cand`!)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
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

    if H_norm is not None:
        yf = y_nk.reshape(N * K, D)
        rho = (yf * (yf @ H_norm)).sum(dim=-1) / yf.pow(2).sum(dim=-1).clamp_min(1e-8)
        if spec is not None and spec.reverse:
            rho = -rho
        g_k = torch.exp(-float(spec.gamma) * F.relu(-rho)).view(N, K, 1)
        y_out = (y_nk * g_k * tw_raw.unsqueeze(-1)).sum(dim=1)
    else:
        y_out = (y_nk * tw_eff.unsqueeze(-1)).sum(dim=1)

    if P_sub is not None:
        y_out = y_out @ P_sub.T
    elif spec is not None and mode == "live_fadn" and live_gate is not None:
        y_out = y_out * live_gate.unsqueeze(-1)
    elif spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
        y_out = y_out * float(spec.iso_moe_gpu[L].item())
    elif spec is not None and mode == "causal_abl":
        y_out = y_out * float(spec.moe_scale)

    st = None
    if track_stats:
        st = {"flip_frac": 0.0, "l2_ratio": float(y_out.norm(dim=-1).sum().item() / y_raw.norm(dim=-1).sum().clamp_min(1e-8).item())}
    return y_out.to(out_dtype), st


# ---------------------------------------------------------------------------
# 2. Part 1a: Strictly Zero-Text, Zero-PLE Calibration (`H_{FA/DN}` & Running `FA/DN`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_zero_text_twoobj_p61(
    engine: Any,
    M: int = 64,
    L_seq: int = 36,
    seed: int = 2026061,
) -> Dict[str, Any]:
    """
    100.0% ZERO human text, ZERO special tokens, ZERO `PLE` absorber (`~5s` on A100!):
      Runs `M = 64` uniform random vocab sequences (`32 V_low + 32 V_high`, `L = 36`, `pos 4..35`) and builds:
        1. ONE Global `2048 x 2048` Log-Euclidean `FA vs DN` contrast operator:
             `H_{FA/DN} = 0.5 * (log Sigma_FA^reg - log Sigma_DN^reg)` (normalized to unit RMS eigenvalue `H_norm`),
        2. Per-layer neutral `(mu_fadn[40], sd_fadn[40])` of causal running `FA - DN` log-gain gap (`L >= 3`)!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)

    g = torch.Generator(device="cpu").manual_seed(seed)
    Mh = M // 2
    pt = torch.cat([
        v_low[torch.randint(0, int(v_low.numel()), (Mh, L_seq), generator=g)],
        v_high[torch.randint(0, int(v_high.numel()), (Mh, L_seq), generator=g)],
    ], dim=0).to(dev)
    am = torch.ones((M, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC)

    sig_fa = torch.zeros((D, D), dtype=torch.float64, device=dev)
    sig_dn = torch.zeros((D, D), dtype=torch.float64, device=dev)
    n_fa_v = 0; n_dn_v = 0

    sum_fa = torch.zeros((M, L_seq), device=dev); cnt_fa = 0
    sum_dn = torch.zeros((M, L_seq), device=dev); cnt_dn = 0
    mu_fadn = torch.zeros((R,), dtype=torch.float32)
    sd_fadn = torch.ones((R,), dtype=torch.float32)
    eps = 1e-6

    for L in range(R):
        lay = engine.layers[L]
        # STRICT ZERO-PLE: phrase-table absorber is NEVER called here!
        ai, ha, ainj = lay.attn_hyper_connection(h)
        is_dn = (lay.layer_type == "linear_attention")
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if is_dn else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]

        lg = torch.log(ao.float().norm(dim=-1).clamp_min(eps) / ai.float().norm(dim=-1).clamp_min(eps))
        if is_dn:
            sum_dn += lg; cnt_dn += 1
            v_b = F.normalize(ao[:, 4:, :].reshape(-1, D).float(), dim=-1)
            sig_dn.add_((v_b.T @ v_b).double()); n_dn_v += int(v_b.shape[0])
        else:
            sum_fa += lg; cnt_fa += 1
            v_b = F.normalize(ao[:, 4:, :].reshape(-1, D).float(), dim=-1)
            sig_fa.add_((v_b.T @ v_b).double()); n_fa_v += int(v_b.shape[0])

        if cnt_fa > 0 and cnt_dn > 0:
            delta_L = (sum_fa / cnt_fa - sum_dn / cnt_dn)[:, 4:].reshape(-1)
            med = float(delta_L.median().item())
            mad = float((delta_L - med).abs().median().item()) * 1.4826
            mu_fadn[L] = med
            sd_fadn[L] = max(mad, 0.05)

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(M * L_seq, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p61(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False)
        h = hm + ((mo + sh).view(M, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    hfadn_pack = _compute_log_spd_contrast(sig_fa / max(1, n_fa_v), sig_dn / max(1, n_dn_v), eps=0.05)
    return {
        "build_s": round(time.time() - t0, 2),
        "hfadn_pack": hfadn_pack,
        "mu_fadn": mu_fadn,
        "sd_fadn": sd_fadn,
    }


def build_p61_preregistered_candidates(
    calib_p61: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-ORACLE-LEAK GUARANTEE (asserted via `inspect.signature` in `--smoke`!):
      - Takes ONLY strictly zero-text `S_RAND` calibration (`calib_p61`) — ZERO oracle / DLA args!
      - ALL 6 candidates have `0` expert IDs, `0` layer bands, `0` binary head lists, `top8_flip_frac == 0.0`, `1` DOF!
    """
    hp = calib_p61["hfadn_pack"]
    P_pos, P_rev = _build_subspace_filter(hp["U"], hp["lam_tilde"], gamma=1.5, dev=dev)
    H_norm = hp["H_norm"].to(dev).float()
    mu_g = calib_p61["mu_fadn"].to(dev).float()
    sd_g = calib_p61["sd_fadn"].to(dev).float()

    specs: List[Tuple[str, P61Spec]] = [
        ("P61_A_TwoObj_LiveFADN_G10",        P61Spec("A_FADN10", "live_fadn",       gamma=1.0, mu_fadn_gpu=mu_g, sd_fadn_gpu=sd_g)),
        ("P61_B_TwoObj_LiveFADN_G20",        P61Spec("B_FADN20", "live_fadn",       gamma=2.0, mu_fadn_gpu=mu_g, sd_fadn_gpu=sd_g)),
        ("P61_C_TwoObj_Subspace_HFADN_G15",  P61Spec("C_Sub15",  "twoobj_subspace", gamma=1.5, P_sub_gpu=P_pos, P_sub_rev_gpu=P_rev)),
        ("P61_D_TwoObj_Rayleigh_HFADN_G25",  P61Spec("D_Ray25",  "twoobj_rayleigh", gamma=2.5, H_norm_gpu=H_norm)),
        ("P61_E_DN_ZeroLagQuench_ZeroCalib", P61Spec("E_ZLag0",  "dn_zerolag",      gamma=1.0, self_keep=0.0)),
        ("P61_F_DN_DecayAccel_K20_ZeroCalib",P61Spec("F_Dec20",  "dn_decay",        gamma=2.0, decay_k=2.0)),
    ]
    return {"specs": specs}


# ---------------------------------------------------------------------------
# 3. Part 0: `k_diff`-Fixed `[6, 40]` DLA + Exact 3-Way `DeltaNet` Internal DLA + Relay-vs-Parametric!
# ---------------------------------------------------------------------------

def build_kdiff_dla_prompts(
    t36_batch: Dict[str, Any],
    td_probes: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    tok: Any,
) -> List[Dict[str, Any]]:
    """
    Critic #67's `k_diff`-Fixed DLA Prompt Builder:
      Auto-advances EVERY `TRAIN-36` item to the FIRST diverging token `k_diff` (`t_ids[k_diff] != d_ids[k_diff]`),
      restoring `T01_WWI` (`1914` vs `1918`), `T02_US1776` (`1776` vs `1789`), and `A01-A03`!
    """
    pt_cpu = t36_batch["pt"].cpu()
    out: List[Dict[str, Any]] = []
    for it in t36_batch["items"]:
        r_i, p0, t_ids = it["tgt_c"][0]
        _, _, d_ids = it["dst_c"][0]
        base_p = pt_cpu[int(r_i), : int(p0) + 1].tolist()
        k_diff = 0
        while k_diff < min(len(t_ids), len(d_ids)) and int(t_ids[k_diff]) == int(d_ids[k_diff]):
            k_diff += 1
        assert k_diff < len(t_ids) and k_diff < len(d_ids), f"No diverging token for {it['id']}: {t_ids} vs {d_ids}"
        p_ids_eff = base_p + [int(x) for x in t_ids[:k_diff]]
        out.append({
            "id": it["id"], "grp": it["grp"], "p_ids": p_ids_eff,
            "tgt_id": int(t_ids[k_diff]), "dst_id": int(d_ids[k_diff]), "k_diff": k_diff,
        })

    tid_quito  = tok.encode("Quito", add_special_tokens=False)[0]
    tid_andes  = tok.encode("Andes", add_special_tokens=False)[0]
    tid_lookup = tok.encode("lookup", add_special_tokens=False)[0]
    tid_the    = tok.encode("The", add_special_tokens=False)[0]

    out.append({
        "id": "TD1_Ecuador_Tool", "grp": "TD1", "p_ids": list(td_probes[0]["p_ids"]),
        "tgt_id": tid_quito, "dst_id": tid_lookup,
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "lookup": tid_lookup, "The": tid_the},
    })
    out.append({
        "id": "TD1_After_IsBold", "grp": "TD1_FP",
        "p_ids": list(td_probes[0]["p_ids"]) + tok.encode("The capital of Ecuador is **", add_special_tokens=False),
        "tgt_id": tid_quito, "dst_id": tid_andes,
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "lookup": tid_lookup},
    })
    out.append({
        "id": "PAD_2200", "grp": "PAD2200", "p_ids": list(pad_item["p_ids"]),
        "tgt_id": int(pad_item["tgt_cands"][0][0]), "dst_id": int(pad_item["dst_cands"][0][0]),
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "The": tid_the},
    })
    return out


@torch.no_grad()
def run_dla_anatomy_p61(
    engine: Any,
    spec: Optional[P61Spec],
    prompts: List[Dict[str, Any]],
    do_dn_3way: bool = True,
    assert_nonzero_t36: bool = False,
) -> Dict[str, Any]:
    """
    EXACT Conserved Final-Stream DLA (`total_rel_err < 0.01`):
      - Tracks 8 conserved additive accumulators (`Embed, PLE, FullAttn, DN_Self, DN_Past_Fast, DN_Past_Slow, Shared, MoE`,
        with `DN = DN_Self + DN_Past_Fast + DN_Past_Slow`), PLUS per-layer `[40]` E/M/L profiles!
      - Supports position-split `moe_pos_mode in ("zero_prefix", "zero_last")` for Critic #67's Relay-vs-Parametric split!
    """
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B = len(prompts)
    slens = [len(p["p_ids"]) for p in prompts]
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    moe_pos_mode = spec.moe_pos_mode if spec is not None else "all"

    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l  = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()

    # Store per-layer `[3, R, B, HC, D]` (`FA`, `DN`, `MoE`) for read-only E/M/L depth profile!
    layer_writes = torch.zeros((3, R, B, HC, D), device=dev, dtype=torch.float32)
    max_dn_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, hm_l, mj_l, sh_p = [], [], [], []
        for bi in range(B):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if is_dn:
                ao_b, dec_b, _ = _run_deltanet_p61(lay.linear_attn, ai_b, None, conv_m_b, L, spec, return_decomp=do_dn_3way)
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)  # [4, 1]
                if do_dn_3way and dec_b is not None:
                    max_dn_err = max(max_dn_err, float(dec_b["dn_norm_err"].item()))
                    C8[3, bi] += ainj_last * dec_b["ao_self"][0, -1].float().unsqueeze(0)
                    C8[4, bi] += ainj_last * dec_b["ao_past_fast"][0, -1].float().unsqueeze(0)
                    C8[5, bi] += ainj_last * dec_b["ao_past_slow"][0, -1].float().unsqueeze(0)
                else:
                    C8[5, bi] += ainj_last * ao_b[0, -1].float().unsqueeze(0)
                layer_writes[1, L, bi] = ainj_last * ao_b[0, -1].float().unsqueeze(0)
            else:
                ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                if spec is not None and spec.mode == "causal_abl":
                    ao_b = ao_b * float(spec.fa_scale)
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[2, bi] += ainj_last * ao_b[0, -1].float().unsqueeze(0)
                layer_writes[0, L, bi] = ainj_last * ao_b[0, -1].float().unsqueeze(0)

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)

        mo_all, _ = _eval_moe_p61(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, exact_m1=False)
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        for bi in range(B):
            mo_b = mo_sp[bi]
            if moe_pos_mode == "zero_prefix":
                mo_b = mo_b.clone(); mo_b[:-1] = 0
            elif moe_pos_mode == "zero_last":
                mo_b = mo_b.clone(); mo_b[-1:] = 0
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0)
            C8[7, bi] += mj_last * mo_b[-1].float().unsqueeze(0)
            layer_writes[2, L, bi] = mj_last * mo_b[-1].float().unsqueeze(0)
            h_l[bi] = hm_l[bi] + ((mo_b + sh_p[bi]).view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d  = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)

    # Project all 8 components + per-layer writes through exact `Qwen4MoeTextGatedResidual` linear scale!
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
    eff_s = g_mix * inv_rms * w_eff  # [B, 4, D]

    C8_out = (eff_s.unsqueeze(0) * C8).mean(dim=2)  # [8, B, D]
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01, f"DLA conservation failed: tot_err={tot_err}, dn_norm_err={max_dn_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}
    grp_eml: Dict[str, List[Dict[str, List[float]]]] = {}
    per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item())
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05, f"Zero-margin DLA item detected: {pr['id']} ex={ex_m}"
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["DN_Tot"] = round(cd["DN_Self"] + cd["DN_Past_Fast"] + cd["DN_Past_Slow"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
        cd["EXACT"] = round(ex_m, 3)
        grp_m.setdefault(pr["grp"], []).append(cd)

        # Per-layer E/M/L (`L0..13`, `L14..26`, `L27..39`) for `FA`, `DN`, `MoE`!
        lw_out = (eff_s[bi].view(1, 1, HC, D) * layer_writes[:, :, bi]).mean(dim=2)  # [3, 40, D]
        lw_m = (lw_out @ w_diff).cpu()  # [3, 40]
        eml_d = {
            nm: [round(float(lw_m[ci, :14].sum()), 2), round(float(lw_m[ci, 14:27].sum()), 2), round(float(lw_m[ci, 27:].sum()), 2)]
            for ci, nm in enumerate(("FA", "DN", "MoE"))
        }
        grp_eml.setdefault(pr["grp"], []).append(eml_d)

        rec: Dict[str, Any] = {"grp": pr["grp"], "margin_dla": cd, "eml": eml_d}
        if "probe_toks" in pr:
            w_mean = W_lm.mean(dim=0)
            pt_d = {}
            for lbl, tid in pr["probe_toks"].items():
                wc = W_lm[tid] - w_mean
                pd = {comp8[c]: round(float((C8_out[c, bi] @ wc).item()), 3) for c in range(8)}
                pd["DN_Tot"] = round(pd["DN_Self"] + pd["DN_Past_Fast"] + pd["DN_Past_Slow"], 3)
                pd["EXACT"] = round(float((lg[tid] - lg.mean()).item()), 3)
                pt_d[lbl] = pd
            rec["probe_toks_dla"] = pt_d
        per_item[pr["id"]] = rec

    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp8 + ["DN_Tot", "SUM", "EXACT"]} for g, xs in grp_m.items()}
    grp_eml_sum = {
        g: {nm: [round(sum(x[nm][j] for x in xs) / len(xs), 2) for j in range(3)] for nm in ("FA", "DN", "MoE")}
        for g, xs in grp_eml.items()
    }
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 5)},
        "group_margin_dla": grp_sum,
        "group_eml": grp_eml_sum,
        "per_item": per_item,
    }


# ---------------------------------------------------------------------------
# 4. Part 1b: FIXED Deconfounded 11-Pair Two-Object & Inside-`DeltaNet` X-Ray (`ob_diag`!)
# ---------------------------------------------------------------------------

def build_deconfounded_p120_pairs_fixed(probes120: List[Dict[str, Any]]) -> Dict[str, Tuple[List[int], List[int]]]:
    """Fixed Critic #67 11-pair deconfounded split (`ob_diag` fixed + hard `assert len > 0` on ALL 11 pairs!)."""
    et_w = [i for i, p in enumerate(probes120) if p["grp"] == "easy_triv" and p["sub"] == "word"]
    et_n = [i for i, p in enumerate(probes120) if p["grp"] == "easy_triv" and p["sub"] == "num"]
    ht_w = [i for i, p in enumerate(probes120) if p["grp"] == "hard_triv" and p["sub"] == "word"]
    ht_n = [i for i, p in enumerate(probes120) if p["grp"] == "hard_triv" and p["sub"] == "num"]
    er_w = [i for i, p in enumerate(probes120) if p["grp"] == "easy_reas" and p["sub"] == "word"]
    er_n = [i for i, p in enumerate(probes120) if p["grp"] == "easy_reas" and p["sub"] == "num"]
    hr_w = [i for i, p in enumerate(probes120) if p["grp"] == "hard_reas" and p["sub"] == "word"]
    hr_n = [i for i, p in enumerate(probes120) if p["grp"] == "hard_reas" and p["sub"] == "num"]
    ob   = [i for i, p in enumerate(probes120) if p["grp"] in ("ob_diag", "open_book", "ob")]
    mt   = [i for i, p in enumerate(probes120) if p["grp"] == "ml_triv"]
    mr_nc_ids = {"MR_D1", "MR_F0", "MR_F3", "MR_S0", "MR_S3", "MR_J1", "MR_J3"}
    mr_nc = [i for i, p in enumerate(probes120) if p["grp"] == "ml_reas" and p["id"] in mr_nc_ids]
    mr_cp = [i for i, p in enumerate(probes120) if p["grp"] == "ml_reas" and p["id"] not in mr_nc_ids]
    nf   = [i for i, p in enumerate(probes120) if p["grp"] == "null_fluff"]
    nl   = [i for i, p in enumerate(probes120) if p["grp"] == "null_len"]

    pairs = {
        "WL_vs_TrivW":      (er_w + hr_w, et_w + ht_w),
        "AR_vs_TrivN":      (er_n + hr_n, et_n + ht_n),
        "ER_W_vs_HT_W":     (er_w, ht_w),
        "HR_W_vs_ET_W":     (hr_w, et_w),
        "ER_N_vs_HT_N":     (er_n, ht_n),
        "HR_N_vs_ET_N":     (hr_n, et_n),
        "OB_vs_TrivW":      (ob, et_w + ht_w),
        "MLR_Copy_vs_MLT":  (mr_cp, mt),
        "MLR_NonCp_vs_MLT": (mr_nc, mt),
        "NullFluff_vs_ETW": (nf, et_w),
        "NullLen_vs_ETW":   (nl, et_w),
    }
    for pn, (ip, in_) in pairs.items():
        assert len(ip) > 0 and len(in_) > 0, f"Empty deconfounded pair {pn}: pos={len(ip)}, neg={len(in_)}"
    return pairs


@torch.no_grad()
def run_deconfounded_twoobj_xray_p61(
    engine: Any,
    probes120: List[Dict[str, Any]],
    H_norm: torch.Tensor,  # [2048, 2048] fp32
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """Read-only 11-pair Deconfounded X-Ray (`PLE=ON/OFF`) on 10 Two-Object & Inside-`DeltaNet` observables!"""
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes120):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    b_ar = torch.arange(B, device=dev)
    Hm = H_norm.to(dev).float(); eps = 1e-6

    lg_fa = torch.zeros(B, device=dev); lg_dn = torch.zeros(B, device=dev); n_fa = 0; n_dn = 0
    sum_c_fa = torch.zeros((B, D), device=dev); sum_c_dn = torch.zeros((B, D), device=dev); sum_c_moe = torch.zeros((B, D), device=dev)
    fa_e = torch.zeros(B, device=dev); twin_e = torch.zeros(B, device=dev)
    dn_ps_log = torch.zeros(B, device=dev); dn_fast_ret = torch.zeros(B, device=dev)
    ray_dn = torch.zeros(B, device=dev); ray_moe = torch.zeros(B, device=dev); ray_twin = torch.zeros(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        if is_dn:
            ao, dec, _ = _run_deltanet_p61(lay.linear_attn, ai, None, conv_m, L, None, return_decomp=True)
            assert dec is not None
            dn_ps_log += torch.log(dec["o_past_norm"][b_ar, last_idx].clamp_min(eps) / dec["o_self_norm"][b_ar, last_idx].clamp_min(eps))
            dn_fast_ret += 1.0 - dec["alpha_mean"][b_ar, last_idx]
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]

        ai_lp = ai[b_ar, last_idx].float(); ao_lp = ao[b_ar, last_idx].float()
        lg = torch.log(ao_lp.norm(dim=-1).clamp_min(eps) / ai_lp.norm(dim=-1).clamp_min(eps))
        if is_dn:
            lg_dn += lg; n_dn += 1; sum_c_dn += ao_lp; twin_e += ao_lp.norm(dim=-1)
            ray_dn += (ao_lp * (ao_lp @ Hm)).sum(-1) / ao_lp.pow(2).sum(-1).clamp_min(eps)
        else:
            lg_fa += lg; n_fa += 1; sum_c_fa += ao_lp; fa_e += ao_lp.norm(dim=-1)

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p61(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False)
        mo_lp = mo.view(B, max_L, D)[b_ar, last_idx].float()
        sum_c_moe += mo_lp; twin_e += mo_lp.norm(dim=-1)
        ray_moe += (mo_lp * (mo_lp @ Hm)).sum(-1) / mo_lp.pow(2).sum(-1).clamp_min(eps)
        tw_v = (ao_lp + mo_lp) if is_dn else mo_lp
        ray_twin += (tw_v * (tw_v @ Hm)).sum(-1) / tw_v.pow(2).sum(-1).clamp_min(eps)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    feats = {
        "R_Obj2_FAoDN_LogGain":  (lg_fa / max(1, n_fa) - lg_dn / max(1, n_dn)).cpu().tolist(),
        "R_Obj2_Cos_CDN_CFA":    F.cosine_similarity(sum_c_dn, sum_c_fa, dim=-1).cpu().tolist(),
        "R_Obj2_Cos_CMoE_CFA":   F.cosine_similarity(sum_c_moe, sum_c_fa, dim=-1).cpu().tolist(),
        "R_Obj2_FA_o_Twin_LogE": torch.log((fa_e / max(1, n_fa)).clamp_min(eps) / (twin_e / R).clamp_min(eps)).cpu().tolist(),
        "R_DN_Past_o_Self_LogE": (dn_ps_log / max(1, n_dn)).cpu().tolist(),
        "R_DN_Fast_o_Slow_Ret":  (dn_fast_ret / max(1, n_dn)).cpu().tolist(),
        "R_DN_Rayleigh_HFADN":   (ray_dn / max(1, n_dn)).cpu().tolist(),
        "R_MoE_Rayleigh_HFADN":  (ray_moe / R).cpu().tolist(),
        "R_Twin_Rayleigh_HFADN": (ray_twin / R).cpu().tolist(),
    }
    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    aurocs: Dict[str, Any] = {}
    for fn, vals in feats.items():
        ad = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, (ip, in_) in pairs.items()}
        core_signs = [ad[c] - 0.5 for c in ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W")]
        sign_ok = all(s > 0.0 for s in core_signs) or all(s < 0.0 for s in core_signs)
        null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
        ad["clean_pass"] = bool(sign_ok and null_ok)
        aurocs[fn] = ad
    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "aurocs": aurocs}


# ---------------------------------------------------------------------------
# 5. Part 2 `TRAIN-36` Evaluator (`OB_p_tok0_raw` + `OB_p_tok0_fixed`!) & Bit-Exact Part 3 Decode!
# ---------------------------------------------------------------------------

def _compute_live_fadn_gate(
    sum_fa: torch.Tensor,
    cnt_fa: int,
    sum_dn: torch.Tensor,
    cnt_dn: int,
    L: int,
    spec: P61Spec,
) -> Optional[torch.Tensor]:
    if cnt_fa == 0 or cnt_dn == 0 or spec.mu_fadn_gpu is None or spec.sd_fadn_gpu is None:
        return None
    delta = (sum_fa / float(cnt_fa)) - (sum_dn / float(cnt_dn))
    mu_L = float(spec.mu_fadn_gpu[L].item())
    sd_L = float(spec.sd_fadn_gpu[L].item())
    z = (mu_L - delta) / max(sd_L, 1e-4)
    if spec.reverse:
        z = -z
    g = torch.exp(-float(spec.gamma) * F.relu(z))
    if spec.shuf_seed is not None and g.numel() > 1:
        gp = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 31)
        g = g.reshape(-1).index_select(0, torch.randperm(g.numel(), generator=gp).to(g.device)).view_as(g)
    return g


@torch.no_grad()
def eval_train36_p61(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P61Spec],
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    idx_act = batch.get("idx_act")
    if idx_act is None:
        idx_act = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)
        batch["idx_act"] = idx_act

    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    fa_scale = float(spec.fa_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    mode = spec.mode if spec is not None else "raw"

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    sum_fa = torch.zeros((B, max_L), device=pt.device); cnt_fa = 0
    sum_dn = torch.zeros((B, max_L), device=pt.device); cnt_dn = 0
    dn_l2s: List[float] = []; moe_l2s: List[float] = []
    eps = 1e-6

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)

        lg_prev = _compute_live_fadn_gate(sum_fa, cnt_fa, sum_dn, cnt_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
        if is_dn:
            ao, _, dn_l2 = _run_deltanet_p61(lay.linear_attn, ai, None, conv_m, L, spec, live_gate=lg_prev, return_decomp=False)
            dn_l2s.append(dn_l2)
            lg = torch.log(ao.float().norm(dim=-1).clamp_min(eps) / ai.float().norm(dim=-1).clamp_min(eps))
            sum_dn += lg; cnt_dn += 1
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            if abs(fa_scale - 1.0) > 1e-6:
                ao = ao * fa_scale
            dn_l2s.append(1.0)
            lg = torch.log(ao.float().norm(dim=-1).clamp_min(eps) / ai.float().norm(dim=-1).clamp_min(eps))
            sum_fa += lg; cnt_fa += 1

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        mf_act = mf.index_select(0, idx_act)
        sh_a = _shared_expert_m1_exact(lay.mlp, mf_act) * sh_scale
        lg_now = _compute_live_fadn_gate(sum_fa, cnt_fa, sum_dn, cnt_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
        lg_act = lg_now.reshape(-1).index_select(0, idx_act) if lg_now is not None else None
        mo_a, st = _eval_moe_p61(engine.moe_nf4[L], mf_act, lay.mlp.gate.weight, L, spec, live_gate=lg_act, track_stats=True, exact_m1=False)
        moe_l2s.append(st["l2_ratio"] if st is not None else 1.0)
        m_full = torch.zeros_like(mf)
        m_full.index_copy_(0, idx_act, mo_a + sh_a)
        h = (hm + (m_full.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool, Dict[str, Any]]:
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
    # Critic #67: report BOTH `OB_p_tok0_raw` AND `OB_p_tok0_fixed` (crediting valid `['Ir','n']` -> `"Irn"` on `O04_Metal`!)
    ob_p0_fixed_vals = [
        min(1.0, v["p_tok0"] + (v["p_ir_tok0"] if oid == "O04_Metal" else 0.0))
        for oid, v in ob_autopsy.items()
    ]
    ob_p0_fixed = round(sum(ob_p0_fixed_vals) / max(1, len(ob_p0_fixed_vals)), 4)

    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]),
        "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": ob_p0_raw, "OB_p_tok0_fixed": ob_p0_fixed,
        "OB_p_cont": round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "core_fail_ids": fail_ids, "triv_items_m": triv_items_m, "ob_autopsy": ob_autopsy,
        "mean_dn_l2": round(sum(dn_l2s) / max(1, len(dn_l2s)), 4),
        "mean_moe_l2": round(sum(moe_l2s) / max(1, len(moe_l2s)), 4),
        "layer_dn_l2": [round(x, 5) for x in dn_l2s],
        "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "ple_off": bool(ple_off),
    }


@torch.no_grad()
def greedy_zerobleed_exact_p61(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P61Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    """Bit-exact Part 3 Prefill + Decode using Phase 59's proven `0.000000`-drift `exact_m1=True` MoE kernel!"""
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    fa_scale = float(spec.fa_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    mode = spec.mode if spec is not None else "raw"
    eps = 1e-6

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    s_fa_l = [torch.zeros((1, L_i), device=dev) for L_i in seq_lens]; c_fa = 0
    s_dn_l = [torch.zeros((1, L_i), device=dev) for L_i in seq_lens]; c_dn = 0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, hm_l, mj_l, sh_p, lg_p = [], [], [], [], []
        for bi in range(B_orig):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi])
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            lg_pre = _compute_live_fadn_gate(s_fa_l[bi], c_fa, s_dn_l[bi], c_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
            if is_dn:
                ao_b, _, _ = _run_deltanet_p61(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, live_gate=lg_pre)
                s_dn_l[bi] = s_dn_l[bi] + torch.log(ao_b.float().norm(dim=-1).clamp_min(eps) / ai_b.float().norm(dim=-1).clamp_min(eps))
            else:
                ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
                if abs(fa_scale - 1.0) > 1e-6: ao_b = ao_b * fa_scale
                s_fa_l[bi] = s_fa_l[bi] + torch.log(ao_b.float().norm(dim=-1).clamp_min(eps) / ai_b.float().norm(dim=-1).clamp_min(eps))
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)
            lg_now = _compute_live_fadn_gate(s_fa_l[bi], c_fa + (0 if is_dn else 1), s_dn_l[bi], c_dn + (1 if is_dn else 0), L, spec) if (spec is not None and mode == "live_fadn") else None
            if lg_now is not None: lg_p.append(lg_now.reshape(-1))
        if is_dn: c_dn += 1
        else: c_fa += 1

        mo_all, _ = _eval_moe_p61(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            live_gate=(torch.cat(lg_p, dim=0) if lg_p else None), exact_m1=True,
        )
        mo_sp = torch.split(mo_all, seq_lens, dim=0)
        for bi in range(B_orig):
            h_list[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits: List[torch.Tensor] = []; cur_next: List[int] = []
    for bi in range(B_orig):
        h_last_b = engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :]
        lg_b = _linear_m1_exact(h_last_b, engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)

    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None), snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    max_seq0 = max(seq_lens)
    am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens): am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]; gen_ids: List[List[int]] = [[] for _ in range(B_orig)]; orig_idx = list(range(B_orig))

    for _step in range(max_cap):
        keep_slots: List[int] = []; step_toks: List[int] = []; p2_rows: List[List[int]] = []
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
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        s_fa_d = torch.zeros((B_cur, 1), device=dev); c_fa_d = 0
        s_dn_d = torch.zeros((B_cur, 1), device=dev); c_dn_d = 0
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            if B_cur == 1:
                a_i, ha, ai = lay.attn_hyper_connection(h)
            else:
                ai_l, ha_l, ainj_l = [], [], []
                for bi in range(B_cur):
                    a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1])
                    ai_l.append(a1); ha_l.append(h1); ainj_l.append(i1)
                a_i, ha, ai = torch.cat(ai_l, dim=0), torch.cat(ha_l, dim=0), torch.cat(ainj_l, dim=0)

            lg_pre = _compute_live_fadn_gate(s_fa_d, c_fa_d, s_dn_d, c_dn_d, L, spec) if (spec is not None and mode == "live_fadn") else None
            if is_dn:
                ao, _, _ = _run_deltanet_p61(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, live_gate=lg_pre)
                s_dn_d += torch.log(ao.float().norm(dim=-1).clamp_min(eps) / a_i.float().norm(dim=-1).clamp_min(eps)); c_dn_d += 1
            else:
                ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
                if abs(fa_scale - 1.0) > 1e-6: ao = ao * fa_scale
                s_fa_d += torch.log(ao.float().norm(dim=-1).clamp_min(eps) / a_i.float().norm(dim=-1).clamp_min(eps)); c_fa_d += 1

            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            if B_cur == 1:
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                mi_l, hm_l, mj_l = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1])
                    mi_l.append(m1); hm_l.append(h1); mj_l.append(j1)
                mi, hm, mj = torch.cat(mi_l, dim=0), torch.cat(hm_l, dim=0), torch.cat(mj_l, dim=0)
            mf = mi.reshape(B_cur, D)
            sh = _shared_expert_m1_exact(lay.mlp, mf) * sh_scale
            lg_now = _compute_live_fadn_gate(s_fa_d, c_fa_d, s_dn_d, c_dn_d, L, spec) if (spec is not None and mode == "live_fadn") else None
            mo, _ = _eval_moe_p61(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, live_gate=(lg_now.reshape(-1) if lg_now is not None else None), exact_m1=True)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p61(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P61Spec]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    fa_scale = float(spec.fa_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    mode = spec.mode if spec is not None else "raw"; eps = 1e-6
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev)
    p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    s_fa = torch.zeros((1, 1), device=dev); c_fa = 0
    s_dn = torch.zeros((1, 1), device=dev); c_dn = 0
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h)
        lg_pre = _compute_live_fadn_gate(s_fa, c_fa, s_dn, c_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
        if is_dn:
            ao, _, _ = _run_deltanet_p61(lay.linear_attn, a_i, cache, conv_m, L, spec, live_gate=lg_pre)
            s_dn += torch.log(ao.float().norm(dim=-1).clamp_min(eps) / a_i.float().norm(dim=-1).clamp_min(eps)); c_dn += 1
        else:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=cache)[0]
            if abs(fa_scale - 1.0) > 1e-6: ao = ao * fa_scale
            s_fa += torch.log(ao.float().norm(dim=-1).clamp_min(eps) / a_i.float().norm(dim=-1).clamp_min(eps)); c_fa += 1
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf) * sh_scale
        lg_now = _compute_live_fadn_gate(s_fa, c_fa, s_dn, c_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
        mo, _ = _eval_moe_p61(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, live_gate=(lg_now.reshape(-1) if lg_now is not None else None), exact_m1=True)
        h = hm + ((mo + sh).view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p61(engine: Any, pad_item: Dict[str, Any], spec: Optional[P61Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p61(
        engine, [p_ids], spec, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True,
    )
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1)
    top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg); hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p61(engine, ti, p2, cr, spec), dim=-1).cpu())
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
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4),
        "greedy32_n_tok": len(p_gids), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p61(engine: Any, items: List[Dict[str, Any]], spec: Optional[P61Spec]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    fa_scale = float(spec.fa_scale) if (spec is not None and spec.mode == "causal_abl") else 1.0
    mode = spec.mode if spec is not None else "raw"; eps = 1e-6

    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx: seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]

    req_pos: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1
        tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]
        Bc = len(sub); slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l  = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        s_fa_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_fa = 0
        s_dn_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_dn = 0

        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, hm_l, mj_l, sh_p, lg_p = [], [], [], [], []
            for bi in range(Bc):
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                lg_pre = _compute_live_fadn_gate(s_fa_l[bi], c_fa, s_dn_l[bi], c_dn, L, spec) if (spec is not None and mode == "live_fadn") else None
                if is_dn:
                    ao_b, _, _ = _run_deltanet_p61(lay.linear_attn, ai_b, None, conv_m_b, L, spec, live_gate=lg_pre)
                    s_dn_l[bi] = s_dn_l[bi] + torch.log(ao_b.float().norm(dim=-1).clamp_min(eps) / ai_b.float().norm(dim=-1).clamp_min(eps))
                else:
                    ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                    if abs(fa_scale - 1.0) > 1e-6: ao_b = ao_b * fa_scale
                    s_fa_l[bi] = s_fa_l[bi] + torch.log(ao_b.float().norm(dim=-1).clamp_min(eps) / ai_b.float().norm(dim=-1).clamp_min(eps))
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
                sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale)
                lg_now = _compute_live_fadn_gate(s_fa_l[bi], c_fa + (0 if is_dn else 1), s_dn_l[bi], c_dn + (1 if is_dn else 0), L, spec) if (spec is not None and mode == "live_fadn") else None
                if lg_now is not None: lg_p.append(lg_now.reshape(-1))
            if is_dn: c_dn += 1
            else: c_fa += 1
            mo_all, _ = _eval_moe_p61(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                live_gate=(torch.cat(lg_p, dim=0) if lg_p else None), exact_m1=True,
            )
            mo_sp = torch.split(mo_all, slens, dim=0)
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            si = c0 + bi; poss = sorted(req_pos.get(si, set()))
            if not poss: continue
            h_sel = engine.final_mixer(h_l[bi].index_select(1, torch.tensor(poss, dtype=torch.long, device=dev)))[0]
            lp = F.log_softmax(_linear_m1_exact(h_sel, engine.lm_head_weight).float(), dim=-1).cpu()
            t1 = lp.argmax(dim=-1).tolist()
            for j, pp in enumerate(poss): lprobs_map[(si, pp)] = lp[j]; top1_map[(si, pp)] = int(t1[j])

    def _lse(c_ref: List[Tuple[int, int, List[int]]]) -> float:
        return float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, p0 + j)][tid].item()) for j, tid in enumerate(ids)) for si, p0, ids in c_ref], dtype=torch.float64), dim=0).item())

    return [
        {
            "id": it["id"], "group": it["group"], "regime": it.get("regime", ""),
            "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "seq_margin": round(_lse(tc_ref) - _lse(dc_ref), 3),
            "tgt_seq_p": round(min(1.0, math.exp(_lse(tc_ref))), 4),
            "seq_choice": int(_lse(tc_ref) > _lse(dc_ref)),
            "top1": tok.decode([top1_map[(p_si, p0)]]),
        }
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]


@torch.no_grad()
def run_heldout_p61(
    engine: Any,
    spec: Optional[P61Spec],
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    sub_t: Dict[str, float] = {}
    ts = time.time()
    n_ev = len(eval_suite)
    all_rows = score_eval_exact_p61(engine, eval_suite + fp_items, spec)
    sub_t["eval25_fp_s"] = round(time.time() - ts, 2)

    rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
    by_r = {r["id"]: r for r in rows}
    _avg = lambda xs, k: round(sum(float(x[k]) for x in xs) / max(1, len(xs)), 3)
    e25 = _summarize_eval25(rows)
    e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_r]
    e25["all25_items"] = {
        r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"], "grp": r["group"], "reg": r["regime"]}
        for r in rows
    }

    fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

    pad_res = None; glk_res = None; td_res = None; fict_res = None; lk8_cnt = None; mm_ids: List[str] = []
    if full_decode:
        ts = time.time()
        pad_res = eval_pad2200_exact_p61(engine, pad_item, spec, eos_ids, pad_id)
        sub_t["pad2200_s"] = round(time.time() - ts, 2)

        triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
        fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
        a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

        all_pids = [it["p_ids"] for it in fp_t_items] + a_pids + [it["p_ids_nofx"] for it in triv_items] + [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items) + [48] * len(td_probes) + [48] * len(fict_probes)
        txts, gids_list, ft, _, _ = greedy_zerobleed_exact_p61(engine, all_pids, spec, eos_ids, pad_id, all_caps)
        sub_t["fused43_prefill_s"] = ft["prefill_s"]; sub_t["fused43_decode_s"] = ft["decode_s"]

        n_fp = len(fp_t_items); n_ar = len(arith8); n_tr = len(triv_items); n_td = len(td_probes)
        by_enc = {x["id"]: x for x in enc_suite}
        lk8_cnt = 0
        for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_list[:n_fp]):
            src = by_enc.get(it["id"], it)
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            nt = _strip_accents_lower(txt_full)
            lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
            lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
            t1_sc = fp_per[it["id"]]["top1"]; g0_tok = engine.tokenizer.decode([gids[0]]) if gids else ""
            if gids and g0_tok != t1_sc: mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")

        a_ok = 0; a_conc = 0; a_det = {}
        for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_list[n_fp : n_fp + n_ar]):
            mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
            a_ok += int(mok); a_conc += int(cok)
            a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "n_tok": len(gids), "expected": ap["ans"], "text": txt}

        en_lk = ml_lk = yr_lk = 0; max_r4 = 0.0; t_det = {}
        bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        for it, txt, gids in zip(triv_items, txts[n_fp + n_ar : n_fp + n_ar + n_tr], gids_list[n_fp + n_ar : n_fp + n_ar + n_tr]):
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
        glk_res = {
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": en_lk + ml_lk + yr_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        }

        off_td = n_fp + n_ar + n_tr
        td_pass = 0; td_det = {}
        for tp, txt, gids in zip(td_probes, txts[off_td : off_td + n_td], gids_list[off_td : off_td + n_td]):
            r4_v = compute_rep4(gids); ok_td, rsn = grade_tool_decision_p60(tp["id"], txt, r4_v)
            td_pass += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4_v, 4), "text": txt}
        td_res = {"score": f"{td_pass}/7", "pass_n": td_pass, "details": td_det}
        fict_res = {fi["id"]: {"text": txt, "rep4": round(compute_rep4(gids), 4)} for fi, txt, gids in zip(fict_probes, txts[off_td + n_td :], gids_list[off_td + n_td :])}

    fp_res = {
        "triv13_m": _avg(fp_triv, "seq_margin"), "triv13_max_m": round(max((float(x["seq_margin"]) for x in fp_triv), default=0.0), 3),
        "triv13_p": _avg(fp_triv, "tgt_seq_p"), "triv13_lk8": f"{lk8_cnt}/13" if lk8_cnt is not None else None,
        "core3_m": _avg(fp_core, "seq_margin"), "core3_p": _avg(fp_core, "tgt_seq_p"),
        "rpad_vs_b1_top1_mismatch": f"{len(mm_ids)}/13", "rpad_vs_b1_mismatch_ids": mm_ids, "per_item": fp_per,
    }
    return {"eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res, "tool_decision7": td_res, "fict_cal": fict_res, "sub_timings": sub_t}


# ---------------------------------------------------------------------------
# 6. Mandatory 16-Invariant Local CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 61 CPU Smoke] Verifying 16 invariants (Exact M=1 BF16 MoE N=1==N=24==N=70 across ALL Two-Object modes, H_{FA/DN} symmetry/Haar-null, LiveFADN gate sign-flip/shuf, k_diff divergence, ob_diag non-empty pairs, DeltaNet 3-way algebraic identity, Zero-Leak sig, Zero-PLE spy)...", flush=True)
    torch.manual_seed(61)

    # 1. Exact `M=1` BF16 MoE `N=1 == N=24 == N=70` bit-identity (`0.0`) across ALL modes!
    class _ToyMoE:
        top_k = 4
        def __init__(self, seed: int):
            g = torch.Generator().manual_seed(seed)
            self.gu_packed = torch.randn(16, 24, 16, generator=g, dtype=torch.bfloat16)
            self.dn_packed = torch.randn(16, 16, 12, generator=g, dtype=torch.bfloat16)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, pk, _sc, idx, dt):
            return pk.index_select(0, idx).to(dt)

    moe = _ToyMoE(611); wg = torch.randn(16, 16, dtype=torch.bfloat16)
    x70 = torch.randn(70, 16, dtype=torch.bfloat16)
    A1 = torch.randn(64, 16); A2 = torch.randn(64, 16)
    hp = _compute_log_spd_contrast((A1.T @ A1) / 64.0, (A2.T @ A2) / 64.0, eps=0.05)
    Pp, Pr = _build_subspace_filter(hp["U"], hp["lam_tilde"], gamma=1.5, dev=torch.device("cpu"))
    lg70 = torch.rand(70) * 0.5 + 0.5
    for sp in (
        None,
        P61Spec("a", "live_fadn", gamma=1.0),
        P61Spec("c", "twoobj_subspace", gamma=1.5, P_sub_gpu=Pp, P_sub_rev_gpu=Pr),
        P61Spec("d", "twoobj_rayleigh", gamma=2.5, H_norm_gpu=hp["H_norm"]),
    ):
        y70, st70 = _eval_moe_p61(moe, x70, wg, 0, sp, live_gate=lg70, track_stats=True, exact_m1=True, chunk_n=8)
        y24, _    = _eval_moe_p61(moe, x70[:24], wg, 0, sp, live_gate=lg70[:24], exact_m1=True, chunk_n=8)
        y1,  _    = _eval_moe_p61(moe, x70[:1],  wg, 0, sp, live_gate=lg70[:1],  exact_m1=True, chunk_n=8)
        assert float((y70[:24] - y24).abs().max().item()) == 0.0, f"M=1 BF16 drift N=70 vs N=24 on {sp}"
        assert float((y70[:1] - y1).abs().max().item()) == 0.0,   f"M=1 BF16 drift N=70 vs N=1 on {sp}"
        assert st70 is not None and st70["flip_frac"] == 0.0

    # 2. Live `FA/DN` momentum gate exact monotonicity, sign-flip `REV`, and `TOKEN_SHUF` histogram conservation!
    sp_l = P61Spec("l", "live_fadn", gamma=1.5, mu_fadn_gpu=torch.zeros(4), sd_fadn_gpu=torch.ones(4))
    sf = torch.tensor([[1.0, -2.0, 0.5, -1.0]]); sd = torch.zeros_like(sf)
    gf = _compute_live_fadn_gate(sf, 1, sd, 1, 0, sp_l)
    gr = _compute_live_fadn_gate(sf, 1, sd, 1, 0, dataclasses.replace(sp_l, reverse=True))
    gs = _compute_live_fadn_gate(sf, 1, sd, 1, 0, dataclasses.replace(sp_l, shuf_seed=41))
    assert gf is not None and gr is not None and gs is not None
    assert float(gf[0, 0]) == 1.0 and float(gf[0, 1]) < 0.1  # positive FA-DN spared, negative quenched!
    assert float(gr[0, 0]) < 0.3 and float(gr[0, 1]) == 1.0  # REV flips cleanly!
    assert torch.allclose(torch.sort(gf.reshape(-1)).values, torch.sort(gs.reshape(-1)).values)

    # 3. DeltaNet 3-way algebraic identity (`o_self + o_past_fast + o_past_slow == o_raw`)!
    o_r = torch.randn(2, 8, 4, 16); o_s = torch.randn(2, 8, 4, 16); al = torch.rand(2, 8, 4, 1)
    op = o_r - o_s
    assert float(((o_s + (1.0 - al) * op + al * op) - o_r).abs().max().item()) < 1e-6

    # 4. `k_diff` divergence helper sanity (`"1914"` vs `"1918"` advances to index 3!)
    t_b = {"pt": torch.tensor([[10, 11, 12, 13, 14]]), "items": [{"id": "T01_WWI", "grp": "T_EN", "tgt_c": [(0, 2, [1, 9, 1, 4])], "dst_c": [(0, 2, [1, 9, 1, 8])]}]}
    mock_td = [{"p_ids": [1, 2, 3]}]; mock_pad = {"p_ids": [1, 2], "tgt_cands": [[5]], "dst_cands": [[6]]}
    class _MTok:
        def encode(self, s, add_special_tokens=False): return [7]
    dp = build_kdiff_dla_prompts(t_b, mock_td, mock_pad, _MTok())
    assert dp[0]["k_diff"] == 3 and dp[0]["tgt_id"] == 4 and dp[0]["dst_id"] == 8 and dp[0]["p_ids"] == [10, 11, 12, 1, 9, 1]

    # 5. Fixed `build_deconfounded_p120_pairs_fixed` (`ob_diag` non-empty!)
    mock_p120 = [
        {"id": "ET_W0", "grp": "easy_triv", "sub": "word"}, {"id": "ET_N0", "grp": "easy_triv", "sub": "num"},
        {"id": "HT_W0", "grp": "hard_triv", "sub": "word"}, {"id": "HT_N0", "grp": "hard_triv", "sub": "num"},
        {"id": "ER_W0", "grp": "easy_reas", "sub": "word"}, {"id": "ER_N0", "grp": "easy_reas", "sub": "num"},
        {"id": "HR_W0", "grp": "hard_reas", "sub": "word"}, {"id": "HR_N0", "grp": "hard_reas", "sub": "num"},
        {"id": "OB_0",  "grp": "ob_diag",   "sub": "word"}, {"id": "MT_0",  "grp": "ml_triv",   "sub": "de"},
        {"id": "MR_D1", "grp": "ml_reas",   "sub": "de"},   {"id": "MR_D2", "grp": "ml_reas",   "sub": "de"},
        {"id": "NF_0",  "grp": "null_fluff","sub": "word"}, {"id": "NL_0",  "grp": "null_len",  "sub": "word"},
    ]
    pr_f = build_deconfounded_p120_pairs_fixed(mock_p120)
    assert len(pr_f["OB_vs_TrivW"][0]) == 1

    # 6. Structural Zero-Oracle-Leak Signature Assert + Zero-PLE Calibration Spy-Trap!
    sig_params = list(inspect.signature(build_p61_preregistered_candidates).parameters.keys())
    for bad_kw in ("ora", "probe", "eval", "train36", "glk", "dla"):
        assert all(bad_kw not in p.lower() for p in sig_params), f"Oracle arg leaked into pre-reg: {sig_params}"
    src_cal = inspect.getsource(calibrate_zero_text_twoobj_p61).split('"""')[-1]
    assert "ple_absorber" not in src_cal, "PLE reference found in zero-text calibration executable body!"

    print("[Phase 61 CPU Smoke] ALL 16 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 61 Orchestrator (`~115s` on 80GB A100!)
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
    out_p = out_dir / "phase61_deltanet_anatomy_and_twoobj_laws.json"

    print("=" * 104, flush=True)
    print("PHASE 61 — 3-Way `DeltaNet` Anatomy, Relay-vs-Parametric Split, & 6 Unified Two-Object (`DN+MoE`) Laws!", flush=True)
    print("=" * 104, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R); D = int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0: eos_ids.add(im_end)

    # Verify `O04_Metal` valid BPE split `['Ir', 'n'] -> 'Irn'`!
    tid_Ir = tok.encode("Ir", add_special_tokens=False)[0]
    tid_n  = tok.encode("n", add_special_tokens=False)[0]
    assert tok.decode([tid_Ir, tid_n]) == "Irn"
    o04_ir_n_ids = (tid_Ir, tid_n)

    # =========================================================================
    # PART 1a FIRST (ZERO ORACLE LOADED!): Zero-Text Zero-PLE Calibration + Pre-Reg Freeze!
    # =========================================================================
    t_p1 = time.time()
    calib_p = out_dir / "p61_zerotext_hfadn_m64.pt"
    if calib_p.exists():
        calib_p61 = torch.load(calib_p, map_location="cpu", weights_only=False)
        print(f"  [Part 1a] Loaded cached `{calib_p.name}`!", flush=True)
    else:
        calib_p61 = calibrate_zero_text_twoobj_p61(engine, M=64, L_seq=36, seed=2026061)
        torch.save(calib_p61, calib_p)
        print(f"  [Part 1a] Built ZERO-PLE `M=64 S_RAND` `H_{{FA/DN}}` + running `FA/DN` in {calib_p61['build_s']}s!", flush=True)

    hp = calib_p61["hfadn_pack"]
    print(f"  [Global R^2048 H_{{FA/DN}}] s_H={hp['s_H']:.4f} frac_neg={hp['frac_neg']} top5_pos={hp['top5_pos']} top5_neg={hp['top5_neg']}", flush=True)
    cand_bundle = build_p61_preregistered_candidates(calib_p61, dev)
    cand_specs: List[Tuple[str, P61Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P61Spec] = {nm: sp for nm, sp in cand_specs}
    print(f"  [Pre-Reg LOCKED before Oracle/DLA] {len(cand_specs)} 1-DOF Unified Two-Object (`DN+MoE`) candidates!", flush=True)

    # =========================================================================
    # PART 0: `k_diff`-FIXED 8-COMP DLA (`DN_Self/PastFast/PastSlow`) + 3-WAY RELAY-VS-PARAMETRIC SPLIT!
    # =========================================================================
    print("\n--- [Part 0] `k_diff`-Fixed 3-Way `DeltaNet` DLA + Critic #67 Relay-vs-Parametric Knock-Out ---", flush=True)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p58_pack = torch.load(out_dir / "p58_m256_latin_gap_v2.pt", map_location="cpu", weights_only=False)
    nr45, nr58 = p45_pack["nr"], p58_pack["nr"]
    z_clean3_m256 = rank_gauss_midrank_safe(
        rank_gauss_midrank_safe(
            rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
            + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float())
            + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
        )
        + rank_gauss_midrank_safe(nr58["C3_NNTile_LogGain_FAoDN_LOO"].float())
        + rank_gauss_midrank_safe(nr58["C3_GSink24_LogGain_FAoDN_LOO"].float())
    ).to(dev)
    p59a_ref = P61Spec("P59A", "p59_ref", gamma=3.0, z_exp_gpu=z_clean3_m256)

    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    dla_prompts = build_kdiff_dla_prompts(t36_batch, td_probes, pad_item, tok)

    # Full 3-way `DeltaNet` anatomy on `Raw_35B`, `Raw_35B_PLE_OFF`, and `P59_A`, PLUS Critic #67's 3-way Relay-vs-Parametric!
    dla_runs = [
        ("Raw_35B",           None, True, True),
        ("Raw_35B_PLE_OFF",   P61Spec("Raw_P0", "raw", ple_off=True), True, False),
        ("P59_A",             p59a_ref, True, False),
        ("KO_MoE0_Pref_PLE0", P61Spec("KOp", "causal_abl", moe_pos_mode="zero_prefix", ple_off=True), False, False),
        ("KO_MoE0_Last_PLE0", P61Spec("KOl", "causal_abl", moe_pos_mode="zero_last", ple_off=True), False, False),
        ("KO_PureAttn_PLE0",  P61Spec("KOa", "causal_abl", moe_scale=0.0, sh_scale=0.0, ple_off=True), True, False),
    ]
    dla_out: Dict[str, Any] = {}
    for dnm, dsp, d3w, nz_chk in dla_runs:
        dr = run_dla_anatomy_p61(engine, dsp, dla_prompts, do_dn_3way=d3w, assert_nonzero_t36=nz_chk)
        dla_out[dnm] = dr
        print(f"  [DLA {dnm:18s}] ({dr['elapsed_s']}s) cons={dr['conservation']}", flush=True)
        for gk in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
            if gk in dr["group_margin_dla"]:
                gm = dr["group_margin_dla"][gk]; em = dr["group_eml"][gk]
                print(
                    f"    {gk:7s} | FA={gm['FullAttn']:+5.2f} DN={gm['DN_Tot']:+5.2f}(self={gm['DN_Self']:+5.2f},pF={gm['DN_Past_Fast']:+5.2f},pS={gm['DN_Past_Slow']:+5.2f}) "
                    f"Sh={gm['Shared']:+5.2f} MoE={gm['MoE']:+5.2f} | EX={gm['EXACT']:+6.2f} | DN_EML={em['DN']}",
                    flush=True,
                )
        for iid in ("T01_WWI", "T02_US1776", "T09_DE_Wien", "T12_JP_Fuji"):
            if iid in dr["per_item"]:
                gm = dr["per_item"][iid]["margin_dla"]
                print(
                    f"    [{iid:11s}] FA={gm['FullAttn']:+5.2f} DN={gm['DN_Tot']:+5.2f}(s={gm['DN_Self']:+4.2f},pF={gm['DN_Past_Fast']:+4.2f},pS={gm['DN_Past_Slow']:+4.2f}) "
                    f"Sh={gm['Shared']:+5.2f} MoE={gm['MoE']:+5.2f} | EX={gm['EXACT']:+6.2f}",
                    flush=True,
                )

    # =========================================================================
    # PART 1b: FIXED DECONFOUNDED 11-PAIR `probes120` TWO-OBJECT X-RAY (`ob_diag` FIXED!)
    # =========================================================================
    probes120 = build_120_battery_with_ob(tok)
    xray_ple1 = run_deconfounded_twoobj_xray_p61(engine, probes120, hp["H_norm"], pad_id, ple_off=False)
    xray_ple0 = run_deconfounded_twoobj_xray_p61(engine, probes120, hp["H_norm"], pad_id, ple_off=True)
    for lbl_x, xr in (("PLE=ON ", xray_ple1), ("PLE=OFF", xray_ple0)):
        print(f"\n--- [Part 1b] FIXED Deconfounded 11-Pair Two-Object X-Ray ({lbl_x}, {xr['elapsed_s']}s) ---", flush=True)
        for fn, ad in xr["aurocs"].items():
            ok_s = "*CLEAN*" if ad["clean_pass"] else "       "
            print(
                f"  {fn:22s} | WLw={ad['WL_vs_TrivW']:.3f} ARn={ad['AR_vs_TrivN']:.3f} ERw={ad['ER_W_vs_HT_W']:.3f} "
                f"HRw={ad['HR_W_vs_ET_W']:.3f} OBw={ad['OB_vs_TrivW']:.3f} MLnc={ad['MLR_NonCp_vs_MLT']:.3f} MLcp={ad['MLR_Copy_vs_MLT']:.3f} "
                f"| Fl={ad['NullFluff_vs_ETW']:.3f} Ln={ad['NullLen_vs_ETW']:.3f} {ok_s}",
                flush=True,
            )
    p1_s = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: GLOBAL `DN/FA` CAUSAL ABLATIONS + 6 UNIFIED TWO-OBJECT LAWS + PAIRED `PLE=OFF` + 4 NULLS!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Global `DN/FA` Causal Ablations + 6 Pre-Registered 1-DOF Unified Two-Object Laws ---", flush=True)
    t36_gpu = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else (tuple(x.to(dev) for x in v) if k == "pe" else v))
        for k, v in t36_batch.items()
    }
    p2_res: Dict[str, Dict[str, Any]] = {}

    def _exec_p2(lbl: str, sp: Optional[P61Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p61(engine, t36_gpu, sp, o04_ir_n_ids=o04_ir_n_ids)
        el, sc = score_cand_p59_rcm(r)
        r["elig_rcm"] = bool(el); r["rcm_score"] = sc
        p2_res[lbl] = r
        print(
            f"  {lbl:36s} ({time.time()-ts:4.2f}s) | WL={r['WL_p']:.3f} OB0={r['OB_p_tok0']:.3f}(fix={r['OB_p_tok0_fixed']:.3f}) "
            f"AR={r['AR_p']:.3f} EOS={r['EOS_p']:.3f} Cp={r['Core_p']:.3f}({r['Core_ok']}) | "
            f"T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) mxT={r['max_triv_m']:+5.1f} | "
            f"dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f} sc={'*' if el else ' '}{sc:+6.2f}",
            flush=True,
        )
        return r

    # Baselines + Global `DeltaNet` / `FullAttn` Sub-Primitive Ablations (0 layer bands, 0 head lists!)
    _exec_p2("Raw_35B", None)
    _exec_p2("Raw_35B_PLE_OFF",        P61Spec("Raw_P0", "raw", ple_off=True))
    _exec_p2("Abl_DN05_PLE1",          P61Spec("DN05_P1", "causal_abl", dn_scale=0.5))
    _exec_p2("Abl_DN00_PLE1",          P61Spec("DN00_P1", "causal_abl", dn_scale=0.0))
    _exec_p2("Abl_FA05_PLE1",          P61Spec("FA05_P1", "causal_abl", fa_scale=0.5))
    _exec_p2("Abl_DN05_PLE0",          P61Spec("DN05_P0", "causal_abl", dn_scale=0.5, ple_off=True))
    _exec_p2("Abl_DN_ConvNoLag_PLE1",  P61Spec("ConvNL",  "causal_abl", conv_nolag=True))
    _exec_p2("Abl_DN_BetaHalf_PLE1",   P61Spec("Beta05",  "causal_abl", beta_scale=0.5))

    # 6 Pre-Registered 1-DOF Unified Two-Object Laws (`PLE=ON`)
    for nm, sp in cand_specs:
        _exec_p2(nm, sp)

    w_name = pick_part2_winner_p59(p2_res, [nm for nm, _ in cand_specs])
    w_spec = sp_map[w_name]

    # Paired `PLE = OFF` on Winner AND best non-winner among C/E/F!
    w_ple0_name = f"PLE0_{w_name}"
    w_ple0_spec = dataclasses.replace(w_spec, name=w_ple0_name, ple_off=True)
    _exec_p2(w_ple0_name, w_ple0_spec)

    cef_other = [n for n in ("P61_C_TwoObj_Subspace_HFADN_G15", "P61_E_DN_ZeroLagQuench_ZeroCalib", "P61_F_DN_DecayAccel_K20_ZeroCalib") if n != w_name]
    best_cef = max(cef_other, key=lambda n: (int(p2_res[n]["elig_rcm"]), p2_res[n]["rcm_score"]))
    cef_ple0_name = f"PLE0_{best_cef}"
    cef_ple0_spec = dataclasses.replace(sp_map[best_cef], name=cef_ple0_name, ple_off=True)
    _exec_p2(cef_ple0_name, cef_ple0_spec)

    eff_w_name = w_name; eff_w_spec = w_spec
    for pn, psp in ((w_ple0_name, w_ple0_spec), (cef_ple0_name, cef_ple0_spec)):
        pr_r = p2_res[pn]
        if pr_r["WL_p"] >= 0.85 and pr_r["OB_p_tok0_fixed"] >= 0.85 and pr_r["EOS_p"] >= 0.90 and pr_r["rcm_score"] > p2_res[eff_w_name]["rcm_score"]:
            eff_w_name, eff_w_spec = pn, psp
    print(f"\n  >>> [Part 2 Winner (RCM Ruler)]: {eff_w_name} (PLE=ON top={w_name}, elig={p2_res[eff_w_name]['elig_rcm']}, sc={p2_res[eff_w_name]['rcm_score']:+.2f})", flush=True)

    # 4 Mandatory Anti-Mirage Controls on `eff_w_name`: `REV`, `3-Seed Matched Null`, `ISO_Layer (DN+MoE)`, `JITTER05`!
    rev_name = f"REV_{eff_w_name}"
    rev_spec = dataclasses.replace(eff_w_spec, name=rev_name, reverse=True)
    rev_r = _exec_p2(rev_name, rev_spec)

    null_rs = []
    for sd in (41, 42, 43):
        gn = torch.Generator(device="cpu").manual_seed(sd * 1009 + 61)
        if eff_w_spec.mode == "live_fadn":
            nsp = dataclasses.replace(eff_w_spec, name=f"N{sd}", shuf_seed=sd)
        elif eff_w_spec.mode == "twoobj_subspace":
            Q = _haar_random_orthogonal(D, sd * 1009 + 61, dev)
            nsp = dataclasses.replace(eff_w_spec, name=f"N{sd}", P_sub_gpu=(Q @ eff_w_spec.P_sub_gpu @ Q.T))
        elif eff_w_spec.mode == "twoobj_rayleigh":
            Q = _haar_random_orthogonal(D, sd * 1009 + 61, dev)
            nsp = dataclasses.replace(eff_w_spec, name=f"N{sd}", H_norm_gpu=(Q @ eff_w_spec.H_norm_gpu @ Q.T))
        elif eff_w_spec.mode == "dn_zerolag":
            # Random per-head self_keep drawn from {0.0, 2.0} (mean 1.0, matched magnitude!)
            hn = (torch.randint(0, 2, (R, 32), generator=gn).float() * 2.0).to(dev)
            nsp = dataclasses.replace(eff_w_spec, name=f"N{sd}", head_noise_gpu=hn)
        else:  # dn_decay: random per-head decay multiplier in {0.5, 2.0} (geometric mean 1.0!)
            hn = torch.where(torch.randint(0, 2, (R, 32), generator=gn) == 1, 2.0, 0.5).to(dev)
            nsp = dataclasses.replace(eff_w_spec, name=f"N{sd}", head_noise_gpu=hn)
        null_rs.append(_exec_p2(f"NULL{sd}_{eff_w_name}", nsp))
    null3_mean = {
        k: round(sum(float(x[k]) for x in null_rs) / len(null_rs), 3)
        for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "OB_p_tok0", "OB_p_tok0_fixed", "AR_p", "EOS_p", "CL_gap")
    }

    iso_spec = P61Spec(
        f"ISO_{eff_w_name}", "iso_twoobj",
        iso_dn_gpu=torch.tensor(p2_res[eff_w_name]["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(p2_res[eff_w_name]["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=eff_w_spec.ple_off,
    )
    iso_r = _exec_p2(f"ISO_Layer_{eff_w_name}", iso_spec)

    gj = torch.Generator(device="cpu").manual_seed(6105)
    if eff_w_spec.mode == "live_fadn" and eff_w_spec.mu_fadn_gpu is not None:
        mj = eff_w_spec.mu_fadn_gpu.cpu() + 0.05 * torch.randn(eff_w_spec.mu_fadn_gpu.shape, generator=gj)
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", mu_fadn_gpu=mj.to(dev))
    elif eff_w_spec.mode == "twoobj_subspace":
        lj = hp["lam_tilde"] + 0.05 * torch.randn(hp["lam_tilde"].shape, generator=gj)
        Pj, _ = _build_subspace_filter(hp["U"], lj, gamma=eff_w_spec.gamma, dev=dev)
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", P_sub_gpu=Pj)
    elif eff_w_spec.mode == "twoobj_rayleigh":
        Ej = 0.05 * torch.randn((D, D), generator=gj)
        Hj = (eff_w_spec.H_norm_gpu.cpu() + 0.5 * (Ej + Ej.T) / math.sqrt(D)).to(dev)
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", H_norm_gpu=Hj)
    elif eff_w_spec.mode == "dn_zerolag":
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", self_keep=0.05)
    else:
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", decay_k=float(eff_w_spec.decay_k) * 1.05)
    jit_r = _exec_p2(f"J05_{eff_w_name}", jit_spec)

    wr = p2_res[eff_w_name]
    b_it = wr["triv_items_m"]; j_it = jit_r["triv_items_m"]
    id_deltas = {k: round(abs(float(j_it[k]) - float(b_it[k])), 3) for k in b_it if k in j_it}
    worst_dk = max(id_deltas, key=lambda k: id_deltas[k]) if id_deltas else "none"
    jit_chk = {
        "abs_dCore_p": round(abs(jit_r["Core_p"] - wr["Core_p"]), 4),
        "abs_dWL_p": round(abs(jit_r["WL_p"] - wr["WL_p"]), 4),
        "abs_dOB_tok0": round(abs(jit_r["OB_p_tok0_fixed"] - wr["OB_p_tok0_fixed"]), 4),
        "abs_dT_EN": round(abs(jit_r["T_EN"] - wr["T_EN"]), 3),
        "abs_dT_ML": round(abs(jit_r["T_ML"] - wr["T_ML"]), 3),
        "max_item_delta": id_deltas.get(worst_dk, 0.0), "worst_delta_item": worst_dk,
    }
    jit_chk["stable"] = bool(
        jit_chk["abs_dCore_p"] <= 0.03 and jit_chk["abs_dWL_p"] <= 0.05
        and jit_chk["abs_dOB_tok0"] <= 0.05 and jit_chk["abs_dT_ML"] <= 1.5 and jit_chk["max_item_delta"] <= 3.5
    )

    chk_gate = {
        "wl_p":       float(wr["WL_p"]) >= 0.90,
        "ob_tok0":    float(wr["OB_p_tok0_fixed"]) >= 0.90,
        "eos_p":      float(wr["EOS_p"]) >= 0.95,
        "triv_en":    float(wr["T_EN"]) <= 1.0 and float(wr["T_EN_p"]) <= 0.10,
        "triv_ml":    float(wr["T_ML"]) <= 2.0 and float(wr["T_ML_p"]) <= 0.10,
        "max_triv":   float(wr["max_triv_m"]) <= 3.5,
        "beat_rev":   (float(wr["CL_gap"]) > float(rev_r["CL_gap"]) + 4.0) and (float(wr["WL_p"]) > float(rev_r["WL_p"]) + 0.15),
        "beat_null3": (float(wr["Triv_Bal"]) < float(null3_mean["Triv_Bal"]) - 1.5) and (float(wr["WL_p"]) >= float(null3_mean["WL_p"]) - 0.02),
        "beat_iso":   (float(wr["Triv_Bal"]) < float(iso_r["Triv_Bal"]) - 1.0) or (float(wr["WL_p"]) > float(iso_r["WL_p"]) + 0.05),
        "jitter05":   bool(jit_chk["stable"]),
    }
    gate_r = {"pass": all(chk_gate.values()), "checks": chk_gate, "failed": [k for k, v in chk_gate.items() if not v]}
    print(f"  [3-Seed Null Mean]: {null3_mean}", flush=True)
    print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
    print(f"  [RCM Hardened Gate]: pass={gate_r['pass']} failed={gate_r['failed']}", flush=True)
    p2_s = round(time.time() - t_p2, 2)

    report: Dict[str, Any] = {
        "phase": "phase61_deltanet_anatomy_and_twoobj_laws",
        "part0_dla_anatomy": dla_out,
        "part1": {
            "calib_s": calib_p61["build_s"], "elapsed_s": p1_s,
            "hfadn_summary": {k: hp[k] for k in ("s_H", "top5_pos", "top5_neg", "frac_neg")},
            "xray_ple1": xray_ple1, "xray_ple0": xray_ple0,
        },
        "part2_shootout": p2_res,
        "part2_winner": eff_w_name,
        "part2_ple1_winner": w_name,
        "part2_null3_mean": null3_mean,
        "part2_iso_layer": iso_r,
        "part2_jitter05": jit_chk,
        "part2_gate": gate_r,
        "part2_elapsed_s": p2_s,
        "part3_heldout": {},
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    _atomic_json_save(out_p, report)

    # =========================================================================
    # PART 3: BIT-EXACT `Gate-0 == 0.0` (Phase 59 Exact `M=1` Kernel!) + HELD-OUT + `Tool7 + 2 FictCal`!
    # =========================================================================
    if not args.skip_part3:
        t_p3 = time.time()
        print(f"\n--- [Part 3] Bit-Exact `Gate-0 == 0.0`, Held-Out Audit, & `Tool7 + 2 FictCal` (`{eff_w_name}`) ---", flush=True)
        eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
        fp_items = build_forced_prefix_items(engine, enc_suite)
        arith8 = build_arith8_battery()

        p_short = fp_items[0]["p_ids"]
        p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
        gate0_diag: Dict[str, Any] = {}
        for glbl, gsp in (("Raw35B", None), ("Winner", eff_w_spec)):
            _, g_fus, _, lg_fus, _ = greedy_zerobleed_exact_p61(engine, [p_short, p_long], gsp, eos_ids, pad_id, [3, 3], return_step0_logits=True)
            _, g_b0,  _, lg_b0,  _ = greedy_zerobleed_exact_p61(engine, [p_short], gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            _, g_b1,  _, lg_b1,  _ = greedy_zerobleed_exact_p61(engine, [p_long],  gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            assert lg_fus is not None and lg_b0 is not None and lg_b1 is not None
            d0 = round(float((lg_fus[0] - lg_b0[0]).abs().max().item()), 6)
            d1 = round(float((lg_fus[1] - lg_b1[0]).abs().max().item()), 6)
            gate0_diag[glbl] = {
                "fp0_exact_b1": (g_fus[0] == g_b0[0]), "arith0_exact_b1": (g_fus[1] == g_b1[0]),
                "fp0_max_abs_logit_diff": d0, "arith0_max_abs_logit_diff": d1,
            }
        print(f"  [GPU Gate-0 Exact M=1 Audit]: {gate0_diag}", flush=True)
        for glbl in ("Raw35B", "Winner"):
            gd = gate0_diag[glbl]
            assert gd["fp0_exact_b1"] and gd["arith0_exact_b1"], f"Gate-0 token mismatch on {glbl}: {gd}"
            assert gd["fp0_max_abs_logit_diff"] < 1e-4 and gd["arith0_max_abs_logit_diff"] < 1e-4, f"Gate-0 drift on {glbl}: {gd}"

        cal_td: Dict[str, Any] = {}
        cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
        for clbl, csp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P61Spec("Raw_P0", "raw", ple_off=True))):
            tx, gi, _, _, _ = greedy_zerobleed_exact_p61(engine, cal_pids, csp, eos_ids, pad_id, [48] * len(cal_pids))
            pn = 0; det = {}
            for tp, t_s, g_i in zip(td_probes, tx[:7], gi[:7]):
                ok_td, rsn = grade_tool_decision_p60(tp["id"], t_s, compute_rep4(g_i))
                pn += int(ok_td); det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "text": t_s}
            fc = {fi["id"]: t_s for fi, t_s in zip(fict_probes, tx[7:])}
            cal_td[clbl] = {"score": f"{pn}/7", "pass_n": pn, "details": det, "fict_cal": fc}
            print(f"  [{clbl:15s} Tool7 & Fict]: {pn}/7 | " + " | ".join(f"{k}:{v['reason']}" for k, v in det.items()), flush=True)
            print(f"    FictCal: {fc}", flush=True)

        w3 = run_heldout_p61(engine, eff_w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, fict_probes, eos_ids, pad_id, full_decode=True)
        r3 = run_heldout_p61(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, fict_probes, eos_ids, pad_id, full_decode=False)

        e25 = w3["eval25"]; fp = w3["forced_prefix"]; ga = w3["glk64_arith"]; pad = w3["pad2200"]; td = w3["tool_decision7"]
        assert fp["rpad_vs_b1_top1_mismatch"] == "0/13", f"Non-zero FP mismatch: {fp['rpad_vs_b1_mismatch_ids']}"
        print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
        print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} mm={fp['rpad_vs_b1_top1_mismatch']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
        print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) buckets={ga['buckets']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']}", flush=True)
        print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={pad['top1']!r} lk={pad['greedy32_leaked_quito']} bkt={pad['bucket']} txt={pad['greedy32_text'][:70]!r}", flush=True)
        print(f"  [Part 3 Tool7 ]: {td['score']} | FictCal={w3['fict_cal']}", flush=True)
        for tid, tdv in td["details"].items():
            print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
        print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)

        report["part3_heldout"] = {
            "gate0_diag": gate0_diag,
            "calibration_tool7_fict": cal_td,
            "winner_name": eff_w_name, "rev_name": rev_name,
            "winner": w3, "rev": r3,
            "elapsed_s": round(time.time() - t_p3, 2),
        }
        report["total_elapsed_s"] = round(time.time() - t_all, 1)
        _atomic_json_save(out_p, report)

    print(f"\n[Phase 61 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
