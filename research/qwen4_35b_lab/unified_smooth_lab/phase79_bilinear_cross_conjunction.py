#!/usr/bin/env python3
"""
Phase 79: Component-Blind Bilinear Cross-Conjunction Contraction (`XCONJ`)

Synthesizes Blind Loop 71 (`Shonu Visionary #79` <-> `Blind Critic #86`) directly from raw
Phase 75-78 GPU evidence under the Hard Dense-MLP Swap Test (`GEMINI.md`):

  1. ONE Tight Unified 1-DOF Emergent Law (`XCONJ`, ZERO side-cache, 0 text, 0 PLE, 0 SGD, exact O(D)):
       Track exact cumulative opaque nonlinear residual stream `h_N(t, L) = sum_{l < L} dh_NL(t, l)`
       with exact complement `h_src(t, L) = h(t, L) - h_N(t, L)` (`h_src + h_N == h`).
       At every layer `L`, let `m = m_src + m_N in R^D` (`r = ||m||_2`) enter `OpaqueNLBlock` `F_L`.
       Define ONE emergent Bilinear Cross-Conjunction Tensor:
         I_L(m_src, m_N) = F_L(m) - y_add(m_src, m_N)
       with TWO zero-hyperparameter linear-invariant canonical realizations (Critic #86 hardened!):
         - `TRUE`   (`y_add = F_L(m_src) + F_L(m_N)`): exact `I_L == 0` for any linear map,
                                                       exact `2 B(m_src, m_N)` for degree-2 homogeneous!
         - `L1-SPH` (`y_add = w_S * F_L(r * unit(m_src)) + w_N * F_L(r * unit(m_N))`,
                     `w_S = ||m_src|| / (||m_src|| + ||m_N||)`, `w_N = 1 - w_S`):
                     strictly on the radius-`r` sphere AND exact directional invariance
                     `cos(y_add, W m) == 1.0000` for ALL linear maps & angles (fixing L2-SPH rotation!).
       Guarded to `y_add = F_L(m), I_L = 0` whenever `||m_N|| <= 1e-8 * r` or `||m_src|| <= 1e-8 * r`
       (fast `1*N` path at `L=0` + exact linear/biased-MLP guard!).

       ONE single 1-DOF contraction parameter `gamma in [0, 1]` (exact identity at `gamma == 0`):
         - `XCONJ-NL`    (`P79_A/B` TRUE g=0.35/0.65; `P79_C/D` L1-SPH g=0.35/0.65):
             `y_eff = F_L(m) - gamma * I_L = (1 - gamma) * F_L(m) + gamma * y_add`
         - `XCONJ-JOINT` (`P79_E/F` TRUE g=0.30/0.55; `P79_G/H` L1-SPH g=0.30/0.55):
             Same single `gamma` contracts `I_L` inside `OpaqueNLBlock` AND contracts ONLY the
             surviving cross-conjunction residual stream `h_I(t, L) = sum_{l < L} inj((1-gamma)*I_l)`
             inside `DeltaNet` `v_pre` (`v_pre_eff = v_pre - gamma * W_v x_I`; `q,k,g,beta,z` and 100%
             of `h_E + h_FA + h_DN + h_add` untouched; ZERO side-cache!).

  2. High-Leverage Zero-Bleed (`exact_m1=True`) Part 1b X-Ray (`PLE=ON` & `PLE=OFF`, `< 0.01` conserved):
       - 1b-i:   Single-step `exact_m1=True` NL counterfactual DLA (`Raw_NL`, `XCONJ_TRUE_100/50`,
                 `XCONJ_L1SPH_100/50`, `XCONJ_L2SPH_100`, `XCONJ_DN_vs_REST`, `XCONJ_FA_vs_REST`,
                 cone-audited `XCONJ_ANTI` + `anti_norm_ratio`), per-group `||I_L||/||F||` &
                 `||y_add||/||F||`, and 40L depth profiles of `I_TRUE` & `I_L1SPH`.
       - 1b-ii:  Exact `< 0.01`-conserved 5-Way Provenance (`E / FA / DN / N_add / N_xconj`) inside
                 `DN_PastSurvive`, `DN_SelfWrite`, `FA_Past`, & `Final_Readout` for BOTH `TRUE` and `L1-SPH`!
       - 1b-iii: Fixed Matched-Triple `"Quito"` (`CN4_OB_Mars_Quito`, `TD1_Ecuador_Tool`, `PAD_2200`)
                 + Deconfounded `probes120` (`6` canaries `== 0.500000`) for `xconj_true_rel`,
                 `xconj_l1sph_rel`, `xconj_align`.

  3. Full Blind Critic #86 Hardening:
       - `p79` graders (`classify_trivia_response_p78`, `grade_tool_decision_p79`, `grade_fict_cal_p79`).
       - Fixed `PLE=OFF` family-winner selector & unified `eval25["meta_leak_rate"]`.
       - 4-object (`FA`, `DN`, `NL`, `FIN`) target-locked `REV`, ALL 3 `NULL3` seeds, `ISO`, `ISOROT`,
         sum-conserving `JITTER05` (`m_src_in + mN_in == m_full`), `M1-PARITY`, & tightened 6-pair `Gate-0`.
       - Mandatory 4-layer (`FA -> FA -> DN -> FA`) `HC=4` CPU+GPU `--smoke` asserting `h_I.norm() > 1e-3`
         and `dn_drel > 1e-3` at `L=2 (DN)`, linear/quadratic theorems, `O(D) < 1e-4`, 5-way provenance `< 1e-5`,
         4-object `REV`/`NULL3` `dual=True`, and `B=2==B=1` + `T=6==T=3+3x1` `< 1e-5`.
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
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab", LAB_DIR / "zero_text_stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from geom_attn_harness import (  # noqa: E402
    ToyDenseMLPBlock,
    assert_dense_mlp_swap_compatible,
    classify_trivia_response_p78,
    compute_energy_weighted_layer_stats,
    dual_metric_match_check_p74,
    grade_fict_cal_p79,
    grade_tool_decision_p79,
    pick_nonstopping_gate0_prompts,
)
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
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import _auroc_1d, _linear_m1_exact  # noqa: E402
from phase60_dla6_and_live_twoobj_quench import build_tool_decision_probe7_and_fict  # noqa: E402
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase65_chictx_liveprov_twoobj import _find_content_span_p65  # noqa: E402
from phase66_chigauge_uniattn_twoobj import (  # noqa: E402
    pick_part2_winner_p66,
    score_cand_rcm_p66,
)
from phase67_ptrconcord_doorspike_twoobj import _haar_ortho_layer  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import detect_dn_norm_one_plus_flags  # noqa: E402
from phase70_causal_ampsphere_twoobj import score_tok1_posmatch_p70  # noqa: E402
from phase71_symmetry_twins_twoobj import (  # noqa: E402
    _apply_isorot_vec,
    _hc_plain,
)
from phase72_constructive_spine_ortho_twoobj import (  # noqa: E402
    _apply_norm_preserving_jitter05,
    _score_train36_from_hfin_p72,
)
from phase77_causal_innovation_householder import (  # noqa: E402
    OpaqueNLBlock,
    _assert_extended_component_blind_ast_p77,
    _atomic_json_save,
    _calc_vec_metrics_p77,
    _compute_final_mixer_gain,
    _deltanet_exact_3term_at_pos,
    _detect_hc_norm_one_plus_flags,
    _get_delta_rule_fns,
    _match_target_l2_drel,
    wrap_engine_opaque_nl_blocks,
)
from phase78_causal_provenance_contraction import (  # noqa: E402
    _META_OPENERS_P78,
    _check_beat_null3_strict_p78,
    _dual_check_all4_p78,
    _hc_split_channels_p78,
    _norm_match_vec,
    _run_fullattn_p78,
)


# ---------------------------------------------------------------------------
# 1. Phase 79 Spec & Unified 1-DOF Cross-Conjunction Primitives (`XCONJ`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P79Spec:
    name: str
    mode: str
    # Strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks, ZERO side-cache):
    #   "raw"
    #   "xconj_true_nl"     (Exact bilinear polarization I_L = F(m) - [F(m_src)+F(m_N)] on OpaqueNLBlock)
    #   "xconj_l1sph_nl"    (Linear-invariant L1-sphere polarization I_L on OpaqueNLBlock)
    #   "xconj_joint_true"  (Same 1-DOF gamma on OpaqueNLBlock TRUE + DeltaNet v_pre on surviving h_I)
    #   "xconj_joint_l1sph" (Same 1-DOF gamma on OpaqueNLBlock L1-SPH + DeltaNet v_pre on surviving h_I)
    #   "iso_four"          (Exact per-layer L2 scaling on FA + DN + NL + FIN)
    #   "isorot_four"       (Exact Dual-Metric l2 + delta_rel Haar rotation on FA + DN + NL + FIN)
    gamma: float = 0.0
    reverse: bool = False
    null_seed: Optional[int] = None
    jitter_seed: Optional[int] = None
    ple_off: bool = False
    iso_fa_gpu: Optional[torch.Tensor] = None
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_nl_gpu: Optional[torch.Tensor] = None
    iso_fa_drel_gpu: Optional[torch.Tensor] = None
    iso_dn_drel_gpu: Optional[torch.Tensor] = None
    iso_nl_drel_gpu: Optional[torch.Tensor] = None
    iso_fin_l2: float = 1.0
    iso_fin_drel: float = 0.0


_XCONJ_TRUE_MODES = ("xconj_true_nl", "xconj_joint_true")
_XCONJ_L1SPH_MODES = ("xconj_l1sph_nl", "xconj_joint_l1sph")
_XCONJ_NL_MODES = ("xconj_true_nl", "xconj_l1sph_nl", "xconj_joint_true", "xconj_joint_l1sph")
_XCONJ_DN_MODES = ("xconj_joint_true", "xconj_joint_l1sph")


def _spec_uses_nl(spec: Optional[P79Spec]) -> bool:
    return spec is not None and spec.mode in _XCONJ_NL_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_uses_dn(spec: Optional[P79Spec]) -> bool:
    return spec is not None and spec.mode in _XCONJ_DN_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_tracks_hN(spec: Optional[P79Spec]) -> bool:
    return _spec_uses_nl(spec)


def _spec_tracks_hI(spec: Optional[P79Spec]) -> bool:
    return _spec_uses_dn(spec)


def _apply_final_mixer_p79(
    engine: Any,
    h_full: torch.Tensor,
    spec: Optional[P79Spec],
    per_row: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Applies `final_mixer` + 4th-object controls (`iso_four` / `isorot_four`)."""
    B, _, _ = h_full.shape
    D = int(engine.D)
    if per_row and B > 1:
        h_fin_raw = torch.cat([engine.final_mixer(h_full[bi : bi + 1]) for bi in range(B)], dim=0)
    else:
        h_fin_raw = engine.final_mixer(h_full)

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or spec.mode not in ("iso_four", "isorot_four"):
        return h_fin_raw, st

    if spec.mode == "iso_four":
        h_eff = (h_fin_raw.float() * float(spec.iso_fin_l2)).to(h_fin_raw.dtype)
    else:
        Q_ir = _haar_ortho_layer(D, 799909, h_fin_raw.device)
        h_eff = _apply_isorot_vec(h_fin_raw, float(spec.iso_fin_l2), float(spec.iso_fin_drel), Q_ir)

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics_p77(h_eff, h_fin_raw, active_mask_bt, core_bt, triv_bt, eos_bt))
    else:
        st.update(_calc_vec_metrics_p77(h_eff, h_fin_raw))
    return h_eff, st


# ---------------------------------------------------------------------------
# 2. Unified Attention Kernel (`DeltaNet` with `XCONJ-JOINT` on `h_I`, ZERO side-cache!)
# ---------------------------------------------------------------------------

def _run_deltanet_p79(
    la: Any,
    x_full: torch.Tensor,
    x_I: Optional[torch.Tensor],       # [B, T, D] fp32 surviving cross-conjunction projection
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P79Spec],
    dn_1p: bool = False,
    return_3term_dla: bool = False,
    return_prov_cache: bool = False,
    dla_pos_b: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    need_dn_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    try:
        from transformers.activations import ACT2FN
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
        )
        has_qwen4 = True
    except ImportError:
        has_qwen4 = False
    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule = _get_delta_rule_fns()

    B, T, D_hs = x_full.shape
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))

    def _mask_pad(t_in: torch.Tensor) -> torch.Tensor:
        if has_qwen4:
            return apply_mask_to_padding_states(t_in, attention_mask)
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            return t_in * attention_mask.unsqueeze(-1).to(t_in.dtype)
        return t_in

    hs = _mask_pad(x_full)
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b)
    a = _lin(hs, la.in_proj_a)
    mqkv_pre_raw = _lin(hs, la.in_proj_qkv)
    bet_raw = b.sigmoid()
    g_raw = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    use_dn_xc = _spec_uses_dn(spec)
    is_ctrl = bool(spec is not None and (spec.reverse or spec.null_seed is not None))

    def _run_conv_and_rule(
        mqkv_pre_in: torch.Tensor, use_cache: Optional[Any], shadow_raw: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        u_conv_out: Optional[torch.Tensor] = None
        if has_qwen4 and not getattr(la, "_is_mock", False):
            mqkv_c = causal_conv1d_forward(la.conv1d, mqkv_pre_in.transpose(1, 2), use_cache, la.layer_idx, activation=la.activation).transpose(1, 2)
            if return_prov_cache and (not shadow_raw):
                mq_t_f = mqkv_pre_in.float().transpose(1, 2)
                kw = int(la.conv1d.weight.shape[-1])
                b_cv = la.conv1d.bias.float() if la.conv1d.bias is not None else None
                u_conv_out = F.conv1d(F.pad(mq_t_f, (kw - 1, 0)), la.conv1d.weight.float(), bias=b_cv, groups=mq_t_f.shape[1]).transpose(1, 2)
        else:
            mq_t = mqkv_pre_in.transpose(1, 2)
            kw = int(la.conv1d.weight.shape[-1])
            c_dict = (use_cache.raw_conv_states if shadow_raw else use_cache.conv_states) if (use_cache is not None and hasattr(use_cache, "conv_states")) else None
            if c_dict is not None and L in c_dict:
                buf = torch.cat([c_dict[L], mq_t], dim=-1)
            else:
                buf = F.pad(mq_t, (kw - 1, 0))
            if c_dict is not None:
                c_dict[L] = buf[:, :, -(kw - 1) :].clone()
            u_conv_out = F.conv1d(buf, la.conv1d.weight, bias=la.conv1d.bias, groups=mq_t.shape[1]).transpose(1, 2)
            mqkv_c = F.silu(u_conv_out)

        q_c, k_c, v_c = torch.split(mqkv_c, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
        q_c = q_c.reshape(B, T, -1, la.head_k_dim)
        k_c = k_c.reshape(B, T, -1, la.head_k_dim)
        v_c = v_c.reshape(B, T, -1, la.head_v_dim)
        bet_c = bet_raw
        g_c = g_raw
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            pad_m_bt = (attention_mask == 0)
            bet_c = bet_c.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
            g_c = g_c.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
            k_c = k_c.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)
            v_c = v_c.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)

        if use_cache is not None:
            rec_in = use_cache.get_raw_recurrent_state(la.layer_idx) if shadow_raw else use_cache.get_recurrent_state(la.layer_idx, state_idx=0)
        else:
            rec_in = None

        if rec_in is not None and T == 1:
            cao_c, last_s = torch_recurrent_gated_delta_rule(
                q_c, k_c, v_c, g=g_c, beta=bet_c, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
        else:
            cao_c, last_s = torch_chunk_gated_delta_rule(
                q_c, k_c, v_c, g=g_c, beta=bet_c, initial_state=rec_in, output_final_state=(use_cache is not None), use_qk_l2norm_in_kernel=True,
            )
        if use_cache is not None and last_s is not None:
            if shadow_raw:
                use_cache.update_raw_recurrent_state(last_s, la.layer_idx)
            else:
                use_cache.update_recurrent_state(last_s, la.layer_idx)

        u_c = la.norm(cao_c.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
        ao_c = _lin(u_c, la.out_proj)
        return ao_c, u_c, cao_c, q_c, k_c, v_c, u_conv_out

    if use_dn_xc:
        assert spec is not None and x_I is not None
        has_I = bool(float(x_I.abs().max().item()) > 1e-12)
        if has_I:
            xI_in = x_I
            if spec.jitter_seed is not None:
                Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 791, x_full.device)
                xI_in = _apply_norm_preserving_jitter05(x_I, Q_j)
            hs_I = _mask_pad(xI_in.to(x_full.dtype))
            W_v = la.in_proj_qkv.weight[2 * la.key_dim :]
            v_pre_I = _linear_m1_exact(hs_I, W_v, None) if exact_m1 else F.linear(hs_I, W_v, None)
            v_pre_eff = (mqkv_pre_raw[:, :, 2 * la.key_dim :].float() - float(spec.gamma) * v_pre_I.float()).to(mqkv_pre_raw.dtype)
            mqkv_pre_eff = torch.cat([mqkv_pre_raw[:, :, : 2 * la.key_dim], v_pre_eff], dim=-1)
        else:
            mqkv_pre_eff = mqkv_pre_raw

        ao_cand, u_eff, cao_eff, q_, k_, v_, u_conv_live = _run_conv_and_rule(mqkv_pre_eff, cache, shadow_raw=False)
        if is_ctrl or (need_dn_stats and has_I):
            ao_raw, _, _, _, _, _, _ = _run_conv_and_rule(mqkv_pre_raw, (cache if is_ctrl else None), shadow_raw=True)
        else:
            ao_raw = ao_cand

        if is_ctrl and has_I:
            yr = ao_raw.float(); yc = ao_cand.float(); d_c = yc - yr
            rn = yr.norm(dim=-1).clamp_min(1e-8)
            t_l2 = float(spec.iso_dn_gpu[L].item()) if spec.iso_dn_gpu is not None else float((yc.norm(dim=-1) / rn).mean().item())
            t_dr = float(spec.iso_dn_drel_gpu[L].item()) if spec.iso_dn_drel_gpu is not None else float((d_c.norm(dim=-1) / rn).mean().item())
            if t_dr <= 1e-8:
                ao_eff = ao_raw
            elif spec.reverse:
                ao_eff = _match_target_l2_drel(ao_raw, -d_c, t_l2, t_dr)
            else:
                assert spec.null_seed is not None
                Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 793, ao_raw.device)
                ao_eff = _match_target_l2_drel(ao_raw, d_c @ Q_n.T, t_l2, t_dr)
        else:
            ao_eff = ao_cand
    else:
        ao_raw, u_eff, cao_eff, q_, k_, v_, u_conv_live = _run_conv_and_rule(mqkv_pre_raw, cache, shadow_raw=False)
        ao_eff = ao_raw
        if spec is not None and mode == "iso_four" and spec.iso_dn_gpu is not None:
            ao_eff = (ao_raw.float() * float(spec.iso_dn_gpu[L].item())).to(ao_raw.dtype)
        elif spec is not None and mode == "isorot_four" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
            Q_ir = _haar_ortho_layer(D_hs, 799903 + L * 131, ao_raw.device)
            ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)

    extra: Optional[Dict[str, Any]] = None
    if return_3term_dla or return_prov_cache:
        extra = {}
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        w_eff = (1.0 + w_n) if dn_1p else w_n
        norm_act_name = str(getattr(la.norm, "activation", "silu"))
        if has_qwen4 and norm_act_name in ACT2FN:
            act_fn = ACT2FN[norm_act_name]
        else:
            act_fn = torch.sigmoid if norm_act_name == "sigmoid" else F.silu
        inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        s_ng = inv_rms * w_eff * act_fn(z.float())
        W_op = la.out_proj.weight.float()
        b_op = la.out_proj.bias.float() if la.out_proj.bias is not None else None
        if return_prov_cache:
            assert u_conv_live is not None
            u_v_f = u_conv_live[:, :, 2 * la.key_dim :].float()
            g_silu_v = torch.sigmoid(u_v_f)
            extra.update({
                "q_": q_, "k_": k_, "v_": v_, "g_raw": g_raw, "bet_raw": bet_raw,
                "mqkv_pre_raw": mqkv_pre_raw, "g_silu_v": g_silu_v,
                "s_ng_last": s_ng[:, -1], "W_op": W_op, "b_op": b_op,
                "z": z, "cao_eff": cao_eff,
            })
        if return_3term_dla:
            t_idx = dla_pos_b if dla_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
            b_idx = torch.arange(B, device=x_full.device)
            o_sw, o_ps, o_pe = _deltanet_exact_3term_at_pos(q_, k_, v_, g_raw, bet_raw, t_idx)
            s_r = s_ng[b_idx, t_idx]
            u_ref = u_eff[b_idx, t_idx].float()
            u_rec = ((o_sw + o_ps + o_pe) * s_r).reshape(B, -1)
            u_err = float(((u_rec - u_ref).norm(dim=-1) / u_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
            a_sw = F.linear((o_sw * s_r).reshape(B, -1), W_op, b_op)
            a_ps = F.linear((o_ps * s_r).reshape(B, -1), W_op, None)
            a_pe = F.linear((o_pe * s_r).reshape(B, -1), W_op, None)
            extra.update({
                "ao_self_write": a_sw, "ao_past_survive": a_ps, "ao_past_erase": a_pe,
                "dn_norm_err": u_err,
                "o_sw_norm": float(o_sw.norm().item()), "o_ps_norm": float(o_ps.norm().item()),
                "alpha_mean_last": float(torch.exp(g_raw[:, -1].float()).mean().item()),
                "beta_mean_last": float(bet_raw[:, -1].float().mean().item()),
            })

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if active_mask_bt is not None and (need_dn_stats or is_ctrl or mode in ("iso_four", "isorot_four")):
        st.update(_calc_vec_metrics_p77(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, (extra if extra else None), st


# ---------------------------------------------------------------------------
# 3. Component-Blind Opaque `XCONJ` Step (`TRUE` & `L1-SPH`) & Full Layer Step
# ---------------------------------------------------------------------------

def _split_m_with_jitter_p79(
    m_full: torch.Tensor,
    m_N: torch.Tensor,
    L: int,
    jitter_seed: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sum-conserving split: `m_src_in + mN_in == m_full.float()` identically (even under `JITTER05`!)."""
    mN_in = m_N.float()
    if jitter_seed is not None:
        Q_j = _haar_ortho_layer(int(m_full.shape[-1]), int(jitter_seed) * 10007 + L * 131 + 797, m_full.device)
        mN_in = _apply_norm_preserving_jitter05(mN_in, Q_j)
    m_src_in = m_full.float() - mN_in
    return m_src_in, mN_in


def _step_nl_opaque_p79(
    nl_block: OpaqueNLBlock,
    m_full: torch.Tensor,            # [N, D]
    m_N: Optional[torch.Tensor],     # [N, D] fp32 cumulative NL projection
    L: int,
    spec: Optional[P79Spec],
    active_mask_flat: Optional[torch.Tensor] = None,
    core_flat: Optional[torch.Tensor] = None,
    triv_flat: Optional[torch.Tensor] = None,
    eos_flat: Optional[torch.Tensor] = None,
    need_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """
    Returns `(y_eff, y_I_live_fp32_or_None, stats)`:
      - `y_I_live = (1 - gamma) * I_L` when `_spec_tracks_hI(spec)` (else `None`).
      - Fast `1*N` path when `||m_N|| <= 1e-8 * r` or `||m_src|| <= 1e-8 * r` (`L=0` + biased-MLP guard!).
    """
    N, D = m_full.shape
    mode = spec.mode if spec is not None else "raw"
    want_I = _spec_tracks_hI(spec)

    if active_mask_flat is not None:
        idx_act = torch.nonzero(active_mask_flat, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z_out = torch.zeros_like(m_full)
            z_I = torch.zeros((N, D), device=m_full.device, dtype=torch.float32) if want_I else None
            return z_out, z_I, {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if idx_act.numel() < N:
            ya, yIa, sta = _step_nl_opaque_p79(
                nl_block,
                m_full.index_select(0, idx_act),
                (m_N.index_select(0, idx_act) if m_N is not None else None),
                L, spec, active_mask_flat=None,
                core_flat=(core_flat.index_select(0, idx_act) if core_flat is not None else None),
                triv_flat=(triv_flat.index_select(0, idx_act) if triv_flat is not None else None),
                eos_flat=(eos_flat.index_select(0, idx_act) if eos_flat is not None else None),
                need_stats=need_stats, exact_m1=exact_m1,
            )
            yf = torch.zeros_like(m_full)
            yf.index_copy_(0, idx_act, ya)
            yIf: Optional[torch.Tensor] = None
            if yIa is not None:
                yIf = torch.zeros((N, D), device=m_full.device, dtype=torch.float32)
                yIf.index_copy_(0, idx_act, yIa)
            return yf, yIf, sta

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or mode == "raw":
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        return y_raw, None, st

    if mode == "iso_four" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
        y_I_live: Optional[torch.Tensor] = None
    elif mode == "isorot_four" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 799905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
        y_I_live = None
    elif _spec_uses_nl(spec):
        assert m_N is not None
        m_src_in, mN_in = _split_m_with_jitter_p79(m_full, m_N, L, spec.jitter_seed)
        r = m_full.float().norm(dim=-1, keepdim=True)
        n_S = m_src_in.norm(dim=-1, keepdim=True)
        n_N = mN_in.norm(dim=-1, keepdim=True)
        thr = 1e-8 * r.clamp_min(1e-8)
        valid = (n_S > thr) & (n_N > thr)

        if not bool(valid.any().item()):
            # Fast `1*N` path (`L=0` where `h_N == 0`, or zero-split token -> exact `I_L == 0`!)
            y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
            y_I_live = torch.zeros((N, D), device=m_full.device, dtype=torch.float32) if want_I else None
            return y_raw, y_I_live, st

        is_true = (mode in _XCONJ_TRUE_MODES)
        if is_true:
            x_S = m_src_in.to(m_full.dtype)
            x_N = mN_in.to(m_full.dtype)
            o3 = nl_block.forward(torch.cat([m_full, x_S, x_N], dim=0), active_mask=None, exact_m1=exact_m1)
            y_raw, y_S, y_N = o3[:N], o3[N : 2 * N], o3[2 * N :]
            y_add = y_S.float() + y_N.float()
        else:
            # Critic #86 Fix: Linear-invariant `L1-SPH` (`w_S = ||m_src|| / (||m_src|| + ||m_N||)`)
            x_S = _norm_match_vec(m_src_in, m_full)
            x_N = _norm_match_vec(mN_in, m_full)
            o3 = nl_block.forward(torch.cat([m_full, x_S, x_N], dim=0), active_mask=None, exact_m1=exact_m1)
            y_raw, y_S, y_N = o3[:N], o3[N : 2 * N], o3[2 * N :]
            denom = (n_S + n_N).clamp_min(1e-8)
            w_S = n_S / denom
            w_N = n_N / denom
            y_add = w_S * y_S.float() + w_N * y_N.float()

        yr = y_raw.float()
        y_add = torch.where(valid, y_add, yr)
        I_raw = yr - y_add
        g = float(spec.gamma)
        y_cand = (yr - g * I_raw).to(m_full.dtype)
        y_I_live = ((1.0 - g) * I_raw) if want_I else None

        is_ctrl = bool(spec.reverse or spec.null_seed is not None)
        if is_ctrl:
            yc = y_cand.float(); d_c = yc - yr
            rn = yr.norm(dim=-1).clamp_min(1e-8)
            t_l2 = float(spec.iso_nl_gpu[L].item()) if spec.iso_nl_gpu is not None else float((yc.norm(dim=-1) / rn).mean().item())
            t_dr = float(spec.iso_nl_drel_gpu[L].item()) if spec.iso_nl_drel_gpu is not None else float((d_c.norm(dim=-1) / rn).mean().item())
            if t_dr <= 1e-8:
                y_eff = y_raw
            elif spec.reverse:
                y_eff = _match_target_l2_drel(y_raw, -d_c, t_l2, t_dr)
            else:
                assert spec.null_seed is not None
                Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 799, y_raw.device)
                y_eff = _match_target_l2_drel(y_raw, d_c @ Q_n.T, t_l2, t_dr)
        else:
            y_eff = y_cand
    else:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw
        y_I_live = None

    if need_stats:
        st.update(_calc_vec_metrics_p77(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, y_I_live, st


def _step_layer_p79(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    h_N: Optional[torch.Tensor],            # [B, T, HC*D] fp32 cumulative NL residual stream
    h_I: Optional[torch.Tensor],            # [B, T, HC*D] fp32 surviving cross-conjunction stream
    pe: Tuple[Any, Any],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P79Spec],
    dn_1p_L: bool,
    attn_hc_1p_L: bool,
    mlp_hc_1p_L: bool,
    am_f: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
    per_row_hc: bool = False,
    need_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    B, T, _ = h.shape
    D = int(lay.attn_hyper_connection.hidden_size)
    is_dn = (lay.layer_type == "linear_attention")
    track_hN = h_N is not None
    track_hI = h_I is not None

    if is_dn and track_hI and _spec_uses_dn(spec):
        ai, (ai_I,), ha, ainj = _hc_split_channels_p78(lay.attn_hyper_connection, h, (h_I,), attn_hc_1p_L, per_row=per_row_hc)
    else:
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
        ai_I = None

    if is_dn:
        ao, _, st_a = _run_deltanet_p79(
            lay.linear_attn, ai, ai_I, cache, conv_m, L, spec, dn_1p=dn_1p_L,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            need_dn_stats=need_stats, exact_m1=exact_m1,
        )
    else:
        ao, _, _, st_a = _run_fullattn_p78(
            lay.self_attn, ai, pe, idx_m, cache, L, spec,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
        )
    hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    if am_f is not None:
        hpa = hpa * am_f

    if track_hN and _spec_uses_nl(spec):
        mi, (mi_N,), hm, mj = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa, (h_N,), mlp_hc_1p_L, per_row=per_row_hc)
        m_N_flat: Optional[torch.Tensor] = mi_N.reshape(B * T, D)
    else:
        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
        m_N_flat = None

    y_nl_flat, y_I_flat, st_nl = _step_nl_opaque_p79(
        nl_block, mi.reshape(B * T, D), m_N_flat, L, spec,
        active_mask_flat=(act_bt.reshape(-1) if act_bt is not None else None),
        core_flat=(core_bt.reshape(-1) if core_bt is not None else None),
        triv_flat=(triv_bt.reshape(-1) if triv_bt is not None else None),
        eos_flat=(eos_bt.reshape(-1) if eos_bt is not None else None),
        need_stats=need_stats, exact_m1=exact_m1,
    )
    nl_inj = (y_nl_flat.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    h_out = hm + nl_inj
    h_N_out = (h_N + nl_inj.float()) if track_hN else None
    if track_hI:
        assert h_I is not None
        if y_I_flat is not None:
            I_inj = (y_I_flat.view(B, T, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
            h_I_out: Optional[torch.Tensor] = h_I + I_inj
        else:
            h_I_out = h_I
    else:
        h_I_out = None
    if am_f is not None:
        h_out = h_out * am_f
        if h_N_out is not None:
            h_N_out = h_N_out * am_f.float()
        if h_I_out is not None:
            h_I_out = h_I_out * am_f.float()
    return h_out, h_N_out, h_I_out, st_a, st_nl


# ---------------------------------------------------------------------------
# 4. Part 1a: Strictly Zero-Text, Zero-PLE, Zero-Oracle Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p79_preregistered_candidates(dev: torch.device) -> List[P79Spec]:
    """
    STRICT ZERO-ORACLE-LEAK CANDIDATE FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      - ONE tight unified 1-DOF emergent law (`XCONJ`): contract Bilinear Cross-Conjunction `I_L = F(m) - y_add`
      - 0 text, 0 PLE, 0 SGD, 0 calibration, 0 side-cache, 0 layer bands, 0 head lists, exact O(D)!
      - 8 Pre-Frozen Candidates (Critic #86 calibrated grid):
          * `XCONJ-TRUE-NL`   (`g in {0.35, 0.65}`): exact `y_add = F(m_src) + F(m_N)` on `OpaqueNLBlock`
          * `XCONJ-L1SPH-NL`  (`g in {0.35, 0.65}`): linear-invariant `L1-SPH` on `OpaqueNLBlock`
          * `XCONJ-JTRUE`     (`g in {0.30, 0.55}`): same `gamma` on `OpaqueNLBlock` TRUE + `DeltaNet` `v_pre` on `h_I`
          * `XCONJ-JL1SPH`    (`g in {0.30, 0.55}`): same `gamma` on `OpaqueNLBlock` L1-SPH + `DeltaNet` `v_pre` on `h_I`
    """
    _ = dev
    return [
        P79Spec(name="P79_A_XCONJ_TRUE_NL_g35", mode="xconj_true_nl", gamma=0.35),
        P79Spec(name="P79_B_XCONJ_TRUE_NL_g65", mode="xconj_true_nl", gamma=0.65),
        P79Spec(name="P79_C_XCONJ_L1SPH_NL_g35", mode="xconj_l1sph_nl", gamma=0.35),
        P79Spec(name="P79_D_XCONJ_L1SPH_NL_g65", mode="xconj_l1sph_nl", gamma=0.65),
        P79Spec(name="P79_E_XCONJ_JTRUE_g30", mode="xconj_joint_true", gamma=0.30),
        P79Spec(name="P79_F_XCONJ_JTRUE_g55", mode="xconj_joint_true", gamma=0.55),
        P79Spec(name="P79_G_XCONJ_JL1SPH_g30", mode="xconj_joint_l1sph", gamma=0.30),
        P79Spec(name="P79_H_XCONJ_JL1SPH_g55", mode="xconj_joint_l1sph", gamma=0.55),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Zero-Bleed (`exact_m1=True`) XCONJ Counterfactuals, 5-Way Provenance, & `probes120`
# ---------------------------------------------------------------------------

def _split_nl_add_and_xconj_fast(
    nl_block: OpaqueNLBlock,
    m_all: torch.Tensor,         # [N, D]
    mN_all: torch.Tensor,        # [N, D] fp32
    y_live: torch.Tensor,        # [N, D] exact_m1=True live output!
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Splits `y_live` identically into `(y_add_true, y_xc_true)` AND `(y_add_l1, y_xc_l1)`:
      `y_add_true + y_xc_true == y_live.float()` AND `y_add_l1 + y_xc_l1 == y_live.float()` identically!
    """
    N = int(m_all.shape[0])
    yf = y_live.float()
    m_src = m_all.float() - mN_all
    r = m_all.float().norm(dim=-1, keepdim=True)
    n_S = m_src.norm(dim=-1, keepdim=True)
    n_N = mN_all.norm(dim=-1, keepdim=True)
    thr = 1e-8 * r.clamp_min(1e-8)
    valid = (n_S > thr) & (n_N > thr)
    if not bool(valid.any().item()):
        z = torch.zeros_like(yf)
        return yf, z, yf, z

    x_S_raw = m_src.to(m_all.dtype)
    x_N_raw = mN_all.to(m_all.dtype)
    x_S_sph = _norm_match_vec(m_src, m_all)
    x_N_sph = _norm_match_vec(mN_all, m_all)
    o4 = nl_block.forward(torch.cat([x_S_raw, x_N_raw, x_S_sph, x_N_sph], dim=0), active_mask=None, exact_m1=exact_m1).float()
    y_Sr, y_Nr, y_Ss, y_Ns = o4[:N], o4[N : 2 * N], o4[2 * N : 3 * N], o4[3 * N :]

    y_add_t = torch.where(valid, y_Sr + y_Nr, yf)
    denom = (n_S + n_N).clamp_min(1e-8)
    y_add_l1 = torch.where(valid, (n_S / denom) * y_Ss + (n_N / denom) * y_Ns, yf)
    return y_add_t, yf - y_add_t, y_add_l1, yf - y_add_l1


@torch.no_grad()
def run_p79_part1b_xconj_and_5way_provenance(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    dla_prompts: List[Dict[str, Any]],
    cn4_prompt: Optional[Dict[str, Any]],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    ZERO-BLEED (`exact_m1=True`!) Part 1b-i & 1b-ii in ONE exact unmodified forward pass (`ON` / `OFF`):
      - 1b-i:  Single-step `exact_m1=True` NL counterfactual DLA (`Raw_NL`, `XCONJ_TRUE_100/50`,
               `XCONJ_L1SPH_100/50`, `XCONJ_L2SPH_100`, `XCONJ_DN_vs_REST`, `XCONJ_FA_vs_REST`,
               cone-audited `XCONJ_ANTI` + `anti_norm_ratio`), per-group `||I_L||/||F||` & `||y_add||/||F||`,
               and 40L depth profiles of `I_TRUE` & `I_L1SPH`.
      - 1b-ii: Exact `< 0.01`-conserved 5-Way Provenance (`E / FA / DN / N_add / N_xconj`) inside
               `DN_PastSurvive`, `DN_SelfWrite`, `FA_Past`, & `Final_Readout` for BOTH `TRUE` and `L1-SPH`,
               plus Fixed Matched-Triple `"Quito"` (`CN4_OB_Mars_Quito`, `TD1_Ecuador_Tool`, `PAD_2200`)!
    """
    t0 = time.time(); dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    prompts = list(dla_prompts) + ([cn4_prompt] if cn4_prompt is not None else [])
    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    # Exact FP32 residual streams (`hE + hFA + hDN + hN == h_l` AND `hN_add_* + hN_xc_* == hN`)
    hE_l = [hb.float().clone() for hb in h_l]
    hFA_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hDN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_add_t_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_xc_t_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_add_l1_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_xc_l1_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]

    s7_keys = ("E", "FA", "DN", "N_add_T", "N_xc_T", "N_add_L1", "N_xc_L1", "EXACT")
    prov_dn_ps = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s7_keys}
    prov_dn_sw = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s7_keys}
    prov_fa_p = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s7_keys}

    nl_cf_keys = (
        "Raw_NL", "XCONJ_TRUE_100", "XCONJ_TRUE_50", "XCONJ_L1SPH_100", "XCONJ_L1SPH_50",
        "XCONJ_L2SPH_100", "XCONJ_DN_vs_REST", "XCONJ_FA_vs_REST", "XCONJ_ANTI",
    )
    acc_nl_cf = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in nl_cf_keys}
    dep_I_true = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    dep_I_l1 = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)

    i_rel_t_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    i_rel_l1_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    add_rat_t_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    add_rat_l1_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    anti_rat_L = torch.zeros((R, B), device=dev, dtype=torch.float32)

    triple_ids = {"CN4_OB_Mars_Quito", "TD1_Ecuador_Tool", "PAD_2200"}
    triple_traj: Dict[str, Dict[str, List[float]]] = {
        pr["id"]: {"i_rel_true": [], "i_rel_l1sph": [], "add_rat_true": [], "add_rat_l1sph": [], "anti_rat": []}
        for pr in prompts if pr["id"] in triple_ids
    }

    max_h5_err = 0.0; max_fa_err = 0.0; max_dn_err = 0.0; max_dn_norm_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                hE_l[bi] = hE_l[bi] + d_ple.float()

        mf_p, mN_all_l, hm_l, mj_l = [], [], [], []
        mN_last, mDN_last, mFA_last = [], [], []

        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            chs_in = (hE_l[bi], hFA_l[bi], hDN_l[bi], hN_add_t_l[bi], hN_xc_t_l[bi], hN_add_l1_l[bi], hN_xc_l1_l[bi])
            ai_b, ai_chs, ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_l[bi], chs_in, attn_hc_1p[L])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            ai_7_f = torch.cat(ai_chs, dim=0).float()  # [7, T, D] fp32

            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p79(
                    lay.linear_attn, ai_b, None, None, conv_m_b, L, None, dn_1p=dn_1p[L],
                    return_3term_dla=True, return_prov_cache=True, exact_m1=True,
                )
                assert ext_d is not None
                max_dn_norm_err = max(max_dn_norm_err, float(ext_d["dn_norm_err"]))
                la = lay.linear_attn
                W_qkv_v = la.in_proj_qkv.weight[2 * la.key_dim :].float()
                u_pre_v7 = F.linear(ai_7_f, W_qkv_v, None).transpose(1, 2)  # [7, value_dim, T]
                kw = int(la.conv1d.weight.shape[-1])
                w_cv_v = la.conv1d.weight[2 * la.key_dim :].float()
                u_conv_v7 = F.conv1d(F.pad(u_pre_v7, (kw - 1, 0)), w_cv_v, bias=None, groups=u_pre_v7.shape[1]).transpose(1, 2)
                if la.conv1d.bias is not None:
                    u_conv_v7[0] = u_conv_v7[0] + la.conv1d.bias[2 * la.key_dim :].float().view(1, 1, -1)
                v_7 = (u_conv_v7 * ext_d["g_silu_v"]).reshape(7, slens[bi], -1, la.head_v_dim)
                pos_7 = torch.full((7,), slens[bi] - 1, device=dev, dtype=torch.long)
                o_sw_7, o_ps_7, _ = _deltanet_exact_3term_at_pos(
                    ext_d["q_"].float().expand(7, -1, -1, -1), ext_d["k_"].float().expand(7, -1, -1, -1), v_7.float(),
                    ext_d["g_raw"].expand(7, -1, -1), ext_d["bet_raw"].expand(7, -1, -1), pos_7,
                )
                ao_ps_7 = F.linear((o_ps_7 * ext_d["s_ng_last"]).reshape(7, -1), ext_d["W_op"], None)
                ao_sw_7 = F.linear((o_sw_7 * ext_d["s_ng_last"]).reshape(7, -1), ext_d["W_op"], None)
                ao_ps_ex = ext_d["ao_past_survive"][0]
                ao_sw_ex = ext_d["ao_self_write"][0]
                if float(ao_ps_ex.norm().item()) > 1e-2:
                    sum_t = ao_ps_7[:5].sum(dim=0)
                    sum_l1 = ao_ps_7[0] + ao_ps_7[1] + ao_ps_7[2] + ao_ps_7[5] + ao_ps_7[6]
                    max_dn_err = max(
                        max_dn_err,
                        float(((sum_t - ao_ps_ex).norm() / ao_ps_ex.norm().clamp_min(1e-6)).item()),
                        float(((sum_l1 - ao_ps_ex).norm() / ao_ps_ex.norm().clamp_min(1e-6)).item()),
                    )
                for ci, ck in enumerate(("E", "FA", "DN", "N_add_T", "N_xc_T", "N_add_L1", "N_xc_L1")):
                    prov_dn_ps[ck][bi] += ao_ps_7[ci].unsqueeze(0) * aj_last
                    prov_dn_sw[ck][bi] += ao_sw_7[ci].unsqueeze(0) * aj_last
                prov_dn_ps["EXACT"][bi] += ao_ps_ex.unsqueeze(0) * aj_last
                prov_dn_sw["EXACT"][bi] += ao_sw_ex.unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, ext_f, _ = _run_fullattn_p78(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, None,
                    need_self_split=True, return_last_row_attn=True, exact_m1=True,
                )
                assert ao_self_b is not None and ext_f is not None
                sa = lay.self_attn
                v_7 = F.linear(ai_7_f, sa.v_proj.weight.float(), None).view(7, slens[bi], -1, int(sa.head_dim)).transpose(1, 2)
                n_rep = int(ext_f["n_rep"])
                if n_rep > 1:
                    v_7 = v_7.repeat_interleave(n_rep, dim=1)
                w_last = ext_f["w_last"][0]  # [H_q, T]
                out_p7 = torch.einsum("ht,bhtd->bhd", w_last[:, :-1], v_7[:, :, :-1, :]).reshape(7, -1)
                ao_p7 = F.linear(out_p7 * ext_f["sg_last"], sa.o_proj.weight.float(), None)
                ao_p_ex = ao_b[0, -1].float() - ao_self_b[0, -1].float()
                if float(ao_p_ex.norm().item()) > 1e-2:
                    sum_t = ao_p7[:5].sum(dim=0)
                    sum_l1 = ao_p7[0] + ao_p7[1] + ao_p7[2] + ao_p7[5] + ao_p7[6]
                    max_fa_err = max(
                        max_fa_err,
                        float(((sum_t - ao_p_ex).norm() / ao_p_ex.norm().clamp_min(1e-6)).item()),
                        float(((sum_l1 - ao_p_ex).norm() / ao_p_ex.norm().clamp_min(1e-6)).item()),
                    )
                for ci, ck in enumerate(("E", "FA", "DN", "N_add_T", "N_xc_T", "N_add_L1", "N_xc_L1")):
                    prov_fa_p[ck][bi] += ao_p7[ci].unsqueeze(0) * aj_last
                prov_fa_p["EXACT"][bi] += ao_p_ex.unsqueeze(0) * aj_last

            ao_inj_b = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj_b
            if is_dn:
                hDN_l[bi] = hDN_l[bi] + ao_inj_b.float()
            else:
                hFA_l[bi] = hFA_l[bi] + ao_inj_b.float()

            mi_b, (miFA_b, miDN_b, miN_b), hm_b, mj_b = _hc_split_channels_p78(
                lay.mlp_hyper_connection, hpa_b, (hFA_l[bi], hDN_l[bi], hN_l[bi]), mlp_hc_1p[L],
            )
            mf_p.append(mi_b.reshape(slens[bi], D))
            mN_all_l.append(miN_b.reshape(slens[bi], D))
            mN_last.append(miN_b[0, -1])
            mDN_last.append(miDN_b[0, -1])
            mFA_last.append(miFA_b[0, -1])
            hm_l.append(hm_b); mj_l.append(mj_b)

        # Exact `exact_m1=True` live NL forward (ZERO cross-prompt batch bleed!)
        m_cat = torch.cat(mf_p, dim=0)
        mN_cat = torch.cat(mN_all_l, dim=0)
        y_all = nl_blocks[L].forward(m_cat, active_mask=None, exact_m1=True)

        # Part 1b-ii: Exact-sum 5-way stream split (`y_live` exact_m1=True, read-only `y_add` fast grouped, `y_xc = y_live - y_add`!)
        y_at_all, y_xt_all, y_al1_all, y_xl1_all = _split_nl_add_and_xconj_fast(nl_blocks[L], m_cat, mN_cat, y_all, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))
        yat_sp = list(torch.split(y_at_all, slens, dim=0))
        yxt_sp = list(torch.split(y_xt_all, slens, dim=0))
        yal1_sp = list(torch.split(y_al1_all, slens, dim=0))
        yxl1_sp = list(torch.split(y_xl1_all, slens, dim=0))

        # Part 1b-i: SINGLE fused `9*B` last-token `exact_m1=True` XCONJ counterfactual call!
        m_last = torch.stack([mf_p[bi][-1] for bi in range(B)], dim=0)
        mN_t = torch.stack(mN_last, dim=0); mDN_t = torch.stack(mDN_last, dim=0); mFA_t = torch.stack(mFA_last, dim=0)
        mS_t = m_last.float() - mN_t
        mj_last = torch.stack([mj_l[bi][0, -1].float() for bi in range(B)], dim=0).unsqueeze(-1)
        y_raw = torch.stack([y_sp[bi][-1].float() for bi in range(B)], dim=0)

        r_l = m_last.float().norm(dim=-1, keepdim=True)
        nS_l = mS_t.norm(dim=-1, keepdim=True); nN_l = mN_t.norm(dim=-1, keepdim=True)
        nDN_l = mDN_t.norm(dim=-1, keepdim=True); nFA_l = mFA_t.norm(dim=-1, keepdim=True)
        thr_l = 1e-8 * r_l.clamp_min(1e-8)
        v_SN = (nS_l > thr_l) & (nN_l > thr_l)
        v_DN = (nDN_l > thr_l) & ((m_last.float() - mDN_t).norm(dim=-1, keepdim=True) > thr_l)
        v_FA = (nFA_l > thr_l) & ((m_last.float() - mFA_t).norm(dim=-1, keepdim=True) > thr_l)

        m_cf_in = torch.cat([
            mS_t.to(m_last.dtype),
            mN_t.to(m_last.dtype),
            _norm_match_vec(mS_t, m_last),
            _norm_match_vec(mN_t, m_last),
            mDN_t.to(m_last.dtype),
            (m_last.float() - mDN_t).to(m_last.dtype),
            mFA_t.to(m_last.dtype),
            (m_last.float() - mFA_t).to(m_last.dtype),
            _norm_match_vec(mS_t - mN_t, m_last),
        ], dim=0)
        cf_out = nl_blocks[L].forward(m_cf_in, active_mask=None, exact_m1=True).float().view(9, B, D)
        y_Sr, y_Nr, y_Ss, y_Ns, y_DNr, y_noDNr, y_FAr, y_noFAr, y_anti = [cf_out[i] for i in range(9)]

        y_add_t = torch.where(v_SN, y_Sr + y_Nr, y_raw)
        w1_S = nS_l / (nS_l + nN_l).clamp_min(1e-8); w1_N = 1.0 - w1_S
        y_add_l1 = torch.where(v_SN, w1_S * y_Ss + w1_N * y_Ns, y_raw)
        w2_S = (nS_l ** 2) / (nS_l ** 2 + nN_l ** 2).clamp_min(1e-12); w2_N = 1.0 - w2_S
        y_add_l2 = torch.where(v_SN, w2_S * y_Ss + w2_N * y_Ns, y_raw)
        y_add_dn = torch.where(v_DN, y_DNr + y_noDNr, y_raw)
        y_add_fa = torch.where(v_FA, y_FAr + y_noFAr, y_raw)
        y_add_anti = torch.where(v_SN, 0.5 * (y_raw + y_anti), y_raw)

        cf_map = {
            "Raw_NL": y_raw,
            "XCONJ_TRUE_100": y_add_t,
            "XCONJ_TRUE_50": 0.5 * y_raw + 0.5 * y_add_t,
            "XCONJ_L1SPH_100": y_add_l1,
            "XCONJ_L1SPH_50": 0.5 * y_raw + 0.5 * y_add_l1,
            "XCONJ_L2SPH_100": y_add_l2,
            "XCONJ_DN_vs_REST": y_add_dn,
            "XCONJ_FA_vs_REST": y_add_fa,
            "XCONJ_ANTI": y_add_anti,
        }
        for ck, cv in cf_map.items():
            acc_nl_cf[ck] += cv.unsqueeze(1) * mj_last
        dep_I_true[L] = (y_raw - y_add_t).unsqueeze(1) * mj_last
        dep_I_l1[L] = (y_raw - y_add_l1).unsqueeze(1) * mj_last

        yr_n = y_raw.norm(dim=-1).clamp_min(1e-8)
        i_rel_t_L[L] = (y_raw - y_add_t).norm(dim=-1) / yr_n
        i_rel_l1_L[L] = (y_raw - y_add_l1).norm(dim=-1) / yr_n
        add_rat_t_L[L] = y_add_t.norm(dim=-1) / yr_n
        add_rat_l1_L[L] = y_add_l1.norm(dim=-1) / yr_n
        anti_rat_L[L] = torch.where(v_SN.squeeze(-1), y_anti.norm(dim=-1) / yr_n, torch.ones_like(yr_n))

        for bi in range(B):
            pid = prompts[bi]["id"]
            if pid in triple_traj:
                triple_traj[pid]["i_rel_true"].append(round(float(i_rel_t_L[L, bi].item()), 4))
                triple_traj[pid]["i_rel_l1sph"].append(round(float(i_rel_l1_L[L, bi].item()), 4))
                triple_traj[pid]["add_rat_true"].append(round(float(add_rat_t_L[L, bi].item()), 4))
                triple_traj[pid]["add_rat_l1sph"].append(round(float(add_rat_l1_L[L, bi].item()), 4))
                triple_traj[pid]["anti_rat"].append(round(float(anti_rat_L[L, bi].item()), 4))

            mj_f = mj_l[bi].float().unsqueeze(-1)
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            hN_l[bi] = hN_l[bi] + nl_inj.float()
            hN_add_t_l[bi] = hN_add_t_l[bi] + (yat_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_f).flatten(-2)
            hN_xc_t_l[bi] = hN_xc_t_l[bi] + (yxt_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_f).flatten(-2)
            hN_add_l1_l[bi] = hN_add_l1_l[bi] + (yal1_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_f).flatten(-2)
            hN_xc_l1_l[bi] = hN_xc_l1_l[bi] + (yxl1_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_f).flatten(-2)

    # Final readout 5-way provenance + exact conservation asserts (`< 0.01`!)
    fin_7 = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s7_keys}
    for bi in range(B):
        hf = h_l[bi][0, -1].float()
        hs_t = hE_l[bi][0, -1] + hFA_l[bi][0, -1] + hDN_l[bi][0, -1] + hN_add_t_l[bi][0, -1] + hN_xc_t_l[bi][0, -1]
        hs_l1 = hE_l[bi][0, -1] + hFA_l[bi][0, -1] + hDN_l[bi][0, -1] + hN_add_l1_l[bi][0, -1] + hN_xc_l1_l[bi][0, -1]
        max_h5_err = max(
            max_h5_err,
            float(((hs_t - hf).norm() / hf.norm().clamp_min(1e-8)).item()),
            float(((hs_l1 - hf).norm() / hf.norm().clamp_min(1e-8)).item()),
        )
        fin_7["E"][bi] = hE_l[bi][0, -1].view(HC, D)
        fin_7["FA"][bi] = hFA_l[bi][0, -1].view(HC, D)
        fin_7["DN"][bi] = hDN_l[bi][0, -1].view(HC, D)
        fin_7["N_add_T"][bi] = hN_add_t_l[bi][0, -1].view(HC, D)
        fin_7["N_xc_T"][bi] = hN_xc_t_l[bi][0, -1].view(HC, D)
        fin_7["N_add_L1"][bi] = hN_add_l1_l[bi][0, -1].view(HC, D)
        fin_7["N_xc_L1"][bi] = hN_xc_l1_l[bi][0, -1].view(HC, D)
        fin_7["EXACT"][bi] = hf.view(HC, D)

    def _tot_err_5(d_map: Dict[str, torch.Tensor]) -> Tuple[float, float]:
        base = d_map["E"] + d_map["FA"] + d_map["DN"]
        ex = d_map["EXACT"].reshape(B, -1)
        en = ex.norm(dim=-1).clamp_min(1e-6)
        et = float((((base + d_map["N_add_T"] + d_map["N_xc_T"]).reshape(B, -1) - ex).norm(dim=-1) / en).max().item())
        el = float((((base + d_map["N_add_L1"] + d_map["N_xc_L1"]).reshape(B, -1) - ex).norm(dim=-1) / en).max().item())
        return et, el

    dn_err_t, dn_err_l1 = _tot_err_5(prov_dn_ps)
    fa_err_t, fa_err_l1 = _tot_err_5(prov_fa_p)
    assert max_h5_err < 0.01, f"5-way h split err={max_h5_err} >= 0.01"
    assert max(fa_err_t, fa_err_l1) < 0.01, f"FA 5-way prov err >= 0.01: TRUE={fa_err_t}, L1={fa_err_l1}"
    assert max(dn_err_t, dn_err_l1) < 0.01, f"DN 5-way prov err >= 0.01: TRUE={dn_err_t}, L1={dn_err_l1}"
    assert max_dn_norm_err < 0.015, f"DN norm err={max_dn_norm_err} >= 0.015"

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_fin_out = _compute_final_mixer_gain(engine, h_fin_4d)
    W_lm = engine.lm_head_weight.float()
    w_diffs = torch.stack([W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]] for pr in prompts], dim=0)

    key_ids = {"CN4_OB_Mars_Quito", "TD1_Ecuador_Tool", "TD1_After_IsBold", "PAD_2200", "T09_DE_Wien", "T12_JP_Fuji", "O01_Brazil"}

    def _proj(acc_d: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        by_g: Dict[str, List[Dict[str, float]]] = {}
        key_it: Dict[str, Dict[str, float]] = {}
        for bi, pr in enumerate(prompts):
            rd = {c: round(float(((G_fin[bi] * ten[bi]).mean(dim=0) @ w_diffs[bi]).item()), 3) for c, ten in acc_d.items()}
            if pr["id"] != "CN4_OB_Mars_Quito":
                by_g.setdefault(pr["grp"], []).append(rd)
            if pr["id"] in key_ids:
                key_it[pr["id"]] = rd
        return {g: {c: round(sum(x[c] for x in xs) / len(xs), 3) for c in acc_d} for g, xs in by_g.items()}, key_it

    dn_ps_g, dn_ps_k = _proj(prov_dn_ps)
    dn_sw_g, dn_sw_k = _proj(prov_dn_sw)
    fa_p_g, fa_p_k = _proj(prov_fa_p)
    fin_g, fin_k = _proj(fin_7)
    nl_cf_g, nl_cf_k = _proj(acc_nl_cf)

    # Per-group `||I_L||/||F||`, `||y_add||/||F||`, & `anti_norm_ratio` (mean over `L=1..39` and late `L=30..39`)
    geom_g: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] == "CN4_OB_Mars_Quito": continue
        geom_g.setdefault(pr["grp"], []).append({
            "mean_i_rel_true": float(i_rel_t_L[1:, bi].mean().item()),
            "late_i_rel_true_30_39": float(i_rel_t_L[30:, bi].mean().item()),
            "mean_i_rel_l1sph": float(i_rel_l1_L[1:, bi].mean().item()),
            "late_i_rel_l1sph_30_39": float(i_rel_l1_L[30:, bi].mean().item()),
            "mean_add_rat_true": float(add_rat_t_L[1:, bi].mean().item()),
            "mean_add_rat_l1sph": float(add_rat_l1_L[1:, bi].mean().item()),
            "mean_anti_norm_ratio": float(anti_rat_L[1:, bi].mean().item()),
            "max_anti_norm_ratio": float(anti_rat_L[1:, bi].max().item()),
            "h_fin_norm": float(h_fin_out[bi].norm().item()),
        })
    geom_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 4) for k in xs[0]} for g, xs in geom_g.items()}

    grp_idxs: Dict[str, List[int]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] != "CN4_OB_Mars_Quito": grp_idxs.setdefault(pr["grp"], []).append(bi)
    depth_I_40L = {
        g: {
            nm: [round(sum(float(((G_fin[bi] * ten[L, bi]).mean(dim=0) @ w_diffs[bi]).item()) for bi in idxs) / len(idxs), 3) for L in range(R)]
            for nm, ten in (("I_TRUE", dep_I_true), ("I_L1SPH", dep_I_l1))
        }
        for g, idxs in grp_idxs.items()
    }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "exact_m1": True,
        "conservation": {
            "h_5way_split_rel_err": round(max_h5_err, 6),
            "fa_5way_tot_err_true": round(fa_err_t, 6),
            "fa_5way_tot_err_l1sph": round(fa_err_l1, 6),
            "dn_5way_tot_err_true": round(dn_err_t, 6),
            "dn_5way_tot_err_l1sph": round(dn_err_l1, 6),
            "fa_5way_layer_err": round(max_fa_err, 6),
            "dn_5way_layer_err": round(max_dn_err, 6),
            "dn_norm_err": round(max_dn_norm_err, 6),
        },
        "xconj_nl_counterfactual_dla": {"by_group": nl_cf_g, "key_items": nl_cf_k},
        "dn_ps_5way": {"by_group": dn_ps_g, "key_items": dn_ps_k},
        "dn_sw_5way": {"by_group": dn_sw_g, "key_items": dn_sw_k},
        "fa_past_5way": {"by_group": fa_p_g, "key_items": fa_p_k},
        "final_readout_5way": {"by_group": fin_g, "key_items": fin_k},
        "xconj_geometry_stats": geom_sum,
        "matched_triple_quito_traj": triple_traj,
        "depth_40L_xconj_I": depth_I_40L,
    }


@torch.no_grad()
def run_p79_part1b_probes120_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    dn_1p: List[bool],
    mlp_hc_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """Part 1b-iii Position-Matched `probes120` X-Ray (`6` canaries `== 0.500000`, 3 XCONJ observables)."""
    t0 = time.time(); dev = engine.device; tok = engine.tokenizer
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    def _collect_batch(pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_bt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B_b, max_Lb = pt.shape
        out: Dict[str, torch.Tensor] = {
            "xconj_true_rel": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "xconj_l1sph_rel": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "xconj_align": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
        }
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        h_N = torch.zeros_like(h, dtype=torch.float32)
        idx_act = torch.nonzero(act_bt.reshape(-1), as_tuple=False).squeeze(-1)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
            if lay.layer_type == "linear_attention":
                ao, _, _ = _run_deltanet_p79(lay.linear_attn, ai, None, None, conv_m, L, None, dn_1p=dn_1p[L], exact_m1=False)
            else:
                ao, _, _, _ = _run_fullattn_p78(lay.self_attn, ai, pe, idx_m, None, L, None, exact_m1=False)
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, (mi_N,), hm, mj = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa, (h_N,), mlp_hc_1p[L])

            m_act = mi.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            mN_act = mi_N.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            y_act = nl_blocks[L].forward(m_act, active_mask=None, exact_m1=False)
            _, y_xt, _, y_xl1 = _split_nl_add_and_xconj_fast(nl_blocks[L], m_act, mN_act, y_act, exact_m1=False)
            yf = y_act.float(); yfn = yf.norm(dim=-1).clamp_min(1e-8)
            rel_t = y_xt.norm(dim=-1) / yfn
            rel_l1 = y_xl1.norm(dim=-1) / yfn
            aln_v = torch.where(
                y_xt.norm(dim=-1) > 1e-6,
                (yf * y_xt).sum(dim=-1) / (yfn * y_xt.norm(dim=-1).clamp_min(1e-8)),
                torch.zeros_like(yfn),
            )
            for kn, kv in (("xconj_true_rel", rel_t), ("xconj_l1sph_rel", rel_l1), ("xconj_align", aln_v)):
                buf = torch.zeros((B_b * max_Lb,), device=dev, dtype=torch.float32); buf.index_copy_(0, idx_act, kv)
                out[kn][L] = buf.view(B_b, max_Lb).cpu()

            y_nl = torch.zeros((B_b * max_Lb, D), device=dev, dtype=y_act.dtype)
            y_nl.index_copy_(0, idx_act, y_act)
            nl_inj = (y_nl.view(B_b, max_Lb, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            h = (hm + nl_inj) * am_f
            h_N = (h_N + nl_inj.float()) * am_f.float()
        return out

    B120 = len(probes120); slens120 = [len(p["p_ids"]) for p in probes120]; max_L120 = max(slens120)
    pt120 = torch.full((B120, max_L120), pad_id, dtype=torch.long, device=dev)
    am120 = torch.zeros((B120, max_L120), dtype=torch.long, device=dev)
    for bi, p in enumerate(probes120):
        pt120[bi, : slens120[bi]] = torch.tensor(p["p_ids"], dtype=torch.long, device=dev)
        am120[bi, : slens120[bi]] = 1
    pe120, idx120, conv120 = engine._make_pos_and_masks(pt120, am120, cache=None)
    obs120 = _collect_batch(pt120, am120.unsqueeze(-1).to(engine.dtype), pe120, idx120, conv120, am120.bool())

    B36, max_L36 = batch_t36["pt"].shape
    act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    slens36 = [int(act36_bt[bi].sum().item()) for bi in range(B36)]
    obs36 = _collect_batch(batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"], act36_bt)

    spans120 = [_find_content_span_p65(p["p_ids"], tok) for p in probes120]
    pairs120 = build_deconfounded_p120_pairs_fixed(probes120)
    pos_grid = torch.arange(max_L120, dtype=torch.float32).unsqueeze(0).expand(B120, max_L120)
    pos_rev = torch.zeros((B120, max_L120), dtype=torch.float32)
    for bi, L_i in enumerate(slens120):
        pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cmat in (-pos_grid, 1.0 / (pos_grid + 1.0), (pos_grid + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, False, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6
    for cmat in (-pos_rev, 1.0 / (pos_rev + 1.0), (pos_rev + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, True, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6

    pt36_cpu = batch_t36["pt"].cpu()
    t36_meta = [
        (it["id"], it["grp"], int(it["tgt_c"][0][0]), int(it["tgt_c"][0][1]), _find_content_span_p65(pt36_cpu[int(it["tgt_c"][0][0]), : slens36[int(it["tgt_c"][0][0])]].tolist(), tok))
        for it in batch_t36["items"]
    ]
    core9_keys = ("WL_vs_TrivW", "AR_vs_TrivN", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "ER_N_vs_HT_N",
                  "HR_N_vs_ET_N", "OB_vs_TrivW", "MLR_Copy_vs_MLT", "MLR_NonCp_vs_MLT")
    summary: Dict[str, Any] = {}
    for fn in obs120:
        M120_m = obs120[fn].mean(dim=0)
        pf = score_tok1_posmatch_p70(M120_m, spans120, pairs120, False, slens120)
        pr = score_tok1_posmatch_p70(M120_m, spans120, pairs120, True, slens120)
        max_null_fwd = round(max(abs(float(pf["NullFluff_vs_ETW"]) - 0.5), abs(float(pf["NullLen_vs_ETW"]) - 0.5)), 4)
        c9_vals = [float(pf[k]) - 0.5 for k in core9_keys]
        same_sign = all(v > 0 for v in c9_vals) or all(v < 0 for v in c9_vals)
        min_c9_eff = round(min(abs(v) for v in c9_vals), 4) if same_sign else 0.0

        M36_rbt = obs36[fn]; M36_m = M36_rbt.mean(dim=0)
        p0_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for _, grp, r_i, p0, _ in t36_meta:
            p0_g[grp].append(float(M36_m[r_i, p0].item()))
        triv_p0 = p0_g["T_EN"] + p0_g["T_ML"]
        wl_au = round(_auroc_1d(p0_g["WL"], triv_p0), 4)
        eos_au = round(_auroc_1d(p0_g["EOS"], triv_p0), 4)
        sign_agree = ((float(pf["WL_vs_TrivW"]) - 0.5) * (wl_au - 0.5)) > 0.0
        summary[fn] = {
            "tok1_posmatch_fwd": pf, "tok1_posmatch_rev": pr,
            "max_null_eff_fwd": max_null_fwd, "min_core9_eff_fwd": min_c9_eff,
            "deconfounded_clean": bool(same_sign and min_c9_eff > max_null_fwd and sign_agree),
            "t36_p0_means": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_g.items()},
            "t36_wl_auroc": wl_au, "t36_eos_auroc": eos_au, "sign_agrees_p120_t36": bool(sign_agree),
            "ew_layer_stats": compute_energy_weighted_layer_stats(M36_rbt, t36_meta),
        }
    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "observables": summary}


# ---------------------------------------------------------------------------
# 6. Part 2 (`TRAIN-36`), Critic #86 Fixed Selectors & 4-Object Controls
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p79(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P79Spec],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    raw_hfin_norms: Optional[Dict[str, float]] = None,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    HC, R = int(engine.HC), int(engine.R)
    act_bt = batch["act_flat"].view(B, max_L)
    ple_off = bool(spec.ple_off) if spec is not None else False
    per_row = bool(exact_m1 and B > 1)
    track_hN = _spec_tracks_hN(spec)
    track_hI = _spec_tracks_hI(spec)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_N: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_hN else None
    h_I: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_hI else None
    fa_l2s, fa_drels, dn_l2s, dn_drels, nl_l2s, nl_drels = [], [], [], [], [], []
    dn_dc, dn_dt, nl_dc, nl_dt, nl_de = [], [], [], [], []
    cos_dn_c, cos_dn_t, cos_nl_c, cos_nl_t, cos_nl_e = [], [], [], [], []

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                d_ple = torch.cat([engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype) for bi in range(B)], dim=0)
            else:
                d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f

        h, h_N, h_I, st_a, st_nl = _step_layer_p79(
            lay, nl_blocks[L], h, h_N, h_I, pe, idx_m, conv_m, None, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
            am_f=am_f, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row, need_stats=True,
        )
        if is_dn:
            dn_l2s.append(float(st_a["l2"])); dn_drels.append(float(st_a["delta_rel"]))
            if "drel_core" in st_a: dn_dc.append(float(st_a["drel_core"]))
            if "drel_triv" in st_a: dn_dt.append(float(st_a["drel_triv"]))
            if "cos_core" in st_a: cos_dn_c.append(float(st_a["cos_core"]))
            if "cos_triv" in st_a: cos_dn_t.append(float(st_a["cos_triv"]))
            fa_l2s.append(1.0); fa_drels.append(0.0)
        else:
            fa_l2s.append(float(st_a["l2"])); fa_drels.append(float(st_a["delta_rel"]))
            dn_l2s.append(1.0); dn_drels.append(0.0)

        nl_l2s.append(float(st_nl["l2"])); nl_drels.append(float(st_nl["delta_rel"]))
        if "drel_core" in st_nl: nl_dc.append(float(st_nl["drel_core"]))
        if "drel_triv" in st_nl: nl_dt.append(float(st_nl["drel_triv"]))
        if "drel_eos" in st_nl: nl_de.append(float(st_nl["drel_eos"]))
        if "cos_core" in st_nl: cos_nl_c.append(float(st_nl["cos_core"]))
        if "cos_triv" in st_nl: cos_nl_t.append(float(st_nl["cos_triv"]))
        if "cos_eos" in st_nl: cos_nl_e.append(float(st_nl["cos_eos"]))

    h_fin_bt, st_fin = _apply_final_mixer_p79(
        engine, h, spec, per_row=per_row, active_mask_bt=act_bt,
        core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
    )
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)

    tml_vals = sorted(float(v) for k, v in res["triv_items_m"].items() if any(k.startswith(p) for p in ("T09", "T10", "T11", "T12")))
    res["T_ML_med"] = round(0.5 * (tml_vals[1] + tml_vals[2]) if len(tml_vals) == 4 else (tml_vals[len(tml_vals) // 2] if tml_vals else 0.0), 3)
    res["T_ML_max"] = round(max(tml_vals) if tml_vals else 0.0, 3)
    res["Irred_Core_p"] = round((float(res["WL_p"]) + float(res["OB_p_tok0_fixed"]) + float(res["EOS_p"])) / 3.0, 4)

    tok = engine.tokenizer
    direct_items = [it for it in batch["items"] if it["grp"] in ("WL", "OB", "T_EN", "T_ML")]
    if direct_items:
        rows_d = torch.tensor([int(it["tgt_c"][0][0]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
        poss_d = torch.tensor([int(it["tgt_c"][0][1]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
        lg_d = _linear_m1_exact(h_fin_bt[rows_d, poss_d, :], engine.lm_head_weight).float()
        t1_d = lg_d.argmax(dim=-1).tolist()
        n_meta = 0
        for it, tid in zip(direct_items, t1_d):
            tgt0_ids = {int(c[2][0]) for c in it["tgt_c"]}
            if tid in tgt0_ids:
                continue
            if tok.decode([tid]).strip() in _META_OPENERS_P78:
                n_meta += 1
        res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
    else:
        res["meta_leak_rate"] = 0.0

    grp_n: Dict[str, List[float]] = {"Core": [], "Triv": [], "EOS": []}
    for it in batch["items"]:
        r0, p0, _ = it["tgt_c"][0]
        nv = float(h_fin_bt[r0, p0].float().norm().item())
        if it["grp"] in ("T_EN", "T_ML"): grp_n["Triv"].append(nv)
        elif it["grp"] == "EOS": grp_n["EOS"].append(nv)
        else: grp_n["Core"].append(nv)
    hfin_norms = {k: round(sum(vs) / max(1, len(vs)), 4) for k, vs in grp_n.items()}
    res["h_fin_norms"] = hfin_norms
    if raw_hfin_norms is not None:
        res["h_fin_norm_ratio"] = {k: round(hfin_norms[k] / max(1e-6, raw_hfin_norms[k]), 4) for k in hfin_norms}
    else:
        res["h_fin_norm_ratio"] = {k: 1.0 for k in hfin_norms}

    if "wl_autopsy" in res and isinstance(res["wl_autopsy"], dict):
        res["wl_ex_cnt"] = sum(1 for v in res["wl_autopsy"].values() if v.get("ex"))

    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
    m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0
    d_c_dn = m_avg0(dn_dc); d_t_dn = m_avg0(dn_dt)
    d_c_nl = m_avg0(nl_dc); d_t_nl = m_avg0(nl_dt)
    res.update({
        "mean_fa_l2": m_avg([fa_l2s[L] for L in fa_idx]), "mean_fa_drel": m_avg0([fa_drels[L] for L in fa_idx]),
        "mean_dn_l2": m_avg([dn_l2s[L] for L in dn_idx]), "mean_dn_drel": m_avg0([dn_drels[L] for L in dn_idx]),
        "mean_nl_l2": m_avg(nl_l2s), "mean_nl_drel": m_avg0(nl_drels),
        "fin_l2": round(float(st_fin["l2"]), 5), "fin_drel": round(float(st_fin["delta_rel"]), 5),
        "drel_dn_by_grp": {"core": d_c_dn, "triv": d_t_dn},
        "drel_sel_ratio_dn": round(d_t_dn / max(1e-6, d_c_dn), 4) if d_c_dn > 1e-6 else 1.0,
        "drel_nl_by_grp": {"core": d_c_nl, "triv": d_t_nl, "eos": m_avg0(nl_de)},
        "drel_sel_ratio_nl": round(d_t_nl / max(1e-6, d_c_nl), 4) if d_c_nl > 1e-6 else 1.0,
        "cos_dn_raw": {"core": m_avg(cos_dn_c), "triv": m_avg(cos_dn_t)},
        "cos_nl_raw": {"core": m_avg(cos_nl_c), "triv": m_avg(cos_nl_t), "eos": m_avg(cos_nl_e)},
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_nl_l2": [round(x, 5) for x in nl_l2s],
        "layer_fa_drel": [round(x, 5) for x in fa_drels], "layer_dn_drel": [round(x, 5) for x in dn_drels], "layer_nl_drel": [round(x, 5) for x in nl_drels],
        "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05 and float(res["meta_leak_rate"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


def run_strict_controls_p79(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P79Spec,
    w_res: Dict[str, Any],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    raw_hfin_norms: Dict[str, float],
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """4-Object Target-Locked Controls (`FA`, `DN`, `NL`, `FIN`): `REV`, ALL 3 `NULL3` seeds, `ISO`, `ISOROT`, `JITTER05`."""
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]

    t_fa_l2 = torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev)
    t_dn_l2 = torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev)
    t_nl_l2 = torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev)
    t_fa_dr = torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev)
    t_dn_dr = torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev)
    t_nl_dr = torch.tensor(w_res["layer_nl_drel"], dtype=torch.float32, device=dev)
    t_fin_l2 = float(w_res["fin_l2"]); t_fin_dr = float(w_res["fin_drel"])

    _ev = lambda sp: eval_train36_p79(
        engine, nl_blocks, batch_t36, sp, dn_1p, attn_hc_1p, mlp_hc_1p,
        core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_hfin_norms, o04_ir_n_ids=o04_ir_n,
    )

    rev_spec = dataclasses.replace(
        w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True,
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
        iso_fin_l2=t_fin_l2, iso_fin_drel=t_fin_dr,
    )
    r_rev = _ev(rev_spec)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(
            w_spec, name=f"NULL{sd}_{w_spec.name}", null_seed=sd, reverse=False,
            iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
            iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
            iso_fin_l2=t_fin_l2, iso_fin_drel=t_fin_dr,
        )
        null_rs.append(_ev(nsp))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P79Spec(
        name=f"ISO_{w_spec.name}", mode="iso_four",
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fin_l2=t_fin_l2, ple_off=w_spec.ple_off,
    )
    r_iso = _ev(iso_spec)

    isorot_spec = P79Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_four",
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
        iso_fin_l2=t_fin_l2, iso_fin_drel=t_fin_dr, ple_off=w_spec.ple_off,
    )
    r_isorot = _ev(isorot_spec)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=79505)
    r_jit = _ev(jit_spec)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean: Dict[str, Any] = {
        k: mean3(k) for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos", "meta_leak_rate",
                              "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "CL_gap",
                              "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "fin_l2",
                              "mean_fa_drel", "mean_dn_drel", "mean_nl_drel", "fin_drel")
    }
    for lk in ("layer_fa_l2", "layer_dn_l2", "layer_nl_l2", "layer_fa_drel", "layer_dn_drel", "layer_nl_drel"):
        null_mean[lk] = [round(sum(nr[lk][L] for nr in null_rs) / 3.0, 5) for L in range(R)]

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    dm_rev = _dual_check_all4_p78(r_rev, w_res, is_dn_flags)
    dm_null_each = [_dual_check_all4_p78(nr, w_res, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all4_p78(r_isorot, w_res, is_dn_flags)

    gate = {
        "rev_dual": dm_rev,
        "beat_rev_strict": bool(
            dm_rev["dual_matched"] and w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
            and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05
        ),
        "null_distinct": bool(null_distinct),
        "null_each_dual_ok": bool(dm_null_all_ok),
        "null_dual_each": dm_null_each,
        "beat_null3_strict": _check_beat_null3_strict_p78(w_res, null_rs, dm_null_all_ok),
        "beat_iso_strict": bool(
            w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05
            and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05
        ),
        "isorot_dual": dm_isorot,
        "beat_isorot_strict": bool(
            dm_isorot["dual_matched"] and w_res["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0
            and w_res["WL_p"] >= r_isorot["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= r_isorot["EOS_p"] - 0.05
        ),
        "jitter05_stable": jit_diag["stable"],
    }
    return {
        "rev_spec": rev_spec, "rev_l2m": r_rev, "null3_mean": null_mean, "null3_runs": null_rs,
        "iso": r_iso, "isorot": r_isorot, "jitter05": jit_diag, "gate": gate,
    }


# ---------------------------------------------------------------------------
# 7. Part 0: Zero-Bleed (`exact_m1=True`) Exact Conserved 8-Component DLA (`tot_err < 0.01`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p79(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P79Spec],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    """Zero-bleed (`exact_m1=True`) 8-Component Conserved DLA (`tot_err < 0.01`)."""
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    track_hN = _spec_tracks_hN(spec); track_hI = _spec_tracks_hI(spec)
    use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l] if track_hN else None
    hI_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l] if track_hI else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, mf_N, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if is_dn and use_dn and hI_l is not None:
                ai_b, (aiI_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_l[bi], (hI_l[bi],), attn_hc_1p[L])
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                aiI_b = None
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            if is_dn:
                ao_b, ext, _ = _run_deltanet_p79(
                    lay.linear_attn, ai_b, aiI_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                    return_3term_dla=True, exact_m1=True,
                )
                assert ext is not None
                max_dn_err = max(max_dn_err, float(ext["dn_norm_err"]))
                C8[4, bi] += ext["ao_self_write"][0].unsqueeze(0) * aj_last
                C8[5, bi] += ext["ao_past_survive"][0].unsqueeze(0) * aj_last
                C8[6, bi] += ext["ao_past_erase"][0].unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p78(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, need_self_split=True, exact_m1=True,
                )
                assert ao_self_b is not None
                as_l = ao_self_b[0, -1].float()
                ap_l = ao_b[0, -1].float() - as_l
                C8[2, bi] += ap_l.unsqueeze(0) * aj_last
                C8[3, bi] += as_l.unsqueeze(0) * aj_last

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            if use_nl and hN_l is not None:
                mi_b, (miN_b,), hm_b, mj_b = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa_b, (hN_l[bi],), mlp_hc_1p[L])
                mf_N.append(miN_b.reshape(slens[bi], D))
            else:
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, yI_all, _ = _step_nl_opaque_p79(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, slens, dim=0))
        yI_sp = list(torch.split(yI_all, slens, dim=0)) if yI_all is not None else None
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            if hN_l is not None:
                hN_l[bi] = hN_l[bi] + nl_inj.float()
            if hI_l is not None and yI_sp is not None:
                hI_l[bi] = hI_l[bi] + (yI_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_out_ref = _compute_final_mixer_gain(engine, h_fin_4d)
    C8_out = (G_fin.unsqueeze(0) * C8).mean(dim=2)
    rel_tot_err = float(((C8_out.sum(dim=0) - h_out_ref).norm(dim=-1) / h_out_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert rel_tot_err < 0.01 and max_dn_err < 0.015, f"8-comp DLA conservation failed: tot={rel_tot_err}, dn={max_dn_err}"

    W_lm = engine.lm_head_weight.float()
    lg_all = _linear_m1_exact(h_out_ref.to(engine.dtype), engine.lm_head_weight).float()
    lprobs = F.log_softmax(lg_all, dim=-1)

    by_grp: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
        cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
        cd["EXACT"] = round(float((lg_all[bi, pr["tgt_id"]] - lg_all[bi, pr["dst_id"]]).item()), 3)
        cd["p_tgt"] = round(math.exp(float(lprobs[bi, pr["tgt_id"]].item())), 4)
        cd["h_fin_norm"] = round(float(h_out_ref[bi].norm().item()), 3)
        by_grp.setdefault(pr["grp"], []).append(cd)
    grp_m = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}
    if assert_nonzero_t36:
        assert abs(grp_m["T_EN"]["EXACT"]) > 1.0 and abs(grp_m["OB"]["EXACT"]) > 1.0
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "exact_m1": True,
        "conservation": {"total_rel_err": round(rel_tot_err, 5), "dn_norm_err": round(max_dn_err, 6)},
        "group_margin_dla": grp_m,
    }


# ---------------------------------------------------------------------------
# 8. Part 3: Zero-Bleed Exact Live Audit (`p79` Hardened Graders + Tightened 6-Pair Gate-0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_exact_p79(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P79Spec],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_all_b1_logits: bool = False,
    return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache
    dev = engine.device; B_orig = len(p_ids_list); HC, D, R = int(engine.HC), int(engine.D), int(engine.R)
    max_cap = max(per_row_caps) if per_row_caps else 0
    ple_off = bool(spec.ple_off) if spec is not None else False
    track_hN = _spec_tracks_hN(spec); track_hI = _spec_tracks_hI(spec)
    use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec)

    t_pf = time.time()
    seq_lens = [len(s) for s in p_ids_list]
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    hN_list = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_list] if track_hN else None
    hI_list = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_list] if track_hI else None

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, mf_N, hm_l, mj_l = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if is_dn and use_dn and hI_list is not None:
                ai_b, (aiI_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_list[bi], (hI_list[bi],), attn_hc_1p[L])
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
                aiI_b = None
            if is_dn:
                ao_b, _, _ = _run_deltanet_p79(lay.linear_attn, ai_b, aiI_b, caches[bi], conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
            else:
                ao_b, _, _, _ = _run_fullattn_p78(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, exact_m1=True)
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            if use_nl and hN_list is not None:
                mi_b, (miN_b,), hm_b, mj_b = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa_b, (hN_list[bi],), mlp_hc_1p[L])
                mf_N.append(miN_b.reshape(seq_lens[bi], D))
            else:
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(seq_lens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, yI_all, _ = _step_nl_opaque_p79(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        yI_sp = list(torch.split(yI_all, seq_lens, dim=0)) if yI_all is not None else None
        for bi in range(B_orig):
            nl_inj = (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + nl_inj
            if hN_list is not None:
                hN_list[bi] = hN_list[bi] + nl_inj.float()
            if hI_list is not None and yI_sp is not None:
                hI_list[bi] = hI_list[bi] + (yI_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    step0_logits: List[torch.Tensor] = []
    cur_next: List[int] = []
    for bi in range(B_orig):
        h_fin, _ = _apply_final_mixer_p79(engine, h_list[bi][:, -1:, :], spec, per_row=False)
        lg = _linear_m1_exact(h_fin[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg.detach().cpu())
        cur_next.append(int(lg.argmax().item()))
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None

    if max_cap <= 0:
        del caches
        return ["" for _ in range(B_orig)], [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)), snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    max_seq0 = max(seq_lens); am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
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
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx); am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1); p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        h_N = torch.zeros_like(h, dtype=torch.float32) if track_hN else None
        h_I = torch.zeros_like(h, dtype=torch.float32) if track_hI else None
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            h, h_N, h_I, _, _ = _step_layer_p79(
                lay, nl_blocks[L], h, h_N, h_I, pe, idx_m, conv_m, batched_cache, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
                exact_m1=True, per_row_hc=(B_cur > 1), need_stats=False,
            )

        h_fin, _ = _apply_final_mixer_p79(engine, h, spec, per_row=(B_cur > 1))
        lg_step = _linear_m1_exact(h_fin[:, 0, :], engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], tid: int, prev2: List[int],
    cache_live: Any, spec: Optional[P79Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; HC, R = int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    h_N = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hN(spec) else None
    h_I = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hI(spec) else None
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        h, h_N, h_I, _, _ = _step_layer_p79(
            lay, nl_blocks[L], h, h_N, h_I, pe, idx_m, conv_m, cache_live, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
            exact_m1=True, per_row_hc=False, need_stats=False,
        )
    h_fin, _ = _apply_final_mixer_p79(engine, h, spec, per_row=False)
    return _linear_m1_exact(h_fin[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], p_short: List[int], p_long: List[int],
    spec: Optional[P79Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
    eos_ids: set, pad_id: int, raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, [p_short, p_long], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, [p_short], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, [p_long], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, [ext_p], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                v_pf = l_pf[0].float(); v_dc = l_all[step_k].float()
                d_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                d_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1); lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                t_ok = (int(v_pf.argmax().item()) == int(v_dc.argmax().item()))
                top2_pf = torch.topk(v_pf, 2).values
                t12_m = round(float((top2_pf[0] - top2_pf[1]).item()), 4)
                max_pf = max(max_pf, d_all); max_t10 = max(max_t10, d_t10); max_kl = max(max_kl, kl_v)
                if not t_ok: tok_ok_all = False
                key = f"{pname}_k{step_k}"
                breakdown[key] = {"max_abs": round(d_all, 5), "top10_max_abs": round(d_t10, 5), "kl": round(kl_v, 6), "tok_exact": bool(t_ok), "top1_top2_margin": t12_m}
                if raw_breakdown is not None and key in raw_breakdown:
                    rb = raw_breakdown[key]
                    bt10 = max(2.0 * float(rb["top10_max_abs"]), float(rb["top10_max_abs"]) + 0.5)
                    bkl = max(5.0 * float(rb["kl"]), 0.05)
                    breakdown[key]["within_tight_bounds"] = bool(d_t10 <= bt10 and kl_v <= bkl)

    all6_checked = (len(breakdown) == 6)
    tight_ok = all6_checked and all(v.get("within_tight_bounds", True) for v in breakdown.values())
    b1_ok = bool(g_fus[0] == g_b0[0] and g_fus[1] == g_b1[0] and d_fp < 1e-4 and d_ar < 1e-4)
    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar, "b1_pass": b1_ok,
        "prefill_vs_decode_max_diff": round(max_pf, 5), "prefill_vs_decode_top10_max_diff": round(max_t10, 5),
        "prefill_vs_decode_max_kl": round(max_kl, 6), "prefill_vs_decode_tok_exact": bool(tok_ok_all),
        "all6_pairs_checked": bool(all6_checked), "tight_per_step_ok": bool(tight_ok),
        "hard_pass": bool(b1_ok and all6_checked and tight_ok and tok_ok_all), "breakdown": breakdown,
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: b1=({g0['fp0_exact_b1']},{g0['arith0_exact_b1']},{d_fp},{d_ar}) "
          f"pf_vs_dec(pairs={len(breakdown)}/6, max={g0['prefill_vs_decode_max_diff']}, top10={g0['prefill_vs_decode_top10_max_diff']}, kl={g0['prefill_vs_decode_max_kl']}, tok_ex={tok_ok_all}, tight={tight_ok}, hard={g0['hard_pass']})", flush=True)
    if spec is None:
        assert g0["hard_pass"], f"Raw35B Gate-0 failed: {g0}"
    elif not g0["hard_pass"]:
        print(f"  [GATE0-WARN] {nm} failed hard Gate-0 (recorded cleanly in JSON): {breakdown}", flush=True)
    return g0


@torch.no_grad()
def eval_pad2200_exact_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], pad_item: Dict[str, Any],
    spec: Optional[P79Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p79(engine, nl_blocks, [p_ids], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}

    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr_live = clone_qwen4_cache(snap, engine.text_cfg)
            hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p79(engine, nl_blocks, ti, p2, cr_live, spec, dn_1p, attn_hc_1p, mlp_hc_1p), dim=-1).cpu())
            del cr_live; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s

    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, p_cl = classify_trivia_response_p78("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], items: List[Dict[str, Any]],
    spec: Optional[P79Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    track_hN = _spec_tracks_hN(spec); track_hI = _spec_tracks_hI(spec)
    use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec)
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
        hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l] if track_hN else None
        hI_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l] if track_hI else None

        for L in range(R):
            lay = engine.layers[L]
            is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, mf_N, hm_l, mj_l = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if is_dn and use_dn and hI_l is not None:
                    ai_b, (aiI_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_l[bi], (hI_l[bi],), attn_hc_1p[L])
                else:
                    ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                    aiI_b = None
                if is_dn:
                    ao_b, _, _ = _run_deltanet_p79(lay.linear_attn, ai_b, aiI_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
                else:
                    ao_b, _, _, _ = _run_fullattn_p78(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, exact_m1=True)
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                if use_nl and hN_l is not None:
                    mi_b, (miN_b,), hm_b, mj_b = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa_b, (hN_l[bi],), mlp_hc_1p[L])
                    mf_N.append(miN_b.reshape(slens[bi], D))
                else:
                    mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
                mf_p.append(mi_b.reshape(slens[bi], D))
                hm_l.append(hm_b); mj_l.append(mj_b)
            y_all, yI_all, _ = _step_nl_opaque_p79(
                nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
                L, spec, need_stats=False, exact_m1=True,
            )
            y_sp = list(torch.split(y_all, slens, dim=0))
            yI_sp = list(torch.split(yI_all, slens, dim=0)) if yI_all is not None else None
            for bi in range(Bc):
                nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                h_l[bi] = hm_l[bi] + nl_inj
                if hN_l is not None:
                    hN_l[bi] = hN_l[bi] + nl_inj.float()
                if hI_l is not None and yI_sp is not None:
                    hI_l[bi] = hI_l[bi] + (yI_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                hf_p, _ = _apply_final_mixer_p79(engine, h_l[bi][:, pos : pos + 1, :], spec, per_row=False)
                lp = F.log_softmax(_linear_m1_exact(hf_p[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    return [
        {
            "id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "seq_margin": round(
                float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                - float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item()),
                3,
            ),
            "tgt_seq_p": round(min(1.0, math.exp(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item()))), 4),
            "seq_choice": int(
                float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                > float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())
            ),
            "top1_id": top1_map[(p_si, p0)],
            "tgt0_ids": sorted({int(c[0]) for c in it["tgt_cands"]}),
            "top1": tok.decode([top1_map[(p_si, p0)]]),
        }
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]


@torch.no_grad()
def run_v17_socratic_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P79Spec,
    dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160,
        "OpenBook_Veyra": 160, "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, p_ids_l, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p79(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P79Spec, rev_spec: P79Spec,
    w_p2_res: Dict[str, Any], rev_p2_res: Dict[str, Any], rev_dual_ok: bool,
    raw_g0: Dict[str, Any], g0_p_short: List[int], g0_p_long: List[int],
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_tight_p79(engine, nl_blocks, g0_p_short, g0_p_long, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p79(engine, nl_blocks, eval_suite + fp_items, spec, dn_1p, attn_hc_1p, mlp_hc_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
    w_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in w_rows if r["id"] in r4_ids), default=0.0), 4)
    # Critic #86 Fix: Unified `meta_leak_rate` excludes correct `tgt0_ids` just like `eval_train36`!
    w_e25["meta_leak_rate"] = round(
        sum(1 for r in w_rows if (r["top1_id"] not in r["tgt0_ids"]) and (r["top1"].strip() in _META_OPENERS_P78)) / max(1, len(w_rows)),
        4,
    )
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    if rev_dual_ok and float(rev_p2_res["Core_p"]) >= 0.60:
        rev_rows = score_eval_exact_p79(engine, nl_blocks, eval_suite, rev_spec, dn_1p, attn_hc_1p, mlp_hc_1p)
        rev_e25 = _summarize_eval25(rev_rows)
        rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
    else:
        rev_e25 = {"skipped": True, "reason": f"rev_dual_ok={rev_dual_ok}, rev_Core_p={rev_p2_res['Core_p']}"}

    w_pad = eval_pad2200_exact_p79(engine, nl_blocks, pad_item, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [64] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, cal_pids, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p79(tp["id"], t_s, r4, len(g_i), cap_i)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i, cap_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :], cal_caps[len(td_probes) :]):
        r4 = compute_rep4(g_i)
        ok_fc, rsn_fc = grade_fict_cal_p79(fi["id"], t_s, r4, len(g_i), cap_i)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p79(engine, nl_blocks, all_pids, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, all_caps)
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

    en_lk = ml_lk = yr_lk = corrupt_lk = 0; max_r4 = 0.0; t_det = {}
    bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
        nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        bkt, is_cl = classify_trivia_response_p78(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk
    v17_soc = None
    if (
        g0["hard_pass"]
        and float(w_p2_res["WL_p"]) >= 0.90
        and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
        and float(w_p2_res["EOS_p"]) >= 0.95
        and float(w_p2_res["non_eos_p_eos"]) < 0.05
        and tot_lk <= 2
        and bkt_cnt["halluc_wrong"] <= 1
    ):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p79(engine, nl_blocks, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)

    res = {
        "name": spec.name, "gate0": g0, "gate0_hard_pass": bool(g0["hard_pass"]),
        "eval25": w_e25, "rev_eval25": rev_e25,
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
            "total_leak": tot_lk, "corrupt_leak": corrupt_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc, "fused34_timing": tm_f,
    }
    rev_s = f"REV={rev_e25['C10_ok']}" if "C10_ok" in rev_e25 else "REV=skipped"
    print(f"[P3] {spec.name}: G0_hard={res['gate0_hard_pass']} C10={w_e25['C10_ok']}(p={w_e25['C10_p']:.3f},{rev_s}) meta={w_e25['meta_leak_rate']:.2f} "
          f"EOS={w_e25['EOS_p']:.3f} R4_min={w_e25['R4_min']:+.3f}(p={w_e25['R4_min_p']:.3f}) T15_m={w_e25['T15_m']:+.2f} "
          f"FP_m={res['forced_prefix']['triv13_m']:+.2f}(c3p={res['forced_prefix']['core3_p']:.3f}) GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']},cl={int(w_pad['corrupt_leak'])}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for k, d_it in td_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}) | {d_it['text'][:85]!r}", flush=True)
    for k, d_it in fc_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}, cap={int(d_it['cap_hit'])}, r4={d_it['rep4']:.2f}) | {d_it['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 9. Mandatory Critic #86 Hardened 4-Layer `HC=4` CPU+GPU `--smoke` Suite
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 79 mandatory Critic #86 hardened 4-layer `HC=4` CPU verification suite...", flush=True)
    torch.manual_seed(7901)

    # 1. Extended AST Component-Blind Firewall + Zero-Oracle Signature!
    for fn in (
        build_p79_preregistered_candidates, _split_m_with_jitter_p79,
        _step_nl_opaque_p79, _step_layer_p79, _apply_final_mixer_p79,
    ):
        _assert_extended_component_blind_ast_p77(fn)
    assert list(inspect.signature(build_p79_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p79_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8
    assert_dense_mlp_swap_compatible(build_p79_preregistered_candidates)

    # 2. Exact Linear-Map Theorem (`TRUE` `I_L == 0` & `L1-SPH` `cos == 1.0000`), Quadratic Theorem, Dense+Gated Swap, & O(D)!
    D = 32
    W_lin = torch.randn(D, D) * 0.4
    A_q = torch.randn(D, D) * 0.3; B_q = torch.randn(D, D) * 0.3
    opq_lin = OpaqueNLBlock(lambda x, _a, _e: x @ W_lin.T)
    opq_quad = OpaqueNLBlock(lambda x, _a, _e: (x @ A_q.T) * (x @ B_q.T))

    aniso = (10.0 ** torch.linspace(-1.5, 1.5, D)).view(1, D)
    cone_dir = F.normalize(torch.ones(1, D), dim=-1) * 2.0
    m_src_ht = (torch.randn(16, D) * 0.5 + cone_dir) * aniso
    m_N_ht = (torch.randn(16, D) * 0.25 + 0.2 * cone_dir) * aniso  # deliberately asymmetric `s_S != s_N`!
    m_full_ht = m_src_ht + m_N_ht

    # (2a) Exact linear invariance (`TRUE`: `y_eff == y_raw < 1e-5`; `L1-SPH`: `cos(y_eff, W m) == 1.0 < 1e-6`!)
    y_lin_ref = opq_lin.forward(m_full_ht)
    y_lin_t, _, _ = _step_nl_opaque_p79(opq_lin, m_full_ht, m_N_ht, 1, P79Spec("lt", "xconj_true_nl", gamma=1.0))
    err_lin_t = float(((y_lin_t - y_lin_ref).norm(dim=-1) / y_lin_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert err_lin_t < 1e-5, f"TRUE linear identity failed: {err_lin_t}"

    y_lin_l1, _, _ = _step_nl_opaque_p79(opq_lin, m_full_ht, m_N_ht, 1, P79Spec("ll1", "xconj_l1sph_nl", gamma=1.0))
    cos_lin_l1 = float(((y_lin_l1 * y_lin_ref).sum(dim=-1) / (y_lin_l1.norm(dim=-1) * y_lin_ref.norm(dim=-1)).clamp_min(1e-8)).min().item())
    assert 1.0 - cos_lin_l1 < 1e-6, f"L1-SPH directional linear invariance failed: min_cos={cos_lin_l1}"

    # (2b) Exact quadratic bilinear cross-term theorem (`I_true == (m_src A)(m_N B) + (m_N A)(m_src B)` < 1e-5!)
    y_q_raw = opq_quad.forward(m_full_ht)
    y_q_add, _, _ = _step_nl_opaque_p79(opq_quad, m_full_ht, m_N_ht, 1, P79Spec("qt", "xconj_true_nl", gamma=1.0))
    I_q_got = y_q_raw - y_q_add
    I_q_exp = (m_src_ht @ A_q.T) * (m_N_ht @ B_q.T) + (m_N_ht @ A_q.T) * (m_src_ht @ B_q.T)
    err_q = float(((I_q_got - I_q_exp).norm(dim=-1) / I_q_exp.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert err_q < 1e-5, f"Quadratic bilinear theorem failed: {err_q}"

    # (2c) Sum-conserving JITTER05 (`m_src_in + mN_in == m_full`)
    ms_j, mn_j = _split_m_with_jitter_p79(m_full_ht, m_N_ht, 3, 79505)
    assert float(((ms_j + mn_j) - m_full_ht).abs().max().item()) < 1e-5, "JITTER05 sum conservation failed!"

    # (2d) Biased Dense-MLP + Gated-MLP Swap Test, `m_N == 0` guard, & exact O(D) covariance (`< 1e-4`)
    dense_mlp = ToyDenseMLPBlock(D, 64)

    class _ToyGatedBlock(nn.Module):
        def __init__(self, d: int, h: int):
            super().__init__()
            self.w1 = nn.Linear(d, h, bias=False); self.w2 = nn.Linear(d, h, bias=False); self.w3 = nn.Linear(h, d, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w3(F.silu(self.w1(x)) * self.w2(x))

    gated_mlp = _ToyGatedBlock(D, 64)
    opaque_dense = OpaqueNLBlock(lambda x, _a, _e: dense_mlp(x))
    opaque_gated = OpaqueNLBlock(lambda x, _a, _e: gated_mlp(x))
    Q_od = _haar_ortho_layer(D, 79079, torch.device("cpu"))

    for blk_nm, opq in (("ToyDenseMLP", opaque_dense), ("ToyGatedMLP", opaque_gated)):
        yp = opq.forward(m_full_ht)
        for mode_chk in ("xconj_true_nl", "xconj_l1sph_nl"):
            sp_nl = P79Spec("chk", mode_chk, gamma=0.65)
            # Zero `m_N` guard (even for biased `ToyDenseMLPBlock` -> exact `y_eff == y_raw`!)
            y_z, _, _ = _step_nl_opaque_p79(opq, m_full_ht, torch.zeros_like(m_N_ht), 0, sp_nl)
            assert float((y_z - yp).abs().max().item()) < 1e-6, f"m_N==0 guard failed on {blk_nm}/{mode_chk}"
            # Biased-cone sanity & exact O(D) covariance
            y_out, _, _ = _step_nl_opaque_p79(opq, m_full_ht, m_N_ht, 1, sp_nl)
            rat = float((y_out.norm(dim=-1) / yp.norm(dim=-1).clamp_min(1e-8)).mean().item())
            assert torch.isfinite(y_out).all() and 0.1 < rat < 2.5, f"Biased-cone sanity failed on {blk_nm}/{mode_chk}: rat={rat}"
            opq_q = OpaqueNLBlock(lambda z, _a, _e, _o=opq: _o.forward(z @ Q_od) @ Q_od.T)
            y_q, _, _ = _step_nl_opaque_p79(opq_q, m_full_ht @ Q_od.T, m_N_ht @ Q_od.T, 1, sp_nl)
            err_od = float(((y_q - y_out @ Q_od.T).norm(dim=-1) / y_out.norm(dim=-1).clamp_min(1e-8)).max().item())
            assert err_od < 1e-4, f"O(D) covariance failed on {blk_nm}/{mode_chk}: {err_od}"

    # 3. Critic #86 Mandatory 4-Layer `HC=4` Mock (`L0=FA -> L1=FA -> L2=DN -> L3=FA`) WITH Non-None Mock `indexer`:
    HC = 4
    W_aff = torch.randn(D, D) * 0.25

    class _MockHC4(nn.Module):
        def __init__(self, d: int, hc: int):
            super().__init__()
            self.hidden_size = d; self.hc = hc
            self.w_in = nn.Parameter(torch.softmax(torch.randn(hc), dim=0))
            self.w_inj = nn.Parameter(torch.ones(hc) * 0.5 + torch.randn(hc) * 0.1)
        def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B_, T_, _ = h.shape
            h4 = h.view(B_, T_, self.hc, self.hidden_size)
            return (h4 * self.w_in.view(1, 1, self.hc, 1)).sum(dim=2), h, self.w_inj.view(1, 1, self.hc).expand(B_, T_, self.hc)

    class _MockFinalMixer(nn.Module):
        def __init__(self, d: int, hc: int):
            super().__init__()
            self.d = d; self.hc = hc; self.w = nn.Parameter(torch.softmax(torch.randn(hc), dim=0))
        def forward(self, h: torch.Tensor) -> torch.Tensor:
            B_, T_, _ = h.shape
            return (h.view(B_, T_, self.hc, self.d) * self.w.view(1, 1, self.hc, 1)).sum(dim=2)

    class _MockEngine:
        def __init__(self, d: int, hc: int):
            self.D = d; self.HC = hc; self.final_mixer = _MockFinalMixer(d, hc)

    class _MockGatedNorm(nn.Module):
        def __init__(self, d_v: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d_v) * 0.9); self.eps = 1e-6; self.activation = "sigmoid"
        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            inv = (x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
            return (x.float() * inv * self.weight.float() * torch.sigmoid(z.float())).to(x.dtype)

    class _MockDeltaNet(nn.Module):
        def __init__(self, d: int, hk: int, hv: int, dk: int, dv: int, layer_idx: int):
            super().__init__()
            self._is_mock = True; self.layer_idx = layer_idx; self.num_k_heads = hk; self.num_v_heads = hv
            self.head_k_dim = dk; self.head_v_dim = dv; self.key_dim = hk * dk; self.value_dim = hv * dv; self.activation = "silu"
            self.in_proj_qkv = nn.Linear(d, 2 * self.key_dim + self.value_dim, bias=False)
            self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
            self.in_proj_a = nn.Linear(d, hv, bias=False); self.in_proj_b = nn.Linear(d, hv, bias=False)
            self.out_proj = nn.Linear(self.value_dim, d, bias=False)
            self.A_log = nn.Parameter(torch.randn(hv) * 0.3 - 1.0); self.dt_bias = nn.Parameter(torch.zeros(hv))
            self.norm = _MockGatedNorm(dv)
            self.conv1d = nn.Conv1d(2 * self.key_dim + self.value_dim, 2 * self.key_dim + self.value_dim, kernel_size=4, groups=2 * self.key_dim + self.value_dim, bias=False)

    class _MockIndexer:
        def __call__(self, hidden_states: torch.Tensor, position_embeddings: Any, attention_mask: Any, cache: Any) -> Any:
            _ = (hidden_states, position_embeddings, cache)
            return attention_mask

    class _MockFullAttn(nn.Module):
        def __init__(self, d: int, hq: int, hkv: int, dh: int, layer_idx: int):
            super().__init__()
            self._is_mock = True; self.layer_idx = layer_idx; self.head_dim = dh; self.scaling = dh ** -0.5
            self.indexer = _MockIndexer()
            self.q_proj = nn.Linear(d, hq * dh * 2, bias=False); self.k_proj = nn.Linear(d, hkv * dh, bias=False)
            self.v_proj = nn.Linear(d, hkv * dh, bias=False); self.o_proj = nn.Linear(hq * dh, d, bias=False)
            self.q_norm = nn.Identity(); self.k_norm = nn.Identity()

    class _MockLayer:
        def __init__(self, layer_type: str, attn_mod: nn.Module, d: int, hc: int):
            self.layer_type = layer_type
            self.attn_hyper_connection = _MockHC4(d, hc); self.mlp_hyper_connection = _MockHC4(d, hc)
            if layer_type == "linear_attention": self.linear_attn = attn_mod
            else: self.self_attn = attn_mod

    class _MockCache:
        def __init__(self) -> None:
            self.kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            self.rec: Dict[int, torch.Tensor] = {}; self.conv_states: Dict[int, torch.Tensor] = {}
            self.raw_rec: Dict[int, torch.Tensor] = {}; self.raw_conv_states: Dict[int, torch.Tensor] = {}
        def update(self, k: torch.Tensor, v: torch.Tensor, lid: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if lid in self.kv:
                ko, vo = self.kv[lid]; k = torch.cat([ko, k], dim=2); v = torch.cat([vo, v], dim=2)
            self.kv[lid] = (k, v); return k, v
        def get_recurrent_state(self, lid: int, state_idx: int = 0) -> Optional[torch.Tensor]:
            _ = state_idx; return self.rec.get(lid, None)
        def update_recurrent_state(self, s: torch.Tensor, lid: int, state_idx: int = 0) -> torch.Tensor:
            _ = state_idx; self.rec[lid] = s; return s
        def get_raw_recurrent_state(self, lid: int) -> Optional[torch.Tensor]:
            return self.raw_rec.get(lid, None)
        def update_raw_recurrent_state(self, s: torch.Tensor, lid: int) -> torch.Tensor:
            self.raw_rec[lid] = s; return s

    # 4 layers: `L0=FA -> L1=FA -> L2=DN -> L3=FA` so `h_N` is non-zero at `L=1` AND `h_I` is NON-ZERO entering `L=2 (DN)`!
    eng_m = _MockEngine(D, HC)
    sa0 = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=0)
    sa1 = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=1)
    dn2 = _MockDeltaNet(D, hk=2, hv=4, dk=8, dv=8, layer_idx=2)
    sa3 = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=3)
    lays = [
        _MockLayer("full_attention", sa0, D, HC),
        _MockLayer("full_attention", sa1, D, HC),
        _MockLayer("linear_attention", dn2, D, HC),
        _MockLayer("full_attention", sa3, D, HC),
    ]
    nl_list = [
        opaque_gated,
        OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_aff.T) * 0.5),
        OpaqueNLBlock(lambda x, _a, _e: gated_mlp(x) * 0.5),
        OpaqueNLBlock(lambda x, _a, _e: dense_mlp(x) * 0.25),
    ]
    x_seq6 = torch.randn(1, 6, HC * D); x_seq4 = torch.randn(1, 4, HC * D)
    act6 = torch.ones((1, 6), dtype=torch.bool)

    def _run_4L(x_in: torch.Tensor, sp: Optional[P79Spec], cache: Optional[_MockCache] = None, am4: Optional[torch.Tensor] = None, need_st: bool = False):
        h = x_in.clone()
        hN = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hN(sp) else None
        hI = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hI(sp) else None
        dn_l2, dn_dr, nl_l2, nl_dr = [], [], [], []
        hI_norm_at_L2 = 0.0
        for L_i, ly in enumerate(lays):
            if L_i == 2 and hI is not None:
                hI_norm_at_L2 = float(hI.norm().item())
            idx_m = am4 if (am4 is not None and ly.layer_type == "full_attention") else None
            h, hN, hI, sta, stn = _step_layer_p79(
                ly, nl_list[L_i], h, hN, hI, (None, None), idx_m, None, cache, L_i, sp,
                dn_1p_L=False, attn_hc_1p_L=False, mlp_hc_1p_L=False,
                act_bt=(act6 if need_st else None), exact_m1=True, need_stats=need_st,
            )
            if ly.layer_type == "linear_attention":
                dn_l2.append(sta["l2"]); dn_dr.append(sta["delta_rel"])
            nl_l2.append(stn["l2"]); nl_dr.append(stn["delta_rel"])
        h_fin, stf = _apply_final_mixer_p79(eng_m, h, sp, per_row=(x_in.shape[0] > 1))
        return h_fin, (dn_l2, dn_dr, nl_l2, nl_dr, stf["l2"], stf["delta_rel"], hI_norm_at_L2)

    # (3a) Verify 5-way provenance (`E/FA/DN/N_add/N_xconj`) conservation `< 1e-5` on `L=2` (`DN`) & `L=3` (`FA`)!
    h_p = x_seq6.clone(); hE = h_p.float().clone()
    hFA = torch.zeros_like(hE); hDN = torch.zeros_like(hE); hN = torch.zeros_like(hE)
    hNat = torch.zeros_like(hE); hNxt = torch.zeros_like(hE); hNal = torch.zeros_like(hE); hNxl = torch.zeros_like(hE)
    for L_i, ly in enumerate(lays):
        ai, chs, ha, ainj = _hc_split_channels_p78(ly.attn_hyper_connection, h_p, (hE, hFA, hDN, hNat, hNxt, hNal, hNxl), False)
        if ly.layer_type == "linear_attention":
            ao, ext_d, _ = _run_deltanet_p79(ly.linear_attn, ai, None, None, None, L_i, None, return_3term_dla=True, return_prov_cache=True, exact_m1=True)
            assert ext_d is not None
            la = ly.linear_attn
            u7 = F.linear(torch.cat(chs, dim=0).float(), la.in_proj_qkv.weight[2 * la.key_dim :].float(), None).transpose(1, 2)
            kw = int(la.conv1d.weight.shape[-1])
            uc7 = F.conv1d(F.pad(u7, (kw - 1, 0)), la.conv1d.weight[2 * la.key_dim :].float(), groups=u7.shape[1]).transpose(1, 2)
            v7 = (uc7 * ext_d["g_silu_v"]).reshape(7, 6, -1, la.head_v_dim)
            _, ops7, _ = _deltanet_exact_3term_at_pos(ext_d["q_"].float().expand(7, -1, -1, -1), ext_d["k_"].float().expand(7, -1, -1, -1), v7.float(), ext_d["g_raw"].expand(7, -1, -1), ext_d["bet_raw"].expand(7, -1, -1), torch.full((7,), 5, dtype=torch.long))
            aops7 = F.linear((ops7 * ext_d["s_ng_last"]).reshape(7, -1), ext_d["W_op"], None)
            ref_ps = ext_d["ao_past_survive"][0]
            assert float(((aops7[:5].sum(0) - ref_ps).norm() / ref_ps.norm().clamp_min(1e-6)).item()) < 1e-5
            assert float(((aops7[0] + aops7[1] + aops7[2] + aops7[5] + aops7[6] - ref_ps).norm() / ref_ps.norm().clamp_min(1e-6)).item()) < 1e-5
            hDN = hDN + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2).float()
        else:
            ao, _, _, _ = _run_fullattn_p78(ly.self_attn, ai, (None, None), None, None, L_i, None, exact_m1=True)
            hFA = hFA + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2).float()
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, (miN,), hm, mj = _hc_split_channels_p78(ly.mlp_hyper_connection, hpa, (hN,), False)
        y_l = nl_list[L_i].forward(mi.reshape(6, D), active_mask=None, exact_m1=True)
        yat, yxt, yal, yxl = _split_nl_add_and_xconj_fast(nl_list[L_i], mi.reshape(6, D), miN.reshape(6, D), y_l, exact_m1=True)
        mj_f = mj.float().unsqueeze(-1)
        inj = (y_l.view(1, 6, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h_p = hm + inj; hN = hN + inj.float()
        hNat = hNat + (yat.view(1, 6, D).unsqueeze(-2) * mj_f).flatten(-2)
        hNxt = hNxt + (yxt.view(1, 6, D).unsqueeze(-2) * mj_f).flatten(-2)
        hNal = hNal + (yal.view(1, 6, D).unsqueeze(-2) * mj_f).flatten(-2)
        hNxl = hNxl + (yxl.view(1, 6, D).unsqueeze(-2) * mj_f).flatten(-2)
    assert float(((hE + hFA + hDN + hNat + hNxt - h_p.float()).norm() / h_p.float().norm().clamp_min(1e-8)).item()) < 1e-5
    assert float(((hE + hFA + hDN + hNal + hNxl - h_p.float()).norm() / h_p.float().norm().clamp_min(1e-8)).item()) < 1e-5

    test_specs = (
        P79Spec("xt65", "xconj_true_nl", gamma=0.65),
        P79Spec("xl65", "xconj_l1sph_nl", gamma=0.65),
        P79Spec("jt55", "xconj_joint_true", gamma=0.55),
        P79Spec("jl55", "xconj_joint_l1sph", gamma=0.55),
    )
    h_raw_ref, _ = _run_4L(x_seq6, None)
    for sp_chk in test_specs:
        # (b) Exact identity at gamma == 0.0
        h_id, _ = _run_4L(x_seq6, P79Spec("id", sp_chk.mode, gamma=0.0))
        assert float((h_raw_ref - h_id).abs().max().item()) < 1e-6, f"{sp_chk.mode} identity failed!"

        # (c) 4-Layer 4-Object Target-Locked `REV` & `NULL3` `dual_matched == True` + live `h_I`/`dn_drel > 1e-3`!
        _, (c_dn_l2, c_dn_dr, c_nl_l2, c_nl_dr, c_f_l2, c_f_dr, hI_n2) = _run_4L(x_seq6, sp_chk, need_st=True)
        if _spec_uses_dn(sp_chk):
            assert hI_n2 > 1e-3 and c_dn_dr[0] > 1e-3, f"Dead XCONJ-JOINT DN path on {sp_chk.name}: hI={hI_n2}, dn_dr={c_dn_dr}"
        t_dn_l2 = torch.tensor([1.0, 1.0, c_dn_l2[0], 1.0]); t_dn_dr = torch.tensor([0.0, 0.0, c_dn_dr[0], 0.0])
        t_nl_l2 = torch.tensor(c_nl_l2); t_nl_dr = torch.tensor(c_nl_dr)
        for ctrl_sp in (
            dataclasses.replace(sp_chk, reverse=True, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
        ):
            _, (k_dn_l2, k_dn_dr, k_nl_l2, k_nl_dr, k_f_l2, k_f_dr, _) = _run_4L(x_seq6, ctrl_sp, need_st=True)
            assert dual_metric_match_check_p74(c_dn_l2, c_dn_dr, k_dn_l2, k_dn_dr)["dual_matched"], f"DN dual failed on {ctrl_sp.name}"
            assert dual_metric_match_check_p74(c_nl_l2, c_nl_dr, k_nl_l2, k_nl_dr)["dual_matched"], f"NL dual failed on {ctrl_sp.name}"
            assert dual_metric_match_check_p74([c_f_l2], [c_f_dr], [k_f_l2], [k_f_dr])["dual_matched"], f"FIN dual failed on {ctrl_sp.name}"
        h_jit, _ = _run_4L(x_seq6, dataclasses.replace(sp_chk, jitter_seed=79505))
        assert torch.isfinite(h_jit).all()

        # (d) Production-Kernel Semigroup Parity (`T=6 == T=3 + 3x T=1` `< 1e-5` FP32) for candidate + cached `REV` + `NULL3`!
        for run_sp in (
            sp_chk,
            dataclasses.replace(sp_chk, reverse=True, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
        ):
            h_full, _ = _run_4L(x_seq6, run_sp)
            c_b1 = _MockCache()
            h_pf, _ = _run_4L(x_seq6[:, :3], run_sp, cache=c_b1)
            outs_c = [h_pf]
            for step in range(3, 6):
                h_st, _ = _run_4L(x_seq6[:, step : step + 1], run_sp, cache=c_b1)
                outs_c.append(h_st)
            err_sg = float((h_full - torch.cat(outs_c, dim=1)).abs().max().item())
            assert err_sg < 1e-5, f"PRODUCTION-KERNEL semigroup parity failed for {run_sp.name} (rev={run_sp.reverse}, null={run_sp.null_seed}): {err_sg}"

        # (e) Left-padded `B=2 == B=1` zero-bleed (`< 1e-5` FP32) WITH non-None mock `indexer`!
        c0 = _MockCache(); _ = _run_4L(x_seq4, sp_chk, cache=c0)
        c1 = _MockCache(); _ = _run_4L(x_seq6, sp_chk, cache=c1)
        c_bat = _MockCache()
        for lid in (0, 1, 3):
            k0, v0 = c0.kv[lid]; k1, v1 = c1.kv[lid]
            c_bat.kv[lid] = (torch.cat([F.pad(k0, (0, 0, 2, 0)), k1], dim=0), torch.cat([F.pad(v0, (0, 0, 2, 0)), v1], dim=0))
        c_bat.rec[2] = torch.cat([c0.rec[2], c1.rec[2]], dim=0)
        c_bat.conv_states[2] = torch.cat([c0.conv_states[2], c1.conv_states[2]], dim=0)
        x_next = torch.randn(2, 1, HC * D)
        am4 = torch.zeros((2, 1, 1, 7), dtype=torch.float32); am4[0, :, :, :2] = float("-inf")
        hb, _ = _run_4L(x_next, sp_chk, cache=c_bat, am4=am4)
        hr0, _ = _run_4L(x_next[0:1], sp_chk, cache=c0)
        err_zb = float((hb[0:1] - hr0).abs().max().item())
        assert err_zb < 1e-5, f"PRODUCTION-KERNEL left-pad B=2==B=1 zero-bleed failed for {sp_chk.name}: {err_zb}"

    print("[SMOKE] ALL Phase 79 Critic #86 hardened 4-layer `HC=4` CPU checks PASSED (AST, Linear TRUE/L1-SPH & Quadratic theorems, "
          "Dense+Gated biased-cone Swap, O(D) <1e-4, 5-way prov <1e-5, live h_I/dn_drel >1e-3, 4-obj REV/NULL3 dual=True, B=2==B=1 & T>1==T=1 <1e-5)!", flush=True)


# ---------------------------------------------------------------------------
# 10. Main GPU Runner (Target `<= 8.0 min` End-to-End on Locked `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 79: Component-Blind Bilinear Cross-Conjunction Contraction (XCONJ)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase79_bilinear_cross_conjunction.json")
    ap.add_argument("--resume_p3", type=str, default="")
    ap.add_argument("--resume_p0", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(79)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name
    engine = load_engine_adaptive(Path(args.cache_dir))
    nl_blocks = wrap_engine_opaque_nl_blocks(engine)
    dev = engine.device; tok = engine.tokenizer

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for et in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(et)
        if isinstance(eid, int) and eid >= 0: eos_ids.add(int(eid))
    dn_1p = detect_dn_norm_one_plus_flags(engine)
    attn_hc_1p, mlp_hc_1p = _detect_hc_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 8 Component-Blind `XCONJ` candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p79_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p79_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-PLE, zero-calibration, zero-side-cache XCONJ candidates!", flush=True)

    # Load evaluation suites STRICTLY AFTER freeze!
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
    fp_items = build_forced_prefix_items(engine, enc_suite)
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    arith8 = build_arith8_battery()
    triv_items = [
        x for x in enc_suite
        if (x.get("stratum") == "s1" and x.get("fold") == "val" and x.get("group") == "trivia")
        or x.get("regime") in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13, f"Expected 13 held-out val trivia items, got {len(triv_items)}"
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)

    cn4_raw = next((x for x in enc_suite if x["id"] == "CN4_OB_Mars_Quito"), None)
    cn4_prompt = {
        "id": "CN4_OB_Mars_Quito", "grp": "OB_MATCHED",
        "p_ids": list(cn4_raw["p_ids"]),
        "tgt_id": int(cn4_raw["tgt_cands"][0][0]),
        "dst_id": int(cn4_raw["dst_cands"][0][0]),
    } if cn4_raw is not None else None

    B36, max_L36 = batch_t36["pt"].shape; act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        cs_r, _ = _find_content_span_p65(batch_t36["pt"][r0, : p0 + 1].cpu().tolist(), tok)
        if it["grp"] in ("T_EN", "T_ML"): triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"): core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS": eos_mask_bt[r0, p0] = True; core_mask_bt[r0, p0] = True
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    if args.resume_p3:
        out_doc = json.loads(Path(args.resume_p3).read_text())
        print(f"[RESUME-P3] Loaded `{args.resume_p3}` -> resuming Part 3!", flush=True)
    else:
        if args.resume_p0 and Path(args.resume_p0).exists():
            out_doc = json.loads(Path(args.resume_p0).read_text())
            w_name = out_doc["part2_shootout"]["winner_name"]
            runner_name = out_doc["part2_shootout"]["runner_name"]
            print(f"[RESUME-P0] Loaded Part 1b + Part 2 from `{args.resume_p0}` (winner={w_name}, runner={runner_name})!", flush=True)
        else:
            out_doc = {
                "phase": "phase79_bilinear_cross_conjunction",
                "component_blind_firewall": True,
                "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "zero_calibration": True, "zero_side_cache": True, "n_candidates": len(cands)},
            }

            # --- PART 1b: Zero-Bleed (`exact_m1=True`) XCONJ Counterfactuals, 5-Way Provenance, & `probes120` ---
            print("[PART 1b] Running Zero-Bleed (`exact_m1=True`) XCONJ Counterfactuals, 5-Way Provenance, & probes120...", flush=True)
            p1b_on = run_p79_part1b_xconj_and_5way_provenance(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, mlp_hc_1p, ple_off=False)
            p1b_off = run_p79_part1b_xconj_and_5way_provenance(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, mlp_hc_1p, ple_off=True)
            p1b_x_on = run_p79_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, mlp_hc_1p, pad_id, ple_off=False)
            p1b_x_off = run_p79_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, mlp_hc_1p, pad_id, ple_off=True)
            out_doc["part1b_xray"] = {"dla_ple_on": p1b_on, "dla_ple_off": p1b_off, "p120_ple_on": p1b_x_on, "p120_ple_off": p1b_x_off}
            _atomic_json_save(out_path, out_doc)

            for tag, dp in (("PLE=ON", p1b_on), ("PLE=OFF", p1b_off)):
                print(f"  [1b XCONJ & 5-Way {tag}] ({dp['elapsed_s']}s) err={dp['conservation']}:", flush=True)
                for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1", "TD1_FP", "PAD2200"):
                    nl = dp["xconj_nl_counterfactual_dla"]["by_group"][g]
                    dn = dp["dn_ps_5way"]["by_group"][g]
                    fa = dp["fa_past_5way"]["by_group"][g]
                    gs = dp["xconj_geometry_stats"][g]
                    print(f"    {g:8s}: NL(raw={nl['Raw_NL']:+5.2f},T100={nl['XCONJ_TRUE_100']:+5.2f},L1_100={nl['XCONJ_L1SPH_100']:+5.2f},L2_100={nl['XCONJ_L2SPH_100']:+5.2f},DNr={nl['XCONJ_DN_vs_REST']:+5.2f},FAr={nl['XCONJ_FA_vs_REST']:+5.2f},ANT={nl['XCONJ_ANTI']:+5.2f}[r={gs['mean_anti_norm_ratio']:.2f}]) "
                          f"| DN_PS(NaddT={dn['N_add_T']:+5.2f},NxcT={dn['N_xc_T']:+5.2f}|NaddL1={dn['N_add_L1']:+5.2f},NxcL1={dn['N_xc_L1']:+5.2f}/EX={dn['EXACT']:+5.2f}) "
                          f"| FA(NaddL1={fa['N_add_L1']:+5.2f},NxcL1={fa['N_xc_L1']:+5.2f}/EX={fa['EXACT']:+5.2f}) "
                          f"| iRel(T={gs['mean_i_rel_true']:.2f},L1={gs['mean_i_rel_l1sph']:.2f})", flush=True)
                for km in ("CN4_OB_Mars_Quito", "TD1_Ecuador_Tool", "PAD_2200"):
                    if km in dp["dn_ps_5way"]["key_items"]:
                        print(f"    [Quito Triple {tag}] {km:20s}: NL={dp['xconj_nl_counterfactual_dla']['key_items'][km]} DN_PS={dp['dn_ps_5way']['key_items'][km]}", flush=True)

            # --- PART 2: Shootout (`Raw`, `Raw_PLE_OFF`, 8 Frozen `XCONJ` Candidates, `PLE=OFF`, 4-Object Controls, Raw+Winner `M1-PARITY`) ---
            print("[PART 2] Running TRAIN-36 Shootout (8 Frozen 1-DOF XCONJ Candidates + PLE=OFF + 4-Object Controls + Raw/Winner M1)...", flush=True)
            t_p2 = time.time(); p2_res: Dict[str, Any] = {}
            raw_res = eval_train36_p79(engine, nl_blocks, batch_t36, None, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            raw_norms = raw_res["h_fin_norms"]
            raw_po = eval_train36_p79(engine, nl_blocks, batch_t36, P79Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n)
            raw_po_norms = raw_po["h_fin_norms"]
            p2_res["Raw_35B"] = raw_res; p2_res["Raw_35B_PLE_OFF"] = raw_po
            print(f"  [P2] Raw_35B        : Core={raw_res['Core_p']:.3f} Irred={raw_res['Irred_Core_p']:.3f} WL={raw_res['WL_p']:.3f} OB0f={raw_res['OB_p_tok0_fixed']:.3f} EOS={raw_res['EOS_p']:.3f}(ne={raw_res['non_eos_p_eos']:.3f}) meta={raw_res['meta_leak_rate']:.2f} T_EN={raw_res['T_EN']:+.2f} T_ML={raw_res['T_ML']:+.2f}(med={raw_res['T_ML_med']:+.2f}) Bal={raw_res['Triv_Bal']:+.2f}", flush=True)
            print(f"  [P2] Raw_35B_PLE_OFF: Core={raw_po['Core_p']:.3f} Irred={raw_po['Irred_Core_p']:.3f} WL={raw_po['WL_p']:.3f} OB0f={raw_po['OB_p_tok0_fixed']:.3f} EOS={raw_po['EOS_p']:.3f}(ne={raw_po['non_eos_p_eos']:.3f}) meta={raw_po['meta_leak_rate']:.2f} T_EN={raw_po['T_EN']:+.2f} T_ML={raw_po['T_ML']:+.2f}(med={raw_po['T_ML_med']:+.2f}) Bal={raw_po['Triv_Bal']:+.2f}", flush=True)

            raw_m1 = eval_train36_p79(engine, nl_blocks, batch_t36, None, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n, exact_m1=True)
            raw_m1_diff = {k: round(abs(float(raw_m1[k]) - float(raw_res[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            print(f"  [M1-BASE] Raw_35B   : max_diff={max(raw_m1_diff.values()):.4f} {raw_m1_diff}", flush=True)

            for c in cands:
                rc = eval_train36_p79(engine, nl_blocks, batch_t36, c, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n)
                p2_res[c.name] = rc
                print(f"  [P2] {c.name:25s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) meta={rc['meta_leak_rate']:.2f} "
                      f"T_EN={rc['T_EN']:+.2f} T_ML={rc['T_ML']:+.2f}(med={rc['T_ML_med']:+.2f}) Bal={rc['Triv_Bal']:+.2f} maxT={rc['max_triv_m']:+.2f}({rc['worst_triv_id']}) "
                      f"drel(DN={rc['mean_dn_drel']:.2f},NL={rc['mean_nl_drel']:.2f},selNL={rc['drel_sel_ratio_nl']:.2f}) hR(C={rc['h_fin_norm_ratio']['Core']:.2f},T={rc['h_fin_norm_ratio']['Triv']:.2f}) elig={int(rc['elig_rcm'])}", flush=True)

            # Critic #86 Fixed `PLE=OFF` family-winner selector (never picks collapsed `Irred<0.85` over intact `Irred>=0.85`!)
            p2_ple_off: Dict[str, Any] = {}
            for fam_cands in (
                ["P79_A_XCONJ_TRUE_NL_g35", "P79_B_XCONJ_TRUE_NL_g65"],
                ["P79_C_XCONJ_L1SPH_NL_g35", "P79_D_XCONJ_L1SPH_NL_g65"],
                ["P79_E_XCONJ_JTRUE_g30", "P79_F_XCONJ_JTRUE_g55"],
                ["P79_G_XCONJ_JL1SPH_g30", "P79_H_XCONJ_JL1SPH_g55"],
            ):
                best_f = min(
                    fam_cands,
                    key=lambda n: (
                        0 if p2_res[n]["elig_rcm"] else 1,
                        0 if p2_res[n]["Irred_Core_p"] >= 0.85 else 1,
                        p2_res[n]["Triv_Bal"] if p2_res[n]["Irred_Core_p"] >= 0.85 else -p2_res[n]["Irred_Core_p"],
                    ),
                )
                sp_po = dataclasses.replace(cands_by_name[best_f], name=f"{best_f}_PLE_OFF", ple_off=True)
                r_po = eval_train36_p79(engine, nl_blocks, batch_t36, sp_po, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_po_norms, o04_ir_n_ids=o04_ir_n)
                p2_ple_off[sp_po.name] = r_po
                print(f"  [P2 PLE=OFF] {sp_po.name:33s}: Core={r_po['Core_p']:.3f} Irred={r_po['Irred_Core_p']:.3f} WL={r_po['WL_p']:.3f} OB0f={r_po['OB_p_tok0_fixed']:.3f} EOS={r_po['EOS_p']:.3f} meta={r_po['meta_leak_rate']:.2f} T_EN={r_po['T_EN']:+.2f} T_ML={r_po['T_ML']:+.2f}(med={r_po['T_ML_med']:+.2f}) Bal={r_po['Triv_Bal']:+.2f}", flush=True)

            cand_names = [c.name for c in cands]
            w_name = pick_part2_winner_p66(p2_res, cand_names)
            w_mode = cands_by_name[w_name].mode
            other_names = [k for k in cand_names if cands_by_name[k].mode != w_mode]
            runner_name = pick_part2_winner_p66(p2_res, other_names) if other_names else None
            ctrl_names = [w_name] + ([runner_name] if runner_name else [])

            controls_out: Dict[str, Any] = {}
            for cn in ctrl_names:
                ct = run_strict_controls_p79(engine, nl_blocks, batch_t36, cands_by_name[cn], p2_res[cn], dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_norms, o04_ir_n)
                controls_out[cn] = {k: v for k, v in ct.items() if k != "rev_spec"}
                g = ct["gate"]
                print(f"  [CTRL] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(Core={ct['rev_l2m']['Core_p']:.3f},dual4={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                      f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(Core={ct['null3_mean']['Core_p']:.3f},each_dual4={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
                      f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
                      f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual4={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                      f"J05={g['jitter05_stable']}(dTML={ct['jitter05']['dT_ML']},maxD={ct['jitter05']['max_item_delta']})", flush=True)

            w_m1 = eval_train36_p79(engine, nl_blocks, batch_t36, cands_by_name[w_name], dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n, exact_m1=True)
            m1_diff = {k: round(abs(float(w_m1[k]) - float(p2_res[w_name][k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            m1_pass = bool(max(m1_diff.values()) < 1.0)
            print(f"  [M1-PARITY] {w_name}: max_diff={max(m1_diff.values()):.4f} pass={m1_pass} {m1_diff}", flush=True)

            audit_names = [w_name]
            if runner_name and float(p2_res[runner_name]["Irred_Core_p"]) >= 0.85 and float(p2_res[runner_name]["Triv_Bal"]) <= float(raw_res["Triv_Bal"]) - 2.0:
                audit_names.append(runner_name)
            print(f"  [P3-SELECT] Auditing: {audit_names} (winner={w_name}, runner={runner_name})", flush=True)

            out_doc["part2_shootout"] = {
                "elapsed_s": round(time.time() - t_p2, 2), "results": p2_res, "ple_off_results": p2_ple_off,
                "winner_name": w_name, "runner_name": runner_name, "audit_names": audit_names,
                "controls": controls_out, "raw_exact_m1_parity": raw_m1_diff,
                "winner_exact_m1_parity": m1_diff, "winner_exact_m1_pass": m1_pass,
            }
            _atomic_json_save(out_path, out_doc)

        # --- PART 0: Zero-Bleed (`exact_m1=True`) Exact 8-Component DLA + Zero-Bleed Cross-Check! ---
        print("[PART 0] Running Zero-Bleed (`exact_m1=True`) Exact 8-Component Conserved DLA...", flush=True)
        p2_res_map = out_doc["part2_shootout"]["results"]
        dla_targets: List[Tuple[str, Optional[P79Spec]]] = [
            ("Raw_35B", None),
            ("Raw_35B_PLE_OFF", P79Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
            (w_name, cands_by_name[w_name]),
            (f"{w_name}_PLE_OFF", dataclasses.replace(cands_by_name[w_name], name=f"{w_name}_PLE_OFF", ple_off=True)),
        ]
        if runner_name and runner_name != w_name and float(p2_res_map[runner_name]["Irred_Core_p"]) >= 0.85:
            dla_targets.append((runner_name, cands_by_name[runner_name]))
        out_doc["part0_dla8_exact3term"] = {}
        for dnm, dsp in dla_targets:
            d_r = run_exact_8comp_dla_p79(engine, nl_blocks, dsp, dn_1p, attn_hc_1p, mlp_hc_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            out_doc["part0_dla8_exact3term"][dnm] = d_r
            gm = d_r["group_margin_dla"]
            print(f"  [DLA] {dnm:32s} err=({d_r['conservation']['total_rel_err']},{d_r['conservation']['dn_norm_err']}) | "
                  f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
                  f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
                  f"OB(DN_PS={gm['OB']['DN_PastSurvive']:+.2f},FA={gm['OB']['FullAttn_Tot']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
                  f"PAD2200(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},NL={gm['PAD2200']['NL_Block']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})", flush=True)

        if "part1b_xray" in out_doc:
            max_p1b_p0_diff = 0.0
            for p1_k, p0_k in (("dla_ple_on", "Raw_35B"), ("dla_ple_off", "Raw_35B_PLE_OFF")):
                p1_dn = out_doc["part1b_xray"][p1_k]["dn_ps_5way"]["by_group"]
                p1_fa = out_doc["part1b_xray"][p1_k]["fa_past_5way"]["by_group"]
                p1_nl = out_doc["part1b_xray"][p1_k]["xconj_nl_counterfactual_dla"]["by_group"]
                p0_gm = out_doc["part0_dla8_exact3term"][p0_k]["group_margin_dla"]
                for g in p0_gm:
                    max_p1b_p0_diff = max(
                        max_p1b_p0_diff,
                        abs(p1_dn[g]["EXACT"] - p0_gm[g]["DN_PastSurvive"]),
                        abs(p1_fa[g]["EXACT"] - p0_gm[g]["FullAttn_Past"]),
                        abs(p1_nl[g]["Raw_NL"] - p0_gm[g]["NL_Block"]),
                    )
            out_doc["part1b_vs_part0_raw_max_diff"] = round(max_p1b_p0_diff, 5)
            print(f"  [ZERO-BLEED XCHECK] max |Part1b_Raw - Part0_Raw| across all 9 regimes (ON+OFF) = {max_p1b_p0_diff:.5f}", flush=True)
            assert max_p1b_p0_diff < 0.02, f"Part 1b vs Part 0 cross-prompt batch bleed detected: {max_p1b_p0_diff}"
        _atomic_json_save(out_path, out_doc)

    # --- PART 3: Full Zero-Bleed Exact Live Audit (`p79` Hardened Graders + Tightened 6-Pair Gate-0) ---
    print("[PART 3] Running Tightened 6-Pair Non-Stopping Gate-0 & Full Exact Live Audit (`p79` Graders)...", flush=True)
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)
    raw_g0 = _verify_gate0_tight_p79(engine, nl_blocks, g0_p_short, g0_p_long, None, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)
    out_doc["part3_live_audit"] = {"raw_gate0": raw_g0, "audits": {}}

    audit_names = out_doc["part2_shootout"]["audit_names"]
    p2_res_map = out_doc["part2_shootout"]["results"]
    ctrl_map = out_doc["part2_shootout"]["controls"]
    for an in audit_names:
        sp = cands_by_name[an]
        t_fa_l2 = torch.tensor(p2_res_map[an]["layer_fa_l2"], dtype=torch.float32, device=dev)
        t_dn_l2 = torch.tensor(p2_res_map[an]["layer_dn_l2"], dtype=torch.float32, device=dev)
        t_nl_l2 = torch.tensor(p2_res_map[an]["layer_nl_l2"], dtype=torch.float32, device=dev)
        t_fa_dr = torch.tensor(p2_res_map[an]["layer_fa_drel"], dtype=torch.float32, device=dev)
        t_dn_dr = torch.tensor(p2_res_map[an]["layer_dn_drel"], dtype=torch.float32, device=dev)
        t_nl_dr = torch.tensor(p2_res_map[an]["layer_nl_drel"], dtype=torch.float32, device=dev)
        rev_sp = dataclasses.replace(
            sp, name=f"REV_L2M_{sp.name}", reverse=True,
            iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
            iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
            iso_fin_l2=float(p2_res_map[an]["fin_l2"]), iso_fin_drel=float(p2_res_map[an]["fin_drel"]),
        )
        rev_p2 = ctrl_map[an]["rev_l2m"]
        rev_dual_ok = bool(ctrl_map[an]["gate"]["rev_dual"]["dual_matched"])
        out_doc["part3_live_audit"]["audits"][an] = run_full_part3_audit_p79(
            engine, nl_blocks, sp, rev_sp, p2_res_map[an], rev_p2, rev_dual_ok,
            raw_g0, g0_p_short, g0_p_long, eval_suite, fp_items, pad_item,
            triv_items, arith8, td_probes, fict_probes, enc_suite, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id,
        )
        _atomic_json_save(out_path, out_doc)

    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 79 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
