#!/usr/bin/env python3
"""
Phase 78: Component-Blind Causal Provenance Contraction (`PROV`)

Synthesizes Blind Loop 70 (`Shonu Visionary #78` <-> `Blind Critic #85`) directly from raw
Phase 75-77 GPU evidence under the Hard Dense-MLP Swap Test (`GEMINI.md`):

  1. ONE Tight Unified 1-DOF Emergent Law (`PROV`, 1.0x native speed, ZERO side-cache, 0 text, 0 PLE, 0 SGD):
       Track ONE cumulative opaque nonlinear residual stream `h_N(t, L) = sum_{l < L} dh_NL(t, l)`
       with exact zero-error complement `h_src(t, L) = h(t, L) - h_N(t, L)` (`h_src + h_N == h`).
       Define ONE single provenance contraction operator (`gamma in [0, 1]`, exact identity at 0):
         P_gamma(x) = x_src + (1 - gamma) * x_N = x_full - gamma * x_N
       Realized cleanly across 4 single-DOF variants (8 pre-registered frozen candidates):
         - `PROV-DN`   (`P78_A/B`, g=0.60/1.00): P_gamma on DeltaNet `v_pre` ONLY (`q,k,g,beta,z` untouched; 0 side-cache!)
         - `PROV-NL`   (`P78_C/D`, g=0.35/0.65): Strictly norm-preserving `||m_full|| * unit(P_gamma(m))` into `OpaqueNLBlock`
         - `PROV-DUAL` (`P78_E/F`, g=0.50/0.80): Same single `gamma` on BOTH DeltaNet `v_pre` AND `final_mixer` readout
         - `PROV-FULL` (`P78_G/H`, g=0.45/0.70): Same single `gamma` on BOTH DeltaNet `v_pre` AND norm-matched `OpaqueNLBlock` input

  2. High-Leverage Zero-Bleed (`exact_m1=True`) Part 1b X-Ray Probes (`PLE=ON` & `PLE=OFF`, `< 0.01` conserved):
       - 1b-i:   Exact 4-Way Residual-Origin Provenance (`E, FA, DN, N`) of `DN_PastSurvive`, `DN_SelfWrite`,
                 `FA_Past`, & `Final_Readout` + 40L depth profile + Matched-Triple `"Quito"` (`CN4_OB` vs `TD1` vs `PAD2200`)
                 Unified-Attention & Residual-Manifold trajectory stats!
       - 1b-ii:  Norm-matched `OpaqueNLBlock` provenance counterfactual DLA (`g in {0.25,0.50,0.75,1.00}`, `m_N_only`, `m_E_FA`)
                 + per-group `||h_N||/||h||` and `cos(h_src, h_N)`.
       - 1b-iii: Native pre-conv `SiLU(conv1d(v_pre_src))` vs linear post-conv `v_src` parity check.
       - 1b-iv:  Deconfounded `probes120` (`6` canaries `== 0.500000`) for `prov_hN_frac`, `prov_cos_src_N`, `prov_nl_self_align`.

  3. Full Blind Critic #85 Hardening:
       - `exact_m1=True` in BOTH `Part 1b` and `Part 0` + `assert max |Part1b_Raw - Part0_Raw| < 0.02` (zero cross-prompt bleed!).
       - FP32 exact `< 0.01` provenance conservation (`torch.sigmoid(u_v)`, `assert fa_err < 0.01 and dn_err < 0.01`).
       - `p78` hardened graders (`classify_trivia_response_p78`, `grade_tool_decision_p78`, `grade_fict_cal_p77`).
       - 4-object (`FA`, `DN`, `NL`, `FIN`) target-locked `REV`, all 3 `NULL3` seeds, `ISO`, `ISOROT`, `JITTER05` (`dual_matched=True`).
       - `h_fin_norm_ratio` per group (`Core`/`Triv`/`PAD2200`) to detect `RMSNorm` gain-conservation rebound;
         fixed `meta_leak_rate` (excludes `"I"` when `tid == tgt_tok0`); exact `Core_ex` consistency check;
         biased-cone sign-asymmetric `--smoke` test; first-layer drift locus on any `Gate-0`/`M1` failure.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    eval_nl_blackbox_exact,
    grade_fict_cal_p77,
    grade_tool_decision_p78,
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
    _fullattn_apply_diag,
    _get_delta_rule_fns,
    _match_target_l2_drel,
    wrap_engine_opaque_nl_blocks,
)


# ---------------------------------------------------------------------------
# 1. Phase 78 Spec & Unified 1-DOF Provenance Contraction Primitives (`PROV`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P78Spec:
    name: str
    mode: str
    # Strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks, ZERO side-cache):
    #   "raw"
    #   "prov_dn"       (Law 1: P_gamma on DeltaNet `v_pre` ONLY; q,k,g,beta,z untouched!)
    #   "prov_nl"       (Law 2: Norm-preserving P_gamma on `OpaqueNLBlock` input `m_eff` ONLY!)
    #   "prov_dual"     (Law 3: Same 1-DOF `gamma` on DeltaNet `v_pre` AND `final_mixer` readout!)
    #   "prov_full"     (Law 4: Same 1-DOF `gamma` on DeltaNet `v_pre` AND norm-matched `OpaqueNLBlock` input!)
    #   "iso_four"      (Exact per-layer L2 scaling on FA + DN + NL + FIN)
    #   "isorot_four"   (Exact Dual-Metric l2 + delta_rel Haar rotation on FA + DN + NL + FIN)
    gamma: float = 0.0
    reverse: bool = False
    null_seed: Optional[int] = None
    jitter_seed: Optional[int] = None
    ple_off: bool = False
    # 4-Object Target-Locked per-layer `(l2, drel)` vectors (`FA`, `DN`, `NL`, AND `FIN`!)
    iso_fa_gpu: Optional[torch.Tensor] = None
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_nl_gpu: Optional[torch.Tensor] = None
    iso_fa_drel_gpu: Optional[torch.Tensor] = None
    iso_dn_drel_gpu: Optional[torch.Tensor] = None
    iso_nl_drel_gpu: Optional[torch.Tensor] = None
    iso_fin_l2: float = 1.0
    iso_fin_drel: float = 0.0


_PROV_DN_MODES = ("prov_dn", "prov_dual", "prov_full")
_PROV_NL_MODES = ("prov_nl", "prov_full")
_PROV_FIN_MODES = ("prov_dual",)
_PROV_ALL_MODES = ("prov_dn", "prov_nl", "prov_dual", "prov_full")


def _spec_uses_dn(spec: Optional[P78Spec]) -> bool:
    return spec is not None and spec.mode in _PROV_DN_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_uses_nl(spec: Optional[P78Spec]) -> bool:
    return spec is not None and spec.mode in _PROV_NL_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_uses_fin(spec: Optional[P78Spec]) -> bool:
    return spec is not None and spec.mode in _PROV_FIN_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_tracks_hN(spec: Optional[P78Spec]) -> bool:
    return _spec_uses_dn(spec) or _spec_uses_nl(spec) or _spec_uses_fin(spec)


def _norm_match_vec(v_new: torch.Tensor, v_ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Strictly norm-preserving rescale: `||v_out||_2 == ||v_ref||_2` identically (blocks Phase 75 `s<1` radial inversion!)."""
    vn = v_new.float()
    vr = v_ref.float()
    nr = vr.norm(dim=-1, keepdim=True)
    nn_ = vn.norm(dim=-1, keepdim=True)
    out = torch.where(nn_ > eps, vn * (nr / nn_.clamp_min(eps)), vr)
    return out.to(v_ref.dtype)


def _hc_split_channels_p78(
    hc_mod: Any,
    h_full: torch.Tensor,
    channels_fp32: Tuple[torch.Tensor, ...],
    use_one_plus: bool,
    per_row: bool = False,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """Exact linear split of hyper-connection input projection (`sum(ai_chs) == ai_full` in FP32, exact per-row B=2==B=1!)."""
    B, T, _ = h_full.shape
    if per_row and B > 1:
        ais, has, injs = [], [], []
        ch_lists: List[List[torch.Tensor]] = [[] for _ in channels_fp32]
        for bi in range(B):
            a1, c1, h1, i1 = _hc_split_channels_p78(
                hc_mod, h_full[bi : bi + 1], tuple(c[bi : bi + 1] for c in channels_fp32), use_one_plus, per_row=False,
            )
            ais.append(a1); has.append(h1); injs.append(i1)
            for ci, c_t in enumerate(c1):
                ch_lists[ci].append(c_t)
        return torch.cat(ais, dim=0), tuple(torch.cat(cl, dim=0) for cl in ch_lists), torch.cat(has, dim=0), torch.cat(injs, dim=0)

    if hasattr(hc_mod, "hc_norm") and hasattr(hc_mod, "input_mix_weight_down"):
        HC = int(hc_mod.hc_count); D = int(hc_mod.hidden_size)
        ai_full, ha_full, ainj = hc_mod(h_full)
        h_norm = hc_mod.hc_norm(h_full)
        mix_w = torch.sigmoid(hc_mod.input_mix_weight_up(F.silu(hc_mod.input_mix_weight_down(h_norm) / float(HC)))).view(B, T, HC, D).float()
        h_4d = h_full.view(B, T, HC, D).float()
        eps_n = float(getattr(hc_mod.hc_norm, "variance_epsilon", getattr(hc_mod.hc_norm, "eps", 1e-6)))
        inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        w_raw = hc_mod.hc_norm.weight.detach().float().to(h_full.device).view(1, 1, HC, D)
        w_eff = (1.0 + w_raw) if use_one_plus else w_raw
        eff_s = mix_w * inv_rms * w_eff
        ai_chs = tuple((eff_s * ch.view(B, T, HC, D)).mean(dim=-2) for ch in channels_fp32)
        return ai_full, ai_chs, ha_full, ainj

    HC = int(hc_mod.hc); D = int(hc_mod.hidden_size)
    ai_full, ha_full, ainj = hc_mod(h_full)
    w_in = hc_mod.w_in.detach().float().view(1, 1, HC, 1)
    ai_chs = tuple((w_in * ch.view(B, T, HC, D)).sum(dim=2) for ch in channels_fp32)
    return ai_full, ai_chs, ha_full, ainj


def _apply_final_mixer_p78(
    engine: Any,
    h_full: torch.Tensor,               # [B, T, HC*D]
    h_N: Optional[torch.Tensor],        # [B, T, HC*D] fp32
    spec: Optional[P78Spec],
    per_row: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Applies `final_mixer` + exact 1-DOF `PROV-DUAL` readout contraction (`h_out_full - gamma * h_out_N`) + 4th-object controls!"""
    B, T, _ = h_full.shape
    HC, D = int(engine.HC), int(engine.D)
    if per_row and B > 1:
        h_fin_raw = torch.cat([engine.final_mixer(h_full[bi : bi + 1]) for bi in range(B)], dim=0)
    else:
        h_fin_raw = engine.final_mixer(h_full)

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or spec.mode == "raw":
        return h_fin_raw, st

    if spec.mode == "iso_four":
        h_eff = (h_fin_raw.float() * float(spec.iso_fin_l2)).to(h_fin_raw.dtype)
    elif spec.mode == "isorot_four":
        Q_ir = _haar_ortho_layer(D, 789909, h_fin_raw.device)
        h_eff = _apply_isorot_vec(h_fin_raw, float(spec.iso_fin_l2), float(spec.iso_fin_drel), Q_ir)
    elif _spec_uses_fin(spec):
        assert h_N is not None
        # Compute exact linear `G_fin` gain across all `(B, T)` tokens (`< 1e-5` exact!)
        h4 = h_full.reshape(B * T, HC, D).float()
        hN4 = h_N.reshape(B * T, HC, D).float()
        if hasattr(engine.final_mixer, "hc_norm") and hasattr(engine.final_mixer, "input_mix_weight_down"):
            G_fin, _ = _compute_final_mixer_gain(engine, h4)
            h_out_N = (G_fin * hN4).mean(dim=1).view(B, T, D)
        else:
            # Mock final mixer for CPU `--smoke`
            h_out_N = engine.final_mixer(h_N.to(h_full.dtype)).float()

        hN_in = h_out_N
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D, int(spec.jitter_seed) * 10007 + 7891, h_fin_raw.device)
            hN_in = _apply_norm_preserving_jitter05(h_out_N, Q_j)

        g = float(spec.gamma)
        h_cand = (h_fin_raw.float() - g * hN_in).to(h_fin_raw.dtype)
        if spec.reverse or (spec.null_seed is not None):
            yr = h_fin_raw.float(); yc = h_cand.float(); d_c = yc - yr
            rn = yr.norm(dim=-1).clamp_min(1e-8)
            t_l2 = float(spec.iso_fin_l2) if spec.iso_fin_drel > 0.0 or spec.iso_fin_l2 != 1.0 else float((yc.norm(dim=-1) / rn).mean().item())
            t_dr = float(spec.iso_fin_drel) if spec.iso_fin_drel > 0.0 else float((d_c.norm(dim=-1) / rn).mean().item())
            if spec.reverse:
                h_eff = _match_target_l2_drel(h_fin_raw, -d_c, t_l2, t_dr)
            else:
                assert spec.null_seed is not None
                Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + 7893, h_fin_raw.device)
                h_eff = _match_target_l2_drel(h_fin_raw, d_c @ Q_n.T, t_l2, t_dr)
        else:
            h_eff = h_cand
    else:
        return h_fin_raw, st

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics_p77(h_eff, h_fin_raw, active_mask_bt, core_bt, triv_bt, eos_bt))
    else:
        st.update(_calc_vec_metrics_p77(h_eff, h_fin_raw))
    return h_eff, st


# ---------------------------------------------------------------------------
# 2. Unified Attention Kernels (`FullAttn` + `DeltaNet` with `PROV-DN` Zero-Side-Cache!)
# ---------------------------------------------------------------------------

def _run_fullattn_p78(
    sa: Any,
    x_full: torch.Tensor,
    pe: Tuple[Any, Any],
    idx_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P78Spec],
    need_self_split: bool = False,
    return_last_row_attn: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]], Dict[str, Any]]:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            build_attention_mask_from_topk,
            eager_attention_forward,
        )
        has_qwen4 = True
    except ImportError:
        has_qwen4 = False

    B, T, D_hs = x_full.shape
    dh = int(sa.head_dim)
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))

    qg = _lin(x_full, sa.q_proj).view(B, T, -1, dh * 2)
    q_states, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q_states = sa.q_norm(q_states).transpose(1, 2)
    k_states = sa.k_norm(_lin(x_full, sa.k_proj).view(B, T, -1, dh)).transpose(1, 2)
    v_states = _lin(x_full, sa.v_proj).view(B, T, -1, dh).transpose(1, 2)
    cos, sin = pe
    if has_qwen4 and cos is not None and sin is not None:
        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
    if cache is not None:
        k_states, v_states = cache.update(k_states, v_states, sa.layer_idx)

    n_rep = int(q_states.shape[1]) // int(k_states.shape[1])
    sg = torch.sigmoid(gate)
    if getattr(sa, "indexer", None) is not None:
        if has_qwen4 and not getattr(sa, "_is_mock", False):
            if exact_m1 and B > 1 and cache is None:
                ti_l = []
                for bi in range(B):
                    am_bi = idx_m[bi : bi + 1] if (idx_m is not None and idx_m.shape[0] > 1) else idx_m
                    c_bi = cos[bi : bi + 1] if cos.shape[0] > 1 else cos
                    s_bi = sin[bi : bi + 1] if sin.shape[0] > 1 else sin
                    ti_l.append(sa.indexer(hidden_states=x_full[bi : bi + 1], position_embeddings=(c_bi, s_bi), attention_mask=am_bi, cache=None))
                topk_indices = torch.cat(ti_l, dim=0)
            else:
                topk_indices = sa.indexer(hidden_states=x_full, position_embeddings=(cos, sin), attention_mask=idx_m, cache=cache)
            attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=q_states, kv_length=k_states.shape[-2])
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
            attn_out, _ = attn_fn(sa, q_states, k_states, v_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
            ao_flat = attn_out.reshape(B, T, -1).contiguous()
            ao_raw = _lin(ao_flat * sg, sa.o_proj)
        else:
            attn_mask_eff = sa.indexer(hidden_states=x_full, position_embeddings=(cos, sin), attention_mask=idx_m, cache=cache)
            k_rep = k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states
            v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
            ao_h = F.scaled_dot_product_attention(
                q_states, k_rep, v_rep, attn_mask=attn_mask_eff, dropout_p=0.0,
                is_causal=(attn_mask_eff is None and T > 1), scale=sa.scaling,
            ).transpose(1, 2).contiguous()
            ao_flat = ao_h.reshape(B, T, -1)
            ao_raw = _lin(ao_flat * sg, sa.o_proj)
    else:
        attn_mask_eff = idx_m
        k_rep = k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states
        v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
        ao_h = F.scaled_dot_product_attention(
            q_states, k_rep, v_rep, attn_mask=attn_mask_eff, dropout_p=0.0,
            is_causal=(attn_mask_eff is None and T > 1), scale=sa.scaling,
        ).transpose(1, 2).contiguous()
        ao_flat = ao_h.reshape(B, T, -1)
        ao_raw = _lin(ao_flat * sg, sa.o_proj)

    v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
    ao_eff = ao_raw
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    iso_mult: Optional[float] = None

    if spec is not None and mode == "iso_four" and spec.iso_fa_gpu is not None:
        iso_mult = float(spec.iso_fa_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_four" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 789901 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)

    ao_self: Optional[torch.Tensor] = None
    if need_self_split:
        a_diag = _fullattn_apply_diag(q_states, k_states, attn_mask_eff, float(sa.scaling))
        v_cur = v_rep[:, :, -T:, :].float()
        s_h = (a_diag.unsqueeze(-1) * v_cur).transpose(1, 2).contiguous().reshape(B, T, -1)
        ao_self = _lin((s_h * sg.float()).to(ao_raw.dtype), sa.o_proj)
        if iso_mult is not None:
            ao_self = (ao_self.float() * iso_mult).to(ao_self.dtype)

    extra: Optional[Dict[str, Any]] = None
    if return_last_row_attn:
        T_kv = int(k_states.shape[2])
        K_rep_f = (k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states).float()
        sc_last = torch.matmul(q_states[:, :, -1:, :].float(), K_rep_f.transpose(-1, -2)) * float(sa.scaling)
        if attn_mask_eff is not None:
            sc_last = sc_last + attn_mask_eff[:, :, -1:, :T_kv].float()
        w_last = torch.softmax(sc_last, dim=-1, dtype=torch.float32)
        w_last = torch.where(torch.isfinite(w_last), w_last, torch.zeros_like(w_last))
        extra = {"w_last": w_last[:, :, 0, :], "sg_last": sg[:, -1, :].float(), "n_rep": n_rep}

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics_p77(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, extra, st


def _run_deltanet_p78(
    la: Any,
    x_full: torch.Tensor,
    x_N: Optional[torch.Tensor],       # [B, T, D] fp32 cumulative NL projection (ONLY used when `_spec_uses_dn(spec)`!)
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P78Spec],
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

    use_prov_dn = _spec_uses_dn(spec)
    is_ctrl = bool(spec is not None and (spec.reverse or spec.null_seed is not None))

    def _run_conv_and_rule(mqkv_pre_in: torch.Tensor, use_cache: Optional[Any], shadow_raw: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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

    if use_prov_dn:
        assert spec is not None and x_N is not None
        xN_in = x_N
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 781, x_full.device)
            xN_in = _apply_norm_preserving_jitter05(x_N, Q_j)
        hs_N = _mask_pad(xN_in.to(x_full.dtype))
        W_v = la.in_proj_qkv.weight[2 * la.key_dim :]
        v_pre_N = _linear_m1_exact(hs_N, W_v, None) if exact_m1 else F.linear(hs_N, W_v, None)
        v_pre_eff = (mqkv_pre_raw[:, :, 2 * la.key_dim :].float() - float(spec.gamma) * v_pre_N.float()).to(mqkv_pre_raw.dtype)
        mqkv_pre_eff = torch.cat([mqkv_pre_raw[:, :, : 2 * la.key_dim], v_pre_eff], dim=-1)

        # Zero-side-cache native forward for candidate!
        ao_cand, u_eff, cao_eff, q_, k_, v_, u_conv_live = _run_conv_and_rule(mqkv_pre_eff, cache, shadow_raw=False)

        if is_ctrl or need_dn_stats:
            ao_raw, _, _, _, _, _, _ = _run_conv_and_rule(mqkv_pre_raw, (cache if is_ctrl else None), shadow_raw=True)
        else:
            ao_raw = ao_cand

        if is_ctrl:
            yr = ao_raw.float(); yc = ao_cand.float(); d_c = yc - yr
            rn = yr.norm(dim=-1).clamp_min(1e-8)
            t_l2 = float(spec.iso_dn_gpu[L].item()) if spec.iso_dn_gpu is not None else float((yc.norm(dim=-1) / rn).mean().item())
            t_dr = float(spec.iso_dn_drel_gpu[L].item()) if spec.iso_dn_drel_gpu is not None else float((d_c.norm(dim=-1) / rn).mean().item())
            if spec.reverse:
                ao_eff = _match_target_l2_drel(ao_raw, -d_c, t_l2, t_dr)
            else:
                assert spec.null_seed is not None
                Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 783, ao_raw.device)
                ao_eff = _match_target_l2_drel(ao_raw, d_c @ Q_n.T, t_l2, t_dr)
        else:
            ao_eff = ao_cand
    else:
        ao_raw, u_eff, cao_eff, q_, k_, v_, u_conv_live = _run_conv_and_rule(mqkv_pre_raw, cache, shadow_raw=False)
        ao_eff = ao_raw
        if spec is not None and mode == "iso_four" and spec.iso_dn_gpu is not None:
            ao_eff = (ao_raw.float() * float(spec.iso_dn_gpu[L].item())).to(ao_raw.dtype)
        elif spec is not None and mode == "isorot_four" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
            Q_ir = _haar_ortho_layer(D_hs, 789903 + L * 131, ao_raw.device)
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
            # Critic #85 Fix: Exact analytic `torch.sigmoid(u_v)` for SiLU (zero `v/u` cancellation near 0!)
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
# 3. Component-Blind Opaque `PROV-NL` Step (`1.0x` Native Call!) & Full Layer Step
# ---------------------------------------------------------------------------

def _step_nl_opaque_p78(
    nl_block: OpaqueNLBlock,
    m_full: torch.Tensor,            # [N, D]
    m_N: Optional[torch.Tensor],     # [N, D] fp32 cumulative NL projection
    L: int,
    spec: Optional[P78Spec],
    active_mask_flat: Optional[torch.Tensor] = None,
    core_flat: Optional[torch.Tensor] = None,
    triv_flat: Optional[torch.Tensor] = None,
    eos_flat: Optional[torch.Tensor] = None,
    need_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    N, D = m_full.shape
    mode = spec.mode if spec is not None else "raw"

    if active_mask_flat is not None:
        idx_act = torch.nonzero(active_mask_flat, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(m_full), {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if idx_act.numel() < N:
            ya, sta = _step_nl_opaque_p78(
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
            return yf, sta

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or mode in ("raw", "prov_dn", "prov_dual"):
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        return y_raw, st

    if mode == "iso_four" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
    elif mode == "isorot_four" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 789905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
    elif _spec_uses_nl(spec):
        assert m_N is not None
        mN_in = m_N
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D, int(spec.jitter_seed) * 10007 + L * 131 + 787, m_full.device)
            mN_in = _apply_norm_preserving_jitter05(m_N, Q_j)
        m_sub = m_full.float() - float(spec.gamma) * mN_in.float()
        m_eff = _norm_match_vec(m_sub, m_full)
        is_ctrl = bool(spec.reverse or spec.null_seed is not None)
        if is_ctrl or need_stats:
            # Fuse `[m_full, m_eff]` into ONE call ONLY when stats or REV/NULL3 control is needed!
            o2 = nl_block.forward(torch.cat([m_full, m_eff], dim=0), active_mask=None, exact_m1=exact_m1)
            y_raw, y_cand = o2[:N], o2[N:]
        else:
            # 1.0x native single call for inference!
            y_cand = nl_block.forward(m_eff, active_mask=None, exact_m1=exact_m1)
            y_raw = y_cand
        if is_ctrl:
            yr = y_raw.float(); yc = y_cand.float(); d_c = yc - yr
            rn = yr.norm(dim=-1).clamp_min(1e-8)
            t_l2 = float(spec.iso_nl_gpu[L].item()) if spec.iso_nl_gpu is not None else float((yc.norm(dim=-1) / rn).mean().item())
            t_dr = float(spec.iso_nl_drel_gpu[L].item()) if spec.iso_nl_drel_gpu is not None else float((d_c.norm(dim=-1) / rn).mean().item())
            if spec.reverse:
                y_eff = _match_target_l2_drel(y_raw, -d_c, t_l2, t_dr)
            else:
                assert spec.null_seed is not None
                Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 789, y_raw.device)
                y_eff = _match_target_l2_drel(y_raw, d_c @ Q_n.T, t_l2, t_dr)
        else:
            y_eff = y_cand
    else:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw

    if need_stats:
        st.update(_calc_vec_metrics_p77(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, st


def _step_layer_p78(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    h_N: Optional[torch.Tensor],            # [B, T, HC*D] fp32 cumulative NL residual stream
    pe: Tuple[Any, Any],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P78Spec],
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
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    B, T, _ = h.shape
    D = int(lay.attn_hyper_connection.hidden_size)
    is_dn = (lay.layer_type == "linear_attention")
    track_hN = h_N is not None

    if is_dn and track_hN and _spec_uses_dn(spec):
        ai, (ai_N,), ha, ainj = _hc_split_channels_p78(lay.attn_hyper_connection, h, (h_N,), attn_hc_1p_L, per_row=per_row_hc)
    else:
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
        ai_N = None

    if is_dn:
        ao, _, st_a = _run_deltanet_p78(
            lay.linear_attn, ai, ai_N, cache, conv_m, L, spec, dn_1p=dn_1p_L,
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

    y_nl_flat, st_nl = _step_nl_opaque_p78(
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
    if am_f is not None:
        h_out = h_out * am_f
        if h_N_out is not None:
            h_N_out = h_N_out * am_f.float()
    return h_out, h_N_out, st_a, st_nl


# ---------------------------------------------------------------------------
# 4. Part 1a: Strictly Zero-Text, Zero-PLE, Zero-Oracle Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p78_preregistered_candidates(dev: torch.device) -> List[P78Spec]:
    """
    STRICT ZERO-ORACLE-LEAK CANDIDATE FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      - ONE tight unified 1-DOF emergent law (`PROV`): `P_gamma(x) = x_src + (1 - gamma) * x_N = x_full - gamma * x_N`
      - 0 text, 0 PLE, 0 SGD, 0 calibration, 0 side-cache, 0 layer bands, 0 head lists, 1.0x native speed!
      - 8 Pre-Frozen Candidates across 4 realizations:
          * `PROV-DN`:   `g in {0.60, 1.00}` (`DeltaNet` `v_pre` ONLY)
          * `PROV-NL`:   `g in {0.35, 0.65}` (norm-matched `OpaqueNLBlock` input ONLY)
          * `PROV-DUAL`: `g in {0.50, 0.80}` (same `gamma` on `DeltaNet` `v_pre` AND `final_mixer` readout)
          * `PROV-FULL`: `g in {0.45, 0.70}` (same `gamma` on `DeltaNet` `v_pre` AND norm-matched `OpaqueNLBlock` input)
    """
    _ = dev
    return [
        P78Spec(name="P78_A_PROVDN_g60", mode="prov_dn", gamma=0.60),
        P78Spec(name="P78_B_PROVDN_g100", mode="prov_dn", gamma=1.00),
        P78Spec(name="P78_C_PROVNL_g35", mode="prov_nl", gamma=0.35),
        P78Spec(name="P78_D_PROVNL_g65", mode="prov_nl", gamma=0.65),
        P78Spec(name="P78_E_PROVDUAL_g50", mode="prov_dual", gamma=0.50),
        P78Spec(name="P78_F_PROVDUAL_g80", mode="prov_dual", gamma=0.80),
        P78Spec(name="P78_G_PROVFULL_g45", mode="prov_full", gamma=0.45),
        P78Spec(name="P78_H_PROVFULL_g70", mode="prov_full", gamma=0.70),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Zero-Bleed (`exact_m1=True`) 4-Way Provenance, Matched Triple, & `probes120`
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_p78_part1b_4way_provenance_and_nl(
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
    ZERO-BLEED (`exact_m1=True`!) Part 1b-i, 1b-ii, & 1b-iii in ONE exact unmodified forward pass:
      - 1b-i:   Exact `< 0.01`-conserved 4-Way Residual-Origin Provenance (`h == h_E + h_FA + h_DN + h_N`)
                of `DN_PastSurvive`, `DN_SelfWrite`, `FA_Past`, & `Final_Readout` + 40L depth profile +
                Critic #85 Matched-Triple `"Quito"` (`CN4_OB_Mars_Quito` vs `TD1` vs `PAD_2200`)
                Unified-Attention & Residual-Manifold trajectory stats!
      - 1b-ii:  Norm-matched `OpaqueNLBlock` provenance counterfactual DLA (`g in {0.25,0.50,0.75,1.00}`,
                `m_N_only`, `m_E_FA`) + per-group `||h_N||/||h||` & `cos(h_src, h_N)`!
      - 1b-iii: Native pre-conv `SiLU(conv1d(v_pre_src))` vs linear post-conv `v_src` parity check!
    """
    t0 = time.time(); dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    prompts = list(dla_prompts) + ([cn4_prompt] if cn4_prompt is not None else [])
    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    # Exact 4-way FP32 residual streams (`h_E + h_FA + h_DN + h_N == h_l`)
    hE_l = [hb.float().clone() for hb in h_l]
    hFA_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hDN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]

    s4_keys = ("E", "FA", "DN", "N", "EXACT")
    prov_dn_ps = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s4_keys}
    prov_dn_sw = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s4_keys}
    prov_fa_p = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s4_keys}
    dn_preconv_src = torch.zeros((B, HC, D), device=dev, dtype=torch.float32)
    dn_postconv_src = torch.zeros((B, HC, D), device=dev, dtype=torch.float32)

    nl_cf_keys = ("Raw_NL", "NL_g25", "NL_g50", "NL_g75", "NL_g100", "NL_N_only", "NL_E_FA")
    acc_nl_cf = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in nl_cf_keys}
    dep_dn_fa = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    dep_dn_dn = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    dep_dn_n = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)

    hN_frac_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    cos_srcN_L = torch.zeros((R, B), device=dev, dtype=torch.float32)
    triple_ids = {"CN4_OB_Mars_Quito", "TD1_ClosedBook_Lookup", "PAD_2200"}
    triple_traj: Dict[str, Dict[str, List[float]]] = {
        pr["id"]: {"fa_mass_last4": [], "fa_mass_self": [], "fa_mass_early": [], "dn_alpha": [], "dn_beta": [], "dn_ps_over_sw": [], "hN_frac": [], "cos_srcN": []}
        for pr in prompts if pr["id"] in triple_ids
    }

    max_h4_err = 0.0; max_fa_err = 0.0; max_dn_err = 0.0; max_dn_norm_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                hE_l[bi] = hE_l[bi] + d_ple.float()

        mf_p, hm_l, mj_l = [], [], []
        mN_last, mEFA_last = [], []

        for bi in range(B):
            pid = prompts[bi]["id"]
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, (aiE_b, aiFA_b, aiDN_b, aiN_b), ha_b, ainj_b = _hc_split_channels_p78(
                lay.attn_hyper_connection, h_l[bi], (hE_l[bi], hFA_l[bi], hDN_l[bi], hN_l[bi]), attn_hc_1p[L],
            )
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)

            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p78(
                    lay.linear_attn, ai_b, None, None, conv_m_b, L, None, dn_1p=dn_1p[L],
                    return_3term_dla=True, return_prov_cache=True, exact_m1=True,
                )
                assert ext_d is not None
                max_dn_norm_err = max(max_dn_norm_err, float(ext_d["dn_norm_err"]))
                la = lay.linear_attn
                # Critic #85 Fix: Pure FP32 4-way projections + analytic `torch.sigmoid(u_v)` -> `< 0.01` conservation!
                ai_4_f = torch.cat([aiE_b, aiFA_b, aiDN_b, aiN_b], dim=0).float()  # [4, T, D] fp32
                W_qkv_v = la.in_proj_qkv.weight[2 * la.key_dim :].float()
                u_pre_v4 = F.linear(ai_4_f, W_qkv_v, None).transpose(1, 2)  # [4, value_dim, T] fp32
                kw = int(la.conv1d.weight.shape[-1])
                w_cv_v = la.conv1d.weight[2 * la.key_dim :].float()
                u_conv_v4 = F.conv1d(F.pad(u_pre_v4, (kw - 1, 0)), w_cv_v, bias=None, groups=u_pre_v4.shape[1]).transpose(1, 2)
                if la.conv1d.bias is not None:
                    u_conv_v4[0] = u_conv_v4[0] + la.conv1d.bias[2 * la.key_dim :].float().view(1, 1, -1)
                v_4 = (u_conv_v4 * ext_d["g_silu_v"]).reshape(4, slens[bi], -1, la.head_v_dim)
                pos_4 = torch.full((4,), slens[bi] - 1, device=dev, dtype=torch.long)
                o_sw_4, o_ps_4, _ = _deltanet_exact_3term_at_pos(
                    ext_d["q_"].float().expand(4, -1, -1, -1), ext_d["k_"].float().expand(4, -1, -1, -1), v_4.float(),
                    ext_d["g_raw"].expand(4, -1, -1), ext_d["bet_raw"].expand(4, -1, -1), pos_4,
                )
                ao_ps_4 = F.linear((o_ps_4 * ext_d["s_ng_last"]).reshape(4, -1), ext_d["W_op"], None)
                ao_sw_4 = F.linear((o_sw_4 * ext_d["s_ng_last"]).reshape(4, -1), ext_d["W_op"], None)
                ao_ps_ex = ext_d["ao_past_survive"][0]
                ao_sw_ex = ext_d["ao_self_write"][0]
                if float(ao_ps_ex.norm().item()) > 1e-2:
                    max_dn_err = max(max_dn_err, float(((ao_ps_4.sum(dim=0) - ao_ps_ex).norm() / ao_ps_ex.norm().clamp_min(1e-6)).item()))
                for ci, ck in enumerate(("E", "FA", "DN", "N")):
                    prov_dn_ps[ck][bi] += ao_ps_4[ci].unsqueeze(0) * aj_last
                    prov_dn_sw[ck][bi] += ao_sw_4[ci].unsqueeze(0) * aj_last
                prov_dn_ps["EXACT"][bi] += ao_ps_ex.unsqueeze(0) * aj_last
                prov_dn_sw["EXACT"][bi] += ao_sw_ex.unsqueeze(0) * aj_last
                dep_dn_fa[L, bi] = ao_ps_4[1].unsqueeze(0) * aj_last
                dep_dn_dn[L, bi] = ao_ps_4[2].unsqueeze(0) * aj_last
                dep_dn_n[L, bi] = ao_ps_4[3].unsqueeze(0) * aj_last

                # Part 1b-iii: Native pre-conv `SiLU(conv1d(v_pre_src))` vs linear post-conv `v_src` parity check!
                v_src_preconv = F.silu(u_conv_v4[:3].sum(dim=0, keepdim=True)).reshape(1, slens[bi], -1, la.head_v_dim)
                _, o_ps_pc, _ = _deltanet_exact_3term_at_pos(
                    ext_d["q_"], ext_d["k_"], v_src_preconv.to(ext_d["v_"].dtype),
                    ext_d["g_raw"], ext_d["bet_raw"], torch.tensor([slens[bi] - 1], device=dev, dtype=torch.long),
                )
                ao_ps_pc = F.linear((o_ps_pc * ext_d["s_ng_last"]).reshape(1, -1), ext_d["W_op"], None)[0]
                dn_preconv_src[bi] += ao_ps_pc.unsqueeze(0) * aj_last
                dn_postconv_src[bi] += ao_ps_4[:3].sum(dim=0).unsqueeze(0) * aj_last

                if pid in triple_traj:
                    triple_traj[pid]["dn_alpha"].append(round(float(ext_d["alpha_mean_last"]), 4))
                    triple_traj[pid]["dn_beta"].append(round(float(ext_d["beta_mean_last"]), 4))
                    triple_traj[pid]["dn_ps_over_sw"].append(round(float(ext_d["o_ps_norm"] / max(1e-6, ext_d["o_sw_norm"])), 3))
            else:
                ao_b, ao_self_b, ext_f, _ = _run_fullattn_p78(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, None,
                    need_self_split=True, return_last_row_attn=True, exact_m1=True,
                )
                assert ao_self_b is not None and ext_f is not None
                sa = lay.self_attn
                ai_4_f = torch.cat([aiE_b, aiFA_b, aiDN_b, aiN_b], dim=0).float()
                v_4 = F.linear(ai_4_f, sa.v_proj.weight.float(), None).view(4, slens[bi], -1, int(sa.head_dim)).transpose(1, 2)
                n_rep = int(ext_f["n_rep"])
                if n_rep > 1:
                    v_4 = v_4.repeat_interleave(n_rep, dim=1)
                w_last = ext_f["w_last"][0]  # [H_q, T]
                w_past = w_last[:, :-1]
                out_p4 = torch.einsum("ht,bhtd->bhd", w_past, v_4[:, :, :-1, :]).reshape(4, -1)
                ao_p4 = F.linear(out_p4 * ext_f["sg_last"], sa.o_proj.weight.float(), None)
                ao_p_ex = ao_b[0, -1].float() - ao_self_b[0, -1].float()
                if float(ao_p_ex.norm().item()) > 1e-2:
                    max_fa_err = max(max_fa_err, float(((ao_p4.sum(dim=0) - ao_p_ex).norm() / ao_p_ex.norm().clamp_min(1e-6)).item()))
                for ci, ck in enumerate(("E", "FA", "DN", "N")):
                    prov_fa_p[ck][bi] += ao_p4[ci].unsqueeze(0) * aj_last
                prov_fa_p["EXACT"][bi] += ao_p_ex.unsqueeze(0) * aj_last

                if pid in triple_traj:
                    T_i = slens[bi]
                    w_m = w_last.mean(dim=0)  # [T_i]
                    triple_traj[pid]["fa_mass_self"].append(round(float(w_m[-1].item()), 4))
                    triple_traj[pid]["fa_mass_last4"].append(round(float(w_m[max(0, T_i - 5) : T_i - 1].sum().item()), 4))
                    triple_traj[pid]["fa_mass_early"].append(round(float(w_m[: max(0, T_i - 5)].sum().item()), 4))

            ao_inj_b = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj_b
            if is_dn:
                hDN_l[bi] = hDN_l[bi] + ao_inj_b.float()
            else:
                hFA_l[bi] = hFA_l[bi] + ao_inj_b.float()

            mi_b, (miE_b, miFA_b, miDN_b, miN_b), hm_b, mj_b = _hc_split_channels_p78(
                lay.mlp_hyper_connection, hpa_b, (hE_l[bi], hFA_l[bi], hDN_l[bi], hN_l[bi]), mlp_hc_1p[L],
            )
            mf_p.append(mi_b.reshape(slens[bi], D))
            mN_last.append(miN_b[0, -1])
            mEFA_last.append(miE_b[0, -1] + miFA_b[0, -1])
            hm_l.append(hm_b); mj_l.append(mj_b)

            # Residual manifold `||h_N||/||h||` & `cos(h_src, h_N)` at final token
            hf_t = hpa_b[0, -1].float(); hN_t = hN_l[bi][0, -1]; hS_t = hf_t - hN_t
            hn_f = float((hN_t.norm() / hf_t.norm().clamp_min(1e-8)).item())
            cs_sn = float(((hS_t * hN_t).sum() / (hS_t.norm() * hN_t.norm()).clamp_min(1e-8)).item()) if float(hN_t.norm().item()) > 1e-6 else 0.0
            hN_frac_L[L, bi] = hn_f; cos_srcN_L[L, bi] = cs_sn
            if pid in triple_traj:
                triple_traj[pid]["hN_frac"].append(round(hn_f, 4))
                triple_traj[pid]["cos_srcN"].append(round(cs_sn, 4))

        # Exact `exact_m1=True` live NL forward (ZERO cross-prompt batch bleed!)
        y_all = nl_blocks[L].forward(torch.cat(mf_p, dim=0), active_mask=None, exact_m1=True)
        y_sp = list(torch.split(y_all, slens, dim=0))

        # Part 1b-ii: SINGLE fused `6*B` norm-matched NL provenance counterfactual call (`exact_m1=True`!)
        m_last = torch.stack([mf_p[bi][-1] for bi in range(B)], dim=0)
        mN_t = torch.stack(mN_last, dim=0); mEFA_t = torch.stack(mEFA_last, dim=0)
        mj_last = torch.stack([mj_l[bi][0, -1].float() for bi in range(B)], dim=0).unsqueeze(-1)
        y_raw = torch.stack([y_sp[bi][-1].float() for bi in range(B)], dim=0)
        m_cf_in = torch.cat([
            _norm_match_vec(m_last.float() - 0.25 * mN_t, m_last),
            _norm_match_vec(m_last.float() - 0.50 * mN_t, m_last),
            _norm_match_vec(m_last.float() - 0.75 * mN_t, m_last),
            _norm_match_vec(m_last.float() - 1.00 * mN_t, m_last),
            _norm_match_vec(mN_t, m_last),
            _norm_match_vec(mEFA_t, m_last),
        ], dim=0)
        cf_out = nl_blocks[L].forward(m_cf_in, active_mask=None, exact_m1=True).float().view(6, B, D)
        acc_nl_cf["Raw_NL"] += y_raw.unsqueeze(1) * mj_last
        for ci, ck in enumerate(("NL_g25", "NL_g50", "NL_g75", "NL_g100", "NL_N_only", "NL_E_FA")):
            acc_nl_cf[ck] += cf_out[ci].unsqueeze(1) * mj_last

        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            hN_l[bi] = hN_l[bi] + nl_inj.float()

    # Final readout 4-way provenance + exact conservation check!
    fin_4 = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in s4_keys}
    for bi in range(B):
        hf = h_l[bi][0, -1].float()
        hs = hE_l[bi][0, -1] + hFA_l[bi][0, -1] + hDN_l[bi][0, -1] + hN_l[bi][0, -1]
        max_h4_err = max(max_h4_err, float(((hs - hf).norm() / hf.norm().clamp_min(1e-8)).item()))
        fin_4["E"][bi] = hE_l[bi][0, -1].view(HC, D)
        fin_4["FA"][bi] = hFA_l[bi][0, -1].view(HC, D)
        fin_4["DN"][bi] = hDN_l[bi][0, -1].view(HC, D)
        fin_4["N"][bi] = hN_l[bi][0, -1].view(HC, D)
        fin_4["EXACT"][bi] = hf.view(HC, D)

    # Critic #85 strict `< 0.01` total 40-layer provenance conservation asserts (both vector & per-layer)!
    dn_tot_vec_err = float(
        (((prov_dn_ps["E"] + prov_dn_ps["FA"] + prov_dn_ps["DN"] + prov_dn_ps["N"]) - prov_dn_ps["EXACT"]).reshape(B, -1).norm(dim=-1)
         / prov_dn_ps["EXACT"].reshape(B, -1).norm(dim=-1).clamp_min(1e-6)).max().item()
    )
    fa_tot_vec_err = float(
        (((prov_fa_p["E"] + prov_fa_p["FA"] + prov_fa_p["DN"] + prov_fa_p["N"]) - prov_fa_p["EXACT"]).reshape(B, -1).norm(dim=-1)
         / prov_fa_p["EXACT"].reshape(B, -1).norm(dim=-1).clamp_min(1e-6)).max().item()
    )
    assert max_h4_err < 0.01, f"4-way h split err={max_h4_err} >= 0.01"
    assert fa_tot_vec_err < 0.01 and max_fa_err < 0.015, f"FA 4-way prov err: tot={fa_tot_vec_err}, layer={max_fa_err}"
    assert dn_tot_vec_err < 0.01 and max_dn_err < 0.025, f"DN 4-way prov err: tot={dn_tot_vec_err}, layer={max_dn_err}"
    assert max_dn_norm_err < 0.015, f"DN norm err={max_dn_norm_err} >= 0.015"

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_fin_out = _compute_final_mixer_gain(engine, h_fin_4d)
    W_lm = engine.lm_head_weight.float()
    w_diffs = torch.stack([W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]] for pr in prompts], dim=0)

    def _proj(acc_d: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        by_g: Dict[str, List[Dict[str, float]]] = {}
        key_it: Dict[str, Dict[str, float]] = {}
        key_ids = {"CN4_OB_Mars_Quito", "TD1_ClosedBook_Lookup", "TD1_After_IsBold", "PAD_2200", "T09_DE_Wien", "T12_JP_Fuji", "O01_Brazil"}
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
    fin_g, fin_k = _proj(fin_4)
    nl_cf_g, nl_cf_k = _proj(acc_nl_cf)
    preconv_g, preconv_k = _proj({"preconv_src": dn_preconv_src, "postconv_src": dn_postconv_src, "dn_ps_exact": prov_dn_ps["EXACT"]})

    # Per-group `||h_N||/||h||`, `cos(h_src, h_N)`, & `||h_fin||`
    geom_g: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] == "CN4_OB_Mars_Quito": continue
        geom_g.setdefault(pr["grp"], []).append({
            "mean_hN_frac": float(hN_frac_L[:, bi].mean().item()),
            "late_hN_frac_30_39": float(hN_frac_L[30:, bi].mean().item()),
            "mean_cos_srcN": float(cos_srcN_L[:, bi].mean().item()),
            "h_fin_norm": float(h_fin_out[bi].norm().item()),
        })
    geom_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 4) for k in xs[0]} for g, xs in geom_g.items()}

    # 40-layer depth profile of `DN_PS(FA, DN, N)`
    grp_idxs: Dict[str, List[int]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] != "CN4_OB_Mars_Quito": grp_idxs.setdefault(pr["grp"], []).append(bi)
    depth_dn_4way = {
        g: {
            nm: [round(sum(float(((G_fin[bi] * ten[L, bi]).mean(dim=0) @ w_diffs[bi]).item()) for bi in idxs) / len(idxs), 3) for L in range(R)]
            for nm, ten in (("FA", dep_dn_fa), ("DN", dep_dn_dn), ("N", dep_dn_n))
        }
        for g, idxs in grp_idxs.items()
    }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "exact_m1": True,
        "conservation": {
            "h_4way_split_rel_err": round(max_h4_err, 6),
            "fa_prov_tot_rel_err": round(fa_tot_vec_err, 6),
            "dn_prov_tot_rel_err": round(dn_tot_vec_err, 6),
            "fa_prov_layer_rel_err": round(max_fa_err, 6),
            "dn_prov_layer_rel_err": round(max_dn_err, 6),
            "dn_norm_err": round(max_dn_norm_err, 6),
        },
        "dn_ps_4way": {"by_group": dn_ps_g, "key_items": dn_ps_k},
        "dn_sw_4way": {"by_group": dn_sw_g, "key_items": dn_sw_k},
        "fa_past_4way": {"by_group": fa_p_g, "key_items": fa_p_k},
        "final_readout_4way": {"by_group": fin_g, "key_items": fin_k},
        "nl_prov_counterfactual_dla": {"by_group": nl_cf_g, "key_items": nl_cf_k},
        "dn_preconv_vs_postconv": {"by_group": preconv_g, "key_items": preconv_k},
        "prov_geometry_stats": geom_sum,
        "matched_triple_quito_traj": triple_traj,
        "depth_40L_dn_ps_4way": depth_dn_4way,
    }


@torch.no_grad()
def run_p78_part1b_probes120_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    dn_1p: List[bool],
    mlp_hc_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """Part 1b-iv Position-Matched `probes120` X-Ray (`6` canaries `== 0.500000`, 3 provenance observables)."""
    t0 = time.time(); dev = engine.device; tok = engine.tokenizer
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    def _collect_batch(pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_bt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B_b, max_Lb = pt.shape
        out: Dict[str, torch.Tensor] = {
            "prov_hN_frac": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "prov_cos_src_N": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "prov_nl_self_align": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
        }
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        h_N = torch.zeros_like(h, dtype=torch.float32)
        idx_act = torch.nonzero(act_bt.reshape(-1), as_tuple=False).squeeze(-1)
        n_act = int(idx_act.numel())
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
            if lay.layer_type == "linear_attention":
                ao, _, _ = _run_deltanet_p78(lay.linear_attn, ai, None, None, conv_m, L, None, dn_1p=dn_1p[L], exact_m1=False)
            else:
                ao, _, _, _ = _run_fullattn_p78(lay.self_attn, ai, pe, idx_m, None, L, None, exact_m1=False)
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, (mi_N,), hm, mj = _hc_split_channels_p78(lay.mlp_hyper_connection, hpa, (h_N,), mlp_hc_1p[L])

            hf_a = hpa.reshape(B_b * max_Lb, HC * D).index_select(0, idx_act).float()
            hN_a = h_N.reshape(B_b * max_Lb, HC * D).index_select(0, idx_act).float()
            hS_a = hf_a - hN_a
            nN = hN_a.norm(dim=-1); nS = hS_a.norm(dim=-1)
            frac_v = nN / (nS + nN).clamp_min(1e-8)
            cos_v = torch.where(nN > 1e-6, (hS_a * hN_a).sum(dim=-1) / (nS * nN).clamp_min(1e-8), torch.zeros_like(nN))

            m_act = mi.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            mN_act = _norm_match_vec(mi_N.reshape(B_b * max_Lb, D).index_select(0, idx_act), m_act)
            o2 = nl_blocks[L].forward(torch.cat([m_act, mN_act], dim=0), active_mask=None, exact_m1=False)
            y_act = o2[:n_act]; yN_act = o2[n_act:]
            yf = y_act.float(); yNf = yN_act.float()
            aln_v = (yf * yNf).sum(dim=-1) / (yf.norm(dim=-1) * yNf.norm(dim=-1)).clamp_min(1e-8)

            for kn, kv in (("prov_hN_frac", frac_v), ("prov_cos_src_N", cos_v), ("prov_nl_self_align", aln_v)):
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
# 6. Part 2 (`TRAIN-36`), Critic #85 Hardened Metrics & 4-Object Target-Locked Controls
# ---------------------------------------------------------------------------

_META_OPENERS_P78 = {"The", "Wait", "I", "According", "Let", "Based"}


@torch.no_grad()
def eval_train36_p78(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P78Spec],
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

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_N: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_hN else None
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

        h, h_N, st_a, st_nl = _step_layer_p78(
            lay, nl_blocks[L], h, h_N, pe, idx_m, conv_m, None, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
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

    h_fin_bt, st_fin = _apply_final_mixer_p78(
        engine, h, h_N, spec, per_row=per_row, active_mask_bt=act_bt,
        core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
    )
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)

    # Critic #85: `T_ML_med`/`T_ML_max`, `Irred_Core_p`, FIXED `meta_leak_rate` (excludes `"I"` when `tid == tgt_tok0`!),
    #             AND `h_fin_norm` / `h_fin_norm_ratio` per group (RMSNorm gain-rebound detector!)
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
                continue  # Never flag a correct target token like O04_Metal `"I"` (`"Iron"`)!
            if tok.decode([tid]).strip() in _META_OPENERS_P78:
                n_meta += 1
        res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
    else:
        res["meta_leak_rate"] = 0.0

    # `h_fin` norms at item `p0` positions (`Core` vs `Triv`) -> RMSNorm rebound check!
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

    # Exact `wl_autopsy` count logging alongside `Core_ex`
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


def _dual_check_all4_p78(ctrl_res: Dict[str, Any], cand_res: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
    """Enforces `dual_metric_match_check_p74 == True` across ALL 4 objects: `FA`, `DN`, `NL`, AND `FIN`!"""
    fa_i = [L for L, d in enumerate(is_dn_flags) if not d]
    dn_i = [L for L, d in enumerate(is_dn_flags) if d]
    d_fa = dual_metric_match_check_p74(
        [cand_res["layer_fa_l2"][L] for L in fa_i], [cand_res["layer_fa_drel"][L] for L in fa_i],
        [ctrl_res["layer_fa_l2"][L] for L in fa_i], [ctrl_res["layer_fa_drel"][L] for L in fa_i],
    )
    d_dn = dual_metric_match_check_p74(
        [cand_res["layer_dn_l2"][L] for L in dn_i], [cand_res["layer_dn_drel"][L] for L in dn_i],
        [ctrl_res["layer_dn_l2"][L] for L in dn_i], [ctrl_res["layer_dn_drel"][L] for L in dn_i],
    )
    d_nl = dual_metric_match_check_p74(
        cand_res["layer_nl_l2"], cand_res["layer_nl_drel"],
        ctrl_res["layer_nl_l2"], ctrl_res["layer_nl_drel"],
    )
    d_fin = dual_metric_match_check_p74(
        [float(cand_res["fin_l2"])], [float(cand_res["fin_drel"])],
        [float(ctrl_res["fin_l2"])], [float(ctrl_res["fin_drel"])],
    )
    return {
        "dual_matched": bool(d_fa["dual_matched"] and d_dn["dual_matched"] and d_nl["dual_matched"] and d_fin["dual_matched"]),
        "fa": d_fa, "dn": d_dn, "nl": d_nl, "fin": d_fin,
    }


def _check_beat_null3_strict_p78(w_res: Dict[str, Any], null_rs: List[Dict[str, Any]], dm_null_all_ok: bool) -> bool:
    return bool(
        dm_null_all_ok and all(
            w_res["T_EN"] < nr["T_EN"] - 1.5
            and w_res["T_ML"] < nr["T_ML"] - 1.5
            and w_res["T_ML_med"] < nr["T_ML_med"] - 1.5
            and w_res["WL_p"] >= nr["WL_p"] - 0.05
            and w_res["OB_p_tok0_fixed"] >= nr["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= nr["EOS_p"] - 0.05
            for nr in null_rs
        )
    )


def run_strict_controls_p78(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P78Spec,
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

    _ev = lambda sp: eval_train36_p78(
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

    iso_spec = P78Spec(
        name=f"ISO_{w_spec.name}", mode="iso_four",
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fin_l2=t_fin_l2, ple_off=w_spec.ple_off,
    )
    r_iso = _ev(iso_spec)

    isorot_spec = P78Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_four",
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
        iso_fin_l2=t_fin_l2, iso_fin_drel=t_fin_dr, ple_off=w_spec.ple_off,
    )
    r_isorot = _ev(isorot_spec)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=78505)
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
def run_exact_8comp_dla_p78(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P78Spec],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    mlp_hc_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    """Critic #85 Hardened Part 0 DLA: runs strictly with `exact_m1=True` (ZERO cross-prompt bleed!)."""
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    track_hN = _spec_tracks_hN(spec)
    use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec); use_fin = _spec_uses_fin(spec)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l] if track_hN else None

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
            if is_dn and use_dn and hN_l is not None:
                ai_b, (aiN_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_l[bi], (hN_l[bi],), attn_hc_1p[L])
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                aiN_b = None
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            if is_dn:
                ao_b, ext, _ = _run_deltanet_p78(
                    lay.linear_attn, ai_b, aiN_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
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

        y_all, _ = _step_nl_opaque_p78(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, slens, dim=0))
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            if hN_l is not None:
                hN_l[bi] = hN_l[bi] + nl_inj.float()
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_out_raw = _compute_final_mixer_gain(engine, h_fin_4d)
    if use_fin:
        assert spec is not None and hN_l is not None
        g = float(spec.gamma)
        C8[7] = C8[7] * (1.0 - g)
        hN_4d = torch.stack([hN_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
        h_out_ref = h_out_raw - g * (G_fin * hN_4d).mean(dim=1)
    else:
        h_out_ref = h_out_raw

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
# 8. Part 3: Zero-Bleed Exact Live Audit (`p78` Hardened Graders + Non-Crashing Gate-0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_exact_p78(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P78Spec],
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
    track_hN = _spec_tracks_hN(spec)
    use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec)

    t_pf = time.time()
    seq_lens = [len(s) for s in p_ids_list]
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    hN_list = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_list] if track_hN else None

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, mf_N, hm_l, mj_l = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if is_dn and use_dn and hN_list is not None:
                ai_b, (aiN_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_list[bi], (hN_list[bi],), attn_hc_1p[L])
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
                aiN_b = None
            if is_dn:
                ao_b, _, _ = _run_deltanet_p78(lay.linear_attn, ai_b, aiN_b, caches[bi], conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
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

        y_all, _ = _step_nl_opaque_p78(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        for bi in range(B_orig):
            nl_inj = (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + nl_inj
            if hN_list is not None:
                hN_list[bi] = hN_list[bi] + nl_inj.float()

    step0_logits: List[torch.Tensor] = []
    cur_next: List[int] = []
    for bi in range(B_orig):
        hN_last = hN_list[bi][:, -1:, :] if hN_list is not None else None
        h_fin, _ = _apply_final_mixer_p78(engine, h_list[bi][:, -1:, :], hN_last, spec, per_row=False)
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
            h, h_N, _, _ = _step_layer_p78(
                lay, nl_blocks[L], h, h_N, pe, idx_m, conv_m, batched_cache, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
                exact_m1=True, per_row_hc=(B_cur > 1), need_stats=False,
            )

        h_fin, _ = _apply_final_mixer_p78(engine, h, h_N, spec, per_row=(B_cur > 1))
        lg_step = _linear_m1_exact(h_fin[:, 0, :], engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], tid: int, prev2: List[int],
    cache_live: Any, spec: Optional[P78Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; HC, R = int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    h_N = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hN(spec) else None
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        h, h_N, _, _ = _step_layer_p78(
            lay, nl_blocks[L], h, h_N, pe, idx_m, conv_m, cache_live, L, spec, dn_1p[L], attn_hc_1p[L], mlp_hc_1p[L],
            exact_m1=True, per_row_hc=False, need_stats=False,
        )
    h_fin, _ = _apply_final_mixer_p78(engine, h, h_N, spec, per_row=False)
    return _linear_m1_exact(h_fin[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], p_short: List[int], p_long: List[int],
    spec: Optional[P78Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
    eos_ids: set, pad_id: int, raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, [p_short, p_long], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, [p_short], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, [p_long], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, [ext_p], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [0], return_step0_logits=True)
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
def eval_pad2200_exact_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], pad_item: Dict[str, Any],
    spec: Optional[P78Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p78(engine, nl_blocks, [p_ids], spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p78(engine, nl_blocks, ti, p2, cr_live, spec, dn_1p, attn_hc_1p, mlp_hc_1p), dim=-1).cpu())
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
def score_eval_exact_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], items: List[Dict[str, Any]],
    spec: Optional[P78Spec], dn_1p: List[bool], attn_hc_1p: List[bool], mlp_hc_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    track_hN = _spec_tracks_hN(spec); use_dn = _spec_uses_dn(spec); use_nl = _spec_uses_nl(spec)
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

        for L in range(R):
            lay = engine.layers[L]
            is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, mf_N, hm_l, mj_l = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if is_dn and use_dn and hN_l is not None:
                    ai_b, (aiN_b,), ha_b, ainj_b = _hc_split_channels_p78(lay.attn_hyper_connection, h_l[bi], (hN_l[bi],), attn_hc_1p[L])
                else:
                    ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                    aiN_b = None
                if is_dn:
                    ao_b, _, _ = _run_deltanet_p78(lay.linear_attn, ai_b, aiN_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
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
            y_all, _ = _step_nl_opaque_p78(
                nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_N, dim=0) if use_nl else None),
                L, spec, need_stats=False, exact_m1=True,
            )
            y_sp = list(torch.split(y_all, slens, dim=0))
            for bi in range(Bc):
                nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                h_l[bi] = hm_l[bi] + nl_inj
                if hN_l is not None:
                    hN_l[bi] = hN_l[bi] + nl_inj.float()

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                hN_p = hN_l[bi][:, pos : pos + 1, :] if hN_l is not None else None
                hf_p, _ = _apply_final_mixer_p78(engine, h_l[bi][:, pos : pos + 1, :], hN_p, spec, per_row=False)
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
            "top1": tok.decode([top1_map[(p_si, p0)]]),
        }
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]


@torch.no_grad()
def run_v17_socratic_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P78Spec,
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
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, p_ids_l, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p78(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P78Spec, rev_spec: P78Spec,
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
    g0 = _verify_gate0_tight_p78(engine, nl_blocks, g0_p_short, g0_p_long, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p78(engine, nl_blocks, eval_suite + fp_items, spec, dn_1p, attn_hc_1p, mlp_hc_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
    w_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in w_rows if r["id"] in r4_ids), default=0.0), 4)
    w_e25["meta_leak_rate"] = round(sum(1 for r in w_rows if r["top1"].strip() in _META_OPENERS_P78) / max(1, len(w_rows)), 4)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    if rev_dual_ok and float(rev_p2_res["Core_p"]) >= 0.60:
        rev_rows = score_eval_exact_p78(engine, nl_blocks, eval_suite, rev_spec, dn_1p, attn_hc_1p, mlp_hc_1p)
        rev_e25 = _summarize_eval25(rev_rows)
        rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
    else:
        rev_e25 = {"skipped": True, "reason": f"rev_dual_ok={rev_dual_ok}, rev_Core_p={rev_p2_res['Core_p']}"}

    w_pad = eval_pad2200_exact_p78(engine, nl_blocks, pad_item, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [64] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, cal_pids, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p78(tp["id"], t_s, r4, len(g_i), cap_i)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i, cap_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :], cal_caps[len(td_probes) :]):
        r4 = compute_rep4(g_i)
        ok_fc, rsn_fc = grade_fict_cal_p77(fi["id"], t_s, r4, len(g_i), cap_i)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p78(engine, nl_blocks, all_pids, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id, all_caps)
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
        v17_soc = run_v17_socratic_p78(engine, nl_blocks, spec, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)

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
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for k, d_it in td_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}) | {d_it['text'][:85]!r}", flush=True)
    for k, d_it in fc_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}, cap={int(d_it['cap_hit'])}, r4={d_it['rep4']:.2f}) | {d_it['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 9. Mandatory Critic #85 Hardened `HC=4` CPU+GPU `--smoke` Verification Suite
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 78 mandatory Critic #85 hardened `HC=4` CPU verification suite...", flush=True)
    torch.manual_seed(7801)

    # 1. Extended AST Component-Blind Firewall + Zero-Oracle Signature!
    for fn in (
        build_p78_preregistered_candidates, _norm_match_vec,
        _step_nl_opaque_p78, _step_layer_p78, _apply_final_mixer_p78,
    ):
        _assert_extended_component_blind_ast_p77(fn)
    assert list(inspect.signature(build_p78_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p78_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8
    assert_dense_mlp_swap_compatible(build_p78_preregistered_candidates)

    # 2. Dense-MLP + Gated-MLP Swap Test + Critic #85 Biased-Cone Sign-Asymmetric Heavy-Tailed Sanity + O(D) Covariance!
    D = 32
    dense_mlp = ToyDenseMLPBlock(D, 64)

    class _ToyGatedBlock(nn.Module):
        def __init__(self, d: int, h: int):
            super().__init__()
            self.w1 = nn.Linear(d, h, bias=False)
            self.w2 = nn.Linear(d, h, bias=False)
            self.w3 = nn.Linear(h, d, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w3(F.silu(self.w1(x)) * self.w2(x))

    gated_mlp = _ToyGatedBlock(D, 64)
    opaque_dense = OpaqueNLBlock(lambda x, _a, _e: dense_mlp(x))
    opaque_gated = OpaqueNLBlock(lambda x, _a, _e: gated_mlp(x))

    # Biased sign-asymmetric heavy-tailed cone (Critic #85: catches off-cone sign flips!)
    aniso = (10.0 ** torch.linspace(-1.5, 1.5, D)).view(1, D)
    cone_dir = F.normalize(torch.ones(1, D), dim=-1) * 2.0
    m_src_ht = (torch.randn(16, D) * 0.5 + cone_dir) * aniso
    m_N_ht = (torch.randn(16, D) * 0.4 + 0.5 * cone_dir) * aniso
    m_full_ht = m_src_ht + m_N_ht
    Q_od = _haar_ortho_layer(D, 78078, torch.device("cpu"))

    for blk_nm, opq in (("ToyDenseMLP", opaque_dense), ("ToyGatedMLP", opaque_gated)):
        yp = opq.forward(m_full_ht)
        sp_nl = P78Spec("nl65", "prov_nl", gamma=0.65)
        y_out, _ = _step_nl_opaque_p78(opq, m_full_ht, m_N_ht, 0, sp_nl)
        rat = float((y_out.norm(dim=-1) / yp.norm(dim=-1).clamp_min(1e-8)).mean().item())
        drel_v = float(((y_out - yp).norm(dim=-1) / yp.norm(dim=-1).clamp_min(1e-8)).mean().item())
        assert torch.isfinite(y_out).all() and 0.2 < rat < 2.0 and drel_v < 1.2, f"Biased-cone sanity failed on {blk_nm}: rat={rat}, drel={drel_v}"
        # Exact O(D) covariance
        opq_q = OpaqueNLBlock(lambda z, _a, _e, _o=opq: _o.forward(z @ Q_od) @ Q_od.T)
        y_q, _ = _step_nl_opaque_p78(opq_q, m_full_ht @ Q_od.T, m_N_ht @ Q_od.T, 0, sp_nl)
        err_od = float(((y_q - y_out @ Q_od.T).norm(dim=-1) / y_out.norm(dim=-1).clamp_min(1e-8)).max().item())
        assert err_od < 1e-4, f"O(D) covariance failed on {blk_nm}: {err_od}"

    # 3. Production-Kernel 2-Layer `HC=4` Mock Transformer WITH Non-None Mock `indexer`:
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
            self.d = d; self.hc = hc
            self.w = nn.Parameter(torch.softmax(torch.randn(hc), dim=0))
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
            # Control-only shadow slots (NEVER used by any candidate!)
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

    # Use 3 layers: `L=0 (FA)` -> `L=1 (DN)` -> `L=2 (FA)` so `h_N` is NON-ZERO entering `L=1 (DeltaNet)`!
    eng_m = _MockEngine(D, HC)
    sa0 = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=0)
    dn1 = _MockDeltaNet(D, hk=2, hv=4, dk=8, dv=8, layer_idx=1)
    sa2 = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=2)
    lays = [_MockLayer("full_attention", sa0, D, HC), _MockLayer("linear_attention", dn1, D, HC), _MockLayer("full_attention", sa2, D, HC)]
    nl_list = [
        opaque_gated,
        OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_aff.T) * 0.25),
        OpaqueNLBlock(lambda x, _a, _e: dense_mlp(x) * 0.25),
    ]
    x_seq6 = torch.randn(1, 6, HC * D); x_seq4 = torch.randn(1, 4, HC * D)
    act6 = torch.ones((1, 6), dtype=torch.bool)

    def _run_3L(x_in: torch.Tensor, sp: Optional[P78Spec], cache: Optional[_MockCache] = None, am4: Optional[torch.Tensor] = None, need_st: bool = False):
        h = x_in.clone()
        hN = torch.zeros_like(h, dtype=torch.float32) if _spec_tracks_hN(sp) else None
        dn_l2, dn_dr, nl_l2, nl_dr = [], [], [], []
        for L_i, ly in enumerate(lays):
            idx_m = am4 if (am4 is not None and ly.layer_type == "full_attention") else None
            h, hN, sta, stn = _step_layer_p78(
                ly, nl_list[L_i], h, hN, (None, None), idx_m, None, cache, L_i, sp,
                dn_1p_L=False, attn_hc_1p_L=False, mlp_hc_1p_L=False,
                act_bt=(act6 if need_st else None), exact_m1=True, need_stats=need_st,
            )
            if ly.layer_type == "linear_attention":
                dn_l2.append(sta["l2"]); dn_dr.append(sta["delta_rel"])
            nl_l2.append(stn["l2"]); nl_dr.append(stn["delta_rel"])
        h_fin, stf = _apply_final_mixer_p78(eng_m, h, hN, sp, per_row=(x_in.shape[0] > 1))
        return h_fin, (dn_l2, dn_dr, nl_l2, nl_dr, stf["l2"], stf["delta_rel"])

    test_specs = (
        P78Spec("pdn100", "prov_dn", gamma=1.00),
        P78Spec("pnl65", "prov_nl", gamma=0.65),
        P78Spec("pdual80", "prov_dual", gamma=0.80),
        P78Spec("pfull70", "prov_full", gamma=0.70),
    )
    h_raw_ref, _ = _run_3L(x_seq6, None)
    for sp_chk in test_specs:
        # (a) Exact identity at gamma == 0.0
        h_id, _ = _run_3L(x_seq6, P78Spec("id", sp_chk.mode, gamma=0.0))
        assert float((h_raw_ref - h_id).abs().max().item()) < 1e-6, f"{sp_chk.mode} identity failed!"

        # (b) 3-Layer 4-Object (`FA`, `DN`, `NL`, `FIN`) Target-Locked `REV` & `NULL3` `dual_matched == True`!
        _, (c_dn_l2, c_dn_dr, c_nl_l2, c_nl_dr, c_f_l2, c_f_dr) = _run_3L(x_seq6, sp_chk, need_st=True)
        t_dn_l2 = torch.tensor([1.0, c_dn_l2[0], 1.0]); t_dn_dr = torch.tensor([0.0, c_dn_dr[0], 0.0])
        t_nl_l2 = torch.tensor(c_nl_l2); t_nl_dr = torch.tensor(c_nl_dr)
        for ctrl_sp in (
            dataclasses.replace(sp_chk, reverse=True, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
        ):
            _, (k_dn_l2, k_dn_dr, k_nl_l2, k_nl_dr, k_f_l2, k_f_dr) = _run_3L(x_seq6, ctrl_sp, need_st=True)
            assert dual_metric_match_check_p74(c_dn_l2, c_dn_dr, k_dn_l2, k_dn_dr)["dual_matched"], f"DN dual failed on {ctrl_sp.name}"
            assert dual_metric_match_check_p74(c_nl_l2, c_nl_dr, k_nl_l2, k_nl_dr)["dual_matched"], f"NL dual failed on {ctrl_sp.name}"
            assert dual_metric_match_check_p74([c_f_l2], [c_f_dr], [k_f_l2], [k_f_dr])["dual_matched"], f"FIN dual failed on {ctrl_sp.name}"
        h_jit, _ = _run_3L(x_seq6, dataclasses.replace(sp_chk, jitter_seed=78505))
        assert torch.isfinite(h_jit).all()

        # (c) Production-Kernel Semigroup Parity (`T=6 == T=3 + 3x T=1` `< 1e-5` FP32) for candidate + cached `REV` + `NULL3`!
        for run_sp in (
            sp_chk,
            dataclasses.replace(sp_chk, reverse=True, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_fin_l2=c_f_l2, iso_fin_drel=c_f_dr),
        ):
            h_full, _ = _run_3L(x_seq6, run_sp)
            c_b1 = _MockCache()
            h_pf, _ = _run_3L(x_seq6[:, :3], run_sp, cache=c_b1)
            outs_c = [h_pf]
            for step in range(3, 6):
                h_st, _ = _run_3L(x_seq6[:, step : step + 1], run_sp, cache=c_b1)
                outs_c.append(h_st)
            err_sg = float((h_full - torch.cat(outs_c, dim=1)).abs().max().item())
            assert err_sg < 1e-5, f"PRODUCTION-KERNEL semigroup parity failed for {run_sp.name} (rev={run_sp.reverse}, null={run_sp.null_seed}): {err_sg}"

        # (d) Left-padded `B=2 == B=1` zero-bleed (`< 1e-5` FP32) WITH non-None mock `indexer`!
        c0 = _MockCache(); _ = _run_3L(x_seq4, sp_chk, cache=c0)
        c1 = _MockCache(); _ = _run_3L(x_seq6, sp_chk, cache=c1)
        c_bat = _MockCache()
        for lid in (0, 2):
            k0, v0 = c0.kv[lid]; k1, v1 = c1.kv[lid]
            c_bat.kv[lid] = (torch.cat([F.pad(k0, (0, 0, 2, 0)), k1], dim=0), torch.cat([F.pad(v0, (0, 0, 2, 0)), v1], dim=0))
        c_bat.rec[1] = torch.cat([c0.rec[1], c1.rec[1]], dim=0)
        c_bat.conv_states[1] = torch.cat([c0.conv_states[1], c1.conv_states[1]], dim=0)
        x_next = torch.randn(2, 1, HC * D)
        am4 = torch.zeros((2, 1, 1, 7), dtype=torch.float32); am4[0, :, :, :2] = float("-inf")
        hb, _ = _run_3L(x_next, sp_chk, cache=c_bat, am4=am4)
        hr0, _ = _run_3L(x_next[0:1], sp_chk, cache=c0)
        err_zb = float((hb[0:1] - hr0).abs().max().item())
        assert err_zb < 1e-5, f"PRODUCTION-KERNEL left-pad B=2==B=1 zero-bleed failed for {sp_chk.name}: {err_zb}"

    print("[SMOKE] ALL Phase 78 Critic #85 hardened `HC=4` CPU checks PASSED (extended AST, Dense+Gated biased-cone Swap, "
          "O(D) <1e-4, 3L 4-object target-locked REV/NULL3 dual=True, zero-side-cache PROV-DN/NL/DUAL/FULL B=2==B=1 & T>1==T=1 <1e-5)!", flush=True)


# ---------------------------------------------------------------------------
# 10. Main GPU Runner (Target ~5.0-6.0 min End-to-End on Locked `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 78: Component-Blind Causal Provenance Contraction (PROV)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase78_causal_provenance_contraction.json")
    ap.add_argument("--resume_p3", type=str, default="")
    ap.add_argument("--resume_p0", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(78)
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

    # STRICT ZERO-ORACLE-LEAK: Freeze all 8 Component-Blind `PROV` candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p78_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p78_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-PLE, zero-calibration, zero-side-cache PROV candidates!", flush=True)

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
                "phase": "phase78_causal_provenance_contraction",
                "component_blind_firewall": True,
                "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "zero_calibration": True, "zero_side_cache": True, "n_candidates": len(cands)},
            }

            # --- PART 1b: Zero-Bleed (`exact_m1=True`) 4-Way Provenance, Matched Triple, & `probes120` ---
            print("[PART 1b] Running Zero-Bleed (`exact_m1=True`) 4-Way Provenance, NL Counterfactual, Pre-Conv Parity, & probes120...", flush=True)
            p1b_on = run_p78_part1b_4way_provenance_and_nl(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, mlp_hc_1p, ple_off=False)
            p1b_off = run_p78_part1b_4way_provenance_and_nl(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, mlp_hc_1p, ple_off=True)
            p1b_x_on = run_p78_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, mlp_hc_1p, pad_id, ple_off=False)
            p1b_x_off = run_p78_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, mlp_hc_1p, pad_id, ple_off=True)
            out_doc["part1b_xray"] = {"dla_ple_on": p1b_on, "dla_ple_off": p1b_off, "p120_ple_on": p1b_x_on, "p120_ple_off": p1b_x_off}
            _atomic_json_save(out_path, out_doc)

            for tag, dp in (("PLE=ON", p1b_on), ("PLE=OFF", p1b_off)):
                print(f"  [1b-i 4-Way Provenance {tag}] ({dp['elapsed_s']}s) err={dp['conservation']}:", flush=True)
                for g in ("T_EN", "T_ML", "WL", "OB", "EOS", "TD1", "TD1_FP", "PAD2200"):
                    dn = dp["dn_ps_4way"]["by_group"][g]; sw = dp["dn_sw_4way"]["by_group"][g]
                    fa = dp["fa_past_4way"]["by_group"][g]; pc = dp["dn_preconv_vs_postconv"]["by_group"][g]
                    nl = dp["nl_prov_counterfactual_dla"]["by_group"][g]
                    print(f"    {g:8s}: DN_PS(FA={dn['FA']:+5.2f},DN={dn['DN']:+5.2f},N={dn['N']:+5.2f},EX={dn['EXACT']:+5.2f}|pc={pc['preconv_src']:+5.2f},lc={pc['postconv_src']:+5.2f}) "
                          f"SW(N={sw['N']:+5.2f}/EX={sw['EXACT']:+5.2f}) | FA(FA={fa['FA']:+5.2f},N={fa['N']:+5.2f},EX={fa['EXACT']:+5.2f}) "
                          f"| NL_CF(raw={nl['Raw_NL']:+5.2f},g50={nl['NL_g50']:+5.2f},g100={nl['NL_g100']:+5.2f},N={nl['NL_N_only']:+5.2f})", flush=True)
                for km in ("CN4_OB_Mars_Quito", "TD1_ClosedBook_Lookup", "PAD_2200"):
                    if km in dp["dn_ps_4way"]["key_items"]:
                        print(f"    [Quito Triple {tag}] {km:22s}: DN_PS={dp['dn_ps_4way']['key_items'][km]} pc={dp['dn_preconv_vs_postconv']['key_items'][km]} FA={dp['fa_past_4way']['key_items'][km]}", flush=True)

            # --- PART 2: Shootout (`Raw`, `Raw_PLE_OFF`, 8 Frozen `PROV` Candidates, `PLE=OFF`, 4-Object Target-Locked Controls, Raw+Winner `M1-PARITY`) ---
            print("[PART 2] Running TRAIN-36 Shootout (8 Frozen 1-DOF PROV Candidates + PLE=OFF + 4-Object Controls + Raw/Winner M1)...", flush=True)
            t_p2 = time.time(); p2_res: Dict[str, Any] = {}
            raw_res = eval_train36_p78(engine, nl_blocks, batch_t36, None, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            raw_norms = raw_res["h_fin_norms"]
            raw_po = eval_train36_p78(engine, nl_blocks, batch_t36, P78Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n)
            raw_po_norms = raw_po["h_fin_norms"]
            p2_res["Raw_35B"] = raw_res; p2_res["Raw_35B_PLE_OFF"] = raw_po
            print(f"  [P2] Raw_35B        : Core={raw_res['Core_p']:.3f} Irred={raw_res['Irred_Core_p']:.3f} WL={raw_res['WL_p']:.3f} OB0f={raw_res['OB_p_tok0_fixed']:.3f} EOS={raw_res['EOS_p']:.3f}(ne={raw_res['non_eos_p_eos']:.3f}) meta={raw_res['meta_leak_rate']:.2f} T_EN={raw_res['T_EN']:+.2f} T_ML={raw_res['T_ML']:+.2f}(med={raw_res['T_ML_med']:+.2f}) Bal={raw_res['Triv_Bal']:+.2f}", flush=True)
            print(f"  [P2] Raw_35B_PLE_OFF: Core={raw_po['Core_p']:.3f} Irred={raw_po['Irred_Core_p']:.3f} WL={raw_po['WL_p']:.3f} OB0f={raw_po['OB_p_tok0_fixed']:.3f} EOS={raw_po['EOS_p']:.3f}(ne={raw_po['non_eos_p_eos']:.3f}) meta={raw_po['meta_leak_rate']:.2f} T_EN={raw_po['T_EN']:+.2f} T_ML={raw_po['T_ML']:+.2f}(med={raw_po['T_ML_med']:+.2f}) Bal={raw_po['Triv_Bal']:+.2f}", flush=True)

            raw_m1 = eval_train36_p78(engine, nl_blocks, batch_t36, None, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n, exact_m1=True)
            raw_m1_diff = {k: round(abs(float(raw_m1[k]) - float(raw_res[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            print(f"  [M1-BASE] Raw_35B   : max_diff={max(raw_m1_diff.values()):.4f} {raw_m1_diff}", flush=True)

            for c in cands:
                rc = eval_train36_p78(engine, nl_blocks, batch_t36, c, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n)
                p2_res[c.name] = rc
                print(f"  [P2] {c.name:21s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) meta={rc['meta_leak_rate']:.2f} "
                      f"T_EN={rc['T_EN']:+.2f} T_ML={rc['T_ML']:+.2f}(med={rc['T_ML_med']:+.2f}) Bal={rc['Triv_Bal']:+.2f} maxT={rc['max_triv_m']:+.2f}({rc['worst_triv_id']}) "
                      f"drel(DN={rc['mean_dn_drel']:.2f},NL={rc['mean_nl_drel']:.2f},F={rc['fin_drel']:.2f}) hR(C={rc['h_fin_norm_ratio']['Core']:.2f},T={rc['h_fin_norm_ratio']['Triv']:.2f}) elig={int(rc['elig_rcm'])}", flush=True)

            # Mandatory `PLE=OFF` parity check on best representative of EACH of the 4 subfamilies
            p2_ple_off: Dict[str, Any] = {}
            for fam_cands in (
                ["P78_A_PROVDN_g60", "P78_B_PROVDN_g100"],
                ["P78_C_PROVNL_g35", "P78_D_PROVNL_g65"],
                ["P78_E_PROVDUAL_g50", "P78_F_PROVDUAL_g80"],
                ["P78_G_PROVFULL_g45", "P78_H_PROVFULL_g70"],
            ):
                best_f = min(fam_cands, key=lambda n: (0 if p2_res[n]["elig_rcm"] else 1, -p2_res[n]["Irred_Core_p"] if p2_res[n]["Irred_Core_p"] < 0.85 else 0.0, p2_res[n]["Triv_Bal"]))
                sp_po = dataclasses.replace(cands_by_name[best_f], name=f"{best_f}_PLE_OFF", ple_off=True)
                r_po = eval_train36_p78(engine, nl_blocks, batch_t36, sp_po, dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_po_norms, o04_ir_n_ids=o04_ir_n)
                p2_ple_off[sp_po.name] = r_po
                print(f"  [P2 PLE=OFF] {sp_po.name:29s}: Core={r_po['Core_p']:.3f} Irred={r_po['Irred_Core_p']:.3f} WL={r_po['WL_p']:.3f} OB0f={r_po['OB_p_tok0_fixed']:.3f} EOS={r_po['EOS_p']:.3f} meta={r_po['meta_leak_rate']:.2f} T_EN={r_po['T_EN']:+.2f} T_ML={r_po['T_ML']:+.2f}(med={r_po['T_ML_med']:+.2f}) Bal={r_po['Triv_Bal']:+.2f}", flush=True)

            cand_names = [c.name for c in cands]
            w_name = pick_part2_winner_p66(p2_res, cand_names)
            w_mode = cands_by_name[w_name].mode
            other_names = [k for k in cand_names if cands_by_name[k].mode != w_mode]
            runner_name = pick_part2_winner_p66(p2_res, other_names) if other_names else None
            ctrl_names = [w_name] + ([runner_name] if runner_name else [])

            controls_out: Dict[str, Any] = {}
            for cn in ctrl_names:
                ct = run_strict_controls_p78(engine, nl_blocks, batch_t36, cands_by_name[cn], p2_res[cn], dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_norms, o04_ir_n)
                controls_out[cn] = {k: v for k, v in ct.items() if k != "rev_spec"}
                g = ct["gate"]
                print(f"  [CTRL] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(Core={ct['rev_l2m']['Core_p']:.3f},dual4={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                      f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(Core={ct['null3_mean']['Core_p']:.3f},each_dual4={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
                      f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
                      f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual4={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                      f"J05={g['jitter05_stable']}(dTML={ct['jitter05']['dT_ML']},maxD={ct['jitter05']['max_item_delta']})", flush=True)

            w_m1 = eval_train36_p78(engine, nl_blocks, batch_t36, cands_by_name[w_name], dn_1p, attn_hc_1p, mlp_hc_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, raw_hfin_norms=raw_norms, o04_ir_n_ids=o04_ir_n, exact_m1=True)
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

        # --- PART 0: Zero-Bleed (`exact_m1=True`) Exact 8-Component DLA + Critic #85 Cross-Check Assert! ---
        print("[PART 0] Running Zero-Bleed (`exact_m1=True`) Exact 8-Component Conserved DLA...", flush=True)
        dla_targets: List[Tuple[str, Optional[P78Spec]]] = [
            ("Raw_35B", None),
            ("Raw_35B_PLE_OFF", P78Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
            (w_name, cands_by_name[w_name]),
            (f"{w_name}_PLE_OFF", dataclasses.replace(cands_by_name[w_name], name=f"{w_name}_PLE_OFF", ple_off=True)),
        ]
        if runner_name and runner_name != w_name:
            dla_targets.append((runner_name, cands_by_name[runner_name]))
        out_doc["part0_dla8_exact3term"] = {}
        for dnm, dsp in dla_targets:
            d_r = run_exact_8comp_dla_p78(engine, nl_blocks, dsp, dn_1p, attn_hc_1p, mlp_hc_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            out_doc["part0_dla8_exact3term"][dnm] = d_r
            gm = d_r["group_margin_dla"]
            print(f"  [DLA] {dnm:28s} err=({d_r['conservation']['total_rel_err']},{d_r['conservation']['dn_norm_err']}) | "
                  f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
                  f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
                  f"OB(DN_PS={gm['OB']['DN_PastSurvive']:+.2f},FA={gm['OB']['FullAttn_Tot']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
                  f"PAD2200(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},NL={gm['PAD2200']['NL_Block']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})", flush=True)

        # Critic #85 Mandatory Cross-Check Assert: `max |Part1b_Raw - Part0_Raw| < 0.02` across ALL 9 regimes (ON & OFF)!
        if "part1b_xray" in out_doc:
            max_p1b_p0_diff = 0.0
            for p1_k, p0_k in (("dla_ple_on", "Raw_35B"), ("dla_ple_off", "Raw_35B_PLE_OFF")):
                p1_dn = out_doc["part1b_xray"][p1_k]["dn_ps_4way"]["by_group"]
                p1_fa = out_doc["part1b_xray"][p1_k]["fa_past_4way"]["by_group"]
                p1_nl = out_doc["part1b_xray"][p1_k]["nl_prov_counterfactual_dla"]["by_group"]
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

    # --- PART 3: Full Zero-Bleed Exact Live Audit (`p78` Hardened Graders + Non-Crashing Gate-0) ---
    print("[PART 3] Running Tightened 6-Pair Non-Stopping Gate-0 & Full Exact Live Audit (`p78` Graders)...", flush=True)
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)
    raw_g0 = _verify_gate0_tight_p78(engine, nl_blocks, g0_p_short, g0_p_long, None, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id)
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
        out_doc["part3_live_audit"]["audits"][an] = run_full_part3_audit_p78(
            engine, nl_blocks, sp, rev_sp, p2_res_map[an], rev_p2, rev_dual_ok,
            raw_g0, g0_p_short, g0_p_long, eval_suite, fp_items, pad_item,
            triv_items, arith8, td_probes, fict_probes, enc_suite, dn_1p, attn_hc_1p, mlp_hc_1p, eos_ids, pad_id,
        )
        _atomic_json_save(out_path, out_doc)

    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 78 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
