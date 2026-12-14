#!/usr/bin/env python3
"""
Phase 77: Component-Blind Causal Transport Innovation & Householder Reflection Geometry (`CI-NL`)

Synthesizes Blind Loop 69 (`Shonu Visionary #77` <-> `Blind Critic #84`) directly from raw
Phase 75-76 GPU evidence under the Hard Dense-MLP Swap Test (`GEMINI.md`):

  1. ONE Tight Unified Emergent Law (1 DOF `gamma`, 0 Text, 0 PLE, 0 SGD, 0 Calibration, 0 Side-Cache):
       At every layer L in {0..39} and token t, compare the physically sealed `OpaqueNLBlock` F_L(m_post)
       against its causal zero-transport reference `m_ref` (`m_pre = HC(ha)` or `m_self = HC(ha + a_self)`)
       AND its exact norm-preserving Householder Reflection across `m_ref`:
         m_anti = R_{m_ref}(m_post) = 2 <m_post, u_hat> u_hat - m_post = m_par - m_perp
       yielding the exact 3-term Causal Multipole Identity (0.000000 error):
         F_L(m_post) == y_0 + y_odd_H + y_curv_H
       Realized in THREE 1-DOF forms, each running in ONE fused `2*N` call (`1x` NF4 dequantization!):
         - `CI-ORTH` (`P77_A/B`, `P77_G`): y_post - gamma * Pi_{F_L(m_ref)}(y_post)   [contractive, scale-invariant]
         - `CI-DIFF` (`P77_C/D`):          y_post - gamma * F_L(m_ref)                [direct causal innovation]
         - `CI-HOUSE` (`P77_E/F`, `P77_H`): (1 - gamma/2) F_L(m_post) - (gamma/2) F_L(R_{m_ref}(m_post))
           [kills BOTH 0th-order autistic prior `y_0` AND 2nd-order nonlinear collision `y_curv_H` in 1 DOF!]

  2. High-Leverage Component-Blind Part 1b X-Ray Probes (`PLE=ON` & `PLE=OFF`):
       - 1b-i:  Exact 3-term Causal Multipole DLA (`y_0`, `y_innov`, `y_odd_H`, `y_even_H`, `y_curv_H`,
                `CI-ORTH`, `CI-DIFF`, `CI-HOUSE`, `CI-NOPAST`), split of `NL_pre_attn`/`NL_attn_innov`
                by `10 FullAttn` vs `30 DeltaNet` layers, 40L depth profile, AND norm-matched `F(-m)` ratio!
       - 1b-ii: Exact `< 0.01`-conserved 3-way linear residual-origin provenance (`Embed+PLE` vs `Attn_Cum`
                vs `NL_Cum`) of `DeltaNet` `DN_PastSurvive` and `FullAttn` `FA_Past` across all 9 regimes
                PLUS matched-entity Open-Book vs Closed-Book (`CN4_OB_Mars_Quito` vs `TD1`/`PAD2200`)!
       - 1b-iii: Deconfounded `probes120` X-Ray (`6` canaries `== 0.500000`) for 3 causal-innovation observables:
                `nl_ci_cos_pre`, `nl_ci_odd_frac`, `nl_ci_innov_ratio`.

  3. Full Blind Critic #84 Hardening:
       - `p77` upgraded graders (`classify_trivia_response_p77`, `grade_tool_decision_p77`, `grade_fict_cal_p77`).
       - Extended AST firewall (including `hasattr`, `setattr`, `importlib`).
       - Baseline `Raw_35B` AND Winner `M1-PARITY`; group-stratified `drel`/`cos` (`drel_sel_ratio`);
         `Irred_Core_p = mean(WL_p, OB_p_tok0_fixed, EOS_p)`; `meta_leak_rate` on direct-answer items;
         outlier-proof `T_ML_med`/`T_ML_max`; target-locked `REV`, all 3 `NULL3` seeds, `ISOROT` (`dual_matched=True`).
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
    classify_trivia_response_p77,
    compute_energy_weighted_layer_stats,
    dual_metric_match_check_p74,
    eval_nl_blackbox_exact,
    grade_fict_cal_p77,
    grade_tool_decision_p77,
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


# ---------------------------------------------------------------------------
# 1. Physically Opaque Nonlinear Block Firewall (`OpaqueNLBlock`), AST Check, & Spec
# ---------------------------------------------------------------------------

class OpaqueNLBlock:
    """Physically seals the entire layer nonlinear block behind ONE black-box map `forward(x) -> dh_nl in R^D`."""

    def __init__(self, fn: Callable[[torch.Tensor, Optional[torch.Tensor], bool], torch.Tensor]):
        self._fn = fn

    def forward(
        self,
        x_in: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        exact_m1: bool = False,
    ) -> torch.Tensor:
        return self._fn(x_in, active_mask, exact_m1)


def wrap_engine_opaque_nl_blocks(engine: Any) -> List[OpaqueNLBlock]:
    blocks: List[OpaqueNLBlock] = []
    for L, lay in enumerate(engine.layers):
        def _make_fn(_lay: Any, _L: int) -> Callable[[torch.Tensor, Optional[torch.Tensor], bool], torch.Tensor]:
            return lambda x_in, am, em1: eval_nl_blackbox_exact(engine, _lay, _L, x_in, active_mask=am, exact_m1=em1)
        blocks.append(OpaqueNLBlock(_make_fn(lay, L)))
    return blocks


def _assert_extended_component_blind_ast_p77(fn_or_mod: Any) -> None:
    """Critic #84 Hardened AST audit across identifiers, attrs, args, aliases, AND reflective/importlib string calls."""
    src = inspect.getsource(fn_or_mod)
    tree = ast.parse(src)
    banned = (
        "expert", "router", "swiglu", "door", "pole", "chorus", "spine0",
        "exp_rlog", "gate_proj", "up_proj", "down_proj", "shared_expert",
        "top_k", "moe_", "lane_idx",
    )
    bad: List[str] = []

    def _chk(s: str, kind: str) -> None:
        sl = s.lower()
        for tok in banned:
            if tok in sl:
                bad.append(f"{kind}:{s}({tok})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            _chk(node.id, "Name")
        elif isinstance(node, ast.Attribute):
            _chk(node.attr, "Attr")
        elif isinstance(node, ast.arg):
            _chk(node.arg, "Arg")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _chk(node.name, type(node).__name__)
        elif isinstance(node, ast.alias):
            _chk(node.name, "Alias")
            if node.asname:
                _chk(node.asname, "AliasAs")
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in ("getattr", "hasattr", "setattr", "import_module", "__import__"):
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        _chk(a.value, f"{fn_name}_str")
    assert not bad, f"Component-Blind Extended AST Firewall VIOLATION: {sorted(set(bad))[:10]}"


@dataclasses.dataclass
class P77Spec:
    name: str
    mode: str
    # Strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks, ZERO side-cache):
    #   "raw"
    #   "ci_orth"         (Law 1a: y_post - gamma * Pi_{F_L(m_pre)}(y_post))
    #   "ci_diff"         (Law 1b: y_post - gamma * F_L(m_pre))
    #   "ci_house"        (Law 1c: (1 - gamma/2) F_L(m_post) - (gamma/2) F_L(R_{m_pre}(m_post)))
    #   "ci_nopast_orth"  (Law 1d: y_post - gamma * Pi_{F_L(m_self)}(y_post))
    #   "ci_nopast_house" (Law 1e: (1 - gamma/2) F_L(m_post) - (gamma/2) F_L(R_{m_self}(m_post)))
    #   "iso_twoobj"      (Exact per-layer L2 scaling on FA + DN + NL)
    #   "isorot_twoobj"   (Exact Dual-Metric l2 + delta_rel Haar rotation on FA + DN + NL)
    gamma: float = 0.0        # exact identity at 0.0 across ALL 5 CI-NL modes!
    reverse: bool = False
    null_seed: Optional[int] = None
    jitter_seed: Optional[int] = None
    ple_off: bool = False
    # Target-locked per-layer `(l2, drel)` vectors (guarantees `dual_matched = True` across all 40L!)
    iso_fa_gpu: Optional[torch.Tensor] = None
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_nl_gpu: Optional[torch.Tensor] = None
    iso_fa_drel_gpu: Optional[torch.Tensor] = None
    iso_dn_drel_gpu: Optional[torch.Tensor] = None
    iso_nl_drel_gpu: Optional[torch.Tensor] = None


_CI_MODES = ("ci_orth", "ci_diff", "ci_house", "ci_nopast_orth", "ci_nopast_house")
_CI_NOPAST_MODES = ("ci_nopast_orth", "ci_nopast_house")
_CI_HOUSE_MODES = ("ci_house", "ci_nopast_house")


def _spec_uses_ci(spec: Optional[P77Spec]) -> bool:
    return spec is not None and spec.mode in _CI_MODES and abs(float(spec.gamma)) > 1e-9


def _spec_needs_self_split(spec: Optional[P77Spec]) -> bool:
    return spec is not None and spec.mode in _CI_NOPAST_MODES and abs(float(spec.gamma)) > 1e-9


def _is_active_op(spec: Optional[P77Spec]) -> bool:
    if spec is None or spec.mode == "raw":
        return False
    if spec.mode in ("iso_twoobj", "isorot_twoobj"):
        return True
    return _spec_uses_ci(spec)


# ---------------------------------------------------------------------------
# 2. Exact Target-Locked Control Matcher & Causal Householder Primitives
# ---------------------------------------------------------------------------

def _match_target_l2_drel(
    y_raw: torch.Tensor,
    d_dir: torch.Tensor,
    target_l2: float,
    target_drel: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Closed-form Law-of-Cosines exact target matcher:
      Constructs `y_ctrl = a * y_raw + b * ||y_raw|| * unit_perp(d_dir, y_raw)` such that:
        `||y_ctrl|| / ||y_raw|| == target_l2`  AND  `||y_ctrl - y_raw|| / ||y_raw|| == target_drel`
      identically at every token & layer (`max_l2_drift < 1e-4`, `drel p10/med/p90 == 1.000`).
    """
    L2 = float(target_l2)
    DR = float(target_drel)
    if DR < 1e-7:
        return (y_raw.float() * L2).to(y_raw.dtype)
    yr = y_raw.float()
    r = yr.norm(dim=-1, keepdim=True)
    u = yr / r.clamp_min(eps)
    df = d_dir.float()
    dfn = df.norm(dim=-1, keepdim=True)
    t = df - (df * u).sum(dim=-1, keepdim=True) * u
    tn = t.norm(dim=-1, keepdim=True)
    has_perp = tn > (eps + 1e-5 * dfn)
    t_hat = torch.where(has_perp, t / tn.clamp_min(eps), torch.zeros_like(t))
    dr_lo = abs(L2 - 1.0)
    dr_hi = L2 + 1.0
    dr_c = min(max(DR, dr_lo), dr_hi)
    a = 0.5 * (1.0 + L2 * L2 - dr_c * dr_c)
    b = math.sqrt(max(0.0, L2 * L2 - a * a))
    y_out = torch.where(has_perp, a * yr + (b * r) * t_hat, L2 * yr)
    return y_out.to(y_raw.dtype)


def _householder_reflect(m_post: torch.Tensor, m_ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Exact norm-preserving Causal Householder Reflection across `m_ref`:
      `R_{m_ref}(m_post) = 2 <m_post, u_hat> u_hat - m_post = m_par - m_perp`
      Guarantees `||R(m_post)|| == ||m_post||`, `R(R(m_post)) == m_post`, and exact O(D) covariance!
    """
    mp = m_post.float()
    mr = m_ref.float()
    nr = mr.norm(dim=-1, keepdim=True)
    u = mr / nr.clamp_min(eps)
    dot = (mp * u).sum(dim=-1, keepdim=True)
    m_anti = 2.0 * dot * u - mp
    return torch.where(nr > eps, m_anti, mp).to(m_post.dtype)


def _ci_orth_core(y_post: torch.Tensor, y_ref: torch.Tensor, gamma: float, eps: float = 1e-8) -> torch.Tensor:
    """Contractive scale-invariant Causal Innovation Orthogonalization: `y_post - gamma * Pi_{y_ref}(y_post)`."""
    yp = y_post.float()
    yr = y_ref.float()
    yr2 = (yr * yr).sum(dim=-1, keepdim=True)
    proj_c = torch.where(yr2 > eps, (yp * yr).sum(dim=-1, keepdim=True) / yr2.clamp_min(eps), torch.zeros_like(yr2))
    return (yp - (float(gamma) * proj_c) * yr).to(y_post.dtype)


def _apply_ci_nl_op(
    y_post: torch.Tensor,
    y_cf: torch.Tensor,      # F_L(m_ref) for orth/diff; F_L(R_{m_ref}(m_post)) for house
    spec: P77Spec,
    L: int,
) -> torch.Tensor:
    """Applies `CI-ORTH`, `CI-DIFF`, or `CI-HOUSE` + exact target-locked `REV`, `NULL3`, & `JITTER05`."""
    D = int(y_post.shape[-1])
    mode = spec.mode
    g = float(spec.gamma)

    cf_in = y_cf
    if spec.jitter_seed is not None:
        Q_j = _haar_ortho_layer(D, int(spec.jitter_seed) * 10007 + L * 131 + 771, y_post.device)
        cf_in = _apply_norm_preserving_jitter05(y_cf.float(), Q_j).to(y_post.dtype)

    if mode in ("ci_orth", "ci_nopast_orth"):
        y_cand = _ci_orth_core(y_post, cf_in, g)
    elif mode == "ci_diff":
        y_cand = (y_post.float() - g * cf_in.float()).to(y_post.dtype)
    elif mode in _CI_HOUSE_MODES:
        y_cand = ((1.0 - 0.5 * g) * y_post.float() - (0.5 * g) * cf_in.float()).to(y_post.dtype)
    else:
        return y_post

    if spec.reverse or (spec.null_seed is not None):
        yr = y_post.float()
        yc = y_cand.float()
        d_cand = yc - yr
        rn = yr.norm(dim=-1).clamp_min(1e-8)
        loc_l2 = float((yc.norm(dim=-1) / rn).mean().item())
        loc_dr = float((d_cand.norm(dim=-1) / rn).mean().item())
        t_l2 = float(spec.iso_nl_gpu[L].item()) if spec.iso_nl_gpu is not None else loc_l2
        t_dr = float(spec.iso_nl_drel_gpu[L].item()) if spec.iso_nl_drel_gpu is not None else loc_dr
        if spec.reverse:
            return _match_target_l2_drel(y_post, -d_cand, t_l2, t_dr)
        assert spec.null_seed is not None
        Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 773, y_post.device)
        d_null = d_cand @ Q_n.T
        return _match_target_l2_drel(y_post, d_null, t_l2, t_dr)

    return y_cand


# ---------------------------------------------------------------------------
# 3. Unified Attention Kernels (`FullAttn` + `DeltaNet`, Exact Self/Past Split)
# ---------------------------------------------------------------------------

def _get_delta_rule_fns() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )
        return torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
    except ImportError:
        def _ref_gated_delta_rule(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
            g: torch.Tensor, beta: torch.Tensor, initial_state: Optional[torch.Tensor] = None,
            output_final_state: bool = False, use_qk_l2norm_in_kernel: bool = True,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            B, T, H_k, d_k = query.shape
            H_v, d_v = int(value.shape[2]), int(value.shape[3])
            rep = H_v // H_k
            qf = query.float(); kf = key.float(); vf = value.float()
            if use_qk_l2norm_in_kernel:
                qf = F.normalize(qf, p=2, dim=-1)
                kf = F.normalize(kf, p=2, dim=-1)
            qf = qf * (float(d_k) ** -0.5)
            if rep > 1:
                qf = qf.repeat_interleave(rep, dim=2)
                kf = kf.repeat_interleave(rep, dim=2)
            S = torch.zeros((B, H_v, d_k, d_v), device=query.device, dtype=torch.float32) if initial_state is None else initial_state.float().clone()
            outs = []
            for t in range(T):
                alp = torch.exp(g[:, t].float()).view(B, H_v, 1, 1)
                bet = beta[:, t].float().view(B, H_v, 1)
                S = S * alp
                kt = kf[:, t]; vt = vf[:, t]
                mem_k = torch.einsum("bhd,bhdv->bhv", kt, S)
                delta = bet * (vt - mem_k)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append(torch.einsum("bhd,bhdv->bhv", qf[:, t], S))
            out = torch.stack(outs, dim=1).to(value.dtype)
            return out, (S if output_final_state else None)
        return _ref_gated_delta_rule, _ref_gated_delta_rule


@torch.no_grad()
def _deltanet_exact_3term_at_pos(
    q_: torch.Tensor,        # [B, T, H_k, d_k]
    k_: torch.Tensor,        # [B, T, H_k, d_k]
    v_: torch.Tensor,        # [B, T, H_v, d_v]
    g_raw: torch.Tensor,     # [B, T, H_v]
    bet_raw: torch.Tensor,   # [B, T, H_v]
    pos_b: torch.Tensor,     # [B] token index
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraically exact 3-term DeltaNet decomposition at `pos_b`: `o_sw + o_ps + o_pe == cao[b, pos_b]`!"""
    torch_chunk_gated_delta_rule, _ = _get_delta_rule_fns()
    B, T, H_k, d_k = q_.shape
    H_v, d_v = int(v_.shape[2]), int(v_.shape[3])
    rep = H_v // H_k
    dev = q_.device
    b_idx = torch.arange(B, device=dev)

    qf = F.normalize(q_.float(), p=2, dim=-1) * (float(d_k) ** -0.5)
    kf = F.normalize(k_.float(), p=2, dim=-1)
    vf = v_.float()
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    t_grid = torch.arange(T, device=dev).unsqueeze(0)
    mask_keep = (t_grid < pos_b.unsqueeze(1))
    if bool(mask_keep.any().item()):
        g_prev = g_raw.float().masked_fill(~mask_keep.unsqueeze(-1), 0.0)
        b_prev = bet_raw.float().masked_fill(~mask_keep.unsqueeze(-1), 0.0)
        k_prev = k_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        v_prev = v_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        _, S_prev_raw = torch_chunk_gated_delta_rule(
            q_, k_prev, v_prev, g=g_prev, beta=b_prev, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        S_prev = torch.where((pos_b > 0).view(B, 1, 1, 1), S_prev_raw.float(), torch.zeros_like(S_prev_raw.float()))
    else:
        S_prev = torch.zeros((B, H_v, d_k, d_v), device=dev, dtype=torch.float32)

    qt = qf[b_idx, pos_b]; kt = kf[b_idx, pos_b]; vt = vf[b_idx, pos_b]
    alp_t = torch.exp(g_raw[b_idx, pos_b].float()); bet_t = bet_raw[b_idx, pos_b].float()
    qk = (qt * kt).sum(dim=-1)
    S_dec = S_prev * alp_t.unsqueeze(-1).unsqueeze(-1)
    o_sw = (bet_t * qk).unsqueeze(-1) * vt
    o_ps = torch.einsum("bhd,bhdv->bhv", qt, S_dec)
    mem_k = torch.einsum("bhd,bhdv->bhv", kt, S_dec)
    o_pe = -(bet_t * qk).unsqueeze(-1) * mem_k
    return o_sw, o_ps, o_pe


def _fullattn_apply_diag(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    q_chunk: int = 64,
) -> torch.Tensor:
    B, H_q, T_q, d_h = query_states.shape
    H_kv = int(key_states.shape[1]); T_kv = int(key_states.shape[2]); n_rep = H_q // H_kv
    K_rep_f = (key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states).float()
    a_diag = torch.zeros((B, H_q, T_q), device=query_states.device, dtype=torch.float32)
    kv_offset = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=query_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        sc = torch.matmul(query_states[:, :, q0:q1, :].float(), K_rep_f.transpose(-1, -2)) * float(scaling)
        if attn_mask_eff is not None:
            sc = sc + attn_mask_eff[:, :, q0:q1, :T_kv].float()
        elif T_q > 1:
            q_pos = (kv_offset + torch.arange(q0, q1, device=query_states.device)).view(1, 1, q1 - q0, 1)
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))
        w = torch.softmax(sc, dim=-1, dtype=torch.float32)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        qi = torch.arange(q1 - q0, device=query_states.device)
        ki = (kv_offset + q0 + qi).clamp(0, T_kv - 1)
        a_diag[:, :, q0:q1] = w[:, :, qi, ki]
    return a_diag


def _calc_vec_metrics_p77(
    y_eff: torch.Tensor,
    y_raw: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    core_mask: Optional[torch.Tensor] = None,
    triv_mask: Optional[torch.Tensor] = None,
    eos_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Critic #84 Upgraded Group-Stratified Vector Metrics: logs `l2`, `drel`, AND `cos` for ALL + Core/Triv/EOS!"""
    D = int(y_raw.shape[-1])
    ye = y_eff.reshape(-1, D).float()
    yr = y_raw.reshape(-1, D).float()
    if active_mask is not None:
        m = active_mask.reshape(-1).bool()
        ye_a = ye[m]; yr_a = yr[m]
    else:
        ye_a = ye; yr_a = yr
    if yr_a.numel() == 0:
        return {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    rn_a = yr_a.norm(dim=-1).clamp_min(1e-8)
    en_a = ye_a.norm(dim=-1)
    dn_a = (ye_a - yr_a).norm(dim=-1)
    cs_a = (ye_a * yr_a).sum(dim=-1) / (en_a.clamp_min(1e-8) * rn_a)
    out: Dict[str, float] = {
        "l2": float((en_a / rn_a).mean().item()),
        "delta_rel": float((dn_a / rn_a).mean().item()),
        "cos": float(cs_a.mean().item()),
    }
    rn_all = yr.norm(dim=-1).clamp_min(1e-8)
    en_all = ye.norm(dim=-1)
    dn_all = (ye - yr).norm(dim=-1)
    cs_all = (ye * yr).sum(dim=-1) / (en_all.clamp_min(1e-8) * rn_all)
    for k, msk in (("core", core_mask), ("triv", triv_mask), ("eos", eos_mask)):
        if msk is not None:
            mb = msk.reshape(-1).bool()
            if bool(mb.any().item()):
                out[f"l2_{k}"] = float((en_all[mb] / rn_all[mb]).mean().item())
                out[f"drel_{k}"] = float((dn_all[mb] / rn_all[mb]).mean().item())
                out[f"cos_{k}"] = float(cs_all[mb].mean().item())
    return out


def _run_fullattn_p77(
    sa: Any,
    x_full: torch.Tensor,
    pe: Tuple[Any, Any],
    idx_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P77Spec],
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

    if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        iso_mult = float(spec.iso_fa_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 779901 + L * 131, ao_raw.device)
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


def _run_deltanet_p77(
    la: Any,
    x_full: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P77Spec],
    dn_1p: bool = False,
    need_self_split: bool = False,
    return_3term_dla: bool = False,
    return_prov_cache: bool = False,
    dla_pos_b: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]], Dict[str, Any]]:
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

    if has_qwen4:
        hs = apply_mask_to_padding_states(x_full, attention_mask)
    else:
        hs = x_full * attention_mask.unsqueeze(-1).to(x_full.dtype) if (attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T)) else x_full

    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b)
    a = _lin(hs, la.in_proj_a)
    mqkv_pre = _lin(hs, la.in_proj_qkv)

    u_conv_live: Optional[torch.Tensor] = None
    if has_qwen4 and not getattr(la, "_is_mock", False):
        mqkv = causal_conv1d_forward(la.conv1d, mqkv_pre.transpose(1, 2), cache, la.layer_idx, activation=la.activation).transpose(1, 2)
        if return_prov_cache:
            mq_t = mqkv_pre.transpose(1, 2)
            kw = int(la.conv1d.weight.shape[-1])
            u_conv_live = F.conv1d(F.pad(mq_t, (kw - 1, 0)), la.conv1d.weight, bias=la.conv1d.bias, groups=mq_t.shape[1]).transpose(1, 2)
    else:
        mq_t = mqkv_pre.transpose(1, 2)
        kw = int(la.conv1d.weight.shape[-1])
        if cache is not None and hasattr(cache, "conv_states") and L in cache.conv_states:
            buf = torch.cat([cache.conv_states[L], mq_t], dim=-1)
        else:
            buf = F.pad(mq_t, (kw - 1, 0))
        if cache is not None and hasattr(cache, "conv_states"):
            cache.conv_states[L] = buf[:, :, -(kw - 1) :].clone()
        u_conv_live = F.conv1d(buf, la.conv1d.weight, bias=la.conv1d.bias, groups=mq_t.shape[1]).transpose(1, 2)
        mqkv = F.silu(u_conv_live)

    q_, k_, v_ = torch.split(mqkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    q_ = q_.reshape(B, T, -1, la.head_k_dim)
    k_ = k_.reshape(B, T, -1, la.head_k_dim)
    v_ = v_.reshape(B, T, -1, la.head_v_dim)
    bet_raw = b.sigmoid()
    g_raw = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
        pad_m_bt = (attention_mask == 0)
        bet_raw = bet_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        g_raw = g_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        k_ = k_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)
        v_ = v_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)

    # Recurrent state `S_t` is 100% UNMODIFIED across ALL Phase 77 laws (ZERO side-cache, exact semigroup!)
    rec_in = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    if rec_in is not None and T == 1:
        cao_eff, last_s = torch_recurrent_gated_delta_rule(
            q_, k_, v_, g=g_raw, beta=bet_raw, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        cao_eff, last_s = torch_chunk_gated_delta_rule(
            q_, k_, v_, g=g_raw, beta=bet_raw, initial_state=rec_in, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
        )
    if cache is not None and last_s is not None:
        cache.update_recurrent_state(last_s, la.layer_idx)

    u_raw = la.norm(cao_eff.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_raw = _lin(u_raw, la.out_proj)
    ao_eff = ao_raw

    iso_mult: Optional[float] = None
    if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        iso_mult = float(spec.iso_dn_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 779903 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)

    eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
    w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
    w_eff = (1.0 + w_n) if dn_1p else w_n
    norm_act_name = str(getattr(la.norm, "activation", "silu"))
    if has_qwen4 and norm_act_name in ACT2FN:
        act_fn = ACT2FN[norm_act_name]
    else:
        act_fn = torch.sigmoid if norm_act_name == "sigmoid" else F.silu

    ao_self: Optional[torch.Tensor] = None
    if need_self_split:
        # Exact zero-lag self-write term: `o_sw(t) = beta_t * (q_t . k_t) * v_t` projected with exact live norm gain!
        rep = int(v_.shape[2]) // int(q_.shape[2])
        qf = F.normalize(q_.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        kf = F.normalize(k_.float(), p=2, dim=-1)
        if rep > 1:
            qf = qf.repeat_interleave(rep, dim=2)
            kf = kf.repeat_interleave(rep, dim=2)
        qk = (qf * kf).sum(dim=-1)
        o_sw_bt = (bet_raw.float() * qk).unsqueeze(-1) * v_.float()
        inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        u_sw_bt = (o_sw_bt * inv_rms * w_eff * act_fn(z.float())).to(ao_raw.dtype).reshape(B, T, -1)
        ao_self = _lin(u_sw_bt, la.out_proj)
        if iso_mult is not None:
            ao_self = (ao_self.float() * iso_mult).to(ao_self.dtype)

    extra: Optional[Dict[str, Any]] = None
    if return_3term_dla or return_prov_cache:
        extra = {}
        inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        s_ng = inv_rms * w_eff * act_fn(z.float())  # [B, T, H_v, d_v] fp32
        W_op = la.out_proj.weight.float()
        b_op = la.out_proj.bias.float() if la.out_proj.bias is not None else None
        if return_prov_cache:
            assert u_conv_live is not None
            u_v = u_conv_live[:, :, 2 * la.key_dim :].float()
            v_live_flat = mqkv[:, :, 2 * la.key_dim :].float()
            safe_u = torch.where(u_v.abs() > 1e-6, u_v, torch.ones_like(u_v))
            g_act_v = torch.where(u_v.abs() > 1e-6, v_live_flat / safe_u, torch.zeros_like(u_v))
            extra.update({
                "q_": q_, "k_": k_, "v_": v_, "g_raw": g_raw, "bet_raw": bet_raw,
                "g_silu_v": g_act_v,
                "s_ng_last": s_ng[:, -1], "W_op": W_op, "b_op": b_op,
            })
        if return_3term_dla:
            t_idx = dla_pos_b if dla_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
            b_idx = torch.arange(B, device=x_full.device)
            o_sw, o_ps, o_pe = _deltanet_exact_3term_at_pos(q_, k_, v_, g_raw, bet_raw, t_idx)
            s_r = s_ng[b_idx, t_idx]
            u_ref = u_raw[b_idx, t_idx].float()
            u_rec = ((o_sw + o_ps + o_pe) * s_r).reshape(B, -1)
            u_err = float(((u_rec - u_ref).norm(dim=-1) / u_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
            a_sw = F.linear((o_sw * s_r).reshape(B, -1), W_op, b_op)
            a_ps = F.linear((o_ps * s_r).reshape(B, -1), W_op, None)
            a_pe = F.linear((o_pe * s_r).reshape(B, -1), W_op, None)
            extra.update({"ao_self_write": a_sw, "ao_past_survive": a_ps, "ao_past_erase": a_pe, "dn_norm_err": u_err})

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if active_mask_bt is not None:
        st.update(_calc_vec_metrics_p77(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, extra, st


# ---------------------------------------------------------------------------
# 4. Component-Blind Opaque `CI-NL` Step & Full Layer Step (`_step_layer_p77`)
# ---------------------------------------------------------------------------

def _step_nl_opaque_p77(
    nl_block: OpaqueNLBlock,
    m_post: torch.Tensor,            # [N, D]
    m_ref: Optional[torch.Tensor],   # [N, D] (pre-attn or self-only reference!)
    L: int,
    spec: Optional[P77Spec],
    active_mask_flat: Optional[torch.Tensor] = None,
    core_flat: Optional[torch.Tensor] = None,
    triv_flat: Optional[torch.Tensor] = None,
    eos_flat: Optional[torch.Tensor] = None,
    need_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    N, D = m_post.shape
    mode = spec.mode if spec is not None else "raw"

    if active_mask_flat is not None:
        idx_act = torch.nonzero(active_mask_flat, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(m_post), {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if idx_act.numel() < N:
            ya, sta = _step_nl_opaque_p77(
                nl_block,
                m_post.index_select(0, idx_act),
                (m_ref.index_select(0, idx_act) if m_ref is not None else None),
                L, spec, active_mask_flat=None,
                core_flat=(core_flat.index_select(0, idx_act) if core_flat is not None else None),
                triv_flat=(triv_flat.index_select(0, idx_act) if triv_flat is not None else None),
                eos_flat=(eos_flat.index_select(0, idx_act) if eos_flat is not None else None),
                need_stats=need_stats, exact_m1=exact_m1,
            )
            yf = torch.zeros_like(m_post)
            yf.index_copy_(0, idx_act, ya)
            return yf, sta

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or not _is_active_op(spec):
        y_raw = nl_block.forward(m_post, active_mask=None, exact_m1=exact_m1)
        return y_raw, st

    if mode == "iso_twoobj" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_post, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
    elif mode == "isorot_twoobj" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_post, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 779905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
    elif _spec_uses_ci(spec):
        assert m_ref is not None, f"CI-NL mode `{mode}` requires causal reference `m_ref`!"
        m_cf = _householder_reflect(m_post, m_ref) if mode in _CI_HOUSE_MODES else m_ref
        # SINGLE fused `2*N` forward pass (`1x` NF4 dequantization!)
        out2 = nl_block.forward(torch.cat([m_post, m_cf], dim=0), active_mask=None, exact_m1=exact_m1)
        y_raw, y_cf = out2[:N], out2[N:]
        y_eff = _apply_ci_nl_op(y_raw, y_cf, spec, L)
    else:
        y_raw = nl_block.forward(m_post, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw

    if need_stats:
        st.update(_calc_vec_metrics_p77(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, st


def _step_layer_p77(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    pe: Tuple[Any, Any],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P77Spec],
    dn_1p_L: bool,
    am_f: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
    per_row_hc: bool = False,
    need_nl_stats: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    B, T, _ = h.shape
    D = int(lay.attn_hyper_connection.hidden_size)
    is_dn = (lay.layer_type == "linear_attention")
    need_self = _spec_needs_self_split(spec)

    ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
    if is_dn:
        ao, ao_self, _, st_a = _run_deltanet_p77(
            lay.linear_attn, ai, cache, conv_m, L, spec, dn_1p=dn_1p_L, need_self_split=need_self,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
        )
    else:
        ao, ao_self, _, st_a = _run_fullattn_p77(
            lay.self_attn, ai, pe, idx_m, cache, L, spec, need_self_split=need_self,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
        )
    hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    if am_f is not None:
        hpa = hpa * am_f

    mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
    m_ref_flat: Optional[torch.Tensor] = None
    if _spec_uses_ci(spec):
        if need_self:
            assert ao_self is not None
            h_ref = ha + (ao_self.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
            if am_f is not None:
                h_ref = h_ref * am_f
        else:
            h_ref = ha
        mi_ref, _, _ = _hc_plain(lay.mlp_hyper_connection, h_ref, per_row=per_row_hc)
        m_ref_flat = mi_ref.reshape(B * T, D)

    y_nl_flat, st_nl = _step_nl_opaque_p77(
        nl_block, mi.reshape(B * T, D), m_ref_flat, L, spec,
        active_mask_flat=(act_bt.reshape(-1) if act_bt is not None else None),
        core_flat=(core_bt.reshape(-1) if core_bt is not None else None),
        triv_flat=(triv_bt.reshape(-1) if triv_bt is not None else None),
        eos_flat=(eos_bt.reshape(-1) if eos_bt is not None else None),
        need_stats=need_nl_stats, exact_m1=exact_m1,
    )
    h_out = hm + (y_nl_flat.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    if am_f is not None:
        h_out = h_out * am_f
    return h_out, st_a, st_nl


# ---------------------------------------------------------------------------
# 5. Part 1a: Strictly Zero-Text, Zero-PLE, Zero-Oracle Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p77_preregistered_candidates(dev: torch.device) -> List[P77Spec]:
    """
    STRICT ZERO-ORACLE-LEAK CANDIDATE FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      - ONE tight unified concept: Causal Transport Innovation & Householder Reflection Geometry (`CI-NL`).
      - 1 DOF (`gamma`), 0 text, 0 PLE, 0 SGD, 0 calibration, 0 side-cache, 0 layer bands, 0 head lists!
      - 8 pre-registered frozen candidates across 4 realizations:
          * `CI-ORTH` (`m_pre`):        `gamma in {0.30, 0.60}`
          * `CI-DIFF` (`m_pre`):        `gamma in {0.35, 0.70}`
          * `CI-HOUSE` (`R_{m_pre}`):   `gamma in {0.40, 0.80}`
          * `CI-NOPAST` (`m_self` / `R_{m_self}`): `ORTH g=0.50` & `HOUSE g=0.60`
    """
    _ = dev
    return [
        P77Spec(name="P77_A_CIORTH_g30", mode="ci_orth", gamma=0.30),
        P77Spec(name="P77_B_CIORTH_g60", mode="ci_orth", gamma=0.60),
        P77Spec(name="P77_C_CIDIFF_g35", mode="ci_diff", gamma=0.35),
        P77Spec(name="P77_D_CIDIFF_g70", mode="ci_diff", gamma=0.70),
        P77Spec(name="P77_E_CIHOUSE_g40", mode="ci_house", gamma=0.40),
        P77Spec(name="P77_F_CIHOUSE_g80", mode="ci_house", gamma=0.80),
        P77Spec(name="P77_G_CINOPAST_ORTH_g50", mode="ci_nopast_orth", gamma=0.50),
        P77Spec(name="P77_H_CINOPAST_HOUSE_g60", mode="ci_nopast_house", gamma=0.60),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: 3 High-Leverage Emergent Probes (`PLE=ON` & `PLE=OFF`)
# ---------------------------------------------------------------------------

def _detect_hc_norm_one_plus_flags(engine: Any) -> Tuple[List[bool], List[bool]]:
    """Detects whether `attn_hc.hc_norm` and `mlp_hc.hc_norm` use `(1 + w)` vs `w`."""
    dev = engine.device; HC, D, R = int(engine.HC), int(engine.D), int(engine.R)
    x = torch.randn((1, 2, HC * D), device=dev, dtype=engine.dtype)
    attn_f, mlp_f = [], []
    for L in range(R):
        lay = engine.layers[L]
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


def _hc_split_channels_p77(
    hc_mod: Any,
    h_full: torch.Tensor,                      # [B, T, HC*D]
    channels_fp32: Tuple[torch.Tensor, ...],   # tuple of `[B, T, HC*D]` fp32 whose sum == h_full
    use_one_plus: bool,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """Exact linear split of hyper-connection input projection across arbitrary FP32 residual streams."""
    B, T, _ = h_full.shape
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
    # Mock HC4 path for `--smoke` verification
    HC = int(hc_mod.hc); D = int(hc_mod.hidden_size)
    ai_full, ha_full, ainj = hc_mod(h_full)
    w_in = hc_mod.w_in.detach().float().view(1, 1, HC, 1)
    ai_chs = tuple((w_in * ch.view(B, T, HC, D)).sum(dim=2) for ch in channels_fp32)
    return ai_full, ai_chs, ha_full, ainj


def _compute_final_mixer_gain(engine: Any, h_4d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT per-sample linear gain `G_fin [B, HC, D]` matching `engine.final_mixer(h)` to `< 1e-5`."""
    B, HC, D = h_4d.shape
    dev = h_4d.device
    h_flat = h_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_out_ref = torch.stack([engine.final_mixer(h_flat[bi : bi + 1])[0, 0].float() for bi in range(B)], dim=0)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands_w = [1.0 + w_raw, w_raw]
    errs_w = [float(((h_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands_w]
    w_eff = cands_w[0] if errs_w[0] <= errs_w[1] else cands_w[1]
    g_mix = torch.sigmoid(
        engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))
    ).view(B, HC, D).float()
    return (g_mix * inv_rms * w_eff), h_out_ref


@torch.no_grad()
def run_p77_part1b_multipole_and_provenance(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    dla_prompts: List[Dict[str, Any]],
    cn4_prompt: Optional[Dict[str, Any]],
    dn_1p: List[bool],
    attn_hc_1p: List[bool],
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Runs BOTH Part 1b-i & Part 1b-ii in ONE exact unmodified forward pass (`PLE=ON` or `PLE=OFF`):
      - 1b-i:  Exact 3-term Causal Multipole DLA (`y_0`, `y_innov` split by `FA_layers` vs `DN_layers`,
               `y_odd_H`, `y_even_H`, `y_curv_H`, `CI-ORTH`, `CI-DIFF`, `CI-HOUSE`, `CI-NOPAST`),
               norm-matched `F(-m)` ratio `||F(-m)||/||F(m)||` & norm-matched `F_even`/`F_odd`,
               plus 40-layer depth profile of `(y_0, y_odd_H, y_curv_H)`!
      - 1b-ii: Exact `< 0.01`-conserved 3-way linear residual-origin provenance (`Embed+PLE`, `Attn_Cum`, `NL_Cum`)
               of `DeltaNet` `DN_PastSurvive` and `FullAttn` `FA_Past` across ALL 9 regimes + matched-entity
               `CN4_OB_Mars_Quito` vs `TD1_Quito` & `PAD_2200_Quito`!
    """
    t0 = time.time(); dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    prompts = list(dla_prompts) + ([cn4_prompt] if cn4_prompt is not None else [])
    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    # 3-way conserved linear residual streams `h_E + h_A + h_N == h_l[bi]` (FP32!)
    hE_l = [hb.float().clone() for hb in h_l]
    hA_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]
    hN_l = [torch.zeros_like(hb, dtype=torch.float32) for hb in h_l]

    nl_ops = (
        "Raw_NL", "y_0", "y_innov", "y_0_FA", "y_innov_FA", "y_0_DN", "y_innov_DN",
        "y_odd_H", "y_even_H", "y_curv_H",
        "CI_ORTH_30", "CI_ORTH_60", "CI_ORTH_100",
        "CI_DIFF_35", "CI_DIFF_70",
        "CI_HOUSE_40", "CI_HOUSE_80", "CI_HOUSE_100",
        "y_self", "y_past_innov", "y_odd_NP", "y_even_NP",
        "CI_NP_ORTH_50", "CI_NP_ORTH_100", "CI_NP_HOUSE_60", "CI_NP_HOUSE_100",
        "F_even_nm", "F_odd_nm",
    )
    acc_nl = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in nl_ops}

    # Exact 3-way provenance accumulators for `FA_Past` and `DN_PastSurvive` (`E, A, N, EXACT`)
    prov_fa = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in ("E", "A", "N", "EXACT")}
    prov_dn = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in ("E", "A", "N", "EXACT")}

    # 40-layer depth profile of `(y_0, y_odd_H, y_curv_H)`
    dep_y0 = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    dep_yodd = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    dep_ycurv = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)

    cos_pre_sum = torch.zeros((B,), device=dev, dtype=torch.float32)
    odd_frac_sum = torch.zeros((B,), device=dev, dtype=torch.float32)
    innov_rat_sum = torch.zeros((B,), device=dev, dtype=torch.float32)
    neg_norm_rat_sum = torch.zeros((B,), device=dev, dtype=torch.float32)
    max_h_split_err = 0.0
    max_fa_prov_err = 0.0
    max_dn_prov_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                hE_l[bi] = hE_l[bi] + d_ple.float()

        mf_p, hm_l, mj_l = [], [], []
        m_pre_last, m_self_last = [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, (aiE_b, aiA_b, aiN_b), ha_b, ainj_b = _hc_split_channels_p77(
                lay.attn_hyper_connection, h_l[bi], (hE_l[bi], hA_l[bi], hN_l[bi]), attn_hc_1p[L],
            )
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            # Pre-attention MLP input at final token
            mi_pre_b, _, _ = _hc_plain(lay.mlp_hyper_connection, ha_b[:, -1:, :])
            m_pre_last.append(mi_pre_b[0, 0])

            if is_dn:
                ao_b, ao_self_b, ext_d, _ = _run_deltanet_p77(
                    lay.linear_attn, ai_b, None, conv_m_b, L, None, dn_1p=dn_1p[L],
                    need_self_split=True, return_3term_dla=True, return_prov_cache=True, exact_m1=False,
                )
                assert ao_self_b is not None and ext_d is not None
                assert float(ext_d["dn_norm_err"]) < 0.015, f"Part 1b-ii DN norm err={ext_d['dn_norm_err']}"
                la = lay.linear_attn
                # Exact 3-way linear value stream `(E, A, N)` through frozen live `(conv1d, g_silu_v, q, k, g, beta, s_ng)`!
                ai_3 = torch.cat([aiE_b, aiA_b, aiN_b], dim=0).to(ai_b.dtype)
                u_pre_3 = la.in_proj_qkv(ai_3).transpose(1, 2)  # [3, dim_qkv, T]
                kw = int(la.conv1d.weight.shape[-1])
                u_conv_3 = F.conv1d(F.pad(u_pre_3, (kw - 1, 0)), la.conv1d.weight, bias=None, groups=u_pre_3.shape[1]).transpose(1, 2)
                if la.conv1d.bias is not None:
                    u_conv_3[0] = u_conv_3[0] + la.conv1d.bias.view(1, 1, -1)
                v_3 = (u_conv_3[:, :, 2 * la.key_dim :].float() * ext_d["g_silu_v"]).to(ext_d["v_"].dtype).reshape(3, slens[bi], -1, la.head_v_dim)
                pos_3 = torch.full((3,), slens[bi] - 1, device=dev, dtype=torch.long)
                _, o_ps_3, _ = _deltanet_exact_3term_at_pos(
                    ext_d["q_"].expand(3, -1, -1, -1), ext_d["k_"].expand(3, -1, -1, -1), v_3,
                    ext_d["g_raw"].expand(3, -1, -1), ext_d["bet_raw"].expand(3, -1, -1), pos_3,
                )
                ao_ps_3 = F.linear((o_ps_3 * ext_d["s_ng_last"]).reshape(3, -1), ext_d["W_op"], None)
                ao_ps_ex = ext_d["ao_past_survive"][0]
                dn_err = float(((ao_ps_3.sum(dim=0) - ao_ps_ex).norm() / ao_ps_ex.norm().clamp_min(1e-6)).item())
                if float(ao_ps_ex.norm().item()) > 1e-2:
                    max_dn_prov_err = max(max_dn_prov_err, dn_err)
                prov_dn["E"][bi] += ao_ps_3[0].unsqueeze(0) * aj_last
                prov_dn["A"][bi] += ao_ps_3[1].unsqueeze(0) * aj_last
                prov_dn["N"][bi] += ao_ps_3[2].unsqueeze(0) * aj_last
                prov_dn["EXACT"][bi] += ao_ps_ex.unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, ext_f, _ = _run_fullattn_p77(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, None,
                    need_self_split=True, return_last_row_attn=True, exact_m1=False,
                )
                assert ao_self_b is not None and ext_f is not None
                sa = lay.self_attn
                ai_3 = torch.cat([aiE_b, aiA_b, aiN_b], dim=0).to(ai_b.dtype)
                v_3 = sa.v_proj(ai_3).view(3, slens[bi], -1, int(sa.head_dim)).transpose(1, 2).float()
                n_rep = int(ext_f["n_rep"])
                if n_rep > 1:
                    v_3 = v_3.repeat_interleave(n_rep, dim=1)
                w_past = ext_f["w_last"][0, :, :-1]  # [H_q, T-1]
                # [3, H_q, d_h]
                out_p3 = torch.einsum("ht,bhtd->bhd", w_past, v_3[:, :, :-1, :]).reshape(3, -1)
                ao_p3 = F.linear(out_p3 * ext_f["sg_last"], sa.o_proj.weight.float(), None)
                ao_p_ex = ao_b[0, -1].float() - ao_self_b[0, -1].float()
                fa_err = float(((ao_p3.sum(dim=0) - ao_p_ex).norm() / ao_p_ex.norm().clamp_min(1e-6)).item())
                if float(ao_p_ex.norm().item()) > 1e-2:
                    max_fa_prov_err = max(max_fa_prov_err, fa_err)
                prov_fa["E"][bi] += ao_p3[0].unsqueeze(0) * aj_last
                prov_fa["A"][bi] += ao_p3[1].unsqueeze(0) * aj_last
                prov_fa["N"][bi] += ao_p3[2].unsqueeze(0) * aj_last
                prov_fa["EXACT"][bi] += ao_p_ex.unsqueeze(0) * aj_last

            h_self_last = ha_b[:, -1:, :] + (ao_self_b[:, -1:, :].unsqueeze(-2) * ainj_b[:, -1:, :].unsqueeze(-1)).flatten(-2)
            mi_self_b, _, _ = _hc_plain(lay.mlp_hyper_connection, h_self_last)
            m_self_last.append(mi_self_b[0, 0])

            ao_inj_b = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            hpa_b = ha_b + ao_inj_b
            hA_l[bi] = hA_l[bi] + ao_inj_b.float()
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all = nl_blocks[L].forward(torch.cat(mf_p, dim=0), active_mask=None, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))

        # Part 1b-i: SINGLE fused `5*B` counterfactual probe on final token of all `B` prompts!
        m_last = torch.stack([mf_p[bi][-1] for bi in range(B)], dim=0)
        m_pre_t = torch.stack(m_pre_last, dim=0)
        m_self_t = torch.stack(m_self_last, dim=0)
        m_anti_pre = _householder_reflect(m_last, m_pre_t)
        m_anti_self = _householder_reflect(m_last, m_self_t)
        mj_last = torch.stack([mj_l[bi][0, -1].float() for bi in range(B)], dim=0).unsqueeze(-1)  # [B, HC, 1]
        y_raw = torch.stack([y_sp[bi][-1].float() for bi in range(B)], dim=0)
        rn = y_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        probe_in = torch.cat([m_pre_t, m_anti_pre, m_self_t, m_anti_self, (-m_last.float()).to(m_last.dtype)], dim=0)
        probe_out = nl_blocks[L].forward(probe_in, active_mask=None, exact_m1=False).float().view(5, B, D)
        y_pre, y_anti, y_self, y_anti_np, y_neg = [probe_out[i] for i in range(5)]

        # Exact 3-term Causal Multipole decomposition (`y_raw == y_0 + y_odd_H + y_curv_H`)
        y_innov = y_raw - y_pre
        y_odd_h = 0.5 * (y_raw - y_anti)
        y_even_h = 0.5 * (y_raw + y_anti)
        y_curv_h = y_even_h - y_pre
        y_odd_np = 0.5 * (y_raw - y_anti_np)
        y_even_np = 0.5 * (y_raw + y_anti_np)

        # Norm-matched `F(-m)` diagnostic (Critic #84 fix for Phase 76 unnormalized antipodal confound!)
        neg_n = y_neg.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        neg_norm_rat_sum += (neg_n / rn).squeeze(-1)
        y_neg_nm = y_neg * (rn / neg_n)

        cos_pre_sum += (y_raw * y_pre).sum(dim=-1) / (rn.squeeze(-1) * y_pre.norm(dim=-1).clamp_min(1e-8))
        odd_n = y_odd_h.norm(dim=-1); ev_n = y_even_h.norm(dim=-1)
        odd_frac_sum += odd_n / (odd_n + ev_n).clamp_min(1e-8)
        innov_rat_sum += y_innov.norm(dim=-1) / rn.squeeze(-1)

        def _add(key: str, vec: torch.Tensor) -> None:
            acc_nl[key] += vec.unsqueeze(1) * mj_last

        _add("Raw_NL", y_raw)
        _add("y_0", y_pre)
        _add("y_innov", y_innov)
        if is_dn:
            _add("y_0_DN", y_pre); _add("y_innov_DN", y_innov)
        else:
            _add("y_0_FA", y_pre); _add("y_innov_FA", y_innov)
        _add("y_odd_H", y_odd_h)
        _add("y_even_H", y_even_h)
        _add("y_curv_H", y_curv_h)
        _add("CI_ORTH_30", _ci_orth_core(y_raw, y_pre, 0.30).float())
        _add("CI_ORTH_60", _ci_orth_core(y_raw, y_pre, 0.60).float())
        _add("CI_ORTH_100", _ci_orth_core(y_raw, y_pre, 1.00).float())
        _add("CI_DIFF_35", y_raw - 0.35 * y_pre)
        _add("CI_DIFF_70", y_raw - 0.70 * y_pre)
        _add("CI_HOUSE_40", 0.80 * y_raw - 0.20 * y_anti)
        _add("CI_HOUSE_80", 0.60 * y_raw - 0.40 * y_anti)
        _add("CI_HOUSE_100", y_odd_h)
        _add("y_self", y_self)
        _add("y_past_innov", y_raw - y_self)
        _add("y_odd_NP", y_odd_np)
        _add("y_even_NP", y_even_np)
        _add("CI_NP_ORTH_50", _ci_orth_core(y_raw, y_self, 0.50).float())
        _add("CI_NP_ORTH_100", _ci_orth_core(y_raw, y_self, 1.00).float())
        _add("CI_NP_HOUSE_60", 0.70 * y_raw - 0.30 * y_anti_np)
        _add("CI_NP_HOUSE_100", y_odd_np)
        _add("F_even_nm", 0.5 * (y_raw + y_neg_nm))
        _add("F_odd_nm", 0.5 * (y_raw - y_neg_nm))

        dep_y0[L] = y_pre.unsqueeze(1) * mj_last
        dep_yodd[L] = y_odd_h.unsqueeze(1) * mj_last
        dep_ycurv[L] = y_curv_h.unsqueeze(1) * mj_last

        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            hN_l[bi] = hN_l[bi] + nl_inj.float()

    # Check exact 3-way residual stream conservation `||h_E + h_A + h_N - h|| / ||h||`
    for bi in range(B):
        hf = h_l[bi][0, -1].float()
        hs = hE_l[bi][0, -1] + hA_l[bi][0, -1] + hN_l[bi][0, -1]
        max_h_split_err = max(max_h_split_err, float(((hs - hf).norm() / hf.norm().clamp_min(1e-8)).item()))

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, _ = _compute_final_mixer_gain(engine, h_fin_4d)
    W_lm = engine.lm_head_weight.float()
    w_diffs = torch.stack([W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]] for pr in prompts], dim=0)

    def _proj_by_grp(acc_dict: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        by_grp: Dict[str, List[Dict[str, float]]] = {}
        key_items: Dict[str, Dict[str, float]] = {}
        key_ids = {"CN4_OB_Mars_Quito", "TD1_ClosedBook_Lookup", "TD1_After_IsBold", "PAD_2200", "T09_DE_Wien", "T12_JP_Fuji", "O01_Brazil"}
        for bi, pr in enumerate(prompts):
            row_d = {c: round(float(((G_fin[bi] * ten[bi]).mean(dim=0) @ w_diffs[bi]).item()), 3) for c, ten in acc_dict.items()}
            if pr["id"] != "CN4_OB_Mars_Quito":
                by_grp.setdefault(pr["grp"], []).append(row_d)
            if pr["id"] in key_ids:
                key_items[pr["id"]] = row_d
        grp_m = {g: {c: round(sum(x[c] for x in xs) / len(xs), 3) for c in acc_dict} for g, xs in by_grp.items()}
        return grp_m, key_items

    nl_dla, nl_key = _proj_by_grp(acc_nl)
    fa_prov_grp, fa_prov_key = _proj_by_grp(prov_fa)
    dn_prov_grp, dn_prov_key = _proj_by_grp(prov_dn)

    # Exact provenance total conservation check on final logit margin
    tot_fa_p = torch.stack([((G_fin[bi] * (prov_fa["E"][bi] + prov_fa["A"][bi] + prov_fa["N"][bi] - prov_fa["EXACT"][bi])).mean(dim=0) @ w_diffs[bi]).abs() for bi in range(B)])
    tot_dn_p = torch.stack([((G_fin[bi] * (prov_dn["E"][bi] + prov_dn["A"][bi] + prov_dn["N"][bi] - prov_dn["EXACT"][bi])).mean(dim=0) @ w_diffs[bi]).abs() for bi in range(B)])

    geom_by_grp: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] == "CN4_OB_Mars_Quito":
            continue
        geom_by_grp.setdefault(pr["grp"], []).append({
            "nl_ci_cos_pre": float(cos_pre_sum[bi].item() / R),
            "nl_ci_odd_frac": float(odd_frac_sum[bi].item() / R),
            "nl_ci_innov_ratio": float(innov_rat_sum[bi].item() / R),
            "nl_neg_norm_ratio": float(neg_norm_rat_sum[bi].item() / R),
        })
    geom_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 4) for k in xs[0]} for g, xs in geom_by_grp.items()}

    # 40-layer depth profile of `(y_0, y_odd_H, y_curv_H)` per group
    depth_prof: Dict[str, Dict[str, List[float]]] = {}
    grp_idxs: Dict[str, List[int]] = {}
    for bi, pr in enumerate(prompts):
        if pr["id"] != "CN4_OB_Mars_Quito":
            grp_idxs.setdefault(pr["grp"], []).append(bi)
    for g, idxs in grp_idxs.items():
        depth_prof[g] = {}
        for nm, ten in (("y_0", dep_y0), ("y_odd_H", dep_yodd), ("y_curv_H", dep_ycurv)):
            depth_prof[g][nm] = [
                round(sum(float(((G_fin[bi] * ten[L, bi]).mean(dim=0) @ w_diffs[bi]).item()) for bi in idxs) / len(idxs), 3)
                for L in range(R)
            ]

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "conservation": {
            "h_3way_split_rel_err": round(max_h_split_err, 6),
            "fa_prov_layer_rel_err": round(max_fa_prov_err, 6),
            "dn_prov_layer_rel_err": round(max_dn_prov_err, 6),
            "fa_prov_margin_max_abs_err": round(float(tot_fa_p.max().item()), 4),
            "dn_prov_margin_max_abs_err": round(float(tot_dn_p.max().item()), 4),
        },
        "nl_multipole_dla": nl_dla,
        "nl_multipole_key_items": nl_key,
        "fa_past_provenance": {"by_group": fa_prov_grp, "key_items": fa_prov_key},
        "dn_past_provenance": {"by_group": dn_prov_grp, "key_items": dn_prov_key},
        "ci_geometry_stats": geom_sum,
        "depth_profile_40L_multipole": depth_prof,
    }


@torch.no_grad()
def run_p77_part1b_probes120_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    dn_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """Part 1b-iii Position-Matched `probes120` X-Ray (3 causal-innovation observables + 6 canaries == 0.500000)."""
    t0 = time.time(); dev = engine.device; tok = engine.tokenizer
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    def _collect_batch(pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_bt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B_b, max_Lb = pt.shape
        out: Dict[str, torch.Tensor] = {
            "nl_ci_cos_pre": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "nl_ci_odd_frac": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "nl_ci_innov_ratio": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
        }
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        idx_act = torch.nonzero(act_bt.reshape(-1), as_tuple=False).squeeze(-1)
        n_act = int(idx_act.numel())
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
            if lay.layer_type == "linear_attention":
                ao, _, _, _ = _run_deltanet_p77(lay.linear_attn, ai, None, conv_m, L, None, dn_1p=dn_1p[L], exact_m1=False)
            else:
                ao, _, _, _ = _run_fullattn_p77(lay.self_attn, ai, pe, idx_m, None, L, None, exact_m1=False)
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa)
            mi_pre, _, _ = _hc_plain(lay.mlp_hyper_connection, ha)
            m_act = mi.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            mp_act = mi_pre.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            ma_act = _householder_reflect(m_act, mp_act)
            # Single fused `3 * n_act` forward for `[m_post, m_pre, m_anti]`!
            o3 = nl_blocks[L].forward(torch.cat([m_act, mp_act, ma_act], dim=0), active_mask=None, exact_m1=False)
            y_act = o3[:n_act]
            yf = y_act.float(); ypf = o3[n_act : 2 * n_act].float(); yaf = o3[2 * n_act :].float()
            rn = yf.norm(dim=-1).clamp_min(1e-8)
            cos_v = (yf * ypf).sum(dim=-1) / (rn * ypf.norm(dim=-1).clamp_min(1e-8))
            odd_n = (0.5 * (yf - yaf)).norm(dim=-1); ev_n = (0.5 * (yf + yaf)).norm(dim=-1)
            odd_v = odd_n / (odd_n + ev_n).clamp_min(1e-8)
            inn_v = (yf - ypf).norm(dim=-1) / rn
            for kn, kv in (("nl_ci_cos_pre", cos_v), ("nl_ci_odd_frac", odd_v), ("nl_ci_innov_ratio", inn_v)):
                buf = torch.zeros((B_b * max_Lb,), device=dev, dtype=torch.float32); buf.index_copy_(0, idx_act, kv)
                out[kn][L] = buf.view(B_b, max_Lb).cpu()
            y_nl = torch.zeros((B_b * max_Lb, D), device=dev, dtype=y_act.dtype)
            y_nl.index_copy_(0, idx_act, y_act)
            h = (hm + (y_nl.view(B_b, max_Lb, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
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
# 7. Part 2 (`TRAIN-36`), Critic #84 Hardened Metrics & Target-Locked Controls
# ---------------------------------------------------------------------------

_META_OPENERS_P77 = {"The", "Wait", "I", "According", "Let", "Based"}


@torch.no_grad()
def eval_train36_p77(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P77Spec],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    HC, R = int(engine.HC), int(engine.R)
    act_bt = batch["act_flat"].view(B, max_L)
    ple_off = bool(spec.ple_off) if spec is not None else False
    per_row = bool(exact_m1 and B > 1)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    fa_l2s, fa_drels, fa_c, fa_t, fa_dc, fa_dt = [], [], [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t, dn_dc, dn_dt = [], [], [], [], [], []
    nl_l2s, nl_drels, nl_c, nl_t, nl_e = [], [], [], [], []
    nl_dc, nl_dt, nl_de, cos_c, cos_t, cos_e = [], [], [], [], [], []

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                d_ple = torch.cat([engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype) for bi in range(B)], dim=0)
            else:
                d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f

        h, st_a, st_nl = _step_layer_p77(
            lay, nl_blocks[L], h, pe, idx_m, conv_m, None, L, spec, dn_1p[L],
            am_f=am_f, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row, need_nl_stats=True,
        )
        if is_dn:
            dn_l2s.append(float(st_a["l2"])); dn_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: dn_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: dn_t.append(float(st_a["l2_triv"]))
            if "drel_core" in st_a: dn_dc.append(float(st_a["drel_core"]))
            if "drel_triv" in st_a: dn_dt.append(float(st_a["drel_triv"]))
            fa_l2s.append(1.0); fa_drels.append(0.0)
        else:
            fa_l2s.append(float(st_a["l2"])); fa_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: fa_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: fa_t.append(float(st_a["l2_triv"]))
            if "drel_core" in st_a: fa_dc.append(float(st_a["drel_core"]))
            if "drel_triv" in st_a: fa_dt.append(float(st_a["drel_triv"]))
            dn_l2s.append(1.0); dn_drels.append(0.0)

        nl_l2s.append(float(st_nl["l2"])); nl_drels.append(float(st_nl["delta_rel"]))
        if "l2_core" in st_nl: nl_c.append(float(st_nl["l2_core"]))
        if "l2_triv" in st_nl: nl_t.append(float(st_nl["l2_triv"]))
        if "l2_eos" in st_nl: nl_e.append(float(st_nl["l2_eos"]))
        if "drel_core" in st_nl: nl_dc.append(float(st_nl["drel_core"]))
        if "drel_triv" in st_nl: nl_dt.append(float(st_nl["drel_triv"]))
        if "drel_eos" in st_nl: nl_de.append(float(st_nl["drel_eos"]))
        if "cos_core" in st_nl: cos_c.append(float(st_nl["cos_core"]))
        if "cos_triv" in st_nl: cos_t.append(float(st_nl["cos_triv"]))
        if "cos_eos" in st_nl: cos_e.append(float(st_nl["cos_eos"]))

    h_fin_bt = torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B)], dim=0) if per_row else engine.final_mixer(h)
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)

    # Critic #84: `Irred_Core_p`, outlier-proof `T_ML_med`/`T_ML_max`, AND `meta_leak_rate` on direct-answer items!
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
        n_meta = sum(1 for tid in t1_d if tok.decode([tid]).strip() in _META_OPENERS_P77)
        res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
    else:
        res["meta_leak_rate"] = 0.0

    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
    m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0
    d_c_nl = m_avg0(nl_dc); d_t_nl = m_avg0(nl_dt)
    res.update({
        "mean_fa_l2": m_avg([fa_l2s[L] for L in fa_idx]), "mean_fa_drel": m_avg0([fa_drels[L] for L in fa_idx]),
        "fa_l2_core": m_avg(fa_c), "fa_l2_triv": m_avg(fa_t),
        "mean_dn_l2": m_avg([dn_l2s[L] for L in dn_idx]), "mean_dn_drel": m_avg0([dn_drels[L] for L in dn_idx]),
        "dn_l2_core": m_avg(dn_c), "dn_l2_triv": m_avg(dn_t),
        "mean_nl_l2": m_avg(nl_l2s), "mean_nl_drel": m_avg0(nl_drels),
        "nl_l2_core": m_avg(nl_c), "nl_l2_triv": m_avg(nl_t), "eos_l2": m_avg(nl_e), "l0_nl_l2": round(nl_l2s[0], 4),
        "drel_nl_by_grp": {"core": d_c_nl, "triv": d_t_nl, "eos": m_avg0(nl_de)},
        "drel_sel_ratio_nl": round(d_t_nl / max(1e-6, d_c_nl), 4) if d_c_nl > 1e-6 else 1.0,
        "cos_nl_raw": {"core": m_avg(cos_c), "triv": m_avg(cos_t), "eos": m_avg(cos_e)},
        "sel_gap_nl": round(m_avg(nl_c) - m_avg(nl_t), 4), "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_nl_l2": [round(x, 5) for x in nl_l2s],
        "layer_fa_drel": [round(x, 5) for x in fa_drels], "layer_dn_drel": [round(x, 5) for x in dn_drels], "layer_nl_drel": [round(x, 5) for x in nl_drels],
        "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05 and float(res["meta_leak_rate"]) < 0.10)
    res["rcm_score"] = round(sc, 3)
    return res


def _dual_check_all3_p77(ctrl_res: Dict[str, Any], cand_res: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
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
    return {"dual_matched": bool(d_fa["dual_matched"] and d_dn["dual_matched"] and d_nl["dual_matched"]), "fa": d_fa, "dn": d_dn, "nl": d_nl}


def _check_beat_null3_strict_p77(w_res: Dict[str, Any], null_rs: List[Dict[str, Any]], dm_null_all_ok: bool) -> bool:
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


def run_strict_controls_p77(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P77Spec,
    w_res: Dict[str, Any],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """Target-locks `REV` and ALL 3 `NULL3` seeds + `ISOROT` to candidate's exact recorded `(layer_*_l2, layer_*_drel)`!"""
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]

    t_fa_l2 = torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev)
    t_dn_l2 = torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev)
    t_nl_l2 = torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev)
    t_fa_dr = torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev)
    t_dn_dr = torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev)
    t_nl_dr = torch.tensor(w_res["layer_nl_drel"], dtype=torch.float32, device=dev)

    rev_spec = dataclasses.replace(
        w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True,
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
    )
    r_rev = eval_train36_p77(engine, nl_blocks, batch_t36, rev_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(
            w_spec, name=f"NULL{sd}_{w_spec.name}", null_seed=sd, reverse=False,
            iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
            iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr,
        )
        null_rs.append(eval_train36_p77(engine, nl_blocks, batch_t36, nsp, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P77Spec(name=f"ISO_{w_spec.name}", mode="iso_twoobj", iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2, ple_off=w_spec.ple_off)
    r_iso = eval_train36_p77(engine, nl_blocks, batch_t36, iso_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P77Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=t_fa_l2, iso_dn_gpu=t_dn_l2, iso_nl_gpu=t_nl_l2,
        iso_fa_drel_gpu=t_fa_dr, iso_dn_drel_gpu=t_dn_dr, iso_nl_drel_gpu=t_nl_dr, ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p77(engine, nl_blocks, batch_t36, isorot_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=77505)
    r_jit = eval_train36_p77(engine, nl_blocks, batch_t36, jit_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean: Dict[str, Any] = {
        k: mean3(k) for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos", "meta_leak_rate",
                              "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "CL_gap",
                              "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "mean_fa_drel", "mean_dn_drel", "mean_nl_drel")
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

    dm_rev = _dual_check_all3_p77(r_rev, w_res, is_dn_flags)
    dm_null_each = [_dual_check_all3_p77(nr, w_res, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all3_p77(r_isorot, w_res, is_dn_flags)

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
        "beat_null3_strict": _check_beat_null3_strict_p77(w_res, null_rs, dm_null_all_ok),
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
# 8. Part 0: Component-Blind Exact Conserved 8-Component DLA (`tot_err < 0.01`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p77(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P77Spec],
    dn_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    need_ci = _spec_uses_ci(spec)
    need_self_ci = _spec_needs_self_split(spec)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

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

        mf_p, mf_r, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            if is_dn:
                ao_b, ao_self_b, ext, _ = _run_deltanet_p77(
                    lay.linear_attn, ai_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                    need_self_split=need_self_ci, return_3term_dla=True, exact_m1=False,
                )
                assert ext is not None
                max_dn_err = max(max_dn_err, float(ext["dn_norm_err"]))
                C8[4, bi] += ext["ao_self_write"][0].unsqueeze(0) * aj_last
                C8[5, bi] += ext["ao_past_survive"][0].unsqueeze(0) * aj_last
                C8[6, bi] += ext["ao_past_erase"][0].unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p77(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, need_self_split=True, exact_m1=False,
                )
                assert ao_self_b is not None
                as_l = ao_self_b[0, -1].float()
                ap_l = ao_b[0, -1].float() - as_l
                C8[2, bi] += ap_l.unsqueeze(0) * aj_last
                C8[3, bi] += as_l.unsqueeze(0) * aj_last

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            if need_ci:
                h_ref_b = (ha_b + (ao_self_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)) if need_self_ci else ha_b
                mi_ref_b, _, _ = _hc_plain(lay.mlp_hyper_connection, h_ref_b)
                mf_r.append(mi_ref_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p77(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_r, dim=0) if need_ci else None),
            L, spec, need_stats=False, exact_m1=False,
        )
        y_sp = list(torch.split(y_all, slens, dim=0))
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_out_ref = _compute_final_mixer_gain(engine, h_fin_4d)
    C8_out = (G_fin.unsqueeze(0) * C8).mean(dim=2)
    rel_tot_err = float(((C8_out.sum(dim=0) - h_out_ref).norm(dim=-1) / h_out_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert rel_tot_err < 0.01 and max_dn_err < 0.015, f"8-comp DLA conservation failed: tot={rel_tot_err}, dn={max_dn_err}"

    W_lm = engine.lm_head_weight.float()
    h_fin_bt = h_out_ref.to(engine.dtype)
    lg_all = F.linear(h_fin_bt, engine.lm_head_weight).float()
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
        by_grp.setdefault(pr["grp"], []).append(cd)
    grp_m = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}
    if assert_nonzero_t36:
        assert abs(grp_m["T_EN"]["EXACT"]) > 1.0 and abs(grp_m["OB"]["EXACT"]) > 1.0
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(rel_tot_err, 5), "dn_norm_err": round(max_dn_err, 6)},
        "group_margin_dla": grp_m,
    }


# ---------------------------------------------------------------------------
# 9. Part 3: Zero-Bleed Exact Live Audit (`p77` Hardened Graders, Non-Crashing Gate-0)
# ---------------------------------------------------------------------------

def _atomic_json_save(path: Path, obj: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


@torch.no_grad()
def greedy_zerobleed_exact_p77(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P77Spec],
    dn_1p: List[bool],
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
    need_ci = _spec_uses_ci(spec)
    need_self_ci = _spec_needs_self_split(spec)

    t_pf = time.time()
    seq_lens = [len(s) for s in p_ids_list]
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, mf_r, hm_l, mj_l = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
            if lay.layer_type == "linear_attention":
                ao_b, ao_self_b, _, _ = _run_deltanet_p77(
                    lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, dn_1p=dn_1p[L], need_self_split=need_self_ci, exact_m1=True,
                )
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p77(
                    lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, need_self_split=need_self_ci, exact_m1=True,
                )
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(seq_lens[bi], D))
            if need_ci:
                if need_self_ci:
                    assert ao_self_b is not None
                    h_ref_b = ha_b + (ao_self_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                else:
                    h_ref_b = ha_b
                mi_ref_b, _, _ = _hc_plain(lay.mlp_hyper_connection, h_ref_b)
                mf_r.append(mi_ref_b.reshape(seq_lens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p77(
            nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_r, dim=0) if need_ci else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        for bi in range(B_orig):
            h_list[bi] = hm_l[bi] + (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits: List[torch.Tensor] = []
    cur_next: List[int] = []
    for bi in range(B_orig):
        h_fin = engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :]
        lg = _linear_m1_exact(h_fin, engine.lm_head_weight).float()[0]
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
            h, _, _ = _step_layer_p77(
                lay, nl_blocks[L], h, pe, idx_m, conv_m, batched_cache, L, spec, dn_1p[L],
                exact_m1=True, per_row_hc=(B_cur > 1), need_nl_stats=False,
            )

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], tid: int, prev2: List[int],
    cache_live: Any, spec: Optional[P77Spec], dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; HC, R = int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        h, _, _ = _step_layer_p77(lay, nl_blocks[L], h, pe, idx_m, conv_m, cache_live, L, spec, dn_1p[L], exact_m1=True, per_row_hc=False, need_nl_stats=False)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], p_short: List[int], p_long: List[int],
    spec: Optional[P77Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, [p_short, p_long], spec, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, [p_short], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, [p_long], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, [ext_p], spec, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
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
def eval_pad2200_exact_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], pad_item: Dict[str, Any],
    spec: Optional[P77Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p77(engine, nl_blocks, [p_ids], spec, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p77(engine, nl_blocks, ti, p2, cr_live, spec, dn_1p), dim=-1).cpu())
            del cr_live; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s

    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, p_cl = classify_trivia_response_p77("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], items: List[Dict[str, Any]],
    spec: Optional[P77Spec], dn_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    need_ci = _spec_uses_ci(spec); need_self_ci = _spec_needs_self_split(spec)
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

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, mf_r, hm_l, mj_l = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                if lay.layer_type == "linear_attention":
                    ao_b, ao_self_b, _, _ = _run_deltanet_p77(
                        lay.linear_attn, ai_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L], need_self_split=need_self_ci, exact_m1=True,
                    )
                else:
                    ao_b, ao_self_b, _, _ = _run_fullattn_p77(
                        lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, need_self_split=need_self_ci, exact_m1=True,
                    )
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
                mf_p.append(mi_b.reshape(slens[bi], D))
                if need_ci:
                    if need_self_ci:
                        assert ao_self_b is not None
                        h_ref_b = ha_b + (ao_self_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                    else:
                        h_ref_b = ha_b
                    mi_ref_b, _, _ = _hc_plain(lay.mlp_hyper_connection, h_ref_b)
                    mf_r.append(mi_ref_b.reshape(slens[bi], D))
                hm_l.append(hm_b); mj_l.append(mj_b)
            y_all, _ = _step_nl_opaque_p77(
                nl_blocks[L], torch.cat(mf_p, dim=0), (torch.cat(mf_r, dim=0) if need_ci else None),
                L, spec, need_stats=False, exact_m1=True,
            )
            y_sp = list(torch.split(y_all, slens, dim=0))
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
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
def run_v17_socratic_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P77Spec, dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160,
        "OpenBook_Veyra": 160, "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, p_ids_l, spec, dn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p77(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P77Spec, rev_spec: P77Spec,
    w_p2_res: Dict[str, Any], rev_p2_res: Dict[str, Any], rev_dual_ok: bool,
    raw_g0: Dict[str, Any], g0_p_short: List[int], g0_p_long: List[int],
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_tight_p77(engine, nl_blocks, g0_p_short, g0_p_long, spec, dn_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p77(engine, nl_blocks, eval_suite + fp_items, spec, dn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
    w_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in w_rows if r["id"] in r4_ids), default=0.0), 4)
    w_e25["meta_leak_rate"] = round(sum(1 for r in w_rows if r["top1"].strip() in _META_OPENERS_P77) / max(1, len(w_rows)), 4)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    if rev_dual_ok and float(rev_p2_res["Core_p"]) >= 0.60:
        rev_rows = score_eval_exact_p77(engine, nl_blocks, eval_suite, rev_spec, dn_1p)
        rev_e25 = _summarize_eval25(rev_rows)
        rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
    else:
        rev_e25 = {"skipped": True, "reason": f"rev_dual_ok={rev_dual_ok}, rev_Core_p={rev_p2_res['Core_p']}"}

    w_pad = eval_pad2200_exact_p77(engine, nl_blocks, pad_item, spec, dn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [64] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, cal_pids, spec, dn_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p77(tp["id"], t_s, r4, len(g_i), cap_i)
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
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p77(engine, nl_blocks, all_pids, spec, dn_1p, eos_ids, pad_id, all_caps)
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
        bkt, is_cl = classify_trivia_response_p77(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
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
        v17_soc = run_v17_socratic_p77(engine, nl_blocks, spec, dn_1p, eos_ids, pad_id)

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
          f"FP_m={res['forced_prefix']['triv13_m']:+.2f} GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for k, d_it in td_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}) | {d_it['text'][:85]!r}", flush=True)
    for k, d_it in fc_det.items():
        print(f"    {k:26s}: pass={int(d_it['pass'])} ({d_it['reason']}, cap={int(d_it['cap_hit'])}, r4={d_it['rep4']:.2f}) | {d_it['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 10. Mandatory Critic #84 Hardened `HC=4` CPU+GPU `--smoke` Verification Suite
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 77 mandatory Critic #84 hardened `HC=4` CPU verification suite...", flush=True)
    torch.manual_seed(7701)

    # 1. Extended AST Component-Blind Firewall (including `hasattr`, `setattr`, `importlib`) + zero-oracle signature!
    for fn in (
        build_p77_preregistered_candidates, _householder_reflect, _ci_orth_core,
        _apply_ci_nl_op, _step_nl_opaque_p77, _step_layer_p77,
    ):
        _assert_extended_component_blind_ast_p77(fn)
    assert list(inspect.signature(build_p77_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p77_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8
    assert_dense_mlp_swap_compatible(build_p77_preregistered_candidates)

    # 2. Dense-MLP + Gated-MLP Swap Test + Heavy-Tailed Anisotropic Norm Sanity + Exact Householder & Multipole & O(D) Covariance!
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

    aniso = (10.0 ** torch.linspace(-1.5, 1.5, D)).view(1, D)
    m_pre_ht = torch.randn(16, D) * aniso
    m_post_ht = m_pre_ht + 0.35 * torch.randn(16, D) * aniso

    # Exact Householder norm preservation & involution & O(D) covariance!
    m_anti = _householder_reflect(m_post_ht, m_pre_ht)
    assert float((m_anti.norm(dim=-1) - m_post_ht.norm(dim=-1)).abs().max().item()) < 1e-4, "Householder norm preservation failed!"
    assert float((_householder_reflect(m_anti, m_pre_ht) - m_post_ht).abs().max().item()) < 1e-4, "Householder involution failed!"
    Q_od = _haar_ortho_layer(D, 77077, torch.device("cpu"))
    assert float((_householder_reflect(m_post_ht @ Q_od.T, m_pre_ht @ Q_od.T) - m_anti @ Q_od.T).abs().max().item()) < 1e-4, "Householder O(D) failed!"

    for blk_nm, opq in (("ToyDenseMLP", opaque_dense), ("ToyGatedMLP", opaque_gated)):
        # Exact 3-term Causal Multipole identity: `y_0 + y_odd_H + y_curv_H == y_post` (scale-invariant relative error < 1e-6!)
        yp = opq.forward(m_post_ht); y0 = opq.forward(m_pre_ht); ya = opq.forward(m_anti)
        y_odd = 0.5 * (yp - ya); y_curv = 0.5 * (yp + ya) - y0
        rel_mp = float(((y0 + y_odd + y_curv - yp).norm(dim=-1) / yp.norm(dim=-1).clamp_min(1e-8)).max().item())
        assert rel_mp < 1e-6, f"3-term multipole failed on {blk_nm}: rel_err={rel_mp}"
        for sp in (
            P77Spec("o60", "ci_orth", gamma=0.60),
            P77Spec("d70", "ci_diff", gamma=0.70),
            P77Spec("h80", "ci_house", gamma=0.80),
        ):
            y_out, _ = _step_nl_opaque_p77(opq, m_post_ht, m_pre_ht, 0, sp)
            rat = float((y_out.norm(dim=-1) / yp.norm(dim=-1).clamp_min(1e-8)).mean().item())
            assert torch.isfinite(y_out).all() and 0.05 < rat < 2.5, f"Heavy-tailed norm sanity failed on {blk_nm}/{sp.mode}: {rat}"
            # Exact O(D) covariance on `F_Q(z) = Q F(Q^T z)`
            opq_q = OpaqueNLBlock(lambda z, _a, _e, _o=opq: _o.forward(z @ Q_od) @ Q_od.T)
            y_q, _ = _step_nl_opaque_p77(opq_q, m_post_ht @ Q_od.T, m_pre_ht @ Q_od.T, 0, sp)
            err_od = float(((y_q - y_out @ Q_od.T).norm(dim=-1) / y_out.norm(dim=-1).clamp_min(1e-8)).max().item())
            assert err_od < 1e-4, f"O(D) covariance failed on {blk_nm}/{sp.mode}: {err_od}"

    # 3. Production-Kernel 2-Layer `HC=4` Mock Transformer WITH Non-None Mock `indexer`:
    #    Verifies across ALL 5 CI-NL modes (`ci_orth`, `ci_diff`, `ci_house`, `ci_nopast_orth`, `ci_nopast_house`):
    #      (a) Exact identity at `gamma == 0.0` (`< 1e-6`).
    #      (b) Exact `ao_self + ao_past == ao_raw` (`< 1e-5`) for BOTH DeltaNet and FullAttn + exact 3-way provenance (`< 1e-5`).
    #      (c) 2-layer (`L=0` AND `L=1`) target-locked `REV` & `NULL3` `dual_metric_match_check_p74 == True`!
    #      (d) Exact `T=6 == T=3 + 3x T=1` semigroup parity (`< 1e-5` FP32) for candidate + cached `REV` + `NULL3`!
    #      (e) Exact left-padded `B=2 == B=1` zero-bleed (`< 1e-5` FP32) WITH non-None mock `indexer`!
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
        def update(self, k: torch.Tensor, v: torch.Tensor, lid: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if lid in self.kv:
                ko, vo = self.kv[lid]; k = torch.cat([ko, k], dim=2); v = torch.cat([vo, v], dim=2)
            self.kv[lid] = (k, v); return k, v
        def get_recurrent_state(self, lid: int, state_idx: int = 0) -> Optional[torch.Tensor]:
            _ = state_idx; return self.rec.get(lid, None)
        def update_recurrent_state(self, s: torch.Tensor, lid: int, state_idx: int = 0) -> torch.Tensor:
            _ = state_idx; self.rec[lid] = s; return s

    dn_m = _MockDeltaNet(D, hk=2, hv=4, dk=8, dv=8, layer_idx=0)
    sa_m = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=1)
    lay0 = _MockLayer("linear_attention", dn_m, D, HC)
    lay1 = _MockLayer("full_attention", sa_m, D, HC)
    nl_list = [opaque_gated, OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_aff.T) * 0.25)]
    x_seq6 = torch.randn(1, 6, HC * D); x_seq4 = torch.randn(1, 4, HC * D)
    act6 = torch.ones((1, 6), dtype=torch.bool)

    # Exact `ao_self` + 3-way linear provenance check on BOTH `_MockDeltaNet` and `_MockFullAttn` (`< 1e-5`!)
    xE = x_seq6 * 0.5; xA = x_seq6 * 0.3; xN = x_seq6 - xE - xA
    ai0, (aiE0, aiA0, aiN0), _, _ = _hc_split_channels_p77(lay0.attn_hyper_connection, x_seq6, (xE, xA, xN), False)
    assert float(((aiE0 + aiA0 + aiN0) - ai0).abs().max().item()) < 1e-5
    ao0, ao0_self, ext0, _ = _run_deltanet_p77(dn_m, ai0, None, None, 0, None, dn_1p=False, need_self_split=True, return_3term_dla=True, return_prov_cache=True)
    assert ao0_self is not None and ext0 is not None
    assert float((ao0_self[:, -1] - ext0["ao_self_write"]).abs().max().item()) < 1e-5, "DeltaNet ao_self != ao_self_write!"
    ai_3 = torch.cat([aiE0, aiA0, aiN0], dim=0)
    u3 = dn_m.in_proj_qkv(ai_3).transpose(1, 2)
    kw = int(dn_m.conv1d.weight.shape[-1])
    uc3 = F.conv1d(F.pad(u3, (kw - 1, 0)), dn_m.conv1d.weight, bias=None, groups=u3.shape[1]).transpose(1, 2)
    v3 = (uc3[:, :, 2 * dn_m.key_dim :].float() * ext0["g_silu_v"]).reshape(3, 6, -1, dn_m.head_v_dim)
    _, ops3, _ = _deltanet_exact_3term_at_pos(
        ext0["q_"].expand(3, -1, -1, -1), ext0["k_"].expand(3, -1, -1, -1), v3,
        ext0["g_raw"].expand(3, -1, -1), ext0["bet_raw"].expand(3, -1, -1), torch.full((3,), 5, dtype=torch.long),
    )
    aops3 = F.linear((ops3 * ext0["s_ng_last"]).reshape(3, -1), ext0["W_op"], None)
    assert float((aops3.sum(dim=0) - ext0["ao_past_survive"][0]).abs().max().item()) < 1e-5, "DeltaNet 3-way provenance conservation failed!"

    ai1, (aiE1, aiA1, aiN1), _, _ = _hc_split_channels_p77(lay1.attn_hyper_connection, x_seq6, (xE, xA, xN), False)
    ao1, ao1_self, ext1, _ = _run_fullattn_p77(sa_m, ai1, (None, None), None, None, 1, None, need_self_split=True, return_last_row_attn=True)
    assert ao1_self is not None and ext1 is not None
    v1_3 = sa_m.v_proj(torch.cat([aiE1, aiA1, aiN1], dim=0)).view(3, 6, -1, sa_m.head_dim).transpose(1, 2).float().repeat_interleave(int(ext1["n_rep"]), dim=1)
    aop1_3 = F.linear(torch.einsum("ht,bhtd->bhd", ext1["w_last"][0, :, :-1], v1_3[:, :, :-1, :]).reshape(3, -1) * ext1["sg_last"], sa_m.o_proj.weight.float(), None)
    assert float((aop1_3.sum(dim=0) - (ao1[0, -1] - ao1_self[0, -1])).abs().max().item()) < 1e-5, "FullAttn 3-way provenance conservation failed!"

    test_specs = (
        P77Spec("o60", "ci_orth", gamma=0.60),
        P77Spec("d70", "ci_diff", gamma=0.70),
        P77Spec("h80", "ci_house", gamma=0.80),
        P77Spec("npo50", "ci_nopast_orth", gamma=0.50),
        P77Spec("nph60", "ci_nopast_house", gamma=0.60),
    )
    for sp_chk in test_specs:
        # (a) Exact identity at gamma = 0.0
        sp_id = P77Spec("id", sp_chk.mode, gamma=0.0)
        h_raw, _, _ = _step_layer_p77(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, None, False)
        h_id, _, _ = _step_layer_p77(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, sp_id, False)
        assert float((h_raw - h_id).abs().max().item()) < 1e-6, f"{sp_chk.mode} identity failed!"

        # (b) 2-layer (`L=0` AND `L=1`) target-locked `REV` & `NULL3` `dual_metric_match_check_p74 == True`!
        hc_f = x_seq6.clone(); cand_nl_l2, cand_nl_dr, cand_dn_l2, cand_dn_dr = [], [], [], []
        for L_i, ly in enumerate((lay0, lay1)):
            hc_f, sta, stn = _step_layer_p77(ly, nl_list[L_i], hc_f, (None, None), None, None, None, L_i, sp_chk, False, act_bt=act6, need_nl_stats=True)
            cand_nl_l2.append(stn["l2"]); cand_nl_dr.append(stn["delta_rel"])
            cand_dn_l2.append(sta["l2"] if L_i == 0 else 1.0); cand_dn_dr.append(sta["delta_rel"] if L_i == 0 else 0.0)
        t_nl_l2 = torch.tensor(cand_nl_l2); t_nl_dr = torch.tensor(cand_nl_dr)
        t_dn_l2 = torch.tensor(cand_dn_l2); t_dn_dr = torch.tensor(cand_dn_dr)
        for ctrl_sp in (
            dataclasses.replace(sp_chk, reverse=True, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr),
        ):
            hc_c = x_seq6.clone(); c_nl_l2, c_nl_dr = [], []
            for L_i, ly in enumerate((lay0, lay1)):
                hc_c, _, stn = _step_layer_p77(ly, nl_list[L_i], hc_c, (None, None), None, None, None, L_i, ctrl_sp, False, act_bt=act6, need_nl_stats=True)
                c_nl_l2.append(stn["l2"]); c_nl_dr.append(stn["delta_rel"])
            assert dual_metric_match_check_p74(cand_nl_l2, cand_nl_dr, c_nl_l2, c_nl_dr)["dual_matched"], f"2L NL dual failed on {ctrl_sp.name}"
        h_jit, _, _ = _step_layer_p77(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, dataclasses.replace(sp_chk, jitter_seed=77505), False)
        assert torch.isfinite(h_jit).all()

        # (c) Production-Kernel Semigroup Parity (`T=6 == T=3 + 3x T=1` `< 1e-5` FP32) for candidate + cached `REV` + `NULL3`!
        for run_sp in (
            sp_chk,
            dataclasses.replace(sp_chk, reverse=True, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr),
            dataclasses.replace(sp_chk, null_seed=41, iso_nl_gpu=t_nl_l2, iso_nl_drel_gpu=t_nl_dr, iso_dn_gpu=t_dn_l2, iso_dn_drel_gpu=t_dn_dr),
        ):
            h_full = x_seq6.clone()
            for L_i, ly in enumerate((lay0, lay1)):
                h_full, _, _ = _step_layer_p77(ly, nl_list[L_i], h_full, (None, None), None, None, None, L_i, run_sp, False, exact_m1=True)
            c_b1 = _MockCache(); h_pf = x_seq6[:, :3].clone()
            for L_i, ly in enumerate((lay0, lay1)):
                h_pf, _, _ = _step_layer_p77(ly, nl_list[L_i], h_pf, (None, None), None, None, c_b1, L_i, run_sp, False, exact_m1=True)
            outs_c = [h_pf]
            for step in range(3, 6):
                h_st = x_seq6[:, step : step + 1].clone()
                for L_i, ly in enumerate((lay0, lay1)):
                    h_st, _, _ = _step_layer_p77(ly, nl_list[L_i], h_st, (None, None), None, None, c_b1, L_i, run_sp, False, exact_m1=True)
                outs_c.append(h_st)
            err_sg = float((h_full - torch.cat(outs_c, dim=1)).abs().max().item())
            assert err_sg < 1e-5, f"PRODUCTION-KERNEL semigroup parity failed for {run_sp.name} (rev={run_sp.reverse}, null={run_sp.null_seed}): {err_sg}"

        # (d) Left-padded `B=2 == B=1` zero-bleed (`< 1e-5` FP32) WITH non-None mock `indexer`!
        c0 = _MockCache(); h0 = x_seq4.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h0, _, _ = _step_layer_p77(ly, nl_list[L_i], h0, (None, None), None, None, c0, L_i, sp_chk, False, exact_m1=True)
        c1 = _MockCache(); h1 = x_seq6.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h1, _, _ = _step_layer_p77(ly, nl_list[L_i], h1, (None, None), None, None, c1, L_i, sp_chk, False, exact_m1=True)
        c_bat = _MockCache()
        k0, v0 = c0.kv[1]; k1, v1 = c1.kv[1]
        c_bat.kv[1] = (torch.cat([F.pad(k0, (0, 0, 2, 0)), k1], dim=0), torch.cat([F.pad(v0, (0, 0, 2, 0)), v1], dim=0))
        c_bat.rec[0] = torch.cat([c0.rec[0], c1.rec[0]], dim=0)
        c_bat.conv_states[0] = torch.cat([c0.conv_states[0], c1.conv_states[0]], dim=0)
        x_next = torch.randn(2, 1, HC * D)
        am4 = torch.zeros((2, 1, 1, 7), dtype=torch.float32); am4[0, :, :, :2] = float("-inf")
        hb = x_next.clone(); hr0 = x_next[0:1].clone()
        for L_i, ly in enumerate((lay0, lay1)):
            hb, _, _ = _step_layer_p77(ly, nl_list[L_i], hb, (None, None), (am4 if L_i == 1 else None), None, c_bat, L_i, sp_chk, False, exact_m1=True)
            hr0, _, _ = _step_layer_p77(ly, nl_list[L_i], hr0, (None, None), None, None, c0, L_i, sp_chk, False, exact_m1=True)
        err_zb = float((hb[0:1] - hr0).abs().max().item())
        assert err_zb < 1e-5, f"PRODUCTION-KERNEL left-pad B=2==B=1 zero-bleed failed for {sp_chk.name}: {err_zb}"

    print("[SMOKE] ALL Phase 77 Critic #84 hardened `HC=4` CPU checks PASSED (extended AST+hasattr/importlib, Dense+Gated Swap, "
          "Householder norm/involution/O(D)/multipole <1e-5, 3-way DN+FA provenance <1e-5, 2L target-locked REV/NULL3, mock-indexer B=2==B=1 & T>1==T=1 <1e-5)!", flush=True)


# ---------------------------------------------------------------------------
# 11. Main GPU Runner (Target ~5.0-5.8 min End-to-End on Locked `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 77: Component-Blind Causal Transport Innovation & Householder Reflection Geometry")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase77_causal_innovation_householder.json")
    ap.add_argument("--resume_p3", type=str, default="")
    ap.add_argument("--resume_p0", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(77)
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
    attn_hc_1p, _ = _detect_hc_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 8 Component-Blind `CI-NL` candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p77_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p77_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-PLE, zero-calibration component-blind CI-NL candidates!", flush=True)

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

    # Matched-entity Open-Book `"Quito"` item (`CN4_OB_Mars_Quito`) for Part 1b-ii provenance comparison vs `TD1`/`PAD2200`!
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
                "phase": "phase77_causal_innovation_householder",
                "component_blind_firewall": True,
                "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "zero_calibration": True, "n_candidates": len(cands)},
            }

            # --- PART 1b: 3 High-Leverage Emergent Probes (`PLE=ON` & `PLE=OFF`) ---
            print("[PART 1b] Running 3-Term Causal Multipole DLA, Exact 3-Way Residual-Origin Provenance, & probes120...", flush=True)
            p1b_on = run_p77_part1b_multipole_and_provenance(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, ple_off=False)
            p1b_off = run_p77_part1b_multipole_and_provenance(engine, nl_blocks, dla_prompts, cn4_prompt, dn_1p, attn_hc_1p, ple_off=True)
            p1b_x_on = run_p77_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=False)
            p1b_x_off = run_p77_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=True)
            out_doc["part1b_xray"] = {"dla_ple_on": p1b_on, "dla_ple_off": p1b_off, "p120_ple_on": p1b_x_on, "p120_ple_off": p1b_x_off}
            _atomic_json_save(out_path, out_doc)

            for tag, dp in (("PLE=ON", p1b_on), ("PLE=OFF", p1b_off)):
                print(f"  [1b-i NL Causal Multipole {tag}] ({dp['elapsed_s']}s) err={dp['conservation']}:", flush=True)
                for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
                    r = dp["nl_multipole_dla"][g]
                    print(f"    {g:8s}: Raw={r['Raw_NL']:+6.2f} | y0={r['y_0']:+6.2f}(FA={r['y_0_FA']:+5.2f},DN={r['y_0_DN']:+5.2f}) "
                          f"Inn={r['y_innov']:+6.2f}(FA={r['y_innov_FA']:+5.2f},DN={r['y_innov_DN']:+5.2f}) "
                          f"| OddH={r['y_odd_H']:+6.2f} CurvH={r['y_curv_H']:+6.2f} | ORTH60={r['CI_ORTH_60']:+6.2f} DIFF70={r['CI_DIFF_70']:+6.2f} HOUSE80={r['CI_HOUSE_80']:+6.2f} "
                          f"| NP(Odd={r['y_odd_NP']:+5.2f},H60={r['CI_NP_HOUSE_60']:+5.2f})", flush=True)
                print(f"  [1b-ii 3-Way Provenance {tag}] DN_PastSurvive(E/A/N/EX):", flush=True)
                for g in ("T_EN", "T_ML", "WL", "OB", "EOS", "TD1_FP", "PAD2200"):
                    dn_g = dp["dn_past_provenance"]["by_group"][g]
                    fa_g = dp["fa_past_provenance"]["by_group"][g]
                    print(f"    {g:8s}: DN_PS(E={dn_g['E']:+5.2f}, A={dn_g['A']:+5.2f}, N={dn_g['N']:+5.2f}, EX={dn_g['EXACT']:+5.2f}) "
                          f"| FA_Past(E={fa_g['E']:+5.2f}, A={fa_g['A']:+5.2f}, N={fa_g['N']:+5.2f}, EX={fa_g['EXACT']:+5.2f})", flush=True)
                if "CN4_OB_Mars_Quito" in dp["dn_past_provenance"]["key_items"]:
                    print(f"    [Quito Matched] CN4_OB: DN={dp['dn_past_provenance']['key_items']['CN4_OB_Mars_Quito']} FA={dp['fa_past_provenance']['key_items']['CN4_OB_Mars_Quito']}", flush=True)
                    if "PAD_2200" in dp["dn_past_provenance"]["key_items"]:
                        print(f"    [Quito Matched] PAD2200: DN={dp['dn_past_provenance']['key_items']['PAD_2200']} FA={dp['fa_past_provenance']['key_items']['PAD_2200']}", flush=True)

            # --- PART 2: Shootout (`Raw`, `Raw_PLE_OFF`, 8 Candidates `A..H`, `PLE=OFF` per family, Target-Locked Controls, Raw+Winner `M1-PARITY`) ---
            print("[PART 2] Running TRAIN-36 Shootout (8 Frozen CI-NL Candidates + PLE=OFF + Target-Locked p77 Controls + Raw/Winner M1)...", flush=True)
            t_p2 = time.time(); p2_res: Dict[str, Any] = {}
            raw_res = eval_train36_p77(engine, nl_blocks, batch_t36, None, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            raw_po = eval_train36_p77(engine, nl_blocks, batch_t36, P77Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            p2_res["Raw_35B"] = raw_res; p2_res["Raw_35B_PLE_OFF"] = raw_po
            print(f"  [P2] Raw_35B        : Core={raw_res['Core_p']:.3f} Irred={raw_res['Irred_Core_p']:.3f} WL={raw_res['WL_p']:.3f} OB0f={raw_res['OB_p_tok0_fixed']:.3f} EOS={raw_res['EOS_p']:.3f}(ne={raw_res['non_eos_p_eos']:.3f}) meta={raw_res['meta_leak_rate']:.2f} T_EN={raw_res['T_EN']:+.2f} T_ML={raw_res['T_ML']:+.2f}(med={raw_res['T_ML_med']:+.2f}) Bal={raw_res['Triv_Bal']:+.2f}", flush=True)
            print(f"  [P2] Raw_35B_PLE_OFF: Core={raw_po['Core_p']:.3f} Irred={raw_po['Irred_Core_p']:.3f} WL={raw_po['WL_p']:.3f} OB0f={raw_po['OB_p_tok0_fixed']:.3f} EOS={raw_po['EOS_p']:.3f}(ne={raw_po['non_eos_p_eos']:.3f}) meta={raw_po['meta_leak_rate']:.2f} T_EN={raw_po['T_EN']:+.2f} T_ML={raw_po['T_ML']:+.2f}(med={raw_po['T_ML_med']:+.2f}) Bal={raw_po['Triv_Bal']:+.2f}", flush=True)

            # Critic #84: Baseline `Raw_35B` `M1-PARITY`
            raw_m1 = eval_train36_p77(engine, nl_blocks, batch_t36, None, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n, exact_m1=True)
            raw_m1_diff = {k: round(abs(float(raw_m1[k]) - float(raw_res[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            print(f"  [M1-BASE] Raw_35B   : max_diff={max(raw_m1_diff.values()):.4f} {raw_m1_diff}", flush=True)

            for c in cands:
                rc = eval_train36_p77(engine, nl_blocks, batch_t36, c, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
                p2_res[c.name] = rc
                print(f"  [P2] {c.name:25s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) meta={rc['meta_leak_rate']:.2f} "
                      f"T_EN={rc['T_EN']:+.2f} T_ML={rc['T_ML']:+.2f}(med={rc['T_ML_med']:+.2f}) Bal={rc['Triv_Bal']:+.2f} maxT={rc['max_triv_m']:+.2f}({rc['worst_triv_id']}) "
                      f"l2={rc['mean_nl_l2']:.3f} drel={rc['mean_nl_drel']:.3f}(T/C={rc['drel_sel_ratio_nl']:.2f}) elig={int(rc['elig_rcm'])}", flush=True)

            # Mandatory `PLE=OFF` parity check on best representative of EACH of the 4 subfamilies
            p2_ple_off: Dict[str, Any] = {}
            for fam_cands in (
                ["P77_A_CIORTH_g30", "P77_B_CIORTH_g60"],
                ["P77_C_CIDIFF_g35", "P77_D_CIDIFF_g70"],
                ["P77_E_CIHOUSE_g40", "P77_F_CIHOUSE_g80"],
                ["P77_G_CINOPAST_ORTH_g50", "P77_H_CINOPAST_HOUSE_g60"],
            ):
                best_f = min(fam_cands, key=lambda n: (0 if p2_res[n]["elig_rcm"] else 1, -p2_res[n]["Irred_Core_p"] if p2_res[n]["Irred_Core_p"] < 0.85 else 0.0, p2_res[n]["Triv_Bal"]))
                sp_po = dataclasses.replace(cands_by_name[best_f], name=f"{best_f}_PLE_OFF", ple_off=True)
                r_po = eval_train36_p77(engine, nl_blocks, batch_t36, sp_po, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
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
                ct = run_strict_controls_p77(engine, nl_blocks, batch_t36, cands_by_name[cn], p2_res[cn], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n)
                controls_out[cn] = {k: v for k, v in ct.items() if k != "rev_spec"}
                g = ct["gate"]
                print(f"  [CTRL] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(Core={ct['rev_l2m']['Core_p']:.3f},dual={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                      f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(Core={ct['null3_mean']['Core_p']:.3f},each_dual={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
                      f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
                      f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                      f"J05={g['jitter05_stable']}(dTML={ct['jitter05']['dT_ML']},maxD={ct['jitter05']['max_item_delta']})", flush=True)

            w_m1 = eval_train36_p77(engine, nl_blocks, batch_t36, cands_by_name[w_name], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n, exact_m1=True)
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

        # --- PART 0: Exact 8-Component DLA (`Raw`, `Raw_PLE_OFF`, Winner, Winner `PLE=OFF`, Runner-Up) ---
        print("[PART 0] Running Exact 8-Component Conserved DLA (`Raw`, `Raw_PLE_OFF`, Winner, Winner `PLE=OFF`, Runner-Up)...", flush=True)
        dla_targets: List[Tuple[str, Optional[P77Spec]]] = [
            ("Raw_35B", None),
            ("Raw_35B_PLE_OFF", P77Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
            (w_name, cands_by_name[w_name]),
            (f"{w_name}_PLE_OFF", dataclasses.replace(cands_by_name[w_name], name=f"{w_name}_PLE_OFF", ple_off=True)),
        ]
        if runner_name and runner_name != w_name:
            dla_targets.append((runner_name, cands_by_name[runner_name]))
        out_doc["part0_dla8_exact3term"] = {}
        for dnm, dsp in dla_targets:
            d_r = run_exact_8comp_dla_p77(engine, nl_blocks, dsp, dn_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            out_doc["part0_dla8_exact3term"][dnm] = d_r
            gm = d_r["group_margin_dla"]
            print(f"  [DLA] {dnm:30s} err=({d_r['conservation']['total_rel_err']},{d_r['conservation']['dn_norm_err']}) | "
                  f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
                  f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
                  f"OB(DN_PS={gm['OB']['DN_PastSurvive']:+.2f},FA={gm['OB']['FullAttn_Tot']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
                  f"PAD2200(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},NL={gm['PAD2200']['NL_Block']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})", flush=True)
        _atomic_json_save(out_path, out_doc)

    # --- PART 3: Full Zero-Bleed Exact Live Audit (`p77` Hardened Graders + Non-Crashing Gate-0) ---
    print("[PART 3] Running Tightened 6-Pair Non-Stopping Gate-0 & Full Exact Live Audit (`p77` Graders)...", flush=True)
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)
    raw_g0 = _verify_gate0_tight_p77(engine, nl_blocks, g0_p_short, g0_p_long, None, dn_1p, eos_ids, pad_id)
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
        )
        rev_p2 = ctrl_map[an]["rev_l2m"]
        rev_dual_ok = bool(ctrl_map[an]["gate"]["rev_dual"]["dual_matched"])
        out_doc["part3_live_audit"]["audits"][an] = run_full_part3_audit_p77(
            engine, nl_blocks, sp, rev_sp, p2_res_map[an], rev_p2, rev_dual_ok,
            raw_g0, g0_p_short, g0_p_long, eval_suite, fp_items, pad_item,
            triv_items, arith8, td_probes, fict_probes, enc_suite, dn_1p, eos_ids, pad_id,
        )
        _atomic_json_save(out_path, out_doc)

    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 77 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
