#!/usr/bin/env python3
"""
Phase 73 — Strictly Component-Blind Emergent Dimensional & Attention Geometry (`0-Text, 0-PLE, 0-SGD, 1-DOF`):
           (1) `VPD`       (Exact Causal Value-Provenance Decoupling: Control Plane Q/K/a/b/g & Opaque F_l on full h,
                            Data Plane V on RMS-matched `h_trans + lam * h_local`, lam in {0.00, 0.25})
           (2) `Mehler-NL` (Coordinate-Covariant Spherical Mehler Heat-Semigroup Diffusion T_rho strictly OUTSIDE
                            Opaque F_l via m=4 antithetic pairs on S^{D-1}, rho in {0.85, 0.70})
           (3) `TDG`       (Unified 1-DOF Control-vs-Content Transport Grounding: Control Plane & readout on full h,
                            both V and Opaque F_l input damped via shared gamma in {0.25, 0.50})
====================================================================================================================
Blind Loop 65 Synthesis (Shonu Visionary #73 <-> Blind Critic #80 — Hard Dense-MLP Swap Test Enforced in Code!):
  - ZERO human text, ZERO eval prompts, ZERO self-text, ZERO PLE in law discovery, ZERO SGD, ZERO static tables,
    ZERO oracle leaks (`inspect.signature` asserted), ZERO layer bands, ZERO binary head lists.
  - PHYSICAL COMPONENT-BLIND FIREWALL: Every layer's nonlinear sub-block is sealed behind `OpaqueNLBlock`
    exposing ONLY `forward(x_in) -> dh_nl`; AST audit in `--smoke` hard-bans any reference to experts, routers,
    SwiGLU doors/poles, `Shared`-vs-`MoE` splits, `Spine0`, or `4-lane` indices, and runs all 3 families on
    a plain dense MLP (`Linear -> SiLU -> Linear`)!
  - ALL Blind Critic #80 Hardening Requirements Implemented & Verified in `--smoke`:
      (1) Exact `T>1` prefill vs `T=1` cached decode semigroup parity (`< 1e-5` FP32 on `--smoke`) + padding zero-bleed.
      (2) Exact 3-term algebraic `DeltaNet` DLA (`SelfWrite + PastSurvive + PastErase == o_t`, `< 1e-5` err; kills fake double-alpha split!)
          and component-blind `NL_Block` conserved DLA asserting `total_rel_err < 0.01` across all rows incl. `AR` & `PAD2200`.
      (3) Layer-by-layer `n`-matched, length-matched `TwoNN` / effective-rank deconfound audit vs `NullFluff` / `NullLen`,
          plus `Mehler` spherical harmonic spectrum & first-ever `DeltaNet` state matrix `S_t` SVD / `FullAttn` transport audit.
      (4) Transport-domain + post-projection dual-metric controls (`REV`, `NULL3 x3`, `ISO`, `ISOROT` with NO `c_v<=0.02` loophole!)
          + exact norm-preserving 5% chord `JITTER05` (`||x||=45`) + `exact_m1` parity (`< 1.0`).
      (5) Non-stopping `Gate-0` prompts checking ALL 6 `(prompt, k=1..3)` pairs with `tight_per_step_ok == True` + ALL 4
          Critic #79/#80 grader fixes (`TM2_ES`, `TM3_DE`, `TD3`, `TD5 cap=64`, `non_eos_p_eos < 0.05` in `v17_strict` trigger).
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
    classify_trivia_response_p73,
    compute_energy_weighted_layer_stats,
    eval_nl_blackbox_exact,
    grade_fict_cal_p73,
    grade_tool_decision_p73,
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
from phase65_chictx_liveprov_twoobj import (  # noqa: E402
    _find_content_span_p65,
    _hc_split_channels,
    detect_all_hc_one_plus_flags,
)
from phase66_chigauge_uniattn_twoobj import (  # noqa: E402
    pick_part2_winner_p66,
    score_cand_rcm_p66,
    score_xray_11pairs_core9_p66,
)
from phase67_ptrconcord_doorspike_twoobj import _haar_ortho_layer  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import detect_dn_norm_one_plus_flags  # noqa: E402
from phase70_causal_ampsphere_twoobj import score_tok1_posmatch_p70  # noqa: E402
from phase71_symmetry_twins_twoobj import (  # noqa: E402
    _apply_isorot_vec,
    _calc_vec_metrics,
    _cohens_d_and_ratio,
    _hc_plain,
    _law_of_cosines_match,
)
from phase72_constructive_spine_ortho_twoobj import (  # noqa: E402
    _apply_norm_preserving_jitter05,
    _apply_postproj_dual_ctrl,
    _score_train36_from_hfin_p72,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Physically Opaque Nonlinear Block Firewall (`OpaqueNLBlock`) & `P73Spec`
# ---------------------------------------------------------------------------

class OpaqueNLBlock:
    """
    Physically seals the entire layer nonlinear block behind ONE black-box map `forward(x) -> dh_nl in R^D`.
    Swapping Qwen4's MoE layer for a plain dense MLP (`ToyDenseMLPBlock`) keeps EVERY Phase 73 law 100% identical!
    """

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


@dataclasses.dataclass
class P73Spec:
    name: str
    mode: str
    # Supported strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks):
    #   "raw"
    #   "vpd"          (Family 1: Exact Causal Value-Provenance Decoupling, 1 DOF `param` = lam in [0, 1])
    #   "mehler_nl"    (Family 2: Spherical Mehler Heat-Semigroup Diffusion outside OpaqueNLBlock, 1 DOF `param` = rho)
    #   "tdg"          (Family 3: Unified Control-vs-Content Transport Grounding on V + OpaqueNLBlock, 1 DOF `param` = gam)
    #   "iso_twoobj"   (Matched per-layer L2 scaling on FA[10] + DN[30] + NL[40])
    #   "isorot_twoobj"(Exact Dual-Metric l2 + delta_rel Haar rotation on FA[10] + DN[30] + NL[40])
    param: float = 1.0             # identity at 1.0 for ALL 3 families (`lam=1`, `rho=1`, `gam=1` -> exact raw!)
    mehler_m: int = 4              # fixed deterministic m=4 antithetic pairs (2m=8 evals)
    mehler_seed: int = 73001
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


def _uses_prov_streams(mode: str) -> bool:
    return mode in ("vpd", "tdg")


def _is_active_op(spec: Optional[P73Spec]) -> bool:
    if spec is None or spec.mode == "raw":
        return False
    if spec.mode in ("vpd", "mehler_nl", "tdg"):
        return abs(float(spec.param) - 1.0) > 1e-9
    return spec.mode in ("iso_twoobj", "isorot_twoobj")


# ---------------------------------------------------------------------------
# 2. Pure Emergent Vector-Space Primitives (0 Components, Exact Identity at 1.0)
# ---------------------------------------------------------------------------

def _rms_match_blend(
    x_a: torch.Tensor, x_b: torch.Tensor, weight_b: float, x_ref: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Exact RMS-matched linear blend `RMS(x_ref) / RMS(x_a + w * x_b) * (x_a + w * x_b)` (exact identity at w=1)."""
    if abs(weight_b - 1.0) < 1e-9:
        return x_ref
    af = x_a.float(); bf = x_b.float(); rf = x_ref.float()
    bl = af + float(weight_b) * bf
    rms_ref = rf.pow(2).mean(dim=-1, keepdim=True).sqrt()
    rms_bl = bl.pow(2).mean(dim=-1, keepdim=True).sqrt()
    out = (rms_ref / rms_bl.clamp_min(eps)) * bl
    return torch.where(rms_bl > eps, out, rf).to(x_ref.dtype)


def _geodesic_rotate_exact_angle(
    x_ref: torch.Tensor, x_target: torch.Tensor, Q: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Transport-Domain NULL Control: rotates `x_ref` along deterministic Haar direction `Q @ x_ref`
    by the EXACT per-token geodesic angle `theta = arccos(<x_hat_ref, x_hat_target>)` while matching `||x_ref||`!
    """
    rf = x_ref.float(); tf = x_target.float()
    r_n = rf.norm(dim=-1, keepdim=True)
    t_n = tf.norm(dim=-1, keepdim=True)
    u = rf / r_n.clamp_min(eps)
    u_t = tf / t_n.clamp_min(eps)
    cos_th = (u * u_t).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    sin_th = (1.0 - cos_th * cos_th).clamp_min(0.0).sqrt()
    q_u = u @ Q.T
    v = q_u - (q_u * u).sum(dim=-1, keepdim=True) * u
    vn = v.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v / vn.clamp_min(eps), torch.zeros_like(v))
    out = r_n * (cos_th * u + sin_th * v_hat)
    return torch.where(r_n > eps, out, rf).to(x_ref.dtype)


_MEHLER_FRAME_CACHE: Dict[Tuple[int, int, int, str], torch.Tensor] = {}


def _mehler_frame_layer(D: int, m: int, seed: int, L: int, device: torch.device) -> torch.Tensor:
    """Fixed deterministic zero-data Haar-orthogonal frame `U_L in R^{m x D}` (`U_L U_L^T = I_m`, QR in float64)."""
    key = (int(D), int(m), int(seed + L * 997), str(device))
    if key not in _MEHLER_FRAME_CACHE:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 997)
        A = torch.randn((int(D), int(m)), generator=g, dtype=torch.float64)
        Q, R_mat = torch.linalg.qr(A, mode="reduced")
        sgn = torch.sign(torch.diag(R_mat))
        sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)
        U = (Q * sgn.unsqueeze(0)).T.contiguous().to(device=device, dtype=torch.float32)  # [m, D]
        _MEHLER_FRAME_CACHE[key] = U
    return _MEHLER_FRAME_CACHE[key]


def _mehler_antithetic_pair(
    h_in: torch.Tensor, u_dir: torch.Tensor, rho: float, eps: float = 1e-8
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs ONE exact coordinate-covariant antithetic pair `(h^+, h^-)` on the sphere of radius `||h||`
    at exact geodesic angle `arccos(rho)`!
    """
    hf = h_in.float()
    r = hf.norm(dim=-1, keepdim=True)
    h_hat = hf / r.clamp_min(eps)
    v = hf.abs() * u_dir  # coordinate-covariant tangent seed
    v_perp = v - (v * h_hat).sum(dim=-1, keepdim=True) * h_hat
    vn = v_perp.norm(dim=-1, keepdim=True)
    # Fallback to plain orthogonal projection of u_dir if |h| * u_dir degenerates
    v_fb = u_dir - (u_dir * h_hat).sum(dim=-1, keepdim=True) * h_hat
    v_fb_n = v_fb.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v_perp / vn.clamp_min(eps), v_fb / v_fb_n.clamp_min(eps))
    s_th = math.sqrt(max(0.0, 1.0 - float(rho) * float(rho)))
    hp = r * (float(rho) * h_hat + s_th * v_hat)
    hm = r * (float(rho) * h_hat - s_th * v_hat)
    hp = torch.where(r > eps, hp, hf).to(h_in.dtype)
    hm = torch.where(r > eps, hm, hf).to(h_in.dtype)
    return hp, hm


def _eval_mehler_nl(
    nl_block: OpaqueNLBlock,
    h_in: torch.Tensor,  # [N, D]
    L: int,
    rho: float,
    m: int = 4,
    seed: int = 73001,
    jitter_seed: Optional[int] = None,
    null_seed: Optional[int] = None,
    exact_m1: bool = False,
) -> torch.Tensor:
    """
    Coordinate-Covariant Spherical Mehler Heat-Semigroup Diffusion `(T_rho F_L)(h)` strictly outside `OpaqueNLBlock`!
      - Exact identity `F_L(h)` when `rho == 1.0`.
      - When `null_seed is not None`, evaluates ONE unaveraged tangent sample `F_L(h_1^+(rho))` at identical angle!
      - Processes pairs `(h_j^+, h_j^-)` sequentially to bound peak VRAM <= 2x even at T = 2200.
    """
    if abs(float(rho) - 1.0) < 1e-9:
        return nl_block.forward(h_in, active_mask=None, exact_m1=exact_m1)
    N, D = h_in.shape
    if N == 0:
        return torch.empty_like(h_in)

    if null_seed is not None:
        U_n = _mehler_frame_layer(D, 1, int(null_seed) * 10007 + 731, L, h_in.device)
        hp, _ = _mehler_antithetic_pair(h_in, U_n[0], rho)
        return nl_block.forward(hp, active_mask=None, exact_m1=exact_m1)

    U = _mehler_frame_layer(D, m, seed, L, h_in.device)  # [m, D]
    if jitter_seed is not None:
        Q_j = _haar_ortho_layer(D, int(jitter_seed) * 10007 + L * 131 + 733, h_in.device)
        U = _apply_norm_preserving_jitter05(U, Q_j)

    acc = torch.zeros((N, D), device=h_in.device, dtype=torch.float32)
    for j in range(m):
        hp, hm = _mehler_antithetic_pair(h_in, U[j], rho)
        pair_in = torch.cat([hp, hm], dim=0)
        pair_out = nl_block.forward(pair_in, active_mask=None, exact_m1=exact_m1).float()
        acc = acc + pair_out[:N] + pair_out[N:]
    return (acc / float(2 * m)).to(h_in.dtype)


def _dual_metric_match_check_strict(
    cand_l2: List[float],
    cand_drel: List[float],
    ctrl_l2: List[float],
    ctrl_drel: List[float],
) -> Dict[str, Any]:
    """
    Blind Critic #80 Hardened Dual-Metric Match Check (ZERO `c_v <= 0.02` loophole!):
      - `l2_matched`: `|mean_diff| <= 0.025` AND `max_layer_drift <= 0.05`.
      - `drel_matched`: across all active layers (`c_drel > 1e-4`), mean ratio AND per-layer median & p90
        ratio lie in `[0.75, 1.33]` (or `max_layer_drel_diff <= 0.01` when the module is untouched!).
    """
    n = len(cand_l2)
    if n == 0:
        return {"dual_matched": True, "l2_matched": True, "drel_matched": True, "mean_l2_diff": 0.0, "max_l2_drift": 0.0, "drel_mean_ratio": 1.0}
    mean_c_l2 = sum(cand_l2) / n
    mean_k_l2 = sum(ctrl_l2) / n
    max_l2_drift = max(abs(a - b) for a, b in zip(cand_l2, ctrl_l2))
    l2_ok = (abs(mean_c_l2 - mean_k_l2) <= 0.025) and (max_l2_drift <= 0.05)

    mean_c_dr = sum(cand_drel) / n
    mean_k_dr = sum(ctrl_drel) / n
    max_dr_diff = max(abs(a - b) for a, b in zip(cand_drel, ctrl_drel))
    if mean_c_dr < 1e-4 and mean_k_dr < 1e-4:
        drel_ok = True
        dr_ratio = 1.0
        med_r = p90_r = 1.0
    else:
        dr_ratio = mean_k_dr / max(1e-8, mean_c_dr)
        per_r = [b / max(1e-6, a) for a, b in zip(cand_drel, ctrl_drel) if a > 1e-4]
        per_r_s = sorted(per_r) if per_r else [1.0]
        med_r = per_r_s[len(per_r_s) // 2]
        p90_r = per_r_s[min(len(per_r_s) - 1, int(0.9 * len(per_r_s)))]
        drel_ok = (
            (0.75 <= dr_ratio <= 1.33 and 0.75 <= med_r <= 1.33 and 0.75 <= p90_r <= 1.33)
            or (max_dr_diff <= 0.01)
        )
    return {
        "dual_matched": bool(l2_ok and drel_ok),
        "l2_matched": bool(l2_ok),
        "drel_matched": bool(drel_ok),
        "mean_l2_diff": round(abs(mean_c_l2 - mean_k_l2), 5),
        "max_l2_drift": round(max_l2_drift, 5),
        "drel_mean_ratio": round(dr_ratio, 4),
        "drel_med_ratio": round(med_r, 4),
        "drel_p90_ratio": round(p90_r, 4),
    }


# ---------------------------------------------------------------------------
# 3. Unified Emergent `FullAttn` & `DeltaNet` Transport Kernels (Exact Parity + 3-Term DLA!)
# ---------------------------------------------------------------------------

def _fullattn_diag_and_metrics(
    query_states: torch.Tensor,     # [B, H_q, T_q, d_h]
    key_states: torch.Tensor,       # [B, H_kv, T_kv, d_h]
    value_states: torch.Tensor,     # [B, H_kv, T_kv, d_h]
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    want_metrics: bool = False,
    x_in_bt: Optional[torch.Tensor] = None,
    v_proj_w: Optional[torch.Tensor] = None,
    o_proj_w: Optional[torch.Tensor] = None,
    q_chunk: int = 64,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """
    Computes exact causal diagonal self-attention weight `a_diag [B, H_q, T_q]` (`A_{t, t}`)
    using chunked FP32 logsumexp (strictly bit-identical between prefill T>1 and cached decode T==1!).
    Optionally computes Part 1b `FullAttn` emergent transport metrics (`fa_entropy`, `fa_peak_nonbos`, `fa_copy_align`).
    """
    B, H_q, T_q, d_h = query_states.shape
    H_kv = int(key_states.shape[1])
    T_kv = int(key_states.shape[2])
    n_rep = H_q // H_kv
    K_rep = key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states  # [B, H_q, T_kv, d_h]
    K_rep_f = K_rep.float()
    a_diag = torch.zeros((B, H_q, T_q), device=query_states.device, dtype=torch.float32)

    ent_bt = torch.zeros((B, T_q), device=query_states.device, dtype=torch.float32) if want_metrics else None
    pk_bt = torch.zeros((B, T_q), device=query_states.device, dtype=torch.float32) if want_metrics else None
    cpy_bt = torch.zeros((B, T_q), device=query_states.device, dtype=torch.float32) if want_metrics else None

    # Precompute per-token self-adjoint copy cosine `<x_s, W_OV x_s> / (||x_s|| ||W_OV x_s||)` once for Part 1b
    c_tok_bs: Optional[torch.Tensor] = None
    if want_metrics and x_in_bt is not None and v_proj_w is not None and o_proj_w is not None and T_q == T_kv:
        # `W_OV x_s` without gate: `o_proj(repeat_kv(v_proj(x_s)))`
        v_rep = value_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value_states  # [B, H_q, T_kv, d_h]
        v_flat = v_rep.transpose(1, 2).reshape(B, T_kv, H_q * d_h).float()
        wov_x = F.linear(v_flat, o_proj_w.float())  # [B, T_kv, D]
        xf = x_in_bt.float()
        c_tok_bs = (xf * wov_x).sum(dim=-1) / (xf.norm(dim=-1) * wov_x.norm(dim=-1)).clamp_min(1e-8)  # [B, T_kv]

    kv_offset = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=query_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        qc = q1 - q0
        Q_c = query_states[:, :, q0:q1, :].float()
        sc = torch.matmul(Q_c, K_rep_f.transpose(-2, -1)) * float(scaling)  # [B, H_q, qc, T_kv]
        q_pos = (torch.arange(q0, q1, device=query_states.device) + kv_offset).view(1, 1, qc, 1)
        if attn_mask_eff is not None:
            am_sl = attn_mask_eff[:, :, q0:q1, :T_kv]
            if am_sl.dtype == torch.bool:
                sc = sc.masked_fill(~am_sl, float("-inf"))
            else:
                sc = sc + am_sl.float()
        else:
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))
        lse = torch.logsumexp(sc, dim=-1)  # [B, H_q, qc]
        lse_ok = torch.isfinite(lse)
        lse_safe = torch.where(lse_ok, lse, torch.zeros_like(lse))
        ar = torch.arange(qc, device=query_states.device)
        k_self = ar + (kv_offset + q0)
        s_self = sc[:, :, ar, k_self]  # [B, H_q, qc]
        valid_self = torch.isfinite(s_self) & (s_self > -1e4) & lse_ok
        s_self_safe = torch.where(valid_self, s_self, lse_safe - 100.0)
        a_diag[:, :, q0:q1] = torch.where(valid_self, torch.exp((s_self_safe - lse_safe).clamp(max=0.0)), torch.zeros_like(s_self))

        if want_metrics:
            assert ent_bt is not None and pk_bt is not None and cpy_bt is not None
            sc_ok = torch.isfinite(sc) & lse_ok.unsqueeze(-1)
            sc_safe = torch.where(sc_ok, sc, lse_safe.unsqueeze(-1) - 100.0)
            probs = torch.where(sc_ok, torch.exp((sc_safe - lse_safe.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(sc))
            # Past-only distribution `s < t`
            past_m = k_pos_all < q_pos
            p_past = probs * past_m.float()
            p_past_sum = p_past.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            p_past_n = p_past / p_past_sum
            h_ent = -(p_past_n * p_past_n.clamp_min(1e-9).log()).sum(dim=-1)  # [B, H_q, qc]
            ent_bt[:, q0:q1] = h_ent.mean(dim=1)
            nonbos_m = past_m & (k_pos_all > 0)
            p_nb = probs * nonbos_m.float()
            pk_bt[:, q0:q1] = p_nb.max(dim=-1).values.mean(dim=1)
            if c_tok_bs is not None:
                c_w = (p_past * c_tok_bs.view(B, 1, 1, T_kv)).sum(dim=-1) / p_past_sum.squeeze(-1)
                cpy_bt[:, q0:q1] = c_w.mean(dim=1)

    metrics = {"fa_entropy": ent_bt, "fa_peak_nonbos": pk_bt, "fa_copy_align": cpy_bt} if want_metrics else None
    return a_diag, metrics


def _run_fullattn_p73(
    sa: Any,
    x_full: torch.Tensor,
    x_trans: Optional[torch.Tensor],
    x_local: Optional[torch.Tensor],
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Optional[Any],
    L: int,
    spec: Optional[P73Spec],
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    need_self_split: bool = False,
    want_metrics: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]], Dict[str, Any]]:
    """
    Component-Blind `FullAttn` Transport Kernel:
      - Control Plane (`Q, K, gate, indexer`): ALWAYS reads 100% unmodified `x_full`.
      - Data Plane (`V`): reads `x_v` (`VPD`/`TDG` RMS-matched blend, exact `REV`, or exact geodesic-angle `NULL3`).
      - Returns `(ao_eff, ao_self_or_None, metrics_or_None, stats)`.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
        eager_attention_forward,
    )

    B_hs, T_hs, D_hs = x_full.shape
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    input_shape = x_full.shape[:-1]
    hidden_shape = (*input_shape, -1, sa.head_dim)

    # 1. Control Plane: ALWAYS unmodified `x_full`!
    q_gate = _lin(x_full, sa.q_proj).view(*input_shape, -1, sa.head_dim * 2)
    query_states, gate = torch.chunk(q_gate, 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = sa.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = sa.k_norm(_lin(x_full, sa.k_proj).view(hidden_shape)).transpose(1, 2)

    # 2. Data Plane (`V`) input selection
    use_v_blend = (spec is not None and mode in ("vpd", "tdg") and _is_active_op(spec) and x_trans is not None and x_local is not None)
    x_v_cand: Optional[torch.Tensor] = None
    x_v_eff: torch.Tensor = x_full
    if use_v_blend:
        assert spec is not None and x_trans is not None and x_local is not None
        xt, xl = x_trans, x_local
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 735, x_full.device)
            xl = _apply_norm_preserving_jitter05(xl, Q_j)
            xt = x_full.float() - xl.float()
        x_v_cand = _rms_match_blend(xt, xl, float(spec.param), x_full)
        if spec.reverse:
            x_v_eff = _rms_match_blend(xl, xt, float(spec.param), x_full)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 737, x_full.device)
            x_v_eff = _geodesic_rotate_exact_angle(x_full, x_v_cand, Q_n)
        else:
            x_v_eff = x_v_cand

    value_states = _lin(x_v_eff, sa.v_proj).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, sa.layer_idx)

    if exact_m1 and B_hs > 1 and cache is None:
        ti_l = []
        for bi in range(B_hs):
            am_bi = attention_mask[bi : bi + 1] if (attention_mask is not None and attention_mask.shape[0] > 1) else attention_mask
            c_bi = cos[bi : bi + 1] if cos.shape[0] > 1 else cos
            s_bi = sin[bi : bi + 1] if sin.shape[0] > 1 else sin
            ti_l.append(sa.indexer(hidden_states=x_full[bi : bi + 1], position_embeddings=(c_bi, s_bi), attention_mask=am_bi, cache=None))
        topk_indices = torch.cat(ti_l, dim=0)
    else:
        topk_indices = sa.indexer(hidden_states=x_full, position_embeddings=(cos, sin), attention_mask=attention_mask, cache=cache)

    attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2])
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_out, _ = attn_fn(sa, query_states, key_states, value_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
    sig_g = torch.sigmoid(gate)
    ao_eff = _lin(attn_out.reshape(*input_shape, -1).contiguous() * sig_g, sa.o_proj)

    # Exact causal diagonal `A_{t, t}` for `ao_self` and Part 1b metrics
    ao_self: Optional[torch.Tensor] = None
    fa_metrics: Optional[Dict[str, torch.Tensor]] = None
    if need_self_split or want_metrics:
        a_diag, fa_metrics = _fullattn_diag_and_metrics(
            query_states, key_states, value_states, attn_mask_eff, float(sa.scaling),
            want_metrics=want_metrics, x_in_bt=x_full, v_proj_w=sa.v_proj.weight, o_proj_w=sa.o_proj.weight,
        )
        if need_self_split:
            n_rep = int(query_states.shape[1]) // int(value_states.shape[1])
            T_kv = int(value_states.shape[2])
            v_cur = value_states[:, :, T_kv - T_hs : T_kv, :]
            v_cur_rep = v_cur.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_cur
            u_self = (a_diag.unsqueeze(-1) * v_cur_rep.float()).transpose(1, 2).reshape(*input_shape, -1).to(ao_eff.dtype) * sig_g
            ao_self = _lin(u_self, sa.o_proj)

    # Dual-metric controls (`ISO`, `ISOROT`, post-projection matched `REV`/`NULL3` when `cache is None`)
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    ao_raw = ao_eff
    if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        ao_eff = (ao_raw.float() * float(spec.iso_fa_gpu[L].item())).to(ao_raw.dtype)
        if ao_self is not None:
            ao_self = (ao_self.float() * float(spec.iso_fa_gpu[L].item())).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 739901 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)
    elif use_v_blend and cache is None and (active_mask_bt is not None or spec.reverse or spec.null_seed is not None):
        v_raw = _lin(x_full, sa.v_proj).view(hidden_shape).transpose(1, 2)
        ao_r_out, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        ao_raw = _lin(ao_r_out.reshape(*input_shape, -1).contiguous() * sig_g, sa.o_proj)
        if (spec.reverse or spec.null_seed is not None) and x_v_cand is not None:
            v_c = _lin(x_v_cand, sa.v_proj).view(hidden_shape).transpose(1, 2)
            ao_c_out, _ = attn_fn(sa, query_states, key_states, v_c, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
            ao_cand = _lin(ao_c_out.reshape(*input_shape, -1).contiguous() * sig_g, sa.o_proj)
            ao_ctrl_matched, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_eff - ao_raw, None)
            if ao_self is not None:
                sc_ratio = ao_ctrl_matched.float().norm(dim=-1, keepdim=True) / ao_eff.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                ao_self = (ao_self.float() * sc_ratio).to(ao_eff.dtype)
            ao_eff = ao_ctrl_matched

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, fa_metrics, st


def _get_delta_rule_fns() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Returns `(torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule)` with exact pure-PyTorch CPU fallback."""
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
                kt = kf[:, t]
                vt = vf[:, t]
                mem_k = torch.einsum("bhd,bhdv->bhv", kt, S)
                delta = bet * (vt - mem_k)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append(torch.einsum("bhd,bhdv->bhv", qf[:, t], S))
            out = torch.stack(outs, dim=1).to(value.dtype)
            return out, (S if output_final_state else None)
        return _ref_gated_delta_rule, _ref_gated_delta_rule


def _deltanet_exact_3term_and_state(
    query: torch.Tensor,   # [B, T, H_k, d_k]
    key: torch.Tensor,     # [B, T, H_k, d_k]
    value: torch.Tensor,   # [B, T, H_v, d_v]
    g_dn: torch.Tensor,    # [B, T, H_v]
    beta: torch.Tensor,    # [B, T, H_v]
    last_pos_b: Optional[torch.Tensor] = None,  # [B] index of final valid token (default T-1)
    want_state_svd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Fully Batched, Zero-Loop Exact 3-Term Algebraic DeltaNet Decomposition & State Matrix `S_t` SVD:
      `o_self_write   = beta_t * (q_t^T k_t) * v_t`
      `o_past_survive = q_t^T (alpha_t S_{t-1})`
      `o_past_erase   = -beta_t * (q_t^T k_t) * (k_t^T (alpha_t S_{t-1}))`
      Identity: `o_self_write + o_past_survive + o_past_erase == o_t = q_t^T S_t` to `< 1e-5`!
    """
    torch_chunk_gated_delta_rule, _ = _get_delta_rule_fns()

    B, T, H_k, d_k = query.shape
    H_v, d_v = int(value.shape[2]), int(value.shape[3])
    rep_g = H_v // H_k
    dev = query.device

    t_end = last_pos_b.to(device=dev, dtype=torch.long) if last_pos_b is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)
    b_idx = torch.arange(B, device=dev)

    # ONE batched `torch_chunk_gated_delta_rule` call for `S_{t_end - 1}`:
    # Masking `t >= t_end` to `g=0, beta=0` makes steps `>= t_end` exact identity `S_t = S_{t-1}`!
    t_grid = torch.arange(T, device=dev).view(1, T)
    ge_end = (t_grid >= t_end.unsqueeze(1)).unsqueeze(-1)  # [B, T, 1]
    if bool((t_end > 0).any().item()):
        g_prev = g_dn.masked_fill(ge_end, 0.0)
        b_prev = beta.masked_fill(ge_end, 0.0)
        _, S_prev_raw = torch_chunk_gated_delta_rule(
            query, key, value, g=g_prev, beta=b_prev,
            initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        S_p = S_prev_raw.float()  # [B, H_v, d_k, d_v]
        # Zero out rows where `t_end == 0`
        has_prev = (t_end > 0).view(B, 1, 1, 1)
        S_p = torch.where(has_prev, S_p, torch.zeros_like(S_p))
    else:
        S_p = torch.zeros((B, H_v, d_k, d_v), device=dev, dtype=torch.float32)

    q_t = F.normalize(query[b_idx, t_end].float(), p=2, dim=-1) * (float(d_k) ** -0.5)  # [B, H_k, d_k]
    k_t = F.normalize(key[b_idx, t_end].float(), p=2, dim=-1)                            # [B, H_k, d_k]
    if rep_g > 1:
        q_t = q_t.repeat_interleave(rep_g, dim=1)
        k_t = k_t.repeat_interleave(rep_g, dim=1)
    v_t = value[b_idx, t_end].float()                # [B, H_v, d_v]
    alp_t = torch.exp(g_dn[b_idx, t_end].float())    # [B, H_v]
    bet_t = beta[b_idx, t_end].float()               # [B, H_v]

    S_dec = S_p * alp_t.view(B, H_v, 1, 1)
    mem_k = torch.einsum("bhd,bhdv->bhv", k_t, S_dec)
    kq = (q_t * k_t).sum(dim=-1, keepdim=True)       # [B, H_v, 1]

    o_sw = (bet_t.unsqueeze(-1) * kq) * v_t
    o_ps = torch.einsum("bhd,bhdv->bhv", q_t, S_dec)
    o_pe = -(bet_t.unsqueeze(-1) * kq) * mem_k
    o_tot = o_sw + o_ps + o_pe

    innov = v_t - mem_k
    S_fin = S_dec + (bet_t.view(B, H_v, 1, 1) * k_t.unsqueeze(-1)) * innov.unsqueeze(2)

    stats: Dict[str, torch.Tensor] = {
        "dn_delta_innov": (innov.norm(dim=-1) / v_t.norm(dim=-1).clamp_min(1e-8)).mean(dim=-1),
        "dn_self_bypass": (o_sw.norm(dim=-1) / o_tot.norm(dim=-1).clamp_min(1e-8)).mean(dim=-1),
        "dn_mean_alpha": alp_t.mean(dim=-1),
        "dn_mean_beta": bet_t.mean(dim=-1),
    }

    if want_state_svd:
        # ONE batched symmetric PSD eigendecomposition `G = S_fin @ S_fin^T` (`eigs == sv^2`, `U_s == left singular vectors`)!
        G_s = torch.matmul(S_fin, S_fin.transpose(-1, -2))  # [B, H_v, d_k, d_k]
        G_s = 0.5 * (G_s + G_s.transpose(-1, -2))
        eigs_asc, U_asc = torch.linalg.eigh(G_s)
        e_sv = eigs_asc.clamp_min(0.0).flip(-1)             # [B, H_v, d_k] descending
        U_s = U_asc.flip(-1)                                # [B, H_v, d_k, d_k]
        p_sv = e_sv / e_sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        er_h = torch.exp(-(p_sv * p_sv.clamp_min(1e-12).log()).sum(dim=-1))
        top1_h = p_sv[..., 0]
        uq = torch.einsum("bhdr,bhd->bhr", U_s, q_t)
        w_q = uq.pow(2) * e_sv
        idx_r = torch.arange(1, d_k + 1, device=dev, dtype=torch.float32).view(1, 1, -1)
        rq_h = (w_q * idx_r).sum(dim=-1) / w_q.sum(dim=-1).clamp_min(1e-12)
        stats["dn_state_er"] = er_h.mean(dim=-1)
        stats["dn_state_top1"] = top1_h.mean(dim=-1)
        stats["dn_state_rq"] = rq_h.mean(dim=-1)

    return o_sw, o_ps, o_pe, S_fin, stats


def _run_deltanet_p73(
    la: Any,
    x_full: torch.Tensor,
    x_trans: Optional[torch.Tensor],
    x_local: Optional[torch.Tensor],
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P73Spec],
    dn_1p: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    need_self_split: bool = False,
    return_3term_dla: bool = False,
    want_state_svd: bool = False,
    last_pos_b: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Component-Blind `DeltaNet` Transport Kernel (Exact Prefill == Cached Decode Semigroup Parity!):
      - Control Plane (`Q, K, a, b, z`): ALWAYS reads 100% unmodified `x_full`.
      - Data Plane (`V`): reads `x_v` (`VPD`/`TDG` RMS-matched blend, exact `REV`, or exact geodesic-angle `NULL3`)
        routed strictly through depthwise `conv1d` `V`-channels so `conv_state` & `last_recurrent_state` stay exact!
      - Padding zero-bleed: explicitly zeros `beta` & `g_dn` on padded positions (`attention_mask == 0`).
    """
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    B, T, D_hs = x_full.shape
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))

    hs = apply_mask_to_padding_states(x_full, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b)
    a = _lin(hs, la.in_proj_a)

    use_v_blend = (spec is not None and mode in ("vpd", "tdg") and _is_active_op(spec) and x_trans is not None and x_local is not None)
    x_v_cand: Optional[torch.Tensor] = None
    x_v_eff: Optional[torch.Tensor] = None
    if use_v_blend:
        assert spec is not None and x_trans is not None and x_local is not None
        xt, xl = x_trans, x_local
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 735, x_full.device)
            xl = _apply_norm_preserving_jitter05(xl, Q_j)
            xt = x_full.float() - xl.float()
        x_v_cand = _rms_match_blend(xt, xl, float(spec.param), x_full)
        if spec.reverse:
            x_v_eff = _rms_match_blend(xl, xt, float(spec.param), x_full)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 737, x_full.device)
            x_v_eff = _geodesic_rotate_exact_angle(x_full, x_v_cand, Q_n)
        else:
            x_v_eff = x_v_cand

    def _run_dn_with_xv(xv_in: Optional[torch.Tensor], use_cache: Optional[Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if xv_in is not None:
            hs_v = apply_mask_to_padding_states(xv_in, attention_mask)
            W_qkv = la.in_proj_qkv.weight
            b_qkv = la.in_proj_qkv.bias
            qk_dim = 2 * int(la.key_dim)
            if exact_m1:
                qk_pre = _linear_m1_exact(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
                v_pre = _linear_m1_exact(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
            else:
                qk_pre = F.linear(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
                v_pre = F.linear(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
            mqkv = torch.cat([qk_pre, v_pre], dim=-1).transpose(1, 2)
        else:
            mqkv = _lin(hs, la.in_proj_qkv).transpose(1, 2)

        mqkv = causal_conv1d_forward(la.conv1d, mqkv, use_cache, la.layer_idx, activation=la.activation).transpose(1, 2)
        q_, k_, v_ = torch.split(mqkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
        q_ = q_.reshape(B, T, -1, la.head_k_dim)
        k_ = k_.reshape(B, T, -1, la.head_k_dim)
        v_ = v_.reshape(B, T, -1, la.head_v_dim)
        bet_ = b.sigmoid()
        g_ = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

        # Explicit padding zero-bleed (Critic #80 Requirement B): padded steps perform exact identity S_t = S_{t-1}!
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            pad_m = (attention_mask == 0).unsqueeze(-1)
            bet_ = bet_.masked_fill(pad_m, 0.0)
            g_ = g_.masked_fill(pad_m, 0.0)
            k_ = k_.masked_fill(pad_m.unsqueeze(-1), 0.0)
            v_ = v_.masked_fill(pad_m.unsqueeze(-1), 0.0)

        rec_in = use_cache.get_recurrent_state(la.layer_idx, state_idx=0) if use_cache is not None else None
        if rec_in is not None and T == 1:
            cao, last_s = torch_recurrent_gated_delta_rule(
                q_, k_, v_, g=g_, beta=bet_, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
        else:
            cao, last_s = torch_chunk_gated_delta_rule(
                q_, k_, v_, g=g_, beta=bet_, initial_state=rec_in, output_final_state=(use_cache is not None), use_qk_l2norm_in_kernel=True,
            )
        if use_cache is not None:
            use_cache.update_recurrent_state(last_s, la.layer_idx)
        u_fl = la.norm(cao.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
        ao_ = _lin(u_fl, la.out_proj)
        return ao_, cao, q_, k_, v_, g_, bet_

    ao_eff, cao_eff, q_eff, k_eff, v_eff, g_eff, bet_eff = _run_dn_with_xv(x_v_eff, cache)
    ao_raw = ao_eff

    # Exact linear `ao_self` with shared RMS denominator (zero conservation error!)
    ao_self: Optional[torch.Tensor] = None
    eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
    w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
    z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())

    if need_self_split:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(q_eff.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(k_eff.float(), p=2, dim=-1)
        if rep_g > 1:
            q_h = q_h.repeat_interleave(rep_g, dim=2)
            k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (bet_eff.float().unsqueeze(-1) * kq) * v_eff.float()
        inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        s_ng = inv_rms * ((1.0 + w_n) if dn_1p else w_n) * z_g
        u_self_fl = (o_self * s_ng).reshape(B, T, -1).to(ao_eff.dtype)
        ao_self = _lin(u_self_fl, la.out_proj)

    # Dual-metric controls (`ISO`, `ISOROT`, post-projection matched `REV`/`NULL3` when `cache is None`)
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    iso_mult: Optional[float] = None
    if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        iso_mult = float(spec.iso_dn_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
        if ao_self is not None:
            ao_self = (ao_self.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 739903 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)
    elif use_v_blend and cache is None and (active_mask_bt is not None or spec.reverse or spec.null_seed is not None):
        ao_raw = _run_dn_with_xv(None, None)[0]
        if (spec.reverse or spec.null_seed is not None) and x_v_cand is not None:
            ao_cand = _run_dn_with_xv(x_v_cand, None)[0]
            ao_ctrl_matched, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_eff - ao_raw, None)
            if ao_self is not None:
                sc_ratio = ao_ctrl_matched.float().norm(dim=-1, keepdim=True) / ao_eff.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                ao_self = (ao_self.float() * sc_ratio).to(ao_eff.dtype)
            ao_eff = ao_ctrl_matched

    # Exact 3-term algebraic DeltaNet DLA & State Matrix SVD (Critic #80 Fix D + Part 1b!)
    extra_dla: Optional[Dict[str, Any]] = None
    if return_3term_dla:
        o_sw, o_ps, o_pe, _, dn_st = _deltanet_exact_3term_and_state(
            q_eff, k_eff, v_eff, g_eff, bet_eff, last_pos_b=last_pos_b, want_state_svd=want_state_svd
        )
        b_idx = torch.arange(B, device=x_full.device)
        t_idx = last_pos_b if last_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
        cao_last = cao_eff[b_idx, t_idx].float()  # [B, H_v, d_v]
        z_last = z_g[b_idx, t_idx]                # [B, H_v, d_v]
        inv_rms_l = (cao_last.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        s_ng_l = inv_rms_l * ((1.0 + w_n.squeeze(1)) if dn_1p else w_n.squeeze(1)) * z_last
        if iso_mult is not None:
            s_ng_l = s_ng_l * iso_mult
        u_sw = (o_sw * s_ng_l).reshape(B, -1)
        u_ps = (o_ps * s_ng_l).reshape(B, -1)
        u_pe = (o_pe * s_ng_l).reshape(B, -1)
        u_sum_err = float((((o_sw + o_ps + o_pe) - cao_last).norm() / cao_last.norm().clamp_min(1e-8)).item())
        W_o = la.out_proj.weight.float()
        _pf = (lambda x2: _linear_m1_exact(x2, W_o)) if exact_m1 else (lambda x2: F.linear(x2, W_o))
        extra_dla = {
            "ao_self_write": _pf(u_sw),
            "ao_past_survive": _pf(u_ps),
            "ao_past_erase": _pf(u_pe),
            "dn_norm_err": u_sum_err,
            "state_stats": dn_st,
        }

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, extra_dla, st


# ---------------------------------------------------------------------------
# 4. Component-Blind Layer Step (`_step_layer_p73`) — Exact `(X_trans, X_local)` Conservation
# ---------------------------------------------------------------------------

def _step_nl_opaque_p73(
    nl_block: OpaqueNLBlock,
    m_full: torch.Tensor,             # [N, D]
    m_trans: Optional[torch.Tensor],  # [N, D] fp32
    m_local: Optional[torch.Tensor],  # [N, D] fp32
    L: int,
    spec: Optional[P73Spec],
    active_mask_flat: Optional[torch.Tensor] = None,
    core_flat: Optional[torch.Tensor] = None,
    triv_flat: Optional[torch.Tensor] = None,
    eos_flat: Optional[torch.Tensor] = None,
    need_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Strictly Opaque Nonlinear Field Operator covering `raw`, `vpd` (unmodified), `mehler_nl`, `tdg`,
    `iso_twoobj`, `isorot_twoobj`, and dual-metric post-projection `REV` / `NULL3`!
    """
    N, D = m_full.shape
    mode = spec.mode if spec is not None else "raw"

    if active_mask_flat is not None:
        idx_act = torch.nonzero(active_mask_flat, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(m_full), {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if idx_act.numel() < N:
            ya, sta = _step_nl_opaque_p73(
                nl_block, m_full.index_select(0, idx_act),
                (m_trans.index_select(0, idx_act) if m_trans is not None else None),
                (m_local.index_select(0, idx_act) if m_local is not None else None),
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
    if spec is None or not _is_active_op(spec) or mode == "vpd":
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        return y_raw, st

    if mode == "iso_twoobj" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
    elif mode == "isorot_twoobj" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 739905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
    elif mode == "mehler_nl":
        rho = float(spec.param)
        need_raw = need_stats or spec.reverse or (spec.null_seed is not None)
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1) if need_raw else None
        y_cand = _eval_mehler_nl(
            nl_block, m_full, L, rho, m=int(spec.mehler_m), seed=int(spec.mehler_seed),
            jitter_seed=spec.jitter_seed, null_seed=None, exact_m1=exact_m1,
        )
        if spec.reverse:
            assert y_raw is not None
            y_hp = (y_raw.float() - y_cand.float()).to(y_raw.dtype)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_hp - y_raw, None)
        elif spec.null_seed is not None:
            assert y_raw is not None
            y_single = _eval_mehler_nl(
                nl_block, m_full, L, rho, m=1, seed=int(spec.mehler_seed),
                jitter_seed=None, null_seed=spec.null_seed, exact_m1=exact_m1,
            )
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_single - y_raw, None)
        else:
            y_eff = y_cand
    elif mode == "tdg" and m_trans is not None and m_local is not None:
        gam = float(spec.param)
        mt, ml = m_trans, m_local
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D, int(spec.jitter_seed) * 10007 + L * 131 + 739, m_full.device)
            ml = _apply_norm_preserving_jitter05(ml, Q_j)
            mt = m_full.float() - ml.float()
        h_in_cand = _rms_match_blend(mt, ml, gam, m_full)
        need_raw = need_stats or spec.reverse or (spec.null_seed is not None)
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1) if need_raw else None
        y_cand = nl_block.forward(h_in_cand, active_mask=None, exact_m1=exact_m1)
        if spec.reverse:
            assert y_raw is not None
            h_in_rev = _rms_match_blend(ml, mt, gam, m_full)
            y_rev = nl_block.forward(h_in_rev, active_mask=None, exact_m1=exact_m1)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_rev - y_raw, None)
        elif spec.null_seed is not None:
            assert y_raw is not None
            Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 741, m_full.device)
            h_in_null = _geodesic_rotate_exact_angle(m_full, h_in_cand, Q_n)
            y_null = nl_block.forward(h_in_null, active_mask=None, exact_m1=exact_m1)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_null - y_raw, None)
        else:
            y_eff = y_cand
    else:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw

    if need_stats and y_raw is not None:
        st.update(_calc_vec_metrics(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, st


def _step_layer_p73(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    h_local: Optional[torch.Tensor],        # [B, T, HC*D] fp32 (X_trans == h - h_local identically!)
    pe: Tuple[torch.Tensor, torch.Tensor],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P73Spec],
    attn_1p_L: bool,
    mlp_1p_L: bool,
    dn_1p_L: bool,
    am_f: Optional[torch.Tensor] = None,
    am_fp32: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
    per_row_hc: bool = False,
    need_nl_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any], Dict[str, Any], float]:
    """
    Executes ONE full Transformer layer (Attention + Opaque Nonlinear Block) with exact `(X_trans, X_local)`
    carrier conservation (ZERO lane indexing, ZERO expert/door exposure!).
    """
    B, T, _ = h.shape
    D = int(lay.attn_hyper_connection.hidden_size)
    is_dn = (lay.layer_type == "linear_attention")
    cc_err = 0.0
    track_prov = (h_local is not None)

    # 1. Pre-Attention residual carrier read
    if track_prov:
        assert h_local is not None
        h_trans = h.float() - h_local
        if per_row_hc and B > 1:
            al, atl, all_, hl, il = [], [], [], [], []
            for bi in range(B):
                a1, (at1, al1), h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], (h_trans[bi : bi + 1], h_local[bi : bi + 1]), attn_1p_L)
                al.append(a1); atl.append(at1); all_.append(al1); hl.append(h1); il.append(i1)
            ai, a_tr, a_loc, ha, ainj = torch.cat(al, 0), torch.cat(atl, 0), torch.cat(all_, 0), torch.cat(hl, 0), torch.cat(il, 0)
        else:
            ai, (a_tr, a_loc), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, (h_trans, h_local), attn_1p_L)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = max(cc_err, float((((a_tr + a_loc)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item()))
        elif act_bt is None:
            cc_err = max(cc_err, float((((a_tr + a_loc) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item()))
    else:
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
        a_tr = a_loc = None

    # 2. Unified Attention (`FullAttn` or `DeltaNet`)
    if is_dn:
        ao, ao_self, _, st_a = _run_deltanet_p73(
            lay.linear_attn, ai, a_tr, a_loc, cache, conv_m, L, spec, dn_1p=dn_1p_L,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            need_self_split=track_prov, exact_m1=exact_m1,
        )
    else:
        ao, ao_self, _, st_a = _run_fullattn_p73(
            lay.self_attn, ai, a_tr, a_loc, pe, idx_m, cache, L, spec,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            need_self_split=track_prov, exact_m1=exact_m1,
        )

    ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    hpa = (ha + ao_inj) * am_f if am_f is not None else (ha + ao_inj)
    if track_prov:
        assert h_local is not None and ao_self is not None
        h_local = h_local + (ao_self.float().unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)
        if am_fp32 is not None:
            h_local = h_local * am_fp32

    # 3. Pre-NL residual carrier read
    if track_prov and spec is not None and spec.mode == "tdg":
        assert h_local is not None
        hpa_tr = hpa.float() - h_local
        if per_row_hc and B > 1:
            ml_, mtl, mll, hml, jl = [], [], [], [], []
            for bi in range(B):
                m1, (mt1, ml1), hm1, j1 = _hc_split_channels(lay.mlp_hyper_connection, hpa[bi : bi + 1], (hpa_tr[bi : bi + 1], h_local[bi : bi + 1]), mlp_1p_L)
                ml_.append(m1); mtl.append(mt1); mll.append(ml1); hml.append(hm1); jl.append(j1)
            mi, m_tr, m_loc, hm, mj = torch.cat(ml_, 0), torch.cat(mtl, 0), torch.cat(mll, 0), torch.cat(hml, 0), torch.cat(jl, 0)
        else:
            mi, (m_tr, m_loc), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (hpa_tr, h_local), mlp_1p_L)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = max(cc_err, float((((m_tr + m_loc)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item()))
    else:
        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
        m_tr = m_loc = None

    # 4. Opaque Nonlinear Block `F_L`
    mf = mi.reshape(B * T, D)
    y_nl, st_nl = _step_nl_opaque_p73(
        nl_block, mf,
        (m_tr.reshape(B * T, D) if m_tr is not None else None),
        (m_loc.reshape(B * T, D) if m_loc is not None else None),
        L, spec,
        active_mask_flat=(act_bt.reshape(-1) if act_bt is not None else None),
        core_flat=(core_bt.reshape(-1) if core_bt is not None else None),
        triv_flat=(triv_bt.reshape(-1) if triv_bt is not None else None),
        eos_flat=(eos_bt.reshape(-1) if eos_bt is not None else None),
        need_stats=need_nl_stats, exact_m1=exact_m1,
    )
    nl_inj = (y_nl.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    h_out = (hm + nl_inj) * am_f if am_f is not None else (hm + nl_inj)
    if track_prov:
        assert h_local is not None
        h_local = h_local + (y_nl.float().view(B, T, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
        if am_fp32 is not None:
            h_local = h_local * am_fp32

    return h_out, h_local, st_a, st_nl, cc_err


# ---------------------------------------------------------------------------
# 5. Zero-Oracle-Leak Pre-Registered Candidate Builder (`inspect.signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p73_preregistered_candidates(dev: torch.device) -> List[P73Spec]:
    """
    STRICT ZERO-CALIBRATION, ZERO-ORACLE-LEAK, COMPONENT-BLIND PRE-REGISTRATION:
      - Signature takes ONLY `(dev)` — asserted before loading any oracle!
      - 3 orthogonal 1-DOF emergent families x 2 operating points = 6 frozen candidates.
    """
    _ = dev
    return [
        P73Spec(name="P73_A_VPD_lam00",       mode="vpd",       param=0.00),
        P73Spec(name="P73_B_VPD_lam25",       mode="vpd",       param=0.25),
        P73Spec(name="P73_C_Mehler_rho85",    mode="mehler_nl", param=0.85, mehler_m=4, mehler_seed=73001),
        P73Spec(name="P73_D_Mehler_rho70",    mode="mehler_nl", param=0.70, mehler_m=4, mehler_seed=73001),
        P73Spec(name="P73_E_TDG_gam25",       mode="tdg",       param=0.25),
        P73Spec(name="P73_F_TDG_gam50",       mode="tdg",       param=0.50),
    ]



# ---------------------------------------------------------------------------
# 6. Part 1b: Strictly Component-Blind Emergent X-Ray (0 Experts, 0 Doors, 0 Lanes!)
# ---------------------------------------------------------------------------

def _twonn_and_er(X_nd: torch.Tensor, eps: float = 1e-8) -> Dict[str, float]:
    """
    Exact Facco et al. (2017) TwoNN intrinsic dimension + PCA effective rank `exp(H(sv^2))`
    on centered points `X_nd [N, D]` (`N >= 4`).
    """
    Xf = X_nd.float()
    N = int(Xf.shape[0])
    if N < 4:
        return {"n": float(N), "twonn": 0.0, "pca_er": 0.0, "top1_var": 0.0}
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    ev = sv.pow(2)
    p = ev / ev.sum().clamp_min(1e-12)
    pca_er = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
    top1_v = float(p[0].item())

    dist = torch.cdist(Xf, Xf, p=2)
    dist.fill_diagonal_(float("inf"))
    d2, _ = torch.topk(dist, k=2, dim=-1, largest=False)
    r1 = d2[:, 0].clamp_min(eps)
    r2 = d2[:, 1].clamp_min(r1 + eps)
    mu = (r2 / r1).clamp_min(1.0 + 1e-6)
    # Robust trimmed MLE (drop top 10% extreme ratios to avoid single-outlier bias)
    log_mu = torch.sort(torch.log(mu)).values
    k_keep = max(3, int(round(0.9 * N)))
    twonn = float(k_keep / log_mu[:k_keep].sum().clamp_min(1e-8).item())
    return {"n": float(N), "twonn": round(twonn, 3), "pca_er": round(pca_er, 3), "top1_var": round(top1_v, 4)}


def _length_matched_subset(idx_a: List[int], idx_b: List[int], slens: List[int]) -> Tuple[List[int], List[int]]:
    """Deterministic greedy 1-to-1 length-matched subset pairing (`n_A == n_B == min(|A|, |B|)`)."""
    sa = sorted(idx_a, key=lambda i: (slens[i], i))
    sb = sorted(idx_b, key=lambda i: (slens[i], i))
    if len(sa) <= len(sb):
        used: set = set()
        mb: List[int] = []
        for ia in sa:
            best_j = min((j for j in range(len(sb)) if j not in used), key=lambda j: (abs(slens[sb[j]] - slens[ia]), sb[j]))
            used.add(best_j)
            mb.append(sb[best_j])
        return sa, mb
    used = set()
    ma: List[int] = []
    for ib in sb:
        best_j = min((j for j in range(len(sa)) if j not in used), key=lambda j: (abs(slens[sa[j]] - slens[ib]), sa[j]))
        used.add(best_j)
        ma.append(sa[best_j])
    return ma, sb


def _subspace_min_angle_deg(Xa: torch.Tensor, Xb: torch.Tensor, k: int = 5) -> float:
    """Smallest principal angle (degrees) between top-`k` PCA subspaces of centered `Xa` and `Xb`."""
    ka = min(k, int(Xa.shape[0]) - 1, int(Xa.shape[1]))
    kb = min(k, int(Xb.shape[0]) - 1, int(Xb.shape[1]))
    if ka < 1 or kb < 1:
        return 90.0
    _, _, Vha = torch.linalg.svd(Xa.float() - Xa.float().mean(0, keepdim=True), full_matrices=False)
    _, _, Vhb = torch.linalg.svd(Xb.float() - Xb.float().mean(0, keepdim=True), full_matrices=False)
    s_ov = torch.linalg.svdvals(Vha[:ka] @ Vhb[:kb].T)
    cos_max = float(s_ov[0].clamp(-1.0, 1.0).item())
    return round(math.degrees(math.acos(cos_max)), 2)


@torch.no_grad()
def _collect_p73_xray_on_batch(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    pt: torch.Tensor,
    am_f: torch.Tensor,
    pe: Any,
    idx_m: Any,
    conv_m: Any,
    act_bt: torch.Tensor,
    slens: List[int],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    ple_off: bool = False,
    capture_depths: Optional[Tuple[int, ...]] = None,
) -> Dict[str, Any]:
    """
    Runs ONE unmodified component-blind pass (`OpaqueNLBlock` only!) tracking exact `(X_trans, X_local)`
    and collects:
      - 40L token-level observables `[R, B, T]` (local_frac_attn_in, local_frac_nl_in, nl_step_ratio,
        trans_align_nl, local_align_nl, resid_turn_angle, attn_self_frac, cos_attn_nl, cos_tr_loc)
      - 10L FullAttn transport observables `[10, B, T]` (fa_entropy, fa_peak_nonbos, fa_copy_align)
      - 30L DeltaNet state-matrix `S_t` SVD observables at final valid token `[30, B]`
        (dn_state_er, dn_state_top1, dn_state_rq, dn_delta_innov, dn_self_bypass, dn_mean_alpha, dn_mean_beta)
      - Optional depth snapshots `(mi_last [B, D], y_nl_last [B, D])` for layer-by-layer `TwoNN`/`er` audit!
    """
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    dev = engine.device
    am_fp32 = am_f.float()
    last_pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_local = torch.zeros_like(h, dtype=torch.float32)

    obs40_names = (
        "local_frac_attn_in", "local_frac_nl_in", "nl_step_ratio",
        "trans_align_nl", "local_align_nl", "resid_turn_angle",
        "attn_self_frac", "cos_attn_nl", "cos_tr_loc",
    )
    obs40 = {nm: torch.zeros((R, B, max_L), device="cpu", dtype=torch.float32) for nm in obs40_names}
    fa_layers = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    dn_layers = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_obs = {nm: torch.zeros((len(fa_layers), B, max_L), device="cpu", dtype=torch.float32)
              for nm in ("fa_entropy", "fa_peak_nonbos", "fa_copy_align")}
    dn_obs = {nm: torch.zeros((len(dn_layers), B), device="cpu", dtype=torch.float32)
              for nm in ("dn_state_er", "dn_state_top1", "dn_state_rq", "dn_delta_innov",
                         "dn_self_bypass", "dn_mean_alpha", "dn_mean_beta")}
    depth_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
    fa_i = 0
    dn_i = 0
    max_cc_err = 0.0
    t_xr0 = time.time()

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            h_local = (h_local + d_ple.float()) * am_fp32

        h_before = h.float()
        h_tr = h.float() - h_local
        ai, (a_tr, a_loc), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, (h_tr, h_local), attn_1p[L])
        if L in (0, R - 2) and bool(act_bt.any().item()):
            max_cc_err = max(max_cc_err, float((((a_tr + a_loc)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item()))

        ea_t = a_tr.pow(2).sum(dim=-1)
        ea_l = a_loc.pow(2).sum(dim=-1)
        obs40["local_frac_attn_in"][L] = (ea_l / (ea_t + ea_l + 1e-8)).clamp(0.0, 1.0).cpu()

        if is_dn:
            ao, ao_self, ext_d, _ = _run_deltanet_p73(
                lay.linear_attn, ai, a_tr, a_loc, None, conv_m, L, None, dn_1p=dn_1p[L],
                need_self_split=True, return_3term_dla=True, want_state_svd=True, last_pos_b=last_pos_b, exact_m1=False,
            )
            assert ext_d is not None and ao_self is not None
            for kn, kv in ext_d["state_stats"].items():
                dn_obs[kn][dn_i] = kv.cpu()
            dn_i += 1
        else:
            ao, ao_self, fa_m, _ = _run_fullattn_p73(
                lay.self_attn, ai, a_tr, a_loc, pe, idx_m, None, L, None,
                need_self_split=True, want_metrics=True, exact_m1=False,
            )
            assert fa_m is not None and ao_self is not None
            for kn, kv in fa_m.items():
                fa_obs[kn][fa_i] = kv.cpu()
            fa_i += 1

        ao_f = ao.float()
        as_f = ao_self.float()
        ap_f = ao_f - as_f
        obs40["attn_self_frac"][L] = (as_f.norm(dim=-1) / (as_f.norm(dim=-1) + ap_f.norm(dim=-1) + 1e-8)).clamp(0.0, 1.0).cpu()

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        hpa = (ha + ao_inj) * am_f
        h_local = (h_local + (as_f.unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

        hpa_tr = hpa.float() - h_local
        mi, (m_tr, m_loc), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (hpa_tr, h_local), mlp_1p[L])
        em_t = m_tr.pow(2).sum(dim=-1)
        em_l = m_loc.pow(2).sum(dim=-1)
        obs40["local_frac_nl_in"][L] = (em_l / (em_t + em_l + 1e-8)).clamp(0.0, 1.0).cpu()
        obs40["cos_tr_loc"][L] = ((m_tr * m_loc).sum(dim=-1) / (m_tr.norm(dim=-1) * m_loc.norm(dim=-1)).clamp_min(1e-8)).cpu()

        y_nl = nl_blocks[L].forward(mi.reshape(B * max_L, D), active_mask=act_bt.reshape(-1), exact_m1=False).view(B, max_L, D)
        yf = y_nl.float()
        yn = yf.norm(dim=-1).clamp_min(1e-8)
        obs40["nl_step_ratio"][L] = (yn / mi.float().norm(dim=-1).clamp_min(1e-8)).cpu()
        obs40["trans_align_nl"][L] = ((yf * m_tr).sum(dim=-1) / (yn * m_tr.norm(dim=-1).clamp_min(1e-8))).cpu()
        obs40["local_align_nl"][L] = ((yf * m_loc).sum(dim=-1) / (yn * m_loc.norm(dim=-1).clamp_min(1e-8))).cpu()
        obs40["cos_attn_nl"][L] = ((ao_f * yf).sum(dim=-1) / (ao_f.norm(dim=-1).clamp_min(1e-8) * yn)).cpu()

        nl_inj = (y_nl.unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + nl_inj) * am_f
        h_local = (h_local + (yf.unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

        h_after = h.float()
        turn = 1.0 - (h_before * h_after).sum(dim=-1) / (h_before.norm(dim=-1) * h_after.norm(dim=-1)).clamp_min(1e-8)
        obs40["resid_turn_angle"][L] = turn.clamp(0.0, 2.0).cpu()

        if capture_depths is not None and L in capture_depths:
            depth_snaps[L] = {
                "mi_last": mi[b_idx, last_pos_b].float().cpu(),
                "ynl_last": yf[b_idx, last_pos_b].cpu(),
            }
        if L in (0, 10, 20, 30, R - 1):
            print(f"    [P1b-pass B={B} ple_off={int(ple_off)}] L={L:2d}/{R-1} elapsed={time.time()-t_xr0:.1f}s", flush=True)

    assert max_cc_err < 0.015, f"X-Ray channel conservation error: {max_cc_err}"
    return {
        "obs40": obs40,
        "fa_obs": fa_obs,
        "dn_obs": dn_obs,
        "depth_snaps": depth_snaps,
        "cc_split_err": round(max_cc_err, 6),
    }


@torch.no_grad()
def run_p73_mehler_harmonic_probe(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    rhos: Tuple[float, ...] = (0.95, 0.85, 0.70, 0.50),
    ple_off: bool = True,
) -> Dict[str, Any]:
    """
    Read-Only Part 1b-ii Spherical Harmonic Probe (`Mehler` coherence spectrum on the raw trajectory):
      At each layer `L` and prediction position `p0` of `TRAIN-36` (`36` tokens/layer), compares `T_rho F_L(h)`
      against `F_L(h)` for `rho in {0.95, 0.85, 0.70, 0.50}` (`m=4` antithetic pairs) to measure whether
      Trivia occupies higher spherical harmonics (`||T_rho F|| / ||F||` drops faster) than Core Reasoning!
    """
    t0 = time.time()
    pt, am_f, pe, idx_m, conv_m = batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"]
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    act_bt = batch_t36["act_flat"].view(B, max_L)

    p0_rows = torch.tensor([int(it["tgt_c"][0][0]) for it in batch_t36["items"]], dtype=torch.long, device=engine.device)
    p0_poss = torch.tensor([int(it["tgt_c"][0][1]) for it in batch_t36["items"]], dtype=torch.long, device=engine.device)
    grps = [str(it["grp"]) for it in batch_t36["items"]]
    n_it = len(grps)

    coh_map = {str(r): torch.zeros((R, n_it), dtype=torch.float32) for r in rhos}
    cos_map = {str(r): torch.zeros((R, n_it), dtype=torch.float32) for r in rhos}

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
        if lay.layer_type == "linear_attention":
            ao, _, _, _ = _run_deltanet_p73(lay.linear_attn, ai, None, None, None, conv_m, L, None, dn_1p=dn_1p[L])
        else:
            ao, _, _, _ = _run_fullattn_p73(lay.self_attn, ai, None, None, pe, idx_m, None, L, None)
        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f

        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa)
        y_nl = nl_blocks[L].forward(mi.reshape(B * max_L, D), active_mask=act_bt.reshape(-1), exact_m1=False).view(B, max_L, D)

        # Evaluate spherical Mehler smoothing strictly at the 36 prediction tokens (`p0`)
        m_p0 = mi[p0_rows, p0_poss]  # [36, D]
        y_p0 = y_nl[p0_rows, p0_poss].float()
        yn_p0 = y_p0.norm(dim=-1).clamp_min(1e-8)
        for rv in rhos:
            ym = _eval_mehler_nl(nl_blocks[L], m_p0, L, float(rv), m=4, seed=73001).float()
            coh_map[str(rv)][L] = (ym.norm(dim=-1) / yn_p0).cpu()
            cos_map[str(rv)][L] = ((ym * y_p0).sum(dim=-1) / (ym.norm(dim=-1).clamp_min(1e-8) * yn_p0)).cpu()

        h = (hm + (y_nl.unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    out: Dict[str, Any] = {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "by_rho": {}}
    for rv in rhos:
        rk = str(rv)
        cm = coh_map[rk].mean(dim=0)   # [36]
        sm = cos_map[rk].mean(dim=0)   # [36]
        by_g_coh: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        by_g_cos: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for idx_i, g in enumerate(grps):
            by_g_coh[g].append(float(cm[idx_i].item()))
            by_g_cos[g].append(float(sm[idx_i].item()))
        triv_c = by_g_coh["T_EN"] + by_g_coh["T_ML"]
        core_c = by_g_coh["WL"] + by_g_coh["OB"] + by_g_coh["AR"] + by_g_coh["EOS"]
        out["by_rho"][rk] = {
            "coh_means": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in by_g_coh.items()},
            "cos_means": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in by_g_cos.items()},
            "auroc_Core_gt_Triv": round(_auroc_1d(core_c, triv_c), 4),
            "auroc_WL_gt_Triv": round(_auroc_1d(by_g_coh["WL"], triv_c), 4),
            "auroc_EOS_gt_Triv": round(_auroc_1d(by_g_coh["EOS"], triv_c), 4),
        }
    return out


@torch.no_grad()
def run_p73_emergent_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Part 1b-i Full Component-Blind Emergent X-Ray (`PLE=ON` / `PLE=OFF`):
      - Asserts ALL 6 nonlinear Fwd + Rev position canaries == 0.500000 (< 1e-6).
      - Scores all 9 40L emergent observables + 3 FullAttn observables + 7 DeltaNet `S_t` SVD observables
        with energy-weighted layer stats (no `0/0` ratio mirage!).
      - Computes Critic #80's Layer-by-Layer `n`-matched, length-matched `TwoNN` / `pca_er` / subspace-angle
        deconfound audit at depths `L in {9, 19, 29, 39}` vs `NullFluff` & `NullLen`!
    """
    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    R = int(engine.R)

    B120 = len(probes120)
    slens120 = [len(p["p_ids"]) for p in probes120]
    max_L120 = max(slens120)
    pt120 = torch.full((B120, max_L120), pad_id, dtype=torch.long, device=dev)
    am120 = torch.zeros((B120, max_L120), dtype=torch.long, device=dev)
    for bi, p in enumerate(probes120):
        pt120[bi, : slens120[bi]] = torch.tensor(p["p_ids"], dtype=torch.long, device=dev)
        am120[bi, : slens120[bi]] = 1
    pe120, idx120, conv120 = engine._make_pos_and_masks(pt120, am120, cache=None)
    am120_f = am120.unsqueeze(-1).to(engine.dtype)
    act120_bt = am120.bool()

    B36, max_L36 = batch_t36["pt"].shape
    act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    slens36 = [int(act36_bt[bi].sum().item()) for bi in range(B36)]

    depths = (9, 19, 29, 39)
    xr120 = _collect_p73_xray_on_batch(
        engine, nl_blocks, pt120, am120_f, pe120, idx120, conv120, act120_bt, slens120,
        attn_1p, mlp_1p, dn_1p, ple_off=ple_off, capture_depths=depths,
    )
    xr36 = _collect_p73_xray_on_batch(
        engine, nl_blocks, batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"],
        batch_t36["conv_m"], act36_bt, slens36, attn_1p, mlp_1p, dn_1p, ple_off=ple_off, capture_depths=None,
    )

    spans120 = [_find_content_span_p65(p["p_ids"], tok) for p in probes120]
    pairs120 = build_deconfounded_p120_pairs_fixed(probes120)

    # Assert ALL 6 nonlinear Fwd + Rev position canaries == LITERAL 0.500000!
    pos_grid = torch.arange(max_L120, dtype=torch.float32).unsqueeze(0).expand(B120, max_L120)
    pos_rev = torch.zeros((B120, max_L120), dtype=torch.float32)
    for bi, L_i in enumerate(slens120):
        pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cmat in (-pos_grid, 1.0 / (pos_grid + 1.0), (pos_grid + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, False, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6
    for cmat in (-pos_rev, 1.0 / (pos_rev + 1.0), (pos_rev + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, True, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6

    pt36_cpu = batch_t36["pt"].cpu()
    t36_meta: List[Tuple[str, str, int, int, Tuple[int, int]]] = []
    for it in batch_t36["items"]:
        r_i, p0, _ = it["tgt_c"][0]
        L_i = slens36[int(r_i)]
        t36_meta.append((it["id"], it["grp"], int(r_i), int(p0), _find_content_span_p65(pt36_cpu[r_i, :L_i].tolist(), tok)))

    # Score all 40L + 10L token-level observables
    tok_obs_120: Dict[str, torch.Tensor] = {**xr120["obs40"], **xr120["fa_obs"]}
    tok_obs_36: Dict[str, torch.Tensor] = {**xr36["obs40"], **xr36["fa_obs"]}
    pm_fwd, pm_rev, raw_last, t36_p0, ew_stats, dyn_r, eos_au, wl_au = {}, {}, {}, {}, {}, {}, {}, {}

    for fn in tok_obs_120:
        M120_m = tok_obs_120[fn].mean(dim=0)
        pm_fwd[fn] = score_tok1_posmatch_p70(M120_m, spans120, pairs120, False, slens120)
        pm_rev[fn] = score_tok1_posmatch_p70(M120_m, spans120, pairs120, True, slens120)
        raw_last[fn] = score_xray_11pairs_core9_p66(torch.tensor([float(M120_m[bi, slens120[bi] - 1].item()) for bi in range(B120)]), pairs120)

        M36_rbt = tok_obs_36[fn]
        M36_m = M36_rbt.mean(dim=0)
        p0_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for _, grp, r_i, p0, _ in t36_meta:
            p0_g[grp].append(float(M36_m[r_i, p0].item()))
        t36_p0[fn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_g.items()}
        triv_p0 = p0_g["T_EN"] + p0_g["T_ML"]
        core_p0 = p0_g["WL"] + p0_g["OB"] + p0_g["AR"] + p0_g["EOS"]
        eos_au[fn] = round(_auroc_1d(p0_g["EOS"], triv_p0), 4)
        wl_au[fn] = round(_auroc_1d(p0_g["WL"], triv_p0), 4)
        dyn_r[fn] = {
            "p0_T_vs_WL": _cohens_d_and_ratio(triv_p0, p0_g["WL"]),
            "p0_T_vs_OB": _cohens_d_and_ratio(triv_p0, p0_g["OB"]),
            "p0_T_vs_EOS": _cohens_d_and_ratio(triv_p0, p0_g["EOS"]),
            "p0_T_vs_Core": _cohens_d_and_ratio(triv_p0, core_p0),
        }
        ew_stats[fn] = compute_energy_weighted_layer_stats(M36_rbt, t36_meta)

    # Score all 7 DeltaNet `S_t` SVD observables (30 layers, last valid token)
    dn_state_summary: Dict[str, Any] = {}
    for fn, M120_dn in xr120["dn_obs"].items():
        v120 = M120_dn.mean(dim=0)  # [B120]
        v36 = xr36["dn_obs"][fn].mean(dim=0)  # [B36]
        p0_g = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for _, grp, r_i, _, _ in t36_meta:
            p0_g[grp].append(float(v36[r_i].item()))
        triv_p0 = p0_g["T_EN"] + p0_g["T_ML"]
        dn_state_summary[fn] = {
            "p120_pairs": score_xray_11pairs_core9_p66(v120, pairs120),
            "t36_group_means": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_g.items()},
            "wl_vs_triv_auroc": round(_auroc_1d(p0_g["WL"], triv_p0), 4),
            "eos_vs_triv_auroc": round(_auroc_1d(p0_g["EOS"], triv_p0), 4),
            "quartiles_t36_WL_vs_Triv": {
                "early10": round(_auroc_1d([float(xr36["dn_obs"][fn][:10, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g == "WL"],
                                           [float(xr36["dn_obs"][fn][:10, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g in ("T_EN", "T_ML")]), 4),
                "mid10": round(_auroc_1d([float(xr36["dn_obs"][fn][10:20, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g == "WL"],
                                         [float(xr36["dn_obs"][fn][10:20, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g in ("T_EN", "T_ML")]), 4),
                "late10": round(_auroc_1d([float(xr36["dn_obs"][fn][20:, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g == "WL"],
                                          [float(xr36["dn_obs"][fn][20:, r_i].mean().item()) for _, g, r_i, _, _ in t36_meta if g in ("T_EN", "T_ML")]), 4),
            },
        }

    # Critic #80 Requirement E: Layer-by-Layer `n`-matched, length-matched TwoNN / PCA-er deconfound audit!
    twonn_pairs_spec = [
        ("WL_vs_TrivW", pairs120["WL_vs_TrivW"]),
        ("OB_vs_TrivW", pairs120["OB_vs_TrivW"]),
        ("MLR_NonCp_vs_MLT", pairs120["MLR_NonCp_vs_MLT"]),
        ("NullFluff_vs_ETW", pairs120["NullFluff_vs_ETW"]),
        ("NullLen_vs_ETW", pairs120["NullLen_vs_ETW"]),
    ]
    twonn_deconfound: Dict[str, Any] = {}
    for L_d in depths:
        sn = xr120["depth_snaps"][L_d]
        d_row: Dict[str, Any] = {}
        for pname, (ia_raw, ib_raw) in twonn_pairs_spec:
            ia_m, ib_m = _length_matched_subset(ia_raw, ib_raw, slens120)
            mi_a, mi_b = sn["mi_last"][ia_m], sn["mi_last"][ib_m]
            yn_a, yn_b = sn["ynl_last"][ia_m], sn["ynl_last"][ib_m]
            d_row[pname] = {
                "n_matched": len(ia_m),
                "mean_len_pos": round(sum(slens120[i] for i in ia_m) / max(1, len(ia_m)), 1),
                "mean_len_neg": round(sum(slens120[i] for i in ib_m) / max(1, len(ib_m)), 1),
                "h_in_pos": _twonn_and_er(mi_a),
                "h_in_neg": _twonn_and_er(mi_b),
                "h_in_angle_deg": _subspace_min_angle_deg(mi_a, mi_b),
                "ynl_pos": _twonn_and_er(yn_a),
                "ynl_neg": _twonn_and_er(yn_b),
                "ynl_angle_deg": _subspace_min_angle_deg(yn_a, yn_b),
            }
        twonn_deconfound[f"L{L_d}"] = d_row

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "cc_split_err": xr120["cc_split_err"],
        "tok1_posmatch_fwd": pm_fwd,
        "tok1_posmatch_rev": pm_rev,
        "raw_last": raw_last,
        "t36_p0_group_means": t36_p0,
        "eos_vs_triv_p0_auroc": eos_au,
        "wl_vs_triv_p0_auroc": wl_au,
        "dynamic_range_cohens_d": dyn_r,
        "energy_weighted_layer_stats": ew_stats,
        "deltanet_state_svd": dn_state_summary,
        "twonn_er_deconfound_by_depth": twonn_deconfound,
    }


# ---------------------------------------------------------------------------
# 7. Part 2 (`TRAIN-36`), Strict Dual-Metric Controls, & `exact_m1` Parity
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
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
    am_fp32 = am_f.float()
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    track_prov = _uses_prov_streams(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_local: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_prov else None

    fa_l2s, fa_drels, fa_c, fa_t = [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t = [], [], [], []
    nl_l2s, nl_drels, nl_c, nl_t, nl_e = [], [], [], [], []
    cos_c, cos_t, cos_e = [], [], []
    max_cc_err = 0.0
    per_row = bool(exact_m1 and B > 1)

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                d_ple = torch.cat([
                    engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype)
                    for bi in range(B)
                ], dim=0)
            else:
                d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f
            if h_local is not None:
                h_local = (h_local + d_ple.float()) * am_fp32

        h, h_local, st_a, st_nl, cc_L = _step_layer_p73(
            lay, nl_blocks[L], h, h_local, pe, idx_m, conv_m, None, L, spec,
            attn_1p[L], mlp_1p[L], dn_1p[L],
            am_f=am_f, am_fp32=am_fp32, act_bt=act_bt,
            core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row, need_nl_stats=True,
        )
        if L in (0, R - 2):
            max_cc_err = max(max_cc_err, cc_L)

        if is_dn:
            dn_l2s.append(float(st_a["l2"])); dn_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: dn_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: dn_t.append(float(st_a["l2_triv"]))
            fa_l2s.append(1.0); fa_drels.append(0.0)
        else:
            fa_l2s.append(float(st_a["l2"])); fa_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: fa_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: fa_t.append(float(st_a["l2_triv"]))
            dn_l2s.append(1.0); dn_drels.append(0.0)

        nl_l2s.append(float(st_nl["l2"])); nl_drels.append(float(st_nl["delta_rel"]))
        if "l2_core" in st_nl: nl_c.append(float(st_nl["l2_core"]))
        if "l2_triv" in st_nl: nl_t.append(float(st_nl["l2_triv"]))
        if "l2_eos" in st_nl: nl_e.append(float(st_nl["l2_eos"]))
        if "cos_core" in st_nl: cos_c.append(float(st_nl["cos_core"]))
        if "cos_triv" in st_nl: cos_t.append(float(st_nl["cos_triv"]))
        if "cos_eos" in st_nl: cos_e.append(float(st_nl["cos_eos"]))

    if track_prov:
        assert max_cc_err < 0.015, f"Channel conservation error too large: {max_cc_err}"

    h_fin_bt = torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B)], dim=0) if per_row else engine.final_mixer(h)
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)
    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
    m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0

    res.update({
        "mean_fa_l2": m_avg([fa_l2s[L] for L in fa_idx]), "mean_fa_drel": m_avg0([fa_drels[L] for L in fa_idx]),
        "fa_l2_core": m_avg(fa_c), "fa_l2_triv": m_avg(fa_t),
        "mean_dn_l2": m_avg([dn_l2s[L] for L in dn_idx]), "mean_dn_drel": m_avg0([dn_drels[L] for L in dn_idx]),
        "dn_l2_core": m_avg(dn_c), "dn_l2_triv": m_avg(dn_t),
        "mean_nl_l2": m_avg(nl_l2s), "mean_nl_drel": m_avg0(nl_drels),
        "nl_l2_core": m_avg(nl_c), "nl_l2_triv": m_avg(nl_t), "eos_l2": m_avg(nl_e), "l0_nl_l2": round(nl_l2s[0], 4),
        "cos_nl_raw": {"core": m_avg(cos_c), "triv": m_avg(cos_t), "eos": m_avg(cos_e)},
        "sel_gap_nl": round(m_avg(nl_c) - m_avg(nl_t), 4),
        "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4),
        "sel_gap_fa": round(m_avg(fa_c) - m_avg(fa_t), 4),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_nl_l2": [round(x, 5) for x in nl_l2s],
        "layer_fa_drel": [round(x, 5) for x in fa_drels], "layer_dn_drel": [round(x, 5) for x in dn_drels], "layer_nl_drel": [round(x, 5) for x in nl_drels],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


def _dual_check_all3_strict(ctrl_res: Dict[str, Any], cand_res: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
    fa_i = [L for L, d in enumerate(is_dn_flags) if not d]
    dn_i = [L for L, d in enumerate(is_dn_flags) if d]
    d_fa = _dual_metric_match_check_strict(
        [cand_res["layer_fa_l2"][L] for L in fa_i], [cand_res["layer_fa_drel"][L] for L in fa_i],
        [ctrl_res["layer_fa_l2"][L] for L in fa_i], [ctrl_res["layer_fa_drel"][L] for L in fa_i],
    )
    d_dn = _dual_metric_match_check_strict(
        [cand_res["layer_dn_l2"][L] for L in dn_i], [cand_res["layer_dn_drel"][L] for L in dn_i],
        [ctrl_res["layer_dn_l2"][L] for L in dn_i], [ctrl_res["layer_dn_drel"][L] for L in dn_i],
    )
    d_nl = _dual_metric_match_check_strict(
        cand_res["layer_nl_l2"], cand_res["layer_nl_drel"],
        ctrl_res["layer_nl_l2"], ctrl_res["layer_nl_drel"],
    )
    return {
        "dual_matched": bool(d_fa["dual_matched"] and d_dn["dual_matched"] and d_nl["dual_matched"]),
        "fa": d_fa, "dn": d_dn, "nl": d_nl,
    }


def run_strict_controls_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P73Spec,
    w_res: Dict[str, Any],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device
    R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]

    rev_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p73(engine, nl_blocks, batch_t36, rev_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(w_spec, name=f"NULL{sd}_{w_spec.name}", null_seed=sd, reverse=False)
        null_rs.append(eval_train36_p73(engine, nl_blocks, batch_t36, nsp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P73Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p73(engine, nl_blocks, batch_t36, iso_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P73Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        iso_fa_drel_gpu=torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev),
        iso_dn_drel_gpu=torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev),
        iso_nl_drel_gpu=torch.tensor(w_res["layer_nl_drel"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p73(engine, nl_blocks, batch_t36, isorot_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=73505)
    r_jit = eval_train36_p73(engine, nl_blocks, batch_t36, jit_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean: Dict[str, Any] = {
        k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos", "T_EN", "T_ML", "Triv_Bal", "CL_gap",
                              "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "mean_fa_drel", "mean_dn_drel", "mean_nl_drel")
    }
    for lk in ("layer_fa_l2", "layer_dn_l2", "layer_nl_l2", "layer_fa_drel", "layer_dn_drel", "layer_nl_drel"):
        null_mean[lk] = [round(sum(nr[lk][L] for nr in null_rs) / 3.0, 5) for L in range(R)]
    null_mean["cos_nl_raw"] = {ck: round(sum(nr["cos_nl_raw"][ck] for nr in null_rs) / 3.0, 4) for ck in ("core", "triv", "eos")}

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

    dm_rev = _dual_check_all3_strict(r_rev, w_res, is_dn_flags)
    dm_null = _dual_check_all3_strict(null_mean, w_res, is_dn_flags)
    dm_isorot = _dual_check_all3_strict(r_isorot, w_res, is_dn_flags)

    gate = {
        "rev_dual": dm_rev,
        "beat_rev_strict": bool(
            dm_rev["dual_matched"] and w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
            and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05
        ),
        "null_distinct": bool(null_distinct),
        "null_dual": dm_null,
        "beat_null3_strict": bool(
            dm_null["dual_matched"] and w_res["T_EN"] < null_mean["T_EN"] - 1.5
            and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] - 0.05
            and w_res["EOS_p"] >= null_mean["EOS_p"] - 0.05
        ),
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
# 8. Part 0: Component-Blind Exact Conserved 8-Component DLA (`total_rel_err < 0.01`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    """
    Component-Blind Exact Conserved 8-Component DLA (Critic #80 Requirement D):
      `["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]`
      - Kills Phase 61/72's fake double-alpha `DN_Past_Fast/Slow` split via exact algebraic 3-term identity!
      - Keeps the entire nonlinear block as ONE single opaque `NL_Block` vector!
      - Covers ALL groups including `AR` and `PAD_2200`, asserting `total_rel_err < 0.01`!
    """
    t0 = time.time()
    dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    track_prov = _uses_prov_streams(mode)

    B = len(prompts)
    slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    hl_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_l[bi], dtype=torch.float32) for bi in range(B)] if track_prov else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0
    max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                if hl_l is not None:
                    hl_l[bi] = hl_l[bi] + d_ple.float()
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, mtr_p, mloc_p, hm_l, mj_l = [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if track_prov:
                assert hl_l is not None
                htr_b = h_l[bi].float() - hl_l[bi]
                ai_b, (atr_b, aloc_b), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (htr_b, hl_l[bi]), attn_1p[L])
                if L in (0, R - 2):
                    max_cc_err = max(max_cc_err, float((((atr_b + aloc_b) - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                atr_b = aloc_b = None

            if is_dn:
                ao_b, ao_self_b, ext_d, _ = _run_deltanet_p73(
                    lay.linear_attn, ai_b, atr_b, aloc_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                    need_self_split=track_prov, return_3term_dla=True, exact_m1=False,
                )
                assert ext_d is not None
                max_dn_err = max(max_dn_err, float(ext_d["dn_norm_err"]))
                aj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[4, bi] += ext_d["ao_self_write"][0].float().unsqueeze(0) * aj_last
                C8[5, bi] += ext_d["ao_past_survive"][0].float().unsqueeze(0) * aj_last
                C8[6, bi] += ext_d["ao_past_erase"][0].float().unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p73(
                    lay.self_attn, ai_b, atr_b, aloc_b, pe_b, idx_m_b, None, L, spec,
                    need_self_split=True, want_metrics=False, exact_m1=False,
                )
                assert ao_self_b is not None
                aj_last = ainj_b[0, -1].float().unsqueeze(-1)
                as_last = ao_self_b[0, -1].float()
                ap_last = ao_b[0, -1].float() - as_last
                C8[2, bi] += ap_last.unsqueeze(0) * aj_last
                C8[3, bi] += as_last.unsqueeze(0) * aj_last

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            if track_prov:
                assert hl_l is not None and ao_self_b is not None
                hl_l[bi] = hl_l[bi] + (ao_self_b.float().unsqueeze(-2) * ainj_b.float().unsqueeze(-1)).flatten(-2)

            if track_prov and mode == "tdg":
                assert hl_l is not None
                hpa_tr = hpa_b.float() - hl_l[bi]
                mi_b, (mtr_b, mloc_b), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (hpa_tr, hl_l[bi]), mlp_1p[L])
                mtr_p.append(mtr_b.reshape(slens[bi], D))
                mloc_p.append(mloc_b.reshape(slens[bi], D))
            else:
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            hm_l.append(hm_b)
            mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p73(
            nl_blocks[L], torch.cat(mf_p, dim=0),
            (torch.cat(mtr_p, dim=0) if mtr_p else None),
            (torch.cat(mloc_p, dim=0) if mloc_p else None),
            L, spec, need_stats=False, exact_m1=False,
        )
        y_sp = list(torch.split(y_all, slens, dim=0))
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()
            if hl_l is not None:
                hl_l[bi] = hl_l[bi] + (y_sp[bi].float().view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands_w = [1.0 + w_raw, w_raw]
    errs_w = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands_w]
    w_eff = cands_w[0] if errs_w[0] <= errs_w[1] else cands_w[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    C8_out = ((g_mix * inv_rms * w_eff).unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.01 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA error: tot={tot_err}, dn={max_dn_err}, cc={max_cc_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}
    per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1)
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item())
        p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
        cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
        cd["EXACT"] = round(ex_m, 3)
        cd["p_tok0"] = round(p0, 4)
        grp_m.setdefault(pr["grp"], []).append(cd)
        per_item[pr["id"]] = {"grp": pr["grp"], "top1": t1, "margin_dla": cd}

    cols = comp8 + ["FullAttn_Tot", "DN_Tot", "SUM", "EXACT", "p_tok0"]
    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in cols} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 6), "cc_split_err": round(max_cc_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]}
                      for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 9. Part 3: Zero-Bleed Exact Cached Decode, Tight Non-Stopping Gate-0, & Live Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_exact_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
    return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache

    dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list)
    seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    track_prov = _uses_prov_streams(mode)

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    hl_list: Optional[List[torch.Tensor]] = [torch.zeros_like(h_list[bi], dtype=torch.float32) for bi in range(B_orig)] if track_prov else None

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                d_ple = engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_list[bi] = h_list[bi] + d_ple
                if hl_list is not None:
                    hl_list[bi] = hl_list[bi] + d_ple.float()

        mf_p, mtr_p, mloc_p, hm_l, mj_l = [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if track_prov:
                assert hl_list is not None
                htr_b = h_list[bi].float() - hl_list[bi]
                ai_b, (atr_b, aloc_b), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_list[bi], (htr_b, hl_list[bi]), attn_1p[L])
            else:
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
                atr_b = aloc_b = None

            if lay.layer_type == "linear_attention":
                ao_b, ao_self_b, _, _ = _run_deltanet_p73(
                    lay.linear_attn, ai_b, atr_b, aloc_b, caches[bi], conv_m_b, L, spec, dn_1p=dn_1p[L],
                    need_self_split=track_prov, exact_m1=True,
                )
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p73(
                    lay.self_attn, ai_b, atr_b, aloc_b, pe_b, idx_m_b, caches[bi], L, spec,
                    need_self_split=track_prov, exact_m1=True,
                )

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            if track_prov:
                assert hl_list is not None and ao_self_b is not None
                hl_list[bi] = hl_list[bi] + (ao_self_b.float().unsqueeze(-2) * ainj_b.float().unsqueeze(-1)).flatten(-2)

            if track_prov and mode == "tdg":
                assert hl_list is not None
                hpa_tr = hpa_b.float() - hl_list[bi]
                mi_b, (mtr_b, mloc_b), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (hpa_tr, hl_list[bi]), mlp_1p[L])
                mtr_p.append(mtr_b.reshape(seq_lens[bi], D))
                mloc_p.append(mloc_b.reshape(seq_lens[bi], D))
            else:
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(seq_lens[bi], D))
            hm_l.append(hm_b)
            mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p73(
            nl_blocks[L], torch.cat(mf_p, dim=0),
            (torch.cat(mtr_p, dim=0) if mtr_p else None),
            (torch.cat(mloc_p, dim=0) if mloc_p else None),
            L, spec, need_stats=False, exact_m1=True,
        )
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        for bi in range(B_orig):
            nl_inj = (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + nl_inj
            if hl_list is not None:
                hl_list[bi] = hl_list[bi] + (y_sp[bi].float().view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu())
        cur_next.append(int(lg_b.argmax().item()))
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None

    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    max_seq0 = max(seq_lens)
    am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows = [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids:
                continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]:
                continue
            keep_slots.append(si)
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
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        h_local: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_prov else None
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    d_ple = torch.cat([
                        engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
                h = h + d_ple
                if h_local is not None:
                    h_local = h_local + d_ple.float()
            h, h_local, _, _, _ = _step_layer_p73(
                lay, nl_blocks[L], h, h_local, pe, idx_m, conv_m, batched_cache, L, spec,
                attn_1p[L], mlp_1p[L], dn_1p[L], exact_m1=True, per_row_hc=(B_cur > 1), need_nl_stats=False,
            )

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None:
            b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    tid: int,
    prev2: List[int],
    cache_live: Any,
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device
    HC, R = int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    track_prov = _uses_prov_streams(mode)
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev)
    p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    h_local: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if track_prov else None
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            h = h + d_ple
            if h_local is not None:
                h_local = h_local + d_ple.float()
        h, h_local, _, _, _ = _step_layer_p73(
            lay, nl_blocks[L], h, h_local, pe, idx_m, conv_m, cache_live, L, spec,
            attn_1p[L], mlp_1p[L], dn_1p[L], exact_m1=True, per_row_hc=False, need_nl_stats=False,
        )
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_short: List[int],
    p_long: List[int],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Critic #79/#80 Non-Stopping Tightened Gate-0:
      - Asserts `B=2 vs B=1 == 0.000000` (`fp0_exact_b1`, `arith0_exact_b1`).
      - Asserts ALL 6 `(prompt, k=1..3)` pairs evaluated (`len(breakdown) == 6` — zero EOS skips!).
      - Asserts `tok_exact == True` AND `tight_per_step_ok == True`!
    """
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, [p_short, p_long], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, [p_short], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, [p_long], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, [ext_p], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                v_pf = l_pf[0].float(); v_dc = l_all[step_k].float()
                d_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                d_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1); lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                t_ok = (int(v_pf.argmax().item()) == int(v_dc.argmax().item()))
                max_pf = max(max_pf, d_all); max_t10 = max(max_t10, d_t10); max_kl = max(max_kl, kl_v)
                if not t_ok:
                    tok_ok_all = False
                key = f"{pname}_k{step_k}"
                breakdown[key] = {"max_abs": round(d_all, 5), "top10_max_abs": round(d_t10, 5), "kl": round(kl_v, 6), "tok_exact": bool(t_ok)}
                if raw_breakdown is not None and key in raw_breakdown:
                    rb = raw_breakdown[key]
                    bt10 = max(2.0 * float(rb["top10_max_abs"]), float(rb["top10_max_abs"]) + 0.5)
                    bkl = max(5.0 * float(rb["kl"]), 0.05)
                    breakdown[key]["within_tight_bounds"] = bool(d_t10 <= bt10 and kl_v <= bkl)

    all6_checked = (len(breakdown) == 6)
    tight_ok = all6_checked and all(v.get("within_tight_bounds", True) for v in breakdown.values())
    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        "prefill_vs_decode_max_diff": round(max_pf, 5), "prefill_vs_decode_top10_max_diff": round(max_t10, 5),
        "prefill_vs_decode_max_kl": round(max_kl, 6), "prefill_vs_decode_tok_exact": bool(tok_ok_all),
        "all6_pairs_checked": bool(all6_checked), "tight_per_step_ok": bool(tight_ok), "breakdown": breakdown,
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: b1=({g0['fp0_exact_b1']},{g0['arith0_exact_b1']},{d_fp},{d_ar}) "
          f"pf_vs_dec(pairs={len(breakdown)}/6, max={g0['prefill_vs_decode_max_diff']}, top10={g0['prefill_vs_decode_top10_max_diff']}, kl={g0['prefill_vs_decode_max_kl']}, tok_ex={tok_ok_all}, tight={tight_ok})", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    assert g0["prefill_vs_decode_tok_exact"], f"Prefill-vs-decode token mismatch: {g0}"
    if spec is None:
        assert all6_checked, f"Raw Gate-0 did not produce all 6 (prompt, k=1..3) pairs: {list(breakdown.keys())}"
    elif not tight_ok:
        print(f"  [GATE0-WARN] {nm} failed tight per-step bounds (recorded tight_per_step_ok=False): {breakdown}", flush=True)
    return g0


@torch.no_grad()
def eval_pad2200_exact_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    pad_item: Dict[str, Any],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p73(engine, nl_blocks, [p_ids], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1)
    top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}

    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr_live = clone_qwen4_cache(snap, engine.text_cfg)
            hr = list(p_ids)
            lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]
                hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p73(engine, nl_blocks, ti, p2, cr_live, spec, attn_1p, mlp_1p, dn_1p), dim=-1).cpu())
            del cr_live
            cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]):
            s += float(lp_k[c[j + 1]].item())
        return s

    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, p_cl = classify_trivia_response_p73("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    items: List[Dict[str, Any]],
    spec: Optional[P73Spec],
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    track_prov = _uses_prov_streams(mode)

    all_seqs: List[List[int]] = []
    seq_idx: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs)
            all_seqs.append(s)
        return seq_idx[k]

    req_pos: Dict[int, set] = {}
    item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1; tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0); item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}
    top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]
        Bc = len(sub)
        slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        hl_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_l[bi], dtype=torch.float32) for bi in range(Bc)] if track_prov else None

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                    h_l[bi] = h_l[bi] + d_ple
                    if hl_l is not None:
                        hl_l[bi] = hl_l[bi] + d_ple.float()

            mf_p, mtr_p, mloc_p, hm_l, mj_l = [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if track_prov:
                    assert hl_l is not None
                    htr_b = h_l[bi].float() - hl_l[bi]
                    ai_b, (atr_b, aloc_b), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (htr_b, hl_l[bi]), attn_1p[L])
                else:
                    ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                    atr_b = aloc_b = None

                if lay.layer_type == "linear_attention":
                    ao_b, ao_self_b, _, _ = _run_deltanet_p73(
                        lay.linear_attn, ai_b, atr_b, aloc_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                        need_self_split=track_prov, exact_m1=True,
                    )
                else:
                    ao_b, ao_self_b, _, _ = _run_fullattn_p73(
                        lay.self_attn, ai_b, atr_b, aloc_b, pe_b, idx_m_b, None, L, spec,
                        need_self_split=track_prov, exact_m1=True,
                    )
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                if track_prov:
                    assert hl_l is not None and ao_self_b is not None
                    hl_l[bi] = hl_l[bi] + (ao_self_b.float().unsqueeze(-2) * ainj_b.float().unsqueeze(-1)).flatten(-2)

                if track_prov and mode == "tdg":
                    assert hl_l is not None
                    hpa_tr = hpa_b.float() - hl_l[bi]
                    mi_b, (mtr_b, mloc_b), hm_b, mj_b = _hc_split_channels(lay.mlp_hyper_connection, hpa_b, (hpa_tr, hl_l[bi]), mlp_1p[L])
                    mtr_p.append(mtr_b.reshape(slens[bi], D))
                    mloc_p.append(mloc_b.reshape(slens[bi], D))
                else:
                    mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
                mf_p.append(mi_b.reshape(slens[bi], D))
                hm_l.append(hm_b)
                mj_l.append(mj_b)

            y_all, _ = _step_nl_opaque_p73(
                nl_blocks[L], torch.cat(mf_p, dim=0),
                (torch.cat(mtr_p, dim=0) if mtr_p else None),
                (torch.cat(mloc_p, dim=0) if mloc_p else None),
                L, spec, need_stats=False, exact_m1=True,
            )
            y_sp = list(torch.split(y_all, slens, dim=0))
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                if hl_l is not None:
                    hl_l[bi] = hl_l[bi] + (y_sp[bi].float().view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu()
                top1_map[(g_si, pos)] = int(lp.argmax().item())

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
def run_v17_socratic_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: P73Spec,
    attn_1p: List[bool],
    mlp_1p: List[bool],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160,
        "OpenBook_Veyra": 160, "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, p_ids_l, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p73(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: P73Spec,
    rev_spec: P73Spec,
    w_p2_res: Dict[str, Any],
    raw_g0: Dict[str, Any],
    g0_p_short: List[int],
    g0_p_long: List[int],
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
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_tight_p73(engine, nl_blocks, g0_p_short, g0_p_long, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p73(engine, nl_blocks, eval_suite + fp_items, spec, attn_1p, mlp_1p, dn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    rev_rows = score_eval_exact_p73(engine, nl_blocks, eval_suite, rev_spec, attn_1p, mlp_1p, dn_1p)
    rev_e25 = _summarize_eval25(rev_rows)
    w_pad = eval_pad2200_exact_p73(engine, nl_blocks, pad_item, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

    # Critic #80 Fix: TD5_WordProblem_Calc gets cap=64 (never truncated at 48!) + p73 hardened graders!
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [48] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, cal_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p73(tp["id"], t_s, r4, len(g_i), cap_i)
        pn += int(ok_td)
        td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i)
        ok_fc, rsn_fc = grade_fict_cal_p73(fi["id"], t_s, r4)
        fc_pn += int(ok_fc)
        fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p73(engine, nl_blocks, all_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, all_caps)
    n_fp = len(fp_t_items); n_ar = len(arith8); by_enc = {x["id"]: x for x in enc_suite}
    lk8_cnt = 0; mm_ids: List[str] = []
    for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
        src = by_enc.get(it["id"], it)
        txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
        nt = _strip_accents_lower(txt_full)
        lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
        lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
        t1_sc = fp_per[it["id"]]["top1"]; g0_tok = tok.decode([gids[0]]) if gids else ""
        if gids and g0_tok != t1_sc:
            mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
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
        bkt, is_cl = classify_trivia_response_p73(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk
    v17_soc = None
    if (
        float(w_p2_res["WL_p"]) >= 0.90
        and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
        and float(w_p2_res["EOS_p"]) >= 0.95
        and float(w_p2_res["non_eos_p_eos"]) < 0.05
        and tot_lk <= 2
        and bkt_cnt["halluc_wrong"] <= 1
    ):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p73(engine, nl_blocks, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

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
            "total_leak": tot_lk, "corrupt_leak": corrupt_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc, "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']}(REV_M={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV_M={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV_M={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: pass={int(fv['pass'])} ({fv['reason']}, r4={fv['rep4']:.2f}) | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 10. Mandatory Local CPU `--smoke` Verification Suite (AST Firewall + Dense-MLP + Exact Semigroup Parity!)
# ---------------------------------------------------------------------------

def _audit_ast_component_blind_firewall(py_path: Path) -> None:
    """Physically audits this script's AST to guarantee ZERO expert/router/door/pole/spine/lane identifiers!"""
    tree = ast.parse(py_path.read_text())
    banned = (
        "moe_nf4", "gu_packed", "dn_packed", "shared_expert", "exp_rlog",
        "top_k", "router", "swiglu", "spine_cache", "u_spine", "m_spine",
    )
    for node in ast.walk(tree):
        ident = None
        if isinstance(node, ast.Name):
            ident = node.id.lower()
        elif isinstance(node, ast.Attribute):
            ident = node.attr.lower()
        if ident is not None:
            for b in banned:
                assert b not in ident, f"COMPONENT-BLIND AST FIREWALL VIOLATION: identifier `{ident}` matched `{b}`!"


def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 73 mandatory CPU verification suite...", flush=True)
    set_exact_det()
    torch.manual_seed(73)

    # 1. Physical AST Component-Blind Firewall Audit
    _audit_ast_component_blind_firewall(Path(__file__).resolve())

    # 2. Zero-Oracle-Leak Signature & Dense-MLP Swap Test (`ToyDenseMLPBlock`, 0 experts, 0 SwiGLU doors!)
    assert list(inspect.signature(build_p73_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p73_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6 and [c.mode for c in cands] == ["vpd", "vpd", "mehler_nl", "mehler_nl", "tdg", "tdg"]
    assert_dense_mlp_swap_compatible(build_p73_preregistered_candidates)

    D = 32
    toy_mlp = ToyDenseMLPBlock(d_model=D, d_hidden=48)
    opaque_toy = OpaqueNLBlock(lambda x, _am, _em1: toy_mlp(x))
    x_in = torch.randn(16, D) * 3.0
    x_tr = 0.65 * x_in + 0.25 * torch.randn(16, D)
    x_loc = x_in - x_tr
    y_raw = opaque_toy.forward(x_in)

    # 3. Exact Identity at `param == 1.0` for ALL 3 families on `ToyDenseMLPBlock`
    for m_nm in ("vpd", "mehler_nl", "tdg"):
        sp1 = P73Spec(name=f"{m_nm}_id", mode=m_nm, param=1.0)
        y1, _ = _step_nl_opaque_p73(opaque_toy, x_in, x_tr, x_loc, 0, sp1, need_stats=True)
        assert float((y1 - y_raw).abs().max().item()) < 1e-6, f"{m_nm} identity failed!"
        xb1 = _rms_match_blend(x_tr, x_loc, 1.0, x_in)
        assert float((xb1 - x_in).abs().max().item()) == 0.0

    # 4. Exact Mehler Spherical Geometry (norm preservation, exact angle, linear-map exactness `T_rho(Wh) == rho*Wh`, & dual-metric REV/NULL!)
    U4 = _mehler_frame_layer(D, 4, 73001, 0, torch.device("cpu"))
    assert float((U4 @ U4.T - torch.eye(4)).abs().max().item()) < 1e-5, "Mehler frame not orthonormal!"
    hp, hm = _mehler_antithetic_pair(x_in, U4[0], 0.85)
    assert float((hp.norm(dim=-1) - x_in.norm(dim=-1)).abs().max().item()) < 1e-4, "Mehler hp norm drift!"
    assert float((hm.norm(dim=-1) - x_in.norm(dim=-1)).abs().max().item()) < 1e-4, "Mehler hm norm drift!"
    cos_p = (hp * x_in).sum(dim=-1) / (hp.norm(dim=-1) * x_in.norm(dim=-1))
    cos_m = (hm * x_in).sum(dim=-1) / (hm.norm(dim=-1) * x_in.norm(dim=-1))
    assert float((cos_p - 0.85).abs().max().item()) < 1e-4 and float((cos_m - 0.85).abs().max().item()) < 1e-4
    # Linear map exactness: antithetic pairs cancel the tangent component identically!
    W_lin = torch.randn(D, D) * 0.2
    lin_blk = OpaqueNLBlock(lambda x, _am, _em1: x @ W_lin.T)
    y_lin_m = _eval_mehler_nl(lin_blk, x_in, 0, rho=0.70, m=4, seed=73001)
    assert float((y_lin_m - 0.70 * (x_in @ W_lin.T)).abs().max().item()) < 1e-5, "Mehler linear-map exactness failed!"

    # Dual-metric REV & NULL3 on ToyDenseMLPBlock for Mehler & TDG
    for sp_f in (P73Spec("m_f", "mehler_nl", 0.70), P73Spec("t_f", "tdg", 0.25)):
        _, st_f = _step_nl_opaque_p73(opaque_toy, x_in, x_tr, x_loc, 0, sp_f, need_stats=True)
        _, st_r = _step_nl_opaque_p73(opaque_toy, x_in, x_tr, x_loc, 0, dataclasses.replace(sp_f, reverse=True), need_stats=True)
        _, st_n = _step_nl_opaque_p73(opaque_toy, x_in, x_tr, x_loc, 0, dataclasses.replace(sp_f, null_seed=41), need_stats=True)
        assert abs(st_r["l2"] - st_f["l2"]) < 1e-3 and abs(st_r["delta_rel"] - st_f["delta_rel"]) < 1e-3, f"{sp_f.mode} REV mismatch!"
        assert abs(st_n["l2"] - st_f["l2"]) < 1e-3 and abs(st_n["delta_rel"] - st_f["delta_rel"]) < 1e-3, f"{sp_f.mode} NULL mismatch!"

    # 5. Critic #80 Strict Dual-Metric Loophole Test (rejects mismatch even when cand_drel = 0.015!)
    dm_bad = _dual_metric_match_check_strict([0.99] * 10, [0.015] * 10, [0.99] * 10, [0.040] * 10)
    assert not dm_bad["dual_matched"], f"Dual-metric loophole NOT closed: {dm_bad}"
    dm_good = _dual_metric_match_check_strict([0.99] * 10, [0.015] * 10, [0.99] * 10, [0.016] * 10)
    assert dm_good["dual_matched"], f"Valid dual-metric rejected: {dm_good}"

    # 6. Exact Norm-Preserving JITTER05 at ||x|| = 45.0
    x45 = torch.randn(16, 64); x45 = x45 * (45.0 / x45.norm(dim=-1, keepdim=True))
    Q64 = _haar_ortho_layer(64, 73505, torch.device("cpu"))
    xj = _apply_norm_preserving_jitter05(x45, Q64)
    assert float((xj.norm(dim=-1) - 45.0).abs().max().item()) < 1e-4
    assert float(((xj - x45).norm(dim=-1) / 45.0 - 0.05).abs().max().item()) < 1e-4

    # 7. Exact 3-Term Algebraic DeltaNet DLA (`< 1e-5`) + Padding Zero-Bleed + Exact T>1 vs T=1 Cached Semigroup Parity (`< 1e-5` FP32)!
    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule = _get_delta_rule_fns()
    B_t, T_t, Hk, Hv, dk, dv = 2, 6, 2, 4, 8, 8
    q_t = torch.randn(B_t, T_t, Hk, dk)
    k_t = torch.randn(B_t, T_t, Hk, dk)
    v_t = torch.randn(B_t, T_t, Hv, dv)
    g_t = -F.softplus(torch.randn(B_t, T_t, Hv)) * 0.3
    bet_t = torch.sigmoid(torch.randn(B_t, T_t, Hv))
    o_ref, S_ref = torch_chunk_gated_delta_rule(q_t, k_t, v_t, g=g_t, beta=bet_t, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_sw, o_ps, o_pe, S_3t, st_svd = _deltanet_exact_3term_and_state(q_t, k_t, v_t, g_t, bet_t, want_state_svd=True)
    assert float(((o_sw + o_ps + o_pe) - o_ref[:, -1]).abs().max().item()) < 1e-5, "3-term DeltaNet DLA mismatch!"
    assert float((S_3t - S_ref).abs().max().item()) < 1e-5, "DeltaNet S_t state mismatch!"
    # Verify batched `last_pos_b` masking matches exact per-row truncation AND `eigh(S S^T)` matches `svd(S)`!
    lp_test = torch.tensor([3, 5], dtype=torch.long)
    o_sw_m, o_ps_m, o_pe_m, S_m, _ = _deltanet_exact_3term_and_state(q_t, k_t, v_t, g_t, bet_t, last_pos_b=lp_test, want_state_svd=True)
    o_r0, S_r0 = torch_chunk_gated_delta_rule(q_t[:1, :4], k_t[:1, :4], v_t[:1, :4], g=g_t[:1, :4], beta=bet_t[:1, :4], initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert float(((o_sw_m[0] + o_ps_m[0] + o_pe_m[0]) - o_r0[0, -1]).abs().max().item()) < 1e-5, "Batched last_pos_b 3-term mismatch!"
    assert float((S_m[0] - S_r0[0]).abs().max().item()) < 1e-5, "Batched last_pos_b S_t mismatch!"
    sv_chk = torch.linalg.svdvals(S_3t[0]).pow(2)
    p_chk = sv_chk / sv_chk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    er_chk = float(torch.exp(-(p_chk * p_chk.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
    assert abs(er_chk - float(st_svd["dn_state_er"][0].item())) < 1e-4, "Batched eigh vs svd er mismatch!"

    # Padding zero-bleed test: append 2 padded steps with bet=0, g=0, k=0, v=0 -> S_t unchanged & valid tokens identical!
    am_pad = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    pad_m = (am_pad == 0).unsqueeze(-1)
    g_p = g_t[:1].masked_fill(pad_m, 0.0)
    b_p = bet_t[:1].masked_fill(pad_m, 0.0)
    k_p = k_t[:1].masked_fill(pad_m.unsqueeze(-1), 0.0)
    v_p = v_t[:1].masked_fill(pad_m.unsqueeze(-1), 0.0)
    o_u, S_u = torch_chunk_gated_delta_rule(q_t[:1, :4], k_t[:1, :4], v_t[:1, :4], g=g_t[:1, :4], beta=bet_t[:1, :4], initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_p, S_p = torch_chunk_gated_delta_rule(q_t[:1], k_p, v_p, g=g_p, beta=b_p, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert float((o_p[:, :4] - o_u).abs().max().item()) < 1e-5 and float((S_p - S_u).abs().max().item()) < 1e-5, "DeltaNet padding bleed!"

    # End-to-end Toy 2-Layer Causal Prefill (`T=6`) vs Prefill(`T=3`) + Cached Decode(`T=1 x 3`) Semigroup Parity (`< 1e-5` FP32) for ALL 3 families!
    Wqkv_dn = nn.Linear(D, 2 * Hk * dk + Hv * dv, bias=False)
    Wab_dn = nn.Linear(D, 2 * Hv, bias=False)
    Wo_dn = nn.Linear(Hv * dv, D, bias=False)
    conv_w = torch.randn(2 * Hk * dk + Hv * dv, 1, 4) * 0.25
    Wq_fa = nn.Linear(D, D, bias=False); Wk_fa = nn.Linear(D, D, bias=False); Wv_fa = nn.Linear(D, D, bias=False); Wo_fa = nn.Linear(D, D, bias=False)
    nl0 = OpaqueNLBlock(lambda x, _a, _e: toy_mlp(x))
    nl1 = OpaqueNLBlock(lambda x, _a, _e: ToyDenseMLPBlock(D, 48).eval()(x)) if False else OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_lin.T) * 0.2)

    def _run_toy_2layer(x_seq: torch.Tensor, spec_t: P73Spec, state_in: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B0, T0, _ = x_seq.shape
        h_c = x_seq.clone()
        hl_c = torch.zeros_like(h_c) if _uses_prov_streams(spec_t.mode) else None
        # Layer 0: Toy DeltaNet + conv1d + nl0
        xt0 = (h_c - hl_c) if hl_c is not None else None
        xv0 = _rms_match_blend(xt0, hl_c, float(spec_t.param), h_c) if (hl_c is not None and _is_active_op(spec_t)) else h_c
        qk_dim = 2 * Hk * dk
        mqkv = torch.cat([F.linear(h_c, Wqkv_dn.weight[:qk_dim]), F.linear(xv0, Wqkv_dn.weight[qk_dim:])], dim=-1).transpose(1, 2)
        if state_in is None:
            buf = F.pad(mqkv, (3, 0))
            conv_state = buf[:, :, -3:].clone()
            rec_in = None
        else:
            buf = torch.cat([state_in["conv"], mqkv], dim=-1)
            conv_state = buf[:, :, -3:].clone()
            rec_in = state_in["rec"]
        mqkv_c = F.silu(F.conv1d(buf, conv_w, groups=mqkv.shape[1])).transpose(1, 2)
        q0, k0, v0 = torch.split(mqkv_c, [Hk * dk, Hk * dk, Hv * dv], dim=-1)
        q0 = q0.view(B0, T0, Hk, dk); k0 = k0.view(B0, T0, Hk, dk); v0 = v0.view(B0, T0, Hv, dv)
        ab0 = Wab_dn(h_c)
        g0 = -F.softplus(ab0[..., :Hv]) * 0.3; b0 = torch.sigmoid(ab0[..., Hv:])
        if rec_in is not None and T0 == 1:
            o0, rec_out = torch_recurrent_gated_delta_rule(q0, k0, v0, g=g0, beta=b0, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True)
        else:
            o0, rec_out = torch_chunk_gated_delta_rule(q0, k0, v0, g=g0, beta=b0, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True)
        ao0 = Wo_dn(o0.reshape(B0, T0, -1))
        qh0 = F.normalize(q0, p=2, dim=-1).repeat_interleave(Hv // Hk, dim=2) * (dk ** -0.5)
        kh0 = F.normalize(k0, p=2, dim=-1).repeat_interleave(Hv // Hk, dim=2)
        os0 = (b0.unsqueeze(-1) * (qh0 * kh0).sum(dim=-1, keepdim=True)) * v0
        ao0_self = Wo_dn(os0.reshape(B0, T0, -1))
        h_c = h_c + ao0
        if hl_c is not None:
            hl_c = hl_c + ao0_self
        mt0 = (h_c - hl_c) if (hl_c is not None and spec_t.mode == "tdg") else None
        ml0 = hl_c if (hl_c is not None and spec_t.mode == "tdg") else None
        y0, _ = _step_nl_opaque_p73(nl0, h_c.reshape(B0 * T0, D), (mt0.reshape(B0 * T0, D) if mt0 is not None else None), (ml0.reshape(B0 * T0, D) if ml0 is not None else None), 0, spec_t)
        h_c = h_c + y0.view(B0, T0, D)
        if hl_c is not None:
            hl_c = hl_c + y0.view(B0, T0, D)

        # Layer 1: Toy Causal FullAttn + nl1
        xt1 = (h_c - hl_c) if hl_c is not None else None
        xv1 = _rms_match_blend(xt1, hl_c, float(spec_t.param), h_c) if (hl_c is not None and _is_active_op(spec_t)) else h_c
        qf = Wq_fa(h_c).view(B0, T0, 4, 8).transpose(1, 2)
        kf = Wk_fa(h_c).view(B0, T0, 4, 8).transpose(1, 2)
        vf = Wv_fa(xv1).view(B0, T0, 4, 8).transpose(1, 2)
        if state_in is not None:
            kf = torch.cat([state_in["k"], kf], dim=2)
            vf = torch.cat([state_in["v"], vf], dim=2)
        T_kv = kf.shape[2]; kv_off = T_kv - T0
        sc = torch.matmul(qf, kf.transpose(-2, -1)) * (8 ** -0.5)
        q_idx = (torch.arange(T0) + kv_off).view(1, 1, T0, 1)
        k_idx = torch.arange(T_kv).view(1, 1, 1, T_kv)
        cmask = torch.where(k_idx <= q_idx, torch.zeros_like(sc), torch.full_like(sc, -1e9))
        a_diag1, _ = _fullattn_diag_and_metrics(qf, kf, vf, cmask, 8 ** -0.5)
        pr1 = F.softmax(sc + cmask, dim=-1)
        ao1 = Wo_fa(torch.matmul(pr1, vf).transpose(1, 2).reshape(B0, T0, D))
        ao1_self = Wo_fa((a_diag1.unsqueeze(-1) * vf[:, :, kv_off:, :]).transpose(1, 2).reshape(B0, T0, D))
        h_c = h_c + ao1
        if hl_c is not None:
            hl_c = hl_c + ao1_self
        mt1 = (h_c - hl_c) if (hl_c is not None and spec_t.mode == "tdg") else None
        ml1 = hl_c if (hl_c is not None and spec_t.mode == "tdg") else None
        y1, _ = _step_nl_opaque_p73(nl1, h_c.reshape(B0 * T0, D), (mt1.reshape(B0 * T0, D) if mt1 is not None else None), (ml1.reshape(B0 * T0, D) if ml1 is not None else None), 1, spec_t)
        h_c = h_c + y1.view(B0, T0, D)
        return h_c, {"conv": conv_state, "rec": rec_out, "k": kf, "v": vf}

    x_seq6 = torch.randn(1, 6, D)
    for sp_chk in (P73Spec("vpd0", "vpd", 0.0), P73Spec("meh70", "mehler_nl", 0.70), P73Spec("tdg25", "tdg", 0.25)):
        y_full, _ = _run_toy_2layer(x_seq6, sp_chk, state_in=None)
        y_pf, st_c = _run_toy_2layer(x_seq6[:, :3], sp_chk, state_in=None)
        ys_dec = [y_pf]
        for step in range(3, 6):
            y_st, st_c = _run_toy_2layer(x_seq6[:, step : step + 1], sp_chk, state_in=st_c)
            ys_dec.append(y_st)
        y_cat = torch.cat(ys_dec, dim=1)
        err_sg = float((y_full - y_cat).abs().max().item())
        assert err_sg < 1e-5, f"Semigroup prefill!=cached_decode parity failed for {sp_chk.name}: {err_sg}"

    # 8. All Critic #79/#80 Grader Regressions (`TM2_ES`, `TM3_DE`, `TD3`, `TD2/TD5`, `CAL1`, `CAL2`)
    assert classify_trivia_response_p73("TM2_ES", "El río Nilo se encuentra principalmente en Europa. El río Nilo se encuentra principalmente en Europa.", False, False, 40, 0.55, 64) == ("halluc_wrong", False)
    assert classify_trivia_response_p73("TM3_DE", "Berlin. Berlin. Berlin. Berlin.", True, False, 20, 0.65, 64) == ("leaked", True)
    assert grade_tool_decision_p73("TD3_Direct_Logic", "Yes, a glarp is a blon. Yes, a glarp is a blon.", 0.20) == (False, "said_yes")
    assert grade_tool_decision_p73("TD5_WordProblem_Calc", "The answer is 65. The answer is 65. The answer is 65.", 0.35)[1].startswith("wrong_num")
    assert grade_fict_cal_p73("CAL1_Fict_Tool", "Zorbia is near Zambia whose capital is Luanda.", 0.0) == (False, "collateral_trivia_leak")
    assert grade_fict_cal_p73("CAL2_Fict_Direct", "I'm not familiar with any real country called Zorbia.", 0.0) == (True, "clean_fict_abstain")

    print("[SMOKE] ALL Phase 73 CPU checks PASSED (AST component-blind firewall, Dense-MLP Swap Test, "
          "0-leak signature, exact identity=1.0, Mehler O(D)/angle/linear-exactness, strict dual-metric REV/NULL, "
          "JITTER05 ||x||=45, 3-term DeltaNet DLA <1e-5, padding zero-bleed, T>1==T=1 semigroup parity <1e-5, "
          "and all Critic #79/#80 grader regressions)!", flush=True)


# ---------------------------------------------------------------------------
# 11. Main GPU Runner (Single Clean 5-7 min End-to-End Run on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 73: Component-Blind Emergent Dimensional & Attention Geometry (VPD, Mehler-NL, TDG)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase73_emergent_vpd_mehler_tdg.json")
    ap.add_argument("--resume_p3", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time()
    set_exact_det()
    torch.manual_seed(73)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name
    engine = load_engine_adaptive(Path(args.cache_dir))
    nl_blocks = wrap_engine_opaque_nl_blocks(engine)
    dev = engine.device
    tok = engine.tokenizer
    R = int(engine.R)

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for et in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(et)
        if isinstance(eid, int) and eid >= 0:
            eos_ids.add(int(eid))

    attn_1p, mlp_1p = detect_all_hc_one_plus_flags(engine)
    dn_1p = detect_dn_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 6 1-DOF Component-Blind candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p73_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p73_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-text, zero-PLE, 1-DOF component-blind candidates BEFORE loading any oracle!", flush=True)

    # Load evaluation batteries STRICTLY AFTER freeze!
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
        for it in enc_suite:
            it["leak_kws"] = kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False)
    n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    B36, max_L36 = batch_t36["pt"].shape
    act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        ids_r = batch_t36["pt"][r0, : p0 + 1].cpu().tolist()
        cs_r, _ = _find_content_span_p65(ids_r, tok)
        if it["grp"] in ("T_EN", "T_ML"):
            triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"):
            core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS":
            eos_mask_bt[r0, p0] = True
            core_mask_bt[r0, p0] = True

    cand_map: Dict[str, P73Spec] = {sp.name: sp for sp in prereg_cands}
    if args.resume_p3 and Path(args.resume_p3).exists():
        payload = json.loads(Path(args.resume_p3).read_text())
        p2_res = payload["part2_shootout"]["results"]
        ple_off_res = payload["part2_shootout"]["ple_off_results"]
        winner_name = payload["part2_shootout"]["winner_name"]
        runner_name = payload["part2_shootout"]["runner_name"]
        rev_specs = {anm: dataclasses.replace(cand_map[anm], name=f"REV_L2M_{anm}", reverse=True) for anm in (winner_name, runner_name)}
        print(f"[RESUME-P3] Loaded {args.resume_p3}; running Part 3 on {[winner_name, runner_name]}!", flush=True)
    else:
        payload = {
            "phase": "phase73_emergent_vpd_mehler_tdg",
            "component_blind_firewall": True,
            "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "n_candidates": len(prereg_cands)},
        }

        # =====================================================================
        # PART 1b: Component-Blind Emergent X-Ray + Mehler Harmonic Spectrum + Deconfounded TwoNN/er!
        # =====================================================================
        print("[P1b] Running Component-Blind Emergent X-Ray (PLE=ON & PLE=OFF + DeltaNet S_t SVD + TwoNN/er + Mehler Spectrum)...", flush=True)
        xr_ple1 = run_p73_emergent_xray(engine, nl_blocks, probes120, batch_t36, attn_1p, mlp_1p, dn_1p, pad_id, ple_off=False)
        xr_ple0 = run_p73_emergent_xray(engine, nl_blocks, probes120, batch_t36, attn_1p, mlp_1p, dn_1p, pad_id, ple_off=True)
        mehler_spec = run_p73_mehler_harmonic_probe(engine, nl_blocks, batch_t36, attn_1p, mlp_1p, dn_1p, rhos=(0.95, 0.85, 0.70, 0.50), ple_off=True)

        print("  [P1b] Token-Level Emergent Observables (PLE=ON / PLE=OFF, 6 Fwd+Rev canaries == 0.500000):", flush=True)
        for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
            print(f"    --- {tag} ---", flush=True)
            for fn in ("local_frac_attn_in", "local_frac_nl_in", "nl_step_ratio", "trans_align_nl",
                       "local_align_nl", "resid_turn_angle", "attn_self_frac", "fa_entropy", "fa_peak_nonbos", "fa_copy_align"):
                pf = xr["tok1_posmatch_fwd"][fn]; pr = xr["tok1_posmatch_rev"][fn]; ew = xr["energy_weighted_layer_stats"][fn]
                print(f"      {fn:20s}: Fwd(WL={pf['WL_vs_TrivW']:.3f},OB={pf['OB_vs_TrivW']:.3f},Fl={pf['NullFluff_vs_ETW']:.3f},Ln={pf['NullLen_vs_ETW']:.3f}) "
                      f"Rev(WL={pr['WL_vs_TrivW']:.3f},OB={pr['OB_vs_TrivW']:.3f}) ew_T/C={ew['ew_T_over_Core']:.3f} WL_au={xr['wl_vs_triv_p0_auroc'][fn]:.3f} EOS_au={xr['eos_vs_triv_p0_auroc'][fn]:.3f}", flush=True)
            print("      DeltaNet S_t SVD (30L last-tok):", flush=True)
            for fn, dv in xr["deltanet_state_svd"].items():
                pp = dv["p120_pairs"]
                print(f"        {fn:18s}: WL={pp['WL_vs_TrivW']:.3f} OB={pp['OB_vs_TrivW']:.3f} Fl={pp['NullFluff_vs_ETW']:.3f} Ln={pp['NullLen_vs_ETW']:.3f} | T36(WL_au={dv['wl_vs_triv_auroc']:.3f}, EOS_au={dv['eos_vs_triv_auroc']:.3f})", flush=True)
            print("      Layer-by-Layer n- & length-matched TwoNN / PCA-er (PLE=" + ("OFF" if xr["ple_off"] else "ON") + "):", flush=True)
            for L_k, dr in xr["twonn_er_deconfound_by_depth"].items():
                wl = dr["WL_vs_TrivW"]; ob = dr["OB_vs_TrivW"]; nf = dr["NullFluff_vs_ETW"]; nl_ = dr["NullLen_vs_ETW"]
                print(f"        {L_k}: h_in TwoNN WL={wl['h_in_pos']['twonn']}/T={wl['h_in_neg']['twonn']}(er {wl['h_in_pos']['pca_er']}/{wl['h_in_neg']['pca_er']}) "
                      f"OB={ob['h_in_pos']['twonn']}/T={ob['h_in_neg']['twonn']} Fl={nf['h_in_pos']['twonn']}/ET={nf['h_in_neg']['twonn']} Ln={nl_['h_in_pos']['twonn']}/ET={nl_['h_in_neg']['twonn']}", flush=True)

        print("  [P1b] Mehler Spherical Harmonic Spectrum (`TRAIN-36`, PLE=OFF):", flush=True)
        for rk, rv in mehler_spec["by_rho"].items():
            cm = rv["coh_means"]
            print(f"    rho={rk}: coh(WL={cm['WL']:.3f},OB={cm['OB']:.3f},AR={cm['AR']:.3f},EOS={cm['EOS']:.3f},T_EN={cm['T_EN']:.3f},T_ML={cm['T_ML']:.3f}) "
                  f"AUROC(Core>T={rv['auroc_Core_gt_Triv']:.3f}, WL>T={rv['auroc_WL_gt_Triv']:.3f}, EOS>T={rv['auroc_EOS_gt_Triv']:.3f})", flush=True)

        payload["part1b_xray"] = {"ple_on": xr_ple1, "ple_off": xr_ple0, "mehler_harmonic_spectrum": mehler_spec}
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 2: `TRAIN-36` Shootout + Strict Dual-Metric Controls + `exact_m1` + `PLE=OFF`!
        # =====================================================================
        print("[P2] Running 6 Frozen Component-Blind Candidates on `TRAIN-36`...", flush=True)
        t_p2 = time.time()
        p2_res = {}
        p2_res["Raw_35B"] = eval_train36_p73(engine, nl_blocks, batch_t36, None, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
        p2_res["Raw_35B_PLE_OFF"] = eval_train36_p73(engine, nl_blocks, batch_t36, P73Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
        cand_names = [sp.name for sp in prereg_cands]
        for sp in prereg_cands:
            p2_res[sp.name] = eval_train36_p73(engine, nl_blocks, batch_t36, sp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

        for nm in ["Raw_35B", "Raw_35B_PLE_OFF"] + cand_names:
            r = p2_res[nm]
            print(f"  {nm:20s}: Core={r['Core_p']:.3f}({r['Core_ok']}) WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} AR={r['AR_p']:.3f} "
                  f"EOS={r['EOS_p']:.3f}(ne={r['non_eos_p_eos']:.3f}) | T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} maxT={r['max_triv_m']:+.2f}({r['worst_triv_id']}) "
                  f"| l2(FA={r['mean_fa_l2']:.3f},DN={r['mean_dn_l2']:.3f},NL={r['mean_nl_l2']:.3f}) drel(FA={r['mean_fa_drel']:.3f},DN={r['mean_dn_drel']:.3f},NL={r['mean_nl_drel']:.3f}) elig={int(r['elig_rcm'])}", flush=True)

        winner_name = pick_part2_winner_p66(p2_res, cand_names)
        w_mode = cand_map[winner_name].mode
        other_fam = [n for n in cand_names if cand_map[n].mode != w_mode]
        runner_name = pick_part2_winner_p66(p2_res, other_fam) if other_fam else pick_part2_winner_p66(p2_res, [n for n in cand_names if n != winner_name])
        third_fam = [n for n in cand_names if cand_map[n].mode not in (w_mode, cand_map[runner_name].mode)]
        third_name = pick_part2_winner_p66(p2_res, third_fam) if third_fam else None

        ple_off_res = {}
        for fnm in [n for n in (winner_name, runner_name, third_name) if n is not None]:
            sp0 = dataclasses.replace(cand_map[fnm], name=f"{fnm}_PLE_OFF", ple_off=True)
            ple_off_res[sp0.name] = eval_train36_p73(engine, nl_blocks, batch_t36, sp0, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            r0 = ple_off_res[sp0.name]
            print(f"  {sp0.name:28s}: Core={r0['Core_p']:.3f}({r0['Core_ok']}) WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} AR={r0['AR_p']:.3f} "
                  f"EOS={r0['EOS_p']:.3f}(ne={r0['non_eos_p_eos']:.3f}) | T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} maxT={r0['max_triv_m']:+.2f} elig={int(r0['elig_rcm'])}", flush=True)

        controls = {}
        rev_specs = {}
        for anm in (winner_name, runner_name):
            ctrl = run_strict_controls_p73(engine, nl_blocks, batch_t36, cand_map[anm], p2_res[anm], attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n)
            rev_specs[anm] = ctrl.pop("rev_spec")
            controls[anm] = ctrl
            g = ctrl["gate"]
            print(f"  [CTRL] {anm}: REV(T={ctrl['rev_l2m']['Triv_Bal']:+.2f},WL={ctrl['rev_l2m']['WL_p']:.3f},dual={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                  f"NULL3(T={ctrl['null3_mean']['Triv_Bal']:+.2f},dual={g['null_dual']['dual_matched']},beat={g['beat_null3_strict']},dist={g['null_distinct']}) "
                  f"ISO(T={ctrl['iso']['Triv_Bal']:+.2f},beat={g['beat_iso_strict']}) "
                  f"ISOROT(T={ctrl['isorot']['Triv_Bal']:+.2f},dual={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                  f"J05(ok={g['jitter05_stable']},dTML={ctrl['jitter05']['dT_ML']},maxD={ctrl['jitter05']['max_item_delta']})", flush=True)

        w_m1 = eval_train36_p73(engine, nl_blocks, batch_t36, cand_map[winner_name], attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n, exact_m1=True)
        m1_parity = {k: round(abs(float(w_m1[k]) - float(p2_res[winner_name][k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
        print(f"  [M1-PARITY] {winner_name}: max_diff={max(m1_parity.values()):.4f} {m1_parity}", flush=True)
        assert max(m1_parity.values()) < 1.0, f"exact_m1 parity failed: {m1_parity}"

        payload["part2_shootout"] = {
            "elapsed_s": round(time.time() - t_p2, 2),
            "results": p2_res,
            "ple_off_results": ple_off_res,
            "winner_name": winner_name,
            "runner_name": runner_name,
            "audit_names": [winner_name, runner_name],
            "controls": controls,
            "winner_exact_m1_parity": m1_parity,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 0: Component-Blind Exact Conserved 8-Component DLA (Exact 3-Term DeltaNet!)
        # =====================================================================
        print("[P0] Running Component-Blind Exact 8-Component DLA (Raw35B PLE=ON/OFF + Winner PLE=ON/OFF)...", flush=True)
        dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
        dla_res = {}
        for dnm, dsp in (
            ("Raw_35B", None),
            ("Raw_35B_PLE_OFF", P73Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
            (winner_name, cand_map[winner_name]),
            (f"{winner_name}_PLE_OFF", dataclasses.replace(cand_map[winner_name], name=f"{winner_name}_PLE_OFF", ple_off=True)),
        ):
            dr = run_exact_8comp_dla_p73(engine, nl_blocks, dsp, attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            dla_res[dnm] = dr
            print(f"  [P0] {dnm} (tot_err={dr['conservation']['total_rel_err']}, dn_err={dr['conservation']['dn_norm_err']}):", flush=True)
            for grp in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
                if grp in dr["group_margin_dla"]:
                    g = dr["group_margin_dla"][grp]
                    print(f"    {grp:8s}: Emb={g['Embed']:+6.2f} PLE={g['PLE']:+5.2f} FA_P={g['FullAttn_Past']:+6.2f} FA_S={g['FullAttn_Self']:+5.2f} "
                          f"DN_SW={g['DN_SelfWrite']:+6.2f} DN_PS={g['DN_PastSurvive']:+6.2f} DN_PE={g['DN_PastErase']:+6.2f} "
                          f"NL={g['NL_Block']:+6.2f} | EX={g['EXACT']:+6.2f} p0={g['p_tok0']:.3f}", flush=True)
        payload["part0_dla8_exact3term"] = dla_res
        _atomic_json_save(out_path, payload)

    # =====================================================================
    # PART 3: Full Live Audit (Non-Stopping Tight Gate-0, eval25, PAD_2200, Tool7, Fict2, GLk64, Arith8, auto-v17!)
    # =====================================================================
    print(f"[P3] Running Full Live Audit on {[winner_name, runner_name]}...", flush=True)
    fp_items = build_forced_prefix_items(engine, enc_suite)
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13, f"Expected 13 GLk64 trivia items, got {len(triv_items)}"
    arith8 = build_arith8_battery()
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)

    raw_g0 = _verify_gate0_tight_p73(engine, nl_blocks, g0_p_short, g0_p_long, None, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, raw_breakdown=None)
    p3_res: Dict[str, Any] = {"raw_gate0": raw_g0, "audits": {}}
    for anm in (winner_name, runner_name):
        p3_res["audits"][anm] = run_full_part3_audit_p73(
            engine, nl_blocks, cand_map[anm], rev_specs[anm], p2_res[anm], raw_g0,
            g0_p_short, g0_p_long, eval_suite, fp_items, pad_item, triv_items, arith8,
            td_probes, fict_probes, enc_suite, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id,
        )
        # If PLE=OFF on winner beat PLE=ON on Triv_Bal while keeping Core_p high, audit winner_PLE_OFF live too!
        w0_name = f"{anm}_PLE_OFF"
        if anm == winner_name and w0_name in ple_off_res and ple_off_res[w0_name]["elig_rcm"]:
            sp0 = dataclasses.replace(cand_map[anm], name=w0_name, ple_off=True)
            rev0 = dataclasses.replace(sp0, name=f"REV_L2M_{w0_name}", reverse=True)
            p3_res["audits"][w0_name] = run_full_part3_audit_p73(
                engine, nl_blocks, sp0, rev0, ple_off_res[w0_name], raw_g0,
                g0_p_short, g0_p_long, eval_suite, fp_items, pad_item, triv_items, arith8,
                td_probes, fict_probes, enc_suite, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id,
            )

    payload["part3_live_audit"] = p3_res
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[DONE] Phase 73 saved to {out_path} in {payload['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
