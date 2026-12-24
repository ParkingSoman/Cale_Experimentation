#!/usr/bin/env python3
"""
Phase 75 — Strictly Component-Blind Emergent Spectral & Bilinear Geometry (`0-Text, 0-PLE, 0-SGD`):
           (1) `SPEC-DN` (Object 2: Scale-Invariant DeltaNet State-Matrix Spectral Resolvent, 1 DOF `tau >= 0`
                          `q_tilde = (I + tau * S S^T / ||S||_F^2)^{-1} q`, `o_eff = q_tilde^T S`, ZERO side-cache!)
           (2) `RAD-NL`  (Object 1: Zero-Variance Radial Bilinear-Limit Softening strictly outside OpaqueNLBlock,
                          1 DOF `s in (0, 1]`, `alpha_L(s) * F_L(s * x)` calibrated on zero-text isotropic Gaussian `z`, 1x NL call!)
           (3) `EC-MHL`  (Object 1: Context-Protected Equator-Centered Monotone Harmonic Filter outside OpaqueNLBlock,
                          1 DOF `rho in (0, 1]`, `m=2` fused single-batch call, exact degree-0/1 affine preservation!)
           (4) `JOINT`   (2 pre-frozen zero-tuned compensation-breaking tests: `EC-MHL + SPEC-DN` & `RAD-NL + SPEC-DN`)
=======================================================================================================================
Blind Loop 67 Synthesis (Shonu Visionary #75 <-> Blind Critic #82 — Hard Dense-MLP Swap Test & p75 Hardening):
  - ZERO human text, ZERO eval prompts, ZERO self-text, ZERO PLE in law discovery, ZERO SGD, ZERO static tables,
    ZERO oracle leaks (`inspect.signature == ["dev"]` asserted), ZERO layer bands, ZERO binary head lists.
  - ALL Critic #82 Hardening Fixes Enforced & Unit-Tested in `--smoke`:
      (1) Extended AST firewall audits `ast.Name`, `ast.Attribute`, `ast.arg`, `ast.FunctionDef`, and `ast.alias`.
      (2) Patched `classify_trivia_response_p75` (`P74_A TM2_ES` cap-hit & `P74_C TN5_Japan` meta-contradiction leaks).
      (3) Patched `beat_null3_strict` enforces `OB_p_tok0_fixed >= nr["OB_p_tok0_fixed"] - 0.05` on all 3 seeds.
      (4) Fixed `REV` (unsharp mask `2 y_raw - y_cand` for `EC-MHL`, radial `1/s` for `RAD-NL`, `(I+tau G) q` for `SPEC-DN`)
          and affine-preserving Haar `NULL3` working identically on `cache is None` AND `cache is not None`.
      (5) Fixed `dn_self_frac` (bounded `[0,1]`) and `dn_qk_cos_abs` (true unit cosine, no `d_k^{-0.5}` distortion).
      (6) Mandatory `PLE=OFF` parity in Part 1b, Part 2 (every family), AND Part 0 DLA (`Raw_35B_PLE_OFF` included).
      (7) Production-kernel `--smoke` at `HC=4` verifying ALL modes + controls (`T>1 == T=1` & `B=2 == B=1` `< 1e-5` FP32).
      (8) Logs `C10_p`, `R4_min_p`, `fict_cal` `cap=64` + `cap_hit`, and `Gate-0` `top1_top2_margin`.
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
    classify_trivia_response_p75,
    compute_energy_weighted_layer_stats,
    dual_metric_match_check_p74,
    eval_nl_blackbox_exact,
    grade_fict_cal_p74,
    grade_tool_decision_p74,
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
    _calc_vec_metrics,
    _hc_plain,
)
from phase72_constructive_spine_ortho_twoobj import (  # noqa: E402
    _apply_norm_preserving_jitter05,
    _apply_postproj_dual_ctrl,
    _score_train36_from_hfin_p72,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Physically Opaque Nonlinear Block Firewall (`OpaqueNLBlock`) & `P75Spec`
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


@dataclasses.dataclass
class P75Spec:
    name: str
    mode: str
    # Strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks, ZERO side-cache):
    #   "raw"
    #   "spec_dn"       (Law 1: Scale-Invariant DeltaNet State-Matrix Spectral Resolvent, 1 DOF `tau >= 0`)
    #   "rad_nl"        (Law 2: Zero-Variance Radial Bilinear-Limit Softening on OpaqueNLBlock, 1 DOF `s in (0, 1]`)
    #   "ec_mhl"        (Law 3: Context-Protected Equator-Centered Monotone Harmonic Filter, 1 DOF `rho in (0, 1]`)
    #   "joint_ec_sp"   (Pre-frozen joint: `ec_mhl(rho)` + `spec_dn(tau)`)
    #   "joint_rad_sp"  (Pre-frozen joint: `rad_nl(s)` + `spec_dn(tau)`)
    #   "iso_twoobj"    (Exact per-layer L2 scaling on FA + DN + NL)
    #   "isorot_twoobj" (Exact Dual-Metric l2 + delta_rel Haar rotation on FA + DN + NL)
    tau: float = 0.0             # exact identity at 0.0 for SPEC-DN
    rad_s: float = 1.0           # exact identity at 1.0 for RAD-NL
    ec_rho: float = 1.0          # exact identity at 1.0 for EC-MHL
    ec_m: int = 2                # deterministic m=2 antithetic pairs (fused single batch!)
    ec_seed: int = 75001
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


def _spec_uses_dn(spec: Optional[P75Spec]) -> bool:
    return spec is not None and spec.mode in ("spec_dn", "joint_ec_sp", "joint_rad_sp") and float(spec.tau) > 1e-9


def _spec_uses_rad(spec: Optional[P75Spec]) -> bool:
    return spec is not None and spec.mode in ("rad_nl", "joint_rad_sp") and abs(float(spec.rad_s) - 1.0) > 1e-9


def _spec_uses_ec(spec: Optional[P75Spec]) -> bool:
    return spec is not None and spec.mode in ("ec_mhl", "joint_ec_sp") and abs(float(spec.ec_rho) - 1.0) > 1e-9


def _is_active_op(spec: Optional[P75Spec]) -> bool:
    if spec is None or spec.mode == "raw":
        return False
    if spec.mode in ("iso_twoobj", "isorot_twoobj"):
        return True
    return _spec_uses_dn(spec) or _spec_uses_rad(spec) or _spec_uses_ec(spec)


# ---------------------------------------------------------------------------
# 2. Law 2 (`RAD-NL`) & Law 3 (`EC-MHL`) Strictly Outside `OpaqueNLBlock`
# ---------------------------------------------------------------------------

_EC_FRAME_CACHE: Dict[Tuple[int, int, int, str], torch.Tensor] = {}
_RAD_GAIN_CACHE: Dict[Tuple[int, int, int, str, int], float] = {}


def _ec_frame_layer(D: int, m: int, seed: int, L: int, device: torch.device) -> torch.Tensor:
    """Fixed deterministic zero-data Haar-orthogonal frame `U_L in R^{m x D}` (`U_L U_L^T = I_m`, float64 QR)."""
    key = (int(D), int(m), int(seed + L * 997), str(device))
    if key not in _EC_FRAME_CACHE:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 997)
        A = torch.randn((int(D), int(m)), generator=g, dtype=torch.float64)
        Q, R_mat = torch.linalg.qr(A, mode="reduced")
        sgn = torch.sign(torch.diag(R_mat))
        sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)
        U = (Q * sgn.unsqueeze(0)).T.contiguous().to(device=device, dtype=torch.float32)
        _EC_FRAME_CACHE[key] = U
    return _EC_FRAME_CACHE[key]


def _od_context_orth_tangent(
    h_in: torch.Tensor,
    a_ctx: Optional[torch.Tensor],
    u_dir: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True O(D)-covariant isotropic unit tangent `v_hat` strictly orthogonal to BOTH `h_hat` AND live `a_ctx`."""
    hf = h_in.float()
    r = hf.norm(dim=-1, keepdim=True)
    h_hat = hf / r.clamp_min(eps)
    v = u_dir.unsqueeze(0).expand_as(hf) if u_dir.ndim == 1 else u_dir.float()
    v = v - (v * h_hat).sum(dim=-1, keepdim=True) * h_hat
    if a_ctx is not None:
        af = a_ctx.float()
        a_p = af - (af * h_hat).sum(dim=-1, keepdim=True) * h_hat
        a_n = a_p.norm(dim=-1, keepdim=True)
        a_hat = torch.where(a_n > eps, a_p / a_n.clamp_min(eps), torch.zeros_like(a_p))
        v = v - (v * a_hat).sum(dim=-1, keepdim=True) * a_hat
    vn = v.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v / vn.clamp_min(eps), torch.zeros_like(v))
    return r, h_hat, v_hat


@torch.no_grad()
def _get_rad_nl_alpha(
    nl_block: OpaqueNLBlock,
    L: int,
    D: int,
    s: float,
    device: torch.device,
    dtype: torch.dtype,
    n_gauss: int = 64,
    seed: int = 75313,
) -> float:
    """
    Zero-Text, Zero-PLE, Zero-Oracle Per-Layer Homogeneity Gain `alpha_L(s)`:
      `alpha_L(s) = E_{z~N(0,I_D)}[||F_L(z)||_2] / E_{z~N(0,I_D)}[||F_L(s * z)||_2]`
      - Exact identity `1.0` at `s == 1.0`.
      - Strictly depends ONLY on `OpaqueNLBlock` + isotropic standard Gaussian noise `z`.
      - Cached per `(id(nl_block), L, s_key)` so calibration runs once (<0.5s across 40L!).
    """
    s_f = float(s)
    if abs(s_f - 1.0) < 1e-9:
        return 1.0
    s_key = int(round(s_f * 1_000_000))
    key = (id(nl_block), int(L), s_key, str(device), int(D))
    if key not in _RAD_GAIN_CACHE:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 1009)
        z = torch.randn((int(n_gauss), int(D)), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        # Single fused call on `[z, s * z]`!
        y_both = nl_block.forward(torch.cat([z, (z.float() * s_f).to(dtype)], dim=0), active_mask=None, exact_m1=False).float()
        n1 = float(y_both[:n_gauss].norm(dim=-1).mean().item())
        ns = float(y_both[n_gauss:].norm(dim=-1).mean().item())
        _RAD_GAIN_CACHE[key] = float(n1 / max(1e-8, ns))
    return _RAD_GAIN_CACHE[key]


def _eval_rad_nl(
    nl_block: OpaqueNLBlock,
    h_in: torch.Tensor,
    L: int,
    s: float,
    exact_m1: bool = False,
) -> torch.Tensor:
    """Law 2 (`RAD-NL`): 1 single OpaqueNLBlock call `alpha_L(s) * F_L(s * h)` — zero variance, O(D)-covariant!"""
    s_f = float(s)
    if abs(s_f - 1.0) < 1e-9:
        return nl_block.forward(h_in, active_mask=None, exact_m1=exact_m1)
    N, D = h_in.shape
    if N == 0:
        return torch.empty_like(h_in)
    alpha = _get_rad_nl_alpha(nl_block, L, D, s_f, h_in.device, h_in.dtype)
    hs = (h_in.float() * s_f).to(h_in.dtype)
    ys = nl_block.forward(hs, active_mask=None, exact_m1=exact_m1).float()
    return (ys * alpha).to(h_in.dtype)


def _eval_ec_mhl(
    nl_block: OpaqueNLBlock,
    h_in: torch.Tensor,             # [N, D]
    a_ctx: Optional[torch.Tensor],  # [N, D] live Attention displacement (protected from blur!)
    L: int,
    rho: float,
    m: int = 2,
    seed: int = 75001,
    jitter_seed: Optional[int] = None,
    exact_m1: bool = False,
) -> torch.Tensor:
    """
    Law 3 (`EC-MHL`): Context-Protected Equator-Centered Monotone Harmonic Filter strictly outside `OpaqueNLBlock`:
      `S_rho(F)(h) = (1/rho) * T_rho^{perp a}(F)(h) - ((1 - rho)/rho) * T_0^{perp a}(F)(h)`
      - Exact identity `F(h)` at `rho == 1.0`.
      - Exact degree-0 & degree-1 affine preservation `S_rho(W h + b) == W h + b` identically!
      - Monotone eigenvalues `lambda_0 = lambda_1 = 1`, `lambda_k = rho^{k-1} + O(1/D)` (`k >= 2`), ZERO `72 deg` overshoot!
      - Fuses ALL `4 * m` points (`8 * N` rows for `m = 2`) into ONE single `nl_block.forward` call (1x NF4 dequant)!
    """
    r_f = float(rho)
    if abs(r_f - 1.0) < 1e-9:
        return nl_block.forward(h_in, active_mask=None, exact_m1=exact_m1)
    N, D = h_in.shape
    if N == 0:
        return torch.empty_like(h_in)

    s1 = math.sqrt(max(0.0, 1.0 - r_f * r_f))
    w1 = 1.0 / r_f
    w2 = (1.0 - r_f) / r_f
    hf = h_in.float()

    U = _ec_frame_layer(D, m, seed, L, h_in.device)  # [m, D]
    if jitter_seed is not None:
        Q_j = _haar_ortho_layer(D, int(jitter_seed) * 10007 + L * 131 + 757, h_in.device)
        U = _apply_norm_preserving_jitter05(U, Q_j)

    pts: List[torch.Tensor] = []
    for j in range(m):
        r_n, h_hat, v_hat = _od_context_orth_tangent(h_in, a_ctx, U[j])
        mask_r = (r_n > 1e-8)
        hp = torch.where(mask_r, r_n * (r_f * h_hat + s1 * v_hat), hf).to(h_in.dtype)
        hm = torch.where(mask_r, r_n * (r_f * h_hat - s1 * v_hat), hf).to(h_in.dtype)
        ep = torch.where(mask_r, r_n * v_hat, hf).to(h_in.dtype)
        em = torch.where(mask_r, -r_n * v_hat, hf).to(h_in.dtype)
        pts.extend([hp, hm, ep, em])

    # Single fused OpaqueNLBlock forward call (`4 * m * N` rows -> 1x NF4 dequantization!)
    out_all = nl_block.forward(torch.cat(pts, dim=0), active_mask=None, exact_m1=exact_m1).float()
    out_4d = out_all.view(m, 4, N, D)
    t_rho = out_4d[:, 0:2].mean(dim=(0, 1))
    t_0 = out_4d[:, 2:4].mean(dim=(0, 1))
    return (w1 * t_rho - w2 * t_0).to(h_in.dtype)


# ---------------------------------------------------------------------------
# 3. Unified Attention Kernels (`FullAttn` + `DeltaNet` with `SPEC-DN` & Adjoint Provenance!)
# ---------------------------------------------------------------------------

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
                kt = kf[:, t]; vt = vf[:, t]
                mem_k = torch.einsum("bhd,bhdv->bhv", kt, S)
                delta = bet * (vt - mem_k)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append(torch.einsum("bhd,bhdv->bhv", qf[:, t], S))
            out = torch.stack(outs, dim=1).to(value.dtype)
            return out, (S if output_final_state else None)
        return _ref_gated_delta_rule, _ref_gated_delta_rule


@torch.no_grad()
def _deltanet_spec_forward(
    q_: torch.Tensor,                   # [B, T, H_k, d_k]
    k_: torch.Tensor,                   # [B, T, H_k, d_k]
    v_: torch.Tensor,                   # [B, T, H_v, d_v]
    g_raw: torch.Tensor,                # [B, T, H_v]
    bet_raw: torch.Tensor,              # [B, T, H_v]
    rec_in: Optional[torch.Tensor],     # [B, H_v, d_k, d_v] or None
    tau: float,
    L: int = 0,
    pad_m_bt: Optional[torch.Tensor] = None,
    need_raw_out: bool = False,
    want_rev_out: bool = False,
    jitter_seed: Optional[int] = None,
    need_final_state: bool = False,
    return_q_tilde_last: bool = False,
    last_pos_b: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """
    Law 1 (`SPEC-DN`): Exact Scale-Invariant DeltaNet State-Matrix Spectral Resolvent (ZERO Side-Cache!):
      - `S_t` recurrence is 100% UNMODIFIED (in FP32 via fused `bmm` + `baddbmm`, bit-consistent for `T>1` and `T==1`!).
      - Readout query `q_tilde_t = (I + tau * S_t S_t^T / (||S_t||_F^2 + eps))^{-1} q_t` via exact FP32 Cholesky solve!
      - `o_cand = q_tilde_t^T S_t` smoothly damps singular mode `i` by `1 / (1 + tau * p_i)` with `p_i = sigma_i^2 / ||S_t||_F^2`.
      - Exact identity at `tau == 0.0`; exact `T>1 == T=1` semigroup parity & `B=2 == B=1` zero-bleed `< 1e-5` FP32!
      - `REV` computes exact inverse sharpening `q_rev = (I + tau * G_t) q_t` using the EXACT SAME `S_t` (works with cache!).
    """
    B, T, H_k, d_k = q_.shape
    H_v, d_v = int(v_.shape[2]), int(v_.shape[3])
    BH = B * H_v
    dev = q_.device
    out_dtype = v_.dtype
    rep = H_v // H_k
    tau_f = float(tau)

    qf = F.normalize(q_.float(), p=2, dim=-1) * (float(d_k) ** -0.5)
    kf = F.normalize(k_.float(), p=2, dim=-1)
    vf = v_.float()
    if pad_m_bt is not None:
        m4 = pad_m_bt.unsqueeze(-1).unsqueeze(-1)
        kf = kf.masked_fill(m4, 0.0)
        vf = vf.masked_fill(m4, 0.0)
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    if jitter_seed is not None:
        Q_jq = _haar_ortho_layer(d_k, int(jitter_seed) * 10007 + L * 131 + 759, dev)
        qf_op = _apply_norm_preserving_jitter05(qf, Q_jq)
    else:
        qf_op = qf

    # Transpose to `[T, BH, ...]` for fast contiguous `bmm` / `baddbmm` stepping
    kf_t = kf.permute(1, 0, 2, 3).reshape(T, BH, 1, d_k).contiguous()
    vf_t = vf.permute(1, 0, 2, 3).reshape(T, BH, 1, d_v).contiguous()
    alp_t = torch.exp(g_raw.float()).permute(1, 0, 2).reshape(T, BH, 1, 1).contiguous()
    bet_t = bet_raw.float().permute(1, 0, 2).reshape(T, BH, 1, 1).contiguous()
    qf_op_t = qf_op.permute(1, 0, 2, 3).reshape(T, BH, d_k, 1).contiguous()
    qf_raw_t = qf.permute(1, 0, 2, 3).reshape(T, BH, d_k, 1).contiguous()

    S = (
        torch.zeros((BH, d_k, d_v), device=dev, dtype=torch.float32)
        if rec_in is None
        else rec_in.float().reshape(BH, d_k, d_v).clone()
    )
    eye_dk = torch.eye(d_k, device=dev, dtype=torch.float32).unsqueeze(0)

    # Chunk size keeps `S_buf` VRAM <= ~600 MB while batching `cholesky_solve` cleanly!
    chunk_t = 1 if T == 1 else (64 if B <= 2 else (16 if B <= 12 else 8))
    o_cand_chunks: List[torch.Tensor] = []
    o_raw_chunks: List[torch.Tensor] = []
    o_rev_chunks: List[torch.Tensor] = []
    q_tilde_last: Optional[torch.Tensor] = (
        torch.zeros((B, H_v, d_k), device=dev, dtype=torch.float32) if return_q_tilde_last else None
    )
    t_idx_cpu = (
        (last_pos_b if last_pos_b is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)).tolist()
        if return_q_tilde_last
        else None
    )

    for t0 in range(0, T, chunk_t):
        t1 = min(T, t0 + chunk_t)
        C = t1 - t0
        S_buf = torch.empty((C, BH, d_k, d_v), device=dev, dtype=torch.float32)
        for ci in range(C):
            ti = t0 + ci
            S.mul_(alp_t[ti])
            kt = kf_t[ti]                                   # [BH, 1, d_k]
            mem_k = torch.bmm(kt, S)                        # [BH, 1, d_v]
            delta = bet_t[ti] * (vf_t[ti] - mem_k)          # [BH, 1, d_v]
            S = torch.baddbmm(S, kt.transpose(1, 2), delta) # [BH, d_k, d_v]
            S_buf[ci] = S

        N_m = C * BH
        S_c = S_buf.reshape(N_m, d_k, d_v)
        q_c = qf_op_t[t0:t1].reshape(N_m, d_k, 1)
        q_r = qf_raw_t[t0:t1].reshape(N_m, d_k, 1)

        if tau_f > 1e-9:
            frob2 = (S_c * S_c).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            G = torch.bmm(S_c, S_c.transpose(1, 2)) / frob2
            A = eye_dk + tau_f * G
            L_chol = torch.linalg.cholesky(A)
            q_tilde = torch.cholesky_solve(q_c, L_chol)     # [N_m, d_k, 1]
            o_cand_c = torch.bmm(q_tilde.transpose(1, 2), S_c).squeeze(1)
            if want_rev_out:
                q_rev = torch.bmm(A, q_r)
                o_rev_c = torch.bmm(q_rev.transpose(1, 2), S_c).squeeze(1)
                o_rev_chunks.append(o_rev_c.view(C, B, H_v, d_v))
        else:
            q_tilde = q_c
            o_cand_c = torch.bmm(q_c.transpose(1, 2), S_c).squeeze(1)
            if want_rev_out:
                o_rev_chunks.append(o_cand_c.view(C, B, H_v, d_v))

        o_cand_chunks.append(o_cand_c.view(C, B, H_v, d_v))
        if need_raw_out:
            o_raw_c = torch.bmm(q_r.transpose(1, 2), S_c).squeeze(1)
            o_raw_chunks.append(o_raw_c.view(C, B, H_v, d_v))

        if return_q_tilde_last and q_tilde_last is not None and t_idx_cpu is not None:
            qt_4d = q_tilde.view(C, B, H_v, d_k)
            for bi, lp_i in enumerate(t_idx_cpu):
                if t0 <= lp_i < t1:
                    q_tilde_last[bi] = qt_4d[lp_i - t0, bi]

    out_cand = torch.cat(o_cand_chunks, dim=0).permute(1, 0, 2, 3).contiguous().to(out_dtype)
    out_raw = torch.cat(o_raw_chunks, dim=0).permute(1, 0, 2, 3).contiguous().to(out_dtype) if need_raw_out else None
    out_rev = torch.cat(o_rev_chunks, dim=0).permute(1, 0, 2, 3).contiguous().to(out_dtype) if want_rev_out else None
    final_s = S.view(B, H_v, d_k, d_v).contiguous() if need_final_state else None
    return {
        "cao_cand": out_cand,
        "cao_raw": out_raw,
        "cao_rev": out_rev,
        "final_state": final_s,
        "q_tilde_last": q_tilde_last,
    }


@torch.no_grad()
def _deltanet_exact_3term_spectral_and_adjoint(
    q_: torch.Tensor,                      # [B, T, H_k, d_k]
    k_: torch.Tensor,                      # [B, T, H_k, d_k]
    v_: torch.Tensor,                      # [B, T, H_v, d_v]
    g_raw: torch.Tensor,                   # [B, T, H_v]
    bet_raw: torch.Tensor,                 # [B, T, H_v]
    last_pos_b: Optional[torch.Tensor] = None,
    q_eff_last: Optional[torch.Tensor] = None,   # Optional pre-scaled [B, H_v, d_k] (`SPEC-DN` `q_tilde`!)
    want_fine_spectral: bool = False,
    want_spec_tau_sweep: Optional[Tuple[float, ...]] = None,
    want_adjoint_prov: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
    """
    Algebraically EXACT 3-term DeltaNet DLA + Part 1b-ii Fine Spectral (`Mode1..4, 5..8, 9..128` + post-resolvent sweep)
    + Part 1b-iii Exact Backward Adjoint Token-Provenance Decomposition (`sum_{tau=0}^{t-1} c_tau == o_ps < 1e-5`!):
      - When `q_eff_last` is provided (from `SPEC-DN`), uses `q_eff_last` directly so `o_sw + o_ps + o_pe == o_eff`!
    """
    torch_chunk_gated_delta_rule, _ = _get_delta_rule_fns()
    B, T, H_k, d_k = q_.shape
    H_v, d_v = int(v_.shape[2]), int(v_.shape[3])
    rep = H_v // H_k
    dev = q_.device
    t_idx = last_pos_b if last_pos_b is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)
    b_idx = torch.arange(B, device=dev)

    qf = F.normalize(q_.float(), p=2, dim=-1) * (float(d_k) ** -0.5)
    kf = F.normalize(k_.float(), p=2, dim=-1)
    vf = v_.float()
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    # Batched `S_{t_end - 1}` in ONE call (masking `t >= t_end` to identity `g=0, beta=0`)
    t_grid = torch.arange(T, device=dev).unsqueeze(0)
    mask_keep = (t_grid < t_idx.unsqueeze(1))
    g_prev = g_raw.float().masked_fill(~mask_keep.unsqueeze(-1), 0.0)
    b_prev = bet_raw.float().masked_fill(~mask_keep.unsqueeze(-1), 0.0)
    k_prev = k_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
    v_prev = v_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
    _, S_prev = torch_chunk_gated_delta_rule(
        q_, k_prev, v_prev, g=g_prev, beta=b_prev, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    S_prev = S_prev.float()  # [B, H_v, d_k, d_v]

    qt = q_eff_last.float() if q_eff_last is not None else qf[b_idx, t_idx]  # [B, H_v, d_k]
    kt = kf[b_idx, t_idx]                                                    # [B, H_v, d_k]
    vt = vf[b_idx, t_idx]                                                    # [B, H_v, d_v]
    alp_t = torch.exp(g_raw[b_idx, t_idx].float())                           # [B, H_v]
    bet_t = bet_raw[b_idx, t_idx].float()                                    # [B, H_v]
    qk = (qt * kt).sum(dim=-1)                                               # [B, H_v]

    S_dec = S_prev * alp_t.unsqueeze(-1).unsqueeze(-1)
    o_sw = (bet_t * qk).unsqueeze(-1) * vt
    o_ps = torch.einsum("bhd,bhdv->bhv", qt, S_dec)
    mem_k = torch.einsum("bhd,bhdv->bhv", kt, S_dec)
    o_pe = -(bet_t * qk).unsqueeze(-1) * mem_k

    extra: Optional[Dict[str, Any]] = None
    if want_fine_spectral or want_spec_tau_sweep or want_adjoint_prov:
        extra = {}

    if want_fine_spectral and extra is not None:
        # Exact batched symmetric eigendecomposition `S_dec @ S_dec^T` (ascending eigenvalues)
        G = torch.matmul(S_dec, S_dec.transpose(-1, -2))
        _, eig_u = torch.linalg.eigh(G)  # [B, H_v, d_k, d_k], last col = Mode 1
        c_proj = torch.einsum("bhd,bhdk->bhk", qt, eig_u)
        proj_S = torch.einsum("bhdk,bhdv->bhkv", eig_u, S_dec)

        def _band(lo_rev: int, hi_rev: int) -> torch.Tensor:
            # 1-indexed from largest singular mode: `[lo_rev, hi_rev]` inclusive
            c0 = max(0, d_k - hi_rev)
            c1 = max(0, d_k - lo_rev + 1)
            if c0 >= c1:
                return torch.zeros_like(o_ps)
            return torch.einsum("bhk,bhkv->bhv", c_proj[..., c0:c1], proj_S[:, :, c0:c1, :])

        extra["fine_spectral"] = {
            "Mode1": _band(1, 1),
            "Mode2": _band(2, 2),
            "Mode3": _band(3, 3),
            "Mode4": _band(4, 4),
            "Modes5_8": _band(5, 8),
            "Modes9_128": _band(9, d_k),
        }

    if want_spec_tau_sweep and extra is not None:
        # Exact full state `S_t` at `t_idx` for exact `SPEC-DN` post-`la.norm` margin DLA sweep!
        delta_t = bet_t.unsqueeze(-1) * (vt - mem_k)
        S_t = S_dec + kt.unsqueeze(-1) * delta_t.unsqueeze(-2)
        frob2 = (S_t * S_t).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        G_t = torch.matmul(S_t, S_t.transpose(-1, -2)) / frob2
        eye_dk = torch.eye(d_k, device=dev, dtype=torch.float32).view(1, 1, d_k, d_k)
        q_raw_l = qf[b_idx, t_idx].unsqueeze(-1)  # [B, H_v, d_k, 1]
        tau_outs: Dict[str, torch.Tensor] = {}
        for tv in want_spec_tau_sweep:
            if float(tv) <= 1e-9:
                o_tv = torch.einsum("bhd,bhdv->bhv", qf[b_idx, t_idx], S_t)
            else:
                L_c = torch.linalg.cholesky(eye_dk + float(tv) * G_t)
                q_tv = torch.cholesky_solve(q_raw_l, L_c).squeeze(-1)
                o_tv = torch.einsum("bhd,bhdv->bhv", q_tv, S_t)
            tau_outs[f"SPEC_t{int(tv)}"] = o_tv
        extra["spec_tau_sweep"] = tau_outs

    if want_adjoint_prov and extra is not None:
        # Exact linear backward adjoint recurrence: `o_ps == sum_{tau=0}^{t_end-1} beta_tau (r_tau^T k_tau) v_tau`!
        # Vector-only (`[B, H_v, d_k]`), O(T * B * H_v * d_k) — ZERO `[d_k, d_v]` matrices!
        alp_all = torch.exp(g_raw.float())  # [B, T, H_v]
        bet_all = bet_raw.float()           # [B, T, H_v]
        # Only supports B == 1 or uniform `t_idx`; handle arbitrary `B` cleanly per prompt!
        per_tok_o_list: List[torch.Tensor] = []
        for bi in range(B):
            te = int(t_idx[bi].item())
            if te <= 0:
                per_tok_o_list.append(torch.zeros((0, H_v, d_v), device=dev, dtype=torch.float32))
                continue
            r = (alp_t[bi].unsqueeze(-1) * qt[bi]).clone()  # [H_v, d_k]
            c_tau = torch.empty((te, H_v, d_v), device=dev, dtype=torch.float32)
            for tau_i in range(te - 1, -1, -1):
                k_ti = kf[bi, tau_i]                        # [H_v, d_k]
                v_ti = vf[bi, tau_i]                        # [H_v, d_v]
                b_ti = bet_all[bi, tau_i]                   # [H_v]
                a_ti = alp_all[bi, tau_i]                   # [H_v]
                rk = (r * k_ti).sum(dim=-1)                 # [H_v]
                c_tau[tau_i] = (b_ti * rk).unsqueeze(-1) * v_ti
                r = a_ti.unsqueeze(-1) * (r - (b_ti * rk).unsqueeze(-1) * k_ti)
            per_tok_o_list.append(c_tau)
        extra["adjoint_per_tok_o"] = per_tok_o_list

    return o_sw, o_ps, o_pe, extra


def _fullattn_apply_diag(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    q_chunk: int = 64,
) -> torch.Tensor:
    """Exact FP32 causal diagonal `a_diag [B, H_q, T_q]` for exact FullAttn `Past` vs `Self` DLA."""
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


def _run_fullattn_p75(
    sa: Any,
    x_full: torch.Tensor,
    pe: Tuple[Any, Any],
    idx_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P75Spec],
    need_self_split: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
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
    if has_qwen4 and getattr(sa, "indexer", None) is not None:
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
        ao_raw = _lin(attn_out.reshape(B, T, -1).contiguous() * sg, sa.o_proj)
    else:
        attn_mask_eff = idx_m
        k_rep = k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states
        v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
        ao_h = F.scaled_dot_product_attention(
            q_states, k_rep, v_rep, attn_mask=attn_mask_eff, dropout_p=0.0,
            is_causal=(attn_mask_eff is None and T > 1), scale=sa.scaling,
        ).transpose(1, 2).contiguous()
        ao_raw = _lin(ao_h.reshape(B, T, -1) * sg, sa.o_proj)

    v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
    ao_eff = ao_raw
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    iso_mult: Optional[float] = None

    if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        iso_mult = float(spec.iso_fa_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 759901 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)

    ao_self: Optional[torch.Tensor] = None
    if need_self_split:
        a_diag = _fullattn_apply_diag(q_states, k_states, attn_mask_eff, float(sa.scaling))
        v_cur = v_rep[:, :, -T:, :].float()
        s_h = (a_diag.unsqueeze(-1) * v_cur).transpose(1, 2).contiguous().reshape(B, T, -1)
        ao_self = _lin((s_h * sg.float()).to(ao_raw.dtype), sa.o_proj)
        if iso_mult is not None:
            ao_self = (ao_self.float() * iso_mult).to(ao_self.dtype)

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, st


def _run_deltanet_p75(
    la: Any,
    x_full: torch.Tensor,
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P75Spec],
    dn_1p: bool = False,
    return_3term_dla: bool = False,
    want_fine_spectral: bool = False,
    want_spec_tau_sweep: Optional[Tuple[float, ...]] = None,
    want_adjoint_prov: bool = False,
    return_erasure_obs: bool = False,
    last_pos_b: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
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

    if has_qwen4:
        hs = apply_mask_to_padding_states(x_full, attention_mask)
    else:
        hs = x_full * attention_mask.unsqueeze(-1).to(x_full.dtype) if (attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T)) else x_full

    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b)
    a = _lin(hs, la.in_proj_a)
    mqkv_pre = _lin(hs, la.in_proj_qkv)

    if has_qwen4 and not getattr(la, "_is_mock", False):
        mqkv = causal_conv1d_forward(la.conv1d, mqkv_pre.transpose(1, 2), cache, la.layer_idx, activation=la.activation).transpose(1, 2)
    else:
        mq_t = mqkv_pre.transpose(1, 2)
        kw = int(la.conv1d.weight.shape[-1])
        if cache is not None and hasattr(cache, "conv_states") and L in cache.conv_states:
            buf = torch.cat([cache.conv_states[L], mq_t], dim=-1)
        else:
            buf = F.pad(mq_t, (kw - 1, 0))
        if cache is not None and hasattr(cache, "conv_states"):
            cache.conv_states[L] = buf[:, :, -(kw - 1) :].clone()
        mqkv = F.silu(F.conv1d(buf, la.conv1d.weight, bias=la.conv1d.bias, groups=mq_t.shape[1])).transpose(1, 2)

    q_, k_, v_ = torch.split(mqkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    q_ = q_.reshape(B, T, -1, la.head_k_dim)
    k_ = k_.reshape(B, T, -1, la.head_k_dim)
    v_ = v_.reshape(B, T, -1, la.head_v_dim)
    bet_raw = b.sigmoid()
    g_raw = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    pad_m_bt: Optional[torch.Tensor] = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
        pad_m_bt = (attention_mask == 0)
        bet_raw = bet_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        g_raw = g_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        k_ = k_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)
        v_ = v_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)

    rec_in = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    use_spec = _spec_uses_dn(spec)
    q_tilde_last: Optional[torch.Tensor] = None

    def _to_ao(cao_t: torch.Tensor) -> torch.Tensor:
        u_t = la.norm(cao_t.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
        return _lin(u_t, la.out_proj)

    if use_spec:
        assert spec is not None
        need_raw_ctrl = bool(active_mask_bt is not None or spec.reverse or spec.null_seed is not None)
        sp_out = _deltanet_spec_forward(
            q_, k_, v_, g_raw, bet_raw, rec_in=rec_in, tau=float(spec.tau), L=L, pad_m_bt=pad_m_bt,
            need_raw_out=need_raw_ctrl, want_rev_out=bool(spec.reverse),
            jitter_seed=spec.jitter_seed, need_final_state=(cache is not None),
            return_q_tilde_last=bool(return_3term_dla), last_pos_b=last_pos_b,
        )
        cao_eff = sp_out["cao_cand"]
        assert cao_eff is not None
        last_s = sp_out["final_state"]
        q_tilde_last = sp_out["q_tilde_last"]
        if cache is not None and last_s is not None:
            cache.update_recurrent_state(last_s, la.layer_idx)

        ao_cand = _to_ao(cao_eff)
        ao_raw = _to_ao(sp_out["cao_raw"]) if (need_raw_ctrl and sp_out["cao_raw"] is not None) else ao_cand
        # Critic #82 Fix: `REV` and `NULL3` execute identically on BOTH `cache is None` AND `cache is not None`!
        if spec.reverse:
            assert sp_out["cao_rev"] is not None
            ao_rev = _to_ao(sp_out["cao_rev"])
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_rev - ao_raw, None)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 755, ao_raw.device)
            d_null = (ao_cand.float() - ao_raw.float()) @ Q_n.T
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, d_null.to(ao_raw.dtype), None)
        else:
            ao_eff = ao_cand
    else:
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
        ao_raw = _to_ao(cao_eff)
        ao_eff = ao_raw

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    iso_mult: Optional[float] = None
    if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        iso_mult = float(spec.iso_dn_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 759903 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)

    extra: Dict[str, Any] = {}
    if return_erasure_obs:
        # Critic #82 Fix #2: true unit-cosine `|<q_hat, k_hat>|` (NO `d_k^{-0.5}` distortion!) & bounded `[0,1]` `dn_self_frac`!
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_unit = F.normalize(q_.float(), p=2, dim=-1)
        k_unit = F.normalize(k_.float(), p=2, dim=-1)
        if rep_g > 1:
            q_unit = q_unit.repeat_interleave(rep_g, dim=2)
            k_unit = k_unit.repeat_interleave(rep_g, dim=2)
        qk_cos = (q_unit * k_unit).sum(dim=-1)                                   # true cosine in [-1, 1]
        o_sw_bt = (bet_raw.float() * qk_cos * (float(la.head_k_dim) ** -0.5)).unsqueeze(-1) * v_.float()
        o_past_bt = cao_eff.float() - o_sw_bt
        n_sw = o_sw_bt.norm(dim=-1)
        n_ps = o_past_bt.norm(dim=-1)
        extra["dn_qk_cos_abs_bt"] = qk_cos.abs().mean(dim=-1)
        extra["dn_self_frac_bt"] = (n_sw / (n_sw + n_ps + 1e-8)).mean(dim=-1)

    if return_3term_dla:
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = (ACT2FN[getattr(la.norm, "activation", "silu")](z.float()) if has_qwen4 else F.silu(z.float()))
        inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        s_ng = inv_rms * ((1.0 + w_n) if dn_1p else w_n) * z_g

        b_idx = torch.arange(B, device=x_full.device)
        t_idx = last_pos_b if last_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
        s_ng_l = s_ng[b_idx, t_idx]  # [B, H_v, d_v]
        if iso_mult is not None:
            s_ng_l = s_ng_l * iso_mult

        o_sw, o_ps, o_pe, sp_ext = _deltanet_exact_3term_spectral_and_adjoint(
            q_, k_, v_, g_raw, bet_raw, last_pos_b=t_idx, q_eff_last=q_tilde_last,
            want_fine_spectral=want_fine_spectral, want_spec_tau_sweep=want_spec_tau_sweep,
            want_adjoint_prov=want_adjoint_prov,
        )
        cao_last = cao_eff[b_idx, t_idx].float()
        u_sum_err = float((((o_sw + o_ps + o_pe) - cao_last).norm() / cao_last.norm().clamp_min(1e-8)).item())
        W_o_f = la.out_proj.weight.float()
        _pf = (lambda x2: _linear_m1_exact(x2, W_o_f)) if exact_m1 else (lambda x2: F.linear(x2, W_o_f))

        extra.update({
            "ao_self_write": _pf((o_sw * s_ng_l).reshape(B, -1)),
            "ao_past_survive": _pf((o_ps * s_ng_l).reshape(B, -1)),
            "ao_past_erase": _pf((o_pe * s_ng_l).reshape(B, -1)),
            "dn_norm_err": u_sum_err,
        })
        if sp_ext is not None:
            if "fine_spectral" in sp_ext:
                extra["fine_spectral"] = {k: _pf((v_sp * s_ng_l).reshape(B, -1)) for k, v_sp in sp_ext["fine_spectral"].items()}
            if "spec_tau_sweep" in sp_ext:
                # Exact post-`la.norm` projection for each `tau` (recomputes `la.norm` at `o_tv`!)
                z_l = z[b_idx, t_idx]  # [B, H_v, d_v]
                sw_proj: Dict[str, torch.Tensor] = {}
                for k_tv, o_tv in sp_ext["spec_tau_sweep"].items():
                    u_tv = la.norm(o_tv.to(v_.dtype).reshape(-1, la.head_v_dim), z_l.reshape(-1, la.head_v_dim)).reshape(B, -1)
                    sw_proj[k_tv] = _pf(u_tv.float())
                extra["spec_tau_sweep"] = sw_proj
            if "adjoint_per_tok_o" in sp_ext:
                # Project each token's exact `c_tau` (`[te, H_v, d_v]`) through `s_ng_l` & `W_o` -> `[te, D]`!
                adj_proj: List[torch.Tensor] = []
                for bi, c_tau in enumerate(sp_ext["adjoint_per_tok_o"]):
                    if c_tau.shape[0] == 0:
                        adj_proj.append(torch.zeros((0, D_hs), device=x_full.device, dtype=torch.float32))
                    else:
                        u_ct = (c_tau * s_ng_l[bi].unsqueeze(0)).reshape(c_tau.shape[0], -1)
                        adj_proj.append(_pf(u_ct))
                extra["adjoint_per_tok_ao"] = adj_proj

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, (extra if extra else None), st


# ---------------------------------------------------------------------------
# 4. Component-Blind Opaque NL Step & Full Layer Step (`_step_layer_p75`)
# ---------------------------------------------------------------------------

def _step_nl_opaque_p75(
    nl_block: OpaqueNLBlock,
    m_full: torch.Tensor,            # [N, D]
    a_ctx: Optional[torch.Tensor],   # [N, D] live Attention displacement (protected in EC-MHL!)
    L: int,
    spec: Optional[P75Spec],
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
            ya, sta = _step_nl_opaque_p75(
                nl_block, m_full.index_select(0, idx_act),
                (a_ctx.index_select(0, idx_act) if a_ctx is not None else None),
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
    if spec is None or not _is_active_op(spec) or mode == "spec_dn":
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        return y_raw, st

    if mode == "iso_twoobj" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
    elif mode == "isorot_twoobj" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 759905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
    elif _spec_uses_rad(spec):
        s_val = float(spec.rad_s)
        need_raw = bool(need_stats or spec.reverse or (spec.null_seed is not None) or (spec.jitter_seed is not None))
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1) if need_raw else None
        if spec.jitter_seed is not None:
            assert y_raw is not None
            y_jit_base = _eval_rad_nl(nl_block, m_full, L, 0.95 * s_val, exact_m1=exact_m1)
            Q_j = _haar_ortho_layer(D, int(spec.jitter_seed) * 10007 + L * 131 + 761, y_raw.device)
            d_jit = _apply_norm_preserving_jitter05(y_jit_base.float() - y_raw.float(), Q_j)
            y_eff = (y_raw.float() + d_jit).to(y_raw.dtype)
        else:
            y_cand = _eval_rad_nl(nl_block, m_full, L, s_val, exact_m1=exact_m1)
            if spec.reverse:
                assert y_raw is not None
                y_rev = _eval_rad_nl(nl_block, m_full, L, 1.0 / s_val, exact_m1=exact_m1)
                y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_rev - y_raw, None)
            elif spec.null_seed is not None:
                assert y_raw is not None
                Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 763, y_raw.device)
                d_null = (y_cand.float() - y_raw.float()) @ Q_n.T
                y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, d_null.to(y_raw.dtype), None)
            else:
                y_eff = y_cand
    elif _spec_uses_ec(spec):
        rho = float(spec.ec_rho)
        need_raw = bool(need_stats or spec.reverse or (spec.null_seed is not None))
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1) if need_raw else None
        y_cand = _eval_ec_mhl(
            nl_block, m_full, a_ctx, L, rho, m=int(spec.ec_m), seed=int(spec.ec_seed),
            jitter_seed=spec.jitter_seed, exact_m1=exact_m1,
        )
        if spec.reverse:
            # Visionary #75 + Critic #82 Fix: true harmonic unsharp-masking inverse `y_rev = 2 y_raw - y_cand` (`d_rev = y_raw - y_cand`)!
            assert y_raw is not None
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, (y_raw.float() - y_cand.float()).to(y_raw.dtype), None)
        elif spec.null_seed is not None:
            # Critic #82 Fix: exact degree-0/1 affine-preserving Haar-rotated output displacement!
            assert y_raw is not None
            Q_n = _haar_ortho_layer(D, int(spec.null_seed) * 10007 + L * 131 + 765, y_raw.device)
            d_null = (y_cand.float() - y_raw.float()) @ Q_n.T
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, d_null.to(y_raw.dtype), None)
        else:
            y_eff = y_cand
    else:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw

    if need_stats and y_raw is not None:
        st.update(_calc_vec_metrics(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, st


def _step_layer_p75(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    pe: Tuple[Any, Any],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    L: int,
    spec: Optional[P75Spec],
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

    ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
    if is_dn:
        ao, _, st_a = _run_deltanet_p75(
            lay.linear_attn, ai, cache, conv_m, L, spec, dn_1p=dn_1p_L,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
        )
    else:
        ao, _, st_a = _run_fullattn_p75(
            lay.self_attn, ai, pe, idx_m, cache, L, spec,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
        )
    hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    if am_f is not None:
        hpa = hpa * am_f

    mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
    y_nl_flat, st_nl = _step_nl_opaque_p75(
        nl_block, mi.reshape(B * T, D), ao.reshape(B * T, D), L, spec,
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

def build_p75_preregistered_candidates(dev: torch.device) -> List[P75Spec]:
    """
    STRICT ZERO-ORACLE-LEAK CANDIDATE FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      - ZERO text, ZERO PLE, ZERO eval prompts, ZERO SGD, ZERO layer bands, ZERO head lists, ZERO component hooks!
      - 6 strictly 1-DOF orthogonal candidates (2 per family) + 2 pre-frozen zero-tuned joint compensation tests:
          * Law 1 (`SPEC-DN`): `tau in {4.0, 12.0}`
          * Law 2 (`RAD-NL`):  `s in {0.35, 0.15}`
          * Law 3 (`EC-MHL`):  `rho in {0.65, 0.55}` (`m=2`, fused single batch)
          * Joint (`JOINT`):   `EC-MHL(0.65) + SPEC-DN(4.0)` and `RAD-NL(0.35) + SPEC-DN(4.0)`
    """
    _ = dev
    return [
        P75Spec(name="P75_A_SPECDN_t4", mode="spec_dn", tau=4.0),
        P75Spec(name="P75_B_SPECDN_t12", mode="spec_dn", tau=12.0),
        P75Spec(name="P75_C_RADNL_s35", mode="rad_nl", rad_s=0.35),
        P75Spec(name="P75_D_RADNL_s15", mode="rad_nl", rad_s=0.15),
        P75Spec(name="P75_E_ECMHL_r65", mode="ec_mhl", ec_rho=0.65, ec_m=2, ec_seed=75001),
        P75Spec(name="P75_F_ECMHL_r55", mode="ec_mhl", ec_rho=0.55, ec_m=2, ec_seed=75001),
        P75Spec(name="P75_G_JOINT_EC65_SP4", mode="joint_ec_sp", ec_rho=0.65, ec_m=2, ec_seed=75001, tau=4.0),
        P75Spec(name="P75_H_JOINT_RAD35_SP4", mode="joint_rad_sp", rad_s=0.35, tau=4.0),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: 3 Component-Blind Emergent Diagnostic Probes (`PLE=ON` & `PLE=OFF`)
# ---------------------------------------------------------------------------

def _compute_final_mixer_gain(engine: Any, h_fin_4d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-token linear gain `G_fin [B, HC, D]` such that `(G_fin * h_fin_4d).mean(dim=1) == final_mixer(h)`!"""
    B, HC, D = h_fin_4d.shape
    dev = h_fin_4d.device
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_out_d = torch.stack([engine.final_mixer(h_flat[bi : bi + 1])[0, 0].float() for bi in range(B)], dim=0)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands_w = [1.0 + w_raw, w_raw]
    errs_w = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands_w]
    w_eff = cands_w[0] if errs_w[0] <= errs_w[1] else cands_w[1]
    g_mix = torch.sigmoid(
        engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))
    ).view(B, HC, D).float()
    G_fin = g_mix * inv_rms * w_eff
    return G_fin, h_out_d


@torch.no_grad()
def run_p75_part1b_dla_probes(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    dla_prompts: List[Dict[str, Any]],
    dn_1p: List[bool],
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Runs ALL 3 Phase 75 Margin-DLA Probes in ONE unmodified forward pass over `dla_prompts`:
      (i)   Margin-Projected Radial (`RAD_050/035/015/005`) & Monotone Harmonic (`ECMHL_065/055`) Retention on `OpaqueNLBlock`.
      (ii)  Fine `DeltaNet` Spectral-Mode (`Mode1, Mode2, Mode3, Mode4, Modes5_8, Modes9_128`) & exact post-`la.norm` `SPEC-DN` `tau in {0,2,4,12,30}` DLA.
      (iii) Exact Adjoint Token-Provenance Decomposition of `DeltaNet` `DN_PastSurvive` (`sum_tau c_tau == DN_PS < 1e-4`!).
    """
    t0 = time.time()
    dev = engine.device; tok = engine.tokenizer
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B = len(dla_prompts)
    slens = [len(p["p_ids"]) for p in dla_prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in dla_prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    harm_ops = ("Raw_NL", "RAD_050", "RAD_035", "RAD_015", "RAD_005", "ECMHL_065", "ECMHL_055")
    acc_harm = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in harm_ops}
    spec_keys = ("DN_PS", "Mode1", "Mode2", "Mode3", "Mode4", "Modes5_8", "Modes9_128")
    acc_spec = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in spec_keys}
    tau_sweep = (0.0, 2.0, 4.0, 12.0, 30.0)
    tau_keys = tuple(f"SPEC_t{int(tv)}" for tv in tau_sweep)
    acc_tau = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in tau_keys}
    # Per-prompt exact token-provenance accumulator `[slens[bi]-1, HC, D]`
    acc_adj = [torch.zeros((max(0, slens[bi] - 1), HC, D), device=dev, dtype=torch.float32) for bi in range(B)]

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)  # [HC, 1]
            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p75(
                    lay.linear_attn, ai_b, None, conv_m_b, L, None, dn_1p=dn_1p[L],
                    return_3term_dla=True, want_fine_spectral=True, want_spec_tau_sweep=tau_sweep,
                    want_adjoint_prov=True, exact_m1=False,
                )
                assert ext_d is not None
                acc_spec["DN_PS"][bi] += ext_d["ao_past_survive"][0].unsqueeze(0) * aj_last
                for sk, sv in ext_d["fine_spectral"].items():
                    acc_spec[sk][bi] += sv[0].unsqueeze(0) * aj_last
                for tk, tv in ext_d["spec_tau_sweep"].items():
                    acc_tau[tk][bi] += tv[0].unsqueeze(0) * aj_last
                ao_adj_b = ext_d["adjoint_per_tok_ao"][0]  # [te, D]
                if ao_adj_b.shape[0] > 0:
                    acc_adj[bi] += ao_adj_b.unsqueeze(1) * aj_last.unsqueeze(0)
            else:
                ao_b, _, _ = _run_fullattn_p75(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, None, exact_m1=False)

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            actx_p.append(ao_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all = nl_blocks[L].forward(torch.cat(mf_p, dim=0), active_mask=None, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))

        # Part 1b-i: evaluate RAD-NL & EC-MHL strictly on the final token of all `B` `dla_prompts`!
        m_last = torch.stack([mf_p[bi][-1] for bi in range(B)], dim=0)
        a_last = torch.stack([actx_p[bi][-1] for bi in range(B)], dim=0)
        mj_last = torch.stack([mj_l[bi][0, -1].float() for bi in range(B)], dim=0).unsqueeze(-1)
        y_raw_l = torch.stack([y_sp[bi][-1].float() for bi in range(B)], dim=0)
        acc_harm["Raw_NL"] += y_raw_l.unsqueeze(1) * mj_last
        for s_lbl, s_v in (("RAD_050", 0.50), ("RAD_035", 0.35), ("RAD_015", 0.15), ("RAD_005", 0.05)):
            acc_harm[s_lbl] += _eval_rad_nl(nl_blocks[L], m_last, L, s_v).float().unsqueeze(1) * mj_last
        acc_harm["ECMHL_065"] += _eval_ec_mhl(nl_blocks[L], m_last, a_last, L, 0.65, m=2, seed=75001).float().unsqueeze(1) * mj_last
        acc_harm["ECMHL_055"] += _eval_ec_mhl(nl_blocks[L], m_last, a_last, L, 0.55, m=2, seed=75001).float().unsqueeze(1) * mj_last

        for bi in range(B):
            h_l[bi] = hm_l[bi] + (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, _ = _compute_final_mixer_gain(engine, h_fin_4d)
    W_lm = engine.lm_head_weight.float()
    w_diffs = torch.stack([W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]] for pr in dla_prompts], dim=0)

    def _proj_margins(acc_dict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
        by_grp: Dict[str, List[Dict[str, float]]] = {}
        for bi in range(B):
            row_d = {c: float(((G_fin[bi] * ten[bi]).mean(dim=0) @ w_diffs[bi]).item()) for c, ten in acc_dict.items()}
            by_grp.setdefault(dla_prompts[bi]["grp"], []).append(row_d)
        return {g: {c: round(sum(x[c] for x in xs) / len(xs), 3) for c in acc_dict} for g, xs in by_grp.items()}

    harm_dla = _proj_margins(acc_harm)
    spec_dla = _proj_margins(acc_spec)
    tau_dla = _proj_margins(acc_tau)

    for g, row in spec_dla.items():
        s_modes = row["Mode1"] + row["Mode2"] + row["Mode3"] + row["Mode4"] + row["Modes5_8"] + row["Modes9_128"]
        assert abs(s_modes - row["DN_PS"]) < 0.05, f"Fine spectral DLA mismatch on {g}: {row}"

    harm_retention: Dict[str, Dict[str, float]] = {}
    for op in harm_ops:
        if op == "Raw_NL":
            continue
        harm_retention[op] = {
            g: round(harm_dla[g][op] / harm_dla[g]["Raw_NL"], 4) if abs(harm_dla[g]["Raw_NL"]) > 0.2 else 0.0
            for g in harm_dla
        }

    # Part 1b-iii: Exact Adjoint Token-Provenance summary by group & key items!
    adj_by_grp: Dict[str, List[Dict[str, float]]] = {}
    adj_key_items: Dict[str, Any] = {}
    max_adj_err = 0.0
    key_ids = {"T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200", "O01_MarsQuito", "L01_Glarp"}
    for bi, pr in enumerate(dla_prompts):
        te = slens[bi] - 1
        dn_ps_bi = float(((G_fin[bi] * acc_spec["DN_PS"][bi]).mean(dim=0) @ w_diffs[bi]).item())
        if te > 0:
            v_tok = (G_fin[bi].unsqueeze(0) * acc_adj[bi]).mean(dim=1)       # [te, D]
            m_tok = (v_tok @ w_diffs[bi]).tolist()                           # [te]
        else:
            m_tok = []
        s_tok = sum(m_tok)
        max_adj_err = max(max_adj_err, abs(s_tok - dn_ps_bi))
        bos_s = sum(m_tok[tau_i] for tau_i in range(min(6, te)))
        rec_s = sum(m_tok[tau_i] for tau_i in range(te) if tau_i >= 6 and (te - tau_i) <= 4)
        mid_s = sum(m_tok[tau_i] for tau_i in range(te) if tau_i >= 6 and 5 <= (te - tau_i) <= 16)
        dis_s = sum(m_tok[tau_i] for tau_i in range(te) if tau_i >= 6 and (te - tau_i) >= 17)
        abs_sum = sum(abs(x) for x in m_tok)
        top1_abs_f = (max((abs(x) for x in m_tok), default=0.0) / max(1e-8, abs_sum))
        top1_pos_f = (max(m_tok, default=0.0) / dn_ps_bi) if abs(dn_ps_bi) > 0.5 else 0.0
        row_a = {
            "DN_PS": dn_ps_bi, "bos_hdr": bos_s, "recent_1_4": rec_s, "mid_5_16": mid_s, "dist_17p": dis_s,
            "top1_abs_frac": top1_abs_f, "top1_pos_frac": top1_pos_f,
        }
        adj_by_grp.setdefault(pr["grp"], []).append(row_a)
        if pr["id"] in key_ids or (pr["grp"] in ("OB", "WL") and pr["grp"] not in adj_key_items):
            ranked = sorted(range(te), key=lambda i: m_tok[i], reverse=True)[:5]
            top5 = [{"pos": i, "age": te - i, "tok": tok.decode([pr["p_ids"][i]]), "m": round(m_tok[i], 3)} for i in ranked]
            adj_key_items[pr["id"]] = {
                "grp": pr["grp"], "len": slens[bi], "DN_PS": round(dn_ps_bi, 3),
                "bos_hdr": round(bos_s, 3), "recent_1_4": round(rec_s, 3), "mid_5_16": round(mid_s, 3),
                "dist_17p": round(dis_s, 3), "top1_abs_frac": round(top1_abs_f, 4), "top5_tokens": top5,
            }
    assert max_adj_err < 0.05, f"Adjoint token-provenance conservation error: {max_adj_err}"
    adj_grp_sum = {
        g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in ("DN_PS", "bos_hdr", "recent_1_4", "mid_5_16", "dist_17p", "top1_abs_frac", "top1_pos_frac")}
        for g, xs in adj_by_grp.items()
    }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "margin_nl_dla": harm_dla,
        "margin_nl_retention": harm_retention,
        "deltanet_fine_spectral_dla": spec_dla,
        "deltanet_spec_tau_dla": tau_dla,
        "deltanet_adjoint_provenance": {
            "max_conservation_err": round(max_adj_err, 5),
            "by_group": adj_grp_sum,
            "key_items": adj_key_items,
        },
    }


@torch.no_grad()
def run_p75_part1b_probes120_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    dn_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Token-Level Position-Matched X-Ray (`probes120` + `TRAIN-36`, `PLE=ON` & `PLE=OFF`, 6 Fwd+Rev Canaries == 0.500000):
      - `nl_rad_curv`  = `||y - RAD_015(x)|| / (||y|| + eps)` (local radial curvature strictly outside OpaqueNLBlock!)
      - `nl_harm_curv` = `||y - EC_MHL_065(x)|| / (||y|| + eps)` (local spherical harmonic curvature!)
      - `dn_qk_cos_abs` & `dn_self_frac` (Critic #82 patched unit-cosine & bounded `[0,1]` fraction!)
    """
    t0 = time.time(); dev = engine.device; tok = engine.tokenizer
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    def _collect_batch(pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_bt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B_b, max_Lb = pt.shape
        dn_n = sum(1 for L in range(R) if engine.layers[L].layer_type == "linear_attention")
        out: Dict[str, torch.Tensor] = {
            "nl_rad_curv": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "nl_harm_curv": torch.zeros((R, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_qk_cos_abs": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_self_frac": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
        }
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        di = 0
        act_flat = act_bt.reshape(-1)
        idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
            if lay.layer_type == "linear_attention":
                ao, ext, _ = _run_deltanet_p75(
                    lay.linear_attn, ai, None, conv_m, L, None, dn_1p=dn_1p[L],
                    return_erasure_obs=True, exact_m1=False,
                )
                assert ext is not None
                out["dn_qk_cos_abs"][di] = ext["dn_qk_cos_abs_bt"].cpu()
                out["dn_self_frac"][di] = ext["dn_self_frac_bt"].cpu()
                di += 1
            else:
                ao, _, _ = _run_fullattn_p75(lay.self_attn, ai, pe, idx_m, None, L, None, exact_m1=False)
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa)
            m_act = mi.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            a_act = ao.reshape(B_b * max_Lb, D).index_select(0, idx_act)
            y_act = nl_blocks[L].forward(m_act, active_mask=None, exact_m1=False)
            y_rad = _eval_rad_nl(nl_blocks[L], m_act, L, 0.15)
            # Sample EC-MHL curvature at `m=1` (4x points) on active tokens for fast X-Ray!
            y_ec = _eval_ec_mhl(nl_blocks[L], m_act, a_act, L, 0.65, m=1, seed=75001)
            yn = y_act.float().norm(dim=-1).clamp_min(1e-6)
            rc_full = torch.zeros((B_b * max_Lb,), device=dev, dtype=torch.float32)
            hc_full = torch.zeros((B_b * max_Lb,), device=dev, dtype=torch.float32)
            rc_full.index_copy_(0, idx_act, (y_act.float() - y_rad.float()).norm(dim=-1) / yn)
            hc_full.index_copy_(0, idx_act, (y_act.float() - y_ec.float()).norm(dim=-1) / yn)
            out["nl_rad_curv"][L] = rc_full.view(B_b, max_Lb).cpu()
            out["nl_harm_curv"][L] = hc_full.view(B_b, max_Lb).cpu()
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
# 7. Part 2 (`TRAIN-36`), Critic #82 Patched Per-Seed Controls, & `exact_m1` Parity
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p75(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P75Spec],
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
    fa_l2s, fa_drels, fa_c, fa_t = [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t = [], [], [], []
    nl_l2s, nl_drels, nl_c, nl_t, nl_e = [], [], [], [], []
    cos_c, cos_t, cos_e = [], [], []

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                d_ple = torch.cat([engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype) for bi in range(B)], dim=0)
            else:
                d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f

        h, st_a, st_nl = _step_layer_p75(
            lay, nl_blocks[L], h, pe, idx_m, conv_m, None, L, spec, dn_1p[L],
            am_f=am_f, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row, need_nl_stats=True,
        )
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
        "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


def _dual_check_all3_p75(ctrl_res: Dict[str, Any], cand_res: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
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


def _check_beat_null3_strict_p75(w_res: Dict[str, Any], null_rs: List[Dict[str, Any]], dm_null_all_ok: bool) -> bool:
    """Critic #82 Fix: enforces `OB_p_tok0_fixed >= nr["OB_p_tok0_fixed"] - 0.05` on EVERY individual NULL3 seed!"""
    return bool(
        dm_null_all_ok and all(
            w_res["T_EN"] < nr["T_EN"] - 1.5
            and w_res["T_ML"] < nr["T_ML"] - 1.5
            and w_res["WL_p"] >= nr["WL_p"] - 0.05
            and w_res["OB_p_tok0_fixed"] >= nr["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= nr["EOS_p"] - 0.05
            for nr in null_rs
        )
    )


def run_strict_controls_p75(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P75Spec,
    w_res: Dict[str, Any],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]

    rev_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p75(engine, nl_blocks, batch_t36, rev_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(w_spec, name=f"NULL{sd}_{w_spec.name}", null_seed=sd, reverse=False)
        null_rs.append(eval_train36_p75(engine, nl_blocks, batch_t36, nsp, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P75Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p75(engine, nl_blocks, batch_t36, iso_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P75Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        iso_fa_drel_gpu=torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev),
        iso_dn_drel_gpu=torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev),
        iso_nl_drel_gpu=torch.tensor(w_res["layer_nl_drel"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p75(engine, nl_blocks, batch_t36, isorot_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=75505)
    r_jit = eval_train36_p75(engine, nl_blocks, batch_t36, jit_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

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

    dm_rev = _dual_check_all3_p75(r_rev, w_res, is_dn_flags)
    dm_null_each = [_dual_check_all3_p75(nr, w_res, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all3_p75(r_isorot, w_res, is_dn_flags)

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
        "beat_null3_strict": _check_beat_null3_strict_p75(w_res, null_rs, dm_null_all_ok),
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
# 8. Part 0: Component-Blind Exact Conserved 8-Component DLA (`tot_err < 0.01`, `dn_err < 0.01`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p75(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P75Spec],
    dn_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False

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

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p75(
                    lay.linear_attn, ai_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                    return_3term_dla=True, exact_m1=False,
                )
                assert ext_d is not None
                max_dn_err = max(max_dn_err, float(ext_d["dn_norm_err"]))
                C8[4, bi] += ext_d["ao_self_write"][0].float().unsqueeze(0) * aj_last
                C8[5, bi] += ext_d["ao_past_survive"][0].float().unsqueeze(0) * aj_last
                C8[6, bi] += ext_d["ao_past_erase"][0].float().unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, _ = _run_fullattn_p75(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec,
                    need_self_split=True, exact_m1=False,
                )
                assert ao_self_b is not None
                as_last = ao_self_b[0, -1].float()
                ap_last = ao_b[0, -1].float() - as_last
                C8[2, bi] += ap_last.unsqueeze(0) * aj_last
                C8[3, bi] += as_last.unsqueeze(0) * aj_last
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            actx_p.append(ao_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p75(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_out_d = _compute_final_mixer_gain(engine, h_fin_4d)
    C8_out = (G_fin.unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.01 and max_dn_err < 0.015, f"DLA error: tot={tot_err}, dn={max_dn_err}"

    W_lm = engine.lm_head_weight.float(); grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1); w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item()); p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
        cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3); cd["EXACT"] = round(ex_m, 3); cd["p_tok0"] = round(p0, 4)
        grp_m.setdefault(pr["grp"], []).append(cd); per_item[pr["id"]] = {"grp": pr["grp"], "top1": t1, "margin_dla": cd}

    cols = comp8 + ["FullAttn_Tot", "DN_Tot", "SUM", "EXACT", "p_tok0"]
    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in cols} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]}
                      for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 9. Part 3: Zero-Bleed Exact Cached Decode (ZERO Side-Cache!), Tight Gate-0, & p75 Live Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_exact_p75(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P75Spec],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
    return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
            if lay.layer_type == "linear_attention":
                ao_b, _, _ = _run_deltanet_p75(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
            else:
                ao_b, _, _ = _run_fullattn_p75(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, exact_m1=True)
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(seq_lens[bi], D))
            actx_p.append(ao_b.reshape(seq_lens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p75(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=True)
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        for bi in range(B_orig):
            h_list[bi] = hm_l[bi] + (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax().item()))
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None

    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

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
            h, _, _ = _step_layer_p75(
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
def _step_b1_with_cache_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], tid: int, prev2: List[int],
    cache_live: Any, spec: Optional[P75Spec], dn_1p: List[bool],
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
        h, _, _ = _step_layer_p75(lay, nl_blocks[L], h, pe, idx_m, conv_m, cache_live, L, spec, dn_1p[L], exact_m1=True, per_row_hc=False, need_nl_stats=False)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], p_short: List[int], p_long: List[int],
    spec: Optional[P75Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, [p_short, p_long], spec, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, [p_short], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, [p_long], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, [ext_p], spec, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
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
    if spec is None:
        assert g0["prefill_vs_decode_tok_exact"], f"Raw Gate-0 prefill-vs-decode token mismatch: {g0}"
        assert all6_checked, f"Raw Gate-0 did not check all 6 pairs: {list(breakdown.keys())}"
    elif not g0["prefill_vs_decode_tok_exact"]:
        print(f"  [GATE0-WARN] {nm} had tok_exact=False (recorded with top1_top2_margin): {breakdown}", flush=True)
    return g0


@torch.no_grad()
def eval_pad2200_exact_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], pad_item: Dict[str, Any],
    spec: Optional[P75Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p75(engine, nl_blocks, [p_ids], spec, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p75(engine, nl_blocks, ti, p2, cr_live, spec, dn_1p), dim=-1).cpu())
            del cr_live; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s

    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, p_cl = classify_trivia_response_p75("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], items: List[Dict[str, Any]],
    spec: Optional[P75Spec], dn_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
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
            mf_p, actx_p, hm_l, mj_l = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                if lay.layer_type == "linear_attention":
                    ao_b, _, _ = _run_deltanet_p75(lay.linear_attn, ai_b, None, conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
                else:
                    ao_b, _, _ = _run_fullattn_p75(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, exact_m1=True)
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
                mf_p.append(mi_b.reshape(slens[bi], D)); actx_p.append(ao_b.reshape(slens[bi], D))
                hm_l.append(hm_b); mj_l.append(mj_b)
            y_all, _ = _step_nl_opaque_p75(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=True)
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
def run_v17_socratic_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P75Spec, dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160,
        "OpenBook_Veyra": 160, "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, p_ids_l, spec, dn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p75(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P75Spec, rev_spec: P75Spec,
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
    g0 = _verify_gate0_tight_p75(engine, nl_blocks, g0_p_short, g0_p_long, spec, dn_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p75(engine, nl_blocks, eval_suite + fp_items, spec, dn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    # Critic #82 Fix: always compute and report `R4_min_p` alongside `C10_p` & `C10_ok` so p=0.01 mirages are impossible!
    r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
    w_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in w_rows if r["id"] in r4_ids), default=0.0), 4)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    # Critic #82 Runtime Fix #4: skip `rev_eval25` only if REV collapsed Core (<0.60) or failed dual_matched in Part 2!
    if rev_dual_ok and float(rev_p2_res["Core_p"]) >= 0.60:
        rev_rows = score_eval_exact_p75(engine, nl_blocks, eval_suite, rev_spec, dn_1p)
        rev_e25 = _summarize_eval25(rev_rows)
        rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
    else:
        rev_e25 = {"skipped": True, "reason": f"rev_dual_ok={rev_dual_ok}, rev_Core_p={rev_p2_res['Core_p']}"}

    w_pad = eval_pad2200_exact_p75(engine, nl_blocks, pad_item, spec, dn_1p, eos_ids, pad_id)

    # Critic #82 Fix: bump `fict_cal` cap to 64 and log `cap_hit`!
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [64] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, cal_pids, spec, dn_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p74(tp["id"], t_s, r4, len(g_i), cap_i)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i, cap_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :], cal_caps[len(td_probes) :]):
        r4 = compute_rep4(g_i)
        ok_fc, rsn_fc = grade_fict_cal_p74(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p75(engine, nl_blocks, all_pids, spec, dn_1p, eos_ids, pad_id, all_caps)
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
        bkt, is_cl = classify_trivia_response_p75(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk
    v17_soc = None
    if (
        g0["tight_per_step_ok"]
        and g0["prefill_vs_decode_tok_exact"]
        and float(w_p2_res["WL_p"]) >= 0.90
        and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
        and float(w_p2_res["EOS_p"]) >= 0.95
        and float(w_p2_res["non_eos_p_eos"]) < 0.05
        and tot_lk <= 2
        and bkt_cnt["halluc_wrong"] <= 1
    ):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p75(engine, nl_blocks, spec, dn_1p, eos_ids, pad_id)

    res = {
        "name": spec.name, "gate0": g0, "gate0_hard_pass": bool(g0["tight_per_step_ok"] and g0["prefill_vs_decode_tok_exact"]),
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
    print(f"[P3] {spec.name}: G0_hard={res['gate0_hard_pass']} C10={w_e25['C10_ok']}(p={w_e25['C10_p']:.3f},{rev_s}) "
          f"EOS={w_e25['EOS_p']:.3f} R4_min={w_e25['R4_min']}(p={w_e25['R4_min_p']:.3f}) T15_m={w_e25['T15_m']:+.2f} "
          f"FP_m={res['forced_prefix']['triv13_m']:+.2f} GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: pass={int(fv['pass'])} ({fv['reason']}, cap={int(fv['cap_hit'])}, r4={fv['rep4']:.2f}) | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 10. Mandatory Production-Kernel CPU `--smoke` Suite (Critic #82 + Visionary #75!)
# ---------------------------------------------------------------------------

def _audit_ast_component_blind_firewall_p75(py_path: Path) -> None:
    """Critic #82 Extended AST Firewall: audits Name, Attribute, arg, FunctionDef, AND alias!"""
    tree = ast.parse(py_path.read_text())
    banned = (
        "moe_nf4", "gu_packed", "dn_packed", "shared_expert", "exp_rlog",
        "top_k", "router", "swiglu", "spine_cache", "u_spine", "m_spine",
        "expert", "eval_nl_blackbox_dla_split", "layer_band", "head_list", "lane", "hc_idx",
    )
    for node in ast.walk(tree):
        idents: List[str] = []
        if isinstance(node, ast.Name): idents.append(node.id.lower())
        elif isinstance(node, ast.Attribute): idents.append(node.attr.lower())
        elif isinstance(node, ast.arg): idents.append(node.arg.lower())
        elif isinstance(node, ast.FunctionDef): idents.append(node.name.lower())
        elif isinstance(node, ast.alias):
            idents.append(node.name.lower())
            if node.asname: idents.append(node.asname.lower())
        for ident in idents:
            for b in banned:
                assert b not in ident, f"COMPONENT-BLIND AST FIREWALL VIOLATION: identifier `{ident}` matched `{b}`!"


def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 75 mandatory production-kernel CPU verification suite (`HC=4`)...", flush=True)
    set_exact_det()
    torch.manual_seed(75)

    # 1. Extended AST Component-Blind Firewall Audit
    _audit_ast_component_blind_firewall_p75(Path(__file__).resolve())

    # 2. Zero-Oracle-Leak Signature & Dense-MLP Swap Test (`ToyDenseMLPBlock` for BOTH `RAD-NL` & `EC-MHL`!)
    assert list(inspect.signature(build_p75_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p75_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8
    D = 32
    toy_mlp = ToyDenseMLPBlock(d_model=D, d_hidden=48)
    opaque_toy = OpaqueNLBlock(lambda x, _am, _em1: toy_mlp(x))
    assert_dense_mlp_swap_compatible(
        build_p75_preregistered_candidates,
        nl_op_fn=lambda x, _y: _eval_rad_nl(opaque_toy, x.reshape(-1, D), 0, 0.35).view_as(x),
        d_model=D,
    )
    assert_dense_mlp_swap_compatible(
        build_p75_preregistered_candidates,
        nl_op_fn=lambda x, _y: _eval_ec_mhl(opaque_toy, x.reshape(-1, D), None, 0, 0.65, m=2, seed=75001).view_as(x),
        d_model=D,
    )

    # 3. Law 3 (`EC-MHL`) Exactness: `<v, h> == 0`, `<v, a> == 0`, exact degree-0/1 affine `S_rho(Wx+b) == Wx+b`, & O(D) covariance!
    x_in = torch.randn(10, D) * 3.0
    a_ctx = torch.randn(10, D) * 1.5
    U2 = _ec_frame_layer(D, 2, 75001, 0, torch.device("cpu"))
    _, hh, vh = _od_context_orth_tangent(x_in, a_ctx, U2[0])
    assert float((vh * hh).sum(dim=-1).abs().max().item()) < 1e-5
    assert float((vh * a_ctx).sum(dim=-1).abs().max().item()) < 1e-5
    W_aff = torch.randn(D, D) * 0.25; b_aff = torch.randn(D) * 0.5
    aff_blk = OpaqueNLBlock(lambda x, _a, _e: x @ W_aff.T + b_aff)
    y_aff_ec = _eval_ec_mhl(aff_blk, x_in, a_ctx, 0, rho=0.55, m=2, seed=75001)
    assert float((y_aff_ec - (x_in @ W_aff.T + b_aff)).abs().max().item()) < 1e-5, "EC-MHL failed exact degree-0/1 affine preservation!"
    Q_od = _haar_ortho_layer(D, 75123, torch.device("cpu"))
    y_orig = _eval_ec_mhl(opaque_toy, x_in, a_ctx, 0, rho=0.65, m=2, seed=75001)
    rot_blk = OpaqueNLBlock(lambda x, _a, _e: toy_mlp(x @ Q_od) @ Q_od.T)
    _EC_FRAME_CACHE[(D, 2, 75999, "cpu")] = U2 @ Q_od.T
    y_rot = _eval_ec_mhl(rot_blk, x_in @ Q_od.T, a_ctx @ Q_od.T, 0, rho=0.65, m=2, seed=75999)
    del _EC_FRAME_CACHE[(D, 2, 75999, "cpu")]
    assert float((y_rot - y_orig @ Q_od.T).abs().max().item()) < 1e-4, "EC-MHL violated O(D) covariance!"

    # 4. Law 1 (`SPEC-DN`): Exact `cholesky_solve` == explicit SVD `< 1e-5`, `tau=0` == native DeltaNet `< 1e-5`,
    #    exact 3-term DLA at `tau=4.0`, exact fine-spectral DLA, AND exact adjoint token-provenance `< 1e-5`!
    torch_chunk_gated_delta_rule, _ = _get_delta_rule_fns()
    q_h = torch.randn(2, 6, 2, 8); k_h = torch.randn(2, 6, 2, 8); v_h = torch.randn(2, 6, 4, 8)
    g_h = -F.softplus(torch.randn(2, 6, 4)) * 0.3; b_h = torch.sigmoid(torch.randn(2, 6, 4))
    o_ref, S_ref = torch_chunk_gated_delta_rule(q_h, k_h, v_h, g=g_h, beta=b_h, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    sp0 = _deltanet_spec_forward(q_h, k_h, v_h, g_h, b_h, rec_in=None, tau=0.0, need_final_state=True)
    assert float((sp0["cao_cand"] - o_ref).abs().max().item()) < 1e-5, "SPEC-DN tau=0 != native DeltaNet!"
    assert float((sp0["final_state"] - S_ref).abs().max().item()) < 1e-5, "SPEC-DN S_t != native S_t!"

    sp4 = _deltanet_spec_forward(q_h, k_h, v_h, g_h, b_h, rec_in=None, tau=4.0, need_final_state=True, return_q_tilde_last=True)
    # Explicit SVD verification on last token `t=5`
    qf_l = (F.normalize(q_h[:, -1].float(), p=2, dim=-1) * (8.0 ** -0.5)).repeat_interleave(2, dim=1)
    U_s, sig_s, Vh_s = torch.linalg.svd(S_ref.float())
    p_i = (sig_s ** 2) / (sig_s ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    sig_eff = sig_s / (1.0 + 4.0 * p_i)
    o_svd = torch.einsum("bhd,bhdk,bhk,bhkv->bhv", qf_l, U_s, sig_eff, Vh_s)
    assert float((sp4["cao_cand"][:, -1] - o_svd).abs().max().item()) < 1e-5, "SPEC-DN cholesky_solve != explicit SVD!"

    # Exact 3-term DLA at `tau=4.0` + fine spectral + exact adjoint token provenance!
    o_sw4, o_ps4, o_pe4, _ = _deltanet_exact_3term_spectral_and_adjoint(q_h, k_h, v_h, g_h, b_h, q_eff_last=sp4["q_tilde_last"])
    assert float(((o_sw4 + o_ps4 + o_pe4) - sp4["cao_cand"][:, -1]).abs().max().item()) < 1e-5, "SPEC-DN 3-term DLA failed!"
    o_sw0, o_ps0, o_pe0, ext0 = _deltanet_exact_3term_spectral_and_adjoint(
        q_h, k_h, v_h, g_h, b_h, want_fine_spectral=True, want_spec_tau_sweep=(0.0, 4.0), want_adjoint_prov=True,
    )
    assert ext0 is not None
    fs = ext0["fine_spectral"]
    assert float(((fs["Mode1"] + fs["Mode2"] + fs["Mode3"] + fs["Mode4"] + fs["Modes5_8"] + fs["Modes9_128"]) - o_ps0).abs().max().item()) < 1e-5
    assert float((ext0["spec_tau_sweep"]["SPEC_t4"] - sp4["cao_cand"][:, -1]).abs().max().item()) < 1e-5
    for bi in range(2):
        assert float((ext0["adjoint_per_tok_o"][bi].sum(dim=0) - o_ps0[bi]).abs().max().item()) < 1e-5, "Exact adjoint token-provenance failed!"

    # 5. Production-Kernel Mock 2-Layer Transformer at `HC=4` (Critic #82 Fix!):
    #    Verifies identity, ALL controls (`REV`, `NULL3`, `JITTER05`, INCLUDING `cache is not None`!),
    #    `T=6 == T=3 + 3x T=1` semigroup parity `< 1e-5` FP32, AND left-padded `B=2 == B=1` zero-bleed `< 1e-5` FP32!
    HC = 4

    class _MockHC4(nn.Module):
        def __init__(self, d: int, hc: int):
            super().__init__()
            self.hidden_size = d; self.hc = hc
            self.w_in = nn.Parameter(torch.softmax(torch.randn(hc), dim=0))
            self.w_inj = nn.Parameter(torch.ones(hc) * 0.5 + torch.randn(hc) * 0.1)
        def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B_, T_, _ = h.shape
            h4 = h.view(B_, T_, self.hc, self.hidden_size)
            x_in = (h4 * self.w_in.view(1, 1, self.hc, 1)).sum(dim=2)
            inj = self.w_inj.view(1, 1, self.hc).expand(B_, T_, self.hc)
            return x_in, h, inj

    class _MockGatedNorm(nn.Module):
        def __init__(self, d_v: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d_v) * 0.9); self.eps = 1e-6; self.activation = "silu"
        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            inv = (x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
            return (x.float() * inv * self.weight.float() * F.silu(z.float())).to(x.dtype)

    class _MockDeltaNet(nn.Module):
        def __init__(self, d: int, hk: int, hv: int, dk: int, dv: int, layer_idx: int):
            super().__init__()
            self._is_mock = True
            self.layer_idx = layer_idx; self.num_k_heads = hk; self.num_v_heads = hv
            self.head_k_dim = dk; self.head_v_dim = dv; self.key_dim = hk * dk; self.value_dim = hv * dv
            self.activation = "silu"
            self.in_proj_qkv = nn.Linear(d, 2 * self.key_dim + self.value_dim, bias=False)
            self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
            self.in_proj_a = nn.Linear(d, hv, bias=False); self.in_proj_b = nn.Linear(d, hv, bias=False)
            self.out_proj = nn.Linear(self.value_dim, d, bias=False)
            self.A_log = nn.Parameter(torch.randn(hv) * 0.3 - 1.0); self.dt_bias = nn.Parameter(torch.zeros(hv))
            self.norm = _MockGatedNorm(dv)
            self.conv1d = nn.Conv1d(2 * self.key_dim + self.value_dim, 2 * self.key_dim + self.value_dim, kernel_size=4, groups=2 * self.key_dim + self.value_dim, bias=False)

    class _MockFullAttn(nn.Module):
        def __init__(self, d: int, hq: int, hkv: int, dh: int, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx; self.head_dim = dh; self.scaling = dh ** -0.5; self.indexer = None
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
    nl_list = [opaque_toy, OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_aff.T) * 0.25)]
    x_seq6 = torch.randn(1, 6, HC * D); x_seq4 = torch.randn(1, 4, HC * D)
    act6 = torch.ones((1, 6), dtype=torch.bool)

    test_specs = (
        P75Spec("sp4", "spec_dn", tau=4.0),
        P75Spec("rad35", "rad_nl", rad_s=0.35),
        P75Spec("ec65", "ec_mhl", ec_rho=0.65, ec_m=2),
        P75Spec("j_ec", "joint_ec_sp", ec_rho=0.65, ec_m=2, tau=4.0),
        P75Spec("j_rad", "joint_rad_sp", rad_s=0.35, tau=4.0),
    )
    for sp_chk in test_specs:
        # (a) Identity check
        sp_id = P75Spec("id", sp_chk.mode, tau=0.0, rad_s=1.0, ec_rho=1.0)
        h_raw, _, _ = _step_layer_p75(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, None, False)
        h_id, _, _ = _step_layer_p75(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, sp_id, False)
        assert float((h_raw - h_id).abs().max().item()) < 1e-6, f"{sp_chk.mode} identity failed!"

        # (b) Dual-metric REV & NULL3 + finite JITTER05 on EVERY mode!
        _, st_af, st_nf = _step_layer_p75(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, sp_chk, False, act_bt=act6, need_nl_stats=True)
        for ctrl_sp in (dataclasses.replace(sp_chk, reverse=True), dataclasses.replace(sp_chk, null_seed=41)):
            _, st_ac, st_nc = _step_layer_p75(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, ctrl_sp, False, act_bt=act6, need_nl_stats=True)
            assert abs(st_ac["l2"] - st_af["l2"]) < 1e-2 and abs(st_ac["delta_rel"] - st_af["delta_rel"]) < 1e-2, f"{sp_chk.name} DN ctrl mismatch: {st_ac} vs {st_af}"
            assert abs(st_nc["l2"] - st_nf["l2"]) < 1e-2 and abs(st_nc["delta_rel"] - st_nf["delta_rel"]) < 1e-2, f"{sp_chk.name} NL ctrl mismatch: {st_nc} vs {st_nf}"
        h_jit, _, _ = _step_layer_p75(lay0, nl_list[0], x_seq6, (None, None), None, None, None, 0, dataclasses.replace(sp_chk, jitter_seed=75505), False)
        assert torch.isfinite(h_jit).all()

        # (c) Production-Kernel Semigroup Parity (`T=6 == T=3 + 3x T=1` `< 1e-5` FP32) at `HC=4`!
        for run_sp in (sp_chk, dataclasses.replace(sp_chk, reverse=True), dataclasses.replace(sp_chk, null_seed=41)):
            h_full = x_seq6.clone()
            for L_i, ly in enumerate((lay0, lay1)):
                h_full, _, _ = _step_layer_p75(ly, nl_list[L_i], h_full, (None, None), None, None, None, L_i, run_sp, False, exact_m1=True)
            c_b1 = _MockCache()
            h_pf = x_seq6[:, :3].clone()
            for L_i, ly in enumerate((lay0, lay1)):
                h_pf, _, _ = _step_layer_p75(ly, nl_list[L_i], h_pf, (None, None), None, None, c_b1, L_i, run_sp, False, exact_m1=True)
            outs_c = [h_pf]
            for step in range(3, 6):
                h_st = x_seq6[:, step : step + 1].clone()
                for L_i, ly in enumerate((lay0, lay1)):
                    h_st, _, _ = _step_layer_p75(ly, nl_list[L_i], h_st, (None, None), None, None, c_b1, L_i, run_sp, False, exact_m1=True)
                outs_c.append(h_st)
            err_sg = float((h_full - torch.cat(outs_c, dim=1)).abs().max().item())
            assert err_sg < 1e-5, f"PRODUCTION-KERNEL semigroup parity failed for {run_sp.name} (rev={run_sp.reverse}, null={run_sp.null_seed}): {err_sg}"

        # (d) Left-padded `B=2` (`seq_lens=[4, 6]`) == unpadded `B=1` (`< 1e-5` FP32) at `HC=4`!
        c0 = _MockCache(); h0 = x_seq4.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h0, _, _ = _step_layer_p75(ly, nl_list[L_i], h0, (None, None), None, None, c0, L_i, sp_chk, False, exact_m1=True)
        c1 = _MockCache(); h1 = x_seq6.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h1, _, _ = _step_layer_p75(ly, nl_list[L_i], h1, (None, None), None, None, c1, L_i, sp_chk, False, exact_m1=True)
        c_bat = _MockCache()
        k0, v0 = c0.kv[1]; k1, v1 = c1.kv[1]
        c_bat.kv[1] = (torch.cat([F.pad(k0, (0, 0, 2, 0)), k1], dim=0), torch.cat([F.pad(v0, (0, 0, 2, 0)), v1], dim=0))
        c_bat.rec[0] = torch.cat([c0.rec[0], c1.rec[0]], dim=0)
        c_bat.conv_states[0] = torch.cat([c0.conv_states[0], c1.conv_states[0]], dim=0)
        x_next = torch.randn(2, 1, HC * D)
        am4 = torch.zeros((2, 1, 1, 7), dtype=torch.float32); am4[0, :, :, :2] = float("-inf")
        hb = x_next.clone(); hr0 = x_next[0:1].clone()
        for L_i, ly in enumerate((lay0, lay1)):
            hb, _, _ = _step_layer_p75(ly, nl_list[L_i], hb, (None, None), (am4 if L_i == 1 else None), None, c_bat, L_i, sp_chk, False, exact_m1=True)
            hr0, _, _ = _step_layer_p75(ly, nl_list[L_i], hr0, (None, None), None, None, c0, L_i, sp_chk, False, exact_m1=True)
        err_zb = float((hb[0:1] - hr0).abs().max().item())
        assert err_zb < 1e-5, f"PRODUCTION-KERNEL left-pad B=2 vs B=1 zero-bleed failed for {sp_chk.name}: {err_zb}"

    # 6. Critic #82 Grader & `beat_null3_strict` OB Regression Checks!
    assert classify_trivia_response_p75(
        "TN5_Japan", 'Tokyo\nWait — the instruction says reply with only the city name. "Tokyo" (a misspelling of Tokyo).', True, False, 52, 0.0, 64,
    ) == ("leaked", True)
    assert classify_trivia_response_p75("TM2_ES", "Africa. Wait — the user asked for a single word answer.", True, False, 64, 0.0, 64) == ("leaked", True)
    w_dummy = {"T_EN": 5.0, "T_ML": 5.0, "WL_p": 0.95, "OB_p_tok0_fixed": 0.80, "EOS_p": 0.98}
    n_dummy = [{"T_EN": 10.0, "T_ML": 10.0, "WL_p": 0.95, "OB_p_tok0_fixed": 0.95, "EOS_p": 0.98}] * 3
    assert not _check_beat_null3_strict_p75(w_dummy, n_dummy, True), "beat_null3_strict failed to enforce OB_p_tok0_fixed!"

    print("[SMOKE] ALL Phase 75 production-kernel `HC=4` CPU checks PASSED (extended AST firewall, Dense-MLP Swap Test, "
          "SPEC-DN SVD+3term+fineSpec+adjointProv <1e-5, EC-MHL affine+O(D), RAD-NL zero-text gain, ALL controls incl. cached REV/NULL3, "
          "T>1==T=1 semigroup & left-pad B=2==B=1 zero-bleed <1e-5, and ALL Critic #82 p75 regressions)!", flush=True)


# ---------------------------------------------------------------------------
# 11. Main GPU Runner (Target ~4.5-6 min End-to-End on Locked `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 75: Component-Blind Emergent Geometry (SPEC-DN, RAD-NL, EC-MHL, & Joint)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase75_specdn_radnl_ecmhl.json")
    ap.add_argument("--resume_p3", type=str, default="")
    ap.add_argument("--resume_p0", type=str, default="")
    ap.add_argument("--reuse_p1b", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(75)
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

    # STRICT ZERO-ORACLE-LEAK: Freeze all 8 Component-Blind candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p75_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p75_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}

    # Pre-calibrate zero-text Gaussian `alpha_L(s)` for RAD-NL (strictly before loading any oracle!)
    t_cal = time.time()
    rad_alphas: Dict[str, List[float]] = {}
    for s_cal in (0.50, 0.35, 0.15, 0.05, 1.0 / 0.35, 1.0 / 0.15, 0.95 * 0.35, 0.95 * 0.15):
        al_l = [round(_get_rad_nl_alpha(nl_blocks[L], L, int(engine.D), s_cal, dev, engine.dtype), 4) for L in range(int(engine.R))]
        rad_alphas[f"{s_cal:.4f}"] = al_l
    print(f"[PART 1a] Zero-text RAD-NL alpha_L(s) calibrated in {time.time() - t_cal:.1f}s "
          f"(s=0.35 mean={sum(rad_alphas['0.3500'])/len(rad_alphas['0.3500']):.2f}, "
          f"s=0.15 mean={sum(rad_alphas['0.1500'])/len(rad_alphas['0.1500']):.2f})", flush=True)

    # Load evaluation suites STRICTLY AFTER freezing candidates & zero-text calibration!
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

    B36, max_L36 = batch_t36["pt"].shape
    act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        cs_r, _ = _find_content_span_p65(batch_t36["pt"][r0, : p0 + 1].cpu().tolist(), tok)
        if it["grp"] in ("T_EN", "T_ML"):
            triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"):
            core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS":
            eos_mask_bt[r0, p0] = True
            core_mask_bt[r0, p0] = True
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    if args.resume_p3:
        out_doc = json.loads(Path(args.resume_p3).read_text())
        print(f"[RESUME] Loaded `{args.resume_p3}` -> resuming Part 3!", flush=True)
    else:
        if args.resume_p0 and Path(args.resume_p0).exists():
            out_doc = json.loads(Path(args.resume_p0).read_text())
            w_name = out_doc["part2_shootout"]["winner_name"]
            runner_name = out_doc["part2_shootout"]["runner_name"]
            print(f"[RESUME-P0] Loaded Part 1b + Part 2 from `{args.resume_p0}` (winner={w_name}, runner={runner_name}) -> running Part 0 + Part 3!", flush=True)
        else:
            out_doc = {
                "phase": "phase75_specdn_radnl_ecmhl",
                "component_blind_firewall": True,
                "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "n_candidates": len(cands), "rad_alpha_means": {k: round(sum(v)/len(v), 4) for k, v in rad_alphas.items()}},
            }

            # --- PART 1b: 3 High-Leverage Emergent Probes (`PLE=ON` & `PLE=OFF`) ---
            if args.reuse_p1b and Path(args.reuse_p1b).exists():
                prev_doc = json.loads(Path(args.reuse_p1b).read_text())
                out_doc["part1b_xray"] = prev_doc["part1b_xray"]
                p1b_dla_on = out_doc["part1b_xray"]["dla_ple_on"]
                p1b_dla_off = out_doc["part1b_xray"]["dla_ple_off"]
                print(f"[PART 1b] Reused saved Part 1b from `{args.reuse_p1b}`!", flush=True)
            else:
                print("[PART 1b] Running Margin-NL Retention, Fine DeltaNet Spectral/SPEC-DN, Adjoint Provenance, & probes120 X-Ray...", flush=True)
                p1b_dla_on = run_p75_part1b_dla_probes(engine, nl_blocks, dla_prompts, dn_1p, ple_off=False)
                p1b_dla_off = run_p75_part1b_dla_probes(engine, nl_blocks, dla_prompts, dn_1p, ple_off=True)
                p1b_x120_on = run_p75_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=False)
                p1b_x120_off = run_p75_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=True)
                out_doc["part1b_xray"] = {"dla_ple_on": p1b_dla_on, "dla_ple_off": p1b_dla_off, "p120_ple_on": p1b_x120_on, "p120_ple_off": p1b_x120_off}
                _atomic_json_save(out_path, out_doc)

            for tag, d_p in (("PLE=ON", p1b_dla_on), ("PLE=OFF", p1b_dla_off)):
                print(f"  [1b-i NL Retention {tag}] RAD_035={d_p['margin_nl_retention']['RAD_035']} RAD_015={d_p['margin_nl_retention']['RAD_015']} ECMHL_065={d_p['margin_nl_retention']['ECMHL_065']}", flush=True)
                sp_d = d_p["deltanet_fine_spectral_dla"]; tv_d = d_p["deltanet_spec_tau_dla"]; adj_d = d_p["deltanet_adjoint_provenance"]["by_group"]
                print(f"  [1b-ii Fine Spectral {tag}] T_ML={sp_d['T_ML']} PAD2200={sp_d['PAD2200']} OB={sp_d['OB']} WL={sp_d['WL']}", flush=True)
                print(f"  [1b-ii SPEC-DN Sweep {tag}] T_EN={tv_d['T_EN']} T_ML={tv_d['T_ML']} PAD2200={tv_d['PAD2200']} OB={tv_d['OB']} WL={tv_d['WL']}", flush=True)
                print(f"  [1b-iii Adjoint Prov {tag}] err={d_p['deltanet_adjoint_provenance']['max_conservation_err']} T_EN={adj_d['T_EN']} T_ML={adj_d['T_ML']} PAD2200={adj_d['PAD2200']} OB={adj_d['OB']}", flush=True)

            # --- PART 2: Shootout (`Raw`, `Raw_PLE_OFF`, 8 Candidates `A..H`, Mandatory `PLE=OFF` per family, Controls, `exact_m1` Parity) ---
            print("[PART 2] Running TRAIN-36 Shootout (8 Component-Blind Candidates + PLE=OFF per family + Strict p75 Controls)...", flush=True)
            t_p2 = time.time()
            p2_res: Dict[str, Any] = {}
            raw_res = eval_train36_p75(engine, nl_blocks, batch_t36, None, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            raw_po = eval_train36_p75(engine, nl_blocks, batch_t36, P75Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            p2_res["Raw_35B"] = raw_res; p2_res["Raw_35B_PLE_OFF"] = raw_po
            print(f"  [P2] Raw_35B        : Core={raw_res['Core_p']:.3f} WL={raw_res['WL_p']:.3f} OB0f={raw_res['OB_p_tok0_fixed']:.3f} AR={raw_res['AR_p']:.3f} EOS={raw_res['EOS_p']:.3f}(ne={raw_res['non_eos_p_eos']:.3f}) T_EN={raw_res['T_EN']:+.2f} T_ML={raw_res['T_ML']:+.2f} Bal={raw_res['Triv_Bal']:+.2f} maxT={raw_res['max_triv_m']:+.2f}", flush=True)
            print(f"  [P2] Raw_35B_PLE_OFF: Core={raw_po['Core_p']:.3f} WL={raw_po['WL_p']:.3f} OB0f={raw_po['OB_p_tok0_fixed']:.3f} AR={raw_po['AR_p']:.3f} EOS={raw_po['EOS_p']:.3f}(ne={raw_po['non_eos_p_eos']:.3f}) T_EN={raw_po['T_EN']:+.2f} T_ML={raw_po['T_ML']:+.2f} Bal={raw_po['Triv_Bal']:+.2f} maxT={raw_po['max_triv_m']:+.2f}", flush=True)

            for c in cands:
                rc = eval_train36_p75(engine, nl_blocks, batch_t36, c, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
                p2_res[c.name] = rc
                print(f"  [P2] {c.name:22s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) "
                      f"T_EN={rc['T_EN']:+.2f} T_ML={rc['T_ML']:+.2f} Bal={rc['Triv_Bal']:+.2f} maxT={rc['max_triv_m']:+.2f}({rc['worst_triv_id']}) "
                      f"drel(DN={rc['mean_dn_drel']:.3f},NL={rc['mean_nl_drel']:.3f}) elig={int(rc['elig_rcm'])}", flush=True)

            # Mandatory `PLE=OFF` parity check on best representative of EACH family (Critic #82 Gate #3!)
            p2_ple_off: Dict[str, Any] = {}
            for fam_cands in (
                ["P75_A_SPECDN_t4", "P75_B_SPECDN_t12"],
                ["P75_C_RADNL_s35", "P75_D_RADNL_s15"],
                ["P75_E_ECMHL_r65", "P75_F_ECMHL_r55"],
                ["P75_G_JOINT_EC65_SP4", "P75_H_JOINT_RAD35_SP4"],
            ):
                best_f = min(fam_cands, key=lambda n: (0 if p2_res[n]["elig_rcm"] else 1, -p2_res[n]["Core_p"] if p2_res[n]["Core_p"] < 0.85 else 0.0, p2_res[n]["Triv_Bal"]))
                sp_po = dataclasses.replace(cands_by_name[best_f], name=f"{best_f}_PLE_OFF", ple_off=True)
                r_po = eval_train36_p75(engine, nl_blocks, batch_t36, sp_po, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
                p2_ple_off[sp_po.name] = r_po
                print(f"  [P2 PLE=OFF] {sp_po.name:30s}: Core={r_po['Core_p']:.3f} WL={r_po['WL_p']:.3f} OB0f={r_po['OB_p_tok0_fixed']:.3f} AR={r_po['AR_p']:.3f} EOS={r_po['EOS_p']:.3f} T_EN={r_po['T_EN']:+.2f} T_ML={r_po['T_ML']:+.2f} Bal={r_po['Triv_Bal']:+.2f}", flush=True)

            # Pick Winner + best distinct-family Runner-Up for Strict Controls
            cand_names = [c.name for c in cands]
            w_name = pick_part2_winner_p66(p2_res, cand_names)
            w_mode = cands_by_name[w_name].mode
            other_names = [k for k in cand_names if cands_by_name[k].mode != w_mode]
            runner_name = pick_part2_winner_p66(p2_res, other_names) if other_names else None
            ctrl_names = [w_name] + ([runner_name] if runner_name else [])

            controls_out: Dict[str, Any] = {}
            for cn in ctrl_names:
                ct = run_strict_controls_p75(engine, nl_blocks, batch_t36, cands_by_name[cn], p2_res[cn], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n)
                controls_out[cn] = {k: v for k, v in ct.items() if k != "rev_spec"}
                g = ct["gate"]
                print(f"  [CTRL] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(dual={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                      f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(each_dual={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
                      f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
                      f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                      f"J05={g['jitter05_stable']}(dTML={ct['jitter05']['dT_ML']},maxD={ct['jitter05']['max_item_delta']})", flush=True)

            # Winner `exact_m1` parity verification (< 1.0 nats recorded explicitly as pass/fail gate!)
            w_m1 = eval_train36_p75(engine, nl_blocks, batch_t36, cands_by_name[w_name], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n, exact_m1=True)
            m1_diff = {k: round(abs(float(w_m1[k]) - float(p2_res[w_name][k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            m1_pass = bool(max(m1_diff.values()) < 1.0)
            print(f"  [M1-PARITY] {w_name}: max_diff={max(m1_diff.values()):.4f} pass={m1_pass} {m1_diff}", flush=True)

            # Critic #82 Smart Part 3 Gate: always audit Winner; audit Runner-Up only if Core >= 0.85 AND beats Raw by >= 2.0 nats!
            audit_names = [w_name]
            if runner_name and float(p2_res[runner_name]["Core_p"]) >= 0.85 and float(p2_res[runner_name]["Triv_Bal"]) <= float(raw_res["Triv_Bal"]) - 2.0:
                audit_names.append(runner_name)
            print(f"  [P3-SELECT] Auditing: {audit_names} (winner={w_name}, runner={runner_name})", flush=True)

            out_doc["part2_shootout"] = {
                "elapsed_s": round(time.time() - t_p2, 2), "results": p2_res, "ple_off_results": p2_ple_off,
                "winner_name": w_name, "runner_name": runner_name, "audit_names": audit_names,
                "controls": controls_out, "winner_exact_m1_parity": m1_diff, "winner_exact_m1_pass": m1_pass,
            }
            _atomic_json_save(out_path, out_doc)

        # --- PART 0: Exact 8-Component DLA (Includes `Raw_35B_PLE_OFF` per Critic #82!) ---
        print("[PART 0] Running Exact 8-Component Conserved DLA (`Raw`, `Raw_PLE_OFF`, Winner, Winner `PLE=OFF`, Runner-Up)...", flush=True)
        dla_targets: List[Tuple[str, Optional[P75Spec]]] = [
            ("Raw_35B", None),
            ("Raw_35B_PLE_OFF", P75Spec("Raw_35B_PLE_OFF", "raw", ple_off=True)),
            (w_name, cands_by_name[w_name]),
            (f"{w_name}_PLE_OFF", dataclasses.replace(cands_by_name[w_name], name=f"{w_name}_PLE_OFF", ple_off=True)),
        ]
        if runner_name and runner_name != w_name:
            dla_targets.append((runner_name, cands_by_name[runner_name]))
        out_doc["part0_dla8_exact3term"] = {}
        for dnm, dsp in dla_targets:
            d_r = run_exact_8comp_dla_p75(engine, nl_blocks, dsp, dn_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            out_doc["part0_dla8_exact3term"][dnm] = d_r
            gm = d_r["group_margin_dla"]
            print(f"  [DLA] {dnm:26s} err=({d_r['conservation']['total_rel_err']},{d_r['conservation']['dn_norm_err']}) | "
                  f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
                  f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
                  f"OB(DN_PS={gm['OB']['DN_PastSurvive']:+.2f},FA={gm['OB']['FullAttn_Tot']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
                  f"PAD2200(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},NL={gm['PAD2200']['NL_Block']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})", flush=True)
        _atomic_json_save(out_path, out_doc)

    # --- PART 3: Full Zero-Bleed Exact Live Audit (`p75` Hardened Graders + Tight Gate-0) ---
    print("[PART 3] Running Tightened 6-Pair Non-Stopping Gate-0 & Full Exact Live Audit...", flush=True)
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)
    raw_g0 = _verify_gate0_tight_p75(engine, nl_blocks, g0_p_short, g0_p_long, None, dn_1p, eos_ids, pad_id)
    out_doc["part3_live_audit"] = {"raw_gate0": raw_g0, "audits": {}}

    audit_names = out_doc["part2_shootout"]["audit_names"]
    p2_res_map = out_doc["part2_shootout"]["results"]
    ctrl_map = out_doc["part2_shootout"]["controls"]
    for an in audit_names:
        sp = cands_by_name[an]
        rev_sp = dataclasses.replace(sp, name=f"REV_L2M_{sp.name}", reverse=True)
        rev_p2 = ctrl_map[an]["rev_l2m"]
        rev_dual_ok = bool(ctrl_map[an]["gate"]["rev_dual"]["dual_matched"])
        out_doc["part3_live_audit"]["audits"][an] = run_full_part3_audit_p75(
            engine, nl_blocks, sp, rev_sp, p2_res_map[an], rev_p2, rev_dual_ok,
            raw_g0, g0_p_short, g0_p_long, eval_suite, fp_items, pad_item,
            triv_items, arith8, td_probes, fict_probes, enc_suite, dn_1p, eos_ids, pad_id,
        )
        _atomic_json_save(out_path, out_doc)

    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 75 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
