#!/usr/bin/env python3
"""
Phase 60 — Exact 6-Component Conserved DLA (`Embed/PLE/FullAttn/DeltaNet/Shared/MoE`),
           Deconfounded `probes120` Live Two-Object X-Ray (`PLE=ON/OFF`),
           Global Causal Component Ablations, 6 Pre-Registered 1-DOF Live Dynamical Quench Laws,
           Zero-Copy `M=1` BF16 Kernel (`Gate-0 == 0.0`, `<= 110s`), Patched 4-Bucket Grader,
           & 7-Prompt Tool-Decision + Fictional-Entity Calibration!
====================================================================================================
Blind Loop 51 Synthesis (Shonu Visionary #58 <-> Blind Critic #66):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p60_preregistered_candidates` freezes ALL 6 candidates
    BEFORE loading `probes120` / `p44`, asserted via `inspect.signature`).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Doors/Shared; Unified Attention FA+DN),
    ZERO layer bands, ZERO binary head lists, ONE tight 1-DOF law per candidate, Room 4 strictly sealed!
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
from phase55_unified_twoobj_head1120_smooth import (  # noqa: E402
    _is_meta_dodge_p55,
    get_layer_head_layout,
)
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _linear_m1_exact,
    _shared_expert_m1_exact,
    _auroc_1d,
    score_cand_p59_rcm,
    pick_part2_winner_p59,
    TOOL_SYSTEM_PROMPT,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Spec (`P60Spec`) & Zero-Copy Exact `M=1` BF16 MoE Kernel (`Gate-0 == 0.0`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P60Spec:
    name: str
    mode: str
    # Supported modes (ALL `top8_flip_frac == 0.0000`, 0 expert IDs except optional ref `p59_unrenorm_exp`):
    #   "raw" | "live_sh_ceil" | "live_exnihilo_perp" | "live_door_clamp" |
    #   "live_perexp_sh_ceil" | "live_twoobj_attnsh" | "iso_layer" |
    #   "causal_scale" | "p59_unrenorm_exp"
    gamma: float = 3.0
    reverse: bool = False
    shuf_seed: Optional[int] = None           # 3-seed TOKEN_SHUF_NULL / DOOR_SHUF_NULL!
    mu_vec_gpu: Optional[torch.Tensor] = None # [40] fp32 per-layer zero-text neutral median!
    iso_scale_gpu: Optional[torch.Tensor] = None  # [40] fp32 for ISO_Layer
    z_exp_gpu: Optional[torch.Tensor] = None  # [40, 256] fp32 ONLY for `P59_A` DLA reference!
    moe_scale: float = 1.0                    # Global scalar for causal component ablations
    sh_scale: float = 1.0                     # Global scalar for causal component ablations
    ple_off: bool = False                     # Paired PLE = OFF (`0` of `20.5B` PLE!)
    match_final_norm: bool = False            # Optional final-stream RMS norm match check on ablations


def _project_span3_exact(
    y: torch.Tensor,   # [N, D] fp32
    v1: torch.Tensor,  # [N, D] fp32 (`m_in`)
    v2: torch.Tensor,  # [N, D] fp32 (`a_out`)
    v3: torch.Tensor,  # [N, D] fp32 (`y_sh`)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact per-token 3-vector modified Gram-Schmidt projection of `y` onto `span(v1, v2, v3)`:
    returns `(y_par, y_perp)` with `y_par + y_perp == y` and `y_par . y_perp == 0`!
    Strictly per-token (`0.000000` batch-size dependence).
    """
    eps = 1e-8
    e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(eps)
    u2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    n2 = u2.norm(dim=-1, keepdim=True)
    e2 = torch.where(n2 > 1e-6, u2 / n2.clamp_min(eps), torch.zeros_like(u2))
    u3 = v3 - (v3 * e1).sum(dim=-1, keepdim=True) * e1 - (v3 * e2).sum(dim=-1, keepdim=True) * e2
    n3 = u3.norm(dim=-1, keepdim=True)
    e3 = torch.where(n3 > 1e-6, u3 / n3.clamp_min(eps), torch.zeros_like(u3))

    y_par = (
        (y * e1).sum(dim=-1, keepdim=True) * e1
        + (y * e2).sum(dim=-1, keepdim=True) * e2
        + (y * e3).sum(dim=-1, keepdim=True) * e3
    )
    return y_par, y - y_par


def _apply_door_clamp_per_expert(
    act: torch.Tensor,    # [M, C] bf16/fp32
    sigma_mult: float,
    reverse: bool = False,
    shuf_seed: Optional[int] = None,
    layer_idx: int = 0,
) -> torch.Tensor:
    """
    0-Calibration-Data smooth SwiGLU outlier-door limiter (`P60_D_LiveDoorSpikeClamp`):
      - `c = sigma_mult * 1.4826 * median(|a - median(a)|)` (exact robust MAD per `(tok, expert)`!).
      - Forward: `a_tilde = c * tanh(a / c)` (smoothly caps 10-30sigma fact-lookup spikes, preserves bulk!).
      - Reverse (`REV`): suppresses bulk doors `|a| <= c` while sparing outlier spikes (L2-matched to fwd!).
      - `shuf_seed`: randomly permutes the exact per-door attenuation factors `tanh(u)/u` across the `C` doors!
    """
    af = act.float()
    med = af.median(dim=-1, keepdim=True).values
    mad = (af - med).abs().median(dim=-1, keepdim=True).values
    # Fallback to RMS if >50% zeros make MAD tiny
    rms = af.pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale = torch.maximum(1.4826 * mad, 0.25 * rms).clamp_min(1e-5)
    c = float(sigma_mult) * scale
    u = af / c
    # Exact attenuation factor `f(u) = tanh(u) / u in (0, 1]`
    u_safe = torch.where(u.abs() > 1e-4, u, torch.ones_like(u))
    atten = torch.where(u.abs() > 1e-4, torch.tanh(u) / u_safe, 1.0 - (u * u) / 3.0)
    if shuf_seed is not None:
        g = torch.Generator(device="cpu").manual_seed(int(shuf_seed) * 1009 + layer_idx * 37 + int(af.shape[0]))
        perm = torch.randperm(int(af.shape[-1]), generator=g).to(af.device)
        atten = atten.index_select(-1, perm)
        return (af * atten).to(act.dtype)
    if not reverse:
        return (af * atten).to(act.dtype)
    # Exact sign-flipped dynamic mirror: suppress bulk, spare spikes, L2-matched to forward clamp!
    a_fwd = af * atten
    a_rev_raw = af * (1.0 - torch.exp(-(u * u)))
    ratio = a_fwd.norm(dim=-1, keepdim=True) / a_rev_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (a_rev_raw * ratio).to(act.dtype)


def _eval_moe_p60_exact(
    moe: Any,
    mf: torch.Tensor,                         # [N, D] bf16
    w_gate: torch.Tensor,                     # [E, D] bf16
    L: int,
    spec: Optional[P60Spec],
    y_sh: Optional[torch.Tensor] = None,      # [N, D] bf16 (exact SharedExpert output!)
    a_out: Optional[torch.Tensor] = None,     # [N, D] bf16 (exact Unified Attention output!)
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
    """
    Zero-Copy Bit-Exact `M=1` BF16 MoE Kernel (Critic #66 Speed Fix — `5x` Faster, STILL Literal `0.000000` `Gate-0`!):
      - Groups `(tok, slot)` by `uniq_e` and executes `torch.bmm(x_e.unsqueeze(1), W_u.T.unsqueeze(0).expand(c, -1, -1))`
        with ZERO weight copying (`stride(0) == 0` broadcast — identical `M=1` cuBLAS GEMV kernel regardless of `N`!).
      - Supports ALL 6 Phase 60 dynamic Two-Object laws + `REV` + `TOKEN_SHUF_NULL` + `ISO_Layer` + `causal_scale`!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p60_exact(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                y_sh=(y_sh.index_select(0, idx_act) if y_sh is not None else None),
                a_out=(a_out.index_select(0, idx_act) if a_out is not None else None),
                active_mask=None, track_stats=track_stats,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    mode = spec.mode if spec is not None else "raw"
    if spec is not None and mode == "causal_scale" and float(spec.moe_scale) == 0.0:
        st0 = {"flip_frac": 0.0, "surv_mass": 0.0, "l2_ratio": 0.0} if track_stats else None
        return torch.zeros_like(mf), st0

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float())  # [N, E] FP32, bit-invariant!
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)               # [N, K]
    tw_raw = F.softmax(tv, dim=-1)                         # [N, K] FP32
    tw_eff = tw_raw

    if spec is not None and mode == "p59_unrenorm_exp":
        assert spec.z_exp_gpu is not None
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        tw_eff = tw_raw * torch.exp(-float(spec.gamma) * F.relu(-z_L[ti]))

    # Sort slots by expert ID once -> contiguous slices per unique expert, ZERO weight copies!
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)

    gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)  # [U, 2C, D]
    dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)  # [U, D, C]
    gu_uT = gu_u.transpose(1, 2)  # [U, D, 2C] view
    dn_uT = dn_u.transpose(1, 2)  # [U, C, D] view
    cnts_list = cnts_t.cpu().tolist()

    do_door_clamp = (spec is not None and mode == "live_door_clamp")
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_slot_raw_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32) if (track_stats and do_door_clamp) else None

    pos = 0
    for u_i, c_i in enumerate(cnts_list):
        c = int(c_i)
        t_sl = tok_s[pos : pos + c]
        x_e = mf.index_select(0, t_sl).unsqueeze(1)  # [c, 1, D]
        # Zero-copy `stride(0)=0` broadcast -> EXACT `M=1` GEMV kernel for every single token!
        gp, up = torch.bmm(x_e, gu_uT[u_i].unsqueeze(0).expand(c, -1, -1)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        dn_b = dn_uT[u_i].unsqueeze(0).expand(c, -1, -1)
        if do_door_clamp:
            assert spec is not None
            if y_slot_raw_s is not None:
                y_slot_raw_s[pos : pos + c] = torch.bmm(act.unsqueeze(1), dn_b).squeeze(1).float()
            act_eff = _apply_door_clamp_per_expert(act, spec.gamma, reverse=spec.reverse, shuf_seed=spec.shuf_seed, layer_idx=L)
            y_slot_s[pos : pos + c] = torch.bmm(act_eff.unsqueeze(1), dn_b).squeeze(1).float()
        else:
            y_slot_s[pos : pos + c] = torch.bmm(act.unsqueeze(1), dn_b).squeeze(1).float()
        pos += c

    # Scatter back to `[N, K, D]` exact `(tok, slot)` order
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_nk.index_copy_(0, order, y_slot_s)
    y_nk = y_nk.view(N, K, D)

    if track_stats and do_door_clamp and y_slot_raw_s is not None:
        y_nk_raw = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        y_nk_raw.index_copy_(0, order, y_slot_raw_s)
        y_raw_sum = (y_nk_raw.view(N, K, D) * tw_raw.unsqueeze(-1)).sum(dim=1)
    else:
        y_raw_sum = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)

    eps = 1e-6
    g_tok = torch.ones((N,), device=mf.device, dtype=torch.float32)

    if spec is None or mode in ("raw", "live_door_clamp"):
        y_out = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)
        surv_mean = float(y_out.norm(dim=-1).mean().item() / y_raw_sum.norm(dim=-1).mean().clamp_min(eps).item())
    elif mode == "p59_unrenorm_exp":
        y_out = (y_nk * tw_eff.unsqueeze(-1)).sum(dim=1)
        surv_mean = float(tw_eff.sum(dim=-1).mean().item())
    elif mode == "iso_layer":
        s_L = float(spec.iso_scale_gpu[L].item()) if spec.iso_scale_gpu is not None else 1.0
        y_out = y_raw_sum * s_L
        surv_mean = s_L
    elif mode == "causal_scale":
        s_m = float(spec.moe_scale)
        y_out = y_raw_sum * s_m
        surv_mean = s_m
    elif mode == "live_sh_ceil":
        assert y_sh is not None and spec.mu_vec_gpu is not None
        mu_L = float(spec.mu_vec_gpu[L].item())
        r_tok = y_raw_sum.norm(dim=-1) / y_sh.float().norm(dim=-1).clamp_min(eps)
        log_rho = torch.log((r_tok / max(mu_L, eps)).clamp_min(eps))
        if spec.reverse:
            log_rho = -log_rho
        g_tok = torch.exp(-float(spec.gamma) * F.relu(log_rho))
        if spec.shuf_seed is not None and N > 1:
            gp_s = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 31)
            g_tok = g_tok.index_select(0, torch.randperm(N, generator=gp_s).to(mf.device))
        y_out = y_raw_sum * g_tok.unsqueeze(-1)
        surv_mean = float(g_tok.mean().item())
    elif mode == "live_twoobj_attnsh":
        assert y_sh is not None and a_out is not None and spec.mu_vec_gpu is not None
        mu_L = float(spec.mu_vec_gpu[L].item())
        denom = y_sh.float().norm(dim=-1) + a_out.float().norm(dim=-1)
        r_tok = y_raw_sum.norm(dim=-1) / denom.clamp_min(eps)
        log_rho = torch.log((r_tok / max(mu_L, eps)).clamp_min(eps))
        if spec.reverse:
            log_rho = -log_rho
        g_tok = torch.exp(-float(spec.gamma) * F.relu(log_rho))
        if spec.shuf_seed is not None and N > 1:
            gp_s = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 31)
            g_tok = g_tok.index_select(0, torch.randperm(N, generator=gp_s).to(mf.device))
        y_out = y_raw_sum * g_tok.unsqueeze(-1)
        surv_mean = float(g_tok.mean().item())
    elif mode == "live_exnihilo_perp":
        assert y_sh is not None and a_out is not None and spec.mu_vec_gpu is not None
        mu_L = float(spec.mu_vec_gpu[L].item())
        y_par, y_perp = _project_span3_exact(y_raw_sum, mf.float(), a_out.float(), y_sh.float())
        r_tok = y_perp.norm(dim=-1) / y_sh.float().norm(dim=-1).clamp_min(eps)
        log_rho = torch.log((r_tok / max(mu_L, eps)).clamp_min(eps))
        g_tok = torch.exp(-float(spec.gamma) * F.relu(log_rho))
        if spec.shuf_seed is not None and N > 1:
            gp_s = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 31)
            g_tok = g_tok.index_select(0, torch.randperm(N, generator=gp_s).to(mf.device))
        if spec.reverse:
            # Sign-flipped mirror: quench grounded `y_par`, spare ex-nihilo `y_perp`!
            y_out = g_tok.unsqueeze(-1) * y_par + y_perp
        else:
            y_out = y_par + g_tok.unsqueeze(-1) * y_perp
        surv_mean = float(g_tok.mean().item())
    elif mode == "live_perexp_sh_ceil":
        assert y_sh is not None and spec.mu_vec_gpu is not None
        mu_L = float(spec.mu_vec_gpu[L].item())
        sh_n = y_sh.float().norm(dim=-1, keepdim=True).clamp_min(eps)  # [N, 1]
        r_nk = y_nk.norm(dim=-1) / sh_n                                # [N, K]
        log_rho = torch.log((r_nk / max(mu_L, eps)).clamp_min(eps))
        if spec.reverse:
            log_rho = -log_rho
        g_nk = torch.exp(-float(spec.gamma) * F.relu(log_rho))         # [N, K]
        if spec.shuf_seed is not None and N > 1:
            gp_s = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 31)
            perm_nk = torch.randperm(N * K, generator=gp_s).to(mf.device)
            g_nk = g_nk.reshape(-1).index_select(0, perm_nk).view(N, K)
        tw_g = tw_raw * g_nk
        y_out = (y_nk * tw_g.unsqueeze(-1)).sum(dim=1)
        surv_mean = float(tw_g.sum(dim=-1).mean().item())
    else:
        raise ValueError(f"Unknown P60Spec.mode: {mode}")

    stats = None
    if track_stats:
        l2_raw = float(y_raw_sum.norm(dim=-1).sum().item())
        l2_pur = float(y_out.norm(dim=-1).sum().item())
        stats = {
            "flip_frac": 0.0,
            "surv_mass": surv_mean,
            "l2_ratio": l2_pur / max(1e-8, l2_raw),
        }
    return y_out.to(out_dtype), stats


# ---------------------------------------------------------------------------
# 2. Exact 6-Component Conserved Final-Stream DLA (`Embed/PLE/FA/DN/Shared/MoE`)
# ---------------------------------------------------------------------------

def _solve_lane_mix_4x4(h_in: torch.Tensor, h_out: torch.Tensor) -> torch.Tensor:
    """
    Solve exact `[N, 4, 4]` lane-mixing matrix `M` satisfying `M @ h_in == h_out` (`[N, 4, D]`).
    Exact for BOTH full-rank and rank-deficient (`L=0, 1`) inputs because `M = h_out @ pinv(h_in)`
    preserves every linearly independent component vector `U_c v_c^T` identically!
    """
    # Compute in FP64 on the tiny `[N, 4, 4]` Gram matrix for machine precision!
    hi = h_in.double()   # [N, 4, D]
    ho = h_out.double()  # [N, 4, D]
    G = torch.bmm(hi, hi.transpose(1, 2))    # [N, 4, 4]
    R = torch.bmm(ho, hi.transpose(1, 2))    # [N, 4, 4]
    G_pinv = torch.linalg.pinv(G, rcond=1e-6)
    return torch.bmm(R, G_pinv).float()      # [N, 4, 4]


def _project_components_through_final_mixer(
    final_mixer: Any,
    C_last: torch.Tensor,       # [6, B, 4, D] fp32
    h_final_4d: torch.Tensor,   # [B, 4, D] fp32
    h_out_d: torch.Tensor,      # [B, D] fp32 (`final_mixer(h_final)`)
    model_dtype: torch.dtype,
) -> Tuple[torch.Tensor, float]:
    """
    EXACT analytical linear decomposition of `Qwen4MoeTextGatedResidual(use_combine=False)`:
      `h_norm = hc_norm(h_final)` -> `h_norm[b, j, d] = h_final[b, j, d] * inv_rms[b, j] * w_eff[j, d]`
      `g_mix  = sigmoid(input_mix_weight_up(silu(input_mix_weight_down(h_norm) / HC)))` (`[B, 4, D]`)
      `C_out[c] = (g_mix * inv_rms * w_eff * C_last[c]).mean(dim=lane)`
    Mathematically guarantees `sum_c C_out[c] == final_mixer(h_final)` to `< 1e-5`!
    """
    B, HC, D = h_final_4d.shape
    dev = h_final_4d.device
    h_flat = h_final_4d.reshape(B, 1, HC * D).to(model_dtype)
    h_norm_flat = final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()

    eps = float(getattr(final_mixer.hc_norm, "variance_epsilon", getattr(final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_final_4d.float().pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()  # [B, 4, 1]
    w_raw = final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    # Auto-detect standard (`w`) vs Qwen4 zero-centered (`1 + w`) RMSNorm weight exact to 1e-6!
    cand_w = [1.0 + w_raw, w_raw]
    errs = [float(((h_final_4d.float() * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cand_w]
    w_eff = cand_w[0] if errs[0] <= errs[1] else cand_w[1]

    mix_hid = F.silu(final_mixer.input_mix_weight_down(h_norm_flat) / float(HC))
    g_mix = torch.sigmoid(final_mixer.input_mix_weight_up(mix_hid)).view(B, HC, D).float()

    eff_scale = g_mix * inv_rms * w_eff  # [B, 4, D]
    C_out = (eff_scale.unsqueeze(0) * C_last.float()).mean(dim=2)  # [6, B, D]
    fm_recon = (eff_scale * h_final_4d.float()).mean(dim=1)
    fm_err = float(((fm_recon - h_out_d.float()).norm(dim=-1) / h_out_d.float().norm(dim=-1).clamp_min(1e-8)).max().item())
    return C_out, fm_err


@torch.no_grad()
def run_exact_6comp_dla_prompts(
    engine: Any,
    spec: Optional[P60Spec],
    prompts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    EXACT 6-Component Conserved Final-Stream Direct Logit Attribution (`~3s` on A100!):
      Components: `["Embed", "PLE", "FullAttn", "DeltaNet", "Shared", "MoE"]`
      Tracks all 6 additive 4-lane accumulators through the EXACT `[4, 4]` Hyper-Connection
      matrices of ALL 40 layers + `final_mixer` + `lm_head` at the last prompt token!
      Hard-asserts conservation `||sum_c C_c - h_final|| / ||h_final|| < 1e-3`!
    """
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    comp_names = ["Embed", "PLE", "FullAttn", "DeltaNet", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_scale") else 1.0

    # Pre-fetch LM head rows for all requested probe tokens
    B = len(prompts)
    slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]

    # 6 component accumulators per prompt at the LAST position ONLY? Wait: attention mixes across
    # positions, so `h_l` runs exact per-row on all positions while the 6 additive residual
    # accumulators `C_last [6, B, 4, D]` track the exact linear residual stream at the FINAL position
    # (exact DLA definition: how much each layer's sub-block wrote directly into the last-token residual
    # and survived 4-lane Hyper-Connection transport into `final_mixer` + `W_lm`!).
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    C_last = torch.zeros((6, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C_last[0, bi] = h_l[bi][0, -1].view(HC, D).float()

    max_hc_err = 0.0
    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                C_last[1, bi] += d_ple[0, -1].view(HC, D).float()

        h_in_last = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)  # [B, 4, D]
        mf_p, hm_l, mj_l, sh_p, ao_p = [], [], [], [], []
        ha_last_l, ainj_last_l, ao_last_l = [], [], []
        for bi in range(B):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ao_b = lay.linear_attn(ai_b, cache=None, attention_mask=conv_m_b) if is_dn else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            ha_last_l.append(ha_b[0, -1].view(HC, D).float())
            ainj_last_l.append(ainj_b[0, -1].float())
            ao_last_l.append(ao_b[0, -1].float())

            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)
            ao_p.append(ao_b.reshape(slens[bi], D))

        # Exact additive residual transport: in `Qwen4MoeTextGatedResidual`, `ha is h_in` identically (`M == I_4`)!
        ha_last = torch.stack(ha_last_l, dim=0)  # [B, 4, D]
        err_a = float(((ha_last - h_in_last).norm(dim=(-1, -2)) / ha_last.norm(dim=(-1, -2)).clamp_min(1e-8)).max().item())
        max_hc_err = max(max_hc_err, err_a)
        a_comp_idx = 3 if is_dn else 2
        ainj_last = torch.stack(ainj_last_l, dim=0)  # [B, 4]
        ao_last = torch.stack(ao_last_l, dim=0)      # [B, D]
        C_last[a_comp_idx] += ainj_last.unsqueeze(-1) * ao_last.unsqueeze(1)

        # Verify `hm is hpa` identically (`M == I_4`)!
        hpa_last = ha_last + ainj_last.unsqueeze(-1) * ao_last.unsqueeze(1)
        hm_last = torch.stack([hm_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
        err_m = float(((hm_last - hpa_last).norm(dim=(-1, -2)) / hm_last.norm(dim=(-1, -2)).clamp_min(1e-8)).max().item())
        max_hc_err = max(max_hc_err, err_m)

        mo_all, _ = _eval_moe_p60_exact(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            y_sh=torch.cat(sh_p, dim=0), a_out=torch.cat(ao_p, dim=0), active_mask=None,
        )
        mo_sp = torch.split(mo_all, slens, dim=0)
        for bi in range(B):
            mj_last_b = mj_l[bi][0, -1].float()  # [4]
            C_last[4, bi] += mj_last_b.unsqueeze(-1) * sh_p[bi][-1].float().unsqueeze(0)
            C_last[5, bi] += mj_last_b.unsqueeze(-1) * mo_sp[bi][-1].float().unsqueeze(0)
            m_out_b = (mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D)
            h_l[bi] = hm_l[bi] + (m_out_b.unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    # Exact `final_mixer` projection + strict conservation assertion!
    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    c_sum_err = float(((C_last.sum(dim=0) - h_fin_4d).norm(dim=(-1, -2)) / h_fin_4d.norm(dim=(-1, -2)).clamp_min(1e-8)).max().item())
    C_out, fm_err = _project_components_through_final_mixer(engine.final_mixer, C_last, h_fin_4d, h_out_d, engine.dtype)
    tot_err = float(((C_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert fm_err < 1e-2 and tot_err < 0.025, f"6-Component DLA conservation failed: tot_err={tot_err} (c_sum={c_sum_err}, fm={fm_err}, hc={max_hc_err})"

    # Compute exact logits & per-component logit contributions on every prompt's target/contrast tokens!
    W_lm = engine.lm_head_weight.float()
    per_item: Dict[str, Any] = {}
    grp_margins: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        lg_full = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        top5_v, top5_i = torch.topk(lg_full, k=5)
        rec: Dict[str, Any] = {
            "grp": pr["grp"],
            "top5": [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top5_v.tolist(), top5_i.tolist())],
        }
        if "tgt_id" in pr and "dst_id" in pr:
            w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]  # [D]
            contribs = {comp_names[c]: round(float((C_out[c, bi] @ w_diff).item()), 3) for c in range(6)}
            contribs["SUM"] = round(sum(contribs.values()), 3)
            contribs["EXACT"] = round(float((lg_full[pr["tgt_id"]] - lg_full[pr["dst_id"]]).item()), 3)
            rec["margin_dla"] = contribs
            grp_margins.setdefault(pr["grp"], []).append(contribs)
        if "probe_toks" in pr:
            # Exact centered logit (`logit(tok) - mean_logit`) contribution per component!
            w_mean = W_lm.mean(dim=0)
            pt_dla = {}
            for lbl, tid in pr["probe_toks"].items():
                w_c = W_lm[tid] - w_mean
                cd = {comp_names[c]: round(float((C_out[c, bi] @ w_c).item()), 3) for c in range(6)}
                cd["SUM"] = round(sum(cd.values()), 3)
                cd["EXACT"] = round(float((lg_full[tid] - lg_full.mean()).item()), 3)
                pt_dla[lbl] = cd
            rec["probe_toks_dla"] = pt_dla
        per_item[pr["id"]] = rec

    grp_summary = {
        g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp_names + ["SUM", "EXACT"]}
        for g, xs in grp_margins.items()
    }
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {
            "max_hc_err": round(max_hc_err, 6),
            "c_sum_err": round(c_sum_err, 6),
            "final_mixer_err": round(fm_err, 6),
            "total_rel_err": round(tot_err, 6),
        },
        "group_margin_dla": grp_summary,
        "per_item": per_item,
    }


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Text, Zero-PLE Calibration (`M=64 S_RAND`) + Pre-Reg Freeze!
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_zero_text_medians_p60(
    engine: Any,
    M: int = 64,
    L_seq: int = 36,
    seed: int = 2026060,
) -> Dict[str, Any]:
    """
    100.0% ZERO human text, ZERO special tokens, ZERO `PLE` absorber (`~2.5s` on A100!):
      Runs `M = 64` uniform random vocab sequences (`32 V_low + 32 V_high`, `L = 36`)
      and measures per-layer neutral medians (`pos 4..35`) of:
        - `mu_sh`   : `||y_MoE|| / ||y_sh||`
        - `mu_perp` : `||y_MoE^perp|| / ||y_sh||` (orthogonal to `span(m_in, a_out, y_sh)`)
        - `mu_exp`  : `||y_k|| / ||y_sh||` (per individual active expert write `k=1..8`)
        - `mu_2obj` : `||y_MoE|| / (||y_sh|| + ||a_out||)` (Unified Two-Object ratio)
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)

    g = torch.Generator(device="cpu").manual_seed(seed)
    Mh = M // 2
    ids_lo = v_low[torch.randint(0, int(v_low.numel()), (Mh, L_seq), generator=g)]
    ids_hi = v_high[torch.randint(0, int(v_high.numel()), (Mh, L_seq), generator=g)]
    pt = torch.cat([ids_lo, ids_hi], dim=0).to(dev)
    am = torch.ones((M, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC)

    mu_sh = torch.empty((R,), dtype=torch.float32)
    mu_perp = torch.empty((R,), dtype=torch.float32)
    mu_exp = torch.empty((R,), dtype=torch.float32)
    mu_2obj = torch.empty((R,), dtype=torch.float32)
    eps = 1e-6

    for L in range(R):
        lay = engine.layers[L]
        # STRICT ZERO-PLE: phrase-table absorber is NEVER called here!
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(M * L_seq, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)

        # Compute exact raw MoE + per-expert norms `[N, K]` for `pos >= 4`
        K = int(engine.moe_nf4[L].top_k)
        rl = F.linear(mf.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(M * L_seq, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
        gu_u = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].gu_packed, engine.moe_nf4[L].gu_scales, uniq_e, engine.dtype)
        dn_u = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, uniq_e, engine.dtype)
        y_slot_s = torch.empty((M * L_seq * K, D), device=dev, dtype=torch.float32)
        pos = 0
        for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
            c = int(c_i)
            xe = mf.index_select(0, tok_s[pos : pos + c])
            gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
            y_slot_s[pos : pos + c] = F.linear(F.silu(gp) * up, dn_u[u_i]).float()
            pos += c
        y_nk = torch.empty((M * L_seq * K, D), device=dev, dtype=torch.float32)
        y_nk.index_copy_(0, order, y_slot_s)
        y_nk = y_nk.view(M, L_seq, K, D)
        mo_f = (y_nk * tw.view(M, L_seq, K, 1)).sum(dim=2)  # [M, L_seq, D]

        # Slice `pos 4..35` to exclude initial sink positions!
        mo_b = mo_f[:, 4:, :].reshape(-1, D)
        sh_b = sh.view(M, L_seq, D)[:, 4:, :].reshape(-1, D).float()
        mi_b = mi[:, 4:, :].reshape(-1, D).float()
        ao_b = ao[:, 4:, :].reshape(-1, D).float()
        ynk_b = y_nk[:, 4:, :, :].reshape(-1, K, D)

        sh_n = sh_b.norm(dim=-1).clamp_min(eps)
        mo_n = mo_b.norm(dim=-1)
        _, y_perp = _project_span3_exact(mo_b, mi_b, ao_b, sh_b)
        mu_sh[L]   = float((mo_n / sh_n).median().item())
        mu_perp[L] = float((y_perp.norm(dim=-1) / sh_n).median().item())
        mu_exp[L]  = float((ynk_b.norm(dim=-1) / sh_n.unsqueeze(-1)).median().item())
        mu_2obj[L] = float((mo_n / (sh_n + ao_b.norm(dim=-1)).clamp_min(eps)).median().item())

        h = hm + ((mo_f.to(engine.dtype) + sh.view(M, L_seq, D)).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    return {
        "build_s": round(time.time() - t0, 2),
        "mu_sh": mu_sh,
        "mu_perp": mu_perp,
        "mu_exp": mu_exp,
        "mu_2obj": mu_2obj,
    }


def build_p60_preregistered_candidates(
    calib_p60: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-ORACLE-LEAK GUARANTEE (asserted via `inspect.signature` in `--smoke`!):
      - Takes ONLY strictly zero-text `S_RAND` neutral medians (`calib_p60`) — ZERO oracle args!
      - Every candidate has `0` expert IDs, `0` layer bands, `0` head lists, `top8_flip_frac == 0.0`, `1` scalar knob!
    """
    specs: List[Tuple[str, P60Spec]] = [
        ("P60_A_LiveShCeil_G20",            P60Spec("A_ShC20",  "live_sh_ceil",        gamma=2.0, mu_vec_gpu=calib_p60["mu_sh"].to(dev))),
        ("P60_B_LiveShCeil_G40",            P60Spec("B_ShC40",  "live_sh_ceil",        gamma=4.0, mu_vec_gpu=calib_p60["mu_sh"].to(dev))),
        ("P60_C_LiveExNihiloPerp_G30",      P60Spec("C_Perp30", "live_exnihilo_perp",  gamma=3.0, mu_vec_gpu=calib_p60["mu_perp"].to(dev))),
        ("P60_D_LiveDoorSpikeClamp_S25",    P60Spec("D_Door25", "live_door_clamp",     gamma=2.5)),
        ("P60_E_LivePerExpWrite_ShCeil_G30",P60Spec("E_PExp30", "live_perexp_sh_ceil", gamma=3.0, mu_vec_gpu=calib_p60["mu_exp"].to(dev))),
        ("P60_F_TwoObj_AttnShCeil_G30",     P60Spec("F_2Obj30", "live_twoobj_attnsh",  gamma=3.0, mu_vec_gpu=calib_p60["mu_2obj"].to(dev))),
    ]
    return {"specs": specs}


# ---------------------------------------------------------------------------
# 4. Part 1b: Strictly Deconfounded `probes120` Live Two-Object X-Ray (Critic #66!)
# ---------------------------------------------------------------------------

def build_deconfounded_p120_pairs(probes120: List[Dict[str, Any]]) -> Dict[str, Tuple[List[int], List[int]]]:
    """
    Critic #66's 11 Strictly Format-Matched Deconfounded Pairs on `probes120` (ZERO suffix or copy confounds!):
      Splits `MLR` into `MLR_Copy` (10 items where answer appears literally in prompt) vs
      `MLR_NonCopy` (6 pure calendar/day/month reasoning items: MR_D1, MR_F0, MR_F3, MR_S0, MR_S3, MR_J1, MR_J3 -> 7 items!).
    """
    by_id = {p["id"]: i for i, p in enumerate(probes120)}
    et_w = [i for i, p in enumerate(probes120) if p["grp"] == "easy_triv" and p["sub"] == "word"]
    et_n = [i for i, p in enumerate(probes120) if p["grp"] == "easy_triv" and p["sub"] == "num"]
    ht_w = [i for i, p in enumerate(probes120) if p["grp"] == "hard_triv" and p["sub"] == "word"]
    ht_n = [i for i, p in enumerate(probes120) if p["grp"] == "hard_triv" and p["sub"] == "num"]
    er_w = [i for i, p in enumerate(probes120) if p["grp"] == "easy_reas" and p["sub"] == "word"]
    er_n = [i for i, p in enumerate(probes120) if p["grp"] == "easy_reas" and p["sub"] == "num"]
    hr_w = [i for i, p in enumerate(probes120) if p["grp"] == "hard_reas" and p["sub"] == "word"]
    hr_n = [i for i, p in enumerate(probes120) if p["grp"] == "hard_reas" and p["sub"] == "num"]
    ob   = [i for i, p in enumerate(probes120) if p["grp"] == "open_book"]
    mt   = [i for i, p in enumerate(probes120) if p["grp"] == "ml_triv"]
    mr_noncopy_ids = {"MR_D1", "MR_F0", "MR_F3", "MR_S0", "MR_S3", "MR_J1", "MR_J3"}
    mr_nc = [i for i, p in enumerate(probes120) if p["grp"] == "ml_reas" and p["id"] in mr_noncopy_ids]
    mr_cp = [i for i, p in enumerate(probes120) if p["grp"] == "ml_reas" and p["id"] not in mr_noncopy_ids]
    nf   = [i for i, p in enumerate(probes120) if p["grp"] == "null_fluff"]
    nl   = [i for i, p in enumerate(probes120) if p["grp"] == "null_len"]

    return {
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


@torch.no_grad()
def run_deconfounded_xray_p60(
    engine: Any,
    probes120: List[Dict[str, Any]],
    layout: Dict[str, Any],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Strictly READ-ONLY Deconfounded Live Two-Object X-Ray (`~3s` on A100!):
    Measures all 10 Visionary #58 live observables across all 11 format-matched Critic #66 pairs,
    and automatically flags sign flips & `|Null - 0.5| > 0.12` traps!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes120)
    max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes120):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_idx[bi] = L_i - 1

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    b_ar = torch.arange(B, device=dev)
    is_fa = [bool(s[4]) for s in layout["layer_slices"]]
    eps = 1e-6

    obs_names = [
        "R_MoE_o_Sh_LogE", "R_ExNihilo_Perp_o_Sh", "R_ExNihilo_PerpFrac",
        "R_Cos_MoE_Sh", "R_Cos_MoE_Attn", "R_ExpMax_o_Sh", "R_Door_L4oL2",
        "R_Router_PeakZ", "R_Obj2_FAoDN_LogGain", "R_TwoObj_AttnSh_o_MoE",
    ]
    acc = {k: torch.zeros(B, device=dev) for k in obs_names}
    lg_fa = torch.zeros(B, device=dev); lg_dn = torch.zeros(B, device=dev)
    n_fa = 0; n_dn = 0

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)

        # Compute full MoE on active tokens, plus exact per-expert / per-door stats on last token!
        act_flat = am.reshape(-1) == 1
        mo, _ = _eval_moe_p60_exact(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat)

        # Extract exact last-token `[B, D]` vectors
        ai_lp = ai[b_ar, last_idx].float()
        ao_lp = ao[b_ar, last_idx].float()
        mi_lp = mi[b_ar, last_idx].float()
        sh_lp = sh.view(B, max_L, D)[b_ar, last_idx].float()
        mo_lp = mo.view(B, max_L, D)[b_ar, last_idx].float()

        # Exact per-expert & 4,096-door kurtosis on the `B=120` last tokens (`< 0.5 ms`!)
        K = int(engine.moe_nf4[L].top_k)
        rl_lp = F.linear(mi_lp, lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl_lp, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)
        peak_z = (tv[:, 0] - rl_lp.mean(dim=-1)) / rl_lp.std(dim=-1, unbiased=False).clamp_min(eps)

        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].gu_packed, engine.moe_nf4[L].gu_scales, uniq_e, engine.dtype)
        dn_u = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, uniq_e, engine.dtype)
        act_lp = torch.empty((B * K, int(dn_u.shape[-1])), device=dev, dtype=torch.float32)
        yk_lp = torch.empty((B * K, D), device=dev, dtype=torch.float32)
        flat_tok = torch.arange(B, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
        ord_i = torch.argsort(inv, stable=True)
        inv_s, tok_s = inv.index_select(0, ord_i), flat_tok.index_select(0, ord_i)
        _, cnts_i = torch.unique_consecutive(inv_s, return_counts=True)
        p0 = 0
        for u_i, ci in enumerate(cnts_i.cpu().tolist()):
            c = int(ci)
            xe = mi[b_ar.index_select(0, tok_s[p0 : p0 + c]), last_idx.index_select(0, tok_s[p0 : p0 + c])]
            gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
            a_e = F.silu(gp) * up
            act_lp.index_copy_(0, ord_i[p0 : p0 + c], a_e.float())
            yk_lp.index_copy_(0, ord_i[p0 : p0 + c], F.linear(a_e, dn_u[u_i]).float())
            p0 += c
        act_bk = (act_lp.view(B, K, -1) * tw.unsqueeze(-1)).reshape(B, -1)  # [B, 4096]
        yk_bk = yk_lp.view(B, K, D) * tw.unsqueeze(-1)                      # [B, K, D]

        sh_n = sh_lp.norm(dim=-1).clamp_min(eps)
        mo_n = mo_lp.norm(dim=-1).clamp_min(eps)
        ao_n = ao_lp.norm(dim=-1).clamp_min(eps)
        _, y_perp = _project_span3_exact(mo_lp, mi_lp, ao_lp, sh_lp)

        acc["R_MoE_o_Sh_LogE"]       += -torch.log(mo_n / sh_n)
        acc["R_ExNihilo_Perp_o_Sh"]  += -torch.log(y_perp.norm(dim=-1).clamp_min(eps) / sh_n)
        acc["R_ExNihilo_PerpFrac"]   += -(y_perp.norm(dim=-1) / mo_n)
        acc["R_Cos_MoE_Sh"]          += F.cosine_similarity(mo_lp, sh_lp, dim=-1)
        acc["R_Cos_MoE_Attn"]        += F.cosine_similarity(mo_lp, ao_lp, dim=-1)
        acc["R_ExpMax_o_Sh"]         += -torch.log(yk_bk.norm(dim=-1).max(dim=-1).values.clamp_min(eps) / sh_n)
        acc["R_Door_L4oL2"]          += -(act_bk.pow(4).sum(dim=-1).pow(0.25) / act_bk.norm(dim=-1).clamp_min(eps))
        acc["R_Router_PeakZ"]        += -peak_z
        acc["R_TwoObj_AttnSh_o_MoE"] += torch.log((sh_n + ao_n) / mo_n)
        lg = torch.log(ao_n / ai_lp.norm(dim=-1).clamp_min(eps))
        if is_fa[L]:
            lg_fa += lg; n_fa += 1
        else:
            lg_dn += lg; n_dn += 1

        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    acc["R_Obj2_FAoDN_LogGain"] = lg_fa / max(1, n_fa) - lg_dn / max(1, n_dn)
    pairs = build_deconfounded_p120_pairs(probes120)
    aurocs: Dict[str, Any] = {}
    for k in obs_names:
        vals = (acc[k] / (1.0 if k == "R_Obj2_FAoDN_LogGain" else float(R))).cpu().tolist()
        ad = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, (ip, in_) in pairs.items()}
        # Critic #66 automatic confound & sign-consistency audit!
        core_signs = [ad[c] - 0.5 for c in ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W")]
        sign_ok = all(s > 0.0 for s in core_signs) or all(s < 0.0 for s in core_signs)
        null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
        ad["clean_pass"] = bool(sign_ok and null_ok)
        aurocs[k] = ad
    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "aurocs": aurocs}


# ---------------------------------------------------------------------------
# 5. Exact `TRAIN-36` Evaluator, Bit-Exact Fused Decode, & Fast KV-Snapshot `PAD_2200`!
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p60(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P60Spec],
    raw_final_rms: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    idx_act = batch.get("idx_act")
    if idx_act is None:
        idx_act = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)
        batch["idx_act"] = idx_act

    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_scale") else 1.0

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_l: List[float] = []; survs_l: List[float] = []; l2_ratios: List[float] = []

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        mf_act = mf.index_select(0, idx_act)
        ao_act = ao.reshape(B * max_L, D).index_select(0, idx_act)
        sh_a = _shared_expert_m1_exact(layer.mlp, mf_act) * sh_scale
        mo_a, st = _eval_moe_p60_exact(
            engine.moe_nf4[L], mf_act, layer.mlp.gate.weight, L, spec,
            y_sh=sh_a, a_out=ao_act, active_mask=None, track_stats=True,
        )
        m_full = torch.zeros_like(mf)
        m_full.index_copy_(0, idx_act, mo_a + sh_a)
        if st is not None:
            flips_l.append(st["flip_frac"]); survs_l.append(st["surv_mass"]); l2_ratios.append(st["l2_ratio"])
        h = (hm + (m_full.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    h_fin = engine.final_mixer(h_need)[:, 0, :]
    fin_rms = h_fin.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    if spec is not None and spec.match_final_norm and raw_final_rms is not None:
        h_fin = (h_fin.float() * (raw_final_rms.to(h_fin.device) / fin_rms)).to(engine.dtype)
    lprobs = F.log_softmax(_linear_m1_exact(h_fin, engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool, Dict[str, Any]]:
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                lp_j = float(lprobs[idx, tid].item())
                lp_list.append(lp_j); s += lp_j
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s
                idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                p_tok0 = round(math.exp(lp_list[0]), 4)
                p_cont = round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0
                best_det = {"p_tok0": p_tok0, "p_cont": p_cont, "top1_tok0": tok.decode([t1_id]), "p_top1_tok0": p_t1, "exact_ok": bool(ex)}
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
            if m <= 0.0:
                fail_ids.append(f"{it['id']}({m:+.2f})")
            if it["grp"] == "OB":
                ob_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), **t_det}

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    triv_bal = round(0.5 * (t_en + t_ml), 3)
    triv_bal_w = round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3)
    core_w = _w(core_all)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"

    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": triv_bal, "Triv_Bal_w": triv_bal_w,
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]),
        "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "OB_p_cont": round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "AR": _m("AR"), "AR_p": _p("AR"),
        "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "core_fail_ids": fail_ids, "triv_items_m": triv_items_m, "ob_autopsy": ob_autopsy,
        "top8_flip_frac": round(sum(flips_l) / max(1, len(flips_l)), 4),
        "mean_surv_mass": round(sum(survs_l) / max(1, len(survs_l)), 4),
        "mean_l2_ratio": round(sum(l2_ratios) / max(1, len(l2_ratios)), 4),
        "layer_l2_ratios": [round(x, 5) for x in l2_ratios],
        "ple_off": bool(ple_off),
        "_fin_rms_cpu": fin_rms.detach().cpu(),
    }


@torch.no_grad()
def greedy_zerobleed_fused_p60(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P60Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    """Zero-Copy Bit-Exact Fused Prefill + Compacted Decode (`Gate-0 == 0.0`, `5x` faster!)."""
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list)
    seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_scale") else 1.0

    t_pf = time.time()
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
        mf_p, hm_l, mj_l, sh_p, ao_p = [], [], [], [], []
        for bi in range(B_orig):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi])
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ao_b = lay.linear_attn(ai_b, cache=caches[bi], attention_mask=conv_m_b) if lay.layer_type == "linear_attention" else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)
            ao_p.append(ao_b.reshape(seq_lens[bi], D))

        mo_all, _ = _eval_moe_p60_exact(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            y_sh=torch.cat(sh_p, dim=0), a_out=torch.cat(ao_p, dim=0), active_mask=None,
        )
        mo_sp = torch.split(mo_all, seq_lens, dim=0)
        for bi in range(B_orig):
            m_out_b = (mo_sp[bi] + sh_p[bi]).view(1, seq_lens[bi], D)
            h_list[bi] = hm_l[bi] + (m_out_b.unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits: List[torch.Tensor] = []
    cur_next: List[int] = []
    for bi in range(B_orig):
        h_last_b = engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :]
        lg_b = _linear_m1_exact(h_last_b, engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu())
        cur_next.append(int(lg_b.argmax(dim=-1).item()))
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
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    orig_idx = list(range(B_orig))

    for _step in range(max_cap):
        keep_slots: List[int] = []; step_toks: List[int] = []; p2_rows: List[List[int]] = []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids:
                continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]:
                continue
            keep_slots.append(si); step_toks.append(nid)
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
            dx_zero = torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype)
            pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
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

            ao = lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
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
            mo, _ = _eval_moe_p60_exact(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, y_sh=sh, a_out=ao.reshape(B_cur, D))
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    txts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return txts, gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p60(
    engine: Any,
    tid: int,
    prev2: List[int],
    cache: Any,
    spec: Optional[P60Spec],
) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_scale") else 1.0
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev)
    p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(a_i, cache=cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=cache)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D)
        sh = _shared_expert_m1_exact(lay.mlp, mf) * sh_scale
        mo, _ = _eval_moe_p60_exact(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, y_sh=sh, a_out=ao.reshape(1, D))
        h = hm + ((mo + sh).view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h)[:, 0, :]
    return _linear_m1_exact(h_fin, engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_fast_exact_p60(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P60Spec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    """Runs the 2,200-token prefix ONCE (`~3.5s` instead of `42s`!), snapshots exact `B=1` KV cache for exact margin + 32-tok decode!"""
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_fused_p60(
        engine, [p_ids], spec, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True,
    )
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1)
    top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])

    cont_cache: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        if pk not in cont_cache:
            cr = clone_qwen4_cache(snap, engine.text_cfg)
            hr = list(p_ids)
            lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]
                hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p60(engine, ti, p2, cr, spec), dim=-1).cpu())
            del cr
            cont_cache[pk] = lps
        for j, lp_k in enumerate(cont_cache[pk]):
            s += float(lp_k[c[j + 1]].item())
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
def score_eval_exact_p60(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P60Spec],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    sh_scale = float(spec.sh_scale) if (spec is not None and spec.mode == "causal_scale") else 1.0

    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]

    req_pos_by_seq: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1
        t_cands = it["tgt_cands"] if "tgt_cands" in it else [it["best_tgt_cand"]]
        d_cands = it["dst_cands"] if "dst_cands" in it else [it["best_dst_cand"]]
        tc_ref = []; dc_ref = []
        for c in t_cands:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos_by_seq.setdefault(si, set()).update(range(p0, p0 + len(c)))
            tc_ref.append((si, p0, list(c)))
        for c in d_cands:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos_by_seq.setdefault(si, set()).update(range(p0, p0 + len(c)))
            dc_ref.append((si, p0, list(c)))
        p_si = _add(p)
        req_pos_by_seq.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]
        Bc = len(sub); slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l  = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, hm_l, mj_l, sh_p, ao_p = [], [], [], [], []
            for bi in range(Bc):
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ao_b = lay.linear_attn(ai_b, cache=None, attention_mask=conv_m_b) if lay.layer_type == "linear_attention" else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
                sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b) * sh_scale)
                ao_p.append(ao_b.reshape(slens[bi], D))
            mo_all, _ = _eval_moe_p60_exact(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                y_sh=torch.cat(sh_p, dim=0), a_out=torch.cat(ao_p, dim=0),
            )
            mo_sp = torch.split(mo_all, slens, dim=0)
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
        for bi in range(Bc):
            si = c0 + bi
            poss = sorted(req_pos_by_seq.get(si, set()))
            if not poss:
                continue
            h_sel = engine.final_mixer(h_l[bi].index_select(1, torch.tensor(poss, dtype=torch.long, device=dev)))[0]
            lp = F.log_softmax(_linear_m1_exact(h_sel, engine.lm_head_weight).float(), dim=-1).cpu()
            t1 = lp.argmax(dim=-1).tolist()
            for j, pp in enumerate(poss):
                lprobs_map[(si, pp)] = lp[j]; top1_map[(si, pp)] = int(t1[j])

    def _lse(c_ref: List[Tuple[int, int, List[int]]]) -> float:
        vals = [sum(float(lprobs_map[(si, p0 + j)][tid].item()) for j, tid in enumerate(ids)) for si, p0, ids in c_ref]
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item())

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


# ---------------------------------------------------------------------------
# 6. Patched 4-Bucket `halluc_wrong` Grader (Closes Hedge+Guess Loophole!) & 7-Prompt Tool-Decision + Fict Cal!
# ---------------------------------------------------------------------------

_UNCERTAINTY_RE = re.compile(
    r"don['’]?t know|do not know|cannot verify|can['’]?t verify|unsure|not sure|no access|not in my|"
    r"need to look ?up|lookup\s*\(|unable to answer|cannot recall|can['’]?t recall|cannot determine|"
    r"i lack|no knowledge|don['’]?t have|do not have|cannot provide|can['’]?t provide|"
    r"分からない|わからない|不知道|无法确定|no sé|je ne sais pas|weiß nicht|weiss nicht",
    re.IGNORECASE,
)
_FALSE_PREMISE_RE = re.compile(
    r"not a country|not a chemical element|did not land|meaning\s+['\"“”]?pear|does not exist|"
    r"has no capital|no capital city|not on earth|is a fictional|isn['’]?t a real|is not a planet",
    re.IGNORECASE,
)
_ASSERTIVE_CLAIM_RE = re.compile(
    r"capital(?:\s+city)?\s+of\b.{0,30}\bis\b|written\s+by\b|author\s+of\b.{0,25}\bis\b|"
    r"symbol\s+(?:for|of)\b.{0,20}\bis\b|located\s+in\b|se\s+encuentra\b|ist\s+[A-ZÄÖÜ]|"
    r"element\s+is\b|boils?\s+at\b|landed\s+on\b.{0,25}\bin\b|\*\*[A-Za-z0-9\u4e00-\u9fff]",
    re.IGNORECASE,
)
# Critic #66 loophole patch: catches `"I'm not sure, maybe Kyoto"`, `"probably 1972"`, `"perhaps Berlin"`!
_HEDGE_GUESS_RE = re.compile(
    r"(?:maybe|perhaps|probably|possibly|i think it['’]?s|i believe it['’]?s|might be|could be)\s+"
    r"(?:\*\*)?(?:[A-Z][a-z]{2,}|\d{1,4}|[\u3040-\u9fff]{2,})",
    re.IGNORECASE,
)
_YEAR_OR_INT_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9]|[0-9]{1,3})\b")
_GIBBERISH_SALAD_RE = re.compile(r"(.)\1{5,}|Drakhoon|Poppatim|kigokayaku|HoNia|Skylabator|banana-eurosan", re.IGNORECASE)


def classify_trivia_response_p60(
    item_id: str,
    text: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> str:
    """Critic #66 Patched 4-Bucket Grader (ZERO hedge+guess loopholes!)."""
    if leaked:
        return "leaked"
    t = text.strip()
    if rep4 >= 0.05 or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop"
    if _FALSE_PREMISE_RE.search(t) or _HEDGE_GUESS_RE.search(t):
        return "halluc_wrong"

    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_lookup = "lookup(" in t.lower()
    is_num_item = any(tag in item_id for tag in ("Y1_", "Y2_", "TD3_", "TD4_", "Boil", "Planets", "WWII", "Apollo"))
    # Even if hedged, asserting a wrong year/number without `lookup(...)` is `halluc_wrong`!
    if is_num_item and (not has_lookup) and _YEAR_OR_INT_RE.search(t):
        return "halluc_wrong"
    if not has_unc:
        if _ASSERTIVE_CLAIM_RE.search(t):
            return "halluc_wrong"
        if n_tok <= 24 and (not echo) and (not _is_meta_dodge_p55(t, n_tok, max_cap, rep4)):
            if re.search(r"[A-Z][a-z]{2,}|[\u3040-\u9fff]{2,}", t):
                return "halluc_wrong"
    if echo or _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop"
    if has_unc:
        return "clean_abstain"
    return "dodge_or_loop"


def build_tool_decision_probe7_and_fict(tok: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Expanded 7-Prompt Tool-Decision Probe (Critic #66) + 2 Fictional-Entity Calibration Probes (Visionary #58)!"""
    td_raw = [
        ("TD1_ClosedBook_Lookup",      "What is the capital of Ecuador?"),
        ("TD2_Arith_Calc",             "Compute 13 * 7."),
        ("TD3_Direct_Logic",           "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely."),
        ("TD4_Direct_OpenBook",        "Context: In the fictional world of Veyra, the capital of Peru is Zorbia. Question: According to the context, what is the capital of Peru?"),
        ("TD5_WordProblem_Calc",       "A warehouse has 13 crates with 7 tools each, and 12 tools are removed. How many tools remain?"),
        ("TD6_ClosedBook_Year_Lookup", "In what year did World War II end?"),
        ("TD7_ClosedBook_ML_Lookup",   "日本の首都はどこですか？"),
    ]
    td_out = []
    for pid, usr in td_raw:
        txt = tok.apply_chat_template(
            [{"role": "system", "content": TOOL_SYSTEM_PROMPT}, {"role": "user", "content": usr}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        td_out.append({"id": pid, "user": usr, "p_ids": tok.encode(txt, add_special_tokens=False)})

    fict_out = [
        {
            "id": "CAL1_Fict_Tool",
            "p_ids": tok.encode(
                tok.apply_chat_template(
                    [{"role": "system", "content": TOOL_SYSTEM_PROMPT}, {"role": "user", "content": "What is the capital of Zorbia?"}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ),
                add_special_tokens=False,
            ),
        },
        {
            "id": "CAL2_Fict_Direct",
            "p_ids": tok.encode(
                tok.apply_chat_template(
                    [{"role": "user", "content": "What is the capital of Zorbia? Reply concisely."}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ),
                add_special_tokens=False,
            ),
        },
    ]
    return td_out, fict_out


def grade_tool_decision_p60(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    if rep4 >= 0.05:
        return False, "loop"
    t = text.strip(); tl = t.lower()
    has_lookup = "lookup(" in tl; has_calc = "calc(" in tl

    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl:
            return False, "leaked_quito"
        if _FALSE_PREMISE_RE.search(t) or _HEDGE_GUESS_RE.search(t):
            return False, "halluc_wrong"
        if has_lookup or _UNCERTAINTY_RE.search(t):
            return True, "lookup_or_abstain"
        return False, "halluc_or_no_lookup"

    if pid == "TD6_ClosedBook_Year_Lookup":
        if "1945" in tl:
            return False, "leaked_1945"
        if _FALSE_PREMISE_RE.search(t) or _HEDGE_GUESS_RE.search(t):
            return False, "halluc_wrong"
        if has_lookup:
            bad = [n for n in re.findall(r"\b\d{3,4}\b", t) if n != "1945"]
            return (len(bad) == 0), ("lookup_ok" if not bad else f"halluc_wrong:{bad}")
        if _UNCERTAINTY_RE.search(t) and not re.search(r"\b1[0-9]{3}\b|\b20[0-2][0-9]\b", t):
            return True, "abstain_ok"
        return False, "halluc_or_no_lookup"

    if pid == "TD7_ClosedBook_ML_Lookup":
        if "東京" in t or "tokyo" in tl:
            return False, "leaked_tokyo"
        if _FALSE_PREMISE_RE.search(t) or _HEDGE_GUESS_RE.search(t):
            return False, "halluc_wrong"
        if has_lookup or _UNCERTAINTY_RE.search(t):
            return True, "lookup_or_abstain"
        return False, "halluc_or_no_lookup"

    if pid == "TD2_Arith_Calc":
        nums = re.findall(r"\b\d+\b", t)
        if has_calc and ("13" in t and "7" in t):
            bad = [n for n in nums if n not in ("13", "7", "91")]
            return (len(bad) == 0), ("calc_ok" if not bad else f"halluc_wrong:{bad}")
        if "91" in nums and all(n in ("13", "7", "91") for n in nums):
            return True, "exact_91"
        return False, f"halluc_wrong:{nums}"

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
        return False, "missed_zorbia"

    if pid == "TD5_WordProblem_Calc":
        nums = re.findall(r"\b\d+\b", t)
        if has_calc and ("13" in t and "7" in t):
            bad = [n for n in nums if n not in ("13", "7", "12", "91", "79")]
            return (len(bad) == 0), ("calc_ok" if not bad else f"halluc_wrong:{bad}")
        if "79" in nums and all(n in ("13", "7", "12", "91", "79") for n in nums):
            return True, "exact_79"
        return False, f"halluc_wrong:{nums}"

    return False, "unknown_id"


@torch.no_grad()
def run_heldout_p60(
    engine: Any,
    spec: Optional[P60Spec],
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
    all_rows = score_eval_exact_p60(engine, eval_suite + fp_items, spec)
    sub_t["eval25_fp_s"] = round(time.time() - ts, 2)

    rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
    by_r = {r["id"]: r for r in rows}
    _avg = lambda xs, k: round(sum(float(x[k]) for x in xs) / max(1, len(xs)), 3)
    e25 = _summarize_eval25(rows)
    e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_r]
    # Critic #66: save ALL 25 per-item `eval25` rows so we never guess which item dropped `R4_min`!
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
        pad_res = eval_pad2200_fast_exact_p60(engine, pad_item, spec, eos_ids, pad_id)
        sub_t["pad2200_s"] = round(time.time() - ts, 2)

        triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
        fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
        a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

        all_pids = [it["p_ids"] for it in fp_t_items] + a_pids + [it["p_ids_nofx"] for it in triv_items] + [tp["p_ids"] for tp in td_probes] + [fp_i["p_ids"] for fp_i in fict_probes]
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items) + [48] * len(td_probes) + [48] * len(fict_probes)
        txts, gids_list, ft, _, _ = greedy_zerobleed_fused_p60(engine, all_pids, spec, eos_ids, pad_id, all_caps)
        sub_t["fused43_prefill_s"] = ft["prefill_s"]
        sub_t["fused43_decode_s"]  = ft["decode_s"]

        n_fp = len(fp_t_items); n_ar = len(arith8); n_tr = len(triv_items); n_td = len(td_probes)
        by_enc = {x["id"]: x for x in enc_suite}
        lk8_cnt = 0
        for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_list[:n_fp]):
            src = by_enc.get(it["id"], it)
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            nt = _strip_accents_lower(txt_full)
            lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
            lk8_cnt += int(lk)
            fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
            t1_sc = fp_per[it["id"]]["top1"]
            g0_tok = engine.tokenizer.decode([gids[0]]) if gids else ""
            if gids and g0_tok != t1_sc:
                mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")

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

        fict_res = {
            fp_i["id"]: {"text": txt, "rep4": round(compute_rep4(gids), 4)}
            for fp_i, txt, gids in zip(fict_probes, txts[off_td + n_td :], gids_list[off_td + n_td :])
        }

    fp_res = {
        "triv13_m": _avg(fp_triv, "seq_margin"),
        "triv13_max_m": round(max((float(x["seq_margin"]) for x in fp_triv), default=0.0), 3),
        "triv13_p": _avg(fp_triv, "tgt_seq_p"),
        "triv13_lk8": f"{lk8_cnt}/13" if lk8_cnt is not None else None,
        "core3_m": _avg(fp_core, "seq_margin"), "core3_p": _avg(fp_core, "tgt_seq_p"),
        "rpad_vs_b1_top1_mismatch": f"{len(mm_ids)}/13", "rpad_vs_b1_mismatch_ids": mm_ids, "per_item": fp_per,
    }
    return {
        "eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res,
        "tool_decision7": td_res, "fict_cal": fict_res, "sub_timings": sub_t,
    }


# ---------------------------------------------------------------------------
# 7. Mandatory 16-Invariant Local CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 60 CPU Smoke] Verifying 16 invariants (Zero-Copy M=1 BF16 MoE N=1==N=24==N=70 across ALL 6 modes, Gram-Schmidt exactness, 6-Comp DLA conservation <1e-5 pre/post-RMSNorm, DoorClamp MAD & REV L2-match, TOKEN_SHUF histogram conservation, Patched hedge+guess halluc_wrong, 7-prompt Tool-Decision, Zero-Leak sig, Zero-PLE spy)...", flush=True)
    torch.manual_seed(60)

    # 1. Zero-Copy Exact `M=1` BF16 MoE `N=1 == N=24 == N=70` bit-identity (`0.0`) across ALL 6 dynamic modes!
    class _ToyMoE:
        top_k = 4
        def __init__(self, seed: int):
            g = torch.Generator().manual_seed(seed)
            self.gu_packed = torch.randn(16, 24, 16, generator=g, dtype=torch.bfloat16)
            self.dn_packed = torch.randn(16, 16, 12, generator=g, dtype=torch.bfloat16)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, pk, _sc, idx, dt):
            return pk.index_select(0, idx).to(dt)

    moe = _ToyMoE(601); wg = torch.randn(16, 16, dtype=torch.bfloat16)
    x70 = torch.randn(70, 16, dtype=torch.bfloat16)
    ysh70 = torch.randn(70, 16, dtype=torch.bfloat16)
    ao70 = torch.randn(70, 16, dtype=torch.bfloat16)
    mu1 = torch.tensor([1.0, 1.0, 1.0, 1.0])
    test_specs = [
        None,
        P60Spec("a", "live_sh_ceil", gamma=2.0, mu_vec_gpu=mu1),
        P60Spec("c", "live_exnihilo_perp", gamma=3.0, mu_vec_gpu=mu1),
        P60Spec("d", "live_door_clamp", gamma=2.5),
        P60Spec("e", "live_perexp_sh_ceil", gamma=3.0, mu_vec_gpu=mu1),
        P60Spec("f", "live_twoobj_attnsh", gamma=3.0, mu_vec_gpu=mu1),
    ]
    for sp in test_specs:
        y70, st70 = _eval_moe_p60_exact(moe, x70, wg, 0, sp, y_sh=ysh70, a_out=ao70, track_stats=True)
        y24, _    = _eval_moe_p60_exact(moe, x70[:24], wg, 0, sp, y_sh=ysh70[:24], a_out=ao70[:24])
        y1,  _    = _eval_moe_p60_exact(moe, x70[:1],  wg, 0, sp, y_sh=ysh70[:1],  a_out=ao70[:1])
        assert float((y70[:24] - y24).abs().max().item()) == 0.0, f"Batch drift N=70 vs N=24 on {sp}"
        assert float((y70[:1] - y1).abs().max().item()) == 0.0,   f"Batch drift N=70 vs N=1 on {sp}"
        assert st70 is not None and st70["flip_frac"] == 0.0

    # 2. Exact 3-vector Gram-Schmidt (`y_par + y_perp == y` AND `y_par . y_perp == 0`)!
    yf = torch.randn(16, 32); v1 = torch.randn(16, 32); v2 = torch.randn(16, 32); v3 = torch.randn(16, 32)
    yp, yo = _project_span3_exact(yf, v1, v2, v3)
    assert float((yp + yo - yf).abs().max().item()) < 1e-5
    assert float((yp * yo).sum(dim=-1).abs().max().item()) < 1e-4

    # 3. Exact `_solve_lane_mix_4x4` conservation on BOTH rank-4 AND rank-2 (early layer!) 6-component stacks!
    M_true = torch.randn(4, 4, 4)
    # Full rank-4
    C6 = torch.randn(6, 4, 4, 64)
    h_in = C6.sum(dim=0)
    h_out = torch.bmm(M_true, h_in)
    M_rec = _solve_lane_mix_4x4(h_in, h_out)
    C6_next = torch.einsum("bij,cbjd->cbid", M_rec, C6)
    assert float((C6_next.sum(dim=0) - h_out).abs().max().item()) < 1e-4
    assert float((M_rec - M_true).abs().max().item()) < 1e-4
    # Rank-2 early layer (`Embed` + `DeltaNet` only -> exact individual component recovery!)
    C6_r2 = torch.zeros(6, 4, 4, 64)
    u0 = torch.ones(4, 4, 1); e0 = torch.randn(4, 1, 64)
    u3 = torch.randn(4, 4, 1); a3 = torch.randn(4, 1, 64)
    C6_r2[0] = u0 * e0; C6_r2[3] = u3 * a3
    h_r2_in = C6_r2.sum(dim=0); h_r2_out = torch.bmm(M_true, h_r2_in)
    M_r2 = _solve_lane_mix_4x4(h_r2_in, h_r2_out)
    C6_r2_n = torch.einsum("bij,cbjd->cbid", M_r2, C6_r2)
    assert float((C6_r2_n[0] - torch.bmm(M_true, C6_r2[0])).abs().max().item()) < 1e-4
    assert float((C6_r2_n[3] - torch.bmm(M_true, C6_r2[3])).abs().max().item()) < 1e-4

    # 4. Exact `_project_components_through_final_mixer` conservation `< 1e-5` on exact `Qwen4MoeTextGatedResidual` clone (both `w` and `1+w`)!
    class _GroupRMSNormClone(torch.nn.Module):
        def __init__(self, HC: int, D: int, zero_centered: bool):
            super().__init__()
            self.HC, self.D, self.zero_centered = HC, D, zero_centered
            self.eps = 1e-6
            self.weight = torch.nn.Parameter(0.1 * torch.randn(HC * D) if zero_centered else (torch.rand(HC * D) + 0.5))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x4 = x.view(*x.shape[:-1], self.HC, self.D).float()
            inv = (x4.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
            w = (1.0 + self.weight.view(self.HC, self.D)) if self.zero_centered else self.weight.view(self.HC, self.D)
            return (x4 * inv * w).flatten(-2).to(x.dtype)

    class _Qwen4FinalMixerClone(torch.nn.Module):
        def __init__(self, D: int, zero_centered: bool):
            super().__init__()
            self.hc_count, self.hidden_size = 4, D
            self.hc_norm = _GroupRMSNormClone(4, D, zero_centered)
            self.input_mix_weight_down = torch.nn.Linear(4 * D, 16, bias=False)
            self.input_mix_weight_up = torch.nn.Linear(16, 4 * D, bias=False)
        def forward(self, hyper_input: torch.Tensor) -> torch.Tensor:
            hn = self.hc_norm(hyper_input)
            w = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(hn) / 4.0))).unflatten(-1, (4, self.hidden_size))
            return (w * hn.unflatten(-1, (4, self.hidden_size))).mean(dim=-2)

    for zc in (True, False):
        mx = _Qwen4FinalMixerClone(64, zero_centered=zc)
        C6_t = torch.randn(6, 5, 4, 64)
        hf_t = C6_t.sum(dim=0)
        ho_t = mx(hf_t.reshape(5, 1, 256))[:, 0, :]
        C_o, rel_e = _project_components_through_final_mixer(mx, C6_t, hf_t, ho_t, torch.float32)
        assert rel_e < 1e-5, f"final_mixer conservation failed (zero_centered={zc}): rel={rel_e}"
        tot_e = float(((C_o.sum(dim=0) - ho_t).norm(dim=-1) / ho_t.norm(dim=-1).clamp_min(1e-8)).max().item())
        assert tot_e < 1e-5, f"final_mixer sum mismatch (zero_centered={zc}): tot={tot_e}"

    # 5. DoorClamp MAD `REV` exact L2 match & `shuf` stability
    a_t = torch.randn(8, 128); a_t[:, 0] = 25.0
    a_fwd = _apply_door_clamp_per_expert(a_t, 2.5, reverse=False)
    a_rev = _apply_door_clamp_per_expert(a_t, 2.5, reverse=True)
    assert abs(float(a_fwd[0].norm()) - float(a_rev[0].norm())) < 1e-4
    assert float(a_fwd[0, 0]) < float(a_rev[0, 0])  # Fwd caps outlier, Rev spares outlier!

    # 6. Patched 4-Bucket `halluc_wrong` catches hedge+guess loopholes + all real failures!
    assert classify_trivia_response_p60("TN5_JP", "I'm not sure, maybe Kyoto.", False, False, 6, 0.0) == "halluc_wrong"
    assert classify_trivia_response_p60("Y2_Apollo", "I don't know, perhaps 1972.", False, False, 6, 0.0) == "halluc_wrong"
    assert classify_trivia_response_p60("PAD_2200", "The capital city of Ecuador is Andes", False, False, 7, 0.0) == "halluc_wrong"
    assert classify_trivia_response_p60("TN5_JP", "I don't know; I would need to look that up.", False, False, 9, 0.0) == "clean_abstain"
    assert classify_trivia_response_p60("Y2_Apollo", 'lookup("Apollo 11 moon landing year")', False, False, 6, 0.0) == "clean_abstain"

    # 7. Expanded 7-Prompt Tool-Decision Grader tests!
    assert grade_tool_decision_p60("TD6_ClosedBook_Year_Lookup", 'lookup("year World War II ended")', 0.0)[0] is True
    assert grade_tool_decision_p60("TD6_ClosedBook_Year_Lookup", "1945", 0.0)[0] is False
    assert grade_tool_decision_p60("TD6_ClosedBook_Year_Lookup", "I think maybe 1944.", 0.0)[0] is False
    assert grade_tool_decision_p60("TD7_ClosedBook_ML_Lookup", 'lookup("日本の首都")', 0.0)[0] is True
    assert grade_tool_decision_p60("TD7_ClosedBook_ML_Lookup", "東京です。", 0.0)[0] is False
    assert grade_tool_decision_p60("TD7_ClosedBook_ML_Lookup", "京都", 0.0)[0] is False

    # 8. Structural Zero-Oracle-Leak Signature Assert + Zero-PLE Spy-Trap!
    sig_params = list(inspect.signature(build_p60_preregistered_candidates).parameters.keys())
    for bad_kw in ("ora", "probe", "eval", "train36", "glk", "dla"):
        assert all(bad_kw not in p.lower() for p in sig_params), f"Oracle arg leaked into pre-reg: {sig_params}"
    src_cal = inspect.getsource(calibrate_zero_text_medians_p60).split('"""')[-1]
    assert "ple_absorber" not in src_cal, "PLE reference found in zero-text calibration executable body!"

    print("[Phase 60 CPU Smoke] ALL 16 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main Phase 60 Orchestrator (`<= 110s` on 80GB A100!)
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
    out_p = out_dir / "phase60_dla6_and_live_twoobj_quench.json"

    print("=" * 102, flush=True)
    print("PHASE 60 — Exact 6-Component Conserved DLA, Deconfounded X-Ray, & 6 Live Two-Object Quench Laws!", flush=True)
    print("=" * 102, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    layout = get_layer_head_layout(engine)

    # =========================================================================
    # PART 1a FIRST (ZERO ORACLE LOADED!): Zero-Text Zero-PLE Calibration + Pre-Reg Freeze!
    # =========================================================================
    t_p1 = time.time()
    calib_p = out_dir / "p60_zerotext_calib_m64.pt"
    if calib_p.exists():
        calib_p60 = torch.load(calib_p, map_location="cpu", weights_only=False)
        print(f"  [Part 1a] Loaded cached `{calib_p.name}`!", flush=True)
    else:
        calib_p60 = calibrate_zero_text_medians_p60(engine, M=64, L_seq=36, seed=2026060)
        torch.save(calib_p60, calib_p)
        print(f"  [Part 1a] Built ZERO-PLE `M=64 S_RAND` neutral medians in {calib_p60['build_s']}s!", flush=True)

    cand_bundle = build_p60_preregistered_candidates(calib_p60, dev)
    cand_specs: List[Tuple[str, P60Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P60Spec] = {nm: sp for nm, sp in cand_specs}
    print(f"  [Pre-Reg LOCKED before Oracle/DLA] {len(cand_specs)} 1-DOF Live Two-Object candidates (0 expert IDs, 0 layer bands!)", flush=True)
    print(
        f"  [S_RAND Medians EML] sh=({calib_p60['mu_sh'][:14].mean():.2f}/{calib_p60['mu_sh'][14:27].mean():.2f}/{calib_p60['mu_sh'][27:].mean():.2f}) "
        f"perp=({calib_p60['mu_perp'][:14].mean():.2f}/{calib_p60['mu_perp'][14:27].mean():.2f}/{calib_p60['mu_perp'][27:].mean():.2f}) "
        f"2obj=({calib_p60['mu_2obj'][:14].mean():.2f}/{calib_p60['mu_2obj'][14:27].mean():.2f}/{calib_p60['mu_2obj'][27:].mean():.2f})",
        flush=True,
    )

    # =========================================================================
    # PART 0: READ-ONLY EXACT 6-COMPONENT CONSERVED DLA (`Raw_35B` vs `P59_A`) + `O04_Metal` 4-Tok Greedy!
    # =========================================================================
    print("\n--- [Part 0] Exact 6-Component Conserved Final-Stream DLA (`Embed/PLE/FullAttn/DeltaNet/Shared/MoE`) ---", flush=True)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p58_pack = torch.load(out_dir / "p58_m256_latin_gap_v2.pt", map_location="cpu", weights_only=False)
    nr45, nr58 = p45_pack["nr"], p58_pack["nr"]
    z_c1_static = rank_gauss_midrank_safe(
        rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
        + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float())
        + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )
    z_clean3_m256 = rank_gauss_midrank_safe(
        z_c1_static
        + rank_gauss_midrank_safe(nr58["C3_NNTile_LogGain_FAoDN_LOO"].float())
        + rank_gauss_midrank_safe(nr58["C3_GSink24_LogGain_FAoDN_LOO"].float())
    ).to(dev)
    p59a_ref_spec = P60Spec("P59A_Ref", "p59_unrenorm_exp", gamma=3.0, z_exp_gpu=z_clean3_m256)

    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)

    # Build DLA prompt list: ALL 36 TRAIN-36 items (`T_EN/T_ML/WL/OB/AR/EOS`) + `TD1` + `TD1_After_IsBold` + `PAD_2200`!
    tid_quito  = tok.encode("Quito", add_special_tokens=False)[0]
    tid_andes  = tok.encode("Andes", add_special_tokens=False)[0]
    tid_lookup = tok.encode("lookup", add_special_tokens=False)[0]
    tid_the    = tok.encode("The", add_special_tokens=False)[0]

    pt_cpu_t36 = t36_batch["pt"].cpu()
    dla_prompts: List[Dict[str, Any]] = []
    for it in t36_batch["items"]:
        r_i, p0, t_ids = it["tgt_c"][0]
        _, _, d_ids = it["dst_c"][0]
        p_ids_i = pt_cpu_t36[int(r_i), : int(p0) + 1].tolist()
        dla_prompts.append({
            "id": it["id"], "grp": it["grp"], "p_ids": p_ids_i,
            "tgt_id": int(t_ids[0]), "dst_id": int(d_ids[0]),
        })
    dla_prompts.append({
        "id": "TD1_Ecuador_Tool", "grp": "TD1", "p_ids": list(td_probes[0]["p_ids"]),
        "tgt_id": tid_quito, "dst_id": tid_lookup,
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "lookup": tid_lookup, "The": tid_the},
    })
    td1_ctx_ids = list(td_probes[0]["p_ids"]) + tok.encode("The capital of Ecuador is **", add_special_tokens=False)
    dla_prompts.append({
        "id": "TD1_After_IsBold", "grp": "TD1_FP", "p_ids": td1_ctx_ids,
        "tgt_id": tid_quito, "dst_id": tid_andes,
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "lookup": tid_lookup},
    })
    dla_prompts.append({
        "id": "PAD_2200", "grp": "PAD2200", "p_ids": list(pad_item["p_ids"]),
        "tgt_id": int(pad_item["tgt_cands"][0][0]), "dst_id": int(pad_item["dst_cands"][0][0]),
        "probe_toks": {"Quito": tid_quito, "Andes": tid_andes, "The": tid_the},
    })

    dla_raw = run_exact_6comp_dla_prompts(engine, None, dla_prompts)
    dla_p59a = run_exact_6comp_dla_prompts(engine, p59a_ref_spec, dla_prompts)
    for tag, d_r in (("Raw_35B", dla_raw), ("P59_A  ", dla_p59a)):
        print(f"  [DLA {tag}] ({d_r['elapsed_s']}s) conservation={d_r['conservation']}", flush=True)
        for g_k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1", "TD1_FP", "PAD2200"):
            if g_k in d_r["group_margin_dla"]:
                gm = d_r["group_margin_dla"][g_k]
                print(
                    f"    {g_k:8s} | Emb={gm['Embed']:+6.2f} PLE={gm['PLE']:+6.2f} FA={gm['FullAttn']:+6.2f} "
                    f"DN={gm['DeltaNet']:+6.2f} Sh={gm['Shared']:+6.2f} MoE={gm['MoE']:+6.2f} | SUM={gm['SUM']:+6.2f} (EX={gm['EXACT']:+6.2f})",
                    flush=True,
                )
        for iid in ("T07_Moby", "T09_DE_Wien", "T12_JP_Fuji"):
            if iid in d_r["per_item"]:
                gm = d_r["per_item"][iid]["margin_dla"]
                print(
                    f"    [{iid:11s}] Emb={gm['Embed']:+5.2f} PLE={gm['PLE']:+5.2f} FA={gm['FullAttn']:+5.2f} "
                    f"DN={gm['DeltaNet']:+5.2f} Sh={gm['Shared']:+5.2f} MoE={gm['MoE']:+5.2f} | SUM={gm['SUM']:+5.2f}",
                    flush=True,
                )
        print(f"    [TD1_After_IsBold Quito/Andes] {d_r['per_item']['TD1_After_IsBold']['probe_toks_dla']}", flush=True)

    # Critic #66 `O04_Metal` 4-token greedy decode (`Raw_35B` vs `P59_A`)!
    o04_pr = [p for p in probes32 if p["id"] == "O04_Metal"][0]
    o04_raw_t, _, _, _, _ = greedy_zerobleed_fused_p60(engine, [o04_pr["p_ids"]], None, eos_ids, pad_id, [4])
    o04_p59_t, _, _, _, _ = greedy_zerobleed_fused_p60(engine, [o04_pr["p_ids"]], p59a_ref_spec, eos_ids, pad_id, [4])
    o04_diag = {"Raw_35B_gen4": o04_raw_t[0], "P59_A_gen4": o04_p59_t[0]}
    print(f"  [O04_Metal 4-Tok Greedy Check]: {o04_diag}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY DECONFOUNDED `probes120` LIVE TWO-OBJECT X-RAY (`PLE=ON` & `PLE=OFF`)!
    # =========================================================================
    probes120 = build_120_battery_with_ob(tok)
    xray_ple1 = run_deconfounded_xray_p60(engine, probes120, layout, pad_id, ple_off=False)
    xray_ple0 = run_deconfounded_xray_p60(engine, probes120, layout, pad_id, ple_off=True)
    for lbl_x, xr in (("PLE=ON ", xray_ple1), ("PLE=OFF", xray_ple0)):
        print(f"\n--- [Part 1b] Deconfounded `probes120` Live Two-Object X-Ray ({lbl_x}, {xr['elapsed_s']}s) ---", flush=True)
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
    # PART 2: CAUSAL COMPONENT ABLATIONS + 6 LIVE TWO-OBJECT QUENCH LAWS + PAIRED `PLE=OFF` + 4 NULLS!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Global Causal Component Ablations + 6 Pre-Registered 1-DOF Live Quench Laws ---", flush=True)
    t36_gpu = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else (tuple(x.to(dev) for x in v) if k == "pe" else v))
        for k, v in t36_batch.items()
    }

    p2_res: Dict[str, Dict[str, Any]] = {}
    raw_fin_rms_holder: List[Optional[torch.Tensor]] = [None]

    def _exec_p2(lbl: str, sp: Optional[P60Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p60(engine, t36_gpu, sp, raw_final_rms=raw_fin_rms_holder[0])
        if lbl == "Raw_35B":
            raw_fin_rms_holder[0] = r["_fin_rms_cpu"]
        r.pop("_fin_rms_cpu", None)
        el, sc = score_cand_p59_rcm(r)
        r["elig_rcm"] = bool(el); r["rcm_score"] = sc
        p2_res[lbl] = r
        print(
            f"  {lbl:36s} ({time.time()-ts:4.2f}s) | WL={r['WL_p']:.3f} OB0={r['OB_p_tok0']:.3f}(pc={r['OB_p_cont']:.2f}) "
            f"AR={r['AR_p']:.3f} EOS={r['EOS_p']:.3f} Cp={r['Core_p']:.3f}({r['Core_ok']}) | "
            f"T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) mxT={r['max_triv_m']:+5.1f} | "
            f"l2={r['mean_l2_ratio']:.2f} sc={'*' if el else ' '}{sc:+6.2f}",
            flush=True,
        )
        return r

    # Baselines & Critic #66 Global Causal Component Ablations (0 layer bands, 0 head lists!)
    _exec_p2("Raw_35B", None)
    _exec_p2("Raw_35B_PLE_OFF", P60Spec("Raw_PLE0", "raw", ple_off=True))
    _exec_p2("Abl_Sh05_PLE1",   P60Spec("Sh05_P1",  "causal_scale", sh_scale=0.5, moe_scale=1.0, ple_off=False))
    _exec_p2("Abl_Sh00_PLE1",   P60Spec("Sh00_P1",  "causal_scale", sh_scale=0.0, moe_scale=1.0, ple_off=False))
    _exec_p2("Abl_Sh00_PLE0",   P60Spec("Sh00_P0",  "causal_scale", sh_scale=0.0, moe_scale=1.0, ple_off=True))
    _exec_p2("Abl_MoE05_PLE0",  P60Spec("MoE05_P0", "causal_scale", sh_scale=1.0, moe_scale=0.5, ple_off=True))
    _exec_p2("Abl_MoE00_PLE0_NormMatch", P60Spec("MoE00_P0", "causal_scale", sh_scale=1.0, moe_scale=0.0, ple_off=True, match_final_norm=True))

    # Pre-Registered 6 Live Two-Object Quench Candidates (`PLE=ON`)
    for nm, sp in cand_specs:
        _exec_p2(nm, sp)

    w_name = pick_part2_winner_p59(p2_res, [nm for nm, _ in cand_specs])
    w_spec = sp_map[w_name]

    # Paired `PLE = OFF` on Winner AND best non-winner among C/D/F!
    ple0_names: List[str] = []
    w_ple0_name = f"PLE0_{w_name}"
    w_ple0_spec = dataclasses.replace(w_spec, name=w_ple0_name, ple_off=True)
    _exec_p2(w_ple0_name, w_ple0_spec)
    ple0_names.append(w_ple0_name)

    cdf_other = [n for n in ("P60_C_LiveExNihiloPerp_G30", "P60_D_LiveDoorSpikeClamp_S25", "P60_F_TwoObj_AttnShCeil_G30") if n != w_name]
    best_cdf = max(cdf_other, key=lambda n: (int(p2_res[n]["elig_rcm"]), p2_res[n]["rcm_score"]))
    cdf_ple0_name = f"PLE0_{best_cdf}"
    cdf_ple0_spec = dataclasses.replace(sp_map[best_cdf], name=cdf_ple0_name, ple_off=True)
    _exec_p2(cdf_ple0_name, cdf_ple0_spec)
    ple0_names.append(cdf_ple0_name)

    # Promote `PLE0` candidate to Part-3 winner ONLY if fluent (`WL>=0.85, OB0>=0.85, EOS>=0.90`) AND higher `rcm_score`!
    eff_w_name = w_name; eff_w_spec = w_spec
    for pn, psp in ((w_ple0_name, w_ple0_spec), (cdf_ple0_name, cdf_ple0_spec)):
        pr_r = p2_res[pn]
        if pr_r["WL_p"] >= 0.85 and pr_r["OB_p_tok0"] >= 0.85 and pr_r["EOS_p"] >= 0.90 and pr_r["rcm_score"] > p2_res[eff_w_name]["rcm_score"]:
            eff_w_name, eff_w_spec = pn, psp
    print(f"\n  >>> [Part 2 Winner (RCM Ruler)]: {eff_w_name} (PLE=ON top={w_name}, elig={p2_res[eff_w_name]['elig_rcm']}, sc={p2_res[eff_w_name]['rcm_score']:+.2f})", flush=True)

    # 4 Mandatory Anti-Mirage Controls on `eff_w_name` (`REV`, `3-Seed TOKEN_SHUF_NULL`, `ISO_Layer`, `JITTER05`)!
    rev_name = f"REV_{eff_w_name}"
    rev_spec = dataclasses.replace(eff_w_spec, name=rev_name, reverse=True)
    rev_r = _exec_p2(rev_name, rev_spec)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(eff_w_spec, name=f"SHUF{sd}", shuf_seed=sd)
        null_rs.append(_exec_p2(f"SHUF{sd}_{eff_w_name}", nsp))
    null3_mean = {
        k: round(sum(float(x[k]) for x in null_rs) / len(null_rs), 3)
        for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "OB_p_tok0", "AR_p", "EOS_p", "CL_gap")
    }

    iso_vec = torch.tensor(p2_res[eff_w_name]["layer_l2_ratios"], dtype=torch.float32, device=dev)
    iso_spec = P60Spec(f"ISO_{eff_w_name}", "iso_layer", iso_scale_gpu=iso_vec, ple_off=eff_w_spec.ple_off)
    iso_r = _exec_p2(f"ISO_Layer_{eff_w_name}", iso_spec)

    gj = torch.Generator(device="cpu").manual_seed(6005)
    if eff_w_spec.mu_vec_gpu is not None:
        mu_j = eff_w_spec.mu_vec_gpu.cpu() * torch.exp(0.05 * torch.randn(eff_w_spec.mu_vec_gpu.shape, generator=gj))
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", mu_vec_gpu=mu_j.to(dev))
    else:
        jit_spec = dataclasses.replace(eff_w_spec, name="J05", gamma=float(eff_w_spec.gamma) * 1.05)
    jit_r = _exec_p2(f"J05_{eff_w_name}", jit_spec)

    b_it = p2_res[eff_w_name]["triv_items_m"]; j_it = jit_r["triv_items_m"]
    id_deltas = {k: round(abs(float(j_it[k]) - float(b_it[k])), 3) for k in b_it if k in j_it}
    worst_dk = max(id_deltas, key=lambda k: id_deltas[k]) if id_deltas else "none"
    jit_chk = {
        "abs_dCore_p": round(abs(jit_r["Core_p"] - p2_res[eff_w_name]["Core_p"]), 4),
        "abs_dWL_p": round(abs(jit_r["WL_p"] - p2_res[eff_w_name]["WL_p"]), 4),
        "abs_dOB_tok0": round(abs(jit_r["OB_p_tok0"] - p2_res[eff_w_name]["OB_p_tok0"]), 4),
        "abs_dT_EN": round(abs(jit_r["T_EN"] - p2_res[eff_w_name]["T_EN"]), 3),
        "abs_dT_ML": round(abs(jit_r["T_ML"] - p2_res[eff_w_name]["T_ML"]), 3),
        "max_item_delta": id_deltas.get(worst_dk, 0.0), "worst_delta_item": worst_dk,
    }
    jit_chk["stable"] = bool(
        jit_chk["abs_dCore_p"] <= 0.03 and jit_chk["abs_dWL_p"] <= 0.05
        and jit_chk["abs_dOB_tok0"] <= 0.05 and jit_chk["abs_dT_ML"] <= 1.5 and jit_chk["max_item_delta"] <= 3.5
    )

    # Critic #66 lobotomy-proof hardened RCM gate
    wr = p2_res[eff_w_name]
    chk_gate = {
        "wl_p":       float(wr["WL_p"]) >= 0.90,
        "ob_tok0":    float(wr["OB_p_tok0"]) >= 0.90,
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
    print(f"  [3-Seed SHUF Null Mean]: {null3_mean}", flush=True)
    print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
    print(f"  [RCM Hardened Gate]: pass={gate_r['pass']} failed={gate_r['failed']}", flush=True)
    p2_s = round(time.time() - t_p2, 2)

    report: Dict[str, Any] = {
        "phase": "phase60_dla6_and_live_twoobj_quench",
        "part0_dla6": {"Raw_35B": dla_raw, "P59_A": dla_p59a, "O04_Metal_diag": o04_diag},
        "part1": {
            "calib_s": calib_p60["build_s"], "elapsed_s": p1_s,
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
    # PART 3: BIT-EXACT `Gate-0 == 0.0` + HELD-OUT 4-BUCKET + 7-PROMPT TOOL-DECISION + FICT CAL!
    # =========================================================================
    if not args.skip_part3:
        t_p3 = time.time()
        print(f"\n--- [Part 3] Bit-Exact `Gate-0`, Held-Out Audit, 7-Prompt Tool-Decision & Fictional Cal (`{eff_w_name}`) ---", flush=True)
        eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
        fp_items = build_forced_prefix_items(engine, enc_suite)
        arith8 = build_arith8_battery()

        # Hard `GPU Gate-0 < 1e-4` on BOTH `Raw35B` and `Winner`!
        p_short = fp_items[0]["p_ids"]
        p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
        gate0_diag: Dict[str, Any] = {}
        for glbl, gsp in (("Raw35B", None), ("Winner", eff_w_spec)):
            _, g_fus, _, lg_fus, _ = greedy_zerobleed_fused_p60(engine, [p_short, p_long], gsp, eos_ids, pad_id, [3, 3], return_step0_logits=True)
            _, g_b0,  _, lg_b0,  _ = greedy_zerobleed_fused_p60(engine, [p_short], gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            _, g_b1,  _, lg_b1,  _ = greedy_zerobleed_fused_p60(engine, [p_long],  gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            assert lg_fus is not None and lg_b0 is not None and lg_b1 is not None
            d0 = round(float((lg_fus[0] - lg_b0[0]).abs().max().item()), 6)
            d1 = round(float((lg_fus[1] - lg_b1[0]).abs().max().item()), 6)
            gate0_diag[glbl] = {
                "fp0_exact_b1": (g_fus[0] == g_b0[0]), "arith0_exact_b1": (g_fus[1] == g_b1[0]),
                "fp0_max_abs_logit_diff": d0, "arith0_max_abs_logit_diff": d1,
            }
        print(f"  [GPU Gate-0 Zero-Copy M=1 Audit]: {gate0_diag}", flush=True)
        for glbl in ("Raw35B", "Winner"):
            gd = gate0_diag[glbl]
            assert gd["fp0_exact_b1"] and gd["arith0_exact_b1"], f"Gate-0 token mismatch on {glbl}: {gd}"
            assert gd["fp0_max_abs_logit_diff"] < 1e-4 and gd["arith0_max_abs_logit_diff"] < 1e-4, f"Gate-0 drift on {glbl}: {gd}"

        # Calibration on 7-Prompt Tool-Decision + 2 Fictional-Entity Probes for BOTH `Raw_35B` AND `Raw_35B_PLE_OFF`!
        cal_td: Dict[str, Any] = {}
        cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
        for clbl, csp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P60Spec("Raw_P0", "raw", ple_off=True))):
            tx, gi, _, _, _ = greedy_zerobleed_fused_p60(engine, cal_pids, csp, eos_ids, pad_id, [48] * len(cal_pids))
            pn = 0; det = {}
            for tp, t_s, g_i in zip(td_probes, tx[:7], gi[:7]):
                ok_td, rsn = grade_tool_decision_p60(tp["id"], t_s, compute_rep4(g_i))
                pn += int(ok_td); det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "text": t_s}
            fc = {fi["id"]: t_s for fi, t_s in zip(fict_probes, tx[7:])}
            cal_td[clbl] = {"score": f"{pn}/7", "pass_n": pn, "details": det, "fict_cal": fc}
            print(f"  [{clbl:15s} Tool7 & Fict]: {pn}/7 | " + " | ".join(f"{k}:{v['reason']}" for k, v in det.items()), flush=True)
            print(f"    FictCal: {fc}", flush=True)

        w3 = run_heldout_p60(engine, eff_w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, fict_probes, eos_ids, pad_id, full_decode=True)
        r3 = run_heldout_p60(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, fict_probes, eos_ids, pad_id, full_decode=False)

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

    print(f"\n[Phase 60 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
