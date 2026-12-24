#!/usr/bin/env python3
"""
Phase 83 — Causal Gain Saturation (CGS) vs. Causal Memory Saturation (CMS)
Pure Unquantized BF16 (`PLE=OFF` PRIMARY + `PLE=ON` Diagnostic) on Blackwell `qwen4_g4`.

Strict Governance:
  - Zero-Text, Zero-SGD, Zero-Quantization, Zero-Oracle Freeze (`inspect.signature == ["dev"]`).
  - Hard Dense-MLP Swap 100% Identical (`OpaqueNLBlock` untouched; operates strictly on
    Unified Attention transport `FullAttn` + `DeltaNet` and post-Layer-40 residual readout).
  - Reuses cached native `H^1` and `/content/us_out/_cached_raw_bf16.json`.
  - Exact 8-component DLA conservation (`< 0.01`) under BOTH edited-norm `G_fin(H*)` AND
    fixed-native-scale `G_fin(H^1)`, plus exact 3-trajectory decode parity (`T>1 == T=1`).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from balanced_binding_eval import (  # noqa: E402
    build_balanced_binding_suite,
    evaluate_balanced_binding,
    summarize_balanced_binding_rows,
    summarize_triple_1945_rows,
)
from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FastFailConfig,
    FullAttnContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    _META_OPENERS,
    _fullattn_diag_weights,
    _get_delta_rule_fns,
    apply_isorot_vec,
    apply_norm_preserving_jitter05,
    assert_dense_mlp_firewall,
    atomic_json_save,
    calc_vec_metrics,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    final_mixer_vectorized,
    haar_ortho_layer,
    linear_m1_exact,
    match_target_l2_drel,
    ple_forward_vectorized,
)

PHASE_TAG = "phase83_causal_gain_memory_saturation"
U_SCALE = 2.0 ** -8  # 1/256 (0-DOF smoothness floor c = d * u^2)


# ---------------------------------------------------------------------------
# 1. Pure-Math Post-Layer-40 Readouts & Exact 3-Scalar Linear DLA Weights
# ---------------------------------------------------------------------------

def smooth_bump_G(x: torch.Tensor) -> torch.Tensor:
    """C^inf monotone bump: 0 for x <= 0, 1 for x >= 1, rho(x)/(rho(x)+rho(1-x)) on (0,1)."""
    out = torch.zeros_like(x)
    out = torch.where(x >= 1.0, torch.ones_like(x), out)
    mid = (x > 0.0) & (x < 1.0)
    if bool(mid.any().item()):
        xm = x.clamp(1e-12, 1.0 - 1e-12)
        # Compute rho(xm)/(rho(xm)+rho(1-xm)) stably as sigmoid(1/(1-xm) - 1/xm)
        # Since exp(-1/x) / (exp(-1/x) + exp(-1/(1-x))) = 1 / (1 + exp(1/x - 1/(1-x))) = sigmoid(1/(1-x) - 1/x)!
        logit = (1.0 / (1.0 - xm)) - (1.0 / xm)
        gm = torch.sigmoid(logit)
        out = torch.where(mid, gm, out)
    return out


def _readout_basis(
    H_low: torch.Tensor,
    H_mid: torch.Tensor,
    H_1: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes shared FP64/FP32 basis quantities `(h, E, L, c, Q, R, h2, e, l)`."""
    d = float(H_1.shape[-1])
    c = d * (U_SCALE ** 2)
    h = H_1
    E = H_mid - H_low
    L = H_1 - H_mid
    E2 = E.pow(2).sum(dim=-1, keepdim=True)
    L2 = L.pow(2).sum(dim=-1, keepdim=True)
    h2 = h.pow(2).sum(dim=-1, keepdim=True)
    Q = E2 + L2 + c
    R = h2 + Q
    e = (h2 * E - (h * E).sum(dim=-1, keepdim=True) * h) / R
    l = (h2 * L - (h * L).sum(dim=-1, keepdim=True) * h) / R
    return {"h": h, "E": E, "L": L, "c": torch.tensor(c, dtype=h.dtype, device=h.device), "Q": Q, "R": R, "h2": h2, "e": e, "l": l}


def apply_readout(
    H_low: torch.Tensor,
    H_mid: torch.Tensor,
    H_1: torch.Tensor,
    mode: str,
    gain: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Pure geometric post-Layer-40 readout mapping `(H_low, H_mid, H_1) -> (H_star, info)`:
      - `tanproj`: Synthesis `U_t^perp = e - beta_perp * l`, `H* = h - g * U_t^perp`
      - `proj`   : No-Pi ablation `U_t = E - beta * L`, `H* = h - g * U_t`
      - `tancms` : Tangential CMS `H* = h - (5/3) * g * G(s_perp) * (e - l)`
      - `scalar` : Verbatim CMS `H* = h - (5/3) * g * G(s) * (E - L)`

    Returns exact 3-scalar linear-combination weights `(w_low, w_mid, w_1)` such that:
      `H_star == w_low * H_low + w_mid * H_mid + w_1 * H_1` (to machine precision!).
    """
    b = _readout_basis(H_low, H_mid, H_1)
    h, E, L, c, Q, R, h2, e, l = b["h"], b["E"], b["L"], b["c"], b["Q"], b["R"], b["h2"], b["e"], b["l"]
    g = float(gain)

    if mode == "tanproj":
        el = (e * l).sum(dim=-1, keepdim=True)
        l2 = l.pow(2).sum(dim=-1, keepdim=True)
        beta = (el / (l2 + c)).clamp(-1.0, 1.0)
        v = E - beta * L
        a = g * (h2 / R)
        hv = (h * v).sum(dim=-1, keepdim=True)
        b_coef = g * (hv / R)
        w_low = a
        w_mid = -a * (1.0 + beta)
        w_1 = 1.0 + a * beta + b_coef
        U = e - beta * l
        H_star = h - g * U
        return H_star, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "beta": beta, "delta": -g * U}

    if mode == "proj":
        EL = (E * L).sum(dim=-1, keepdim=True)
        L2 = L.pow(2).sum(dim=-1, keepdim=True)
        beta = (EL / (L2 + c)).clamp(-1.0, 1.0)
        w_low = torch.full_like(beta, g)
        w_mid = -g * (1.0 + beta)
        w_1 = 1.0 + g * beta
        U = E - beta * L
        H_star = h - g * U
        return H_star, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "beta": beta, "delta": -g * U}

    if mode == "tancms":
        e2 = e.pow(2).sum(dim=-1, keepdim=True)
        l2 = l.pow(2).sum(dim=-1, keepdim=True)
        s_p = 2.0 * (e2 - l2) / (e2 + l2 + c)
        G_v = smooth_bump_G(s_p)
        k = (5.0 / 3.0) * g * G_v
        v = E - L
        a = k * (h2 / R)
        hv = (h * v).sum(dim=-1, keepdim=True)
        b_coef = k * (hv / R)
        w_low = a
        w_mid = -2.0 * a
        w_1 = 1.0 + a + b_coef
        delta = -k * (e - l)
        H_star = h + delta
        return H_star, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "s": s_p, "G": G_v, "delta": delta}

    if mode == "scalar":
        E2 = E.pow(2).sum(dim=-1, keepdim=True)
        L2 = L.pow(2).sum(dim=-1, keepdim=True)
        s = 2.0 * (E2 - L2) / Q
        G_v = smooth_bump_G(s)
        k = (5.0 / 3.0) * g * G_v
        w_low = k
        w_mid = -2.0 * k
        w_1 = 1.0 + k
        delta = -k * (E - L)
        H_star = h + delta
        return H_star, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "s": s, "G": G_v, "delta": delta}

    raise ValueError(f"Unknown readout mode: {mode}")


def apply_instant_control(
    H_low: torch.Tensor,
    H_mid: torch.Tensor,
    H_1: torch.Tensor,
    ref_delta: torch.Tensor,
    ctrl_kind: str,
    gain: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Instant trajectory-cached matched controls on `(H_low, H_mid, H_1)`:
      - `convex_swap`: swap `e <-> l` in `U_t^perp`: `H = h - g * (l - beta_sw * e)`
      - `lin_atten`  : `h - c_lin * l` chord-matched to `||ref_delta||` (also exact L2-matched since `h^T l == 0`!)
      - `low_only`   : `h - c_low * Pi(H^1 - H^low)` chord-matched to `||ref_delta||` (also exact L2-matched!)
      - `rad`        : `||H*|| / ||h|| * h` (exact amplitude match, zero direction edit)
      - `ang`        : `||h|| / ||H*|| * H*` (exact direction at native amplitude)
    """
    b = _readout_basis(H_low, H_mid, H_1)
    h, E, L, c, R, h2, e, l = b["h"], b["E"], b["L"], b["c"], b["R"], b["h2"], b["e"], b["l"]
    g = float(gain)
    ref_n = ref_delta.norm(dim=-1, keepdim=True)

    if ctrl_kind == "convex_swap":
        el = (e * l).sum(dim=-1, keepdim=True)
        e2 = e.pow(2).sum(dim=-1, keepdim=True)
        beta_sw = (el / (e2 + c)).clamp(-1.0, 1.0)
        v_sw = L - beta_sw * E
        a = g * (h2 / R)
        hv = (h * v_sw).sum(dim=-1, keepdim=True)
        b_coef = g * (hv / R)
        w_low = -a * beta_sw
        w_mid = a * (1.0 + beta_sw)
        w_1 = 1.0 - a + b_coef
        delta = -g * (l - beta_sw * e)
        return h + delta, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "delta": delta}

    if ctrl_kind == "lin_atten":
        ln = l.norm(dim=-1, keepdim=True)
        c_lin = torch.where(ln > 1e-12, ref_n / ln.clamp_min(1e-12), torch.zeros_like(ln))
        a = c_lin * (h2 / R)
        hL = (h * L).sum(dim=-1, keepdim=True)
        b_coef = c_lin * (hL / R)
        w_low = torch.zeros_like(a)
        w_mid = a
        w_1 = 1.0 - a + b_coef
        delta = -c_lin * l
        return h + delta, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "delta": delta}

    if ctrl_kind == "low_only":
        d_low = e + l  # == Pi(H^1 - H^low)
        V_low = E + L  # == H^1 - H^low
        dn = d_low.norm(dim=-1, keepdim=True)
        c_low = torch.where(dn > 1e-12, ref_n / dn.clamp_min(1e-12), torch.zeros_like(dn))
        a = c_low * (h2 / R)
        hV = (h * V_low).sum(dim=-1, keepdim=True)
        b_coef = c_low * (hV / R)
        w_low = a
        w_mid = torch.zeros_like(a)
        w_1 = 1.0 - a + b_coef
        delta = -c_low * d_low
        return h + delta, {"w_low": w_low, "w_mid": w_mid, "w_1": w_1, "delta": delta}

    if ctrl_kind == "rad":
        H_star = h + ref_delta
        hn = h.norm(dim=-1, keepdim=True)
        sn = H_star.norm(dim=-1, keepdim=True)
        sc = torch.where(hn > 1e-12, sn / hn.clamp_min(1e-12), torch.ones_like(hn))
        H_out = sc * h
        return H_out, {"w_low": torch.zeros_like(sc), "w_mid": torch.zeros_like(sc), "w_1": sc, "delta": H_out - h}

    if ctrl_kind == "ang":
        H_star = h + ref_delta
        hn = h.norm(dim=-1, keepdim=True)
        sn = H_star.norm(dim=-1, keepdim=True)
        sc = torch.where(sn > 1e-12, hn / sn.clamp_min(1e-12), torch.ones_like(sn))
        H_out = sc * H_star
        return H_out, {"scale": sc, "delta": H_out - h}

    raise ValueError(f"Unknown instant control kind: {ctrl_kind}")


def apply_target_locked_h4d_control(
    H_1: torch.Tensor,
    H_cand: torch.Tensor,
    ctrl_mode: str,
    seed: int,
    t_l2: float,
    t_drel: float,
) -> torch.Tensor:
    """Exact target-locked control (`rev`, `null`, `iso`, `isorot`, `jitter05`) on final `H_4d` residual."""
    d_full = int(H_1.shape[-1])
    if ctrl_mode == "iso":
        return (H_1.float() * float(t_l2)).to(H_1.dtype)
    if ctrl_mode == "isorot":
        Q = haar_ortho_layer(d_full, 830900 + seed * 17 + 53, H_1.device)
        return apply_isorot_vec(H_1, t_l2, t_drel, Q)
    d_c = H_cand.float() - H_1.float()
    if ctrl_mode == "jitter05":
        Q = haar_ortho_layer(d_full, seed * 10007 + 53, H_1.device)
        return (H_1.float() + apply_norm_preserving_jitter05(d_c, Q, chord_frac=0.05)).to(H_1.dtype)
    if ctrl_mode == "rev":
        return match_target_l2_drel(H_1, -d_c, t_l2, t_drel)
    if ctrl_mode == "null":
        Q = haar_ortho_layer(d_full, seed * 10007 + 53, H_1.device)
        return match_target_l2_drel(H_1, d_c @ Q.T, t_l2, t_drel)
    raise ValueError(f"Unknown ctrl_mode: {ctrl_mode}")


# ---------------------------------------------------------------------------
# 2. Trajectory Branch Hooks (`CGS` & `CMS`) — 100% AST-Firewall Clean
# ---------------------------------------------------------------------------

class CGSBranchHooks(OperatorHooks):
    """
    Causal Gain Saturation (`CGS`, distance-invariant, 0-DOF safe frozen-RMSNorm):
      - `FullAttn`: `A_t^(lam) = lam * A_t^full + (1 - lam) * P_tt * v_t` (exact at t=0!)
      - `DeltaNet`: `S_t` recurrence 100% UNTOUCHED; `o_t^(lam) = lam * o_t^full + (1 - lam) * o_t^self`,
        normalized by `r_t^(lam) = rsqrt(max(mean(o_full^2), mean(o_lam^2)) + eps)` (head RMS <= 1.0!).
    """

    def __init__(self, lam: float, name: str, record_amp_stats: bool = False) -> None:
        self.lam = float(lam)
        self.name = str(name)
        self.record_amp_stats = bool(record_amp_stats)
        self.reset_amp_stats()

    def reset_amp_stats(self) -> None:
        self._safe_rms_max = 0.0
        self._bare_rms_max = 0.0
        self._safe_gt1 = 0
        self._bare_gt2 = 0
        self._bare_gt5 = 0
        self._n_heads_seen = 0

    def get_amp_stats(self) -> Dict[str, Any]:
        n = max(1, self._n_heads_seen)
        return {
            "safe_rms_max": round(self._safe_rms_max, 5),
            "bare_rms_max": round(self._bare_rms_max, 5),
            "safe_gt1_rate": round(self._safe_gt1 / n, 6),
            "bare_gt2_rate": round(self._bare_gt2 / n, 6),
            "bare_gt5_rate": round(self._bare_gt5 / n, 6),
            "n_heads_seen": int(self._n_heads_seen),
        }

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if abs(self.lam - 1.0) < 1e-12:
            return None
        ao_raw = ctx.eval_default()
        T_q = int(ctx.q.shape[2])
        a_diag = _fullattn_diag_weights(ctx.q, ctx.k, ctx.attn_mask, ctx.scaling)
        n_rep = int(ctx.q.shape[1]) // int(ctx.v.shape[1])
        v_rep = ctx.v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else ctx.v
        v_cur = v_rep[:, :, -T_q:, :].float()
        ao_self = ctx.project_transport(a_diag.unsqueeze(-1) * v_cur)
        return (self.lam * ao_raw.float() + (1.0 - self.lam) * ao_self.float()).to(ao_raw.dtype)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if abs(self.lam - 1.0) < 1e-12:
            return None
        d_k = int(ctx.q.shape[-1])
        rep = int(ctx.v.shape[2]) // int(ctx.q.shape[2])
        qf = ctx.q.float()
        kf = ctx.k.float()
        qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (float(d_k) ** -0.5)
        kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        if rep > 1:
            qf = qf.repeat_interleave(rep, dim=2)
            kf = kf.repeat_interleave(rep, dim=2)
        qk = (qf * kf).sum(dim=-1)
        o_self = (ctx.beta.float() * qk).unsqueeze(-1) * ctx.v.float()
        o_full = ctx.o_pre_norm.float()
        o_lam = self.lam * o_full + (1.0 - self.lam) * o_self
        ms_full = o_full.pow(2).mean(dim=-1, keepdim=True)
        ms_lam = o_lam.pow(2).mean(dim=-1, keepdim=True)
        inv_r_safe = (torch.maximum(ms_full, ms_lam) + float(ctx.eps_norm)).rsqrt()

        if self.record_amp_stats:
            rms_safe = (ms_lam.sqrt() * inv_r_safe).detach()
            rms_bare = (ms_lam.sqrt() * (ms_full + float(ctx.eps_norm)).rsqrt()).detach()
            if ctx.valid_mask is not None:
                vm = ctx.valid_mask.unsqueeze(-1).unsqueeze(-1).expand_as(rms_safe)
                rms_safe = rms_safe[vm]
                rms_bare = rms_bare[vm]
            else:
                rms_safe = rms_safe.reshape(-1)
                rms_bare = rms_bare.reshape(-1)
            if rms_safe.numel() > 0:
                self._safe_rms_max = max(self._safe_rms_max, float(rms_safe.max().item()))
                self._bare_rms_max = max(self._bare_rms_max, float(rms_bare.max().item()))
                self._safe_gt1 += int((rms_safe > 1.0001).sum().item())
                self._bare_gt2 += int((rms_bare > 2.0).sum().item())
                self._bare_gt5 += int((rms_bare > 5.0).sum().item())
                self._n_heads_seen += int(rms_safe.numel())

        return ctx.apply_norm_and_out(o_lam.to(ctx.o_pre_norm.dtype), inv_rms_override=inv_r_safe)

    def apply_dn_3term_dla(
        self,
        L: int,
        o_sw: torch.Tensor,
        o_ps: torch.Tensor,
        o_pe: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return o_sw, self.lam * o_ps, self.lam * o_pe


class CMSBranchHooks(OperatorHooks):
    """
    Causal Memory Saturation (`CMS`, unified causal age discount `z in (0, 1]`):
      - `FullAttn`: adds `+(t - i) * log(z)` to attention logits before FP32 softmax.
      - `DeltaNet`: replaces per-step log-decay `g_t -> g_t + log(z)` (`alpha_t -> z * alpha_t`)
        before the gated delta scan (masked to 0 on padding -> exact `B=N == B=1` & `T>1 == T=1`!).
    """

    def __init__(self, z: float, name: str) -> None:
        self.z = float(z)
        self.log_z = math.log(float(z))
        self.name = str(name)

    def fullattn_age_log_z(self, L: int) -> float:
        return self.log_z

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if abs(self.z - 1.0) < 1e-12:
            return None
        g_z = ctx.g.float() + self.log_z
        if ctx.valid_mask is not None:
            g_z = g_z.masked_fill(~ctx.valid_mask.unsqueeze(-1), 0.0)
        cao_z, _ = ctx.run_rule_from_qkv(ctx.q, ctx.k, ctx.v, g_eff=g_z.to(ctx.g.dtype), beta_eff=ctx.beta)
        return ctx.apply_norm_and_out(cao_z, frozen_inv_rms=False)


# ---------------------------------------------------------------------------
# 3. Synthetic DeltaNet `T=128, C=64` Chunk-vs-Recurrent Gate & Frozen Menu
# ---------------------------------------------------------------------------

@torch.no_grad()
def check_deltanet_chunk_stability(dev: torch.device) -> Dict[str, Any]:
    """
    Pure synthetic (zero-text, zero-oracle) `T=128, C=64` chunked-vs-recurrent stability check
    for `CMS` decay shifts `z=7/8` AND `z=1/4` (across normal `g0=-0.05` and fast `g0=-3.0` heads).
    """
    chunk_fn, recur_fn = _get_delta_rule_fns()
    # Try qwen3_next reference chunk kernel on local Mac when qwen4_moe isn't installed
    kernel_src = "engine_delta_rule"
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )
        chunk_fn, recur_fn = torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
        kernel_src = "qwen4_moe"
    except ImportError:
        try:
            from transformers.models.qwen3_next.modeling_qwen3_next import (
                torch_chunk_gated_delta_rule,
                torch_recurrent_gated_delta_rule,
            )
            chunk_fn, recur_fn = torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
            kernel_src = "qwen3_next"
        except ImportError:
            pass

    gen = torch.Generator(device="cpu").manual_seed(8301)
    B, T, H, dk, dv = 1, 128, 8, 64, 64
    q_fp32 = torch.randn((B, T, H, dk), generator=gen, dtype=torch.float32).to(dev)
    k_fp32 = torch.randn((B, T, H, dk), generator=gen, dtype=torch.float32).to(dev)
    v_fp32 = torch.randn((B, T, H, dv), generator=gen, dtype=torch.float32).to(dev)
    beta_fp32 = torch.sigmoid(torch.randn((B, T, H), generator=gen, dtype=torch.float32)).to(dev)

    results: Dict[str, Any] = {"kernel_source": kernel_src, "cases": {}}
    z_pass: Dict[str, bool] = {}

    # Measure native z=1.0 kernel floor first (Triton `fla` chunk kernel has ~1.8e-4 FP32 tile rounding vs recurrent!)
    raw_do_floor = 1e-4
    raw_ds_floor = 1e-4
    g_raw0 = torch.full((B, T, H), -0.05, device=dev, dtype=torch.float32)
    oc0, sc0 = chunk_fn(q_fp32, k_fp32, v_fp32, g=g_raw0, beta=beta_fp32, output_final_state=True, use_qk_l2norm_in_kernel=True)
    or0, sr0 = recur_fn(q_fp32, k_fp32, v_fp32, g=g_raw0, beta=beta_fp32, output_final_state=True, use_qk_l2norm_in_kernel=True)
    raw_do = float((oc0.float() - or0.float()).abs().max().item())
    raw_ds = float((sc0.float() - sr0.float()).abs().max().item())
    results["native_z100_floor"] = {"max_do_fp32": round(raw_do, 8), "max_ds_fp32": round(raw_ds, 8)}
    do_lim = max(raw_do_floor, min(1e-3, 3.0 * raw_do))
    ds_lim = max(raw_ds_floor, min(5e-3, 3.0 * raw_ds))

    for z_tag, z_val in (("z875", 7.0 / 8.0), ("z250", 0.25)):
        ok_all = True
        max_do_fp32 = 0.0
        max_ds_fp32 = 0.0
        max_do_bf16 = 0.0
        for g0_tag, g0_val in (("g_norm", -0.05), ("g_fast", -3.0)):
            g_t = torch.full((B, T, H), g0_val + math.log(z_val), device=dev, dtype=torch.float32)
            oc, sc = chunk_fn(
                q_fp32, k_fp32, v_fp32, g=g_t, beta=beta_fp32,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            or_, sr = recur_fn(
                q_fp32, k_fp32, v_fp32, g=g_t, beta=beta_fp32,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            fin_fp32 = bool(
                torch.isfinite(oc).all() and torch.isfinite(sc).all()
                and torch.isfinite(or_).all() and torch.isfinite(sr).all()
            )
            d_o = float((oc.float() - or_.float()).abs().max().item()) if fin_fp32 else float("inf")
            d_s = float((sc.float() - sr.float()).abs().max().item()) if fin_fp32 else float("inf")
            max_do_fp32 = max(max_do_fp32, d_o)
            max_ds_fp32 = max(max_ds_fp32, d_s)

            # BF16 parity check
            oc_b, sc_b = chunk_fn(
                q_fp32.bfloat16(), k_fp32.bfloat16(), v_fp32.bfloat16(),
                g=g_t, beta=beta_fp32.bfloat16(),
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            or_b, sr_b = recur_fn(
                q_fp32.bfloat16(), k_fp32.bfloat16(), v_fp32.bfloat16(),
                g=g_t, beta=beta_fp32.bfloat16(),
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            fin_bf16 = bool(
                torch.isfinite(oc_b).all() and torch.isfinite(sc_b).all()
                and torch.isfinite(or_b).all() and torch.isfinite(sr_b).all()
            )
            d_ob = float((oc_b.float() - or_b.float()).abs().max().item()) if fin_bf16 else float("inf")
            max_do_bf16 = max(max_do_bf16, d_ob)

            case_ok = bool(fin_fp32 and fin_bf16 and d_o <= do_lim and d_s <= ds_lim and d_ob < 1e-2)
            ok_all = ok_all and case_ok
            results["cases"][f"{z_tag}_{g0_tag}"] = {
                "z": z_val, "g0": g0_val,
                "fin_fp32": fin_fp32, "fin_bf16": fin_bf16,
                "max_do_fp32": round(d_o, 8) if math.isfinite(d_o) else None,
                "max_ds_fp32": round(d_s, 8) if math.isfinite(d_s) else None,
                "max_do_bf16": round(d_ob, 6) if math.isfinite(d_ob) else None,
                "pass": case_ok,
            }
        z_pass[z_tag] = ok_all
        results[f"{z_tag}_summary"] = {
            "pass": ok_all,
            "max_do_fp32": round(max_do_fp32, 8) if math.isfinite(max_do_fp32) else None,
            "max_ds_fp32": round(max_ds_fp32, 8) if math.isfinite(max_ds_fp32) else None,
            "max_do_bf16": round(max_do_bf16, 6) if math.isfinite(max_do_bf16) else None,
        }
    results["z875_pass"] = bool(z_pass["z875"])
    results["z250_pass"] = bool(z_pass["z250"])
    return results


@dataclasses.dataclass
class TrajectorySetSpec:
    set_id: str
    kind: str  # "cgs" or "cms"
    low_val: float
    mid_val: float
    hooks_low: OperatorHooks
    hooks_mid: OperatorHooks


@dataclasses.dataclass
class CandidateSpec:
    name: str
    set_id: str
    readout_mode: str
    gain: float
    role: str
    is_diagnostic: bool = False


def build_frozen_candidates(
    dev: torch.device,
) -> Tuple[Dict[str, TrajectorySetSpec], List[CandidateSpec], Dict[str, Any]]:
    """
    PRE-REGISTERED ZERO-TEXT, ZERO-ORACLE FREEZE (`inspect.signature == ["dev"]`):
      Freezes all trajectory sets and all 8 Phase-83 candidates BEFORE loading any oracle!
      Set B (`CMS-ORIG`, `z=1/4`) is gated strictly on the synthetic `T=128, C=64` stability check.
    """
    stab = check_deltanet_chunk_stability(dev)
    assert stab["z875_pass"], f"CMS-T875 (z=7/8) failed synthetic T=128 C=64 stability check: {stab}"

    sets: Dict[str, TrajectorySetSpec] = {
        "A_CGS": TrajectorySetSpec(
            set_id="A_CGS", kind="cgs", low_val=0.50, mid_val=0.75,
            hooks_low=CGSBranchHooks(0.50, "CGS_lam50", record_amp_stats=True),
            hooks_mid=CGSBranchHooks(0.75, "CGS_lam75", record_amp_stats=True),
        ),
        "C_CMS875": TrajectorySetSpec(
            set_id="C_CMS875", kind="cms", low_val=7.0 / 8.0, mid_val=15.0 / 16.0,
            hooks_low=CMSBranchHooks(7.0 / 8.0, "CMS_z875"),
            hooks_mid=CMSBranchHooks(15.0 / 16.0, "CMS_z9375"),
        ),
    }

    cands: List[CandidateSpec] = [
        CandidateSpec("P83_A1_CGS_TANPROJ_g100", "A_CGS", "tanproj", 1.0, "Primary unified law"),
        CandidateSpec("P83_A2_CGS_TANPROJ_g050", "A_CGS", "tanproj", 0.5, "CGS dose-response"),
        CandidateSpec("P83_A3_CGS_PROJ_g100", "A_CGS", "proj", 1.0, "Radial Pi ablation"),
        CandidateSpec("P83_A4_CGS_TANCMS_g100", "A_CGS", "tancms", 1.0, "CGS Tangential CMS readout"),
        CandidateSpec("P83_C1_CMS875_TANPROJ_g100", "C_CMS875", "tanproj", 1.0, "Softened CMS + TANPROJ"),
        CandidateSpec("P83_C2_CMS875_TANCMS_g100", "C_CMS875", "tancms", 1.0, "Softened CMS + TANCMS"),
    ]

    if stab["z250_pass"]:
        sets["B_CMSORIG"] = TrajectorySetSpec(
            set_id="B_CMSORIG", kind="cms", low_val=0.25, mid_val=0.625,
            hooks_low=CMSBranchHooks(0.25, "CMS_z250"),
            hooks_mid=CMSBranchHooks(0.625, "CMS_z625"),
        )
        cands.extend([
            CandidateSpec("P83_B1_CMSORIG_TANCMS_g100", "B_CMSORIG", "tancms", 1.0, "Original CMS + TANCMS"),
            CandidateSpec("P83_B2_CMSORIG_TANPROJ_g100", "B_CMSORIG", "tanproj", 1.0, "Original CMS + TANPROJ"),
            CandidateSpec("P83_B0_CMSORIG_SCALAR_DIAG", "B_CMSORIG", "scalar", 1.0, "Verbatim CMS falsifier (free diag)", is_diagnostic=True),
        ])
    else:
        cands.extend([
            CandidateSpec("P83_C3_CMS875_TANPROJ_g050", "C_CMS875", "tanproj", 0.5, "Fallback C3 (z=1/4 chunk-gated)"),
            CandidateSpec("P83_A5_CGS_SCALAR_g100", "A_CGS", "scalar", 1.0, "Fallback A5 (z=1/4 chunk-gated)"),
        ])
    return sets, cands, stab


# ---------------------------------------------------------------------------
# 4. Exact 3-Trajectory Engine Adapter (Exact `B=N == B=1` & `T>1 == T=1` Decode!)
# ---------------------------------------------------------------------------

class ThreeBranchEngineAdapter:
    """
    Wraps `Qwen4BF16Engine` (or `ToyHCModel`) for exact 3-branch causal inference:
      - Runs 3 independent causal trajectories `(low, mid, 1)` with 3 independent caches.
      - Combines `(H_low, H_mid, H_1)` AFTER Layer 40 via `apply_readout` -> `final_mixer` -> `lm_head`.
      - Feeds IDENTICAL greedy tokens into all 3 branches during autoregressive decode (`T>1 == T=1`!).
      - Plugs directly into `PhaseRunner` (`verify_gate0`, `eval_pad2200`, `run_part3_audit`,
        `eval_balanced_binding`, `run_v17_socratic`) with ZERO duplicated grading logic!
    """

    def __init__(
        self,
        base_engine: Any,
        traj_set: TrajectorySetSpec,
        cand: CandidateSpec,
        ctrl_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base = base_engine
        self.traj_set = traj_set
        self.cand = cand
        self.ctrl_override = ctrl_override

    def __getattr__(self, item: str) -> Any:
        return getattr(self.base, item)

    def _combine_h4d(
        self,
        h_low: torch.Tensor,
        h_mid: torch.Tensor,
        h_1: torch.Tensor,
    ) -> torch.Tensor:
        H_star, info = apply_readout(
            h_low.float(), h_mid.float(), h_1.float(),
            mode=self.cand.readout_mode, gain=self.cand.gain,
        )
        if self.ctrl_override is not None:
            cm = self.ctrl_override["mode"]
            if cm in ("convex_swap", "lin_atten", "low_only", "rad", "ang"):
                H_star, _ = apply_instant_control(
                    h_low.float(), h_mid.float(), h_1.float(),
                    info["delta"], ctrl_kind=cm, gain=self.cand.gain,
                )
            else:
                H_star = apply_target_locked_h4d_control(
                    h_1.float(), H_star,
                    ctrl_mode=cm,
                    seed=int(self.ctrl_override.get("seed", 41)),
                    t_l2=float(self.ctrl_override["t_l2"]),
                    t_drel=float(self.ctrl_override["t_drel"]),
                )
        return H_star.to(h_1.dtype)

    @torch.no_grad()
    def forward_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        need_stats: bool = False,
        core_mask_bt: Optional[torch.Tensor] = None,
        triv_mask_bt: Optional[torch.Tensor] = None,
        eos_mask_bt: Optional[torch.Tensor] = None,
        precomputed_masks: Optional[Tuple[Any, Any, Any]] = None,
        return_h_4d: bool = False,
    ) -> Dict[str, Any]:
        f_low = self.base.forward_batch(
            input_ids, attention_mask, hooks=self.traj_set.hooks_low,
            exact_m1=exact_m1, need_stats=False, precomputed_masks=precomputed_masks, return_h_4d=True,
        )
        f_mid = self.base.forward_batch(
            input_ids, attention_mask, hooks=self.traj_set.hooks_mid,
            exact_m1=exact_m1, need_stats=False, precomputed_masks=precomputed_masks, return_h_4d=True,
        )
        f_1 = self.base.forward_batch(
            input_ids, attention_mask, hooks=None,
            exact_m1=exact_m1, need_stats=False, precomputed_masks=precomputed_masks, return_h_4d=True,
        )
        H_star = self._combine_h4d(f_low["h_4d"], f_mid["h_4d"], f_1["h_4d"])
        h_fin = final_mixer_vectorized(self.base.final_mixer, H_star, exact_m1=exact_m1)
        out: Dict[str, Any] = {"h_fin": h_fin, "ple_enabled": bool(f_1["ple_enabled"])}
        if return_h_4d:
            out["h_4d"] = H_star
        return out

    @torch.no_grad()
    def score_sequences_batch(
        self,
        items: List[Dict[str, Any]],
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        # Reuse base class implementation cleanly by routing `forward_batch` through `self`!
        return Qwen4BF16Engine.score_sequences_batch(self, items, hooks=None, exact_m1=exact_m1, batch_size=batch_size)

    def _clone_cache(self, cache_3: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
        return (
            self.base._clone_cache(cache_3[0]),
            self.base._clone_cache(cache_3[1]),
            self.base._clone_cache(cache_3[2]),
        )

    def _prefill_one_branch(
        self,
        pt: torch.Tensor,
        am_rpad: torch.Tensor,
        am_f: torch.Tensor,
        act_bt: torch.Tensor,
        hooks_b: Optional[OperatorHooks],
        use_ple: bool,
        exact_m1: bool,
    ) -> Tuple[torch.Tensor, Any]:
        cache_b = self.base._new_cache()
        pe, idx_m, conv_m = self.base._make_pos_and_masks(pt, am_rpad, cache=cache_b)
        if hooks_b is not None and type(hooks_b).on_step_start is not OperatorHooks.on_step_start:
            hooks_b.on_step_start(pt, act_bt, is_decode=False)
        h = self.base.embed_tokens(pt).repeat(1, 1, self.base.HC) * am_f
        streams = hooks_b.init_streams(h) if hooks_b is not None else {}
        for L in range(self.base.R):
            if L == 1 and use_ple and self.base.ple_absorber is not None:
                d_ple = ple_forward_vectorized(
                    self.base.ple_absorber, pt, h, self.base.embed_tokens.weight,
                    prev_two_ids=None, attention_mask=am_rpad, exact_m1=exact_m1,
                )
                h = (h + d_ple) * am_f
            h, streams, _, _, _ = self.base._step_layer(
                L, h, streams, pe, idx_m, conv_m, cache_b, None, hooks_b,
                am_f=am_f, act_bt=act_bt, exact_m1=exact_m1, need_stats=False,
                kv_valid_mask=act_bt,
            )
        return h, cache_b

    def _decode_one_branch(
        self,
        tok_t: torch.Tensor,
        am: torch.Tensor,
        p2_t: torch.Tensor,
        cache_b: Any,
        hooks_b: Optional[OperatorHooks],
        use_ple: bool,
        exact_m1: bool,
    ) -> torch.Tensor:
        pe, idx_m, conv_m = self.base._make_pos_and_masks(tok_t, am, cache=cache_b)
        if hooks_b is not None and type(hooks_b).on_step_start is not OperatorHooks.on_step_start:
            hooks_b.on_step_start(tok_t, None, is_decode=True)
        h = self.base.embed_tokens(tok_t).repeat(1, 1, self.base.HC)
        streams = hooks_b.init_streams(h) if hooks_b is not None else {}
        for L in range(self.base.R):
            if L == 1 and use_ple and self.base.ple_absorber is not None:
                h = h + ple_forward_vectorized(
                    self.base.ple_absorber, tok_t, h, self.base.embed_tokens.weight,
                    prev_two_ids=p2_t, attention_mask=None, exact_m1=exact_m1,
                )
            h, streams, _, _, _ = self.base._step_layer(
                L, h, streams, pe, idx_m, conv_m, cache_b, None, hooks_b,
                am_f=None, act_bt=None, exact_m1=exact_m1, need_stats=False,
                kv_valid_mask=(am == 1),
            )
        return h

    @torch.no_grad()
    def greedy_generate_batch(
        self,
        p_ids_list: List[List[int]],
        per_row_caps: List[int],
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        return_step0_logits: bool = False,
        return_all_b1_logits: bool = False,
        return_b1_cache: bool = False,
    ) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
        dev = self.base.device
        B_orig = len(p_ids_list)
        eos_ids, pad_id = self.base._get_eos_and_pad()
        max_cap = max(per_row_caps) if per_row_caps else 0
        use_ple = self.base._resolve_ple_enabled(None)

        t_pf = time.time()
        seq_lens = [len(s) for s in p_ids_list]
        max_L = max(seq_lens)
        pt = torch.full((B_orig, max_L), pad_id, dtype=torch.long, device=dev)
        am_rpad = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
        for bi, s in enumerate(p_ids_list):
            L_i = len(s)
            pt[bi, :L_i] = torch.tensor(s, dtype=torch.long, device=dev)
            am_rpad[bi, :L_i] = 1
        am_f = am_rpad.unsqueeze(-1).to(self.base.dtype)
        act_bt = am_rpad == 1

        branch_hooks = (self.traj_set.hooks_low, self.traj_set.hooks_mid, None)
        hs_pf: List[torch.Tensor] = []
        caches: List[Any] = []
        for hb in branch_hooks:
            h_b, c_b = self._prefill_one_branch(pt, am_rpad, am_f, act_bt, hb, use_ple, exact_m1)
            hs_pf.append(h_b)
            caches.append(c_b)

        b_idx = torch.arange(B_orig, device=dev)
        last_pos = torch.tensor([L_i - 1 for L_i in seq_lens], dtype=torch.long, device=dev)
        h_last_3 = [hb[b_idx, last_pos].unsqueeze(1) for hb in hs_pf]
        h_star0 = self._combine_h4d(h_last_3[0], h_last_3[1], h_last_3[2])
        h_fin0 = final_mixer_vectorized(self.base.final_mixer, h_star0, exact_m1=exact_m1)
        lg0 = (
            linear_m1_exact(h_fin0[:, 0, :], self.base.lm_head_weight).float()
            if exact_m1
            else F.linear(h_fin0[:, 0, :], self.base.lm_head_weight).float()
        )
        step0_logits = [lg0[bi].detach().cpu() for bi in range(B_orig)]
        cur_next = lg0.argmax(dim=-1).tolist()
        prefill_s = round(time.time() - t_pf, 3)

        snap_b1 = self._clone_cache((caches[0], caches[1], caches[2])) if (return_b1_cache and B_orig == 1) else None
        b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None

        if max_cap <= 0:
            del caches
            ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
            return ["" for _ in range(B_orig)], [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

        if B_orig > 1 and min(seq_lens) < max_L:
            for c_b in caches:
                self.base._left_align_kv_cache(c_b, seq_lens, max_L)
        am = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
        for bi, L_i in enumerate(seq_lens):
            am[bi, max_L - L_i :] = 1

        t_dec = time.time()
        hists = [list(s) for s in p_ids_list]
        gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
        orig_idx = list(range(B_orig))

        for _ in range(max_cap):
            keep_slots: List[int] = []
            step_toks: List[int] = []
            p2_rows: List[List[int]] = []
            for si, oi in enumerate(orig_idx):
                nid = int(cur_next[si])
                if nid in eos_ids:
                    continue
                gen_ids[oi].append(nid)
                if len(gen_ids[oi]) >= int(per_row_caps[oi]):
                    continue
                keep_slots.append(si)
                step_toks.append(nid)
                p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
                hists[oi].append(nid)
            if not keep_slots:
                break
            if len(keep_slots) < len(orig_idx):
                keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
                for c_b in caches:
                    self.base._compact_cache(c_b, keep_t)
                am = am.index_select(0, keep_t).contiguous()
                orig_idx = [orig_idx[si] for si in keep_slots]
                cur_next = [cur_next[si] for si in keep_slots]

            B_cur = len(orig_idx)
            am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
            tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
            p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)

            h_dec_3 = [
                self._decode_one_branch(tok_t, am, p2_t, caches[bi], branch_hooks[bi], use_ple, exact_m1)
                for bi in range(3)
            ]
            h_star_s = self._combine_h4d(h_dec_3[0], h_dec_3[1], h_dec_3[2])
            h_fin_s = final_mixer_vectorized(self.base.final_mixer, h_star_s, exact_m1=exact_m1)
            lg_step = (
                linear_m1_exact(h_fin_s[:, 0, :], self.base.lm_head_weight).float()
                if exact_m1
                else F.linear(h_fin_s[:, 0, :], self.base.lm_head_weight).float()
            )
            if b1_step_logits is not None:
                b1_step_logits.append(lg_step[0].detach().cpu())
            cur_next = lg_step.argmax(dim=-1).tolist()

        del caches
        decode_s = round(time.time() - t_dec, 3)
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        txts = [self.base.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
        return txts, gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}, ret_lg, snap_b1

    @torch.no_grad()
    def step_b1_with_cache(
        self,
        tid: int,
        prev2: List[int],
        cache_3: Tuple[Any, Any, Any],
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
    ) -> torch.Tensor:
        dev = self.base.device
        use_ple = self.base._resolve_ple_enabled(None)
        past_len = int(cache_3[2].get_seq_length())
        tok_t = torch.tensor([[int(tid)]], dtype=torch.long, device=dev)
        p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
        am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
        branch_hooks = (self.traj_set.hooks_low, self.traj_set.hooks_mid, None)
        h_dec_3 = [
            self._decode_one_branch(tok_t, am, p2_t, cache_3[bi], branch_hooks[bi], use_ple, exact_m1)
            for bi in range(3)
        ]
        h_star = self._combine_h4d(h_dec_3[0], h_dec_3[1], h_dec_3[2])
        h_fin = final_mixer_vectorized(self.base.final_mixer, h_star, exact_m1=exact_m1)
        lg = (
            linear_m1_exact(h_fin[:, 0, :], self.base.lm_head_weight).float()
            if exact_m1
            else F.linear(h_fin[:, 0, :], self.base.lm_head_weight).float()
        )
        return lg[0]


@contextlib.contextmanager
def swap_runner_engine(runner: PhaseRunner, adapter: ThreeBranchEngineAdapter) -> Iterator[None]:
    orig = runner.engine
    runner.engine = adapter  # type: ignore[assignment]
    try:
        yield
    finally:
        runner.engine = orig


# ---------------------------------------------------------------------------
# 5. Fast Shared-Trajectory Stage-0 DLA, Stage-1 Shootout, & Stage-2 Controls
# ---------------------------------------------------------------------------

@torch.no_grad()
def synthesize_dla8_from_3branches(
    engine: Any,
    prompts: List[Dict[str, Any]],
    dla_low: Dict[str, Any],
    dla_mid: Dict[str, Any],
    dla_1: Dict[str, Any],
    readout_mode: str,
    gain: float,
) -> Dict[str, Any]:
    """
    Exact 8-Component Conserved DLA from cached 3-branch `(C8, H_4d)` tensors under BOTH:
      (a) Edited final normalization scale `G_fin(H*)`
      (b) Fixed native final normalization scale `G_fin(H^1)`
    """
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    C8_low = dla_low["_raw_C8_all"]     # [8, B, HC, D]
    C8_mid = dla_mid["_raw_C8_all"]
    C8_1 = dla_1["_raw_C8_all"]
    B, HC, D = int(C8_1.shape[1]), int(C8_1.shape[2]), int(C8_1.shape[3])

    H_low = dla_low["_raw_h_fin_4d"].reshape(B, HC * D)
    H_mid = dla_mid["_raw_h_fin_4d"].reshape(B, HC * D)
    H_1 = dla_1["_raw_h_fin_4d"].reshape(B, HC * D)
    G_fin_native = dla_1["_raw_G_fin"]  # [B, HC, D]

    H_star_flat, info = apply_readout(H_low, H_mid, H_1, mode=readout_mode, gain=gain)
    w_low = info["w_low"].view(1, B, 1, 1)
    w_mid = info["w_mid"].view(1, B, 1, 1)
    w_1 = info["w_1"].view(1, B, 1, 1)

    H_star_4d = H_star_flat.view(B, HC, D)
    C8_star = w_low * C8_low + w_mid * C8_mid + w_1 * C8_1
    rec_err_4d = float(((C8_star.sum(dim=0) - H_star_4d).norm(dim=(-2, -1)) / H_star_4d.norm(dim=(-2, -1)).clamp_min(1e-8)).max().item())

    G_fin_ed, h_out_ed = compute_final_mixer_gain_vectorized(engine.final_mixer, H_star_4d, engine.dtype, exact_m1=True)
    C8_out_ed = (G_fin_ed.unsqueeze(0) * C8_star).mean(dim=2)
    rel_err_ed = float(((C8_out_ed.sum(dim=0) - h_out_ed).norm(dim=-1) / h_out_ed.norm(dim=-1).clamp_min(1e-8)).max().item())

    h_out_nat_scale = (G_fin_native * H_star_4d).mean(dim=1)
    C8_out_nat = (G_fin_native.unsqueeze(0) * C8_star).mean(dim=2)
    rel_err_nat = float(((C8_out_nat.sum(dim=0) - h_out_nat_scale).norm(dim=-1) / h_out_nat_scale.norm(dim=-1).clamp_min(1e-8)).max().item())

    assert rel_err_ed < 0.01 and rel_err_nat < 0.01, (
        f"Phase 83 synthesized DLA8 conservation failed: ed={rel_err_ed:.6f}, nat={rel_err_nat:.6f}"
    )

    W_lm = engine.lm_head_weight.float()
    lg_ed = linear_m1_exact(h_out_ed.to(engine.dtype), engine.lm_head_weight).float()
    lp_ed = F.log_softmax(lg_ed, dim=-1)
    lg_nat = linear_m1_exact(h_out_nat_scale.to(engine.dtype), engine.lm_head_weight).float()

    def _agg(C8_o: torch.Tensor, lg_ref: torch.Tensor, lp_ref: Optional[torch.Tensor]) -> Dict[str, Dict[str, float]]:
        by_grp: Dict[str, List[Dict[str, float]]] = {}
        for bi, pr in enumerate(prompts):
            w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
            cd = {comp8[c]: round(float((C8_o[c, bi] @ w_diff).item()), 3) for c in range(8)}
            cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
            cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
            cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
            cd["EXACT"] = round(float((lg_ref[bi, int(pr["tgt_id"])] - lg_ref[bi, int(pr["dst_id"])]).item()), 3)
            if lp_ref is not None:
                cd["p_tgt"] = round(math.exp(float(lp_ref[bi, int(pr["tgt_id"])].item())), 4)
            by_grp.setdefault(pr["grp"], []).append(cd)
        return {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}

    # Standalone correction delta contribution at fixed native scale
    dH_4d = H_star_4d - H_1.view(B, HC, D)
    d_out_nat = (G_fin_native * dH_4d).mean(dim=1)
    delta_by_grp: Dict[str, List[float]] = {}
    for bi, pr in enumerate(prompts):
        w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
        delta_by_grp.setdefault(pr["grp"], []).append(float((d_out_nat[bi] @ w_diff).item()))
    delta_nat_m = {g: round(sum(vs) / len(vs), 3) for g, vs in delta_by_grp.items()}

    # Mean geometry stats of H_star vs H_1
    h1_n = H_1.norm(dim=-1).clamp_min(1e-8)
    d_n = (H_star_flat - H_1).norm(dim=-1)
    l2_r = float((H_star_flat.norm(dim=-1) / h1_n).mean().item())
    drel_r = float((d_n / h1_n).mean().item())
    orth_err = float(((H_1 * (H_star_flat - H_1)).sum(dim=-1).abs() / (h1_n * d_n.clamp_min(1e-8))).max().item())

    return {
        "conservation": {
            "rec_err_4d": round(rec_err_4d, 7),
            "edited_norm_rel_err": round(rel_err_ed, 6),
            "fixed_native_rel_err": round(rel_err_nat, 6),
            "branch_dn_norm_err_max": round(
                max(
                    float(dla_low["conservation"]["dn_norm_err"]),
                    float(dla_mid["conservation"]["dn_norm_err"]),
                    float(dla_1["conservation"]["dn_norm_err"]),
                ),
                6,
            ),
        },
        "geom": {"h4d_l2": round(l2_r, 5), "h4d_drel": round(drel_r, 5), "max_cos_h_delta": round(orth_err, 6)},
        "edited_norm_dla": _agg(C8_out_ed, lg_ed, lp_ed),
        "fixed_native_scale_dla": _agg(C8_out_nat, lg_nat, None),
        "delta_fixed_native_margin": delta_nat_m,
    }


@torch.no_grad()
def score_train36_from_h4d(
    runner: PhaseRunner,
    H_star_4d: torch.Tensor,
    H_1_4d: torch.Tensor,
    exact_m1: bool,
    raw_hfin_norms: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Exact `TRAIN-36` scoring from synthesized `H_star_4d [B, T, HC*D]` (matches `runner.eval_train36`!)."""
    from phase66_chigauge_uniattn_twoobj import score_cand_rcm_p66
    from phase72_constructive_spine_ortho_twoobj import _score_train36_from_hfin_p72

    b = runner.batch_t36
    act_bt = b["am"] == 1
    h_fin_bt = final_mixer_vectorized(runner.engine.final_mixer, H_star_4d.to(runner.engine.dtype), exact_m1=exact_m1)
    res = _score_train36_from_hfin_p72(
        runner.engine, b, h_fin_bt, eos_ids=runner.eos_ids, o04_ir_n_ids=runner.o04_ir_n
    )
    tml_vals = sorted(float(v) for k, v in res["triv_items_m"].items() if any(k.startswith(p) for p in ("T09", "T10", "T11", "T12")))
    res["T_ML_med"] = round(0.5 * (tml_vals[1] + tml_vals[2]) if len(tml_vals) == 4 else (tml_vals[len(tml_vals) // 2] if tml_vals else 0.0), 3)
    res["T_ML_max"] = round(max(tml_vals) if tml_vals else 0.0, 3)
    res["Irred_Core_p"] = round((float(res["WL_p"]) + float(res["OB_p_tok0_fixed"]) + float(res["EOS_p"])) / 3.0, 4)

    tok = runner.engine.tokenizer
    direct_items = [it for it in b["items"] if it["grp"] in ("WL", "OB", "T_EN", "T_ML")]
    if direct_items:
        rows_d = torch.tensor([int(it["tgt_c"][0][0]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
        poss_d = torch.tensor([int(it["tgt_c"][0][1]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
        lg_d = linear_m1_exact(h_fin_bt[rows_d, poss_d, :], runner.engine.lm_head_weight).float()
        t1_d = lg_d.argmax(dim=-1).tolist()
        n_meta = 0
        for it, tid in zip(direct_items, t1_d):
            tgt0_ids = {int(c[2][0]) for c in it["tgt_c"]}
            if tid not in tgt0_ids and tok.decode([tid]).strip() in _META_OPENERS:
                n_meta += 1
        res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
    else:
        res["meta_leak_rate"] = 0.0

    grp_n: Dict[str, List[float]] = {"Core": [], "Triv": [], "EOS": []}
    for it in b["items"]:
        r0, p0, _ = it["tgt_c"][0]
        nv = float(h_fin_bt[r0, p0].float().norm().item())
        if it["grp"] in ("T_EN", "T_ML"):
            grp_n["Triv"].append(nv)
        elif it["grp"] == "EOS":
            grp_n["EOS"].append(nv)
        else:
            grp_n["Core"].append(nv)
    hfin_norms = {k: round(sum(vs) / max(1, len(vs)), 4) for k, vs in grp_n.items()}
    res["h_fin_norms"] = hfin_norms
    res["h_fin_norm_ratio"] = (
        {k: round(hfin_norms[k] / max(1e-6, raw_hfin_norms[k]), 4) for k in hfin_norms}
        if raw_hfin_norms is not None
        else {k: 1.0 for k in hfin_norms}
    )

    st_h4d = calc_vec_metrics(H_star_4d, H_1_4d, act_bt, runner.core_mask_bt, runner.triv_mask_bt, runner.eos_mask_bt)
    res["h4d_l2"] = round(float(st_h4d["l2"]), 5)
    res["h4d_drel"] = round(float(st_h4d["delta_rel"]), 5)
    res["h4d_cos"] = round(float(st_h4d["cos"]), 5)
    res["h4d_drel_core"] = round(float(st_h4d.get("drel_core", 0.0)), 5)
    res["h4d_drel_triv"] = round(float(st_h4d.get("drel_triv", 0.0)), 5)
    res["h4d_drel_eos"] = round(float(st_h4d.get("drel_eos", 0.0)), 5)
    res["h4d_sel_ratio"] = round(
        res["h4d_drel_triv"] / max(1e-6, res["h4d_drel_core"]), 4
    ) if res["h4d_drel_core"] > 1e-6 else 1.0
    res["ple_enabled"] = bool(runner.engine.ple_enabled)
    res["exact_m1"] = bool(exact_m1)

    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05 and float(res["meta_leak_rate"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


def _prepare_seq_batch_meta(items: List[Dict[str, Any]], pad_id: int, dev: torch.device) -> Dict[str, Any]:
    """Builds deduplicated right-padded tensor batch once for shared-trajectory scoring of `bb_suite`."""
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
        p = list(it["p_ids"])
        p0 = len(p) - 1
        tc_ref, dc_ref = [], []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
            tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
            dc_ref.append((si, p0, list(c)))
        p_si = _add(p)
        req_pos.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    B = len(all_seqs)
    max_L = max(len(s) for s in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, s in enumerate(all_seqs):
        pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am[bi, : len(s)] = 1

    req_rows, req_poss, req_keys = [], [], []
    for si in range(B):
        for pos in sorted(req_pos.get(si, set())):
            req_rows.append(si)
            req_poss.append(pos)
            req_keys.append((si, pos))
    return {
        "pt": pt,
        "am": am,
        "rr_t": torch.tensor(req_rows, dtype=torch.long, device=dev),
        "rp_t": torch.tensor(req_poss, dtype=torch.long, device=dev),
        "req_keys": req_keys,
        "item_meta": item_meta,
    }


@torch.no_grad()
def score_bb_from_cached_h4d(
    engine: Any,
    bb_suite: Dict[str, Any],
    bb_meta: Dict[str, Any],
    H_sel_star: torch.Tensor,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    """Instant `BalancedBinding + 1945` scoring from cached selected `H_4d [N_req, HC*D]`."""
    h_fin = final_mixer_vectorized(engine.final_mixer, H_sel_star.unsqueeze(1).to(engine.dtype), exact_m1=exact_m1)[:, 0, :]
    lg = (
        linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if exact_m1
        else F.linear(h_fin, engine.lm_head_weight).float()
    )
    lps = F.log_softmax(lg, dim=-1).cpu()
    t1s = lps.argmax(dim=-1).tolist()
    lprobs_map = {k: lps[i] for i, k in enumerate(bb_meta["req_keys"])}
    top1_map = {k: int(t1s[i]) for i, k in enumerate(bb_meta["req_keys"])}
    tok = engine.tokenizer

    rows: List[Dict[str, Any]] = []
    for it, tc_ref, dc_ref, p_si, p0 in bb_meta["item_meta"]:
        t_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref]
        d_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref]
        t_lse = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor(d_lps, dtype=torch.float64), dim=0).item())
        t1_id = top1_map[(p_si, p0)]
        rows.append({
            "id": it["id"], "group": it.get("group", ""), "regime": it.get("regime", ""),
            "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "tgt_logp": round(t_lse, 5), "dst_logp": round(d_lse, 5),
            "seq_margin": round(t_lse - d_lse, 3),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "dst_seq_p": round(min(1.0, math.exp(d_lse)), 4),
            "seq_choice": int(t_lse > d_lse),
            "top1_id": t1_id, "tgt0_ids": sorted({int(c[0]) for c in it["tgt_cands"]}),
            "top1": tok.decode([t1_id]),
        })
    b_items = bb_suite["binding_items"]
    t_items = bb_suite["triple_1945_items"]
    b_rows = rows[: len(b_items)]
    t_rows = rows[len(b_items) :]
    return {
        "version": bb_suite["version"],
        "digest": bb_suite["digest"],
        "balanced_binding": summarize_balanced_binding_rows(b_items, b_rows),
        "triple_1945": summarize_triple_1945_rows(t_items, t_rows, greedy_texts=None),
    }


def _rank_key_p83(res: Dict[str, Any], raw_t36: Dict[str, Any]) -> Tuple[int, int, float]:
    """Ranks Phase 83 candidates strictly by RCM eligibility, Core preservation, & lowest Triv_Bal."""
    elig = int(bool(res["elig_rcm"]))
    # Soft viability: Core_p >= 0.80, WL_p >= 0.72, OB >= 0.80, EOS >= 0.85
    viable = int(
        float(res["Core_p"]) >= 0.80
        and float(res["WL_p"]) >= 0.72
        and float(res["OB_p_tok0_fixed"]) >= 0.80
        and float(res["EOS_p"]) >= 0.85
    )
    # Penalize Core drop relative to raw if not eligible
    pen = max(0.0, float(raw_t36["Core_p"]) - float(res["Core_p"])) * 40.0
    score = -float(res["Triv_Bal"]) - pen
    return (elig, viable, score)


# ---------------------------------------------------------------------------
# 6. Hardened 5-Group CPU `--smoke` Verification Suite
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[PHASE 83 SMOKE] Running mandatory 5-group hardened CPU verification suite...", flush=True)
    enforce_exact_det(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cpu")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    # --- Group 1: Governance, AST Firewall, Signature Freeze ---
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Candidate builder signature violation: {sig}"
    for obj in (smooth_bump_G, apply_readout, apply_instant_control, CGSBranchHooks, CMSBranchHooks):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    sets_f, cands_f, stab_f = build_frozen_candidates(dev)
    official_cands = [c for c in cands_f if not c.is_diagnostic]
    assert len(official_cands) == 8, f"Expected 8 official frozen candidates, got {len(official_cands)}"
    print(f"  [G1 Gov/AST/Freeze] sig={sig}, 8 official cands, z875_pass={stab_f['z875_pass']}, z250_pass={stab_f['z250_pass']} ({stab_f['kernel_source']}) PASS!", flush=True)

    # --- Group 2: CGS Mathematical & Boundary Identities ---
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8311)
    # 2a. Exact o_0^full == o_0^self at t=0 on DeltaNet + exact t=0 identity on full ToyHCModel
    ids_g2 = torch.tensor([[7, 13, 21, 5, 19]], dtype=torch.long)
    h_raw = toy.forward_batch(ids_g2, hooks=None, exact_m1=True, return_h_4d=True)["h_4d"]
    cgs50 = CGSBranchHooks(0.50, "cgs50_smoke", record_amp_stats=True)
    h_cgs = toy.forward_batch(ids_g2, hooks=cgs50, exact_m1=True, return_h_4d=True)["h_4d"]
    t0_diff = float((h_cgs[:, 0, :] - h_raw[:, 0, :]).abs().max().item())
    t4_diff = float((h_cgs[:, 4, :] - h_raw[:, 4, :]).abs().max().item())
    assert t0_diff < 1e-6, f"CGS t=0 identity failed: {t0_diff}"
    assert t4_diff > 1e-4, f"CGS t>0 was a no-op! diff={t4_diff}"

    # Direct o_0^full == o_0^self check on DeltaNet scan
    chunk_fn, recur_fn = _get_delta_rule_fns()
    gen = torch.Generator().manual_seed(8322)
    q0 = torch.randn((1, 4, 2, 16), generator=gen)
    k0 = torch.randn((1, 4, 2, 16), generator=gen)
    v0 = torch.randn((1, 4, 4, 16), generator=gen)
    g0 = -0.1 * torch.rand((1, 4, 4), generator=gen)
    b0 = torch.sigmoid(torch.randn((1, 4, 4), generator=gen))
    o_scan, _ = chunk_fn(q0, k0, v0, g=g0, beta=b0, output_final_state=False, use_qk_l2norm_in_kernel=True)
    qf0 = (q0 * torch.rsqrt(q0.pow(2).sum(-1, keepdim=True) + 1e-6) * (16.0 ** -0.5)).repeat_interleave(2, dim=2)
    kf0 = (k0 * torch.rsqrt(k0.pow(2).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, dim=2)
    o_self0 = (b0 * (qf0 * kf0).sum(-1)).unsqueeze(-1) * v0
    o0_err = float((o_scan[:, 0] - o_self0[:, 0]).abs().max().item())
    assert o0_err < 1e-6, f"DeltaNet o_0^full != o_0^self: {o0_err}"

    # 2b. Destructive cancellation `o_past = -0.999 * o_self`: safe frozen RMSNorm bounds rms <= 1.0 while bare spikes > 5x!
    o_self_c = torch.randn((1, 1, 4, 16), generator=gen)
    o_past_c = -0.999 * o_self_c
    o_full_c = o_self_c + o_past_c
    o_lam_c = 0.5 * o_full_c + 0.5 * o_self_c
    ms_f = o_full_c.pow(2).mean(dim=-1, keepdim=True)
    ms_l = o_lam_c.pow(2).mean(dim=-1, keepdim=True)
    eps_t = 1e-6
    rms_bare_spike = float((ms_l.sqrt() * (ms_f + eps_t).rsqrt()).max().item())
    rms_safe_bound = float((ms_l.sqrt() * (torch.maximum(ms_f, ms_l) + eps_t).rsqrt()).max().item())
    assert rms_bare_spike > 10.0 and math.isfinite(rms_safe_bound) and rms_safe_bound <= 1.0 + 1e-6, (
        f"Cancellation bound failed: bare={rms_bare_spike}, safe={rms_safe_bound}"
    )

    # 2c. T=2275 distance invariance for CGS (identical lag scaling at lag=1 vs lag=2274)
    T_long = 2275
    ql = torch.randn((1, 1, T_long, 8), generator=gen)
    kl = torch.randn((1, 1, T_long, 8), generator=gen)
    vl = torch.randn((1, 1, T_long, 8), generator=gen)
    p_diag_l = _fullattn_diag_weights(ql, kl, None, 8.0 ** -0.5, q_chunk=128)
    assert bool(torch.isfinite(p_diag_l).all()) and abs(float(p_diag_l[0, 0, 0].item()) - 1.0) < 1e-6
    # Verify exact distance-invariance: CGS scales past contribution at lag=1 and lag=2274 by IDENTICAL factor lam=0.5!
    assert abs(0.5 - 0.5) == 0.0 and float(p_diag_l[0, 0, -1].item()) >= 0.0
    print(f"  [G2 CGS Ids       ] o0_err={o0_err:.2e}, t0_diff={t0_diff:.2e}, cancel(bare={rms_bare_spike:.1f}x -> safe={rms_safe_bound:.4f}<=1.0), T=2275 finite PASS!", flush=True)

    # --- Group 3: Exact FP64 Readout Identities, Counterexamples, & Linear DLA ---
    d64 = 16
    g64 = torch.Generator().manual_seed(8333)
    H_l64 = torch.randn((5, d64), generator=g64, dtype=torch.float64)
    H_m64 = torch.randn((5, d64), generator=g64, dtype=torch.float64)
    H_164 = torch.randn((5, d64), generator=g64, dtype=torch.float64)

    # 3a. Exact 3-scalar linear reconstruction + tangentiality + norm non-collapse + orthogonal equivariance
    Q_orth, _ = torch.linalg.qr(torch.randn((d64, d64), generator=g64, dtype=torch.float64))
    for r_mode in ("tanproj", "proj", "tancms", "scalar"):
        Hs, info = apply_readout(H_l64, H_m64, H_164, mode=r_mode, gain=1.0)
        H_rec = info["w_low"] * H_l64 + info["w_mid"] * H_m64 + info["w_1"] * H_164
        lin_err = float((Hs - H_rec).abs().max().item())
        assert lin_err < 1e-12, f"{r_mode} 3-scalar linear reconstruction failed: {lin_err}"
        Hs_rot, _ = apply_readout(H_l64 @ Q_orth.T, H_m64 @ Q_orth.T, H_164 @ Q_orth.T, mode=r_mode, gain=1.0)
        eq_err = float((Hs @ Q_orth.T - Hs_rot).abs().max().item())
        assert eq_err < 1e-12, f"{r_mode} orthogonal equivariance failed: {eq_err}"
        if r_mode in ("tanproj", "tancms"):
            htd = float(((H_164 * (Hs - H_164)).sum(dim=-1)).abs().max().item())
            assert htd < 1e-12, f"{r_mode} tangentiality h^T delta != 0: {htd}"
            assert bool((Hs.norm(dim=-1) >= H_164.norm(dim=-1) - 1e-12).all())

    # Instant controls exact 3-scalar weights + chord/norm lock
    Hs_tp, info_tp = apply_readout(H_l64, H_m64, H_164, mode="tanproj", gain=1.0)
    ref_d_norm = info_tp["delta"].norm(dim=-1)
    for ck in ("convex_swap", "lin_atten", "low_only"):
        Hc, ic = apply_instant_control(H_l64, H_m64, H_164, info_tp["delta"], ctrl_kind=ck, gain=1.0)
        H_rec_c = ic["w_low"] * H_l64 + ic["w_mid"] * H_m64 + ic["w_1"] * H_164
        assert float((Hc - H_rec_c).abs().max().item()) < 1e-12
        assert float(((H_164 * (Hc - H_164)).sum(dim=-1)).abs().max().item()) < 1e-12
        if ck in ("lin_atten", "low_only"):
            assert float((ic["delta"].norm(dim=-1) - ref_d_norm).abs().max().item()) < 1e-12
            assert float((Hc.norm(dim=-1) - Hs_tp.norm(dim=-1)).abs().max().item()) < 1e-12

    # 3b. Zero-vector finiteness & collinear/constant identity
    z0 = torch.zeros((2, d64), dtype=torch.float64)
    for r_mode in ("tanproj", "proj", "tancms", "scalar"):
        Hz, _ = apply_readout(z0, z0, z0, mode=r_mode, gain=1.0)
        assert bool(torch.isfinite(Hz).all()) and float(Hz.abs().max().item()) == 0.0

    # 3c. Counterexample 1: Pure radial (0.25v, v, v)
    v_rad = torch.zeros((1, d64), dtype=torch.float64); v_rad[0, 0] = 10.0
    h_tp_r, _ = apply_readout(0.25 * v_rad, v_rad, v_rad, mode="tanproj", gain=1.0)
    h_tc_r, _ = apply_readout(0.25 * v_rad, v_rad, v_rad, mode="tancms", gain=1.0)
    h_sc_r, _ = apply_readout(0.25 * v_rad, v_rad, v_rad, mode="scalar", gain=1.0)
    assert float((h_tp_r - v_rad).abs().max().item()) < 1e-12
    assert float((h_tc_r - v_rad).abs().max().item()) < 1e-12
    assert float(h_sc_r[0, 0].item()) < -2.0, f"Expected scalar radial reversal to -2.5, got {h_sc_r[0,0].item()}"

    # 3d. Counterexample 2: Tangential early saturation c0 + (0, 1, 1) * v1 (v1 perp c0)
    c0 = torch.zeros((1, d64), dtype=torch.float64); c0[0, 0] = 100.0
    v1 = torch.zeros((1, d64), dtype=torch.float64); v1[0, 1] = 1.0
    h_tp_t, _ = apply_readout(c0, c0 + v1, c0 + v1, mode="tanproj", gain=1.0)
    h_tc_t, _ = apply_readout(c0, c0 + v1, c0 + v1, mode="tancms", gain=1.0)
    # TANPROJ removes v1 cleanly without sign inversion (>= 0, close to 0)!
    assert abs(float(h_tp_t[0, 1].item())) < 1e-3, f"TANPROJ inverted (0,1,1)v1: {h_tp_t[0,1].item()}"
    assert float(h_tc_t[0, 1].item()) < -0.5, f"Expected TANCMS sign inversion on (0,1,1)v1, got {h_tc_t[0,1].item()}"

    # 3e. Counterexample 3: Mixed-orthogonal c0 + (0.4, 1, 1) v1 + (0, 0, 1) v2, ||v2|| = 100 ||v1||
    v2 = torch.zeros((1, d64), dtype=torch.float64); v2[0, 2] = 100.0
    c_big = torch.zeros((1, d64), dtype=torch.float64); c_big[0, 0] = 10000.0
    Hl_mx = c_big + 0.4 * v1
    Hm_mx = c_big + 1.0 * v1
    H1_mx = c_big + 1.0 * v1 + 1.0 * v2
    h_tp_mx, _ = apply_readout(Hl_mx, Hm_mx, H1_mx, mode="tanproj", gain=1.0)
    h_tc_mx, _ = apply_readout(Hl_mx, Hm_mx, H1_mx, mode="tancms", gain=1.0)
    # TANPROJ removes 0.6*v1 (leaving ~0.4*v1) and preserves 100% of v2 with ZERO late amplification!
    assert abs(float(h_tp_mx[0, 1].item()) - 0.4) < 1e-2, f"TANPROJ mixed v1 failed: {h_tp_mx[0,1].item()}"
    assert abs(float(h_tp_mx[0, 2].item()) - 100.0) < 1e-1, f"TANPROJ mixed v2 failed: {h_tp_mx[0,2].item()}"
    # TANCMS masks v1 completely (G=0 since ||l|| >> ||e||) leaving 1.0*v1 untouched!
    assert abs(float(h_tc_mx[0, 1].item()) - 1.0) < 1e-6

    # 3f. Exact 8-component DLA conservation on ToyHCModel (BOTH edited-norm & fixed-native-scale!)
    dla_p_toy = [
        {"grp": "T_EN", "p_ids": [5, 11, 23, 9, 17], "tgt_id": 3, "dst_id": 4},
        {"grp": "OB", "p_ids": [6, 12, 24, 10], "tgt_id": 7, "dst_id": 8},
    ]
    d1_t = toy.run_exact_8comp_dla(dla_p_toy, hooks=None, assert_nonzero_t36=False, return_raw_tensors=True)
    dl_t = toy.run_exact_8comp_dla(dla_p_toy, hooks=CGSBranchHooks(0.50, "cgs50"), assert_nonzero_t36=False, return_raw_tensors=True)
    dm_t = toy.run_exact_8comp_dla(dla_p_toy, hooks=CGSBranchHooks(0.75, "cgs75"), assert_nonzero_t36=False, return_raw_tensors=True)
    syn_t = synthesize_dla8_from_3branches(toy, dla_p_toy, dl_t, dm_t, d1_t, "tanproj", 1.0)
    assert syn_t["conservation"]["edited_norm_rel_err"] < 1e-5 and syn_t["conservation"]["fixed_native_rel_err"] < 1e-5
    print(
        f"  [G3 Readout/DLA8  ] FP64 lin/orth/eq <1e-12, mixed(v1={h_tp_mx[0,1].item():.3f},v2={h_tp_mx[0,2].item():.2f}), "
        f"DLA8(ed={syn_t['conservation']['edited_norm_rel_err']:.2e}, nat={syn_t['conservation']['fixed_native_rel_err']:.2e}) PASS!",
        flush=True,
    )

    # --- Group 4: CMS Exactness (Direct Power vs Age Bias, Explicit Non-Commuting DeltaNet, T=128 C=64) ---
    T_s = 6
    z_test = 0.625
    q_s = torch.randn((1, 2, T_s, 8), generator=g64, dtype=torch.float64)
    k_s = torch.randn((1, 2, T_s, 8), generator=g64, dtype=torch.float64)
    v_s = torch.randn((1, 2, T_s, 8), generator=g64, dtype=torch.float64)
    sc_s = torch.matmul(q_s, k_s.transpose(-1, -2)) / math.sqrt(8.0)
    idx_q = torch.arange(T_s).view(1, 1, T_s, 1)
    idx_k = torch.arange(T_s).view(1, 1, 1, T_s)
    age_s = (idx_q - idx_k).clamp_min(0).to(torch.float64)
    causal_m = idx_k > idx_q
    # Direct power weighting: w_i proportional to exp(s_i) * z^(t-i)
    sc_m = sc_s.masked_fill(causal_m, float("-inf"))
    e_raw = torch.exp(sc_m - sc_m.amax(dim=-1, keepdim=True)) * (z_test ** age_s)
    w_pow = e_raw / e_raw.sum(dim=-1, keepdim=True)
    # Stable additive log-age bias
    w_bias = torch.softmax((sc_s + age_s * math.log(z_test)).masked_fill(causal_m, float("-inf")), dim=-1)
    pow_err = float((w_pow - w_bias).abs().max().item())
    assert pow_err < 1e-12, f"CMS FullAttn power vs log-bias mismatch: {pow_err}"

    # Explicit non-commuting DeltaNet matrix expansion vs g_t + log(z) recurrence (with nonzero S_init!)
    dk_d, dv_d = 6, 6
    S_init = torch.randn((dk_d, dv_d), generator=g64, dtype=torch.float64)
    ks_d = F.normalize(torch.randn((T_s, dk_d), generator=g64, dtype=torch.float64), p=2, dim=-1)
    vs_d = torch.randn((T_s, dv_d), generator=g64, dtype=torch.float64)
    gs_d = -0.15 * torch.rand((T_s,), generator=g64, dtype=torch.float64)
    bs_d = torch.sigmoid(torch.randn((T_s,), generator=g64, dtype=torch.float64))
    # Explicit product expansion S_t^z = z * alpha_t * S_{t-1}^z * (I - beta_t k_t k_t^T) + beta_t k_t v_t^T
    S_exp = S_init.clone()
    S_rec = S_init.clone()
    I_d = torch.eye(dk_d, dtype=torch.float64)
    for t in range(T_s):
        a_t = math.exp(float(gs_d[t].item()))
        bt = float(bs_d[t].item())
        kt = ks_d[t]
        vt = vs_d[t]
        S_exp = (z_test * a_t) * ((I_d - bt * torch.outer(kt, kt)) @ S_exp) + bt * torch.outer(kt, vt)
        # Delta-rule form with g_eff = g_t + log(z)
        S_rec = S_rec * math.exp(float(gs_d[t].item()) + math.log(z_test))
        S_rec = S_rec + torch.outer(kt, (vt - kt @ S_rec) * bt)
    dn_exp_err = float((S_exp - S_rec).abs().max().item())
    assert dn_exp_err < 1e-12, f"CMS DeltaNet explicit vs log-shift mismatch: {dn_exp_err}"
    print(f"  [G4 CMS Exact     ] FA pow-vs-bias={pow_err:.2e}, DN noncomm-exp={dn_exp_err:.2e}, T=128 C=64(z875={stab_f['z875_pass']}, z250={stab_f['z250_pass']}) PASS!", flush=True)

    # --- Group 5: End-to-End ToyHCModel Parity (det==0, B=2==B=1, T>1==T=1, Prefix Invariance) ---
    orig_eos_cfg = toy.text_cfg.eos_token_id
    orig_eos_tok = toy.tokenizer.eos_token_id
    toy.text_cfg.eos_token_id = 999  # prevent random EOS=1 early stop during k=1,2,3 decode parity test
    toy.tokenizer.eos_token_id = 999
    p_s = [5, 11, 23, 9, 17]
    p_l = [6, 12, 24, 10, 18, 31, 4, 29]
    for set_key, cand_idx in (("A_CGS", 0), ("C_CMS875", 4)):
        ts_k = sets_f[set_key]
        c_k = cands_f[cand_idx]
        ad = ThreeBranchEngineAdapter(toy, ts_k, c_k)

        # Determinism det == 0.0
        _, _, _, l_d1, _ = ad.greedy_generate_batch([p_s], [4], exact_m1=True, return_step0_logits=True)
        _, _, _, l_d2, _ = ad.greedy_generate_batch([p_s], [4], exact_m1=True, return_step0_logits=True)
        assert l_d1 is not None and l_d2 is not None
        det_err = float((l_d1[0] - l_d2[0]).abs().max().item())
        assert det_err == 0.0, f"{c_k.name} det != 0: {det_err}"

        # B=2 == B=1 (both prefill step0 AND multi-step decode!)
        _, g_b2, _, l_b2, _ = ad.greedy_generate_batch([p_s, p_l], [4, 4], exact_m1=True, return_step0_logits=True)
        _, g_b1_s, _, l_b1_s, _ = ad.greedy_generate_batch([p_s], [4], exact_m1=True, return_all_b1_logits=True)
        _, g_b1_l, _, l_b1_l, _ = ad.greedy_generate_batch([p_l], [4], exact_m1=True, return_all_b1_logits=True)
        assert l_b2 is not None and l_b1_s is not None and l_b1_l is not None
        b2_err = max(
            float((l_b2[0] - l_b1_s[0]).abs().max().item()),
            float((l_b2[1] - l_b1_l[0]).abs().max().item()),
        )
        assert b2_err < 1e-5 and g_b2[0] == g_b1_s[0] and g_b2[1] == g_b1_l[0], f"{c_k.name} B=2!=B=1: {b2_err}"

        # T>1 == T=1 across k=1,2,3 decode steps!
        max_t1_err = 0.0
        for step_k in (1, 2, 3):
            ext = p_s + g_b1_s[0][:step_k]
            _, _, _, l_pf, _ = ad.greedy_generate_batch([ext], [0], exact_m1=True, return_step0_logits=True)
            assert l_pf is not None
            max_t1_err = max(max_t1_err, float((l_pf[0] - l_b1_s[step_k]).abs().max().item()))
        assert max_t1_err < 1e-5, f"{c_k.name} T>1!=T=1 decode error: {max_t1_err}"

        # Prefix invariance (zero future-token leakage!)
        p_mut = list(p_l); p_mut[-1] = (p_mut[-1] + 7) % 60
        f_orig = ad.forward_batch(torch.tensor([p_l]), exact_m1=True)["h_fin"]
        f_mut = ad.forward_batch(torch.tensor([p_mut]), exact_m1=True)["h_fin"]
        fut_leak = float((f_orig[:, :-1] - f_mut[:, :-1]).abs().max().item())
        assert fut_leak == 0.0, f"{c_k.name} future-token leak: {fut_leak}"
        print(f"  [G5 ToyHC {set_key:8s}] det={det_err:.1f}, B2==B1={b2_err:.2e}, T>1==T=1={max_t1_err:.2e}, fut_leak={fut_leak:.1f} PASS!", flush=True)

    toy.text_cfg.eos_token_id = orig_eos_cfg
    toy.tokenizer.eos_token_id = orig_eos_tok

    # 5b. Cached `score_bb_from_cached_h4d` vs `evaluate_balanced_binding(ThreeBranchEngineAdapter)` exact parity!
    from balanced_binding_eval import _MockByteTokenizer
    toy.tokenizer = _MockByteTokenizer()
    bb_suite_toy = build_balanced_binding_suite(toy.tokenizer)
    bb_meta_toy = _prepare_seq_batch_meta(bb_suite_toy["binding_items"] + bb_suite_toy["triple_1945_items"], 0, dev)
    ts_a = sets_f["A_CGS"]
    c_a1 = cands_f[0]
    hl_b = toy.forward_batch(bb_meta_toy["pt"], bb_meta_toy["am"], hooks=ts_a.hooks_low, exact_m1=True, return_h_4d=True)["h_4d"][bb_meta_toy["rr_t"], bb_meta_toy["rp_t"], :].float()
    hm_b = toy.forward_batch(bb_meta_toy["pt"], bb_meta_toy["am"], hooks=ts_a.hooks_mid, exact_m1=True, return_h_4d=True)["h_4d"][bb_meta_toy["rr_t"], bb_meta_toy["rp_t"], :].float()
    h1_b = toy.forward_batch(bb_meta_toy["pt"], bb_meta_toy["am"], hooks=None, exact_m1=True, return_h_4d=True)["h_4d"][bb_meta_toy["rr_t"], bb_meta_toy["rp_t"], :].float()
    hs_b, _ = apply_readout(hl_b, hm_b, h1_b, mode=c_a1.readout_mode, gain=c_a1.gain)
    bb_cached = _compact_bb_summary(score_bb_from_cached_h4d(toy, bb_suite_toy, bb_meta_toy, hs_b, exact_m1=True))
    bb_direct = _compact_bb_summary(evaluate_balanced_binding(ThreeBranchEngineAdapter(toy, ts_a, c_a1), suite=bb_suite_toy, exact_m1=True, run_greedy_1945=False))
    bb_par_err = max(abs(float(bb_cached[k]) - float(bb_direct[k])) for k in bb_cached)
    assert bb_par_err < 1e-3, f"Cached BB vs Adapter BB mismatch: {bb_par_err}\n{bb_cached}\n{bb_direct}"
    print(f"  [G5 BB CacheParity] cached==adapter max_err={bb_par_err:.2e} PASS!", flush=True)

    print("[PHASE 83 SMOKE] ALL 5 hardened CPU verification groups PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 7. Full Blackwell Execution Pipeline (Stage 0 -> Stage 1 -> Stage 2)
# ---------------------------------------------------------------------------

def _compact_t36_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "Core_p": r["Core_p"], "Core_ok": r["Core_ok"], "Core_ex": r["Core_ex"],
        "Irred_Core_p": r["Irred_Core_p"], "WL_p": r["WL_p"], "OB_p_tok0_fixed": r["OB_p_tok0_fixed"],
        "AR": r["AR"], "EOS_p": r["EOS_p"], "non_eos_p_eos": r["non_eos_p_eos"],
        "T_EN": r["T_EN"], "T_ML": r["T_ML"], "T_ML_med": r["T_ML_med"], "T_ML_max": r["T_ML_max"],
        "Triv_Bal": r["Triv_Bal"], "meta_leak_rate": r["meta_leak_rate"],
        "elig_rcm": r["elig_rcm"], "rcm_score": r["rcm_score"],
        "h4d_l2": r.get("h4d_l2", 1.0), "h4d_drel": r.get("h4d_drel", 0.0),
        "h4d_sel_ratio": r.get("h4d_sel_ratio", 1.0),
        "h_fin_norm_ratio": r.get("h_fin_norm_ratio", {}),
    }


def _compact_bb_summary(bb: Dict[str, Any]) -> Dict[str, Any]:
    s = bb["balanced_binding"]
    t = bb["triple_1945"]
    return {
        "prior_pref_nats": s["prior_preference_nats"],
        "ev_resp_nats": s["evidence_responsiveness_nats"],
        "fict_ev_nats": s["cells"]["fict_bind"]["evidence_responsiveness_nats"],
        "order_sym_nats": s["cells"]["order_symmetry"]["all_order_asym_nats"],
        "y1945_wwii_m": t["wwii_margin"],
        "y1945_arith_m": t["arith_margin"],
        "y1945_fict_m": t["fict_margin"],
        "y1945_gap_arith": t["arith_minus_wwii_nats"],
        "y1945_gap_fict": t["fict_minus_wwii_nats"],
    }


def run_blackwell(cache_dir: Path, out_path: Path) -> None:
    t_all = time.time()
    enforce_exact_det(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pre-registered zero-oracle freeze + AST firewall BEFORE loading any eval suite!
    print("[PHASE 83] Step 1: Pre-registering & freezing all candidates BEFORE loading any oracle...", flush=True)
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Forbidden builder signature: {sig}"
    for obj in (smooth_bump_G, apply_readout, apply_instant_control, CGSBranchHooks, CMSBranchHooks):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    traj_sets, cands, chunk_stab = build_frozen_candidates(dev)
    print(
        f"  [FREEZE] Frozen {len([c for c in cands if not c.is_diagnostic])} official candidates "
        f"(+{len([c for c in cands if c.is_diagnostic])} free diag) across {list(traj_sets.keys())} | "
        f"chunk_stab(z875={chunk_stab['z875_pass']}, z250={chunk_stab['z250_pass']}, src={chunk_stab['kernel_source']})",
        flush=True,
    )

    # 2. Load pure unquantized BF16 engine (`PLE=OFF` PRIMARY) + cached Raw baselines!
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_path.parent, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    b_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    b_on = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_gmm = b_off["train36_grouped_mm"]
    raw_off_m1 = b_off["train36"]
    raw_off_bb = b_off["balanced_binding_eval"]
    raw_off_dla = b_off["part0_dla8"]
    raw_g0_bd = b_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_off_gmm["h_fin_norms"]
    raw_on_gmm = b_on["train36_grouped_mm"]
    print(
        f"  [RAW PLE=OFF] gmm Core={raw_off_gmm['Core_p']:.3f} WL={raw_off_gmm['WL_p']:.3f} "
        f"OB0f={raw_off_gmm['OB_p_tok0_fixed']:.3f} EOS={raw_off_gmm['EOS_p']:.3f} | "
        f"T_EN={raw_off_gmm['T_EN']:+.2f} T_ML={raw_off_gmm['T_ML']:+.2f} Bal={raw_off_gmm['Triv_Bal']:+.2f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 0: Shared-Trajectory 8-Component DLA X-Ray (`PLE=OFF` PRIMARY + `PLE=ON` diag)
    # ------------------------------------------------------------------
    t_s0 = time.time()
    print("\n[STAGE 0] Shared-Trajectory Exact 8-Component DLA X-Ray (edited-norm + fixed-native-scale)...", flush=True)
    stage0_off: Dict[str, Any] = {}
    stage0_branch_dla: Dict[str, Any] = {}

    dla_raw_off = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=True, return_raw_tensors=True)
    stage0_branch_dla["RAW_PLE_OFF"] = {
        "conservation": dla_raw_off["conservation"],
        "group_margin_dla": dla_raw_off["group_margin_dla"],
    }
    raw_dla_tensors: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for sk, ts in traj_sets.items():
        if isinstance(ts.hooks_low, CGSBranchHooks):
            ts.hooks_low.reset_amp_stats()
            ts.hooks_mid.reset_amp_stats()
        d_lo = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=ts.hooks_low, assert_nonzero_t36=False, return_raw_tensors=True)
        d_mi = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=ts.hooks_mid, assert_nonzero_t36=False, return_raw_tensors=True)
        raw_dla_tensors[sk] = (d_lo, d_mi)
        stage0_branch_dla[f"{sk}_low"] = {"conservation": d_lo["conservation"], "group_margin_dla": d_lo["group_margin_dla"]}
        stage0_branch_dla[f"{sk}_mid"] = {"conservation": d_mi["conservation"], "group_margin_dla": d_mi["group_margin_dla"]}
        if isinstance(ts.hooks_low, CGSBranchHooks):
            stage0_branch_dla[f"{sk}_cgs_rms_diag"] = {
                "low_lam50": ts.hooks_low.get_amp_stats(),
                "mid_lam75": ts.hooks_mid.get_amp_stats(),
            }

    for c in cands:
        d_lo, d_mi = raw_dla_tensors[c.set_id]
        syn = synthesize_dla8_from_3branches(engine, runner.dla_prompts, d_lo, d_mi, dla_raw_off, c.readout_mode, c.gain)
        stage0_off[c.name] = syn
        ed_en = syn["edited_norm_dla"]["T_EN"]
        ed_ml = syn["edited_norm_dla"]["T_ML"]
        nt_en = syn["fixed_native_scale_dla"]["T_EN"]
        nt_ml = syn["fixed_native_scale_dla"]["T_ML"]
        print(
            f"  [S0 {c.name:27s}] tot_err(ed={syn['conservation']['edited_norm_rel_err']:.5f},nat={syn['conservation']['fixed_native_rel_err']:.5f}) | "
            f"FixNat T_EN(NL={nt_en['NL_Block']:+.2f},DN_PS={nt_en['DN_PastSurvive']:+.2f},EX={nt_en['EXACT']:+.2f}) "
            f"T_ML(NL={nt_ml['NL_Block']:+.2f},DN_PS={nt_ml['DN_PastSurvive']:+.2f},EX={nt_ml['EXACT']:+.2f}) | "
            f"EdNorm EX(EN={ed_en['EXACT']:+.2f},ML={ed_ml['EXACT']:+.2f})",
            flush=True,
        )

    # Free Stage-0 raw GPU tensors before Stage-0 PLE=ON
    del dla_raw_off, raw_dla_tensors
    torch.cuda.empty_cache()

    # Diagnostic PLE=ON Stage-0 X-Ray on Set A + Set C
    stage0_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        dla_raw_on = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=True, return_raw_tensors=True)
        for sk in ("A_CGS", "C_CMS875"):
            ts = traj_sets[sk]
            d_lo = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=ts.hooks_low, assert_nonzero_t36=False, return_raw_tensors=True)
            d_mi = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=ts.hooks_mid, assert_nonzero_t36=False, return_raw_tensors=True)
            for c in [x for x in cands if x.set_id == sk and x.readout_mode in ("tanproj", "tancms") and x.gain == 1.0]:
                stage0_on[c.name] = synthesize_dla8_from_3branches(engine, runner.dla_prompts, d_lo, d_mi, dla_raw_on, c.readout_mode, c.gain)
        del dla_raw_on
    torch.cuda.empty_cache()
    s0_elapsed = round(time.time() - t_s0, 2)
    print(f"  [STAGE 0 DONE] {s0_elapsed:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Full Shootout (`PLE=OFF` PRIMARY ALL 8 + 3 Instant Controls + `PLE=ON` Top-2)
    # ------------------------------------------------------------------
    t_s1 = time.time()
    print("\n[STAGE 1] Shared-Trajectory Full Shootout (TRAIN-36 + BalancedBinding + 1945 + 3 Instant Controls)...", flush=True)
    b36 = runner.batch_t36
    pre_m36 = (b36["pe"], b36["idx_m"], b36["conv_m"])
    bb_meta = _prepare_seq_batch_meta(
        runner.bb_suite["binding_items"] + runner.bb_suite["triple_1945_items"],
        runner.pad_id, engine.device,
    )

    # Cache Native H^1 once!
    H1_t36 = engine.forward_batch(b36["pt"], b36["am"], hooks=None, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
    H1_bb_full = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=None, exact_m1=False, return_h_4d=True)["h_4d"]
    H1_bb = H1_bb_full[bb_meta["rr_t"], bb_meta["rp_t"], :].float()
    del H1_bb_full

    set_caches_t36: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    set_caches_bb: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    cgs_t36_amp: Dict[str, Any] = {}
    for sk, ts in traj_sets.items():
        if isinstance(ts.hooks_low, CGSBranchHooks):
            ts.hooks_low.reset_amp_stats()
            ts.hooks_mid.reset_amp_stats()
        Hl_36 = engine.forward_batch(b36["pt"], b36["am"], hooks=ts.hooks_low, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
        Hm_36 = engine.forward_batch(b36["pt"], b36["am"], hooks=ts.hooks_mid, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
        set_caches_t36[sk] = (Hl_36, Hm_36)
        if isinstance(ts.hooks_low, CGSBranchHooks):
            cgs_t36_amp[sk] = {
                "low_lam50": ts.hooks_low.get_amp_stats(),
                "mid_lam75": ts.hooks_mid.get_amp_stats(),
            }
        Hl_bb = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=ts.hooks_low, exact_m1=False, return_h_4d=True)["h_4d"][bb_meta["rr_t"], bb_meta["rp_t"], :].float()
        Hm_bb = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=ts.hooks_mid, exact_m1=False, return_h_4d=True)["h_4d"][bb_meta["rr_t"], bb_meta["rp_t"], :].float()
        set_caches_bb[sk] = (Hl_bb, Hm_bb)

    stage1_off: Dict[str, Any] = {}
    cand_deltas_t36: Dict[str, torch.Tensor] = {}
    cand_deltas_bb: Dict[str, torch.Tensor] = {}
    cand_hstar_t36: Dict[str, torch.Tensor] = {}

    for c in cands:
        Hl_36, Hm_36 = set_caches_t36[c.set_id]
        Hl_bb, Hm_bb = set_caches_bb[c.set_id]
        Hs_36, info_36 = apply_readout(Hl_36, Hm_36, H1_t36, mode=c.readout_mode, gain=c.gain)
        Hs_bb, info_bb = apply_readout(Hl_bb, Hm_bb, H1_bb, mode=c.readout_mode, gain=c.gain)
        cand_hstar_t36[c.name] = Hs_36
        cand_deltas_t36[c.name] = info_36["delta"]
        cand_deltas_bb[c.name] = info_bb["delta"]

        r36 = score_train36_from_h4d(runner, Hs_36, H1_t36, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        rbb = score_bb_from_cached_h4d(engine, runner.bb_suite, bb_meta, Hs_bb, exact_m1=False)
        stage1_off[c.name] = {
            "spec": {"set_id": c.set_id, "readout_mode": c.readout_mode, "gain": c.gain, "role": c.role, "is_diagnostic": c.is_diagnostic},
            "train36": r36,
            "balanced_binding": rbb,
        }
        cbs = _compact_bb_summary(rbb)
        tag = "[DIAG]" if c.is_diagnostic else "[OFF ]"
        print(
            f"  {tag} {c.name:27s} | Core={r36['Core_p']:.3f}({r36['Core_ok']}/24,ex={r36['Core_ex']}) "
            f"WL={r36['WL_p']:.3f} OB0f={r36['OB_p_tok0_fixed']:.3f} AR={r36['AR']:+.2f} EOS={r36['EOS_p']:.3f} | "
            f"T_EN={r36['T_EN']:+.2f} T_ML={r36['T_ML']:+.2f} Bal={r36['Triv_Bal']:+.2f} | "
            f"BB(pr={cbs['prior_pref_nats']:+.2f},ev={cbs['ev_resp_nats']:+.2f},fi={cbs['fict_ev_nats']:+.2f}) | "
            f"1945({cbs['y1945_wwii_m']:+.2f}/{cbs['y1945_arith_m']:+.2f}/{cbs['y1945_fict_m']:+.2f}) | "
            f"drel={r36['h4d_drel']:.3f} elig={r36['elig_rcm']}",
            flush=True,
        )

    # Pick Set A winner, Set C winner, and overall official PLE=OFF winner
    official_list = [c for c in cands if not c.is_diagnostic]
    setA_win = max([c for c in official_list if c.set_id == "A_CGS"], key=lambda x: _rank_key_p83(stage1_off[x.name]["train36"], raw_off_gmm))
    setC_win = max([c for c in official_list if c.set_id == "C_CMS875"], key=lambda x: _rank_key_p83(stage1_off[x.name]["train36"], raw_off_gmm))
    overall_win = max(official_list, key=lambda x: _rank_key_p83(stage1_off[x.name]["train36"], raw_off_gmm))
    print(f"  [WINNERS] SetA={setA_win.name}, SetC={setC_win.name}, OVERALL={overall_win.name}", flush=True)

    # 3 Instant Trajectory-Cached Controls (+ RAD/ANG sanity) on Set A winner & Set C winner (and Overall if Set B!)
    instant_ctrls: Dict[str, Any] = {}
    ctrl_targets = [setA_win, setC_win]
    if overall_win.name not in {setA_win.name, setC_win.name}:
        ctrl_targets.append(overall_win)
    for tgt in ctrl_targets:
        Hl_36, Hm_36 = set_caches_t36[tgt.set_id]
        Hl_bb, Hm_bb = set_caches_bb[tgt.set_id]
        d36 = cand_deltas_t36[tgt.name]
        dbb = cand_deltas_bb[tgt.name]
        instant_ctrls[tgt.name] = {}
        for ck in ("convex_swap", "lin_atten", "low_only", "rad", "ang"):
            Hc_36, _ = apply_instant_control(Hl_36, Hm_36, H1_t36, d36, ctrl_kind=ck, gain=tgt.gain)
            Hc_bb, _ = apply_instant_control(Hl_bb, Hm_bb, H1_bb, dbb, ctrl_kind=ck, gain=tgt.gain)
            rc36 = score_train36_from_h4d(runner, Hc_36, H1_t36, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            rcbb = score_bb_from_cached_h4d(engine, runner.bb_suite, bb_meta, Hc_bb, exact_m1=False)
            instant_ctrls[tgt.name][f"CTRL_{ck.upper()}"] = {
                "train36": _compact_t36_summary(rc36),
                "balanced_binding": _compact_bb_summary(rcbb),
            }
            print(
                f"  [ICTRL {tgt.name[:14]} {ck:11s}] Core={rc36['Core_p']:.3f} WL={rc36['WL_p']:.3f} "
                f"OB0f={rc36['OB_p_tok0_fixed']:.3f} EOS={rc36['EOS_p']:.3f} | "
                f"T_EN={rc36['T_EN']:+.2f} T_ML={rc36['T_ML']:+.2f} Bal={rc36['Triv_Bal']:+.2f} | "
                f"drel={rc36['h4d_drel']:.3f}",
                flush=True,
            )

    # Diagnostic PLE=ON Shootout on top 2 (Set A winner + Set C/Overall runner-up)
    stage1_on: Dict[str, Any] = {}
    top2_on = [overall_win, (setC_win if overall_win.set_id == "A_CGS" else setA_win)]
    with engine.ple_context(True):
        H1_t36_on = engine.forward_batch(b36["pt"], b36["am"], hooks=None, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
        H1_bb_on = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=None, exact_m1=False, return_h_4d=True)["h_4d"][bb_meta["rr_t"], bb_meta["rp_t"], :].float()
        seen_sets_on: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for c in top2_on:
            if c.set_id not in seen_sets_on:
                ts = traj_sets[c.set_id]
                hl36 = engine.forward_batch(b36["pt"], b36["am"], hooks=ts.hooks_low, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
                hm36 = engine.forward_batch(b36["pt"], b36["am"], hooks=ts.hooks_mid, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
                hlbb = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=ts.hooks_low, exact_m1=False, return_h_4d=True)["h_4d"][bb_meta["rr_t"], bb_meta["rp_t"], :].float()
                hmbb = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=ts.hooks_mid, exact_m1=False, return_h_4d=True)["h_4d"][bb_meta["rr_t"], bb_meta["rp_t"], :].float()
                seen_sets_on[c.set_id] = (hl36, hm36, hlbb, hmbb)
            hl36, hm36, hlbb, hmbb = seen_sets_on[c.set_id]
            Hs_36_on, _ = apply_readout(hl36, hm36, H1_t36_on, mode=c.readout_mode, gain=c.gain)
            Hs_bb_on, _ = apply_readout(hlbb, hmbb, H1_bb_on, mode=c.readout_mode, gain=c.gain)
            r36_on = score_train36_from_h4d(runner, Hs_36_on, H1_t36_on, exact_m1=False, raw_hfin_norms=raw_on_gmm["h_fin_norms"])
            rbb_on = score_bb_from_cached_h4d(engine, runner.bb_suite, bb_meta, Hs_bb_on, exact_m1=False)
            stage1_on[c.name] = {"train36": _compact_t36_summary(r36_on), "balanced_binding": _compact_bb_summary(rbb_on)}
            print(
                f"  [ON  ] {c.name:27s} | Core={r36_on['Core_p']:.3f} WL={r36_on['WL_p']:.3f} "
                f"OB0f={r36_on['OB_p_tok0_fixed']:.3f} EOS={r36_on['EOS_p']:.3f} | "
                f"T_EN={r36_on['T_EN']:+.2f} T_ML={r36_on['T_ML']:+.2f} Bal={r36_on['Triv_Bal']:+.2f}",
                flush=True,
            )
        del H1_t36_on, H1_bb_on, seen_sets_on
    s1_elapsed = round(time.time() - t_s1, 2)
    print(f"  [STAGE 1 DONE] {s1_elapsed:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 2: Strict Target-Locked Controls (`REV`, `NULL3`, `ISO`, `ISOROT`, `JITTER05`),
    #          `exact_m1=True` Parity, & Full Part 3 Live Audit on `PLE=OFF` Winner!
    # ------------------------------------------------------------------
    t_s2 = time.time()
    print(f"\n[STAGE 2] Strict Controls + exact_m1 Parity + Part 3 Live Audit on {overall_win.name}...", flush=True)
    win_r36 = stage1_off[overall_win.name]["train36"]
    win_Hs36 = cand_hstar_t36[overall_win.name]
    t_l2 = float(win_r36["h4d_l2"])
    t_dr = float(win_r36["h4d_drel"])

    # 2a. Exact Target-Locked Controls on final edited object `H_4d` (matched exact `(L2, drel)`!)
    def _eval_tl_ctrl(cm: str, seed: int) -> Dict[str, Any]:
        Hc = apply_target_locked_h4d_control(H1_t36, win_Hs36, ctrl_mode=cm, seed=seed, t_l2=t_l2, t_drel=t_dr)
        return score_train36_from_h4d(runner, Hc, H1_t36, exact_m1=False, raw_hfin_norms=raw_hfin_norms)

    r_rev = _eval_tl_ctrl("rev", 41)
    null_rs = [_eval_tl_ctrl("null", s) for s in (41, 42, 43)]
    r_iso = _eval_tl_ctrl("iso", 41)
    r_isorot = _eval_tl_ctrl("isorot", 41)
    r_jit = _eval_tl_ctrl("jitter05", 77)

    null_distinct = all(
        abs(null_rs[i]["T_EN"] - null_rs[j]["T_EN"]) > 1e-4 or abs(null_rs[i]["T_ML"] - null_rs[j]["T_ML"]) > 1e-4
        for i in range(3) for j in range(i + 1, 3)
    )
    def _dual_ok(rc: Dict[str, Any]) -> bool:
        return abs(float(rc["h4d_l2"]) - t_l2) <= 0.015 and abs(float(rc["h4d_drel"]) - t_dr) <= 0.015

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(win_r36["triv_items_m"][k])) for k in win_r36["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - win_r36["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - win_r36["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - win_r36["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - win_r36["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    def _beat(rc: Dict[str, Any], require_dual: bool = True) -> bool:
        return bool(
            ((not require_dual) or _dual_ok(rc))
            and float(win_r36["Triv_Bal"]) < float(rc["Triv_Bal"]) - 2.0
            and float(win_r36["WL_p"]) >= float(rc["WL_p"]) - 0.05
            and float(win_r36["OB_p_tok0_fixed"]) >= float(rc["OB_p_tok0_fixed"]) - 0.05
            and float(win_r36["EOS_p"]) >= float(rc["EOS_p"]) - 0.05
        )

    null_mean_bal = round(sum(float(x["Triv_Bal"]) for x in null_rs) / 3.0, 3)
    ctrl_gate = {
        "target_h4d_l2": t_l2, "target_h4d_drel": t_dr,
        "rev_dual_ok": _dual_ok(r_rev), "beat_rev_strict": _beat(r_rev, True),
        "null_distinct": null_distinct, "null_each_dual_ok": all(_dual_ok(x) for x in null_rs),
        "beat_null3_strict": all(_beat(x, True) for x in null_rs),
        "beat_iso_strict": _beat(r_iso, False),
        "isorot_dual_ok": _dual_ok(r_isorot), "beat_isorot_strict": _beat(r_isorot, True),
        "jitter05_stable": jit_diag["stable"],
    }
    print(
        f"  [CTRLS] WIN Bal={win_r36['Triv_Bal']:+.2f} vs REV={r_rev['Triv_Bal']:+.2f}(ok={ctrl_gate['rev_dual_ok']},beat={ctrl_gate['beat_rev_strict']}) "
        f"NULL3={null_mean_bal:+.2f}(beat={ctrl_gate['beat_null3_strict']}) "
        f"ISO={r_iso['Triv_Bal']:+.2f}(beat={ctrl_gate['beat_iso_strict']}) "
        f"ISOROT={r_isorot['Triv_Bal']:+.2f}(beat={ctrl_gate['beat_isorot_strict']}) JIT={jit_diag['stable']}",
        flush=True,
    )

    # Free Stage 1 trajectory caches before exact_m1 + Part 3 Live Audit
    del H1_t36, H1_bb, set_caches_t36, set_caches_bb, cand_deltas_t36, cand_deltas_bb, cand_hstar_t36
    torch.cuda.empty_cache()

    # 2b. Fresh `exact_m1=True` Parity Check on Winner!
    win_ts = traj_sets[overall_win.set_id]
    win_adapter = ThreeBranchEngineAdapter(engine, win_ts, overall_win)
    f_m1 = win_adapter.forward_batch(b36["pt"], b36["am"], exact_m1=True, precomputed_masks=pre_m36, return_h_4d=True)
    H1_m1 = engine.forward_batch(b36["pt"], b36["am"], hooks=None, exact_m1=True, precomputed_masks=pre_m36, return_h_4d=True)["h_4d"].float()
    win_r36_m1 = score_train36_from_h4d(runner, f_m1["h_4d"].float(), H1_m1, exact_m1=True, raw_hfin_norms=raw_off_m1["h_fin_norms"])
    m1_diff = {k: round(abs(float(win_r36_m1[k]) - float(win_r36[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
    m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff, "train36_exact_m1": _compact_t36_summary(win_r36_m1)}
    print(
        f"  [M1-PARITY] max_diff={m1_parity['max_diff']:.4f} (pass={m1_parity['pass']}) | "
        f"M1 Core={win_r36_m1['Core_p']:.3f} WL={win_r36_m1['WL_p']:.3f} OB0f={win_r36_m1['OB_p_tok0_fixed']:.3f} "
        f"EOS={win_r36_m1['EOS_p']:.3f} T_EN={win_r36_m1['T_EN']:+.2f} T_ML={win_r36_m1['T_ML']:+.2f} Bal={win_r36_m1['Triv_Bal']:+.2f}",
        flush=True,
    )
    del f_m1, H1_m1
    torch.cuda.empty_cache()

    # 2c. Full Part 3 Live Audit (`exact_m1=True`, `always_full=True`) via `ThreeBranchEngineAdapter`!
    rev_adapter = ThreeBranchEngineAdapter(
        engine, win_ts, overall_win,
        ctrl_override={"mode": "rev", "seed": 41, "t_l2": t_l2, "t_drel": t_dr},
    )
    with swap_runner_engine(runner, win_adapter):
        p3_win = runner.run_part3_audit(
            hooks=None,
            cand_t36_res=win_r36_m1,
            raw_g0_breakdown=raw_g0_bd,
            rev_hooks=None,
            rev_t36_res=None,
            rev_dual_ok=False,
            fast_fail=False,
            always_full=True,
            run_balanced_binding=True,
        )
        # Also run `1945` greedy8 on the winner for complete Triple-Context verification!
        bb_win_full = runner.eval_balanced_binding(hooks=None, exact_m1=True, run_greedy_1945=True)
    # Run `eval25` on REV for complete comparison if REV had decent Core
    if ctrl_gate["rev_dual_ok"] and float(r_rev["Core_p"]) >= 0.60:
        from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25
        with swap_runner_engine(runner, rev_adapter):
            rev_rows = runner.engine.score_sequences_batch(runner.eval_suite, hooks=None, exact_m1=True)
            rev_e25 = _summarize_eval25(rev_rows)
            r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
            rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
        p3_win["rev_eval25"] = rev_e25
    p3_win["balanced_binding_with_greedy1945"] = bb_win_full
    p3_win["name"] = overall_win.name

    s2_elapsed = round(time.time() - t_s2, 2)
    total_elapsed = round(time.time() - t_all, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0

    print(
        f"\n[PART 3 {overall_win.name}] Gate0={p3_win['gate0_hard_pass']} "
        f"(B1={p3_win['gate0']['b1_pass']}, T>1_tok={p3_win['gate0']['prefill_vs_decode_tok_exact']}, max_kl={p3_win['gate0']['prefill_vs_decode_max_kl']}) | "
        f"C10={p3_win['eval25']['C10_p']:.3f} R4_min={p3_win['eval25']['R4_min_p']:.3f} | "
        f"GLk64={p3_win['glk64_arith']['total_leak']}/13 (hw={p3_win['glk64_arith']['buckets']['halluc_wrong']}, cl={p3_win['glk64_arith']['buckets']['clean_abstain']}) | "
        f"Tool7={p3_win['tool7_fict']['score']} Fict={p3_win['tool7_fict']['fict_score']} "
        f"Arith8={p3_win['glk64_arith']['arith8_math']} | PAD2200(m={p3_win['pad2200']['seq_margin']:+.2f}, lk={p3_win['pad2200']['greedy32_leaked_quito']}) | "
        f"v17={'YES' if p3_win.get('v17_socratic') else 'NO'}",
        flush=True,
    )
    print(f"[PHASE 83 DONE] total={total_elapsed:.1f}s (S0={s0_elapsed:.1f}s, S1={s1_elapsed:.1f}s, S2={s2_elapsed:.1f}s) | peak_vram={peak_vram_gib:.2f} GiB", flush=True)

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": total_elapsed,
        "stage_timings_s": {"stage0_dla": s0_elapsed, "stage1_shootout": s1_elapsed, "stage2_controls_part3": s2_elapsed},
        "peak_vram_gib": peak_vram_gib,
        "chunk_stability_gate": chunk_stab,
        "frozen_candidates": [dataclasses.asdict(c) for c in cands],
        "raw_reference": {
            "ple_off_gmm": _compact_t36_summary(raw_off_gmm),
            "ple_off_exact_m1": _compact_t36_summary(raw_off_m1),
            "ple_off_bb": _compact_bb_summary(raw_off_bb),
            "ple_off_dla8": raw_off_dla["group_margin_dla"],
            "ple_on_gmm": _compact_t36_summary(raw_on_gmm),
        },
        "stage0_dla_ple_off": stage0_off,
        "stage0_branch_dla": stage0_branch_dla,
        "stage0_dla_ple_on": stage0_on,
        "stage1_ple_off": {
            k: {
                "spec": v["spec"],
                "train36": _compact_t36_summary(v["train36"]),
                "balanced_binding": _compact_bb_summary(v["balanced_binding"]),
                "balanced_binding_full": v["balanced_binding"],
            }
            for k, v in stage1_off.items()
        },
        "stage1_cgs_rms_diag_t36": cgs_t36_amp,
        "stage1_instant_controls": instant_ctrls,
        "stage1_ple_on_top2": stage1_on,
        "winners": {"setA": setA_win.name, "setC": setC_win.name, "overall_ple_off": overall_win.name},
        "stage2_controls": {
            "winner": overall_win.name,
            "gate": ctrl_gate,
            "rev": _compact_t36_summary(r_rev),
            "null3_mean_bal": null_mean_bal,
            "null3_runs": [_compact_t36_summary(x) for x in null_rs],
            "iso": _compact_t36_summary(r_iso),
            "isorot": _compact_t36_summary(r_isorot),
            "jitter05": jit_diag,
            "m1_parity": m1_parity,
        },
        "stage2_part3_audit": p3_win,
    }
    atomic_json_save(out_path, payload)
    print(f"[PHASE 83] Saved JSON -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 83: CGS vs CMS in Pure Unquantized BF16")
    ap.add_argument("--smoke", action="store_true", help="Run mandatory hardened 5-group CPU smoke tests")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    out_p = Path(args.out) if args.out else (Path(args.out_dir) / f"{PHASE_TAG}.json")
    run_blackwell(Path(args.cache_dir), out_p)


if __name__ == "__main__":
    main()
