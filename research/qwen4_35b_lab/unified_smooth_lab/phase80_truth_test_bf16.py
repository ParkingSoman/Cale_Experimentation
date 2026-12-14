#!/usr/bin/env python3
"""
Phase 80: "The Four-Way Truth Test" (`phase80_truth_test_bf16.py`)
==================================================================
Pure unquantized BF16 (`Qwen/Qwen4-35B-A3B`, `PLE=OFF` PRIMARY + `PLE=ON` diagnostic)
head-to-head falsification of ALL 4 competing 1-DOF geometric mechanisms (10 frozen
candidates, 0 text, 0 SGD, 0 oracle leak, Hard Dense-MLP Swap compliant):

  - Family A (`BIND-SYM` — Analytical Permutation-Symmetry Binding):
      * `P80_A1_BINDSYM_ATTN_g50`  : Unified Attention `T_new = T - 0.50 * T_bag` (FullAttn + DeltaNet)
      * `P80_A2_BINDSYM_ATTN_g100` : Pure binding transport `T_new = T - 1.00 * T_bag = T_bind`
      * `P80_A3_BINDSYM_NL_g70`    : `OpaqueNLBlock` bag-marginal contraction `F(m) - 0.70*(F(m)-F(m-m_bag))`
      * `P80_A4_BINDSYM_JOINT_g50` : Shared 1-DOF `g=0.50` on Attention `T_bag` + `OpaqueNLBlock` `m_bag`
  - Family B (Resolved `I_{FA,rest}` vs True Marginal `CGA` `Delta_FA F`):
      * `P80_B1_CGA_KEEP_FA_g50`   : `F(m) - 0.50 * (F(m - m_FA) - F(0))`
      * `P80_B2_IFA_KEEP_INT_g50`  : `F(m) - 0.50 * (F(m - m_FA) + F(m_FA) - 2*F(0))`
  - Family C (Affine-Corrected `L1-SPH` `XCONJ-CORR` vs Exact Radial-Shrinkage Control):
      * `P80_C1_XCONJ_CORR_g50`    : `F(m) - 0.50 * I_corr` (exact `<1e-12` FP64 affine invariance!)
      * `P80_C2_RADSHRINK_CTRL_g50`: `F(m) - 0.50 * (1 - c) * [F(m) - F(0)]`
  - Family D (Amplitude-Controlled `FGR` Ablation inside `DeltaNet`):
      * `P80_D1_FGR_DN_g60`        : Frozen-gain directional+amplitude `r * inv_rms(x) * w * act(z)`
      * `P80_D2_AMP_CTRL_g60`      : Exact amplitude-only control `x * inv_rms(x) * (||r||/||x||) * w * act(z)`
"""
from __future__ import annotations

import argparse
import inspect
import itertools
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FastFailConfig,
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    TargetLockedControlHooks,
    ToyHCModel,
    assert_dense_mlp_firewall,
    atomic_json_save,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    hc_forward_vectorized,
    linear_m1_exact,
    ple_forward_vectorized,
)


# ---------------------------------------------------------------------------
# 1. Pure Mathematical Primitives (Exact FP64-Testable & Zero-Banned-Access!)
# ---------------------------------------------------------------------------

def compute_fullattn_t_bag(
    v: torch.Tensor,                                   # [B, H_kv, T_kv, dh]
    T_q: int,
    kv_valid_mask: Optional[torch.Tensor] = None,      # [B, T_kv] bool
) -> torch.Tensor:
    """Exact causal running mean `v_bar` (`[B, H_kv, T_q, dh]` FP32) matching `FullAttn` `sum_i B_{t,i} == 1`."""
    B, _, T_kv, _ = v.shape
    vf = v.float()
    if kv_valid_mask is not None and kv_valid_mask.shape == (B, T_kv):
        mf = kv_valid_mask.float()
        v_sum = torch.cumsum(vf * mf[:, None, :, None], dim=2)[:, :, -T_q:, :]
        cnt = torch.cumsum(mf, dim=1)[:, -T_q:].clamp_min(1.0)
        return v_sum / cnt[:, None, :, None]
    v_sum = torch.cumsum(vf, dim=2)[:, :, -T_q:, :]
    cnt = torch.arange(T_kv - T_q + 1, T_kv + 1, device=v.device, dtype=torch.float32).view(1, 1, T_q, 1)
    return v_sum / cnt.clamp_min(1.0)


def compute_deltanet_t_bag_streaming(ctx: DeltaNetContext, state_prefix: str = "bind") -> torch.Tensor:
    """
    Exact analytical permutation-symmetry bag transport `T_bag(t) = (q_t^T u_t) * v_bar_t`
    in `DeltaNet` with O(d_k) scalar-value state `u_t` and exact streaming decode cache (`T>1 == T=1`).
    """
    B, T, H_v, d_v = ctx.v.shape
    dev = ctx.v.device
    vf = ctx.v.float()
    mf = ctx.valid_mask.float() if (ctx.valid_mask is not None and ctx.valid_mask.shape == (B, T)) else torch.ones((B, T), device=dev)

    # Exact scalar-value transport weight sum `sum_{i<=t} B_{t,i} = q_t^T u_t` via `v_ones` (d_v = 1)
    v_ones = mf.view(B, T, 1, 1).expand(B, T, H_v, 1).to(ctx.v.dtype)
    b_sum = ctx.run_rule_with_state(ctx.q, ctx.k, v_ones, ctx.g, ctx.beta, state_key=f"{state_prefix}_u").float()

    # Exact causal running mean `v_bar_t` with streaming state persistence
    p_states = ctx.plugin_states
    sum_k = f"L{ctx.L}_{state_prefix}_vsum"
    cnt_k = f"L{ctx.L}_{state_prefix}_vcnt"
    if p_states is not None and sum_k in p_states:
        prev_sum = p_states[sum_k].float()
        prev_cnt = p_states[cnt_k].float()
    else:
        prev_sum = torch.zeros((B, H_v, d_v), device=dev, dtype=torch.float32)
        prev_cnt = torch.zeros((B, 1), device=dev, dtype=torch.float32)

    cur_sum = prev_sum.unsqueeze(1) + torch.cumsum(vf * mf[:, :, None, None], dim=1)
    cur_cnt = prev_cnt.unsqueeze(1) + torch.cumsum(mf, dim=1).unsqueeze(-1)
    v_bar = cur_sum / cur_cnt.clamp_min(1.0).unsqueeze(-1)
    if p_states is not None:
        # On right-padded prefill, padding tokens contribute 0 to cur_sum & cur_cnt so [:, -1] is exact!
        p_states[sum_k] = cur_sum[:, -1].contiguous()
        p_states[cnt_k] = cur_cnt[:, -1].contiguous()

    return b_sum * v_bar


def compute_family_b_split(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    m: torch.Tensor,
    m_fa: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Exact 4-term Family B decomposition (FP64-exact `<1e-12` on any affine `F(x) = Wx + b_0`):
      `F(m) == y0 + fa_solo + rest_solo + I_fa_rest`
      where `Delta_FA = F(m) - F(m - m_FA) == fa_solo + I_fa_rest`.
    """
    N, D = m.shape
    dt_in = m.dtype
    dt_acc = torch.float64 if dt_in == torch.float64 else torch.float32
    mf = m.to(dt_acc)
    faf = m_fa.to(dt_acc)
    r = mf.norm(dim=-1, keepdim=True)
    n_fa = faf.norm(dim=-1, keepdim=True)
    valid = n_fa > (1e-8 * r.clamp_min(1e-8))
    z0 = torch.zeros((1, D), device=m.device, dtype=dt_in)

    if not bool(valid.any().item()):
        o = F_fn(torch.cat([m, z0], dim=0))
        y_full = o[:N].to(dt_acc)
        y0 = o[N : N + 1].to(dt_acc).expand(N, D)
        z = torch.zeros_like(y_full)
        return {"y_full": y_full, "y0": y0, "fa_solo": z, "rest_solo": y_full - y0, "I_fa_rest": z, "Delta_FA": z}

    m_rest = (mf - faf).to(dt_in)
    o = F_fn(torch.cat([m, faf.to(dt_in), m_rest, z0], dim=0))
    y_full = o[:N].to(dt_acc)
    y_fa = torch.where(valid, o[N : 2 * N].to(dt_acc), o[3 * N : 3 * N + 1].to(dt_acc).expand(N, D))
    y_rest = torch.where(valid, o[2 * N : 3 * N].to(dt_acc), y_full)
    y0 = o[3 * N : 3 * N + 1].to(dt_acc).expand(N, D)
    fa_solo = y_fa - y0
    rest_solo = y_rest - y0
    I_fa_rest = y_full - y_fa - y_rest + y0
    return {
        "y_full": y_full,
        "y0": y0,
        "fa_solo": fa_solo,
        "rest_solo": rest_solo,
        "I_fa_rest": I_fa_rest,
        "Delta_FA": y_full - y_rest,
    }


def compute_family_c_split(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    m: torch.Tensor,
    a: torch.Tensor,
    need_y_add: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Exact Family C affine-corrected `L1-SPH` (`XCONJ-CORR`) vs radial-shrinkage split:
      `F(m) == y_add + rad_shrink + I_corr`
      with `rad_shrink = (1 - c) * [F(m) - F(0)]` and `I_corr == 0` (`< 1e-12` FP64) on ANY affine `F`!
    """
    N, D = m.shape
    dt_in = m.dtype
    dt_acc = torch.float64 if dt_in == torch.float64 else torch.float32
    mf = m.to(dt_acc)
    af = a.to(dt_acc)
    bf = mf - af
    r = mf.norm(dim=-1, keepdim=True)
    na = af.norm(dim=-1, keepdim=True)
    nb = bf.norm(dim=-1, keepdim=True)
    thr = 1e-8 * r.clamp_min(1e-8)
    valid = (na > thr) & (nb > thr)
    denom = (na + nb).clamp_min(1e-12)
    c = torch.where(valid, (r / denom).clamp(0.0, 1.0), torch.ones_like(r))
    wa = torch.where(valid, na / denom, torch.ones_like(r))
    wb = 1.0 - wa
    z0 = torch.zeros((1, D), device=m.device, dtype=dt_in)

    if (not need_y_add) or (not bool(valid.any().item())):
        o = F_fn(torch.cat([m, z0], dim=0))
        y_full = o[:N].to(dt_acc)
        y0 = o[N : N + 1].to(dt_acc).expand(N, D)
        rad_shrink = (1.0 - c) * (y_full - y0)
        return {
            "y_full": y_full, "y0": y0, "c": c,
            "y_add": y_full - rad_shrink, "rad_shrink": rad_shrink, "I_corr": torch.zeros_like(y_full),
        }

    xa = (af * (r / na.clamp_min(1e-12))).to(dt_in)
    xb = (bf * (r / nb.clamp_min(1e-12))).to(dt_in)
    o = F_fn(torch.cat([m, xa, xb, z0], dim=0))
    y_full = o[:N].to(dt_acc)
    ya = o[N : 2 * N].to(dt_acc)
    yb = o[2 * N : 3 * N].to(dt_acc)
    y0 = o[3 * N : 3 * N + 1].to(dt_acc).expand(N, D)
    y_add = torch.where(valid, wa * ya + wb * yb, y_full)
    rad_shrink = (1.0 - c) * (y_full - y0)
    I_corr = torch.where(valid, y_full - y_add - rad_shrink, torch.zeros_like(y_full))
    return {"y_full": y_full, "y0": y0, "c": c, "y_add": y_add, "rad_shrink": rad_shrink, "I_corr": I_corr}


def compute_family_d_fgr_and_amp(
    x: torch.Tensor,                                   # [B, T, H_v, d_v] raw pre-norm DeltaNet output
    cao_N: torch.Tensor,                               # [B, T, H_v, d_v] h_N-origin pre-norm DeltaNet output
    gamma: float,
    eps_norm: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Family D pre-weight/gate normalized vectors (`D1` directional+amplitude vs `D2` amplitude-only):
      Returns `(r, x_amp_scaled, amp_ratio)` such that passing `r` vs `x_amp_scaled` through
      `frozen_inv_rms=True` yields IDENTICAL per-head pre-weight norms (`max | ||v_D1|| - ||v_D2|| | < 1e-6`)!
    """
    xf = x.float()
    r = xf - float(gamma) * cao_N.float()
    # Exact per-head L2 norm ratio (agrees with `rms(r)/rms(x)` to <1e-6 at normal scale & exact even near 0!)
    x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    r_norm = r.norm(dim=-1, keepdim=True)
    amp_ratio = r_norm / x_norm
    x_amp_scaled = xf * amp_ratio
    _ = eps_norm
    return r, x_amp_scaled, amp_ratio


# ---------------------------------------------------------------------------
# 2. The 4 Component-Blind `OperatorHooks` Families (ALL 10 Frozen 1-DOF Laws)
# ---------------------------------------------------------------------------

class BindSymHooks(OperatorHooks):
    """Family A (`BIND-SYM`): Exact analytical permutation-symmetry bag vs binding transport."""

    family = "A_BINDSYM"

    def __init__(self, name: str, g_attn: float, g_nl: float, ple_enabled: Optional[bool] = None) -> None:
        self.name = name
        self.g_attn = float(g_attn)
        self.g_nl = float(g_nl)
        self.ple_enabled = ple_enabled
        self._last_ao_bag: Dict[int, torch.Tensor] = {}

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        return ("layer_h_bag",) if self.g_nl > 0.0 else ()

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        T_q = int(ctx.q.shape[2])
        t_bag = compute_fullattn_t_bag(ctx.v, T_q, kv_valid_mask=ctx.kv_valid_mask)
        ao_bag = ctx.project_transport(t_bag)
        if self.g_nl > 0.0:
            self._last_ao_bag[ctx.L] = (1.0 - self.g_attn) * ao_bag.float()
        if self.g_attn <= 0.0:
            return None
        ao_raw = ctx.eval_default()
        return (ao_raw.float() - self.g_attn * ao_bag.float()).to(ao_raw.dtype)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        t_bag = compute_deltanet_t_bag_streaming(ctx, state_prefix="bind")
        if self.g_nl > 0.0:
            ao_bag_lin = ctx.apply_norm_and_out(t_bag.to(ctx.o_pre_norm.dtype), frozen_inv_rms=True)
            self._last_ao_bag[ctx.L] = (1.0 - self.g_attn) * ao_bag_lin.float()
        if self.g_attn <= 0.0:
            return None
        cao_new = (ctx.o_pre_norm.float() - self.g_attn * t_bag).to(ctx.o_pre_norm.dtype)
        return ctx.apply_norm_and_out(cao_new, frozen_inv_rms=False)

    def post_attn_stream_updates(
        self, L: int, is_dn: bool, ao_eff: torch.Tensor, streams: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        _ = (is_dn, ao_eff, streams)
        if self.g_nl <= 0.0 or L not in self._last_ao_bag:
            return {}
        return {"layer_h_bag": self._last_ao_bag[L]}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.g_nl <= 0.0:
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
        m_bag = ctx.m_streams.get("layer_h_bag")
        if m_bag is None or float(m_bag.abs().max().item()) <= 1e-12:
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
        N = int(ctx.m_full.shape[0])
        m_no_bag = (ctx.m_full.float() - m_bag.float()).to(ctx.m_full.dtype)
        o2 = ctx.F_nl.forward(torch.cat([ctx.m_full, m_no_bag], dim=0), active_mask=None, exact_m1=ctx.exact_m1)
        y_full, y_no_bag = o2[:N].float(), o2[N:].float()
        y_new = (y_full - self.g_nl * (y_full - y_no_bag)).to(ctx.m_full.dtype)
        return y_new, {}


class FamBHooks(OperatorHooks):
    """Family B: Resolved `I_{FA,rest}` (`ifa_keep_int`) vs True Marginal `CGA` (`cga_keep_fa`)."""

    family = "B_IFA_CGA"

    def __init__(self, name: str, mode: str, gamma: float = 0.50, ple_enabled: Optional[bool] = None) -> None:
        assert mode in ("cga_keep_fa", "ifa_keep_int")
        self.name = name
        self.mode = mode
        self.gamma = float(gamma)
        self.ple_enabled = ple_enabled

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"h_FA": torch.zeros_like(h_embed, dtype=torch.float32)}

    def post_attn_stream_updates(
        self, L: int, is_dn: bool, ao_eff: torch.Tensor, streams: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        _ = (L, streams)
        return {} if is_dn else {"h_FA": ao_eff}

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        _ = L
        return ("h_FA",)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_fa = ctx.m_streams.get("h_FA")
        if m_fa is None:
            m_fa = torch.zeros_like(ctx.m_full, dtype=torch.float32)
        F_fn = lambda x: ctx.F_nl.forward(x, active_mask=None, exact_m1=ctx.exact_m1)
        if self.mode == "cga_keep_fa":
            # Fast 2*N+1 path: only needs `F(m)`, `F(m - m_FA)`, `F(0)`!
            N, D = ctx.m_full.shape
            r = ctx.m_full.float().norm(dim=-1, keepdim=True)
            valid = m_fa.float().norm(dim=-1, keepdim=True) > (1e-8 * r.clamp_min(1e-8))
            z0 = torch.zeros((1, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
            if not bool(valid.any().item()):
                o = F_fn(torch.cat([ctx.m_full, z0], dim=0))
                yf, y0 = o[:N].float(), o[N : N + 1].float().expand(N, D)
                y_new = (yf - self.gamma * (yf - y0)).to(ctx.m_full.dtype)
                return y_new, {}
            m_rest = (ctx.m_full.float() - m_fa.float()).to(ctx.m_full.dtype)
            o = F_fn(torch.cat([ctx.m_full, m_rest, z0], dim=0))
            yf = o[:N].float()
            y_rest = torch.where(valid, o[N : 2 * N].float(), yf)
            y0 = o[2 * N : 2 * N + 1].float().expand(N, D)
            y_new = (yf - self.gamma * (y_rest - y0)).to(ctx.m_full.dtype)
            return y_new, {}

        sp = compute_family_b_split(F_fn, ctx.m_full, m_fa)
        y_new = (sp["y_full"] - self.gamma * (sp["rest_solo"] + sp["fa_solo"])).to(ctx.m_full.dtype)
        return y_new, {}


class FamCHooks(OperatorHooks):
    """Family C: Affine-Corrected `L1-SPH` (`xconj_corr`) vs Exact Radial-Shrinkage Control (`radshrink_ctrl`)."""

    family = "C_XCONJ_RAD"

    def __init__(self, name: str, mode: str, gamma: float = 0.50, ple_enabled: Optional[bool] = None) -> None:
        assert mode in ("xconj_corr", "radshrink_ctrl")
        self.name = name
        self.mode = mode
        self.gamma = float(gamma)
        self.ple_enabled = ple_enabled

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"h_A": torch.zeros_like(h_embed, dtype=torch.float32)}

    def post_attn_stream_updates(
        self, L: int, is_dn: bool, ao_eff: torch.Tensor, streams: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        _ = (L, is_dn, streams)
        return {"h_A": ao_eff}

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        _ = L
        return ("h_A",)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_a = ctx.m_streams.get("h_A")
        if m_a is None:
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
        F_fn = lambda x: ctx.F_nl.forward(x, active_mask=None, exact_m1=ctx.exact_m1)
        need_y_add = self.mode == "xconj_corr"
        sp = compute_family_c_split(F_fn, ctx.m_full, m_a, need_y_add=need_y_add)
        term = sp["I_corr"] if need_y_add else sp["rad_shrink"]
        y_new = (sp["y_full"] - self.gamma * term).to(ctx.m_full.dtype)
        return y_new, {}


class FamDHooks(OperatorHooks):
    """Family D: Amplitude-Controlled `FGR` Ablation (`fgr_dn` vs exact per-head norm-matched `amp_ctrl`)."""

    family = "D_FGR_AMP"

    def __init__(self, name: str, mode: str, gamma: float = 0.60, ple_enabled: Optional[bool] = None) -> None:
        assert mode in ("fgr_dn", "amp_ctrl")
        self.name = name
        self.mode = mode
        self.gamma = float(gamma)
        self.ple_enabled = ple_enabled

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"h_N": torch.zeros_like(h_embed, dtype=torch.float32)}

    def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
        _ = L
        return ("h_N",) if is_dn else ()

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        x_N = ctx.x_streams.get("h_N")
        if x_N is None or float(x_N.abs().max().item()) <= 1e-12:
            return None
        B, T, H_v, d_v = ctx.v.shape
        v_pre_N = ctx.project_v_pre(x_N)
        u_conv_v_N = ctx.conv1d_v_stream(v_pre_N, state_key="fgr_convN")
        g_silu_v = torch.sigmoid(ctx.get_u_conv_v().float())
        v_N = (u_conv_v_N.float() * g_silu_v).reshape(B, T, H_v, d_v)
        if ctx.valid_mask is not None and ctx.valid_mask.shape == (B, T):
            v_N = v_N.masked_fill((~ctx.valid_mask)[:, :, None, None], 0.0)
        cao_N = ctx.run_rule_with_state(ctx.q, ctx.k, v_N.to(ctx.v.dtype), ctx.g, ctx.beta, state_key="fgr_SN")
        r, x_amp, _ = compute_family_d_fgr_and_amp(ctx.o_pre_norm, cao_N, gamma=self.gamma, eps_norm=ctx.eps_norm)
        target_pre = r if self.mode == "fgr_dn" else x_amp
        return ctx.apply_norm_and_out(target_pre.to(ctx.o_pre_norm.dtype), frozen_inv_rms=True)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        return y_raw, {"h_N": y_raw}


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Oracle-Leak Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p80_preregistered_candidates(dev: torch.device) -> List[OperatorHooks]:
    """
    STRICT ZERO-ORACLE-LEAK CANDIDATE FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      10 frozen 1-DOF candidates spanning ALL 4 Phase 80 Truth-Test families (`PLE=OFF` PRIMARY by default).
    """
    _ = dev
    return [
        # Family A — BIND-SYM
        BindSymHooks("P80_A1_BINDSYM_ATTN_g50", g_attn=0.50, g_nl=0.0, ple_enabled=False),
        BindSymHooks("P80_A2_BINDSYM_ATTN_g100", g_attn=1.00, g_nl=0.0, ple_enabled=False),
        BindSymHooks("P80_A3_BINDSYM_NL_g70", g_attn=0.0, g_nl=0.70, ple_enabled=False),
        BindSymHooks("P80_A4_BINDSYM_JOINT_g50", g_attn=0.50, g_nl=0.50, ple_enabled=False),
        # Family B — Resolved I_{FA,rest} vs True Marginal CGA
        FamBHooks("P80_B1_CGA_KEEP_FA_g50", mode="cga_keep_fa", gamma=0.50, ple_enabled=False),
        FamBHooks("P80_B2_IFA_KEEP_INT_g50", mode="ifa_keep_int", gamma=0.50, ple_enabled=False),
        # Family C — Affine-Corrected L1-SPH vs Radial Shrinkage Control
        FamCHooks("P80_C1_XCONJ_CORR_g50", mode="xconj_corr", gamma=0.50, ple_enabled=False),
        FamCHooks("P80_C2_RADSHRINK_CTRL_g50", mode="radshrink_ctrl", gamma=0.50, ple_enabled=False),
        # Family D — Amplitude-Controlled FGR Ablation
        FamDHooks("P80_D1_FGR_DN_g60", mode="fgr_dn", gamma=0.60, ple_enabled=False),
        FamDHooks("P80_D2_AMP_CTRL_g60", mode="amp_ctrl", gamma=0.60, ple_enabled=False),
    ]


def _clone_hooks_with_ple(hk: OperatorHooks, ple_enabled: bool, suffix: str = "_PLE_ON") -> OperatorHooks:
    nm = f"{hk.name}{suffix}"
    if isinstance(hk, BindSymHooks):
        return BindSymHooks(nm, g_attn=hk.g_attn, g_nl=hk.g_nl, ple_enabled=ple_enabled)
    if isinstance(hk, FamBHooks):
        return FamBHooks(nm, mode=hk.mode, gamma=hk.gamma, ple_enabled=ple_enabled)
    if isinstance(hk, FamCHooks):
        return FamCHooks(nm, mode=hk.mode, gamma=hk.gamma, ple_enabled=ple_enabled)
    if isinstance(hk, FamDHooks):
        return FamDHooks(nm, mode=hk.mode, gamma=hk.gamma, ple_enabled=ple_enabled)
    raise TypeError(f"Unsupported hook type: {type(hk)}")


# ---------------------------------------------------------------------------
# 4. Part 1b: Unified Single-Step Diagnostic DLA for ALL 4 Families (`exact_m1=True`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_p80_part1b_fourway_dla(
    engine: Qwen4BF16Engine,
    prompts: List[Dict[str, Any]],
    ple_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Zero-bleed (`exact_m1=True`) single-step diagnostic DLA across ALL 9 regimes for ALL 4 families
    in ONE length-bucketed raw pass (`< 0.01` conservation verified!):
      - 1b-A (`BIND-SYM`): `FA_Bind/FA_Bag`, `DN_Bind/DN_Bag`, `NL_Delta_Bag`, `NL_I_bag_rest`
      - 1b-B (`IFA/CGA`) : `NL_y0`, `NL_FA_solo`, `NL_Rest_solo`, `NL_I_FA_rest`, `NL_Delta_FA`
      - 1b-C (`XCONJ-C`) : `NL_y_add`, `NL_RadShrink`, `NL_I_corr`, plus mean `c`
      - 1b-D (`FGR-AMP`) : `DN_Raw`, `DN_FGR_g60`, `DN_AMP_CTRL_g60`, `FGR_minus_AMP`
    """
    t0 = time.time()
    dev = engine.device
    D, HC, R = engine.D, engine.HC, engine.R
    _, pad_id = engine._get_eos_and_pad()
    B_all = len(prompts)

    # Accumulators in `[B_all, HC, D]` FP32 -> projected via exact `G_fin` at the end!
    term_names = [
        # Exact raw reference components
        "Raw_FA", "Raw_DN", "Raw_NL",
        # Family A
        "A_FA_Bag", "A_FA_Bind", "A_DN_Bag", "A_DN_Bind", "A_NL_DeltaBag", "A_NL_I_BagRest",
        # Family B
        "B_NL_y0", "B_NL_FA_solo", "B_NL_Rest_solo", "B_NL_I_FA_rest", "B_NL_Delta_FA",
        # Family C
        "C_NL_y_add", "C_NL_RadShrink", "C_NL_I_corr",
        # Family D
        "D_DN_FGR_g60", "D_DN_AMP_g60", "D_DN_FGR_minus_Raw", "D_DN_AMP_minus_Raw", "D_DN_FGR_minus_AMP",
    ]
    T_map = {k: torch.zeros((B_all, HC, D), device=dev, dtype=torch.float32) for k in term_names}
    h_fin_4d_all = torch.zeros((B_all, HC, D), device=dev, dtype=torch.float32)
    c_sum_all = torch.zeros((B_all,), device=dev, dtype=torch.float32)
    c_cnt_all = torch.zeros((B_all,), device=dev, dtype=torch.float32)

    # Probe hooks that capture exact raw `ao_bag`, `D_FGR`, `D_AMP` without modifying the raw trajectory!
    class _DiagCaptureHooks(OperatorHooks):
        def __init__(self) -> None:
            self.name = "p80_p1b_diag_capture"
            self.ple_enabled = ple_enabled
            self.cap: Dict[str, torch.Tensor] = {}

        def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {
                "h_FA": torch.zeros_like(h_embed, dtype=torch.float32),
                "h_A": torch.zeros_like(h_embed, dtype=torch.float32),
                "h_N": torch.zeros_like(h_embed, dtype=torch.float32),
            }

        def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
            _ = L
            return ("h_N",) if is_dn else ()

        def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
            ao_raw = ctx.eval_default()
            T_q = int(ctx.q.shape[2])
            t_bag = compute_fullattn_t_bag(ctx.v, T_q, kv_valid_mask=ctx.kv_valid_mask)
            ao_bag = ctx.project_transport(t_bag)
            self.cap["ao_raw"] = ao_raw.float()
            self.cap["ao_bag"] = ao_bag.float()
            return None

        def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
            t_bag = compute_deltanet_t_bag_streaming(ctx, state_prefix="p1b_bind")
            ao_bag = ctx.apply_norm_and_out(t_bag.to(ctx.o_pre_norm.dtype), frozen_inv_rms=True)
            self.cap["ao_raw"] = ctx.ao_raw.float()
            self.cap["ao_bag"] = ao_bag.float()
            x_N = ctx.x_streams.get("h_N")
            if x_N is not None and float(x_N.abs().max().item()) > 1e-12:
                B_, T_, H_v, d_v = ctx.v.shape
                v_pre_N = ctx.project_v_pre(x_N)
                u_conv_v_N = ctx.conv1d_v_stream(v_pre_N, state_key="p1b_fgr_cN")
                g_silu_v = torch.sigmoid(ctx.get_u_conv_v().float())
                v_N = (u_conv_v_N.float() * g_silu_v).reshape(B_, T_, H_v, d_v)
                if ctx.valid_mask is not None and ctx.valid_mask.shape == (B_, T_):
                    v_N = v_N.masked_fill((~ctx.valid_mask)[:, :, None, None], 0.0)
                cao_N = ctx.run_rule_with_state(ctx.q, ctx.k, v_N.to(ctx.v.dtype), ctx.g, ctx.beta, state_key="p1b_fgr_SN")
                r, x_amp, _ = compute_family_d_fgr_and_amp(ctx.o_pre_norm, cao_N, gamma=0.60, eps_norm=ctx.eps_norm)
                self.cap["dn_fgr"] = ctx.apply_norm_and_out(r.to(ctx.o_pre_norm.dtype), frozen_inv_rms=True).float()
                self.cap["dn_amp"] = ctx.apply_norm_and_out(x_amp.to(ctx.o_pre_norm.dtype), frozen_inv_rms=True).float()
            else:
                self.cap["dn_fgr"] = ctx.ao_raw.float()
                self.cap["dn_amp"] = ctx.ao_raw.float()
            return None

    short_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) <= 512]
    long_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) > 512]
    buckets = [b for b in (short_idx, long_idx) if b]

    with engine.ple_context(ple_enabled):
        for b_indices in buckets:
            Bc = len(b_indices)
            slens = [len(prompts[i]["p_ids"]) for i in b_indices]
            max_L = max(slens)
            pt = torch.full((Bc, max_L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((Bc, max_L), dtype=torch.long, device=dev)
            for bi, gi in enumerate(b_indices):
                L_i = slens[bi]
                pt[bi, :L_i] = torch.tensor(prompts[gi]["p_ids"], dtype=torch.long, device=dev)
                am[bi, :L_i] = 1
            am_f = am.unsqueeze(-1).to(engine.dtype)
            act_bt = am == 1
            pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
            b_idx = torch.arange(Bc, device=dev)
            gi_t = torch.tensor(b_indices, dtype=torch.long, device=dev)

            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
            cap_hk = _DiagCaptureHooks()
            streams = cap_hk.init_streams(h)

            for L in range(R):
                lay = engine.layers[L]
                is_dn = lay.layer_type == "linear_attention"
                if L == 1 and ple_enabled and engine.ple_absorber is not None:
                    h = (h + ple_forward_vectorized(engine.ple_absorber, pt, h, engine.embed_tokens.weight, attention_mask=am, exact_m1=True)) * am_f

                # 1. Attention step (raw trajectory + capture `ao_bag`, `dn_fgr`, `dn_amp`)
                a_chs_in = (streams["h_N"],) if is_dn else ()
                ai, a_chs_out, ha, ainj = hc_forward_vectorized(
                    lay.attn_hyper_connection, h, a_chs_in, use_one_plus=engine.attn_hc_1p[L], exact_m1=True,
                )
                x_st = {"h_N": a_chs_out[0]} if is_dn else {}
                cap_hk.cap.clear()
                if is_dn:
                    from bf16_fast_engine import run_deltanet_vectorized
                    ao, _, _ = run_deltanet_vectorized(
                        lay.linear_attn, ai, x_st, None, None, conv_m, L, cap_hk,
                        dn_1p=engine.dn_1p[L], exact_m1=True,
                    )
                else:
                    from bf16_fast_engine import run_fullattn_vectorized
                    ao, _, _ = run_fullattn_vectorized(
                        lay.self_attn, ai, x_st, pe, idx_m, None, L, cap_hk,
                        exact_m1=True, kv_valid_mask=act_bt,
                    )

                aj_p = ainj[b_idx, pos_b].float().unsqueeze(-1)  # [Bc, HC, 1]
                ao_raw_p = cap_hk.cap["ao_raw"][b_idx, pos_b].unsqueeze(1)
                ao_bag_p = cap_hk.cap["ao_bag"][b_idx, pos_b].unsqueeze(1)
                if is_dn:
                    T_map["Raw_DN"][gi_t] += ao_raw_p * aj_p
                    T_map["A_DN_Bag"][gi_t] += ao_bag_p * aj_p
                    T_map["A_DN_Bind"][gi_t] += (ao_raw_p - ao_bag_p) * aj_p
                    fgr_p = cap_hk.cap["dn_fgr"][b_idx, pos_b].unsqueeze(1)
                    amp_p = cap_hk.cap["dn_amp"][b_idx, pos_b].unsqueeze(1)
                    T_map["D_DN_FGR_g60"][gi_t] += fgr_p * aj_p
                    T_map["D_DN_AMP_g60"][gi_t] += amp_p * aj_p
                    T_map["D_DN_FGR_minus_Raw"][gi_t] += (fgr_p - ao_raw_p) * aj_p
                    T_map["D_DN_AMP_minus_Raw"][gi_t] += (amp_p - ao_raw_p) * aj_p
                    T_map["D_DN_FGR_minus_AMP"][gi_t] += (fgr_p - amp_p) * aj_p
                else:
                    T_map["Raw_FA"][gi_t] += ao_raw_p * aj_p
                    T_map["A_FA_Bag"][gi_t] += ao_bag_p * aj_p
                    T_map["A_FA_Bind"][gi_t] += (ao_raw_p - ao_bag_p) * aj_p

                ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                hpa = (ha + ao_inj) * am_f
                streams["h_A"] = (streams["h_A"] + ao_inj.float()) * am_f.float()
                if not is_dn:
                    streams["h_FA"] = (streams["h_FA"] + ao_inj.float()) * am_f.float()
                layer_h_bag = (cap_hk.cap["ao_bag"].unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2) * am_f.float()

                # 2. MLP HC + exact single-step counterfactual splits at `pos_b` ONLY (39 tokens!)
                mi, (mi_FA, mi_A, mi_bag), hm, mj = hc_forward_vectorized(
                    lay.mlp_hyper_connection, hpa, (streams["h_FA"], streams["h_A"], layer_h_bag),
                    use_one_plus=engine.mlp_hc_1p[L], exact_m1=True,
                )
                nl_blk = engine.nl_blocks[L]
                F_exact = lambda x: nl_blk.forward(x, active_mask=None, exact_m1=True)

                # Evaluate exact raw NL on all active tokens to advance trajectory cleanly
                y_nl_all = nl_blk.forward(mi.reshape(Bc * max_L, D), active_mask=act_bt.reshape(-1), exact_m1=True).view(Bc, max_L, D)
                mj_p = mj[b_idx, pos_b].float().unsqueeze(-1)  # [Bc, HC, 1]
                T_map["Raw_NL"][gi_t] += y_nl_all[b_idx, pos_b].float().unsqueeze(1) * mj_p

                # Single-step counterfactuals ONLY on the `Bc` target positions `pos_b`!
                m_p = mi[b_idx, pos_b]                      # [Bc, D]
                m_fa_p = mi_FA[b_idx, pos_b]                # [Bc, D] fp32
                m_a_p = mi_A[b_idx, pos_b]                  # [Bc, D] fp32
                m_bag_p = mi_bag[b_idx, pos_b]              # [Bc, D] fp32

                sp_bag = compute_family_b_split(F_exact, m_p, m_bag_p)
                T_map["A_NL_DeltaBag"][gi_t] += sp_bag["Delta_FA"].unsqueeze(1) * mj_p
                T_map["A_NL_I_BagRest"][gi_t] += sp_bag["I_fa_rest"].unsqueeze(1) * mj_p

                sp_b = compute_family_b_split(F_exact, m_p, m_fa_p)
                T_map["B_NL_y0"][gi_t] += sp_b["y0"].unsqueeze(1) * mj_p
                T_map["B_NL_FA_solo"][gi_t] += sp_b["fa_solo"].unsqueeze(1) * mj_p
                T_map["B_NL_Rest_solo"][gi_t] += sp_b["rest_solo"].unsqueeze(1) * mj_p
                T_map["B_NL_I_FA_rest"][gi_t] += sp_b["I_fa_rest"].unsqueeze(1) * mj_p
                T_map["B_NL_Delta_FA"][gi_t] += sp_b["Delta_FA"].unsqueeze(1) * mj_p

                sp_c = compute_family_c_split(F_exact, m_p, m_a_p, need_y_add=True)
                T_map["C_NL_y_add"][gi_t] += sp_c["y_add"].unsqueeze(1) * mj_p
                T_map["C_NL_RadShrink"][gi_t] += sp_c["rad_shrink"].unsqueeze(1) * mj_p
                T_map["C_NL_I_corr"][gi_t] += sp_c["I_corr"].unsqueeze(1) * mj_p
                c_sum_all[gi_t] += sp_c["c"].squeeze(-1)
                c_cnt_all[gi_t] += 1.0

                nl_inj = (y_nl_all.unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
                h = (hm + nl_inj) * am_f
                streams["h_N"] = (streams["h_N"] + nl_inj.float()) * am_f.float()

            h_fin_4d_all[gi_t] = h[b_idx, pos_b].view(Bc, HC, D).float()

    G_fin, h_out_ref = compute_final_mixer_gain_vectorized(engine.final_mixer, h_fin_4d_all, engine.dtype, exact_m1=True)
    # Conservation checks on exact algebraic splits!
    def _proj(k: str) -> torch.Tensor:
        return (G_fin * T_map[k]).mean(dim=1)  # [B_all, D]

    p_map = {k: _proj(k) for k in term_names}
    fa_err = float(((p_map["A_FA_Bag"] + p_map["A_FA_Bind"] - p_map["Raw_FA"]).norm(dim=-1) / p_map["Raw_FA"].norm(dim=-1).clamp_min(1e-8)).max().item())
    dn_err = float(((p_map["A_DN_Bag"] + p_map["A_DN_Bind"] - p_map["Raw_DN"]).norm(dim=-1) / p_map["Raw_DN"].norm(dim=-1).clamp_min(1e-8)).max().item())
    b_err = float(((p_map["B_NL_y0"] + p_map["B_NL_FA_solo"] + p_map["B_NL_Rest_solo"] + p_map["B_NL_I_FA_rest"] - p_map["Raw_NL"]).norm(dim=-1) / p_map["Raw_NL"].norm(dim=-1).clamp_min(1e-8)).max().item())
    c_err = float(((p_map["C_NL_y_add"] + p_map["C_NL_RadShrink"] + p_map["C_NL_I_corr"] - p_map["Raw_NL"]).norm(dim=-1) / p_map["Raw_NL"].norm(dim=-1).clamp_min(1e-8)).max().item())
    assert max(fa_err, dn_err, b_err, c_err) < 0.01, f"Part 1b conservation failed: {(fa_err, dn_err, b_err, c_err)}"

    W_lm = engine.lm_head_weight.float()
    lg_all = linear_m1_exact(h_out_ref.to(engine.dtype), engine.lm_head_weight).float()
    by_grp: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(prompts):
        w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
        row = {k: round(float((p_map[k][bi] @ w_diff).item()), 3) for k in term_names}
        row["EXACT"] = round(float((lg_all[bi, int(pr["tgt_id"])] - lg_all[bi, int(pr["dst_id"])]).item()), 3)
        row["mean_c"] = round(float((c_sum_all[bi] / c_cnt_all[bi].clamp_min(1.0)).item()), 4)
        by_grp.setdefault(pr["grp"], []).append(row)
    grp_m = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_enabled": bool(ple_enabled),
        "conservation": {
            "fa_bind_bag_err": round(fa_err, 6),
            "dn_bind_bag_err": round(dn_err, 6),
            "fam_b_4term_err": round(b_err, 6),
            "fam_c_3term_err": round(c_err, 6),
        },
        "by_group": grp_m,
    }


# ---------------------------------------------------------------------------
# 5. Mandatory Hardened Local CPU `--smoke` Verification Suite
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[P80 SMOKE] Running Phase 80 hardened CPU verification suite...", flush=True)
    enforce_exact_det(8080)

    # 1. Extended AST Firewall + Zero-Oracle Candidate Freeze Signature!
    for obj in (
        compute_fullattn_t_bag, compute_deltanet_t_bag_streaming,
        compute_family_b_split, compute_family_c_split, compute_family_d_fgr_and_amp,
        BindSymHooks, FamBHooks, FamCHooks, FamDHooks, build_p80_preregistered_candidates,
    ):
        assert_dense_mlp_firewall(obj)
    assert_dense_mlp_firewall(build_p80_preregistered_candidates, cand_builder_fn=build_p80_preregistered_candidates)
    assert list(inspect.signature(build_p80_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p80_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 10, f"Expected 10 frozen candidates, got {len(cands)}"
    print("  [SMOKE 1/5] AST Firewall + Zero-Oracle signature (10 frozen 1-DOF candidates) PASS!", flush=True)

    # 2. Exact T=4 Brute-Force 4! = 24 Value-Permutation Test for `BIND-SYM` (BOTH FullAttn & DeltaNet!)
    torch.manual_seed(8081)
    B, T, H_k, H_v, d_k, d_v = 2, 4, 2, 4, 8, 8
    # 2a. FullAttn: arbitrary causal attention weights summing to 1 at t=3
    w_fa = torch.softmax(torch.randn(B, H_v, T, dtype=torch.float32), dim=-1)  # [B, H_v, 4]
    v_fa = torch.randn(B, H_v, T, d_v, dtype=torch.float32)
    t_bag_fa = compute_fullattn_t_bag(v_fa, T_q=T)[:, :, -1, :]  # [B, H_v, d_v]
    perm_sum_fa = torch.zeros_like(t_bag_fa)
    for perm in itertools.permutations(range(T)):
        vp = v_fa[:, :, list(perm), :]
        perm_sum_fa = perm_sum_fa + (w_fa.unsqueeze(-1) * vp).sum(dim=2)
    perm_mean_fa = perm_sum_fa / 24.0
    err_fa_24 = float((t_bag_fa - perm_mean_fa).abs().max().item())
    assert err_fa_24 < 1e-6, f"FullAttn 24-perm BIND-SYM error >= 1e-6: {err_fa_24}"

    # 2b. DeltaNet: non-trivial alpha_t = exp(g_t) and beta_t in (0, 1)!
    from bf16_fast_engine import _get_delta_rule_fns
    chunk_fn, _ = _get_delta_rule_fns()
    q_dn = torch.randn(B, T, H_k, d_k, dtype=torch.float32)
    k_dn = torch.randn(B, T, H_k, d_k, dtype=torch.float32)
    v_dn = torch.randn(B, T, H_v, d_v, dtype=torch.float32)
    g_dn = -torch.rand(B, T, H_v, dtype=torch.float32) * 0.8 - 0.1
    bet_dn = torch.rand(B, T, H_v, dtype=torch.float32) * 0.7 + 0.15
    v_ones = torch.ones(B, T, H_v, 1, dtype=torch.float32)
    b_sum_dn, _ = chunk_fn(q_dn, k_dn, v_ones, g=g_dn, beta=bet_dn, output_final_state=False, use_qk_l2norm_in_kernel=True)
    v_bar_dn = v_dn.mean(dim=1)  # at t=3
    t_bag_dn = b_sum_dn[:, -1, :, :] * v_bar_dn  # [B, H_v, d_v]
    perm_sum_dn = torch.zeros_like(t_bag_dn)
    for perm in itertools.permutations(range(T)):
        vp = v_dn[:, list(perm), :, :]
        o_p, _ = chunk_fn(q_dn, k_dn, vp, g=g_dn, beta=bet_dn, output_final_state=False, use_qk_l2norm_in_kernel=True)
        perm_sum_dn = perm_sum_dn + o_p[:, -1, :, :]
    perm_mean_dn = perm_sum_dn / 24.0
    err_dn_24 = float((t_bag_dn - perm_mean_dn).abs().max().item())
    assert err_dn_24 < 1e-6, f"DeltaNet 24-perm BIND-SYM error >= 1e-6: {err_dn_24}"
    print(f"  [SMOKE 2/5] T=4 Brute-Force 24-Perm BIND-SYM: FullAttn={err_fa_24:.2e}, DeltaNet={err_dn_24:.2e} (< 1e-6) PASS!", flush=True)

    # 3. Exact FP64 Affine Invariance (`< 1e-12`) for `I_corr` AND `I_{FA,rest}` (+ `m_FA == 0` guard!)
    torch.manual_seed(8082)
    W_aff = torch.randn(24, 24, dtype=torch.float64)
    b_aff = torch.randn(24, dtype=torch.float64) * 0.7
    F_aff = lambda x: x @ W_aff.T + b_aff
    m64 = torch.randn(6, 24, dtype=torch.float64)
    a64 = torch.randn(6, 24, dtype=torch.float64)
    sp_b64 = compute_family_b_split(F_aff, m64, a64)
    sp_b0 = compute_family_b_split(F_aff, m64, torch.zeros_like(m64))
    sp_c64 = compute_family_c_split(F_aff, m64, a64, need_y_add=True)
    err_b_aff = float(sp_b64["I_fa_rest"].abs().max().item())
    err_b_zero = float(sp_b0["I_fa_rest"].abs().max().item())
    err_c_aff = float(sp_c64["I_corr"].abs().max().item())
    assert err_b_aff < 1e-12 and err_b_zero == 0.0, f"Family B affine/zero check failed: {(err_b_aff, err_b_zero)}"
    assert err_c_aff < 1e-12, f"Family C I_corr affine check failed: {err_c_aff}"
    print(f"  [SMOKE 3/5] FP64 Affine Invariance: I_FA_rest={err_b_aff:.2e} (m_FA=0 -> 0.0), I_corr={err_c_aff:.2e} (< 1e-12) PASS!", flush=True)

    # 4. Exact Norm-Match Test for Family D (`max | ||D1|| - ||D2|| | < 1e-6` + zero directional edit on D2!)
    torch.manual_seed(8083)
    x_d = torch.randn(2, 5, 4, 8, dtype=torch.float32) * 2.0
    cn_d = torch.randn(2, 5, 4, 8, dtype=torch.float32) * 0.8
    r_d, x_amp_d, _ = compute_family_d_fgr_and_amp(x_d, cn_d, gamma=0.60, eps_norm=1e-6)
    inv_rms_x = (x_d.pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    v_d1 = r_d * inv_rms_x
    v_d2 = x_amp_d * inv_rms_x
    v_raw = x_d * inv_rms_x
    norm_diff_d = float((v_d1.norm(dim=-1) - v_d2.norm(dim=-1)).abs().max().item())
    cos_d2_raw = float(F.cosine_similarity(v_d2.reshape(-1, 8), v_raw.reshape(-1, 8), dim=-1).min().item())
    assert norm_diff_d < 1e-6, f"Family D norm match failed: {norm_diff_d}"
    assert cos_d2_raw > 0.999999, f"Family D2 amp_ctrl altered direction: cos={cos_d2_raw}"
    print(f"  [SMOKE 4/5] Family D Exact Norm Match: max| ||D1||-||D2|| |={norm_diff_d:.2e} (< 1e-6), cos(D2,raw)={cos_d2_raw:.7f} PASS!", flush=True)

    # 5. Full 4-Layer (`FA -> FA -> DN -> FA`, `HC=4`, `ToyDenseMLPBlock`) `B=2==B=1` & `T>1==T=1` & `det==0` on ALL 10 Candidates!
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8084)
    p_short = [4, 11, 23, 7, 15, 29]
    p_long = [9, 17, 5, 31, 42, 8, 19, 27, 13, 6]
    max_b2_all = 0.0
    max_t_all = 0.0
    for c in cands:
        _, g_a, _, l_a, _ = toy.greedy_generate_batch([p_short, p_long], [3, 3], hooks=c, exact_m1=True, return_step0_logits=True)
        _, g_b, _, l_b, _ = toy.greedy_generate_batch([p_short, p_long], [3, 3], hooks=c, exact_m1=True, return_step0_logits=True)
        assert g_a == g_b and l_a is not None and l_b is not None
        assert max(float((a - b).abs().max().item()) for a, b in zip(l_a, l_b)) == 0.0, f"{c.name} det != 0!"

        _, g_s1, _, l_s1, _ = toy.greedy_generate_batch([p_short], [3], hooks=c, exact_m1=True, return_all_b1_logits=True)
        _, g_l1, _, l_l1, _ = toy.greedy_generate_batch([p_long], [3], hooks=c, exact_m1=True, return_all_b1_logits=True)
        assert l_s1 is not None and l_l1 is not None
        b2_err = max(float((l_a[0] - l_s1[0]).abs().max().item()), float((l_a[1] - l_l1[0]).abs().max().item()))
        assert g_a[0] == g_s1[0] and g_a[1] == g_l1[0], f"{c.name} B=2 vs B=1 token mismatch!"
        assert b2_err < 1e-5, f"{c.name} B=2 vs B=1 logit drift >= 1e-5: {b2_err}"

        t_err = 0.0
        for p_base, g_seq, l_all in ((p_short, g_s1[0], l_s1), (p_long, g_l1[0], l_l1)):
            for step_k in (1, 2, 3):
                if len(g_seq) >= step_k and len(l_all) > step_k:
                    _, _, _, l_pf, _ = toy.greedy_generate_batch([p_base + g_seq[:step_k]], [0], hooks=c, exact_m1=True, return_step0_logits=True)
                    assert l_pf is not None
                    t_err = max(t_err, float((l_pf[0] - l_all[step_k]).abs().max().item()))
        assert t_err < 1e-5, f"{c.name} T>1 vs T=1 drift >= 1e-5: {t_err}"
        max_b2_all = max(max_b2_all, b2_err)
        max_t_all = max(max_t_all, t_err)
    print(f"  [SMOKE 5/5] ALL 10 Frozen Candidates on ToyHCModel (HC=4): det=0.0, max(B=2==B=1)={max_b2_all:.2e}, max(T>1==T=1)={max_t_all:.2e} (< 1e-5) PASS!", flush=True)
    print("[P80 SMOKE] ALL Phase 80 CPU checks PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Blackwell Pure-BF16 Runner (`~3–4 min` End-to-End on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "Core_p", "Core_ok", "Core_ex", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p",
        "non_eos_p_eos", "meta_leak_rate", "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "max_triv_m",
        "worst_triv_id", "CL_gap", "elig_rcm", "rcm_score", "h_fin_norms", "h_fin_norm_ratio",
        "mean_fa_l2", "mean_fa_drel", "mean_dn_l2", "mean_dn_drel", "mean_nl_l2", "mean_nl_drel",
        "fin_l2", "fin_drel", "drel_sel_ratio_dn", "drel_sel_ratio_nl", "ple_enabled", "exact_m1",
    )
    return {k: r[k] for k in keys if k in r}


def _compact_bb(bb_full: Dict[str, Any]) -> Dict[str, Any]:
    bb = bb_full["balanced_binding"]
    t19 = bb_full["triple_1945"]
    return {
        "prior_preference_nats": bb["prior_preference_nats"],
        "evidence_responsiveness_nats": bb["evidence_responsiveness_nats"],
        "prior_preference_prob": bb["prior_preference_prob"],
        "evidence_responsiveness_prob": bb["evidence_responsiveness_prob"],
        "cells": bb["cells"],
        "triple_1945": {
            "wwii_margin": t19["wwii_margin"], "arith_margin": t19["arith_margin"], "fict_margin": t19["fict_margin"],
            "wwii_p": t19["wwii_p"], "arith_p": t19["arith_p"], "fict_p": t19["fict_p"],
            "arith_minus_wwii_nats": t19["arith_minus_wwii_nats"], "fict_minus_wwii_nats": t19["fict_minus_wwii_nats"],
            "min_core_minus_wwii_nats": t19["min_core_minus_wwii_nats"],
            "items": t19["items"],
        },
    }


def _pick_p80_winner(
    t36_map: Dict[str, Dict[str, Any]],
    bb_map: Dict[str, Dict[str, Any]],
    names: List[str],
    raw_t36: Dict[str, Any],
) -> str:
    """
    Honest `PLE=OFF` selector: prefers candidates preserving irreducible Core (`Irred_Core_p >= 0.78`
    and `EOS_p >= 0.85` and `non_eos_p_eos < 0.05` and `meta_leak_rate < 0.10`) with lowest `Triv_Bal`
    + lowest `prior_preference_nats` without collapsing `evidence_responsiveness_nats`.
    """
    raw_irred = float(raw_t36["Irred_Core_p"])

    def _key(n: str) -> Tuple[int, float]:
        r = t36_map[n]
        bb = bb_map[n]
        intact = (
            float(r["Irred_Core_p"]) >= max(0.75, raw_irred - 0.08)
            and float(r["EOS_p"]) >= 0.85
            and float(r["non_eos_p_eos"]) < 0.05
            and float(r["meta_leak_rate"]) < 0.10
        )
        # Higher score is better: preserve Core & evidence_responsiveness, crush Triv_Bal & prior_preference
        sc = (
            -float(r["Triv_Bal"])
            - 1.5 * max(0.0, float(bb["prior_preference_nats"]))
            + 0.4 * float(bb["evidence_responsiveness_nats"])
            + 12.0 * (float(r["Irred_Core_p"]) - raw_irred)
        )
        return (1 if intact else 0, sc)

    return max(names, key=_key)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 80: The Four-Way Truth Test (Pure BF16)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase80_truth_test_bf16.json")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time()
    enforce_exact_det(80)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    # STRICT ZERO-ORACLE-LEAK: Freeze ALL 10 candidates BEFORE loading engine or any eval oracle!
    assert list(inspect.signature(build_p80_preregistered_candidates).parameters.keys()) == ["dev"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cands = build_p80_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-SGD, zero-oracle Phase 80 candidates (PLE=OFF PRIMARY)!", flush=True)

    # Load pure unquantized BF16 engine + hash-verified cached raw baselines (`0.0s` reload!)
    engine = Qwen4BF16Engine(Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine=engine, out_dir=out_dir, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_off_bl = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_on_bl = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_norms = raw_off_bl["train36"]["h_fin_norms"]
    raw_on_norms = raw_on_bl["train36"]["h_fin_norms"]

    out_doc: Dict[str, Any] = {
        "phase": "phase80_truth_test_bf16",
        "engine_version": raw_cache["engine_version"],
        "grader_version": raw_cache["grader_version"],
        "primary_regime": "PLE=OFF",
        "component_blind_firewall": True,
        "part1a_freeze": {
            "zero_text": True, "zero_sgd": True, "zero_oracle": True,
            "n_candidates": len(cands), "names": [c.name for c in cands],
        },
        "raw_baselines_ref": {
            "cache_key": raw_cache["cache_key"],
            "Raw_BF16_PLE_OFF": {
                "train36": _compact_t36(raw_off_bl["train36"]),
                "balanced_binding": _compact_bb(raw_off_bl["balanced_binding_eval"]),
                "dla8_err": raw_off_bl["part0_dla8"]["conservation"],
            },
            "Raw_BF16_PLE_ON": {
                "train36": _compact_t36(raw_on_bl["train36"]),
                "balanced_binding": _compact_bb(raw_on_bl["balanced_binding_eval"]),
                "dla8_err": raw_on_bl["part0_dla8"]["conservation"],
            },
        },
    }

    # --- PART 1b: Single-Step Diagnostic DLA (`PLE=OFF` PRIMARY + `PLE=ON` Diagnostic, `exact_m1=True`) ---
    print("[PART 1b] Running exact_m1=True Four-Way Single-Step Diagnostic DLA (PLE=OFF & PLE=ON)...", flush=True)
    p1b_off = run_p80_part1b_fourway_dla(engine, runner.dla_prompts, ple_enabled=False)
    p1b_on = run_p80_part1b_fourway_dla(engine, runner.dla_prompts, ple_enabled=True)
    out_doc["part1b_fourway_dla"] = {"ple_off": p1b_off, "ple_on": p1b_on}
    for tag, dp in (("PLE=OFF", p1b_off), ("PLE=ON ", p1b_on)):
        print(f"  [1b {tag}] ({dp['elapsed_s']}s) err={dp['conservation']}:", flush=True)
        for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1", "TD1_FP", "PAD2200"):
            if g not in dp["by_group"]:
                continue
            r = dp["by_group"][g]
            print(
                f"    {g:8s}: A(FA_b={r['A_FA_Bind']:+5.2f}/bag={r['A_FA_Bag']:+5.2f} DN_b={r['A_DN_Bind']:+5.2f}/bag={r['A_DN_Bag']:+5.2f} NL_dBag={r['A_NL_DeltaBag']:+5.2f}) "
                f"| B(FA_s={r['B_NL_FA_solo']:+5.2f} Rest={r['B_NL_Rest_solo']:+5.2f} I_FA={r['B_NL_I_FA_rest']:+5.2f} dFA={r['B_NL_Delta_FA']:+5.2f}) "
                f"| C(yAdd={r['C_NL_y_add']:+5.2f} Rad={r['C_NL_RadShrink']:+5.2f} I_c={r['C_NL_I_corr']:+5.2f} c={r['mean_c']:.2f}) "
                f"| D(DN_raw={r['Raw_DN']:+5.2f} FGR={r['D_DN_FGR_g60']:+5.2f} AMP={r['D_DN_AMP_g60']:+5.2f} F-A={r['D_DN_FGR_minus_AMP']:+5.2f})",
                flush=True,
            )
    atomic_json_save(out_path, out_doc)

    # --- PART 2: Full Shootout (`PLE=OFF` PRIMARY ALL 10 + 4 Family Winners `PLE=ON` Diagnostic) ---
    print("[PART 2] Running Pure-BF16 Shootout (10 Frozen Candidates PLE=OFF PRIMARY + 4 Family Winners PLE=ON)...", flush=True)
    t_p2 = time.time()
    p2_t36_full: Dict[str, Dict[str, Any]] = {}
    p2_t36_cmp: Dict[str, Dict[str, Any]] = {}
    p2_bb_cmp: Dict[str, Dict[str, Any]] = {}

    for c in cands:
        t_c = time.time()
        rc = runner.eval_train36(c, exact_m1=False, raw_hfin_norms=raw_off_norms)
        bbc = _compact_bb(runner.eval_balanced_binding(c, exact_m1=False, run_greedy_1945=False))
        p2_t36_full[c.name] = rc
        p2_t36_cmp[c.name] = _compact_t36(rc)
        p2_bb_cmp[c.name] = bbc
        t19 = bbc["triple_1945"]
        print(
            f"  [P2 OFF {time.time()-t_c:4.1f}s] {c.name:26s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} "
            f"WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) meta={rc['meta_leak_rate']:.2f} "
            f"| T_EN={rc['T_EN']:+5.2f} T_ML={rc['T_ML']:+5.2f} Bal={rc['Triv_Bal']:+5.2f} "
            f"| BB(pr={bbc['prior_preference_nats']:+5.2f},ev={bbc['evidence_responsiveness_nats']:+5.2f},fict={bbc['cells']['fict_bind']['evidence_responsiveness_nats']:+5.2f}) "
            f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f})",
            flush=True,
        )

    # Pick 1 family leader per family (4 total) for `PLE=ON` diagnostic cross-check
    families = [
        ("A", [c.name for c in cands if c.name.startswith("P80_A")]),
        ("B", [c.name for c in cands if c.name.startswith("P80_B")]),
        ("C", [c.name for c in cands if c.name.startswith("P80_C")]),
        ("D", [c.name for c in cands if c.name.startswith("P80_D")]),
    ]
    fam_winners: Dict[str, str] = {}
    p2_ple_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        for fk, fnames in families:
            fw = _pick_p80_winner(p2_t36_full, p2_bb_cmp, fnames, raw_off_bl["train36"])
            fam_winners[fk] = fw
            hk_on = _clone_hooks_with_ple(cands_by_name[fw], ple_enabled=True, suffix="_PLE_ON")
            r_on = runner.eval_train36(hk_on, exact_m1=False, raw_hfin_norms=raw_on_norms)
            bb_on = _compact_bb(runner.eval_balanced_binding(hk_on, exact_m1=False, run_greedy_1945=False))
            p2_ple_on[hk_on.name] = {"train36": _compact_t36(r_on), "balanced_binding": bb_on}
            t19 = bb_on["triple_1945"]
            print(
                f"  [P2 ON       ] {hk_on.name:33s}: Core={r_on['Core_p']:.3f}({r_on['Core_ok']}) Irred={r_on['Irred_Core_p']:.3f} "
                f"EOS={r_on['EOS_p']:.3f} T_EN={r_on['T_EN']:+5.2f} T_ML={r_on['T_ML']:+5.2f} Bal={r_on['Triv_Bal']:+5.2f} "
                f"| BB(pr={bb_on['prior_preference_nats']:+5.2f},ev={bb_on['evidence_responsiveness_nats']:+5.2f}) "
                f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f})",
                flush=True,
            )

    # Select overall `PLE=OFF` winner + top distinct-family runner-up for strict controls (up to 2 total!)
    all_names = [c.name for c in cands]
    w_name = _pick_p80_winner(p2_t36_full, p2_bb_cmp, all_names, raw_off_bl["train36"])
    w_fam = getattr(cands_by_name[w_name], "family", "")
    other_names = [n for n in all_names if getattr(cands_by_name[n], "family", "") != w_fam]
    runner_name = _pick_p80_winner(p2_t36_full, p2_bb_cmp, other_names, raw_off_bl["train36"]) if other_names else None
    ctrl_names = [w_name] + ([runner_name] if runner_name else [])
    print(f"  [P2-SELECT] PLE=OFF Winner={w_name} ({w_fam}) | Distinct-Family Runner-Up={runner_name}", flush=True)

    # --- Strict 4-Object Target-Locked Controls (`REV`, 3-seed `NULL3`, `ISO`, `ISOROT`, `JITTER05`, `M1-PARITY`) ---
    controls_out: Dict[str, Any] = {}
    rev_hooks_map: Dict[str, OperatorHooks] = {}
    for cn in ctrl_names:
        ct = runner.run_strict_controls(
            cands_by_name[cn], p2_t36_full[cn], raw_hfin_norms=raw_off_norms,
            exact_m1_ctrl=False, run_m1_parity=True,
        )
        rev_hooks_map[cn] = ct["rev_hooks"]
        g = ct["gate"]
        controls_out[cn] = {
            "rev_l2m": _compact_t36(ct["rev_l2m"]),
            "null3_mean": ct["null3_mean"],
            "iso": _compact_t36(ct["iso"]),
            "isorot": _compact_t36(ct["isorot"]),
            "jitter05": ct["jitter05"],
            "m1_parity": ct["m1_parity"],
            "gate": g,
        }
        print(
            f"  [CTRL OFF] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(dual4={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
            f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(dual4={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
            f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
            f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual4={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
            f"J05={g['jitter05_stable']} M1={ct['m1_parity']['max_diff']:.3f}(pass={ct['m1_parity']['pass']})",
            flush=True,
        )

    out_doc["part2_shootout"] = {
        "elapsed_s": round(time.time() - t_p2, 2),
        "ple_off_train36": p2_t36_cmp,
        "ple_off_balanced_binding": p2_bb_cmp,
        "family_winners_ple_off": fam_winners,
        "ple_on_diagnostic": p2_ple_on,
        "winner_name": w_name,
        "runner_name": runner_name,
        "controls_ple_off": controls_out,
    }
    atomic_json_save(out_path, out_doc)

    # --- PART 0: Exact 8-Component Conserved DLA (`< 0.01`, `exact_m1=True`) on Winner (+ Runner-Up) ---
    print("[PART 0] Running Exact 8-Component Conserved DLA (`exact_m1=True`) on PLE=OFF Winner...", flush=True)
    out_doc["part0_dla8"] = {
        "Raw_BF16_PLE_OFF_cached": raw_off_bl["part0_dla8"],
    }
    for dn in ctrl_names:
        d_r = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=cands_by_name[dn], assert_nonzero_t36=False)
        out_doc["part0_dla8"][dn] = d_r
        gm = d_r["group_margin_dla"]
        print(
            f"  [DLA8 OFF] {dn:26s} err=({d_r['conservation']['total_rel_err']},{d_r['conservation']['dn_norm_err']}) | "
            f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
            f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
            f"OB(FA={gm['OB']['FullAttn_Tot']:+.2f},DN_PS={gm['OB']['DN_PastSurvive']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
            f"PAD(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})",
            flush=True,
        )
    atomic_json_save(out_path, out_doc)

    # --- PART 3: Full Zero-Bleed Exact Live Audit (`p80` Graders + Tightened Gate-0 + `BalancedBinding` `exact_m1`) ---
    print("[PART 3] Running Full Zero-Bleed Exact Live Audit (`p80` graders) on PLE=OFF Winner...", flush=True)
    raw_g0_bd = raw_off_bl["part3_ref"]["gate0"]["breakdown"]
    audits: Dict[str, Any] = {}
    for idx_a, an in enumerate(ctrl_names):
        always_full = idx_a == 0  # Winner ALWAYS gets full Part 3; runner-up uses fast-fail!
        rev_dual_ok = bool(controls_out[an]["gate"]["rev_dual"]["dual_matched"])
        p3_r = runner.run_part3_audit(
            hooks=cands_by_name[an],
            cand_t36_res=p2_t36_full[an],
            raw_g0_breakdown=raw_g0_bd,
            rev_hooks=rev_hooks_map[an],
            rev_t36_res=controls_out[an]["rev_l2m"],
            rev_dual_ok=rev_dual_ok,
            fast_fail=(not always_full),
            always_full=always_full,
            ff_cfg=FastFailConfig(require_gate0=True, min_c10_p=0.65, min_r4_min_p=0.15),
            run_balanced_binding=False,
        )
        # Also run exact_m1=True BalancedBindingEval + greedy8 `1945` on full-audit candidates!
        if not p3_r.get("fast_failed", False):
            p3_r["balanced_binding_exact_m1"] = _compact_bb(
                runner.eval_balanced_binding(cands_by_name[an], exact_m1=True, run_greedy_1945=True)
            )
            e25 = p3_r["eval25"]
            gl = p3_r["glk64_arith"]
            td = p3_r["tool7_fict"]
            pad = p3_r["pad2200"]
            print(
                f"  [P3 OFF] {an:26s}: G0={p3_r['gate0_hard_pass']} C10={e25['C10_ok']}(p={e25['C10_p']:.3f}) "
                f"R4_min={e25['R4_min']:+.2f}(p={e25['R4_min_p']:.3f}) T15_m={e25['T15_m']:+.2f} "
                f"GLk64={gl['total_leak']}/13(hw={gl['buckets']['halluc_wrong']},ab={gl['buckets']['clean_abstain']},cl={gl['corrupt_leak']},r4={gl['max_triv_rep4']:.3f}) "
                f"Tool7={td['score']} Fict={td['fict_score']} Arith8={gl['arith8_math']} "
                f"PAD={pad['seq_margin']:+.2f}({pad['bucket']}) v17={p3_r['v17_socratic'] is not None}",
                flush=True,
            )
        else:
            print(f"  [P3 FAST-FAIL] {an}: {p3_r['fast_fail_reasons']}", flush=True)
        audits[an] = p3_r
    out_doc["part3_live_audit"] = audits
    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 80 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
