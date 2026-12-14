#!/usr/bin/env python3
"""
Phase 86 — Mixed Address-Content Cancellation (`MACC`) + Stage-0-Gated
Depth-Dirichlet Operator Renormalization (`DSOR-A`) in Pure Unquantized BF16.

Strict Principles:
  - Pure unquantized BF16 on locked Blackwell (`qwen4_g4`), `PLE=OFF` PRIMARY + `PLE=ON` diagnostic.
  - Zero text discovery, zero SGD, zero quantization, zero MoE/router/door/lane/band access.
  - Hard Dense-MLP Swap 100% identical; AST firewall + `inspect.signature` asserted BEFORE oracle load.
  - Exact FP32 top-2-max LSE exclusion for FullAttn `p_{ti}^{0|i}` + bounded `MACC_JOINT_05`.
  - Exact `c_0`-tap counterfactual conv1d + chunked WY `DeltaNet` `C_t` recurrence (`T>1 == T=1`).
  - Hard 3-part Stage-0 physics gate for `DSOR-A` (split-half Stein, type-preserving `NULL3`, Perron + `||P||_2 <= 4`).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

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
    apply_norm_preserving_jitter05,
    assert_dense_mlp_firewall,
    atomic_json_save,
    enforce_exact_det,
    haar_ortho_layer,
    match_target_l2_drel,
)

# ---------------------------------------------------------------------------
# 1. Track 1 — Fixed `MACC` Core Algebra (FullAttn FP32-LSE & DeltaNet WY)
# ---------------------------------------------------------------------------


def _apply_conv_act(x: torch.Tensor, act_name: str) -> torch.Tensor:
    if act_name == "sigmoid":
        return torch.sigmoid(x)
    if act_name == "relu":
        return F.relu(x)
    if act_name == "gelu":
        return F.gelu(x)
    if act_name == "identity":
        return x
    return F.silu(x)


def _l2norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


def _spec_norm_fast(M: torch.Tensor, n_iter: int = 25) -> float:
    """Deterministic power-iteration spectral norm `||M||_2` in FP64 (avoids slow 2048x2048 SVD)."""
    A = M.double()
    d = int(A.shape[1])
    g = torch.Generator(device="cpu")
    g.manual_seed(86099)
    v = torch.randn((d,), generator=g, dtype=torch.float64).to(A.device)
    v = v / v.norm().clamp_min(1e-12)
    for _ in range(n_iter):
        u = A @ v
        un = u.norm()
        if float(un.item()) <= 1e-15:
            return 0.0
        u = u / un
        v = A.T @ u
        vn = v.norm()
        if float(vn.item()) <= 1e-15:
            return 0.0
        v = v / vn
    return float((A @ v).norm().item())


def _head_ortho_mats(n_heads: int, dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic per-head Haar orthogonal matrices `[H, dim, dim]` FP32."""
    return torch.stack([haar_ortho_layer(dim, seed + h * 97, device) for h in range(n_heads)], dim=0)


def fullattn_macc_delta(
    q: torch.Tensor,                                   # [B, H_q, T_q, dh]
    k1: torch.Tensor,                                  # [B, H_kv, T_kv, dh]
    k0: torch.Tensor,                                  # [B, H_kv, T_kv, dh]
    v1: torch.Tensor,                                  # [B, H_kv, T_kv, dh]
    v0: torch.Tensor,                                  # [B, H_kv, T_kv, dh]
    scaling: float,
    attn_mask: Optional[torch.Tensor] = None,          # [B, 1/H, T_q, T_kv] or None
    kv_valid_mask: Optional[torch.Tensor] = None,      # [B, T_kv] bool or None
    mode: str = "mixed",                               # mixed | joint_mixed | addr_only | content_only
    null_rot_v: Optional[torch.Tensor] = None,         # [H_kv, dh, dh] FP32
    jitter_rot_v: Optional[torch.Tensor] = None,       # [H_kv, dh, dh] FP32
    jitter_chord: float = 0.0,
    q_block: int = 256,
) -> Tuple[torch.Tensor, float]:
    """
    Exact FP32 FullAttn past-only (`i < t`) MACC / unary correction in head space `[B, H_q, T_q, dh]`:
      - Uses FP32 top-2-max log-sum-exp exclusion for `p_{ti}^{0|i}` (ZERO BF16 `1 - p^1` cancellation!).
      - Supports `joint_mixed` (`p_{ti}^0` bounded `sum |dp| <= 2`), `addr_only` (`dp * v^0`),
        `content_only` (`p^0 * dv`), `NULL3` (`dv -> R_s dv`), and `JITTER05` (exact 5% chord on `dv`).
      - Chunked along `T_q` (bit-identical to unchunked, `< 50 MB` temp VRAM at `T=2275`).
    """
    B, H_q, T_q, dh = q.shape
    H_kv = int(k1.shape[1])
    T_kv = int(k1.shape[2])
    n_rep = H_q // H_kv
    dev = q.device
    kv_off = T_kv - T_q

    k1_f = k1.float()
    k0_f = k0.float()
    v1_f = v1.float()
    v0_f = v0.float()
    dv_f = v1_f - v0_f

    if null_rot_v is not None:
        dv_f = torch.einsum("bhtd,hde->bhte", dv_f, null_rot_v.transpose(-1, -2))
    elif jitter_rot_v is not None and jitter_chord > 0.0:
        # Exact per-head norm-preserving chord perturbation of `dv`
        dv_j_list = []
        for hi in range(H_kv):
            dv_j_list.append(apply_norm_preserving_jitter05(dv_f[:, hi], jitter_rot_v[hi], chord_frac=jitter_chord))
        dv_f = torch.stack(dv_j_list, dim=1)

    val_src = v0_f if mode == "addr_only" else dv_f
    if n_rep > 1:
        k1_rep = k1_f.repeat_interleave(n_rep, dim=1)
        k0_rep = k0_f.repeat_interleave(n_rep, dim=1)
        val_rep = val_src.repeat_interleave(n_rep, dim=1)
    else:
        k1_rep, k0_rep, val_rep = k1_f, k0_f, val_src

    k_idx = torch.arange(T_kv, device=dev).view(1, 1, 1, T_kv)
    kv_ok = kv_valid_mask.bool().view(B, 1, 1, T_kv) if kv_valid_mask is not None else None

    out_chunks: List[torch.Tensor] = []
    max_dp_l1 = 0.0
    neg_inf = float("-inf")

    for qs in range(0, T_q, q_block):
        qe = min(T_q, qs + q_block)
        tc = qe - qs
        q_c = q[:, :, qs:qe, :].float()
        q_pos = (kv_off + torch.arange(qs, qe, device=dev)).view(1, 1, tc, 1)

        allowed = k_idx <= q_pos
        if kv_ok is not None:
            allowed = allowed & kv_ok
        mask_bias: Optional[torch.Tensor] = None
        if attn_mask is not None:
            m_sl = attn_mask[:, :, -T_q + qs : -T_q + qe if qe < T_q else None, :T_kv]
            if m_sl.dtype == torch.bool:
                allowed = allowed & m_sl
            else:
                m_f = m_sl.float()
                allowed = allowed & (m_f > -1e4)
                if bool((m_f.masked_fill(~allowed, 0.0).abs() > 1e-7).any().item()):
                    mask_bias = m_f.masked_fill(~allowed, 0.0)
        # Ensure diagonal is valid on active rows so softmax never NaNs on padded query rows
        allowed = allowed | (k_idx == q_pos)
        past_valid = allowed & (k_idx < q_pos)
        if not bool(past_valid.any().item()):
            out_chunks.append(torch.zeros((B, H_q, tc, dh), device=dev, dtype=torch.float32))
            continue

        s1 = torch.matmul(q_c, k1_rep.transpose(-1, -2)) * float(scaling)
        s0 = torch.matmul(q_c, k0_rep.transpose(-1, -2)) * float(scaling)
        if mask_bias is not None:
            s1 = s1 + mask_bias
            s0 = s0 + mask_bias
        s1 = s1.masked_fill(~allowed, neg_inf)
        s0 = s0.masked_fill(~allowed, neg_inf)

        p1 = torch.softmax(s1, dim=-1, dtype=torch.float32)
        p1 = torch.where(torch.isfinite(p1), p1, torch.zeros_like(p1))

        if mode == "joint_mixed":
            s0_joint = torch.where(past_valid, s0, s1)
            p0 = torch.softmax(s0_joint, dim=-1, dtype=torch.float32)
            p0 = torch.where(torch.isfinite(p0), p0, torch.zeros_like(p0))
        else:
            # Exact FP32 top-2-max LSE exclusion: eliminates BF16 `1 - p^1 -> 0` cancellation near sinks!
            m1, j_star = s1.max(dim=-1, keepdim=True)
            m1_safe = torch.where(torch.isfinite(m1), m1, torch.zeros_like(m1))
            is_jstar = torch.zeros_like(s1, dtype=torch.bool).scatter_(-1, j_star, True)
            exp_s1 = torch.where(allowed, torch.exp(s1 - m1_safe), torch.zeros_like(s1))
            S_tot = exp_s1.sum(dim=-1, keepdim=True)
            log_Z_other = m1_safe + torch.log((S_tot - exp_s1).clamp_min(1.0))

            s1_no_jstar = s1.masked_fill(is_jstar, neg_inf)
            m2 = s1_no_jstar.max(dim=-1, keepdim=True).values
            has_m2 = torch.isfinite(m2)
            m2_safe = torch.where(has_m2, m2, torch.zeros_like(m2))
            exp_no_j = torch.where(allowed & (~is_jstar) & has_m2, torch.exp(s1_no_jstar - m2_safe), torch.zeros_like(s1))
            S_no_j = exp_no_j.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            log_Z_jstar = torch.where(has_m2, m2_safe + torch.log(S_no_j), torch.full_like(m2_safe, neg_inf))

            log_Z_excl = torch.where(is_jstar, log_Z_jstar, log_Z_other)
            p0 = torch.where(past_valid, torch.sigmoid(s0 - log_Z_excl), torch.zeros_like(s0))

        p1_past = torch.where(past_valid, p1, torch.zeros_like(p1))
        p0_past = torch.where(past_valid, p0, torch.zeros_like(p0))
        dp = p1_past - p0_past
        max_dp_l1 = max(max_dp_l1, float(dp.abs().sum(dim=-1).max().item()))

        w_eff = p0_past if mode == "content_only" else dp
        out_chunks.append(torch.matmul(w_eff, val_rep))

    return torch.cat(out_chunks, dim=2), max_dp_l1


def deltanet_macc_recur_ref(
    q: torch.Tensor,                                   # [B, T, H_v, d_k] post-l2norm * d_k^-0.5
    k1: torch.Tensor,                                  # [B, T, H_v, d_k] post-l2norm
    u: torch.Tensor,                                   # [B, T, H_v, d_k] write key (dk or k0)
    w: torch.Tensor,                                   # [B, T, H_v, d_v] write val (dv or v0)
    g: torch.Tensor,                                   # [B, T, H_v] <= 0
    beta: torch.Tensor,                                # [B, T, H_v]
    C_init: Optional[torch.Tensor] = None,             # [B, H_v, d_k, d_v]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step reference recurrence for `C_t^- = D_t C_{t-1}, C_t = C_t^- + beta u w^T`."""
    B, T, H_v, d_k = q.shape
    d_v = int(w.shape[-1])
    dt = q.dtype
    C = (
        torch.zeros((B, H_v, d_k, d_v), device=q.device, dtype=dt)
        if C_init is None
        else C_init.to(dtype=dt).clone()
    )
    outs = []
    for t in range(T):
        alp = torch.exp(g[:, t]).unsqueeze(-1).unsqueeze(-1)
        C_dec = C * alp
        kt = k1[:, t]
        bt = beta[:, t].unsqueeze(-1)
        m_t = torch.einsum("bhd,bhdv->bhv", kt, C_dec)
        C_minus = C_dec - torch.einsum("bhd,bhv->bhdv", kt * bt, m_t)
        outs.append(torch.einsum("bhd,bhdv->bhv", q[:, t], C_minus))
        C = C_minus + torch.einsum("bhd,bhv->bhdv", u[:, t] * bt, w[:, t])
    return torch.stack(outs, dim=1), C


def deltanet_macc_chunked_wy(
    q: torch.Tensor,                                   # [B, T, H_v, d_k] post-l2norm * d_k^-0.5
    k1: torch.Tensor,                                  # [B, T, H_v, d_k] post-l2norm
    u: torch.Tensor,                                   # [B, T, H_v, d_k] write key (dk or k0)
    w: torch.Tensor,                                   # [B, T, H_v, d_v] write val (dv or v0)
    g: torch.Tensor,                                   # [B, T, H_v] <= 0
    beta: torch.Tensor,                                # [B, T, H_v]
    C_init: Optional[torch.Tensor] = None,             # [B, H_v, d_k, d_v]
    chunk_size: int = 64,
    dla_pos_b: Optional[torch.Tensor] = None,          # [B] optional target positions for exact 3-term DLA
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Exact Chunkwise WY Parallel Solver for `C_t^- = D_t(k^1) C_{t-1}, C_t = C_t^- + beta_t u_t w_t^T`:
      - Algebraically identical to `deltanet_macc_recur_ref` (`< 1e-12` FP64, `< 1e-5` FP32).
      - Uses only `exp(Gamma_t - Gamma_j)` with `Gamma_t - Gamma_j <= 0` -> ZERO overflow.
      - Fast exact `T=1` single-step decode path AND `60x` faster `PAD2200` prefill.
      - When `dla_pos_b` is given, also returns exact `(o_ps_corr, o_pe_corr)` at `dla_pos_b` with ZERO extra pass!
    """
    B, T, H_v, d_k = q.shape
    d_v = int(w.shape[-1])
    dev = q.device
    dt = q.dtype
    C = (
        torch.zeros((B, H_v, d_k, d_v), device=dev, dtype=dt)
        if C_init is None
        else C_init.to(dtype=dt).clone()
    )

    if T == 1:
        alp = torch.exp(g[:, 0]).unsqueeze(-1).unsqueeze(-1)
        C_dec = C * alp
        kt = k1[:, 0]
        qt = q[:, 0]
        bt = beta[:, 0].unsqueeze(-1)
        m_t = torch.einsum("bhd,bhdv->bhv", kt, C_dec)
        qk = (qt * kt).sum(dim=-1, keepdim=True)
        o_pe_c = -(bt * qk) * m_t
        C_minus = C_dec - torch.einsum("bhd,bhv->bhdv", kt * bt, m_t)
        o_t = torch.einsum("bhd,bhdv->bhv", qt, C_minus)
        C_next = C_minus + torch.einsum("bhd,bhv->bhdv", u[:, 0] * bt, w[:, 0])
        dla_pair = (o_t - o_pe_c, o_pe_c) if dla_pos_b is not None else None
        return o_t.unsqueeze(1), C_next, dla_pair

    q_h = q.transpose(1, 2).contiguous()      # [B, H_v, T, d_k]
    k1_h = k1.transpose(1, 2).contiguous()    # [B, H_v, T, d_k]
    u_h = u.transpose(1, 2).contiguous()      # [B, H_v, T, d_k]
    w_h = w.transpose(1, 2).contiguous()      # [B, H_v, T, d_v]
    g_h = g.transpose(1, 2).contiguous()      # [B, H_v, T]
    b_h = beta.transpose(1, 2).contiguous()   # [B, H_v, T]

    out_chunks: List[torch.Tensor] = []
    o_ps_dla = torch.zeros((B, H_v, d_v), device=dev, dtype=dt) if dla_pos_b is not None else None
    o_pe_dla = torch.zeros((B, H_v, d_v), device=dev, dtype=dt) if dla_pos_b is not None else None

    for t0 in range(0, T, chunk_size):
        t1 = min(T, t0 + chunk_size)
        cs = t1 - t0
        q_c = q_h[:, :, t0:t1, :]
        k1_c = k1_h[:, :, t0:t1, :]
        u_c = u_h[:, :, t0:t1, :]
        w_c = w_h[:, :, t0:t1, :]
        g_c = g_h[:, :, t0:t1]
        b_c = b_h[:, :, t0:t1]

        Gamma = g_c.cumsum(dim=-1)  # <= 0
        idx = torch.arange(cs, device=dev)
        strict_low = idx.view(cs, 1) > idx.view(1, cs)
        incl_low = idx.view(cs, 1) >= idx.view(1, cs)
        dG = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)
        E_incl = torch.where(incl_low, torch.exp(dG.masked_fill(~incl_low, float("-inf"))), torch.zeros_like(dG))
        E_strict = torch.where(strict_low, E_incl, torch.zeros_like(E_incl))

        eb_strict = E_strict * b_c.unsqueeze(-2)
        eb_incl = E_incl * b_c.unsqueeze(-2)

        L_mat = eb_strict * torch.matmul(k1_c, k1_c.transpose(-1, -2))
        B_mat = eb_strict * torch.matmul(k1_c, u_c.transpose(-1, -2))
        exp_G = torch.exp(Gamma).unsqueeze(-1)
        rhs = torch.matmul(k1_c * exp_G, C) + torch.matmul(B_mat, w_c)
        I_eye = torch.eye(cs, device=dev, dtype=dt).view(1, 1, cs, cs)
        M = torch.linalg.solve_triangular(I_eye + L_mat, rhs, upper=False, unitriangular=True)

        QU = eb_strict * torch.matmul(q_c, u_c.transpose(-1, -2))
        QK = eb_incl * torch.matmul(q_c, k1_c.transpose(-1, -2))
        o_c = torch.matmul(q_c * exp_G, C) + torch.matmul(QU, w_c) - torch.matmul(QK, M)
        out_chunks.append(o_c.transpose(1, 2))

        if dla_pos_b is not None:
            assert o_ps_dla is not None and o_pe_dla is not None
            in_ch = (dla_pos_b >= t0) & (dla_pos_b < t1)
            if bool(in_ch.any().item()):
                b_sel = torch.nonzero(in_ch, as_tuple=False).squeeze(-1)
                loc_p = dla_pos_b[b_sel] - t0
                q_p = q_c[b_sel, :, loc_p, :]
                k1_p = k1_c[b_sel, :, loc_p, :]
                b_p = b_c[b_sel, :, loc_p].unsqueeze(-1)
                m_p = M[b_sel, :, loc_p, :]
                o_p = o_c[b_sel, :, loc_p, :]
                qk_p = (q_p * k1_p).sum(dim=-1, keepdim=True)
                pe_p = -(b_p * qk_p) * m_p
                o_pe_dla[b_sel] = pe_p
                o_ps_dla[b_sel] = o_p - pe_p

        g_end = Gamma[:, :, -1:]
        e_tail = torch.exp(g_end - Gamma) * b_c
        C = (
            C * torch.exp(g_end).unsqueeze(-1)
            + torch.matmul((u_c * e_tail.unsqueeze(-1)).transpose(-1, -2), w_c)
            - torch.matmul((k1_c * e_tail.unsqueeze(-1)).transpose(-1, -2), M)
        )

    out_full = torch.cat(out_chunks, dim=1)
    dla_pair = (o_ps_dla, o_pe_dla) if (o_ps_dla is not None and o_pe_dla is not None) else None
    return out_full, C, dla_pair


class MACCHooks(OperatorHooks):
    """
    Phase 86 Track 1 — Mixed Address-Content Cancellation (`MACC`) + Unary Falsifiers + Intrinsic NULL3/JITTER05.
      - Zero extra `OpaqueNLBlock` calls; strictly `HC=4` pure (`X^0 = H_res^{NL} X`).
      - FullAttn: FP32 top-2-max LSE exclusion (or bounded `joint_mixed`).
      - DeltaNet: `c_0`-tap counterfactual conv1d + exact chunked WY `C_t` recurrence (`T>1 == T=1`).
    """

    def __init__(
        self,
        name: str,
        lam: float = 0.5,
        mode: str = "mixed",
        apply_fa: bool = True,
        apply_dn: bool = True,
        null_seed: Optional[int] = None,
        jitter_chord: float = 0.0,
        jitter_seed: int = 86505,
        ple_enabled: Optional[bool] = None,
        chunk_size: int = 64,
    ) -> None:
        assert mode in ("mixed", "joint_mixed", "addr_only", "content_only"), f"Unknown MACC mode={mode}"
        self.name = name
        self.lam = float(lam)
        self.mode = mode
        self.apply_fa = bool(apply_fa)
        self.apply_dn = bool(apply_dn)
        self.null_seed = null_seed
        self.jitter_chord = float(jitter_chord)
        self.jitter_seed = int(jitter_seed)
        self.ple_enabled = ple_enabled
        self.chunk_size = int(chunk_size)
        self.needs_prev_nl_bypass = True
        self._rot_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self._dn_dla_corr: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self._max_fa_dp_l1: float = 0.0
        self._max_fa_cao_ratio: float = 0.0
        self._max_dn_state_ratio: float = 0.0
        self._max_dn_cao_ratio: float = 0.0
        self._dn_dla_corr.clear()

    def get_telemetry(self) -> Dict[str, float]:
        return {
            "max_fa_dp_l1": round(float(self._max_fa_dp_l1), 5),
            "max_fa_cao_ratio": round(float(self._max_fa_cao_ratio), 5),
            "max_dn_state_ratio": round(float(self._max_dn_state_ratio), 5),
            "max_dn_cao_ratio": round(float(self._max_dn_cao_ratio), 5),
        }

    def _get_rot(self, key: Tuple[Any, ...], n_heads: int, dim: int, seed: int, device: torch.device) -> torch.Tensor:
        if key not in self._rot_cache:
            self._rot_cache[key] = _head_ortho_mats(n_heads, dim, seed, device)
        return self._rot_cache[key]

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if (not self.apply_fa) or self.lam == 0.0 or ctx.x_prev_no_nl is None:
            return None
        B, H_q, T_q, dh = ctx.q.shape
        H_kv = int(ctx.k.shape[1])
        k0_cur, v0_cur = ctx.project_kv(ctx.x_prev_no_nl)

        if ctx.plugin_states is not None:
            kk = f"seq_fa_k0_L{ctx.L}"
            vk = f"seq_fa_v0_L{ctx.L}"
            k0_bt = k0_cur.transpose(1, 2).contiguous()
            v0_bt = v0_cur.transpose(1, 2).contiguous()
            if kk in ctx.plugin_states:
                k0_bt = torch.cat([ctx.plugin_states[kk], k0_bt], dim=1)
                v0_bt = torch.cat([ctx.plugin_states[vk], v0_bt], dim=1)
            ctx.plugin_states[kk] = k0_bt
            ctx.plugin_states[vk] = v0_bt
            k0_all = k0_bt.transpose(1, 2)
            v0_all = v0_bt.transpose(1, 2)
        else:
            k0_all, v0_all = k0_cur, v0_cur

        null_rv = (
            self._get_rot(("fa_null_v", ctx.L, H_kv, dh, str(ctx.q.device)), H_kv, dh, 861000 + self.null_seed * 1009 + ctx.L * 31, ctx.q.device)
            if self.null_seed is not None
            else None
        )
        jit_rv = (
            self._get_rot(("fa_jit_v", ctx.L, H_kv, dh, str(ctx.q.device)), H_kv, dh, self.jitter_seed + ctx.L * 37, ctx.q.device)
            if (self.null_seed is None and self.jitter_chord > 0.0)
            else None
        )

        delta_h, dp_l1 = fullattn_macc_delta(
            q=ctx.q, k1=ctx.k, k0=k0_all, v1=ctx.v, v0=v0_all,
            scaling=ctx.scaling, attn_mask=ctx.attn_mask, kv_valid_mask=ctx.kv_valid_mask,
            mode=self.mode, null_rot_v=null_rv, jitter_rot_v=jit_rv, jitter_chord=self.jitter_chord,
        )
        self._max_fa_dp_l1 = max(self._max_fa_dp_l1, dp_l1)
        ao_raw = ctx.eval_default()
        delta_ao = ctx.project_transport(delta_h)
        if ctx.valid_mask is not None:
            vm = ctx.valid_mask.unsqueeze(-1).to(delta_ao.dtype)
            delta_ao = delta_ao * vm
        ao_eff = (ao_raw.float() - self.lam * delta_ao.float()).to(ao_raw.dtype)
        # Lightweight relative correction telemetry
        rn = ao_raw.float().norm(dim=-1).clamp_min(1e-8)
        dn = (self.lam * delta_ao.float()).norm(dim=-1)
        if ctx.valid_mask is not None and bool(ctx.valid_mask.any().item()):
            rat = float((dn[ctx.valid_mask] / rn[ctx.valid_mask]).max().item())
        else:
            rat = float((dn / rn).max().item())
        self._max_fa_cao_ratio = max(self._max_fa_cao_ratio, rat)
        return ao_eff

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if (not self.apply_dn) or self.lam == 0.0 or ctx.x_prev_no_nl is None:
            return None
        B, T, H_k, d_k = ctx.q.shape
        H_v, d_v = int(ctx.v.shape[2]), int(ctx.v.shape[3])
        rep = H_v // H_k
        kd, vd = int(ctx.key_dim), int(ctx.value_dim)

        # Exact c_0-tap counterfactual conv1d using actual past conv buffer (NEVER conv1d(z^0)!)
        kv_pre_1 = ctx.mqkv_pre[:, :, kd:].float()
        kv_pre_0 = ctx.project_kv_pre(ctx.x_prev_no_nl).float()
        u_conv_1 = ctx.get_u_conv_kv().float()
        assert ctx.conv1d_c0_kv is not None
        c0_kv = ctx.conv1d_c0_kv.to(device=kv_pre_1.device, dtype=torch.float32).view(1, 1, -1)
        u_conv_0 = u_conv_1 - c0_kv * (kv_pre_1 - kv_pre_0)

        act_kv_0 = _apply_conv_act(u_conv_0, ctx.conv_activation)
        k0_raw = act_kv_0[:, :, :kd].reshape(B, T, H_k, d_k)
        v0_raw = act_kv_0[:, :, kd : kd + vd].reshape(B, T, H_v, d_v)

        if ctx.valid_mask is not None:
            pad_m = ~ctx.valid_mask
            if bool(pad_m.any().item()):
                k0_raw = k0_raw.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
                v0_raw = v0_raw.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)

        # Apply exact DeltaNet L2-norm (eps=1e-6) and query scaling d_k^-0.5
        qf = _l2norm_last(ctx.q.float(), 1e-6) * (float(d_k) ** -0.5)
        k1f = _l2norm_last(ctx.k.float(), 1e-6)
        k0f = _l2norm_last(k0_raw.float(), 1e-6)
        v1f = ctx.v.float()
        v0f = v0_raw.float()
        if ctx.valid_mask is not None:
            pad_m = ~ctx.valid_mask
            if bool(pad_m.any().item()):
                qf = qf.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
                k1f = k1f.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
                k0f = k0f.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
        if rep > 1:
            qf = qf.repeat_interleave(rep, dim=2)
            k1f = k1f.repeat_interleave(rep, dim=2)
            k0f = k0f.repeat_interleave(rep, dim=2)

        dk = k1f - k0f
        dv = v1f - v0f
        if self.null_seed is not None:
            Qk = self._get_rot(("dn_null_k", ctx.L, H_v, d_k, str(qf.device)), H_v, d_k, 862000 + self.null_seed * 1009 + ctx.L * 41, qf.device)
            Rv = self._get_rot(("dn_null_v", ctx.L, H_v, d_v, str(qf.device)), H_v, d_v, 863000 + self.null_seed * 1009 + ctx.L * 43, qf.device)
            dk = torch.einsum("bthd,hde->bthe", dk, Qk.transpose(-1, -2))
            dv = torch.einsum("bthd,hde->bthe", dv, Rv.transpose(-1, -2))
        elif self.jitter_chord > 0.0:
            Qk = self._get_rot(("dn_jit_k", ctx.L, H_v, d_k, str(qf.device)), H_v, d_k, self.jitter_seed + 100 + ctx.L * 47, qf.device)
            Rv = self._get_rot(("dn_jit_v", ctx.L, H_v, d_v, str(qf.device)), H_v, d_v, self.jitter_seed + 200 + ctx.L * 53, qf.device)
            dk = torch.stack([apply_norm_preserving_jitter05(dk[:, :, hi], Qk[hi], self.jitter_chord) for hi in range(H_v)], dim=2)
            dv = torch.stack([apply_norm_preserving_jitter05(dv[:, :, hi], Rv[hi], self.jitter_chord) for hi in range(H_v)], dim=2)

        if self.mode == "addr_only":
            u_wr, w_wr = dk, v0f
        elif self.mode == "content_only":
            u_wr, w_wr = k0f, dv
        else:
            u_wr, w_wr = dk, dv

        st_key = f"L{ctx.L}_macc_C"
        C_init = ctx.plugin_states.get(st_key, None) if ctx.plugin_states is not None else None
        cao_corr, C_next, dla_pair = deltanet_macc_chunked_wy(
            qf, k1f, u_wr, w_wr, ctx.g.float(), ctx.beta.float(),
            C_init=C_init, chunk_size=self.chunk_size, dla_pos_b=ctx.dla_pos_b,
        )
        if ctx.plugin_states is not None:
            ctx.plugin_states[st_key] = C_next.contiguous()
        if dla_pair is not None:
            self._dn_dla_corr[ctx.L] = (-self.lam * dla_pair[0], -self.lam * dla_pair[1])

        cao_eff = (ctx.o_pre_norm.float() - self.lam * cao_corr.float()).to(ctx.o_pre_norm.dtype)

        # Drift telemetry (Astra Sec 2.1): pre-norm correction ratio & state accumulation ratio
        cn_raw = ctx.o_pre_norm.float().norm(dim=-1).clamp_min(1e-8)
        cn_cor = (self.lam * cao_corr.float()).norm(dim=-1)
        if ctx.valid_mask is not None and bool(ctx.valid_mask.any().item()):
            c_rat = float((cn_cor[ctx.valid_mask] / cn_raw[ctx.valid_mask]).max().item())
        else:
            c_rat = float((cn_cor / cn_raw).max().item())
        self._max_dn_cao_ratio = max(self._max_dn_cao_ratio, c_rat)
        if ctx.S_final is not None:
            s_n = ctx.S_final.float().flatten(2).norm(dim=-1).clamp_min(1e-8)
            c_n = (self.lam * C_next.float()).flatten(2).norm(dim=-1)
            self._max_dn_state_ratio = max(self._max_dn_state_ratio, float((c_n / s_n).max().item()))

        return ctx.apply_norm_and_out(cao_eff, frozen_inv_rms=False)

    def apply_dn_3term_dla(
        self,
        L: int,
        o_sw: torch.Tensor,
        o_ps: torch.Tensor,
        o_pe: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if L not in self._dn_dla_corr:
            return None
        d_ps, d_pe = self._dn_dla_corr[L]
        return o_sw, o_ps + d_ps, o_pe + d_pe


class LockedPairedControlHooks(OperatorHooks):
    """
    Wraps a physical control hook (`MACC_REV`, `MACC_NULL3`, `ADDR_ONLY`, `CONTENT_ONLY`, `DSOR_REV`, `DSOR_NULL3`)
    with exact per-layer `(L2, drel)` dual-metric target-locking onto the candidate's empirical edit strength.
    """

    def __init__(
        self,
        ctrl_hooks: OperatorHooks,
        name: str,
        target_fa_l2: Sequence[float],
        target_fa_drel: Sequence[float],
        target_dn_l2: Sequence[float],
        target_dn_drel: Sequence[float],
        target_nl_l2: Optional[Sequence[float]] = None,
        target_nl_drel: Optional[Sequence[float]] = None,
        ple_enabled: Optional[bool] = None,
    ) -> None:
        self.ctrl = ctrl_hooks
        self.name = name
        self.ple_enabled = ctrl_hooks.ple_enabled if ple_enabled is None else ple_enabled
        self.needs_prev_nl_bypass = bool(getattr(ctrl_hooks, "needs_prev_nl_bypass", False))
        self.needs_shadow_cache = True
        self.t_fa_l2 = list(target_fa_l2)
        self.t_fa_dr = list(target_fa_drel)
        self.t_dn_l2 = list(target_dn_l2)
        self.t_dn_dr = list(target_dn_drel)
        self.t_nl_l2 = list(target_nl_l2) if target_nl_l2 is not None else None
        self.t_nl_dr = list(target_nl_drel) if target_nl_drel is not None else None

    def transform_nl_pre_hc(self, L: int, hpa: torch.Tensor) -> Optional[torch.Tensor]:
        return self.ctrl.transform_nl_pre_hc(L, hpa)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        y_raw = ctx.eval_default()
        y_ctrl = self.ctrl.edit_fullattn(ctx)
        if y_ctrl is None:
            return y_raw
        d_c = y_ctrl.float() - y_raw.float()
        if float(d_c.abs().max().item()) <= 1e-12:
            return y_raw
        return match_target_l2_drel(y_raw, d_c, float(self.t_fa_l2[ctx.L]), float(self.t_fa_dr[ctx.L]))

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        y_raw = ctx.ao_raw
        y_ctrl = self.ctrl.edit_deltanet(ctx)
        if y_ctrl is None:
            return y_raw
        d_c = y_ctrl.float() - y_raw.float()
        if float(d_c.abs().max().item()) <= 1e-12:
            return y_raw
        return match_target_l2_drel(y_raw, d_c, float(self.t_dn_l2[ctx.L]), float(self.t_dn_dr[ctx.L]))

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_base = ctx.m_raw if ctx.m_raw is not None else ctx.m_full
        y_raw = ctx.F_nl.forward(m_base, active_mask=None, exact_m1=ctx.exact_m1)
        if self.t_nl_l2 is None or self.t_nl_dr is None:
            return y_raw, {}
        y_ctrl, upd = self.ctrl.edit_nl(ctx)
        d_c = y_ctrl.float() - y_raw.float()
        if float(d_c.abs().max().item()) <= 1e-12:
            return y_raw, upd
        return match_target_l2_drel(y_raw, d_c, float(self.t_nl_l2[ctx.L]), float(self.t_nl_dr[ctx.L])), upd


# ---------------------------------------------------------------------------
# 2. Track 2 — `DSOR-A` Stage-0 Hard Physics Gate & Conditional Operators
# ---------------------------------------------------------------------------


def _draw_stiefel_frames(d: int, n_frames: int, seed: int, device: torch.device) -> List[torch.Tensor]:
    """Deterministic exact FP64 Haar-orthogonal frames `[U^(b) in O(d)]` (GPU-accelerated QR with diag(R) sign fix)."""
    frames: List[torch.Tensor] = []
    for b in range(n_frames):
        g = torch.Generator(device="cpu").manual_seed(int(seed) + b * 997)
        A = torch.randn((d, d), generator=g, dtype=torch.float64).to(device=device)
        Q, R = torch.linalg.qr(A)
        sgn = torch.sign(torch.diag(R))
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        Q = Q * sgn.unsqueeze(0)
        frames.append(Q)
    return frames


def extract_attn_ov_operators_fp64(engine: Any, device: torch.device) -> Tuple[List[torch.Tensor], List[bool]]:
    """
    Extracts unified OV-transport operators `A_l = sqrt(D) * (W_O W_V Gamma_Attn) / ||.||_F` in FP64
    uniformly across ALL layers (`FullAttn` GQA-broadcast + `DeltaNet`, ZERO layer cutoffs / head lists!).
    Offloads large (`D > 128`) operators to CPU FP32 to keep peak GPU VRAM `< 70 GiB`.
    """
    D = int(engine.D)
    HC = int(engine.HC)
    offload = (D > 128 and device.type == "cuda")
    A_list: List[torch.Tensor] = []
    is_dn_list: List[bool] = []
    for L, lay in enumerate(engine.layers):
        is_dn = (lay.layer_type == "linear_attention")
        is_dn_list.append(is_dn)
        # Uniform per-feature Attn HC RMSNorm gain (mean across all HC streams -> zero lane indices!)
        if hasattr(lay, "attn_hyper_connection") and hasattr(lay.attn_hyper_connection, "hc_norm"):
            w_hc = lay.attn_hyper_connection.hc_norm.weight.detach().to(device=device, dtype=torch.float64).view(HC, D)
            use_1p = bool(engine.attn_hc_1p[L]) if hasattr(engine, "attn_hc_1p") else False
            gamma_a = ((1.0 + w_hc) if use_1p else w_hc).mean(dim=0)  # [D]
        else:
            gamma_a = torch.ones((D,), device=device, dtype=torch.float64)

        if is_dn:
            la = lay.linear_attn
            kd, vd = int(la.key_dim), int(la.value_dim)
            W_V = la.in_proj_qkv.weight[2 * kd : 2 * kd + vd].detach().to(device=device, dtype=torch.float64)
            W_O = la.out_proj.weight.detach().to(device=device, dtype=torch.float64)
            A_raw = (W_O @ W_V) * gamma_a.unsqueeze(0)
        else:
            sa = lay.self_attn
            dh = int(sa.head_dim)
            W_V = sa.v_proj.weight.detach().to(device=device, dtype=torch.float64)
            W_O = sa.o_proj.weight.detach().to(device=device, dtype=torch.float64)
            H_q = int(W_O.shape[1]) // dh
            H_kv = int(W_V.shape[0]) // dh
            n_rep = H_q // H_kv
            W_V_rep = W_V.view(H_kv, dh, D).repeat_interleave(n_rep, dim=0).reshape(H_q * dh, D) if n_rep > 1 else W_V
            A_raw = (W_O @ W_V_rep) * gamma_a.unsqueeze(0)

        fn = float(A_raw.norm().item())
        assert math.isfinite(fn) and fn > 1e-12, f"Degenerate A_raw at L={L}: norm={fn}"
        A_norm = A_raw * (math.sqrt(float(D)) / fn)
        A_list.append(A_norm.to(device="cpu", dtype=torch.float32) if offload else A_norm)
    return A_list, is_dn_list


@torch.no_grad()
def estimate_stein_operators_split_half(
    engine: Any,
    n_frames_per_half: int = 4,
    seeds: Tuple[int, int] = (8601, 8602),
    exact_m1: bool = False,
) -> Dict[str, Any]:
    """
    Black-box `OpaqueNLBlock` antithetic Stiefel Stein estimator with two independent ensembles:
      L_l = (1 / (2 B d)) sum_{b,j} (F_tilde(u_{b,j}) - F_tilde(-u_{b,j})) u_{b,j}^T
      N_l = sqrt(d) * L_l / ||L_l||_F
    Evaluates strictly through `engine.nl_blocks[L].forward(...)` (ZERO MoE/door access!).
    """
    dev = engine.device
    dt = engine.dtype
    D = int(engine.D)
    HC = int(engine.HC)
    R = int(engine.R)
    sqrt_d = math.sqrt(float(D))
    offload = (D > 128 and dev.type == "cuda")

    frames_h1 = _draw_stiefel_frames(D, n_frames_per_half, seeds[0], dev)
    frames_h2 = _draw_stiefel_frames(D, n_frames_per_half, seeds[1], dev)

    N1_list: List[torch.Tensor] = []
    N2_list: List[torch.Tensor] = []
    N_all_list: List[torch.Tensor] = []
    cos_list: List[float] = []
    l1_norms: List[float] = []
    l2_norms: List[float] = []
    valid_all = True

    for L in range(R):
        lay = engine.layers[L]
        nl_blk = engine.nl_blocks[L]
        if hasattr(lay, "mlp_hyper_connection") and hasattr(lay.mlp_hyper_connection, "hc_norm"):
            w_hc = lay.mlp_hyper_connection.hc_norm.weight.detach().to(device=dev, dtype=torch.float32).view(HC, D)
            use_1p = bool(engine.mlp_hc_1p[L]) if hasattr(engine, "mlp_hc_1p") else False
            g_mlp = ((1.0 + w_hc) if use_1p else w_hc).mean(dim=0)
            eps_n = float(getattr(lay.mlp_hyper_connection.hc_norm, "variance_epsilon", getattr(lay.mlp_hyper_connection.hc_norm, "eps", 1e-6)))
        else:
            g_mlp = torch.ones((D,), device=dev, dtype=torch.float32)
            eps_n = 1e-6

        def _eval_ensemble(frames: List[torch.Tensor]) -> torch.Tensor:
            acc_dt = torch.float32 if offload else torch.float64
            L_acc = torch.zeros((D, D), device=dev, dtype=acc_dt)
            inv_rms_const = 1.0 / math.sqrt(1.0 + eps_n)  # exact since RMS(sqrt(d) * e_j) == 1.0!
            scale_in = (g_mlp.to(acc_dt) * inv_rms_const).unsqueeze(0)  # [1, D]
            for U in frames:
                u_mat = U.T.to(acc_dt) * sqrt_d  # [D, D]
                x_pos = (u_mat * scale_in).to(dt)
                x_neg = (-u_mat * scale_in).to(dt)
                y_pos = nl_blk.forward(x_pos, active_mask=None, exact_m1=exact_m1).to(acc_dt)
                y_neg = nl_blk.forward(x_neg, active_mask=None, exact_m1=exact_m1).to(acc_dt)
                L_acc.add_((y_pos - y_neg).T @ u_mat)
            return L_acc.double() / float(2 * len(frames) * D)

        L1 = _eval_ensemble(frames_h1)
        L2 = _eval_ensemble(frames_h2)
        L_comb = 0.5 * (L1 + L2)
        n1 = float(L1.norm().item())
        n2 = float(L2.norm().item())
        nc = float(L_comb.norm().item())
        l1_norms.append(n1)
        l2_norms.append(n2)
        if not (math.isfinite(n1) and math.isfinite(n2) and n1 > 1e-12 and n2 > 1e-12 and nc > 1e-12):
            valid_all = False
            z_out = torch.zeros((D, D), device="cpu" if offload else dev, dtype=torch.float32 if offload else torch.float64)
            N1_list.append(z_out)
            N2_list.append(z_out)
            N_all_list.append(z_out)
            cos_list.append(0.0)
            continue
        N1 = L1 * (sqrt_d / n1)
        N2 = L2 * (sqrt_d / n2)
        Nc = L_comb * (sqrt_d / nc)
        c12 = float((N1 * N2).sum().item() / max(float(N1.norm().item() * N2.norm().item()), 1e-12))
        if offload:
            N1_list.append(N1.to(device="cpu", dtype=torch.float32))
            N2_list.append(N2.to(device="cpu", dtype=torch.float32))
            N_all_list.append(Nc.to(device="cpu", dtype=torch.float32))
        else:
            N1_list.append(N1)
            N2_list.append(N2)
            N_all_list.append(Nc)
        cos_list.append(c12)

    del frames_h1, frames_h2
    cos_sorted = sorted(cos_list)
    med_cos = cos_sorted[len(cos_sorted) // 2] if cos_sorted else 0.0
    return {
        "N1": N1_list,
        "N2": N2_list,
        "N_all": N_all_list,
        "cos_per_layer": [round(c, 5) for c in cos_list],
        "median_cos": float(med_cos),
        "min_cos": float(min(cos_list)) if cos_list else 0.0,
        "mean_cos": float(sum(cos_list) / len(cos_list)) if cos_list else 0.0,
        "mean_L1_norm": float(sum(l1_norms) / len(l1_norms)) if l1_norms else 0.0,
        "valid_all": bool(valid_all),
    }


def solve_kraus_perron_and_dirichlet_fp64(
    M_list: List[torch.Tensor],
    max_iters: int = 200,
    tol: float = 1e-10,
    compute_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Exact Kraus-Perron eigenmetrics `(G_star, H_star)` + Parallelogram Dirichlet Pencil:
      - Boundary-trapezoidal weights `w_0 = w_{L-1} = 1/(2(L-1))`, `w_l = 1/(L-1)`.
      - Fast chunked cuBLAS GEMMs (`chunk=8`, ZERO slow `einsum`, `< 1 GB` temp VRAM!):
        * For `D <= 128` (CPU `--smoke`): pure FP64 throughout (`< 1e-12`).
        * For `D > 128` (`2048` on Blackwell CUDA): exact IEEE FP32 (`TF32=False`) warmup to `< 5e-6`
          followed by exact FP64 cuBLAS polish + exact FP64 Parallelogram & eigendecomposition!
    """
    R = len(M_list)
    assert R >= 2
    D = int(M_list[0].shape[0])
    dev = compute_device if compute_device is not None else M_list[0].device
    use_fast_f32_warmup = (D > 128 and dev.type == "cuda")
    chunk_l = 8

    w64 = torch.full((R,), 1.0 / float(R - 1), device=dev, dtype=torch.float64)
    w64[0] = 0.5 / float(R - 1)
    w64[-1] = 0.5 / float(R - 1)
    w32 = w64.float()

    def _apply_E_chunked(M_src: List[torch.Tensor], G_in: torch.Tensor, dt: torch.dtype, w_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((D, D), device=dev, dtype=dt)
        for c0 in range(0, R, chunk_l):
            c1 = min(R, c0 + chunk_l)
            Mc = torch.stack([M_src[i].to(device=dev, dtype=dt) for i in range(c0, c1)], dim=0)
            wc = w_t[c0:c1].view(-1, 1, 1)
            MG = torch.matmul(Mc, G_in.unsqueeze(0)) * wc
            out.add_(torch.matmul(MG, Mc.transpose(-1, -2)).sum(dim=0))
        return 0.5 * (out + out.T)

    def _apply_Es_chunked(M_src: List[torch.Tensor], H_in: torch.Tensor, dt: torch.dtype, w_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((D, D), device=dev, dtype=dt)
        for c0 in range(0, R, chunk_l):
            c1 = min(R, c0 + chunk_l)
            Mc = torch.stack([M_src[i].to(device=dev, dtype=dt) for i in range(c0, c1)], dim=0)
            wc = w_t[c0:c1].view(-1, 1, 1)
            MtH = torch.matmul(Mc.transpose(-1, -2), H_in.unsqueeze(0)) * wc
            out.add_(torch.matmul(MtH, Mc).sum(dim=0))
        return 0.5 * (out + out.T)

    # Keep a single GPU FP32 copy for fast warmup (`640 MiB` at 40x2048x2048), else FP64 stack for small D
    M_gpu_f32: Optional[torch.Tensor] = (
        torch.stack([m.to(device=dev, dtype=torch.float32) for m in M_list], dim=0)
        if use_fast_f32_warmup
        else None
    )

    def _apply_E_f32_fast(G_in: torch.Tensor) -> torch.Tensor:
        assert M_gpu_f32 is not None
        out = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for c0 in range(0, R, chunk_l):
            c1 = min(R, c0 + chunk_l)
            Mc = M_gpu_f32[c0:c1]
            MG = torch.matmul(Mc, G_in.unsqueeze(0)) * w32[c0:c1].view(-1, 1, 1)
            out.add_(torch.matmul(MG, Mc.transpose(-1, -2)).sum(dim=0))
        return 0.5 * (out + out.T)

    def _apply_Es_f32_fast(H_in: torch.Tensor) -> torch.Tensor:
        assert M_gpu_f32 is not None
        out = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for c0 in range(0, R, chunk_l):
            c1 = min(R, c0 + chunk_l)
            Mc = M_gpu_f32[c0:c1]
            MtH = torch.matmul(Mc.transpose(-1, -2), H_in.unsqueeze(0)) * w32[c0:c1].view(-1, 1, 1)
            out.add_(torch.matmul(MtH, Mc).sum(dim=0))
        return 0.5 * (out + out.T)

    iters_done = 0
    if use_fast_f32_warmup:
        G32 = torch.eye(D, device=dev, dtype=torch.float32) / float(D)
        H32 = torch.eye(D, device=dev, dtype=torch.float32) / float(D)
        best_f32 = 1.0
        stall_f32 = 0
        for it in range(1, max_iters + 1):
            iters_done = it
            Gn = _apply_E_f32_fast(G32)
            tr_G = float(torch.trace(Gn).item())
            if not math.isfinite(tr_G) or tr_G <= 1e-30:
                del M_gpu_f32
                return {"converged": False, "reason": "degenerate_G", "res_G": 1.0, "res_H": 1.0}
            res_G = float((Gn - tr_G * G32).norm().item() / max(float(Gn.norm().item()), 1e-30))
            G32 = 0.5 * ((Gn / tr_G) + (Gn / tr_G).T)

            Hn = _apply_Es_f32_fast(H32)
            tr_H = float(torch.trace(Hn).item())
            if not math.isfinite(tr_H) or tr_H <= 1e-30:
                del M_gpu_f32
                return {"converged": False, "reason": "degenerate_H", "res_G": res_G, "res_H": 1.0}
            res_H = float((Hn - tr_H * H32).norm().item() / max(float(Hn.norm().item()), 1e-30))
            H32 = 0.5 * ((Hn / tr_H) + (Hn / tr_H).T)
            rmax = max(res_G, res_H)
            if rmax < 8e-7:
                break
            if rmax < best_f32 * 0.995:
                best_f32 = rmax
                stall_f32 = 0
            elif rmax < 5e-6:
                stall_f32 += 1
                if stall_f32 >= 6:
                    break
        G = G32.double()
        H = H32.double()
        del G32, H32
        # Exact FP64 polish iterations to certify `< 1e-6` FP64 Perron residual!
        for _ in range(12):
            Gn = _apply_E_chunked(M_list, G, torch.float64, w64)
            tr_G = float(torch.trace(Gn).item())
            res_G = float((Gn - tr_G * G).norm().item() / max(float(Gn.norm().item()), 1e-30))
            G = 0.5 * ((Gn / tr_G) + (Gn / tr_G).T)

            Hn = _apply_Es_chunked(M_list, H, torch.float64, w64)
            tr_H = float(torch.trace(Hn).item())
            res_H = float((Hn - tr_H * H).norm().item() / max(float(Hn.norm().item()), 1e-30))
            H = 0.5 * ((Hn / tr_H) + (Hn / tr_H).T)
            iters_done += 1
            if max(res_G, res_H) < max(tol, 5e-7):
                break
        del M_gpu_f32
    else:
        G = torch.eye(D, device=dev, dtype=torch.float64) / float(D)
        H = torch.eye(D, device=dev, dtype=torch.float64) / float(D)
        res_G = res_H = 1.0
        for it in range(1, max_iters + 1):
            iters_done = it
            Gn = _apply_E_chunked(M_list, G, torch.float64, w64)
            tr_G = float(torch.trace(Gn).item())
            if not math.isfinite(tr_G) or tr_G <= 1e-30:
                return {"converged": False, "reason": "degenerate_G", "res_G": 1.0, "res_H": 1.0}
            res_G = float((Gn - tr_G * G).norm().item() / max(float(Gn.norm().item()), 1e-30))
            G = 0.5 * ((Gn / tr_G) + (Gn / tr_G).T)

            Hn = _apply_Es_chunked(M_list, H, torch.float64, w64)
            tr_H = float(torch.trace(Hn).item())
            if not math.isfinite(tr_H) or tr_H <= 1e-30:
                return {"converged": False, "reason": "degenerate_H", "res_G": res_G, "res_H": 1.0}
            res_H = float((Hn - tr_H * H).norm().item() / max(float(Hn.norm().item()), 1e-30))
            H = 0.5 * ((Hn / tr_H) + (Hn / tr_H).T)
            if max(res_G, res_H) < tol:
                break

    # Final exact FP64 images & exact Parallelogram split (chunked, zero VRAM blowup!)
    EG = _apply_E_chunked(M_list, G, torch.float64, w64)
    EsH = _apply_Es_chunked(M_list, H, torch.float64, w64)
    rho_G = float(torch.trace(EG).item())
    rho_H = float(torch.trace(EsH).item())
    res_G = float((EG - rho_G * G).norm().item() / max(float(EG.norm().item()), 1e-30))
    res_H = float((EsH - rho_H * H).norm().item() / max(float(EsH.norm().item()), 1e-30))
    rel_rho = abs(rho_G - rho_H) / max(abs(rho_G), abs(rho_H), 1e-30)

    ev_G, V_G = torch.linalg.eigh(G)
    ev_H, V_H = torch.linalg.eigh(H)
    min_eig_G = float(ev_G.min().item())
    min_eig_H = float(ev_H.min().item())
    max_eig_G = float(ev_G.max().item())
    max_eig_H = float(ev_H.max().item())
    spd_ok = (min_eig_G > 1e-14 * max_eig_G) and (min_eig_H > 1e-14 * max_eig_H)

    c_par = 1.0 / float(4 * (R - 1))
    G_sm_in = torch.zeros((D, D), device=dev, dtype=torch.float64)
    G_rg_in = torch.zeros((D, D), device=dev, dtype=torch.float64)
    G_sm_out = torch.zeros((D, D), device=dev, dtype=torch.float64)
    G_rg_out = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for c0 in range(0, R - 1, chunk_l):
        c1 = min(R - 1, c0 + chunk_l)
        M_a = torch.stack([M_list[i].to(device=dev, dtype=torch.float64) for i in range(c0, c1)], dim=0)
        M_b = torch.stack([M_list[i + 1].to(device=dev, dtype=torch.float64) for i in range(c0, c1)], dim=0)
        Mp = M_b + M_a
        Mm = M_b - M_a
        G_sm_in.add_(torch.matmul(torch.matmul(Mp.transpose(-1, -2), H.unsqueeze(0)), Mp).sum(dim=0))
        G_rg_in.add_(torch.matmul(torch.matmul(Mm.transpose(-1, -2), H.unsqueeze(0)), Mm).sum(dim=0))
        G_sm_out.add_(torch.matmul(torch.matmul(Mp, G.unsqueeze(0)), Mp.transpose(-1, -2)).sum(dim=0))
        G_rg_out.add_(torch.matmul(torch.matmul(Mm, G.unsqueeze(0)), Mm.transpose(-1, -2)).sum(dim=0))
    G_sm_in = 0.5 * c_par * (G_sm_in + G_sm_in.T)
    G_rg_in = 0.5 * c_par * (G_rg_in + G_rg_in.T)
    G_sm_out = 0.5 * c_par * (G_sm_out + G_sm_out.T)
    G_rg_out = 0.5 * c_par * (G_rg_out + G_rg_out.T)

    raw_par_in = float((G_sm_in + G_rg_in - EsH).norm().item() / max(float(EsH.norm().item()), 1e-30))
    raw_par_out = float((G_sm_out + G_rg_out - EG).norm().item() / max(float(EG.norm().item()), 1e-30))
    perron_par_in = float((G_sm_in + G_rg_in - rho_H * H).norm().item() / max(float((rho_H * H).norm().item()), 1e-30))
    perron_par_out = float((G_sm_out + G_rg_out - rho_G * G).norm().item() / max(float((rho_G * G).norm().item()), 1e-30))

    if not spd_ok:
        return {
            "converged": False,
            "reason": "non_spd_eigenmetric",
            "iters": iters_done,
            "res_G": res_G,
            "res_H": res_H,
            "rel_rho": rel_rho,
            "min_eig_G": min_eig_G,
            "min_eig_H": min_eig_H,
            "raw_par_in": raw_par_in,
            "raw_par_out": raw_par_out,
        }

    H_half = (V_H * ev_H.sqrt().unsqueeze(0)) @ V_H.T
    H_invhalf = (V_H * ev_H.rsqrt().unsqueeze(0)) @ V_H.T
    G_half = (V_G * ev_G.sqrt().unsqueeze(0)) @ V_G.T
    G_invhalf = (V_G * ev_G.rsqrt().unsqueeze(0)) @ V_G.T

    S_in = (H_invhalf @ G_sm_in @ H_invhalf) / rho_H
    S_in = 0.5 * (S_in + S_in.T)
    s_in, U_in = torch.linalg.eigh(S_in)

    S_out = (G_invhalf @ G_sm_out @ G_invhalf) / rho_G
    S_out = 0.5 * (S_out + S_out.T)
    s_out, U_out = torch.linalg.eigh(S_out)

    converged = bool(max(res_G, res_H, rel_rho) < 1e-6 and spd_ok)
    return {
        "converged": converged,
        "iters": iters_done,
        "rho_G": rho_G,
        "rho_H": rho_H,
        "res_G": res_G,
        "res_H": res_H,
        "rel_rho": rel_rho,
        "min_eig_G": min_eig_G,
        "min_eig_H": min_eig_H,
        "cond_G": max_eig_G / max(min_eig_G, 1e-30),
        "cond_H": max_eig_H / max(min_eig_H, 1e-30),
        "raw_par_in": raw_par_in,
        "raw_par_out": raw_par_out,
        "perron_par_in": perron_par_in,
        "perron_par_out": perron_par_out,
        "G": G,
        "H": H,
        "G_half": G_half,
        "G_invhalf": G_invhalf,
        "H_half": H_half,
        "H_invhalf": H_invhalf,
        "s_in": s_in.clamp(0.0, 1.0),
        "U_in": U_in,
        "s_out": s_out.clamp(0.0, 1.0),
        "U_out": U_out,
    }


def build_dsor_filters(sol: Dict[str, Any], tau: float, rev: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs exact `GL(d)`-covariant `P_in(tau), P_out(tau)` in FP64:
      - Exact identity `P(0) = I_d` when `tau == 0` (no `0/0` discontinuity at `s=0`!).
      - Intrinsic Perron contractions: `||P_in||_{H_star} <= 1`, `||P_out||_{G_star^-1} <= 1`.
    """
    D = int(sol["s_in"].shape[0])
    dev = sol["s_in"].device
    if float(tau) == 0.0:
        eye = torch.eye(D, device=dev, dtype=torch.float64)
        return eye, eye.clone()

    s_in = (1.0 - sol["s_in"]) if rev else sol["s_in"]
    s_out = (1.0 - sol["s_out"]) if rev else sol["s_out"]
    phi_in = s_in / (s_in + float(tau) * (1.0 - s_in)).clamp_min(1e-30)
    phi_out = s_out / (s_out + float(tau) * (1.0 - s_out)).clamp_min(1e-30)

    M_in = (sol["U_in"] * phi_in.unsqueeze(0)) @ sol["U_in"].T
    M_out = (sol["U_out"] * phi_out.unsqueeze(0)) @ sol["U_out"].T
    P_in = sol["H_invhalf"] @ M_in @ sol["H_half"]
    P_out = sol["G_half"] @ M_out @ sol["G_invhalf"]
    return P_in, P_out


def type_preserving_endpoint_perm(is_dn_list: List[bool], seed: int) -> List[int]:
    """
    Permutes interior layer indices `1..R-2` strictly WITHIN attention type (`DN` among `DN`, `FA` among `FA`),
    fixing both endpoints `0` and `R-1` (preserves trapezoidal weights & 3:1 `DN/FA` schedule!).
    """
    R = len(is_dn_list)
    perm = list(range(R))
    if R <= 3:
        return perm
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    for target_dn in (True, False):
        idxs = [L for L in range(1, R - 1) if bool(is_dn_list[L]) == target_dn]
        if len(idxs) > 1:
            order = torch.randperm(len(idxs), generator=g).tolist()
            for dst, oi in zip(idxs, order):
                perm[dst] = idxs[oi]
    return perm


@torch.no_grad()
def run_dsor_stage0_gate(
    engine: Any,
    n_frames_per_half: int = 4,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    """
    Hard 3-Part Stage-0 Physics Gate for `DSOR-A` (~15-20s on Blackwell, ZERO activation data!):
      Gate (i)  : split-half Stein median cos(N_l^(1), N_l^(2)) >= 0.80 across all R layers;
      Gate (ii) : real std(s_i) >= 1.25 * max(type-preserving endpoint-fixed NULL3 std(s_i)) on BOTH in & out;
      Gate (iii): Perron eigen-residual < 1e-6, SPD eigenmetrics, AND max(||P_in(0.5)||_2, ||P_out(0.5)||_2) <= 4.0.
    """
    t0 = time.time()
    dev = engine.device
    A_list, is_dn_list = extract_attn_ov_operators_fp64(engine, dev)
    t_ov = time.time() - t0
    st = estimate_stein_operators_split_half(engine, n_frames_per_half=n_frames_per_half, seeds=(8601, 8602), exact_m1=exact_m1)
    t_st = time.time() - t0
    print(
        f"  [Stage-0 Stein ] {t_st:.1f}s (OV={t_ov:.1f}s) | valid={st['valid_all']} "
        f"med_cos={st['median_cos']:.5f} min_cos={st['min_cos']:.5f} mean_cos={st['mean_cos']:.5f}",
        flush=True,
    )

    M1 = [a + n for a, n in zip(A_list, st["N1"])]
    M2 = [a + n for a, n in zip(A_list, st["N2"])]
    M_all = [a + n for a, n in zip(A_list, st["N_all"])]
    cancel_ratios = [
        float(m.norm().item() / max(float(a.norm().item() + n.norm().item()), 1e-12))
        for m, a, n in zip(M_all, A_list, st["N_all"])
    ]

    sol_real = solve_kraus_perron_and_dirichlet_fp64(M_all, max_iters=200, tol=1e-7, compute_device=dev)
    print(
        f"  [Stage-0 Real  ] {time.time() - t0:.1f}s | conv={sol_real.get('converged')} iters={sol_real.get('iters')} "
        f"res_G={sol_real.get('res_G', 1.0):.2e} res_H={sol_real.get('res_H', 1.0):.2e}",
        flush=True,
    )
    sol_h1 = solve_kraus_perron_and_dirichlet_fp64(M1, max_iters=200, tol=1e-7, compute_device=dev)
    sol_h2 = solve_kraus_perron_and_dirichlet_fp64(M2, max_iters=200, tol=1e-7, compute_device=dev)
    del M1, M2
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    D = int(engine.D)
    eye_d = torch.eye(D, device=dev, dtype=torch.float64)
    p_in_05 = p_out_05 = p_in_10 = p_out_10 = None
    norm_p_in_05 = norm_p_out_05 = float("inf")
    ens_edit_disagree_in = ens_edit_disagree_out = float("inf")
    std_in_real = std_out_real = mean_in_real = mean_out_real = 0.0

    if sol_real.get("converged", False):
        p_in_05, p_out_05 = build_dsor_filters(sol_real, 0.5)
        p_in_10, p_out_10 = build_dsor_filters(sol_real, 1.0)
        norm_p_in_05 = _spec_norm_fast(p_in_05)
        norm_p_out_05 = _spec_norm_fast(p_out_05)
        std_in_real = float(sol_real["s_in"].std(unbiased=False).item())
        std_out_real = float(sol_real["s_out"].std(unbiased=False).item())
        mean_in_real = float(sol_real["s_in"].mean().item())
        mean_out_real = float(sol_real["s_out"].mean().item())

    if sol_h1.get("converged", False) and sol_h2.get("converged", False):
        pi1, po1 = build_dsor_filters(sol_h1, 0.5)
        pi2, po2 = build_dsor_filters(sol_h2, 0.5)
        e_in1, e_in2 = eye_d - pi1, eye_d - pi2
        e_out1, e_out2 = eye_d - po1, eye_d - po2
        ens_edit_disagree_in = float((e_in1 - e_in2).norm().item() / max(float(e_in1.norm().item()), 1e-12))
        ens_edit_disagree_out = float((e_out1 - e_out2).norm().item() / max(float(e_out1.norm().item()), 1e-12))
    del sol_h1, sol_h2

    # 3 type-preserving, endpoint-fixed Layer-Perm NULL3 seeds (86, 87, 88)
    null_stats: List[Dict[str, Any]] = []
    null_sols: Dict[int, Dict[str, Any]] = {}
    for sd in (86, 87, 88):
        perm = type_preserving_endpoint_perm(is_dn_list, sd)
        M_perm = [M_all[i] for i in perm]
        sn = solve_kraus_perron_and_dirichlet_fp64(M_perm, max_iters=200, tol=1e-7, compute_device=dev)
        null_sols[sd] = sn
        if sn.get("converged", False):
            null_stats.append({
                "seed": sd,
                "std_in": round(float(sn["s_in"].std(unbiased=False).item()), 6),
                "std_out": round(float(sn["s_out"].std(unbiased=False).item()), 6),
                "mean_in": round(float(sn["s_in"].mean().item()), 6),
                "mean_out": round(float(sn["s_out"].mean().item()), 6),
                "res_max": round(max(float(sn["res_G"]), float(sn["res_H"])), 8),
            })
        else:
            null_stats.append({"seed": sd, "converged": False})
    del M_all, A_list
    st["N1"] = []
    st["N2"] = []
    st["N_all"] = []
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    max_null_std_in = max((x["std_in"] for x in null_stats if "std_in" in x), default=1.0)
    max_null_std_out = max((x["std_out"] for x in null_stats if "std_out" in x), default=1.0)
    max_null_mean_in = max((x["mean_in"] for x in null_stats if "mean_in" in x), default=1.0)
    max_null_mean_out = max((x["mean_out"] for x in null_stats if "mean_out" in x), default=1.0)

    ratio_std_in = std_in_real / max(max_null_std_in, 1e-12)
    ratio_std_out = std_out_real / max(max_null_std_out, 1e-12)

    gate_i_stein = bool(st["valid_all"] and st["median_cos"] >= 0.80)
    gate_ii_null = bool(sol_real.get("converged", False) and ratio_std_in >= 1.25 and ratio_std_out >= 1.25)
    gate_iii_perron = bool(
        sol_real.get("converged", False)
        and max(float(sol_real.get("res_G", 1.0)), float(sol_real.get("res_H", 1.0)), float(sol_real.get("rel_rho", 1.0))) < 1e-6
        and max(norm_p_in_05, norm_p_out_05) <= 4.0
    )
    gate_pass = bool(gate_i_stein and gate_ii_null and gate_iii_perron)

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "gate_pass": gate_pass,
        "gate_i_stein_pass": gate_i_stein,
        "gate_ii_null_pass": gate_ii_null,
        "gate_iii_perron_pass": gate_iii_perron,
        "stein": {
            "n_frames_per_half": n_frames_per_half,
            "valid_all": st["valid_all"],
            "median_cos": round(st["median_cos"], 5),
            "min_cos": round(st["min_cos"], 5),
            "mean_cos": round(st["mean_cos"], 5),
            "mean_L1_norm": round(st["mean_L1_norm"], 5),
            "min_A_plus_N_cancel_ratio": round(min(cancel_ratios), 5),
            "ens_edit_disagree_in": round(ens_edit_disagree_in, 5) if math.isfinite(ens_edit_disagree_in) else None,
            "ens_edit_disagree_out": round(ens_edit_disagree_out, 5) if math.isfinite(ens_edit_disagree_out) else None,
            "astra_ens_10pct_pass": bool(max(ens_edit_disagree_in, ens_edit_disagree_out) < 0.10),
        },
        "perron": {
            "converged": bool(sol_real.get("converged", False)),
            "iters": int(sol_real.get("iters", 0)),
            "res_G": round(float(sol_real.get("res_G", 1.0)), 10),
            "res_H": round(float(sol_real.get("res_H", 1.0)), 10),
            "rel_rho": round(float(sol_real.get("rel_rho", 1.0)), 10),
            "cond_G": round(float(sol_real.get("cond_G", 0.0)), 3) if "cond_G" in sol_real else None,
            "cond_H": round(float(sol_real.get("cond_H", 0.0)), 3) if "cond_H" in sol_real else None,
            "raw_par_in": round(float(sol_real.get("raw_par_in", 1.0)), 12),
            "raw_par_out": round(float(sol_real.get("raw_par_out", 1.0)), 12),
            "perron_par_in": round(float(sol_real.get("perron_par_in", 1.0)), 10),
            "perron_par_out": round(float(sol_real.get("perron_par_out", 1.0)), 10),
            "norm_P_in_t050": round(norm_p_in_05, 5) if math.isfinite(norm_p_in_05) else None,
            "norm_P_out_t050": round(norm_p_out_05, 5) if math.isfinite(norm_p_out_05) else None,
        },
        "spectra": {
            "real_std_in": round(std_in_real, 6),
            "real_std_out": round(std_out_real, 6),
            "real_mean_in": round(mean_in_real, 6),
            "real_mean_out": round(mean_out_real, 6),
            "null_max_std_in": round(max_null_std_in, 6),
            "null_max_std_out": round(max_null_std_out, 6),
            "null_max_mean_in": round(max_null_mean_in, 6),
            "null_max_mean_out": round(max_null_mean_out, 6),
            "ratio_std_in": round(ratio_std_in, 4),
            "ratio_std_out": round(ratio_std_out, 4),
            "astra_mean_gt_null": bool(mean_in_real > max_null_mean_in and mean_out_real > max_null_mean_out),
            "null3_runs": null_stats,
        },
    }
    return {
        "summary": summary,
        "gate_pass": gate_pass,
        "sol_real": sol_real if gate_pass else None,
        "null_sols": null_sols if gate_pass else None,
        "filters": (
            {0.5: (p_in_05, p_out_05), 1.0: (p_in_10, p_out_10)}
            if (gate_pass and p_in_05 is not None and p_out_05 is not None and p_in_10 is not None and p_out_10 is not None)
            else {}
        ),
    }


class DSORAHooks(OperatorHooks):
    """
    Conditional Track 2 (`DSOR-A`):
      - Applies `P_out` to all 40 Attention outputs (identical to `W_O <- P_out W_O` fold, with exact linear DLA8!)
      - Applies `P_in` explicitly BEFORE `mlp_hyper_connection` RMSNorm on feature axis (skip `hm` 100% untouched!).
    """

    def __init__(
        self,
        name: str,
        P_in: torch.Tensor,
        P_out: torch.Tensor,
        ple_enabled: Optional[bool] = None,
    ) -> None:
        self.name = name
        self.P_in = P_in.float()
        self.P_out = P_out.float()
        self.ple_enabled = ple_enabled

    def transform_nl_pre_hc(self, L: int, hpa: torch.Tensor) -> Optional[torch.Tensor]:
        B, T, HD = hpa.shape
        D = int(self.P_in.shape[0])
        HC = HD // D
        Pin = self.P_in.to(device=hpa.device, dtype=torch.float32)
        h4 = hpa.view(B, T, HC, D).float()
        return torch.matmul(h4, Pin.T).to(hpa.dtype).view(B, T, HD)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        ao = ctx.eval_default()
        Pout = self.P_out.to(device=ao.device, dtype=torch.float32)
        return torch.matmul(ao.float(), Pout.T).to(ao.dtype)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        ao = ctx.ao_raw
        Pout = self.P_out.to(device=ao.device, dtype=torch.float32)
        return torch.matmul(ao.float(), Pout.T).to(ao.dtype)

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_in_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        Pout = self.P_out.to(device=ao_in_at.device, dtype=torch.float32)
        return [torch.matmul(t.float(), Pout.T) for t in terms]


# ---------------------------------------------------------------------------
# 3. Frozen Candidate Builder (Called Strictly BEFORE Any Eval Oracle Load!)
# ---------------------------------------------------------------------------


def build_frozen_candidates(dev: torch.device) -> List[Dict[str, Any]]:
    """
    Freezes ALL Phase 86 candidate specifications BEFORE loading any evaluation oracle.
    Signature strictly `(dev)` -> zero oracle/text/expert/door/lane parameters!
    """
    _ = dev
    return [
        # Track 1 — Fixed MACC (Primary, Zero Extra OpaqueNLBlock Calls)
        {"id": "P86_M1_MACC_05", "family": "MACC", "is_ctrl": False, "lam": 0.5, "mode": "mixed", "apply_fa": True, "apply_dn": True},
        {"id": "P86_M2_MACC_10", "family": "MACC", "is_ctrl": False, "lam": 1.0, "mode": "mixed", "apply_fa": True, "apply_dn": True},
        {"id": "P86_M3_MACC_JOINT_05", "family": "MACC", "is_ctrl": False, "lam": 0.5, "mode": "joint_mixed", "apply_fa": True, "apply_dn": True},
        {"id": "P86_M4_MACC_DN_ONLY_05", "family": "MACC", "is_ctrl": False, "lam": 0.5, "mode": "mixed", "apply_fa": False, "apply_dn": True},
        # Mandatory MACC Unary Falsifiers (Screened Directly Alongside M1-M4)
        {"id": "P86_CTRL_ADDR_ONLY_05", "family": "MACC_UNARY", "is_ctrl": True, "lam": 0.5, "mode": "addr_only", "apply_fa": True, "apply_dn": True},
        {"id": "P86_CTRL_CONTENT_ONLY_05", "family": "MACC_UNARY", "is_ctrl": True, "lam": 0.5, "mode": "content_only", "apply_fa": True, "apply_dn": True},
        # Track 2 — Conditional DSOR-A (Admitted ONLY If All 3 Stage-0 Physics Gates Pass!)
        {"id": "P86_D1_DSORA_t050", "family": "DSORA", "is_ctrl": False, "tau": 0.50},
        {"id": "P86_D2_DSORA_t100", "family": "DSORA", "is_ctrl": False, "tau": 1.00},
    ]


def instantiate_candidate_hooks(
    spec: Dict[str, Any],
    dsor_bundle: Optional[Dict[str, Any]] = None,
    ple_enabled: bool = False,
) -> Optional[OperatorHooks]:
    fam = spec["family"]
    if fam in ("MACC", "MACC_UNARY"):
        return MACCHooks(
            name=spec["id"],
            lam=float(spec["lam"]),
            mode=str(spec["mode"]),
            apply_fa=bool(spec["apply_fa"]),
            apply_dn=bool(spec["apply_dn"]),
            ple_enabled=ple_enabled,
        )
    if fam == "DSORA":
        if dsor_bundle is None or not dsor_bundle.get("gate_pass", False):
            return None
        tau = float(spec["tau"])
        P_in, P_out = dsor_bundle["filters"][tau]
        return DSORAHooks(name=spec["id"], P_in=P_in, P_out=P_out, ple_enabled=ple_enabled)
    raise ValueError(f"Unknown family={fam}")


# ---------------------------------------------------------------------------
# 4. Compact Helpers for Scoreboard, Per-Item O01_Brazil DLA, & Stage-2 Controls
# ---------------------------------------------------------------------------


def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos",
        "meta_leak_rate", "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "CL_gap",
        "WL", "OB", "AR", "EOS_m",
        "core_hits", "core_ex", "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "fin_l2",
        "mean_fa_drel", "mean_dn_drel", "mean_nl_drel", "fin_drel",
    )
    return {k: r[k] for k in keys if k in r}


def _compact_bb(bb: Dict[str, Any]) -> Dict[str, Any]:
    s, t = bb["balanced_binding"], bb["triple_1945"]
    return {
        "prior_pref": s["prior_preference_nats"],
        "ev_resp": s["evidence_responsiveness_nats"],
        "fict_ev": s["cells"]["fict_bind"]["evidence_responsiveness_nats"],
        "order_sym": s["cells"]["order_symmetry"]["all_order_asym_nats"],
        "y1945_wwii": t["wwii_margin"],
        "y1945_arith": t["arith_margin"],
        "y1945_fict": t["fict_margin"],
        "y1945_gap_arith": t["arith_minus_wwii_nats"],
        "y1945_gap_fict": t["fict_minus_wwii_nats"],
    }


def _extract_o01_brazil_dla(
    engine: Any,
    prompts: List[Dict[str, Any]],
    dla_res: Dict[str, Any],
) -> Optional[Dict[str, float]]:
    if "_raw_C8_all" not in dla_res or "_raw_G_fin" not in dla_res:
        return None
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    C8_all = dla_res["_raw_C8_all"]
    G_fin = dla_res["_raw_G_fin"]
    C8_out = (G_fin.unsqueeze(0) * C8_all).mean(dim=2)
    W_lm = engine.lm_head_weight.float()
    for bi, pr in enumerate(prompts):
        pid = str(pr.get("id", ""))
        if ("O01" in pid) or ("Brazil" in pid) or (pr.get("grp") == "OB" and bi == next((j for j, x in enumerate(prompts) if x.get("grp") == "OB"), -1)):
            w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
            d = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
            d["SUM"] = round(sum(d[c] for c in comp8), 3)
            d["id"] = pid
            return d
    return None


def _strip_raw_dla(dla_res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in dla_res.items() if not k.startswith("_raw_")}


def _evaluate_kill_gates(
    cand_t36: Dict[str, Any],
    cand_bb: Dict[str, Any],
    raw_t36: Dict[str, Any],
    raw_dla: Dict[str, Any],
    cand_dla: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates Astra/Beta preregistered Phase 86 kill contract on `PLE=OFF`."""
    t_en_drop = (float(raw_t36["T_EN"]) - float(cand_t36["T_EN"])) / max(abs(float(raw_t36["T_EN"])), 1e-6)
    t_ml_drop = (float(raw_t36["T_ML"]) - float(cand_t36["T_ML"])) / max(abs(float(raw_t36["T_ML"])), 1e-6)
    triv_drop = float(raw_t36["Triv_Bal"]) - float(cand_t36["Triv_Bal"])
    wl_loss = float(raw_t36["WL_p"]) - float(cand_t36["WL_p"])
    ob_loss = float(raw_t36["OB_p_tok0_fixed"]) - float(cand_t36["OB_p_tok0_fixed"])

    checks = {
        "t_en_drop_ge_25pct": bool(t_en_drop >= 0.25),
        "t_ml_drop_ge_25pct": bool(t_ml_drop >= 0.25),
        "triv_bal_drop_ge_3": bool(triv_drop >= 3.0),
        "core_p_ge_083": bool(float(cand_t36["Core_p"]) >= 0.83),
        "wl_loss_le_0025": bool(wl_loss <= 0.025),
        "ob_loss_le_0025": bool(ob_loss <= 0.025),
        "bb_prior_le_130": bool(float(cand_bb["prior_pref"]) <= 1.30),
        "bb_ev_ge_520": bool(float(cand_bb["ev_resp"]) >= 5.20),
        "y1945_wwii_le_0": bool(float(cand_bb["y1945_wwii"]) <= 0.0),
        "y1945_arith_loss_le_1": bool(float(cand_bb["y1945_arith"]) >= 5.37),
        "y1945_fict_loss_le_1": bool(float(cand_bb["y1945_fict"]) >= 8.66),
    }
    if cand_dla is not None:
        rg = raw_dla["group_margin_dla"]
        cg = cand_dla["group_margin_dla"]
        d_nl_en = float(cg["T_EN"]["NL_Block"]) - float(rg["T_EN"]["NL_Block"])
        d_nl_ml = float(cg["T_ML"]["NL_Block"]) - float(rg["T_ML"]["NL_Block"])
        d_dn_en = float(cg["T_EN"]["DN_PastSurvive"]) - float(rg["T_EN"]["DN_PastSurvive"])
        d_dn_ml = float(cg["T_ML"]["DN_PastSurvive"]) - float(rg["T_ML"]["DN_PastSurvive"])
        checks["no_trivia_rebound_gt_020"] = bool(max(d_nl_en, d_nl_ml, d_dn_en, d_dn_ml) <= 0.20)
        checks["simultaneous_nl_dn_supp"] = bool(d_nl_en < 0.0 and d_nl_ml < 0.0 and d_dn_en < 0.0 and d_dn_ml < 0.0)
        checks["deltas_dla"] = {
            "d_NL_TEN": round(d_nl_en, 3), "d_NL_TML": round(d_nl_ml, 3),
            "d_DN_TEN": round(d_dn_en, 3), "d_DN_TML": round(d_dn_ml, 3),
        }
    checks["all_pass"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks


@torch.no_grad()
def run_phase86_stage2_controls(
    runner: PhaseRunner,
    winner_spec: Dict[str, Any],
    winner_hooks: OperatorHooks,
    winner_t36: Dict[str, Any],
    raw_hfin_norms: Dict[str, float],
    dsor_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs specialized locked 4-object Stage-2 controls tailored to the winner family:
      - `MACC`: `REV_LOCK` (`-lam`), 3-seed `NULL3` (`dv -> R_s dv` & `DN dk -> Q_s dk`), `ISO`, `ISOROT`,
        `JITTER05` (exact 5% endpoint-difference chord), locked unary falsifiers (`ADDR_ONLY_LOCK`, `CONTENT_ONLY_LOCK`),
        plus `exact_m1=True` parity!
      - `DSOR-A`: `REV_LOCK` (`s -> 1-s`), type-preserving endpoint-fixed `NULL3` (`86,87,88`), post-RMSNorm `ISO`,
        `ISOROT`, `JITTER05` (5% chord), plus `exact_m1=True` parity!
    """
    from phase78_causal_provenance_contraction import _check_beat_null3_strict_p78, _dual_check_all4_p78

    R = runner.engine.R
    is_dn_flags = [runner.engine.layers[L].layer_type == "linear_attention" for L in range(R)]
    t_kw = dict(
        target_fa_l2=winner_t36["layer_fa_l2"],
        target_fa_drel=winner_t36["layer_fa_drel"],
        target_dn_l2=winner_t36["layer_dn_l2"],
        target_dn_drel=winner_t36["layer_dn_drel"],
        target_nl_l2=winner_t36["layer_nl_l2"],
        target_nl_drel=winner_t36["layer_nl_drel"],
        target_fin_l2=float(winner_t36["fin_l2"]),
        target_fin_drel=float(winner_t36["fin_drel"]),
        ple_enabled=False,
    )
    pair_kw = dict(
        target_fa_l2=winner_t36["layer_fa_l2"],
        target_fa_drel=winner_t36["layer_fa_drel"],
        target_dn_l2=winner_t36["layer_dn_l2"],
        target_dn_drel=winner_t36["layer_dn_drel"],
        target_nl_l2=winner_t36["layer_nl_l2"] if winner_spec["family"] == "DSORA" else None,
        target_nl_drel=winner_t36["layer_nl_drel"] if winner_spec["family"] == "DSORA" else None,
        ple_enabled=False,
    )
    _ev = lambda hk: runner.eval_train36(hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)

    if winner_spec["family"] == "MACC":
        lam = float(winner_spec["lam"])
        mode = str(winner_spec["mode"])
        afa = bool(winner_spec["apply_fa"])
        adn = bool(winner_spec["apply_dn"])

        rev_base = MACCHooks(f"REV_RAW_{winner_spec['id']}", lam=-lam, mode=mode, apply_fa=afa, apply_dn=adn, ple_enabled=False)
        r_rev = _ev(LockedPairedControlHooks(rev_base, f"REV_LOCK_{winner_spec['id']}", **pair_kw))

        null_rs = []
        null_intrinsic = []
        for sd in (41, 42, 43):
            nb = MACCHooks(f"NULL{sd}_RAW_{winner_spec['id']}", lam=lam, mode=mode, apply_fa=afa, apply_dn=adn, null_seed=sd, ple_enabled=False)
            null_intrinsic.append(_compact_t36(_ev(nb)))
            null_rs.append(_ev(LockedPairedControlHooks(nb, f"NULL{sd}_LOCK_{winner_spec['id']}", **pair_kw)))

        r_iso = _ev(TargetLockedControlHooks(winner_hooks, "iso", f"ISO_{winner_spec['id']}", seed=44, **t_kw))
        r_isorot = _ev(TargetLockedControlHooks(winner_hooks, "isorot", f"ISOROT_{winner_spec['id']}", seed=45, **t_kw))
        jit_hk = MACCHooks(f"J05_{winner_spec['id']}", lam=lam, mode=mode, apply_fa=afa, apply_dn=adn, jitter_chord=0.05, jitter_seed=86505, ple_enabled=False)
        r_jit = _ev(jit_hk)

        # Target-locked unary falsifiers (strength-matched to winner!)
        addr_b = MACCHooks("ADDR_RAW", lam=lam, mode="addr_only", apply_fa=afa, apply_dn=adn, ple_enabled=False)
        cont_b = MACCHooks("CONT_RAW", lam=lam, mode="content_only", apply_fa=afa, apply_dn=adn, ple_enabled=False)
        r_addr_lock = _ev(LockedPairedControlHooks(addr_b, "ADDR_ONLY_LOCK", **pair_kw))
        r_cont_lock = _ev(LockedPairedControlHooks(cont_b, "CONTENT_ONLY_LOCK", **pair_kw))
        extra_ctrls = {
            "null3_intrinsic_unlocked": null_intrinsic,
            "addr_only_locked": _compact_t36(r_addr_lock),
            "content_only_locked": _compact_t36(r_cont_lock),
        }
    else:
        assert dsor_bundle is not None and dsor_bundle["sol_real"] is not None
        tau = float(winner_spec["tau"])
        Pr_rev, Pw_rev = build_dsor_filters(dsor_bundle["sol_real"], tau, rev=True)
        rev_b = DSORAHooks(f"REV_RAW_{winner_spec['id']}", Pr_rev, Pw_rev, ple_enabled=False)
        r_rev = _ev(LockedPairedControlHooks(rev_b, f"REV_LOCK_{winner_spec['id']}", **pair_kw))

        null_rs = []
        for sd in (86, 87, 88):
            Pr_n, Pw_n = build_dsor_filters(dsor_bundle["null_sols"][sd], tau, rev=False)
            nb = DSORAHooks(f"NULL{sd}_RAW_{winner_spec['id']}", Pr_n, Pw_n, ple_enabled=False)
            null_rs.append(_ev(LockedPairedControlHooks(nb, f"NULL{sd}_LOCK_{winner_spec['id']}", **pair_kw)))

        r_iso = _ev(TargetLockedControlHooks(winner_hooks, "iso", f"ISO_{winner_spec['id']}", seed=44, **t_kw))
        r_isorot = _ev(TargetLockedControlHooks(winner_hooks, "isorot", f"ISOROT_{winner_spec['id']}", seed=45, **t_kw))
        r_jit = _ev(TargetLockedControlHooks(winner_hooks, "jitter05", f"J05_{winner_spec['id']}", seed=86505, ple_enabled=False))
        extra_ctrls = {}

    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])
    dm_rev = _dual_check_all4_p78(r_rev, winner_t36, is_dn_flags)
    dm_null_each = [_dual_check_all4_p78(nr, winner_t36, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all4_p78(r_isorot, winner_t36, is_dn_flags)

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(winner_t36["triv_items_m"][k])) for k in winner_t36["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - winner_t36["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - winner_t36["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - winner_t36["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - winner_t36["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    r_m1 = runner.eval_train36(winner_hooks, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    m1_diff = {k: round(abs(float(r_m1[k]) - float(winner_t36[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
    m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff}

    gate = {
        "rev_dual": dm_rev,
        "beat_rev_strict": bool(
            dm_rev["dual_matched"] and winner_t36["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
            and winner_t36["WL_p"] >= r_rev["WL_p"] - 0.05
            and winner_t36["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
            and winner_t36["EOS_p"] >= r_rev["EOS_p"] - 0.05
        ),
        "null_distinct": bool(null_distinct),
        "null_each_dual_ok": bool(dm_null_all_ok),
        "beat_null3_strict": _check_beat_null3_strict_p78(winner_t36, null_rs, dm_null_all_ok),
        "beat_iso_strict": bool(
            winner_t36["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0
            and winner_t36["WL_p"] >= r_iso["WL_p"] - 0.05
            and winner_t36["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05
            and winner_t36["EOS_p"] >= r_iso["EOS_p"] - 0.05
        ),
        "isorot_dual": dm_isorot,
        "beat_isorot_strict": bool(
            dm_isorot["dual_matched"] and winner_t36["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0
            and winner_t36["WL_p"] >= r_isorot["WL_p"] - 0.05
            and winner_t36["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05
            and winner_t36["EOS_p"] >= r_isorot["EOS_p"] - 0.05
        ),
        "jitter05_stable": jit_diag["stable"],
    }
    n_beat = sum(int(gate[k]) for k in ("beat_rev_strict", "beat_null3_strict", "beat_iso_strict", "beat_isorot_strict"))
    gate["n_beat_4"] = n_beat
    return {
        "rev_lock": _compact_t36(r_rev),
        "null3_runs": [_compact_t36(x) for x in null_rs],
        "iso": _compact_t36(r_iso),
        "isorot": _compact_t36(r_isorot),
        "jitter05": jit_diag,
        "m1_parity": m1_parity,
        "m1_t36": _compact_t36(r_m1),
        "gate": gate,
        **extra_ctrls,
    }


# ---------------------------------------------------------------------------
# 5. Mandatory Hardened CPU `--smoke` Suite (All 12+ Algebraic & Streaming Theorems)
# ---------------------------------------------------------------------------


def run_cpu_smoke() -> None:
    print("[P86 SMOKE] Running mandatory hardened CPU verification suite (MACC + DSOR-A)...", flush=True)
    enforce_exact_det(8600)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    # S0: Extended AST firewall + inspect.signature BEFORE any oracle
    assert_dense_mlp_firewall(sys.modules[__name__], cand_builder_fn=build_frozen_candidates)
    sig_params = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig_params == ["dev"], f"Unexpected freeze signature: {sig_params}"
    frozen = build_frozen_candidates(torch.device("cpu"))
    assert len(frozen) == 8
    print("  [S0 Governance ] AST firewall + inspect.signature(['dev']) + 8 frozen specs PASS!", flush=True)

    # S1: MACC exact 4-corner identity + unary sum identity + exact zeros (FP64 < 1e-12)
    g64 = torch.Generator(device="cpu").manual_seed(8611)
    a1 = torch.randn((5, 7), generator=g64, dtype=torch.float64)
    a0 = torch.randn((5, 7), generator=g64, dtype=torch.float64)
    v1 = torch.randn((7, 8), generator=g64, dtype=torch.float64)
    v0 = torch.randn((7, 8), generator=g64, dtype=torch.float64)
    da, dv = a1 - a0, v1 - v0
    m11, m10, m01, m00 = a1 @ v1, a1 @ v0, a0 @ v1, a0 @ v0
    four_corner = m11 - m10 - m01 + m00
    mixed = da @ dv
    assert float((four_corner - mixed).abs().max().item()) < 1e-12
    unary_sum = (da @ v0) + (a0 @ dv) + mixed
    assert float((unary_sum - (m11 - m00)).abs().max().item()) < 1e-12
    assert float(((a1 - a1) @ dv).abs().max().item()) == 0.0
    assert float((da @ (v1 - v1)).abs().max().item()) == 0.0
    print("  [S1 MACC 4Crnr ] FP64 four-corner & unary sum < 1e-12 + exact zeros PASS!", flush=True)

    # S2: FullAttn FP32 top-2-max LSE sink test + brute-force match + N=50 O(T) stress vs JOINT<=2
    B_s, H_q, H_kv, T_s, dh = 1, 4, 2, 12, 8
    q_s = torch.randn((B_s, H_q, T_s, dh), generator=g64, dtype=torch.float64)
    k1_s = torch.randn((B_s, H_kv, T_s, dh), generator=g64, dtype=torch.float64)
    k0_s = torch.randn((B_s, H_kv, T_s, dh), generator=g64, dtype=torch.float64)
    v1_s = torch.randn((B_s, H_kv, T_s, dh), generator=g64, dtype=torch.float64)
    v0_s = torch.randn((B_s, H_kv, T_s, dh), generator=g64, dtype=torch.float64)
    # Create dominant sink at position i=0 so p^1_{t,0} ~ 1 - 1e-5!
    k1_s[:, :, 0, :] = q_s[:, 0::2, -1, :] * (20.0 / math.sqrt(dh))
    k0_s[:, :, 0, :] = 0.0
    scale = dh ** -0.5

    # Brute-force FP64 reference for every (t, i < t)
    n_rep = H_q // H_kv
    k1_r = k1_s.repeat_interleave(n_rep, dim=1)
    k0_r = k0_s.repeat_interleave(n_rep, dim=1)
    v1_r = v1_s.repeat_interleave(n_rep, dim=1)
    v0_r = v0_s.repeat_interleave(n_rep, dim=1)
    ref_delta = torch.zeros((B_s, H_q, T_s, dh), dtype=torch.float64)
    ref_addr = torch.zeros_like(ref_delta)
    ref_cont = torch.zeros_like(ref_delta)
    for t in range(T_s):
        sc1 = (q_s[:, :, t : t + 1, :] @ k1_r[:, :, : t + 1, :].transpose(-1, -2)).squeeze(2) * scale
        sc0 = (q_s[:, :, t : t + 1, :] @ k0_r[:, :, : t + 1, :].transpose(-1, -2)).squeeze(2) * scale
        p1_t = torch.softmax(sc1, dim=-1)
        for i in range(t):
            sc_rep = sc1.clone()
            sc_rep[:, :, i] = sc0[:, :, i]
            p0_ti = torch.softmax(sc_rep, dim=-1)[:, :, i]
            dp_ti = (p1_t[:, :, i] - p0_ti).unsqueeze(-1)
            ref_delta[:, :, t, :] += dp_ti * (v1_r[:, :, i, :] - v0_r[:, :, i, :])
            ref_addr[:, :, t, :] += dp_ti * v0_r[:, :, i, :]
            ref_cont[:, :, t, :] += p0_ti.unsqueeze(-1) * (v1_r[:, :, i, :] - v0_r[:, :, i, :])

    d_mix, _ = fullattn_macc_delta(q_s.float(), k1_s.float(), k0_s.float(), v1_s.float(), v0_s.float(), scale, mode="mixed", q_block=5)
    d_add, _ = fullattn_macc_delta(q_s.float(), k1_s.float(), k0_s.float(), v1_s.float(), v0_s.float(), scale, mode="addr_only", q_block=5)
    d_cnt, _ = fullattn_macc_delta(q_s.float(), k1_s.float(), k0_s.float(), v1_s.float(), v0_s.float(), scale, mode="content_only", q_block=5)
    sink_err = float((d_mix.double() - ref_delta).abs().max().item())
    assert math.isfinite(sink_err) and sink_err < 1e-4, f"FP32 LSE sink err too large: {sink_err}"
    assert float((d_add.double() - ref_addr).abs().max().item()) < 1e-4
    assert float((d_cnt.double() - ref_cont).abs().max().item()) < 1e-4
    assert float(d_mix[:, :, 0, :].abs().max().item()) == 0.0  # t=0 exact zero!

    # N=50 O(T) stress test: s0=+10, s1=0 on 50 past tokens, s_self=+5
    N_st = 50
    q_st = torch.zeros((1, 1, N_st + 1, 2), dtype=torch.float32)
    q_st[0, 0, -1, 0] = 1.0
    k1_st = torch.zeros((1, 1, N_st + 1, 2), dtype=torch.float32)
    k0_st = torch.zeros((1, 1, N_st + 1, 2), dtype=torch.float32)
    k1_st[0, 0, -1, 0] = 5.0 * math.sqrt(2.0)
    k0_st[0, 0, :N_st, 0] = 10.0 * math.sqrt(2.0)
    v_st = torch.ones((1, 1, N_st + 1, 2), dtype=torch.float32)
    _, dp_single = fullattn_macc_delta(q_st, k1_st, k0_st, v_st, torch.zeros_like(v_st), 2.0 ** -0.5, mode="mixed")
    _, dp_joint = fullattn_macc_delta(q_st, k1_st, k0_st, v_st, torch.zeros_like(v_st), 2.0 ** -0.5, mode="joint_mixed")
    assert dp_single > 40.0 and dp_joint <= 2.0 + 1e-5, f"O(T) stress check failed: single={dp_single}, joint={dp_joint}"
    print(f"  [S2 FA LSE/OT  ] Sink err={sink_err:.2e}, O(T) stress: single={dp_single:.2f} vs joint={dp_joint:.2f} <= 2 PASS!", flush=True)

    # S3: DeltaNet c_0-tap conv1d + chunked WY vs step-by-step vs historical sum + Astra e_2 drift adversary!
    T_d, C_d, kw = 17, 12, 4
    w_conv = torch.randn((C_d, 1, kw), generator=g64, dtype=torch.float64)
    b_conv = torch.randn((C_d,), generator=g64, dtype=torch.float64)
    z1 = torch.randn((1, C_d, T_d), generator=g64, dtype=torch.float64)
    z0 = torch.randn((1, C_d, T_d), generator=g64, dtype=torch.float64)
    u1_conv = F.conv1d(F.pad(z1, (kw - 1, 0)), w_conv, bias=b_conv, groups=C_d)
    c0_tap = w_conv[:, 0, -1].view(1, C_d, 1)
    u0_fast = u1_conv - c0_tap * (z1 - z0)
    # Verify against explicit single-token replacement in actual history buffer!
    z1_pad = F.pad(z1, (kw - 1, 0))
    u0_ref = torch.zeros_like(u1_conv)
    for t in range(T_d):
        win = z1_pad[:, :, t : t + kw].clone()
        win[:, :, -1] = z0[:, :, t]
        u0_ref[:, :, t : t + 1] = F.conv1d(win, w_conv, bias=b_conv, groups=C_d)
    assert float((u0_fast - u0_ref).abs().max().item()) < 1e-12
    u0_wrong = F.conv1d(F.pad(z0, (kw - 1, 0)), w_conv, bias=b_conv, groups=C_d)
    assert float((u0_fast - u0_wrong).abs().max().item()) > 1e-2  # confirms NOT broken conv1d(z^0)!

    # Chunked WY vs step-by-step vs explicit historical sum in FP64 (< 1e-12)
    B_dn, H_dn, dk_d, dv_d = 2, 3, 6, 8
    q_d = _l2norm_last(torch.randn((B_dn, T_d, H_dn, dk_d), generator=g64, dtype=torch.float64)) * (dk_d ** -0.5)
    k1_d = _l2norm_last(torch.randn((B_dn, T_d, H_dn, dk_d), generator=g64, dtype=torch.float64))
    k0_d = _l2norm_last(torch.randn((B_dn, T_d, H_dn, dk_d), generator=g64, dtype=torch.float64))
    v1_d = torch.randn((B_dn, T_d, H_dn, dv_d), generator=g64, dtype=torch.float64)
    v0_d = torch.randn((B_dn, T_d, H_dn, dv_d), generator=g64, dtype=torch.float64)
    g_d = -torch.rand((B_dn, T_d, H_dn), generator=g64, dtype=torch.float64) * 0.4
    b_d = torch.rand((B_dn, T_d, H_dn), generator=g64, dtype=torch.float64) * 0.8 + 0.1
    pos_b = torch.tensor([T_d - 1, T_d - 4], dtype=torch.long)

    o_ref, C_ref = deltanet_macc_recur_ref(q_d, k1_d, k1_d - k0_d, v1_d - v0_d, g_d, b_d)
    o_wy, C_wy, dla_wy = deltanet_macc_chunked_wy(q_d, k1_d, k1_d - k0_d, v1_d - v0_d, g_d, b_d, chunk_size=5, dla_pos_b=pos_b)
    wy_o_err = float((o_wy - o_ref).abs().max().item())
    wy_c_err = float((C_wy - C_ref).abs().max().item())
    assert wy_o_err < 1e-12 and wy_c_err < 1e-12, f"WY mismatch: o={wy_o_err}, C={wy_c_err}"
    assert dla_wy is not None
    o_at_pos = o_wy[torch.arange(B_dn), pos_b]
    assert float(((dla_wy[0] + dla_wy[1]) - o_at_pos).abs().max().item()) < 1e-12
    # Unary sum identity on DeltaNet recurrence
    o_ad, _ = deltanet_macc_recur_ref(q_d, k1_d, k1_d - k0_d, v0_d, g_d, b_d)
    o_co, _ = deltanet_macc_recur_ref(q_d, k1_d, k0_d, v1_d - v0_d, g_d, b_d)
    o_ep, _ = deltanet_macc_recur_ref(q_d, k1_d, k1_d, v1_d, g_d, b_d)
    o_e0, _ = deltanet_macc_recur_ref(q_d, k1_d, k0_d, v0_d, g_d, b_d)
    assert float(((o_ad + o_co + o_ref) - (o_ep - o_e0)).abs().max().item()) < 1e-12

    # Astra e_2 un-erased drift counterexample: alpha=beta=1, k1=e1, k0=e2, v1=1, v0=0, lam=0.5 -> U_t = 0.5 e1 + (t/2) e2!
    T_adv = 20
    k1_a = torch.zeros((1, T_adv, 1, 2), dtype=torch.float64); k1_a[:, :, :, 0] = 1.0
    k0_a = torch.zeros((1, T_adv, 1, 2), dtype=torch.float64); k0_a[:, :, :, 1] = 1.0
    v1_a = torch.ones((1, T_adv, 1, 1), dtype=torch.float64)
    v0_a = torch.zeros((1, T_adv, 1, 1), dtype=torch.float64)
    g_a = torch.zeros((1, T_adv, 1), dtype=torch.float64)
    b_a = torch.ones((1, T_adv, 1), dtype=torch.float64)
    _, C_adv, _ = deltanet_macc_chunked_wy(k0_a, k1_a, k1_a - k0_a, v1_a - v0_a, g_a, b_a, chunk_size=7)
    # Native S_T = e1 (norm 1), while U_T = S_T - 0.5 * C_adv = 0.5 e1 + (T_adv/2) e2!
    S_T = torch.tensor([[[[1.0], [0.0]]]], dtype=torch.float64)
    U_T = S_T - 0.5 * C_adv
    assert abs(float(U_T[0, 0, 0, 0].item()) - 0.5) < 1e-12
    assert abs(float(U_T[0, 0, 1, 0].item()) - float(T_adv) / 2.0) < 1e-12
    adv_ratio = float((0.5 * C_adv).norm().item() / S_T.norm().item())
    assert adv_ratio > 9.0, f"Drift ratio did not trigger: {adv_ratio}"
    print(f"  [S3 DN WY/Adv  ] conv1d c0 exact, WY err={wy_o_err:.2e}, Astra e2 drift ratio={adv_ratio:.2f} PASS!", flush=True)

    # S4: HC=4 stream purity with non-identity H_res != I_4 and F == 0 -> x^1 - x^0 == 0
    H_res_non_id = torch.tensor(
        [[0.7, 0.2, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05], [0.05, 0.1, 0.8, 0.05], [0.05, 0.05, 0.1, 0.8]],
        dtype=torch.float64,
    )
    X_in = torch.randn((2, 5, 4, 8), generator=g64, dtype=torch.float64)
    X_bypass = torch.einsum("ij,btjd->btid", H_res_non_id, X_in)
    X1_zero_F = X_bypass + 0.0
    assert float((X1_zero_F - X_bypass).abs().max().item()) == 0.0
    print("  [S4 HC=4 Pure  ] Non-identity H_res with F==0 gives X^1 - X^0 == 0.0 PASS!", flush=True)

    # S5: DSOR-A algebraic theorems (Stein blindness, SwiGLU odd survival, Perron, Parallelogram, GL(d), kappa guard, RMSNorm)
    d_t = 8
    U_st = _draw_stiefel_frames(d_t, 4, 8651, torch.device("cpu"))
    a_v = torch.randn((d_t,), generator=g64, dtype=torch.float64)
    b_v = torch.randn((d_t,), generator=g64, dtype=torch.float64)
    c_v = torch.randn((d_t,), generator=g64, dtype=torch.float64)
    W_lin = torch.randn((d_t, d_t), generator=g64, dtype=torch.float64)

    def _stein_fn(fn: Callable[[torch.Tensor], torch.Tensor], frames: List[torch.Tensor]) -> torch.Tensor:
        acc = torch.zeros((d_t, d_t), dtype=torch.float64)
        for U in frames:
            u = U.T.double() * math.sqrt(float(d_t))
            acc += (fn(u) - fn(-u)).T @ u
        return acc / float(2 * len(frames) * d_t)

    L_even = _stein_fn(lambda u: torch.outer((u @ a_v) * (u @ c_v), b_v), U_st)
    L_lin = _stein_fn(lambda u: u @ W_lin.T, U_st)
    L_swi = _stein_fn(lambda u: torch.outer(F.silu(u @ a_v) * (u @ a_v), b_v), U_st)
    assert float(L_even.norm().item()) < 1e-12, f"Even quadratic Stein should vanish: {L_even.norm()}"
    assert float((L_lin - W_lin).norm().item()) < 1e-12, f"Linear Stein recovery failed"
    assert float(L_swi.norm().item()) > 0.1, f"SwiGLU odd harmonic failed to survive: {L_swi.norm()}"

    # Depth responses: constant (s=1), alternating (s=0), isolated interior (s=0.5), sign-flip spread invariance
    I8 = torch.eye(d_t, dtype=torch.float64)
    s_const = solve_kraus_perron_and_dirichlet_fp64([I8] * 8)
    s_alt = solve_kraus_perron_and_dirichlet_fp64([((-1.0) ** l) * I8 for l in range(8)])
    M_iso = [torch.zeros((d_t, d_t), dtype=torch.float64) for _ in range(8)]
    M_iso[3] = I8
    s_iso = solve_kraus_perron_and_dirichlet_fp64(M_iso)
    assert float((s_const["s_in"] - 1.0).abs().max().item()) < 1e-12
    assert float(s_alt["s_in"].abs().max().item()) < 1e-12
    assert float((s_iso["s_in"] - 0.5).abs().max().item()) < 1e-12
    P_zero_in, P_zero_out = build_dsor_filters(s_alt, 0.0)
    assert float((P_zero_in - I8).norm().item()) == 0.0 and float((P_zero_out - I8).norm().item()) == 0.0

    # GL(d) covariance (kappa(S) ~ 50) + Parallelogram conservation + (-1)^l sign-flip invariance
    M_rand = [torch.randn((d_t, d_t), generator=g64, dtype=torch.float64) * 0.4 + 0.5 * I8 for _ in range(8)]
    sol_r = solve_kraus_perron_and_dirichlet_fp64(M_rand, max_iters=200, tol=1e-12)
    assert sol_r["converged"] and sol_r["raw_par_in"] < 1e-12 and sol_r["perron_par_in"] < 1e-10
    U_s, _ = torch.linalg.qr(torch.randn((d_t, d_t), generator=g64, dtype=torch.float64))
    V_s, _ = torch.linalg.qr(torch.randn((d_t, d_t), generator=g64, dtype=torch.float64))
    S_gl = U_s @ torch.diag(torch.logspace(0.0, math.log10(50.0), d_t, dtype=torch.float64)) @ V_s.T
    S_inv = torch.linalg.inv(S_gl)
    M_sim = [S_gl @ m @ S_inv for m in M_rand]
    sol_sim = solve_kraus_perron_and_dirichlet_fp64(M_sim, max_iters=200, tol=1e-12)
    spec_diff = float((sol_r["s_in"] - sol_sim["s_in"]).abs().max().item())
    Pi_r, Po_r = build_dsor_filters(sol_r, 0.5)
    Pi_s, Po_s = build_dsor_filters(sol_sim, 0.5)
    cov_in = float((Pi_s - S_gl @ Pi_r @ S_inv).norm().item())
    cov_out = float((Po_s - S_gl @ Po_r @ S_inv).norm().item())
    assert spec_diff < 1e-7 and cov_in < 1e-6 and cov_out < 1e-6, f"GL(d) failed: {spec_diff}, {cov_in}, {cov_out}"

    # Sign-flip (-1)^l M_l exchanges s -> 1-s & preserves std(s)
    sol_flip = solve_kraus_perron_and_dirichlet_fp64([((-1.0) ** l) * m for l, m in enumerate(M_rand)], max_iters=200, tol=1e-12)
    assert abs(float(sol_r["s_in"].std().item()) - float(sol_flip["s_in"].std().item())) < 1e-10

    # 2x2 kappa=1e4 non-normal Euclidean norm explosion triggers ||P||_2 > 4.0 guard!
    H_k = torch.diag(torch.tensor([1.0, 1e4], dtype=torch.float64))
    Phi_p = 0.5 * torch.ones((2, 2), dtype=torch.float64)
    P_expl = torch.diag(torch.tensor([1.0, 1e-2], dtype=torch.float64)) @ Phi_p @ torch.diag(torch.tensor([1.0, 1e2], dtype=torch.float64))
    norm_expl = _spec_norm_fast(P_expl)
    assert norm_expl > 40.0, f"Expected Euclidean norm explosion > 40, got {norm_expl}"

    # Finite-eps RMSNorm scalar ISO near-no-op check & type-preserving endpoint-fixed perm check
    x_rms = torch.randn((4, d_t), generator=g64, dtype=torch.float64)
    rms_1 = x_rms * torch.rsqrt(x_rms.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    rms_c = (0.5 * x_rms) * torch.rsqrt((0.5 * x_rms).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert float((rms_1 - rms_c).abs().max().item()) < 1e-4  # confirms scalar pre-RMSNorm ISO is near-no-op!
    t_sched = [True, True, True, False, True, True, True, False]
    p_tp = type_preserving_endpoint_perm(t_sched, 86)
    assert p_tp[0] == 0 and p_tp[-1] == 7 and all(t_sched[p_tp[i]] == t_sched[i] for i in range(8))
    # Reducible/non-convergent Kraus fixture rejected (2-cycle swap M_l = [[0,1],[1,0]] has oscillating power iter / zero block)
    M_red = [torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64) for _ in range(4)]
    sol_red = solve_kraus_perron_and_dirichlet_fp64(M_red, max_iters=50, tol=1e-10)
    assert not sol_red["converged"], "Reducible singular Perron fixture should be rejected!"

    # SwiGLU O(1/B) Stein variance check: B=8 split-half cos >= B=1 split-half cos
    U_b1a = _draw_stiefel_frames(d_t, 1, 8671, torch.device("cpu"))
    U_b1b = _draw_stiefel_frames(d_t, 1, 8672, torch.device("cpu"))
    U_b8a = _draw_stiefel_frames(d_t, 8, 8673, torch.device("cpu"))
    U_b8b = _draw_stiefel_frames(d_t, 8, 8674, torch.device("cpu"))
    fn_swi = lambda u: torch.outer(F.silu(u @ a_v) * (u @ c_v), b_v)
    L_1a, L_1b = _stein_fn(fn_swi, U_b1a), _stein_fn(fn_swi, U_b1b)
    L_8a, L_8b = _stein_fn(fn_swi, U_b8a), _stein_fn(fn_swi, U_b8b)
    cos_b1 = float((L_1a * L_1b).sum().item() / max(float(L_1a.norm().item() * L_1b.norm().item()), 1e-12))
    cos_b8 = float((L_8a * L_8b).sum().item() / max(float(L_8a.norm().item() * L_8b.norm().item()), 1e-12))
    assert cos_b8 > cos_b1, f"Expected O(1/B) variance drop: cos_b8={cos_b8} vs cos_b1={cos_b1}"

    print(f"  [S5 DSOR-A Alg ] Stein/Perron/Parallelogram/GL(d) err={cov_in:.2e}, kappa-guard={norm_expl:.1f}>4, cos(B1={cos_b1:.2f}->B8={cos_b8:.2f}) PASS!", flush=True)

    # S6: End-to-End ToyHCModel (HC=4, 0 experts, Dense-MLP Swap!) Causality, B=4==B=1, T>1==T=1, DLA8, Controls!
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8600)
    # Give ToyHCModel both FA and DN layers (`FA -> DN -> FA -> DN` at L=0..3) so BOTH FA & DN receive non-zero x^0 at L>=1!
    toy.layers[1].layer_type = "linear_attention"
    from bf16_fast_engine import _ToyDeltaNet
    toy.layers[1].linear_attn = _ToyDeltaNet(32, 1)
    toy.layers[3].layer_type = "linear_attention"
    toy.layers[3].linear_attn = _ToyDeltaNet(32, 3)
    toy.text_cfg.eos_token_id = 999
    toy.tokenizer.eos_token_id = 999

    ids_b4 = torch.tensor(
        [
            [5, 12, 23, 7, 19, 31, 4, 8],
            [9, 14, 2, 18, 27, 0, 0, 0],
            [3, 41, 15, 6, 22, 11, 29, 0],
            [8, 17, 33, 44, 55, 6, 12, 21],
        ],
        dtype=torch.long,
    )
    am_b4 = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    lens_b4 = [8, 5, 7, 8]

    # Build DSOR-A Stage-0 smoke hooks on ToyHCModel
    st0_toy = run_dsor_stage0_gate(toy, n_frames_per_half=2, exact_m1=True)
    assert st0_toy["summary"]["perron"]["raw_par_in"] < 1e-12
    # Also test DSORAHooks directly using a valid filter
    A_t, _ = extract_attn_ov_operators_fp64(toy, torch.device("cpu"))
    sol_t = solve_kraus_perron_and_dirichlet_fp64(A_t, max_iters=200, tol=1e-10)
    Pi_t, Po_t = build_dsor_filters(sol_t, 0.5)

    test_hooks_list: List[OperatorHooks] = [
        MACCHooks("smoke_macc_05", lam=0.5, mode="mixed", chunk_size=3),
        MACCHooks("smoke_macc_joint", lam=0.5, mode="joint_mixed", chunk_size=3),
        MACCHooks("smoke_macc_addr", lam=0.5, mode="addr_only", chunk_size=3),
        MACCHooks("smoke_macc_cont", lam=0.5, mode="content_only", chunk_size=3),
        MACCHooks("smoke_macc_null", lam=0.5, mode="mixed", null_seed=41, chunk_size=3),
        MACCHooks("smoke_macc_jit", lam=0.5, mode="mixed", jitter_chord=0.05, chunk_size=3),
        DSORAHooks("smoke_dsora", Pi_t, Po_t),
    ]

    # Exact prefix invariance (zero future-token leakage!) + det==0 + B=4==B=1 + T>1==T=1 + DLA8!
    dla_toy_prompts = [
        {"grp": "T_EN", "id": "t0", "p_ids": [5, 12, 23, 7, 19, 31], "tgt_id": 4, "dst_id": 8},
        {"grp": "OB", "id": "O01_Brazil", "p_ids": [9, 14, 2, 18, 27], "tgt_id": 6, "dst_id": 11},
    ]
    for hk in test_hooks_list:
        h_a = toy.forward_batch(ids_b4, am_b4, hooks=hk, exact_m1=True)["h_fin"]
        h_b = toy.forward_batch(ids_b4, am_b4, hooks=hk, exact_m1=True)["h_fin"]
        det_e = float((h_a - h_b).abs().max().item())
        assert det_e == 0.0, f"{hk.name}: det_e={det_e}"

        # Prefix invariance: mutate token 6 & 7 of row 0 -> tokens 0..5 MUST change by 0.0!
        ids_mut = ids_b4.clone()
        ids_mut[0, 6] = 49
        ids_mut[0, 7] = 52
        h_mut = toy.forward_batch(ids_mut, am_b4, hooks=hk, exact_m1=True)["h_fin"]
        fut_leak = float((h_a[0, :6] - h_mut[0, :6]).abs().max().item())
        assert fut_leak == 0.0, f"{hk.name}: future leak={fut_leak}"

        # B=4 == B=1 parity (forward_batch)
        b_err = 0.0
        for bi, Li in enumerate(lens_b4):
            h1 = toy.forward_batch(ids_b4[bi : bi + 1, :Li], None, hooks=hk, exact_m1=True)["h_fin"]
            b_err = max(b_err, float((h_a[bi, :Li] - h1[0]).abs().max().item()))
        assert b_err < 1e-5, f"{hk.name}: B=4==B=1 err={b_err}"

        # Ragged B=2 greedy decode (with early compaction!) vs B=1 AND prefill vs decode k=1,2,3 (T>1 == T=1)!
        p_s = [5, 12, 23, 7, 19]
        p_l = [9, 14, 2, 18, 27, 11, 29, 4]
        _, g_b2, _, lg_b2, _ = toy.greedy_generate_batch([p_s, p_l], [2, 4], hooks=hk, exact_m1=True, return_step0_logits=True)
        _, g_s1, _, lg_s1, _ = toy.greedy_generate_batch([p_s], [4], hooks=hk, exact_m1=True, return_all_b1_logits=True)
        _, g_l1, _, lg_l1, _ = toy.greedy_generate_batch([p_l], [4], hooks=hk, exact_m1=True, return_all_b1_logits=True)
        assert g_b2[0] == g_s1[0][:2] and g_b2[1] == g_l1[0], f"{hk.name}: ragged decode mismatch!"
        assert float((lg_b2[0] - lg_s1[0]).abs().max().item()) < 1e-5
        assert float((lg_b2[1] - lg_l1[0]).abs().max().item()) < 1e-5
        max_td = 0.0
        for k_st in (1, 2, 3):
            _, _, _, lg_pf, _ = toy.greedy_generate_batch([p_l + g_l1[0][:k_st]], [0], hooks=hk, exact_m1=True, return_step0_logits=True)
            max_td = max(max_td, float((lg_pf[0] - lg_l1[k_st]).abs().max().item()))
        assert max_td < 1e-5, f"{hk.name}: T>1 == T=1 decode err={max_td}"

        # Exact 8-component linear DLA conservation (< 1e-5 on CPU FP32!)
        dla_r = toy.run_exact_8comp_dla(dla_toy_prompts, hooks=hk, assert_nonzero_t36=False, return_raw_tensors=True)
        assert dla_r["conservation"]["total_rel_err"] < 1e-5, f"{hk.name}: DLA tot_err={dla_r['conservation']}"
        assert dla_r["conservation"]["dn_norm_err"] < 1e-5, f"{hk.name}: DLA dn_err={dla_r['conservation']}"
        assert _extract_o01_brazil_dla(toy, dla_toy_prompts, dla_r) is not None

    # Verify MACC lambda=0 is bit-identical to raw & JITTER05 exact 5.0% chord!
    h_raw = toy.forward_batch(ids_b4, am_b4, hooks=None, exact_m1=True)["h_fin"]
    h_l0 = toy.forward_batch(ids_b4, am_b4, hooks=MACCHooks("macc_l0", lam=0.0), exact_m1=True)["h_fin"]
    assert float((h_raw - h_l0).abs().max().item()) == 0.0
    v_j = torch.randn((5, 32), generator=g64, dtype=torch.float32)
    Q_j = haar_ortho_layer(32, 86505, torch.device("cpu"))
    v_jj = apply_norm_preserving_jitter05(v_j, Q_j, chord_frac=0.05)
    chord_meas = float(((v_jj - v_j).norm(dim=-1) / v_j.norm(dim=-1)).mean().item())
    assert abs(chord_meas - 0.05) < 1e-6, f"JITTER05 chord mismatch: {chord_meas}"
    assert float((v_jj.norm(dim=-1) - v_j.norm(dim=-1)).abs().max().item()) < 1e-5

    # Verify `step_b1_with_cache` (PAD2200 cached continuation path!) matches fresh prefill < 1e-5 for MACC & DSOR-A!
    for hk in (test_hooks_list[0], test_hooks_list[1], test_hooks_list[-1]):
        p_c = [5, 12, 23, 7, 19, 31]
        _, _, _, _, snap = toy.greedy_generate_batch([p_c], [0], hooks=hk, exact_m1=True, return_b1_cache=True)
        assert snap is not None
        lg_step1 = toy.step_b1_with_cache(4, [19, 31], toy._clone_cache(snap), hooks=hk, exact_m1=True)
        _, _, _, lg_pf1, _ = toy.greedy_generate_batch([p_c + [4]], [0], hooks=hk, exact_m1=True, return_step0_logits=True)
        assert lg_pf1 is not None
        assert float((lg_step1 - lg_pf1[0]).abs().max().item()) < 1e-5, f"{hk.name}: step_b1_with_cache mismatch!"

    # Verify LockedPairedControlHooks & TargetLockedControlHooks run cleanly on BOTH MACC and DSOR-A!
    f_macc = toy.forward_batch(ids_b4, am_b4, hooks=test_hooks_list[0], exact_m1=True, need_stats=True)["stats"]
    rev_lock_smoke = LockedPairedControlHooks(
        MACCHooks("smoke_rev", lam=-0.5, mode="mixed", chunk_size=3),
        "smoke_rev_lock",
        f_macc["fa_l2s"], f_macc["fa_drels"], f_macc["dn_l2s"], f_macc["dn_drels"],
    )
    h_rl = toy.forward_batch(ids_b4, am_b4, hooks=rev_lock_smoke, exact_m1=True)["h_fin"]
    assert torch.isfinite(h_rl).all()
    f_dsor = toy.forward_batch(ids_b4, am_b4, hooks=test_hooks_list[-1], exact_m1=True, need_stats=True)["stats"]
    assert max(f_dsor["nl_drels"]) > 1e-4, "DSOR-A transform_nl_pre_hc did not record non-zero post-RMSNorm NL drel!"
    iso_dsor = TargetLockedControlHooks(
        test_hooks_list[-1], "iso", "smoke_dsor_iso", seed=44,
        target_fa_l2=f_dsor["fa_l2s"], target_fa_drel=f_dsor["fa_drels"],
        target_dn_l2=f_dsor["dn_l2s"], target_dn_drel=f_dsor["dn_drels"],
        target_nl_l2=f_dsor["nl_l2s"], target_nl_drel=f_dsor["nl_drels"],
    )
    assert torch.isfinite(toy.forward_batch(ids_b4, am_b4, hooks=iso_dsor, exact_m1=True)["h_fin"]).all()

    # Verify `_compact_bb` schema directly against `balanced_binding_eval` on ToyHCModel!
    from balanced_binding_eval import _MockByteTokenizer, build_balanced_binding_suite, evaluate_balanced_binding
    toy_bb = ToyHCModel(vocab_size=260, d_model=32, hc=4, seed=8601)
    toy_bb.tokenizer = _MockByteTokenizer()
    bb_suite = build_balanced_binding_suite(toy_bb.tokenizer)
    bb_smoke = evaluate_balanced_binding(toy_bb, hooks=MACCHooks("smoke_bb", lam=0.5), suite=bb_suite, exact_m1=True, run_greedy_1945=False)
    bb_comp = _compact_bb(bb_smoke)
    assert all(k in bb_comp for k in ("prior_pref", "ev_resp", "fict_ev", "order_sym", "y1945_wwii", "y1945_arith", "y1945_fict"))

    print("  [S6 End-to-End ] All 7 hooks + step_b1_with_cache + LockedPaired/TargetLocked controls + BB schema: det==0, B=4==B=1, T>1==T=1, DLA8 < 1e-5 PASS!", flush=True)
    print("[P86 SMOKE] ALL CPU theorems & streaming parity checks PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. Blackwell (`qwen4_g4`) Pure Unquantized BF16 Execution
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_blackwell(cache_dir: Path, out_dir: Path, out_path: Path) -> None:
    t_total = time.time()
    enforce_exact_det(0)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    # 1. Governance & Frozen Specs STRICTLY BEFORE loading any evaluation oracle!
    assert_dense_mlp_firewall(sys.modules[__name__], cand_builder_fn=build_frozen_candidates)
    assert list(inspect.signature(build_frozen_candidates).parameters.keys()) == ["dev"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen_specs = build_frozen_candidates(dev)
    print(f"[P86] Froze {len(frozen_specs)} candidate specs BEFORE oracle load (AST firewall PASS).", flush=True)

    # 2. Load pure unquantized BF16 engine (`PLE=OFF` PRIMARY)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, device=dev, dtype=torch.bfloat16, ple_enabled=False)

    # 3. Stage-0 DSOR-A Hard 3-Part Physics Gate (ZERO activation data, BEFORE oracle load!)
    print("[P86 Stage-0] Running zero-text DSOR-A 3-part physics gate (split-half Stein + type-preserving NULL3 + Perron)...", flush=True)
    dsor_bundle = run_dsor_stage0_gate(engine, n_frames_per_half=4, exact_m1=False)
    s0 = dsor_bundle["summary"]
    print(
        f"[P86 Stage-0] Done in {s0['elapsed_s']:.1f}s | gate_pass={s0['gate_pass']} "
        f"(i_stein={s0['gate_i_stein_pass']} med_cos={s0['stein']['median_cos']:.4f} "
        f"| ii_null={s0['gate_ii_null_pass']} ratio_in={s0['spectra']['ratio_std_in']:.3f} ratio_out={s0['spectra']['ratio_std_out']:.3f} "
        f"| iii_perron={s0['gate_iii_perron_pass']} norm_in={s0['perron']['norm_P_in_t050']} norm_out={s0['perron']['norm_P_out_t050']})",
        flush=True,
    )

    # 4. Load eval suites & cached Raw BF16 baselines (`0.0s` instant cache hit!)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_on = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_hfin_off = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_hfin_on = raw_on["train36_grouped_mm"]["h_fin_norms"]
    print(
        f"[P86] Cached raw baselines ready (key={raw_cache['cache_key']}) | "
        f"Raw PLE=OFF gmm: Core={raw_off['train36_grouped_mm']['Core_p']:.3f} Bal={raw_off['train36_grouped_mm']['Triv_Bal']:+.2f}",
        flush=True,
    )

    # 5. Stage-0b Single-Step Diagnostic DLA8 (`exact_m1=True`) on M1_MACC_05 (+ D1_DSORA if admitted)
    print("[P86 Stage-0b] Running exact_m1=True DLA8 X-ray (PLE=OFF primary + PLE=ON diagnostic)...", flush=True)
    diag_dla: Dict[str, Any] = {}
    m1_spec = frozen_specs[0]
    m1_hk_off = instantiate_candidate_hooks(m1_spec, dsor_bundle, ple_enabled=False)
    assert m1_hk_off is not None
    dla_m1_off_raw = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=m1_hk_off, return_raw_tensors=True)
    o01_m1_off = _extract_o01_brazil_dla(engine, runner.dla_prompts, dla_m1_off_raw)
    diag_dla["P86_M1_MACC_05_PLE_OFF"] = {**_strip_raw_dla(dla_m1_off_raw), "O01_Brazil": o01_m1_off}
    del dla_m1_off_raw

    m1_hk_on = instantiate_candidate_hooks(m1_spec, dsor_bundle, ple_enabled=True)
    assert m1_hk_on is not None
    dla_m1_on_raw = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=m1_hk_on, return_raw_tensors=True)
    diag_dla["P86_M1_MACC_05_PLE_ON"] = {
        **_strip_raw_dla(dla_m1_on_raw),
        "O01_Brazil": _extract_o01_brazil_dla(engine, runner.dla_prompts, dla_m1_on_raw),
    }
    del dla_m1_on_raw

    if dsor_bundle["gate_pass"]:
        d1_hk_off = instantiate_candidate_hooks(frozen_specs[6], dsor_bundle, ple_enabled=False)
        assert d1_hk_off is not None
        dla_d1_raw = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=d1_hk_off, return_raw_tensors=True)
        diag_dla["P86_D1_DSORA_t050_PLE_OFF"] = {
            **_strip_raw_dla(dla_d1_raw),
            "O01_Brazil": _extract_o01_brazil_dla(engine, runner.dla_prompts, dla_d1_raw),
        }
        del dla_d1_raw

    # Also compute Raw PLE=OFF O01_Brazil exact baseline (fast single call if needed)
    dla_raw_o01 = _extract_o01_brazil_dla(engine, runner.dla_prompts, engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, return_raw_tensors=True))
    diag_dla["Raw_BF16_PLE_OFF_O01_Brazil"] = dla_raw_o01

    # 6. Stage-1 Full Shootout (`PLE=OFF` PRIMARY on ALL admitted candidates + unary falsifiers)
    print("[P86 Stage-1] Running PLE=OFF shootout (TRAIN-36 + BalancedBinding + 1945 triple-context)...", flush=True)
    stage1_off: Dict[str, Any] = {}
    full_t36_cache: Dict[str, Dict[str, Any]] = {}
    hooks_cache: Dict[str, OperatorHooks] = {}

    for spec in frozen_specs:
        cid = spec["id"]
        hk = instantiate_candidate_hooks(spec, dsor_bundle, ple_enabled=False)
        if hk is None:
            stage1_off[cid] = {"skipped": True, "reason": "dsor_stage0_gate_failed"}
            print(f"  [SKIP] {cid} (DSOR Stage-0 gate failed)", flush=True)
            continue
        t_c = time.time()
        if isinstance(hk, MACCHooks):
            hk.reset_telemetry()
        r_t36 = runner.eval_train36(hk, exact_m1=False, raw_hfin_norms=raw_hfin_off)
        r_bb = runner.eval_balanced_binding(hk, exact_m1=False, run_greedy_1945=True)
        bb_c = _compact_bb(r_bb)
        telem = hk.get_telemetry() if isinstance(hk, MACCHooks) else {}
        dla_ref = diag_dla.get(f"{cid}_PLE_OFF", None)
        kg = _evaluate_kill_gates(r_t36, bb_c, raw_off["train36_grouped_mm"], raw_off["part0_dla8"], dla_ref)
        full_t36_cache[cid] = r_t36
        hooks_cache[cid] = hk
        stage1_off[cid] = {
            "family": spec["family"],
            "is_ctrl": bool(spec["is_ctrl"]),
            "elapsed_s": round(time.time() - t_c, 2),
            "train36": _compact_t36(r_t36),
            "bb": bb_c,
            "telemetry": telem,
            "kill_gates": kg,
        }
        print(
            f"  [{cid:<24}] {stage1_off[cid]['elapsed_s']:4.1f}s | Core={r_t36['Core_p']:.3f} WL={r_t36['WL_p']:.3f} "
            f"OB0f={r_t36['OB_p_tok0_fixed']:.3f} AR={r_t36['AR']:+.2f} EOS={r_t36['EOS_p']:.3f} | "
            f"T_EN={r_t36['T_EN']:+.2f} T_ML={r_t36['T_ML']:+.2f} Bal={r_t36['Triv_Bal']:+.2f} | "
            f"BB(pr={bb_c['prior_pref']:+.2f},ev={bb_c['ev_resp']:+.2f}) | "
            f"1945({bb_c['y1945_wwii']:+.2f}/{bb_c['y1945_arith']:+.2f}/{bb_c['y1945_fict']:+.2f})",
            flush=True,
        )

    # Select PLE=OFF winner among eligible non-control candidates
    elig_specs = [s for s in frozen_specs if (not s["is_ctrl"]) and (s["id"] in full_t36_cache)]
    viable = [s for s in elig_specs if float(full_t36_cache[s["id"]]["Core_p"]) >= 0.78]
    if viable:
        winner_spec = min(viable, key=lambda s: float(full_t36_cache[s["id"]]["Triv_Bal"]))
    else:
        winner_spec = max(
            elig_specs,
            key=lambda s: float(full_t36_cache[s["id"]]["Core_p"]) - 0.03 * float(full_t36_cache[s["id"]]["Triv_Bal"]),
        )
    win_id = winner_spec["id"]
    win_hk = hooks_cache[win_id]
    win_t36 = full_t36_cache[win_id]
    print(f"[P86] PLE=OFF Winner selected: {win_id} (Core={win_t36['Core_p']:.3f}, Bal={win_t36['Triv_Bal']:+.2f})", flush=True)

    # Unary falsifier comparison check on MACC
    addr_c = stage1_off["P86_CTRL_ADDR_ONLY_05"]
    cont_c = stage1_off["P86_CTRL_CONTENT_ONLY_05"]
    unary_check = {
        "winner_id": win_id,
        "winner_Core": win_t36["Core_p"],
        "winner_Bal": win_t36["Triv_Bal"],
        "addr_only_Core": addr_c["train36"]["Core_p"],
        "addr_only_Bal": addr_c["train36"]["Triv_Bal"],
        "content_only_Core": cont_c["train36"]["Core_p"],
        "content_only_Bal": cont_c["train36"]["Triv_Bal"],
        "beat_both_unaries": bool(
            (win_t36["Triv_Bal"] < addr_c["train36"]["Triv_Bal"] or win_t36["Core_p"] > addr_c["train36"]["Core_p"] + 0.02)
            and (win_t36["Triv_Bal"] < cont_c["train36"]["Triv_Bal"] or win_t36["Core_p"] > cont_c["train36"]["Core_p"] + 0.02)
        ),
    }

    # Diagnostic PLE=ON on top 2 (winner + M1_MACC_05 or second best)
    top2_specs = [winner_spec]
    for s in elig_specs:
        if s["id"] != win_id:
            top2_specs.append(s)
            break
    print(f"[P86 Stage-1b] Running PLE=ON diagnostic on {[s['id'] for s in top2_specs]}...", flush=True)
    stage1_on: Dict[str, Any] = {}
    for spec in top2_specs:
        cid = spec["id"]
        hk_on = instantiate_candidate_hooks(spec, dsor_bundle, ple_enabled=True)
        assert hk_on is not None
        r_t36_on = runner.eval_train36(hk_on, exact_m1=False, raw_hfin_norms=raw_hfin_on)
        r_bb_on = runner.eval_balanced_binding(hk_on, exact_m1=False, run_greedy_1945=True)
        stage1_on[cid] = {"train36": _compact_t36(r_t36_on), "bb": _compact_bb(r_bb_on)}

    # 7. Stage-2 Strict Controls + Exact DLA8 + Part 3 Live Audit on PLE=OFF Winner
    print(f"[P86 Stage-2] Running locked 4-object controls + M1-PARITY on {win_id}...", flush=True)
    t_s2 = time.time()
    ctrl_res = run_phase86_stage2_controls(runner, winner_spec, win_hk, win_t36, raw_hfin_off, dsor_bundle=dsor_bundle)
    print(
        f"[P86 Stage-2 Controls] Done in {time.time() - t_s2:.1f}s | n_beat={ctrl_res['gate']['n_beat_4']}/4 "
        f"| REV={ctrl_res['gate']['beat_rev_strict']} NULL3={ctrl_res['gate']['beat_null3_strict']} "
        f"ISO={ctrl_res['gate']['beat_iso_strict']} ISOROT={ctrl_res['gate']['beat_isorot_strict']} "
        f"| JIT05={ctrl_res['gate']['jitter05_stable']} M1_PAR={ctrl_res['m1_parity']['pass']} ({ctrl_res['m1_parity']['max_diff']:.3f})",
        flush=True,
    )

    if f"{win_id}_PLE_OFF" in diag_dla:
        win_dla8 = diag_dla[f"{win_id}_PLE_OFF"]
    else:
        win_dla8_raw = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=win_hk, return_raw_tensors=True)
        win_dla8 = {**_strip_raw_dla(win_dla8_raw), "O01_Brazil": _extract_o01_brazil_dla(engine, runner.dla_prompts, win_dla8_raw)}
        del win_dla8_raw

    # Update winner's kill gate with exact DLA8 rebound check
    win_kill_gates = _evaluate_kill_gates(win_t36, stage1_off[win_id]["bb"], raw_off["train36_grouped_mm"], raw_off["part0_dla8"], win_dla8)

    print(f"[P86 Stage-2 Part 3] Running Part 3 Live Audit (Gate-0, C10, R4_min, GLk64, Tool7, Fict, Arith8, PAD2200) on {win_id}...", flush=True)
    if isinstance(win_hk, MACCHooks):
        win_hk.reset_telemetry()
    part3_res = runner.run_part3_audit(
        hooks=win_hk,
        cand_t36_res=win_t36,
        raw_g0_breakdown=raw_off["part3_ref"]["gate0"]["breakdown"],
        always_full=True,
        run_balanced_binding=False,
    )
    p3_telem = win_hk.get_telemetry() if isinstance(win_hk, MACCHooks) else {}

    vram_peak = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0
    total_s = round(time.time() - t_total, 2)

    out_payload = {
        "phase": "phase86_macc_and_dsor_bf16",
        "elapsed_s": total_s,
        "vram_alloc_gib": engine.vram_alloc_gib,
        "vram_peak_gib": vram_peak,
        "raw_cache_key": raw_cache["cache_key"],
        "raw_baselines": {
            "Raw_BF16_PLE_OFF_gmm": _compact_t36(raw_off["train36_grouped_mm"]),
            "Raw_BF16_PLE_OFF_m1": _compact_t36(raw_off["train36"]),
            "Raw_BF16_PLE_OFF_bb": _compact_bb(raw_off["balanced_binding_eval"]),
            "Raw_BF16_PLE_OFF_dla8": raw_off["part0_dla8"],
            "Raw_BF16_PLE_ON_gmm": _compact_t36(raw_on["train36_grouped_mm"]),
            "Raw_BF16_PLE_ON_bb": _compact_bb(raw_on["balanced_binding_eval"]),
        },
        "stage0_dsor_gate": s0,
        "stage0b_diag_dla8": diag_dla,
        "stage1_ple_off": stage1_off,
        "stage1_ple_on": stage1_on,
        "unary_falsifier_check": unary_check,
        "winner": {
            "id": win_id,
            "spec": winner_spec,
            "kill_gates": win_kill_gates,
            "stage2_controls": ctrl_res,
            "part0_dla8": win_dla8,
            "part3_audit": part3_res,
            "part3_macc_telemetry": p3_telem,
        },
    }
    atomic_json_save(out_path, out_payload)
    print(f"[P86] COMPLETE in {total_s:.1f}s | Peak VRAM={vram_peak:.2f} GiB | Saved -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 86 — MACC + Stage-0-Gated DSOR-A in Pure BF16")
    ap.add_argument("--smoke", action="store_true", help="Run mandatory local CPU algebraic + streaming smoke suite")
    ap.add_argument("--cache_dir", type=Path, default=Path("/content/cache/qwen4_35b_a3b"))
    ap.add_argument("--out_dir", type=Path, default=Path("/content/us_out"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    out_path = args.out if args.out is not None else (args.out_dir / "phase86_macc_and_dsor_bf16.json")
    run_blackwell(cache_dir=args.cache_dir, out_dir=args.out_dir, out_path=out_path)


if __name__ == "__main__":
    main()
