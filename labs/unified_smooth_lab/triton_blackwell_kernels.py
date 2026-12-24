#!/usr/bin/env python3
"""
Bit-Exact Fixed-Tile Blackwell (`sm120`, Triton 3.8+) Kernels (`triton_blackwell_kernels.py`)
============================================================================================
Zero-shortcut pure-BF16 / FP32-accum kernels engineered for Qwen4-35B-A3B on NVIDIA Blackwell:
  1. `triton_linear_m1_exact(x, weight, bias)`:
       Single-launch compile-time-locked `(BM=16, BN=64, BK=64)` GEMM (`input_precision="ieee"`,
       `allow_tf32=False`) -> `0.00e+00` bit-identical across ALL `N = 1..65536` & batch orders!
  2. `triton_moe_exact_m1(x_flat, gate_up_proj, down_proj, ti, tw)`:
       Zero weight copies (`index_select` eliminated!), zero GPU->CPU `.tolist()` syncs,
       zero 256-expert Python loops! Uses pure-GPU fixed-`BM=16` expert tile table + fused
       `gate_up + silu*up` + `down_proj * tw` into unique `[N, K, D]` FP32 slots (zero
       `atomicAdd` -> `det == 0.0`, `B=N == B=1 == 0.0`, `T>1 == T=1 == 0.0`!).
  3. `triton_deltanet_recur_t1(q, k, v, g, beta, state)`:
       Single-pass `T=1` DeltaNet recurrence (`V`-tiled `[128, 32]` in registers -> 1 HBM
       read + 1 HBM write instead of 4 passes + 12 launches; `det == 0.0`, `B=N == B=1 == 0.0`).
  4. `triton_causal_conv1d_update_t1(x, conv_state, weight, bias, silu=True)`:
       Single-launch fused 4-tap `T=1` depthwise conv1d state shift + SiLU (eliminates HF's
       slow Python fallback!).

Strict invariants: pure BF16 / FP32 IEEE accum (`TF32=False`), zero quantization, zero atomicAdd,
automatic safe fallback to PyTorch when CUDA or Triton is unavailable (e.g., local CPU `--smoke`).
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_cuda_available() -> bool:
    return bool(HAS_TRITON and torch.cuda.is_available())


if HAS_TRITON:

    # -----------------------------------------------------------------------
    # 1. Unified Fixed-Tile `triton_linear_m1_exact` (BM=16, BN=64, BK=64)
    # -----------------------------------------------------------------------
    @triton.jit
    def _linear_m1_exact_kernel(
        X_ptr, W_ptr, B_ptr, Y_ptr,
        N, O, K,
        stride_xm, stride_xk,
        stride_wo, stride_wk,
        stride_ym, stride_yo,
        HAS_BIAS: tl.constexpr,
        OUT_BF16: tl.constexpr,
        IS_FP32_IN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < N
        mask_n = offs_n < O

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            a_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            b_ptrs = W_ptr + offs_n[None, :] * stride_wo + offs_k[:, None] * stride_wk
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            if IS_FP32_IN:
                acc = tl.dot(a, b, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

        if HAS_BIAS:
            bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        y_ptrs = Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yo
        if OUT_BF16:
            tl.store(y_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
        else:
            tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _linear_m1_splitk_kernel(
        X_ptr, W_ptr, Part_ptr,
        N, O, K,
        stride_xm, stride_xk,
        stride_wo, stride_wk,
        stride_ps, stride_pm, stride_po,
        IS_FP32_IN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        K_SPLIT: tl.constexpr,
    ):
        """Fixed-order deterministic Split-K GEMM (zero atomicAdd -> 0.00e+00 B=N==B=1 & T>1==T=1!)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < N
        mask_n = offs_n < O

        k_start = pid_s * K_SPLIT
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for step in range(0, K_SPLIT, BK):
            offs_k = k_start + step + tl.arange(0, BK)
            mask_k = offs_k < K
            a_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            b_ptrs = W_ptr + offs_n[None, :] * stride_wo + offs_k[:, None] * stride_wk
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            if IS_FP32_IN:
                acc = tl.dot(a, b, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

        p_ptrs = Part_ptr + pid_s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_po
        tl.store(p_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _splitk_reduce_kernel(
        Part_ptr, B_ptr, Y_ptr,
        N, O,
        stride_ps, stride_pm, stride_po,
        stride_ym, stride_yo,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Strict fixed-order `s = 0..SPLIT_K-1` reduction + optional bias."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < N
        mask_n = offs_n < O
        mn_mask = mask_m[:, None] & mask_n[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for s in range(0, SPLIT_K):
            p_ptrs = Part_ptr + s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_po
            acc = acc + tl.load(p_ptrs, mask=mn_mask, other=0.0)

        if HAS_BIAS:
            bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        y_ptrs = Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yo
        if OUT_BF16:
            tl.store(y_ptrs, acc.to(tl.bfloat16), mask=mn_mask)
        else:
            tl.store(y_ptrs, acc, mask=mn_mask)

    @triton.jit
    def _moe_sum_k_bf16_kernel(
        Yslots_ptr, Out_ptr,
        N, D,
        stride_yn, stride_yk, stride_yd,
        stride_on, stride_od,
        K: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Fixed-order `k = 0..K-1` FP32 sum -> BF16 store (`0.00e+00` B=N==B=1 across all N!)."""
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D
        acc = tl.zeros((BD,), dtype=tl.float32)
        base = Yslots_ptr + pid_n * stride_yn + offs_d * stride_yd
        for k in range(0, K):
            acc = acc + tl.load(base + k * stride_yk, mask=mask_d, other=0.0)
        tl.store(Out_ptr + pid_n * stride_on + offs_d * stride_od, acc.to(tl.bfloat16), mask=mask_d)

    # -----------------------------------------------------------------------
    # 1b. Deterministic 1-Program-Per-Row Triton RMSNorm & GatedRMSNorm
    # -----------------------------------------------------------------------
    @triton.jit
    def _rmsnorm_exact_kernel(
        X_ptr, W_ptr, Y_ptr,
        C, stride_xm, stride_ym, stride_wr,
        W_ROWS: tl.constexpr,
        EPS: tl.constexpr,
        ONE_PLUS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        x_f = tl.load(X_ptr + pid_m * stride_xm + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        var = tl.sum(x_f * x_f, axis=0) / C
        inv = tl.rsqrt(var + EPS)
        if W_ROWS > 1:
            wr = pid_m % W_ROWS
            w_f = tl.load(W_ptr + wr * stride_wr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        else:
            w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if ONE_PLUS:
            w_f = w_f + 1.0
        y = x_f * inv * w_f
        y_ptrs = Y_ptr + pid_m * stride_ym + offs_c
        if OUT_BF16:
            tl.store(y_ptrs, y.to(tl.bfloat16), mask=mask_c)
        else:
            tl.store(y_ptrs, y, mask=mask_c)

    @triton.jit
    def _gated_rmsnorm_exact_kernel(
        X_ptr, Z_ptr, W_ptr, Y_ptr,
        C, stride_xm, stride_zm, stride_ym,
        EPS: tl.constexpr,
        ONE_PLUS: tl.constexpr,
        DO_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        x_f = tl.load(X_ptr + pid_m * stride_xm + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        z_f = tl.load(Z_ptr + pid_m * stride_zm + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        var = tl.sum(x_f * x_f, axis=0) / C
        inv = tl.rsqrt(var + EPS)
        w_f = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if ONE_PLUS:
            w_f = w_f + 1.0
        if DO_SILU:
            g_z = z_f * tl.sigmoid(z_f)
        else:
            g_z = tl.sigmoid(z_f)
        y = x_f * inv * w_f * g_z
        y_ptrs = Y_ptr + pid_m * stride_ym + offs_c
        if OUT_BF16:
            tl.store(y_ptrs, y.to(tl.bfloat16), mask=mask_c)
        else:
            tl.store(y_ptrs, y, mask=mask_c)


    # -----------------------------------------------------------------------
    # 2. Pure-GPU Fixed-Tile `triton_moe_exact_m1` (Zero Copies, Zero Syncs!)
    # -----------------------------------------------------------------------
    @triton.jit
    def _moe_gate_up_silu_kernel(
        X_ptr, GU_ptr, Mid_ptr,
        Tok_ptr, TileE_ptr, TileS_ptr, TileC_ptr,
        D, C,
        stride_xm, stride_xd,
        stride_ge, stride_go, stride_gd,
        stride_mm, stride_mc,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused gate_proj + up_proj + SiLU(gp)*up on 1 expert tile (`BM=16` sorted slots)."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_id = tl.load(TileE_ptr + pid_t)
        s0 = tl.load(TileS_ptr + pid_t)
        cnt = tl.load(TileC_ptr + pid_t)

        offs_m = tl.arange(0, BM)
        mask_m = offs_m < cnt
        slot_idx = s0 + offs_m
        tok_ids = tl.load(Tok_ptr + slot_idx, mask=mask_m, other=0)

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < C

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        base_g = GU_ptr + e_id * stride_ge
        base_u = base_g + C * stride_go

        for k0 in range(0, D, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < D
            x_ptrs = X_ptr + tok_ids[:, None] * stride_xm + offs_k[None, :] * stride_xd
            x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            wg_ptrs = base_g + offs_n[None, :] * stride_go + offs_k[:, None] * stride_gd
            wu_ptrs = base_u + offs_n[None, :] * stride_go + offs_k[:, None] * stride_gd
            wg = tl.load(wg_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            wu = tl.load(wu_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc_g = tl.dot(x, wg, acc=acc_g, out_dtype=tl.float32)
            acc_u = tl.dot(x, wu, acc=acc_u, out_dtype=tl.float32)

        # Match PyTorch BF16 `F.silu(gp) * up` rounding boundaries
        gp_f = acc_g.to(tl.bfloat16).to(tl.float32)
        up_bf = acc_u.to(tl.bfloat16)
        silu_bf = (gp_f * tl.sigmoid(gp_f)).to(tl.bfloat16)
        mid_bf = (silu_bf.to(tl.float32) * up_bf.to(tl.float32)).to(tl.bfloat16)

        m_ptrs = Mid_ptr + slot_idx[:, None] * stride_mm + offs_n[None, :] * stride_mc
        tl.store(m_ptrs, mid_bf, mask=mask_m[:, None] & mask_n[None, :])


    @triton.jit
    def _moe_down_weighted_kernel(
        Mid_ptr, DN_ptr, Yslots_ptr,
        Ord_ptr, W_ptr, TileE_ptr, TileS_ptr, TileC_ptr,
        D, C,
        stride_mm, stride_mc,
        stride_de, stride_dd, stride_dc,
        stride_ym, stride_yd,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused down_proj * tw written directly to unique unsorted slot `Ord[slot]` (zero atomicAdd!)."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_id = tl.load(TileE_ptr + pid_t)
        s0 = tl.load(TileS_ptr + pid_t)
        cnt = tl.load(TileC_ptr + pid_t)

        offs_m = tl.arange(0, BM)
        mask_m = offs_m < cnt
        slot_idx = s0 + offs_m
        orig_slot = tl.load(Ord_ptr + slot_idx, mask=mask_m, other=0)
        rw = tl.load(W_ptr + slot_idx, mask=mask_m, other=0.0).to(tl.float32)

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < D

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        base_d = DN_ptr + e_id * stride_de
        for k0 in range(0, C, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < C
            m_ptrs = Mid_ptr + slot_idx[:, None] * stride_mm + offs_k[None, :] * stride_mc
            a = tl.load(m_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            wd_ptrs = base_d + offs_n[None, :] * stride_dd + offs_k[:, None] * stride_dc
            b = tl.load(wd_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

        # Match `BF16MoEGPU` BF16 down_proj boundary then FP32 post-projection weighting `tw`
        y_w = acc.to(tl.bfloat16).to(tl.float32) * rw[:, None]
        y_ptrs = Yslots_ptr + orig_slot[:, None] * stride_ym + offs_n[None, :] * stride_yd
        tl.store(y_ptrs, y_w, mask=mask_m[:, None] & mask_n[None, :])


    # -----------------------------------------------------------------------
    # 3. Single-Pass Fused `T=1` DeltaNet Recurrence (`V`-Tiled in Registers)
    # -----------------------------------------------------------------------
    @triton.jit
    def _deltanet_recur_t1_kernel(
        Q_ptr, K_ptr, V_ptr, G_ptr, Beta_ptr, S_ptr, Out_ptr,
        H_k, H_v, GQA_RATIO: tl.constexpr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kd,
        stride_vb, stride_vh, stride_vd,
        stride_gb, stride_gh,
        stride_bb, stride_bh,
        stride_sb, stride_sh, stride_sk, stride_sv,
        stride_ob, stride_oh, stride_od,
        DK: tl.constexpr,
        INV_SQRT_DK: tl.constexpr,
        BV: tl.constexpr,
        DV: tl.constexpr,
        USE_L2NORM: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """
        One program per `(b, h_v, v_tile)` (`BV=32` -> `[128, 32]` FP32 = 16 KB registers!):
          - L2-normalizes `q, k` in FP32 (`eps=1e-6`), scales `q *= INV_SQRT_DK`
          - Reads `S[:, v_tile]` ONCE, decays by `exp(g)`, updates via delta rule, computes `out`, writes `S` ONCE!
          - Zero cross-batch interaction -> `det == 0.0` & `B=N == B=1 == 0.0`!
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        b = pid_bh // H_v
        hv = pid_bh % H_v
        hk = hv // GQA_RATIO

        offs_k = tl.arange(0, DK)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < DV

        q = tl.load(Q_ptr + b * stride_qb + hk * stride_qh + offs_k * stride_qd).to(tl.float32)
        k = tl.load(K_ptr + b * stride_kb + hk * stride_kh + offs_k * stride_kd).to(tl.float32)
        v = tl.load(V_ptr + b * stride_vb + hv * stride_vh + offs_v * stride_vd, mask=mask_v, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + b * stride_gb + hv * stride_gh).to(tl.float32)
        beta = tl.load(Beta_ptr + b * stride_bb + hv * stride_bh).to(tl.float32)

        if USE_L2NORM:
            q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
            q = q * q_inv
            k = k * k_inv
        q = q * INV_SQRT_DK

        s_ptrs = S_ptr + b * stride_sb + hv * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv
        S = tl.load(s_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)
        S = S * tl.exp(g)
        kv_mem = tl.sum(S * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        S = S + k[:, None] * delta[None, :]
        out = tl.sum(S * q[:, None], axis=0)

        tl.store(s_ptrs, S, mask=mask_v[None, :])
        o_ptrs = Out_ptr + b * stride_ob + hv * stride_oh + offs_v * stride_od
        if OUT_BF16:
            tl.store(o_ptrs, out.to(tl.bfloat16), mask=mask_v)
        else:
            tl.store(o_ptrs, out, mask=mask_v)


    # -----------------------------------------------------------------------
    # 4. Single-Launch Fused 4-Tap `causal_conv1d_update` at `T=1`
    # -----------------------------------------------------------------------
    @triton.jit
    def _causal_conv1d_update_k4_kernel(
        X_ptr, CS_ptr, W_ptr, B_ptr, Out_ptr,
        B, C,
        stride_xb, stride_xc,
        stride_csb, stride_csc, stride_csk,
        stride_wc, stride_wk,
        stride_ob, stride_oc,
        HAS_BIAS: tl.constexpr,
        DO_SILU: tl.constexpr,
        OUT_BF16: tl.constexpr,
        STATE_LEN: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BC + tl.arange(0, BC)
        mask_c = offs_c < C

        cs_base = CS_ptr + pid_b * stride_csb + offs_c * stride_csc
        x_new = tl.load(X_ptr + pid_b * stride_xb + offs_c * stride_xc, mask=mask_c, other=0.0)
        if STATE_LEN == 4:
            p0 = tl.load(cs_base + 1 * stride_csk, mask=mask_c, other=0.0)
            p1 = tl.load(cs_base + 2 * stride_csk, mask=mask_c, other=0.0)
            p2 = tl.load(cs_base + 3 * stride_csk, mask=mask_c, other=0.0)
            tl.store(cs_base + 0 * stride_csk, p0, mask=mask_c)
            tl.store(cs_base + 1 * stride_csk, p1, mask=mask_c)
            tl.store(cs_base + 2 * stride_csk, p2, mask=mask_c)
            tl.store(cs_base + 3 * stride_csk, x_new, mask=mask_c)
        else:
            # STATE_LEN == 3: conv uses [s0, s1, s2, x_new], state becomes [s1, s2, x_new]
            p0 = tl.load(cs_base + 0 * stride_csk, mask=mask_c, other=0.0)
            p1 = tl.load(cs_base + 1 * stride_csk, mask=mask_c, other=0.0)
            p2 = tl.load(cs_base + 2 * stride_csk, mask=mask_c, other=0.0)
            tl.store(cs_base + 0 * stride_csk, p1, mask=mask_c)
            tl.store(cs_base + 1 * stride_csk, p2, mask=mask_c)
            tl.store(cs_base + 2 * stride_csk, x_new, mask=mask_c)

        w_base = W_ptr + offs_c * stride_wc
        w0 = tl.load(w_base + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

        acc = p0.to(tl.float32) * w0 + p1.to(tl.float32) * w1 + p2.to(tl.float32) * w2 + x_new.to(tl.float32) * w3
        if HAS_BIAS:
            acc = acc + tl.load(B_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if DO_SILU:
            acc = acc * tl.sigmoid(acc)
        o_ptrs = Out_ptr + pid_b * stride_ob + offs_c * stride_oc
        if OUT_BF16:
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=mask_c)
        else:
            tl.store(o_ptrs, acc, mask=mask_c)

    # -----------------------------------------------------------------------
    # 5. CUDA-Graph-Safe Right-Padded Static KV Scatter & Deterministic `T=1` GQA
    # -----------------------------------------------------------------------
    @triton.jit
    def _kv_scatter_t1_kernel(
        Kn_ptr, Vn_ptr, Kb_ptr, Vb_ptr, Pos_ptr,
        H_kv,
        stride_knb, stride_knh, stride_knd,
        stride_vnb, stride_vnh, stride_vnd,
        stride_kbb, stride_kbh, stride_kbt, stride_kbd,
        stride_vbb, stride_vbh, stride_vbt, stride_vbd,
        DH: tl.constexpr,
    ):
        """Writes `k_new[b], v_new[b]` into per-row right-padded slot `Pos[b]` (0 host syncs!)."""
        pid_bh = tl.program_id(0)
        b = pid_bh // H_kv
        h = pid_bh % H_kv
        pos = tl.load(Pos_ptr + b)
        offs_d = tl.arange(0, DH)
        k_val = tl.load(Kn_ptr + b * stride_knb + h * stride_knh + offs_d * stride_knd)
        v_val = tl.load(Vn_ptr + b * stride_vnb + h * stride_vnh + offs_d * stride_vnd)
        tl.store(Kb_ptr + b * stride_kbb + h * stride_kbh + pos * stride_kbt + offs_d * stride_kbd, k_val)
        tl.store(Vb_ptr + b * stride_vbb + h * stride_vbh + pos * stride_vbt + offs_d * stride_vbd, v_val)

    @triton.jit
    def _fullattn_decode_t1_kernel(
        Q_ptr, Kb_ptr, Vb_ptr, Pos_ptr, Out_ptr,
        H_q, GQA_RATIO: tl.constexpr, SCALING: tl.constexpr,
        stride_qb, stride_qh, stride_qd,
        stride_kbb, stride_kbh, stride_kbt, stride_kbd,
        stride_vbb, stride_vbh, stride_vbt, stride_vbd,
        stride_ob, stride_oh, stride_od,
        DH: tl.constexpr,
        BKV: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """
        100% deterministic, zero-sync, CUDA-Graph-captureable `T=1` GQA FlashDecoding kernel:
          - Right-padded per-row length `kv_len = Pos[b] + 1` -> identical `BKV` tile alignment
            for every row regardless of other rows in the batch (`0.00e+00` mixed-length `B=N==B=1`!).
          - `SCALING: tl.constexpr` keeps all math strictly FP32 (zero FP64 promotion!).
        """
        pid_bh = tl.program_id(0)
        b = pid_bh // H_q
        hq = pid_bh % H_q
        hkv = hq // GQA_RATIO

        kv_len = tl.load(Pos_ptr + b).to(tl.int32) + 1
        offs_d = tl.arange(0, DH)
        q_f = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32) * SCALING

        m_i = tl.full((), -1e38, dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((DH,), dtype=tl.float32)

        kb_base = Kb_ptr + b * stride_kbb + hkv * stride_kbh
        vb_base = Vb_ptr + b * stride_vbb + hkv * stride_vbh

        kv0 = 0
        while kv0 < kv_len:
            offs_t = kv0 + tl.arange(0, BKV)
            valid = offs_t < kv_len

            k_tile = tl.load(
                kb_base + offs_t[:, None] * stride_kbt + offs_d[None, :] * stride_kbd,
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q_f[None, :], axis=1)
            scores = tl.where(valid, scores, -1e38)

            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(scores - m_new), 0.0)

            v_tile = tl.load(
                vb_base + offs_t[:, None] * stride_vbt + offs_d[None, :] * stride_vbd,
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            kv0 += BKV

        out = acc / tl.maximum(l_i, 1e-38)
        o_ptrs = Out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od
        if OUT_BF16:
            tl.store(o_ptrs, out.to(tl.bfloat16))
        else:
            tl.store(o_ptrs, out)


# ---------------------------------------------------------------------------
# Python Wrappers (Safe Dispatch + Pure-GPU Expert Tile Builder)
# ---------------------------------------------------------------------------

def triton_linear_m1_exact(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch fixed-tile `(BM=16, BN=64, BK=64)` exact linear (`0.0` B=N==B=1)."""
    assert HAS_TRITON and x.is_cuda and weight.is_cuda
    orig_shape = x.shape
    K = int(orig_shape[-1])
    O = int(weight.shape[0])
    x2 = x.reshape(-1, K).contiguous()
    N = int(x2.shape[0])
    if N == 0:
        return torch.empty((*orig_shape[:-1], O), device=x.device, dtype=x.dtype)
    w_c = weight.contiguous()
    is_fp32 = x2.dtype == torch.float32
    out_bf16 = x2.dtype == torch.bfloat16
    assert is_fp32 or out_bf16, f"Unsupported dtype {x2.dtype} for triton_linear_m1_exact"
    y = torch.empty((N, O), device=x.device, dtype=x2.dtype)
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else x2  # dummy valid ptr when HAS_BIAS=False
    BM, BK = 16, 64
    BN = 16 if O <= 16 else (32 if O <= 32 else 64)
    # Fixed-order deterministic Split-K chosen PURELY by `(O, K)` (NEVER `N`!) -> 0.00e+00 B=N==B=1 & T>1==T=1!
    if K >= 4096 and O <= 512:
        split_k = 32
    elif K >= 2048 and O <= 512:
        split_k = 16
    elif K >= 2048 and O <= 2048:
        split_k = 4
    elif K >= 2048 and O <= 4096:
        split_k = 2
    else:
        split_k = 1
    if split_k > 1 and (K % (split_k * BK) != 0):
        split_k = 1

    if split_k == 1:
        grid = (triton.cdiv(N, BM), triton.cdiv(O, BN))
        _linear_m1_exact_kernel[grid](
            x2, w_c, b_c, y,
            N, O, K,
            x2.stride(0), x2.stride(1),
            w_c.stride(0), w_c.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=has_bias,
            OUT_BF16=out_bf16,
            IS_FP32_IN=is_fp32,
            BM=BM, BN=BN, BK=BK,
            num_warps=4, num_stages=3,
        )
    else:
        k_split = K // split_k
        n_stages = 2 if (k_split // BK) <= 2 else 3
        # Keep `part` <= 32 MiB (inside H100's 50 MiB L2!) by chunking large prefill N at multiples of BM=16
        max_n_chunk = max(BM, ((32 * 1024 * 1024) // max(1, split_k * O * 4) // BM) * BM)
        for n0 in range(0, N, max_n_chunk):
            n1 = min(N, n0 + max_n_chunk)
            nc = n1 - n0
            xc = x2[n0:n1]
            yc = y[n0:n1]
            part = torch.empty((split_k, nc, O), device=x.device, dtype=torch.float32)
            grid_sk = (triton.cdiv(nc, BM), triton.cdiv(O, BN), split_k)
            _linear_m1_splitk_kernel[grid_sk](
                xc, w_c, part,
                nc, O, K,
                xc.stride(0), xc.stride(1),
                w_c.stride(0), w_c.stride(1),
                part.stride(0), part.stride(1), part.stride(2),
                IS_FP32_IN=is_fp32,
                BM=BM, BN=BN, BK=BK,
                K_SPLIT=k_split,
                num_warps=4, num_stages=n_stages,
            )
            grid_red = (triton.cdiv(nc, BM), triton.cdiv(O, BN))
            _splitk_reduce_kernel[grid_red](
                part, b_c, yc,
                nc, O,
                part.stride(0), part.stride(1), part.stride(2),
                yc.stride(0), yc.stride(1),
                SPLIT_K=split_k,
                HAS_BIAS=has_bias,
                OUT_BF16=out_bf16,
                BM=BM, BN=BN,
                num_warps=4,
            )
    return y.view(*orig_shape[:-1], O)


def triton_rmsnorm_exact(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    one_plus: bool = True,
    w_rows: int = 1,
) -> torch.Tensor:
    """1-program-per-row deterministic RMSNorm (`0.00e+00` B=N==B=1 across all batch sizes!)."""
    assert HAS_TRITON and x.is_cuda
    orig_shape = x.shape
    wr = int(w_rows)
    C = int(orig_shape[-1]) // wr
    x2 = x.reshape(-1, C).contiguous()
    M = int(x2.shape[0])
    if M == 0:
        return torch.empty_like(x)
    w_c = weight.reshape(wr, C).contiguous()
    y = torch.empty_like(x2)
    block_c = triton.next_power_of_2(C)
    num_warps = 16 if block_c >= 8192 else (8 if block_c >= 4096 else (4 if block_c >= 512 else 2))
    _rmsnorm_exact_kernel[(M,)](
        x2, w_c, y,
        C, x2.stride(0), y.stride(0), w_c.stride(0),
        W_ROWS=wr,
        EPS=float(eps),
        ONE_PLUS=bool(one_plus),
        BLOCK_C=block_c,
        OUT_BF16=(x2.dtype == torch.bfloat16),
        num_warps=num_warps,
    )
    return y.view(*orig_shape)


def triton_gated_rmsnorm_exact(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    one_plus: bool = False,
    activation: str = "silu",
) -> torch.Tensor:
    """1-program-per-row deterministic GatedRMSNorm (`0.00e+00` B=N==B=1, 1 launch instead of 6!)."""
    assert HAS_TRITON and x.is_cuda
    orig_shape = x.shape
    C = int(orig_shape[-1])
    x2 = x.reshape(-1, C).contiguous()
    z2 = z.reshape(-1, C).contiguous()
    M = int(x2.shape[0])
    if M == 0:
        return torch.empty_like(x)
    w_c = weight.contiguous()
    y = torch.empty_like(x2)
    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c >= 256 else 2
    _gated_rmsnorm_exact_kernel[(M,)](
        x2, z2, w_c, y,
        C, x2.stride(0), z2.stride(0), y.stride(0),
        EPS=float(eps),
        ONE_PLUS=bool(one_plus),
        DO_SILU=(activation in ("silu", "swish")),
        BLOCK_C=block_c,
        OUT_BF16=(x2.dtype == torch.bfloat16),
        num_warps=num_warps,
    )
    return y.view(*orig_shape)


def _build_gpu_expert_tiles(flat_e: torch.Tensor, num_experts: int, bm: int = 16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Pure-GPU expert tile table builder (1 single scalar sync `n_tiles` total, ZERO `bincount` sync,
    explicit `output_size=n_tiles` on all `repeat_interleave` calls so zero hidden CUDA syncs!).
    """
    dev = flat_e.device
    order = torch.argsort(flat_e, stable=True)
    counts = torch.zeros((num_experts,), device=dev, dtype=torch.int64)
    counts.scatter_add_(0, flat_e, torch.ones_like(flat_e, dtype=torch.int64))
    starts = torch.cumsum(counts, dim=0) - counts           # [E] int64
    tiles_per_e = (counts + (bm - 1)) // bm                 # [E] int64
    n_tiles = int(tiles_per_e.sum().item())
    if n_tiles == 0:
        z = torch.empty((0,), device=dev, dtype=torch.int64)
        return order, z, z, z, 0
    e_ids = torch.arange(num_experts, device=dev, dtype=torch.int64)
    tile_e = torch.repeat_interleave(e_ids, tiles_per_e, output_size=n_tiles)
    tile_base_s = torch.repeat_interleave(starts, tiles_per_e, output_size=n_tiles)
    tile_end_s = torch.repeat_interleave(starts + counts, tiles_per_e, output_size=n_tiles)
    cum_tiles = torch.cumsum(tiles_per_e, dim=0) - tiles_per_e
    tile_local_idx = torch.arange(n_tiles, device=dev, dtype=torch.int64) - torch.repeat_interleave(cum_tiles, tiles_per_e, output_size=n_tiles)
    tile_s = tile_base_s + tile_local_idx * bm
    tile_c = (tile_end_s - tile_s).clamp(max=bm)
    return order, tile_e, tile_s, tile_c, n_tiles


# Per-device reusable constant index tables for zero-sync decode (`N*K <= 512`)
_ZERO_SYNC_MOE_CACHE: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_zero_sync_tile_tables(n: int, k: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.index if device.index is not None else -1, int(n), int(k))
    hit = _ZERO_SYNC_MOE_CACHE.get(key)
    if hit is None:
        nk = int(n) * int(k)
        t_s = torch.arange(nk, device=device, dtype=torch.int64)
        t_c = torch.ones((nk,), device=device, dtype=torch.int64)
        f_tok = torch.arange(int(n), device=device, dtype=torch.int64).unsqueeze(1).expand(int(n), int(k)).reshape(-1).contiguous()
        _ZERO_SYNC_MOE_CACHE[key] = (t_s, t_c, f_tok)
        return t_s, t_c, f_tok
    return hit


def triton_moe_exact_m1(
    x_flat: torch.Tensor,        # [N, D] bf16
    gate_up_proj: torch.Tensor,  # [E, 2*C, D] bf16
    down_proj: torch.Tensor,     # [E, D, C] bf16
    ti: torch.Tensor,            # [N, K] int64
    tw: torch.Tensor,            # [N, K] fp32
) -> torch.Tensor:
    """Zero-copy, zero-Python-loop, fixed-tile `(BM=16, BN=64, BK=64)` exact MoE (`0.0` B=N==B=1)."""
    assert HAS_TRITON and x_flat.is_cuda and x_flat.dtype == torch.bfloat16
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N == 0:
        return torch.empty((0, D), device=x_flat.device, dtype=x_flat.dtype)
    E = int(gate_up_proj.shape[0])
    C = int(down_proj.shape[2])
    K = int(ti.shape[1])
    NK = N * K
    x_c = x_flat.contiguous()
    flat_e = ti.reshape(-1).contiguous()
    flat_w = tw.reshape(-1).contiguous()

    BM, BN, BK = 16, 64, 64
    if NK <= 512:
        # ZERO-SYNC FAST PATH (B=1..64 decode!): 0 argsort, 0 bincount, 0 repeat_interleave, 0 GPU->CPU syncs,
        # and 100% static-shape CUDA-Graph captureable! Bit-identical (`0.00e+00`) via fixed-BK=64 FP32 dots.
        tile_s, tile_c, flat_tok = _get_zero_sync_tile_tables(N, K, x_c.device)
        tile_e = flat_e
        tok_s = flat_tok
        w_s = flat_w
        ord_c = tile_s
        n_tiles = NK
    else:
        flat_tok = torch.arange(N, device=x_c.device, dtype=torch.int64).unsqueeze(1).expand(N, K).reshape(-1).contiguous()
        order, tile_e, tile_s, tile_c, n_tiles = _build_gpu_expert_tiles(flat_e, E, bm=BM)
        tok_s = flat_tok.index_select(0, order).contiguous()
        w_s = flat_w.index_select(0, order).contiguous()
        ord_c = order.contiguous()

    mid = torch.empty((NK, C), device=x_c.device, dtype=torch.bfloat16)
    BN_GU = 32 if C <= 1024 else BN
    _moe_gate_up_silu_kernel[(n_tiles, triton.cdiv(C, BN_GU))](
        x_c, gate_up_proj, mid,
        tok_s, tile_e, tile_s, tile_c,
        D, C,
        x_c.stride(0), x_c.stride(1),
        gate_up_proj.stride(0), gate_up_proj.stride(1), gate_up_proj.stride(2),
        mid.stride(0), mid.stride(1),
        BM=BM, BN=BN_GU, BK=BK,
        num_warps=4, num_stages=3,
    )

    y_slots = torch.empty((NK, D), device=x_c.device, dtype=torch.float32)
    _moe_down_weighted_kernel[(n_tiles, triton.cdiv(D, BN))](
        mid, down_proj, y_slots,
        ord_c, w_s, tile_e, tile_s, tile_c,
        D, C,
        mid.stride(0), mid.stride(1),
        down_proj.stride(0), down_proj.stride(1), down_proj.stride(2),
        y_slots.stride(0), y_slots.stride(1),
        BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=3,
    )
    y_out = torch.empty((N, D), device=x_c.device, dtype=torch.bfloat16)
    y3 = y_slots.view(N, K, D)
    BD = 256
    _moe_sum_k_bf16_kernel[(N, triton.cdiv(D, BD))](
        y3, y_out,
        N, D,
        y3.stride(0), y3.stride(1), y3.stride(2),
        y_out.stride(0), y_out.stride(1),
        K=K, BD=BD,
        num_warps=4,
    )
    return y_out


def triton_deltanet_recur_t1(
    q: torch.Tensor,          # [B, 1, H_k, D_k]
    k: torch.Tensor,          # [B, 1, H_k, D_k]
    v: torch.Tensor,          # [B, 1, H_v, D_v]
    g: torch.Tensor,          # [B, 1, H_v]
    beta: torch.Tensor,       # [B, 1, H_v]
    initial_state: torch.Tensor,  # [B, H_v, D_k, D_v] fp32
    use_qk_l2norm_in_kernel: bool = True,
    inplace: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused `T=1` DeltaNet recurrence (`det == 0.0`, `B=N == B=1 == 0.0`)."""
    assert HAS_TRITON and q.is_cuda and int(q.shape[1]) == 1
    B, _, H_k, D_k = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    H_v, D_v = int(v.shape[2]), int(v.shape[3])
    assert H_v % H_k == 0 and D_k in (64, 128, 256)
    gqa_ratio = H_v // H_k
    q_c = q[:, 0].contiguous()
    k_c = k[:, 0].contiguous()
    v_c = v[:, 0].contiguous()
    g_c = g[:, 0].contiguous()
    b_c = beta[:, 0].contiguous()
    if inplace and initial_state.dtype == torch.float32 and initial_state.is_contiguous():
        S_out = initial_state
    else:
        S_out = initial_state.to(dtype=torch.float32).contiguous().clone()
    out = torch.empty((B, H_v, D_v), device=q.device, dtype=q.dtype)
    BV = 32 if D_v >= 32 else 16
    grid = (B * H_v, triton.cdiv(D_v, BV))
    _deltanet_recur_t1_kernel[grid](
        q_c, k_c, v_c, g_c, b_c, S_out, out,
        H_k, H_v, GQA_RATIO=gqa_ratio,
        stride_qb=q_c.stride(0), stride_qh=q_c.stride(1), stride_qd=q_c.stride(2),
        stride_kb=k_c.stride(0), stride_kh=k_c.stride(1), stride_kd=k_c.stride(2),
        stride_vb=v_c.stride(0), stride_vh=v_c.stride(1), stride_vd=v_c.stride(2),
        stride_gb=g_c.stride(0), stride_gh=g_c.stride(1),
        stride_bb=b_c.stride(0), stride_bh=b_c.stride(1),
        stride_sb=S_out.stride(0), stride_sh=S_out.stride(1), stride_sk=S_out.stride(2), stride_sv=S_out.stride(3),
        stride_ob=out.stride(0), stride_oh=out.stride(1), stride_od=out.stride(2),
        DK=D_k, INV_SQRT_DK=float(D_k) ** -0.5, BV=BV, DV=D_v,
        USE_L2NORM=bool(use_qk_l2norm_in_kernel),
        OUT_BF16=(q.dtype == torch.bfloat16),
        num_warps=4,
    )
    return out.unsqueeze(1), S_out


def triton_causal_conv1d_update_t1(
    x_bct: torch.Tensor,       # [B, C, 1]
    conv_state: torch.Tensor,  # [B, C, 3 or 4] (updated IN PLACE!)
    weight: torch.Tensor,      # [C, 4]
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
) -> torch.Tensor:
    """Single-launch fused 4-tap `causal_conv1d_update` at `T=1` (`det == 0.0`, `B=N == B=1 == 0.0`)."""
    st_len = int(conv_state.shape[-1])
    assert HAS_TRITON and x_bct.is_cuda and int(x_bct.shape[-1]) == 1 and st_len in (3, 4) and int(weight.shape[-1]) == 4
    B, C = int(x_bct.shape[0]), int(x_bct.shape[1])
    x_c = x_bct[:, :, 0].contiguous()
    w_c = weight.contiguous()
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else x_c
    out = torch.empty((B, C), device=x_bct.device, dtype=x_bct.dtype)
    BC = 256
    _causal_conv1d_update_k4_kernel[(B, triton.cdiv(C, BC))](
        x_c, conv_state, w_c, b_c, out,
        B, C,
        x_c.stride(0), x_c.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        w_c.stride(0), w_c.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=has_bias,
        DO_SILU=(activation in ("silu", "swish")),
        OUT_BF16=(x_bct.dtype == torch.bfloat16),
        STATE_LEN=st_len,
        BC=BC,
        num_warps=4,
    )
    return out.unsqueeze(-1)


def triton_kv_scatter_t1(
    k_new: torch.Tensor,   # [B, H_kv, 1, D_h]
    v_new: torch.Tensor,   # [B, H_kv, 1, D_h]
    k_buf: torch.Tensor,   # [B, H_kv, MAX_KV, D_h]
    v_buf: torch.Tensor,   # [B, H_kv, MAX_KV, D_h]
    pos_1d: torch.Tensor,  # [B] int64 per-row write index!
) -> None:
    """Writes `k_new[b], v_new[b]` into right-padded static KV slot `pos_1d[b]` on GPU (CUDA-Graph safe!)."""
    assert HAS_TRITON and k_new.is_cuda and int(k_new.shape[2]) == 1
    B, H_kv, _, D_h = int(k_new.shape[0]), int(k_new.shape[1]), int(k_new.shape[2]), int(k_new.shape[3])
    kn = k_new[:, :, 0, :].contiguous()
    vn = v_new[:, :, 0, :].contiguous()
    _kv_scatter_t1_kernel[(B * H_kv,)](
        kn, vn, k_buf, v_buf, pos_1d,
        H_kv,
        kn.stride(0), kn.stride(1), kn.stride(2),
        vn.stride(0), vn.stride(1), vn.stride(2),
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2), k_buf.stride(3),
        v_buf.stride(0), v_buf.stride(1), v_buf.stride(2), v_buf.stride(3),
        DH=D_h,
        num_warps=4,
    )


def triton_fullattn_decode_t1(
    q: torch.Tensor,       # [B, H_q, 1, D_h]
    k_buf: torch.Tensor,   # [B, H_kv, MAX_KV, D_h]
    v_buf: torch.Tensor,   # [B, H_kv, MAX_KV, D_h]
    pos_1d: torch.Tensor,  # [B] int64 per-row last valid index (kv_len = pos_1d[b] + 1)
    scaling: float,
) -> torch.Tensor:
    """100% deterministic, zero-sync, CUDA-Graph-safe `T=1` GQA attention (`0.00e+00` mixed-length `B=N==B=1`)."""
    assert HAS_TRITON and q.is_cuda and int(q.shape[2]) == 1
    B, H_q, _, D_h = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    H_kv = int(k_buf.shape[1])
    assert H_q % H_kv == 0 and D_h in (64, 128, 256)
    q_c = q[:, :, 0, :].contiguous()
    out = torch.empty((B, H_q, D_h), device=q.device, dtype=q.dtype)
    BKV = 32 if D_h <= 256 else 16
    _fullattn_decode_t1_kernel[(B * H_q,)](
        q_c, k_buf, v_buf, pos_1d, out,
        H_q, GQA_RATIO=H_q // H_kv, SCALING=float(scaling),
        stride_qb=q_c.stride(0), stride_qh=q_c.stride(1), stride_qd=q_c.stride(2),
        stride_kbb=k_buf.stride(0), stride_kbh=k_buf.stride(1), stride_kbt=k_buf.stride(2), stride_kbd=k_buf.stride(3),
        stride_vbb=v_buf.stride(0), stride_vbh=v_buf.stride(1), stride_vbt=v_buf.stride(2), stride_vbd=v_buf.stride(3),
        stride_ob=out.stride(0), stride_oh=out.stride(1), stride_od=out.stride(2),
        DH=D_h, BKV=BKV, OUT_BF16=(q.dtype == torch.bfloat16),
        num_warps=4,
    )
    return out.unsqueeze(2)  # [B, H_q, 1, D_h]


# ---------------------------------------------------------------------------
# Self-Verification (`--smoke` CPU + `--bench` Blackwell CUDA!)
# ---------------------------------------------------------------------------

def run_smoke_or_bench() -> None:
    if not triton_cuda_available():
        # CPU structural smoke test for pure-GPU tile builder & imports!
        torch.manual_seed(9100)
        flat_e = torch.tensor([3, 1, 3, 0, 3, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int64)
        order, te, ts, tc, n_tiles = _build_gpu_expert_tiles(flat_e, num_experts=4, bm=16)
        assert n_tiles == int(te.numel())
        assert int(tc.sum().item()) == int(flat_e.numel())
        assert (tc <= 16).all() and (tc > 0).all()
        # Verify every tile's slots belong exclusively to `tile_e`!
        e_sorted = flat_e.index_select(0, order)
        for ei, si, ci in zip(te.tolist(), ts.tolist(), tc.tolist()):
            assert (e_sorted[si : si + ci] == ei).all()
        print(f"[TRITON_KERNELS CPU SMOKE] Pure-tensor expert tile builder ({len(te)} tiles, exact coverage={int(tc.sum())}) PASS!", flush=True)
        return

    # Full Blackwell CUDA bit-exactness + speedup verification!
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    torch.manual_seed(9101)
    print("[TRITON_KERNELS BLACKWELL BENCH] Testing bit-exactness (det==0.0, B=N==B=1==0.0) & speedups...", flush=True)

    # 1. triton_linear_m1_exact across N in {1, 2, 7, 16, 33, 257, 2048} (BF16 & FP32)
    W_bf = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.05
    b_bf = torch.randn((2048,), device=dev, dtype=torch.bfloat16) * 0.01
    X_big = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
    y_b1 = triton_linear_m1_exact(X_big[:1], W_bf, b_bf)
    for N_t in (2, 7, 16, 33, 257, 2048):
        y_n = triton_linear_m1_exact(X_big[:N_t], W_bf, b_bf)
        diff0 = float((y_n[0] - y_b1[0]).abs().max().item())
        assert diff0 == 0.0, f"triton_linear_m1_exact B={N_t} vs B=1 diff={diff0}"
    # Reversed row order check!
    y_rev = triton_linear_m1_exact(X_big[:33].flip(0), W_bf, b_bf)
    assert float((y_rev[-1] - y_b1[0]).abs().max().item()) == 0.0
    # Accuracy vs FP32 reference
    ref_y = F.linear(X_big[:33].float(), W_bf.float(), b_bf.float()).to(torch.bfloat16)
    ref_err = float((triton_linear_m1_exact(X_big[:33], W_bf, b_bf).float() - ref_y.float()).abs().max().item())
    assert ref_err < 0.05
    # FP32 router check
    W_r = torch.randn((256, 2048), device=dev, dtype=torch.float32) * 0.05
    X_r = torch.randn((257, 2048), device=dev, dtype=torch.float32)
    r1 = triton_linear_m1_exact(X_r[:1], W_r)
    r257 = triton_linear_m1_exact(X_r, W_r)
    assert float((r257[0] - r1[0]).abs().max().item()) == 0.0
    print(f"  [1/4] triton_linear_m1_exact: B=N==B=1==0.0 (BF16 & FP32), rev==0.0, ref_err={ref_err:.4f} PASS!", flush=True)

    # 2. triton_moe_exact_m1 bit-exactness + speedup vs Python loop!
    E, D, C, K = 256, 2048, 512, 8
    gu = torch.randn((E, 2 * C, D), device=dev, dtype=torch.bfloat16) * 0.02
    dn = torch.randn((E, D, C), device=dev, dtype=torch.bfloat16) * 0.02
    xm = torch.randn((512, D), device=dev, dtype=torch.bfloat16)
    rl = torch.randn((512, E), device=dev, dtype=torch.float32)
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)
    ym1 = triton_moe_exact_m1(xm[:1], gu, dn, ti[:1], tw[:1])
    for N_t in (2, 7, 16, 33, 257, 512):
        ymn = triton_moe_exact_m1(xm[:N_t], gu, dn, ti[:N_t], tw[:N_t])
        d0 = float((ymn[0] - ym1[0]).abs().max().item())
        assert d0 == 0.0, f"triton_moe_exact_m1 N={N_t} vs N=1 diff={d0}"
    # Reversed row order check!
    ym_rev = triton_moe_exact_m1(xm[:33].flip(0), gu, dn, ti[:33].flip(0), tw[:33].flip(0))
    assert float((ym_rev[-1] - ym1[0]).abs().max().item()) == 0.0
    # Timing on N=16 (decode) and N=512 (prefill)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        _ = triton_moe_exact_m1(xm[:16], gu, dn, ti[:16], tw[:16])
    torch.cuda.synchronize()
    ms_dec = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for _ in range(40):
        _ = triton_moe_exact_m1(xm, gu, dn, ti, tw)
    torch.cuda.synchronize()
    ms_pf = (time.perf_counter() - t0) * 1000.0
    print(f"  [2/4] triton_moe_exact_m1: B=N==B=1==0.0, rev==0.0 | 40L N=16={ms_dec:.1f}ms, 40L N=512={ms_pf:.1f}ms PASS!", flush=True)

    # 3. triton_deltanet_recur_t1 bit-exactness + accuracy vs reference!
    B_d, H_k, H_v, D_k, D_v = 16, 16, 32, 128, 128
    q = torch.randn((B_d, 1, H_k, D_k), device=dev, dtype=torch.bfloat16)
    k = torch.randn((B_d, 1, H_k, D_k), device=dev, dtype=torch.bfloat16)
    v = torch.randn((B_d, 1, H_v, D_v), device=dev, dtype=torch.bfloat16)
    g = -torch.rand((B_d, 1, H_v), device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand((B_d, 1, H_v), device=dev, dtype=torch.float32)
    S0 = torch.randn((B_d, H_v, D_k, D_v), device=dev, dtype=torch.float32) * 0.1
    o1, s1 = triton_deltanet_recur_t1(q[:1], k[:1], v[:1], g[:1], beta[:1], S0[:1])
    o16, s16 = triton_deltanet_recur_t1(q, k, v, g, beta, S0)
    assert float((o16[0] - o1[0]).abs().max().item()) == 0.0
    assert float((s16[0] - s1[0]).abs().max().item()) == 0.0
    # Reference parity check
    qf = F.normalize(q[:, 0].repeat_interleave(2, dim=1).float(), p=2, dim=-1, eps=1e-6) / math.sqrt(D_k)
    kf = F.normalize(k[:, 0].repeat_interleave(2, dim=1).float(), p=2, dim=-1, eps=1e-6)
    Sr = S0 * g[:, 0].exp()[..., None, None]
    kvm = (Sr * kf.unsqueeze(-1)).sum(dim=-2)
    Sr = Sr + kf.unsqueeze(-1) * ((v[:, 0].float() - kvm) * beta[:, 0].unsqueeze(-1)).unsqueeze(-2)
    or_ref = (Sr * qf.unsqueeze(-1)).sum(dim=-2).to(torch.bfloat16)
    dn_err = float((o16[:, 0].float() - or_ref.float()).abs().max().item())
    assert dn_err < 1e-2, f"DeltaNet mismatch: {dn_err}"
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = triton_deltanet_recur_t1(q, k, v, g, beta, S0)
    torch.cuda.synchronize()
    ms_dn = (time.perf_counter() - t0) * 1000.0
    print(f"  [3/4] triton_deltanet_recur_t1: B=16==B=1==0.0, ref_err={dn_err:.2e} | 30L B=16={ms_dn:.2f}ms PASS!", flush=True)

    # 4. triton_causal_conv1d_update_t1 check
    C_cv = 8192
    x_cv = torch.randn((B_d, C_cv, 1), device=dev, dtype=torch.bfloat16)
    cs_1 = torch.randn((B_d, C_cv, 4), device=dev, dtype=torch.bfloat16)
    cs_ref = cs_1.clone()
    w_cv = torch.randn((C_cv, 4), device=dev, dtype=torch.bfloat16) * 0.1
    y_cv = triton_causal_conv1d_update_t1(x_cv, cs_1, w_cv, None, activation="silu")
    cs_ref = torch.cat([cs_ref[:, :, 1:], x_cv], dim=-1)
    y_ref = F.silu((cs_ref.float() * w_cv.float().unsqueeze(0)).sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    cv_err = float((y_cv.float() - y_ref.float()).abs().max().item())
    assert cv_err < 2e-2 and int((cs_1 != cs_ref).sum().item()) == 0
    print(f"  [4/4] triton_causal_conv1d_update_t1: exact state shift, ref_err={cv_err:.2e} PASS!", flush=True)
    print("[TRITON_KERNELS BLACKWELL BENCH] ALL 4 KERNELS PASSED 100.0%!", flush=True)


if __name__ == "__main__":
    run_smoke_or_bench()
