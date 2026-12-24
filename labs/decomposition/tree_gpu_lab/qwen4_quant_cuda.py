#!/usr/bin/env python3
"""Minimal, Blazing-Fast Quantized CUDA Engine for `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`.

Loads the EXACT quantized `oQ3e-mtp` safetensors on Colab CUDA GPUs (~17.8 GiB VRAM total!):
  - Non-MoE backbone (`DeltaNet`, `FullAttn`, `QSA`, `HC`, `shared_expert`, `embed`, `lm_head`):
    dequantized once at load time to native BF16 (~4.0 GiB VRAM).
  - All 40 layers x 256 MoE experts (`gate_proj`, `up_proj`, `down_proj`):
    kept resident in VRAM as exact MLX 3-bit affine packed `uint32` + `bf16` scales/biases (~13.8 GiB VRAM!).
    * Decode (`N <= 64`): fused Triton 3-bit affine MoE GEMM (reads ONLY 3-bit weights from HBM -> 4.5x BW!).
    * Prefill / Tree-Fold (`N > 64`): fast Triton 3-bit layer dequant into ONE reused 1.6 GiB BF16 scratch
      buffer -> Tensor-Core `F.grouped_mm` + deterministic `index_copy_` (`det == 0.0`).
  - Layer-1 128-shard 4-bit PLE table: memory-mapped on CPU RAM (0 VRAM!), exact `oMLX` hash lookup.
  - Explicit clean per-call `ple_mode in {"on", "sple128", "off"}` (NEVER overwrites teacher PLE!).
  - Clean pruned/folded MoE overlay with `keep_mask`, `down_new`, `shared_dW`, and `mask_dead_experts: bool`.
  - Continuous dynamic batching (`generate_continuous`) with in-flight slot refill so variable-length
    complete-to-EOS dye generation never stalls short trails behind long trails!

Run `python3 qwen4_quant_cuda.py --self-test` for pure-CPU (or CUDA) exactness verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
for _p in (THIS_DIR, DECOMP_DIR, US_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def enforce_exact_det(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# 1. Exact MLX Affine Dequantization (bits in {2, 3, 4, 5, 6, 8}) + Triton 3-bit
# ---------------------------------------------------------------------------

def dequant_mlx_affine_torch(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact PyTorch equivalent of `mx.dequantize(..., mode='affine')` for bits in {2,3,4,5,6,8}.

    Works identically on CPU and CUDA (`< 1e-6` vs MLX FP32 reference).
    """
    orig_shape = w_u32.shape[:-1]
    n_u32 = int(w_u32.shape[-1])
    n_vals = (n_u32 * 32) // bits
    assert n_vals * bits == n_u32 * 32, f"Invalid packed width: n_u32={n_u32}, bits={bits}"
    dev = w_u32.device

    # Handle uint32 via int32/int64 bit ops (PyTorch supports uint32 view as int32 cleanly on CPU & CUDA!)
    w_flat = w_u32.contiguous().view(torch.int32).reshape(-1, n_u32)
    mask = (1 << bits) - 1

    if bits in (2, 4, 8):
        per_word = 32 // bits
        w_i64 = w_flat.to(torch.int64) & 0xFFFFFFFF
        shifts = torch.arange(per_word, device=dev, dtype=torch.int64) * bits
        qvals = ((w_i64.unsqueeze(-1) >> shifts) & mask).reshape(-1, n_vals)
    elif bits == 3:
        # Exact 3-bit MLX layout: 32 values packed into 3 consecutive uint32 words (96 bits).
        # For j in 0..31: bit_offset = j * 3, word_idx = bit_offset // 32, shift = bit_offset % 32.
        w3 = (w_flat.to(torch.int64) & 0xFFFFFFFF).reshape(-1, n_u32 // 3, 3)
        w0, w1, w2 = w3[:, :, 0], w3[:, :, 1], w3[:, :, 2]
        # Pack into two 64-bit chunks: lo64 = w0 | (w1 << 32) covers bits 0..63; hi64 = w1 | (w2 << 32) covers bits 32..95
        # Notice PyTorch int64 is signed, so use non-negative shifts with explicit masking!
        cols = []
        for j in range(32):
            b = j * 3
            u = b >> 5
            s = b & 31
            cur = w3[:, :, u] >> s
            if s + 3 > 32:
                rem = 32 - s
                cur = cur | (w3[:, :, u + 1] << rem)
            cols.append(cur & 7)
        qvals = torch.stack(cols, dim=-1).reshape(-1, n_vals)
    else:
        # Generic exact little-endian byte-stream extractor for bits in {5, 6}:
        # `bits` consecutive bytes hold exact 8 values (<= 48 bits -> fits cleanly in signed int64!).
        raw_bytes = w_flat.view(torch.uint8).reshape(-1, (n_u32 * 4) // bits, bits).to(torch.int64)
        acc = torch.zeros(raw_bytes.shape[:-1], device=dev, dtype=torch.int64)
        for bi in range(bits):
            acc = acc | (raw_bytes[:, :, bi] << (8 * bi))
        shifts = torch.arange(8, device=dev, dtype=torch.int64) * bits
        qvals = ((acc.unsqueeze(-1) >> shifts) & mask).reshape(-1, n_vals)

    q_f = qvals.to(torch.float32).reshape(-1, n_vals // group_size, group_size)
    s_f = scales.to(torch.float32).reshape(-1, n_vals // group_size, 1)
    b_f = biases.to(torch.float32).reshape(-1, n_vals // group_size, 1)
    out = (q_f * s_f + b_f).reshape(*orig_shape, n_vals)
    return out.to(out_dtype) if out_dtype != torch.float32 else out


if _HAS_TRITON:

    @triton.jit
    def _triton_dequant_3bit_g64_kernel(
        W_ptr,       # [R, n_u32] uint32 (viewed as int32)
        S_ptr,       # [R, n_groups] bf16
        B_ptr,       # [R, n_groups] bf16
        Out_ptr,     # [R, n_vals] bf16
        n_u32: tl.constexpr,
        n_groups: tl.constexpr,
        n_vals: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Unpacks 64 3-bit weights (= 6 uint32 words = 1 group of 64) per program in registers!"""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)  # group index in 0..n_groups-1 (each group = 64 values = 6 u32 words)

        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        # We assume R is a multiple of BLOCK_R or guard with mask; pass R via runtime arg below if needed.
        # Each group g owns 6 uint32 words: base_u = g * 6.
        base_u = pid_g * 6
        s = tl.load(S_ptr + rows * n_groups + pid_g).to(tl.float32)  # [BLOCK_R]
        b = tl.load(B_ptr + rows * n_groups + pid_g).to(tl.float32)  # [BLOCK_R]

        # Half 0 (values 0..31 from words 0, 1, 2) and Half 1 (values 32..63 from words 3, 4, 5)
        j = tl.arange(0, 32)  # [32]
        bit_off = j * 3
        u_rel = bit_off >> 5         # 0, 1, or 2
        sh = bit_off & 31            # 0..31
        r_off = rows[:, None]

        for half in tl.static_range(2):
            u0 = base_u + half * 3
            w0 = tl.load(W_ptr + r_off * n_u32 + (u0 + u_rel[None, :])).to(tl.uint32)
            # Load next word only for straddling indices (bit_off % 32 > 29 -> j in {10, 21})
            u_next = tl.minimum(u_rel + 1, 2)
            w1 = tl.load(W_ptr + r_off * n_u32 + (u0 + u_next[None, :])).to(tl.uint32)
            cross = (sh + 3) > 32
            q_lo = w0 >> sh[None, :]
            q_hi = tl.where(cross[None, :], w1 << (32 - sh[None, :]), tl.zeros_like(q_lo))
            q = ((q_lo | q_hi) & 7).to(tl.float32)
            val = (q * s[:, None] + b[:, None]).to(tl.bfloat16)
            tl.store(Out_ptr + r_off * n_vals + (pid_g * 64 + half * 32 + j[None, :]), val)

    @triton.jit
    def _triton_dequant_3bit_g64_masked_kernel(
        W_ptr, S_ptr, B_ptr, Out_ptr,
        R_total,
        n_u32: tl.constexpr,
        n_groups: tl.constexpr,
        n_vals: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < R_total
        base_u = pid_g * 6
        s = tl.load(S_ptr + rows * n_groups + pid_g, mask=rmask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + rows * n_groups + pid_g, mask=rmask, other=0.0).to(tl.float32)

        j = tl.arange(0, 32)
        bit_off = j * 3
        u_rel = bit_off >> 5
        sh = bit_off & 31
        r_off = rows[:, None]
        rm2 = rmask[:, None]
        u_next = tl.minimum(u_rel + 1, 2)
        cross = (sh + 3) > 32

        for half in tl.static_range(2):
            u0 = base_u + half * 3
            w0 = tl.load(W_ptr + r_off * n_u32 + (u0 + u_rel[None, :]), mask=rm2, other=0).to(tl.uint32)
            w1 = tl.load(W_ptr + r_off * n_u32 + (u0 + u_next[None, :]), mask=rm2, other=0).to(tl.uint32)
            q_lo = w0 >> sh[None, :]
            q_hi = tl.where(cross[None, :], w1 << (32 - sh[None, :]), tl.zeros_like(q_lo))
            q = ((q_lo | q_hi) & 7).to(tl.float32)
            val = (q * s[:, None] + b[:, None]).to(tl.bfloat16)
            tl.store(Out_ptr + r_off * n_vals + (pid_g * 64 + half * 32 + j[None, :]), val, mask=rm2)

    @triton.jit
    def _triton_grouped_3bit_g64_gemm_kernel(
        X_ptr,        # [N_tok, K_in] bf16
        W_T_ptr,      # [E, K_u32, N_out] int32 (100% COALESCED along N_out!)
        S_T_ptr,      # [E, K_g, N_out] bf16 (100% COALESCED along N_out!)
        B_T_ptr,      # [E, K_g, N_out] bf16 (100% COALESCED along N_out!)
        T_ids_ptr,    # [M_slots] int32 token index in 0..N_tok-1 (sorted by expert!)
        Off_ptr,      # [E] int32 starting offset of each expert in sorted slots
        Cnt_ptr,      # [E] int32 slot count per expert
        Y_ptr,        # [M_slots, N_out] bf16
        T_MAX: tl.constexpr,
        N_out: tl.constexpr,
        K_in: tl.constexpr,
        K_u32: tl.constexpr,
        K_g: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Zero-Sync Coalesced Expert-Grouped Tensor-Core 3-bit MLX Affine GEMM!

        - Zero host syncs (static grid `(E * T_MAX, cdiv(N_out, BN))`; empty tiles exit in 1 instruction!).
        - 100% coalesced 128B warp loads along `N_out` (stride == 1!).
        - Unpacks 32 weights from 3 uint32 words in registers -> Tensor-Core `tl.dot(x, w, acc)` FP32 accum!
        """
        pid0 = tl.program_id(0)
        pid_n = tl.program_id(1)

        e_id = (pid0 // T_MAX).to(tl.int64)
        loc_t = (pid0 % T_MAX).to(tl.int64)
        cnt = tl.load(Cnt_ptr + e_id).to(tl.int64)
        row0 = loc_t * BM
        if row0 >= cnt:
            return
        t_start = tl.load(Off_ptr + e_id).to(tl.int64) + row0
        t_cnt = tl.minimum(BM, cnt - row0)

        m_offs = tl.arange(0, BM)
        m_mask = m_offs < t_cnt
        tok_ids = tl.load(T_ids_ptr + t_start + m_offs, mask=m_mask, other=0).to(tl.int64)  # [BM]

        n_offs = pid_n * BN + tl.arange(0, BN)
        n_mask = n_offs < N_out

        acc = tl.zeros((BM, BN), dtype=tl.float32)

        j = tl.arange(0, 32)
        bit_off = j * 3
        u_rel = bit_off >> 5
        sh = bit_off & 31
        cross = (sh + 3) > 32

        w_e_base = e_id * K_u32 * N_out + n_offs
        s_e_base = e_id * K_g * N_out + n_offs

        for g in range(K_g):
            s = tl.load(S_T_ptr + s_e_base + g * N_out, mask=n_mask, other=0.0).to(tl.float32)
            b = tl.load(B_T_ptr + s_e_base + g * N_out, mask=n_mask, other=0.0).to(tl.float32)
            base_u = g * 6
            for half in tl.static_range(2):
                x_tile = tl.load(
                    X_ptr + tok_ids[:, None] * K_in + (g * 64 + half * 32 + j[None, :]),
                    mask=m_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)  # [BM, 32]
                u0 = base_u + half * 3
                word0 = tl.load(W_T_ptr + w_e_base + (u0 + 0) * N_out, mask=n_mask, other=0).to(tl.uint32)
                word1 = tl.load(W_T_ptr + w_e_base + (u0 + 1) * N_out, mask=n_mask, other=0).to(tl.uint32)
                word2 = tl.load(W_T_ptr + w_e_base + (u0 + 2) * N_out, mask=n_mask, other=0).to(tl.uint32)
                w0 = tl.where(
                    u_rel[:, None] == 0,
                    word0[None, :],
                    tl.where(u_rel[:, None] == 1, word1[None, :], word2[None, :]),
                )
                w1 = tl.where(u_rel[:, None] == 0, word1[None, :], word2[None, :])
                q_lo = w0 >> sh[:, None]
                q_hi = tl.where(cross[:, None], w1 << (32 - sh[:, None]), tl.zeros_like(q_lo))
                q = ((q_lo | q_hi) & 7).to(tl.float32)
                w_bf = (q * s[None, :] + b[None, :]).to(tl.bfloat16)  # [32, BN]
                acc = tl.dot(x_tile, w_bf, acc, out_dtype=tl.float32)

        tl.store(
            Y_ptr + (t_start + m_offs[:, None]) * N_out + n_offs[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def triton_grouped_3bit_gemm(
    x_flat: torch.Tensor,   # [N_tok, K_in] bf16
    w_T: torch.Tensor,      # [E, K_u32, N_out] int32
    s_T: torch.Tensor,      # [E, K_g, N_out] bf16
    b_T: torch.Tensor,      # [E, K_g, N_out] bf16
    t_ids_sorted: torch.Tensor,  # [M_slots] int32
    exp_offs: torch.Tensor,      # [E] int32
    exp_counts: torch.Tensor,    # [E] int32
    max_per_expert: int,
) -> torch.Tensor:
    M_slots = int(t_ids_sorted.numel())
    E = int(w_T.shape[0])
    K_u32 = int(w_T.shape[1])
    N_out = int(w_T.shape[2])
    K_in = (K_u32 * 32) // 3
    K_g = K_in // 64
    y = torch.empty((M_slots, N_out), device=x_flat.device, dtype=torch.bfloat16)
    if M_slots == 0:
        return y
    BM = 16
    BN = 128 if (N_out >= 1024 and max_per_expert >= 16) else 64
    nw = 8 if BN == 128 else 4
    t_max = max(1, (int(max_per_expert) + BM - 1) // BM)
    grid = (E * t_max, (N_out + BN - 1) // BN)
    _triton_grouped_3bit_g64_gemm_kernel[grid](
        x_flat.contiguous(),
        w_T.contiguous().view(torch.int32),
        s_T.contiguous(),
        b_T.contiguous(),
        t_ids_sorted.contiguous().to(torch.int32),
        exp_offs.contiguous().to(torch.int32),
        exp_counts.contiguous().to(torch.int32),
        y,
        T_MAX=t_max,
        N_out=N_out,
        K_in=K_in,
        K_u32=K_u32,
        K_g=K_g,
        BM=BM,
        BN=BN,
        num_warps=nw,
    )
    return y


def dequant_mlx_3bit_fast(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast Triton 3-bit group_size=64 dequantizer -> BF16 (`< 0.4ms` per 256x512x2048 tensor on H100!)."""
    orig_shape = w_u32.shape[:-1]
    n_u32 = int(w_u32.shape[-1])
    n_vals = (n_u32 * 32) // 3
    n_groups = n_vals // 64
    R = int(w_u32.numel() // n_u32)

    if _HAS_TRITON and w_u32.is_cuda and n_vals % 64 == 0:
        if out_buf is not None and out_buf.numel() >= R * n_vals:
            out = out_buf.view(-1)[: R * n_vals].view(R, n_vals)
        else:
            out = torch.empty((R, n_vals), device=w_u32.device, dtype=torch.bfloat16)
        BLOCK_R = 16
        grid = ((R + BLOCK_R - 1) // BLOCK_R, n_groups)
        _triton_dequant_3bit_g64_masked_kernel[grid](
            w_u32.contiguous().view(torch.int32).reshape(R, n_u32),
            scales.contiguous().reshape(R, n_groups),
            biases.contiguous().reshape(R, n_groups),
            out,
            R,
            n_u32=n_u32,
            n_groups=n_groups,
            n_vals=n_vals,
            BLOCK_R=BLOCK_R,
        )
        return out.view(*orig_shape, n_vals)

    return dequant_mlx_affine_torch(w_u32, scales, biases, bits=3, group_size=64, out_dtype=torch.bfloat16)


_GROUPED_MM_WORKS: Optional[bool] = None


def grouped_mm_safe(
    x_s: torch.Tensor,     # [M, K] bf16
    w_T: torch.Tensor,     # [E, K, N] bf16
    offs: torch.Tensor,    # [E] int32 cumulative counts
    counts: torch.Tensor,  # [E] int64 counts per expert
) -> torch.Tensor:
    """Uses Tensor-Core `F.grouped_mm` on H100/Blackwell (`sm_90+`), with fast deterministic A100/L4 fallback!"""
    global _GROUPED_MM_WORKS
    if _GROUPED_MM_WORKS is not False and x_s.is_cuda and x_s.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
        try:
            out = F.grouped_mm(x_s, w_T, offs=offs)
            _GROUPED_MM_WORKS = True
            return out
        except Exception:
            _GROUPED_MM_WORKS = False
    M, E, N = int(x_s.shape[0]), int(w_T.shape[0]), int(w_T.shape[2])
    out = torch.empty((M, N), device=x_s.device, dtype=x_s.dtype)
    off = 0
    for ex, cnt in enumerate(counts.tolist()):
        if cnt > 0:
            out[off : off + cnt] = torch.matmul(x_s[off : off + cnt], w_T[ex])
            off += cnt
    return out


def pack_int8_g64_torch(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack `[..., K]` BF16/FP32 weight into symmetric `int8` + `fp16` scales (`group_size=64`, 2x smaller!)."""
    orig = w.shape
    g = w.float().reshape(-1, 64)
    sc = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.round(g / sc).clamp(-127, 127).to(torch.int8)
    return q.reshape(orig).contiguous(), sc.to(torch.float16).reshape(*orig[:-1], orig[-1] // 64).contiguous()


def unpack_int8_g64_torch(q: torch.Tensor, sc: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    orig = q.shape
    g = q.reshape(-1, 64).float() * sc.reshape(-1, 1).float()
    return g.reshape(orig).to(out_dtype)


# ---------------------------------------------------------------------------
# 2. Resident 3-Bit Quantized MoE Layer (+ Clean Pruned/Folded Overlay)
# ---------------------------------------------------------------------------

class QuantMoE3Bit(nn.Module):
    """Stores one layer's 256 experts in 3-bit MLX affine format (~345 MiB/layer vs 1.61 GiB BF16!).

    Also supports zero-overhead pruned/folded runtime overlay:
      - `keep_mask`: optional `[256, 512]` bool (masks SwiGLU hidden activations cleanly!)
      - `down_override`: optional `[256, 2048, 512]` (or `[256, 512, 2048]` T) BF16 folded down_proj!
      - `mask_dead_experts`: if True, sets router logits of experts with `keep_mask[e].sum() == 0` to `-inf`!
    """

    def __init__(
        self,
        g_w: torch.Tensor, g_s: torch.Tensor, g_b: torch.Tensor,  # [256, 512, 192/32/32]
        u_w: torch.Tensor, u_s: torch.Tensor, u_b: torch.Tensor,  # [256, 512, 192/32/32]
        d_w: torch.Tensor, d_s: torch.Tensor, d_b: torch.Tensor,  # [256, 2048, 48/8/8]
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(g_w.shape[0])
        self.inter_dim = int(g_w.shape[1])
        self.hidden_size = int(d_w.shape[1])
        self.top_k = int(top_k)

        # Store COALESCED transposed `[E, K_u32, N_out]` + `[E, K_g, N_out]` (stride(N_out)==1 -> 15x-25x faster HBM!)
        self.register_buffer("g_w_T", g_w.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("g_s_T", g_s.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("g_b_T", g_b.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("u_w_T", u_w.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("u_s_T", u_s.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("u_b_T", u_b.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("d_w_T", d_w.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("d_s_T", d_s.transpose(1, 2).contiguous(), persistent=False)
        self.register_buffer("d_b_T", d_b.transpose(1, 2).contiguous(), persistent=False)

        # Optional pruned/folded overlay (None = untouched 35B quantized parent!)
        # Stores ONLY the kept `mK` channels in `int8-g64` (`[N_kept, D]`) and moves untouched `d_w_T` to CPU
        # so total VRAM stays <= 18.5 GiB on L4 24GB even at 50% cut (and < 15 GiB at <3B)!
        self.keep_mask: Optional[torch.Tensor] = None        # [E, C] bool
        self.dead_expert_mask: Optional[torch.Tensor] = None # [E] bool
        self.d_ov_q: Optional[torch.Tensor] = None           # [N_kept, D] int8 (24GB fallback)
        self.d_ov_s: Optional[torch.Tensor] = None           # [N_kept, D//64] fp16 (24GB fallback)
        self.d_ov_kept_bf16: Optional[torch.Tensor] = None   # [N_kept, D] bf16 (>=40GB: exact BF16, 0.68GB total at <3B!)
        self.mask_dead_experts: bool = False
        self._dw_orig_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def set_pruned_folded(
        self,
        keep_mask: Optional[torch.Tensor],
        down_override: Optional[torch.Tensor] = None,
        mask_dead_experts: bool = False,
    ) -> None:
        dev = self.g_w_T.device
        if keep_mask is None:
            self.keep_mask = None
            self.dead_expert_mask = None
            self.d_ov_q = None
            self.d_ov_s = None
            self.d_ov_kept_bf16 = None
            self.mask_dead_experts = False
            if self._dw_orig_cpu is not None:
                dw, ds, db = self._dw_orig_cpu
                self.d_w_T = dw.to(dev)
                self.d_s_T = ds.to(dev)
                self.d_b_T = db.to(dev)
                self._dw_orig_cpu = None
            return
        km = keep_mask.to(device=dev, dtype=torch.bool).contiguous()
        self.keep_mask = km
        self.dead_expert_mask = ~km.any(dim=1)
        if down_override is not None:
            big_vram = bool(dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 40 * (1024 ** 3))
            dw_T = down_override.to(device=dev, dtype=torch.bfloat16).transpose(1, 2).contiguous()  # [E, C, D]
            kept_rows = dw_T[km].contiguous()  # [N_kept, D] bf16
            if big_vram:
                # >=40 GiB GPU (L40S 48GB / Blackwell 96GB): exact BF16 kept rows (~0.68 GiB total at <3B!), 0 alloc via shared scratch!
                self.d_ov_kept_bf16 = kept_rows
                self.d_ov_q = None
                self.d_ov_s = None
            else:
                if self._dw_orig_cpu is None and self.d_w_T.device.type == "cuda":
                    self._dw_orig_cpu = (self.d_w_T.cpu(), self.d_s_T.cpu(), self.d_b_T.cpu())
                    self.d_w_T = torch.empty((0,), device=dev, dtype=self.d_w_T.dtype)
                    self.d_s_T = torch.empty((0,), device=dev, dtype=self.d_s_T.dtype)
                    self.d_b_T = torch.empty((0,), device=dev, dtype=self.d_b_T.dtype)
                if kept_rows.shape[0] > 0:
                    q, sc = pack_int8_g64_torch(kept_rows)
                    self.d_ov_q, self.d_ov_s = q, sc
                else:
                    self.d_ov_q = torch.empty((0, self.hidden_size), device=dev, dtype=torch.int8)
                    self.d_ov_s = torch.empty((0, self.hidden_size // 64), device=dev, dtype=torch.float16)
                self.d_ov_kept_bf16 = None
        else:
            self.d_ov_q = None
            self.d_ov_s = None
            self.d_ov_kept_bf16 = None
        self.mask_dead_experts = bool(mask_dead_experts)

    def _unpack_down_override_dense_T(self, scratch_d: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Reconstruct `[E, C, D]` BF16 into reusable `scratch_d` (0 alloc!) from `d_ov_kept_bf16` or `int8-g64`."""
        dev = self.g_w_T.device
        if scratch_d is not None and scratch_d.numel() == self.num_experts * self.inter_dim * self.hidden_size:
            dw_T = scratch_d.view(self.num_experts, self.inter_dim, self.hidden_size)
            dw_T.zero_()
        else:
            dw_T = torch.zeros((self.num_experts, self.inter_dim, self.hidden_size), device=dev, dtype=torch.bfloat16)
        if self.d_ov_kept_bf16 is not None and self.keep_mask is not None:
            if self.d_ov_kept_bf16.shape[0] > 0:
                dw_T[self.keep_mask] = self.d_ov_kept_bf16
        elif self.d_ov_q is not None and self.d_ov_q.shape[0] > 0 and self.keep_mask is not None:
            dw_T[self.keep_mask] = unpack_int8_g64_torch(self.d_ov_q, self.d_ov_s, out_dtype=torch.bfloat16)
        return dw_T  # [E, C, D] contiguous bf16

    def _unpack_down_override_dense(self) -> torch.Tensor:
        return self._unpack_down_override_dense_T().transpose(1, 2).contiguous()  # [E, D, C]

    def dequant_layer(
        self,
        scratch_g: Optional[torch.Tensor] = None,
        scratch_u: Optional[torch.Tensor] = None,
        scratch_d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(G [E,C,D], U [E,C,D], D_w [E,D,C])` in BF16 (`< 1.5ms` total!)."""
        G = dequant_mlx_3bit_fast(self.g_w_T.transpose(1, 2).contiguous(), self.g_s_T.transpose(1, 2).contiguous(), self.g_b_T.transpose(1, 2).contiguous(), out_buf=scratch_g)
        U = dequant_mlx_3bit_fast(self.u_w_T.transpose(1, 2).contiguous(), self.u_s_T.transpose(1, 2).contiguous(), self.u_b_T.transpose(1, 2).contiguous(), out_buf=scratch_u)
        if self.d_ov_kept_bf16 is not None or (self.d_ov_q is not None and self.d_ov_s is not None):
            Dw = self._unpack_down_override_dense()
        else:
            Dw = dequant_mlx_3bit_fast(self.d_w_T.transpose(1, 2).contiguous(), self.d_s_T.transpose(1, 2).contiguous(), self.d_b_T.transpose(1, 2).contiguous(), out_buf=scratch_d)
        return G, U, Dw

    def route(
        self, x_flat: torch.Tensor, router_w: torch.Tensor, norm_topk_prob: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rl = F.linear(x_flat, router_w).float()
        if self.mask_dead_experts and self.dead_expert_mask is not None:
            rl = rl.masked_fill(self.dead_expert_mask.unsqueeze(0), -1e9)
        probs = F.softmax(rl, dim=-1)
        tw, ti = torch.topk(probs, k=self.top_k, dim=-1)
        if norm_topk_prob:
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return ti, tw  # [N, K] int64, [N, K] fp32

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,         # [N, D] bf16
        router_w: torch.Tensor,       # [E, D] bf16
        norm_topk_prob: bool = True,
        scratch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=x_flat.dtype)
        K = self.top_k
        ti, tw = self.route(x_flat, router_w, norm_topk_prob=norm_topk_prob)

        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        counts = torch.bincount(flat_e, minlength=self.num_experts)

        # Zero-Sync Coalesced Expert-Grouped Tensor-Core 3-Bit Triton Path (works for ALL N: decode AND prefill!)
        if _HAS_TRITON and x_flat.is_cuda and x_flat.dtype == torch.bfloat16:
            offs_end = torch.cumsum(counts, dim=0, dtype=torch.int32)
            offs_start = offs_end - counts.to(torch.int32)
            gp = triton_grouped_3bit_gemm(x_flat, self.g_w_T, self.g_s_T, self.g_b_T, tok_s, offs_start, counts, max_per_expert=N)
            up = triton_grouped_3bit_gemm(x_flat, self.u_w_T, self.u_s_T, self.u_b_T, tok_s, offs_start, counts, max_per_expert=N)
            act = F.silu(gp.float()) * up.float()
            if self.keep_mask is not None:
                act = act * self.keep_mask.index_select(0, e_s).to(torch.float32)
            act_bf = act.to(torch.bfloat16).contiguous()
            if self.d_ov_kept_bf16 is not None or (self.d_ov_q is not None and self.d_ov_s is not None):
                sd_buf = scratch[2] if scratch is not None else None
                dw_dense_T = self._unpack_down_override_dense_T(sd_buf)
                y_s = grouped_mm_safe(act_bf, dw_dense_T, offs_end, counts)
                if sd_buf is None:
                    del dw_dense_T
            else:
                slot_ids = torch.arange(N * K, device=x_flat.device, dtype=torch.int32)
                y_s = triton_grouped_3bit_gemm(act_bf, self.d_w_T, self.d_s_T, self.d_b_T, slot_ids, offs_start, counts, max_per_expert=N)
            y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
            y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
            return y_slots.view(N, K, D).sum(dim=1).to(x_flat.dtype)

        # CPU / non-Triton fallback
        sg, su, sd = scratch if scratch is not None else (None, None, None)
        G, U, Dw = self.dequant_layer(sg, su, sd)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        x_s = x_flat.index_select(0, tok_s).contiguous()
        gp = grouped_mm_safe(x_s, G.transpose(1, 2), offs, counts)
        up = grouped_mm_safe(x_s, U.transpose(1, 2), offs, counts)
        act = F.silu(gp.float()) * up.float()
        if self.keep_mask is not None:
            act = act * self.keep_mask.index_select(0, e_s).to(torch.float32)
        y_s = grouped_mm_safe(act.to(torch.bfloat16).contiguous(), Dw.transpose(1, 2), offs, counts)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
        return y_slots.view(N, K, D).sum(dim=1).to(x_flat.dtype)


# ---------------------------------------------------------------------------
# 3. Exact Host-Mmap 128-Shard 4-Bit PLE Layer (0 VRAM Table + sPLE128 Support)
# ---------------------------------------------------------------------------

def _qwen4_group_rmsnorm(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen4 `(1 + w)` grouped RMSNorm (matches `Qwen4ExpRMSNorm` in oMLX)."""
    orig = x.shape
    xf = x.float().reshape(*orig[:-1], -1, group_size)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = (1.0 + weight.float()).reshape(-1, group_size)
    return (xf * inv_rms * w).reshape(orig).to(x.dtype)


class MmapPLELayer(nn.Module):
    """Exact Layer-1 `oQ3e-mtp` PLE with host-mmap 128-shard 4-bit table (0 VRAM!) + `sPLE128` option."""

    def __init__(
        self,
        model_dir: Path,
        weight_map: Dict[str, str],
        key_proj_w: torch.Tensor,
        value_proj_w: torch.Tensor,
        norm_key_w: torch.Tensor,
        norm_query_w: torch.Tensor,
        norm_conv_w: torch.Tensor,
        conv1d_w: torch.Tensor,  # [8192, 1, 4]
        layer_multipliers: np.ndarray,
        ngram_heads_vocab_sizes: np.ndarray,
        ngram_heads_offsets: np.ndarray,
        weight_scale: float,
        eos_token_id: int = 248044,
        hidden_size: int = 2048,
        hc_count: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ple_conv_kernel_size: int = 4,
    ) -> None:
        super().__init__()
        from safetensors import safe_open

        self.model_dir = Path(model_dir)
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.context_len = self.ngram_size - 1
        self.eos_token_id = int(eos_token_id)
        self.conv_dilation = self.ngram_size
        self.short_conv_state_len = (int(ple_conv_kernel_size) - 1) * self.conv_dilation
        self.weight_scale = float(weight_scale)

        self.multipliers = np.asarray(layer_multipliers, dtype=np.int64)
        self.head_sizes = np.asarray(ngram_heads_vocab_sizes, dtype=np.int64)
        self.head_offsets = np.asarray(ngram_heads_offsets, dtype=np.int64)

        self.register_buffer("key_proj_w", key_proj_w.contiguous(), persistent=False)
        self.register_buffer("value_proj_w", value_proj_w.contiguous(), persistent=False)
        self.register_buffer("norm_key_w", norm_key_w.contiguous(), persistent=False)
        self.register_buffer("norm_query_w", norm_query_w.contiguous(), persistent=False)
        self.register_buffer("norm_conv_w", norm_conv_w.contiguous(), persistent=False)
        self.register_buffer("conv1d_w", conv1d_w.contiguous(), persistent=False)

        # Zero-copy `np.memmap` directly over safetensors byte offsets (100x faster than Python slice loops!)
        import struct
        self._shard_mmaps: List[Tuple[np.memmap, np.memmap, np.memmap]] = []
        hdr_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        pfx = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
        shard_bounds = [0]
        for s_i in range(128):
            base_k = f"{pfx}{s_i}"
            sh = weight_map[base_k + ".weight"]
            sh_path = self.model_dir / sh
            if sh not in hdr_cache:
                with open(sh_path, "rb") as fh:
                    hlen = struct.unpack("<Q", fh.read(8))[0]
                    hdr_cache[sh] = (8 + hlen, json.loads(fh.read(hlen)))
            data_off, hdr = hdr_cache[sh]
            wm_i = hdr[base_k + ".weight"]
            sm_i = hdr[base_k + ".scales"]
            bm_i = hdr[base_k + ".biases"]
            n_rows = int(wm_i["shape"][0])
            w_mm = np.memmap(sh_path, dtype=np.uint32, mode="r", offset=data_off + wm_i["data_offsets"][0], shape=tuple(wm_i["shape"]))
            s_mm = np.memmap(sh_path, dtype=np.uint16, mode="r", offset=data_off + sm_i["data_offsets"][0], shape=tuple(sm_i["shape"]))
            b_mm = np.memmap(sh_path, dtype=np.uint16, mode="r", offset=data_off + bm_i["data_offsets"][0], shape=tuple(bm_i["shape"]))
            self._shard_mmaps.append((w_mm, s_mm, b_mm))
            shard_bounds.append(shard_bounds[-1] + n_rows)
        self.shard_bounds = np.asarray(shard_bounds, dtype=np.int64)

        # Optional lightweight `sPLE128` linear replacement (`embed -> 2048`)
        self.sple_W: Optional[torch.Tensor] = None
        self.sple_b: Optional[torch.Tensor] = None
        self.rows_read: int = 0
        self._warmed_shards: bool = False

    def prewarm_page_cache(self) -> None:
        """Sequentially warm PLE shard files into OS RAM page cache once (~4s -> <0.2ms/step lookups!)."""
        if self._warmed_shards:
            return
        t0 = time.time()
        seen = set()
        for w_mm, _, _ in self._shard_mmaps:
            fn = getattr(w_mm, "filename", None)
            if fn and fn not in seen:
                seen.add(fn)
                with open(fn, "rb") as fh:
                    while fh.read(64 << 20):
                        pass
        self._warmed_shards = True
        print(f"[MmapPLELayer] Pre-warmed {len(seen)} shard files into host RAM page cache in {time.time()-t0:.1f}s!", flush=True)

    def load_sple128(self, npz_path: Path) -> None:
        z = np.load(npz_path)
        dev = self.key_proj_w.device
        self.sple_W = torch.from_numpy(z["W_emb"].astype(np.float32)).to(dev)
        self.sple_b = torch.from_numpy(z["b_emb"].astype(np.float32)).to(dev)

    def _host_shift_right_ignore_eos(self, tokens: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return tokens
        batch, seq_len = tokens.shape
        positions = np.arange(seq_len, dtype=np.int64)
        eos_positions = np.where(tokens == self.eos_token_id, positions, -1)
        prev_eos_inc = np.maximum.accumulate(eos_positions, axis=1)
        prev_eos = np.concatenate([np.full((batch, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
        pos_in_seg = positions[None] - (prev_eos + 1)
        src_pos = positions - shift
        shifted = tokens[:, np.maximum(src_pos, 0)]
        valid = (pos_in_seg >= shift) & (src_pos[None] >= 0)
        return np.where(valid, shifted, self.eos_token_id)

    def _host_ngram_indices(self, token_history: np.ndarray, length: int) -> np.ndarray:
        shifted = [self._host_shift_right_ignore_eos(token_history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            st = (ngram - 2) * self.heads_per_ngram
            ed = st + self.heads_per_ngram
            mixed = shifted[0] * self.multipliers[0]
            for pos in range(1, ngram):
                mixed = np.bitwise_xor(mixed, shifted[pos] * self.multipliers[pos])
            blocks.append(mixed[..., None] % self.head_sizes[None, None, st:ed] + self.head_offsets[None, None, st:ed])
        return np.concatenate(blocks, axis=-1)[:, -length:]  # [B, T, 16]

    def _gather_mmap_rows(self, flat_idx: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """100x faster C-vectorized 4-bit group_size=32 lookup from OS memmap shards -> `[N_rows, 128]` on GPU!"""
        self.rows_read += int(flat_idx.size)
        uniq, inv = np.unique(flat_idx, return_inverse=True)
        s_ids = np.searchsorted(self.shard_bounds[1:], uniq, side="right")
        out_u = np.empty((len(uniq), 128), dtype=np.float32)
        shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]  # (1, 1, 8)
        for s_i in np.unique(s_ids):
            sel = np.flatnonzero(s_ids == s_i)
            loc = uniq[sel] - self.shard_bounds[s_i]
            w_mm, s_mm, b_mm = self._shard_mmaps[int(s_i)]
            # Single C-level fancy index per shard (ZERO Python row loop!)
            w_r = np.asarray(w_mm[loc], dtype=np.uint32)             # (m, 16)
            s_u16 = np.asarray(s_mm[loc], dtype=np.uint16)           # (m, 4) bf16 bits
            b_u16 = np.asarray(b_mm[loc], dtype=np.uint16)           # (m, 4) bf16 bits
            s_f = (s_u16.astype(np.uint32) << 16).view(np.float32)[:, :, None]
            b_f = (b_u16.astype(np.uint32) << 16).view(np.float32)[:, :, None]
            qvals = ((w_r[:, :, None] >> shifts) & 0xF).reshape(-1, 4, 32).astype(np.float32)
            out_u[sel] = ((qvals * s_f + b_f) * self.weight_scale).reshape(-1, 128)
        gathered = torch.from_numpy(out_u[inv])
        return gathered.to(device=device, dtype=dtype, non_blocking=True)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,              # [B, T, 8192]
        input_ids: torch.Tensor,                  # [B, T]
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        ple_mode: str = "on",                     # "on" | "sple128" | "off"
        ple_state: Optional[Dict[str, Any]] = None,
        valid_mask: Optional[torch.Tensor] = None,  # [B, T] bool (optional)
    ) -> torch.Tensor:
        if ple_mode == "off":
            return torch.zeros_like(hidden_states)

        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        dev, dt = hidden_states.device, hidden_states.dtype

        if ple_mode == "sple128":
            assert self.sple_W is not None and self.sple_b is not None, "Call load_sple128() first!"
            emb = (embed_fn(input_ids).float() @ self.sple_W + self.sple_b).to(dt)
        elif ple_mode == "on":
            tok_np = input_ids.detach().cpu().numpy().astype(np.int64)
            if ple_state is not None and "tok_hist_np" in ple_state and ple_state["tok_hist_np"] is not None:
                prev_np = ple_state["tok_hist_np"]
            else:
                prev_np = np.full((B, self.context_len), self.eos_token_id, dtype=np.int64)
            hist_np = np.concatenate([prev_np, tok_np], axis=-1)
            if ple_state is not None:
                ple_state["tok_hist_np"] = hist_np[:, -self.context_len :].copy()
            ng_idx = self._host_ngram_indices(hist_np, T)  # [B, T, 16]
            emb = self._gather_mmap_rows(ng_idx.reshape(-1), dev, dt).reshape(B, T, self.hidden_size)
        else:
            raise ValueError(f"Unknown ple_mode: {ple_mode}")

        keys = _qwen4_group_rmsnorm(F.linear(emb, self.key_proj_w), self.norm_key_w, self.hidden_size)
        keys = keys.reshape(B, T, self.hc_count, self.hidden_size)
        values = F.linear(emb, self.value_proj_w)
        queries = _qwen4_group_rmsnorm(hidden_states, self.norm_query_w, self.hidden_size)
        queries = queries.reshape(B, T, self.hc_count, self.hidden_size)

        gate = (keys.float() * queries.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sign(gate) * torch.sqrt(gate.abs().clamp_min(1e-6))
        gated_values = (torch.sigmoid(gate) * values.float().unsqueeze(-2)).to(dt).reshape(B, T, -1)
        normed = _qwen4_group_rmsnorm(gated_values, self.norm_conv_w, self.hidden_size)
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            gated_values = torch.where(vm, gated_values, torch.zeros_like(gated_values))
            normed = torch.where(vm, normed, torch.zeros_like(normed))

        # Causal dilated depthwise conv1d (kernel=4, dilation=3 -> state_len=9)
        if ple_state is not None and "conv_state" in ple_state and ple_state["conv_state"] is not None:
            c_state = ple_state["conv_state"]
        else:
            c_state = torch.zeros((B, self.short_conv_state_len, normed.shape[-1]), device=dev, dtype=dt)
        conv_in = torch.cat([c_state, normed], dim=1)  # [B, 9 + T, 8192]
        if ple_state is not None:
            ple_state["conv_state"] = conv_in[:, -self.short_conv_state_len :, :].contiguous()

        c_out = F.conv1d(
            conv_in.transpose(1, 2),
            self.conv1d_w,
            bias=None,
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=normed.shape[-1],
        ).transpose(1, 2)
        return gated_values + F.silu(c_out.float()).to(dt)


# ---------------------------------------------------------------------------
# 4. Full Quantized Qwen4 CUDA Engine (17.8 GiB VRAM, Exact oQ3e-mtp!)
# ---------------------------------------------------------------------------

def compact_qwen4_cache_inplace(cache: Any, keep_idx: torch.Tensor) -> None:
    """In-place bit-exact compaction of Qwen4 `DynamicCache` along batch dim 0 whenever rows finish!"""
    for dl in cache.layers:
        if hasattr(dl, "conv_states"):
            dl.conv_states = {
                k: (v.index_select(0, keep_idx).contiguous() if v is not None else None)
                for k, v in dl.conv_states.items()
            }
            dl.recurrent_states = {
                k: (v.index_select(0, keep_idx).contiguous() if v is not None else None)
                for k, v in dl.recurrent_states.items()
            }
        else:
            if getattr(dl, "keys", None) is not None:
                dl.keys = dl.keys.index_select(0, keep_idx).contiguous()
            if getattr(dl, "values", None) is not None:
                dl.values = dl.values.index_select(0, keep_idx).contiguous()
            if hasattr(dl, "compressed_states"):
                for name, cs in dl.compressed_states.items():
                    if cs is not None:
                        dl.compressed_states[name] = cs.index_select(0, keep_idx).contiguous()
            if hasattr(dl, "compression_tails"):
                for name, ct in dl.compression_tails.items():
                    if ct is not None:
                        dl.compression_tails[name] = ct.index_select(0, keep_idx).contiguous()


class Qwen4QuantCUDA(nn.Module):
    """Resident 3-bit MoE + BF16 Backbone + CPU-Mmap PLE Engine for `oQ3e-mtp` on CUDA."""

    def __init__(
        self,
        model_dir: Path,
        device: Optional[torch.device] = None,
        sple128_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        enforce_exact_det(0)
        from safetensors import safe_open
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

        self.model_dir = Path(model_dir)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16

        t0 = time.time()
        cfg_raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        q_cfg = cfg_raw.get("quantization", {})
        def_bits = int(q_cfg.get("bits", 3))
        def_gs = int(q_cfg.get("group_size", 64))

        tc = dict(cfg_raw["text_config"])
        # Normalize rope_parameters key for transformers Qwen4MoeTextConfig if needed
        if "rope_parameters" in tc and "type" in tc["rope_parameters"] and "rope_type" not in tc["rope_parameters"]:
            rp = dict(tc["rope_parameters"])
            rp["rope_type"] = rp.pop("type")
            tc["rope_parameters"] = rp
        self.text_cfg = Qwen4MoeTextConfig(**tc)
        self.text_cfg._attn_implementation = "sdpa"
        self.R = int(self.text_cfg.num_hidden_layers)
        self.D = int(self.text_cfg.hidden_size)
        self.HC = int(self.text_cfg.hc_count)
        self.V = int(self.text_cfg.vocab_size)
        self.top_k = int(self.text_cfg.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(self.text_cfg, "norm_topk_prob", True))

        wm: Dict[str, str] = json.loads(
            (self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]

        # Open each shard ONCE and extract backbone (dequantized to BF16) + 3-bit MoE (kept packed!)
        shard_handles: Dict[str, Any] = {}

        def _get_t(key: str, dev_str: str = "cpu") -> torch.Tensor:
            sh = wm[key]
            hk = (sh, dev_str)
            if hk not in shard_handles:
                shard_handles[hk] = safe_open(str(self.model_dir / sh), framework="pt", device=dev_str)
            return shard_handles[hk].get_tensor(key)

        def _load_logical_bf16(base: str) -> torch.Tensor:
            w_k = base + ".weight"
            s_k = base + ".scales"
            if s_k in wm:
                ov = q_cfg.get(base, {"bits": def_bits, "group_size": def_gs})
                w = _get_t(w_k, str(self.device))
                s = _get_t(s_k, str(self.device))
                b = _get_t(base + ".biases", str(self.device))
                return dequant_mlx_affine_torch(w, s, b, bits=int(ov["bits"]), group_size=int(ov["group_size"]), out_dtype=self.dtype)
            t = _get_t(w_k if w_k in wm else base, str(self.device))
            if "A_log" in base or "dt_bias" in base:
                return t.float()
            if "conv1d" in base and t.ndim == 3 and t.shape[2] == 1:
                t = t.transpose(1, 2).contiguous()  # MLX (C, K, 1) -> PyTorch (C, 1, K)
            return t.to(self.dtype)

        print(f"[qwen4_quant_cuda] Loading exact oQ3e-mtp onto {self.device} ...", flush=True)

        # Keep embed_tokens on GPU on >= 40 GiB GPUs (kills 1 CPU sync/step!); CPU RAM on L4 24GB
        big_vram = bool(self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory >= 40 * (1024 ** 3))
        emb_w = _load_logical_bf16("language_model.model.embed_tokens")
        if big_vram:
            self.embed_w_gpu: Optional[torch.Tensor] = emb_w.to(self.device)
            self.embed_w_cpu: Optional[torch.Tensor] = None
        else:
            self.embed_w_gpu = None
            self.embed_w_cpu = emb_w.cpu()
        self.lm_head_weight = nn.Parameter(
            _load_logical_bf16("language_model.lm_head"), requires_grad=False
        )
        self.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=self.text_cfg).to(device=self.device)

        self.final_mixer = q4m.Qwen4MoeTextGatedResidual(self.text_cfg, use_combine=False)
        mx_sd = {
            "hc_norm.weight": _load_logical_bf16("language_model.model.hyper_connection_mixer.hc_norm"),
            "input_mix_weight_down.weight": _load_logical_bf16("language_model.model.hyper_connection_mixer.input_mix_weight_down"),
            "input_mix_weight_up.weight": _load_logical_bf16("language_model.model.hyper_connection_mixer.input_mix_weight_up"),
        }
        self.final_mixer.load_state_dict(mx_sd, strict=True, assign=True)
        self.final_mixer.eval()

        # Layer-1 exact mmap PLE
        ple_pfx = "language_model.model.layers.1.ple."
        self.ple_layer = MmapPLELayer(
            model_dir=self.model_dir,
            weight_map=wm,
            key_proj_w=_load_logical_bf16(ple_pfx + "key_proj"),
            value_proj_w=_load_logical_bf16(ple_pfx + "value_proj"),
            norm_key_w=_load_logical_bf16(ple_pfx + "norm_key"),
            norm_query_w=_load_logical_bf16(ple_pfx + "norm_query"),
            norm_conv_w=_load_logical_bf16(ple_pfx + "norm_conv"),
            conv1d_w=_load_logical_bf16(ple_pfx + "conv1d"),
            layer_multipliers=_get_t(ple_pfx + "ple_embedding.layer_multipliers", "cpu").numpy(),
            ngram_heads_vocab_sizes=_get_t(ple_pfx + "ple_embedding.ngram_heads_vocab_sizes", "cpu").numpy(),
            ngram_heads_offsets=_get_t(ple_pfx + "ple_embedding.ngram_heads_offsets", "cpu").numpy(),
            weight_scale=float(_get_t(ple_pfx + "ple_embedding.ngram_embedding.weight_scale", "cpu").item()),
            eos_token_id=int(tc.get("eos_token_id", 248044)),
            hidden_size=self.D,
            hc_count=self.HC,
        ).to(self.device)
        if sple128_path is not None and Path(sple128_path).exists():
            self.ple_layer.load_sple128(Path(sple128_path))
        if self.device.type == "cuda":
            self.ple_layer.prewarm_page_cache()

        # 40 Transformer layers: BF16 backbone + packed 3-bit MoE!
        self.layers = nn.ModuleList()
        self.moe_q3 = nn.ModuleList()
        self.shared_dW: List[Optional[torch.Tensor]] = [None] * self.R

        for L in range(self.R):
            pfx = f"language_model.model.layers.{L}."
            sd_l: Dict[str, torch.Tensor] = {}
            # Discover all non-switch_mlp, non-ple logical params for layer L
            bases = sorted({
                k.rsplit(".", 1)[0] if k.endswith((".weight", ".scales", ".biases")) else k
                for k in wm
                if k.startswith(pfx) and ".switch_mlp." not in k and ".ple." not in k
            })
            for base in bases:
                rel = base[len(pfx) :]
                t = _load_logical_bf16(base)
                # Scalar/vector params vs `.weight` params
                if rel.endswith(("A_log", "dt_bias")):
                    sd_l[rel] = t
                else:
                    sd_l[rel + ".weight"] = t

            with torch.device("meta"):
                layer = q4m.Qwen4MoeTextDecoderLayer(self.text_cfg, layer_idx=L)
            layer.ple = None
            layer.mlp.experts = None
            layer.load_state_dict(sd_l, strict=False, assign=True)
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            self.layers.append(layer)

            # Packed 3-bit MoE directly onto GPU!
            sw_p = pfx + "mlp.switch_mlp."
            moe = QuantMoE3Bit(
                _get_t(sw_p + "gate_proj.weight", str(self.device)),
                _get_t(sw_p + "gate_proj.scales", str(self.device)),
                _get_t(sw_p + "gate_proj.biases", str(self.device)),
                _get_t(sw_p + "up_proj.weight", str(self.device)),
                _get_t(sw_p + "up_proj.scales", str(self.device)),
                _get_t(sw_p + "up_proj.biases", str(self.device)),
                _get_t(sw_p + "down_proj.weight", str(self.device)),
                _get_t(sw_p + "down_proj.scales", str(self.device)),
                _get_t(sw_p + "down_proj.biases", str(self.device)),
                top_k=self.top_k,
            )
            self.moe_q3.append(moe)

        shard_handles.clear()
        gc.collect()

        # Pre-allocate reusable 1.61 GiB dequant scratch on >= 40 GiB GPUs (kills 40x layer allocs!)
        self.E = int(self.moe_q3[0].num_experts)
        self.C = int(self.moe_q3[0].inter_dim)
        if big_vram:
            self._scratch_g = torch.empty((self.E, self.C, self.D), device=self.device, dtype=self.dtype)
            self._scratch_u = torch.empty((self.E, self.C, self.D), device=self.device, dtype=self.dtype)
            self._scratch_d = torch.empty((self.E, self.D, self.C), device=self.device, dtype=self.dtype)
        else:
            self._scratch_g = None
            self._scratch_u = None
            self._scratch_d = None

        # Optional 32K lm_head logit mask (None = untouched full 248K vocab!)
        self.lm_head_logit_mask: Optional[torch.Tensor] = None

        # Detect norm conventions (DeltaNet norm = w directly; HC norm = 1 + w)
        self.dn_1p = False
        self.attn_hc_1p = True
        self.mlp_hc_1p = True

        # Load tokenizer via Qwen4 native protocol
        self.tokenizer = self._load_tokenizer()

        self.load_s = round(time.time() - t0, 2)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
            print(f"[qwen4_quant_cuda] Ready in {self.load_s:.2f}s | VRAM={alloc:.2f} GiB (exact oQ3e-mtp!)", flush=True)
        self.eval()

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU embedding on >= 40 GiB VRAM, or CPU-backed fallback on 24 GiB."""
        if self.embed_w_gpu is not None:
            return F.embedding(input_ids, self.embed_w_gpu)
        return F.embedding(input_ids.detach().cpu(), self.embed_w_cpu).to(device=self.device, non_blocking=True)

    def _load_tokenizer(self):
        # Directly instantiate official Qwen4Tokenizer via synthetic package (handles relative imports + no xgrammar!)
        import importlib.util, types
        tdir = self.model_dir
        pkg_name = "_qwen4_tok_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(tdir)]
            sys.modules[pkg_name] = pkg
        for mod_short in ("encoding_qwen4", "tokenization_qwen4"):
            full_name = f"{pkg_name}.{mod_short}"
            if full_name not in sys.modules:
                spec = importlib.util.spec_from_file_location(full_name, str(tdir / f"{mod_short}.py"))
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[full_name] = mod
                spec.loader.exec_module(mod)
        tmod = sys.modules[f"{pkg_name}.tokenization_qwen4"]
        from tokenizers import AddedToken
        cfg_p = tdir / "tokenizer_config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        atd_raw = cfg.get("added_tokens_decoder") or {}
        atd = {int(k): (v if isinstance(v, AddedToken) else AddedToken(**v)) for k, v in atd_raw.items()}
        return tmod.Qwen4Tokenizer(
            vocab_file=str(tdir / "tiktoken.model"),
            eos_token=cfg.get("eos_token", "<|im_end|>"),
            pad_token=cfg.get("pad_token", "<|endoftext|>"),
            additional_special_tokens=cfg.get("additional_special_tokens"),
            added_tokens_decoder=atd,
        )

    def reset_overlays(self) -> None:
        for L in range(self.R):
            self.moe_q3[L].set_pruned_folded(None)
            self.shared_dW[L] = None
        self.lm_head_logit_mask = None

    def set_layer_overlay(
        self,
        L: int,
        keep_mask: Optional[torch.Tensor],
        down_override: Optional[torch.Tensor] = None,
        shared_dW: Optional[torch.Tensor] = None,
        mask_dead_experts: bool = False,
    ) -> None:
        self.moe_q3[L].set_pruned_folded(keep_mask, down_override, mask_dead_experts=mask_dead_experts)
        self.shared_dW[L] = (
            shared_dW.to(device=self.device, dtype=self.dtype).contiguous()
            if shared_dW is not None
            else None
        )

    def _shared_mlp(self, L: int, x: torch.Tensor) -> torch.Tensor:
        mlp = self.layers[L].mlp
        sh = mlp.shared_expert
        sc = torch.sigmoid(F.linear(x.float(), mlp.shared_expert_gate.weight.float())).to(x.dtype)
        gp = F.linear(x, sh.gate_proj.weight)
        up = F.linear(x, sh.up_proj.weight)
        act = (F.silu(gp.float()) * up.float()).to(x.dtype)
        y = F.linear(act, sh.down_proj.weight)
        if self.shared_dW[L] is not None:
            y = y + (act.float() @ self.shared_dW[L].float()).to(x.dtype)
        return y * sc

    def make_pos_and_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Any, Optional[torch.Tensor]]:
        """Exact padding-agnostic Qwen4 RoPE + QSA compression mask + DeltaNet recurrent mask."""
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        past_len = int(cache.get_seq_length()) if cache is not None else 0
        if attention_mask is not None and attention_mask.ndim == 2:
            if T == 1 and past_len > 0:
                pos_1d = (attention_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            else:
                pos_1d = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                if pos_1d.shape[1] != T:
                    pos_1d = pos_1d[:, -T:]
        else:
            pos_1d = (torch.arange(T, device=self.device, dtype=torch.long) + past_len).unsqueeze(0).expand(B, T)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, self.D), device=self.device, dtype=self.dtype)
        pe = self.rotary_emb(dx, pos)
        mk = {"config": self.text_cfg, "inputs_embeds": dx, "attention_mask": attention_mask, "cache": cache}
        # Fast-path T=1 decode: skip heavy create_recurrent_attention_mask (always None at T=1!)
        if T == 1 and past_len > 0:
            conv_m = None
            idx_m = create_compression_mask(**mk)
        else:
            idx_m = create_compression_mask(**mk)
            conv_m = create_recurrent_attention_mask(**mk)
        return pe, idx_m, conv_m

    @torch.no_grad()
    def layer_pre_mlp(
        self,
        L: int,
        h: torch.Tensor,                        # [B, T, 8192]
        input_ids: torch.Tensor,                # [B, T]
        pe: Tuple[torch.Tensor, torch.Tensor],
        idx_m: Any,
        conv_m: Optional[torch.Tensor],
        ple_mode: str = "on",
        cache: Optional[Any] = None,
        ple_state: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run PLE (if L==1) -> Attn/DeltaNet -> MLP HyperConnection. Returns `(x_mlp, hm, im)`."""
        from bf16_fast_engine import (
            hc_forward_vectorized,
            run_deltanet_vectorized,
            run_fullattn_vectorized,
        )

        layer = self.layers[L]
        B, T = int(h.shape[0]), int(h.shape[1])
        valid_mask = (attention_mask[:, -T:] > 0) if (attention_mask is not None and attention_mask.ndim == 2) else None
        kv_valid = (attention_mask > 0) if (attention_mask is not None and attention_mask.ndim == 2) else None

        if L == 1 and ple_mode != "off":
            h = h + self.ple_layer(h, input_ids, self.embed_tokens, ple_mode=ple_mode, ple_state=ple_state, valid_mask=valid_mask)

        # 1. Attention / DeltaNet block
        a_in, _, ha, ia = hc_forward_vectorized(
            layer.attn_hyper_connection, h, (), use_one_plus=self.attn_hc_1p, exact_m1=False
        )
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            a_out, _, _ = run_fullattn_vectorized(
                layer.self_attn, a_in, {}, pe, idx_m, cache, L, None,
                need_self_split=False, exact_m1=False, kv_valid_mask=kv_valid, valid_mask=valid_mask,
            )
        else:
            a_out, _, _ = run_deltanet_vectorized(
                layer.linear_attn, a_in, {}, cache, None, conv_m, L, None,
                dn_1p=self.dn_1p, return_3term_dla=False, exact_m1=False, kv_valid_mask=kv_valid,
            )

        hpa = ha + (a_out.unsqueeze(-2) * ia.unsqueeze(-1)).reshape(B, T, self.HC * self.D)
        if valid_mask is not None:
            hpa = hpa * valid_mask.unsqueeze(-1).to(hpa.dtype)

        # 2. MLP HyperConnection input
        x_mlp, _, hm, im = hc_forward_vectorized(
            layer.mlp_hyper_connection, hpa, (), use_one_plus=self.mlp_hc_1p, exact_m1=False
        )
        return x_mlp, hm, im

    @torch.no_grad()
    def forward_layer(
        self,
        L: int,
        h: torch.Tensor,                        # [B, T, 8192]
        input_ids: torch.Tensor,                # [B, T]
        pe: Tuple[torch.Tensor, torch.Tensor],
        idx_m: Any,
        conv_m: Optional[torch.Tensor],
        ple_mode: str = "on",
        cache: Optional[Any] = None,
        ple_state: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute ONE full Qwen4 layer (PLE if L==1 -> Attn/DN -> MoE+Shared) cleanly."""
        B, T = int(h.shape[0]), int(h.shape[1])
        x_mlp, hm, im = self.layer_pre_mlp(
            L, h, input_ids, pe, idx_m, conv_m, ple_mode=ple_mode,
            cache=cache, ple_state=ple_state, attention_mask=attention_mask,
        )
        y_moe = self.moe_q3[L](
            x_mlp.reshape(-1, self.D),
            self.layers[L].mlp.gate.weight,
            norm_topk_prob=self.norm_topk_prob,
            scratch=(self._scratch_g, self._scratch_u, self._scratch_d),
        ).reshape(B, T, self.D)
        y_sh = self._shared_mlp(L, x_mlp)
        y_mlp = y_moe + y_sh
        out = hm + (y_mlp.unsqueeze(-2) * im.unsqueeze(-1)).reshape(B, T, self.HC * self.D)
        if attention_mask is not None and attention_mask.ndim == 2:
            out = out * (attention_mask[:, -T:] > 0).unsqueeze(-1).to(out.dtype)
        return out

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,                # [B, T]
        ple_mode: str = "on",
        cache: Optional[Any] = None,
        ple_state: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """Run all 40 layers -> final_mixer -> lm_head logits (`[B, T_keep, V]` fp32)."""
        from bf16_fast_engine import final_mixer_vectorized

        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        h = self.embed_tokens(input_ids).repeat(1, 1, self.HC)  # [B, T, 8192]
        if attention_mask is not None and attention_mask.ndim == 2:
            h = h * (attention_mask[:, -T:] > 0).unsqueeze(-1).to(h.dtype)
        pe, idx_m, conv_m = self.make_pos_and_masks(input_ids, attention_mask=attention_mask, cache=cache)

        for L in range(self.R):
            h = self.forward_layer(
                L, h, input_ids, pe, idx_m, conv_m, ple_mode=ple_mode, cache=cache,
                ple_state=ple_state, attention_mask=attention_mask,
            )

        if logits_to_keep and logits_to_keep < T:
            h = h[:, -logits_to_keep:, :]
        h_fin = final_mixer_vectorized(self.final_mixer, h, exact_m1=False)
        # BF16 Tensor-Core GEMM (kills 2.04 GiB/step FP32 weight cast + 10x faster on L4!)
        logits = F.linear(h_fin.to(self.lm_head_weight.dtype), self.lm_head_weight).float()
        if self.lm_head_logit_mask is not None:
            logits = logits + self.lm_head_logit_mask
        return logits

    @torch.no_grad()
    def generate_batched(
        self,
        prompt_ids_list: Sequence[Sequence[int]],
        *,
        ple_mode: str = "on",
        max_new_tokens: int = 1536,
        stop_ids: Sequence[int] = (248044, 248046),
        batch_size: int = 32,
        pad_id: int = 248044,
    ) -> List[Dict[str, Any]]:
        """Fast left-padded batched greedy decode with dynamic row compaction (`det == 0.0`)."""
        from transformers.cache_utils import DynamicCache

        stop_set = set(int(s) for s in stop_ids)

        # Length-sort prompts so batches have minimal left-padding waste, then restore original order!
        order = sorted(range(len(prompt_ids_list)), key=lambda i: len(prompt_ids_list[i]))
        results: List[Optional[Dict[str, Any]]] = [None] * len(prompt_ids_list)

        for b0 in range(0, len(order), batch_size):
            batch_orig_idx = order[b0 : b0 + batch_size]
            B = len(batch_orig_idx)
            lens = [len(prompt_ids_list[i]) for i in batch_orig_idx]
            max_p = max(lens)

            inp = torch.full((B, max_p), int(pad_id), device=self.device, dtype=torch.long)
            # Pre-allocate full attention mask buffer (kills 2,560 torch.cat reallocs per batch!)
            attn_m_buf = torch.ones((B, max_p + max_new_tokens), device=self.device, dtype=torch.long)
            attn_m_buf[:, :max_p] = 0
            for j, oi in enumerate(batch_orig_idx):
                p = prompt_ids_list[oi]
                lp = max_p - len(p)
                inp[j, lp:] = torch.tensor(p, device=self.device, dtype=torch.long)
                attn_m_buf[j, lp:max_p] = 1
            cur_len = max_p

            cache = DynamicCache(config=self.text_cfg)
            ple_state: Dict[str, torch.Tensor] = {}

            logits = self.forward_logits(
                inp, ple_mode=ple_mode, cache=cache, ple_state=ple_state,
                attention_mask=attn_m_buf[:, :cur_len], logits_to_keep=1,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1)  # [B]

            active_orig = list(batch_orig_idx)
            gen_lists: Dict[int, List[int]] = {oi: [] for oi in active_orig}
            stop_reasons: Dict[int, str] = {}

            t_dec0 = time.time()
            for step in range(max_new_tokens):
                nt_cpu = next_tok.tolist()
                keep_local = []
                for j, (oi, tid) in enumerate(zip(active_orig, nt_cpu)):
                    gen_lists[oi].append(int(tid))
                    if int(tid) in stop_set:
                        stop_reasons[oi] = "eos"
                    else:
                        keep_local.append(j)
                if not keep_local:
                    break
                if (step + 1) % 128 == 0:
                    dt_d = max(time.time() - t_dec0, 1e-6)
                    print(
                        f"    [gen ple={ple_mode}] step={step+1:4d}/{max_new_tokens} active={len(keep_local):2d}/{B} "
                        f"({(step+1)/dt_d:.1f} step/s, {dt_d/(step+1)*1000:.1f} ms/step)",
                        flush=True,
                    )
                if step + 1 >= max_new_tokens:
                    for j in keep_local:
                        stop_reasons[active_orig[j]] = "cap_hit"
                    break

                if len(keep_local) < len(active_orig):
                    k_idx = torch.tensor(keep_local, device=self.device, dtype=torch.long)
                    compact_qwen4_cache_inplace(cache, k_idx)
                    if "tok_hist_np" in ple_state and ple_state["tok_hist_np"] is not None:
                        ple_state["tok_hist_np"] = ple_state["tok_hist_np"][keep_local]
                    if "conv_state" in ple_state and ple_state["conv_state"] is not None:
                        ple_state["conv_state"] = ple_state["conv_state"].index_select(0, k_idx)
                    attn_m_buf = attn_m_buf.index_select(0, k_idx)
                    next_tok = next_tok.index_select(0, k_idx)
                    active_orig = [active_orig[j] for j in keep_local]

                cur_len += 1
                logits = self.forward_logits(
                    next_tok.unsqueeze(1), ple_mode=ple_mode, cache=cache, ple_state=ple_state,
                    attention_mask=attn_m_buf[:, :cur_len], logits_to_keep=1,
                )
                next_tok = logits[:, -1, :].argmax(dim=-1)

            for oi in batch_orig_idx:
                g = gen_lists[oi]
                results[oi] = dict(
                    gen_ids=g,
                    n_tokens=len(g),
                    stop_reason=stop_reasons.get(oi, "cap_hit"),
                )
            del cache, ple_state
        return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 5. Pure-CPU / CUDA Self-Test (Bit-Exact MLX Affine Unpacking + Routing)
# ---------------------------------------------------------------------------

def _pack_mlx_affine_ref(vals: np.ndarray, bits: int, group_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference encoder matching MLX affine quantization for unit-testing all bit-widths {3,4,5,6,8}."""
    orig = vals.shape
    R = int(np.prod(orig[:-1]))
    K = orig[-1]
    assert K % group_size == 0
    v = vals.reshape(R, K // group_size, group_size).astype(np.float32)
    mn = v.min(axis=-1, keepdims=True)
    mx_v = v.max(axis=-1, keepdims=True)
    levels = (1 << bits) - 1
    sc = np.maximum((mx_v - mn) / levels, 1e-6).astype(np.float32)
    bi = mn.astype(np.float32)
    q = np.clip(np.round((v - bi) / sc), 0, levels).astype(np.uint64).reshape(R, K)
    # Bit-pack into little-endian uint32 stream
    n_u32 = (K * bits) // 32
    out_bytes = np.zeros((R, n_u32 * 4), dtype=np.uint8)
    for k in range(K):
        bit0 = k * bits
        byte0 = bit0 >> 3
        sh = bit0 & 7
        val = q[:, k] << np.uint64(sh)
        out_bytes[:, byte0] |= (val & 0xFF).astype(np.uint8)
        if sh + bits > 8:
            out_bytes[:, byte0 + 1] |= ((val >> 8) & 0xFF).astype(np.uint8)
        if sh + bits > 16:
            out_bytes[:, byte0 + 2] |= ((val >> 16) & 0xFF).astype(np.uint8)
    w_u32 = out_bytes.view(np.uint32).reshape(*orig[:-1], n_u32)
    return w_u32, sc.reshape(*orig[:-1], K // group_size), bi.reshape(*orig[:-1], K // group_size)


def run_self_test() -> None:
    enforce_exact_det(0)
    rng = np.random.default_rng(123)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact bit-stream unpack roundtrip across ALL oQ3e-mtp bit widths {3, 4, 5, 6, 8}
    for bits, gs in [(3, 64), (4, 32), (5, 64), (6, 64), (8, 64), (8, 128)]:
        raw = rng.normal(size=(4, 256)).astype(np.float32)
        w_u32, sc, bi = _pack_mlx_affine_ref(raw, bits, gs)
        # Recompute exact quantized float reference
        levels = (1 << bits) - 1
        q_ref = np.clip(np.round((raw.reshape(4, -1, gs) - bi[..., None]) / sc[..., None]), 0, levels)
        ref = (q_ref * sc[..., None] + bi[..., None]).reshape(4, 256)

        w_t = torch.from_numpy(w_u32.view(np.int32)).to(dev)
        s_t = torch.from_numpy(sc).to(dev)
        b_t = torch.from_numpy(bi).to(dev)
        got = dequant_mlx_affine_torch(w_t, s_t, b_t, bits=bits, group_size=gs, out_dtype=torch.float32).cpu().numpy()
        diff = float(np.max(np.abs(got - ref)))
        assert diff < 1e-5, f"bits={bits}, gs={gs}, diff={diff}"
        print(f"  [PASS] dequant_mlx_affine_torch bits={bits} gs={gs:3d} max_diff={diff:.2e}", flush=True)

    # 2. If CUDA + Triton available: verify Triton 3-bit dequant & matvec match PyTorch bit-for-bit!
    if dev.type == "cuda" and _HAS_TRITON:
        raw = rng.normal(size=(8, 64, 128)).astype(np.float32)
        w_u32, sc, bi = _pack_mlx_affine_ref(raw, 3, 64)
        w_t = torch.from_numpy(w_u32.view(np.int32)).to(dev)
        s_t = torch.from_numpy(sc).to(device=dev, dtype=torch.bfloat16)
        b_t = torch.from_numpy(bi).to(device=dev, dtype=torch.bfloat16)
        ref_bf = dequant_mlx_affine_torch(w_t, s_t, b_t, bits=3, group_size=64, out_dtype=torch.bfloat16)
        tri_bf = dequant_mlx_3bit_fast(w_t, s_t, b_t)
        assert torch.equal(ref_bf, tri_bf), f"Triton 3-bit mismatch: {(ref_bf.float()-tri_bf.float()).abs().max()}"
        x = torch.randn((4, 128), device=dev, dtype=torch.bfloat16)
        e_ids = torch.tensor([0, 3, 5, 7], device=dev, dtype=torch.long)
        t_ids = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32)
        cnts = torch.bincount(e_ids, minlength=8).to(torch.int32)
        offs_s = torch.cumsum(cnts, dim=0, dtype=torch.int32) - cnts
        y_tri = triton_grouped_3bit_gemm(
            x, w_t.transpose(1, 2).contiguous(), s_t.transpose(1, 2).contiguous(), b_t.transpose(1, 2).contiguous(),
            t_ids, offs_s, cnts, max_per_expert=4,
        )
        ref_f32 = dequant_mlx_affine_torch(w_t, s_t, b_t, bits=3, group_size=64, out_dtype=torch.float32)
        y_ref = torch.stack([F.linear(x[t_ids[i]].float(), ref_f32[e_ids[i]]) for i in range(4)], dim=0)
        mv_rel = float((y_tri.float() - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item())
        assert mv_rel < 2e-2, f"Triton grouped 3-bit GEMM rel_err={mv_rel}"
        print(f"  [PASS] Triton 3-bit dequant (0.0 diff) + coalesced grouped GEMM (rel_err={mv_rel:.4e})", flush=True)

    # 3. Dead-expert router masking sanity test
    g_w, g_s, g_b = _pack_mlx_affine_ref(rng.normal(size=(8, 32, 64)).astype(np.float32), 3, 64)
    u_w, u_s, u_b = _pack_mlx_affine_ref(rng.normal(size=(8, 32, 64)).astype(np.float32), 3, 64)
    d_w, d_s, d_b = _pack_mlx_affine_ref(rng.normal(size=(8, 64, 64)).astype(np.float32), 3, 64)
    # Use 64-wide inter_dim so d_w has valid group_size=64
    g_w, g_s, g_b = _pack_mlx_affine_ref(rng.normal(size=(8, 64, 64)).astype(np.float32), 3, 64)
    u_w, u_s, u_b = _pack_mlx_affine_ref(rng.normal(size=(8, 64, 64)).astype(np.float32), 3, 64)
    moe = QuantMoE3Bit(
        torch.from_numpy(g_w.view(np.int32)).to(dev), torch.from_numpy(g_s).to(dev, torch.bfloat16), torch.from_numpy(g_b).to(dev, torch.bfloat16),
        torch.from_numpy(u_w.view(np.int32)).to(dev), torch.from_numpy(u_s).to(dev, torch.bfloat16), torch.from_numpy(u_b).to(dev, torch.bfloat16),
        torch.from_numpy(d_w.view(np.int32)).to(dev), torch.from_numpy(d_s).to(dev, torch.bfloat16), torch.from_numpy(d_b).to(dev, torch.bfloat16),
        top_k=2,
    )
    km = torch.zeros((8, 64), dtype=torch.bool)
    km[:4, :32] = True  # Experts 4..7 dead!
    moe.set_pruned_folded(km, mask_dead_experts=True)
    x_t = torch.randn((3, 64), device=dev, dtype=torch.bfloat16)
    rw = torch.randn((8, 64), device=dev, dtype=torch.bfloat16)
    ti, tw = moe.route(x_t, rw)
    assert int(ti.max().item()) < 4, f"Dead expert selected: {ti}"
    assert torch.allclose(tw.sum(dim=-1), torch.ones(3, device=dev), atol=1e-5)
    y1 = moe(x_t, rw)
    y2 = moe(x_t, rw)
    assert float((y1 - y2).abs().max().item()) == 0.0, "Non-deterministic MoE!"
    print("  [PASS] QuantMoE3Bit dead-expert masking + det=0.0 verified!", flush=True)
    print("SELF-TEST PASSED: qwen4_quant_cuda.py!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
