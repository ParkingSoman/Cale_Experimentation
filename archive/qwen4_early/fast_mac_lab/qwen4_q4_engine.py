#!/usr/bin/env python3
"""100% RAM-Resident Native MLX Quant-4 Qwen4-35B-A3B Engine (Apple M5 Metal, ZERO Shard Streaming).

Built for warp-speed local concept testing on a 24 GB Apple M5 Mac:
  - Loads the packed native MLX 4-bit checkpoint (`qwen4_35b_mlx_q4/`) once via `mx.load`
    mmap into unified memory — ZERO SSD shard streaming, ZERO BF16 MoE unpacking!
  - Uses fused hardware 4-bit Metal kernels everywhere:
      * `mx.gather_qmm(..., sorted_indices=True)` for all 256 routed MoE experts
      * `mx.quantized_matmul` for backbone linears & LM head
      * `mlx_lm.models.gated_delta.gated_delta_update(..., mask=valid_mask, use_kernel=True)`
        (native `_gated_delta_kernel_masked` on true left-padded batches!)
      * `mx.fast.scaled_dot_product_attention` with exact per-batch causal + left-pad mask
  - Healthy Teacher PLE Controls built straight in (zero reload to switch!):
      * `"ple_3gram"`        : 0.015B 4-stream trigram PLE absorber (closest local match to PLE=ON)
      * `"ple_3gram_no_s1"`  : 4-stream trigram PLE with Stream 1 (trivia) strictly zeroed
      * `"structural_023"`   : 0.205M Layer-1 Streams {0,2,3} structural PLE (Stream 1 = 0)
      * `"l03_shared"`       : L0-L3 shared_expert scaling [0.5, 0.25, 0.0, 0.0]
      * `"structural_023+l03"`: structural_023 + L0-L3 shared adjustment
      * `"raw_off"`          : unmodified PLE=OFF (diagnostic comparison only)
  - Supports:
      * Fast batched `<think>...</think>` greedy generation (`generate_batched`, 50–90 tok/s!)
      * Single-pass batched hidden-state capture + prefix-layer checkpointing (`capture_traces`)
      * Prefix-skipped causal steering & activation swapping (`run_interventions_from_layer`)
      * Mid-thought causal swap + live continuation (`continue_generation_with_swap`)
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_update

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
KIT_DIR = MAC_DIR / "kit"
P2_DIR = MAC_DIR / "pillar2_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"
DEFAULT_MODEL_DIR = THIS_DIR / "qwen4_35b_mlx_q4"

for _p in (str(P2_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen4_protocol_and_graders as qpg  # noqa: E402
from mlx_qwen4_ops import _topk_router_fp32, mx_clear_cache  # noqa: E402
from mlx_rcm_runtime import (  # noqa: E402
    MlxStructuralStream023PLE,
    load_qwen4_tokenizer,
    qwen4_l2norm,
    qwen4_rmsnorm,
    qwen4_rmsnorm_gated,
)


def peak_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024**3) if sys.platform == "darwin" else ru / (1024**2), 3)


def active_metal_gb() -> float:
    fn = getattr(mx, "get_active_memory", None) or getattr(mx.metal, "get_active_memory", None)
    return round(float(fn()) / (1024**3), 3) if fn is not None else 0.0


# ---------------------------------------------------------------------------
# 1. Native 4-Bit MLX Linear, Embedding, and Fused QuantizedSwitchMoE
# ---------------------------------------------------------------------------

class MlxQLinear(nn.Module):
    """Fused native MLX quantized linear (`mx.quantized_matmul`) or dense BF16 fallback."""

    def __init__(
        self,
        sd: Dict[str, mx.array],
        base_key: str,
        bits: int = 4,
        group_size: int = 64,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        if f"{base_key}.q_weight" in sd:
            self.quantized = True
            self.weight = sd[f"{base_key}.q_weight"]
            self.scales = sd[f"{base_key}.q_scales"].astype(dtype)
            self.biases = sd[f"{base_key}.q_biases"].astype(dtype)
            self.bits = int(bits)
            self.group_size = int(group_size)
        else:
            self.quantized = False
            self.weight = sd[f"{base_key}.weight"].astype(dtype)
            self.scales = None
            self.biases = None
            self.bits = 16
            self.group_size = 0

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            return mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
            )
        return x @ self.weight.T

    def dequant_rows(self, row_ids: mx.array) -> mx.array:
        """Fast O(1) quantized embedding lookup without materializing the full vocab matrix."""
        if self.quantized:
            return mx.dequantize(
                self.weight[row_ids],
                self.scales[row_ids],
                self.biases[row_ids],
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
            )
        return self.weight[row_ids]

    def dequant_full(self) -> mx.array:
        if self.quantized:
            return mx.dequantize(
                self.weight,
                self.scales,
                self.biases,
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
            )
        return self.weight


class MlxQuantizedSwitchMoE(nn.Module):
    """Fused 4-bit/3-bit hardware `mx.gather_qmm` 256-expert MoE (ZERO BF16 unpacking!)."""

    def __init__(
        self,
        gu_w: mx.array,
        gu_s: mx.array,
        gu_b: mx.array,
        dn_w: mx.array,
        dn_s: mx.array,
        dn_b: mx.array,
        bits: int = 4,
        group_size: int = 128,
    ) -> None:
        super().__init__()
        self.gu_w = gu_w
        self.gu_s = gu_s
        self.gu_b = gu_b
        self.dn_w = dn_w
        self.dn_s = dn_s
        self.dn_b = dn_b
        self.bits = int(bits)
        self.group_size = int(group_size)

    def __call__(self, x_flat: mx.array, router_w: mx.array, top_k: int = 8) -> mx.array:
        """Evaluates exact top-8 routed MoE directly in 4-bit hardware (`x_flat: [N, D]`)."""
        ti, tw = _topk_router_fp32(x_flat, router_w, top_k)  # [N, K], [N, K]
        return self.forward_with_routes(x_flat, ti, tw)

    def forward_with_routes(self, x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        N, D = x_flat.shape
        K = int(inds.shape[-1])
        x_exp = mx.expand_dims(x_flat, (-2, -3))  # [N, 1, 1, D]
        do_sort = (N * K) >= 64

        if do_sort:
            flat_idx = inds.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            x_in = x_exp.reshape(N, 1, D)[order // K]  # [N*K, 1, D]
            idx_in = flat_idx[order]
        else:
            x_in = x_exp
            idx_in = inds
            inv_order = None

        gu = mx.gather_qmm(
            x_in,
            self.gu_w,
            self.gu_s,
            self.gu_b,
            rhs_indices=idx_in,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            sorted_indices=do_sort,
        )
        g, u = mx.split(gu, 2, axis=-1)
        act = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(x_flat.dtype)
        dn = mx.gather_qmm(
            act,
            self.dn_w,
            self.dn_s,
            self.dn_b,
            rhs_indices=idx_in,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            sorted_indices=do_sort,
        )
        if do_sort:
            dn = dn[inv_order].reshape(N, K, 1, D)
        dn = dn.squeeze(-2)  # [N, K, D]
        return mx.sum(dn.astype(mx.float32) * weights[:, :, None], axis=1).astype(x_flat.dtype)


# ---------------------------------------------------------------------------
# 2. Local PLE Modules (Exact MLX Ports of ple_stream_3gram & structural_023)
# ---------------------------------------------------------------------------

class MlxPle3GramAbsorber(nn.Module):
    """Exact MLX port of `StreamSeparatedPLEAbsorber` (`ple_stream_3gram_bf16.safetensors`, 25 MB)."""

    def __init__(self, sd: Dict[str, mx.array], prefix: str = "ple_3gram.", dtype: mx.Dtype = mx.bfloat16) -> None:
        super().__init__()
        self.dtype = dtype
        self.proj_e = sd[f"{prefix}proj_e"].astype(dtype)              # [256, D]
        self.proj_h = sd[f"{prefix}proj_h"].astype(dtype)              # [256, D]
        self.proj_bilin_e = sd[f"{prefix}proj_bilin_e"].astype(dtype)  # [128, D]
        self.proj_bilin_h = sd[f"{prefix}proj_bilin_h"].astype(dtype)  # [128, D]
        # Store [HC, F, D] transposed for fast einsum/matmul
        w_st = sd[f"{prefix}w_streams"].astype(dtype)                  # [4, D, 1408]
        self.w_streams_T = mx.transpose(w_st, (0, 2, 1))               # [4, 1408, D]
        self.HC = int(w_st.shape[0])
        self.D = int(w_st.shape[1])

    def __call__(
        self,
        input_ids: mx.array,                   # [B, T] int32
        h_pre: mx.array,                       # [B, T, HC*D]
        embed_fn: Callable[[mx.array], mx.array],
        *,
        left_pads: Optional[mx.array] = None,  # [B] int32 for left-padded prefill
        prev_two_ids: Optional[mx.array] = None,  # [B, 2] int32 for T=1 decode
        zero_stream1: bool = False,
    ) -> mx.array:
        B, T = input_ids.shape
        if T == 1 and prev_two_ids is not None:
            id_m2 = prev_two_ids[:, 0:1]
            id_m1 = prev_two_ids[:, 1:2]
            id_0 = input_ids
        else:
            id_0 = input_ids
            if left_pads is not None:
                # Clamp id_m1 / id_m2 at each sequence's first real token index `left_pads[b]`
                t_pos = mx.arange(T, dtype=mx.int32)[None, :]              # [1, T]
                lp = left_pads[:, None]                                    # [B, 1]
                idx_m1 = mx.maximum(lp, t_pos - 1)
                idx_m2 = mx.maximum(lp, t_pos - 2)
                b_idx = mx.arange(B, dtype=mx.int32)[:, None]
                id_m1 = input_ids[b_idx, idx_m1]
                id_m2 = input_ids[b_idx, idx_m2]
            else:
                id_m1 = mx.concatenate([input_ids[:, :1], input_ids[:, :-1]], axis=1)
                id_m2 = (
                    mx.concatenate([input_ids[:, :1], input_ids[:, :1], input_ids[:, :-2]], axis=1)
                    if T >= 2
                    else id_m1
                )

        e_m2 = embed_fn(id_m2).astype(self.dtype)
        e_m1 = embed_fn(id_m1).astype(self.dtype)
        e_0 = embed_fn(id_0).astype(self.dtype)
        hm = mx.mean(h_pre.reshape(B, T, self.HC, self.D), axis=-2).astype(self.dtype)

        z_m2 = e_m2 @ self.proj_e.T
        z_m1 = e_m1 @ self.proj_e.T
        z_0 = e_0 @ self.proj_e.T
        z_h = hm @ self.proj_h.T

        bh = hm @ self.proj_bilin_h.T
        b0 = e_0 @ self.proj_bilin_e.T
        b1 = e_m1 @ self.proj_bilin_e.T
        b2 = e_m2 @ self.proj_bilin_e.T
        bh_f = bh.astype(mx.float32)
        bh_n = (bh_f * mx.rsqrt(mx.maximum(mx.mean(bh_f * bh_f, axis=-1, keepdims=True), 1e-6)))
        th = mx.tanh(bh_n).astype(self.dtype)
        feat = mx.concatenate([z_m2, z_m1, z_0, z_h, th * b0, th * b1, th * b2], axis=-1)  # [B, T, 1408]

        parts = []
        for s in range(self.HC):
            if zero_stream1 and s == 1:
                parts.append(mx.zeros((B, T, 1, self.D), dtype=self.dtype))
            else:
                parts.append((feat @ self.w_streams_T[s])[:, :, None, :])
        delta = mx.concatenate(parts, axis=-2).reshape(B, T, self.HC * self.D)
        if left_pads is not None and T > 1:
            valid = (mx.arange(T, dtype=mx.int32)[None, :] >= left_pads[:, None])[:, :, None]
            delta = mx.where(valid, delta, mx.zeros_like(delta))
        return h_pre + delta


# ---------------------------------------------------------------------------
# 3. Batched Left-Padded Attention, GatedDeltaNet, HC, SharedExpert
# ---------------------------------------------------------------------------

def apply_partial_rope_batched(
    q: mx.array,          # [B, H_q, T, dh]
    k: mx.array,          # [B, H_kv, T, dh]
    inv_freq: mx.array,   # [rdim // 2] fp32
    pos: mx.array,        # [B, T] int32 or fp32 exact token positions
) -> Tuple[mx.array, mx.array]:
    """Exact per-batch partial RoPE supporting heterogeneous left-padding cleanly."""
    rdim = int(inv_freq.shape[0]) * 2
    freqs = pos.astype(mx.float32)[:, None, :, None] * inv_freq[None, None, None, :]  # [B, 1, T, rdim//2]
    emb = mx.concatenate([freqs, freqs], axis=-1)  # [B, 1, T, rdim]
    cos = mx.cos(emb)
    sin = mx.sin(emb)

    def _apply(x: mx.array) -> mx.array:
        xr = x[..., :rdim].astype(mx.float32)
        xn = x[..., rdim:]
        u1, u2 = mx.split(xr, 2, axis=-1)
        rot = mx.concatenate([-u2, u1], axis=-1)
        xr_rot = (xr * cos + rot * sin).astype(x.dtype)
        return mx.concatenate([xr_rot, xn], axis=-1)

    return _apply(q), _apply(k)


def make_left_pad_attn_mask(
    T_q: int,
    T_k: int,
    left_pads: mx.array,   # [B] int32
    dtype: mx.Dtype,
) -> mx.array:
    """Additive `[B, 1, T_q, T_k]` mask: real queries attend causally ONLY to `j >= left_pads[b]`."""
    lp = left_pads[:, None, None]  # [B, 1, 1]
    j = mx.arange(T_k, dtype=mx.int32)[None, None, :]  # [1, 1, T_k]
    if T_q == 1:
        keep = j >= lp  # [B, 1, T_k]
    else:
        i = mx.arange(T_q, dtype=mx.int32)[None, :, None] + (T_k - T_q)  # [1, T_q, 1]
        # Allow padded query rows to attend to themselves so softmax never sees all -inf (zero NaN!)
        keep = ((j <= i) & (j >= lp)) | (j == i)
    zero = mx.array(0.0, dtype=dtype)
    neg = mx.array(-1e9, dtype=dtype)
    return mx.where(keep[:, None, :, :], zero, neg)


class MlxQ4GatedResidual(nn.Module):
    def __init__(
        self,
        sd: Dict[str, mx.array],
        prefix: str,
        hc_count: int,
        hidden_size: int,
        eps: float,
        use_combine: bool,
        bb_bits: int,
        bb_gs: int,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.hc_norm_w = sd[f"{prefix}hc_norm.weight"].astype(dtype)
        self.down = MlxQLinear(sd, f"{prefix}input_mix_weight_down", bb_bits, bb_gs, dtype)
        self.up = MlxQLinear(sd, f"{prefix}input_mix_weight_up", bb_bits, bb_gs, dtype)
        self.inj = (
            MlxQLinear(sd, f"{prefix}block_inject_weight", bb_bits, bb_gs, dtype)
            if use_combine
            else None
        )

    def __call__(self, h: mx.array) -> Any:
        B, T, _ = h.shape
        HC, D = self.hc_count, self.hidden_size
        h_norm = qwen4_rmsnorm(h, self.hc_norm_w, eps=self.eps, group_size=D)
        mix_hid = nn.silu(self.down(h_norm) / float(HC))
        mix_w = mx.sigmoid(self.up(mix_hid)).reshape(B, T, HC, D)
        mixed = mx.mean(mix_w * h_norm.reshape(B, T, HC, D), axis=-2)
        if self.inj is None:
            return mixed
        inj = 2.0 * mx.sigmoid(self.inj(h_norm) / float(HC))
        return mixed, h, inj


class MlxQ4GatedDeltaNet(nn.Module):
    def __init__(
        self,
        sd: Dict[str, mx.array],
        prefix: str,
        cfg: Dict[str, Any],
        bb_bits: int,
        bb_gs: int,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.head_k_dim = int(cfg["linear_key_head_dim"])
        self.head_v_dim = int(cfg["linear_value_head_dim"])
        self.num_k_heads = int(cfg["linear_num_key_heads"])
        self.conv_kernel_size = int(cfg.get("linear_conv_kernel_dim", 4))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.norm_activation = str(cfg.get("output_gate_type") or cfg.get("hidden_act", "silu"))

        self.A_log = sd[f"{prefix}A_log"].astype(mx.float32)
        self.dt_bias = sd[f"{prefix}dt_bias"].astype(mx.float32)
        self.num_v_heads = int(self.A_log.shape[0])
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim

        self.in_proj_qkv = MlxQLinear(sd, f"{prefix}in_proj_qkv", bb_bits, bb_gs, dtype)
        self.in_proj_z = MlxQLinear(sd, f"{prefix}in_proj_z", bb_bits, bb_gs, dtype)
        self.in_proj_a = MlxQLinear(sd, f"{prefix}in_proj_a", bb_bits, bb_gs, dtype)
        self.in_proj_b = MlxQLinear(sd, f"{prefix}in_proj_b", bb_bits, bb_gs, dtype)
        self.out_proj = MlxQLinear(sd, f"{prefix}out_proj", bb_bits, bb_gs, dtype)
        self.norm_w = sd[f"{prefix}norm.weight"].astype(dtype)

        cw = sd[f"{prefix}conv1d.weight"].astype(dtype)  # [C, 1, K]
        self._conv1d_w_mlx = mx.transpose(cw, (0, 2, 1))  # [C, K, 1]
        self._conv1d_w_taps = cw[:, 0, :].T.astype(mx.float32)  # [K, C]

    def __call__(
        self,
        x: mx.array,
        valid_mask: Optional[mx.array] = None,  # [B, T] bool (True for real tokens, False for left-pad)
        cache_slot: Optional[Dict[str, Any]] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x)
        if valid_mask is not None and T > 1:
            # Zero left-padded positions BEFORE causal conv1d so first real token sees exact [0,0,0,qkv]!
            qkv = mx.where(valid_mask[:, :, None], qkv, mx.zeros_like(qkv))
        z = self.in_proj_z(x).reshape(B, T, self.num_v_heads, self.head_v_dim)
        a = self.in_proj_a(x)
        b = self.in_proj_b(x)

        n_keep = self.conv_kernel_size - 1
        if cache_slot is not None and cache_slot.get("conv_state") is not None:
            conv_state = cache_slot["conv_state"]
        else:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=x.dtype)

        conv_in = mx.concatenate([conv_state, qkv], axis=1)
        if cache_slot is not None:
            cache_slot["conv_state"] = conv_in[:, -n_keep:, :]

        if T == 1:
            conv_raw = mx.sum(conv_in.astype(mx.float32) * self._conv1d_w_taps[None, :, :], axis=1, keepdims=True)
            conv_out = nn.silu(conv_raw).astype(x.dtype)
        else:
            conv_raw = mx.conv1d(conv_in, self._conv1d_w_mlx, stride=1, padding=0, groups=self.conv_dim)
            conv_out = nn.silu(conv_raw.astype(mx.float32)).astype(x.dtype)

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = qwen4_l2norm(q.reshape(B, T, self.num_k_heads, self.head_k_dim), eps=1e-6) * (self.head_k_dim ** -0.5)
        k = qwen4_l2norm(k.reshape(B, T, self.num_k_heads, self.head_k_dim), eps=1e-6)
        v = v.reshape(B, T, self.num_v_heads, self.head_v_dim)

        rec_state = cache_slot.get("rec_state") if cache_slot is not None else None
        use_metal_k = (self.head_k_dim >= 32) and (self.head_k_dim % 32 == 0)
        out, new_state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state=rec_state,
            mask=valid_mask if (valid_mask is not None and T > 1) else None,
            use_kernel=use_metal_k,
        )
        if cache_slot is not None:
            cache_slot["rec_state"] = new_state

        out_normed = qwen4_rmsnorm_gated(out, z, self.norm_w, eps=self.eps, activation=self.norm_activation)
        return self.out_proj(out_normed.reshape(B, T, self.value_dim))


class MlxQ4FullAttention(nn.Module):
    def __init__(
        self,
        sd: Dict[str, mx.array],
        prefix: str,
        cfg: Dict[str, Any],
        bb_bits: int,
        bb_gs: int,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.scaling = float(self.head_dim ** -0.5)
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.q_proj = MlxQLinear(sd, f"{prefix}q_proj", bb_bits, bb_gs, dtype)
        self.k_proj = MlxQLinear(sd, f"{prefix}k_proj", bb_bits, bb_gs, dtype)
        self.v_proj = MlxQLinear(sd, f"{prefix}v_proj", bb_bits, bb_gs, dtype)
        self.o_proj = MlxQLinear(sd, f"{prefix}o_proj", bb_bits, bb_gs, dtype)
        self.q_norm_w = sd[f"{prefix}q_norm.weight"].astype(dtype)
        self.k_norm_w = sd[f"{prefix}k_norm.weight"].astype(dtype)

    def __call__(
        self,
        x: mx.array,
        inv_freq: mx.array,
        pos: mx.array,                              # [B, T] exact positions
        attn_mask: Optional[mx.array] = None,       # [B, 1, T_q, T_k] or None
        cache_slot: Optional[Dict[str, Any]] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        H, H_kv, dh = self.num_heads, self.num_kv_heads, self.head_dim

        qg = self.q_proj(x).reshape(B, T, H, 2 * dh)
        q, gate = mx.split(qg, 2, axis=-1)
        gate = gate.reshape(B, T, H * dh)

        q = qwen4_rmsnorm(q, self.q_norm_w, eps=self.eps).transpose(0, 2, 1, 3)
        k = qwen4_rmsnorm(self.k_proj(x).reshape(B, T, H_kv, dh), self.k_norm_w, eps=self.eps).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, H_kv, dh).transpose(0, 2, 1, 3)

        q, k = apply_partial_rope_batched(q, k, inv_freq, pos)

        if cache_slot is not None:
            if cache_slot.get("k") is not None:
                k = mx.concatenate([cache_slot["k"], k], axis=2)
                v = mx.concatenate([cache_slot["v"], v], axis=2)
            cache_slot["k"] = k
            cache_slot["v"] = v

        mask_arg: Any = attn_mask if attn_mask is not None else ("causal" if T > 1 else None)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask_arg)
        ao_flat = attn_out.transpose(0, 2, 1, 3).reshape(B, T, H * dh)
        gated = (ao_flat.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        return self.o_proj(gated)


class MlxQ4SharedExpert(nn.Module):
    def __init__(
        self,
        sd: Dict[str, mx.array],
        prefix: str,
        bb_bits: int,
        bb_gs: int,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.gate_proj = MlxQLinear(sd, f"{prefix}shared_expert.gate_proj", bb_bits, bb_gs, dtype)
        self.up_proj = MlxQLinear(sd, f"{prefix}shared_expert.up_proj", bb_bits, bb_gs, dtype)
        self.down_proj = MlxQLinear(sd, f"{prefix}shared_expert.down_proj", bb_bits, bb_gs, dtype)
        self.gate_w = MlxQLinear(sd, f"{prefix}shared_expert_gate", bb_bits, bb_gs, dtype)

    def __call__(self, x_flat: mx.array) -> mx.array:
        mid = (nn.silu(self.gate_proj(x_flat).astype(mx.float32)) * self.up_proj(x_flat).astype(mx.float32)).astype(x_flat.dtype)
        dn = self.down_proj(mid)
        g = mx.sigmoid(self.gate_w(x_flat).astype(mx.float32))
        return (g * dn.astype(mx.float32)).astype(x_flat.dtype)


class MlxQ4Layer(nn.Module):
    def __init__(
        self,
        L: int,
        bb_sd: Dict[str, mx.array],
        moe_sd: Dict[str, mx.array],
        cfg: Dict[str, Any],
        bb_bits: int,
        bb_gs: int,
        moe_bits: int,
        moe_gs: int,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.L = int(L)
        self.layer_type = str(cfg["layer_types"][L])
        D = int(cfg["hidden_size"])
        HC = int(cfg["hc_count"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        pfx = f"model.language_model.layers.{L}."

        self.attn_hc = MlxQ4GatedResidual(bb_sd, f"{pfx}attn_hyper_connection.", HC, D, eps, True, bb_bits, bb_gs, dtype)
        self.mlp_hc = MlxQ4GatedResidual(bb_sd, f"{pfx}mlp_hyper_connection.", HC, D, eps, True, bb_bits, bb_gs, dtype)

        if self.layer_type == "linear_attention":
            self.linear_attn = MlxQ4GatedDeltaNet(bb_sd, f"{pfx}linear_attn.", cfg, bb_bits, bb_gs, dtype)
            self.self_attn = None
        else:
            self.linear_attn = None
            self.self_attn = MlxQ4FullAttention(bb_sd, f"{pfx}self_attn.", cfg, bb_bits, bb_gs, dtype)

        self.shared_expert = MlxQ4SharedExpert(bb_sd, f"{pfx}mlp.", bb_bits, bb_gs, dtype)
        self.router_w = bb_sd[f"{pfx}mlp.gate.weight"].astype(dtype)
        mpfx = f"L{L:02d}"
        self.moe = MlxQuantizedSwitchMoE(
            moe_sd[f"{mpfx}.gate_up.w"],
            moe_sd[f"{mpfx}.gate_up.s"].astype(dtype),
            moe_sd[f"{mpfx}.gate_up.b"].astype(dtype),
            moe_sd[f"{mpfx}.down.w"],
            moe_sd[f"{mpfx}.down.s"].astype(dtype),
            moe_sd[f"{mpfx}.down.b"].astype(dtype),
            bits=moe_bits,
            group_size=moe_gs,
        )


# ---------------------------------------------------------------------------
# 4. Resident Qwen4-35B-A3B Quant-4 Engine
# ---------------------------------------------------------------------------

L03_SHARED_SCALES: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}


class Qwen4Q4ResidentEngine:
    """100% RAM-resident MLX Quant-4 Qwen4-35B-A3B engine (ZERO shard streaming!)."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        ple_mode: str = "ple_3gram",
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        try:
            mx.set_cache_limit(128 * 1024 * 1024)
        except Exception:
            pass

        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.dtype = dtype
        self.ple_mode = str(ple_mode)
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = raw_cfg.get("text_config", raw_cfg)

        self.R = int(self.text_cfg["num_hidden_layers"])
        self.D = int(self.text_cfg["hidden_size"])
        self.HC = int(self.text_cfg["hc_count"])
        self.eps = float(self.text_cfg.get("rms_norm_eps", 1e-6))

        rotary_dim = int(int(self.text_cfg["head_dim"]) * float(self.text_cfg.get("partial_rotary_factor", 0.25)))
        rope_theta = float(self.text_cfg.get("rope_parameters", {}).get("rope_theta", 10_000_000.0))
        self.inv_freq = (1.0 / (rope_theta ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / float(rotary_dim)))).astype(mx.float32)

        self.tok = load_qwen4_tokenizer(KIT_DIR / "tokenizer")
        self.stop_ids = set(int(s) for s in qpg.QWEN4_STOP_IDS)

        bb_bits = int(self.manifest["backbone"]["bb_bits"])
        bb_gs = int(self.manifest["backbone"]["bb_group_size"])
        moe_gs = int(self.manifest["moe"]["moe_group_size"])
        moe_bits_per_layer = [int(b) for b in self.manifest["moe"]["moe_bits_per_layer"]]

        bb_sd = mx.load(str(self.model_dir / "backbone_q4.safetensors"))
        self.embed = MlxQLinear(bb_sd, "model.language_model.embed_tokens", bb_bits, bb_gs, dtype)
        self.lm_head = MlxQLinear(bb_sd, "lm_head", bb_bits, bb_gs, dtype)
        self.final_mixer = MlxQ4GatedResidual(
            bb_sd, "model.language_model.hyper_connection_mixer.", self.HC, self.D, self.eps, False, bb_bits, bb_gs, dtype
        )
        self.structural_ple023 = (
            MlxStructuralStream023PLE(bb_sd, "structural_ple023.", dtype)
            if "structural_ple023.x_mean" in bb_sd
            else None
        )
        self.ple_3gram = (
            MlxPle3GramAbsorber(bb_sd, "ple_3gram.", dtype)
            if "ple_3gram.proj_e" in bb_sd
            else None
        )

        # Load all 4 MoE safetensors chunks directly into unified memory via mmap (zero streaming!)
        moe_chunks: List[Dict[str, mx.array]] = []
        chunk_lookup: Dict[int, Dict[str, mx.array]] = {}
        for ch in self.manifest["moe"]["chunks"]:
            sd_c = mx.load(str(self.model_dir / ch["file"]))
            moe_chunks.append(sd_c)
            L0, L1 = int(ch["layers"][0]), int(ch["layers"][1])
            for L in range(L0, L1 + 1):
                chunk_lookup[L] = sd_c

        self.layers = [
            MlxQ4Layer(L, bb_sd, chunk_lookup[L], self.text_cfg, bb_bits, bb_gs, moe_bits_per_layer[L], moe_gs, dtype)
            for L in range(self.R)
        ]
        del bb_sd, moe_chunks, chunk_lookup
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Qwen4-Q4 RESIDENT] Loaded {self.R}L ({self.manifest['total_size_gib']:.2f} GiB Q4, "
            f"ple_mode={self.ple_mode}) in {self.load_s}s | RSS={peak_rss_gb()} GB | Metal={active_metal_gb()} GB",
            flush=True,
        )

    def set_ple_mode(self, ple_mode: str) -> None:
        valid = {"ple_3gram", "ple_3gram_no_s1", "structural_023", "l03_shared", "structural_023+l03", "raw_off"}
        if ple_mode not in valid:
            raise ValueError(f"Unknown ple_mode={ple_mode!r}, expected one of {sorted(valid)}")
        self.ple_mode = ple_mode

    def encode_prompt(self, text: str, reasoning_effort: str = "off") -> List[int]:
        return list(qpg.encode_qwen4_user_ids(self.tok, text, reasoning_effort=reasoning_effort))

    def token_id_for_word(self, word: str) -> int:
        ids = self.tok.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Empty token for {word!r}")
        return int(ids[0])

    def _left_pad_batch(self, seqs: Sequence[Sequence[int]]) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        """Left-pads sequences so every sequence ends at `T_max - 1` with exact per-seq positions."""
        B = len(seqs)
        lens = [len(s) for s in seqs]
        T_max = max(lens)
        arr = np.zeros((B, T_max), dtype=np.int32)
        lps = np.zeros((B,), dtype=np.int32)
        for b, s in enumerate(seqs):
            lp = T_max - len(s)
            lps[b] = lp
            arr[b, lp:] = np.asarray(s, dtype=np.int32)
        ids_mx = mx.array(arr, dtype=mx.int32)
        lp_mx = mx.array(lps, dtype=mx.int32)
        t_idx = mx.arange(T_max, dtype=mx.int32)[None, :]
        valid_mask = t_idx >= lp_mx[:, None]
        pos = mx.maximum(mx.array(0, dtype=mx.int32), t_idx - lp_mx[:, None])
        return ids_mx, lp_mx, valid_mask, pos

    def _apply_l1_ple(
        self,
        h: mx.array,
        input_ids: mx.array,
        left_pads: Optional[mx.array],
        prev_two_ids: Optional[mx.array],
    ) -> mx.array:
        pm = self.ple_mode
        if pm in ("raw_off", "l03_shared"):
            return h
        if pm in ("structural_023", "structural_023+l03") and self.structural_ple023 is not None:
            return self.structural_ple023(h, self.HC, self.D)
        if pm in ("ple_3gram", "ple_3gram_no_s1") and self.ple_3gram is not None:
            return self.ple_3gram(
                input_ids,
                h,
                self.embed.dequant_rows,
                left_pads=left_pads,
                prev_two_ids=prev_two_ids,
                zero_stream1=(pm == "ple_3gram_no_s1"),
            )
        return h

    def _shared_scale(self, L: int) -> float:
        if self.ple_mode in ("l03_shared", "structural_023+l03") and L in L03_SHARED_SCALES:
            return L03_SHARED_SCALES[L]
        return 1.0

    def _run_layer(
        self,
        L: int,
        h: mx.array,
        valid_mask: Optional[mx.array],
        pos: mx.array,
        attn_mask: Optional[mx.array],
        cache_slot: Optional[Dict[str, Any]] = None,
        *,
        use_attn: bool = True,
        use_shared: bool = True,
        use_moe: bool = True,
        hook_after_layer: Optional[Callable[[int, mx.array], mx.array]] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Runs one decoder layer on `[B, T, HC*D]`. Returns `(h_next, a_out)`."""
        B, T, _ = h.shape
        lay = self.layers[L]
        a_in, h_pass_a, a_inj = lay.attn_hc(h)
        if use_attn:
            if lay.linear_attn is not None:
                a_out = lay.linear_attn(a_in, valid_mask=valid_mask, cache_slot=cache_slot)
            else:
                assert lay.self_attn is not None
                a_out = lay.self_attn(a_in, self.inv_freq, pos=pos, attn_mask=attn_mask, cache_slot=cache_slot)
            h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, self.HC * self.D)
        else:
            a_out = mx.zeros((B, T, self.D), dtype=self.dtype)
            h_pa = h_pass_a

        m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
        if use_shared or use_moe:
            m_flat = m_in.reshape(B * T, self.D)
            sh_sc = self._shared_scale(L)
            if use_shared and sh_sc > 0.0:
                sh_o = lay.shared_expert(m_flat).astype(mx.float32)
                if sh_sc != 1.0:
                    sh_o = sh_o * float(sh_sc)
            else:
                sh_o = None
            moe_o = lay.moe(m_flat, lay.router_w).astype(mx.float32) if use_moe else None
            if sh_o is not None and moe_o is not None:
                m_out = (sh_o + moe_o).astype(self.dtype).reshape(B, T, self.D)
            elif sh_o is not None:
                m_out = sh_o.astype(self.dtype).reshape(B, T, self.D)
            elif moe_o is not None:
                m_out = moe_o.astype(self.dtype).reshape(B, T, self.D)
            else:
                m_out = mx.zeros((B, T, self.D), dtype=self.dtype)
            h_next = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, self.HC * self.D)
        else:
            h_next = h_pass_m

        if hook_after_layer is not None:
            h_next = hook_after_layer(L, h_next)
        return h_next, a_out

    def forward_logits_batched(
        self,
        seqs: Sequence[Sequence[int]],
        *,
        batch_size: int = 32,
        record_last_h: bool = False,
        checkpoint_layer: Optional[int] = None,
        hook_after_layer: Optional[Callable[[int, mx.array, int, int], mx.array]] = None,
        use_attn: bool = True,
        use_shared: bool = True,
        use_moe: bool = True,
    ) -> Dict[str, Any]:
        """True batched resident Q4 forward pass across `seqs` (length-bucketed for max speed!)."""
        N = len(seqs)
        # Sort by sequence length to minimize padding waste, then restore exact original order!
        order = sorted(range(N), key=lambda i: len(seqs[i]))
        logits_all: Optional[np.ndarray] = None
        h_last_all = np.zeros((N, self.R, self.D), dtype=np.float32) if record_last_h else None
        ckpt_states: Dict[int, np.ndarray] = {}  # orig_idx -> [T_orig, HC*D] fp16

        for b0 in range(0, N, batch_size):
            idxs = order[b0 : b0 + batch_size]
            batch_seqs = [seqs[i] for i in idxs]
            ids_mx, lp_mx, valid_mask, pos = self._left_pad_batch(batch_seqs)
            B, T_max = ids_mx.shape
            attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, self.dtype)

            e = self.embed.dequant_rows(ids_mx).astype(self.dtype)
            h = mx.tile(e, (1, 1, self.HC))

            h_rec_batch = []
            for L in range(self.R):
                if L == 1:
                    h = self._apply_l1_ple(h, ids_mx, lp_mx, None)
                hk = (lambda l_i, h_cur: hook_after_layer(l_i, h_cur, b0, b0 + B)) if hook_after_layer else None
                h, _ = self._run_layer(
                    L, h, valid_mask, pos, attn_mask, cache_slot=None,
                    use_attn=use_attn, use_shared=use_shared, use_moe=use_moe, hook_after_layer=hk,
                )
                if record_last_h:
                    h_rec_batch.append(mx.mean(h[:, -1, :].reshape(B, self.HC, self.D).astype(mx.float32), axis=1))
                if checkpoint_layer is not None and L == checkpoint_layer:
                    mx.eval(h)
                    h_np = np.array(h.astype(mx.float16))
                    for bi, orig_i in enumerate(idxs):
                        lp = int(T_max - len(seqs[orig_i]))
                        ckpt_states[orig_i] = h_np[bi, lp:].copy()
                # Evaluate every layer so intermediate Metal buffers never pile up past 14.2 GB!
                mx.eval(h)

            h_fin = self.final_mixer(h[:, -1:, :])
            lg = self.lm_head(h_fin)[:, 0, :].astype(mx.float32)
            if record_last_h:
                h_stk = mx.stack(h_rec_batch, axis=1)  # [B, R, D]
                mx.eval(lg, h_stk)
                h_stk_np = np.array(h_stk, dtype=np.float32)
                for bi, orig_i in enumerate(idxs):
                    h_last_all[orig_i] = h_stk_np[bi]
            else:
                mx.eval(lg)

            lg_np = np.array(lg, dtype=np.float32)
            if logits_all is None:
                logits_all = np.zeros((N, lg_np.shape[-1]), dtype=np.float32)
            for bi, orig_i in enumerate(idxs):
                logits_all[orig_i] = lg_np[bi]
            del h, e, lg, attn_mask
            mx_clear_cache()

        return {
            "logits": logits_all,
            "h_last": h_last_all,
            "ckpt_states": ckpt_states if checkpoint_layer is not None else None,
        }

    def run_from_checkpoint_batched(
        self,
        ckpt_states: Sequence[np.ndarray],   # list of [T_i, HC*D] fp16 states AFTER layer `start_layer - 1`
        start_layer: int,
        deltas_per_job: Sequence[Dict[int, np.ndarray]],  # job -> {L: [D] delta added to last token after L}
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Prefix-skipped causal intervention runner: skips `L00..L_{start-1}` completely (`0.0s`)!"""
        N = len(ckpt_states)
        order = sorted(range(N), key=lambda i: ckpt_states[i].shape[0])
        logits_all: Optional[np.ndarray] = None

        for b0 in range(0, N, batch_size):
            idxs = order[b0 : b0 + batch_size]
            B = len(idxs)
            lens = [int(ckpt_states[i].shape[0]) for i in idxs]
            T_max = max(lens)
            h_arr = np.zeros((B, T_max, self.HC * self.D), dtype=np.float16)
            lps = np.zeros((B,), dtype=np.int32)
            for bi, orig_i in enumerate(idxs):
                lp = T_max - lens[bi]
                lps[bi] = lp
                h_arr[bi, lp:] = ckpt_states[orig_i]

            h = mx.array(h_arr).astype(self.dtype)
            lp_mx = mx.array(lps, dtype=mx.int32)
            t_idx = mx.arange(T_max, dtype=mx.int32)[None, :]
            valid_mask = t_idx >= lp_mx[:, None]
            pos = mx.maximum(mx.array(0, dtype=mx.int32), t_idx - lp_mx[:, None])
            attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, self.dtype)

            for L in range(start_layer, self.R):
                h, _ = self._run_layer(L, h, valid_mask, pos, attn_mask, cache_slot=None)
                # Apply any per-job last-token deltas scheduled at layer L (broadcast across HC streams!)
                has_any = any(L in deltas_per_job[orig_i] for orig_i in idxs)
                if has_any:
                    d_np = np.zeros((B, 1, self.D), dtype=np.float32)
                    for bi, orig_i in enumerate(idxs):
                        if L in deltas_per_job[orig_i]:
                            d_np[bi, 0] = deltas_per_job[orig_i][L]
                    d_hc = mx.tile(mx.array(d_np, dtype=mx.float32), (1, 1, self.HC))
                    h_last_new = (h[:, -1:, :].astype(mx.float32) + d_hc).astype(self.dtype)
                    h = mx.concatenate([h[:, :-1, :], h_last_new], axis=1)
                mx.eval(h)

            h_fin = self.final_mixer(h[:, -1:, :])
            lg = self.lm_head(h_fin)[:, 0, :].astype(mx.float32)
            mx.eval(lg)
            lg_np = np.array(lg, dtype=np.float32)
            if logits_all is None:
                logits_all = np.zeros((N, lg_np.shape[-1]), dtype=np.float32)
            for bi, orig_i in enumerate(idxs):
                logits_all[orig_i] = lg_np[bi]
            del h, lg, attn_mask
            mx_clear_cache()

        assert logits_all is not None
        return logits_all

    def generate_batched(
        self,
        seqs: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 160,
        batch_size: int = 4,
        prefill_deltas: Optional[Sequence[Dict[int, np.ndarray]]] = None,
        stop_after_think_tokens: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Blazing-fast batched greedy `<think>` + answer generation with O(1) KV & DeltaNet caches."""
        N = len(seqs)
        order = sorted(range(N), key=lambda i: len(seqs[i]))
        results: List[Optional[Dict[str, Any]]] = [None] * N
        think_close_id = int(qpg.QWEN4_THINK_C_ID)

        for b0 in range(0, N, batch_size):
            idxs = order[b0 : b0 + batch_size]
            B = len(idxs)
            batch_seqs = [seqs[i] for i in idxs]
            ids_mx, lp_mx, valid_mask, pos = self._left_pad_batch(batch_seqs)
            T_max = int(ids_mx.shape[1])
            attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, self.dtype)
            cache: List[Dict[str, Any]] = [{} for _ in range(self.R)]

            t_pre0 = time.perf_counter()
            e = self.embed.dequant_rows(ids_mx).astype(self.dtype)
            h = mx.tile(e, (1, 1, self.HC))
            for L in range(self.R):
                if L == 1:
                    h = self._apply_l1_ple(h, ids_mx, lp_mx, None)
                h, _ = self._run_layer(L, h, valid_mask, pos, attn_mask, cache_slot=cache[L])
                if prefill_deltas is not None and any(L in prefill_deltas[orig_i] for orig_i in idxs):
                    d_np = np.zeros((B, 1, self.D), dtype=np.float32)
                    for bi, orig_i in enumerate(idxs):
                        if L in prefill_deltas[orig_i]:
                            d_np[bi, 0] = prefill_deltas[orig_i][L]
                    d_hc = mx.tile(mx.array(d_np, dtype=mx.float32), (1, 1, self.HC))
                    h = mx.concatenate([h[:, :-1, :], (h[:, -1:, :].astype(mx.float32) + d_hc).astype(self.dtype)], axis=1)
                mx.eval(h)

            h_fin = self.final_mixer(h[:, -1:, :])
            lg = self.lm_head(h_fin)[:, 0, :]
            next_tok = mx.argmax(lg, axis=-1).astype(mx.int32)
            mx.eval(next_tok)
            prefill_s = time.perf_counter() - t_pre0

            # Track prev_two_ids for exact T=1 3-gram PLE continuity (clamped to first real token!)
            b_idx = mx.arange(B, dtype=mx.int32)
            p_m2 = mx.maximum(lp_mx, mx.array(T_max - 2, dtype=mx.int32))
            p_m1 = mx.array([T_max - 1] * B, dtype=mx.int32)
            prev_two = mx.stack([ids_mx[b_idx, p_m2], ids_mx[b_idx, p_m1]], axis=1)

            cur_toks = [int(x) for x in np.array(next_tok).tolist()]
            gen_lists: List[List[int]] = [[] for _ in range(B)]
            done = [False] * B
            stop_reasons = ["cap_hit"] * B
            post_think_cnt = [-1] * B
            cur_lens = mx.array([len(s) for s in batch_seqs], dtype=mx.int32)
            T_kv = T_max

            t_dec0 = time.perf_counter()
            for step in range(max_new_tokens):
                for bi in range(B):
                    if not done[bi]:
                        tid = cur_toks[bi]
                        if tid in self.stop_ids:
                            done[bi] = True
                            stop_reasons[bi] = "eos"
                        else:
                            gen_lists[bi].append(tid)
                            if tid == think_close_id:
                                post_think_cnt[bi] = 0
                            elif post_think_cnt[bi] >= 0:
                                post_think_cnt[bi] += 1
                                if stop_after_think_tokens is not None and post_think_cnt[bi] >= stop_after_think_tokens:
                                    done[bi] = True
                                    stop_reasons[bi] = "post_think_stop"
                if all(done) or (step + 1 >= max_new_tokens):
                    break

                x_step = mx.array(cur_toks, dtype=mx.int32)[:, None]  # [B, 1]
                pos_step = (cur_lens + step)[:, None]                 # [B, 1]
                T_kv += 1
                step_mask = make_left_pad_attn_mask(1, T_kv, lp_mx, self.dtype)

                e_t = self.embed.dequant_rows(x_step).astype(self.dtype)
                h_t = mx.tile(e_t, (1, 1, self.HC))
                for L in range(self.R):
                    if L == 1:
                        h_t = self._apply_l1_ple(h_t, x_step, None, prev_two)
                    h_t, _ = self._run_layer(L, h_t, None, pos_step, step_mask, cache_slot=cache[L])

                h_fin_t = self.final_mixer(h_t)
                lg_t = self.lm_head(h_fin_t)[:, 0, :]
                nt = mx.argmax(lg_t, axis=-1).astype(mx.int32)
                prev_two = mx.concatenate([prev_two[:, 1:2], x_step], axis=1)
                mx.eval(nt, prev_two)
                cur_toks = [int(x) for x in np.array(nt).tolist()]

            dec_s = max(1e-6, time.perf_counter() - t_dec0)
            tot_gen = sum(len(g) for g in gen_lists)
            for bi, orig_i in enumerate(idxs):
                text = self.tok.decode(gen_lists[bi], skip_special_tokens=False)
                results[orig_i] = {
                    "gen_ids": gen_lists[bi],
                    "text": text,
                    "n_gen": len(gen_lists[bi]),
                    "stop_reason": stop_reasons[bi],
                    "prefill_s": round(prefill_s, 3),
                    "decode_s": round(dec_s, 3),
                    "batch_tok_per_s": round(tot_gen / dec_s, 1),
                }
            print(
                f"    [gen {min(N, b0 + B):3d}/{N}] {tot_gen / dec_s:5.1f} tok/s ({dec_s:.1f}s) | Metal={active_metal_gb():.2f}GB",
                flush=True,
            )
            del cache, h, e
            mx_clear_cache()

        return [r for r in results if r is not None]

    def capture_mlp_free_lane1(
        self,
        seqs: Sequence[Sequence[int]],
        *,
        batch_size: int = 16,
    ) -> Dict[str, Any]:
        """Strictly MLP-free Lane-1 addressing capture (`use_shared=False, use_moe=False` at ALL 40 layers!).

        ZERO MLP or MoE neurons ever execute. Captures ONLY:
          - FullAttn causal attention weights `alpha[L]` (`[N, H_q, T_max, T_max]` fp16)
          - DeltaNet addressing keys/queries/gates `(q, k, a, b)` per layer (fp16)
        Used strictly for Two-Lane addressing ('who looks at whom') with zero reasoning smuggling.
        """
        N = len(seqs)
        T_max = max(len(s) for s in seqs)
        fa_layers = [L for L in range(self.R) if self.layers[L].self_attn is not None]
        dn_layers = [L for L in range(self.R) if self.layers[L].linear_attn is not None]
        H_q = int(self.text_cfg["num_attention_heads"])
        H_k = int(self.text_cfg["linear_num_key_heads"])
        d_k = int(self.text_cfg["linear_key_head_dim"])
        H_v = int(self.layers[dn_layers[0]].linear_attn.num_v_heads)

        fa_alpha: Dict[int, np.ndarray] = {L: np.zeros((N, H_q, T_max, T_max), dtype=np.float16) for L in fa_layers}
        dn_q: Dict[int, np.ndarray] = {L: np.zeros((N, T_max, H_k, d_k), dtype=np.float16) for L in dn_layers}
        dn_k: Dict[int, np.ndarray] = {L: np.zeros((N, T_max, H_k, d_k), dtype=np.float16) for L in dn_layers}
        dn_a: Dict[int, np.ndarray] = {L: np.zeros((N, T_max, H_v), dtype=np.float16) for L in dn_layers}
        dn_b: Dict[int, np.ndarray] = {L: np.zeros((N, T_max, H_v), dtype=np.float16) for L in dn_layers}
        left_pads_all = np.zeros((N,), dtype=np.int32)

        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            sub_seqs = seqs[b0:b1]
            B = len(sub_seqs)
            arr = np.zeros((B, T_max), dtype=np.int32)
            lps = np.zeros((B,), dtype=np.int32)
            for bi, s in enumerate(sub_seqs):
                lp = T_max - len(s)
                lps[bi] = lp
                arr[bi, lp:] = np.asarray(s, dtype=np.int32)
            left_pads_all[b0:b1] = lps
            ids_mx = mx.array(arr, dtype=mx.int32)
            lp_mx = mx.array(lps, dtype=mx.int32)
            t_idx = mx.arange(T_max, dtype=mx.int32)[None, :]
            valid_mask = t_idx >= lp_mx[:, None]
            pos = mx.maximum(mx.array(0, dtype=mx.int32), t_idx - lp_mx[:, None])
            attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, self.dtype)

            e = self.embed.dequant_rows(ids_mx).astype(self.dtype)
            h = mx.tile(e, (1, 1, self.HC))
            for L in range(self.R):
                if L == 1:
                    h = self._apply_l1_ple(h, ids_mx, lp_mx, None)
                lay = self.layers[L]
                a_in, h_pass_a, a_inj = lay.attn_hc(h)
                if lay.linear_attn is not None:
                    dn = lay.linear_attn
                    qkv = dn.in_proj_qkv(a_in)
                    qkv = mx.where(valid_mask[:, :, None], qkv, mx.zeros_like(qkv))
                    z = dn.in_proj_z(a_in).reshape(B, T_max, dn.num_v_heads, dn.head_v_dim)
                    a = dn.in_proj_a(a_in)
                    b = dn.in_proj_b(a_in)
                    conv_in = mx.concatenate([mx.zeros((B, dn.conv_kernel_size - 1, dn.conv_dim), dtype=a_in.dtype), qkv], axis=1)
                    conv_out = nn.silu(mx.conv1d(conv_in, dn._conv1d_w_mlx, stride=1, padding=0, groups=dn.conv_dim).astype(mx.float32)).astype(a_in.dtype)
                    q, k, v = mx.split(conv_out, [dn.key_dim, 2 * dn.key_dim], axis=-1)
                    q = qwen4_l2norm(q.reshape(B, T_max, dn.num_k_heads, dn.head_k_dim), eps=1e-6) * (dn.head_k_dim ** -0.5)
                    k = qwen4_l2norm(k.reshape(B, T_max, dn.num_k_heads, dn.head_k_dim), eps=1e-6)
                    v = v.reshape(B, T_max, dn.num_v_heads, dn.head_v_dim)
                    out, _ = gated_delta_update(q, k, v, a, b, dn.A_log, dn.dt_bias, state=None, mask=valid_mask, use_kernel=True)
                    a_out = dn.out_proj(qwen4_rmsnorm_gated(out, z, dn.norm_w, eps=dn.eps, activation=dn.norm_activation).reshape(B, T_max, dn.value_dim))
                    mx.eval(q, k, a, b, a_out)
                    dn_q[L][b0:b1] = np.array(q.astype(mx.float16))
                    dn_k[L][b0:b1] = np.array(k.astype(mx.float16))
                    dn_a[L][b0:b1] = np.array(a.astype(mx.float16))
                    dn_b[L][b0:b1] = np.array(b.astype(mx.float16))
                else:
                    assert lay.self_attn is not None
                    fa = lay.self_attn
                    H, H_kv, dh = fa.num_heads, fa.num_kv_heads, fa.head_dim
                    qg = fa.q_proj(a_in).reshape(B, T_max, H, 2 * dh)
                    q, gate = mx.split(qg, 2, axis=-1)
                    gate = gate.reshape(B, T_max, H * dh)
                    q = qwen4_rmsnorm(q, fa.q_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
                    k = qwen4_rmsnorm(fa.k_proj(a_in).reshape(B, T_max, H_kv, dh), fa.k_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
                    v = fa.v_proj(a_in).reshape(B, T_max, H_kv, dh).transpose(0, 2, 1, 3)
                    q, k = apply_partial_rope_batched(q, k, self.inv_freq, pos)
                    k_rep = mx.repeat(k, H // H_kv, axis=1)
                    v_rep = mx.repeat(v, H // H_kv, axis=1)
                    scores = (q.astype(mx.float32) @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)) * fa.scaling + attn_mask.astype(mx.float32)
                    alpha = mx.softmax(scores, axis=-1)  # [B, H, T, T]
                    ao = (alpha.astype(a_in.dtype) @ v_rep).transpose(0, 2, 1, 3).reshape(B, T_max, H * dh)
                    a_out = fa.o_proj((ao.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(a_in.dtype))
                    mx.eval(alpha, a_out)
                    fa_alpha[L][b0:b1] = np.array(alpha.astype(mx.float16))

                # Strictly ZERO MLP / MoE writes in Lane 1!
                h = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T_max, self.HC * self.D)
                mx.eval(h)
            del h, e, attn_mask
            mx_clear_cache()

        return {
            "T_max": T_max,
            "left_pads": left_pads_all,
            "fa_layers": fa_layers,
            "dn_layers": dn_layers,
            "fa_alpha": fa_alpha,
            "dn_q": dn_q,
            "dn_k": dn_k,
            "dn_a": dn_a,
            "dn_b": dn_b,
        }
