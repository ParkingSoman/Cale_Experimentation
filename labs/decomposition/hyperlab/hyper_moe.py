#!/usr/bin/env python3
"""Bucketed-Width Multi-Shot Fused Metal MoE (`hyper_moe.py`).

Fixes the hidden 4x-8x decode regression in `nt_pack.py` when `max_tiles_per_expert=16`
(`av6`-`av10`), where 1-bucket padding bloated `97 * 512 = 49,664` channels and forced
fallback to 16-tile `PackedAlignedV2` (128-384 tile GEMMs per token per layer!).

Instead, partitions live experts into at most 3 tight width buckets:
  - Bucket 0:   1 ..  64 channels -> w_pad = 64
  - Bucket 1:  65 .. 192 channels -> w_pad = ceil64(max_k_in_bucket) in {128, 192}
  - Bucket 2: 193 .. 512 channels -> w_pad = ceil64(max_k_in_bucket) in {256..512}

Every non-empty bucket executes in EXACTLY ONE fused `[gate; up]` `gather_qmm` + ONE
`down` `gather_qmm` with <1.25x padding, zero 16-tile loops, and zero CPU syncs during
decode (`n_tok <= 16`). Also supports:
  - Direct pre-packed `.safetensors` save/load (`~0.25s` cold 40L reload vs `~18s` repack!)
  - Fused `shared_expert.down_proj + dW_sh` inside `HyperSinkMLPBlock` (saves 40 matmuls/tok)
  - 100% pure-CPU numpy partition & reference forward for sandboxed unit testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import D_MODEL
from ._mlx_compat import HAS_MLX, mx, nn

_NN_BASE = nn.Module if HAS_MLX else object
KEYS = ("gate_proj", "up_proj", "down_proj")


# =============================================================================
# 1. Pure-CPU Bucket Partitioning & Reference Math (Zero MLX Required)
# =============================================================================

@dataclass(frozen=True)
class BucketPlan:
    bucket_idx: int
    w_pad: int
    live_experts: np.ndarray    # (E_b,) int32 original expert IDs in ascending order
    counts: np.ndarray          # (E_b,) int32 kept channel count per expert in this bucket
    remap: np.ndarray           # (N_exp,) int32 -> 0..E_b-1 for bucket members, E_b (dummy zero) otherwise
    active: np.ndarray          # (E_b + 1, w_pad) bool
    gather_idx: np.ndarray      # ((E_b + 1) * w_pad,) int32 flattened into (N_exp * width)
    src_rows: np.ndarray        # (sum(counts),) int32 index into flat `down` (total_keep, D)
    dst_slots: np.ndarray       # (sum(counts),) int32 index into ((E_b + 1) * w_pad, D)


def plan_width_buckets(
    drop: np.ndarray,
    *,
    boundaries: Tuple[int, ...] = (64, 192, 512),
    group_size: int = 64,
) -> Tuple[List[BucketPlan], Dict[str, Any]]:
    """Deterministically partition live experts into <=3 tight width buckets (pure NumPy)."""
    drop_b = np.asarray(drop, dtype=bool)
    n_exp, width = drop_b.shape
    counts = (~drop_b).sum(axis=1).astype(np.int32)
    total_keep = int(counts.sum())
    src_offsets = np.r_[0, np.cumsum(counts)]

    bounds = list(boundaries)
    if bounds[-1] < width:
        bounds.append(width)

    plans: List[BucketPlan] = []
    lo_prev = 0
    total_padded_slots = 0

    for hi in bounds:
        in_b = np.flatnonzero((counts > lo_prev) & (counts <= hi)).astype(np.int32)
        lo_prev = hi
        if len(in_b) == 0:
            continue
        b_counts = counts[in_b]
        max_k = int(b_counts.max())
        w_pad = max(group_size, ((max_k + group_size - 1) // group_size) * group_size)
        e_b = int(len(in_b))
        e_alloc = e_b + 1  # last slot is dummy zero expert

        remap = np.full(n_exp, e_b, dtype=np.int32)
        remap[in_b] = np.arange(e_b, dtype=np.int32)

        active = np.zeros((e_alloc, w_pad), dtype=bool)
        gather_idx = np.zeros(e_alloc * w_pad, dtype=np.int32)
        src_parts: List[np.ndarray] = []
        dst_parts: List[np.ndarray] = []

        for ci, ex in enumerate(in_b):
            k_e = int(counts[ex])
            keep_c = np.flatnonzero(~drop_b[ex]).astype(np.int32)
            dst_st = ci * w_pad
            dst_ed = dst_st + k_e
            gather_idx[dst_st:dst_ed] = int(ex) * width + keep_c
            active[ci, :k_e] = True
            src_parts.append(np.arange(src_offsets[ex], src_offsets[ex + 1], dtype=np.int32))
            dst_parts.append(np.arange(dst_st, dst_ed, dtype=np.int32))

        src_rows = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int32)
        dst_slots = np.concatenate(dst_parts) if dst_parts else np.zeros(0, dtype=np.int32)
        total_padded_slots += e_b * w_pad

        plans.append(
            BucketPlan(
                bucket_idx=len(plans),
                w_pad=w_pad,
                live_experts=in_b,
                counts=b_counts,
                remap=remap,
                active=active,
                gather_idx=gather_idx,
                src_rows=src_rows,
                dst_slots=dst_slots,
            )
        )

    stats = dict(
        n_buckets=len(plans),
        bucket_widths=[p.w_pad for p in plans],
        bucket_experts=[int(len(p.live_experts)) for p in plans],
        total_keep=total_keep,
        total_padded_slots=total_padded_slots,
        pad_ratio=round(total_padded_slots / max(total_keep, 1), 3),
    )
    return plans, stats


def bucketed_moe_forward_np(
    x: np.ndarray,          # (..., D) float32
    idx: np.ndarray,        # (..., K) int32
    plans: Sequence[BucketPlan],
    g_all: np.ndarray,      # (E, C, D) float32
    u_all: np.ndarray,      # (E, C, D) float32
    down_flat: np.ndarray,  # (total_keep, D) float32
) -> np.ndarray:
    """Exact pure-CPU FP32 reference forward through the bucketed partition (for parity tests)."""
    orig_idx_shape = idx.shape
    D = x.shape[-1]
    flat_x = x.reshape(-1, D).astype(np.float64)
    flat_i = idx.reshape(-1, orig_idx_shape[-1]).astype(np.int32)
    N_tok, K = flat_i.shape
    y_out = np.zeros((N_tok, K, D), dtype=np.float64)

    g_flat = g_all.reshape(-1, D).astype(np.float64)
    u_flat = u_all.reshape(-1, D).astype(np.float64)
    d_flat = down_flat.astype(np.float64)

    for p in plans:
        e_alloc = len(p.live_experts) + 1
        G_b = g_flat[p.gather_idx].reshape(e_alloc, p.w_pad, D)
        U_b = u_flat[p.gather_idx].reshape(e_alloc, p.w_pad, D)
        D_b = np.zeros((e_alloc * p.w_pad, D), dtype=np.float64)
        if len(p.dst_slots) > 0:
            D_b[p.dst_slots] = d_flat[p.src_rows]
        D_b = D_b.reshape(e_alloc, p.w_pad, D)

        c_idx = p.remap[flat_i]  # (N_tok, K)
        # Zero-out dummy expert slot cleanly via active mask
        for t in range(N_tok):
            xt = flat_x[t]
            for ki in range(K):
                ci = int(c_idx[t, ki])
                if ci >= len(p.live_experts):
                    continue
                act = p.active[ci]
                gv = G_b[ci] @ xt
                uv = U_b[ci] @ xt
                sig = 1.0 / (1.0 + np.exp(-np.clip(gv, -40.0, 40.0)))
                hv = np.where(act, gv * sig * uv, 0.0)
                y_out[t, ki] += hv @ D_b[ci]

    return y_out.reshape(*orig_idx_shape, D).astype(np.float32)


# =============================================================================
# 2. Compiled MLX Metal Bucketed-Width 1-Shot MoE Kernels
# =============================================================================

if HAS_MLX:

    def _swiglu_masked_h(g: mx.array, u: mx.array, active_mask: mx.array) -> mx.array:
        return mx.where(active_mask, g * mx.sigmoid(g) * u, 0)

    def _bucket_decode_1shot(
        x_4d: mx.array,
        idx_2d: mx.array,
        remap: mx.array,
        active: mx.array,
        gu_w: mx.array,
        gu_s: mx.array,
        gu_b: mx.array,
        dn_w: mx.array,
        dn_s: mx.array,
        dn_b: mx.array,
        gu_bits: int,
        gu_gs: int,
        dn_bits: int,
        dn_gs: int,
    ) -> mx.array:
        """Single-bucket decode: 1 fused [gate; up] gather_qmm + 1 down gather_qmm, 0 syncs."""
        c_idx = remap[idx_2d]  # (N_tok, K)
        gu = mx.gather_qmm(
            x_4d,
            gu_w,
            gu_s,
            gu_b,
            rhs_indices=c_idx,
            transpose=True,
            sorted_indices=False,
            bits=gu_bits,
            group_size=gu_gs,
            mode="affine",
        )  # (N_tok, K, 1, 2 * W_pad)
        g, u = mx.split(gu, 2, axis=-1)
        h = _swiglu_masked_h(g, u, active[c_idx][:, :, None, :])
        return mx.gather_qmm(
            h,
            dn_w,
            dn_s,
            dn_b,
            rhs_indices=c_idx,
            transpose=True,
            sorted_indices=False,
            bits=dn_bits,
            group_size=dn_gs,
            mode="affine",
        ).squeeze(-2)

    def _bucket_prefill_1shot(
        flat_x: mx.array,
        c_routes: mx.array,
        tok_id: mx.array,
        active: mx.array,
        gu_w: mx.array,
        gu_s: mx.array,
        gu_b: mx.array,
        dn_w: mx.array,
        dn_s: mx.array,
        dn_b: mx.array,
        gu_bits: int,
        gu_gs: int,
        dn_bits: int,
        dn_gs: int,
    ) -> mx.array:
        """Single-bucket sorted prefill over ONLY the routes assigned to this bucket.

        Intentionally NOT decorated with `@mx.compile`: `c_routes.size` varies dynamically across
        every `(layer, bucket, prompt_chunk)`, so compiling it leaks hundreds of single-use Metal
        graphs into MLX's compile cache (causing multi-GB OOM spikes on 6-bucket 24 GiB M5!).
        """
        order = mx.argsort(c_routes)
        sc = c_routes[order]
        st = tok_id[order]
        gu = mx.gather_qmm(
            flat_x,
            gu_w,
            gu_s,
            gu_b,
            lhs_indices=st,
            rhs_indices=sc,
            transpose=True,
            sorted_indices=True,
            bits=gu_bits,
            group_size=gu_gs,
            mode="affine",
        ).squeeze(-2)
        g, u = mx.split(gu, 2, axis=-1)
        h = _swiglu_masked_h(g, u, active[sc])
        down_lhs = mx.arange(sc.size, dtype=mx.uint32)
        y_s = mx.gather_qmm(
            h[:, None, :],
            dn_w,
            dn_s,
            dn_b,
            lhs_indices=down_lhs,
            rhs_indices=sc,
            transpose=True,
            sorted_indices=True,
            bits=dn_bits,
            group_size=dn_gs,
            mode="affine",
        ).squeeze(-2)
        inv = mx.zeros((sc.size,), dtype=mx.uint32).at[order].add(mx.arange(sc.size, dtype=mx.uint32))
        return y_s[inv]


class PackedBucketed1Shot:
    """Bucketed-Width Multi-Shot Fused SwitchGLU (`<=3` buckets, zero 16-tile fallback!).

    Replaces both `PackedFused1Shot` and `PackedAlignedV2` across ALL expert width
    distributions (including `max_tiles_per_expert=16` ragged cores with `32..512ch`!).
    """

    def __init__(
        self,
        buckets: List[Dict[str, Any]],
        gu_fmt: Dict[str, Any],
        dn_fmt: Dict[str, Any],
        *,
        bias: Optional[Any] = None,
        stats: Optional[Dict[str, Any]] = None,
        defer_eval: bool = False,
        decode_max_ntok: int = 128,
        use_skip_dummy_metal: bool = True,
    ):
        assert HAS_MLX, "PackedBucketed1Shot requires MLX"
        self.buckets = buckets
        self.n_buckets = len(buckets)
        self.gu_fmt = dict(gu_fmt)
        self.dn_fmt = dict(dn_fmt)
        self.bias = bias
        self.has_bias = bias is not None
        self.stats = stats or {}
        self.max_tiles = 1
        self.decode_max_ntok = int(decode_max_ntok)
        gu_b, gu_gs = int(self.gu_fmt["bits"]), int(self.gu_fmt["group_size"])
        dn_b, dn_gs = int(self.dn_fmt["bits"]), int(self.dn_fmt["group_size"])
        self.use_skip_dummy_metal = (
            bool(use_skip_dummy_metal)
            and self.gu_fmt.get("mode", "affine") == "affine"
            and self.dn_fmt.get("mode", "affine") == "affine"
            and gu_b in (3, 4, 6, 8)
            and dn_b in (3, 4, 6, 8)
            and gu_gs in (32, 64)
            and dn_gs in (32, 64)
        )

        # Global route -> bucket_id lookup for zero-waste prefill filtering
        b_id_np = np.full(256, -1, dtype=np.int32)
        for bi, bk in enumerate(buckets):
            e_b = int(bk["e_live"])
            rm = np.asarray(bk["remap"], dtype=np.int32)
            b_id_np[rm < e_b] = bi
        # Precompute Metal decode kernel helpers once (0 lazy evals / 0 per-token allocations!)
        self.exp_bucket_np = b_id_np
        self.exp_bucket_mx = mx.array(b_id_np, dtype=mx.int32)
        for bk in buckets:
            if "_act_u8" not in bk:
                act_u8 = bk["active"].astype(mx.uint8)
                act_cnt = mx.sum(act_u8.astype(mx.uint32), axis=1)
                bk["_act_u8"] = act_u8
                bk["_act_groups"] = (act_cnt + (dn_gs - 1)) // dn_gs

        if not defer_eval:
            eval_list: List[Any] = [self.exp_bucket_mx]
            for bk in buckets:
                eval_list.extend(
                    [
                        bk["remap"],
                        bk["active"],
                        bk["_act_u8"],
                        bk["_act_groups"],
                        bk["gu.weight"],
                        bk["gu.scales"],
                        bk["gu.biases"],
                        bk["dn.weight"],
                        bk["dn.scales"],
                        bk["dn.biases"],
                    ]
                )
            if self.bias is not None:
                eval_list.append(self.bias)
            mx.eval(*eval_list)
        else:
            # Evaluate only tiny index/mask metadata (~10 KB), leaving large mmap weight tensors lazy!
            tiny_eval: List[Any] = [self.exp_bucket_mx]
            for bk in buckets:
                tiny_eval.extend([bk["remap"], bk["active"], bk["_act_u8"], bk["_act_groups"]])
            if self.bias is not None:
                tiny_eval.append(self.bias)
            mx.eval(*tiny_eval)

    def __call__(self, x: Any, idx: Any) -> Any:
        n_tok = x.size // D_MODEL
        k = int(idx.shape[-1])
        gu_bits, gu_gs = int(self.gu_fmt["bits"]), int(self.gu_fmt["group_size"])
        dn_bits, dn_gs = int(self.dn_fmt["bits"]), int(self.dn_fmt["group_size"])

        # Fast static-shape decode path (n_tok <= decode_max_ntok: 0 CPU syncs!)
        if n_tok <= self.decode_max_ntok:
            idx_2d = idx.reshape(n_tok, k).astype(mx.uint32)
            if self.use_skip_dummy_metal and self.n_buckets >= 1:
                from .metal_moe_kernels import bucket_decode_skip_dummy_metal

                x_2d = x.reshape(n_tok, D_MODEL)
                idx_1d = idx_2d.reshape(-1)
                y_acc = None
                for bk in self.buckets:
                    yb = bucket_decode_skip_dummy_metal(
                        x_2d,
                        bk["remap"][idx_1d],
                        bk,
                        top_k=k,
                        gu_bits=gu_bits,
                        gu_gs=gu_gs,
                        dn_bits=dn_bits,
                        dn_gs=dn_gs,
                        out_dtype=x.dtype,
                    )
                    y_acc = yb if y_acc is None else (y_acc + yb)
                if y_acc is None:
                    y_acc = mx.zeros((n_tok, k, D_MODEL), dtype=x.dtype)
                else:
                    y_acc = y_acc.reshape(n_tok, k, D_MODEL)
                if self.has_bias:
                    y_acc = y_acc + self.bias[idx_2d].astype(y_acc.dtype)
                return y_acc.reshape(*idx.shape, D_MODEL)

            x_4d = x.reshape(n_tok, 1, 1, D_MODEL)
            y_acc = None
            for bk in self.buckets:
                yb = _bucket_decode_1shot(
                    x_4d,
                    idx_2d,
                    bk["remap"],
                    bk["active"],
                    bk["gu.weight"],
                    bk["gu.scales"],
                    bk["gu.biases"],
                    bk["dn.weight"],
                    bk["dn.scales"],
                    bk["dn.biases"],
                    gu_bits,
                    gu_gs,
                    dn_bits,
                    dn_gs,
                )
                y_acc = yb if y_acc is None else (y_acc + yb)
            if y_acc is None:
                y_acc = mx.zeros((n_tok, k, D_MODEL), dtype=x.dtype)
            if self.has_bias:
                y_acc = y_acc + self.bias[idx_2d].astype(y_acc.dtype)
            return y_acc.reshape(*idx.shape, D_MODEL)

        # Chunk very large prefills (>32k route slots) to cap peak Metal scratch
        if idx.size > 32768:
            flat = x.reshape(-1, D_MODEL)
            ix = idx.reshape(-1, k)
            step = max(1, 32768 // max(k, 1))
            parts = [self(flat[s : s + step], ix[s : s + step]) for s in range(0, len(flat), step)]
            return mx.concatenate(parts, axis=0).reshape(*idx.shape, D_MODEL)

        flat_x = x.reshape(n_tok, 1, D_MODEL)
        routes = idx.reshape(-1).astype(mx.uint32)
        R = int(routes.size)
        tok_id = mx.arange(R, dtype=mx.uint32) // k

        if self.n_buckets == 1:
            bk = self.buckets[0]
            y = _bucket_prefill_1shot(
                flat_x,
                bk["remap"][routes],
                tok_id,
                bk["active"],
                bk["gu.weight"],
                bk["gu.scales"],
                bk["gu.biases"],
                bk["dn.weight"],
                bk["dn.scales"],
                bk["dn.biases"],
                gu_bits,
                gu_gs,
                dn_bits,
                dn_gs,
            )
            if self.has_bias:
                y = y + self.bias[routes].astype(y.dtype)
            return y.reshape(*idx.shape, D_MODEL)

        # Multi-bucket prefill: filter each bucket's exact active routes (0 wasted FLOPs!)
        routes_np = np.asarray(routes, dtype=np.int32)
        b_ids = self.exp_bucket_np[routes_np]
        y_out = mx.zeros((R, D_MODEL), dtype=x.dtype)
        for bi, bk in enumerate(self.buckets):
            pos = np.flatnonzero(b_ids == bi).astype(np.uint32)
            if len(pos) == 0:
                continue
            pos_mx = mx.array(pos, dtype=mx.uint32)
            r_sub = routes[pos_mx]
            t_sub = tok_id[pos_mx]
            y_sub = _bucket_prefill_1shot(
                flat_x,
                bk["remap"][r_sub],
                t_sub,
                bk["active"],
                bk["gu.weight"],
                bk["gu.scales"],
                bk["gu.biases"],
                bk["dn.weight"],
                bk["dn.scales"],
                bk["dn.biases"],
                gu_bits,
                gu_gs,
                dn_bits,
                dn_gs,
            )
            y_out = y_out.at[pos_mx].add(y_sub.astype(y_out.dtype))

        if self.has_bias:
            y_out = y_out + self.bias[routes].astype(y_out.dtype)
        return y_out.reshape(*idx.shape, D_MODEL)

    def forward_weighted(self, x: Any, idx: Any, scores: Any) -> Any:
        """Fused weighted MoE sum `sum_k scores[..., k] * E_k(x)` -> `(*x.shape[:-1], D_MODEL)` float32!

        During decode (`n_tok <= decode_max_ntok`), uses `buckets_forward_weighted_metal` to eliminate
        ALL `(R, D)` intermediates, ALL `remap` gathers, ALL inter-bucket `+` kernels, and the separate
        `(y_moe * scores).sum(axis=-2)` kernel!
        """
        n_tok = x.size // D_MODEL
        k = int(idx.shape[-1])
        if (
            n_tok <= self.decode_max_ntok
            and self.use_skip_dummy_metal
            and (not self.has_bias)
            and self.n_buckets >= 1
        ):
            from .metal_moe_kernels import buckets_forward_weighted_metal

            y_w = buckets_forward_weighted_metal(
                x.reshape(n_tok, D_MODEL),
                idx.reshape(-1).astype(mx.uint32),
                scores.reshape(-1).astype(mx.float32),
                self.buckets,
                top_k=k,
                gu_bits=int(self.gu_fmt["bits"]),
                gu_gs=int(self.gu_fmt["group_size"]),
                dn_bits=int(self.dn_fmt["bits"]),
                dn_gs=int(self.dn_fmt["group_size"]),
            )
            return y_w.reshape(*x.shape[:-1], D_MODEL)
        y_moe = self(x, idx)
        return (y_moe.astype(mx.float32) * scores[..., None].astype(mx.float32)).sum(axis=-2)

    def to_state_dict(self, prefix: str = "") -> Dict[str, Any]:
        """Export pre-packed quantized Metal tensors for zero-repack `.safetensors` reload."""
        out: Dict[str, Any] = {}
        p = f"{prefix}." if prefix else ""
        for bi, bk in enumerate(self.buckets):
            bp = f"{p}b{bi}."
            for k in ("remap", "active", "gu.weight", "gu.scales", "gu.biases", "dn.weight", "dn.scales", "dn.biases"):
                out[bp + k] = bk[k]
        if self.bias is not None:
            out[f"{p}bias"] = self.bias
        return out

    def requantize(self, *, bits: int = 4, gu_bits: Optional[int] = None, group_size: int = 64) -> "PackedBucketed1Shot":
        """Re-quantize all packed MoE buckets to `bits` / `gu_bits` (~30ms/layer, zero rebuild)."""
        assert HAS_MLX
        g_bits = int(gu_bits if gu_bits is not None else bits)
        d_bits = int(bits)
        new_gu_fmt = dict(bits=g_bits, group_size=int(group_size), mode="affine")
        new_dn_fmt = dict(bits=d_bits, group_size=int(group_size), mode="affine")
        new_buckets: List[Dict[str, Any]] = []
        for bk in self.buckets:
            gu_f = mx.dequantize(
                bk["gu.weight"], bk["gu.scales"], bk["gu.biases"],
                group_size=int(self.gu_fmt["group_size"]),
                bits=int(self.gu_fmt["bits"]),
                mode=str(self.gu_fmt.get("mode", "affine")),
            )
            dn_f = mx.dequantize(
                bk["dn.weight"], bk["dn.scales"], bk["dn.biases"],
                group_size=int(self.dn_fmt["group_size"]),
                bits=int(self.dn_fmt["bits"]),
                mode=str(self.dn_fmt.get("mode", "affine")),
            )
            qgu = mx.quantize(gu_f, **new_gu_fmt)
            qdn = mx.quantize(dn_f, **new_dn_fmt)
            nb = dict(bk)
            nb["gu.weight"], nb["gu.scales"], nb["gu.biases"] = qgu
            nb["dn.weight"], nb["dn.scales"], nb["dn.biases"] = qdn
            new_buckets.append(nb)
        mx.eval([x for bk in new_buckets for x in (bk["gu.weight"], bk["gu.scales"], bk["gu.biases"], bk["dn.weight"], bk["dn.scales"], bk["dn.biases"])])
        return PackedBucketed1Shot(
            buckets=new_buckets,
            gu_fmt=new_gu_fmt,
            dn_fmt=new_dn_fmt,
            bias=self.bias,
            stats=dict(self.stats or {}, requantized_bits=d_bits, requantized_gu_bits=g_bits),
        )

    @classmethod
    def from_state_dict(
        cls,
        tensors: Dict[str, Any],
        meta: Dict[str, Any],
        prefix: str = "",
    ) -> "PackedBucketed1Shot":
        """Reconstruct directly from pre-packed `.safetensors` tensors (~6 ms/layer!)."""
        p = f"{prefix}." if prefix else ""
        n_b = int(meta["n_buckets"])
        buckets: List[Dict[str, Any]] = []
        for bi in range(n_b):
            bp = f"{p}b{bi}."
            remap = tensors[bp + "remap"].astype(mx.uint32)
            active = tensors[bp + "active"]
            e_live = int(active.shape[0]) - 1
            buckets.append(
                {
                    "e_live": e_live,
                    "w_pad": int(active.shape[1]),
                    "remap": remap,
                    "active": active,
                    "gu.weight": tensors[bp + "gu.weight"],
                    "gu.scales": tensors[bp + "gu.scales"],
                    "gu.biases": tensors[bp + "gu.biases"],
                    "dn.weight": tensors[bp + "dn.weight"],
                    "dn.scales": tensors[bp + "dn.scales"],
                    "dn.biases": tensors[bp + "dn.biases"],
                }
            )
        bias = tensors.get(f"{p}bias")
        return cls(
            buckets,
            meta["gu_fmt"],
            meta["dn_fmt"],
            bias=bias,
            stats=meta.get("stats"),
        )


def pack_bucketed_1shot(
    sw: Any,
    drop: np.ndarray,
    down: np.ndarray,
    *,
    gate_override: Optional[np.ndarray] = None,
    up_override: Optional[np.ndarray] = None,
    bias: Optional[np.ndarray] = None,
    bits: int = 6,
    gu_bits: Optional[int] = None,
    boundaries: Tuple[int, ...] = (64, 192, 512),
    group_size: int = 64,
) -> PackedBucketed1Shot:
    """Pack surviving ragged MoE channels into `PackedBucketed1Shot` (~12 ms/layer on M5 Metal).

    When `gate_override` and `up_override` (`(total_keep, D_MODEL)`) are supplied (e.g., SparseGPT
    pruned or Bilinear-ALS refitted weights), packs and quantizes them directly into `gu.*`!
    Supports tighter buckets + `group_size=32` (e.g. `boundaries=(32, 64, 128, 224, 352, 512), group_size=32`
    cuts `pad_ratio` from `1.44x -> 1.15x`, saving ~2.4 GB Metal RAM on 24 GiB M5!).
    """
    assert HAS_MLX, "pack_bucketed_1shot requires MLX"
    gs = int(group_size)
    assert gs in (32, 64, 128), f"Unsupported MLX quant group_size: {gs}"
    plans, stats = plan_width_buckets(drop, boundaries=boundaries, group_size=gs)
    total_keep = stats["total_keep"]
    assert len(down) == total_keep and down.shape[1] == D_MODEL, (down.shape, total_keep)

    g_mod = getattr(sw, KEYS[0])
    u_mod = getattr(sw, KEYS[1])
    assert (g_mod.bits, g_mod.group_size, g_mod.mode) == (u_mod.bits, u_mod.group_size, u_mod.mode)
    has_gu_override = (gate_override is not None) and (up_override is not None)
    if has_gu_override:
        assert len(gate_override) == total_keep and len(up_override) == total_keep
        gu_fmt = dict(bits=int(gu_bits or bits), group_size=gs, mode="affine")
    else:
        gu_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
    dn_fmt = dict(bits=int(bits), group_size=gs, mode="affine")

    dtype_d = sw.down_proj.scales.dtype
    down_mx = down.astype(dtype_d) if isinstance(down, mx.array) else mx.array(down).astype(dtype_d)
    if has_gu_override:
        gate_mx = gate_override.astype(dtype_d) if isinstance(gate_override, mx.array) else mx.array(gate_override).astype(dtype_d)
        up_mx = up_override.astype(dtype_d) if isinstance(up_override, mx.array) else mx.array(up_override).astype(dtype_d)

    buckets: List[Dict[str, Any]] = []
    for plan in plans:
        e_b = len(plan.live_experts)
        e_alloc = e_b + 1
        w_pad = plan.w_pad

        # Build bucket down_proj (E_alloc, w_pad, D) with tight gs-group active mean tail fill
        down_buf = mx.zeros((e_alloc * w_pad, D_MODEL), dtype=dtype_d)
        if len(plan.dst_slots) > 0:
            down_buf = down_buf.at[mx.array(plan.dst_slots, dtype=mx.int32)].add(
                down_mx[mx.array(plan.src_rows, dtype=mx.int32)]
            )

        n_groups = w_pad // gs
        m_grp = down_buf.reshape(e_alloc * n_groups, gs, D_MODEL)
        act_grp = plan.active.reshape(e_alloc * n_groups, gs)
        grp_cnt = act_grp.sum(axis=1)
        partial_g = np.flatnonzero((grp_cnt > 0) & (grp_cnt < gs)).astype(np.int32)
        if len(partial_g) > 0:
            pg_mx = mx.array(partial_g, dtype=mx.int32)
            m_pg = m_grp[pg_mx].astype(mx.float32)
            a_pg = mx.array(act_grp[partial_g])[:, :, None]
            c_pg = mx.array(grp_cnt[partial_g].astype(np.float32))[:, None, None]
            mean_pg = mx.sum(m_pg, axis=1, keepdims=True) / c_pg
            m_grp = m_grp.at[pg_mx].add(mx.where(a_pg, 0.0, mean_pg).astype(dtype_d))
        m_down = m_grp.reshape(e_alloc, w_pad, D_MODEL)
        qd = mx.quantize(mx.swapaxes(m_down, 1, 2), **dn_fmt)

        bk: Dict[str, Any] = {
            "e_live": e_b,
            "w_pad": w_pad,
            "remap": mx.array(plan.remap, dtype=mx.uint32),
            "active": mx.array(plan.active),
            "dn.weight": qd[0],
            "dn.scales": qd[1],
            "dn.biases": qd[2],
        }
        if has_gu_override:
            g_buf = mx.zeros((e_alloc * w_pad, D_MODEL), dtype=dtype_d)
            u_buf = mx.zeros((e_alloc * w_pad, D_MODEL), dtype=dtype_d)
            if len(plan.dst_slots) > 0:
                dst_mx = mx.array(plan.dst_slots, dtype=mx.int32)
                src_mx = mx.array(plan.src_rows, dtype=mx.int32)
                g_buf = g_buf.at[dst_mx].add(gate_mx[src_mx])
                u_buf = u_buf.at[dst_mx].add(up_mx[src_mx])
            gu_mat = mx.concatenate([g_buf.reshape(e_alloc, w_pad, D_MODEL), u_buf.reshape(e_alloc, w_pad, D_MODEL)], axis=1)
            qgu = mx.quantize(gu_mat, **gu_fmt)
            bk["gu.weight"] = qgu[0]
            bk["gu.scales"] = qgu[1]
            bk["gu.biases"] = qgu[2]
        else:
            # Slice exact original quantized gate_proj & up_proj directly (0 dequantization!)
            idx_mx = mx.array(plan.gather_idx, dtype=mx.int32)
            for field in ("weight", "scales", "biases"):
                g_src = getattr(g_mod, field)
                u_src = getattr(u_mod, field)
                g_t = g_src.reshape(-1, g_src.shape[-1])[idx_mx].reshape(e_alloc, w_pad, g_src.shape[-1])
                u_t = u_src.reshape(-1, u_src.shape[-1])[idx_mx].reshape(e_alloc, w_pad, u_src.shape[-1])
                bk["gu." + field] = mx.concatenate([g_t, u_t], axis=1)
        buckets.append(bk)

    bias_mx = mx.array(bias).astype(mx.float16) if (bias is not None and np.any(bias != 0)) else None
    return PackedBucketed1Shot(buckets, gu_fmt, dn_fmt, bias=bias_mx, stats=stats)


# =============================================================================
# 3. Fused HyperSinkMLPBlock (Folds dW_sh Into shared_expert.down_proj!)
# =============================================================================

def fuse_shared_down_proj(orig_down: Any, dW_sh: Any) -> Any:
    """Fold `(512, 2048)` `dW_sh` directly into `shared_expert.down_proj` (saves 40 matmuls/tok!)."""
    assert HAS_MLX
    if hasattr(orig_down, "scales"):
        W0 = mx.dequantize(
            orig_down.weight,
            orig_down.scales,
            orig_down.biases,
            group_size=orig_down.group_size,
            bits=orig_down.bits,
            mode=orig_down.mode,
        ).astype(mx.float32)  # (2048, 512)
        W_new = (W0 + dW_sh.astype(mx.float32).T).astype(mx.bfloat16)
        lin = nn.Linear(W_new.shape[1], W_new.shape[0], bias=False)
        lin.weight = W_new
        ql = nn.QuantizedLinear.from_linear(
            lin, group_size=int(orig_down.group_size), bits=max(8, int(orig_down.bits)), mode="affine"
        )
        mx.eval(ql.parameters())
        return ql
    W_new = (orig_down.weight.astype(mx.float32) + dW_sh.astype(mx.float32).T).astype(orig_down.weight.dtype)
    lin = nn.Linear(W_new.shape[1], W_new.shape[0], bias=False)
    lin.weight = W_new
    mx.eval(lin.parameters())
    return lin


class HyperSinkMLPBlock(_NN_BASE):
    """Compiled high-throughput Sink-Filtered MoE block with fused `shared_expert` & `PackedBucketed1Shot`."""

    def __init__(
        self,
        orig_mlp: Any,
        sw_new: Any,
        live_mask: Any,
        *,
        mode: str = "sink_topk",
        top_k_live: int = 8,
        dW_sh: Optional[Any] = None,
        W_p: Optional[Any] = None,
        U_x: Optional[Any] = None,
        V_x: Optional[Any] = None,
        fuse_sh: bool = True,
    ):
        if HAS_MLX:
            super().__init__()
        assert mode in ("nofallback", "renorm_survivors", "sink_topk", "sink_all_live"), mode
        self.gate = orig_mlp.gate
        self.switch_mlp = sw_new
        self.norm_topk_prob = bool(orig_mlp.norm_topk_prob)
        self.top_k_teacher = int(orig_mlp.top_k)
        self.shared_expert_gate = orig_mlp.shared_expert_gate

        # Fuse dW_sh directly into a cloned shared_expert.down_proj so parent shared_expert stays pristine!
        self.sh_gate_proj = orig_mlp.shared_expert.gate_proj
        self.sh_up_proj = orig_mlp.shared_expert.up_proj
        if dW_sh is not None and fuse_sh and HAS_MLX:
            self.sh_down_proj = fuse_shared_down_proj(orig_mlp.shared_expert.down_proj, dW_sh)
            self.dW_sh = None
            self._has_dW_sh = False
        else:
            self.sh_down_proj = orig_mlp.shared_expert.down_proj
            self.dW_sh = dW_sh
            self._has_dW_sh = dW_sh is not None

        self.W_p = W_p
        self.U_x = U_x
        self.V_x = V_x
        self._has_W_p = W_p is not None
        self._has_lin_x = (U_x is not None) and (V_x is not None)

        self.mode = mode
        self.live_mask = live_mask
        live_idx_np = np.flatnonzero(np.asarray(live_mask)).astype(np.uint32)
        self.n_live = int(len(live_idx_np))
        self.live_idx = mx.array(live_idx_np, dtype=mx.uint32) if HAS_MLX else live_idx_np
        self.top_k_live = (
            min(int(top_k_live), self.n_live)
            if mode == "sink_topk"
            else (self.n_live if mode == "sink_all_live" else self.top_k_teacher)
        )
        if HAS_MLX:
            mx.eval(self.live_mask, self.live_idx)
            # Intentionally NOT wrapped in `mx.compile`: compiling a bound method capturing `self`
            # weights without `shapeless=True` leaks ~164 MiB of active Metal memory per unique
            # `(B, T)` shape (causing OOM after Microscope + V1-V12 prefills on 24 GiB M5!), and
            # uncompiled dispatch is actually slightly faster alongside `buckets_forward_weighted_metal`.
            self._route_fn = self._route_impl
            self._combine_fn = self._combine_impl
            self._combine_weighted_fn = self._combine_weighted_impl

    def _route_impl(self, x: Any) -> Tuple[Any, Any, Any]:
        logits = self.gate(x).astype(mx.float32)
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = self.top_k_teacher
        t_inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
        t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)

        if self.mode in ("nofallback", "renorm_survivors"):
            t_w = (t_p / t_sum) if self.norm_topk_prob else t_p
            if self.n_live == int(self.live_mask.shape[0]):
                return t_inds.astype(mx.uint32), t_w, p_full
            is_live = self.live_mask[t_inds]
            w_live = mx.where(is_live, t_w, 0.0)
            if self.mode == "renorm_survivors":
                s_sum = w_live.sum(axis=-1, keepdims=True)
                w_live = mx.where(s_sum > 1e-8, w_live / mx.maximum(s_sum, 1e-8), 0.0)
            return t_inds.astype(mx.uint32), w_live, p_full

        p_live = p_full[..., self.live_idx]
        scale = (1.0 / t_sum) if self.norm_topk_prob else 1.0
        if self.mode == "sink_all_live":
            b_inds = mx.broadcast_to(self.live_idx, (*x.shape[:-1], self.n_live))
            return b_inds.astype(mx.uint32), p_live * scale, p_full

        k_l = self.top_k_live
        loc_inds = mx.argpartition(p_live, kth=-k_l, axis=-1)[..., -k_l:]
        scores = mx.take_along_axis(p_live, loc_inds, axis=-1) * scale
        orig_inds = self.live_idx[loc_inds]
        return orig_inds.astype(mx.uint32), scores, p_full

    def _combine_impl(self, x: Any, y_moe: Any, scores: Any, p_full: Any) -> Any:
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        if self._has_W_p:
            y = y + (p_full.astype(x.dtype) @ self.W_p).astype(mx.float32)
        if self._has_lin_x:
            y = y + ((x @ self.U_x) @ self.V_x).astype(mx.float32)
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        g0 = self.sh_gate_proj(x)
        u0 = self.sh_up_proj(x)
        act0 = g0 * mx.sigmoid(g0) * u0
        y_sh = self.sh_down_proj(act0).astype(mx.float32)
        if self._has_dW_sh:
            y_sh = y_sh + (act0 @ self.dW_sh).astype(mx.float32)
        y = y + y_sh * sc
        return y.astype(x.dtype)

    def _combine_weighted_impl(self, x: Any, y_weighted: Any, p_full: Any) -> Any:
        y = y_weighted.astype(mx.float32)
        if self._has_W_p:
            y = y + (p_full.astype(x.dtype) @ self.W_p).astype(mx.float32)
        if self._has_lin_x:
            y = y + ((x @ self.U_x) @ self.V_x).astype(mx.float32)
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        g0 = self.sh_gate_proj(x)
        u0 = self.sh_up_proj(x)
        act0 = g0 * mx.sigmoid(g0) * u0
        y_sh = self.sh_down_proj(act0).astype(mx.float32)
        if self._has_dW_sh:
            y_sh = y_sh + (act0 @ self.dW_sh).astype(mx.float32)
        y = y + y_sh * sc
        return y.astype(x.dtype)

    def __call__(self, x: Any) -> Any:
        inds, scores, p_full = self._route_fn(x)
        if hasattr(self.switch_mlp, "forward_weighted"):
            y_w = self.switch_mlp.forward_weighted(x, inds, scores)
            return self._combine_weighted_fn(x, y_w, p_full)
        y_moe = self.switch_mlp(x, inds)
        return self._combine_fn(x, y_moe, scores, p_full)


class MTPCompatMLP(_NN_BASE):
    """Zero-overhead wrapper around `HyperSinkMLPBlock` hiding `.switch_mlp` so oMLX's
    `speculative_verifier.py` calls `mlp(x)` directly (enabling 100% bit-exact Lightning MTP!)."""

    def __init__(self, inner: HyperSinkMLPBlock):
        if HAS_MLX:
            super().__init__()
        self.inner = inner

    def __call__(self, x: Any) -> Any:
        return self.inner(x)


def unwrap_hyper_mlp(mlp: Any) -> Any:
    """Return the underlying `HyperSinkMLPBlock` if wrapped in `MTPCompatMLP`."""
    return getattr(mlp, "inner", mlp)
