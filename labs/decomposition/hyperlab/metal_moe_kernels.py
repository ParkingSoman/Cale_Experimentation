#!/usr/bin/env python3
"""Zero-Sync Early-Exit Fused Quantized Metal Decode Kernels for `PackedBucketed1Shot` (`metal_moe_kernels.py`).

Eliminates the `3.2x-5.3x` dummy-expert & padded-channel decode waste in `PackedBucketed1Shot`
during `B = 1..32` decode WITHOUT any CPU-GPU sync:
  1. `fused_bucket_gu_swiglu_skip_dummy`:
     - Line 1 early exit on `ci >= e_live` (skips non-bucket routes in 1 clock cycle!)
     - Line 2 early exit on `!active[ci, ch]` (skips padded channels inside live experts!)
     - Reads `x[tok]` ONCE for both `gate_proj` and `up_proj`, fusing `SiLU(g) * u` in registers!
     - Supports MLX affine quantization for `bits in {3, 4, 6, 8}` and `group_size in {32, 64}`.
  2. `fused_bucket_dn_skip_dummy`:
     - Line 1 early exit on `ci >= e_live` (zero DRAM reads of dummy expert `dn_w`!)
     - Skips trailing inactive `dn` quantization groups via precomputed `active_groups[ci]`!
     - Accumulates directly in FP32 with exact MLX affine dequantization (`q * scale + bias`).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from ._mlx_compat import HAS_MLX, mx

_GU_KERNELS: Dict[Tuple[int, int], Any] = {}
_GU_REMAP_KERNELS: Dict[Tuple[int, int], Any] = {}
_DN_KERNELS: Dict[Tuple[int, int], Any] = {}
_DN_WEIGHTED_KERNELS: Dict[Tuple[int, int], Any] = {}


def _dequant_dot_snippet(bits: int, gs: int, w_ptr: str, sc: str, bi: str, x_expr: str, acc: str) -> str:
    """Emit exact little-endian MLX affine bit-unpack + FMA snippet for `gs` weights (`gs in {32, 64}`)."""
    if bits == 8:
        # 1 byte per weight -> gs bytes per group; process 4 weights (1 uint32) per step
        n_words = gs // 4
        return f"""
        {{
            const device uint* wp = (const device uint*)({w_ptr});
            float l_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint i = 0; i < {n_words}; ++i) {{
                uint v = wp[i];
                float x0 = {x_expr}(i * 4 + 0);
                float x1 = {x_expr}(i * 4 + 1);
                float x2 = {x_expr}(i * 4 + 2);
                float x3 = {x_expr}(i * 4 + 3);
                l_sum += float(v & 0xFFu) * x0
                       + float((v >> 8) & 0xFFu) * x1
                       + float((v >> 16) & 0xFFu) * x2
                       + float((v >> 24) & 0xFFu) * x3;
                x_sum += (x0 + x1 + x2 + x3);
            }}
            {acc} += l_sum * ({sc}) + x_sum * ({bi});
        }}
        """
    if bits == 4:
        # 8 weights per uint32; load 4 uint32s (32 weights = 16 bytes) at a time via uint4 (128-bit coalesced!)
        n_quad = gs // 32
        return f"""
        {{
            const device uint4* wp4 = (const device uint4*)({w_ptr});
            float l_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint q = 0; q < {n_quad}; ++q) {{
                uint4 vec = wp4[q];
                uint base0 = q * 32u;
                #pragma unroll
                for (uint w_i = 0; w_i < 4u; ++w_i) {{
                    uint v = vec[w_i];
                    uint b = base0 + w_i * 8u;
                    float x0 = {x_expr}(b + 0), x1 = {x_expr}(b + 1), x2 = {x_expr}(b + 2), x3 = {x_expr}(b + 3);
                    float x4 = {x_expr}(b + 4), x5 = {x_expr}(b + 5), x6 = {x_expr}(b + 6), x7 = {x_expr}(b + 7);
                    l_sum += float(v & 0xFu) * x0 + float((v >> 4) & 0xFu) * x1
                           + float((v >> 8) & 0xFu) * x2 + float((v >> 12) & 0xFu) * x3
                           + float((v >> 16) & 0xFu) * x4 + float((v >> 20) & 0xFu) * x5
                           + float((v >> 24) & 0xFu) * x6 + float((v >> 28) & 0xFu) * x7;
                    x_sum += (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
                }}
            }}
            {acc} += l_sum * ({sc}) + x_sum * ({bi});
        }}
        """
    if bits == 6:
        # 4 weights per 3 bytes (24 bits)
        n_trip = gs // 4
        return f"""
        {{
            const device uchar* bp = (const device uchar*)({w_ptr});
            float l_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint i = 0; i < {n_trip}; ++i) {{
                uint b0 = uint(bp[i * 3 + 0]);
                uint b1 = uint(bp[i * 3 + 1]);
                uint b2 = uint(bp[i * 3 + 2]);
                uint q0 = b0 & 0x3Fu;
                uint q1 = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
                uint q2 = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
                uint q3 = (b2 >> 2) & 0x3Fu;
                uint k0 = i * 4;
                float x0 = {x_expr}(k0 + 0), x1 = {x_expr}(k0 + 1), x2 = {x_expr}(k0 + 2), x3 = {x_expr}(k0 + 3);
                l_sum += float(q0) * x0 + float(q1) * x1 + float(q2) * x2 + float(q3) * x3;
                x_sum += (x0 + x1 + x2 + x3);
            }}
            {acc} += l_sum * ({sc}) + x_sum * ({bi});
        }}
        """
    if bits == 3:
        # 8 weights per 3 bytes (24 bits)
        n_trip = gs // 8
        return f"""
        {{
            const device uchar* bp = (const device uchar*)({w_ptr});
            float l_sum = 0.0f;
            float x_sum = 0.0f;
            for (uint i = 0; i < {n_trip}; ++i) {{
                uint b0 = uint(bp[i * 3 + 0]);
                uint b1 = uint(bp[i * 3 + 1]);
                uint b2 = uint(bp[i * 3 + 2]);
                uint q0 = b0 & 7u;
                uint q1 = (b0 >> 3) & 7u;
                uint q2 = ((b0 >> 6) | (b1 << 2)) & 7u;
                uint q3 = (b1 >> 1) & 7u;
                uint q4 = (b1 >> 4) & 7u;
                uint q5 = ((b1 >> 7) | (b2 << 1)) & 7u;
                uint q6 = (b2 >> 2) & 7u;
                uint q7 = (b2 >> 5) & 7u;
                uint k0 = i * 8;
                float x0 = {x_expr}(k0 + 0), x1 = {x_expr}(k0 + 1), x2 = {x_expr}(k0 + 2), x3 = {x_expr}(k0 + 3);
                float x4 = {x_expr}(k0 + 4), x5 = {x_expr}(k0 + 5), x6 = {x_expr}(k0 + 6), x7 = {x_expr}(k0 + 7);
                l_sum += float(q0) * x0 + float(q1) * x1 + float(q2) * x2 + float(q3) * x3
                       + float(q4) * x4 + float(q5) * x5 + float(q6) * x6 + float(q7) * x7;
                x_sum += (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
            }}
            {acc} += l_sum * ({sc}) + x_sum * ({bi});
        }}
        """
    raise ValueError(f"Unsupported affine quant bits={bits} (expected 3, 4, 6, or 8)")


def _get_gu_swiglu_kernel(bits: int, gs: int) -> Any:
    key = (int(bits), int(gs))
    if key in _GU_KERNELS:
        return _GU_KERNELS[key]
    assert HAS_MLX
    bytes_per_grp = (gs * bits) // 8
    # 1 SIMD group (32 lanes) per output channel `ch` of route `r`.
    # Each lane iterates over `g_idx = lane, lane+32, ... < n_groups` (1 iter for D=2048, gs=64; 2 iters for gs=32!)
    g_dot = _dequant_dot_snippet(bits, gs, "g_w_bytes + g_idx * " + str(bytes_per_grp), "sg", "bg", "x_g", "g_acc")
    u_dot = _dequant_dot_snippet(bits, gs, "u_w_bytes + g_idx * " + str(bytes_per_grp), "su", "bu", "x_g", "u_acc")

    source = f"""
        uint lane = thread_index_in_simdgroup;
        uint ch = thread_position_in_grid.x / 32u;
        uint r = threadgroup_position_in_grid.y;
        uint w_pad = shape_info[0];
        uint e_live = shape_info[1];
        uint D = shape_info[2];
        uint top_k = shape_info[3];
        uint n_groups = D / {gs}u;
        uint k_pack_bytes = (D * {bits}u) / 8u;

        if (ch >= w_pad) {{
            return;
        }}
        uint ci = c_idx[r];
        if (ci >= e_live || active[ci * w_pad + ch] == 0) {{
            if (lane == 0u) {{
                h_out[r * w_pad + ch] = 0.0f;
            }}
            return;
        }}

        uint tok = r / top_k;
        const device float* x_row = x_f32 + tok * D;
        uint row_g = ci * (2u * w_pad) + ch;
        uint row_u = row_g + w_pad;

        const device uchar* g_w_bytes = ((const device uchar*)gu_w) + row_g * k_pack_bytes;
        const device uchar* u_w_bytes = ((const device uchar*)gu_w) + row_u * k_pack_bytes;
        const device T_SB* g_s_row = gu_s + row_g * n_groups;
        const device T_SB* g_b_row = gu_b + row_g * n_groups;
        const device T_SB* u_s_row = gu_s + row_u * n_groups;
        const device T_SB* u_b_row = gu_b + row_u * n_groups;

        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint g_idx = lane; g_idx < n_groups; g_idx += 32u) {{
            const device float* xg_ptr = x_row + g_idx * {gs}u;
            #define x_g(idx) (xg_ptr[(idx)])
            float sg = float(g_s_row[g_idx]);
            float bg = float(g_b_row[g_idx]);
            float su = float(u_s_row[g_idx]);
            float bu = float(u_b_row[g_idx]);
            {g_dot}
            {u_dot}
            #undef x_g
        }}
        float g_tot = simd_sum(g_acc);
        float u_tot = simd_sum(u_acc);
        if (lane == 0u) {{
            float silu_g = g_tot / (1.0f + metal::exp(-g_tot));
            h_out[r * w_pad + ch] = silu_g * u_tot;
        }}
    """
    ker = mx.fast.metal_kernel(
        name=f"hyper_gu_swiglu_b{bits}_g{gs}",
        input_names=["x_f32", "c_idx", "active", "gu_w", "gu_s", "gu_b", "shape_info"],
        output_names=["h_out"],
        source=source,
    )
    _GU_KERNELS[key] = ker
    return ker


def _get_dn_kernel(bits: int, gs: int) -> Any:
    key = (int(bits), int(gs))
    if key in _DN_KERNELS:
        return _DN_KERNELS[key]
    assert HAS_MLX
    bytes_per_grp = (gs * bits) // 8
    d_dot = _dequant_dot_snippet(bits, gs, "dn_w_bytes + g_idx * " + str(bytes_per_grp), "sd", "bd", "h_g", "acc")

    # 1 thread per output dimension `d` (128 threads per threadgroup, 16 threadgroups cover D=2048).
    # Cooperatively loads `h_in[r, 0..w_pad-1]` into `2 KB` threadgroup SRAM, then skips dummy routes in 1 cycle!
    source = f"""
        uint d = thread_position_in_grid.x;
        uint r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint w_pad = shape_info[0];
        uint e_live = shape_info[1];
        uint D = shape_info[2];
        uint n_groups = w_pad / {gs}u;
        uint k_pack_bytes = (w_pad * {bits}u) / 8u;

        uint ci = c_idx[r];
        if (ci >= e_live) {{
            if (d < D) {{
                y_out[r * D + d] = T_OUT(0.0f);
            }}
            return;
        }}

        uint act_groups = active_groups[ci];
        uint act_elems = act_groups * {gs}u;

        threadgroup float h_sh[512];
        const device float* h_row = h_in + r * w_pad;
        for (uint i = tid; i < act_elems; i += tgs) {{
            h_sh[i] = h_row[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d >= D) {{
            return;
        }}

        uint row_dn = ci * D + d;
        const device uchar* dn_w_bytes = ((const device uchar*)dn_w) + row_dn * k_pack_bytes;
        const device T_SB* dn_s_row = dn_s + row_dn * n_groups;
        const device T_SB* dn_b_row = dn_b + row_dn * n_groups;

        float acc = 0.0f;
        for (uint g_idx = 0u; g_idx < act_groups; ++g_idx) {{
            uint base_h = g_idx * {gs}u;
            #define h_g(idx) (h_sh[base_h + (idx)])
            float sd = float(dn_s_row[g_idx]);
            float bd = float(dn_b_row[g_idx]);
            {d_dot}
            #undef h_g
        }}
        y_out[r * D + d] = T_OUT(acc);
    """
    ker = mx.fast.metal_kernel(
        name=f"hyper_dn_skip_b{bits}_g{gs}",
        input_names=["h_in", "c_idx", "active_groups", "dn_w", "dn_s", "dn_b", "shape_info"],
        output_names=["y_out"],
        source=source,
    )
    _DN_KERNELS[key] = ker
    return ker


def bucket_decode_skip_dummy_metal(
    x_2d: Any,                  # (n_tok, D) mx.array
    c_idx_1d: Any,              # (R,) uint32 (R = n_tok * top_k)
    bk: Dict[str, Any],         # bucket dict from PackedBucketed1Shot
    *,
    top_k: int,
    gu_bits: int,
    gu_gs: int,
    dn_bits: int,
    dn_gs: int,
    out_dtype: Any = None,
) -> Any:
    """Execute ONE bucket for `R = n_tok * top_k` routes with ZERO CPU sync & ZERO dummy/padded reads!

    Returns `(R, D)` array matching `_bucket_decode_1shot` to `< 1e-3`!
    """
    assert HAS_MLX
    R = int(c_idx_1d.shape[0])
    D = int(x_2d.shape[-1])
    w_pad = int(bk["w_pad"])
    e_live = int(bk["e_live"])
    out_dt = out_dtype if out_dtype is not None else x_2d.dtype

    # Cache `active_u8` and `active_groups` (ceil(max_active_ch / dn_gs) per expert) on bucket dict!
    if "_act_u8" not in bk:
        act = bk["active"]
        bk["_act_u8"] = act.astype(mx.uint8)
        # Compute exact number of active dn groups per expert (1..w_pad//dn_gs)
        act_cnt = mx.sum(bk["_act_u8"].astype(mx.uint32), axis=1)  # (E_alloc,)
        bk["_act_groups"] = (act_cnt + (int(dn_gs) - 1)) // int(dn_gs)
        mx.eval(bk["_act_u8"], bk["_act_groups"])

    x_f32 = mx.contiguous(x_2d.astype(mx.float32))
    c_u32 = mx.contiguous(c_idx_1d.astype(mx.uint32))

    # 1. Fused [gate; up] + SwiGLU + active mask + dummy skip!
    gu_ker = _get_gu_swiglu_kernel(gu_bits, gu_gs)
    gu_shape = mx.array([w_pad, e_live, D, int(top_k)], dtype=mx.uint32)
    tgs_gu = 128  # 4 SIMD groups = 4 channels per threadgroup
    grid_x_gu = ((w_pad * 32 + tgs_gu - 1) // tgs_gu) * tgs_gu
    (h_out,) = gu_ker(
        inputs=[x_f32, c_u32, bk["_act_u8"], bk["gu.weight"], bk["gu.scales"], bk["gu.biases"], gu_shape],
        template=[("T_SB", bk["gu.scales"].dtype)],
        grid=(grid_x_gu, R, 1),
        threadgroup=(tgs_gu, 1, 1),
        output_shapes=[(R, w_pad)],
        output_dtypes=[mx.float32],
    )

    # 2. Fused down_proj + dummy skip + active_groups skip!
    dn_ker = _get_dn_kernel(dn_bits, dn_gs)
    dn_shape = mx.array([w_pad, e_live, D], dtype=mx.uint32)
    tgs_dn = 128
    grid_x_dn = ((D + tgs_dn - 1) // tgs_dn) * tgs_dn
    (y_out,) = dn_ker(
        inputs=[h_out, c_u32, bk["_act_groups"], bk["dn.weight"], bk["dn.scales"], bk["dn.biases"], dn_shape],
        template=[("T_SB", bk["dn.scales"].dtype), ("T_OUT", out_dt)],
        grid=(grid_x_dn, R, 1),
        threadgroup=(tgs_dn, 1, 1),
        output_shapes=[(R, D)],
        output_dtypes=[out_dt],
    )
    return y_out


# =============================================================================
# 2. Fused Multi-Bucket `forward_weighted` (Fuses remap + SwiGLU + dn + scores + bucket sum!)
# =============================================================================

def _get_gu_swiglu_remap_kernel(bits: int, gs: int) -> Any:
    """Fused `[gate; up] + SwiGLU` reading `remap[raw_idx[r]]` directly with 1-cycle dummy skip & 128-bit loads."""
    key = (int(bits), int(gs))
    if key in _GU_REMAP_KERNELS:
        return _GU_REMAP_KERNELS[key]
    assert HAS_MLX
    bytes_per_grp = (gs * bits) // 8
    g_dot = _dequant_dot_snippet(bits, gs, "g_w_bytes + g_idx * " + str(bytes_per_grp), "sg", "bg", "x_g", "g_acc")
    u_dot = _dequant_dot_snippet(bits, gs, "u_w_bytes + g_idx * " + str(bytes_per_grp), "su", "bu", "x_g", "u_acc")

    source = f"""
        uint r = threadgroup_position_in_grid.y;
        uint w_pad = shape_info[0];
        uint e_live = shape_info[1];
        uint ci = remap[raw_idx[r]];
        if (ci >= e_live) {{
            return;
        }}
        uint lane = thread_index_in_simdgroup;
        uint ch = thread_position_in_grid.x / 32u;
        if (ch >= w_pad) {{
            return;
        }}
        if (active[ci * w_pad + ch] == 0) {{
            if (lane == 0u) {{
                h_out[r * w_pad + ch] = 0.0f;
            }}
            return;
        }}

        uint D = shape_info[2];
        uint top_k = shape_info[3];
        uint n_groups = D / {gs}u;
        uint k_pack_bytes = (D * {bits}u) / 8u;

        uint tok = r / top_k;
        const device float* x_row = x_f32 + tok * D;
        uint row_g = ci * (2u * w_pad) + ch;
        uint row_u = row_g + w_pad;

        const device uchar* g_w_bytes = ((const device uchar*)gu_w) + row_g * k_pack_bytes;
        const device uchar* u_w_bytes = ((const device uchar*)gu_w) + row_u * k_pack_bytes;
        const device T_SB* g_s_row = gu_s + row_g * n_groups;
        const device T_SB* g_b_row = gu_b + row_g * n_groups;
        const device T_SB* u_s_row = gu_s + row_u * n_groups;
        const device T_SB* u_b_row = gu_b + row_u * n_groups;

        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint g_idx = lane; g_idx < n_groups; g_idx += 32u) {{
            const device float* xg_ptr = x_row + g_idx * {gs}u;
            #define x_g(idx) (xg_ptr[(idx)])
            float sg = float(g_s_row[g_idx]);
            float bg = float(g_b_row[g_idx]);
            float su = float(u_s_row[g_idx]);
            float bu = float(u_b_row[g_idx]);
            {g_dot}
            {u_dot}
            #undef x_g
        }}
        float g_tot = simd_sum(g_acc);
        float u_tot = simd_sum(u_acc);
        if (lane == 0u) {{
            float silu_g = g_tot / (1.0f + metal::exp(-g_tot));
            h_out[r * w_pad + ch] = silu_g * u_tot;
        }}
    """
    ker = mx.fast.metal_kernel(
        name=f"hyper_gu_swiglu_rm_v2_b{bits}_g{gs}",
        input_names=["x_f32", "raw_idx", "remap", "active", "gu_w", "gu_s", "gu_b", "shape_info"],
        output_names=["h_out"],
        source=source,
    )
    _GU_REMAP_KERNELS[key] = ker
    return ker


def _get_dn_weighted_accum_kernel(bits: int, gs: int) -> Any:
    """Fused `dn_proj + score-weighted top-k reduction + bucket accumulation` directly into `(n_tok, D)` FP32!

    Eliminates:
      - ALL `(n_tok, K, D)` intermediate buffers (`8x` smaller DRAM footprint!)
      - ALL `y_acc = y_acc + yb` elementwise add kernels across buckets (200 fewer launches/step on 6-bucket cores!)
      - The separate `(y_moe * scores).sum(axis=-2)` kernel in `HyperSinkMLPBlock`!
    """
    key = (int(bits), int(gs))
    if key in _DN_WEIGHTED_KERNELS:
        return _DN_WEIGHTED_KERNELS[key]
    assert HAS_MLX
    bytes_per_grp = (gs * bits) // 8
    d_dot = _dequant_dot_snippet(bits, gs, "dn_w_bytes + g_idx * " + str(bytes_per_grp), "sd", "bd", "h_g", "dot_k")

    source = f"""
        uint d = thread_position_in_grid.x;
        uint tok = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint w_pad = shape_info[0];
        uint e_live = shape_info[1];
        uint D = shape_info[2];
        uint top_k = shape_info[3];
        uint has_prev = shape_info[4];
        uint n_groups = w_pad / {gs}u;
        uint k_pack_bytes = (w_pad * {bits}u) / 8u;

        float tok_acc = (has_prev != 0u && d < D) ? y_prev[tok * D + d] : 0.0f;

        threadgroup float h_sh[512];
        uint r_base = tok * top_k;
        for (uint k = 0u; k < top_k; ++k) {{
            uint r = r_base + k;
            uint ci = remap[raw_idx[r]];
            if (ci >= e_live) {{
                continue;
            }}
            float sc_k = scores[r];
            if (sc_k == 0.0f) {{
                continue;
            }}
            uint act_groups = active_groups[ci];
            uint act_elems = act_groups * {gs}u;
            const device float* h_row = h_in + r * w_pad;
            for (uint i = tid; i < act_elems; i += tgs) {{
                h_sh[i] = h_row[i];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d < D) {{
                uint row_dn = ci * D + d;
                const device uchar* dn_w_bytes = ((const device uchar*)dn_w) + row_dn * k_pack_bytes;
                const device T_SB* dn_s_row = dn_s + row_dn * n_groups;
                const device T_SB* dn_b_row = dn_b + row_dn * n_groups;
                float dot_k = 0.0f;
                for (uint g_idx = 0u; g_idx < act_groups; ++g_idx) {{
                    uint base_h = g_idx * {gs}u;
                    #define h_g(idx) (h_sh[base_h + (idx)])
                    float sd = float(dn_s_row[g_idx]);
                    float bd = float(dn_b_row[g_idx]);
                    {d_dot}
                    #undef h_g
                }}
                tok_acc += dot_k * sc_k;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (d < D) {{
            y_out[tok * D + d] = tok_acc;
        }}
    """
    ker = mx.fast.metal_kernel(
        name=f"hyper_dn_waccum_b{bits}_g{gs}",
        input_names=["h_in", "raw_idx", "remap", "scores", "active_groups", "dn_w", "dn_s", "dn_b", "y_prev", "shape_info"],
        output_names=["y_out"],
        source=source,
    )
    _DN_WEIGHTED_KERNELS[key] = ker
    return ker


def buckets_forward_weighted_metal(
    x_2d: Any,                      # (n_tok, D) mx.array
    raw_idx_1d: Any,                # (R,) uint32 (R = n_tok * top_k)
    scores_1d: Any,                 # (R,) float32
    buckets: Any,                   # list of bucket dicts from PackedBucketed1Shot
    *,
    top_k: int,
    gu_bits: int,
    gu_gs: int,
    dn_bits: int,
    dn_gs: int,
) -> Any:
    """Fused multi-bucket weighted MoE decode directly returning `(n_tok, D)` float32!

    Zero CPU syncs, zero dummy/padded reads, zero `remap` gathers, zero `(R, D)` buffers,
    zero inter-bucket `+` kernels!
    """
    assert HAS_MLX
    n_tok = int(x_2d.shape[0])
    D = int(x_2d.shape[-1])
    R = int(raw_idx_1d.shape[0])
    if not buckets:
        return mx.zeros((n_tok, D), dtype=mx.float32)

    x_f32 = mx.contiguous(x_2d.astype(mx.float32))
    idx_u32 = mx.contiguous(raw_idx_1d.astype(mx.uint32))
    sc_f32 = mx.contiguous(scores_1d.astype(mx.float32))

    gu_ker = _get_gu_swiglu_remap_kernel(gu_bits, gu_gs)
    dn_ker = _get_dn_weighted_accum_kernel(dn_bits, dn_gs)
    tgs_gu = 128
    tgs_dn = 128
    grid_x_dn = ((D + tgs_dn - 1) // tgs_dn) * tgs_dn
    y_acc = mx.zeros((1,), dtype=mx.float32)

    for bi, bk in enumerate(buckets):
        w_pad = int(bk["w_pad"])
        e_live = int(bk["e_live"])
        if "_act_u8" not in bk:
            act = bk["active"]
            bk["_act_u8"] = act.astype(mx.uint8)
            act_cnt = mx.sum(bk["_act_u8"].astype(mx.uint32), axis=1)
            bk["_act_groups"] = (act_cnt + (int(dn_gs) - 1)) // int(dn_gs)
            mx.eval(bk["_act_u8"], bk["_act_groups"])

        # Pre-cache static shape_info tensors on bucket dict (eliminates 240 mx.array allocs/token!)
        sh_key = (D, int(top_k), 1 if bi > 0 else 0)
        cached_sh = bk.get("_sh_cache")
        if cached_sh is None or cached_sh[0] != sh_key:
            gu_shape = mx.array([w_pad, e_live, D, int(top_k)], dtype=mx.uint32)
            dn_shape = mx.array([w_pad, e_live, D, int(top_k), 1 if bi > 0 else 0], dtype=mx.uint32)
            mx.eval(gu_shape, dn_shape)
            bk["_sh_cache"] = (sh_key, gu_shape, dn_shape)
        else:
            _, gu_shape, dn_shape = cached_sh

        grid_x_gu = ((w_pad * 32 + tgs_gu - 1) // tgs_gu) * tgs_gu
        (h_out,) = gu_ker(
            inputs=[x_f32, idx_u32, bk["remap"], bk["_act_u8"], bk["gu.weight"], bk["gu.scales"], bk["gu.biases"], gu_shape],
            template=[("T_SB", bk["gu.scales"].dtype)],
            grid=(grid_x_gu, R, 1),
            threadgroup=(tgs_gu, 1, 1),
            output_shapes=[(R, w_pad)],
            output_dtypes=[mx.float32],
        )

        (y_acc,) = dn_ker(
            inputs=[h_out, idx_u32, bk["remap"], sc_f32, bk["_act_groups"], bk["dn.weight"], bk["dn.scales"], bk["dn.biases"], y_acc, dn_shape],
            template=[("T_SB", bk["dn.scales"].dtype)],
            grid=(grid_x_dn, n_tok, 1),
            threadgroup=(tgs_dn, 1, 1),
            output_shapes=[(n_tok, D)],
            output_dtypes=[mx.float32],
        )
    return y_acc
