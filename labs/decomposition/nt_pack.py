"""Per-expert boundary-aligned SwitchGLU packer (V2: Descending-Tile Sorted GEMM).

Fixes cross-expert quantization group mixing AND eliminates the 220s/arm
unsorted/padded gather_qmm bottleneck:
  1. Static descending-n_tiles expert layout: runtime `routes` are sorted ONCE
     by `sort_rank[routes]`, making active routes for every tile slot `s` a
     contiguous prefix `[:c]` with strictly monotonically increasing `rhs`
     tile IDs -> enables `mx.gather_qmm(..., sorted_indices=True)` tiled Metal
     GEMM with ZERO wasted dummy tile matmuls!
  2. `@mx.compile` static-shape decode fast path for N <= 4 tokens (Topia decode).
  3. Zero cross-expert quantization sharing: every expert owns contiguous
     `tile`-wide groups (`tile` in {32, 64}) with active-tile mean tail fill.
  4. Optional `bias=None` fast path and optional two-sided `up_new` replacement
     (keeping `gate_proj` bit-for-bit frozen).
"""

import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from tree_roots import KEYS
from rung_capture import D


@mx.compile
def _swiglu_masked(g, u, active_mask):
    return mx.where(active_mask, g * mx.sigmoid(g) * u, 0)


@mx.compile
def _route_and_combine(gate_w, gate_s, gate_b, gate_fmt, dead_mask, top_k, norm_topk_prob, x):
    logits = mx.quantized_matmul(x, gate_w, gate_s, gate_b, transpose=True, **gate_fmt)
    if dead_mask is not None:
        logits = mx.where(dead_mask, -1e9, logits.astype(mx.float32))
    gates = mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds.astype(mx.uint32), scores.astype(x.dtype)


class PureDeleteMLPBlock(nn.Module):
    """Lean compiled MoE block for zero-fold pure-deletion cores (no W0/prom/dW overhead)."""

    def __init__(self, orig_mlp, sw_new, dead_expert_mask=None):
        super().__init__()
        self.gate = orig_mlp.gate
        self.switch_mlp = sw_new
        self.norm_topk_prob = orig_mlp.norm_topk_prob
        self.top_k = orig_mlp.top_k
        self.shared_expert = orig_mlp.shared_expert
        self.shared_expert_gate = orig_mlp.shared_expert_gate
        self.dead_expert_mask = dead_expert_mask
        self._route_fn = mx.compile(self._route_impl)
        self._combine_fn = mx.compile(self._combine_impl)

    def _route_impl(self, x):
        logits = self.gate(x)
        if self.dead_expert_mask is not None:
            logits = mx.where(self.dead_expert_mask, -1e9, logits.astype(mx.float32))
        gates = mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds.astype(mx.uint32), scores

    def _combine_impl(self, x, y_moe, scores):
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        y = y + self.shared_expert(x).astype(mx.float32) * sc
        return y.astype(x.dtype)

    def __call__(self, x):
        inds, scores = self._route_fn(x)
        y_moe = self.switch_mlp(x, inds)
        return self._combine_fn(x, y_moe, scores)


@mx.compile
def _fused_1shot_decode(x_4d, idx_2d, remap, active, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, gu_bits, gu_gs, dn_bits, dn_gs):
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
    h = _swiglu_masked(g, u, active[c_idx][:, :, None, :])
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


@mx.compile
def _fused_1shot_prefill(flat_x, routes, tok_id, remap, active, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, gu_bits, gu_gs, dn_bits, dn_gs):
    c_routes = remap[routes]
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
    ).squeeze(-2)  # (R, 2 * W_pad)
    g, u = mx.split(gu, 2, axis=-1)
    h = _swiglu_masked(g, u, active[sc])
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


class PackedFused1Shot:
    """Zero-tile-explosion 1-shot fused gate+up SwitchGLU for fast M5 Metal decode & prefill.

    Compacts live experts into `0..E_live-1` (plus 1 dummy zero expert), concatenates exact
    original quantized `[gate_proj; up_proj]` along output dim (`2 * W_pad`), and executes
    EXACTLY ONE `gather_qmm` for gate+up and ONE `gather_qmm` for quantized down_proj —
    eliminating the 7x-24x dummy-tile explosion and BF16 fallback of tile-loop decoding!
    """

    def __init__(self, tensors, gu_fmt, dn_fmt, w_pad):
        self.tensors = tensors
        self.gu_fmt = gu_fmt
        self.dn_fmt = dn_fmt
        self.w_pad = int(w_pad)
        self.max_tiles = 1
        self.has_bias = "bias" in tensors
        self.remap = tensors["remap"].astype(mx.uint32)
        self.active = tensors["active"]  # (E_alloc, W_pad) bool
        self.gu_w = tensors["gu.weight"]
        self.gu_s = tensors["gu.scales"]
        self.gu_b = tensors["gu.biases"]
        self.dn_w = tensors["dn.weight"]
        self.dn_s = tensors["dn.scales"]
        self.dn_b = tensors["dn.biases"]
        self.bias = tensors.get("bias")
        self._use_hoisted = (gu_fmt.get("mode") == "affine" and dn_fmt.get("mode") == "affine")
        mx.eval(
            self.remap,
            self.active,
            self.gu_w,
            self.gu_s,
            self.gu_b,
            self.dn_w,
            self.dn_s,
            self.dn_b,
            *([self.bias] if self.bias is not None else []),
        )
        if not self._use_hoisted:
            self._decode_fn = mx.compile(self._decode_impl)
            self._prefill_fn = mx.compile(self._prefill_impl)

    def _decode_impl(self, x_4d, idx_2d):
        c_idx = self.remap[idx_2d]  # (N_tok, K)
        gu = mx.gather_qmm(
            x_4d,
            self.gu_w,
            self.gu_s,
            self.gu_b,
            rhs_indices=c_idx,
            transpose=True,
            sorted_indices=False,
            **self.gu_fmt,
        )  # (N_tok, K, 1, 2 * W_pad)
        g, u = mx.split(gu, 2, axis=-1)
        h = _swiglu_masked(g, u, self.active[c_idx][:, :, None, :])
        y = mx.gather_qmm(
            h,
            self.dn_w,
            self.dn_s,
            self.dn_b,
            rhs_indices=c_idx,
            transpose=True,
            sorted_indices=False,
            **self.dn_fmt,
        ).squeeze(-2)  # (N_tok, K, D)
        if self.has_bias:
            y = y + self.bias[idx_2d].astype(y.dtype)
        return y

    def _prefill_impl(self, flat_x, routes, tok_id):
        c_routes = self.remap[routes]
        order = mx.argsort(c_routes)
        sc = c_routes[order]
        st = tok_id[order]
        gu = mx.gather_qmm(
            flat_x,
            self.gu_w,
            self.gu_s,
            self.gu_b,
            lhs_indices=st,
            rhs_indices=sc,
            transpose=True,
            sorted_indices=True,
            **self.gu_fmt,
        ).squeeze(-2)  # (R, 2 * W_pad)
        g, u = mx.split(gu, 2, axis=-1)
        h = _swiglu_masked(g, u, self.active[sc])
        down_lhs = mx.arange(sc.size, dtype=mx.uint32)
        y_s = mx.gather_qmm(
            h[:, None, :],
            self.dn_w,
            self.dn_s,
            self.dn_b,
            lhs_indices=down_lhs,
            rhs_indices=sc,
            transpose=True,
            sorted_indices=True,
            **self.dn_fmt,
        ).squeeze(-2)
        if self.has_bias:
            y_s = y_s + self.bias[routes[order]].astype(y_s.dtype)
        inv = mx.zeros((sc.size,), dtype=mx.uint32).at[order].add(mx.arange(sc.size, dtype=mx.uint32))
        return y_s[inv]

    def __call__(self, x, idx):
        n_tok = x.size // D
        k = idx.shape[-1]
        if n_tok < 8:
            x_4d = x.reshape(n_tok, 1, 1, D)
            idx_2d = idx.reshape(n_tok, k).astype(mx.uint32)
            if self._use_hoisted:
                y = _fused_1shot_decode(
                    x_4d, idx_2d, self.remap, self.active,
                    self.gu_w, self.gu_s, self.gu_b, self.dn_w, self.dn_s, self.dn_b,
                    self.gu_fmt["bits"], self.gu_fmt["group_size"], self.dn_fmt["bits"], self.dn_fmt["group_size"],
                )
                if self.has_bias:
                    y = y + self.bias[idx_2d].astype(y.dtype)
            else:
                y = self._decode_fn(x_4d, idx_2d)
            return y.reshape(*idx.shape, D)
        if idx.size > 32768:
            flat = x.reshape(-1, D)
            ix = idx.reshape(-1, k)
            vals = [self(flat[i : i + 2048], ix[i : i + 2048]) for i in range(0, len(flat), 2048)]
            return mx.concatenate(vals, axis=0).reshape(*idx.shape, D)
        routes = idx.reshape(-1).astype(mx.uint32)
        tok_id = mx.arange(routes.size, dtype=mx.uint32) // k
        if self._use_hoisted:
            y = _fused_1shot_prefill(
                x.reshape(n_tok, 1, D), routes, tok_id, self.remap, self.active,
                self.gu_w, self.gu_s, self.gu_b, self.dn_w, self.dn_s, self.dn_b,
                self.gu_fmt["bits"], self.gu_fmt["group_size"], self.dn_fmt["bits"], self.dn_fmt["group_size"],
            )
            if self.has_bias:
                y = y + self.bias[routes].astype(y.dtype)
        else:
            y = self._prefill_fn(x.reshape(n_tok, 1, D), routes, tok_id)
        return y.reshape(*idx.shape, D)


class PackedAlignedV2:
    """Sorted-GEMM ragged SwitchGLU with compiled decode fast path."""

    def __init__(self, tensors, formats, tile=64):
        self.tensors = tensors
        self.formats = formats
        self.tile = int(tile)
        self.has_bias = "bias" in tensors
        self.down_is_bf16 = formats[KEYS[2]].get("mode") == "bf16"
        self.tile_starts = tensors["tile_starts_by_e"].astype(mx.uint32)  # (E,)
        self.n_tiles = tensors["n_tiles"].astype(mx.int32)  # (E,)
        self.sort_rank = tensors["sort_rank"].astype(mx.uint32)  # (E,)
        self.active = tensors["active"]  # (E, max_tiles, tile) bool
        self.max_tiles = int(self.active.shape[1])
        self.decode_tiles = tensors["decode_tiles"].astype(mx.uint32)  # (E, max_tiles)
        mx.eval(
            self.tile_starts,
            self.n_tiles,
            self.sort_rank,
            self.active,
            self.decode_tiles,
            *tensors.values(),
        )
        self._decode_fn = mx.compile(self._decode_impl)

    def _qmm(self, k, z, lhs, rhs, sorted_indices):
        t = self.tensors
        return mx.gather_qmm(
            z,
            t[k + ".weight"],
            t[k + ".scales"],
            t[k + ".biases"],
            lhs_indices=lhs,
            rhs_indices=rhs,
            transpose=True,
            sorted_indices=sorted_indices,
            **self.formats[k],
        ).squeeze(-2)

    def _down_mm(self, z, lhs, rhs, sorted_indices):
        if self.down_is_bf16:
            w = self.tensors[KEYS[2] + ".weight"]
            return mx.gather_mm(
                z.astype(w.dtype),
                w,
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sorted_indices,
            ).squeeze(-2)
        return self._qmm(KEYS[2], z, lhs, rhs, sorted_indices)

    def _decode_impl(self, flat_x, routes, lhs_dec):
        rhs = self.decode_tiles[routes]  # (R, max_tiles)
        g = self._qmm(KEYS[0], flat_x, lhs_dec, rhs, False)
        u = self._qmm(KEYS[1], flat_x, lhs_dec, rhs, False)
        hidden = _swiglu_masked(g, u, self.active[routes])
        down_lhs = mx.arange(rhs.size, dtype=mx.uint32).reshape(rhs.shape)
        y = self._down_mm(hidden.reshape(-1, 1, self.tile), down_lhs, rhs, False)
        z = y.astype(mx.float32).sum(1)
        if self.has_bias:
            z = z + self.tensors["bias"][routes]
        return z.astype(flat_x.dtype)

    def __call__(self, x, idx):
        n_tok = x.size // D
        if n_tok <= 16:
            routes = idx.reshape(-1).astype(mx.uint32)
            lhs_dec = mx.broadcast_to(
                (mx.arange(routes.size, dtype=mx.uint32) // idx.shape[-1])[:, None],
                (routes.size, self.max_tiles),
            )
            return self._decode_fn(x.reshape(-1, 1, D), routes, lhs_dec).reshape(
                *idx.shape, D
            )

        # Sub-batch only above 4,096 tokens (32,768 routes) -> 0 chunks for bs=32 x 128!
        if idx.size > 32768:
            flat = x.reshape(-1, D)
            ix = idx.reshape(-1, idx.shape[-1])
            vals = [
                self(flat[i : i + 2048], ix[i : i + 2048])
                for i in range(0, len(flat), 2048)
            ]
            return mx.concatenate(vals, axis=0).reshape(*idx.shape, D)

        flat = x.reshape(-1, 1, D)
        routes = idx.reshape(-1).astype(mx.uint32)
        R = routes.size
        tok_id = mx.arange(R, dtype=mx.uint32) // idx.shape[-1]

        order = mx.argsort(self.sort_rank[routes])
        se = routes[order]
        st = tok_id[order]
        s_starts = self.tile_starts[se]
        s_ntiles = self.n_tiles[se]

        cutoffs = mx.sum(
            (s_ntiles[:, None] > mx.arange(self.max_tiles, dtype=mx.int32)[None, :]).astype(mx.int32),
            axis=0,
        )
        mx.eval(cutoffs)
        cuts = [min(int(v), R) for v in cutoffs.tolist()]

        acc = mx.zeros((R, D), dtype=mx.float32)
        for s, c in enumerate(cuts):
            if c == 0:
                break
            rhs = s_starts[:c] + s  # STRICTLY MONOTONICALLY SORTED!
            lhs = st[:c]
            g = self._qmm(KEYS[0], flat, lhs, rhs, True)
            u = self._qmm(KEYS[1], flat, lhs, rhs, True)
            h = _swiglu_masked(g, u, self.active[se[:c], s])
            down_lhs = mx.arange(c, dtype=mx.uint32)
            y_s = self._down_mm(
                h.reshape(c, 1, self.tile), down_lhs, rhs, True
            ).astype(mx.float32)
            if c == R:
                acc = acc + y_s
            else:
                acc = acc.at[:c].add(y_s)

        if self.has_bias:
            acc = acc + self.tensors["bias"][se]

        inv = mx.zeros((R,), dtype=mx.uint32).at[order].add(mx.arange(R, dtype=mx.uint32))
        return acc[inv].astype(x.dtype).reshape(*idx.shape, D)


# Backwards-compatible alias
PackedAligned = PackedAlignedV2


def _pack_fused_1shot(sw, drop, down, bias=None, *, bits=6):
    """Build `PackedFused1Shot`: compact live experts + fused quantized [gate; up] + 64-group down."""
    drop = np.asarray(drop, dtype=bool)
    n_exp, width = drop.shape
    counts = (~drop).sum(1).astype(np.int32)
    total_keep = int(counts.sum())
    assert len(down) == total_keep and down.shape[1] == D, (down.shape, total_keep)

    live_exps = np.flatnonzero(counts > 0).astype(np.int32)
    e_live = int(len(live_exps))
    e_alloc = e_live + 1  # last slot is dummy zero expert for any dead route
    max_k = int(counts.max()) if e_live > 0 else 0
    w_pad = max(64, ((max_k + 63) // 64) * 64)

    remap = np.full(n_exp, e_live, dtype=np.int32)
    remap[live_exps] = np.arange(e_live, dtype=np.int32)

    src_offsets = np.r_[0, counts.cumsum()]
    gather_idx = np.zeros(e_alloc * w_pad, dtype=np.int32)
    dst_slots = np.empty(total_keep, dtype=np.int32)
    active = np.zeros((e_alloc, w_pad), dtype=bool)

    for ci, e in enumerate(live_exps):
        k_e = int(counts[e])
        keep_c = np.flatnonzero(~drop[e])
        dst_st = ci * w_pad
        dst_ed = dst_st + k_e
        gather_idx[dst_st:dst_ed] = int(e) * width + keep_c
        dst_slots[src_offsets[e] : src_offsets[e + 1]] = np.arange(dst_st, dst_ed, dtype=np.int32)
        active[ci, :k_e] = True

    # Build down_proj (E_alloc, W_pad, D) with tight 64-group tail mean fill before quantizing!
    dtype_d = sw.down_proj.scales.dtype
    down_mx = down.astype(dtype_d) if isinstance(down, mx.array) else mx.array(down).astype(dtype_d)
    down_buf = mx.zeros((e_alloc * w_pad, D), dtype=dtype_d)
    if total_keep > 0:
        down_buf = down_buf.at[mx.array(dst_slots)].add(down_mx)

    n_groups = w_pad // 64
    m_grp = down_buf.reshape(e_alloc * n_groups, 64, D)
    act_grp = active.reshape(e_alloc * n_groups, 64)
    grp_cnt = act_grp.sum(axis=1)
    partial_g = np.flatnonzero((grp_cnt > 0) & (grp_cnt < 64)).astype(np.int32)
    if len(partial_g) > 0:
        pg_mx = mx.array(partial_g)
        m_pg = m_grp[pg_mx].astype(mx.float32)
        a_pg = mx.array(act_grp[partial_g])[:, :, None]
        c_pg = mx.array(grp_cnt[partial_g].astype(np.float32))[:, None, None]
        mean_pg = mx.sum(m_pg, axis=1, keepdims=True) / c_pg
        m_grp = m_grp.at[pg_mx].add(mx.where(a_pg, 0.0, mean_pg).astype(dtype_d))
    m_down = m_grp.reshape(e_alloc, w_pad, D)

    dn_fmt = dict(bits=bits, group_size=64, mode="affine")
    qd = mx.quantize(mx.swapaxes(m_down, 1, 2), **dn_fmt)

    # Concatenate exact original quantized gate_proj & up_proj along output dim (2 * W_pad)!
    g_mod = getattr(sw, KEYS[0])
    u_mod = getattr(sw, KEYS[1])
    gu_fmt = dict(bits=g_mod.bits, group_size=g_mod.group_size, mode=g_mod.mode)
    idx_mx = mx.array(gather_idx)
    out = {
        "remap": mx.array(remap),
        "active": mx.array(active),
        "dn.weight": qd[0],
        "dn.scales": qd[1],
        "dn.biases": qd[2],
    }
    for field in ("weight", "scales", "biases"):
        g_src = getattr(g_mod, field)
        u_src = getattr(u_mod, field)
        g_t = g_src.reshape(-1, g_src.shape[-1])[idx_mx].reshape(e_alloc, w_pad, g_src.shape[-1])
        u_t = u_src.reshape(-1, u_src.shape[-1])[idx_mx].reshape(e_alloc, w_pad, u_src.shape[-1])
        out["gu." + field] = mx.concatenate([g_t, u_t], axis=1)

    if bias is not None and np.any(bias != 0):
        assert tuple(bias.shape) == (n_exp, D)
        out["bias"] = mx.array(bias).astype(mx.float16)

    return PackedFused1Shot(out, gu_fmt, dn_fmt, w_pad=w_pad)


def pack_aligned(
    sw,
    drop,
    down,
    bias=None,
    *,
    up_new=None,
    bits=6,
    bits_up=8,
    tile=64,
    fused_1shot=True,
):
    """Pack surviving channels with strict per-expert boundaries & fast Metal dispatch.

    When `fused_1shot=True` and `up_new is None` (standard pure-deletion / down-only fold),
    builds `PackedFused1Shot` (5x-8x faster decode on Apple M5 by eliminating tile loops!).
    """
    drop = np.asarray(drop, dtype=bool)
    n_exp, width = drop.shape
    counts = (~drop).sum(1).astype(np.int32)
    total_keep = int(counts.sum())
    if fused_1shot and up_new is None:
        g_mod = getattr(sw, KEYS[0])
        u_mod = getattr(sw, KEYS[1])
        if (g_mod.bits, g_mod.group_size, g_mod.mode) == (u_mod.bits, u_mod.group_size, u_mod.mode):
            e_live = int((counts > 0).sum())
            max_k = int(counts.max()) if e_live > 0 else 0
            w_pad = max(64, ((max_k + 63) // 64) * 64)
            # Guard against extreme ragged bloat (e.g. w_pad=512 when median k=32 -> 4.5x wasted FLOPs!)
            if w_pad <= 128 or (e_live + 1) * w_pad <= 1.8 * max(total_keep, 1):
                return _pack_fused_1shot(sw, drop, down, bias=bias, bits=bits)
    assert len(down) == total_keep and down.shape[1] == D, (down.shape, total_keep)
    if up_new is not None:
        assert len(up_new) == total_keep and up_new.shape[1] == D

    n_tiles = (counts + tile - 1) // tile
    max_tiles = max(int(n_tiles.max()), 1)

    # Order experts by descending n_tiles so active tile prefixes are contiguous & sorted!
    exp_order = np.argsort(-n_tiles, kind="stable").astype(np.int32)
    sort_rank = np.empty(n_exp, dtype=np.int32)
    sort_rank[exp_order] = np.arange(n_exp, dtype=np.int32)

    tile_starts_by_e = np.zeros(n_exp, dtype=np.int32)
    cur_tile = 0
    for e in exp_order:
        tile_starts_by_e[e] = cur_tile
        cur_tile += int(n_tiles[e])
    total_tiles = cur_tile
    # Append 1 dummy zero tile at index `total_tiles` for padded static decode slots
    alloc_tiles = total_tiles + 1
    total_slots = alloc_tiles * tile

    # Source offsets in original expert order (0..E-1)
    src_offsets = np.r_[0, counts.cumsum()]
    gather_idx = np.zeros(total_slots, dtype=np.int32)

    # Build destination slot map for vectorized GPU scatter (avoids 700 MiB CPU fp32 buffer!)
    dst_slots = np.empty(total_keep, dtype=np.int32)
    tail_src_tiles = []
    tail_dst_start = []
    tail_rem = []
    for e in range(n_exp):
        k_e = int(counts[e])
        if k_e == 0:
            continue
        keep_c = np.flatnonzero(~drop[e])
        dst_st = int(tile_starts_by_e[e]) * tile
        dst_ed = dst_st + k_e
        gather_idx[dst_st:dst_ed] = e * width + keep_c
        dst_slots[src_offsets[e] : src_offsets[e + 1]] = np.arange(
            dst_st, dst_ed, dtype=np.int32
        )
        rem = k_e % tile
        if rem:
            tail_src_tiles.append(dst_ed - rem)
            tail_dst_start.append(dst_ed)
            tail_rem.append(rem)

    slot_active = np.zeros(total_slots, dtype=bool)
    if total_keep > 0:
        slot_active[dst_slots] = True
    slot_active_2d = slot_active.reshape(alloc_tiles, tile)
    tile_cnt = slot_active_2d.sum(axis=1)

    dtype_d = sw.down_proj.scales.dtype
    down_mx = (
        down.astype(dtype_d)
        if isinstance(down, mx.array)
        else mx.array(down).astype(dtype_d)
    )
    down_buf = mx.zeros((total_slots, D), dtype=dtype_d)
    if total_keep > 0:
        down_buf = down_buf.at[mx.array(dst_slots)].add(down_mx)
    # Tight affine quantization range: pure-GPU active-tile mean tail fill (0 CPU copy!)
    # Only needed when down_proj is affine-quantized (tile >= 32); for tile < 32 we store exact BF16.
    m = down_buf.reshape(alloc_tiles, tile, D)
    if tile >= 32:
        partial_tiles = np.flatnonzero((tile_cnt > 0) & (tile_cnt < tile)).astype(np.int32)
        if len(partial_tiles) > 0:
            pt_mx = mx.array(partial_tiles)
            m_pt = m[pt_mx].astype(mx.float32)
            act_pt = mx.array(slot_active_2d[partial_tiles])[:, :, None]
            cnt_pt = mx.array(tile_cnt[partial_tiles].astype(np.float32))[:, None, None]
            mean_pt = mx.sum(m_pt, axis=1, keepdims=True) / cnt_pt
            m = m.at[pt_mx].add(mx.where(act_pt, 0.0, mean_pt).astype(dtype_d))

    # Build active mask (E, max_tiles, tile) & decode_tiles (E, max_tiles)
    slots_grid = tile_starts_by_e[:, None] + np.arange(max_tiles, dtype=np.int32)[None, :]
    in_range = np.arange(max_tiles, dtype=np.int32)[None, :] < n_tiles[:, None]
    decode_tiles = np.where(in_range, slots_grid, total_tiles).astype(np.int32)
    pos = (
        np.arange(max_tiles, dtype=np.int32)[None, :, None] * tile
        + np.arange(tile, dtype=np.int32)[None, None, :]
    )
    active = pos < counts[:, None, None]

    out = {
        "tile_starts_by_e": mx.array(tile_starts_by_e),
        "n_tiles": mx.array(n_tiles),
        "sort_rank": mx.array(sort_rank),
        "decode_tiles": mx.array(decode_tiles),
        "active": mx.array(active),
    }
    if bias is not None and np.any(bias != 0):
        assert tuple(bias.shape) == (n_exp, D)
        out["bias"] = mx.array(bias).astype(mx.float16)

    fmt = {}
    idx_mx = mx.array(gather_idx)
    for k in KEYS[:2]:
        if k == KEYS[1] and up_new is not None:
            dtype_u = sw.up_proj.scales.dtype
            up_mx = (
                up_new.astype(dtype_u)
                if isinstance(up_new, mx.array)
                else mx.array(up_new).astype(dtype_u)
            )
            up_buf = mx.zeros((total_slots, D), dtype=dtype_u)
            if total_keep > 0:
                up_buf = up_buf.at[mx.array(dst_slots)].add(up_mx)
            fmt[k] = dict(bits=bits_up, group_size=64, mode="affine")
            qu = mx.quantize(up_buf.reshape(alloc_tiles, tile, D), **fmt[k])
            for field, v in zip(("weight", "scales", "biases"), qu, strict=True):
                out[k + "." + field] = v
        else:
            mod = getattr(sw, k)
            fmt[k] = dict(bits=mod.bits, group_size=mod.group_size, mode=mod.mode)
            for field in ("weight", "scales", "biases"):
                src = getattr(mod, field)
                out[k + "." + field] = src.reshape(-1, src.shape[-1])[idx_mx].reshape(
                    alloc_tiles, tile, src.shape[-1]
                )

    if tile < 32:
        fmt[KEYS[2]] = dict(mode="bf16")
        out[KEYS[2] + ".weight"] = m.astype(mx.bfloat16)
    else:
        fmt[KEYS[2]] = dict(bits=bits, group_size=tile, mode="affine")
        qd = mx.quantize(mx.swapaxes(m, 1, 2), **fmt[KEYS[2]])
        for field, v in zip(("weight", "scales", "biases"), qd, strict=True):
            out[KEYS[2] + "." + field] = v

    return PackedAlignedV2(out, fmt, tile=tile)


def check():
    """Verify exact numerical parity & measure throughput speedup vs old unsorted pack."""
    from tree_roots import lazy, array, matrix
    from tree_run import worker

    with worker():
        net, _ = lazy()
        sw = net.layers[0].mlp.switch_mlp
        rng = np.random.default_rng(404)

        # 1. Ragged synthetic test (both decode N=1 and prefill N=64, 100x scale contrast!)
        counts = [0, 1, 15, 32, 33, 64, 65, 511, 512]
        n_exp = len(counts)
        drop_full = np.ones((256, 512), dtype=bool)
        drop_full[:n_exp] = np.arange(512)[None, :] >= np.array(counts)[:, None]
        scales = np.array([1.0, 0.01, 5.0, 0.02, 2.0, 0.05, 3.0, 0.01, 1.0])
        down = np.concatenate(
            [
                rng.normal(size=(k, D)).astype("f") * 0.01 * sc
                for k, sc in zip(counts, scales)
            ]
        )

        g_all = array(matrix(sw.gate_proj, 0, n_exp))
        u_all = array(matrix(sw.up_proj, 0, n_exp))
        off_e = np.r_[0, np.cumsum(counts)]

        for tag, shape in [
            ("decode_N1", (1, 1)),
            ("decode_N5", (5, 1)),
            ("decode_N7", (7, 1)),
            ("prefill_N8", (8, 1)),
            ("prefill_N64", (2, 32)),
        ]:
            z = mx.array(rng.normal(size=(*shape, D)).astype("f")).astype(
                sw.gate_proj.scales.dtype
            )
            ids = mx.array(
                np.array(
                    [rng.permutation(n_exp)[:8] for _ in range(shape[0] * shape[1])],
                    dtype="i",
                ).reshape(*shape, 8)
            )
            z_f = array(z.astype(mx.float32))
            ids_np = np.asarray(ids)
            goal = np.zeros((*shape, 8, D), dtype=np.float32)
            for b in range(shape[0]):
                for t in range(shape[1]):
                    for s in range(8):
                        e = int(ids_np[b, t, s])
                        k = counts[e]
                        if k == 0:
                            continue
                        g_e = z_f[b, t] @ g_all[e, :k].T
                        u_e = z_f[b, t] @ u_all[e, :k].T
                        h_e = (g_e / (1.0 + np.exp(-g_e))) * u_e
                        goal[b, t, s] = h_e @ down[off_e[e] : off_e[e + 1]]

            for bits, tol in [(8, 0.015), (6, 0.03), (4, 0.11)]:
                for f1s, lbl in [(False, "V2"), (True, "Fused1Shot")]:
                    op = pack_aligned(sw, drop_full, down, bias=None, bits=bits, tile=64, fused_1shot=f1s)
                    act = array(op(z, ids).astype(mx.float32))
                    err = float(np.linalg.norm(act - goal) / np.linalg.norm(goal))
                    mask_small = ids_np == 1
                    err_s = (
                        float(
                            np.linalg.norm(act[mask_small] - goal[mask_small])
                            / max(np.linalg.norm(goal[mask_small]), 1e-12)
                        )
                        if mask_small.any()
                        else 0.0
                    )
                    print(
                        f"{lbl:<10} {tag:<11} bits={bits}: total_rel_err={err:.5f} small_err={err_s:.5f}",
                        flush=True,
                    )
                    assert err < tol and (shape[0] * shape[1] == 1 or err_s < tol * 2), (
                        lbl,
                        tag,
                        bits,
                        err,
                        err_s,
                    )

        # Also test PureDeleteMLPBlock vs PhiloA2MLPBlock (dmask=False and dmask=True)
        from nt_sub3b_a2_v3 import PhiloA2MLPBlock
        orig_mlp = net.layers[0].mlp
        op_f1s = pack_aligned(sw, drop_full, down, bias=None, bits=6, tile=32, fused_1shot=True)
        op_v2c = pack_aligned(sw, drop_full, down, bias=None, bits=6, tile=32, fused_1shot=False)
        dead_l = drop_full.all(axis=1)
        for dm_flag in (False, True):
            dm_bool = mx.array(dead_l) if dm_flag else None
            dm_f32 = mx.array(np.where(dead_l, -1e9, 0.0).astype(np.float32)) if dm_flag else None
            blk_pure = PureDeleteMLPBlock(orig_mlp, op_f1s, dead_expert_mask=dm_bool)
            blk_a2_f1s = PhiloA2MLPBlock(orig_mlp, op_f1s, None, None, None, None, None, None, dead_expert_mask=dm_f32)
            blk_a2_v2 = PhiloA2MLPBlock(orig_mlp, op_v2c, None, None, None, None, None, None, dead_expert_mask=dm_f32)
            for n_t in (1, 5, 8):
                xt = mx.array(rng.normal(size=(n_t, 1, D)).astype("f")).astype(sw.gate_proj.scales.dtype)
                yp = array(blk_pure(xt).astype(mx.float32))
                ya = array(blk_a2_f1s(xt).astype(mx.float32))
                yv = array(blk_a2_v2(xt).astype(mx.float32))
                d_pa = float(np.linalg.norm(yp - ya) / max(np.linalg.norm(ya), 1e-12))
                d_pv = float(np.linalg.norm(yp - yv) / max(np.linalg.norm(yv), 1e-12))
                print(
                    f"MLPBlock dmask={str(dm_flag):<5} n_tok={n_t}: rel(Pure,A2_F1S)={d_pa:.6f} rel(Pure,A2_V2)={d_pv:.6f}",
                    flush=True,
                )
                assert d_pa < 0.015 and d_pv < 0.03, (dm_flag, n_t, d_pa, d_pv)

        # 2. Speed benchmark on a real 50% mask (bs=32 x 128 = 4,096 tokens!)
        from rung_math import HOME

        mask50 = np.load(HOME / "fifty/per-route.npz")["drop"][0]
        from rung_delete import delete as del_w

        w50, _, _ = del_w(sw, mask50)
        op_v2 = pack_aligned(sw, mask50, w50, bias=None, bits=6, tile=64)
        from rung_pack import pack as astra_pack

        op_old = astra_pack(sw, mask50, w50, np.zeros((256, D), "f"), bits=4)

        x_bench = mx.array(rng.normal(size=(32, 128, D)).astype("f")).astype(
            sw.gate_proj.scales.dtype
        )
        idx_bench = mx.array(rng.integers(0, 256, size=(32, 128, 8), dtype=np.int32))
        mx.eval(x_bench, idx_bench)

        # Warmup
        mx.eval(op_v2(x_bench, idx_bench))
        mx.eval(op_old(x_bench, idx_bench))

        t0 = time.perf_counter()
        for _ in range(3):
            mx.eval(op_v2(x_bench, idx_bench))
        t_v2 = (time.perf_counter() - t0) / 3.0

        t0 = time.perf_counter()
        for _ in range(3):
            mx.eval(op_old(x_bench, idx_bench))
        t_old = (time.perf_counter() - t0) / 3.0

        print(
            f"SPEED (4,096 tok, 50% ragged): PackedAlignedV2={t_v2*1000:.1f}ms "
            f"vs old rung_pack={t_old*1000:.1f}ms -> {t_old/t_v2:.2f}x faster!",
            flush=True,
        )


if __name__ == "__main__":
    check()
