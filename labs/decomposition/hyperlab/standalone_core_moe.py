#!/usr/bin/env python3
"""Self-contained MLX Sparse Bucketed MoE runtime for Cale Reasoning Core checkpoints.

Zero dependencies on `Cale_Experimentation`, `omlx`, or `topia` — requires only `mlx` and `numpy`.
Bundled as `core_moe.py` inside standalone Hugging Face checkpoints.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn

    HAS_MLX = True
except Exception:  # pragma: no cover - CPU self-test fallback
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_MLX = False

_NN_BASE = nn.Module if HAS_MLX else object
D_MODEL = 2048


if HAS_MLX:

    def _swiglu_masked(g: mx.array, u: mx.array, active_mask: mx.array) -> mx.array:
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
        """Single-bucket decode: 1 fused [gate; up] gather_qmm + 1 down gather_qmm."""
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
        """Single-bucket sorted prefill over only the routes assigned to this bucket."""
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
        inv = mx.zeros((sc.size,), dtype=mx.uint32).at[order].add(
            mx.arange(sc.size, dtype=mx.uint32)
        )
        return y_s[inv]


class PackedBucketed1Shot:
    """Bucketed-width fused quantized SwitchGLU for ragged pruned MoE experts."""

    def __init__(
        self,
        buckets: List[Dict[str, Any]],
        gu_fmt: Dict[str, Any],
        dn_fmt: Dict[str, Any],
        *,
        bias: Optional[Any] = None,
        d_model: int = D_MODEL,
        decode_max_ntok: int = 32,
    ):
        assert HAS_MLX, "PackedBucketed1Shot requires MLX on Apple Silicon"
        self.buckets = buckets
        self.n_buckets = len(buckets)
        self.gu_fmt = dict(gu_fmt)
        self.dn_fmt = dict(dn_fmt)
        self.bias = bias
        self.has_bias = bias is not None
        self.d_model = int(d_model)
        self.decode_max_ntok = int(decode_max_ntok)

        n_exp = int(buckets[0]["remap"].shape[0]) if buckets else 256
        b_id_np = np.full(n_exp, -1, dtype=np.int32)
        for bi, bk in enumerate(buckets):
            e_b = int(bk["e_live"])
            rm = np.asarray(bk["remap"], dtype=np.int32)
            b_id_np[rm < e_b] = bi
        self.exp_bucket_np = b_id_np

        eval_list: List[Any] = []
        for bk in buckets:
            eval_list.extend(
                [
                    bk["remap"],
                    bk["active"],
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
        if eval_list:
            mx.eval(*eval_list)

    def __call__(self, x: Any, idx: Any) -> Any:
        d = self.d_model
        n_tok = x.size // d
        k = int(idx.shape[-1])
        gu_bits, gu_gs = int(self.gu_fmt["bits"]), int(self.gu_fmt["group_size"])
        dn_bits, dn_gs = int(self.dn_fmt["bits"]), int(self.dn_fmt["group_size"])

        if n_tok <= self.decode_max_ntok:
            idx_2d = idx.reshape(n_tok, k).astype(mx.uint32)
            x_4d = x.reshape(n_tok, 1, 1, d)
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
                y_acc = mx.zeros((n_tok, k, d), dtype=x.dtype)
            if self.has_bias:
                y_acc = y_acc + self.bias[idx_2d].astype(y_acc.dtype)
            return y_acc.reshape(*idx.shape, d)

        if idx.size > 32768:
            flat = x.reshape(-1, d)
            ix = idx.reshape(-1, k)
            step = max(1, 32768 // max(k, 1))
            parts = [self(flat[s : s + step], ix[s : s + step]) for s in range(0, len(flat), step)]
            return mx.concatenate(parts, axis=0).reshape(*idx.shape, d)

        flat_x = x.reshape(n_tok, 1, d)
        routes = idx.reshape(-1).astype(mx.uint32)
        r_count = int(routes.size)
        tok_id = mx.arange(r_count, dtype=mx.uint32) // k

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
            return y.reshape(*idx.shape, d)

        routes_np = np.asarray(routes, dtype=np.int32)
        b_ids = self.exp_bucket_np[routes_np]
        y_out = mx.zeros((r_count, d), dtype=x.dtype)
        for bi, bk in enumerate(self.buckets):
            pos = np.flatnonzero(b_ids == bi).astype(np.uint32)
            if len(pos) == 0:
                continue
            pos_mx = mx.array(pos, dtype=mx.uint32)
            y_sub = _bucket_prefill_1shot(
                flat_x,
                bk["remap"][routes[pos_mx]],
                tok_id[pos_mx],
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
        return y_out.reshape(*idx.shape, d)

    @classmethod
    def from_state_dict(
        cls,
        tensors: Dict[str, Any],
        meta: Dict[str, Any],
        prefix: str = "",
        d_model: int = D_MODEL,
    ) -> "PackedBucketed1Shot":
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
            d_model=d_model,
        )


def fuse_shared_down_proj(orig_down: Any, dW_sh: Any) -> Any:
    """Fold `(512, 2048)` `dW_sh` directly into `shared_expert.down_proj`."""
    assert HAS_MLX
    if hasattr(orig_down, "scales"):
        w0 = mx.dequantize(
            orig_down.weight,
            orig_down.scales,
            orig_down.biases,
            group_size=orig_down.group_size,
            bits=orig_down.bits,
            mode=orig_down.mode,
        ).astype(mx.float32)
        w_new = (w0 + dW_sh.astype(mx.float32).T).astype(mx.bfloat16)
        lin = nn.Linear(w_new.shape[1], w_new.shape[0], bias=False)
        lin.weight = w_new
        ql = nn.QuantizedLinear.from_linear(
            lin,
            group_size=int(orig_down.group_size),
            bits=max(8, int(orig_down.bits)),
            mode="affine",
        )
        mx.eval(ql.parameters())
        return ql
    w_new = (orig_down.weight.astype(mx.float32) + dW_sh.astype(mx.float32).T).astype(
        orig_down.weight.dtype
    )
    lin = nn.Linear(w_new.shape[1], w_new.shape[0], bias=False)
    lin.weight = w_new
    mx.eval(lin.parameters())
    return lin


class HyperSinkMLPBlock(_NN_BASE):
    """Drop-in replacement for Qwen4's SparseMoE MLP using `PackedBucketed1Shot`."""

    def __init__(
        self,
        orig_mlp: Any,
        sw_new: PackedBucketed1Shot,
        live_mask: Any,
        *,
        mode: str = "nofallback",
        top_k_live: int = 8,
        dW_sh: Optional[Any] = None,
        fuse_sh: bool = True,
    ):
        if HAS_MLX:
            super().__init__()
        assert mode in ("nofallback", "renorm_survivors", "sink_topk", "sink_all_live"), mode
        self.gate = orig_mlp.gate
        self._switch_mlp = sw_new
        self.norm_topk_prob = bool(orig_mlp.norm_topk_prob)
        self.top_k_teacher = int(orig_mlp.top_k)
        self.shared_expert_gate = orig_mlp.shared_expert_gate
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

    def _route(self, x: Any) -> Tuple[Any, Any]:
        logits = self.gate(x).astype(mx.float32)
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = self.top_k_teacher
        t_inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
        t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)

        if self.mode in ("nofallback", "renorm_survivors"):
            t_w = (t_p / t_sum) if self.norm_topk_prob else t_p
            if self.n_live == int(self.live_mask.shape[0]):
                return t_inds.astype(mx.uint32), t_w
            is_live = self.live_mask[t_inds]
            w_live = mx.where(is_live, t_w, 0.0)
            if self.mode == "renorm_survivors":
                s_sum = w_live.sum(axis=-1, keepdims=True)
                w_live = mx.where(s_sum > 1e-8, w_live / mx.maximum(s_sum, 1e-8), 0.0)
            return t_inds.astype(mx.uint32), w_live

        p_live = p_full[..., self.live_idx]
        scale = (1.0 / t_sum) if self.norm_topk_prob else 1.0
        if self.mode == "sink_all_live":
            b_inds = mx.broadcast_to(self.live_idx, (*x.shape[:-1], self.n_live))
            return b_inds.astype(mx.uint32), p_live * scale

        k_l = self.top_k_live
        loc_inds = mx.argpartition(p_live, kth=-k_l, axis=-1)[..., -k_l:]
        scores = mx.take_along_axis(p_live, loc_inds, axis=-1) * scale
        orig_inds = self.live_idx[loc_inds]
        return orig_inds.astype(mx.uint32), scores

    def __call__(self, x: Any) -> Any:
        inds, scores = self._route(x)
        y_moe = self._switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None].astype(mx.float32)).sum(axis=-2)
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        g0 = self.sh_gate_proj(x)
        u0 = self.sh_up_proj(x)
        act0 = g0 * mx.sigmoid(g0) * u0
        y_sh = self.sh_down_proj(act0).astype(mx.float32)
        if self._has_dW_sh:
            y_sh = y_sh + (act0 @ self.dW_sh).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


if __name__ == "__main__":
    print(f"[core_moe] import OK (HAS_MLX={HAS_MLX})")
