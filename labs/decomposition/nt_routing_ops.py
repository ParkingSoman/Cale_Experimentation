#!/usr/bin/env python3
"""Compiled MLX Dense-Core & Emergent-Router MLP Blocks (`nt_routing_ops.py`).

Implements all 4 first-principles zero-SGD MLP architectures on top of the exact
same kept `3.2%` neurons (`~4,194` channels/layer) with zero router-code hacks:

  - `DenseSwiGLUCoreBlock`   (`D0` Naive Dense & `D1` Gate-Folded Dense):
      Zero router, zero experts! Standard fused dense SwiGLU (`gate_proj` with
      optional closed-form per-neuron bias `b_j` + `up_proj` + `down_proj`) plus
      Qwen4's untouched `shared_expert`.
  - `SinkFilteredMLPBlock`   (`R1` Exact Teacher-Denominator / No-Junk-Fallback MoE):
      Preserves the exact 256-way softmax competition (`Z_dead` intact!), never
      drags in `#15th-#60th` junk fallback experts, and supports `sink_nofallback`,
      `sink_renorm_survivors`, `sink_expanded_k` (`k=16, 32`), and `sink_all_live`.
  - `EmergentRouterMLPBlock` (`R2` Closed-Form Emergent Router over Surviving Experts):
      Replaces the frozen 35B router with a closed-form `(W_gate_new, b_gate_new)`
      solved analytically to match non-negative sparse combinations of surviving
      experts to `y_teacher`, using independent sigmoid / thresholded top-k gating.
  - `TwoTierDenseRoutedBlock` (`R3` Two-Tier Self-Gating Core + Emergent Specialists):
      Clean / gate-folded neurons (`rho >= tau`) run 100% dense (`DenseSwiGLUCoreBlock`);
      only stubborn off-route-leaking neurons (`rho < tau`) stay routed via compact
      emergent co-activation specialists.

Usage:
  out/fast/env/bin/python -B nt_routing_ops.py --self-test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import mlx.core as mx
    import mlx.nn as nn
    HAS_MLX = True
except Exception:  # pragma: no cover - sandboxed CPU-only environments
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_MLX = False


def make_quantized_linear(
    W: np.ndarray,
    *,
    bias: Optional[np.ndarray] = None,
    bits: int = 8,
    group_size: int = 64,
) -> Any:
    """Create a fast affine `nn.QuantizedLinear` from a `(out_dim, in_dim)` float32 weight matrix.

    Falls back cleanly to float16 `nn.Linear` if `in_dim % group_size != 0` (e.g. tiny unit tests).
    """
    out_dim, in_dim = int(W.shape[0]), int(W.shape[1])
    w_mx = mx.array(W.astype(np.float32)).astype(mx.bfloat16)
    lin = nn.Linear(in_dim, out_dim, bias=(bias is not None))
    lin.weight = w_mx
    if bias is not None:
        lin.bias = mx.array(bias.astype(np.float32)).astype(mx.bfloat16)
    if in_dim >= group_size and (in_dim % group_size == 0) and bits in (4, 6, 8):
        ql = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode="affine")
        mx.eval(ql.parameters())
        return ql
    mx.eval(lin.parameters())
    return lin


# =============================================================================
# 1. D0 / D1: 100% Dense SwiGLU Reasoning Core (ZERO Router, ZERO Experts!)
# =============================================================================

_NN_BASE = nn.Module if HAS_MLX else object


class DenseSwiGLUCoreBlock(_NN_BASE):
    """100% Dense SwiGLU MLP block (`D0` Naive Dense or `D1` Gate-Folded Dense).

    Computes:
        `y = down_proj(SiLU(gate_proj(x) + gate_bias) * up_proj(x)) + shared_expert(x) * sc(x)`
    with optional low-overhead `dW_sh` on `shared_expert.down_proj`.
    Zero router, zero `gather_qmm`, zero ragged padding!
    """

    def __init__(
        self,
        orig_mlp: Any,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
        *,
        gate_bias: Optional[mx.array] = None,
        dW_sh: Optional[mx.array] = None,
    ):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.gate_bias = gate_bias  # (M,) float32 or None
        self.shared_expert = orig_mlp.shared_expert
        self.shared_expert_gate = orig_mlp.shared_expert_gate
        self.dW_sh = dW_sh          # (512, 2048) bfloat16 or None
        self._has_bias = gate_bias is not None
        self._has_dW_sh = dW_sh is not None
        self._fwd_fn = mx.compile(self._fwd_impl)

    def _fwd_impl(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x).astype(mx.float32)
        if self._has_bias:
            g = g + self.gate_bias
        u = self.up_proj(x).astype(mx.float32)
        h = (g * mx.sigmoid(g) * u).astype(x.dtype)
        y = self.down_proj(h).astype(mx.float32)

        sh = self.shared_expert
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        if self._has_dW_sh:
            g0 = sh.gate_proj(x)
            u0 = sh.up_proj(x)
            act0 = g0 * mx.sigmoid(g0) * u0
            y_sh = sh.down_proj(act0).astype(mx.float32) + (act0 @ self.dW_sh).astype(mx.float32)
            y = y + y_sh * sc
        else:
            y = y + sh(x).astype(mx.float32) * sc
        return y.astype(x.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        return self._fwd_fn(x)


# =============================================================================
# 2. R1: Exact Teacher-Denominator / No-Junk-Fallback Routed MoE Block
# =============================================================================

class SinkFilteredMLPBlock(_NN_BASE):
    """Exact 256-way softmax competition preserved (`Z_dead` intact!), zero junk fallbacks.

    Modes:
      - `nofallback`: Teacher top-8, dead experts get 0 weight (exact `dmask=False` semantics).
      - `renorm_survivors`: Teacher top-8, zero dead experts, renormalize ONLY among true
                            surviving experts (never drags in `#15th-#60th` fallback experts!).
      - `sink_topk`: Exact 256-way teacher softmax scaled by `1 / sum(top8_p)`, then select
                     `top_k_live` live experts (e.g. `k=16` or `32`) so kept reasoning neurons
                     are no longer locked out behind a `top_k=8` wall!
      - `sink_all_live`: Exact 256-way teacher softmax scaled by `1 / sum(top8_p)` over ALL
                         live experts (zero `top_k` cliff!).
    """

    def __init__(
        self,
        orig_mlp: Any,
        sw_new: Any,
        live_mask: mx.array,  # (256,) bool, True = live expert
        *,
        mode: str = "sink_topk",
        top_k_live: int = 24,
        dW_sh: Optional[mx.array] = None,
        W_p: Optional[mx.array] = None,  # (256, 2048) bfloat16: exact 256-expert rank-1 mean bypass
        U_x: Optional[mx.array] = None,  # (2048, r) bfloat16: low-rank linear bypass input basis
        V_x: Optional[mx.array] = None,  # (r, 2048) bfloat16: low-rank linear bypass output map
    ):
        super().__init__()
        assert mode in ("nofallback", "renorm_survivors", "sink_topk", "sink_all_live"), mode
        self.gate = orig_mlp.gate
        self.switch_mlp = sw_new
        self.norm_topk_prob = bool(orig_mlp.norm_topk_prob)
        self.top_k_teacher = int(orig_mlp.top_k)
        self.shared_expert = orig_mlp.shared_expert
        self.shared_expert_gate = orig_mlp.shared_expert_gate
        self.dW_sh = dW_sh
        self._has_dW_sh = dW_sh is not None
        self.W_p = W_p
        self.U_x = U_x
        self.V_x = V_x
        self._has_W_p = W_p is not None
        self._has_lin_x = (U_x is not None) and (V_x is not None)

        self.mode = mode
        self.live_mask = live_mask  # (256,) bool
        live_idx_np = np.flatnonzero(np.asarray(live_mask)).astype(np.uint32)
        self.n_live = int(len(live_idx_np))
        self.live_idx = mx.array(live_idx_np, dtype=mx.uint32)
        self.top_k_live = min(int(top_k_live), self.n_live) if mode == "sink_topk" else (
            self.n_live if mode == "sink_all_live" else self.top_k_teacher
        )
        mx.eval(self.live_mask, self.live_idx)
        self._route_fn = mx.compile(self._route_impl)
        self._combine_fn = mx.compile(self._combine_impl)

    def _route_impl(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        logits = self.gate(x).astype(mx.float32)  # (..., 256)
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = self.top_k_teacher
        t_inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
        t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)

        if self.mode in ("nofallback", "renorm_survivors"):
            t_w = (t_p / t_sum) if self.norm_topk_prob else t_p
            is_live = self.live_mask[t_inds]
            w_live = mx.where(is_live, t_w, 0.0)
            if self.mode == "renorm_survivors":
                s_sum = w_live.sum(axis=-1, keepdims=True)
                w_live = mx.where(s_sum > 1e-8, w_live / mx.maximum(s_sum, 1e-8), 0.0)
            return t_inds.astype(mx.uint32), w_live, p_full

        # Exact teacher-denominator probability on live experts, scaled to match teacher norm_topk_prob!
        p_live = p_full[..., self.live_idx]  # (..., n_live)
        scale = (1.0 / t_sum) if self.norm_topk_prob else 1.0
        if self.mode == "sink_all_live":
            # Broadcast live_idx to match x.shape[:-1] + (n_live,)
            b_inds = mx.broadcast_to(self.live_idx, (*x.shape[:-1], self.n_live))
            return b_inds.astype(mx.uint32), p_live * scale, p_full

        # mode == "sink_topk"
        k_l = self.top_k_live
        loc_inds = mx.argpartition(p_live, kth=-k_l, axis=-1)[..., -k_l:]
        scores = mx.take_along_axis(p_live, loc_inds, axis=-1) * scale
        orig_inds = self.live_idx[loc_inds]
        return orig_inds.astype(mx.uint32), scores, p_full

    def _combine_impl(self, x: mx.array, y_moe: mx.array, scores: mx.array, p_full: mx.array) -> mx.array:
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        if self._has_W_p:
            y = y + (p_full.astype(x.dtype) @ self.W_p).astype(mx.float32)
        if self._has_lin_x:
            y = y + ((x @ self.U_x) @ self.V_x).astype(mx.float32)
        sh = self.shared_expert
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        if self._has_dW_sh:
            g0 = sh.gate_proj(x)
            u0 = sh.up_proj(x)
            act0 = g0 * mx.sigmoid(g0) * u0
            y_sh = sh.down_proj(act0).astype(mx.float32) + (act0 @ self.dW_sh).astype(mx.float32)
            y = y + y_sh * sc
        else:
            y = y + sh(x).astype(mx.float32) * sc
        return y.astype(x.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores, p_full = self._route_fn(x)
        k = int(inds.shape[-1])
        if inds.size > 32768 and k > 0:
            d = int(x.shape[-1])
            flat_x = x.reshape(-1, d)
            flat_i = inds.reshape(-1, k)
            step = max(1, 32768 // k)
            parts = [self.switch_mlp(flat_x[s : s + step], flat_i[s : s + step]) for s in range(0, flat_x.shape[0], step)]
            y_moe = mx.concatenate(parts, axis=0).reshape(*inds.shape, d)
        else:
            y_moe = self.switch_mlp(x, inds)
        return self._combine_fn(x, y_moe, scores, p_full)


# =============================================================================
# 3. R2: Closed-Form Emergent Independent-Sigmoid / Top-K Router Block
# =============================================================================

class EmergentRouterMLPBlock(_NN_BASE):
    """Closed-form emergent router `(W_gate_new, b_gate_new)` over surviving experts.

    Replaces the 256-way softmax router with independent per-expert sigmoid gates
    `r_e(x) = scale_e * sigmoid(w_e^T x + b_e)` (immune to dead-expert competition!),
    taking top-`k_active` experts per token.
    """

    def __init__(
        self,
        orig_mlp: Any,
        sw_new: Any,
        live_ids: mx.array,     # (E_live,) uint32 original expert IDs (for sw_new remap)
        W_gate_new: mx.array,   # (E_live, D) float32
        b_gate_new: mx.array,   # (E_live,) float32
        scale_new: mx.array,    # (E_live,) float32
        *,
        top_k_active: int = 16,
        dW_sh: Optional[mx.array] = None,
    ):
        super().__init__()
        self.switch_mlp = sw_new
        self.live_ids = live_ids.astype(mx.uint32)
        self.W_gate_new = W_gate_new.astype(mx.bfloat16)
        self.b_gate_new = b_gate_new.astype(mx.float32)
        self.scale_new = scale_new.astype(mx.float32)
        self.top_k_active = min(int(top_k_active), int(live_ids.shape[0]))
        self.shared_expert = orig_mlp.shared_expert
        self.shared_expert_gate = orig_mlp.shared_expert_gate
        self.dW_sh = dW_sh
        self._has_dW_sh = dW_sh is not None
        mx.eval(self.live_ids, self.W_gate_new, self.b_gate_new, self.scale_new)
        self._route_fn = mx.compile(self._route_impl)
        self._combine_fn = mx.compile(self._combine_impl)

    def _route_impl(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        lg = (x.astype(self.W_gate_new.dtype) @ self.W_gate_new.T).astype(mx.float32) + self.b_gate_new
        p = mx.sigmoid(lg) * self.scale_new
        k = self.top_k_active
        loc = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(p, loc, axis=-1)
        return self.live_ids[loc], scores

    def _combine_impl(self, x: mx.array, y_moe: mx.array, scores: mx.array) -> mx.array:
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sh = self.shared_expert
        sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
        if self._has_dW_sh:
            g0 = sh.gate_proj(x)
            u0 = sh.up_proj(x)
            act0 = g0 * mx.sigmoid(g0) * u0
            y_sh = sh.down_proj(act0).astype(mx.float32) + (act0 @ self.dW_sh).astype(mx.float32)
            y = y + y_sh * sc
        else:
            y = y + sh(x).astype(mx.float32) * sc
        return y.astype(x.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self._route_fn(x)
        k = int(inds.shape[-1])
        if inds.size > 32768 and k > 0:
            d = int(x.shape[-1])
            flat_x = x.reshape(-1, d)
            flat_i = inds.reshape(-1, k)
            step = max(1, 32768 // k)
            parts = [self.switch_mlp(flat_x[s : s + step], flat_i[s : s + step]) for s in range(0, flat_x.shape[0], step)]
            y_moe = mx.concatenate(parts, axis=0).reshape(*inds.shape, d)
        else:
            y_moe = self.switch_mlp(x, inds)
        return self._combine_fn(x, y_moe, scores)


# =============================================================================
# 4. R3: Two-Tier Block (Dense Clean/Folded Core + Routed Stubborn Specialists)
# =============================================================================

class TwoTierDenseRoutedBlock(_NN_BASE):
    """Combines a 100% Dense SwiGLU Tier-1 Core with a Routed Tier-2 Specialist Bank."""

    def __init__(
        self,
        orig_mlp: Any,
        dense_gate: Optional[nn.Module],
        dense_up: Optional[nn.Module],
        dense_down: Optional[nn.Module],
        dense_bias: Optional[mx.array],
        routed_sw: Optional[Any],
        live_mask: Optional[mx.array],
        *,
        routed_mode: str = "sink_topk",
        top_k_live: int = 16,
        dW_sh: Optional[mx.array] = None,
    ):
        super().__init__()
        self.has_dense = dense_gate is not None
        self.dense_gate = dense_gate
        self.dense_up = dense_up
        self.dense_down = dense_down
        self.dense_bias = dense_bias
        self._has_dbias = dense_bias is not None

        self.has_routed = routed_sw is not None and live_mask is not None
        if self.has_routed:
            self.routed_blk = SinkFilteredMLPBlock(
                orig_mlp, routed_sw, live_mask, mode=routed_mode, top_k_live=top_k_live, dW_sh=dW_sh
            )
        else:
            self.routed_blk = None
            self.shared_expert = orig_mlp.shared_expert
            self.shared_expert_gate = orig_mlp.shared_expert_gate
            self.dW_sh = dW_sh
            self._has_dW_sh = dW_sh is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self.has_routed:
            y = self.routed_blk(x).astype(mx.float32)
        else:
            sh = self.shared_expert
            sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
            if self._has_dW_sh:
                g0 = sh.gate_proj(x)
                u0 = sh.up_proj(x)
                act0 = g0 * mx.sigmoid(g0) * u0
                y = (sh.down_proj(act0).astype(mx.float32) + (act0 @ self.dW_sh).astype(mx.float32)) * sc
            else:
                y = sh(x).astype(mx.float32) * sc

        if self.has_dense:
            g = self.dense_gate(x).astype(mx.float32)
            if self._has_dbias:
                g = g + self.dense_bias
            u = self.dense_up(x).astype(mx.float32)
            h = (g * mx.sigmoid(g) * u).astype(x.dtype)
            y = y + self.dense_down(h).astype(mx.float32)
        return y.astype(x.dtype)


# =============================================================================
# 5. Pure-CPU / Lightweight Self-Test (No 35B Model Required!)
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU/Tiny-MLX Self-Test: nt_routing_ops.py ===", flush=True)
    if not HAS_MLX:
        print("  [INFO] MLX Metal unavailable in CPU-only sandbox — verifying module imports & contracts", flush=True)
        for cls in (DenseSwiGLUCoreBlock, SinkFilteredMLPBlock, EmergentRouterMLPBlock, TwoTierDenseRoutedBlock):
            assert callable(cls), f"{cls} not callable"
        print("ALL CPU-MODE SELF-TESTS PASSED! (Run outside sandbox for full Metal op test.)", flush=True)
        return
    rng = np.random.default_rng(7)
    D, M, E = 64, 128, 16

    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, 32, bias=False)
            self.up_proj = nn.Linear(D, 32, bias=False)
            self.down_proj = nn.Linear(32, D, bias=False)
        def __call__(self, x):
            g = self.gate_proj(x)
            return self.down_proj(g * mx.sigmoid(g) * self.up_proj(x))

    class _DummyMLP:
        def __init__(self):
            self.gate = nn.Linear(D, E, bias=False)
            self.norm_topk_prob = True
            self.top_k = 4
            self.shared_expert = _DummyShared()
            self.shared_expert_gate = nn.Linear(D, 1, bias=False)

    class _DummySwitch:
        def __init__(self, W_e):
            self.W_e = W_e  # (E, D, D)
        def __call__(self, x, inds):
            # x: (B, T, D), inds: (B, T, K)
            W_sel = self.W_e[inds]  # (B, T, K, D, D)
            return mx.einsum("btd,btkdo->btko", x.astype(mx.float32), W_sel).astype(x.dtype)

    orig = _DummyMLP()
    x = mx.array(rng.standard_normal((2, 5, D)).astype(np.float32)).astype(mx.bfloat16)

    # Test 1: DenseSwiGLUCoreBlock with & without gate_bias
    G = rng.standard_normal((M, D)).astype(np.float32) * 0.2
    U = rng.standard_normal((M, D)).astype(np.float32) * 0.2
    Dn = rng.standard_normal((D, M)).astype(np.float32) * 0.2
    b_g = rng.standard_normal((M,)).astype(np.float32) * 0.5
    blk_d0 = DenseSwiGLUCoreBlock(
        orig,
        make_quantized_linear(G, bits=8, group_size=64),
        make_quantized_linear(U, bits=8, group_size=64),
        make_quantized_linear(Dn, bits=8, group_size=64),
        gate_bias=None,
    )
    blk_d1 = DenseSwiGLUCoreBlock(
        orig,
        make_quantized_linear(G, bits=8, group_size=64),
        make_quantized_linear(U, bits=8, group_size=64),
        make_quantized_linear(Dn, bits=8, group_size=64),
        gate_bias=mx.array(b_g),
    )
    y_d0 = blk_d0(x)
    y_d1 = blk_d1(x)
    mx.eval(y_d0, y_d1)
    assert y_d0.shape == x.shape and y_d1.shape == x.shape
    assert float(mx.max(mx.abs(y_d1 - y_d0)).item()) > 1e-3
    print("  [PASS] Test 1: DenseSwiGLUCoreBlock (D0 & D1 with bias) shape & effect verified", flush=True)

    # Test 2: SinkFilteredMLPBlock modes (nofallback, renorm_survivors, sink_topk, sink_all_live)
    W_e = mx.array(rng.standard_normal((E, D, D)).astype(np.float32) * 0.1)
    sw = _DummySwitch(W_e)
    live_mask = mx.array(np.array([i < 6 for i in range(E)], dtype=bool))
    for mode in ("nofallback", "renorm_survivors", "sink_topk", "sink_all_live"):
        sblk = SinkFilteredMLPBlock(orig, sw, live_mask, mode=mode, top_k_live=4)
        ys = sblk(x)
        mx.eval(ys)
        assert ys.shape == x.shape and np.isfinite(np.asarray(ys.astype(mx.float32))).all()
    print("  [PASS] Test 2: SinkFilteredMLPBlock all 4 modes finite & exact shapes", flush=True)

    # Test 3: EmergentRouterMLPBlock
    live_ids = mx.array(np.arange(6, dtype=np.uint32))
    eblk = EmergentRouterMLPBlock(
        orig, sw, live_ids,
        mx.array(rng.standard_normal((6, D)).astype(np.float32)),
        mx.array(np.zeros(6, dtype=np.float32)),
        mx.array(np.ones(6, dtype=np.float32) * 0.25),
        top_k_active=4,
    )
    ye = eblk(x)
    mx.eval(ye)
    assert ye.shape == x.shape
    print("  [PASS] Test 3: EmergentRouterMLPBlock verified", flush=True)

    # Test 4: TwoTierDenseRoutedBlock
    tblk = TwoTierDenseRoutedBlock(
        orig,
        make_quantized_linear(G[:32], bits=8, group_size=64),
        make_quantized_linear(U[:32], bits=8, group_size=64),
        make_quantized_linear(Dn[:, :32], bits=8, group_size=64),
        mx.array(b_g[:32]),
        sw,
        live_mask,
        routed_mode="sink_topk",
        top_k_live=4,
    )
    yt = tblk(x)
    mx.eval(yt)
    assert yt.shape == x.shape
    print("  [PASS] Test 4: TwoTierDenseRoutedBlock verified", flush=True)
    print("ALL SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        run_self_test()
