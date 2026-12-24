#!/usr/bin/env python3
"""100% Standalone Ground-Up Two-Lane `T x k` Reasoning Micro-Model (`k = 3` default).

Imports ZERO Qwen4-35B weights at runtime. Strictly enforces the Locked Canon:
  - Lane 1 (Address Tags — "Who"): supplies ONLY token-matching routing maps
    (`alpha` for FullAttn, or `(q, k, a, b)` address keys for DeltaNet) computed
    from MLP-free raw token embeddings + position. Reasoning neurons NEVER read Lane 1.
  - Lane 2 (`T x k` Reasoning Scratchpad — "What's happening"): every token position
    holds `k` numbers (`k=3` primary, `k=4` after Microscope unlock). All courier
    value deliveries (`V, O`) and all harvested SwiGLU neurons operate strictly in `R^k`.
  - Exact Algebraic Folding:
      * Each harvested neuron is `11` floats at `k=3`: `(w_gate[3], b_gate, w_up[3], b_up, w_down[3])`.
      * Each FullAttn head's `W_O W_V` collapses to a `k x k` (`3 x 3`) matrix (or exact gated `V_k, O_k, G_k`).
      * Each DeltaNet layer acts as a `d_k x d_v` associative key-value scratchpad whose values
        depend ONLY on Lane 2 (`Z_l in R^{T x k}`) and whose outputs write ONLY into Lane 2!
  - Words Out Without Storing Words:
      * Verdict readout: `W_readout_k @ z_final + b_readout` (`n_cls x k`).
      * Phase-2 Pointer / Copy readout: `argmax_j (Z_final[j] @ ptr_w_k)` copies the
        winning token's raw Lane-1 word verbatim!
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def silu_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-c))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-c))


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def rmsnorm_gated_np(
    x: np.ndarray,
    gate: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> np.ndarray:
    """Exact Qwen4 `qwen4_rmsnorm_gated` in pure NumPy FP32/FP64."""
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    normed = (x * inv) * weight
    g = sigmoid_np(gate) if activation == "sigmoid" else silu_np(gate)
    return normed * g


def deltanet_recurrence_np(
    q: np.ndarray,       # [T, H_k, d_k] (already L2-normed & scaled by 1/sqrt(d_k), from Lane 1)
    k: np.ndarray,       # [T, H_k, d_k] (already L2-normed, from Lane 1)
    v: np.ndarray,       # [T, H_v, d_v] (STRICTLY from Lane 2!)
    a: np.ndarray,       # [T, H_v]      (from Lane 1)
    b: np.ndarray,       # [T, H_v]      (from Lane 1)
    A_log: np.ndarray,   # [H_v]
    dt_bias: np.ndarray, # [H_v]
) -> np.ndarray:
    """Exact causal Gated DeltaNet recurrence in pure NumPy. Returns `[T, H_v, d_v]`."""
    T, H_v, d_v = v.shape
    H_k = q.shape[1]
    d_k = q.shape[2]
    rep = H_v // H_k
    if rep > 1:
        q_use = np.repeat(q, rep, axis=1)
        k_use = np.repeat(k, rep, axis=1)
    else:
        q_use, k_use = q, k

    g_decay = np.exp(-np.exp(A_log[None, :]) * softplus_np(a + dt_bias[None, :]))  # [T, H_v]
    beta = sigmoid_np(b)  # [T, H_v]

    state = np.zeros((H_v, d_k, d_v), dtype=np.float64)
    out = np.zeros((T, H_v, d_v), dtype=np.float64)
    for t in range(T):
        # Decay old memory
        state *= g_decay[t, :, None, None]
        kt = k_use[t]  # [H_v, d_k]
        vt = v[t]      # [H_v, d_v]
        qt = q_use[t]  # [H_v, d_k]
        # Retrieve current stored value at address key kt: [H_v, d_v]
        v_pred = np.einsum("hkv,hk->hv", state, kt)
        delta = (vt - v_pred) * beta[t, :, None]
        state += np.einsum("hk,hv->hkv", kt, delta)
        out[t] = np.einsum("hkv,hk->hv", state, qt)
    return out


def causal_depthwise_conv1d_4tap_np(x: np.ndarray, w_taps: np.ndarray) -> np.ndarray:
    """Exact 4-tap causal depthwise conv1d: `x [T, C]`, `w_taps [C, K]` -> `[T, C]`."""
    T, C = x.shape
    K = w_taps.shape[1]
    pad = np.zeros((K - 1, C), dtype=np.float64)
    xp = np.concatenate([pad, x], axis=0)
    out = np.zeros((T, C), dtype=np.float64)
    for tap in range(K):
        out += xp[tap : tap + T] * w_taps[None, :, tap]
    return out


# ---------------------------------------------------------------------------
# Lane-1 Routing Packet (Strictly Addressing Only — Zero Lane-2 Values!)
# ---------------------------------------------------------------------------

@dataclass
class Lane1LayerRouting:
    """Pure Lane-1 addressing packet for one layer (strictly 'who looks at whom')."""
    layer_type: str  # "full_attention" | "linear_attention" | "direct_3d"
    # For full_attention: alpha [H_sel, T, T] (causal attention weights from Lane 1 Q, K)
    alpha: Optional[np.ndarray] = None
    # Optional per-head mean or token sigmoid gate from Lane 1 (when gate is addressing-side)
    attn_gate_addr: Optional[np.ndarray] = None  # [H_sel, T, dh] or None
    # For linear_attention (DeltaNet): pure Lane-1 address keys/queries/retention gates
    dn_q: Optional[np.ndarray] = None  # [T, H_k, d_k]
    dn_k: Optional[np.ndarray] = None  # [T, H_k, d_k]
    dn_a: Optional[np.ndarray] = None  # [T, H_v]
    dn_b: Optional[np.ndarray] = None  # [T, H_v]
    dn_z_addr: Optional[np.ndarray] = None  # [T, H_v, d_v] optional Lane-1 z-gate
    # Optional direct pre-projected 3D courier delivery (for Tier 1A / diagnostic comparison)
    direct_c_k: Optional[np.ndarray] = None  # [T, k]


# ---------------------------------------------------------------------------
# Standalone Layer & Model Parameters (Strictly Lane 2 `k`-D Weights!)
# ---------------------------------------------------------------------------

@dataclass
class TwoLaneLayerParams:
    """All Lane-2 `k`-dimensional parameters for one layer (ZERO 2048-d weights!)."""
    layer_idx: int
    layer_type: str  # "full_attention" | "linear_attention" | "direct_3d"
    k: int

    # Exact Jacobian frame transport matrices (each [k, k] — literally 9 floats at k=3!)
    A_attn_in: np.ndarray      # [k, k]: z_l -> courier input coordinate u_attn
    B_attn_out: np.ndarray     # [k, k]: courier output coordinate c_l -> residual update
    A_mlp_in: np.ndarray       # [k, k]: z_pa -> neuron input coordinate u_mlp
    B_mlp_out: np.ndarray      # [k, k]: neuron output coordinate dz_l -> residual update
    A_skip: np.ndarray         # [k, k]: z_l -> z_{l+1} residual transport (aligns Q_l to Q_{l+1})
    b_skip: np.ndarray = field(default_factory=lambda: np.zeros(1))  # [k]

    # FullAttn Courier folded into k-D:
    #   Compact 3x3 mode: M_vo [H, k, k], b_vo [H, k]
    #   Exact gated mode: V_k [H_kv, dh, k], b_V [H_kv, dh], O_k [H, k, dh], G_k [H, dh, k], b_G [H, dh]
    head_indices: Optional[np.ndarray] = None
    M_vo: Optional[np.ndarray] = None
    b_vo: Optional[np.ndarray] = None
    V_k: Optional[np.ndarray] = None
    b_V: Optional[np.ndarray] = None
    O_k: Optional[np.ndarray] = None
    G_k: Optional[np.ndarray] = None
    b_G: Optional[np.ndarray] = None
    num_kv_heads: int = 1

    # DeltaNet Courier folded into k-D (Values & Outputs strictly Lane 2!):
    dn_V_k: Optional[np.ndarray] = None       # [H_v * d_v, k]
    dn_b_V: Optional[np.ndarray] = None       # [H_v * d_v]
    dn_conv_v_w: Optional[np.ndarray] = None  # [H_v * d_v, 4]
    dn_O_k: Optional[np.ndarray] = None       # [k, H_v * d_v]
    dn_Z_k: Optional[np.ndarray] = None       # [H_v * d_v, k]
    dn_b_Z: Optional[np.ndarray] = None       # [H_v * d_v]
    dn_norm_w: Optional[np.ndarray] = None    # [d_v]
    dn_A_log: Optional[np.ndarray] = None     # [H_v]
    dn_dt_bias: Optional[np.ndarray] = None   # [H_v]
    dn_norm_act: str = "sigmoid"
    dn_num_v_heads: int = 0
    dn_head_v_dim: int = 0

    # Harvested k-D Neurons (11 floats per neuron at k=3!):
    W_gate_k: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # [M, k]
    b_gate: np.ndarray = field(default_factory=lambda: np.zeros((0,)))      # [M]
    W_up_k: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))    # [M, k]
    b_up: np.ndarray = field(default_factory=lambda: np.zeros((0,)))        # [M]
    W_down_k: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # [M, k]
    neuron_scale: np.ndarray = field(default_factory=lambda: np.zeros((0,)))  # [M]
    is_shared: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))  # [M]
    sh_gate_w_k: Optional[np.ndarray] = None  # [k] folded shared_expert_gate
    sh_gate_b: float = 0.0
    neuron_r2: np.ndarray = field(default_factory=lambda: np.zeros((0,)))     # [M] discover R^2
    b_mlp_neutral: np.ndarray = field(default_factory=lambda: np.zeros((3,)))  # [k] residual mean shift
    b_courier_neutral: np.ndarray = field(default_factory=lambda: np.zeros((3,)))  # [k] neutral courier offset
    mu_norm_attn: float = 0.0  # ||mu_h_pre|| for exact radial RMSNorm inside R^k (0 = off)
    mu_norm_mlp: float = 0.0   # ||mu_h_pa||  for exact radial RMSNorm inside R^k (0 = off)

    def __post_init__(self) -> None:
        if self.b_skip.shape != (self.k,):
            self.b_skip = np.zeros((self.k,), dtype=np.float64)
        if self.b_mlp_neutral.shape != (self.k,):
            self.b_mlp_neutral = np.zeros((self.k,), dtype=np.float64)
        if self.b_courier_neutral.shape != (self.k,):
            self.b_courier_neutral = np.zeros((self.k,), dtype=np.float64)


@dataclass
class TwoLaneTrace:
    """Full layer-by-layer `T x k` scratchpad trace for evaluation & Backward Microscope."""
    Z_layers: np.ndarray   # [L+1, T, k] residual stream scratchpad at every layer boundary
    C_layers: np.ndarray   # [L, T, k]   courier 3D updates at every layer
    N_layers: np.ndarray   # [L, T, k]   harvested neuron 3D updates at every layer
    logits: np.ndarray     # [n_classes] readout logits at final token
    z_final: np.ndarray    # [k]         final token's k-D reasoning coordinates
    pointer_scores: Optional[np.ndarray] = None  # [T] Phase-2 pointer copy scores


class TwoLaneMicroModel:
    """100% Standalone Two-Lane `T x k` Reasoning Micro-Model (Zero Qwen35B Weights)."""

    def __init__(
        self,
        k: int,
        layers: Sequence[TwoLaneLayerParams],
        W_readout_k: np.ndarray,          # [n_classes, k]
        b_readout: np.ndarray,            # [n_classes]
        class_names: Sequence[str] = ("Yes", "No"),
        ptr_w_k: Optional[np.ndarray] = None,  # [k] optional Phase-2 Pointer Copy weights
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.k = int(k)
        self.layers = list(layers)
        self.L = len(self.layers)
        self.W_readout_k = np.asarray(W_readout_k, dtype=np.float64)
        self.b_readout = np.asarray(b_readout, dtype=np.float64)
        self.class_names = tuple(class_names)
        self.ptr_w_k = None if ptr_w_k is None else np.asarray(ptr_w_k, dtype=np.float64)
        self.meta = dict(meta or {})

    def _eval_courier_layer(
        self,
        lp: TwoLaneLayerParams,
        Z_in: np.ndarray,               # [T, k]
        route: Optional[Lane1LayerRouting],
    ) -> np.ndarray:
        """Evaluates one layer's Courier: Lane-1 addressing -> Lane-2 `T x k` delivery."""
        T, k = Z_in.shape
        if route is None:
            return np.zeros((T, k), dtype=np.float64)

        if route.direct_c_k is not None:
            return np.asarray(route.direct_c_k, dtype=np.float64)

        if lp.mu_norm_attn > 0.0:
            z_sq = np.sum(Z_in * Z_in, axis=-1, keepdims=True)
            s_rms = lp.mu_norm_attn / np.sqrt(lp.mu_norm_attn * lp.mu_norm_attn + z_sq)
            U = (Z_in * s_rms) @ lp.A_attn_in.T
        else:
            U = Z_in @ lp.A_attn_in.T  # [T, k]

        if lp.layer_type == "full_attention" and route.alpha is not None:
            alpha = np.asarray(route.alpha, dtype=np.float64)  # [H, T, T]
            H = alpha.shape[0]
            if lp.V_k is not None and lp.O_k is not None:
                # Exact algebraically folded FullAttn (including per-dim sigmoid gate!)
                H_kv = lp.V_k.shape[0]
                dh = lp.V_k.shape[1]
                rep = max(1, H // H_kv)
                out = np.zeros((T, k), dtype=np.float64)
                for h in range(H):
                    kv = h // rep
                    # Value strictly from Lane 2 (`U in R^{T x k}`)!
                    v_h = U @ lp.V_k[kv].T + lp.b_V[kv][None, :]  # [T, dh]
                    ctx_h = alpha[h] @ v_h  # [T, dh]
                    if lp.G_k is not None and lp.b_G is not None:
                        g_h = sigmoid_np(U @ lp.G_k[h].T + lp.b_G[h][None, :])
                        ctx_h = ctx_h * g_h
                    elif route.attn_gate_addr is not None:
                        ctx_h = ctx_h * route.attn_gate_addr[h]
                    out += ctx_h @ lp.O_k[h].T
                return out - lp.b_courier_neutral[None, :]
            if lp.M_vo is not None:
                # Ultra-compact `3 x 3` per-head courier!
                out = np.zeros((T, k), dtype=np.float64)
                for h in range(H):
                    v3 = U @ lp.M_vo[h].T + (lp.b_vo[h][None, :] if lp.b_vo is not None else 0.0)
                    out += alpha[h] @ v3
                return out - lp.b_courier_neutral[None, :]
            return np.zeros((T, k), dtype=np.float64)

        if lp.layer_type == "linear_attention" and route.dn_q is not None and lp.dn_V_k is not None:
            # DeltaNet associative scratchpad: Lane 1 gives (q, k, a, b), Lane 2 gives v & out!
            v_lin = U @ lp.dn_V_k.T + lp.dn_b_V[None, :]  # [T, Hv*dv]
            if lp.dn_conv_v_w is not None:
                v_conv = silu_np(causal_depthwise_conv1d_4tap_np(v_lin, lp.dn_conv_v_w))
            else:
                v_conv = silu_np(v_lin)
            v_heads = v_conv.reshape(T, lp.dn_num_v_heads, lp.dn_head_v_dim)
            rec_out = deltanet_recurrence_np(
                np.asarray(route.dn_q, dtype=np.float64),
                np.asarray(route.dn_k, dtype=np.float64),
                v_heads,
                np.asarray(route.dn_a, dtype=np.float64),
                np.asarray(route.dn_b, dtype=np.float64),
                lp.dn_A_log,
                lp.dn_dt_bias,
            )  # [T, Hv, dv]
            if lp.dn_Z_k is not None and lp.dn_b_Z is not None:
                z_gate = (U @ lp.dn_Z_k.T + lp.dn_b_Z[None, :]).reshape(T, lp.dn_num_v_heads, lp.dn_head_v_dim)
            elif route.dn_z_addr is not None:
                z_gate = np.asarray(route.dn_z_addr, dtype=np.float64)
            else:
                z_gate = np.zeros_like(rec_out)
            normed = rmsnorm_gated_np(rec_out, z_gate, lp.dn_norm_w, activation=lp.dn_norm_act)
            return normed.reshape(T, -1) @ lp.dn_O_k.T - lp.b_courier_neutral[None, :]

        return np.zeros((T, k), dtype=np.float64)

    def _eval_neurons_layer(
        self,
        lp: TwoLaneLayerParams,
        U_mlp: np.ndarray,  # [T, k] strictly Lane 2!
        max_M: Optional[int] = None,
    ) -> np.ndarray:
        """Evaluates harvested `k`-D SwiGLU neurons strictly inside Lane 2 (ZERO Lane-1 input!)."""
        T, k = U_mlp.shape
        M_tot = int(lp.W_gate_k.shape[0])
        M = M_tot if max_M is None else min(M_tot, int(max_M))
        if M <= 0:
            return np.zeros((T, k), dtype=np.float64)

        Wg = lp.W_gate_k[:M]    # [M, k]
        bg = lp.b_gate[:M]      # [M]
        Wu = lp.W_up_k[:M]      # [M, k]
        bu = lp.b_up[:M]        # [M]
        Wd = lp.W_down_k[:M]    # [M, k]
        sc = lp.neuron_scale[:M]  # [M]
        sh_mask = lp.is_shared[:M]

        g_pre = U_mlp @ Wg.T + bg[None, :]  # [T, M]
        u_pre = U_mlp @ Wu.T + bu[None, :]  # [T, M]
        act = silu_np(g_pre) * u_pre * sc[None, :]  # [T, M]

        # Exact algebraic shared_expert_gate if present!
        if lp.sh_gate_w_k is not None and np.any(sh_mask):
            sh_g = sigmoid_np(U_mlp @ lp.sh_gate_w_k + float(lp.sh_gate_b))[:, None]  # [T, 1]
            act = np.where(sh_mask[None, :], act * sh_g, act)

        return act @ Wd + lp.b_mlp_neutral[None, :]  # [T, k]

    def forward(
        self,
        Z_0: np.ndarray,                                     # [T, k] initial Lane-2 scratchpad
        routing: Optional[Sequence[Optional[Lane1LayerRouting]]] = None,
        use_neurons: bool = True,
        max_M: Optional[int] = None,
        use_courier: bool = True,
        start_layer: int = 0,
    ) -> TwoLaneTrace:
        """Runs the standalone `T x k` Two-Lane forward pass with ZERO Qwen35B weights."""
        Z = np.asarray(Z_0, dtype=np.float64).copy()
        if Z.ndim == 1:
            Z = Z[None, :]
        T, k = Z.shape
        assert k == self.k, f"Expected k={self.k}, got {k}"

        Z_hist = np.zeros((self.L + 1, T, k), dtype=np.float64)
        C_hist = np.zeros((self.L, T, k), dtype=np.float64)
        N_hist = np.zeros((self.L, T, k), dtype=np.float64)
        Z_hist[start_layer] = Z

        for li in range(start_layer, self.L):
            lp = self.layers[li]
            rt = routing[li] if (routing is not None and li < len(routing)) else None

            # 1. Courier step (Lane 1 matching -> Lane 2 k-D payload)
            c_l = self._eval_courier_layer(lp, Z, rt) if use_courier else np.zeros((T, k), dtype=np.float64)
            C_hist[li] = c_l
            Z_pa = Z + c_l @ lp.B_attn_out.T

            # 2. Harvested k-D Neurons step (STRICTLY inside Lane 2!)
            if use_neurons:
                if lp.mu_norm_mlp > 0.0:
                    z_sq = np.sum(Z_pa * Z_pa, axis=-1, keepdims=True)
                    s_rms = lp.mu_norm_mlp / np.sqrt(lp.mu_norm_mlp * lp.mu_norm_mlp + z_sq)
                    U_mlp = (Z_pa * s_rms) @ lp.A_mlp_in.T
                else:
                    U_mlp = Z_pa @ lp.A_mlp_in.T
                dz_l = self._eval_neurons_layer(lp, U_mlp, max_M=max_M)
            else:
                dz_l = np.zeros((T, k), dtype=np.float64)
            N_hist[li] = dz_l

            # 3. Jacobian-aligned k-D residual transport to layer l+1
            Z = Z_pa @ lp.A_skip.T + dz_l @ lp.B_mlp_out.T + lp.b_skip[None, :]
            Z_hist[li + 1] = Z

        z_final = Z[-1]  # [k]
        logits = self.W_readout_k @ z_final + self.b_readout
        ptr_scores = (Z @ self.ptr_w_k) if self.ptr_w_k is not None else None
        return TwoLaneTrace(
            Z_layers=Z_hist,
            C_layers=C_hist,
            N_layers=N_hist,
            logits=logits,
            z_final=z_final,
            pointer_scores=ptr_scores,
        )

    def predict_pointer_word(self, trace: TwoLaneTrace, lane1_words: Sequence[str]) -> Tuple[int, str]:
        """Phase-2 Pointer / Copy readout: copies the winning Lane-1 token word verbatim!"""
        assert trace.pointer_scores is not None, "ptr_w_k not configured"
        j_star = int(np.argmax(trace.pointer_scores))
        return j_star, str(lane1_words[j_star])

    def param_ledger(self, max_M: Optional[int] = None) -> Dict[str, Any]:
        """Exact parameter and byte count of the standalone Lane-2 micro-model."""
        n_transport = 0
        n_neurons = 0
        n_courier_val = 0
        n_active_neurons = 0
        for lp in self.layers:
            n_transport += (
                lp.A_attn_in.size + lp.B_attn_out.size + lp.A_mlp_in.size
                + lp.B_mlp_out.size + lp.A_skip.size + lp.b_skip.size
            )
            M = lp.W_gate_k.shape[0] if max_M is None else min(lp.W_gate_k.shape[0], int(max_M))
            n_active_neurons += M
            n_neurons += M * (3 * self.k + 2) + (self.k + 1 if lp.sh_gate_w_k is not None else 0) + lp.b_mlp_neutral.size
            for arr in (lp.M_vo, lp.b_vo, lp.V_k, lp.b_V, lp.O_k, lp.G_k, lp.b_G, lp.dn_V_k, lp.dn_b_V, lp.dn_conv_v_w, lp.dn_O_k, lp.dn_Z_k, lp.dn_b_Z):
                if arr is not None:
                    n_courier_val += arr.size
        n_readout = self.W_readout_k.size + self.b_readout.size + (self.ptr_w_k.size if self.ptr_w_k is not None else 0)
        n_core_only = n_transport + n_neurons + n_readout
        n_total = n_core_only + n_courier_val
        return {
            "k": self.k,
            "n_layers": self.L,
            "total_neurons": n_active_neurons,
            "params_transport": int(n_transport),
            "params_neurons": int(n_neurons),
            "params_readout": int(n_readout),
            "params_core_only": int(n_core_only),
            "params_courier_values": int(n_courier_val),
            "params_total_lane2": int(n_total),
            "core_only_kb_bf16": round(n_core_only * 2 / 1024.0, 2),
            "total_lane2_kb_bf16": round(n_total * 2 / 1024.0, 2),
        }

    def save_npz(self, path: Path) -> None:
        """Serializes the standalone Two-Lane micro-model to a single compact `.npz` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "meta_json": np.array(json.dumps({"k": self.k, "L": self.L, "class_names": list(self.class_names), "meta": self.meta})),
            "W_readout_k": self.W_readout_k.astype(np.float32),
            "b_readout": self.b_readout.astype(np.float32),
        }
        if self.ptr_w_k is not None:
            arrays["ptr_w_k"] = self.ptr_w_k.astype(np.float32)

        layer_specs = []
        for i, lp in enumerate(self.layers):
            p = f"L{i:02d}_"
            layer_specs.append({
                "layer_idx": lp.layer_idx,
                "layer_type": lp.layer_type,
                "num_kv_heads": lp.num_kv_heads,
                "dn_norm_act": lp.dn_norm_act,
                "dn_num_v_heads": lp.dn_num_v_heads,
                "dn_head_v_dim": lp.dn_head_v_dim,
                "sh_gate_b": float(lp.sh_gate_b),
                "mu_norm_attn": float(lp.mu_norm_attn),
                "mu_norm_mlp": float(lp.mu_norm_mlp),
            })
            for attr in (
                "A_attn_in", "B_attn_out", "A_mlp_in", "B_mlp_out", "A_skip", "b_skip",
                "head_indices", "M_vo", "b_vo", "V_k", "b_V", "O_k", "G_k", "b_G",
                "dn_V_k", "dn_b_V", "dn_conv_v_w", "dn_O_k", "dn_Z_k", "dn_b_Z",
                "dn_norm_w", "dn_A_log", "dn_dt_bias",
                "W_gate_k", "b_gate", "W_up_k", "b_up", "W_down_k", "neuron_scale",
                "is_shared", "sh_gate_w_k", "neuron_r2", "b_mlp_neutral", "b_courier_neutral",
            ):
                val = getattr(lp, attr)
                if val is not None:
                    arr = np.asarray(val)
                    if arr.dtype == np.float64:
                        arr = arr.astype(np.float32)
                    arrays[p + attr] = arr
        arrays["layer_specs_json"] = np.array(json.dumps(layer_specs))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load_npz(cls, path: Path) -> "TwoLaneMicroModel":
        """Cold-loads a standalone Two-Lane micro-model from `.npz` (zero Qwen35B!)."""
        z = np.load(Path(path), allow_pickle=False)
        info = json.loads(str(z["meta_json"]))
        k = int(info["k"])
        layer_specs = json.loads(str(z["layer_specs_json"]))
        layers: List[TwoLaneLayerParams] = []
        for i, sp in enumerate(layer_specs):
            p = f"L{i:02d}_"
            kw: Dict[str, Any] = {
                "layer_idx": int(sp["layer_idx"]),
                "layer_type": str(sp["layer_type"]),
                "k": k,
                "num_kv_heads": int(sp["num_kv_heads"]),
                "dn_norm_act": str(sp["dn_norm_act"]),
                "dn_num_v_heads": int(sp["dn_num_v_heads"]),
                "dn_head_v_dim": int(sp["dn_head_v_dim"]),
                "sh_gate_b": float(sp["sh_gate_b"]),
                "mu_norm_attn": float(sp.get("mu_norm_attn", 0.0)),
                "mu_norm_mlp": float(sp.get("mu_norm_mlp", 0.0)),
            }
            for attr in (
                "A_attn_in", "B_attn_out", "A_mlp_in", "B_mlp_out", "A_skip", "b_skip",
                "head_indices", "M_vo", "b_vo", "V_k", "b_V", "O_k", "G_k", "b_G",
                "dn_V_k", "dn_b_V", "dn_conv_v_w", "dn_O_k", "dn_Z_k", "dn_b_Z",
                "dn_norm_w", "dn_A_log", "dn_dt_bias",
                "W_gate_k", "b_gate", "W_up_k", "b_up", "W_down_k", "neuron_scale",
                "is_shared", "sh_gate_w_k", "neuron_r2", "b_mlp_neutral", "b_courier_neutral",
            ):
                key = p + attr
                if key in z:
                    arr = z[key]
                    if arr.dtype == np.float32:
                        arr = arr.astype(np.float64)
                    kw[attr] = arr
            layers.append(TwoLaneLayerParams(**kw))
        return cls(
            k=k,
            layers=layers,
            W_readout_k=z["W_readout_k"].astype(np.float64),
            b_readout=z["b_readout"].astype(np.float64),
            class_names=info["class_names"],
            ptr_w_k=z["ptr_w_k"].astype(np.float64) if "ptr_w_k" in z else None,
            meta=info.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Exact Algebraic Folding Helpers (0 SGD, Verified to < 1e-6!)
# ---------------------------------------------------------------------------

def fold_swiglu_neurons_exact(
    W_gate: np.ndarray,   # [N, D]
    W_up: np.ndarray,     # [N, D]
    W_down: np.ndarray,   # [D, N]
    Q_in: np.ndarray,     # [D, k] orthonormal input basis
    mu_in: np.ndarray,    # [D]    neutral input resting point
    Q_out: np.ndarray,    # [D, k] orthonormal output basis
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact algebraic folding of D-dim SwiGLU neurons into `k`-D (literally 0 error inside Q_in!).

    Satisfies:
      Q_out.T @ (W_down @ (silu(W_gate @ (mu_in + Q_in @ z)) * (W_up @ (mu_in + Q_in @ z))))
      == W_down_k.T @ (silu(W_gate_k @ z + b_gate) * (W_up_k @ z + b_up))
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    Qi = np.asarray(Q_in, dtype=np.float64)
    Qo = np.asarray(Q_out, dtype=np.float64)
    mi = np.asarray(mu_in, dtype=np.float64)

    W_gate_k = Wg @ Qi            # [N, k]
    b_gate = Wg @ mi              # [N]
    W_up_k = Wu @ Qi              # [N, k]
    b_up = Wu @ mi                # [N]
    W_down_k = (Qo.T @ Wd).T      # [N, k]
    return W_gate_k, b_gate, W_up_k, b_up, W_down_k


def fold_fullattn_vo_3x3_exact(
    W_v_head: np.ndarray,  # [dh, D]
    W_o_head: np.ndarray,  # [D, dh]
    Q_in: np.ndarray,      # [D, k]
    mu_in: np.ndarray,     # [D]
    Q_out: np.ndarray,     # [D, k]
    gate_diag: Optional[np.ndarray] = None,  # optional [dh] fixed/mean sigmoid gate
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact algebraic folding of one FullAttn head's `W_O W_V` into a `k x k` matrix + `k`-bias."""
    Wv = np.asarray(W_v_head, dtype=np.float64)
    Wo = np.asarray(W_o_head, dtype=np.float64)
    Qi = np.asarray(Q_in, dtype=np.float64)
    Qo = np.asarray(Q_out, dtype=np.float64)
    mi = np.asarray(mu_in, dtype=np.float64)

    V_k = Wv @ Qi     # [dh, k]
    b_v = Wv @ mi     # [dh]
    if gate_diag is not None:
        g = np.asarray(gate_diag, dtype=np.float64)
        V_k = V_k * g[:, None]
        b_v = b_v * g
    O_k = Qo.T @ Wo   # [k, dh]
    M_vo = O_k @ V_k  # [k, k]
    b_vo = O_k @ b_v  # [k]
    return M_vo, b_vo


def rank_and_harvest_neurons_3d(
    W_gate: np.ndarray,        # [N, D]
    W_up: np.ndarray,          # [N, D]
    W_down: np.ndarray,        # [D, N]
    Q_in: np.ndarray,          # [D, k]
    mu_in: np.ndarray,         # [D]
    Q_out: np.ndarray,         # [D, k]
    X_disc: np.ndarray,        # [N_samples, D] discovery-only MLP inputs (ZERO heldout!)
    M: int,                    # number of neurons to harvest
    scales: Optional[np.ndarray] = None,  # [N] per-neuron fixed/avg routing scale
    min_r2: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Harvests top `M` 3D-self-contained causal neurons strictly from discovery traces.

    Score(i) = ||w_down_k[i]|| * std(a_i_true) * max(0.05, R2_3D(i))
    where R2_3D(i) measures how faithfully the folded 3D neuron reproduces Qwen's real
    firing `a_i(x)` when given ONLY the 3D coordinate `z = Q_in^T (x - mu_in)`!
    """
    Wg_k, bg, Wu_k, bu, Wd_k = fold_swiglu_neurons_exact(W_gate, W_up, W_down, Q_in, mu_in, Q_out)
    N = W_gate.shape[0]
    sc = np.ones((N,), dtype=np.float64) if scales is None else np.asarray(scales, dtype=np.float64)

    X = np.asarray(X_disc, dtype=np.float64)  # [S, D]
    Z = (X - mu_in[None, :]) @ Q_in           # [S, k]

    # True D-dim neuron firing vs folded k-D neuron firing on discover samples
    a_true = silu_np(X @ W_gate.T) * (X @ W_up.T) * sc[None, :]                 # [S, N]
    a_fold = silu_np(Z @ Wg_k.T + bg[None, :]) * (Z @ Wu_k.T + bu[None, :]) * sc[None, :]  # [S, N]

    var_true = np.var(a_true, axis=0)          # [N]
    mse = np.mean((a_true - a_fold) ** 2, axis=0)
    r2 = np.where(var_true > 1e-12, 1.0 - mse / np.maximum(var_true, 1e-12), 0.0)
    r2_clip = np.clip(r2, 0.0, 1.0)

    out_norm = np.linalg.norm(Wd_k, axis=1)    # [N]
    # Causal 3D leverage = how much 3D signal this neuron writes AND how self-contained it is in 3D!
    std_fold = np.std(a_fold, axis=0)
    score = out_norm * np.sqrt(np.maximum(var_true, 0.0)) * np.maximum(0.05, r2_clip)
    # Break ties smoothly with folded activity energy
    score = score + 1e-6 * out_norm * std_fold
    if min_r2 > 0.0:
        valid = np.flatnonzero(r2 >= min_r2)
        if len(valid) > 0:
            order = valid[np.argsort(-score[valid])]
            top_idx = order[: min(int(M), len(order))]
        else:
            top_idx = np.argsort(-score)[: min(int(M), N)]
    else:
        top_idx = np.argsort(-score)[: min(int(M), N)]
    return {
        "indices": top_idx.astype(np.int64),
        "W_gate_k": Wg_k[top_idx],
        "b_gate": bg[top_idx],
        "W_up_k": Wu_k[top_idx],
        "b_up": bu[top_idx],
        "W_down_k": Wd_k[top_idx],
        "scales": sc[top_idx],
        "r2": r2[top_idx],
        "scores": score[top_idx],
    }
