#!/usr/bin/env python3
"""Compiled Batched MLX Metal Standalone `T x k` (`k = 4`) Coordinate-Geometry Core.

Zero Qwen4-35B weights at runtime. Zero SGD. Strictly siloed in `R^k`.

Fixed Algebraic Architecture (Exact Frame Consistency `Q_L -> Q_{L+1}`):
  - Input enters strictly via `Z_0 = (E(tokens) - mu_0) @ Q_0` (`[B, T, k]`).
  - At each layer `L = 0..R-1`:
      1. Courier delivery strictly inside `R^k` (written into frame `Q_L`):
           * Two-Lane FullAttn: `alpha [B, H, T, T]` (strictly MLP-free Lane-1) @ `Z @ M_vo[h]^T`
           * Two-Lane DeltaNet: 4-channel `gated_delta_update(q, k, Z, a, b)` @ `M_dn_vo[h]^T`
             (exact rank-4 linearity of DeltaNet — 32x smaller than 128-d values!)
           * Pure-4D Self-Contained mode: `alpha` computed purely from `Z @ Q_4d^T`, `Z @ K_4d^T` (zero Lane-1!)
         -> `Z_pa = Z + c_L` (lives strictly in frame `Q_L`).
      2. Exact Jacobian-folded `k`-D SwiGLU neurons (BOTH `shared_expert` AND top routed `MoE`!):
           * Input already folds `lay.mlp_hc` Jacobian (`W_gate = W_g @ J_hc`, `b_gate = W_g @ m_in_0`).
           * Output `W_down` ALREADY writes strictly into frame `Q_{L+1}` (`inj_mean * Q_{L+1}^T @ W_down`)!
           * Routed MoE uses strictly `k`-D folded router (`W_router_k = W_router @ J_hc`, `b_router = W_router @ m_in_0`),
             top-8 softmax routing strictly inside `R^k` — ZERO 2048D weights!
      3. Frame-consistent residual update into `Q_{L+1}`:
           `Z_{L+1} = Z_pa @ A_skip[L].T + b_skip[L] + dz_shared + dz_moe`
         where `A_skip[L] = Q_{L+1}^T @ Q_L` and `b_skip[L] = Q_{L+1}^T @ (mu_L - mu_{L+1})`.
  - Readout directly from the final token's `k` numbers: `score = z_final @ w_readout_k + b_readout`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_update


@dataclass
class Compiled4DWeights:
    """Stacked `[R, ...]` Metal-resident weight tensors for all R layers (ZERO 2048D weights!)."""
    k: int
    R: int
    M_sh: int                     # shared_expert neurons per layer (e.g. 512 — ALL of them!)
    M_moe: int                    # harvested routed MoE neurons per layer (e.g. 512)
    n_experts: int                # 256
    top_k_moe: int                # 8
    # Exact frame transport `Q_L -> Q_{L+1}`:
    A_skip: mx.array              # [R, k, k]  (Q_{L+1}^T @ Q_L)
    b_skip: mx.array              # [R, k]     (Q_{L+1}^T @ (mu_L - mu_{L+1}))
    # Shared expert neurons folded through `mlp_hc` Jacobian into `(Q_L -> Q_{L+1})`:
    sh_W_gate: mx.array           # [R, M_sh, k]
    sh_b_gate: mx.array           # [R, M_sh]
    sh_W_up: mx.array             # [R, M_sh, k]
    sh_b_up: mx.array             # [R, M_sh]
    sh_W_down: mx.array           # [R, M_sh, k]  (ALREADY in frame Q_{L+1}!)
    sh_gate_w: mx.array           # [R, k]
    sh_gate_b: mx.array           # [R]
    sh_scale: mx.array            # [R]
    sh_b_neutral: mx.array        # [R, k]        (exact neutral output in frame Q_{L+1}!)
    # Routed MoE neurons folded through `mlp_hc` Jacobian into `(Q_L -> Q_{L+1})`:
    moe_router_w: mx.array        # [R, E, k]
    moe_router_b: mx.array        # [R, E]
    moe_W_gate: mx.array          # [R, M_moe, k]
    moe_b_gate: mx.array          # [R, M_moe]
    moe_W_up: mx.array            # [R, M_moe, k]
    moe_b_up: mx.array            # [R, M_moe]
    moe_W_down: mx.array          # [R, M_moe, k] (ALREADY in frame Q_{L+1}!)
    moe_eid: mx.array             # [R, M_moe] int32 expert index for each harvested neuron
    moe_b_neutral: mx.array       # [R, k]        (exact neutral output in frame Q_{L+1}!)
    # FullAttn 4x4 couriers (for FA layers):
    fa_layer_mask: mx.array       # [R] bool/int32 (1 = FullAttn, 0 = DeltaNet)
    fa_M_vo: Dict[int, mx.array]  # L -> [H_q, k, k]  (writes in frame Q_L!)
    # Pure-4D self-contained FullAttn Q/K projections (ZERO Lane-1 needed!):
    fa_Q_k: Dict[int, mx.array]   # L -> [H_q, dh_qk, k] (low-rank or full head q_proj @ J_a_in)
    fa_b_q: Dict[int, mx.array]   # L -> [H_q, dh_qk]
    fa_K_k: Dict[int, mx.array]   # L -> [H_q, dh_qk, k] (expanded KV heads)
    fa_b_k: Dict[int, mx.array]   # L -> [H_q, dh_qk]
    # DeltaNet 4x4 couriers (for DN layers):
    dn_M_vo: Dict[int, mx.array]  # L -> [H_v, k, k]  (writes in frame Q_L!)
    dn_A_log: Dict[int, mx.array] # L -> [H_v]
    dn_dt_bias: Dict[int, mx.array]  # L -> [H_v]


def _topk_router_4d(z_pa: mx.array, router_w: mx.array, router_b: mx.array, top_k: int) -> mx.array:
    """Exact Qwen4 top-k softmax router strictly inside `R^k`! Returns dense `[B, T, E]` gate weights."""
    logits = z_pa @ router_w.T + router_b[None, None, :]  # [B, T, E]
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    # Top-k indices via argpartition
    idx = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[..., :top_k]  # [B, T, K]
    vals = mx.take_along_axis(probs, idx, axis=-1)
    vals = vals / mx.maximum(mx.sum(vals, axis=-1, keepdims=True), 1e-12)
    # Scatter into [B, T, E] sparse weights cleanly
    E = int(router_w.shape[0])
    e_arange = mx.arange(E, dtype=mx.int32)[None, None, None, :]  # [1, 1, 1, E]
    match = (idx[:, :, :, None] == e_arange).astype(mx.float32)   # [B, T, K, E]
    return mx.sum(match * vals[:, :, :, None], axis=-2)           # [B, T, E]


def _deltanet_4ch_batched(
    q: mx.array,       # [B, T, H_k, d_k]
    k: mx.array,       # [B, T, H_k, d_k]
    z_in: mx.array,    # [B, T, k_dim] (k_dim=4 -> replicated to [B, T, H_v, k_dim])
    a: mx.array,       # [B, T, H_v]
    b: mx.array,       # [B, T, H_v]
    A_log: mx.array,   # [H_v]
    dt_bias: mx.array, # [H_v]
    valid_mask: Optional[mx.array],
) -> mx.array:
    """Exact 4-channel linear GatedDeltaNet retrieval (`use_kernel=False` ops path for arbitrary d_v=4!).

    Returns `[B, T, H_v, k_dim]`. Because DeltaNet is strictly linear in `v`, running it on `k_dim=4`
    channels and multiplying by `M_dn_vo [H_v, 4, 4]` is algebraically identical to 128-d values!
    """
    B, T, k_dim = z_in.shape
    H_v = int(A_log.shape[0])
    v = mx.broadcast_to(z_in[:, :, None, :], (B, T, H_v, k_dim)).astype(mx.float32)
    out, _ = gated_delta_update(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v,
        a.astype(mx.float32),
        b.astype(mx.float32),
        A_log.astype(mx.float32),
        dt_bias.astype(mx.float32),
        state=None,
        mask=valid_mask,
        use_kernel=False,
    )
    return out  # [B, T, H_v, k_dim]


class StandaloneSilo4DCore:
    """100% Siloed Standalone `T x k` (`k = 4`) Reasoning Engine (ZERO Qwen weights at runtime!)."""

    def __init__(self, weights: Compiled4DWeights) -> None:
        self.w = weights
        self.k = int(weights.k)
        self.R = int(weights.R)

    def _shared_mlp_step(self, L: int, Z_pa: mx.array) -> mx.array:
        w = self.w
        if w.M_sh <= 0:
            return mx.zeros_like(Z_pa)
        g_pre = Z_pa @ w.sh_W_gate[L].T + w.sh_b_gate[L][None, None, :]
        u_pre = Z_pa @ w.sh_W_up[L].T + w.sh_b_up[L][None, None, :]
        act = nn.silu(g_pre) * u_pre * w.sh_scale[L]
        sh_g = mx.sigmoid(mx.sum(Z_pa * w.sh_gate_w[L][None, None, :], axis=-1, keepdims=True) + w.sh_gate_b[L])
        return (act * sh_g) @ w.sh_W_down[L] - w.sh_b_neutral[L][None, None, :]

    def _routed_moe_step(self, L: int, Z_pa: mx.array) -> mx.array:
        w = self.w
        if w.M_moe <= 0:
            return mx.zeros_like(Z_pa)
        e_weights = _topk_router_4d(Z_pa, w.moe_router_w[L], w.moe_router_b[L], w.top_k_moe)  # [B, T, E]
        # Gather each harvested neuron's expert routing weight: [B, T, M_moe]
        n_w = e_weights[:, :, w.moe_eid[L]]
        g_pre = Z_pa @ w.moe_W_gate[L].T + w.moe_b_gate[L][None, None, :]
        u_pre = Z_pa @ w.moe_W_up[L].T + w.moe_b_up[L][None, None, :]
        act = nn.silu(g_pre) * u_pre * n_w
        return act @ w.moe_W_down[L] - w.moe_b_neutral[L][None, None, :]

    def forward(
        self,
        Z_0: mx.array,                                 # [B, T, k]
        valid_mask: Optional[mx.array] = None,         # [B, T] bool
        *,
        lane1: Optional[Dict[str, Dict[int, mx.array]]] = None,
        attn_mode: str = "two_lane",                   # "two_lane" | "pure_4d" | "none"
        use_shared: bool = True,
        use_moe: bool = True,
        zero_axis: Optional[int] = None,               # Optional leave-one-axis-out causal ablation (0..k-1)
    ) -> Tuple[mx.array, Dict[str, np.ndarray]]:
        """Runs all R layers strictly inside `R^k`.

        Returns `(Z_final [B, T, k], diag_stats)` where `diag_stats` logs per-layer neuron & courier norms!
        """
        w = self.w
        B, T, k = Z_0.shape
        Z = Z_0.astype(mx.float32)
        if valid_mask is not None:
            Z = mx.where(valid_mask[:, :, None], Z, mx.zeros_like(Z))
        if zero_axis is not None:
            ax_mask = mx.array([0.0 if j == zero_axis else 1.0 for j in range(k)], dtype=mx.float32)
            Z = Z * ax_mask[None, None, :]
        else:
            ax_mask = None

        # Causal mask for pure-4D attention mode
        if attn_mode == "pure_4d":
            i_idx = mx.arange(T, dtype=mx.int32)[None, :, None]
            j_idx = mx.arange(T, dtype=mx.int32)[None, None, :]
            if valid_mask is not None:
                # Left pad start per batch item
                lp = mx.sum((~valid_mask).astype(mx.int32), axis=1)[:, None, None]
                keep = ((j_idx <= i_idx) & (j_idx >= lp)) | (j_idx == i_idx)
            else:
                keep = j_idx <= i_idx
            pure_mask = mx.where(keep[:, None, :, :], mx.array(0.0, dtype=mx.float32), mx.array(-1e9, dtype=mx.float32))
        else:
            pure_mask = None

        sh_norms = np.zeros((self.R,), dtype=np.float32)
        moe_norms = np.zeros((self.R,), dtype=np.float32)
        cour_norms = np.zeros((self.R,), dtype=np.float32)

        for L in range(self.R):
            # 1. Courier update strictly in frame Q_L
            c_l = mx.zeros_like(Z)
            if attn_mode == "two_lane" and lane1 is not None:
                if L in w.fa_M_vo and L in lane1["fa_alpha"]:
                    alpha = lane1["fa_alpha"][L].astype(mx.float32)  # [B, H, T, T]
                    # V_h[b, h, t, k_out] = sum_j Z[b, t, j] * M_vo[h, k_out, j]
                    V = mx.einsum("btj,hij->bhti", Z, w.fa_M_vo[L])
                    c_l = mx.sum(mx.matmul(alpha, V), axis=1)  # [B, T, k]
                elif L in w.dn_M_vo and L in lane1["dn_q"]:
                    r4 = _deltanet_4ch_batched(
                        lane1["dn_q"][L],
                        lane1["dn_k"][L],
                        Z,
                        lane1["dn_a"][L],
                        lane1["dn_b"][L],
                        w.dn_A_log[L],
                        w.dn_dt_bias[L],
                        valid_mask=valid_mask,
                    )  # [B, T, H_v, k]
                    c_l = mx.einsum("bthj,hij->bti", r4, w.dn_M_vo[L])
            elif attn_mode == "pure_4d":
                if L in w.fa_M_vo and L in w.fa_Q_k:
                    # Pure 4D self-contained Q/K attention (ZERO Lane-1!)
                    Q_p = mx.einsum("btk,hdk->bhtd", Z, w.fa_Q_k[L]) + w.fa_b_q[L][None, :, None, :]
                    K_p = mx.einsum("btk,hdk->bhtd", Z, w.fa_K_k[L]) + w.fa_b_k[L][None, :, None, :]
                    scale = float(Q_p.shape[-1]) ** -0.5
                    scores = mx.matmul(Q_p, K_p.transpose(0, 1, 3, 2)) * scale + pure_mask
                    alpha = mx.softmax(scores, axis=-1)
                    V = mx.einsum("btj,hij->bhti", Z, w.fa_M_vo[L])
                    c_l = mx.sum(mx.matmul(alpha, V), axis=1)

            if valid_mask is not None:
                c_l = mx.where(valid_mask[:, :, None], c_l, mx.zeros_like(c_l))
            if ax_mask is not None:
                c_l = c_l * ax_mask[None, None, :]

            Z_pa = Z + c_l
            if ax_mask is not None:
                Z_pa = Z_pa * ax_mask[None, None, :]

            # 2. Folded 4D Neurons (writing ALREADY in frame Q_{L+1}!)
            dz_sh = self._shared_mlp_step(L, Z_pa) if use_shared else mx.zeros_like(Z_pa)
            dz_moe = self._routed_moe_step(L, Z_pa) if use_moe else mx.zeros_like(Z_pa)
            if valid_mask is not None:
                dz_sh = mx.where(valid_mask[:, :, None], dz_sh, mx.zeros_like(dz_sh))
                dz_moe = mx.where(valid_mask[:, :, None], dz_moe, mx.zeros_like(dz_moe))

            # 3. Frame-consistent residual update into Q_{L+1}
            Z = Z_pa @ w.A_skip[L].T + w.b_skip[L][None, None, :] + dz_sh + dz_moe
            if valid_mask is not None:
                Z = mx.where(valid_mask[:, :, None], Z, mx.zeros_like(Z))
            if ax_mask is not None:
                Z = Z * ax_mask[None, None, :]

            cn = mx.mean(mx.sqrt(mx.sum(c_l[:, -1, :] ** 2, axis=-1)))
            sn = mx.mean(mx.sqrt(mx.sum(dz_sh[:, -1, :] ** 2, axis=-1)))
            mn = mx.mean(mx.sqrt(mx.sum(dz_moe[:, -1, :] ** 2, axis=-1)))
            mx.eval(Z, cn, sn, mn)
            cour_norms[L] = float(cn)
            sh_norms[L] = float(sn)
            moe_norms[L] = float(mn)

        return Z, {
            "mean_courier_norm_per_layer": cour_norms,
            "mean_shared_neuron_norm_per_layer": sh_norms,
            "mean_moe_neuron_norm_per_layer": moe_norms,
        }


def save_silo_weights_npz(path: str, weights_by_arm: Dict[str, Compiled4DWeights], extra: Dict[str, np.ndarray]) -> None:
    """Packs one or more strictly-4D standalone models into a single `.npz` file (ZERO 2048D weights!)."""
    pack: Dict[str, np.ndarray] = dict(extra)
    for arm, w in weights_by_arm.items():
        p = f"arm__{arm}__"
        pack[f"{p}meta"] = np.array([w.k, w.R, w.M_sh, w.M_moe, w.n_experts, w.top_k_moe], dtype=np.int32)
        for name in (
            "A_skip", "b_skip",
            "sh_W_gate", "sh_b_gate", "sh_W_up", "sh_b_up", "sh_W_down",
            "sh_gate_w", "sh_gate_b", "sh_scale", "sh_b_neutral",
            "moe_router_w", "moe_router_b", "moe_W_gate", "moe_b_gate",
            "moe_W_up", "moe_b_up", "moe_W_down", "moe_eid", "moe_b_neutral",
            "fa_layer_mask",
        ):
            pack[f"{p}{name}"] = np.array(getattr(w, name))
        for L, arr in w.fa_M_vo.items():
            pack[f"{p}fa_M_vo_L{L:02d}"] = np.array(arr)
        for L, arr in w.fa_Q_k.items():
            pack[f"{p}fa_Q_k_L{L:02d}"] = np.array(arr)
            pack[f"{p}fa_b_q_L{L:02d}"] = np.array(w.fa_b_q[L])
            pack[f"{p}fa_K_k_L{L:02d}"] = np.array(w.fa_K_k[L])
            pack[f"{p}fa_b_k_L{L:02d}"] = np.array(w.fa_b_k[L])
        for L, arr in w.dn_M_vo.items():
            pack[f"{p}dn_M_vo_L{L:02d}"] = np.array(arr)
            pack[f"{p}dn_A_log_L{L:02d}"] = np.array(w.dn_A_log[L])
            pack[f"{p}dn_dt_bias_L{L:02d}"] = np.array(w.dn_dt_bias[L])
    np.savez_compressed(path, **pack)


def load_silo_arm_from_npz(npz: np.lib.npyio.NpzFile, arm: str) -> Compiled4DWeights:
    """Loads one strictly-4D standalone arm from `silo_4d_model.npz` directly onto MLX Metal."""
    p = f"arm__{arm}__"
    k, R, M_sh, M_moe, n_exp, top_k = [int(x) for x in npz[f"{p}meta"]]
    fa_M_vo, fa_Q_k, fa_b_q, fa_K_k, fa_b_k = {}, {}, {}, {}, {}
    dn_M_vo, dn_A_log, dn_dt_bias = {}, {}, {}
    for L in range(R):
        if f"{p}fa_M_vo_L{L:02d}" in npz:
            fa_M_vo[L] = mx.array(npz[f"{p}fa_M_vo_L{L:02d}"].astype(np.float32))
        if f"{p}fa_Q_k_L{L:02d}" in npz:
            fa_Q_k[L] = mx.array(npz[f"{p}fa_Q_k_L{L:02d}"].astype(np.float32))
            fa_b_q[L] = mx.array(npz[f"{p}fa_b_q_L{L:02d}"].astype(np.float32))
            fa_K_k[L] = mx.array(npz[f"{p}fa_K_k_L{L:02d}"].astype(np.float32))
            fa_b_k[L] = mx.array(npz[f"{p}fa_b_k_L{L:02d}"].astype(np.float32))
        if f"{p}dn_M_vo_L{L:02d}" in npz:
            dn_M_vo[L] = mx.array(npz[f"{p}dn_M_vo_L{L:02d}"].astype(np.float32))
            dn_A_log[L] = mx.array(npz[f"{p}dn_A_log_L{L:02d}"].astype(np.float32))
            dn_dt_bias[L] = mx.array(npz[f"{p}dn_dt_bias_L{L:02d}"].astype(np.float32))

    return Compiled4DWeights(
        k=k, R=R, M_sh=M_sh, M_moe=M_moe, n_experts=n_exp, top_k_moe=top_k,
        A_skip=mx.array(npz[f"{p}A_skip"].astype(np.float32)),
        b_skip=mx.array(npz[f"{p}b_skip"].astype(np.float32)),
        sh_W_gate=mx.array(npz[f"{p}sh_W_gate"].astype(np.float32)),
        sh_b_gate=mx.array(npz[f"{p}sh_b_gate"].astype(np.float32)),
        sh_W_up=mx.array(npz[f"{p}sh_W_up"].astype(np.float32)),
        sh_b_up=mx.array(npz[f"{p}sh_b_up"].astype(np.float32)),
        sh_W_down=mx.array(npz[f"{p}sh_W_down"].astype(np.float32)),
        sh_gate_w=mx.array(npz[f"{p}sh_gate_w"].astype(np.float32)),
        sh_gate_b=mx.array(npz[f"{p}sh_gate_b"].astype(np.float32)),
        sh_scale=mx.array(npz[f"{p}sh_scale"].astype(np.float32)),
        sh_b_neutral=mx.array(npz[f"{p}sh_b_neutral"].astype(np.float32)),
        moe_router_w=mx.array(npz[f"{p}moe_router_w"].astype(np.float32)),
        moe_router_b=mx.array(npz[f"{p}moe_router_b"].astype(np.float32)),
        moe_W_gate=mx.array(npz[f"{p}moe_W_gate"].astype(np.float32)),
        moe_b_gate=mx.array(npz[f"{p}moe_b_gate"].astype(np.float32)),
        moe_W_up=mx.array(npz[f"{p}moe_W_up"].astype(np.float32)),
        moe_b_up=mx.array(npz[f"{p}moe_b_up"].astype(np.float32)),
        moe_W_down=mx.array(npz[f"{p}moe_W_down"].astype(np.float32)),
        moe_eid=mx.array(npz[f"{p}moe_eid"].astype(np.int32)),
        moe_b_neutral=mx.array(npz[f"{p}moe_b_neutral"].astype(np.float32)),
        fa_layer_mask=mx.array(npz[f"{p}fa_layer_mask"].astype(np.int32)),
        fa_M_vo=fa_M_vo,
        fa_Q_k=fa_Q_k,
        fa_b_q=fa_b_q,
        fa_K_k=fa_K_k,
        fa_b_k=fa_b_k,
        dn_M_vo=dn_M_vo,
        dn_A_log=dn_A_log,
        dn_dt_bias=dn_dt_bias,
    )
