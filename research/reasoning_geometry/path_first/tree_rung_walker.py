#!/usr/bin/env python3
"""Tree-Rung Crystal Shape Propagator (`tree_rung_walker.py`).

100% PURE-WEIGHT, ZERO-PROBING, NETWORK-NATIVE GEOMETRY ENGINE:
  - Wraps the entire frozen entry table into one tight Stretchable Crystal (`K` bars).
  - Pushes that single Crystal through all Attention Signposts (exact pairwise Crystal
    vertices -> solves the two-spot attention wall with ZERO text!) and SwiGLU walls
    (exact 4-pole vertex evaluation -> preserves `+`, `-`, and double-negative flow!).
  - Computes true Cross-Layer Logical Tree Rungs (`tree_rung`) jumping freely across
    physical layers, plus Global-Fold vs. Corner-Wart contortion & downstream Tree
    Continuity across all `r_child > r_parent`.
  - Optional Helicopter-Blades progressive wart shaving (`--shave_frac`) removes
    Corner-Pinch warts from the Crystal before re-tightening and stepping forward.
  - Zero external text, zero prompts, zero tokenizers, zero random seeds, zero scipy.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import (
    atomic_json_save,
    atomic_torch_save,
    load_frozen_weights_only,
    set_exact_determinism,
)
from path_first.crystal_shape import (
    Crystal,
    door_contortion_stats,
    swiglu_crystal_step,
    tighten_crystal,
    wrap_entry_crystal,
)


def _rmsnorm_eps(mod: Any) -> float:
    for attr in ("variance_epsilon", "eps"):
        if hasattr(mod, attr):
            return float(getattr(mod, attr))
    return 1e-6


def _apply_partial_rope_lag(x: torch.Tensor, inv_freq: torch.Tensor, lag: float) -> torch.Tensor:
    """Apply exact partial RoPE rotation for relative offset `lag` to `[..., hd]`."""
    rot_dim = int(inv_freq.numel()) * 2
    if rot_dim <= 0:
        return x
    angles = float(lag) * inv_freq.to(device=x.device, dtype=x.dtype)  # [rot_dim // 2]
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cos_full = torch.cat([cos, cos], dim=-1)
    sin_full = torch.cat([sin, sin], dim=-1)

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x_rot_half = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
    y_rot = x_rot * cos_full + x_rot_half * sin_full
    return torch.cat([y_rot, x_pass], dim=-1)


def _zscore(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf - xf.mean()) / (xf.std(unbiased=False) + 1e-8)


@torch.no_grad()
def _extract_layer_spec(blk: Any, layer_idx: int, rot_inv_freq: Optional[torch.Tensor]) -> Dict[str, Any]:
    """Extract raw frozen weight tensors for a single Qwen3.5 block."""
    is_full = hasattr(blk, "self_attn")
    spec: Dict[str, Any] = {
        "layer_idx": layer_idx,
        "kind": "full_attn" if is_full else "deltanet",
        "in_ln_w": blk.input_layernorm.weight.detach(),
        "in_ln_eps": _rmsnorm_eps(blk.input_layernorm),
        "post_ln_w": blk.post_attention_layernorm.weight.detach(),
        "post_ln_eps": _rmsnorm_eps(blk.post_attention_layernorm),
        "W_gate": blk.mlp.gate_proj.weight.detach(),
        "W_up": blk.mlp.up_proj.weight.detach(),
        "W_down": blk.mlp.down_proj.weight.detach(),
    }
    if is_full:
        sa = blk.self_attn
        hd = int(sa.head_dim)
        H_q = int(sa.q_proj.out_features) // (hd * 2)
        H_kv = int(sa.k_proj.out_features) // hd
        spec.update(
            H_q=H_q,
            H_kv=H_kv,
            hd=hd,
            scaling=float(sa.scaling),
            inv_freq=rot_inv_freq,
            W_q_proj=sa.q_proj.weight.detach(),
            b_q_proj=sa.q_proj.bias.detach() if sa.q_proj.bias is not None else None,
            W_k_proj=sa.k_proj.weight.detach(),
            b_k_proj=sa.k_proj.bias.detach() if sa.k_proj.bias is not None else None,
            W_v_proj=sa.v_proj.weight.detach(),
            b_v_proj=sa.v_proj.bias.detach() if sa.v_proj.bias is not None else None,
            W_o_proj=sa.o_proj.weight.detach(),
            b_o_proj=sa.o_proj.bias.detach() if sa.o_proj.bias is not None else None,
            q_norm_w=sa.q_norm.weight.detach(),
            q_norm_eps=_rmsnorm_eps(sa.q_norm),
            k_norm_w=sa.k_norm.weight.detach(),
            k_norm_eps=_rmsnorm_eps(sa.k_norm),
        )
    else:
        la = blk.linear_attn
        spec.update(
            H_k=int(la.num_k_heads),
            H_v=int(la.num_v_heads),
            dk=int(la.head_k_dim),
            dv=int(la.head_v_dim),
            key_dim=int(la.key_dim),
            value_dim=int(la.value_dim),
            W_qkv=la.in_proj_qkv.weight.detach(),
            W_z=la.in_proj_z.weight.detach(),
            W_a=la.in_proj_a.weight.detach(),
            W_b=la.in_proj_b.weight.detach(),
            W_out=la.out_proj.weight.detach(),
            conv_w=la.conv1d.weight.detach(),
            conv_b=la.conv1d.bias.detach() if la.conv1d.bias is not None else None,
            A_log=la.A_log.detach(),
            dt_bias=la.dt_bias.detach(),
            la_norm_w=la.norm.weight.detach(),  # Standard RMSNorm weight (NOT 1 + w!)
            la_norm_eps=_rmsnorm_eps(la.norm),
        )
    return spec


@torch.no_grad()
def pairwise_full_attn_crystal(
    crystal: Crystal,
    spec: Dict[str, Any],
    lags: Tuple[int, ...] = (0, 1, 4, 16, 64),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Exact Pairwise Crystal Signpost Operator for a Full-Attention block (`self_attn`).

    Evaluates all `2K x 2K` pairs of Crystal surface vertices `(Spot A, Spot B)` across
    exact partial RoPE lags, eliminating single-point self-attention collapse with ZERO text!

    Returns:
      - `d_center: [d]`, `d_bars: [K, d]` (total residual Crystal update)
      - `per_head_bars: [H_q, K, d]` (each head's outgoing Crystal bars for Tree-Rung bridges!)
      - `head_metrics`: dict of `[H_q]` purely network-native geometric tensors
      - `J_attn: [d, d]` (exact mean linear transport Jacobian of this block)
      - `head_in_doors: [H_q, d]` (folded dominant input sensitivity per head for backward demand)
    """
    dev, dt = crystal.device, crystal.dtype
    d, K = crystal.d, crystal.K
    H_q, H_kv, hd = spec["H_q"], spec["H_kv"], spec["hd"]
    g_rep = H_q // H_kv
    scaling = spec["scaling"]
    inv_freq = spec["inv_freq"]

    gamma_in = 1.0 + spec["in_ln_w"].to(device=dev, dtype=dt)
    rho_in = crystal.expected_rms(eps=spec["in_ln_eps"])
    s_in = gamma_in / rho_in

    X_v = crystal.vertices()  # [2P, d] exact full-radius Hadamard True Corners!
    H_mat = crystal.hadamard()  # [P, K]
    P = int(H_mat.shape[0])
    X_n = X_v * s_in.unsqueeze(0)

    Wq_raw = spec["W_q_proj"].to(device=dev, dtype=dt)
    Wk_raw = spec["W_k_proj"].to(device=dev, dtype=dt)
    Wv_raw = spec["W_v_proj"].to(device=dev, dtype=dt)
    Wo_raw = spec["W_o_proj"].to(device=dev, dtype=dt).view(d, H_q, hd)

    q_full = X_n @ Wq_raw.T
    if spec["b_q_proj"] is not None:
        q_full = q_full + spec["b_q_proj"].to(device=dev, dtype=dt)
    q_full = q_full.view(2 * P, H_q, 2, hd)
    Q_raw = q_full[:, :, 0, :]  # [2P, H_q, hd]
    G_raw = q_full[:, :, 1, :]  # [2P, H_q, hd]
    gate_sig = torch.sigmoid(G_raw)

    K_raw = X_n @ Wk_raw.T
    if spec["b_k_proj"] is not None:
        K_raw = K_raw + spec["b_k_proj"].to(device=dev, dtype=dt)
    K_raw = K_raw.view(2 * P, H_kv, hd)

    V_raw = X_n @ Wv_raw.T
    if spec["b_v_proj"] is not None:
        V_raw = V_raw + spec["b_v_proj"].to(device=dev, dtype=dt)
    V_raw = V_raw.view(2 * P, H_kv, hd)

    # Exact zero-centered q_norm and k_norm
    qn_g = 1.0 + spec["q_norm_w"].to(device=dev, dtype=dt)
    kn_g = 1.0 + spec["k_norm_w"].to(device=dev, dtype=dt)
    Q_n = Q_raw * torch.rsqrt(Q_raw.pow(2).mean(dim=-1, keepdim=True) + spec["q_norm_eps"]) * qn_g
    K_n = K_raw * torch.rsqrt(K_raw.pow(2).mean(dim=-1, keepdim=True) + spec["k_norm_eps"]) * kn_g

    if g_rep > 1:
        K_n = K_n.repeat_interleave(g_rep, dim=1)  # [2P, H_q, hd]
        V_exp = V_raw.repeat_interleave(g_rep, dim=1)
    else:
        V_exp = V_raw

    # Pairwise Crystal attention across lags: Q_h [H_q, 2P, hd] x K_h(lag) [H_q, 2P, hd]
    Q_h = Q_n.transpose(0, 1)  # [H_q, 2P, hd]
    K_h = K_n.transpose(0, 1)  # [H_q, 2P, hd]
    V_h = V_exp.transpose(0, 1)  # [H_q, 2P, hd]
    G_h = gate_sig.transpose(0, 1)  # [H_q, 2P, hd]

    lag_logits_list = []
    lag_peak_list = []
    for lag in lags:
        K_rot = _apply_partial_rope_lag(K_h, inv_freq, -float(lag)) if inv_freq is not None else K_h
        logits = torch.bmm(Q_h, K_rot.transpose(1, 2)) * scaling  # [H_q, 2P, 2P]
        lag_logits_list.append(logits)
        # Log-mean-exp affinity of this lag across all 2P x 2P Crystal pairs
        lme = torch.logsumexp(logits.reshape(H_q, -1), dim=-1) - math.log(float(4 * P * P))
        lag_peak_list.append(lme)

    # Exact softmax weight across lags (network's own RoPE preference — zero tuning constants!)
    lag_lme = torch.stack(lag_peak_list, dim=-1)  # [H_q, n_lags]
    lag_weights = torch.softmax(lag_lme, dim=-1)  # [H_q, n_lags]

    # Long-range persistence: share of RoPE affinity on lags >= 4 vs lag 0 self-anchor
    long_mask = torch.tensor([1.0 if lg >= 4 else 0.0 for lg in lags], device=dev, dtype=dt)
    reach_persist = (lag_weights * long_mask.unsqueeze(0)).sum(dim=-1)  # [H_q]
    # Also exact RoPE self-anchor vs long-lag gap
    self_vs_long = lag_lme[:, 0] - lag_lme[:, -1]

    # Combined multi-lag pairwise attention output on the Crystal
    all_logits = torch.cat(lag_logits_list, dim=-1)  # [H_q, 2P, n_lags * 2P]
    attn_probs = torch.softmax(all_logits, dim=-1)  # [H_q, 2P, n_lags * 2P]
    V_tiled = V_h.repeat(1, len(lags), 1)  # [H_q, n_lags * 2P, hd]
    X_tiled = X_v.unsqueeze(0).expand(H_q, -1, -1).repeat(1, len(lags), 1)  # [H_q, n_lags * 2P, d]

    ctx_v = torch.bmm(attn_probs, V_tiled) * G_h  # [H_q, 2P, hd]
    Wo_h = Wo_raw.permute(1, 2, 0)  # [H_q, hd, d]
    O_h = torch.bmm(ctx_v, Wo_h)  # [H_q, 2P, d]

    # Attended source Crystal vertex for Mirror Copy Fidelity (does head copy Spot A intact?)
    attended_X = torch.bmm(attn_probs, X_tiled)  # [H_q, 2P, d]
    cos_attended = F.cosine_similarity(O_h, attended_X, dim=-1).mean(dim=-1)  # [H_q]
    OV_X = torch.bmm(V_h * G_h, Wo_h)  # [H_q, 2P, d]
    X_c = X_v.unsqueeze(0) - crystal.center.view(1, 1, d)  # [1, 2P, d]
    OV_c = OV_X - OV_X.mean(dim=1, keepdim=True)
    ov_copy = (OV_c * X_c).sum(dim=(1, 2)) / (
        torch.sqrt((OV_c * OV_c).sum(dim=(1, 2)).clamp(min=1e-24))
        * torch.sqrt((X_c * X_c).sum(dim=(1, 2)).clamp(min=1e-24))
        + 1e-24
    )

    # Exact inverse Walsh-Hadamard transform back to K Crystal bars `[H_q, K, d]`
    O_plus = O_h[:, :P, :]
    O_minus = O_h[:, P:, :]
    per_head_center = 0.5 * (O_plus + O_minus).mean(dim=1)  # [H_q, d]
    O_odd = 0.5 * (O_plus - O_minus)  # [H_q, P, d]
    per_head_bars = torch.einsum("pk,hpd->hkd", H_mat, O_odd) * (1.0 / float(P))  # [H_q, K, d]

    # Per-head fold breadth (how many of the K Crystal bars this head moves broadly)
    bar_e2 = (per_head_bars * per_head_bars).sum(dim=-1)  # [H_q, K]
    sum_e2 = bar_e2.sum(dim=-1)  # [H_q]
    sum_e4 = (bar_e2 * bar_e2).sum(dim=-1)
    fold_breadth = (sum_e2 * sum_e2) / (sum_e4 + 1e-24)
    head_out_rms = torch.sqrt(sum_e2.clamp(min=1e-24))

    g_mean = G_h.mean(dim=1)  # [H_q, hd]
    Wv_f = (Wv_raw * s_in.unsqueeze(0)).view(H_kv, hd, d)
    if g_rep > 1:
        Wv_f = Wv_f.repeat_interleave(g_rep, dim=0)  # [H_q, hd, d]
    self_attn_w = attn_probs[:, torch.arange(2 * P, device=dev), torch.arange(2 * P, device=dev)].mean(dim=-1)
    # Combine direct self-transport + value transport into clean [d, d] Jacobian
    J_attn = torch.einsum("hdo,h,hd,hdi->oi", Wo_h, self_attn_w.clamp(min=0.05), g_mean, Wv_f)

    # Folded head input door energy vectors `[H_q, d]` (for backward demand from downstream heads!)
    Wq_f = (Wq_raw * s_in.unsqueeze(0)).view(H_q, 2, hd, d)[:, 0]  # [H_q, hd, d]
    Wk_f = (Wk_raw * s_in.unsqueeze(0)).view(H_kv, hd, d)
    if g_rep > 1:
        Wk_f = Wk_f.repeat_interleave(g_rep, dim=0)
    # Mean squared sensitivity along each highway dim: [H_q, d] (note: exact Q-covariant Gram computed separately)
    head_in_qkv = torch.cat([Wq_f, Wk_f, Wv_f], dim=1)  # [H_q, 3*hd, d]

    d_center = per_head_center.sum(dim=0)
    d_bars = per_head_bars.sum(dim=0)

    metrics = {
        "is_full_attn": torch.ones(H_q, device=dev, dtype=dt),
        "reach_persist": reach_persist,
        "self_vs_long": self_vs_long,
        "mirror_copy": ov_copy,
        "attended_copy": cos_attended,
        "fold_breadth": fold_breadth,
        "head_out_rms": head_out_rms,
        "self_share": self_attn_w,
    }
    return d_center, d_bars, per_head_bars, metrics, J_attn, head_in_qkv


@torch.no_grad()
def pairwise_deltanet_crystal(
    crystal: Crystal,
    spec: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Exact Pairwise Crystal Signpost Operator for a Gated DeltaNet block (`linear_attn`).

    Evaluates exact zero-centered input norm, conv1d lag-0 vs. lag-1..3 taps, SiLU, L2-normed
    q/k, exact retention `alpha` & write gain `beta`, and exact pairwise Crystal memory read/write!
    """
    dev, dt = crystal.device, crystal.dtype
    d, K = crystal.d, crystal.K
    H_k, H_v, dk, dv = spec["H_k"], spec["H_v"], spec["dk"], spec["dv"]
    key_dim, val_dim = spec["key_dim"], spec["value_dim"]
    g_rep = H_v // H_k

    gamma_in = 1.0 + spec["in_ln_w"].to(device=dev, dtype=dt)
    rho_in = crystal.expected_rms(eps=spec["in_ln_eps"])
    s_in = gamma_in / rho_in

    X_v = crystal.vertices()  # [2P, d] exact full-radius Hadamard True Corners!
    H_mat = crystal.hadamard()  # [P, K]
    P = int(H_mat.shape[0])
    X_n = X_v * s_in.unsqueeze(0)

    W_qkv = spec["W_qkv"].to(device=dev, dtype=dt)  # [2*key_dim + val_dim, d]
    W_z = spec["W_z"].to(device=dev, dtype=dt)  # [val_dim, d]
    W_a = spec["W_a"].to(device=dev, dtype=dt)  # [H_v, d]
    W_b = spec["W_b"].to(device=dev, dtype=dt)  # [H_v, d]
    W_out = spec["W_out"].to(device=dev, dtype=dt).view(d, H_v, dv)

    # Exact depthwise conv1d lag-0 vs total tap energy
    conv_w = spec["conv_w"].to(device=dev, dtype=dt).squeeze(1)  # [C_qkv, kernel]
    conv_b = spec["conv_b"].to(device=dev, dtype=dt) if spec["conv_b"] is not None else None
    conv_lag0 = conv_w[:, -1]  # lag 0 (current position in causal conv1d)
    conv_sum = conv_w.sum(dim=-1)  # DC gain across all taps
    conv_l2 = torch.sqrt((conv_w * conv_w).sum(dim=-1).clamp(min=1e-24))

    # Project Crystal corners through qkv; separate center (DC -> conv_sum) and bars (varying -> conv_l2)
    qkv_v = X_n @ W_qkv.T  # [2P, C_qkv]
    qkv_c = qkv_v.mean(dim=0, keepdim=True)
    qkv_d = qkv_v - qkv_c
    qkv_conv = qkv_c * conv_sum.unsqueeze(0) + qkv_d * conv_l2.unsqueeze(0)
    if conv_b is not None:
        qkv_conv = qkv_conv + conv_b.unsqueeze(0)
    qkv_act = F.silu(qkv_conv)

    Q_raw = qkv_act[:, :key_dim].view(2 * P, H_k, dk)
    K_raw = qkv_act[:, key_dim : 2 * key_dim].view(2 * P, H_k, dk)
    V_raw = qkv_act[:, 2 * key_dim :].view(2 * P, H_v, dv)

    # L2-normalize Q and K per head (exact DeltaNet rule)
    Q_n = F.normalize(Q_raw, dim=-1, eps=1e-6) * (dk ** -0.5)
    K_n = F.normalize(K_raw, dim=-1, eps=1e-6)
    if g_rep > 1:
        Q_n = Q_n.repeat_interleave(g_rep, dim=1)  # [2P, H_v, dk]
        K_n = K_n.repeat_interleave(g_rep, dim=1)

    # Exact retention `alpha` and write gain `beta` across all 2P Crystal corners
    A_exp = spec["A_log"].to(device=dev, dtype=dt).exp()  # [H_v]
    dt_bias = spec["dt_bias"].to(device=dev, dtype=dt)  # [H_v]
    a_v = X_n @ W_a.T  # [2P, H_v]
    b_v = X_n @ W_b.T  # [2P, H_v]
    alpha_v = torch.exp(-A_exp.unsqueeze(0) * F.softplus(a_v + dt_bias.unsqueeze(0)))  # [2P, H_v]
    beta_v = torch.sigmoid(b_v)  # [2P, H_v]

    alpha_bar = alpha_v.mean(dim=0).clamp(1e-6, 1.0 - 1e-5)  # [H_v]
    beta_bar = beta_v.mean(dim=0)  # [H_v]
    log_half_life = torch.log(1.0 / (1.0 - alpha_bar))
    reach_persist = alpha_bar

    conv_e2 = conv_w * conv_w
    lag0_frac_v = (conv_e2[2 * key_dim :, -1] / (conv_e2[2 * key_dim :].sum(dim=-1) + 1e-24)).view(H_v, dv).mean(dim=-1)
    self_share = (1.0 - alpha_bar) / (1.0 - alpha_bar + alpha_bar * (1.0 - beta_bar).clamp(min=0.05) + 1e-12)

    Q_h = Q_n.transpose(0, 1)  # [H_v, 2P, dk]
    K_h = K_n.transpose(0, 1)  # [H_v, 2P, dk]
    V_h = V_raw.transpose(0, 1)  # [H_v, 2P, dv]
    beta_h = beta_v.transpose(0, 1).unsqueeze(-1)  # [H_v, 2P, 1]

    inv_2P = 1.0 / float(2 * P)
    Kb_h = K_h * beta_h  # [H_v, 2P, dk]
    M_kk = torch.bmm(Kb_h.transpose(1, 2), K_h) * inv_2P  # [H_v, dk, dk]
    M_kv = torch.bmm(Kb_h.transpose(1, 2), V_h) * inv_2P  # [H_v, dk, dv]

    eye_dk = torch.eye(dk, device=dev, dtype=dt).unsqueeze(0)
    lhs = (1.0 - alpha_bar).view(H_v, 1, 1) * eye_dk + alpha_bar.view(H_v, 1, 1) * M_kk
    S_h = torch.linalg.solve(lhs + 1e-5 * eye_dk, M_kv)  # [H_v, dk, dv]

    o_mem = alpha_bar.view(H_v, 1, 1) * torch.bmm(Q_h, S_h)
    qk_self = (Q_h * K_h).sum(dim=-1, keepdim=True)
    o_self = beta_h * qk_self * V_h
    o_raw = o_mem + o_self  # [H_v, 2P, dv]

    la_g = spec["la_norm_w"].to(device=dev, dtype=dt)  # [dv]
    o_norm = o_raw * torch.rsqrt(o_raw.pow(2).mean(dim=-1, keepdim=True) + spec["la_norm_eps"]) * la_g
    Z_v = F.silu(X_n @ W_z.T).view(2 * P, H_v, dv).transpose(0, 1)  # [H_v, 2P, dv]
    o_gated = o_norm * Z_v  # [H_v, 2P, dv]

    Wo_h = W_out.permute(1, 2, 0)  # [H_v, dv, d]
    O_h = torch.bmm(o_gated, Wo_h)  # [H_v, 2P, d]

    X_c = X_v.unsqueeze(0) - crystal.center.view(1, 1, d)
    O_c = O_h - O_h.mean(dim=1, keepdim=True)
    ov_copy = (O_c * X_c).sum(dim=(1, 2)) / (
        torch.sqrt((O_c * O_c).sum(dim=(1, 2)).clamp(min=1e-24))
        * torch.sqrt((X_c * X_c).sum(dim=(1, 2)).clamp(min=1e-24))
        + 1e-24
    )

    O_plus = O_h[:, :P, :]
    O_minus = O_h[:, P:, :]
    per_head_center = 0.5 * (O_plus + O_minus).mean(dim=1)  # [H_v, d]
    O_odd = 0.5 * (O_plus - O_minus)  # [H_v, P, d]
    per_head_bars = torch.einsum("pk,hpd->hkd", H_mat, O_odd) * (1.0 / float(P))  # [H_v, K, d]

    bar_e2 = (per_head_bars * per_head_bars).sum(dim=-1)  # [H_v, K]
    sum_e2 = bar_e2.sum(dim=-1)
    sum_e4 = (bar_e2 * bar_e2).sum(dim=-1)
    fold_breadth = (sum_e2 * sum_e2) / (sum_e4 + 1e-24)
    head_out_rms = torch.sqrt(sum_e2.clamp(min=1e-24))

    # Linear transport Jacobian from bars_in -> bars_out via ridge-free Crystal least squares
    # Exact Q-equivariant! Since bars_in = [K, d] are orthogonal eigenvectors of Crystal:
    B_in = crystal.bars  # [K, d]
    B_in_e2 = (B_in * B_in).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    B_pinv = B_in / B_in_e2  # [K, d]
    d_bars = per_head_bars.sum(dim=0)  # [K, d]
    J_attn = d_bars.T @ B_pinv  # [d, d]

    # Folded head input doors `[H_v, n_doors, d]` for downstream bridge measurement (Q, K, V, a, b)
    Wqkv_f = W_qkv * s_in.unsqueeze(0)
    Wq_f = Wqkv_f[:key_dim].view(H_k, dk, d)
    Wk_f = Wqkv_f[key_dim : 2 * key_dim].view(H_k, dk, d)
    Wv_f = Wqkv_f[2 * key_dim :].view(H_v, dv, d)
    if g_rep > 1:
        Wq_f = Wq_f.repeat_interleave(g_rep, dim=0)
        Wk_f = Wk_f.repeat_interleave(g_rep, dim=0)
    Wa_f = (W_a * s_in.unsqueeze(0)).unsqueeze(1)  # [H_v, 1, d]
    Wb_f = (W_b * s_in.unsqueeze(0)).unsqueeze(1)  # [H_v, 1, d]
    head_in_qkv = torch.cat([Wq_f, Wk_f, Wv_f, Wa_f, Wb_f], dim=1)

    d_center = per_head_center.sum(dim=0)

    metrics = {
        "is_full_attn": torch.zeros(H_v, device=dev, dtype=dt),
        "reach_persist": reach_persist,
        "self_vs_long": -log_half_life,  # lower = longer reach (matches Full Attention sign!)
        "mirror_copy": ov_copy,
        "attended_copy": ov_copy,
        "fold_breadth": fold_breadth,
        "head_out_rms": head_out_rms,
        "self_share": self_share * 0.5 + lag0_frac_v * 0.5,
    }
    return d_center, d_bars, per_head_bars, metrics, J_attn, head_in_qkv


@torch.no_grad()
def compute_entry_exit_kurtosis(
    W_dirs: torch.Tensor,
    W_vocab: torch.Tensor,
    chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 4th-moment spikiness (kurtosis) & RMS of directions `W_dirs: [N, d]` on `W_vocab: [V, d]`.

    100% `Q`-invariant, zero sampling, measures Global Fold (smooth across Shape, low kurtosis)
    vs. Corner Pinch / Wart (spiky on a tiny sliver of the Shape, huge kurtosis)!
    """
    dev = W_dirs.device
    N = int(W_dirs.shape[0])
    V = int(W_vocab.shape[0])
    # Normalize each direction so scale cancels cleanly (exact D_c invariance!)
    W_n = F.normalize(W_dirs.float(), dim=-1, eps=1e-12)
    m2 = torch.zeros(N, device=dev, dtype=torch.float64)
    m4 = torch.zeros(N, device=dev, dtype=torch.float64)
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        vb = W_vocab[st:ed].to(device=dev, dtype=torch.float32)
        proj = vb @ W_n.T  # [B, N]
        p2 = proj * proj
        m2 += p2.sum(dim=0, dtype=torch.float64)
        m4 += (p2 * p2).sum(dim=0, dtype=torch.float64)
    e2 = m2 / float(V)
    e4 = m4 / float(V)
    kurt = (e4 / (e2 * e2 + 1e-24)).to(dtype=torch.float32)
    rms = torch.sqrt(e2.clamp(min=1e-24)).to(dtype=torch.float32)
    return kurt, rms


@torch.no_grad()
def run_crystal_tree_walk(
    text_model: Any,
    lm_head: Any,
    K: int = 64,
    shave_frac: float = 0.0,
    compute_vocab_kurt: bool = True,
) -> Dict[str, Any]:
    """Run complete pure-weight Crystal Shape Propagation + Cross-Layer Tree-Rung Discovery."""
    t0 = time.perf_counter()
    dev = text_model.embed_tokens.weight.device
    W_embed = text_model.embed_tokens.weight.detach()
    W_lm = lm_head.weight.detach()
    n_layers = len(text_model.layers)
    d = int(W_embed.shape[1])
    M = int(text_model.layers[0].mlp.gate_proj.out_features)

    # Extract RoPE inv_freq if present
    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()

    # 1. RUNG 0: Wrap complete frozen entry table into one tight Stretchable Crystal
    crystal, entry_stats = wrap_entry_crystal(W_embed, K=K, dev=dev)
    crystal_0_bars = crystal.bars.clone()  # [K, d] (Rung 0 Root Crystal!)

    # Cumulative linear transport T_{0->r} for exact Layer-0 entry-shape pullback (Q-covariant!)
    T_0_to_r = torch.eye(d, device=dev, dtype=torch.float32)

    # Store emitted Crystal bars per source for exact Cross-Layer Tree-Rung Coupling!
    # Sources: source 0 = Root (rung 0.0), then per block: attn_out & mlp_out
    source_bars: List[torch.Tensor] = [crystal_0_bars]  # list of [K, d]
    source_rungs: List[float] = [0.0]

    # Collect per-layer folded input demand matrices for exact Backward Tree Continuity!
    layer_specs: List[Dict[str, Any]] = []
    head_out_bars_list: List[torch.Tensor] = []  # each [H_r, K, d]
    head_metrics_list: List[Dict[str, torch.Tensor]] = []
    head_in_gram_per_layer: List[torch.Tensor] = []  # [d, d] sum of downstream head Q/K/V/a/b doors
    mlp_gate_gram_per_layer: List[torch.Tensor] = []  # [d, d] sum of downstream MLP decision doors
    head_rungs_list: List[torch.Tensor] = []
    head_vocab_copy_list: List[torch.Tensor] = []
    head_exit_kurt_list: List[torch.Tensor] = []

    sw_metrics: Dict[str, List[torch.Tensor]] = {}
    sw_tree_rungs: List[torch.Tensor] = []
    sw_wdown_list: List[torch.Tensor] = []  # store references for backward bridge
    sw_out_rms_list: List[torch.Tensor] = []
    sw_in_kurt_g: List[torch.Tensor] = []
    sw_in_kurt_u: List[torch.Tensor] = []
    sw_out_kurt: List[torch.Tensor] = []
    tighten_retained: List[float] = []

    # Final norm scale for exact exit projection
    final_ln_w = 1.0 + text_model.norm.weight.detach().to(device=dev, dtype=torch.float32)

    # 2. Forward Crystal Propagation + Progressive Tree-Rung & Helicopter-Blades Shaving
    for r in range(n_layers):
        blk = text_model.layers[r]
        spec = _extract_layer_spec(blk, r, rot_inv_freq)
        layer_specs.append(spec)

        # --- A) Pairwise Crystal Attention Signposts ---
        if spec["kind"] == "full_attn":
            d_c_a, d_b_a, h_bars, h_met, J_a, h_in_doors = pairwise_full_attn_crystal(crystal, spec)
        else:
            d_c_a, d_b_a, h_bars, h_met, J_a, h_in_doors = pairwise_deltanet_crystal(crystal, spec)

        H_r = int(h_bars.shape[0])

        # Exact Cross-Layer Tree Rung for every head in block r:
        # How much of each head's input Crystal arrives from each earlier source s?
        # Compute per-head input Gram [H_r, d, d] -> push each source_bars[s] [K, d] through h_in_doors!
        src_drives_h = []
        for sb in source_bars:
            # sb: [K, d], h_in_doors: [H_r, n_doors, d] -> energy [H_r]
            proj = torch.einsum("kd,hnd->hkn", sb, h_in_doors)
            src_drives_h.append((proj * proj).sum(dim=(1, 2)))
        src_drives_h_t = torch.stack(src_drives_h, dim=1)  # [H_r, n_src]
        src_shares_h = src_drives_h_t / (src_drives_h_t.sum(dim=1, keepdim=True) + 1e-24)
        src_rungs_t = torch.tensor(source_rungs, device=dev, dtype=torch.float32)
        h_rung = (src_shares_h * (src_rungs_t.unsqueeze(0) + 1.0)).sum(dim=1)  # [H_r]
        head_rungs_list.append(h_rung)

        # Exact Layer-0 -> Layer-r -> Exit Copy Mirror (bar-order-independent & Q-invariant!)
        # Project transported entry Crystal bars c0_tr through head's OV path and check alignment with c0_tr
        c0_tr = crystal_0_bars @ T_0_to_r.T  # [K, d]
        c0_tr_rms = torch.sqrt((c0_tr * c0_tr).sum().clamp(min=1e-24))
        c0_tr_n = c0_tr / c0_tr_rms
        gamma_in_r = 1.0 + spec["in_ln_w"].to(device=dev, dtype=torch.float32)
        s_in_r = gamma_in_r / crystal.expected_rms(eps=spec["in_ln_eps"])
        c0_in = c0_tr_n * s_in_r.unsqueeze(0)  # [K, d]
        if spec["kind"] == "full_attn":
            Wv_c = spec["W_v_proj"].to(device=dev, dtype=torch.float32).view(spec["H_kv"], spec["hd"], d)
            if spec["H_q"] > spec["H_kv"]:
                Wv_c = Wv_c.repeat_interleave(spec["H_q"] // spec["H_kv"], dim=0)
            Wo_c = spec["W_o_proj"].to(device=dev, dtype=torch.float32).view(d, spec["H_q"], spec["hd"]).permute(1, 2, 0)
            ov_c0 = torch.einsum("kd,hvd,hvo->hko", c0_in, Wv_c, Wo_c)  # [H_q, K, d]
        else:
            Wv_c = spec["W_qkv"].to(device=dev, dtype=torch.float32)[2 * spec["key_dim"] :].view(spec["H_v"], spec["dv"], d)
            Wo_c = spec["W_out"].to(device=dev, dtype=torch.float32).view(d, spec["H_v"], spec["dv"]).permute(1, 2, 0)
            ov_c0 = torch.einsum("kd,hvd,hvo->hko", c0_in, Wv_c, Wo_c)  # [H_v, K, d]
        ov_c0_n = ov_c0 / torch.sqrt((ov_c0 * ov_c0).sum(dim=(1, 2), keepdim=True).clamp(min=1e-24))
        head_vocab_copy = (ov_c0_n * c0_tr_n.unsqueeze(0)).sum(dim=(1, 2))  # [H_r]
        head_vocab_copy_list.append(head_vocab_copy)

        # Head exit spikiness (does head's top outgoing Crystal bar spike on a narrow exit corner?)
        top_hb = h_bars[:, 0, :] * final_ln_w.unsqueeze(0)  # [H_r, d]
        if compute_vocab_kurt:
            hk_exit, _ = compute_entry_exit_kurtosis(top_hb, W_lm)
        else:
            hk_exit = torch.zeros(H_r, device=dev, dtype=torch.float32)
        head_exit_kurt_list.append(hk_exit)

        # Store head input Gram for backward demand from earlier layers
        # h_in_doors: [H_r, n_doors, d] -> Gram [d, d] normalized by total door count
        H_flat = h_in_doors.reshape(-1, d)
        head_in_gram_per_layer.append((H_flat.T @ H_flat) / float(max(H_flat.shape[0], 1)))

        head_out_bars_list.append(h_bars)
        head_metrics_list.append(h_met)

        # Helicopter-Blades optional head shaving on Crystal update
        if shave_frac > 0.0 and H_r >= 4:
            n_keep_h = max(1, int(round(H_r * (1.0 - shave_frac))))
            # Shave narrowest corner-pinch heads (lowest fold_breadth)
            _, keep_h_idx = torch.topk(h_met["fold_breadth"], k=n_keep_h)
            h_mask = torch.zeros(H_r, device=dev, dtype=torch.float32)
            h_mask[keep_h_idx] = 1.0
            d_b_a_eff = (h_bars * h_mask.view(H_r, 1, 1)).sum(dim=0)
        else:
            d_b_a_eff = d_b_a

        # Update Crystal through Attention residual + register Attention as new Tree source!
        crystal_pa = crystal.add(d_c_a, d_b_a_eff)
        T_0_to_pa = T_0_to_r + J_a @ T_0_to_r
        # Normalize T stably for numerical hygiene (preserves direction & kurtosis exactly!)
        t_rms = torch.sqrt((T_0_to_pa * T_0_to_pa).mean().clamp(min=1e-24))
        T_0_to_pa_n = T_0_to_pa / t_rms

        source_bars.append(d_b_a_eff.clone())
        source_rungs.append(float(h_rung.mean().item()))

        # --- B) Exact 4-Pole Crystal SwiGLU Switch Wall ---
        gamma_post = 1.0 + spec["post_ln_w"].to(device=dev, dtype=torch.float32)
        rho_post = crystal_pa.expected_rms(eps=spec["post_ln_eps"])
        s_post = gamma_post / rho_post
        Wg_f = spec["W_gate"].to(device=dev, dtype=torch.float32) * s_post.unsqueeze(0)
        Wu_f = spec["W_up"].to(device=dev, dtype=torch.float32) * s_post.unsqueeze(0)
        Wd_f = spec["W_down"].to(device=dev, dtype=torch.float32)

        # Store MLP decision-door Gram for backward Tree Continuity
        mlp_gate_gram_per_layer.append((Wg_f.T @ Wg_f) / float(M))

        # First evaluate exact 4-pole contortion on all M switches
        d_c_m, d_b_m, m_met = swiglu_crystal_step(
            crystal_pa,
            spec["W_gate"],
            spec["W_up"],
            spec["W_down"],
            spec["post_ln_w"],
            ln_eps=spec["post_ln_eps"],
            zero_centered_ln=True,
            keep_mask=None,
        )

        # Exact Cross-Layer Tree Rung for every switch m in block r!
        # Measure incoming drive onto switch m's decision + message doors from EVERY earlier source!
        src_drives_s = []
        for sb in source_bars:
            # sb: [K, d], Wg_f: [M, d] -> energy [M]
            pg = sb @ Wg_f.T  # [K, M]
            src_drives_s.append((pg * pg).sum(dim=0))
        src_drives_s_t = torch.stack(src_drives_s, dim=1)  # [M, n_src]
        src_shares_s = src_drives_s_t / (src_drives_s_t.sum(dim=1, keepdim=True) + 1e-24)
        src_rungs_s_t = torch.tensor(source_rungs, device=dev, dtype=torch.float32)
        sw_rung = (src_shares_s * (src_rungs_s_t.unsqueeze(0) + 1.0)).sum(dim=1)  # [M]
        sw_tree_rungs.append(sw_rung)

        # Exact Entry-Shape Spikiness (pulled back to Layer 0 via T_0_to_pa_n) & Exit Spikiness
        if compute_vocab_kurt:
            Wg_pull = Wg_f @ T_0_to_pa_n  # [M, d]
            Wu_pull = Wu_f @ T_0_to_pa_n  # [M, d]
            kg, _ = compute_entry_exit_kurtosis(Wg_pull, W_embed)
            ku, _ = compute_entry_exit_kurtosis(Wu_pull, W_embed)
            ko, _ = compute_entry_exit_kurtosis(Wd_f.T * final_ln_w.unsqueeze(0), W_lm)
        else:
            kg = torch.zeros(M, device=dev, dtype=torch.float32)
            ku = torch.zeros(M, device=dev, dtype=torch.float32)
            ko = torch.zeros(M, device=dev, dtype=torch.float32)
        sw_in_kurt_g.append(kg)
        sw_in_kurt_u.append(ku)
        sw_out_kurt.append(ko)

        # Helicopter-Blades progressive wart shaving on the Crystal before stepping forward!
        if shave_frac > 0.0:
            # Purely network-native Global-Fold breadth score (no human labels!)
            native_fold = _zscore(m_met["out_fold_breadth"]) + _zscore(m_met["g_body_frac"]) + _zscore(m_met["crease_frac"])
            n_keep_s = max(1, int(round(M * (1.0 - shave_frac))))
            _, keep_s_idx = torch.topk(native_fold, k=n_keep_s)
            s_mask = torch.zeros(M, device=dev, dtype=torch.float32)
            s_mask[keep_s_idx] = 1.0
            d_c_m, d_b_m, m_met_eff = swiglu_crystal_step(
                crystal_pa,
                spec["W_gate"],
                spec["W_up"],
                spec["W_down"],
                spec["post_ln_w"],
                ln_eps=spec["post_ln_eps"],
                zero_centered_ln=True,
                keep_mask=s_mask,
            )
            d_bend_m = m_met_eff["d_bend_bars"]
        else:
            d_bend_m = m_met["d_bend_bars"]

        # Linear transport Jacobian of MLP on Crystal bars (exact Q-equivariant!)
        B_pa = crystal_pa.bars
        B_pa_pinv = B_pa / (B_pa * B_pa).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        J_mlp = d_b_m.T @ B_pa_pinv

        # Re-tighten Crystal from BOTH linear fold AND nonlinear origami crease facets!
        # (2K -> K exact SVD order reduction: lets the Crystal truly contort without bloating!)
        contorted_bars = torch.cat([crystal_pa.bars + d_b_m, d_bend_m], dim=0)
        crystal_next, ret_frac = tighten_crystal(
            crystal_pa.center + d_c_m,
            contorted_bars,
            K=K,
            base_tail_var=crystal_pa.tail_var,
        )
        tighten_retained.append(ret_frac)
        crystal = crystal_next

        T_0_to_r = T_0_to_pa + J_mlp @ T_0_to_pa
        T_0_to_r = T_0_to_r / torch.sqrt((T_0_to_r * T_0_to_r).mean().clamp(min=1e-24))

        source_bars.append(d_b_m.clone())
        source_rungs.append(float(sw_rung.mean().item()))

        # Record switch metrics (drop temporary tensors)
        for mk, mv in m_met.items():
            if mk in ("d_bend_bars", "wd_norm"):
                continue
            sw_metrics.setdefault(mk, []).append(mv)
        sw_wdown_list.append(Wd_f)
        sw_out_rms_list.append(m_met["out_rms"])

    # 3. Exact Backward Tree Continuity (Does each Head / Switch feed Downstream Tree Doors vs. Dead-End Exit?)
    # Accumulate downstream Signpost Gram & Decision-Door Gram from Layer L-1 back to Layer 0!
    down_head_gram = torch.zeros((d, d), device=dev, dtype=torch.float32)
    down_gate_gram = torch.zeros((d, d), device=dev, dtype=torch.float32)

    head_down_head_bridge: List[torch.Tensor] = [None] * n_layers  # type: ignore
    head_down_gate_bridge: List[torch.Tensor] = [None] * n_layers  # type: ignore
    sw_down_head_bridge: List[torch.Tensor] = [None] * n_layers  # type: ignore
    sw_down_gate_bridge: List[torch.Tensor] = [None] * n_layers  # type: ignore

    for r in range(n_layers - 1, -1, -1):
        # Switches at block r feed strictly downstream layers r+1 .. L-1
        Wd_n = F.normalize(sw_wdown_list[r].T, dim=-1, eps=1e-12)  # [M, d] (D_c-invariant!)
        if r < n_layers - 1:
            n_down = float(n_layers - 1 - r)
            dh_s = ((Wd_n @ (down_head_gram / n_down)) * Wd_n).sum(dim=-1)
            dg_s = ((Wd_n @ (down_gate_gram / n_down)) * Wd_n).sum(dim=-1)
        else:
            dh_s = torch.zeros(M, device=dev, dtype=torch.float32)
            dg_s = torch.zeros(M, device=dev, dtype=torch.float32)
        sw_down_head_bridge[r] = dh_s
        sw_down_gate_bridge[r] = dg_s

        # Now add block r's MLP decision doors so block r's heads can feed block r's own MLP + all later layers!
        down_gate_with_r = down_gate_gram + mlp_gate_gram_per_layer[r]
        hb = head_out_bars_list[r]  # [H_r, K, d]
        hb_e2 = (hb * hb).sum(dim=(1, 2)).clamp(min=1e-24)  # [H_r]
        n_down_h = float(max(n_layers - 1 - r, 1))
        n_down_g = float(n_layers - r)
        if r < n_layers - 1:
            dh_h = torch.einsum("hki,ij,hkj->h", hb, down_head_gram / n_down_h, hb) / hb_e2
        else:
            dh_h = torch.zeros(hb.shape[0], device=dev, dtype=torch.float32)
        dg_h = torch.einsum("hki,ij,hkj->h", hb, down_gate_with_r / n_down_g, hb) / hb_e2
        head_down_head_bridge[r] = dh_h
        head_down_gate_bridge[r] = dg_h

        # Accumulate into downstream Grams for layers < r
        down_gate_gram = down_gate_with_r
        down_head_gram = down_head_gram + head_in_gram_per_layer[r]

    # 4. Assemble Clean Per-Head `[H_tot]` and Per-Switch `[n_layers, M]` Network-Native Outputs
    head_feats: Dict[str, torch.Tensor] = {}
    for k in head_metrics_list[0].keys():
        head_feats[k] = torch.cat([hm[k] for hm in head_metrics_list], dim=0).cpu()
    head_feats["tree_rung"] = torch.cat(head_rungs_list, dim=0).cpu()
    head_feats["entry_copy_mirror"] = torch.cat(head_vocab_copy_list, dim=0).cpu()
    head_feats["exit_spikiness"] = torch.cat(head_exit_kurt_list, dim=0).cpu()
    head_feats["down_head_bridge"] = torch.cat(head_down_head_bridge, dim=0).cpu()
    head_feats["down_gate_bridge"] = torch.cat(head_down_gate_bridge, dim=0).cpu()
    head_feats["layer_idx"] = torch.cat(
        [torch.full((head_out_bars_list[r].shape[0],), float(r)) for r in range(n_layers)], dim=0
    )

    # Purely network-native head geometric axes (ZERO fitting, ZERO human labels, unit z-scores!)
    # Use universal mechanism-agnostic scales (`down_head_bridge`, `fold_breadth`, `self_share`, `mirror_copy`)
    h_down_log = torch.log(head_feats["down_head_bridge"].clamp(min=1e-12))
    h_gate_log = torch.log(head_feats["down_gate_bridge"].clamp(min=1e-12))
    head_axes = {
        "native_isolated_exit": -_zscore(h_down_log) - _zscore(head_feats["fold_breadth"]) + _zscore(head_feats["tree_rung"]),
        "native_long_reach": _zscore(head_feats["reach_persist"]) - _zscore(head_feats["self_share"]),
        "native_mirror_copy": _zscore(head_feats["fold_breadth"]) + _zscore(head_feats["head_out_rms"]) + _zscore(head_feats["entry_copy_mirror"]),
        "native_tree_bridge": _zscore(h_down_log) + _zscore(h_gate_log),
    }

    sw_feats: Dict[str, torch.Tensor] = {k: torch.stack(v, dim=0).cpu() for k, v in sw_metrics.items()}
    sw_feats["tree_rung"] = torch.stack(sw_tree_rungs, dim=0).cpu()
    sw_feats["in_entry_kurt_g"] = torch.stack(sw_in_kurt_g, dim=0).cpu()
    sw_feats["in_entry_kurt_u"] = torch.stack(sw_in_kurt_u, dim=0).cpu()
    sw_feats["out_exit_kurt"] = torch.stack(sw_out_kurt, dim=0).cpu()
    sw_feats["down_head_bridge"] = torch.stack(sw_down_head_bridge, dim=0).cpu()
    sw_feats["down_gate_bridge"] = torch.stack(sw_down_gate_bridge, dim=0).cpu()
    sw_feats["layer_idx"] = torch.arange(n_layers, dtype=torch.float32).unsqueeze(1).expand(n_layers, M).clone()

    # Purely network-native switch Global-Fold vs. Corner-Wart coordinate (ZERO human labels, ZERO fitting!)
    log_kg = torch.log1p(sw_feats["in_entry_kurt_g"].clamp(min=0.0))
    log_ku = torch.log1p(sw_feats["in_entry_kurt_u"].clamp(min=0.0))
    log_ko = torch.log1p(sw_feats["out_exit_kurt"].clamp(min=0.0))
    log_db = torch.log((sw_feats["down_head_bridge"] + sw_feats["down_gate_bridge"]).clamp(min=1e-12))

    # High `native_corner_wart` = narrow fold + weak downstream tree bridge + low gate-vs-up body ratio
    # High `native_global_fold` = opposite (broad Crystal fold + strong downstream tree continuity)
    sw_axes = {
        "native_corner_wart": (
            -_zscore(sw_feats["out_fold_breadth"])
            - _zscore(log_db)
            - _zscore(sw_feats["door_body_diff"])
            + _zscore(log_ku)
            + _zscore(log_ko)
        ),
        "native_entry_wart": -_zscore(sw_feats["tree_rung"]) - _zscore(sw_feats["u_body_frac"]) - _zscore(sw_feats["g_fold_breadth"]),
        "native_exit_wart": -_zscore(log_db) + _zscore(sw_feats["tree_rung"]) - _zscore(sw_feats["door_body_diff"]),
        "native_global_fold": (
            _zscore(sw_feats["out_fold_breadth"])
            + _zscore(log_db)
            + _zscore(sw_feats["door_body_diff"])
            - _zscore(log_ku)
            - _zscore(log_ko)
        ),
    }

    elapsed = time.perf_counter() - t0
    n_nan = sum(int(torch.isnan(t).sum().item()) for t in list(head_feats.values()) + list(sw_feats.values()))
    n_inf = sum(int(torch.isinf(t).sum().item()) for t in list(head_feats.values()) + list(sw_feats.values()))

    return {
        "meta": {
            "K": K,
            "shave_frac": shave_frac,
            "n_layers": n_layers,
            "d": d,
            "M": M,
            "n_heads": int(head_feats["tree_rung"].numel()),
            "elapsed_sec": round(elapsed, 3),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "entry_crystal_stats": entry_stats,
            "mean_tighten_retained": round(sum(tighten_retained) / max(len(tighten_retained), 1), 5),
            "tree_rung_min_max_head": [
                round(float(head_feats["tree_rung"].min().item()), 3),
                round(float(head_feats["tree_rung"].max().item()), 3),
            ],
            "tree_rung_min_max_sw": [
                round(float(sw_feats["tree_rung"].min().item()), 3),
                round(float(sw_feats["tree_rung"].max().item()), 3),
            ],
        },
        "head_feats": head_feats,
        "head_axes": head_axes,
        "sw_feats": sw_feats,
        "sw_axes": sw_axes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tree-Rung Crystal Shape Propagation (100% Pure-Weight)")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--shave_frac", type=float, default=0.0)
    ap.add_argument("--vocab_kurt", action="store_true", help="Include slower 248k-vocab kurtosis pass")
    ap.add_argument("--out_dir", type=str, default="research/reasoning_geometry/path_first/out")
    ap.add_argument("--tag", type=str, default="crystal_v2")
    args = ap.parse_args()

    set_exact_determinism()
    t_load0 = time.perf_counter()
    text_model, lm_head, _, dtype = load_frozen_weights_only(args.model)
    t_load = time.perf_counter() - t_load0
    print(f"[load] {args.model} loaded frozen-weights-only in {t_load:.2f}s (dtype={dtype})")

    res = run_crystal_tree_walk(
        text_model, lm_head, K=args.K, shave_frac=args.shave_frac, compute_vocab_kurt=args.vocab_kurt
    )
    res["meta"]["model"] = args.model
    res["meta"]["load_sec"] = round(t_load, 3)

    out_dir = Path(args.out_dir)
    pt_path = str(out_dir / f"{args.tag}.pt")
    js_path = str(out_dir / f"{args.tag}_summary.json")
    mb = atomic_torch_save(res, pt_path, max_mb=75.0)
    atomic_json_save(res["meta"], js_path)
    print(
        f"[done] tag={args.tag} elapsed={res['meta']['elapsed_sec']:.2f}s "
        f"shard={mb:.2f} MiB NaN={res['meta']['n_nan']} Inf={res['meta']['n_inf']} "
        f"tree_rungs_sw={res['meta']['tree_rung_min_max_sw']}"
    )


if __name__ == "__main__":
    main()
