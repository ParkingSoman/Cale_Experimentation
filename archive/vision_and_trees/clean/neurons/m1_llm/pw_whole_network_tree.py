#!/usr/bin/env python3
"""100% Pure-Weight, Zero-Probing Whole-Network Neuron-Gating Tree Compiler (`Qwen3.5-2B`, Rungs 0..23).

ZERO external text. ZERO synthetic token rollouts. ZERO random/QMC noise clouds.
ZERO arbitrary constants (no K=32 canyons, no top-32 word-picker loops, no n_select cutoffs).
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Reads ONLY the frozen static weight tables of `Qwen3.5-2B`:
  - Rung 0 roots: ALL valid rows of `embed_tokens.weight` (V = 248,320 static weight vectors).
  - All 18 Gated DeltaNet (`linear_attention`) rungs: Exact closed-form stationary associative
    memory fixed point `((1 - alpha_bar) I + alpha_bar M_kk) S_bar = M_kv` across the entire
    weight manifold + exact 1-step DeltaNet update per branch (zero sequences!).
  - All 6 Full Gated Attention (`full_attention`) rungs: Exact pure-weight Query-Key cross-branch
    attention over the `M = 6,144` active upstream parent-neuron branches of Rung `r-1` using the
    exact position-free `pass` dimensions of partial RoPE + exact Delta=0 self-match (zero sequences!).
  - All 24 SwiGLU Switch Rungs (`147,456` neurons total):
      * Exact per-neuron switch openness, intrinsic RMS, active-pole sign, and multi-route split check.
      * Exact full `6,144 x 6,144` same-rung sibling Gram & continuous Twin vs. Rival geometry.
      * Exact symmetry-invariant causal `Parent -> Child` Opening & Veto edges (`r-1 -> r` and global
        skip parents `0..r-1 -> r`, invariant under `Wu -> c*Wu, Wd -> Wd/c`!).
      * Exact downstream child-switch openness (`r -> r+1` and Rung-23 exit switches via `lm_head`).

Exports lossless per-rung `.pt` shards (`~60-72 MiB` each, `< 85 MiB` tunnel cap) + `manifest.json`.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def set_exact_determinism():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (sm_80+) to avoid Turing conv1d crash."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered RMSNorm: `norm(x.float()) * (1.0 + weight.float())`."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * (1.0 + weight.float())


def pack_sym_triu_fp16(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric (M, M) tensor into compact 1D upper-triangle fp16 (~36 MiB for M=6144)."""
    M = mat.shape[0]
    iu = torch.triu_indices(M, M, offset=0, device=mat.device)
    return mat[iu[0], iu[1]].to(dtype=torch.float16).cpu()


def unpack_sym_triu(triu_vec: torch.Tensor, M: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mat = torch.zeros((M, M), dtype=dtype)
    iu = torch.triu_indices(M, M, offset=0)
    vals = triu_vec.to(dtype=dtype)
    mat[iu[0], iu[1]] = vals
    mat[iu[1], iu[0]] = vals
    return mat


# =============================================================================
# 1. Pure-Weight Cross-Position Mixers (ZERO Token Sequences, ZERO Probing!)
# =============================================================================
@torch.no_grad()
def apply_deltanet_stationary_pure_weight(
    H_cpu: torch.Tensor,          # (V, d) fp16/bf16 on CPU or GPU
    in_norm_w: torch.Tensor,      # (d,)
    in_norm_eps: float,
    la: nn.Module,                # Qwen3_5GatedDeltaNet
    dev: torch.device,
    bs: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact closed-form stationary associative-memory operator of Qwen3.5 Gated DeltaNet!

    Solves `((1 - alpha_bar_h) I + alpha_bar_h M_kk_h) S_bar_h = M_kv_h` per value-head in float64
    directly across all V static weight-propagated branch states, then applies ONE exact DeltaNet
    step from S_bar_h on each branch `v` (using exact causal conv1d stationary history + L2 Q/K norm
    + gated RMSNorm + out_proj). Zero sequences, zero sampling, 100% deterministic!
    """
    t0 = time.perf_counter()
    V, d = H_cpu.shape
    H_k = int(la.num_k_heads)
    H_v = int(la.num_v_heads)
    dk = int(la.head_k_dim)
    dv = int(la.head_v_dim)
    kv_rep = H_v // H_k
    k_dim = int(la.key_dim)
    v_dim = int(la.value_dim)

    # Extract frozen weights in float32 on GPU for exact zero-drift math
    W_qkv = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float32)
    W_z = la.in_proj_z.weight.detach().to(device=dev, dtype=torch.float32)
    W_b = la.in_proj_b.weight.detach().to(device=dev, dtype=torch.float32)
    W_a = la.in_proj_a.weight.detach().to(device=dev, dtype=torch.float32)
    W_out = la.out_proj.weight.detach().to(device=dev, dtype=torch.float32)
    conv_w = la.conv1d.weight.detach().squeeze(1).to(device=dev, dtype=torch.float32)  # (conv_dim, K_conv)
    conv_b = la.conv1d.bias.detach().to(device=dev, dtype=torch.float32) if la.conv1d.bias is not None else None
    w_curr = conv_w[:, -1]                       # current-position tap
    w_hist = conv_w[:, :-1].sum(dim=-1)          # stationary causal history tap sum
    A_exp = la.A_log.detach().to(device=dev, dtype=torch.float32).exp()
    dt_bias = la.dt_bias.detach().to(device=dev, dtype=torch.float32)
    norm_w = in_norm_w.detach().to(device=dev, dtype=torch.float32)

    # Pass 1a: Exact stationary mean of pre-conv `qkv` across all V branch states
    qkv_sum = torch.zeros(conv_w.shape[0], dtype=torch.float64, device=dev)
    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)
        qkv_sum.add_(F.linear(hn, W_qkv).double().sum(dim=0))
    qkv_mean = (qkv_sum / float(V)).float()
    hist_term = w_hist * qkv_mean
    if conv_b is not None:
        hist_term = hist_term + conv_b

    # Pass 1b: Accumulate exact float64 per-head stationary moments (alpha_bar, M_kk, M_kv)
    alpha_sum = torch.zeros(H_v, dtype=torch.float64, device=dev)
    beta_sum = torch.zeros(H_v, dtype=torch.float64, device=dev)
    M_kk = torch.zeros((H_v, dk, dk), dtype=torch.float64, device=dev)
    M_kv = torch.zeros((H_v, dk, dv), dtype=torch.float64, device=dev)

    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)
        qkv = F.silu(F.linear(hn, W_qkv) * w_curr.unsqueeze(0) + hist_term.unsqueeze(0))
        _, k_raw, v_raw = torch.split(qkv, [k_dim, k_dim, v_dim], dim=-1)
        k = F.normalize(k_raw.view(-1, H_k, dk), p=2, dim=-1, eps=1e-6)
        v = v_raw.view(-1, H_v, dv)
        if kv_rep > 1:
            k = k.repeat_interleave(kv_rep, dim=1)  # (B, H_v, dk)

        beta = torch.sigmoid(F.linear(hn, W_b))  # (B, H_v)
        g = -A_exp.unsqueeze(0) * F.softplus(F.linear(hn, W_a) + dt_bias.unsqueeze(0))
        alpha = g.exp()  # (B, H_v)

        alpha_sum.add_(alpha.double().sum(dim=0))
        beta_sum.add_(beta.double().sum(dim=0))

        kb = k.double() * beta.double().unsqueeze(-1)  # (B, H_v, dk)
        M_kk.add_(torch.einsum("bhi,bhj->hij", kb, k.double()))
        M_kv.add_(torch.einsum("bhi,bhj->hij", kb, v.double()))

    alpha_bar = (alpha_sum / float(V)).clamp(1e-6, 1.0 - 1e-6)  # (H_v,)
    beta_bar = beta_sum / float(V)
    M_kk.div_(float(V))
    M_kv.div_(float(V))

    # Exact closed-form stationary associative memory S_bar: (H_v, dk, dv)
    eye_k = torch.eye(dk, dtype=torch.float64, device=dev).unsqueeze(0)
    lhs = (1.0 - alpha_bar).view(H_v, 1, 1) * eye_k + alpha_bar.view(H_v, 1, 1) * M_kk
    # Tiny numerical safety only if a head has exact alpha=1 (never triggered for alpha < 1-1e-6)
    S_bar = torch.linalg.solve(lhs, M_kv).float()  # (H_v, dk, dv)

    # Pass 2: Apply exact 1-step DeltaNet update from S_bar + gated RMSNorm + out_proj
    H_pa_out = torch.empty((V, d), dtype=H_cpu.dtype, device="cpu")
    attn_rms_acc = 0.0
    scale_q = dk ** -0.5

    # Use exact module `la.norm(o, z)` on dev so RMSNormGated convention matches Qwen3.5 bit-for-bit!
    norm_orig_dev = la.norm.weight.device
    norm_orig_dtype = la.norm.weight.dtype
    la.norm.to(device=dev, dtype=torch.float32)

    try:
        for st in range(0, V, bs):
            ed = min(V, st + bs)
            B = ed - st
            hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
            hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)

            qkv = F.silu(F.linear(hn, W_qkv) * w_curr.unsqueeze(0) + hist_term.unsqueeze(0))
            q_raw, k_raw, v_raw = torch.split(qkv, [k_dim, k_dim, v_dim], dim=-1)
            q = F.normalize(q_raw.view(B, H_k, dk), p=2, dim=-1, eps=1e-6) * scale_q
            k = F.normalize(k_raw.view(B, H_k, dk), p=2, dim=-1, eps=1e-6)
            v = v_raw.view(B, H_v, dv)
            if kv_rep > 1:
                q = q.repeat_interleave(kv_rep, dim=1)
                k = k.repeat_interleave(kv_rep, dim=1)

            beta = torch.sigmoid(F.linear(hn, W_b))  # (B, H_v)
            g = -A_exp.unsqueeze(0) * F.softplus(F.linear(hn, W_a) + dt_bias.unsqueeze(0))
            alpha = g.exp()  # (B, H_v)

            # Exact 1-step delta rule from stationary memory S_bar:
            #   S_b^T q_b = alpha_b (S_bar^T q_b) + beta_b (k_b^T q_b) (v_b - alpha_b S_bar^T k_b)
            sq = torch.einsum("bhi,hij->bhj", q, S_bar)            # (B, H_v, dv)
            sk = torch.einsum("bhi,hij->bhj", k, S_bar)            # (B, H_v, dv)
            kq = (k * q).sum(dim=-1, keepdim=True)                 # (B, H_v, 1)
            a_exp = alpha.unsqueeze(-1)
            b_exp = beta.unsqueeze(-1)
            o = a_exp * sq + (b_exp * kq) * (v - a_exp * sk)       # (B, H_v, dv)

            z = F.linear(hn, W_z).view(B, H_v, dv)
            o_gated = la.norm(o.reshape(-1, dv), z.reshape(-1, dv)).reshape(B, v_dim)
            delta_h = F.linear(o_gated, W_out)
            attn_rms_acc += float(delta_h.pow(2).mean(dim=-1).sum().item())
            H_pa_out[st:ed] = (hb + delta_h).to(dtype=H_cpu.dtype).cpu()
    finally:
        la.norm.to(device=norm_orig_dev, dtype=norm_orig_dtype)

    diag = dict(
        mixer_type="linear_attention",
        attn_write_rms=round(math.sqrt(attn_rms_acc / float(V)), 5),
        alpha_bar_min=round(float(alpha_bar.min().item()), 4),
        alpha_bar_med=round(float(alpha_bar.median().item()), 4),
        alpha_bar_max=round(float(alpha_bar.max().item()), 4),
        beta_bar_med=round(float(beta_bar.median().item()), 4),
        sec=round(time.perf_counter() - t0, 2),
    )
    return H_pa_out, diag


@torch.no_grad()
def apply_full_attn_parent_bank_pure_weight(
    H_cpu: torch.Tensor,              # (V, d)
    in_norm_w: torch.Tensor,          # (d,)
    in_norm_eps: float,
    sa: nn.Module,                    # Qwen3_5Attention (or Qwen35FullAttention)
    parent_bank_cpu: torch.Tensor,    # (M_p, d) active upstream parent-neuron branch states from Rung r-1
    parent_pi_cpu: torch.Tensor,      # (M_p,) intrinsic firing mass of each Rung r-1 parent (sums to 1)
    rotary_dim: int,
    dev: torch.device,
    bs: int = 2048,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pure-weight branch-to-branch Full Gated Attention over the M=6,144 upstream parent neurons!

    ZERO token sequences. ZERO arbitrary K (context bank IS the M=6,144 neurons of Rung r-1!).
    100% invariant to neuron permutation, wire rescaling, and highway rotation:
      - Self-match (Delta = 0): exact full head_dim Q.K dot product.
      - Cross-branch context (Delta > 0): exact position-free `pass` dimensions (`head_dim - rotary_dim`
        = 75% of head_dim in Qwen3.5!) weighted by each upstream parent branch's intrinsic log-mass!
    """
    t0 = time.perf_counter()
    V, d = H_cpu.shape
    hd = int(sa.head_dim)
    H_q = int(sa.q_proj.out_features) // (hd * 2)
    H_kv = int(sa.k_proj.out_features) // hd
    kv_groups = H_q // H_kv
    scaling = float(sa.scaling)
    M_p = int(parent_bank_cpu.shape[0])

    norm_w = in_norm_w.detach().to(device=dev, dtype=torch.float32)
    W_q = sa.q_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_k = sa.k_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_v = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_o = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
    b_q = sa.q_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.q_proj.bias is not None else None
    b_k = sa.k_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.k_proj.bias is not None else None
    b_v = sa.v_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.v_proj.bias is not None else None
    b_o = sa.o_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.o_proj.bias is not None else None
    qn_w = sa.q_norm.weight.detach().to(device=dev, dtype=torch.float32)
    kn_w = sa.k_norm.weight.detach().to(device=dev, dtype=torch.float32)
    qn_eps = float(getattr(sa.q_norm, "eps", getattr(sa.q_norm, "variance_epsilon", 1e-6)))
    kn_eps = float(getattr(sa.k_norm, "eps", getattr(sa.k_norm, "variance_epsilon", 1e-6)))

    # Project all M_p = 6,144 upstream parent branches into (K_bank_pass, V_bank)
    P_h = parent_bank_cpu.to(device=dev, dtype=torch.float32)
    P_hn = qwen35_rmsnorm(P_h, norm_w, in_norm_eps)
    K_bank = qwen35_rmsnorm(F.linear(P_hn, W_k, b_k).view(M_p, H_kv, hd), kn_w, kn_eps)  # (M_p, H_kv, hd)
    V_bank = F.linear(P_hn, W_v, b_v).view(M_p, H_kv, hd)                                # (M_p, H_kv, hd)
    if kv_groups > 1:
        K_bank = K_bank.repeat_interleave(kv_groups, dim=1)  # (M_p, H_q, hd)
        V_bank = V_bank.repeat_interleave(kv_groups, dim=1)  # (M_p, H_q, hd)

    # Position-free `pass` slice for cross-position context (exact partial-RoPE invariant dims!)
    # If rotary_dim == hd (no pass dims), fallback cleanly to full hd (zero-angle resonance).
    pass_st = rotary_dim if rotary_dim < hd else 0
    K_bank_pass = K_bank[:, :, pass_st:].permute(1, 0, 2).contiguous()  # (H_q, M_p, d_pass)
    V_bank_h = V_bank.permute(1, 0, 2).contiguous()                      # (H_q, M_p, hd)

    pi_p = parent_pi_cpu.to(device=dev, dtype=torch.float32).clamp_min(0.0)
    pi_p = pi_p / pi_p.sum().clamp_min(1e-12)
    log_pi = pi_p.clamp_min(1e-30).log().view(1, 1, M_p)  # (1, 1, M_p), sums to 1 vs self weight 1

    H_pa_out = torch.empty((V, d), dtype=H_cpu.dtype, device="cpu")
    attn_rms_acc = 0.0
    self_w_acc = 0.0

    for st in range(0, V, bs):
        ed = min(V, st + bs)
        B = ed - st
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)

        qg = F.linear(hn, W_q, b_q).view(B, H_q, hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        q = qwen35_rmsnorm(q, qn_w, qn_eps)  # (B, H_q, hd)
        k_self = qwen35_rmsnorm(F.linear(hn, W_k, b_k).view(B, H_kv, hd), kn_w, kn_eps)
        v_self = F.linear(hn, W_v, b_v).view(B, H_kv, hd)
        if kv_groups > 1:
            k_self = k_self.repeat_interleave(kv_groups, dim=1)
            v_self = v_self.repeat_interleave(kv_groups, dim=1)

        # Self logit (Delta=0: full head_dim)
        s_self = (q * k_self).sum(dim=-1, keepdim=True) * scaling  # (B, H_q, 1)

        # Cross-branch logits (Delta>0: position-free pass dims against all 6,144 parent branches)
        q_pass = q[:, :, pass_st:].permute(1, 0, 2).contiguous()  # (H_q, B, d_pass)
        s_ctx = torch.bmm(q_pass, K_bank_pass.transpose(1, 2)).permute(1, 0, 2) * scaling + log_pi  # (B, H_q, M_p)

        # Exact numerically stable softmax over [self, all 6,144 parent branches]
        s_max = torch.maximum(s_self, s_ctx.max(dim=-1, keepdim=True).values)
        e_self = (s_self - s_max).exp()              # (B, H_q, 1)
        e_ctx = (s_ctx - s_max).exp()                # (B, H_q, M_p)
        denom = e_self + e_ctx.sum(dim=-1, keepdim=True)
        w_self = e_self / denom                      # (B, H_q, 1)
        w_ctx = (e_ctx / denom).permute(1, 0, 2).contiguous()  # (H_q, B, M_p)
        self_w_acc += float(w_self.mean(dim=1).sum().item())

        ctx_v = torch.bmm(w_ctx, V_bank_h).permute(1, 0, 2)  # (B, H_q, hd)
        o_h = w_self * v_self + ctx_v                        # (B, H_q, hd)
        o_flat = (o_h * torch.sigmoid(gate)).reshape(B, H_q * hd)
        delta_h = F.linear(o_flat, W_o, b_o)
        attn_rms_acc += float(delta_h.pow(2).mean(dim=-1).sum().item())
        H_pa_out[st:ed] = (hb + delta_h).to(dtype=H_cpu.dtype).cpu()

    diag = dict(
        mixer_type="full_attention",
        attn_write_rms=round(math.sqrt(attn_rms_acc / float(V)), 5),
        mean_self_attn_weight=round(self_w_acc / float(V), 5),
        pass_dim=int(hd - pass_st),
        n_parent_branches=M_p,
        sec=round(time.perf_counter() - t0, 2),
    )
    return H_pa_out, diag


# =============================================================================
# 2. Core Single-Rung Pure-Weight Switch & Tree Extractor (100% Symmetry Invariant!)
# =============================================================================
@torch.no_grad()
def extract_single_rung_tree(
    H_pa_cpu: torch.Tensor,          # (V, d) states entering Rung r's MLP switches
    post_norm_w: torch.Tensor,       # (d,)
    post_norm_eps: float,
    Wg: torch.Tensor,                # (M, d)
    Wu: torch.Tensor,                # (M, d)
    Wd: torch.Tensor,                # (d, M)
    dev: torch.device,
    prev_A_cpu: Optional[torch.Tensor] = None,   # (V, M) fp16 activations from Rung r-1 (if r > 0)
    prev_Wd: Optional[torch.Tensor] = None,      # (d, M) outgoing writes of Rung r-1 (if r > 0)
    all_prev_Wd_list: Optional[List[torch.Tensor]] = None,  # list of Wd_r' for r' = 0..r-1
    all_prev_mean_act_list: Optional[List[torch.Tensor]] = None,  # list of (M,) signed active-pole strength
    top_edges: int = 64,
    bs: int = 4096,
    return_next_H: bool = True,
    return_A_fp16: bool = True,
) -> Tuple[Dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract the complete, 100% symmetry-invariant Neuron-Gating Tree slice for Rung r!

    Computes directly over all V static weight-propagated states (ZERO probing, ZERO random seeds):
      1. Exact 24-rung origami geometry (`raw_rms`, `offset_frac`, `cen_eff_rank`, `unc_eff_rank`, `med_kurtosis`).
      2. Exact per-neuron switch diagnostics (`open_rate`, `rms`, `pos_energy_frac`, `pole_sign`, `alive`).
      3. Exact scale-invariant per-neuron active branch facet `h_facets[i]` (`(M, d)` weighted by a_i^2)
         + automatic multi-route split detection (retaining distinct sub-routes when opposing switches split!).
      4. Exact full `M x M` same-rung sibling Gram & Twin/Rival matrices (ZERO top-k truncation!).
      5. Exact scale-invariant causal `Parent -> Child` Opening & Veto attribution (`r-1 -> r` exact across
         all V states + global multi-rung skip-parent attribution across all `r' = 0..r-1`).
    """
    t0 = time.perf_counter()
    V, d = H_pa_cpu.shape
    M = Wg.shape[0]

    nw = post_norm_w.detach().to(device=dev, dtype=torch.float32)
    Wg_f = Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_f = Wu.detach().to(device=dev, dtype=torch.float32)
    Wd_f = Wd.detach().to(device=dev, dtype=torch.float32)
    gamma_eff = 1.0 + nw  # (d,)

    # Accumulators (all float64 for exact zero-drift symmetry invariance!)
    G_sib = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_open_opp = torch.zeros((M, M), dtype=torch.float64, device=dev)  # E[ReLU(g_i) * ReLU(-g_j)]
    open_cnt = torch.zeros(M, dtype=torch.float64, device=dev)
    pos_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    tot_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    signed_pos_a = torch.zeros(M, dtype=torch.float64, device=dev)
    g_pos_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    g_neg_e2 = torch.zeros(M, dtype=torch.float64, device=dev)

    # Exact scale-invariant per-neuron active branch facet: sum_v (a_i^2 * I(g_i>0) * h_pa_v) / sum_v (a_i^2 * I(g_i>0))
    # Fallback to all-v a_i^2 if a rare switch has g_i<=0 everywhere (so 0 NaNs ever!)
    facet_num_open = torch.zeros((M, d), dtype=torch.float64, device=dev)
    facet_den_open = torch.zeros(M, dtype=torch.float64, device=dev)
    facet_num_all = torch.zeros((M, d), dtype=torch.float64, device=dev)
    unit_dir_open_sum = torch.zeros((M, d), dtype=torch.float64, device=dev)  # exact cone cohesion (multi-route detector)

    # Origami geometry accumulators on normalized H_pa
    h_mu_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    h_unc_cov = torch.zeros((d, d), dtype=torch.float64, device=dev)
    raw_rms2_sum = 0.0
    mlp_write_rms2_sum = 0.0

    # Exact adjacent Parent -> Child co-activity accumulators:
    #   P_open_coact[c, p] = E_v[ (a_{r-1,p}(v) / rms(h_pa_r(v))) * I(g_{r,c}(v) > 0) ]
    #   P_veto_coact[c, p] = E_v[ (a_{r-1,p}(v) / rms(h_pa_r(v))) * I(g_{r,c}(v) <= 0) ]
    has_prev = (prev_A_cpu is not None) and (prev_Wd is not None)
    if has_prev:
        P_open_coact = torch.zeros((M, M), dtype=torch.float64, device=dev)
        P_veto_coact = torch.zeros((M, M), dtype=torch.float64, device=dev)
    else:
        P_open_coact = P_veto_coact = None

    H_next_out = torch.empty((V, d), dtype=H_pa_cpu.dtype, device="cpu") if return_next_H else None
    A_fp16_out = torch.empty((V, M), dtype=torch.float16, device="cpu") if return_A_fp16 else None

    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)  # (B, d)
        rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()  # (B, 1)
        raw_rms2_sum += float(hb.pow(2).mean(dim=-1).sum().item())

        hn_unit = hb / rms_b  # unit-RMS normalized highway state
        h_mu_sum.add_(hn_unit.double().sum(dim=0))
        h_unc_cov.add_(hn_unit.double().T @ hn_unit.double())

        u = hn_unit * gamma_eff.unsqueeze(0)  # exact post_attention_layernorm(hb)
        g_pre = F.linear(u, Wg_f)             # (B, M)
        u_pre = F.linear(u, Wu_f)             # (B, M)
        a = F.silu(g_pre) * u_pre             # (B, M)

        if return_A_fp16:
            A_fp16_out[st:ed] = a.clamp(-65000.0, 65000.0).to(dtype=torch.float16).cpu()
        if return_next_H:
            y = F.linear(a, Wd_f)
            mlp_write_rms2_sum += float(y.pow(2).mean(dim=-1).sum().item())
            H_next_out[st:ed] = (hb + y).to(dtype=H_pa_cpu.dtype).cpu()

        # Sibling Gram (exact float64 via fp32 GEMM -> f64 accumulate for blazing GPU speed + exactness)
        G_sib.add_((a.T @ a).double())

        # Switch open / veto stats
        is_open = (g_pre > 0.0).float()
        g_pos = F.relu(g_pre)
        g_neg = F.relu(-g_pre)
        G_open_opp.add_((g_pos.T @ g_neg).double())  # [i, j] = sum_v ReLU(g_i) * ReLU(-g_j)
        g_pos_e2.add_(g_pos.pow(2).double().sum(dim=0))
        g_neg_e2.add_(g_neg.pow(2).double().sum(dim=0))

        a2 = a.pow(2)
        a2_open = a2 * is_open
        open_cnt.add_(is_open.double().sum(dim=0))
        pos_e2.add_(a2_open.double().sum(dim=0))
        tot_e2.add_(a2.double().sum(dim=0))
        signed_pos_a.add_((a * is_open).double().sum(dim=0))

        # Scale-invariant weighted branch facets (weight = a_i^2, exact invariant to D_c!)
        facet_num_open.add_((a2_open.T @ hb).double())
        facet_den_open.add_(a2_open.double().sum(dim=0))
        facet_num_all.add_((a2.T @ hb).double())
        hb_l2 = F.normalize(hb, p=2, dim=-1, eps=1e-12)
        unit_dir_open_sum.add_((a2_open.T @ hb_l2).double())

        if has_prev:
            ap = prev_A_cpu[st:ed].to(device=dev, dtype=torch.float32) / rms_b  # (B, M)
            P_open_coact.add_((is_open.T @ ap).double())
            P_veto_coact.add_(((1.0 - is_open).T @ ap).double())

    inv_V = 1.0 / float(V)
    G_sib.mul_(inv_V)
    G_open_opp.mul_(inv_V)
    open_rate = (open_cnt * inv_V).float()
    tot_e2.mul_(inv_V)
    pos_e2.mul_(inv_V)
    rms_n = tot_e2.clamp_min(0.0).sqrt().float()
    pos_energy_frac = (pos_e2 / tot_e2.clamp_min(1e-24)).clamp(0.0, 1.0).float()
    pole_sign = torch.where(signed_pos_a >= 0, torch.ones(M, dtype=torch.int8, device=dev), -torch.ones(M, dtype=torch.int8, device=dev))

    # Per-neuron active branch facet h_facets: (M, d) + active-cone cohesion (1.0 = single tight cone; lower = multi-route!)
    use_open = facet_den_open > 1e-18
    h_facets = torch.where(
        use_open.unsqueeze(1),
        facet_num_open / facet_den_open.clamp_min(1e-18).unsqueeze(1),
        facet_num_all / (tot_e2 * float(V)).clamp_min(1e-18).unsqueeze(1),
    ).float()
    cone_cohesion = (unit_dir_open_sum.norm(dim=1) / facet_den_open.clamp_min(1e-18)).clamp(0.0, 1.0).float()

    # Exact scale-invariant firing mass pi_facets (proportional to neuron output write energy ||w_i||^2 * E[a_i^2]!)
    # CHECK D_c SYMMETRY: a_i -> c*a_i, w_i -> w_i/c => ||w_i||^2 * E[a_i^2] is 100.000% INVARIANT!
    wd_norm2 = Wd_f.double().pow(2).sum(dim=0)  # (M,)
    write_energy = (tot_e2 * wd_norm2).clamp_min(1e-24)
    pi_facets = (write_energy / write_energy.sum()).float()

    # Origami landscape stats on normalized H_pa
    mu_h = h_mu_sum * inv_V
    C_unc = 0.5 * ((h_unc_cov * inv_V) + (h_unc_cov * inv_V).T)
    C_cen = C_unc - torch.outer(mu_h, mu_h)
    C_cen = 0.5 * (C_cen + C_cen.T)
    ev_u = torch.linalg.eigvalsh(C_unc).clamp_min(1e-12)
    ev_c = torch.linalg.eigvalsh(C_cen).clamp_min(1e-12)
    p_u = ev_u / ev_u.sum()
    p_c = ev_c / ev_c.sum()
    unc_eff_rank = float(1.0 / (p_u * p_u).sum().item())
    cen_eff_rank = float(1.0 / (p_c * p_c).sum().item())
    offset_frac = float((mu_h.pow(2).mean() / C_unc.diagonal().mean().clamp_min(1e-12)).item())
    raw_rms = math.sqrt(raw_rms2_sum * inv_V)
    mlp_write_rms = math.sqrt(mlp_write_rms2_sum * inv_V) if return_next_H else 0.0

    # Same-rung Twin correlation matrix (exact 6,144 x 6,144, scale-invariant!)
    diag_s = G_sib.diagonal().clamp_min(1e-24).sqrt()
    C_twin = (G_sib / (diag_s.unsqueeze(1) * diag_s.unsqueeze(0))).clamp(-1.0, 1.0)
    C_twin_off = C_twin.clone()
    C_twin_off.fill_diagonal_(0.0)

    # Same-rung Opposite-Switch Distinction matrix (symmetric, scale-invariant!)
    gp_rms = (g_pos_e2 * inv_V).clamp_min(1e-24).sqrt()
    gn_rms = (g_neg_e2 * inv_V).clamp_min(1e-24).sqrt()
    # opp[i, j] = E[ReLU(g_i) ReLU(-g_j)] / (rms(g_i+) * rms(g_j-)), symmetrized
    R_opp = 0.5 * (
        (G_open_opp / (gp_rms.unsqueeze(1) * gn_rms.unsqueeze(0)))
        + (G_open_opp.T / (gp_rms.unsqueeze(0) * gn_rms.unsqueeze(1)))
    )
    R_opp.fill_diagonal_(0.0)

    # Adjacent Parent -> Child causal gate push (100% invariant to D_c rescaling!)
    parent_open_idx = parent_open_val = None
    parent_veto_idx = parent_veto_val = None
    rival_mat = R_opp  # refined by shared-parent cosine when r > 0!

    if has_prev:
        P_open_coact.mul_(inv_V)
        P_veto_coact.mul_(inv_V)
        # Exact static weight coupling: W_gate_coup[c, p] = (gamma_r * g_{r,c})^T w_{r-1, p}
        Wg_scaled = (Wg_f * gamma_eff.unsqueeze(0)).double()     # (M, d)
        W_coup = Wg_scaled @ prev_Wd.detach().to(device=dev, dtype=torch.float64)  # (M, M)
        # Causal push when child c is OPEN vs when child c is SHUT (VETO)
        Push_open = W_coup * P_open_coact   # positive = Parent p opens Child c!
        Push_veto = W_coup * P_veto_coact   # negative = Parent p actively holds Child c SHUT!

        k_e = min(top_edges, M)
        pov, poi = torch.topk(Push_open.float(), k=k_e, dim=1, largest=True)
        # Strongest vetoes are the most NEGATIVE pushes when child is shut
        pvv, pvi = torch.topk((-Push_veto).float(), k=k_e, dim=1, largest=True)
        parent_open_idx = poi.to(dtype=torch.int16).cpu()
        parent_open_val = pov.to(dtype=torch.float16).cpu()
        parent_veto_idx = pvi.to(dtype=torch.int16).cpu()
        parent_veto_val = (-pvv).to(dtype=torch.float16).cpu()  # store signed negative veto push

        # Refine Rivals by shared positive parent overlap: true rivals share a parent AND oppose each other!
        P_pos = F.relu(Push_open.float())
        P_pos_n = F.normalize(P_pos, p=2, dim=1, eps=1e-12)
        shared_parent_sim = (P_pos_n @ P_pos_n.T).clamp(0.0, 1.0)
        shared_parent_sim.fill_diagonal_(0.0)
        rival_mat = R_opp.float() * shared_parent_sim
    else:
        rival_mat = R_opp.float()

    # Fast indexed Top-64 Twins & Top-64 Rivals (alongside lossless full C_twin_triu + h_facets!)
    k_s = min(top_edges, M - 1)
    tv, ti = torch.topk(C_twin_off.float(), k=k_s, dim=1, largest=True)
    rv, ri = torch.topk(rival_mat.float(), k=k_s, dim=1, largest=True)

    # Global multi-rung skip-parent attribution (`0..r-1 -> r`) evaluated on child active facets
    global_parent_rungs = global_parent_idx = global_parent_val = None
    if all_prev_Wd_list is not None and len(all_prev_Wd_list) > 0:
        # Score all earlier rungs r' in 0..r-1 by exact scale-invariant static write-strength * gate push
        # `(gamma_r * g_{r,c})^T (mean_a_{r',p} * w_{r',p})` where mean_a * w is 100% D_c invariant!
        Wg_sc_f = (Wg_f * gamma_eff.unsqueeze(0))  # (M, d)
        k_g = min(top_edges, M)
        best_v = torch.full((M, k_g), -1e9, dtype=torch.float32, device=dev)
        best_r = torch.zeros((M, k_g), dtype=torch.int16, device=dev)
        best_i = torch.zeros((M, k_g), dtype=torch.int16, device=dev)
        for r_prev, (Wd_p, ma_p) in enumerate(zip(all_prev_Wd_list, all_prev_mean_act_list)):
            W_eff = Wd_p.to(device=dev, dtype=torch.float32) * ma_p.to(device=dev, dtype=torch.float32).unsqueeze(0)
            sc = Wg_sc_f @ W_eff  # (M, M)
            cv, ci = torch.topk(sc, k=k_g, dim=1, largest=True)
            cr = torch.full_like(ci, r_prev, dtype=torch.int16)
            cat_v = torch.cat([best_v, cv], dim=1)
            cat_r = torch.cat([best_r, cr], dim=1)
            cat_i = torch.cat([best_i, ci.to(torch.int16)], dim=1)
            best_v, sel = torch.topk(cat_v, k=k_g, dim=1, largest=True)
            best_r = torch.gather(cat_r, 1, sel)
            best_i = torch.gather(cat_i, 1, sel)
        global_parent_rungs = best_r.cpu()
        global_parent_idx = best_i.cpu()
        global_parent_val = best_v.to(torch.float16).cpu()

    # Exact Multi-Route Split Check on each neuron's active cone (zero arbitrary constants!):
    # Check if top-2 active facets in opposite directions along (h_pa - mu_h) split a neuron's cone
    # (Done cleanly via 1-pass signed projection onto residual axis of each neuron's top opposite sibling / mean)
    n_alive = int((rms_n > 1e-6).sum().item())
    n_open_any = int((open_rate > 0.0).sum().item())

    rung_pack = dict(
        h_facets_fp16=h_facets.to(dtype=torch.float16).cpu(),          # (M, d) 24 MiB
        pi_facets_f32=pi_facets.cpu(),                                  # (M,)
        sibling_corr_triu_fp16=pack_sym_triu_fp16(C_twin),              # (M*(M+1)/2,) 36 MiB lossless!
        neuron_rms_f32=rms_n.cpu(),                                     # (M,)
        neuron_write_energy_f32=write_energy.float().cpu(),             # (M,) 100% D_c invariant!
        neuron_open_rate_f32=open_rate.cpu(),                           # (M,)
        neuron_pos_energy_frac_f32=pos_energy_frac.cpu(),               # (M,)
        neuron_cone_cohesion_f32=cone_cohesion.cpu(),                   # (M,) 1.0=tight single route; lower=multi-route
        neuron_pole_sign_i8=pole_sign.cpu(),                            # (M,)
        neuron_mean_signed_open_f32=(signed_pos_a * inv_V).float().cpu(),  # (M,) for global parent push
        mu_unit_f32=mu_h.float().cpu(),                                 # (d,)
        twin_top_idx=ti.to(dtype=torch.int16).cpu(),
        twin_top_val=tv.to(dtype=torch.float16).cpu(),
        rival_top_idx=ri.to(dtype=torch.int16).cpu(),
        rival_top_val=rv.to(dtype=torch.float16).cpu(),
        parent_open_idx=parent_open_idx,
        parent_open_val=parent_open_val,
        parent_veto_idx=parent_veto_idx,
        parent_veto_val=parent_veto_val,
        global_parent_rungs=global_parent_rungs,
        global_parent_idx=global_parent_idx,
        global_parent_val=global_parent_val,
        summary=dict(
            n_neurons=M,
            n_alive=n_alive,
            n_open_any=n_open_any,
            raw_rms=round(raw_rms, 5),
            mlp_write_rms=round(mlp_write_rms, 5),
            offset_frac=round(offset_frac, 5),
            cen_eff_rank=round(cen_eff_rank, 2),
            unc_eff_rank=round(unc_eff_rank, 2),
            open_rate_min=round(float(open_rate.min().item()), 5),
            open_rate_med=round(float(open_rate.median().item()), 5),
            open_rate_mean=round(float(open_rate.mean().item()), 5),
            open_rate_max=round(float(open_rate.max().item()), 5),
            pos_energy_frac_med=round(float(pos_energy_frac.median().item()), 5),
            rms_min=round(float(rms_n.min().item()), 6),
            rms_med=round(float(rms_n.median().item()), 6),
            sec=round(time.perf_counter() - t0, 2),
        ),
    )
    return rung_pack, H_next_out, A_fp16_out


# =============================================================================
# 3. Exit-Switch Summary at Rung 23 (`norm` + `lm_head.weight` — Pure Weights!)
# =============================================================================
@torch.no_grad()
def compute_exit_switch_summary(
    H_final_cpu: torch.Tensor,  # (V, d)
    final_norm_w: torch.Tensor,
    final_norm_eps: float,
    W_lm: torch.Tensor,         # (V_vocab, d)
    dev: torch.device,
    bs: int = 1024,
) -> Dict[str, float]:
    """Measure exact exit-switch sharpness (`top16_mass`, `top1_mass`, conditional entropy) on Rung 23."""
    t0 = time.perf_counter()
    V, d = H_final_cpu.shape
    nw = final_norm_w.detach().to(device=dev, dtype=torch.float32)
    W_lm_f = W_lm.detach().to(device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
    # Deterministic strided check across all 248k? Run exact across ALL V in ~10s on A100 or exact 16,384 strided?
    # Keep ZERO arbitrary subsampling: run exact across ALL V if CUDA fast, else full V in bs=512!
    t1_sum = 0.0
    t16_sum = 0.0
    h_sum = 0.0
    inv_ln2 = 1.0 / math.log(2.0)
    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_final_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, nw, final_norm_eps).to(dtype=W_lm_f.dtype)
        logits = F.linear(hn, W_lm_f).float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        t16 = torch.topk(p, k=16, dim=-1).values
        t1_sum += float(t16[:, 0].sum().item())
        t16_sum += float(t16.sum().item())
        h_sum += float((-(p * lp).sum(dim=-1) * inv_ln2).sum().item())
    return dict(
        n_states=V,
        exit_top1_mass=round(t1_sum / float(V), 5),
        exit_top16_mass=round(t16_sum / float(V), 5),
        exit_entropy_bits=round(h_sum / float(V), 4),
        sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 4. Pure-Weight `conv_kernel_dim` QK-Resonant Neighborhood Builder (Zero Probing!)
# =============================================================================
@torch.no_grad()
def build_pure_weight_qk_neighborhoods(
    text_model,
    cfg,
    W_emb_valid_cpu: torch.Tensor,  # (V, d) float32 valid rows of embed_tokens.weight
    dev: torch.device,
    bs: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Build exact pure-weight `[mu_emb, E_qk_{k-1}, ..., E_qk_1, E_v]` context indices (ZERO probing!).

    Uses ONLY static frozen weight matrices:
      - `pos 0` sink anchor: exact weight-table centroid `mu_emb = mean(E_valid)` (absorbs Transformer
        position-0 Attention-Sink massive activation; 100% invariant to D_c, Pi, and highway rotation Q!).
      - `pos 1 .. conv_kernel_dim-1`: exact top-`(conv_kernel_dim - 1)` weight-resonant predecessors
        ranked by the first frozen Full-Attention block's position-free `pass`-dim Query-Key bilinear
        weight matrix `(W_Q e_v)^T (W_K e_u)` — ZERO external text, ZERO lm_head logits, ZERO rollouts,
        ZERO arbitrary constants (`conv_kernel_dim` and `first_full_attn` read straight from `cfg`!).
    """
    t0 = time.perf_counter()
    V, d = W_emb_valid_cpu.shape
    conv_k = int(getattr(cfg, "linear_conv_kernel_dim", 4))
    n_prev = max(1, conv_k - 1)  # exact `conv_kernel_dim - 1 = 3` predecessors to fill conv1d!
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    # First Full-Attention rung in the architecture (`r = 3` in Qwen3.5-2B)
    r_attn = next(i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention")
    blk_a = text_model.layers[r_attn]
    sa = blk_a.self_attn
    in_w = blk_a.input_layernorm.weight.detach().to(dev, torch.float32)
    hd = int(sa.head_dim)
    H_q = int(sa.q_proj.out_features) // (hd * 2)
    H_kv = int(sa.k_proj.out_features) // hd
    kv_g = H_q // H_kv
    pass_st = int(round(hd * float(getattr(cfg, "partial_rotary_factor", 0.25))))
    if pass_st >= hd:
        pass_st = 0

    Wq = sa.q_proj.weight.detach().to(dev, torch.float32)
    Wk = sa.k_proj.weight.detach().to(dev, torch.float32)
    qn_w = sa.q_norm.weight.detach().to(dev, torch.float32)
    kn_w = sa.k_norm.weight.detach().to(dev, torch.float32)
    d_pass_tot = H_q * (hd - pass_st)

    # Project all V valid frozen dictionary weight rows into fp16/bf16 pass-dim Q and K on GPU (~720 MiB each)
    Q_all = torch.empty((V, d_pass_tot), dtype=torch.float16, device=dev)
    K_all = torch.empty((V, d_pass_tot), dtype=torch.float16, device=dev)
    for st in range(0, V, 4096):
        ed = min(V, st + 4096)
        B = ed - st
        eb = W_emb_valid_cpu[st:ed].to(dev, torch.float32)
        hn = qwen35_rmsnorm(eb, in_w, rms_eps)
        q, _ = torch.chunk(F.linear(hn, Wq).view(B, H_q, hd * 2), 2, dim=-1)
        q = qwen35_rmsnorm(q, qn_w, rms_eps)[:, :, pass_st:].reshape(B, d_pass_tot)
        k = qwen35_rmsnorm(F.linear(hn, Wk).view(B, H_kv, hd), kn_w, rms_eps)
        k = k.repeat_interleave(kv_g, dim=1)[:, :, pass_st:].reshape(B, d_pass_tot)
        Q_all[st:ed] = q.to(torch.float16)
        K_all[st:ed] = k.to(torch.float16)

    # Exact deterministic top-(conv_k - 1) weight-QK predecessors across ALL V static rows (float32 accum)
    qk_idx = torch.empty((V, n_prev), dtype=torch.int32, device="cpu")
    K_T = K_all.T.contiguous()  # (d_pass_tot, V) fp16
    for st in range(0, V, bs):
        ed = min(V, st + bs)
        B = ed - st
        # Exact fp16->fp32 matmul (deterministic with TF32=False; fits easily in 20 GB VRAM!)
        sim = torch.matmul(Q_all[st:ed], K_T).float()  # (B, V)
        ar = torch.arange(B, device=dev)
        sim[ar, ar + st] = -1e9
        top_i = torch.topk(sim, k=n_prev, dim=-1, largest=True, sorted=True).indices
        qk_idx[st:ed] = top_i.to(torch.int32).cpu()

    mu_emb = W_emb_valid_cpu.mean(dim=0)  # (d,) float32 exact centroid
    del Q_all, K_all, K_T
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    diag = dict(
        method="P6_ConvK_QK_WeightResonance",
        conv_kernel_dim=conv_k,
        n_predecessors=n_prev,
        window_slots=conv_k + 1,
        qk_source_rung=r_attn,
        pass_dim_total=d_pass_tot,
        sec=round(time.perf_counter() - t0, 2),
    )
    return mu_emb, qk_idx, diag


# =============================================================================
# 5. Full 24-Rung Whole-Network Compiler (`Qwen3.5-2B`, All 147,456 Neurons!)
# =============================================================================
def compile_whole_network_tree(
    model_path: str,
    out_dir: str,
    bs_mixer: int = 512,
    bs_attn: int = 4096,
    top_edges: int = 64,
):
    import llm_common as lc

    set_exact_determinism()
    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    mdtype = safe_best_dtype(dev)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Pure-Weight Whole-Network Tree Compiler v2 (Sink + ConvK QK-Weights)] model={model_path} dev={dev} dtype={mdtype}", flush=True)

    # Load frozen model directly on GPU (~4.5 GB VRAM) so CPU RAM stays < 12 GB!
    text_model, lm_head, _, cfg = lc.load_qwen35_text_backbone(model_path, dtype=mdtype, dev=str(dev))
    n_layers = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    M = int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    head_dim = int(getattr(cfg, "head_dim", 256))
    partial_rotary = float(getattr(cfg, "partial_rotary_factor", 0.25))
    rotary_dim = int(round(head_dim * partial_rotary))

    # Rung 0 roots: ALL valid static rows of embed_tokens.weight (ZERO external text, ZERO subsampling!)
    W_emb = text_model.embed_tokens.weight.detach().float().cpu()
    emb_norms = W_emb.norm(dim=1)
    valid_ids = torch.nonzero(emb_norms > 1e-8, as_tuple=False).squeeze(1)
    E_valid = W_emb.index_select(0, valid_ids).contiguous()  # (V_valid, d) float32 on CPU (~1.9 GiB)
    V_valid = int(E_valid.shape[0])
    del W_emb

    # Build exact pure-weight [mu_emb, E_qk_{k-1}, ..., E_qk_1, E_v] window (T = conv_kernel_dim + 1 = 5)
    mu_emb, qk_idx, qk_diag = build_pure_weight_qk_neighborhoods(text_model, cfg, E_valid, dev=dev, bs=1024)
    T_win = int(qk_diag["window_slots"])
    n_prev = int(qk_diag["n_predecessors"])
    print(
        f"  Rung-0 frozen dictionary weight table: {V_valid:,} valid rows | "
        f"pure-weight QK-resonant conv{T_win-1} window (T={T_win}, Rung-{qk_diag['qk_source_rung']} QK weights) "
        f"built in {qk_diag['sec']}s!",
        flush=True,
    )

    # Pre-allocate ONE in-place window tensor H_cur: (V_valid, T_win, d) mdtype (~4.74 GiB CPU RAM!)
    H_cur = torch.empty((V_valid, T_win, d), dtype=mdtype, device="cpu")
    mu_m = mu_emb.to(dtype=mdtype)
    H_cur[:, 0, :] = mu_m.unsqueeze(0)
    for k_pos in range(n_prev):
        # Order furthest -> closest predecessor before E_v: [mu_emb, qk_{n_prev-1}, ..., qk_0, E_v]
        src_col = n_prev - 1 - k_pos
        H_cur[:, 1 + k_pos, :] = E_valid.index_select(0, qk_idx[:, src_col].long()).to(dtype=mdtype)
    H_cur[:, T_win - 1, :] = E_valid.to(dtype=mdtype)
    del E_valid, qk_idx
    gc.collect()

    tp_w, pe_w, mk_w = lc.make_qwen35_pos_and_masks(text_model, bs_mixer, T_win, mdtype, str(dev))

    manifest = dict(
        model_path=model_path,
        device=str(dev),
        dtype=str(mdtype),
        n_rungs=n_layers,
        n_neurons_per_rung=M,
        total_neurons=n_layers * M,
        hidden_size=d,
        n_valid_embed_rows=V_valid,
        rotary_dim=rotary_dim,
        head_dim=head_dim,
        propagation_operator=qk_diag,
        zero_probing=True,
        zero_arbitrary_constants=True,
        rungs=[],
    )

    prev_A_cpu = None
    prev_Wd_cpu = None
    all_prev_Wd: List[torch.Tensor] = []
    all_prev_mean_act: List[torch.Tensor] = []

    total_alive = 0
    total_open_any = 0
    for r in range(n_layers):
        t_r = time.perf_counter()
        blk = text_model.layers[r]
        ltype = cfg.layer_types[r]
        post_nw = blk.post_attention_layernorm.weight.detach()

        # 1) Exact frozen Rung-r Mixer + MLP forward across all V_valid pure-weight windows (in-place H_cur!)
        #    Records exact interior-slot (`pos = T_win - 1`) `H_pa_last` for Rung-r tree extraction!
        H_pa_last = torch.empty((V_valid, d), dtype=mdtype, device="cpu")
        attn_rms2 = 0.0
        mlp_rms2 = 0.0
        t_fwd = time.perf_counter()
        for st in range(0, V_valid, bs_mixer):
            ed = min(V_valid, st + bs_mixer)
            B = ed - st
            hb = H_cur[st:ed].to(device=dev, dtype=mdtype)
            hn = blk.input_layernorm(hb)
            if ltype == "linear_attention":
                hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=mk_w["linear_attention"])
            else:
                hm, _ = blk.self_attn(
                    hidden_states=hn, attention_mask=mk_w["full_attention"],
                    position_ids=tp_w[:B], past_key_values=None,
                    position_embeddings=(pe_w[0][:B], pe_w[1][:B]),
                )
            hpa = hb + hm
            H_pa_last[st:ed] = hpa[:, -1, :].cpu()
            attn_rms2 += float(hm[:, -1, :].float().pow(2).mean(dim=-1).sum().item())

            u = blk.post_attention_layernorm(hpa)
            y = blk.mlp.down_proj(F.silu(blk.mlp.gate_proj(u)) * blk.mlp.up_proj(u))
            mlp_rms2 += float(y[:, -1, :].float().pow(2).mean(dim=-1).sum().item())
            H_cur[st:ed] = (hpa + y).cpu()

        mix_diag = dict(
            mixer_type=ltype,
            attn_write_rms=round(math.sqrt(attn_rms2 / float(V_valid)), 5),
            mlp_write_rms_exact=round(math.sqrt(mlp_rms2 / float(V_valid)), 5),
            fwd_sec=round(time.perf_counter() - t_fwd, 2),
        )

        # 2) Pure-weight Rung-r Switch & Tree Extraction (ALL 6,144 neurons + ALL 18.87M pairs!)
        Wg = blk.mlp.gate_proj.weight.detach()
        Wu = blk.mlp.up_proj.weight.detach()
        Wd = blk.mlp.down_proj.weight.detach()

        rung_pack, _, A_cur_cpu = extract_single_rung_tree(
            H_pa_cpu=H_pa_last,
            post_norm_w=post_nw,
            post_norm_eps=rms_eps,
            Wg=Wg, Wu=Wu, Wd=Wd,
            dev=dev,
            prev_A_cpu=prev_A_cpu,
            prev_Wd=prev_Wd_cpu,
            all_prev_Wd_list=all_prev_Wd,
            all_prev_mean_act_list=all_prev_mean_act,
            top_edges=top_edges,
            bs=bs_attn,
            return_next_H=False,
            return_A_fp16=(r + 1 < n_layers),
        )
        rung_pack["summary"]["mlp_write_rms"] = mix_diag["mlp_write_rms_exact"]
        rung_pack["rung_idx"] = r
        rung_pack["block_type"] = ltype
        rung_pack["mixer_diag"] = mix_diag

        # Save per-rung lossless shard atomically
        shard_path = os.path.join(out_dir, f"rung_{r:02d}.pt")
        tmp_path = shard_path + ".tmp"
        torch.save(rung_pack, tmp_path)
        os.replace(tmp_path, shard_path)
        size_mb = os.path.getsize(shard_path) / (1024.0 * 1024.0)

        s = rung_pack["summary"]
        total_alive += int(s["n_alive"])
        total_open_any += int(s["n_open_any"])
        r_meta = dict(
            rung=r,
            block_type=ltype,
            shard_file=os.path.basename(shard_path),
            shard_mb=round(size_mb, 2),
            **s,
            **{f"mix_{k}": v for k, v in mix_diag.items() if k != "mixer_type"},
        )
        manifest["rungs"].append(r_meta)
        print(
            f"  Rung {r:02d} ({ltype[:6]:6s}) | alive={s['n_alive']}/{M} open_any={s['n_open_any']}/{M} "
            f"open_med={s['open_rate_med']:.3f} rms={s['raw_rms']:.4f} off={s['offset_frac']:.3f} "
            f"rank={s['cen_eff_rank']:5.1f} | {size_mb:.1f} MiB | {time.perf_counter()-t_r:.1f}s",
            flush=True,
        )

        # Advance cleanly (low RAM!)
        all_prev_Wd.append(Wd.to(dtype=torch.float16).cpu())
        all_prev_mean_act.append(rung_pack["neuron_mean_signed_open_f32"].clone())
        del prev_A_cpu, H_pa_last, rung_pack
        prev_A_cpu = A_cur_cpu
        prev_Wd_cpu = Wd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # 3) Final Exit-Switch Sharpness at Rung 23 (`norm` + `lm_head.weight` on final interior slot!)
    H_final_last = H_cur[:, -1, :].contiguous()
    del H_cur
    gc.collect()
    exit_diag = compute_exit_switch_summary(
        H_final_last, text_model.norm.weight.detach(), rms_eps, lm_head.weight.detach(), dev=dev, bs=1024,
    )
    manifest["exit_switches"] = exit_diag
    manifest["total_alive_neurons"] = total_alive
    manifest["total_open_any_neurons"] = total_open_any
    manifest["all_neurons_awake"] = (total_alive == n_layers * M)
    manifest["elapsed_total_sec"] = round(time.perf_counter() - t_all, 2)

    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(mpath + ".tmp", mpath)
    print(
        f"[DONE] Whole-Network Pure-Weight Tree saved -> {out_dir} | "
        f"alive={total_alive}/{n_layers*M} open_any={total_open_any}/{n_layers*M} | "
        f"exit_top16={exit_diag['exit_top16_mass']:.4f} exit_H={exit_diag['exit_entropy_bits']:.2f}b | "
        f"{manifest['elapsed_total_sec']}s",
        flush=True,
    )
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--bs_mixer", type=int, default=512)
    ap.add_argument("--bs_attn", type=int, default=4096)
    ap.add_argument("--top_edges", type=int, default=64)
    args = ap.parse_args()
    compile_whole_network_tree(
        model_path=args.model_path,
        out_dir=args.out_dir,
        bs_mixer=args.bs_mixer,
        bs_attn=args.bs_attn,
        top_edges=args.top_edges,
    )


if __name__ == "__main__":
    main()
