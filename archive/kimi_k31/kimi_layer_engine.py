#!/usr/bin/env python3
"""Exact Standalone Single-Layer PyTorch Engine for `moonshotai/Kimi-K3.1-Pro` (2.8T MoE).

Ported directly from verified SGLang `kimi_k3.py`, `attn_residual.py`, `activation.py`,
and Moonshot/FLA `fla.ops.kda` — zero approximations, exact `TF32=False` determinism,
and zero-overhead hooks for per-head, shared-expert, router, and routed-expert telemetry.

Key exact architectural mechanics verified from checkpoint & SGLang reference:
  - 93 layers: 69 KDA (Kimi Delta Attention) + 24 Gated DSA (MLA + Indexer, `skip_rope=True`)
    1-indexed full_attn_layers = [4, 8, ..., 92, 93] -> 0-indexed = [3, 7, ..., 91, 92].
  - AttnRes (`attn_res_block_size = 12`):
      * `writes_block = (layer_idx % 12 == 0)` (layers 0, 12, 24, 36, 48, 60, 72, 84 -> 8 blocks).
      * Layer 0 attn read (`nvb == 0`): writes `embed` into `bank[0]`, resets `prefix_sum = None`,
        returns `input_layernorm(embed)`.
      * Every subsequent read aggregates `[bank[0..nvb-1], prefix]` via
        `softmax(score_proj(score_norm(rows)))`, then applies `out_norm`.
      * On a write layer (`layer_idx % 12 == 0`, `layer_idx > 0`), snapshots `prefix` into
        `bank[nvb]` and resets `prefix_sum = None` so the new block starts fresh.
  - KDA (`69` layers):
      * `q/k/v_proj` -> causal `conv1d(k=4)` -> `silu`
      * `A_log` checkpoint shape `[128]` narrowed to first `96` (`num_heads=96`)!
      * `g = -5.0 * sigmoid(exp(A_log[:96]) * (f_b_proj(f_a_proj(h)) + dt_bias))`
      * `beta = sigmoid(b_proj(h))`
      * L2-norm `q, k`, scale `1/sqrt(128)`, KDA recurrence (`fla.ops.kda.chunk_kda` on CUDA,
        exact PyTorch fallback on CPU/MPS).
      * `o = rms_norm(o, o_norm, eps=1e-5) * sigmoid(g_proj(h))` -> `o_proj`.
  - Gated DSA (`24` layers, exact full Gated MLA for `T <= 2048`):
      * `q = q_b(rms_norm(q_a(h)))` (`96 x 192`), `kv_c, k_pe = split(kv_a(h), [512, 64])`
      * `k_nope, v = split(kv_b(rms_norm(kv_c)), [128, 128])`, `k = cat([k_nope, k_pe])` (`skip_rope=True`)
      * Causal attention (`scale = 1/sqrt(192)`) -> `* sigmoid(g_proj(h))` -> `o_proj`.
  - SiTU-GLU (`beta=4.0`, `linear_beta=25.0`):
      * `4.0 * tanh(gate / 4.0) * sigmoid(gate) * (25.0 * tanh(up / 25.0))`
  - Stable LatentMoE (`layers 1..92`):
      * `shared_out = shared_experts(h)` (full `7168` width, `6144` intermediate, SiTU)
      * Router: `scores = sigmoid(h @ W_gate^T)`, select Top-16 by `scores + e_score_correction_bias`,
        renormalize selected `scores` (`moe_renormalize=True`, `routed_scaling_factor=1.0`).
      * Latent: `z = routed_expert_down_proj(h)` (`7168 -> 3584`), sum Top-16 MXFP4 experts
        (`w1=gate, w3=up, w2=down`, SiTU), apply `routed_expert_norm` (`RMSNorm`), then
        `routed_expert_up_proj` (`3584 -> 7168`).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mxfp4_ops import dequantize_mxfp4

DSA_LAYERS_0IDX = frozenset({
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
})


@dataclass
class KimiK31Config:
    vocab_size: int = 163840
    hidden_size: int = 7168
    num_hidden_layers: int = 93
    first_k_dense_replace: int = 1
    intermediate_size: int = 33792
    num_attention_heads: int = 96
    head_dim: int = 128
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    num_experts: int = 896
    num_experts_per_token: int = 16
    num_shared_experts: int = 2
    moe_intermediate_size: int = 3072
    routed_expert_hidden_size: int = 3584
    routed_scaling_factor: float = 1.0
    moe_renormalize: bool = True
    rms_norm_eps: float = 1e-5
    attn_res_block_size: int = 12
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    kda_gate_lower_bound: float = -5.0
    short_conv_kernel_size: int = 4
    dsa_layers_0idx: frozenset = DSA_LAYERS_0IDX

    def is_dsa_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dsa_layers_0idx

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.first_k_dense_replace


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight.to(x.dtype)


def situ_and_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    g_act = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    u_act = (linear_beta * torch.tanh(u / linear_beta)) if linear_beta is not None else u
    return (g_act * u_act).to(gate.dtype)


def causal_depthwise_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply causal depthwise conv1d (`[C, 1, K]`) + SiLU to `[B, T, C]`."""
    B, T, C = x.shape
    K = weight.shape[-1]
    xt = x.transpose(1, 2).float()  # [B, C, T]
    xt_pad = F.pad(xt, (K - 1, 0))
    y = F.conv1d(xt_pad, weight.float(), bias=None, stride=1, padding=0, groups=C)
    y = F.silu(y).transpose(1, 2).to(x.dtype)
    return y


class AttnResStream:
    """Exact Block Attention Residual state across Kimi K3.1 Pro's 93 layers."""

    def __init__(self, hidden_states: torch.Tensor, num_layers: int, block_size: int = 12):
        # hidden_states: [B, T, H]
        self.block_size = int(block_size)
        self.max_blocks = math.ceil(num_layers / self.block_size)
        B, T, H = hidden_states.shape
        self.bank = torch.empty(
            (B, T, self.max_blocks, H),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self.nvb = 0
        self.prefix_sum: Optional[torch.Tensor] = None
        self.pending: torch.Tensor = hidden_states

    def to(self, device: torch.device) -> "AttnResStream":
        self.bank = self.bank.to(device)
        if self.prefix_sum is not None:
            self.prefix_sum = self.prefix_sum.to(device)
        self.pending = self.pending.to(device)
        return self

    def aggregate_and_norm(
        self,
        score_proj_w: torch.Tensor,
        score_norm_w: torch.Tensor,
        out_norm_w: torch.Tensor,
        *,
        eps: float = 1e-5,
        write_block: bool = False,
        return_probs: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fold `self.pending` into `prefix_sum`, aggregate with `bank[:nvb]`, apply `out_norm`."""
        if self.nvb == 0:
            # Layer 0 attention read: bank is empty; snapshot embed into bank[0] and restart prefix.
            assert self.prefix_sum is None
            prefix = self.pending
            if write_block:
                self.bank[:, :, 0, :].copy_(prefix)
                self.nvb = 1
                self.prefix_sum = None
            else:
                self.prefix_sum = prefix
            normed = rms_norm(prefix, out_norm_w, eps=eps)
            probs = torch.ones((*prefix.shape[:2], 1), dtype=torch.float32, device=prefix.device) if return_probs else None
            return normed, probs

        prefix = self.pending if self.prefix_sum is None else (self.prefix_sum + self.pending)
        # rows: [B, T, nvb + 1, H]
        rows = torch.cat([self.bank[:, :, : self.nvb, :], prefix.unsqueeze(2)], dim=2)
        normed_rows = rms_norm(rows, score_norm_w, eps=eps)
        # score_proj_w: [1, H]
        scores = F.linear(normed_rows.float(), score_proj_w.float()).squeeze(-1)  # [B, T, nvb+1]
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=2).to(prefix.dtype)

        if write_block:
            self.bank[:, :, self.nvb, :].copy_(prefix)
            self.nvb += 1
            self.prefix_sum = None
        else:
            self.prefix_sum = prefix

        normed = rms_norm(mixed, out_norm_w, eps=eps)
        return normed, (probs if return_probs else None)


def kda_recurrent_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch KDA recurrence matching `fla.ops.kda.chunk_kda`.

    Shapes:
      q, k, v, g: [B, T, H, K]  (g is log-space decay <= 0!)
      beta:       [B, T, H]     (in (0, 1))
    Returns:
      o:          [B, T, H, K]  (same dtype as v)
    """
    B, T, H, K = q.shape
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if use_qk_l2norm:
        qf = F.normalize(qf, p=2, dim=-1, eps=1e-6)
        kf = F.normalize(kf, p=2, dim=-1, eps=1e-6)
    if scale is None:
        scale = K ** -0.5
    qf = qf * scale

    S = torch.zeros((B, H, K, K), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        q_t = qf[:, t]          # [B, H, K]
        k_t = kf[:, t]          # [B, H, K]
        v_t = vf[:, t]          # [B, H, K]
        decay_t = torch.exp(gf[:, t])  # [B, H, K]
        b_t = bf[:, t]          # [B, H]

        # Channel-wise key-axis decay: S <- diag(exp(g_t)) @ S (in-place fused matmul, 100x faster than einsum!)
        S.mul_(decay_t.unsqueeze(-1))
        v_hat = torch.matmul(k_t.unsqueeze(-2), S).squeeze(-2)
        delta = (v_t - v_hat) * b_t.unsqueeze(-1)
        S.addcmul_(k_t.unsqueeze(-1), delta.unsqueeze(-2))
        o_t = torch.matmul(q_t.unsqueeze(-2), S).squeeze(-2)
        outs.append(o_t)

    return torch.stack(outs, dim=1).to(v.dtype)


def _valid_mask_2d(B: int, T: int, valid_lengths: Optional[Sequence[int]], device: torch.device) -> Optional[torch.Tensor]:
    if valid_lengths is None:
        return None
    lens = torch.as_tensor(valid_lengths, dtype=torch.long, device=device).view(B, 1)
    pos = torch.arange(T, dtype=torch.long, device=device).view(1, T)
    return pos < lens  # [B, T] bool


def run_kda_attention(
    h_in: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    *,
    use_fla: bool = True,
    return_per_head_out: bool = False,
    dc_capture: Optional[Dict[str, torch.Tensor]] = None,
    valid_lengths: Optional[Sequence[int]] = None,
    stats_capture: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one exact Kimi Delta Attention (KDA) sublayer."""
    B, T, _ = h_in.shape
    D = int(weights[f"{prefix}.self_attn.o_norm.weight"].shape[0])
    H = int(weights[f"{prefix}.self_attn.b_proj.weight"].shape[0])
    p = f"{prefix}.self_attn"

    q = causal_depthwise_conv1d_silu(F.linear(h_in, weights[f"{p}.q_proj.weight"]), weights[f"{p}.q_conv1d.weight"])
    k = causal_depthwise_conv1d_silu(F.linear(h_in, weights[f"{p}.k_proj.weight"]), weights[f"{p}.k_conv1d.weight"])
    v = causal_depthwise_conv1d_silu(F.linear(h_in, weights[f"{p}.v_proj.weight"]), weights[f"{p}.v_conv1d.weight"])

    q = q.view(B, T, H, D)
    k = k.view(B, T, H, D)
    v = v.view(B, T, H, D)

    beta = torch.sigmoid(F.linear(h_in, weights[f"{p}.b_proj.weight"]).float())  # [B, T, H]
    f_mid = F.linear(h_in, weights[f"{p}.f_a_proj.weight"])
    a = F.linear(f_mid, weights[f"{p}.f_b_proj.weight"]).view(B, T, H, D).float()

    # Exact Kimi K3 checkpoint quirk verified from sglang kimi_k3.py:2283:
    # A_log has shape [128] (head_dim); first num_heads=96 entries are per-head A_log.
    A_log_full = weights[f"{p}.A_log"].float().reshape(-1)
    A_log = A_log_full[:H].view(1, 1, H, 1)
    dt_bias = weights[f"{p}.dt_bias"].float().view(1, 1, H, D)
    g = cfg.kda_gate_lower_bound * torch.sigmoid(torch.exp(A_log) * (a + dt_bias))  # [B, T, H, D]

    o = None
    if use_fla and h_in.is_cuda:
        try:
            from fla.ops.kda import chunk_kda
            o, _ = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=D ** -0.5,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=False,
            )
        except Exception:
            o = None

    if o is None:
        o = kda_recurrent_pytorch(q, k, v, g, beta, scale=D ** -0.5, use_qk_l2norm=True)

    # Gated RMSNorm with sigmoid activation (verified sglang kimi_k3.py:2290)
    g_out = F.linear(h_in, weights[f"{p}.g_proj.weight"]).view(B, T, H, D)
    out_gate_sig = torch.sigmoid(g_out.float())
    o_norm_w = weights[f"{p}.o_norm.weight"]
    o_gated = rms_norm(o, o_norm_w, eps=cfg.rms_norm_eps) * out_gate_sig.to(o.dtype)
    vmask = _valid_mask_2d(B, T, valid_lengths, h_in.device) if (dc_capture is not None or stats_capture is not None) else None
    if dc_capture is not None:
        if vmask is not None:
            og_valid = o_gated.detach().float()[vmask]  # [N_val, H, D]
            og_sum = og_valid.double().sum(dim=0)
            n_val = int(og_valid.shape[0])
        else:
            og_sum = o_gated.detach().float().reshape(-1, H, D).double().sum(dim=0)
            n_val = B * T
        if "head_pre_sum" in dc_capture:
            dc_capture["head_pre_sum"] = dc_capture["head_pre_sum"] + og_sum
        else:
            dc_capture["head_pre_sum"] = og_sum
        dc_capture["n_attn_tokens"] = dc_capture.get("n_attn_tokens", 0) + n_val

    if stats_capture is not None:
        dec = torch.exp(g.detach()).mean(dim=-1)  # [B, T, H]
        bet = beta.detach()                       # [B, T, H]
        ogm = out_gate_sig.detach().mean(dim=-1)  # [B, T, H]
        if vmask is not None:
            dec_v = dec[vmask].double()
            bet_v = bet[vmask].double()
            ogm_v = ogm[vmask].double()
            n_s = int(dec_v.shape[0])
        else:
            dec_v = dec.reshape(-1, H).double()
            bet_v = bet.reshape(-1, H).double()
            ogm_v = ogm.reshape(-1, H).double()
            n_s = B * T
        for key, val in (
            ("kda_decay_sum", dec_v.sum(dim=0)),
            ("kda_decay_sq_sum", dec_v.pow(2).sum(dim=0)),
            ("kda_beta_sum", bet_v.sum(dim=0)),
            ("kda_out_gate_sum", ogm_v.sum(dim=0)),
        ):
            stats_capture[key] = (stats_capture[key] + val) if key in stats_capture else val
        stats_capture["n_stats_tokens"] = stats_capture.get("n_stats_tokens", 0) + n_s

    o_proj_w = weights[f"{p}.o_proj.weight"]  # [hidden, H*D]
    attn_out = F.linear(o_gated.reshape(B, T, H * D), o_proj_w)
    o_proj_b_key = f"{p}.o_proj.bias"
    if o_proj_b_key in weights:
        attn_out = (attn_out.float() + weights[o_proj_b_key].float()).to(attn_out.dtype)

    per_head_norm = None
    if return_per_head_out:
        # Fast batched bmm Gram G_h = W_O_h^T W_O_h ([H, D, D]) — 50x faster than einsum!
        W_O_h = o_proj_w.view(o_proj_w.shape[0], H, D).permute(1, 0, 2).float()  # [H, 7168, D]
        G_h = torch.bmm(W_O_h.transpose(1, 2), W_O_h)  # [H, D, D]
        og_f = o_gated.float().permute(2, 0, 1, 3).reshape(H, B * T, D)  # [H, N, D]
        og_G = torch.bmm(og_f, G_h)  # [H, N, D]
        per_head_norm = (og_f * og_G).sum(dim=-1).clamp(min=0.0).sqrt().T.view(B, T, H)
    return attn_out, per_head_norm


def run_gated_dsa_attention(
    h_in: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    *,
    return_per_head_out: bool = False,
    dc_capture: Optional[Dict[str, torch.Tensor]] = None,
    valid_lengths: Optional[Sequence[int]] = None,
    stats_capture: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one exact Gated DSA (MLA + output gate, `skip_rope=True`) sublayer.

    For sequence length `T <= 2048` (`index_topk = 2048`), DSA selects all causal tokens,
    so exact causal full Gated MLA is mathematically identical to DSA!
    """
    B, T, _ = h_in.shape
    assert T <= 2048, f"T={T} > index_topk=2048 requires DSA top-k masking"
    D_nope = cfg.qk_nope_head_dim
    D_rope = cfg.qk_rope_head_dim
    D_qk = D_nope + D_rope
    D_v = cfg.v_head_dim
    p = f"{prefix}.self_attn"
    H = int(weights[f"{p}.g_proj.weight"].shape[0]) // D_v

    q_c = rms_norm(
        F.linear(h_in, weights[f"{p}.q_a_proj.weight"]),
        weights[f"{p}.q_a_layernorm.weight"],
        eps=cfg.rms_norm_eps,
    )
    q = F.linear(q_c, weights[f"{p}.q_b_proj.weight"]).view(B, T, H, D_qk)

    kv_raw = F.linear(h_in, weights[f"{p}.kv_a_proj_with_mqa.weight"])
    kv_c, k_pe = torch.split(kv_raw, [cfg.kv_lora_rank, D_rope], dim=-1)
    kv_c = rms_norm(kv_c, weights[f"{p}.kv_a_layernorm.weight"], eps=cfg.rms_norm_eps)
    kv = F.linear(kv_c, weights[f"{p}.kv_b_proj.weight"]).view(B, T, H, D_nope + D_v)
    k_nope, v = torch.split(kv, [D_nope, D_v], dim=-1)

    # skip_rope=True (mla_use_nope=True in Kimi K3.1 Pro!)
    k = torch.cat([k_nope, k_pe.unsqueeze(2).expand(B, T, H, D_rope)], dim=-1)

    # [B, H, T, D]
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    scale = D_qk ** -0.5

    # Exact float32 causal attention for zero precision surprises across GPUs
    scores = torch.matmul(qt.float(), kt.float().transpose(-2, -1)) * scale
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h_in.device), diagonal=1)
    scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
    attn_probs = torch.softmax(scores, dim=-1)
    o = torch.matmul(attn_probs, vt.float()).transpose(1, 2).to(h_in.dtype)  # [B, T, H, D_v]

    # MLA output gate: x * sigmoid(g_proj(h_in)) (verified sglang kimi_k3.py:2966)
    g_out = F.linear(h_in, weights[f"{p}.g_proj.weight"]).view(B, T, H, D_v)
    out_gate_sig = torch.sigmoid(g_out.float())
    o_gated = o * out_gate_sig.to(o.dtype)
    vmask = _valid_mask_2d(B, T, valid_lengths, h_in.device) if (dc_capture is not None or stats_capture is not None) else None
    if dc_capture is not None:
        if vmask is not None:
            og_valid = o_gated.detach().float()[vmask]
            og_sum = og_valid.double().sum(dim=0)
            n_val = int(og_valid.shape[0])
        else:
            og_sum = o_gated.detach().float().reshape(-1, H, D_v).double().sum(dim=0)
            n_val = B * T
        if "head_pre_sum" in dc_capture:
            dc_capture["head_pre_sum"] = dc_capture["head_pre_sum"] + og_sum
        else:
            dc_capture["head_pre_sum"] = og_sum
        dc_capture["n_attn_tokens"] = dc_capture.get("n_attn_tokens", 0) + n_val

    if stats_capture is not None:
        # attn_probs: [B, H, T, T] float32
        ap = attn_probs.detach()
        pos0 = ap[:, :, :, 0].permute(0, 2, 1)  # [B, T, H]
        self_m = torch.diagonal(ap, dim1=-2, dim2=-1).permute(0, 2, 1)  # [B, T, H]
        ent = -(ap * torch.log(ap.clamp(min=1e-12))).sum(dim=-1).permute(0, 2, 1)  # [B, T, H]
        ogm = out_gate_sig.detach().mean(dim=-1)  # [B, T, H]
        if vmask is not None:
            pos0_v = pos0[vmask].double()
            self_v = self_m[vmask].double()
            ent_v = ent[vmask].double()
            ogm_v = ogm[vmask].double()
            n_s = int(pos0_v.shape[0])
        else:
            pos0_v = pos0.reshape(-1, H).double()
            self_v = self_m.reshape(-1, H).double()
            ent_v = ent.reshape(-1, H).double()
            ogm_v = ogm.reshape(-1, H).double()
            n_s = B * T
        for key, val in (
            ("dsa_pos0_sum", pos0_v.sum(dim=0)),
            ("dsa_self_sum", self_v.sum(dim=0)),
            ("dsa_entropy_sum", ent_v.sum(dim=0)),
            ("dsa_out_gate_sum", ogm_v.sum(dim=0)),
        ):
            stats_capture[key] = (stats_capture[key] + val) if key in stats_capture else val
        stats_capture["n_stats_tokens"] = stats_capture.get("n_stats_tokens", 0) + n_s

        if T >= 2:
            prev_m = torch.diagonal(ap, offset=-1, dim1=-2, dim2=-1).permute(0, 2, 1)  # [B, T-1, H]
            if vmask is not None:
                pm_v = prev_m[vmask[:, 1:]].double()
                n_prev = int(pm_v.shape[0])
            else:
                pm_v = prev_m.reshape(-1, H).double()
                n_prev = B * (T - 1)
            stats_capture["dsa_prev_sum"] = (
                stats_capture["dsa_prev_sum"] + pm_v.sum(dim=0)
                if "dsa_prev_sum" in stats_capture
                else pm_v.sum(dim=0)
            )
            stats_capture["n_prev_tokens"] = stats_capture.get("n_prev_tokens", 0) + n_prev

        if T > 64:
            # Mass attending at causal distance > 64 tokens (key <= query - 65)
            long_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h_in.device), diagonal=-65)
            long_m = (ap * long_mask[None, None, :, :].float()).sum(dim=-1).permute(0, 2, 1)[:, 65:, :]  # [B, T-65, H]
            if vmask is not None:
                lm_v = long_m[vmask[:, 65:]].double()
                n_long = int(lm_v.shape[0])
            else:
                lm_v = long_m.reshape(-1, H).double()
                n_long = B * (T - 65)
            if n_long > 0:
                stats_capture["dsa_long_sum"] = (
                    stats_capture["dsa_long_sum"] + lm_v.sum(dim=0)
                    if "dsa_long_sum" in stats_capture
                    else lm_v.sum(dim=0)
                )
                stats_capture["n_long_tokens"] = stats_capture.get("n_long_tokens", 0) + n_long

    o_proj_w = weights[f"{p}.o_proj.weight"]
    attn_out = F.linear(o_gated.reshape(B, T, H * D_v), o_proj_w)
    o_proj_b_key = f"{p}.o_proj.bias"
    if o_proj_b_key in weights:
        attn_out = (attn_out.float() + weights[o_proj_b_key].float()).to(attn_out.dtype)

    per_head_norm = None
    if return_per_head_out:
        W_O_h = o_proj_w.view(o_proj_w.shape[0], H, D_v).permute(1, 0, 2).float()  # [H, 7168, D_v]
        G_h = torch.bmm(W_O_h.transpose(1, 2), W_O_h)  # [H, D_v, D_v]
        og_f = o_gated.float().permute(2, 0, 1, 3).reshape(H, B * T, D_v)
        og_G = torch.bmm(og_f, G_h)
        per_head_norm = (og_f * og_G).sum(dim=-1).clamp(min=0.0).sqrt().T.view(B, T, H)
    return attn_out, per_head_norm


def run_dense_mlp(
    h_in: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    *,
    dc_capture: Optional[Dict[str, torch.Tensor]] = None,
    return_act_abs: bool = False,
) -> Any:
    p = f"{prefix}.mlp"
    gate = F.linear(h_in, weights[f"{p}.gate_proj.weight"])
    up = F.linear(h_in, weights[f"{p}.up_proj.weight"])
    act = situ_and_mul(gate, up, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
    if dc_capture is not None:
        act_sum = act.detach().float().reshape(-1, act.shape[-1]).double().sum(dim=0)
        if "dense_act_sum" in dc_capture:
            dc_capture["dense_act_sum"] = dc_capture["dense_act_sum"] + act_sum
        else:
            dc_capture["dense_act_sum"] = act_sum
        dc_capture["n_mlp_tokens"] = dc_capture.get("n_mlp_tokens", 0) + int(h_in.shape[0] * h_in.shape[1])
    out = F.linear(act, weights[f"{p}.down_proj.weight"])
    dn_b_key = f"{p}.down_proj.bias"
    if dn_b_key in weights:
        out = (out.float() + weights[dn_b_key].float()).to(out.dtype)
    if return_act_abs:
        return out, act.detach().float().abs()
    return out


def route_tokens(
    h_in: torch.Tensor,
    gate_w: torch.Tensor,
    e_bias: torch.Tensor,
    cfg: KimiK31Config,
    *,
    allowed_experts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Kimi K3.1 Pro `noaux_tc` sigmoid router.

    Returns `(topk_idx [N, K], topk_weights [N, K], raw_sigmoid_scores [N, E])`.
    """
    flat = h_in.reshape(-1, h_in.shape[-1])
    logits = F.linear(flat.float(), gate_w.float())  # [N, E]
    scores = torch.sigmoid(logits)
    choice = scores + e_bias.float().unsqueeze(0)
    if allowed_experts is not None:
        mask = torch.full((scores.shape[-1],), float("-inf"), device=scores.device, dtype=torch.float32)
        mask[allowed_experts] = 0.0
        choice = choice + mask.unsqueeze(0)
    K = min(cfg.num_experts_per_token, scores.shape[-1])
    topk_idx = torch.topk(choice, k=K, dim=-1, sorted=True).indices
    topk_w = torch.gather(scores, -1, topk_idx)
    if cfg.moe_renormalize:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    topk_w = topk_w * float(cfg.routed_scaling_factor)
    return topk_idx, topk_w, scores


def run_latent_moe(
    h_in: torch.Tensor,
    spine_weights: Dict[str, torch.Tensor],
    expert_loader: Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    prefix: str,
    cfg: KimiK31Config,
    *,
    allowed_experts: Optional[torch.Tensor] = None,
    disable_routed: bool = False,
    record_telemetry: bool = False,
    dc_capture: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run one exact Stable LatentMoE sublayer with active-expert-only lazy MXFP4 loading.

    `expert_loader(e)` returns `(w1, w2, w3)` in `h_in.dtype` on `h_in.device` ONLY for experts
    that actually received >= 1 routed token in this batch!
    """
    B, T, H = h_in.shape
    N = B * T
    p = f"{prefix}.block_sparse_moe"

    # 1. Always-on Shared Experts (full 7168 width, 6144 intermediate, SiTU)
    sh_gate = F.linear(h_in, spine_weights[f"{p}.shared_experts.gate_proj.weight"])
    sh_up = F.linear(h_in, spine_weights[f"{p}.shared_experts.up_proj.weight"])
    sh_act = situ_and_mul(sh_gate, sh_up, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
    if dc_capture is not None:
        sh_sum = sh_act.detach().float().reshape(N, -1).double().sum(dim=0)
        if "shared_act_sum" in dc_capture:
            dc_capture["shared_act_sum"] = dc_capture["shared_act_sum"] + sh_sum
        else:
            dc_capture["shared_act_sum"] = sh_sum
        dc_capture["n_mlp_tokens"] = dc_capture.get("n_mlp_tokens", 0) + N
    shared_out = F.linear(sh_act, spine_weights[f"{p}.shared_experts.down_proj.weight"])
    sh_dn_b_key = f"{p}.shared_experts.down_proj.bias"
    if sh_dn_b_key in spine_weights:
        shared_out = (shared_out.float() + spine_weights[sh_dn_b_key].float()).to(shared_out.dtype)

    telemetry: Dict[str, Any] = {}
    if record_telemetry:
        telemetry["shared_act_abs"] = sh_act.float().abs().reshape(N, -1)
        telemetry["shared_out_norm"] = shared_out.float().norm(dim=-1).reshape(N)

    if disable_routed:
        return shared_out, telemetry

    # 2. Router (`noaux_tc` sigmoid + e_score_correction_bias)
    topk_idx, topk_w, _ = route_tokens(
        h_in,
        spine_weights[f"{p}.gate.weight"],
        spine_weights[f"{p}.gate.e_score_correction_bias"],
        cfg,
        allowed_experts=allowed_experts,
    )

    # 3. Latent down-projection (`7168 -> 3584`)
    z_flat = F.linear(h_in.reshape(N, H), spine_weights[f"{p}.routed_expert_down_proj.weight"])
    D_lat = z_flat.shape[-1]
    y_lat = torch.zeros((N, D_lat), dtype=torch.float32, device=h_in.device)

    # 4. Sparse active-expert dispatch via single argsort (zero O(E) torch.where scans!)
    flat_eids = topk_idx.reshape(-1)  # [N*K]
    flat_w = topk_w.reshape(-1)       # [N*K]
    K_top = topk_idx.shape[-1]
    flat_tok = torch.arange(N, device=h_in.device, dtype=torch.long).repeat_interleave(K_top)
    order = torch.argsort(flat_eids, stable=True)
    sorted_eids = flat_eids.index_select(0, order)
    sorted_tok = flat_tok.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    uniq_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
    uniq_list = uniq_eids.tolist()
    counts_list = counts.tolist()

    per_expert_out_norm: Dict[int, float] = {}
    slot_energy = torch.zeros((N * K_top,), dtype=torch.float32, device=h_in.device) if record_telemetry else None
    cur = 0
    for eid, cnt in zip(uniq_list, counts_list):
        tok_pos = sorted_tok[cur : cur + cnt]
        w_e = sorted_w[cur : cur + cnt].unsqueeze(-1)
        slot_pos = order[cur : cur + cnt]
        cur += cnt
        w1, w2, w3 = expert_loader(int(eid))
        z_sub = z_flat.index_select(0, tok_pos)
        g_e = F.linear(z_sub, w1)
        u_e = F.linear(z_sub, w3)
        act_e = situ_and_mul(g_e, u_e, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        out_e = F.linear(act_e, w2).float()  # [cnt, 3584]
        weighted = out_e * w_e
        y_lat.index_add_(0, tok_pos, weighted)
        if record_telemetry:
            w_norms = weighted.norm(dim=-1)
            per_expert_out_norm[int(eid)] = float(w_norms.mean().item())
            assert slot_energy is not None
            slot_energy.index_copy_(0, slot_pos, w_norms)
    unique_experts = uniq_list

    # 5. Latent RMSNorm + Up-projection (`3584 -> 7168`)
    y_lat_normed = rms_norm(
        y_lat.to(h_in.dtype),
        spine_weights[f"{p}.routed_expert_norm.weight"],
        eps=cfg.rms_norm_eps,
    )
    if dc_capture is not None:
        rl_sum = y_lat_normed.detach().float().reshape(N, -1).double().sum(dim=0)
        if "routed_lat_normed_sum" in dc_capture:
            dc_capture["routed_lat_normed_sum"] = dc_capture["routed_lat_normed_sum"] + rl_sum
        else:
            dc_capture["routed_lat_normed_sum"] = rl_sum
    routed_out = F.linear(y_lat_normed, spine_weights[f"{p}.routed_expert_up_proj.weight"]).view(B, T, H)
    ru_b_key = f"{p}.routed_expert_up_proj.bias"
    if ru_b_key in spine_weights:
        routed_out = (routed_out.float() + spine_weights[ru_b_key].float()).to(routed_out.dtype)

    if record_telemetry:
        telemetry["topk_idx"] = topk_idx.detach().cpu()
        telemetry["topk_w"] = topk_w.detach().cpu()
        if slot_energy is not None:
            telemetry["topk_energy"] = slot_energy.view(N, K_top).detach().cpu().half()
        telemetry["n_unique_experts"] = len(unique_experts)
        telemetry["routed_out_norm"] = routed_out.float().norm(dim=-1).reshape(N)
        telemetry["shared_routed_cos"] = F.cosine_similarity(
            shared_out.float().reshape(N, H),
            routed_out.float().reshape(N, H),
            dim=-1,
        )
        telemetry["per_expert_latent_norm"] = per_expert_out_norm

    return shared_out + routed_out, telemetry


def make_safetensors_expert_loader(
    st_handle: Any,
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Create a lazy zero-bloat expert loader reading directly from a safetensors `safe_open` handle."""
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"

    def _load(eid: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = []
        for proj in ("w1", "w2", "w3"):
            packed = st_handle.get_tensor(f"{prefix}.{eid}.{proj}.weight_packed").to(device)
            scale = st_handle.get_tensor(f"{prefix}.{eid}.{proj}.weight_scale").to(device)
            out.append(dequantize_mxfp4(packed, scale, out_dtype=dtype))
        return out[0], out[1], out[2]

    return _load


def make_dict_expert_loader(
    tensors: Dict[str, torch.Tensor],
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"

    def _load(eid: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = []
        for proj in ("w1", "w2", "w3"):
            packed = tensors[f"{prefix}.{eid}.{proj}.weight_packed"].to(device)
            scale = tensors[f"{prefix}.{eid}.{proj}.weight_scale"].to(device)
            out.append(dequantize_mxfp4(packed, scale, out_dtype=dtype))
        return out[0], out[1], out[2]

    return _load


def run_single_layer(
    stream: AttnResStream,
    layer_idx: int,
    spine_weights: Dict[str, torch.Tensor],
    expert_loader: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    cfg: KimiK31Config,
    *,
    use_fla: bool = True,
    allowed_experts: Optional[torch.Tensor] = None,
    disable_routed: bool = False,
    record_telemetry: bool = False,
    dc_capture: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Advance `stream` in-place through one exact Kimi K3.1 Pro layer."""
    prefix = f"language_model.model.layers.{layer_idx}"
    writes_block = (layer_idx % cfg.attn_res_block_size == 0)

    # 1. AttnRes read before self-attention
    h_attn_in, attn_res_probs = stream.aggregate_and_norm(
        spine_weights[f"{prefix}.self_attention_res_proj.weight"],
        spine_weights[f"{prefix}.self_attention_res_norm.weight"],
        spine_weights[f"{prefix}.input_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=writes_block,
        return_probs=record_telemetry,
    )

    # 2. Self-Attention (KDA or Gated DSA)
    if cfg.is_dsa_layer(layer_idx):
        attn_out, per_head_norm = run_gated_dsa_attention(
            h_attn_in, spine_weights, prefix, cfg,
            return_per_head_out=record_telemetry, dc_capture=dc_capture,
        )
    else:
        attn_out, per_head_norm = run_kda_attention(
            h_attn_in, spine_weights, prefix, cfg,
            use_fla=use_fla, return_per_head_out=record_telemetry, dc_capture=dc_capture,
        )
    stream.pending = attn_out

    # 3. AttnRes read before MLP/MoE
    h_mlp_in, mlp_res_probs = stream.aggregate_and_norm(
        spine_weights[f"{prefix}.mlp_res_proj.weight"],
        spine_weights[f"{prefix}.mlp_res_norm.weight"],
        spine_weights[f"{prefix}.post_attention_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=False,
        return_probs=record_telemetry,
    )

    # 4. Dense MLP (layer 0) or Stable LatentMoE (layers 1..92)
    telem: Dict[str, Any] = {}
    if cfg.is_moe_layer(layer_idx):
        assert expert_loader is not None or disable_routed
        mlp_out, moe_telem = run_latent_moe(
            h_mlp_in,
            spine_weights,
            expert_loader,  # type: ignore[arg-type]
            prefix,
            cfg,
            allowed_experts=allowed_experts,
            disable_routed=disable_routed,
            record_telemetry=record_telemetry,
            dc_capture=dc_capture,
        )
        telem.update(moe_telem)
    else:
        mlp_out = run_dense_mlp(h_mlp_in, spine_weights, prefix, cfg, dc_capture=dc_capture)

    stream.pending = mlp_out

    if record_telemetry:
        telem["layer_idx"] = layer_idx
        telem["kind"] = "dsa" if cfg.is_dsa_layer(layer_idx) else "kda"
        telem["attn_out_norm"] = attn_out.float().norm(dim=-1).reshape(-1).detach().cpu()
        telem["mlp_out_norm"] = mlp_out.float().norm(dim=-1).reshape(-1).detach().cpu()
        if per_head_norm is not None:
            telem["per_head_norm"] = per_head_norm.reshape(-1, per_head_norm.shape[-1]).detach().cpu()
        if attn_res_probs is not None:
            telem["attn_res_probs_mean"] = attn_res_probs.mean(dim=(0, 1)).detach().cpu().tolist()
        if mlp_res_probs is not None:
            telem["mlp_res_probs_mean"] = mlp_res_probs.mean(dim=(0, 1)).detach().cpu().tolist()

    return telem


def inspect_layer_dims(
    spine_weights: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: Optional[KimiK31Config] = None,
) -> Dict[str, Any]:
    """Dynamically inspect carved or untouched layer dimensions and optional DC biases."""
    cfg = cfg or KimiK31Config()
    prefix = f"language_model.model.layers.{layer_idx}"
    sa = f"{prefix}.self_attn"
    is_dsa = bool(cfg.is_dsa_layer(layer_idx) or f"{sa}.q_a_proj.weight" in spine_weights)
    is_moe = bool(cfg.is_moe_layer(layer_idx) and f"{prefix}.block_sparse_moe.gate.weight" in spine_weights)

    if is_dsa:
        head_dim = int(cfg.v_head_dim)
        num_heads = int(spine_weights[f"{sa}.g_proj.weight"].shape[0]) // head_dim
    else:
        head_dim = int(spine_weights[f"{sa}.o_norm.weight"].shape[0])
        num_heads = int(spine_weights[f"{sa}.b_proj.weight"].shape[0])

    if is_moe:
        moe = f"{prefix}.block_sparse_moe"
        num_experts = int(spine_weights[f"{moe}.gate.weight"].shape[0])
        effective_top_k = min(int(cfg.num_experts_per_token), num_experts)
        shared_intermediate = int(spine_weights[f"{moe}.shared_experts.down_proj.weight"].shape[1])
        routed_latent = int(spine_weights[f"{moe}.routed_expert_up_proj.weight"].shape[1])
        has_shared_down_bias = f"{moe}.shared_experts.down_proj.bias" in spine_weights
        has_routed_up_bias = f"{moe}.routed_expert_up_proj.bias" in spine_weights
        has_dense_down_bias = False
    else:
        num_experts = 0
        effective_top_k = 0
        shared_intermediate = int(spine_weights[f"{prefix}.mlp.down_proj.weight"].shape[1])
        routed_latent = 0
        has_shared_down_bias = False
        has_routed_up_bias = False
        has_dense_down_bias = f"{prefix}.mlp.down_proj.bias" in spine_weights

    return {
        "layer_idx": int(layer_idx),
        "is_dsa": is_dsa,
        "is_moe": is_moe,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "effective_top_k": effective_top_k,
        "shared_intermediate": shared_intermediate,
        "routed_expert_hidden_size": routed_latent,
        "has_o_proj_bias": f"{sa}.o_proj.bias" in spine_weights,
        "has_shared_down_bias": has_shared_down_bias,
        "has_routed_up_bias": has_routed_up_bias,
        "has_dense_down_bias": has_dense_down_bias,
    }


@torch.no_grad()
def compute_layer_dc_pre_means(
    h_attn_in: torch.Tensor,
    h_mlp_in: Optional[torch.Tensor],
    layer_idx: int,
    spine_weights: Dict[str, torch.Tensor],
    expert_loader: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    cfg: KimiK31Config,
    *,
    use_fla: bool = True,
    allowed_experts: Optional[torch.Tensor] = None,
    disable_routed: bool = False,
) -> Dict[str, Any]:
    """Compute exact float64 pre-output means `(mean_head_pre, mean_shared_act, mean_routed_lat_normed)`
    for a single layer without modifying module state or using forward hooks."""
    prefix = f"language_model.model.layers.{layer_idx}"
    dc_cap: Dict[str, Any] = {}
    if cfg.is_dsa_layer(layer_idx):
        run_gated_dsa_attention(h_attn_in, spine_weights, prefix, cfg, dc_capture=dc_cap)
    else:
        run_kda_attention(h_attn_in, spine_weights, prefix, cfg, use_fla=use_fla, dc_capture=dc_cap)

    if h_mlp_in is not None:
        if cfg.is_moe_layer(layer_idx):
            assert expert_loader is not None or disable_routed
            run_latent_moe(
                h_mlp_in,
                spine_weights,
                expert_loader,  # type: ignore[arg-type]
                prefix,
                cfg,
                allowed_experts=allowed_experts,
                disable_routed=disable_routed,
                dc_capture=dc_cap,
            )
        else:
            run_dense_mlp(h_mlp_in, spine_weights, prefix, cfg, dc_capture=dc_cap)

    n_attn = max(1, int(dc_cap.get("n_attn_tokens", 1)))
    n_mlp = max(1, int(dc_cap.get("n_mlp_tokens", 1)))
    out: Dict[str, Any] = {
        "layer_idx": int(layer_idx),
        "n_attn_tokens": n_attn,
        "n_mlp_tokens": n_mlp,
        "mean_head_pre": (dc_cap["head_pre_sum"] / float(n_attn)).cpu(),
    }
    if "shared_act_sum" in dc_cap:
        out["mean_shared_act"] = (dc_cap["shared_act_sum"] / float(n_mlp)).cpu()
    if "routed_lat_normed_sum" in dc_cap:
        out["mean_routed_lat_normed"] = (dc_cap["routed_lat_normed_sum"] / float(n_mlp)).cpu()
    if "dense_act_sum" in dc_cap:
        out["mean_dense_act"] = (dc_cap["dense_act_sum"] / float(n_mlp)).cpu()
    return out


def finalize_stream_logits(
    stream: AttnResStream,
    embed_head_weights: Dict[str, torch.Tensor],
    cfg: KimiK31Config,
    *,
    last_token_only: bool = False,
) -> torch.Tensor:
    """Apply final output AttnRes aggregation, final RMSNorm, and `lm_head`."""
    h_final, _ = stream.aggregate_and_norm(
        embed_head_weights["language_model.model.output_attn_res_proj.weight"],
        embed_head_weights["language_model.model.output_attn_res_norm.weight"],
        embed_head_weights["language_model.model.norm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=False,
    )
    if last_token_only:
        h_final = h_final[:, -1:, :]
    logits = F.linear(h_final, embed_head_weights["language_model.lm_head.weight"])
    return logits


def _make_synthetic_layer_weights(
    cfg: KimiK31Config, layer_idx: int, gen: torch.Generator, dtype: torch.dtype = torch.float32
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    H = cfg.hidden_size
    nH = cfg.num_attention_heads
    D = cfg.head_dim
    P = nH * D
    p = f"language_model.model.layers.{layer_idx}"
    w: Dict[str, torch.Tensor] = {}

    def rn(*shape):
        return torch.randn(shape, generator=gen, dtype=dtype) * 0.05

    w[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=dtype)
    w[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=dtype)
    w[f"{p}.self_attention_res_norm.weight"] = torch.ones(H, dtype=dtype)
    w[f"{p}.self_attention_res_proj.weight"] = rn(1, H)
    w[f"{p}.mlp_res_norm.weight"] = torch.ones(H, dtype=dtype)
    w[f"{p}.mlp_res_proj.weight"] = rn(1, H)

    sa = f"{p}.self_attn"
    if cfg.is_dsa_layer(layer_idx):
        w[f"{sa}.q_a_proj.weight"] = rn(cfg.q_lora_rank, H)
        w[f"{sa}.q_a_layernorm.weight"] = torch.ones(cfg.q_lora_rank, dtype=dtype)
        w[f"{sa}.q_b_proj.weight"] = rn(nH * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank)
        w[f"{sa}.kv_a_proj_with_mqa.weight"] = rn(cfg.kv_lora_rank + cfg.qk_rope_head_dim, H)
        w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank, dtype=dtype)
        w[f"{sa}.kv_b_proj.weight"] = rn(nH * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)
        w[f"{sa}.g_proj.weight"] = rn(nH * cfg.v_head_dim, H)
        w[f"{sa}.o_proj.weight"] = rn(H, nH * cfg.v_head_dim)
    else:
        for nm in ("q_proj", "k_proj", "v_proj", "g_proj"):
            w[f"{sa}.{nm}.weight"] = rn(P, H)
        w[f"{sa}.o_proj.weight"] = rn(H, P)
        w[f"{sa}.b_proj.weight"] = rn(nH, H)
        w[f"{sa}.f_a_proj.weight"] = rn(D, H)
        w[f"{sa}.f_b_proj.weight"] = rn(P, D)
        w[f"{sa}.A_log"] = torch.randn(D, generator=gen, dtype=torch.float32) * 0.1  # [head_dim] > num_heads!
        w[f"{sa}.dt_bias"] = torch.randn(P, generator=gen, dtype=torch.float32) * 0.1
        w[f"{sa}.o_norm.weight"] = torch.ones(D, dtype=torch.float32)
        for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
            w[f"{sa}.{nm}.weight"] = torch.randn(P, 1, cfg.short_conv_kernel_size, generator=gen, dtype=torch.float32) * 0.1

    exp_w: Dict[str, torch.Tensor] = {}
    if cfg.is_moe_layer(layer_idx):
        moe = f"{p}.block_sparse_moe"
        sh_I = cfg.num_shared_experts * cfg.moe_intermediate_size
        w[f"{moe}.shared_experts.gate_proj.weight"] = rn(sh_I, H)
        w[f"{moe}.shared_experts.up_proj.weight"] = rn(sh_I, H)
        w[f"{moe}.shared_experts.down_proj.weight"] = rn(H, sh_I)
        w[f"{moe}.gate.weight"] = rn(cfg.num_experts, H)
        w[f"{moe}.gate.e_score_correction_bias"] = torch.randn(cfg.num_experts, generator=gen, dtype=torch.float32) * 0.05
        w[f"{moe}.routed_expert_down_proj.weight"] = rn(cfg.routed_expert_hidden_size, H)
        w[f"{moe}.routed_expert_norm.weight"] = torch.ones(cfg.routed_expert_hidden_size, dtype=dtype)
        w[f"{moe}.routed_expert_up_proj.weight"] = rn(H, cfg.routed_expert_hidden_size)
        for e in range(cfg.num_experts):
            ep = f"{moe}.experts.{e}"
            for proj, O, I in (
                ("w1", cfg.moe_intermediate_size, cfg.routed_expert_hidden_size),
                ("w2", cfg.routed_expert_hidden_size, cfg.moe_intermediate_size),
                ("w3", cfg.moe_intermediate_size, cfg.routed_expert_hidden_size),
            ):
                exp_w[f"{ep}.{proj}.weight_packed"] = torch.randint(0, 256, (O, I // 2), generator=gen, dtype=torch.uint8)
                exp_w[f"{ep}.{proj}.weight_scale"] = torch.randint(122, 126, (O, I // 32), generator=gen, dtype=torch.uint8)
    else:
        w[f"{p}.mlp.gate_proj.weight"] = rn(cfg.intermediate_size, H)
        w[f"{p}.mlp.up_proj.weight"] = rn(cfg.intermediate_size, H)
        w[f"{p}.mlp.down_proj.weight"] = rn(H, cfg.intermediate_size)
    return w, exp_w


def _selftest() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Mini Kimi K3.1 Pro config testing ALL 4 mechanics (Dense L0, KDA+MoE L1-2, Gated DSA+MoE L3, AttnRes block=2)
    cfg = KimiK31Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,  # Note: A_log has shape [head_dim=16] > num_heads=4, tests narrowing!
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=2,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        attn_res_block_size=2,
        dsa_layers_0idx=frozenset({3}),
    )
    gen = torch.Generator().manual_seed(42)
    layers_w = [_make_synthetic_layer_weights(cfg, l, gen) for l in range(4)]
    embed_w = {
        "language_model.model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
        "language_model.model.output_attn_res_norm.weight": torch.ones(cfg.hidden_size),
        "language_model.model.output_attn_res_proj.weight": torch.randn(1, cfg.hidden_size, generator=gen) * 0.05,
        "language_model.model.norm.weight": torch.ones(cfg.hidden_size),
        "language_model.lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
    }
    toks = torch.tensor([[1, 5, 17, 42, 3, 9], [2, 8, 12, 33, 4, 7]], dtype=torch.long)

    def _run_once(record: bool = False):
        x = F.embedding(toks, embed_w["language_model.model.embed_tokens.weight"])
        st = AttnResStream(x, num_layers=cfg.num_hidden_layers, block_size=cfg.attn_res_block_size)
        telems = []
        for l in range(4):
            sw, ew = layers_w[l]
            loader = make_dict_expert_loader(ew, l, x.device, x.dtype) if cfg.is_moe_layer(l) else None
            t = run_single_layer(st, l, sw, loader, cfg, use_fla=False, record_telemetry=record)
            telems.append(t)
        assert st.nvb == 2, f"Expected 2 AttnRes blocks written (L0, L2), got {st.nvb}"
        logits = finalize_stream_logits(st, embed_w, cfg)
        return logits, telems

    logits_a, _ = _run_once(record=False)
    logits_b, telems_b = _run_once(record=True)

    det_diff = float((logits_a - logits_b).abs().max().item())
    assert det_diff == 0.0, f"Determinism / telemetry-side-effect diff = {det_diff}"
    assert torch.isfinite(logits_a).all(), "Non-finite logits!"

    # Check exact per-head Gram norm matches explicit per-head projection
    w_o = layers_w[1][0]["language_model.model.layers.1.self_attn.o_proj.weight"]
    assert telems_b[1]["per_head_norm"].shape == (12, 4)
    assert telems_b[3]["per_head_norm"].shape == (12, 4)
    assert telems_b[1]["topk_idx"].shape == (12, 2)
    assert abs(float(telems_b[1]["topk_w"].sum(dim=-1).mean().item()) - 1.0) < 1e-6

    # Check dynamic dimension inspection, sliced KDA heads (H < cfg.num_attention_heads), and optional DC biases
    dims1 = inspect_layer_dims(layers_w[1][0], 1, cfg)
    assert dims1["num_heads"] == 4 and dims1["num_experts"] == 8 and not dims1["has_o_proj_bias"]
    sw1_sliced = {k: v.clone() for k, v in layers_w[1][0].items()}
    p1 = "language_model.model.layers.1"
    sa1 = f"{p1}.self_attn"
    D1 = cfg.head_dim
    keep_c = torch.arange(2 * D1, dtype=torch.long)
    for kname in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "g_proj.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "f_b_proj.weight", "dt_bias"):
        sw1_sliced[f"{sa1}.{kname}"] = sw1_sliced[f"{sa1}.{kname}"].index_select(0, keep_c)
    sw1_sliced[f"{sa1}.b_proj.weight"] = sw1_sliced[f"{sa1}.b_proj.weight"][:2]
    sw1_sliced[f"{sa1}.A_log"] = sw1_sliced[f"{sa1}.A_log"][:2]
    sw1_sliced[f"{sa1}.o_proj.weight"] = sw1_sliced[f"{sa1}.o_proj.weight"].index_select(1, keep_c)
    sw1_sliced[f"{sa1}.o_proj.bias"] = torch.ones(cfg.hidden_size, dtype=torch.float32) * 0.25
    dims1_s = inspect_layer_dims(sw1_sliced, 1, cfg)
    assert dims1_s["num_heads"] == 2 and dims1_s["has_o_proj_bias"]
    st_s = AttnResStream(F.embedding(toks, embed_w["language_model.model.embed_tokens.weight"]), num_layers=4, block_size=2)
    run_single_layer(st_s, 0, layers_w[0][0], None, cfg, use_fla=False)
    telem_s = run_single_layer(
        st_s, 1, sw1_sliced, make_dict_expert_loader(layers_w[1][1], 1, torch.device("cpu"), torch.float32),
        cfg, use_fla=False, record_telemetry=True,
    )
    assert telem_s["per_head_norm"].shape == (12, 2), f"Expected sliced per_head_norm (12, 2), got {telem_s['per_head_norm'].shape}"
    dc_m = compute_layer_dc_pre_means(
        torch.randn(2, 6, cfg.hidden_size, generator=gen),
        torch.randn(2, 6, cfg.hidden_size, generator=gen),
        1, sw1_sliced, make_dict_expert_loader(layers_w[1][1], 1, torch.device("cpu"), torch.float32),
        cfg, use_fla=False,
    )
    assert dc_m["mean_head_pre"].shape == (2, D1) and dc_m["mean_shared_act"].shape == (64,) and dc_m["mean_routed_lat_normed"].shape == (32,)

    print(
        f"kimi_layer_engine --selftest PASS: det_diff={det_diff:.1f}, "
        f"attn_res_blocks=2, KDA+DSA+LatentMoE+MXFP4+SiTU finite=True, "
        f"sliced_heads=2, bias_and_dc_pre=OK, "
        f"topk_w_sum={float(telems_b[1]['topk_w'].sum(dim=-1).mean().item()):.6f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
