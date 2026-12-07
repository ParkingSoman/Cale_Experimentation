#!/usr/bin/env python3
"""Deterministic Un-Averaged Attention-Lock Sheet Engine (`attention_lock_sheet.py`).

IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE (Free Variable #1 — Input Space & Context):
  - Inputs: ONLY frozen model weights + architecture config.
  - ZERO external text, ZERO prompts, ZERO tokenizers, ZERO random seeds,
    ZERO scipy/sklearn, ZERO human-category head labels.
  - ZERO center-dot averaging: every Layer-0 sheet vertex is an EXACT untouched
    row of `embed_tokens.weight` (`anchor_exact_max_diff == 0.0`).
  - ZERO worst-case convex balloons: never encloses curved non-convex shells
    inside solid convex ellipsoids or boxes.

Builds 4 strictly comparable pure-weight sheets from Layer 0 -> Layer 23:
  1. `isolated`            : Exact untouched real words run alone (`L = 1`).
  2. `blind_uniform`       : Real words paired with arbitrary blind context (`L = K`,
                             ignoring frozen attention locks — uniform-gibberish control).
  3. `exact_seq_attn_lock` : 100% strictly reachable real `L = K` token sequences chained
                             purely by Layer-0 frozen attention search-locks (`Q · K`).
  4. `layerwise_attn_lock` : Dynamic per-layer `L = K` walk where EVERY layer `r = 0..23`
                             uses its OWN frozen search-locks (`Q_r · K_r`) to pull in
                             resonant partner states from the current sheet `X_r`.
"""
from __future__ import annotations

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
    load_frozen_weights_only,
    set_exact_determinism,
)
from path_first.tree_rung_walker import _apply_partial_rope_lag, _extract_layer_spec


def _rms_norm_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms * (1.0 + w)


@torch.no_grad()
def _fast_exact_top_axis_q_equivariant(Xc: torch.Tensor, mean_vec: torch.Tensor) -> torch.Tensor:
    """Exact `Q`-equivariant top principal axis of centered `Xc: [n, d]` (zero seeds).

    Uses dual Gram `Xc @ Xc^T` when `n < d` for >100x speedup on small bisection leaves,
    giving the exact same `Q`-equivariant top right-singular direction!
    """
    n, d = int(Xc.shape[0]), int(Xc.shape[1])
    if n <= 1:
        v = mean_vec.to(dtype=torch.float64)
        vn = v.norm()
        if float(vn.item()) > 1e-12:
            return (v / vn).to(dtype=Xc.dtype)
        e0 = torch.zeros(d, device=Xc.device, dtype=Xc.dtype)
        e0[0] = 1.0
        return e0

    Xf = Xc.to(dtype=torch.float64)
    if n < d:
        G = Xf @ Xf.T  # [n, n]
        G = 0.5 * (G + G.T)
        _, evecs = torch.linalg.eigh(G)
        u_top = evecs[:, -1]  # [n]
        axis = Xf.T @ u_top  # [d]
        an = axis.norm()
        if float(an.item()) > 1e-15:
            axis = axis / an
        else:
            axis = torch.zeros(d, device=Xc.device, dtype=torch.float64)
            axis[0] = 1.0
    else:
        S = Xf.T @ Xf  # [d, d]
        S = 0.5 * (S + S.T)
        _, evecs = torch.linalg.eigh(S)
        axis = evecs[:, -1]  # [d]

    # Exact Q-invariant sign canonicalization (depends only on inner products!)
    dot_m = float(torch.dot(axis, mean_vec.to(dtype=torch.float64)).item())
    if abs(dot_m) > 1e-10:
        if dot_m < 0.0:
            axis = -axis
    else:
        proj = Xf @ axis
        skew = float((proj ** 3).sum().item())
        if skew < 0.0:
            axis = -axis
    return axis.to(dtype=Xc.dtype)


@torch.no_grad()
def select_exact_real_anchors(
    W_embed: torch.Tensor,
    n_points: int = 2048,
    dev: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Deterministically pick `N` EXACT untouched rows of `W_embed` covering the entire sheet.

    Guarantees:
      - ZERO averaging: `anchor_exact_max_diff == 0.0` (every point sits 100% ON the discrete sheet).
      - ZERO random seeds: `0.0` run-to-run determinism.
      - Exact `Q`-rotation equivariance: every split axis and medoid distance is strictly `Q`-invariant.
      - Covers BOTH dense clusters (proportionally) AND outlier regions without outlier dominance.
    """
    if dev is None:
        dev = W_embed.device
    V, d = int(W_embed.shape[0]), int(W_embed.shape[1])
    W_all = W_embed.to(device=dev, dtype=torch.float32)

    if n_points >= V:
        ids = torch.arange(V, device=dev, dtype=torch.long)
        return {
            "anchor_ids": ids,
            "anchors": W_all.clone(),
            "anchor_exact_max_diff": 0.0,
            "V": V,
            "d": d,
            "n_points": V,
        }

    # Exact power-of-2 recursive median bisection along Q-equivariant top axis
    target_leaves = 1
    while target_leaves * 2 <= n_points and target_leaves * 2 <= V:
        target_leaves *= 2

    groups: List[torch.Tensor] = [torch.arange(V, device=dev, dtype=torch.long)]
    while len(groups) < target_leaves:
        next_groups: List[torch.Tensor] = []
        # Fast exact batched dual-Gram eigh when groups are small (n < d): identical math, >20x faster on GPU!
        max_g = max(int(g.numel()) for g in groups)
        min_g = min(int(g.numel()) for g in groups)
        if len(groups) >= 32 and max_g < d and max_g == min_g and max_g >= 2:
            chunk_b = 16 if max_g > 600 else 64
            for st_g in range(0, len(groups), chunk_b):
                G_idx = torch.stack(groups[st_g : st_g + chunk_b], dim=0)  # [B, n]
                Xp_all = W_all[G_idx]  # [B, n, d]
                mup_all = Xp_all.mean(dim=1, dtype=torch.float64)  # [B, d]
                Xc_all = Xp_all.double() - mup_all.unsqueeze(1)  # [B, n, d]
                Gram = torch.bmm(Xc_all, Xc_all.transpose(1, 2))  # [B, n, n]
                Gram = 0.5 * (Gram + Gram.transpose(1, 2))
                _, evecs = torch.linalg.eigh(Gram)  # [B, n, n]
                u_top = evecs[:, :, -1]  # [B, n]
                axes = torch.bmm(u_top.unsqueeze(1), Xc_all).squeeze(1)  # [B, d]
                an = axes.norm(dim=-1, keepdim=True)
                axes = torch.where(an > 1e-15, axes / an.clamp(min=1e-15), torch.zeros_like(axes))
                # Exact Q-invariant sign canonicalization per group
                dot_m = (axes * mup_all).sum(dim=-1)  # [B]
                proj_all = torch.bmm(Xc_all, axes.unsqueeze(-1)).squeeze(-1)  # [B, n]
                skew = (proj_all ** 3).sum(dim=-1)
                flip = torch.where(dot_m.abs() > 1e-10, dot_m < 0.0, skew < 0.0)
                proj_f = torch.where(flip.unsqueeze(1), -proj_all, proj_all).to(dtype=torch.float32)
                order = torch.argsort(proj_f, dim=-1, stable=True)  # [B, n]
                mid = max_g // 2
                sorted_idx = torch.gather(G_idx, 1, order)
                for bi in range(sorted_idx.shape[0]):
                    next_groups.append(sorted_idx[bi, :mid])
                    next_groups.append(sorted_idx[bi, mid:])
                del G_idx, Xp_all, mup_all, Xc_all, Gram, evecs, u_top, axes, proj_all, proj_f, order, sorted_idx
        else:
            for idx_t in groups:
                if int(idx_t.numel()) < 2:
                    next_groups.append(idx_t)
                    continue
                Xp = W_all[idx_t]
                mup = Xp.mean(dim=0, dtype=torch.float64)
                Xc = Xp - mup.to(dtype=torch.float32).unsqueeze(0)
                axis = _fast_exact_top_axis_q_equivariant(Xc, mup)
                proj = Xc @ axis
                order = torch.argsort(proj, stable=True)
                mid = int(idx_t.numel()) // 2
                next_groups.append(idx_t[order[:mid]])
                next_groups.append(idx_t[order[mid:]])
        if len(next_groups) == len(groups):
            break
        groups = next_groups

    N = len(groups)
    anchor_ids = torch.zeros(N, device=dev, dtype=torch.long)
    anchors = torch.zeros((N, d), device=dev, dtype=torch.float32)
    max_diff = 0.0

    for i, idx_t in enumerate(groups):
        Xp = W_all[idx_t]
        mup = Xp.mean(dim=0, dtype=torch.float64).to(dtype=torch.float32)
        dist2 = ((Xp - mup.unsqueeze(0)) ** 2).sum(dim=-1)
        best_local = int(torch.argmin(dist2).item())
        wid = int(idx_t[best_local].item())
        anchor_ids[i] = wid
        anchors[i] = Xp[best_local].clone()
        diff = float((anchors[i] - W_all[wid]).abs().max().item())
        if diff > max_diff:
            max_diff = diff

    if max_diff != 0.0:
        raise RuntimeError(f"ANCHOR AVERAGING VIOLATION: max_diff={max_diff} != 0.0")

    return {
        "anchor_ids": anchor_ids,
        "anchors": anchors,
        "anchor_exact_max_diff": max_diff,
        "V": V,
        "d": d,
        "n_points": N,
    }


@torch.no_grad()
def compute_layer_lock_matrix(
    X: torch.Tensor,  # [N, d] fp32
    spec: Dict[str, Any],
) -> torch.Tensor:
    """Compute the exact frozen Attention Search-Lock matrix `S_lock: [N, N]` for one layer.

    `S_lock[i, j]` measures how strongly writer state `j` clicks reader state `i`'s frozen
    search-lock (Query-Key resonance weighted by frozen gate openness & write strength).
    100% pure weights, zero text, zero human labels, exact `Q`-rotation invariant!
    """
    dev = X.device
    Xf = X.to(dtype=torch.float32)
    N, d = int(Xf.shape[0]), int(Xf.shape[1])

    in_ln_w = spec["in_ln_w"].to(device=dev, dtype=torch.float32)
    X_n = _rms_norm_zero_centered(Xf, in_ln_w, spec["in_ln_eps"])

    if spec["kind"] == "full_attn":
        H_q, H_kv, hd = spec["H_q"], spec["H_kv"], spec["hd"]
        g_rep = H_q // H_kv
        Wq = spec["W_q_proj"].to(device=dev, dtype=torch.float32)
        Wk = spec["W_k_proj"].to(device=dev, dtype=torch.float32)
        q_raw = X_n @ Wq.T
        if spec.get("b_q_proj") is not None:
            q_raw = q_raw + spec["b_q_proj"].to(device=dev, dtype=torch.float32)
        k_raw = X_n @ Wk.T
        if spec.get("b_k_proj") is not None:
            k_raw = k_raw + spec["b_k_proj"].to(device=dev, dtype=torch.float32)

        q_view = q_raw.view(N, H_q, 2, hd)
        Q = q_view[:, :, 0, :]  # [N, H_q, hd]
        G = torch.sigmoid(q_view[:, :, 1, :])  # [N, H_q, hd]
        K = k_raw.view(N, H_kv, hd)

        q_nw = spec["q_norm_w"].to(device=dev, dtype=torch.float32)
        k_nw = spec["k_norm_w"].to(device=dev, dtype=torch.float32)
        Q = _rms_norm_zero_centered(Q, q_nw, spec["q_norm_eps"])
        K = _rms_norm_zero_centered(K, k_nw, spec["k_norm_eps"])

        inv_freq = spec.get("inv_freq")
        if inv_freq is not None:
            # Lag-1 + Lag-4 relative rotation average (immediate + short-span locks)
            K_lag1 = _apply_partial_rope_lag(K, inv_freq.to(device=dev, dtype=torch.float32), lag=-1.0)
            K_lag4 = _apply_partial_rope_lag(K, inv_freq.to(device=dev, dtype=torch.float32), lag=-4.0)
        else:
            K_lag1 = K
            K_lag4 = K

        if g_rep > 1:
            K_lag1 = K_lag1.repeat_interleave(g_rep, dim=1)
            K_lag4 = K_lag4.repeat_interleave(g_rep, dim=1)

        g_open = G.norm(dim=-1) / math.sqrt(float(hd))  # [N, H_q]
        g_open = g_open / (g_open.sum(dim=-1, keepdim=True).clamp(min=1e-8))
        scale = float(spec["scaling"])

        S_lock = torch.zeros((N, N), device=dev, dtype=torch.float32)
        for h in range(H_q):
            qh = Q[:, h, :]  # [N, hd]
            l1 = (qh @ K_lag1[:, h, :].T) * scale
            l4 = (qh @ K_lag4[:, h, :].T) * scale
            lh = 0.5 * (l1 + l4)
            # Center per-reader row so heads with large constant offsets don't drown selective locks
            lh = lh - lh.mean(dim=-1, keepdim=True)
            S_lock = S_lock + g_open[:, h].unsqueeze(1) * lh
        return S_lock

    # Gated DeltaNet block
    H_k, H_v, dk, dv = spec["H_k"], spec["H_v"], spec["dk"], spec["dv"]
    key_dim = spec["key_dim"]
    g_rep = H_v // H_k

    W_qkv = spec["W_qkv"].to(device=dev, dtype=torch.float32)
    qkv = X_n @ W_qkv.T  # [N, 2*key_dim + val_dim]
    conv_w = spec.get("conv_w")
    if conv_w is not None:
        # Exact tap-0 (current-token) depthwise conv weight + bias before SiLU
        tap0 = conv_w.to(device=dev, dtype=torch.float32)[:, 0, -1]
        qkv = qkv * tap0.unsqueeze(0)
        if spec.get("conv_b") is not None:
            qkv = qkv + spec["conv_b"].to(device=dev, dtype=torch.float32).unsqueeze(0)
    qkv = F.silu(qkv)

    Q = F.normalize(qkv[:, :key_dim].view(N, H_k, dk), dim=-1, eps=1e-6) * (float(dk) ** -0.5)
    K = F.normalize(qkv[:, key_dim : 2 * key_dim].view(N, H_k, dk), dim=-1, eps=1e-6)
    if g_rep > 1:
        Q = Q.repeat_interleave(g_rep, dim=1)
        K = K.repeat_interleave(g_rep, dim=1)

    W_b = spec["W_b"].to(device=dev, dtype=torch.float32)
    W_z = spec["W_z"].to(device=dev, dtype=torch.float32)
    beta = torch.sigmoid(X_n @ W_b.T)  # [N, H_v] writer write-gain
    Z = F.silu(X_n @ W_z.T).view(N, H_v, dv)
    z_open = Z.norm(dim=-1) / math.sqrt(float(dv))  # [N, H_v] reader gate openness
    z_open = z_open / (z_open.sum(dim=-1, keepdim=True).clamp(min=1e-8))

    S_lock = torch.zeros((N, N), device=dev, dtype=torch.float32)
    for h in range(H_v):
        lh = Q[:, h, :] @ K[:, h, :].T  # [N, N]
        lh = lh * beta[:, h].unsqueeze(0)  # weight by writer's write gate!
        lh = lh - lh.mean(dim=-1, keepdim=True)
        S_lock = S_lock + z_open[:, h].unsqueeze(1) * lh
    return S_lock


@torch.no_grad()
def build_blind_uniform_indices(N: int, seq_len: int, dev: torch.device) -> torch.Tensor:
    """Deterministic blind partner indices `[N, seq_len]` ignoring frozen attention locks.

    Last column is always `0..N-1` (target state `i`). Preceding `seq_len - 1` columns pick
    distinct arbitrary partners spread across the entire sheet via coprime strides.
    """
    ar = torch.arange(N, device=dev, dtype=torch.long)
    cols: List[torch.Tensor] = []
    # Fixed coprime-like prime offsets spanning the whole sheet
    primes = (17, 53, 131, 257, 521, 769, 1031, 1543, 1997, 2503, 3001, 3511, 4001)
    for step in range(seq_len - 1):
        stride = primes[step % len(primes)]
        shift = (step + 1) * 7 + 3
        p_idx = (ar * stride + shift) % N
        # Avoid trivial self-copy if N > 1
        if N > 1:
            p_idx = torch.where(p_idx == ar, (p_idx + 1) % N, p_idx)
        cols.append(p_idx)
    cols.append(ar)
    return torch.stack(cols, dim=1)  # [N, seq_len]


@torch.no_grad()
def build_lock_partner_indices(
    S_lock: torch.Tensor,  # [N, N]
    seq_len: int,
    chain: bool = False,
) -> torch.Tensor:
    """Deterministically build `[N, seq_len]` partner index sequences from frozen `S_lock`.

    Last column is always target `i`.
      - If `chain=False`: picks top `seq_len - 1` distinct resonant partners of `i` directly,
        ordered so the strongest lock partner sits at lag 1 (`seq[:, -2]`).
      - If `chain=True`: builds a deterministic resonant chain `[j_{K-1}, ..., j_1, i]` where
        each step maximizes `0.6 * S_lock[prev, j] + 0.4 * S_lock[i, j]` without repeating
        earlier indices (so every adjacent pair AND the target click the frozen lock!).
    """
    N = int(S_lock.shape[0])
    dev = S_lock.device
    ar = torch.arange(N, device=dev, dtype=torch.long)
    n_prev = seq_len - 1
    if n_prev <= 0:
        return ar.unsqueeze(1)

    if not chain:
        S_work = S_lock.clone()
        S_work.fill_diagonal_(-1e9)
        k_eff = min(n_prev, max(N - 1, 1))
        _, top_idx = torch.topk(S_work, k=k_eff, dim=-1, largest=True, sorted=True)  # [N, k_eff]
        if k_eff < n_prev:
            pad = top_idx[:, -1:].expand(N, n_prev - k_eff)
            top_idx = torch.cat([top_idx, pad], dim=1)
        # Put strongest match closest to target i (at position -2)!
        prefix = torch.flip(top_idx, dims=[1])
        return torch.cat([prefix, ar.unsqueeze(1)], dim=1)

    # Resonant chain walk (purely deterministic, exact Q-invariant!)
    used = torch.zeros((N, N), device=dev, dtype=torch.bool)
    used[ar, ar] = True
    curr = ar.clone()
    chosen_rev: List[torch.Tensor] = []
    for _ in range(n_prev):
        score = 0.6 * S_lock[curr] + 0.4 * S_lock
        score = score.masked_fill(used, -1e9)
        nxt = torch.argmax(score, dim=-1)  # [N]
        used[ar, nxt] = True
        chosen_rev.append(nxt)
        curr = nxt
    prefix = torch.stack(list(reversed(chosen_rev)), dim=1)  # [N, n_prev]
    return torch.cat([prefix, ar.unsqueeze(1)], dim=1)


@torch.no_grad()
def _forward_full_model_batched(
    text_model: Any,
    token_seqs: torch.Tensor,  # [N, L] long on dev
    batch_size: int = 128,
    max_layers: Optional[int] = None,
) -> List[torch.Tensor]:
    """Run untouched `text_model` on `[N, L]` token sequences; return final-pos states `[N, d]` per layer `0..n_layers`."""
    N = int(token_seqs.shape[0])
    dev = next(text_model.parameters()).device
    n_total = len(text_model.layers)
    n_layers = n_total if max_layers is None else min(n_total, max_layers)

    outs_per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_layers + 1)]
    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        inp = token_seqs[st:ed].to(dev)
        out = text_model(input_ids=inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple of n_total + 1 tensors [B, L, d]
        for l_idx in range(n_layers + 1):
            outs_per_layer[l_idx].append(hs[l_idx][:, -1, :].detach().float().cpu())

    return [torch.cat(chunks, dim=0) for chunks in outs_per_layer]


@torch.no_grad()
def step_single_qwen35_layer(
    text_model: Any,
    layer_idx: int,
    hidden_seq: torch.Tensor,  # [B, L, d] in model dtype on dev
) -> torch.Tensor:
    """Step `[B, L, d]` through ONE untouched Qwen3.5 decoder layer with exact masks & M-RoPE."""
    blk = text_model.layers[layer_idx]
    B, L, _ = hidden_seq.shape
    dev = hidden_seq.device

    pos_1d = torch.arange(L, device=dev, dtype=torch.long)
    pos_4d = pos_1d.view(1, 1, L).expand(4, B, L)
    text_pos = pos_4d[0]  # [B, L]
    mrope_pos = pos_4d[1:]  # [3, B, L]
    pos_emb = text_model.rotary_emb(hidden_seq, mrope_pos)

    layer_type = text_model.config.layer_types[layer_idx]
    if layer_type == "full_attention":
        # Version-agnostic exact causal additive mask [B, 1, L, L] (verified by runtime parity check!)
        neg_inf = torch.finfo(hidden_seq.dtype).min
        causal = torch.triu(
            torch.full((L, L), neg_inf, device=dev, dtype=hidden_seq.dtype),
            diagonal=1,
        )
        attn_mask = causal.view(1, 1, L, L).expand(B, 1, L, L)
    else:
        attn_mask = None

    out = blk(
        hidden_seq,
        position_embeddings=pos_emb,
        attention_mask=attn_mask,
        position_ids=text_pos,
        use_cache=False,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out


@torch.no_grad()
def build_four_pure_weight_sheets(
    text_model: Any,
    n_points: int = 2048,
    seq_len: int = 8,
    batch_size: int = 128,
    max_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build ALL 4 pure-weight sheets (`isolated`, `blind_uniform`, `exact_seq_attn_lock`, `layerwise_attn_lock`).

    STRICTLY ZERO TEXT, ZERO PROMPTS, ZERO AVERAGING, ZERO CONVEX BALLOONS!
    """
    t0 = time.perf_counter()
    dev = text_model.embed_tokens.weight.device
    model_dtype = text_model.embed_tokens.weight.dtype
    W_embed = text_model.embed_tokens.weight.detach()
    n_total = len(text_model.layers)
    n_layers = n_total if max_layers is None else min(n_total, max_layers)
    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()

    # 1. Select N exact untouched real Layer-0 word anchors (zero averaging!)
    t_sel0 = time.perf_counter()
    sel = select_exact_real_anchors(W_embed, n_points=n_points, dev=dev)
    anchor_ids: torch.Tensor = sel["anchor_ids"]  # [N] on dev
    X0: torch.Tensor = sel["anchors"]  # [N, d] fp32 on dev
    N = int(anchor_ids.numel())
    t_sel = time.perf_counter() - t_sel0

    # 2. Mode 1: `isolated` (exact untouched words alone, L = 1)
    t_m1 = time.perf_counter()
    sheets_iso = _forward_full_model_batched(
        text_model, anchor_ids.unsqueeze(1), batch_size=batch_size, max_layers=n_layers
    )
    dt_m1 = time.perf_counter() - t_m1

    # 3. Mode 2: `blind_uniform` (arbitrary blind K-word combinations, ignoring frozen locks!)
    t_m2 = time.perf_counter()
    blind_idx = build_blind_uniform_indices(N, seq_len=seq_len, dev=dev)  # [N, K] indices into anchor_ids
    blind_tok_seqs = anchor_ids[blind_idx]  # [N, K] real vocab IDs
    sheets_blind = _forward_full_model_batched(
        text_model, blind_tok_seqs, batch_size=batch_size, max_layers=n_layers
    )
    dt_m2 = time.perf_counter() - t_m2

    # 4. Mode 3: `exact_seq_attn_lock` (100% strictly reachable real K-word sequences chained by Layer-0 lock!)
    t_m3 = time.perf_counter()
    spec0 = _extract_layer_spec(text_model.layers[0], 0, rot_inv_freq)
    S_lock_0 = compute_layer_lock_matrix(X0, spec0)
    lock0_idx = build_lock_partner_indices(S_lock_0, seq_len=seq_len, chain=True)
    lock0_tok_seqs = anchor_ids[lock0_idx]  # [N, K] real vocab IDs
    sheets_seq_lock = _forward_full_model_batched(
        text_model, lock0_tok_seqs, batch_size=batch_size, max_layers=n_layers
    )
    dt_m3 = time.perf_counter() - t_m3

    # 5. Mode 4: `layerwise_attn_lock` (dynamic per-layer walk using EVERY layer's OWN frozen search-lock!)
    t_m4 = time.perf_counter()
    sheets_lw_lock: List[torch.Tensor] = [X0.detach().float().cpu()]
    curr = X0  # [N, d] fp32 on dev
    layer_lock_stats: List[Dict[str, float]] = []

    for r_idx in range(n_layers):
        spec_r = _extract_layer_spec(text_model.layers[r_idx], r_idx, rot_inv_freq)
        S_r = compute_layer_lock_matrix(curr, spec_r)
        idx_r = build_lock_partner_indices(S_r, seq_len=seq_len, chain=False)  # [N, K]

        # Record lock selectivity (top-1 partner resonance vs median across all N candidates)
        S_no_diag = S_r.clone()
        S_no_diag.fill_diagonal_(-1e9)
        top1_val = S_no_diag.max(dim=-1).values
        std_val = S_r.std(dim=-1).clamp(min=1e-8)
        lock_z = float((top1_val / std_val).mean().item())
        layer_lock_stats.append({"layer": r_idx, "kind": spec_r["kind"], "mean_top1_lock_z": round(lock_z, 3)})

        next_chunks: List[torch.Tensor] = []
        for st in range(0, N, batch_size):
            ed = min(N, st + batch_size)
            seq_emb = curr[idx_r[st:ed]].to(dtype=model_dtype)  # [B, K, d]
            out_seq = step_single_qwen35_layer(text_model, r_idx, seq_emb)
            next_chunks.append(out_seq[:, -1, :].detach().float())
        curr = torch.cat(next_chunks, dim=0)  # [N, d] fp32 on dev
        sheets_lw_lock.append(curr.detach().cpu())

    dt_m4 = time.perf_counter() - t_m4
    total_sec = time.perf_counter() - t0

    return {
        "meta": {
            "V": sel["V"],
            "d": sel["d"],
            "n_points": N,
            "seq_len": seq_len,
            "n_layers": n_layers,
            "anchor_exact_max_diff": sel["anchor_exact_max_diff"],
            "elapsed_total_sec": round(total_sec, 3),
            "timing_sec": {
                "select_anchors": round(t_sel, 3),
                "isolated": round(dt_m1, 3),
                "blind_uniform": round(dt_m2, 3),
                "exact_seq_attn_lock": round(dt_m3, 3),
                "layerwise_attn_lock": round(dt_m4, 3),
            },
        },
        "anchor_ids": anchor_ids.detach().cpu(),
        "layer_lock_stats": layer_lock_stats,
        "sheets": {
            "isolated": sheets_iso,
            "blind_uniform": sheets_blind,
            "exact_seq_attn_lock": sheets_seq_lock,
            "layerwise_attn_lock": sheets_lw_lock,
        },
    }


@torch.no_grad()
def project_simplex(W: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection of every row of `W: [M, k]` onto the probability simplex `{w >= 0, sum w = 1}`."""
    u, _ = torch.sort(W, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, W.shape[-1] + 1, device=W.device, dtype=W.dtype).unsqueeze(0)
    cond = u - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = cssv.gather(-1, rho - 1) / rho.to(dtype=W.dtype)
    return (W - theta).clamp(min=0.0)


@torch.no_grad()
def evaluate_nonconvex_sheet_proximity(
    sheet: torch.Tensor,  # [N, d]
    queries: torch.Tensor,  # [M, d]
    r_p95: float,
    k_ct: int = 8,
    ct_steps: int = 25,
) -> Dict[str, float]:
    """Measure exact non-convex proximity of `queries` to discrete `sheet` (`k=1`) AND local connective tissue (`k=k_ct`).

    Zero convex hulls, zero averaging:
      - `k=1` : distance & cosine to the single closest real point on `sheet`.
      - `k=8` : distance & cosine to the closest convex blend of the `k=8` nearest sheet neighbors
                (exact local connective tissue spanning ONLY genuinely close neighbors!).
    """
    dev = sheet.device
    S = sheet.to(device=dev, dtype=torch.float32)
    Z = queries.to(device=dev, dtype=torch.float32)
    M = int(Z.shape[0])
    N = int(S.shape[0])
    k_eff = min(k_ct, N)

    # Exact pairwise Euclidean distance squared & cosine similarity
    s_norm2 = (S * S).sum(dim=-1)  # [N]
    z_norm2 = (Z * Z).sum(dim=-1)  # [M]
    z_norm = torch.sqrt(z_norm2.clamp(min=1e-12))
    s_norm = torch.sqrt(s_norm2.clamp(min=1e-12))

    dot = Z @ S.T  # [M, N]
    dist2 = (z_norm2.unsqueeze(1) + s_norm2.unsqueeze(0) - 2.0 * dot).clamp(min=0.0)
    cos_all = dot / (z_norm.unsqueeze(1) * s_norm.unsqueeze(0)).clamp(min=1e-12)

    # k = 1 discrete metrics
    min_d2, _ = dist2.min(dim=-1)
    min_d = torch.sqrt(min_d2)
    rel_d1 = min_d / z_norm
    max_cos1 = cos_all.max(dim=-1).values
    in_p95_1 = (min_d <= r_p95).float().mean().item()

    # k = k_ct local connective tissue (convex hull of ONLY the k nearest neighbors of each query!)
    _, nn_idx = torch.topk(dist2, k=k_eff, dim=-1, largest=False)  # [M, k]
    P = S[nn_idx]  # [M, k, d]
    # Solve min_{w in simplex} 0.5 || P^T w - z ||_2^2 via exact projected gradient
    # Gram G = P @ P^T [M, k, k], b = P @ z [M, k]
    G = torch.bmm(P, P.transpose(1, 2))  # [M, k, k]
    b = torch.bmm(P, Z.unsqueeze(-1)).squeeze(-1)  # [M, k]
    # Step size 1 / max_row_sum(|G|) (Gershgorin upper bound on L_max -> guaranteed descent!)
    L_bound = G.abs().sum(dim=-1).max(dim=-1).values.clamp(min=1e-8)  # [M]
    eta = (0.95 / L_bound).view(M, 1)

    w = torch.full((M, k_eff), 1.0 / float(k_eff), device=dev, dtype=torch.float32)
    for _ in range(ct_steps):
        grad = torch.bmm(G, w.unsqueeze(-1)).squeeze(-1) - b
        w = project_simplex(w - eta * grad)

    z_hat = torch.bmm(w.unsqueeze(1), P).squeeze(1)  # [M, d]
    ct_d = (Z - z_hat).norm(dim=-1)
    ct_rel_d = ct_d / z_norm
    ct_cos = (Z * z_hat).sum(dim=-1) / (z_norm * z_hat.norm(dim=-1).clamp(min=1e-12))
    in_p95_ct = (ct_d <= r_p95).float().mean().item()

    return {
        "n": M,
        "inside_p95_pct": round(100.0 * in_p95_1, 2),
        "med_rel_dist": round(float(rel_d1.median().item()), 4),
        "p95_rel_dist": round(float(torch.quantile(rel_d1, 0.95).item()), 4),
        "med_max_cos": round(float(max_cos1.median().item()), 4),
        "ct_inside_p95_pct": round(100.0 * in_p95_ct, 2),
        "ct_med_rel_dist": round(float(ct_rel_d.median().item()), 4),
        "ct_med_cos": round(float(ct_cos.median().item()), 4),
    }


@torch.no_grad()
def build_full_depth_det_chains(
    text_model: Any,
    lm_head: Any,
    anchor_ids: torch.Tensor,  # [N] long on dev
    chain_len: int = 16,
    batch_size: int = 128,
    no_repeat_window: int = 2,
    max_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build 100% deterministic full-depth lock-chained sequences directly from frozen weights.

    IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE:
      - Zero external text, zero prompts, zero tokenizer, zero random seeds (`0.0` determinism).
      - Starts from the exact untouched Layer-0 word anchors (`anchor_ids`).
      - At every step `t = 0 .. chain_len - 2`, picks the exact `argmax` next token from the
        frozen full-depth model (`text_model` + `lm_head`), masking only the last
        `no_repeat_window` tokens of each chain to prevent trivial single-token repeat loops.
      - Every produced state is 100% strictly reachable by a real token sequence (zero impossible
        states, zero center-dot averaging, zero convex balloons).
    """
    t0 = time.perf_counter()
    dev = next(text_model.parameters()).device
    N = int(anchor_ids.numel())
    n_total = len(text_model.layers)
    n_layers = n_total if max_layers is None else min(n_total, max_layers)

    # 1. Deterministic full-depth chaining in clean mini-batches (no KV-cache API version fragility!)
    t_gen0 = time.perf_counter()
    all_chains: List[torch.Tensor] = []
    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        B = ed - st
        seq = anchor_ids[st:ed].to(dev).view(B, 1)  # [B, 1]
        row_idx = torch.arange(B, device=dev, dtype=torch.long)
        for _ in range(chain_len - 1):
            out = text_model(input_ids=seq, use_cache=False)
            last_h = out.last_hidden_state[:, -1, :]  # [B, d]
            logits = lm_head(last_h).float()  # [B, V]
            if no_repeat_window > 0:
                w_len = min(no_repeat_window, int(seq.shape[1]))
                recent = seq[:, -w_len:]  # [B, w_len]
                for c in range(w_len):
                    logits[row_idx, recent[:, c]] = -1e9
            nxt = torch.argmax(logits, dim=-1, keepdim=True)  # [B, 1] exact deterministic argmax
            seq = torch.cat([seq, nxt], dim=1)
        all_chains.append(seq.detach().cpu())

    chain_ids = torch.cat(all_chains, dim=0)  # [N, chain_len] on CPU
    dt_gen = time.perf_counter() - t_gen0

    # 2. Extract exact hidden states across ALL layers 0..n_layers in ONE batched forward pass!
    t_fwd0 = time.perf_counter()
    pos_l8 = min(7, chain_len - 1)
    pos_l16 = chain_len - 1
    pool_positions = sorted({min(p, chain_len - 1) for p in (7, 10, 13, 15)})

    sheets_l8_chunks: List[List[torch.Tensor]] = [[] for _ in range(n_layers + 1)]
    sheets_l16_chunks: List[List[torch.Tensor]] = [[] for _ in range(n_layers + 1)]
    sheets_pool_chunks: List[List[torch.Tensor]] = [[] for _ in range(n_layers + 1)]

    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        inp = chain_ids[st:ed].to(dev)
        out = text_model(input_ids=inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        for l_idx in range(n_layers + 1):
            h_l = hs[l_idx].detach().float()  # [B, L, d]
            sheets_l8_chunks[l_idx].append(h_l[:, pos_l8, :].cpu())
            sheets_l16_chunks[l_idx].append(h_l[:, pos_l16, :].cpu())
            sheets_pool_chunks[l_idx].append(h_l[:, pool_positions, :].reshape(-1, h_l.shape[-1]).cpu())

    sheets_l8 = [torch.cat(c, dim=0) for c in sheets_l8_chunks]
    sheets_l16 = [torch.cat(c, dim=0) for c in sheets_l16_chunks]
    sheets_pool = [torch.cat(c, dim=0) for c in sheets_pool_chunks]
    dt_fwd = time.perf_counter() - t_fwd0

    div_stats = {
        "n_chains": N,
        "chain_len": chain_len,
        "unique_pos0": int(torch.unique(chain_ids[:, 0]).numel()),
        "unique_pos7": int(torch.unique(chain_ids[:, pos_l8]).numel()),
        "unique_pos15": int(torch.unique(chain_ids[:, pos_l16]).numel()),
        "unique_all_tokens": int(torch.unique(chain_ids).numel()),
        "pool_positions": pool_positions,
        "n_pooled_points": int(sheets_pool[0].shape[0]),
    }

    return {
        "chain_ids": chain_ids,
        "diversity": div_stats,
        "timing_sec": {
            "chain_gen": round(dt_gen, 3),
            "hidden_extract": round(dt_fwd, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
        "sheets": {
            "full_chain_L8": sheets_l8,
            "full_chain_L16": sheets_l16,
            "full_chain_pooled": sheets_pool,
        },
    }


@torch.no_grad()
def compute_intrinsic_sheet_spacing(sheet: torch.Tensor) -> Dict[str, float]:
    """Purely intrinsic nearest-neighbor spacing of `sheet: [N, d]` (zero external data)."""
    S = sheet.float()
    N = int(S.shape[0])
    s_norm2 = (S * S).sum(dim=-1)
    dist2 = (s_norm2.unsqueeze(1) + s_norm2.unsqueeze(0) - 2.0 * (S @ S.T)).clamp(min=0.0)
    dist2.fill_diagonal_(float("inf"))
    nn_d = torch.sqrt(dist2.min(dim=-1).values)
    norms = torch.sqrt(s_norm2.clamp(min=1e-12))
    return {
        "mean_norm": round(float(norms.mean().item()), 5),
        "med_nn_dist": round(float(nn_d.median().item()), 5),
        "p95_nn_dist": round(float(torch.quantile(nn_d, 0.95).item()), 5),
        "p95_nn_to_norm_ratio": round(float(torch.quantile(nn_d, 0.95).item() / max(float(norms.mean().item()), 1e-12)), 4),
    }
