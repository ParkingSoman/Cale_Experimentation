#!/usr/bin/env python3
"""Free Variable #2: Pure-Weight Reasoning Core & Attention-Role Geometry Engine (`reasoning_core_geometry.py`).

IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE:
  - Inputs: ONLY frozen model weights + architecture config.
  - ZERO external text, ZERO prompts, ZERO tokenizers, ZERO datasets,
    ZERO random seeds (`0.0` determinism, `TF32=False`), ZERO scipy/sklearn.
  - Exact gauge symmetries: highway orthogonal rotation (`Q`), positive & signed
    SwiGLU wire rescaling (`D_c`), and switch permutation (`Pi`).

Uses locked Free Variable #1 (`2,048` exact untouched real Layer-0 word anchors expanded
into deterministic `16`-token full-model lock-chains + `L=1` isolated baseline) to compute
universal, continuous, zero-fitting geometric coordinates across:
  1. All Attention Heads (`336` on Qwen3.5-2B):
       - Attention Placeholders (short-horizon / local self-parking heads -> SHIELD)
       - Open-Book Copy Pointers (high-rank, broad, long-reach in-chain copy wires -> SHIELD)
       - Control-Bus Scaffolding (downstream memory/attention door steering, non-exit -> SHIELD)
       - Encyclopedia Memory-Bank Heads (deep, loud, lower-rank, sharp-spike out-of-context lookup -> CUT CANDIDATES)
  2. All SwiGLU Switches (`147,456` on Qwen3.5-2B):
       - Smooth Aligned Fold vs. Perpendicular Two-Key Keyhole (`w_gate_up_abs_cos` + breadth vs. spike)
       - Act-1 Single-Word Entity Pinning (`tok_pin_r2` + `tok_rarity_w`) -> SHIELDED as shared reading inputs!
       - Act-2 Dead-End Out-of-Context Associative Recall (`ooc_next_share` + `next_tok_rarity_w` + `deadend_ratio`)
       - Dual-Purpose Split-Route Purity Shield (`route_purity` & `dual_route_strength`)
  3. `0% -> Core` Blind Assembly + Zero-Text Resting-Balance (DC) Calibration:
       - Grows Core smoothly from `0% -> 100%`, tracks intrinsic smooth-sheet preservation,
         and locks Core artifact completely blind before any Sealed Final Exam.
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
from path_first.attention_lock_sheet import (
    build_full_depth_det_chains,
    build_lock_partner_indices,
    compute_layer_lock_matrix,
    step_single_qwen35_layer,
)
from path_first.tree_rung_walker import _extract_layer_spec


# =============================================================================
# 1. Pure-PyTorch Exact Rank Standardization & Safe Geometry Primitives
# =============================================================================
def rank_standardize(x: torch.Tensor) -> torch.Tensor:
    """Continuous tie-averaged rank standardization mapped cleanly to `[-1, +1]` (zero scipy)."""
    xf = x.detach().float().reshape(-1)
    n = int(xf.numel())
    if n <= 1:
        return torch.zeros_like(x, dtype=torch.float32)
    order = torch.argsort(xf, stable=True)
    xs = xf[order]
    diff = torch.ones(n, device=xf.device, dtype=torch.bool)
    diff[1:] = xs[1:] != xs[:-1]
    group_starts = torch.nonzero(diff, as_tuple=False).squeeze(-1)
    group_ends = torch.cat([group_starts[1:], torch.tensor([n], device=xf.device, dtype=torch.long)])
    group_mid = 0.5 * (group_starts.float() + (group_ends - 1).float())
    counts = group_ends - group_starts
    sorted_ranks = torch.repeat_interleave(group_mid, counts)
    ranks = torch.empty(n, device=xf.device, dtype=torch.float32)
    ranks[order] = sorted_ranks
    return (2.0 * ranks / float(n - 1) - 1.0).view_as(x)


def _rms_norm_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * (1.0 + w.float())


def _safe_erank_from_sym(M: torch.Tensor) -> float:
    """Exact spectral effective rank `exp(H(lambda / sum lambda))` of symmetric PSD matrix `M`."""
    Ms = 0.5 * (M.double() + M.double().T)
    evals = torch.linalg.eigvalsh(Ms).clamp(min=0.0)
    tot = float(evals.sum().item())
    if tot <= 1e-24:
        return 1.0
    p = evals / tot
    p = p[p > 1e-18]
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


@torch.no_grad()
def fast_select_exact_anchors_q_equiv(
    W_embed: torch.Tensor,
    n_points: int = 2048,
    dev: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Exact Q-equivariant un-averaged anchor selection (`anchor_exact_max_diff == 0.0`)."""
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

    target_leaves = 1
    while target_leaves * 2 <= n_points and target_leaves * 2 <= V:
        target_leaves *= 2

    groups: List[torch.Tensor] = [torch.arange(V, device=dev, dtype=torch.long)]
    while len(groups) < target_leaves:
        next_groups: List[torch.Tensor] = []
        max_g = max(int(g.numel()) for g in groups)
        min_g = min(int(g.numel()) for g in groups)
        if len(groups) >= 32 and max_g < d and max_g == min_g and max_g >= 2:
            chunk_b = 32 if max_g > 600 else 128
            for st_g in range(0, len(groups), chunk_b):
                G_idx = torch.stack(groups[st_g : st_g + chunk_b], dim=0)
                Xp = W_all[G_idx]
                mup = Xp.mean(dim=1)
                Xc = Xp - mup.unsqueeze(1)
                Gram = torch.bmm(Xc, Xc.transpose(1, 2))
                Gram = 0.5 * (Gram + Gram.transpose(1, 2))
                _, evecs = torch.linalg.eigh(Gram)
                u_top = evecs[:, :, -1]
                axes = torch.bmm(u_top.unsqueeze(1), Xc).squeeze(1)
                an = axes.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                axes = axes / an
                dot_m = (axes * mup).sum(dim=-1)
                proj = torch.bmm(Xc, axes.unsqueeze(-1)).squeeze(-1)
                skew = (proj ** 3).sum(dim=-1)
                flip = torch.where(dot_m.abs() > 1e-6, dot_m < 0.0, skew < 0.0)
                proj = torch.where(flip.unsqueeze(1), -proj, proj)
                order = torch.argsort(proj, dim=-1, stable=True)
                mid = max_g // 2
                s_idx = torch.gather(G_idx, 1, order)
                for bi in range(s_idx.shape[0]):
                    next_groups.append(s_idx[bi, :mid])
                    next_groups.append(s_idx[bi, mid:])
        else:
            for idx_t in groups:
                if int(idx_t.numel()) < 2:
                    next_groups.append(idx_t)
                    continue
                Xp = W_all[idx_t]
                mup = Xp.mean(dim=0)
                Xc = Xp - mup.unsqueeze(0)
                S = Xc.T @ Xc
                S = 0.5 * (S + S.T)
                _, evecs = torch.linalg.eigh(S)
                axis = evecs[:, -1]
                dot_m = float(torch.dot(axis, mup).item())
                proj = Xc @ axis
                if abs(dot_m) > 1e-6:
                    if dot_m < 0.0:
                        proj = -proj
                elif float((proj ** 3).sum().item()) < 0.0:
                    proj = -proj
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
        mup = Xp.mean(dim=0)
        dist2 = ((Xp - mup.unsqueeze(0)) ** 2).sum(dim=-1)
        best_local = int(torch.argmin(dist2).item())
        wid = int(idx_t[best_local].item())
        anchor_ids[i] = wid
        anchors[i] = Xp[best_local].clone()
        diff = float((anchors[i] - W_all[wid]).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    if max_diff != 0.0:
        raise RuntimeError(f"ANCHOR AVERAGING VIOLATION: max_diff={max_diff}")
    return {
        "anchor_ids": anchor_ids,
        "anchors": anchors,
        "anchor_exact_max_diff": max_diff,
        "V": V,
        "d": d,
        "n_points": N,
    }


@torch.no_grad()
def build_single_pass_lock_chains(
    text_model: Any,
    anchor_ids: torch.Tensor,
    chain_len: int = 16,
) -> torch.Tensor:
    """Fast 1-pass pure-weight lock chains built STRICTLY from Layer 0 weights (zero multi-step loop!)."""
    dev = text_model.embed_tokens.weight.device
    W_emb = text_model.embed_tokens.weight.detach()
    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()
    spec0 = _extract_layer_spec(text_model.layers[0], 0, rot_inv_freq)
    X0 = W_emb[anchor_ids.to(dev)].float()
    S_lock0 = compute_layer_lock_matrix(X0, spec0)
    idx_seq = build_lock_partner_indices(S_lock0, seq_len=chain_len, chain=True)
    return anchor_ids.to(dev)[idx_seq].detach().cpu()


@torch.no_grad()
def compute_chain_token_mechanics(
    chain_ids: torch.Tensor,  # [N, L_full] long
    t_start: int,
    V: int,
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Purely intrinsic token-ID copy/associative/rarity flags on our zero-prompt chains (ZERO external text!).

    For every contextual position `t in [t_start .. L_full - 2]`:
      - `is_next_in_chain[c, t]`: True iff next token `chain_ids[c, t+1]` ALREADY appeared in `chain_ids[c, :t+1]`
                                  (in-context copy event!).
      - `is_next_ooc[c, t]`     : True iff `chain_ids[c, t+1]` did NOT appear earlier in the chain
                                  (out-of-context associative recall event!).
      - `curr_rarity[c, t]`     : intrinsic rarity `1 / log2(2 + count(tok))` of current token `chain_ids[c, t]`.
      - `next_rarity[c, t]`     : intrinsic rarity of next token `chain_ids[c, t+1]`.
    Note: at the very last position `t = L_full - 1`, there is no `t+1`, so `has_next` masks it out cleanly.
    """
    c_dev = chain_ids.to(dev)
    N, L_full = int(c_dev.shape[0]), int(c_dev.shape[1])
    L_ctx = L_full - t_start

    tok_counts_v = torch.bincount(c_dev.reshape(-1), minlength=V).float()
    rarity_w = 1.0 / torch.log2(2.0 + tok_counts_v)  # [V] in (0, 1]

    curr_ids = c_dev[:, t_start:]  # [N, L_ctx]
    curr_rarity = rarity_w[curr_ids]  # [N, L_ctx]

    next_rarity = torch.zeros((N, L_ctx), device=dev, dtype=torch.float32)
    is_next_copy = torch.zeros((N, L_ctx), device=dev, dtype=torch.float32)
    is_next_ooc = torch.zeros((N, L_ctx), device=dev, dtype=torch.float32)
    has_next = torch.zeros((N, L_ctx), device=dev, dtype=torch.float32)

    for j in range(L_ctx - 1):
        t = t_start + j
        nxt = c_dev[:, t + 1]  # [N]
        prefix = c_dev[:, : t + 1]  # [N, t+1]
        in_prev = (prefix == nxt.unsqueeze(1)).any(dim=1).float()  # [N]
        is_next_copy[:, j] = in_prev
        is_next_ooc[:, j] = 1.0 - in_prev
        next_rarity[:, j] = rarity_w[nxt]
        has_next[:, j] = 1.0

    return {
        "rarity_w": rarity_w,
        "curr_rarity": curr_rarity,       # [N, L_ctx]
        "next_rarity": next_rarity,       # [N, L_ctx]
        "is_next_copy": is_next_copy,     # [N, L_ctx]
        "is_next_ooc": is_next_ooc,       # [N, L_ctx]
        "has_next": has_next,             # [N, L_ctx]
    }


# =============================================================================
# 2. Pure-Weight Synthetic-Safe Core Operators (Tested Directly by Symmetry Audit!)
# =============================================================================
@torch.no_grad()
def compute_switch_block_geometry(
    h_pa_chain: torch.Tensor,     # [N, L_ctx, d] fp32
    h_pa_iso: torch.Tensor,       # [N, d] fp32
    h_final_ctx: torch.Tensor,    # [N, L_ctx, d] fp32 (exact final-layer highway state!)
    tok_ids_ctx: torch.Tensor,    # [N, L_ctx] long
    chain_mech: Dict[str, torch.Tensor],
    W_gate: torch.Tensor,         # [M, d] fp32
    W_up: torch.Tensor,           # [M, d] fp32
    W_down: torch.Tensor,         # [d, M] fp32
    E_exit: torch.Tensor,         # [V, d]
    down_head_gram: Optional[torch.Tensor],  # [d, d] fp32 or None
    down_gate_gram: Optional[torch.Tensor],  # [d, d] fp32 or None
    G_entry: torch.Tensor,        # [d, d] fp32 (Layer-0 word embedding Gram!)
    G_exit: torch.Tensor,         # [d, d] fp32
    m_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compute exact Q/signed-D_c/Pi-invariant Free Variable #2 coordinates for all M switches in one block."""
    dev = h_pa_chain.device
    N, L_ctx, d = int(h_pa_chain.shape[0]), int(h_pa_chain.shape[1]), int(h_pa_chain.shape[2])
    M = int(W_gate.shape[0])
    N_tok = N * L_ctx

    H_ctx = h_pa_chain.reshape(N_tok, d).float()
    H_iso = h_pa_iso.float()
    H_fin = F.normalize(h_final_ctx.reshape(N_tok, d).float(), dim=-1, eps=1e-12)
    tok_flat = tok_ids_ctx.reshape(N_tok).to(dev)

    curr_rar_f = chain_mech["curr_rarity"].reshape(N_tok).to(dev)
    next_rar_f = chain_mech["next_rarity"].reshape(N_tok).to(dev)
    is_copy_f = chain_mech["is_next_copy"].reshape(N_tok).to(dev)
    is_ooc_f = chain_mech["is_next_ooc"].reshape(N_tok).to(dev)
    has_next_f = chain_mech["has_next"].reshape(N_tok).to(dev)

    # Precompute unique token grouping ONCE for exact O(N_tok) `tok_pin_r2`
    uniq_toks, inv_tok = torch.unique(tok_flat, return_inverse=True)
    n_uniq = int(uniq_toks.numel())
    tok_counts = torch.bincount(inv_tok, minlength=n_uniq).float().clamp(min=1.0)
    uniq_rarity = chain_mech["rarity_w"].to(dev)[uniq_toks]  # [U]

    # Pure static door geometry (exact Q & signed-D_c invariant!)
    Wg_f = W_gate.to(device=dev, dtype=torch.float32)  # [M, d]
    Wu_f = W_up.to(device=dev, dtype=torch.float32)    # [M, d]
    Wd_f = W_down.to(device=dev, dtype=torch.float32)  # [d, M]

    wg_unit = F.normalize(Wg_f, dim=-1, eps=1e-12)
    wu_unit = F.normalize(Wu_f, dim=-1, eps=1e-12)
    wd_norm = Wd_f.norm(dim=0).clamp(min=1e-12)
    wd_unit = (Wd_f / wd_norm.unsqueeze(0)).T          # [M, d]

    # 1. Smooth Fold vs. Perpendicular Two-Key Keyhole: |cos(W_gate[m], W_up[m])| (exact Q & signed-D_c invariant!)
    w_gate_up_abs_cos = (wg_unit * wu_unit).sum(dim=-1).abs()
    # Static Entry & Exit Gram alignments + Door Up-vs-Gate asymmetry (all Q & signed-D_c invariant!)
    wg_entry_align = ((wg_unit @ G_entry) * wg_unit).sum(dim=-1)
    wu_entry_align = ((wu_unit @ G_entry) * wu_unit).sum(dim=-1)
    door_ug_asym = wu_entry_align - wg_entry_align
    exit_gram_align = ((wd_unit @ G_exit) * wd_unit).sum(dim=-1)

    if down_head_gram is not None and down_gate_gram is not None:
        down_h = ((wd_unit @ down_head_gram) * wd_unit).sum(dim=-1)
        down_g = ((wd_unit @ down_gate_gram) * wd_unit).sum(dim=-1)
        down_cascade = down_h + down_g
    else:
        down_h = torch.zeros(M, device=dev, dtype=torch.float32)
        down_g = torch.zeros(M, device=dev, dtype=torch.float32)
        down_cascade = torch.zeros(M, device=dev, dtype=torch.float32)

    # Precompute final-state cosine with Wd_unit (`[N_tok, M]` chunked!)
    out_rms = torch.zeros(M, device=dev, dtype=torch.float32)
    fold_breadth = torch.zeros(M, device=dev, dtype=torch.float32)
    spike_sharpness = torch.zeros(M, device=dev, dtype=torch.float32)
    door_gate_spike = torch.zeros(M, device=dev, dtype=torch.float32)
    door_up_spike = torch.zeros(M, device=dev, dtype=torch.float32)
    tok_pin_r2 = torch.zeros(M, device=dev, dtype=torch.float32)
    tok_pin_rarity = torch.zeros(M, device=dev, dtype=torch.float32)
    tok_rarity_w = torch.zeros(M, device=dev, dtype=torch.float32)
    next_tok_rarity_w = torch.zeros(M, device=dev, dtype=torch.float32)
    ooc_assoc_share = torch.zeros(M, device=dev, dtype=torch.float32)
    ooc_rare_assoc = torch.zeros(M, device=dev, dtype=torch.float32)
    exit_hfinal_push = torch.zeros(M, device=dev, dtype=torch.float32)
    context_gain = torch.zeros(M, device=dev, dtype=torch.float32)
    route_purity = torch.zeros(M, device=dev, dtype=torch.float32)
    dual_route_strength = torch.zeros(M, device=dev, dtype=torch.float32)
    exit_sharpness = torch.zeros(M, device=dev, dtype=torch.float32)
    dc_mean_a = torch.zeros(M, device=dev, dtype=torch.float32)

    E_dt = E_exit.dtype
    V = int(E_exit.shape[0])

    for st in range(0, M, m_chunk):
        ed = min(M, st + m_chunk)
        C_m = ed - st
        wg = Wg_f[st:ed]
        wu = Wu_f[st:ed]
        wn = wd_norm[st:ed]
        wdu = wd_unit[st:ed]

        g_ctx = H_ctx @ wg.T
        u_ctx = H_ctx @ wu.T
        sg_ctx = F.silu(g_ctx)
        a_ctx = sg_ctx * u_ctx
        dc_mean_a[st:ed] = a_ctx.mean(dim=0)

        amp = a_ctx * wn.unsqueeze(0)          # [N_tok, C_m] (signed, cancels Wd_unit sign!)
        e_tok = amp * amp                      # [N_tok, C_m] (100% signed-D_c invariant!)
        e_sum = e_tok.sum(dim=0).clamp(min=1e-24)
        e_chain = e_tok.view(N, L_ctx, C_m).mean(dim=1)

        mean_e = e_chain.mean(dim=0)
        mean_e2 = (e_chain * e_chain).mean(dim=0)
        max_e = e_chain.max(dim=0).values
        out_rms[st:ed] = torch.sqrt(mean_e.clamp(min=1e-24))

        fold_breadth[st:ed] = (mean_e * mean_e) / (mean_e2 + 1e-24)
        spike_sharpness[st:ed] = torch.sqrt(max_e.clamp(min=0.0)) / (torch.sqrt(mean_e.clamp(min=1e-24)) + 1e-12)

        # Door spikiness (Decision Gate vs. Message Up)
        eg_chain = (sg_ctx * sg_ctx).view(N, L_ctx, C_m).mean(dim=1)
        eu_chain = ((u_ctx * wn.unsqueeze(0)) ** 2).view(N, L_ctx, C_m).mean(dim=1)
        door_gate_spike[st:ed] = torch.sqrt(eg_chain.max(dim=0).values.clamp(min=0.0)) / (
            torch.sqrt(eg_chain.mean(dim=0).clamp(min=1e-24)) + 1e-12
        )
        door_up_spike[st:ed] = torch.sqrt(eu_chain.max(dim=0).values.clamp(min=0.0)) / (
            torch.sqrt(eu_chain.mean(dim=0).clamp(min=1e-24)) + 1e-12
        )

        # Exact Current-Token Rarity & Next-Token Out-of-Context Associative Recall (`0.05s`, Q & D_c invariant!)
        tok_rarity_w[st:ed] = (e_tok * curr_rar_f.unsqueeze(1)).sum(dim=0) / e_sum
        e_next = e_tok * has_next_f.unsqueeze(1)
        e_next_sum = e_next.sum(dim=0).clamp(min=1e-24)
        next_tok_rarity_w[st:ed] = (e_next * next_rar_f.unsqueeze(1)).sum(dim=0) / e_next_sum
        ooc_assoc_share[st:ed] = (e_next * is_ooc_f.unsqueeze(1)).sum(dim=0) / e_next_sum
        ooc_rare_assoc[st:ed] = (e_next * (is_ooc_f * next_rar_f).unsqueeze(1)).sum(dim=0) / e_next_sum

        # Exact signed alignment of switch highway output `amp * wdu` with final-layer residual `H_fin`!
        # Under s -> -s: amp -> -amp and wdu -> -wdu, so `amp * (H_fin @ wdu.T)` is 100% signed-D_c & Q invariant!
        fin_dot = H_fin @ wdu.T  # [N_tok, C_m]
        exit_hfinal_push[st:ed] = (amp * fin_dot).mean(dim=0) / (torch.sqrt(mean_e.clamp(min=1e-24)) + 1e-12)

        # Context gain (`L=16` vs `L=1` isolated)
        a_iso = F.silu(H_iso @ wg.T) * (H_iso @ wu.T)
        e_iso = ((a_iso * wn.unsqueeze(0)) ** 2).mean(dim=0)
        context_gain[st:ed] = mean_e / (mean_e + e_iso + 1e-24)

        # Single-word pinning `tok_pin_r2` & rarity-weighted top-token pinning (`tok_pin_rarity`)!
        tok_sum = torch.zeros((n_uniq, C_m), device=dev, dtype=torch.float32)
        tok_sum.index_add_(0, inv_tok, e_tok)
        tok_mean = tok_sum / tok_counts.unsqueeze(1)
        e_bar = e_tok.mean(dim=0, keepdim=True)
        var_tot = ((e_tok - e_bar) ** 2).mean(dim=0).clamp(min=1e-24)
        var_between = (tok_counts.unsqueeze(1) * ((tok_mean - e_bar) ** 2)).sum(dim=0) / float(N_tok)
        r2_val = (var_between / var_tot).clamp(0.0, 1.0)
        tok_pin_r2[st:ed] = r2_val
        top_u_idx = torch.argmax(tok_mean, dim=0)  # [C_m]
        tok_pin_rarity[st:ed] = r2_val * uniq_rarity[top_u_idx]

        # Dual-purpose split-route purity (exact Q & D_c invariant!)
        q90 = torch.quantile(e_tok, 0.90, dim=0, keepdim=True)
        is_hi = e_tok >= q90
        w_hi = torch.where(is_hi, e_tok, torch.zeros_like(e_tok))
        w_lo = torch.where(~is_hi, e_tok, torch.zeros_like(e_tok))
        u_hi = F.normalize((w_hi / w_hi.sum(dim=0, keepdim=True).clamp(min=1e-24)).T @ H_ctx, dim=-1, eps=1e-12)
        u_lo = F.normalize((w_lo / w_lo.sum(dim=0, keepdim=True).clamp(min=1e-24)).T @ H_ctx, dim=-1, eps=1e-12)
        cos_hl = (u_hi * u_lo).sum(dim=-1).clamp(-1.0, 1.0)
        route_purity[st:ed] = cos_hl
        lo_frac = (w_lo.sum(dim=0) / e_sum).clamp(0.0, 1.0)
        dual_route_strength[st:ed] = (1.0 - cos_hl.clamp(min=0.0)) * torch.sqrt(lo_frac * (1.0 - lo_frac) * 4.0)

        # Direct exit dictionary sharpness in switch's exact dominant firing sign (100% signed-D_c invariant!)
        k_pk = min(16, N_tok)
        _, pk_flat = torch.topk(e_tok, k=k_pk, dim=0, largest=True)
        pk_amp = torch.gather(amp, 0, pk_flat)
        dom_sign = torch.where(pk_amp.mean(dim=0) >= 0.0, 1.0, -1.0)
        wd_signed = wdu * dom_sign.unsqueeze(1)
        logits_v = (wd_signed.to(E_dt) @ E_exit.T).float()
        l_mu = logits_v.mean(dim=-1, keepdim=True)
        l_sd = logits_v.std(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-12)
        z_logits = (logits_v - l_mu) / l_sd
        topv_z, _ = torch.topk(z_logits, k=min(8, V), dim=-1, largest=True)
        exit_sharpness[st:ed] = topv_z.mean(dim=-1)

        del g_ctx, u_ctx, sg_ctx, a_ctx, amp, e_tok, e_chain, logits_v, z_logits

    deadend_ratio = exit_gram_align / (down_cascade + exit_gram_align + 1e-12)

    return {
        "out_rms": out_rms,
        "fold_breadth": fold_breadth,
        "spike_sharpness": spike_sharpness,
        "w_gate_up_abs_cos": w_gate_up_abs_cos,
        "wg_entry_align": wg_entry_align,
        "wu_entry_align": wu_entry_align,
        "door_ug_asym": door_ug_asym,
        "door_gate_spike": door_gate_spike,
        "door_up_spike": door_up_spike,
        "tok_pin_r2": tok_pin_r2,
        "tok_pin_rarity": tok_pin_rarity,
        "tok_rarity_w": tok_rarity_w,
        "next_tok_rarity_w": next_tok_rarity_w,
        "ooc_assoc_share": ooc_assoc_share,
        "ooc_rare_assoc": ooc_rare_assoc,
        "exit_hfinal_push": exit_hfinal_push,
        "context_gain": context_gain,
        "route_purity": route_purity,
        "dual_route_strength": dual_route_strength,
        "down_cascade": down_cascade,
        "down_head_cascade": down_h,
        "down_gate_cascade": down_g,
        "exit_gram_align": exit_gram_align,
        "deadend_ratio": deadend_ratio,
        "exit_sharpness": exit_sharpness,
        "dc_mean_a": dc_mean_a,
    }


@torch.no_grad()
def _compute_full_attn_probs_batched(
    h_in: torch.Tensor,
    spec: Dict[str, Any],
    pos_emb: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Compute exact causal attention probability matrix `[B, H_q, L, L]` directly from frozen weights."""
    dev = h_in.device
    B, L, _ = h_in.shape
    H_q, H_kv, hd = spec["H_q"], spec["H_kv"], spec["hd"]
    g_rep = H_q // H_kv
    Wq = spec["W_q_proj"].to(device=dev, dtype=torch.float32)
    Wk = spec["W_k_proj"].to(device=dev, dtype=torch.float32)

    q_raw = h_in @ Wq.T
    if spec.get("b_q_proj") is not None:
        q_raw = q_raw + spec["b_q_proj"].to(device=dev, dtype=torch.float32)
    k_raw = h_in @ Wk.T
    if spec.get("b_k_proj") is not None:
        k_raw = k_raw + spec["b_k_proj"].to(device=dev, dtype=torch.float32)

    Q = q_raw.view(B, L, H_q, 2, hd)[:, :, :, 0, :]
    K = k_raw.view(B, L, H_kv, hd)
    Q = _rms_norm_zero_centered(Q, spec["q_norm_w"].to(dev), spec["q_norm_eps"]).transpose(1, 2)
    K = _rms_norm_zero_centered(K, spec["k_norm_w"].to(dev), spec["k_norm_eps"]).transpose(1, 2)

    cos, sin = pos_emb[0].float().to(dev), pos_emb[1].float().to(dev)
    rot_dim = int(cos.shape[-1])
    if rot_dim > 0:
        half = rot_dim // 2
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            tr, tp = t[..., :rot_dim], t[..., rot_dim:]
            tr_h = torch.cat([-tr[..., half:], tr[..., :half]], dim=-1)
            return torch.cat([tr * cos_u + tr_h * sin_u, tp], dim=-1)

        Q = _rot(Q)
        K = _rot(K)

    if g_rep > 1:
        K = K.repeat_interleave(g_rep, dim=1)

    scores = torch.matmul(Q, K.transpose(-2, -1)) * float(spec["scaling"])
    causal_mask = torch.triu(torch.ones((L, L), device=dev, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.view(1, 1, L, L), -1e9)
    return torch.softmax(scores, dim=-1)


@torch.no_grad()
def compute_head_layer_geometry(
    x_head_ctx: torch.Tensor,      # [N, L_ctx, H_r, hd] fp32
    x_head_iso: torch.Tensor,      # [N, H_r, hd] fp32
    h_in_full: torch.Tensor,       # [N, L_full, d] fp32
    h_final_ctx: torch.Tensor,     # [N, L_ctx, d] fp32
    chain_ids: torch.Tensor,       # [N, L_full] long
    chain_mech: Dict[str, torch.Tensor],
    t_start: int,
    spec: Dict[str, Any],
    pos_emb_fn: Any,
    E_exit: torch.Tensor,          # [V, d]
    down_attn_gate_gram: Optional[torch.Tensor],
    down_head_gram: Optional[torch.Tensor],
    down_gate_gram: Optional[torch.Tensor],
    G_exit: torch.Tensor,
    batch_size: int = 128,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Compute exact Q-invariant Free Variable #2 coordinates & zero-text DC for all H_r heads in one layer."""
    dev = x_head_ctx.device
    N, L_ctx, H_r, hd = x_head_ctx.shape
    N_tok = N * L_ctx
    chain_ids_dev = chain_ids.to(dev)
    L_full = int(chain_ids_dev.shape[1])

    W_o_raw = spec["W_o_proj"] if spec["kind"] == "full_attn" else spec["W_out"]
    W_o = W_o_raw.to(device=dev, dtype=torch.float32).view(-1, H_r, hd)  # [d, H_r, hd]
    d = int(W_o.shape[0])

    G_o = torch.einsum("dhk,dhl->hkl", W_o, W_o)  # [H_r, hd, hd]

    x_flat = x_head_ctx.reshape(N_tok, H_r, hd)
    Gx = torch.einsum("nhk,hkl->nhl", x_flat, G_o)
    e_tok = (x_flat * Gx).sum(dim=-1).clamp(min=0.0)       # [N_tok, H_r]
    e_chain = e_tok.view(N, L_ctx, H_r).mean(dim=1)        # [N, H_r]
    mean_e = e_chain.mean(dim=0)
    mean_e2 = (e_chain * e_chain).mean(dim=0)
    max_e = e_chain.max(dim=0).values

    head_out_rms = torch.sqrt(mean_e.clamp(min=1e-24))
    chain_breadth = (mean_e * mean_e) / (mean_e2 + 1e-24)
    spike_sharpness = torch.sqrt(max_e.clamp(min=0.0)) / (head_out_rms + 1e-12)

    # In-context Copy vs. Out-of-Context Associative energy share on our zero-prompt chains!
    is_copy_f = chain_mech["is_next_copy"].reshape(N_tok).to(dev)
    is_ooc_f = chain_mech["is_next_ooc"].reshape(N_tok).to(dev)
    next_rar_f = chain_mech["next_rarity"].reshape(N_tok).to(dev)
    has_next_f = chain_mech["has_next"].reshape(N_tok).to(dev)

    e_next = e_tok * has_next_f.unsqueeze(1)
    e_next_sum = e_next.sum(dim=0).clamp(min=1e-24)
    copy_next_share = (e_next * is_copy_f.unsqueeze(1)).sum(dim=0) / e_next_sum
    ooc_next_share = (e_next * is_ooc_f.unsqueeze(1)).sum(dim=0) / e_next_sum
    ooc_rare_next_share = (e_next * (is_ooc_f * next_rar_f).unsqueeze(1)).sum(dim=0) / e_next_sum

    # Exact cosine alignment of each head's highway output `y_h = W_o_h x_h` with final residual `h_final`!
    H_fin = F.normalize(h_final_ctx.reshape(N_tok, d).float(), dim=-1, eps=1e-12)
    # Project H_fin into head's hd space via W_o_h^T -> exact dot product `<y_h, h_fin>` with zero `[N, H, d]`!
    Wo_hfin = torch.einsum("nd,dhk->nhk", H_fin, W_o)  # [N_tok, H_r, hd]
    dot_hfin = (x_flat * Wo_hfin).sum(dim=-1)          # [N_tok, H_r]
    exit_hfinal_cos = (dot_hfin / (torch.sqrt(e_tok.clamp(min=1e-24)) + 1e-12)).mean(dim=0)

    # Context gain (`L=16` vs `L=1` isolated)
    Gx_iso = torch.einsum("nhk,hkl->nhl", x_head_iso, G_o)
    e_iso = (x_head_iso * Gx_iso).sum(dim=-1).clamp(min=0.0).mean(dim=0)
    context_gain = mean_e / (mean_e + e_iso + 1e-24)

    # Exact zero-text resting-balance (DC) & Resting Constancy
    mu_x = x_flat.mean(dim=0)
    dc_vecs = torch.einsum("dhk,hk->hd", W_o, mu_x)
    dc_e = (dc_vecs * dc_vecs).sum(dim=-1)
    resting_constancy = (dc_e / (mean_e + 1e-24)).clamp(0.0, 1.0)

    # Exact `write_erank` & centered downstream door couplings (100% Q-invariant!)
    xc = x_flat - mu_x.unsqueeze(0)
    Cx = torch.einsum("nhk,nhl->hkl", xc, xc) / float(N_tok)

    write_erank = torch.zeros(H_r, device=dev, dtype=torch.float32)
    down_attn_gate_cpl = torch.zeros(H_r, device=dev, dtype=torch.float32)
    down_head_cpl = torch.zeros(H_r, device=dev, dtype=torch.float32)
    down_gate_cpl = torch.zeros(H_r, device=dev, dtype=torch.float32)
    exit_align = torch.zeros(H_r, device=dev, dtype=torch.float32)

    for h in range(H_r):
        Go_h = 0.5 * (G_o[h].double() + G_o[h].double().T)
        ev_g, evec_g = torch.linalg.eigh(Go_h)
        ev_sqrt = ev_g.clamp(min=0.0).sqrt()
        Go_half = (evec_g * ev_sqrt.unsqueeze(0)) @ evec_g.T
        M_spec = Go_half @ Cx[h].double() @ Go_half
        write_erank[h] = _safe_erank_from_sym(M_spec)

        Wo_h = W_o[:, h, :]
        var_y = float((G_o[h] * Cx[h]).sum().clamp(min=1e-24).item())
        exit_gram_h = Wo_h.T @ G_exit @ Wo_h
        exit_align[h] = float((exit_gram_h * Cx[h]).sum().item()) / var_y
        if down_attn_gate_gram is not None:
            dag_h = Wo_h.T @ down_attn_gate_gram @ Wo_h
            down_attn_gate_cpl[h] = float((dag_h * Cx[h]).sum().item()) / var_y
        if down_head_gram is not None:
            dh_h = Wo_h.T @ down_head_gram @ Wo_h
            down_head_cpl[h] = float((dh_h * Cx[h]).sum().item()) / var_y
        if down_gate_gram is not None:
            dg_h = Wo_h.T @ down_gate_gram @ Wo_h
            down_gate_cpl[h] = float((dg_h * Cx[h]).sum().item()) / var_y

    deadend_exit_ratio = exit_align / (down_head_cpl + down_gate_cpl + exit_align + 1e-12)

    # Exact Attention Mechanics on a UNIFIED lookback scale across Full-Attn & DeltaNet!
    anchor_pos_mass = torch.zeros(H_r, device=dev, dtype=torch.float32)
    pos0_mass = torch.zeros(H_r, device=dev, dtype=torch.float32)
    self_mass = torch.zeros(H_r, device=dev, dtype=torch.float32)
    long_reach = torch.zeros(H_r, device=dev, dtype=torch.float32)
    mean_lookback_dist = torch.zeros(H_r, device=dev, dtype=torch.float32)
    conv_lag0_frac = torch.ones(H_r, device=dev, dtype=torch.float32)  # Full-Attn has no conv -> lag0 = 1.0!
    mirror_copy = torch.zeros(H_r, device=dev, dtype=torch.float32)
    is_full_attn = torch.full((H_r,), 1.0 if spec["kind"] == "full_attn" else 0.0, device=dev, dtype=torch.float32)

    H_in_ctx = h_in_full[:, t_start:, :].reshape(N_tok, d)
    Sigma_in = (H_in_ctx.T @ H_in_ctx) / float(N_tok)
    sig_norm = torch.sqrt(torch.trace(Sigma_in).clamp(min=1e-24))

    if spec["kind"] == "full_attn":
        p0_acc = torch.zeros(H_r, device=dev, dtype=torch.float64)
        ps_acc = torch.zeros(H_r, device=dev, dtype=torch.float64)
        pp_acc = torch.zeros(H_r, device=dev, dtype=torch.float64)
        pl_acc = torch.zeros(H_r, device=dev, dtype=torch.float64)
        dist_acc = torch.zeros(H_r, device=dev, dtype=torch.float64)
        n_pos_cnt = 0
        pos_idx = torch.arange(t_start, L_full, device=dev, dtype=torch.long)
        j_idx = torch.arange(L_full, device=dev, dtype=torch.float32)
        dist_mat = (pos_idx.float().unsqueeze(1) - j_idx.unsqueeze(0)).clamp(min=0.0)  # [L_ctx, L_full]
        for st in range(0, N, batch_size):
            ed = min(N, st + batch_size)
            hb = h_in_full[st:ed]
            pe = pos_emb_fn(hb)
            probs = _compute_full_attn_probs_batched(hb, spec, pe)
            p_ctx = probs[:, :, t_start:, :]  # [B, H_r, L_ctx, L_full]
            p0 = p_ctx[:, :, :, 0]
            ps = p_ctx[:, :, torch.arange(L_ctx, device=dev), pos_idx]
            pp = p_ctx[:, :, torch.arange(L_ctx, device=dev), (pos_idx - 1).clamp(min=0)]
            pl = (1.0 - p0 - ps - pp).clamp(min=0.0)
            p0_acc.add_(p0.sum(dim=(0, 2), dtype=torch.float64))
            ps_acc.add_(ps.sum(dim=(0, 2), dtype=torch.float64))
            pp_acc.add_(pp.sum(dim=(0, 2), dtype=torch.float64))
            pl_acc.add_(pl.sum(dim=(0, 2), dtype=torch.float64))
            dist_acc.add_((p_ctx * dist_mat.view(1, 1, L_ctx, L_full)).sum(dim=(0, 2, 3), dtype=torch.float64))
            n_pos_cnt += int(hb.shape[0]) * L_ctx
        pos0_mass = (p0_acc / float(n_pos_cnt)).float()
        self_mass = (ps_acc / float(n_pos_cnt)).float()
        prev_mass = (pp_acc / float(n_pos_cnt)).float()
        anchor_pos_mass = (pos0_mass + self_mass + prev_mass).clamp(0.0, 1.0)
        long_reach = (pl_acc / float(n_pos_cnt)).float()
        mean_lookback_dist = (dist_acc / float(n_pos_cnt)).float()

        H_kv = spec["H_kv"]
        g_rep = H_r // H_kv
        Wv = spec["W_v_proj"].to(device=dev, dtype=torch.float32).view(H_kv, hd, d)
        if g_rep > 1:
            Wv = Wv.repeat_interleave(g_rep, dim=0)
        Wo_t = W_o.permute(1, 2, 0)
        A_dir = torch.einsum("hvd,de->hve", Wv, Sigma_in)
        num_dir = (A_dir * Wo_t).sum(dim=(1, 2))
        Wo_g = torch.bmm(Wo_t, Wo_t.transpose(1, 2))
        Vv_g = torch.bmm(A_dir, Wv.transpose(1, 2))
        den_dir = torch.sqrt((Wo_g * Vv_g).sum(dim=(1, 2)).clamp(min=1e-24))
        mirror_copy = num_dir / (den_dir * sig_norm + 1e-24)
    else:
        A_exp = spec["A_log"].to(device=dev, dtype=torch.float32).exp()
        dt_bias = spec["dt_bias"].to(device=dev, dtype=torch.float32)
        W_a = spec["W_a"].to(device=dev, dtype=torch.float32)
        W_b = spec["W_b"].to(device=dev, dtype=torch.float32)

        a_ctx = H_in_ctx @ W_a.T
        b_ctx = H_in_ctx @ W_b.T
        alpha_v = torch.exp(-A_exp.unsqueeze(0) * F.softplus(a_ctx + dt_bias.unsqueeze(0)))
        beta_v = torch.sigmoid(b_ctx)
        alpha_bar = alpha_v.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        beta_bar = beta_v.mean(dim=0)

        long_reach = alpha_bar
        self_mass = (1.0 - alpha_bar) * beta_bar
        anchor_pos_mass = (1.0 - alpha_bar).clamp(0.0, 1.0)
        pos0_mass = torch.zeros_like(alpha_bar)
        # Expected truncated geometric lookback distance over window L_full (same units as Full-Attn!)
        lags = torch.arange(L_full, device=dev, dtype=torch.float32).unsqueeze(0)  # [1, L_full]
        geom_w = (alpha_bar.unsqueeze(1) ** lags)
        geom_w = geom_w / geom_w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        mean_lookback_dist = (geom_w * lags).sum(dim=1)

        # Pure-weight DeltaNet conv1d tap-0 vs multi-tap fraction (`conv_lag0_frac`: high = instant copy, low = multi-token n-gram memory!)
        key_dim = int(spec["key_dim"])
        conv_w = spec.get("conv_w")
        if conv_w is not None:
            cw_v = conv_w[2 * key_dim :, 0, :].float().view(H_r, hd, -1)  # [H_r, hd, K_conv]
            e_all_taps = (cw_v * cw_v).sum(dim=(1, 2)).clamp(min=1e-24)
            e_lag0 = (cw_v[:, :, -1] ** 2).sum(dim=1)
            conv_lag0_frac = (e_lag0 / e_all_taps).clamp(0.0, 1.0)

        W_v_dn = spec["W_qkv"][2 * key_dim :].to(device=dev, dtype=torch.float32).view(H_r, hd, d)
        Wo_t = W_o.permute(1, 2, 0)
        A_dir = torch.einsum("hvd,de->hve", W_v_dn, Sigma_in)
        num_dir = (A_dir * Wo_t).sum(dim=(1, 2))
        Wo_g = torch.bmm(Wo_t, Wo_t.transpose(1, 2))
        Vv_g = torch.bmm(A_dir, W_v_dn.transpose(1, 2))
        den_dir = torch.sqrt((Wo_g * Vv_g).sum(dim=(1, 2)).clamp(min=1e-24))
        mirror_copy = num_dir / (den_dir * sig_norm + 1e-24)

    # Peak-Event Exit Probing: Exact In-Chain vs. Out-of-Context Logit Push (100% Q-invariant!)
    k_pk = min(32, N_tok)
    in_chain_push = torch.zeros(H_r, device=dev, dtype=torch.float32)
    ooc_rare_push = torch.zeros(H_r, device=dev, dtype=torch.float32)
    self_tok_push = torch.zeros(H_r, device=dev, dtype=torch.float32)
    rarity_w = chain_mech["rarity_w"].to(dev)

    E_dt = E_exit.dtype
    for h in range(H_r):
        _, pk_idx = torch.topk(e_tok[:, h], k=k_pk, largest=True)
        xh_pk = x_flat[pk_idx, h, :]
        yh_pk = xh_pk @ W_o[:, h, :].T
        logits_pk = (yh_pk.to(E_dt) @ E_exit.T).float()
        l_mu = logits_pk.mean(dim=-1, keepdim=True)
        l_sd = logits_pk.std(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-12)
        z_pk = (logits_pk - l_mu) / l_sd

        c_ids = pk_idx // L_ctx
        p_ids = (pk_idx % L_ctx) + t_start
        seqs = chain_ids_dev[c_ids]
        row_ar = torch.arange(k_pk, device=dev, dtype=torch.long)

        curr_tok = seqs[row_ar, p_ids]
        self_tok_push[h] = z_pk[row_ar, curr_tok].mean()

        in_vals = []
        ooc_vals = []
        for qi in range(k_pk):
            t_cur = int(p_ids[qi].item())
            if t_cur > 0:
                prior_toks = seqs[qi, :t_cur]
                in_vals.append(z_pk[qi, prior_toks].max())
            else:
                in_vals.append(z_pk[qi, seqs[qi, 0]])
            z_ooc = z_pk[qi].clone()
            z_ooc[seqs[qi, : t_cur + 1]] = -1e9
            top_v_val, top_v_idx = torch.max(z_ooc, dim=0)
            ooc_vals.append(top_v_val.clamp(min=0.0) * rarity_w[top_v_idx])
        in_chain_push[h] = torch.stack(in_vals).mean()
        ooc_rare_push[h] = torch.stack(ooc_vals).mean()

    return (
        {
            "head_out_rms": head_out_rms,
            "chain_breadth": chain_breadth,
            "spike_sharpness": spike_sharpness,
            "copy_next_share": copy_next_share,
            "ooc_next_share": ooc_next_share,
            "ooc_rare_next_share": ooc_rare_next_share,
            "exit_hfinal_cos": exit_hfinal_cos,
            "context_gain": context_gain,
            "resting_constancy": resting_constancy,
            "write_erank": write_erank,
            "down_attn_gate_cpl": down_attn_gate_cpl,
            "down_head_cpl": down_head_cpl,
            "down_gate_cpl": down_gate_cpl,
            "exit_align": exit_align,
            "deadend_exit_ratio": deadend_exit_ratio,
            "anchor_pos_mass": anchor_pos_mass,
            "pos0_mass": pos0_mass,
            "self_mass": self_mass,
            "long_reach": long_reach,
            "mean_lookback_dist": mean_lookback_dist,
            "conv_lag0_frac": conv_lag0_frac,
            "mirror_copy": mirror_copy,
            "in_chain_push": in_chain_push,
            "ooc_rare_push": ooc_rare_push,
            "self_tok_push": self_tok_push,
            "is_full_attn": is_full_attn,
        },
        dc_vecs,
    )


# =============================================================================
# 3. Full 24-Layer Streamed Engine + `0% -> Core` Blind Assembly
# =============================================================================
@torch.no_grad()
def _precompute_backward_grams(
    specs: List[Dict[str, Any]],
    W_embed: torch.Tensor,
    E_exit: torch.Tensor,
    dev: torch.device,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Precompute exact Q-invariant Entry Gram, Exit Gram, and backward downstream door Grams (`< 0.5s`)."""
    n_layers = len(specs)
    V, d = int(E_exit.shape[0]), int(E_exit.shape[1])

    G_entry = torch.zeros((d, d), device=dev, dtype=torch.float32)
    G_exit = torch.zeros((d, d), device=dev, dtype=torch.float32)
    v_chunk = 32768
    for st in range(0, V, v_chunk):
        ed = min(V, st + v_chunk)
        e0 = W_embed[st:ed].to(device=dev, dtype=torch.float32)
        ec = E_exit[st:ed].float()
        G_entry.add_(e0.T @ e0)
        G_exit.add_(ec.T @ ec)
    G_entry = G_entry / (torch.trace(G_entry).clamp(min=1e-24) / float(d))
    G_exit = G_exit / (torch.trace(G_exit).clamp(min=1e-24) / float(d))

    layer_attn_gate_g: List[torch.Tensor] = []
    layer_head_g: List[torch.Tensor] = []
    layer_mlp_g: List[torch.Tensor] = []

    for spec in specs:
        in_g = (1.0 + spec["in_ln_w"].to(device=dev, dtype=torch.float32)).unsqueeze(0)
        post_g = (1.0 + spec["post_ln_w"].to(device=dev, dtype=torch.float32)).unsqueeze(0)

        Wg = spec["W_gate"].to(device=dev, dtype=torch.float32) * post_g
        Wu = spec["W_up"].to(device=dev, dtype=torch.float32) * post_g
        Gm = (Wg.T @ Wg) + (Wu.T @ Wu)
        Gm = Gm / (torch.trace(Gm).clamp(min=1e-24) / float(d))
        layer_mlp_g.append(Gm)

        if spec["kind"] == "full_attn":
            Wq = spec["W_q_proj"].to(device=dev, dtype=torch.float32) * in_g
            Wk = spec["W_k_proj"].to(device=dev, dtype=torch.float32) * in_g
            Wv = spec["W_v_proj"].to(device=dev, dtype=torch.float32) * in_g
            Gag = (Wq.T @ Wq) + (Wk.T @ Wk)
            Gh = Gag + (Wv.T @ Wv)
        else:
            Wa = spec["W_a"].to(device=dev, dtype=torch.float32) * in_g
            Wb = spec["W_b"].to(device=dev, dtype=torch.float32) * in_g
            Wqkv = spec["W_qkv"].to(device=dev, dtype=torch.float32) * in_g
            Gag = (Wa.T @ Wa) + (Wb.T @ Wb)
            Gh = Gag + (Wqkv.T @ Wqkv)

        Gag = Gag / (torch.trace(Gag).clamp(min=1e-24) / float(d))
        Gh = Gh / (torch.trace(Gh).clamp(min=1e-24) / float(d))
        layer_attn_gate_g.append(Gag)
        layer_head_g.append(Gh)

    down_attn_gate: List[Optional[torch.Tensor]] = [None] * n_layers
    down_head: List[Optional[torch.Tensor]] = [None] * n_layers
    down_gate: List[Optional[torch.Tensor]] = [None] * n_layers

    acc_ag = torch.zeros((d, d), device=dev, dtype=torch.float32)
    acc_h = torch.zeros((d, d), device=dev, dtype=torch.float32)
    acc_m = torch.zeros((d, d), device=dev, dtype=torch.float32)

    for r in range(n_layers - 1, -1, -1):
        if r < n_layers - 1:
            nd = float(n_layers - 1 - r)
            down_attn_gate[r] = (acc_ag / nd).clone()
            down_head[r] = (acc_h / nd).clone()
            down_gate[r] = (acc_m / nd).clone()
        acc_ag.add_(layer_attn_gate_g[r])
        acc_h.add_(layer_head_g[r])
        acc_m.add_(layer_mlp_g[r])

    return down_attn_gate, down_head, down_gate, G_entry, G_exit


@torch.no_grad()
def run_free_variable_2_pass(
    text_model: Any,
    lm_head: Any,
    chain_ids: torch.Tensor,    # [N, L_full] long on CPU
    anchor_ids: torch.Tensor,   # [N] long on CPU
    t_start: int = 4,
    batch_size: int = 64,
    m_chunk: int = 512,
    tag: str = "full_chain",
) -> Dict[str, Any]:
    """Stream all 24 layers ONE LAYER AT A TIME on locked zero-prompt chains -> full head & switch geometry."""
    t0 = time.perf_counter()
    dev = next(text_model.parameters()).device
    model_dtype = text_model.embed_tokens.weight.dtype
    n_layers = len(text_model.layers)
    N, L_full = int(chain_ids.shape[0]), int(chain_ids.shape[1])
    L_ctx = L_full - t_start
    d = int(text_model.embed_tokens.weight.shape[1])
    V = int(text_model.embed_tokens.weight.shape[0])
    M = int(text_model.layers[0].mlp.down_proj.in_features)

    final_ln_g = (1.0 + text_model.norm.weight.detach().float()).to(dev)
    E_exit = (lm_head.weight.detach().to(dev).float() * final_ln_g.unsqueeze(0)).to(model_dtype)
    chain_mech = compute_chain_token_mechanics(chain_ids, t_start=t_start, V=V, dev=dev)

    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()
    specs = [_extract_layer_spec(text_model.layers[r], r, rot_inv_freq) for r in range(n_layers)]
    down_attn_gate, down_head, down_gate, G_entry, G_exit = _precompute_backward_grams(
        specs, text_model.embed_tokens.weight.detach(), E_exit, dev
    )

    # Fast 1-pass extract of exact final-layer residual `h_final_ctx: [N, L_ctx, d]` (`~2.5s`)
    h_final_ctx = torch.empty((N, L_ctx, d), device=dev, dtype=torch.float32)
    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        out_f = text_model(input_ids=chain_ids[st:ed].to(dev), use_cache=False)
        h_final_ctx[st:ed] = out_f.last_hidden_state[:, t_start:, :].detach().float()

    h_chain = text_model.embed_tokens(chain_ids.to(dev))
    h_iso = text_model.embed_tokens(anchor_ids.to(dev).unsqueeze(1))

    head_meta: List[Dict[str, Any]] = []
    head_feats_lists: Dict[str, List[torch.Tensor]] = {}
    head_dc_list: List[torch.Tensor] = []
    sw_feats_lists: Dict[str, List[torch.Tensor]] = {}
    sw_dc_mean_a_list: List[torch.Tensor] = []

    def _pos_emb_fn_full(hb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B_loc = int(hb.shape[0])
        pos_1d = torch.arange(L_full, device=hb.device, dtype=torch.long)
        mrope_pos = pos_1d.view(1, 1, L_full).expand(3, B_loc, L_full)
        return text_model.rotary_emb(hb, mrope_pos)

    for r in range(n_layers):
        blk = text_model.layers[r]
        spec = specs[r]
        is_full = spec["kind"] == "full_attn"
        H_r = spec["H_q"] if is_full else spec["H_v"]
        hd = spec["hd"] if is_full else spec["dv"]

        for h in range(H_r):
            head_meta.append({"layer": r, "head": h, "kind": spec["kind"]})

        proj_mod = blk.self_attn.o_proj if is_full else blk.linear_attn.out_proj
        x_head_ctx_buf = torch.empty((N, L_ctx, H_r, hd), device=dev, dtype=torch.float32)
        h_in_full_buf = torch.empty((N, L_full, d), device=dev, dtype=torch.float32)
        h_pa_ctx_buf = torch.empty((N, L_ctx, d), device=dev, dtype=torch.float32)
        h_next_chain = torch.empty_like(h_chain)

        cap_x: List[torch.Tensor] = []
        cap_pa: List[torch.Tensor] = []

        def _hook_o(_mod, inp):
            cap_x.append(inp[0].detach().float())

        def _hook_pa(_mod, _inp, out):
            cap_pa.append(out.detach().float())

        h1 = proj_mod.register_forward_pre_hook(_hook_o)
        h2 = blk.post_attention_layernorm.register_forward_hook(_hook_pa)
        try:
            for st in range(0, N, batch_size):
                ed = min(N, st + batch_size)
                hb = h_chain[st:ed]
                h_in_full_buf[st:ed] = _rms_norm_zero_centered(hb, spec["in_ln_w"].to(dev), spec["in_ln_eps"])
                cap_x.clear()
                cap_pa.clear()
                h_out = step_single_qwen35_layer(text_model, r, hb)
                h_next_chain[st:ed] = h_out
                x_head_ctx_buf[st:ed] = cap_x[0][:, t_start:, :].view(ed - st, L_ctx, H_r, hd)
                h_pa_ctx_buf[st:ed] = cap_pa[0][:, t_start:, :]

            x_head_iso_buf = torch.empty((N, H_r, hd), device=dev, dtype=torch.float32)
            h_pa_iso_buf = torch.empty((N, d), device=dev, dtype=torch.float32)
            h_next_iso = torch.empty_like(h_iso)
            for st in range(0, N, batch_size):
                ed = min(N, st + batch_size)
                hb_i = h_iso[st:ed]
                cap_x.clear()
                cap_pa.clear()
                h_out_i = step_single_qwen35_layer(text_model, r, hb_i)
                h_next_iso[st:ed] = h_out_i
                x_head_iso_buf[st:ed] = cap_x[0][:, 0, :].view(ed - st, H_r, hd)
                h_pa_iso_buf[st:ed] = cap_pa[0][:, 0, :]
        finally:
            h1.remove()
            h2.remove()

        h_met, h_dc = compute_head_layer_geometry(
            x_head_ctx=x_head_ctx_buf,
            x_head_iso=x_head_iso_buf,
            h_in_full=h_in_full_buf,
            h_final_ctx=h_final_ctx,
            chain_ids=chain_ids,
            chain_mech=chain_mech,
            t_start=t_start,
            spec=spec,
            pos_emb_fn=_pos_emb_fn_full,
            E_exit=E_exit,
            down_attn_gate_gram=down_attn_gate[r],
            down_head_gram=down_head[r],
            down_gate_gram=down_gate[r],
            G_exit=G_exit,
            batch_size=batch_size,
        )
        h_met["layer_idx"] = torch.full((H_r,), float(r), device=dev, dtype=torch.float32)
        for k, v in h_met.items():
            head_feats_lists.setdefault(k, []).append(v.detach().cpu())
        head_dc_list.append(h_dc.detach().cpu())

        sw_met = compute_switch_block_geometry(
            h_pa_chain=h_pa_ctx_buf,
            h_pa_iso=h_pa_iso_buf,
            h_final_ctx=h_final_ctx,
            tok_ids_ctx=chain_ids[:, t_start:],
            chain_mech=chain_mech,
            W_gate=spec["W_gate"],
            W_up=spec["W_up"],
            W_down=spec["W_down"],
            E_exit=E_exit,
            down_head_gram=down_head[r],
            down_gate_gram=down_gate[r],
            G_entry=G_entry,
            G_exit=G_exit,
            m_chunk=m_chunk,
        )
        sw_met["layer_idx"] = torch.full((M,), float(r), device=dev, dtype=torch.float32)
        sw_dc_mean_a_list.append(sw_met.pop("dc_mean_a").detach().cpu())
        for k, v in sw_met.items():
            sw_feats_lists.setdefault(k, []).append(v.detach().cpu())

        h_chain = h_next_chain
        h_iso = h_next_iso
        del x_head_ctx_buf, x_head_iso_buf, h_in_full_buf, h_pa_ctx_buf, h_pa_iso_buf

    head_feats: Dict[str, torch.Tensor] = {k: torch.cat(v, dim=0) for k, v in head_feats_lists.items()}
    head_dc_means = torch.cat(head_dc_list, dim=0)
    sw_feats: Dict[str, torch.Tensor] = {k: torch.stack(v, dim=0) for k, v in sw_feats_lists.items()}
    sw_dc_mean_a = torch.stack(sw_dc_mean_a_list, dim=0)

    # =========================================================================
    # Equal-Weight (`+1 / -1`) First-Principles Physical Composite Axes (ZERO Fitting!)
    # =========================================================================
    r_h = {k: rank_standardize(v) for k, v in head_feats.items()}
    head_axes: Dict[str, torch.Tensor] = {
        # Placeholders: short lookback horizon + local self/anchor parking (zero sign cancellation!)
        "axis_placeholder": (
            r_h["self_mass"] + r_h["anchor_pos_mass"] - r_h["long_reach"] - r_h["mean_lookback_dist"]
        ) / 4.0,
        # Open-Book Copy Pointers: high-rank broad writer (can copy ANY novel token!) + instant lag-0 conv + in-chain copy + long reach + loud!
        "axis_open_copy": (
            r_h["write_erank"]
            + r_h["chain_breadth"]
            + r_h["copy_next_share"]
            + r_h["conv_lag0_frac"]
            + r_h["long_reach"]
            + r_h["head_out_rms"]
            + r_h["in_chain_push"]
        ) / 7.0,
        # Control-Bus Scaffolding: steers downstream attention/memory doors + non-exit + broad across chains
        "axis_control_bus": (
            r_h["down_attn_gate_cpl"] + r_h["down_head_cpl"] - r_h["exit_hfinal_cos"] - r_h["head_out_rms"]
        ) / 4.0,
        # Encyclopedia Memory-Bank: deep loud final-output writer + lower rank (focused facts, not arbitrary copy!) + sharp spikes + multi-tap n-gram + OOC rare recall + long reach
        "axis_memory_bank": (
            r_h["head_out_rms"]
            + r_h["exit_hfinal_cos"]
            - r_h["write_erank"]
            + r_h["spike_sharpness"]
            + r_h["ooc_rare_next_share"]
            - r_h["conv_lag0_frac"]
            + r_h["mean_lookback_dist"]
        ) / 7.0,
        # Direct Encyclopedia vs. Open-Book Copy separator (strictly physical!)
        "axis_enc_vs_open": (
            -r_h["write_erank"]
            - r_h["chain_breadth"]
            + r_h["spike_sharpness"]
            - r_h["conv_lag0_frac"]
            + r_h["ooc_rare_next_share"]
            - r_h["copy_next_share"]
        ) / 6.0,
    }
    head_axes["axis_head_core_priority"] = (
        torch.maximum(
            torch.maximum(rank_standardize(head_axes["axis_placeholder"]), rank_standardize(head_axes["axis_open_copy"])),
            rank_standardize(head_axes["axis_control_bus"]),
        )
        - rank_standardize(head_axes["axis_memory_bank"])
    )

    r_s = {k: rank_standardize(v) for k, v in sw_feats.items()}
    sw_axes: Dict[str, torch.Tensor] = {
        # Act-1 Early Single-Word Entity Readers (pinned to rare input words, close to Entry, perpendicular keyhole!)
        "axis_act1_entity_pin": (
            r_s["tok_pin_rarity"]
            + r_s["tok_rarity_w"]
            + r_s["tok_pin_r2"]
            + r_s["wg_entry_align"]
            - r_s["w_gate_up_abs_cos"]
            - r_s["context_gain"]
        ) / 6.0,
        # Act-2 Dead-End Out-of-Context Memorized Bloat (OOC rare next-word recall + perpendicular keyhole + dead-end + sharp Up-door spike + low cascade!)
        "axis_act2_deadend_bloat": (
            r_s["ooc_assoc_share"]
            + r_s["ooc_rare_assoc"]
            + r_s["next_tok_rarity_w"]
            + r_s["deadend_ratio"]
            - r_s["down_cascade"]
            - r_s["w_gate_up_abs_cos"]
            + r_s["door_ug_asym"]
            + r_s["spike_sharpness"]
        ) / 8.0,
        # Unified Whole-Switch Memorized-vs-Reasoning Contrast (strictly equal +/- 1 unit weights!)
        "axis_enc_vs_reas": (
            r_s["ooc_rare_assoc"]
            + r_s["ooc_assoc_share"]
            + r_s["tok_pin_rarity"]
            + r_s["tok_rarity_w"]
            + r_s["next_tok_rarity_w"]
            - r_s["w_gate_up_abs_cos"]
            + r_s["deadend_ratio"]
            - r_s["fold_breadth"]
        ) / 8.0,
        # Pure Reasoning Core Priority (protects smooth aligned folds, broad participation, downstream cascade, & dual-purpose switches!)
        "axis_switch_core_priority": (
            r_s["w_gate_up_abs_cos"]
            + r_s["fold_breadth"]
            + r_s["down_cascade"]
            + r_s["dual_route_strength"]
            - r_s["ooc_rare_assoc"]
            - r_s["deadend_ratio"]
            - r_s["spike_sharpness"]
        ) / 7.0,
    }

    # =========================================================================
    # `0% -> Core` Intrinsic Smooth-Sheet Closure Curve & Blind Auto-Lock
    # =========================================================================
    H_tot = len(head_meta)
    head_smooth_mass = (head_feats["head_out_rms"] ** 2) * head_feats["chain_breadth"]
    head_smooth_mass = head_smooth_mass / head_smooth_mass.sum().clamp(min=1e-24)
    head_prio = head_axes["axis_head_core_priority"]
    head_order = torch.argsort(head_prio, descending=True, stable=True)

    head_closure_curve = []
    cum_h_mass = torch.cumsum(head_smooth_mass[head_order], dim=0)
    mem_z = (head_axes["axis_memory_bank"] - head_axes["axis_memory_bank"].mean()) / (
        head_axes["axis_memory_bank"].std(unbiased=False) + 1e-8
    )
    for k_keep in sorted({
        int(round(H_tot * f)) for f in (0.25, 0.50, 0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.9524, 0.9762, 1.0)
    }):
        k_keep = max(1, min(H_tot, k_keep))
        k_cut = H_tot - k_keep
        tail_idx = head_order[k_keep:]
        head_closure_curve.append({
            "k_keep": k_keep,
            "k_cut": k_cut,
            "keep_frac": round(k_keep / float(H_tot), 4),
            "smooth_mass_retained": round(float(cum_h_mass[k_keep - 1].item()), 5),
            "cut_tail_mem_z": round(float(mem_z[tail_idx].mean().item()), 4) if k_cut > 0 else 0.0,
        })

    shield_h = (
        (head_axes["axis_placeholder"] > 0.25)
        | (head_axes["axis_open_copy"] > 0.25)
        | (head_axes["axis_control_bus"] > 0.25)
        | (head_feats["is_full_attn"] > 0.5)
    )
    cand_cut_h = (~shield_h) & (mem_z > 1.5) & (head_prio < 0.0)
    cut_head_indices = [int(i) for i in torch.nonzero(cand_cut_h, as_tuple=False).squeeze(-1).tolist()]
    cut_head_indices.sort(key=lambda i: float(mem_z[i].item()), reverse=True)
    cut_head_meta = [head_meta[i] for i in cut_head_indices]

    sw_smooth_mass = (sw_feats["out_rms"] ** 2) * sw_feats["fold_breadth"]
    sw_smooth_mass_flat = (sw_smooth_mass / sw_smooth_mass.sum().clamp(min=1e-24)).reshape(-1)
    sw_prio_flat = sw_axes["axis_switch_core_priority"].reshape(-1)
    sw_bloat_flat = sw_axes["axis_act2_deadend_bloat"].reshape(-1)
    sw_bloat_z = (sw_bloat_flat - sw_bloat_flat.mean()) / (sw_bloat_flat.std(unbiased=False) + 1e-8)

    sw_dual_f = sw_feats["dual_route_strength"].reshape(-1)
    sw_down_f = sw_feats["down_cascade"].reshape(-1)
    sw_shield = (sw_dual_f > torch.median(sw_dual_f)) | (sw_down_f > torch.median(sw_down_f))
    sw_cut_mask_flat = (~sw_shield) & (sw_bloat_z > 1.5) & (sw_prio_flat < 0.0)
    sw_cut_mask = sw_cut_mask_flat.view(n_layers, M)

    sw_order = torch.argsort(sw_prio_flat, descending=True, stable=True)
    cum_s_mass = torch.cumsum(sw_smooth_mass_flat[sw_order], dim=0)
    n_sw_tot = n_layers * M
    switch_closure_curve = []
    for f_keep in (0.50, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 1.0):
        k_keep = max(1, min(n_sw_tot, int(round(n_sw_tot * f_keep))))
        k_cut = n_sw_tot - k_keep
        tail_idx = sw_order[k_keep:]
        switch_closure_curve.append({
            "k_keep": k_keep,
            "k_cut": k_cut,
            "keep_frac": round(k_keep / float(n_sw_tot), 4),
            "smooth_mass_retained": round(float(cum_s_mass[k_keep - 1].item()), 5),
            "cut_tail_bloat_z": round(float(sw_bloat_z[tail_idx].mean().item()), 4) if k_cut > 0 else 0.0,
        })

    n_nan, n_inf = 0, 0
    for d_map in (head_feats, head_axes, sw_feats, sw_axes):
        for t in d_map.values():
            n_nan += int(torch.isnan(t).sum().item())
            n_inf += int(torch.isinf(t).sum().item())

    elapsed = time.perf_counter() - t0
    return {
        "meta": {
            "tag": tag,
            "n_chains": N,
            "chain_len": L_full,
            "t_start": t_start,
            "n_layers": n_layers,
            "d": d,
            "M": M,
            "n_heads": H_tot,
            "n_switches": n_sw_tot,
            "elapsed_sec": round(elapsed, 3),
            "n_nan": n_nan,
            "n_inf": n_inf,
        },
        "head_meta": head_meta,
        "head_feats": head_feats,
        "head_axes": head_axes,
        "sw_feats": sw_feats,
        "sw_axes": sw_axes,
        "head_closure_curve": head_closure_curve,
        "switch_closure_curve": switch_closure_curve,
        "locked_core": {
            "rule": "blind_0_to_core_pure_weight_gt_1p5sigma_shielded",
            "n_heads_total": H_tot,
            "n_heads_kept": H_tot - len(cut_head_indices),
            "n_heads_cut": len(cut_head_indices),
            "cut_head_indices": cut_head_indices,
            "cut_head_meta": cut_head_meta,
            "head_dc_means": head_dc_means,
            "n_switches_total": n_sw_tot,
            "n_switches_cut": int(sw_cut_mask.sum().item()),
            "n_switches_kept": n_sw_tot - int(sw_cut_mask.sum().item()),
            "cut_switch_mask": sw_cut_mask.to(torch.bool),
            "sw_dc_mean_a": sw_dc_mean_a.to(torch.float32),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Free Variable #2: Pure-Weight Reasoning Core Geometry Engine")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--chain_len", type=int, default=16)
    ap.add_argument("--t_start", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--m_chunk", type=int, default=512)
    ap.add_argument("--chain_cache_pt", type=str, default="")
    ap.add_argument("--out_pt", type=str, required=True)
    ap.add_argument("--out_single_pass_pt", type=str, default="")
    ap.add_argument("--compare_single_pass", action="store_true")
    ap.add_argument("--out_summary_json", type=str, default="")
    args = ap.parse_args()

    set_exact_determinism()
    t_all = time.perf_counter()
    text_model, lm_head, _, dtype = load_frozen_weights_only(args.model)
    dev = next(text_model.parameters()).device

    t_anc0 = time.perf_counter()
    cache_p = Path(args.chain_cache_pt) if args.chain_cache_pt else None
    if cache_p is not None and cache_p.is_file():
        cached = torch.load(str(cache_p), map_location="cpu", weights_only=False)
        anchor_ids = cached["anchor_ids"]
        chain_ids = cached["chain_ids"]
        dt_anc = 0.0
        dt_chain = 0.0
        print(f"[loaded cached deterministic chains] {cache_p} ({chain_ids.shape})")
    else:
        anc = fast_select_exact_anchors_q_equiv(text_model.embed_tokens.weight.detach(), n_points=args.n_points, dev=dev)
        anchor_ids = anc["anchor_ids"].detach().cpu()
        dt_anc = time.perf_counter() - t_anc0
        t_ch0 = time.perf_counter()
        ch = build_full_depth_det_chains(
            text_model,
            lm_head,
            anchor_ids.to(dev),
            chain_len=args.chain_len,
            batch_size=max(64, args.batch_size),
        )
        chain_ids = ch["chain_ids"]
        dt_chain = time.perf_counter() - t_ch0
        if cache_p is not None:
            atomic_torch_save({"anchor_ids": anchor_ids, "chain_ids": chain_ids}, str(cache_p))
        print(f"[built locked Free-Var-1 chains] anchors={dt_anc:.2f}s, chains={dt_chain:.2f}s, shape={tuple(chain_ids.shape)}")

    res_full = run_free_variable_2_pass(
        text_model,
        lm_head,
        chain_ids=chain_ids,
        anchor_ids=anchor_ids,
        t_start=args.t_start,
        batch_size=args.batch_size,
        m_chunk=args.m_chunk,
        tag="full_chain_L16",
    )
    res_full["meta"]["select_anchors_sec"] = round(dt_anc, 3)
    res_full["meta"]["chain_gen_sec"] = round(dt_chain, 3)
    sz_mb = atomic_torch_save(res_full, args.out_pt, max_mb=75.0)
    print(
        f"[saved] {args.out_pt} ({sz_mb:.2f} MiB) | geo_pass={res_full['meta']['elapsed_sec']:.2f}s | "
        f"cut_heads={res_full['locked_core']['n_heads_cut']}/{res_full['locked_core']['n_heads_total']} | "
        f"cut_switches={res_full['locked_core']['n_switches_cut']}/{res_full['locked_core']['n_switches_total']}"
    )

    summary: Dict[str, Any] = {
        "strictly_pure_weight_zero_text": True,
        "dtype": str(dtype),
        "elapsed_total_sec": round(time.perf_counter() - t_all, 3),
        "full_chain": {
            "meta": res_full["meta"],
            "locked_core_counts": {
                "n_heads_cut": res_full["locked_core"]["n_heads_cut"],
                "n_heads_total": res_full["locked_core"]["n_heads_total"],
                "cut_heads": [f"L{m['layer']}_{m['kind'][:2]}h{m['head']}" for m in res_full["locked_core"]["cut_head_meta"]],
                "n_switches_cut": res_full["locked_core"]["n_switches_cut"],
                "n_switches_total": res_full["locked_core"]["n_switches_total"],
                "cut_switches_by_layer": [int(res_full["locked_core"]["cut_switch_mask"][r].sum().item()) for r in range(res_full["meta"]["n_layers"])],
            },
            "head_closure_curve": res_full["head_closure_curve"],
            "switch_closure_curve": res_full["switch_closure_curve"],
        },
    }

    if args.compare_single_pass:
        t_sp0 = time.perf_counter()
        sp_chains = build_single_pass_lock_chains(text_model, anchor_ids, chain_len=args.chain_len)
        dt_sp_chain = time.perf_counter() - t_sp0
        res_sp = run_free_variable_2_pass(
            text_model,
            lm_head,
            chain_ids=sp_chains,
            anchor_ids=anchor_ids,
            t_start=args.t_start,
            batch_size=args.batch_size,
            m_chunk=args.m_chunk,
            tag="single_pass_lock_L16",
        )
        res_sp["meta"]["chain_gen_sec"] = round(dt_sp_chain, 3)
        if args.out_single_pass_pt:
            sp_mb = atomic_torch_save(res_sp, args.out_single_pass_pt, max_mb=75.0)
            print(f"[saved single-pass] {args.out_single_pass_pt} ({sp_mb:.2f} MiB) | geo_pass={res_sp['meta']['elapsed_sec']:.2f}s")

        def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
            ra = rank_standardize(a).reshape(-1)
            rb = rank_standardize(b).reshape(-1)
            return round(float((ra * rb).sum().item() / (ra.norm().item() * rb.norm().item() + 1e-12)), 4)

        summary["single_pass_comparison"] = {
            "head_axes_spearman": {k: _corr(res_full["head_axes"][k], res_sp["head_axes"][k]) for k in res_full["head_axes"]},
            "switch_axes_spearman": {k: _corr(res_full["sw_axes"][k], res_sp["sw_axes"][k]) for k in res_full["sw_axes"]},
            "single_pass_meta": res_sp["meta"],
        }

    if args.out_summary_json:
        atomic_json_save(summary, args.out_summary_json)
        print(f"[saved summary] {args.out_summary_json}")


if __name__ == "__main__":
    main()
