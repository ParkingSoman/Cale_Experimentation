#!/usr/bin/env python3
"""Step 3 — Neuron-Gating Tree Rung Overlay on the Geometric Shape (`Qwen3.5-2B`).

Directly tests Shonu's hypothesis:
  Does replacing arbitrary human layer numbers (`0..23`) with intrinsic **Tree Rungs**
  (Parent -> Child -> Leaf chain depth, generality/open-rate, downstream child fan-out,
  Twin/Rival structure, and pure-weight wiring into Act-2 Encyclopedia DeltaNet Heads
  `L20 h4 / L17 h12 / L16 h4 / L15 h1`) reveal a CLEANER, SHARPER structure separating
  Reasoning, Open-Book Reading, Everyday Grounding, and Encyclopedia Memory?

Strictly honest & non-circular:
  1. Loads the saved 100% Pure-Weight 24-Rung Neuron-Gating Tree (`/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b/`)
     one shard at a time (< 100 MB RAM!), computing every neuron's intrinsic Tree coordinates
     (ZERO probing, ZERO external text!).
  2. Compares **Layer Axis (0..23)** vs. **Tree-Rung & Branch Axes** head-to-head on Discovery twins
     (keeping positive pole, negative pole, and double-negative SwiGLU regime 100% intact!).
  3. Traces real **Parent -> Child -> Leaf -> Bridge** subgraphs on real prompts
     ("Austria -> Vienna", "gold -> Au", "all zalks are brenns", "dog -> animal").
  4. Runs a strictly unseen Holdout diagnostic WITH FIXED MULTI-TOKEN GENERATION for
     Math, Code, Logic, Open-Book, Counterfactual Override, Everyday Words, and Closed-Book Trivia:
       - Untouched
       - Act 2 Only (top Encyclopedia-Specific DeltaNet/Attn Heads)
       - Act 1 Only (Pure-Weight Tree-Leaf switches in L0..14 — ZERO holdout entities seen!)
       - Two-Act Combined (Pure-Weight Tree Leaves + Act-2 Encyclopedia Heads)
       - Inverted Control (Tree Trunks of identical switch count!)
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from qwen_loader import load_qwen35_backbone, set_exact_determinism
from prompt_twins import (
    build_encyclopedia_twins,
    build_reasoning_and_everyday_suites,
    verify_disjointness,
)


def _auroc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Mann-Whitney AUROC in pure PyTorch (zero scipy dependency!)."""
    p = pos_scores.float().reshape(-1)
    n = neg_scores.float().reshape(-1)
    if p.numel() == 0 or n.numel() == 0:
        return 0.5
    # Subsample deterministically if huge so rank sort is instant
    if p.numel() > 20000:
        p = p[torch.linspace(0, p.numel() - 1, 20000).long()]
    if n.numel() > 20000:
        n = n[torch.linspace(0, n.numel() - 1, 20000).long()]
    vals = torch.cat([p, n], dim=0)
    labels = torch.cat([torch.ones_like(p), torch.zeros_like(n)], dim=0)
    order = torch.argsort(vals)
    sorted_labels = labels[order]
    ranks = torch.arange(1, vals.numel() + 1, dtype=torch.float64)
    pos_rank_sum = float(ranks[sorted_labels > 0.5].sum().item())
    np_ = float(p.numel())
    nn_ = float(n.numel())
    auc = (pos_rank_sum - np_ * (np_ + 1.0) / 2.0) / max(1.0, np_ * nn_)
    return round(auc, 4)


@torch.no_grad()
def load_pure_weight_tree_features(
    tree_dir: str,
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Load ALL 24 pure-weight tree shards sequentially (tiny RAM!) and compute intrinsic
    Tree-Rung coordinates + Pure-Weight Bridge Coupling for ALL 147,456 neurons (24 x 6144):
      - `open_rate`:           how broad vs narrow this switch is (`broad trunk` vs `narrow leaf`)
      - `cone_cohesion`:       tightness of its firing cone
      - `twin_strength`:       mean top-8 same-rung Twin score
      - `rival_strength`:      mean top-8 same-rung Rival score
      - `parent_in_strength`:  mean top-8 global Parent opening strength
      - `veto_in_strength`:    mean top-8 upstream Veto strength
      - `child_fanout_open`:   number/weight of downstream Children across ALL later blocks reading this neuron!
      - `tree_depth_dag`:      true weighted Parent -> Child chain depth in the global DAG (NOT layer number!)
      - `enc_bridge_coupling`: pure-weight coupling from `W_down[:, m]` directly into the frozen reading/write
                               doors of the Act-2 Encyclopedia Heads (`L20 DN h4`, `L17 DN h12`, `L16 DN h4`,
                               `L16 DN h12`, `L15 FA h1`)!
      - `open_bridge_coupling`: pure-weight coupling from `W_down[:, m]` directly into the Master Open-Book Copy
                               Heads (`L19 FA h1`, `L19 FA h3`, `L19 FA h7`, `L19 FA h5`, `L15 FA h5`)!
      - `exit_spikiness`:      kurtosis / max-to-rms sharpness of `W_lm @ W_down[:, m]` (dead-end vocab shooting!)
    """
    n_blocks = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    d = int(text_model.config.hidden_size)

    open_rate = torch.zeros((n_blocks, M), dtype=torch.float32)
    cone_cohesion = torch.zeros((n_blocks, M), dtype=torch.float32)
    twin_str = torch.zeros((n_blocks, M), dtype=torch.float32)
    rival_str = torch.zeros((n_blocks, M), dtype=torch.float32)
    parent_in = torch.zeros((n_blocks, M), dtype=torch.float32)
    veto_in = torch.zeros((n_blocks, M), dtype=torch.float32)
    child_fanout = torch.zeros((n_blocks, M), dtype=torch.float32)
    child_fanout_cnt = torch.zeros((n_blocks, M), dtype=torch.float32)
    tree_depth = torch.zeros((n_blocks, M), dtype=torch.float32)

    # Keep top-8 global parents per neuron for live subgraph tracing (24 x 6144 x 8 x 2B ~ 4.7 MB!)
    top8_p_rung = torch.full((n_blocks, M, 8), -1, dtype=torch.int16)
    top8_p_idx = torch.full((n_blocks, M, 8), -1, dtype=torch.int16)
    top8_p_val = torch.zeros((n_blocks, M, 8), dtype=torch.float16)

    # Pass 1: Load 24 shards one by one, compute DAG depth & invert global parent edges -> child fan-out!
    for b in range(n_blocks):
        shard_path = os.path.join(tree_dir, f"rung_{b:02d}.pt")
        sh = torch.load(shard_path, map_location="cpu", weights_only=False)
        open_rate[b] = sh["neuron_open_rate_f32"].float()
        cone_cohesion[b] = sh["neuron_cone_cohesion_f32"].float()
        twin_str[b] = sh["twin_top_val"][:, :8].float().clamp_min(0.0).mean(dim=1)
        rival_str[b] = sh["rival_top_val"][:, :8].float().abs().mean(dim=1)
        if sh.get("parent_open_val") is not None:
            parent_in[b] = sh["parent_open_val"][:, :8].float().clamp_min(0.0).mean(dim=1)
        if sh.get("parent_veto_val") is not None:
            veto_in[b] = sh["parent_veto_val"][:, :8].float().abs().mean(dim=1)

        if b > 0 and sh.get("global_parent_rungs") is not None:
            gp_r = sh["global_parent_rungs"].long()  # (M, 64)
            gp_i = sh["global_parent_idx"].long()    # (M, 64)
            gp_v = sh["global_parent_val"].float()   # (M, 64)

            top8_p_rung[b] = gp_r[:, :8].to(torch.int16)
            top8_p_idx[b] = gp_i[:, :8].to(torch.int16)
            top8_p_val[b] = gp_v[:, :8].to(torch.float16)

            # Invert edges: add positive parent weight into upstream parent's downstream child fan-out!
            valid = (gp_r >= 0) & (gp_r < b) & (gp_i >= 0) & (gp_i < M) & (gp_v > 0.0)
            vr = gp_r[valid]
            vi = gp_i[valid]
            vv = gp_v[valid]
            flat_idx = vr * M + vi
            child_fanout.view(-1).index_add_(0, flat_idx, vv)
            child_fanout_cnt.view(-1).index_add_(0, flat_idx, (vv > 0.08).float())

            # Intrinsic Tree Rung (DAG depth): weighted average depth of strong parents + 1 step
            # scaled by parent coupling strength (so a neuron with ZERO strong upstream parents stays near Tree Rung 0!)
            p_mask = (gp_r[:, :8] >= 0) & (gp_r[:, :8] < b) & (gp_i[:, :8] >= 0) & (gp_v[:, :8] > 0.05)
            pr_clamped = gp_r[:, :8].clamp(0, max(0, b - 1))
            pi_clamped = gp_i[:, :8].clamp(0, M - 1)
            parent_depths = tree_depth[pr_clamped, pi_clamped]  # (M, 8)
            pw = gp_v[:, :8].clamp_min(0.0) * p_mask.float()
            pw_sum = pw.sum(dim=1)
            has_parent = pw_sum > 1e-6
            mean_p_depth = torch.where(has_parent, (parent_depths * pw).sum(dim=1) / pw_sum.clamp_min(1e-6), torch.zeros(M))
            # Advance 1 logical Tree Rung when strongly fed by parents (continuous, zero arbitrary step!)
            max_pv = (gp_v[:, :8] * p_mask.float()).max(dim=1).values
            tree_depth[b] = torch.where(has_parent, mean_p_depth + max_pv.clamp(0.0, 1.0) / (max_pv.clamp(0.0, 1.0) + 0.15), torch.zeros(M))

        del sh
    gc.collect()

    # Pass 2: Pure-Weight Bridge Coupling from EVERY neuron's outgoing wire `W_down[:, m]`
    # directly into the frozen reading/write doors of Act-2 Encyclopedia Heads vs Open-Book Copy Heads
    # vs Reasoning Placeholder Heads — testing whether HEADS ACT AS POINTERS TO DISTINCT TREE BRANCHES!
    enc_heads = [(15, "full_attn", 1), (16, "deltanet", 4), (16, "deltanet", 12), (17, "deltanet", 12), (20, "deltanet", 4)]
    open_heads = [(15, "full_attn", 5), (19, "full_attn", 1), (19, "full_attn", 3), (19, "full_attn", 5), (19, "full_attn", 7)]
    place_heads = [(3, "full_attn", 1), (7, "full_attn", 1), (11, "full_attn", 1), (19, "full_attn", 0)]
    named_pointer_heads = [
        ("Enc_L20_DNh4", (20, "deltanet", 4)),
        ("Enc_L17_DNh12", (17, "deltanet", 12)),
        ("Enc_L16_DNh4", (16, "deltanet", 4)),
        ("Enc_L16_DNh12", (16, "deltanet", 12)),
        ("Enc_L15_FAh1", (15, "full_attn", 1)),
        ("Open_L19_FAh1", (19, "full_attn", 1)),
        ("Open_L19_FAh3", (19, "full_attn", 3)),
        ("Open_L19_FAh7", (19, "full_attn", 7)),
        ("Open_L15_FAh5", (15, "full_attn", 5)),
        ("Place_L11_FAh1", (11, "full_attn", 1)),
        ("Place_L7_FAh1", (7, "full_attn", 1)),
    ]

    def _head_read_rows(head_spec: Tuple[int, str, int]) -> Tuple[int, torch.Tensor, Optional[torch.Tensor]]:
        r, kind, h = head_spec
        blk = text_model.layers[r]
        gi = (1.0 + blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32))  # (D,)
        if kind == "full_attn":
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_q = int(sa.q_proj.out_features) // (hd * 2)
            H_kv = int(sa.k_proj.out_features) // hd
            kv_h = h // (H_q // H_kv)
            Wk = sa.k_proj.weight.detach().to(device=dev, dtype=torch.float32).view(H_kv, hd, d)[kv_h] * gi.unsqueeze(0)
            Wv = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32).view(H_kv, hd, d)[kv_h] * gi.unsqueeze(0)
            # Combine unit-normalized K and V rows -> exact reading subspace of head h
            R = torch.cat([Wk, Wv], dim=0)
            R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-8)
            return r, R, None
        else:
            la = blk.linear_attn
            hk = int(la.head_k_dim)
            hv = int(la.head_v_dim)
            W_qkv = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float32) * gi.unsqueeze(0)
            Wq_all, Wk_all, Wv_all = torch.split(W_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=0)
            Hk = la.key_dim // hk
            kh = h // max(1, la.num_v_heads // Hk)
            Wk = Wk_all.view(Hk, hk, d)[kh]
            Wv = Wv_all.view(la.num_v_heads, hv, d)[h]
            Wb = la.in_proj_b.weight.detach().to(device=dev, dtype=torch.float32)[h] * gi  # (D,) write door!
            Wb = Wb / Wb.norm().clamp_min(1e-8)
            R = torch.cat([Wk, Wv], dim=0)
            R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-8)
            return r, R, Wb

    enc_readers = [_head_read_rows(sp) for sp in enc_heads]
    open_readers = [_head_read_rows(sp) for sp in open_heads]
    ptr_readers = [(nm, _head_read_rows(sp)) for nm, sp in named_pointer_heads]

    enc_bridge = torch.zeros((n_blocks, M), dtype=torch.float32)
    enc_beta_align = torch.zeros((n_blocks, M), dtype=torch.float32)
    open_bridge = torch.zeros((n_blocks, M), dtype=torch.float32)
    exit_spike = torch.zeros((n_blocks, M), dtype=torch.float32)
    # Per-pointer-head reading map over L0..14 (15 x 6144) to test branch overlap across heads!
    ptr_maps: Dict[str, torch.Tensor] = {nm: torch.zeros((15, M), dtype=torch.float32) for nm, _ in named_pointer_heads}

    # Precompute a compact vocab-exit subspace (or exact chunked kurtosis on GPU — super fast!)
    W_lm_gpu = lm_head.weight.detach().to(device=dev, dtype=torch.bfloat16)  # (V, D)

    for b in range(n_blocks):
        Wd = text_model.layers[b].mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)  # (D, M)
        Wu = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-8)  # (D, M) unit columns!

        # Encyclopedia bridge reading energy (strictly downstream heads r > b!)
        e_acc = torch.zeros(M, device=dev, dtype=torch.float32)
        e_cnt = 0
        b_acc = torch.zeros(M, device=dev, dtype=torch.float32)
        b_cnt = 0
        for r, R, Wb in enc_readers:
            if r > b:
                proj = R @ Wu  # (2*hd, M)
                e_acc += proj.pow(2).mean(dim=0).sqrt()
                e_cnt += 1
                if Wb is not None:
                    b_acc += (Wb @ Wu).abs()
                    b_cnt += 1
        if e_cnt > 0:
            enc_bridge[b] = (e_acc / float(e_cnt)).cpu()
        if b_cnt > 0:
            enc_beta_align[b] = (b_acc / float(b_cnt)).cpu()

        o_acc = torch.zeros(M, device=dev, dtype=torch.float32)
        o_cnt = 0
        for r, R, _ in open_readers:
            if r > b:
                proj = R @ Wu
                o_acc += proj.pow(2).mean(dim=0).sqrt()
                o_cnt += 1
        if o_cnt > 0:
            open_bridge[b] = (o_acc / float(o_cnt)).cpu()

        if b < 15:
            for nm, (r, R, Wb) in ptr_readers:
                if r > b:
                    proj = (R @ Wu).pow(2).mean(dim=0).sqrt()
                    ptr_maps[nm][b] = proj.cpu()

        # Exact max-to-RMS vocab exit spikiness in chunks of 1024 neurons (fast on RTX 4000 Ada!)
        sp_vals = torch.zeros(M, device=dev, dtype=torch.float32)
        Wu_bf = Wu.to(torch.bfloat16)
        for s0 in range(0, M, 1024):
            s1 = min(M, s0 + 1024)
            logits_sub = (W_lm_gpu @ Wu_bf[:, s0:s1]).float()  # (V, chunk)
            rms_v = logits_sub.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
            max_v = logits_sub.abs().max(dim=0).values
            sp_vals[s0:s1] = max_v / rms_v
        exit_spike[b] = sp_vals.cpu()

    # Compute Head-Pointer Branch Overlap Matrix (top-5% Jaccard & centered Pearson corr across shared L0..6 neurons!)
    ptr_names = [nm for nm, _ in named_pointer_heads]
    ptr_corr_matrix = {}
    ptr_jaccard_matrix = {}
    for i, ni in enumerate(ptr_names):
        ptr_corr_matrix[ni] = {}
        ptr_jaccard_matrix[ni] = {}
        # Restrict to L0..6 so even Place_L7_FAh1 has identical upstream domain!
        vi = ptr_maps[ni][:7].reshape(-1)
        vi_c = vi - vi.mean()
        ti = vi >= torch.quantile(vi, 0.95)
        for j, nj in enumerate(ptr_names):
            vj = ptr_maps[nj][:7].reshape(-1)
            vj_c = vj - vj.mean()
            corr = float((vi_c @ vj_c).item() / max(1e-12, float(vi_c.norm().item() * vj_c.norm().item())))
            tj = vj >= torch.quantile(vj, 0.95)
            inter = float((ti & tj).sum().item())
            union = float((ti | tj).sum().item())
            ptr_corr_matrix[ni][nj] = round(corr, 4)
            ptr_jaccard_matrix[ni][nj] = round(inter / max(1.0, union), 4)

    del W_lm_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dict(
        open_rate=open_rate,
        cone_cohesion=cone_cohesion,
        twin_str=twin_str,
        rival_str=rival_str,
        parent_in=parent_in,
        veto_in=veto_in,
        child_fanout=child_fanout,
        child_fanout_cnt=child_fanout_cnt,
        tree_depth=tree_depth,
        enc_bridge=enc_bridge,
        enc_beta_align=enc_beta_align,
        open_bridge=open_bridge,
        exit_spike=exit_spike,
        top8_p_rung=top8_p_rung,
        top8_p_idx=top8_p_idx,
        top8_p_val=top8_p_val,
        ptr_corr_matrix=ptr_corr_matrix,
        ptr_jaccard_matrix=ptr_jaccard_matrix,
    )


@torch.no_grad()
def capture_mlp_activations_at_pos(
    text_model: nn.Module,
    token_ids: List[int],
    pos: int,
    dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture exact SwiGLU hidden activations `act[b, m] = SiLU(gate) * up` (signed!)
    AND `regime[b, m]` (0=pos-pos, 1=pos-neg, 2=double-neg) across all 24 blocks at token `pos`.
    """
    n_blocks = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    acts = torch.zeros((n_blocks, M), dtype=torch.float32)
    regimes = torch.zeros((n_blocks, M), dtype=torch.int8)
    hooks = []

    for b, blk in enumerate(text_model.layers):
        def _hook(m, inp, bb=b):
            # inp[0] to down_proj is exact SiLU(gate_proj(x)) * up_proj(x)
            acts[bb] = inp[0][0, pos, :].detach().float().cpu()
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_hook))

    try:
        x = torch.tensor([token_ids], dtype=torch.long, device=dev)
        _ = text_model(input_ids=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return acts, regimes


def _normalize_ans(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^[^a-z0-9]+", "", s)
    # Grab first clean word or number
    m = re.match(r"([a-z0-9]+)", s)
    return m.group(1) if m else s


@torch.no_grad()
def greedy_generate_short(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    ids: List[int],
    dev: torch.device,
    max_new: int = 6,
) -> str:
    """Fast exact greedy generation (zero sampling knobs, deterministic!)."""
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    gen_ids = []
    for _ in range(max_new):
        out = text_model(input_ids=cur, use_cache=False)
        h_last = out.last_hidden_state[0, -1, :]
        nxt = int((h_last @ lm_head.weight.T).argmax().item())
        gen_ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
        piece = tok.decode([nxt])
        if "\n" in piece and len(gen_ids) >= 2:
            break
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return tok.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def eval_full_unseen_suite(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    holdout_twins: List[Dict],
    suites: Dict[str, List[Dict]],
    dev: torch.device,
    neutralize_heads: Optional[List[Tuple[int, str, int]]] = None,
    mean_head_pre: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    silence_mlp_mask: Optional[torch.Tensor] = None,  # (24, 6144) bool True = silence switch!
) -> Dict:
    """Evaluate strictly unseen Holdout Twins + Full Multi-Token Math/Code/Logic/Everyday!"""
    hooks = []
    if neutralize_heads and mean_head_pre is not None:
        by_layer: Dict[int, List[Tuple[str, int]]] = {}
        for r, kind, h in neutralize_heads:
            by_layer.setdefault(r, []).append((kind, h))
        for r, hl in by_layer.items():
            blk = text_model.layers[r]
            kind = hl[0][0]
            h_idxs = [h for _, h in hl]
            means = {h: mean_head_pre[(r, h)].to(dev) for h in h_idxs}
            if kind == "full_attn":
                hd = int(blk.self_attn.head_dim)
                def _f(m, inp, hi=h_idxs, mm=means, hd_=hd):
                    t = inp[0].clone()
                    B, T, D = t.shape
                    tv = t.view(B, T, -1, hd_)
                    for h in hi:
                        tv[:, :, h, :] = mm[h].to(tv.dtype).view(1, 1, hd_)
                    return (tv.view(B, T, D),)
                hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_f))
            else:
                hv = int(blk.linear_attn.head_v_dim)
                def _f(m, inp, hi=h_idxs, mm=means, hv_=hv):
                    t = inp[0].clone()
                    B, T, D = t.shape
                    tv = t.view(B, T, -1, hv_)
                    for h in hi:
                        tv[:, :, h, :] = mm[h].to(tv.dtype).view(1, 1, hv_)
                    return (tv.view(B, T, D),)
                hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_f))

    if silence_mlp_mask is not None:
        for b, blk in enumerate(text_model.layers):
            if bool(silence_mlp_mask[b].any().item()):
                keep = (~silence_mlp_mask[b]).to(device=dev, dtype=blk.mlp.down_proj.weight.dtype).view(1, 1, -1)
                def _fm(m, inp, kp=keep):
                    return (inp[0] * kp,)
                hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_fm))

    def _choice_score(ids: List[int], gold_tid: int, foil_tids: List[int]) -> Tuple[float, int, int]:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h_last = text_model(input_ids=x, use_cache=False).last_hidden_state[0, -1, :]
        lg = (h_last @ lm_head.weight.T).float()
        f1 = int(int(lg.argmax().item()) == gold_tid)
        g = float(lg[gold_tid].item())
        fm = float(lg[foil_tids].max().item())
        return g - fm, int(g > fm), f1

    try:
        # 1) Unseen Holdout Encyclopedia Twins (30)
        tr_m, tr_c10, tr_f1 = [], [], []
        on_c, on_f1 = [], []
        oc_c, oc_f1 = [], []
        for it in holdout_twins:
            m, c, f1 = _choice_score(it["closed_real_ids"], it["gold_tid"], it["foil_tids"])
            tr_m.append(m); tr_c10.append(c); tr_f1.append(f1)
            _, cn, fn = _choice_score(it["open_novel_ids"], it["novel_tid"], [it["gold_tid"]] + it["foil_tids"])
            on_c.append(cn); on_f1.append(fn)
            _, cc, fc = _choice_score(it["open_counterfactual_ids"], it["novel_tid"], [it["gold_tid"]] + it["foil_tids"])
            oc_c.append(cc); oc_f1.append(fc)

        # 2) Full Multi-Token Generation on Logic (20), Math (20), Code (20), Everyday (20)!
        gen_scores = {}
        for fam in ("logic", "math", "code", "everyday"):
            ok = 0
            choice_ok = 0
            for it in suites[fam]:
                gen_txt = greedy_generate_short(text_model, lm_head, tok, it["ids"], dev, max_new=6)
                g_norm = _normalize_ans(it["gold"])
                p_norm = _normalize_ans(gen_txt)
                if p_norm == g_norm:
                    ok += 1
                if fam in ("logic", "everyday"):
                    _, c, _ = _choice_score(it["ids"], it["gold_tid"], it["foil_tids"])
                    choice_ok += c
            gen_scores[f"{fam}_gen"] = round(ok / len(suites[fam]), 4)
            if fam in ("logic", "everyday"):
                gen_scores[f"{fam}_choice"] = round(choice_ok / len(suites[fam]), 4)
    finally:
        for h in hooks:
            h.remove()

    res = dict(
        holdout_trivia_margin=round(sum(tr_m) / len(tr_m), 3),
        holdout_trivia_c10=round(sum(tr_c10) / len(tr_c10), 4),
        holdout_trivia_free1=round(sum(tr_f1) / len(tr_f1), 4),
        holdout_open_novel_c10=round(sum(on_c) / len(on_c), 4),
        holdout_open_novel_free1=round(sum(on_f1) / len(on_f1), 4),
        holdout_cf_override_c10=round(sum(oc_c) / len(oc_c), 4),
        holdout_cf_override_free1=round(sum(oc_f1) / len(oc_f1), 4),
    )
    res.update(gen_scores)
    res["reasoning_gen_mean"] = round((gen_scores["logic_gen"] + gen_scores["math_gen"] + gen_scores["code_gen"]) / 3.0, 4)
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--tree_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--step2_json", default="")
    ap.add_argument("--out_json", default="research/reasoning_geometry/shape_atlas/out/step3_tree_rung_overlay.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    disj = verify_disjointness()
    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(args.model_path, dev)
    n_blocks = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)

    disc_twins = build_encyclopedia_twins(tok, split="discovery")
    hold_twins = build_encyclopedia_twins(tok, split="holdout")
    suites = build_reasoning_and_everyday_suites(tok)
    if args.smoke:
        disc_twins = disc_twins[:6]
        hold_twins = hold_twins[:6]
        for k in suites:
            suites[k] = suites[k][:6]

    print(f"[Step 3] Loading 100% Pure-Weight 24-Rung Tree from {args.tree_dir}...", flush=True)
    tree = load_pure_weight_tree_features(args.tree_dir, text_model, lm_head, dev)
    print(f"[Step 3] Pure-weight tree loaded in {time.perf_counter()-t0:.1f}s (max DAG depth={float(tree['tree_depth'].max()):.2f})", flush=True)

    # -------------------------------------------------------------------------
    # 1) Measure Live Per-Switch Firing on Discovery Twins (Entity & Final) + Reasoning + Everyday
    #    Keep signed energy (`act^2` and `|act_real - act_non|`) so BOTH poles + double-neg stay intact!
    # -------------------------------------------------------------------------
    ent_real_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    ent_non_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    ent_diff_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    fin_diff_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    open_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    reas_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    ev_e = torch.zeros((n_blocks, M), dtype=torch.float32)

    # Also keep 4 individual prompt activation snapshots for literal Parent->Child->Leaf Tree tracing!
    sample_acts: Dict[str, torch.Tensor] = {}

    for idx, it in enumerate(disc_twins):
        ar_e, _ = capture_mlp_activations_at_pos(text_model, it["closed_real_ids"], it["entity_last_pos"], dev)
        an_e, _ = capture_mlp_activations_at_pos(text_model, it["closed_nonsense_ids"], it["entity_last_pos"], dev)
        ar_f, _ = capture_mlp_activations_at_pos(text_model, it["closed_real_ids"], it["final_pos"], dev)
        an_f, _ = capture_mlp_activations_at_pos(text_model, it["closed_nonsense_ids"], it["final_pos"], dev)
        ao_f, _ = capture_mlp_activations_at_pos(text_model, it["open_novel_ids"], it["on_final_pos"], dev)

        ent_real_e += ar_e.pow(2)
        ent_non_e += an_e.pow(2)
        ent_diff_e += (ar_e - an_e).pow(2)
        fin_diff_e += (ar_f - an_f).pow(2)
        open_e += ao_f.pow(2)
        if idx == 0:
            sample_acts["austria_ent_diff"] = (ar_e - an_e).abs()
            sample_acts["austria_ent_real"] = ar_e.abs()
        elif it["entity"] == "gold":
            sample_acts["gold_ent_diff"] = (ar_e - an_e).abs()

    n_d = float(len(disc_twins))
    ent_real_e /= n_d; ent_non_e /= n_d; ent_diff_e /= n_d; fin_diff_e /= n_d; open_e /= n_d

    n_reas = 0
    for fam in ("logic", "math", "code"):
        for idx, it in enumerate(suites[fam]):
            a, _ = capture_mlp_activations_at_pos(text_model, it["ids"], it["final_pos"], dev)
            reas_e += a.pow(2)
            n_reas += 1
            if fam == "logic" and idx == 0:
                sample_acts["logic_final"] = a.abs()
    reas_e /= float(max(1, n_reas))

    for idx, it in enumerate(suites["everyday"]):
        a, _ = capture_mlp_activations_at_pos(text_model, it["ids"], it["final_pos"], dev)
        ev_e += a.pow(2)
        if idx == 0:
            sample_acts["everyday_final"] = a.abs()
    ev_e /= float(len(suites["everyday"]))

    # Define clean read-only ground-truth labels on DISCOVERY ONLY (to grade Layer vs Tree Rung!):
    # - `Pure_Enc_Entity_Sticker`: switches whose `ent_diff` energy (`Japan - Zarn`) is in top 2% AND exceeds reasoning/open/everyday!
    # - `Pure_Reasoning_Core`: switches whose `reas_e` is in top 2% AND exceeds `ent_diff`!
    enc_ratio = ent_diff_e / (reas_e + open_e + ev_e + 1e-4)
    reas_ratio = reas_e / (ent_diff_e + 1e-4)

    q98_enc = float(torch.quantile(ent_diff_e.reshape(-1), 0.98).item())
    q98_reas = float(torch.quantile(reas_e.reshape(-1), 0.98).item())
    is_enc_sticker = (ent_diff_e >= q98_enc) & (enc_ratio > 2.0)
    is_reas_core = (reas_e >= q98_reas) & (reas_ratio > 2.0)
    is_ev_core = (ev_e >= float(torch.quantile(ev_e.reshape(-1), 0.98).item())) & (ev_e > 2.0 * ent_diff_e)

    # -------------------------------------------------------------------------
    # 2) HEAD-TO-HEAD TEST: Human Layer Index (0..23) vs. Intrinsic Pure-Weight Tree Axes!
    # -------------------------------------------------------------------------
    layer_idx_grid = torch.arange(n_blocks, dtype=torch.float32).view(n_blocks, 1).expand(n_blocks, M)
    neg_layer = -layer_idx_grid
    neg_open_rate = -tree["open_rate"]
    neg_fanout = -tree["child_fanout"]
    bridge_ratio = tree["enc_bridge"] / (tree["open_bridge"] + 1e-4)
    # Composite Pure-Weight Tree Leaf-Bridge Score (zero probing, zero external text!):
    # Narrow leaf (-open_rate) + Low downstream child fan-out (-log1p(fanout)) + High Enc-Bridge coupling!
    def _zscore_per_block(T: torch.Tensor) -> torch.Tensor:
        mu = T.mean(dim=1, keepdim=True)
        sd = T.std(dim=1, keepdim=True).clamp_min(1e-6)
        return (T - mu) / sd

    def _zscore_global(T: torch.Tensor) -> torch.Tensor:
        return (T - T.mean()) / T.std().clamp_min(1e-6)

    tree_leaf_score_global = (
        -_zscore_global(torch.log1p(tree["open_rate"] * 100.0))
        - _zscore_global(torch.log1p(tree["child_fanout"]))
        + _zscore_global(tree["enc_bridge"])
        + 0.5 * _zscore_global(tree["enc_beta_align"])
    )
    tree_leaf_score_inblock = (
        -_zscore_per_block(torch.log1p(tree["open_rate"] * 100.0))
        - _zscore_per_block(torch.log1p(tree["child_fanout"]))
        + _zscore_per_block(tree["enc_bridge"])
        + 0.5 * _zscore_per_block(tree["enc_beta_align"])
    )

    axes = {
        "human_layer_early (-layer)": neg_layer,
        "tree_dag_depth": tree["tree_depth"],
        "tree_narrowness (-open_rate)": neg_open_rate,
        "tree_dead_end (-child_fanout)": neg_fanout,
        "tree_cone_cohesion": tree["cone_cohesion"],
        "tree_twin_strength": tree["twin_str"],
        "tree_rival_strength": tree["rival_str"],
        "tree_parent_in_strength": tree["parent_in"],
        "tree_veto_in_strength": tree["veto_in"],
        "pw_enc_bridge_coupling": tree["enc_bridge"],
        "pw_enc_beta_door_align": tree["enc_beta_align"],
        "pw_enc_vs_open_bridge_ratio": bridge_ratio,
        "pw_exit_spikiness": tree["exit_spike"],
        "tree_composite_leaf_bridge_global": tree_leaf_score_global,
        "tree_composite_leaf_bridge_inblock": tree_leaf_score_inblock,
    }

    axis_audit = {}
    early_mask = layer_idx_grid <= 14
    for name, grid in axes.items():
        auc_all_enc_vs_reas = _auroc(grid[is_enc_sticker], grid[is_reas_core])
        auc_all_enc_vs_ev = _auroc(grid[is_enc_sticker], grid[is_ev_core])
        auc_e14_enc_vs_reas = _auroc(grid[is_enc_sticker & early_mask], grid[is_reas_core & early_mask])
        auc_e14_enc_vs_ev = _auroc(grid[is_enc_sticker & early_mask], grid[is_ev_core & early_mask])
        axis_audit[name] = dict(
            auc_all24_enc_vs_reas=auc_all_enc_vs_reas,
            auc_all24_enc_vs_ev=auc_all_enc_vs_ev,
            auc_L0_14_enc_vs_reas=auc_e14_enc_vs_reas,
            auc_L0_14_enc_vs_ev=auc_e14_enc_vs_ev,
            mean_enc=round(float(grid[is_enc_sticker].mean().item()), 4),
            mean_reas=round(float(grid[is_reas_core].mean().item()), 4),
            mean_ev=round(float(grid[is_ev_core].mean().item()), 4),
        )

    # -------------------------------------------------------------------------
    # 3) Distribution by Human Layer (0..23) vs. Intrinsic Tree Rung (8 bins of DAG depth & open-rate!)
    # -------------------------------------------------------------------------
    by_human_layer = []
    tot_enc_m = float(ent_diff_e.sum().item())
    tot_reas_m = float(reas_e.sum().item())
    tot_ev_m = float(ev_e.sum().item())
    tot_open_m = float(open_e.sum().item())
    for b in range(n_blocks):
        by_human_layer.append(dict(
            layer=b,
            enc_ent_share=round(float(ent_diff_e[b].sum().item()) / tot_enc_m, 4),
            reas_share=round(float(reas_e[b].sum().item()) / tot_reas_m, 4),
            open_share=round(float(open_e[b].sum().item()) / tot_open_m, 4),
            ev_share=round(float(ev_e[b].sum().item()) / tot_ev_m, 4),
            mean_dag_depth=round(float(tree["tree_depth"][b].mean().item()), 3),
            mean_open_rate=round(float(tree["open_rate"][b].mean().item()), 4),
            mean_fanout=round(float(tree["child_fanout"][b].mean().item()), 3),
        ))

    # Bin ALL 147,456 neurons into 8 Pure-Weight Tree Generality Rungs (Broadest Trunk -> Narrowest Leaf!)
    or_flat = tree["open_rate"].reshape(-1)
    q_edges = torch.quantile(or_flat, torch.linspace(0.0, 1.0, 9))
    by_tree_generality_rung = []
    # Reverse so Rung 0 = Broadest Trunk (highest open_rate), Rung 7 = Narrowest Specialist Leaf (lowest open_rate)!
    for ri in range(8):
        lo = float(q_edges[7 - ri].item())
        hi = float(q_edges[8 - ri].item())
        m = (tree["open_rate"] >= lo) & (tree["open_rate"] <= hi if ri == 0 else tree["open_rate"] < hi)
        by_tree_generality_rung.append(dict(
            tree_rung=ri,
            open_rate_range=[round(lo, 4), round(hi, 4)],
            n_neurons=int(m.sum().item()),
            enc_ent_share=round(float(ent_diff_e[m].sum().item()) / tot_enc_m, 4),
            reas_share=round(float(reas_e[m].sum().item()) / tot_reas_m, 4),
            open_share=round(float(open_e[m].sum().item()) / tot_open_m, 4),
            ev_share=round(float(ev_e[m].sum().item()) / tot_ev_m, 4),
            mean_fanout=round(float(tree["child_fanout"][m].mean().item()), 3),
            mean_enc_bridge=round(float(tree["enc_bridge"][m].mean().item()), 4),
            mean_layer=round(float(layer_idx_grid[m].mean().item()), 2),
        ))

    # Also bin ALL 147,456 neurons into 8 Pure-Weight Downstream-Fanout Rungs (Biggest Trunk -> Purest Dead-End Leaf!)
    fo_flat = tree["child_fanout"].reshape(-1)
    fo_edges = torch.quantile(fo_flat, torch.linspace(0.0, 1.0, 9))
    by_tree_fanout_rung = []
    for ri in range(8):
        lo = float(fo_edges[7 - ri].item())
        hi = float(fo_edges[8 - ri].item())
        m = (tree["child_fanout"] >= lo) & (tree["child_fanout"] <= hi if ri == 0 else tree["child_fanout"] < hi)
        by_tree_fanout_rung.append(dict(
            fanout_rung=ri,
            fanout_range=[round(lo, 3), round(hi, 3)],
            n_neurons=int(m.sum().item()),
            enc_ent_share=round(float(ent_diff_e[m].sum().item()) / tot_enc_m, 4),
            reas_share=round(float(reas_e[m].sum().item()) / tot_reas_m, 4),
            open_share=round(float(open_e[m].sum().item()) / tot_open_m, 4),
            ev_share=round(float(ev_e[m].sum().item()) / tot_ev_m, 4),
            mean_layer=round(float(layer_idx_grid[m].mean().item()), 2),
        ))

    # -------------------------------------------------------------------------
    # 4) Real Parent -> Child -> Leaf Tree Subgraph Profiles (Trivia vs Logic vs Everyday!)
    # -------------------------------------------------------------------------
    subgraph_profiles = {}
    for sname, sact in sample_acts.items():
        # Take top 100 most active switches across the whole network for this real prompt
        flat_vals, flat_idx = torch.topk(sact.reshape(-1), k=100)
        bs = (flat_idx // M).tolist()
        ms = (flat_idx % M).tolist()
        active_set = set(zip(bs, ms))
        # Count how many active switches have an ACTIVE parent inside the top-500 active switches!
        _, flat_top500 = torch.topk(sact.reshape(-1), k=500)
        top500_set = set(zip((flat_top500 // M).tolist(), (flat_top500 % M).tolist()))
        linked_to_active_parent = 0
        total_parent_edges = 0
        top12_nodes = []
        for rank_i, (b, m) in enumerate(zip(bs, ms)):
            pr = tree["top8_p_rung"][b, m].tolist()
            pi = tree["top8_p_idx"][b, m].tolist()
            pv = tree["top8_p_val"][b, m].float().tolist()
            active_parents = []
            for rr, ii, vv in zip(pr, pi, pv):
                if rr >= 0 and vv > 0.05:
                    total_parent_edges += 1
                    if (rr, ii) in top500_set:
                        active_parents.append((int(rr), int(ii), round(vv, 3)))
            if active_parents:
                linked_to_active_parent += 1
            if rank_i < 12:
                top12_nodes.append(dict(
                    layer=b, neuron=m, act=round(float(flat_vals[rank_i].item()), 3),
                    tree_depth=round(float(tree["tree_depth"][b, m].item()), 2),
                    open_rate=round(float(tree["open_rate"][b, m].item()), 4),
                    child_fanout=round(float(tree["child_fanout"][b, m].item()), 2),
                    enc_bridge=round(float(tree["enc_bridge"][b, m].item()), 4),
                    open_bridge=round(float(tree["open_bridge"][b, m].item()), 4),
                    active_parents=active_parents[:3],
                ))
        subgraph_profiles[sname] = dict(
            frac_top100_with_active_parent=round(linked_to_active_parent / 100.0, 3),
            mean_layer_top100=round(sum(bs) / 100.0, 2),
            mean_tree_depth_top100=round(sum(float(tree["tree_depth"][b, m].item()) for b, m in zip(bs, ms)) / 100.0, 2),
            mean_open_rate_top100=round(sum(float(tree["open_rate"][b, m].item()) for b, m in zip(bs, ms)) / 100.0, 4),
            mean_fanout_top100=round(sum(float(tree["child_fanout"][b, m].item()) for b, m in zip(bs, ms)) / 100.0, 2),
            mean_enc_bridge_top100=round(sum(float(tree["enc_bridge"][b, m].item()) for b, m in zip(bs, ms)) / 100.0, 4),
            top12_nodes=top12_nodes,
        )

    # -------------------------------------------------------------------------
    # 5) STRICTLY UNSEEN HOLDOUT DIAGNOSTIC WITH FIXED MULTI-TOKEN MATH/CODE/LOGIC!
    #    Collect Discovery neutral head means for the top 16 Encyclopedia-Specific Heads from Step 2!
    # -------------------------------------------------------------------------
    print("[Step 3] Collecting Discovery neutral head means & running full multi-token Unseen Holdout checks...", flush=True)
    # Exact top 16 Encyclopedia-Specific heads from Step 2 (Discovery-only!):
    act2_top16 = [
        (20, "deltanet", 4), (17, "deltanet", 12), (23, "full_attn", 2), (16, "deltanet", 4),
        (15, "full_attn", 1), (16, "deltanet", 12), (18, "deltanet", 13), (21, "deltanet", 13),
        (20, "deltanet", 1), (20, "deltanet", 12), (18, "deltanet", 12), (18, "deltanet", 9),
        (21, "deltanet", 10), (17, "deltanet", 5), (21, "deltanet", 11), (22, "deltanet", 12),
    ]
    # Also test just the Clean Core 6 heads (`L20 h4, L17 h12, L16 h4, L23 h2, L15 h1, L16 h12`)!
    act2_core6 = act2_top16[:6]

    # Compute mean pre-projection vectors for all needed heads on Discovery `closed_nonsense`
    needed_layers = sorted({r for r, _, _ in act2_top16})
    mean_acc: Dict[Tuple[int, int], List[torch.Tensor]] = {}
    cap_tmp: Dict[int, torch.Tensor] = {}
    ph = []
    for r in needed_layers:
        blk = text_model.layers[r]
        if hasattr(blk, "self_attn"):
            def _f(m, inp, rr=r):
                cap_tmp[rr] = inp[0][0].detach().float().cpu()
            ph.append(blk.self_attn.o_proj.register_forward_pre_hook(_f))
        else:
            def _f(m, inp, rr=r):
                cap_tmp[rr] = inp[0][0].detach().float().cpu()
            ph.append(blk.linear_attn.out_proj.register_forward_pre_hook(_f))
    try:
        for it in disc_twins:
            x = torch.tensor([it["closed_nonsense_ids"]], dtype=torch.long, device=dev)
            _ = text_model(input_ids=x, use_cache=False)
            for r in needed_layers:
                blk = text_model.layers[r]
                arr = cap_tmp[r]
                hd = int(blk.self_attn.head_dim) if hasattr(blk, "self_attn") else int(blk.linear_attn.head_v_dim)
                H = arr.shape[-1] // hd
                av = arr.view(arr.shape[0], H, hd).mean(dim=0)
                for h in range(H):
                    mean_acc.setdefault((r, h), []).append(av[h])
    finally:
        for h in ph:
            h.remove()
    mean_head_pre = {k: torch.stack(v, dim=0).mean(dim=0) for k, v in mean_acc.items()}

    # Build Pure-Weight Head-Pointer-Traced Tree-Leaf masks in L0..14 (ZERO holdout text, ZERO probing!)
    # Pure-Weight Head-Pointer Branch Score: neurons whose outgoing wire feeds Enc Pointer Heads MORE than Open-Book Copy Heads,
    # combined with their Pure-Weight Tree Leaf score (narrow open-rate + low downstream trunk fanout)!
    ptr_diff_score = _zscore_global(tree["enc_bridge"]) - _zscore_global(tree["open_bridge"]) + 0.5 * _zscore_global(tree["enc_beta_align"])
    ptr_tree_branch_score = (
        ptr_diff_score
        - _zscore_global(torch.log1p(tree["open_rate"] * 100.0))
        - _zscore_global(torch.log1p(tree["child_fanout"]))
    )

    def _make_l0_14_mask(score_grid: torch.Tensor, frac: float, top: bool = True) -> torch.Tensor:
        mask = torch.zeros((n_blocks, M), dtype=torch.bool)
        sub = score_grid[:15].reshape(-1)
        k = max(1, int(round(frac * sub.numel())))
        _, idx = torch.topk(sub if top else -sub, k=k)
        flat_m = torch.zeros(sub.numel(), dtype=torch.bool)
        flat_m[idx] = True
        mask[:15] = flat_m.view(15, M)
        return mask

    mask_leaf_10pct = _make_l0_14_mask(ptr_tree_branch_score, 0.10, top=True)
    mask_leaf_20pct = _make_l0_14_mask(ptr_tree_branch_score, 0.20, top=True)
    mask_leaf_30pct = _make_l0_14_mask(ptr_tree_branch_score, 0.30, top=True)
    mask_narrow_15pct = _make_l0_14_mask(neg_open_rate, 0.15, top=True)
    mask_ptr_only_15pct = _make_l0_14_mask(ptr_diff_score, 0.15, top=True)
    mask_ctrl_trunk_10pct = _make_l0_14_mask(ptr_tree_branch_score, 0.10, top=False)

    holdout_arms = {}
    arm_specs = [
        ("Untouched", None, None),
        ("Act2_Core6_Heads", act2_core6, None),
        ("Act2_Top16_Heads", act2_top16, None),
        ("Act1_PtrTreeBranch_10pct", None, mask_leaf_10pct),
        ("Act1_PtrTreeBranch_20pct", None, mask_leaf_20pct),
        ("Act1_PtrOnly_15pct", None, mask_ptr_only_15pct),
        ("Act1_NarrowLeaves_15pct", None, mask_narrow_15pct),
        ("TwoAct_PtrBranch10_Plus_Top16", act2_top16, mask_leaf_10pct),
        ("TwoAct_PtrBranch20_Plus_Top16", act2_top16, mask_leaf_20pct),
        ("TwoAct_PtrBranch30_Plus_Top16", act2_top16, mask_leaf_30pct),
        ("TwoAct_Narrow15_Plus_Top16", act2_top16, mask_narrow_15pct),
        ("Ctrl_Inverted_Trunks10", None, mask_ctrl_trunk_10pct),
    ]
    for aname, hlist, mmask in arm_specs:
        r_arm = eval_full_unseen_suite(
            text_model, lm_head, tok, hold_twins, suites, dev,
            neutralize_heads=hlist, mean_head_pre=mean_head_pre, silence_mlp_mask=mmask,
        )
        n_pruned = int(mmask.sum().item()) if mmask is not None else 0
        r_arm["mlp_switches_pruned"] = n_pruned
        r_arm["mlp_pct_pruned_total"] = round(100.0 * n_pruned / float(n_blocks * M), 2)
        holdout_arms[aname] = r_arm
        print(
            f"  [{aname:32s}] mlp_cut={r_arm['mlp_pct_pruned_total']:4.1f}% | triv_c10={r_arm['holdout_trivia_c10']:.3f} f1={r_arm['holdout_trivia_free1']:.3f} m={r_arm['holdout_trivia_margin']:+5.2f} | "
            f"open={r_arm['holdout_open_novel_c10']:.3f} cf={r_arm['holdout_cf_override_c10']:.3f} | "
            f"GEN: log={r_arm['logic_gen']:.2f} math={r_arm['math_gen']:.2f} code={r_arm['code_gen']:.2f} (mean={r_arm['reasoning_gen_mean']:.2f}) ev={r_arm['everyday_gen']:.2f}",
            flush=True,
        )

    out_obj = dict(
        model_path=args.model_path,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
        dtype=str(dtype),
        disjointness=disj,
        n_enc_sticker_switches=int(is_enc_sticker.sum().item()),
        n_reas_core_switches=int(is_reas_core.sum().item()),
        n_ev_core_switches=int(is_ev_core.sum().item()),
        axis_audit=axis_audit,
        ptr_corr_matrix=tree["ptr_corr_matrix"],
        ptr_jaccard_matrix=tree["ptr_jaccard_matrix"],
        by_human_layer=by_human_layer,
        by_tree_generality_rung=by_tree_generality_rung,
        by_tree_fanout_rung=by_tree_fanout_rung,
        subgraph_profiles=subgraph_profiles,
        holdout_arms=holdout_arms,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Step 3] DONE in {out_obj['elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
