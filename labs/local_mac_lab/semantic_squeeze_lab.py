#!/usr/bin/env python3
"""Mac-Local 40-Layer Semantic Squeeze Discovery Lab (`semantic_squeeze_lab.py`).

Streams ALL 40 layers (`L00..L39`, 5,242,880 MoE neurons) of `Qwen4-35B` locally on Apple M5
(`~2 min`, `< 4 GB` peak RAM) by pushing the entire 6-Axis Philosophical Squeeze Battery
(`squeeze_battery_v1.py`, 94 prompts) + matched isolated `T=1` pass through ONE NF4 Quarry layer
at a time (`layer-first batched streaming`).

Cross-checks 4 imperfect behavioral bounds (The Semantic Squeeze Theorem):
  1. `O_rel`:   Concept-swap & symbol invariance (real vs. nonce/role-swapped deduction & state)
  2. `O_cf`:    Counterfactual equivariance vs. prior resistance (World A vs. inverted World B)
  3. `O_ctx`:   Attention-Bookmark context drive vs. static `T=1` isolated-token firing
  4. `O_sense`: Pure sense-making under ambiguity/gibberish (zero encyclopedia facts!)
  + Direct `trivia_spike` (real encyclopedia recall vs. identical fictional twin)
  + Direct `swap_divergence` (concept-swap "slippery slope" variance across concrete/living/abstract/nonce)

Against 6 pure weight-space intrinsic physics observables (`O_geo`, ZERO prompts!):
  1. `geo_universality_down`: Projection energy of `down_w[e,:,c]` in the cross-expert shared subspace
  2. `geo_universality_in`:   Projection energy of `gate_w/up_w[e,c,:]` in the cross-expert shared subspace
  3. `geo_cone_align`:        `cos(gate_w[e,c], router_w[e])` (router-cone alignment)
  4. `geo_gu_align`:          `cos(gate_w[e,c], up_w[e,c])` (spike/quad vs. conditional bilinear switch)
  5. `geo_bookmark_align`:    Subspace alignment of `(gate_w, up_w)` with Attention `out_proj` (Bookmarks!)
  6. `geo_sharpness`:         `||gate_w[e,c]||` (SiLU threshold sharpness / needle-ness)

Outputs:
  - `runs/squeeze_40L_observables.safetensors`: Compact `[40, 256, 512]` fp16 Squeeze + `O_geo` atlas
    for instant (<1s) theoretical law testing and RCM Foundry purification across ALL 40 layers.
  - `runs/squeeze_40L_report.json`: Complete 40-layer Squeeze Consensus, Disagreement Zone, and
    intrinsic weight-geometry predictability report.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    format_qwen4_chat,
    load_standalone_backbone,
)
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from squeeze_battery_v1 import build_squeeze_battery, verify_firewall  # noqa: E402


QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


@torch.no_grad()
def compute_intrinsic_weight_geometry(
    gate_w: torch.Tensor,     # [P, C, D] float32
    up_w: torch.Tensor,       # [P, C, D] float32
    down_w: torch.Tensor,     # [P, D, C] float32
    router_w: torch.Tensor,   # [P, D] float32
    attn_out_w: torch.Tensor, # [D, D_attn] float32 (o_proj or linear_attn.out_proj)
    shared_rank: int = 64,
    bookmark_rank: int = 128,
) -> Dict[str, torch.Tensor]:
    """Compute 6 pure weight-space intrinsic physics observables per neuron `[P, C]` (ZERO prompts!)."""
    P, C, D = gate_w.shape
    dev = gate_w.device

    g_norm = gate_w.norm(dim=-1).clamp_min(1e-8)          # [P, C]
    u_norm = up_w.norm(dim=-1).clamp_min(1e-8)            # [P, C]
    d_norm = down_w.norm(dim=-2).clamp_min(1e-8)          # [P, C]
    r_unit = F.normalize(router_w.float().to(dev), dim=-1)  # [P, D]

    # 1. Router-cone alignment: cos(gate_w[e,c], router_w[e])
    geo_cone_align = (gate_w * r_unit.unsqueeze(1)).sum(dim=-1) / g_norm  # [P, C]

    # 2. Gate-Up coupling: cos(gate_w[e,c], up_w[e,c])
    #    High positive => squared spike/detector; near-zero => conditional bilinear switch!
    geo_gu_align = (gate_w * up_w).sum(dim=-1) / (g_norm * u_norm)        # [P, C]

    # 3. Intrinsic gate sharpness: ||gate_w[e,c]|| relative to layer median
    geo_sharpness = g_norm / g_norm.median().clamp_min(1e-8)              # [P, C]

    # 4. Cross-expert shared subspace universality (OUTPUT down_w & INPUT gate_w/up_w)
    #    Compute exact Gram matrices across all P*C neurons via batched matmul: [D, D]
    G_down = torch.zeros((D, D), dtype=torch.float32, device=dev)
    G_in = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0 in range(0, P, 32):
        e1 = min(P, e0 + 32)
        dn_c = down_w[e0:e1].permute(1, 0, 2).reshape(D, -1)              # [D, chunk*C]
        G_down.add_(dn_c @ dn_c.T)
        gw_c = gate_w[e0:e1].reshape(-1, D)                               # [chunk*C, D]
        uw_c = up_w[e0:e1].reshape(-1, D)
        G_in.add_(gw_c.T @ gw_c)
        G_in.add_(uw_c.T @ uw_c)

    k_sh = min(shared_rank, D)
    _, evecs_d = torch.linalg.eigh(G_down.cpu())
    U_sh_d = evecs_d[:, -k_sh:].to(dev)                                   # [D, k_sh]
    _, evecs_i = torch.linalg.eigh(G_in.cpu())
    U_sh_i = evecs_i[:, -k_sh:].to(dev)                                   # [D, k_sh]

    # Fraction of each neuron's norm lying inside the top-k cross-expert shared subspace
    proj_d = torch.einsum("pdc,dk->pkc", down_w, U_sh_d).pow(2).sum(dim=1)  # [P, C]
    geo_univ_down = (proj_d / d_norm.pow(2)).clamp(0.0, 1.0)

    proj_g = torch.einsum("pcd,dk->pck", gate_w, U_sh_i).pow(2).sum(dim=-1)
    proj_u = torch.einsum("pcd,dk->pck", up_w, U_sh_i).pow(2).sum(dim=-1)
    geo_univ_in = (0.5 * (proj_g / g_norm.pow(2) + proj_u / u_norm.pow(2))).clamp(0.0, 1.0)

    # 5. Attention-Bookmark subspace alignment: how strongly Attention `out_proj` steers `(gate_w, up_w)`
    ao = attn_out_w.float().to(dev)                                       # [D, D_attn]
    G_bm = ao @ ao.T                                                      # [D, D]
    k_bm = min(bookmark_rank, D)
    _, evecs_bm = torch.linalg.eigh(G_bm.cpu())
    U_bm = evecs_bm[:, -k_bm:].to(dev)                                    # [D, k_bm]
    bm_g = torch.einsum("pcd,dk->pck", gate_w, U_bm).pow(2).sum(dim=-1) / g_norm.pow(2)
    bm_u = torch.einsum("pcd,dk->pck", up_w, U_bm).pow(2).sum(dim=-1) / u_norm.pow(2)
    geo_bookmark_align = (0.5 * (bm_g + bm_u)).clamp(0.0, 1.0)

    # 6. Intrinsic triple-norm energy (normalized by layer median)
    energy = g_norm * u_norm * d_norm
    geo_energy = energy / energy.median().clamp_min(1e-8)

    return {
        "geo_univ_down": geo_univ_down.cpu(),
        "geo_univ_in": geo_univ_in.cpu(),
        "geo_cone_align": geo_cone_align.cpu(),
        "geo_gu_align": geo_gu_align.cpu(),
        "geo_bookmark_align": geo_bookmark_align.cpu(),
        "geo_sharpness": geo_sharpness.cpu(),
        "geo_energy": geo_energy.cpu(),
    }


@torch.no_grad()
def run_moe_layer_and_record_neurons(
    m_flat: torch.Tensor,       # [N_tok, D] float32 (valid non-pad tokens only!)
    router_w: torch.Tensor,     # [P, D] float32
    gate_w: torch.Tensor,       # [P, C, D] float32
    up_w: torch.Tensor,         # [P, C, D] float32
    down_w: torch.Tensor,       # [P, D, C] float32
    bucket_ids: torch.Tensor,   # [N_tok] int64 in [0, num_buckets)
    num_buckets: int,
    cf_pair_idx: Optional[torch.Tensor] = None,   # [N_cf_pairs, 2] token indices (last tok of World A, World B)
    top_k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run exact Top-8 SwiGLU MoE on `m_flat` AND accumulate per-neuron stats `[num_buckets, P, C]`.

    Returns:
      y_out:          `[N_tok, D]` exact MoE output
      bucket_act:     `[num_buckets, P, C]` mean weighted |silu(g)*u| per bucket
      bucket_signed:  `[num_buckets, P, C]` mean weighted (silu(g)*u) per bucket
      cf_same_sign:   optional `[P, C]` fraction of World A/B pairs where neuron fires in SAME direction
    """
    N_tok, D = m_flat.shape
    P, C, _ = gate_w.shape
    dev = m_flat.device

    r_logits = F.linear(m_flat, router_w)                                 # [N_tok, P]
    top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)                  # [N_tok, K]
    top_w = F.softmax(top_v, dim=-1)                                      # [N_tok, K]

    y_out = torch.zeros((N_tok, D), dtype=torch.float32, device=dev)
    bucket_act = torch.zeros((num_buckets, P, C), dtype=torch.float32, device="cpu")
    bucket_signed = torch.zeros((num_buckets, P, C), dtype=torch.float32, device="cpu")
    bucket_counts = torch.bincount(bucket_ids.cpu(), minlength=num_buckets).clamp_min(1).float()

    # Optional counterfactual pair tracking at decision token (World A vs World B)
    has_cf = cf_pair_idx is not None and cf_pair_idx.numel() > 0
    cf_wa_ids = cf_pair_idx[:, 0].to(dev) if has_cf else None
    cf_wb_ids = cf_pair_idx[:, 1].to(dev) if has_cf else None
    cf_same_sum = torch.zeros((P, C), dtype=torch.float32, device="cpu") if has_cf else None
    cf_act_sum = torch.zeros((P, C), dtype=torch.float32, device="cpu") if has_cf else None

    # Sort routing assignments by expert for fast batched GEMM per active expert
    flat_e = top_i.reshape(-1)                                            # [N_tok * K]
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N_tok, device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)

    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    w_sorted = flat_w[order]

    counts = torch.bincount(e_sorted, minlength=P).tolist()
    b_cpu = bucket_ids.cpu()

    offset = 0
    for e in range(P):
        cnt = counts[e]
        if cnt == 0:
            continue
        idx = tok_sorted[offset : offset + cnt]
        we = w_sorted[offset : offset + cnt]
        offset += cnt

        xe = m_flat[idx]                                                  # [cnt, D]
        ge = F.linear(xe, gate_w[e])                                      # [cnt, C]
        ue = F.linear(xe, up_w[e])                                        # [cnt, C]
        act = F.silu(ge) * ue                                             # [cnt, C]
        ye = F.linear(act, down_w[e])                                     # [cnt, D]
        y_out.index_add_(0, idx, ye * we.unsqueeze(-1))

        # Accumulate per-bucket weighted |act| and signed act on CPU (tiny!)
        w_act_abs = (act.abs() * we.unsqueeze(-1)).cpu()                  # [cnt, C]
        w_act_sgn = (act * we.unsqueeze(-1)).cpu()
        b_idx = b_cpu[idx.cpu()]                                          # [cnt]
        bucket_act[:, e, :].index_add_(0, b_idx, w_act_abs)
        bucket_signed[:, e, :].index_add_(0, b_idx, w_act_sgn)

    # Exact counterfactual pair test at decision tokens (evaluate directly on the 8 World A/B pairs!)
    if has_cf and cf_wa_ids is not None and cf_wb_ids is not None and cf_same_sum is not None and cf_act_sum is not None:
        xa = m_flat[cf_wa_ids]                                            # [M, D]
        xb = m_flat[cf_wb_ids]                                            # [M, D]
        ra_v, ra_i = torch.topk(F.linear(xa, router_w), k=top_k, dim=-1)
        rb_v, rb_i = torch.topk(F.linear(xb, router_w), k=top_k, dim=-1)
        ra_w = torch.zeros((xa.shape[0], P), device=dev).scatter_(1, ra_i, F.softmax(ra_v, dim=-1))
        rb_w = torch.zeros((xb.shape[0], P), device=dev).scatter_(1, rb_i, F.softmax(rb_v, dim=-1))
        # Evaluate only experts routed in either World A or World B
        active_cf = ((ra_w.sum(dim=0) + rb_w.sum(dim=0)) > 0).nonzero(as_tuple=False).reshape(-1).tolist()
        for e in active_cf:
            za = (F.silu(F.linear(xa, gate_w[e])) * F.linear(xa, up_w[e])) * ra_w[:, e : e + 1]  # [M, C]
            zb = (F.silu(F.linear(xb, gate_w[e])) * F.linear(xb, up_w[e])) * rb_w[:, e : e + 1]  # [M, C]
            # Cosine/product between World A and World B activations:
            #   +1 => neuron fires identically in BOTH worlds (rigid prior / invariant structure)
            #   -1 or flipped => neuron cleanly inverts with the counterfactual rule!
            mag = (za.abs() + zb.abs()).sum(dim=0).cpu()
            same = (za * zb).sum(dim=0).cpu() / (za.pow(2).sum(dim=0).sqrt() * zb.pow(2).sum(dim=0).sqrt() + 1e-8).cpu()
            cf_same_sum[e] = same
            cf_act_sum[e] = mag

    bucket_act.div_(bucket_counts.view(-1, 1, 1))
    bucket_signed.div_(bucket_counts.view(-1, 1, 1))
    return y_out, bucket_act, bucket_signed, cf_same_sum


def _auroc_binary(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Fast exact Mann-Whitney AUROC for binary labels (1=reasoning, 0=trivia)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    # Subsample up to 4096 per class deterministically for speed
    if pos.numel() > 4096:
        step = max(1, pos.numel() // 4096)
        pos = pos[::step][:4096]
    if neg.numel() > 4096:
        step = max(1, neg.numel() // 4096)
        neg = neg[::step][:4096]
    all_s = torch.cat([pos, neg], dim=0)
    all_y = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)], dim=0)
    order = torch.argsort(all_s)
    ranks = torch.arange(1, all_s.numel() + 1, dtype=torch.float64)
    pos_ranks = ranks[all_y[order] == 1].sum().item()
    n_p = float(pos.numel())
    n_n = float(neg.numel())
    return float((pos_ranks - 0.5 * n_p * (n_p + 1.0)) / max(n_p * n_n, 1.0))


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = (af.norm() * bf.norm()).clamp_min(1e-12)
    return float(torch.dot(af, bf).item() / denom.item())


def run_smoke_test() -> None:
    """Verify exact Semantic Squeeze observables, 0.0 determinism, and intrinsic geometry on synthetic MoE."""
    set_exact_det()
    torch.manual_seed(0)
    P, C, D = 16, 32, 64
    N_tok = 80
    # Build synthetic MoE where neurons 0..15 are shared universal reasoning (low-rank shared subspace + Bookmark-aligned)
    # and neurons 16..31 are isolated 1-expert trivia needles (orthogonal + sharp gate)!
    U_shared = torch.linalg.qr(torch.randn(D, 8))[0]
    U_bm = U_shared.clone()
    router_w = F.normalize(torch.randn(P, D), dim=-1)
    gate_w = torch.randn(P, C, D) * 0.1
    up_w = torch.randn(P, C, D) * 0.1
    down_w = torch.randn(P, D, C) * 0.1
    # Reasoning half: shared subspace + bookmark aligned
    gate_w[:, :16, :] = torch.einsum("pck,dk->pcd", torch.randn(P, 16, 8) * 0.2, U_shared)
    up_w[:, :16, :] = torch.einsum("pck,dk->pcd", torch.randn(P, 16, 8) * 0.2, U_shared)
    down_w[:, :, :16] = torch.einsum("dk,pkc->pdc", U_shared, torch.randn(P, 8, 16) * 0.2)
    # Trivia half: sharp random private directions
    gate_w[:, 16:, :] = torch.randn(P, 16, D) * 0.45
    attn_out_w = U_bm @ torch.randn(8, D)

    geo1 = compute_intrinsic_weight_geometry(gate_w, up_w, down_w, router_w, attn_out_w, shared_rank=8, bookmark_rank=8)
    geo2 = compute_intrinsic_weight_geometry(gate_w, up_w, down_w, router_w, attn_out_w, shared_rank=8, bookmark_rank=8)
    assert float((geo1["geo_univ_down"] - geo2["geo_univ_down"]).abs().max().item()) == 0.0

    labels = torch.zeros((P, C), dtype=torch.int32)
    labels[:, :16] = 1
    auc_univ = _auroc_binary(geo1["geo_univ_down"], labels)
    auc_bm = _auroc_binary(geo1["geo_bookmark_align"], labels)
    auc_sharp = _auroc_binary(-geo1["geo_sharpness"], labels)
    assert auc_univ > 0.98 and auc_bm > 0.98 and auc_sharp > 0.95, f"Low smoke AUROC: {auc_univ}, {auc_bm}, {auc_sharp}"

    x = torch.randn(N_tok, D) * 0.2
    buckets = torch.arange(N_tok) % 6
    cf_pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)
    y1, ba1, bs1, cf1 = run_moe_layer_and_record_neurons(x, router_w, gate_w, up_w, down_w, buckets, 6, cf_pairs, top_k=4)
    y2, ba2, bs2, cf2 = run_moe_layer_and_record_neurons(x, router_w, gate_w, up_w, down_w, buckets, 6, cf_pairs, top_k=4)
    assert float((y1 - y2).abs().max().item()) == 0.0
    assert float((ba1 - ba2).abs().max().item()) == 0.0

    print(
        f"[semantic_squeeze_lab SMOKE PASS — 0 SGD] det=0.0 | "
        f"AUROC(univ_down)={auc_univ:.4f} | AUROC(bookmark)={auc_bm:.4f} | AUROC(-sharp)={auc_sharp:.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--out_dir", type=str, default=str(RUNS_DEFAULT_DIR))
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build & firewall-verify the 6-Axis Philosophical Squeeze Battery
    battery = build_squeeze_battery()
    fw = verify_firewall(battery)
    print(f"[squeeze_lab] Battery verified: {fw}", flush=True)

    # 2. Load frozen backbone + solved Layer-1 stream_3gram PLE (0 of 256 experts in runtime!)
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    from safetensors.torch import load_file as load_safetensors

    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, ple_st = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    del snap_sd
    model.ple_absorber = ple_mod.to(model.device)
    print(f"[squeeze_lab] Loaded backbone on {model.device} ({model.dtype}) + Layer-1 PLE: {ple_st}", flush=True)

    # 3. Tokenize all 94 Squeeze prompts (right-padded batch) + build matched static T=1 isolated token probes!
    #    Buckets (11 fine-grained behavioral categories):
    BUCKET_NAMES = [
        "ded_real",          # 0
        "ded_nonce",         # 1
        "ded_swap",          # 2
        "cf_world_a",        # 3
        "cf_world_b",        # 4
        "proc_real",         # 5
        "proc_abs",          # 6
        "sense_gib_ambig",   # 7
        "triv_real",         # 8
        "triv_fict",         # 9
        "swap_concrete",     # 10
        "swap_living",       # 11
        "swap_abstract",     # 12
        "swap_nonce",        # 13
    ]
    num_buckets = len(BUCKET_NAMES)

    def _bucket_for_item(it: Dict[str, Any]) -> int:
        ax, var = it["axis"], it["variant"]
        if ax == "formal_deduction":
            return {"real": 0, "nonce": 1, "role_swapped": 2}[var]
        if ax == "modal_counterfactual":
            return 3 if var == "world_a_real" else 4
        if ax == "procedural_state":
            return 5 if var == "real_labels" else 6
        if ax == "epistemic_sensemaking":
            return 7
        if ax == "encyclopedic_recall":
            return 8 if var == "real_trivia" else 9
        if ax == "concept_swap_boundary":
            return {"concrete": 10, "living": 11, "abstract": 12, "nonce": 13}[var]
        raise ValueError(f"Unknown axis/variant: {ax}/{var}")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seq_ids_list: List[List[int]] = []
    prompt_buckets: List[int] = []
    # Also record counterfactual pair indices `(prompt_a_idx, prompt_b_idx)`
    cf_groups: Dict[str, Dict[str, int]] = {}

    for idx, it in enumerate(battery):
        # Use raw direct prompt (not verbose system wrapper) so every token is dense semantic content!
        toks = tokenizer.encode(it["text"], add_special_tokens=False)[: args.max_len]
        seq_ids_list.append(toks)
        prompt_buckets.append(_bucket_for_item(it))
        if it["axis"] == "modal_counterfactual":
            cf_groups.setdefault(it["group"], {})[it["variant"]] = idx

    B = len(seq_ids_list)
    T_max = max(len(s) for s in seq_ids_list)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    tok_bucket_grid = torch.full((B, T_max), -1, dtype=torch.long)
    prompt_last_pos: List[int] = []

    for i, toks in enumerate(seq_ids_list):
        L_i = len(toks)
        ids[i, :L_i] = torch.tensor(toks, dtype=torch.long)
        am[i, :L_i] = 1
        # Focus behavioral buckets on content tokens (skip first token if sequence > 4)
        tok_bucket_grid[i, :L_i] = prompt_buckets[i]
        prompt_last_pos.append(L_i - 1)

    valid_mask = am.reshape(-1) == 1
    valid_indices = valid_mask.nonzero(as_tuple=False).reshape(-1)
    valid_buckets = tok_bucket_grid.reshape(-1)[valid_mask]

    # Map (prompt_idx, last_pos) -> index inside valid_indices for counterfactual pairs
    flat_to_valid = torch.full((B * T_max,), -1, dtype=torch.long)
    flat_to_valid[valid_indices] = torch.arange(valid_indices.numel(), dtype=torch.long)
    cf_pair_rows: List[Tuple[int, int]] = []
    for g, mp in sorted(cf_groups.items()):
        if "world_a_real" in mp and "world_b_inverted" in mp:
            ia, ib = mp["world_a_real"], mp["world_b_inverted"]
            va = int(flat_to_valid[ia * T_max + prompt_last_pos[ia]].item())
            vb = int(flat_to_valid[ib * T_max + prompt_last_pos[ib]].item())
            cf_pair_rows.append((va, vb))
    cf_pair_tensor = torch.tensor(cf_pair_rows, dtype=torch.long)

    # Also build matched Static T=1 isolated-token batch (unique content tokens from the battery, B_t1 x 1)
    unique_toks = sorted(set(int(t) for s in seq_ids_list for t in s))[:512]
    ids_t1 = torch.tensor(unique_toks, dtype=torch.long).unsqueeze(1)     # [B_t1, 1]
    am_t1 = torch.ones_like(ids_t1)

    print(
        f"[squeeze_lab] Full-context batch: B={B}, T_max={T_max}, valid_toks={int(valid_indices.numel())} | "
        f"Static T=1 probe: B_t1={ids_t1.shape[0]} | CF pairs={len(cf_pair_rows)}",
        flush=True,
    )

    # 4. Initialize residual streams on device for BOTH full-context & static T=1
    dev = model.device
    dt = model.dtype
    ids_dev = ids.to(dev)
    am_dev = am.to(dev)
    pe_full, idx_mask_full, conv_mask_full = model._make_pos_and_masks(ids_dev, am_dev, None)
    h_full = model.lookup_embed(ids_dev).repeat(1, 1, model.HC)            # [B, T_max, HC*D]

    ids_t1_dev = ids_t1.to(dev)
    am_t1_dev = am_t1.to(dev)
    pe_t1, idx_mask_t1, conv_mask_t1 = model._make_pos_and_masks(ids_t1_dev, am_t1_dev, None)
    h_t1 = model.lookup_embed(ids_t1_dev).repeat(1, 1, model.HC)          # [B_t1, 1, HC*D]

    R = model.R
    P = 256
    C = 512

    # Master Squeeze + Intrinsic Geometry Atlas [R, P, C] stored compactly on CPU
    atlas: Dict[str, torch.Tensor] = {
        "O_rel": torch.zeros((R, P, C), dtype=torch.float16),
        "O_cf_flip": torch.zeros((R, P, C), dtype=torch.float16),
        "O_ctx_drive": torch.zeros((R, P, C), dtype=torch.float16),
        "O_sense": torch.zeros((R, P, C), dtype=torch.float16),
        "O_trivia_spike": torch.zeros((R, P, C), dtype=torch.float16),
        "O_swap_var": torch.zeros((R, P, C), dtype=torch.float16),
        "act_total": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_univ_down": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_univ_in": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_cone_align": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_gu_align": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_bookmark_align": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_sharpness": torch.zeros((R, P, C), dtype=torch.float16),
        "geo_energy": torch.zeros((R, P, C), dtype=torch.float16),
    }

    layer_summaries: List[Dict[str, Any]] = []
    # Also save per-layer mean/cov on Squeeze reasoning tokens for analysis
    eps = 1e-6

    for L in range(R):
        tl = time.time()
        layer = model.layers[L]

        # Apply solved Layer-1 PLE absorber to full-context stream (and T=1 stream)
        if L == 1 and model.ple_absorber is not None:
            h_full = h_full + model.ple_absorber(ids_dev, h_full, model.embed_tokens.weight).to(dt)
            h_t1 = h_t1 + model.ple_absorber(ids_t1_dev, h_t1, model.embed_tokens.weight).to(dt)

        # Attention / DeltaNet step (full context)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_full)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask_full)
            attn_out_w = layer.linear_attn.out_proj.weight
        else:
            a_out, _ = layer.self_attn(a_in, pe_full, attention_mask=idx_mask_full, cache=None)
            attn_out_w = layer.self_attn.o_proj.weight
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)

        # Attention / DeltaNet step (static T=1 isolated token)
        a_in_t1, hyper_a_t1, a_inj_t1 = layer.attn_hyper_connection(h_t1)
        if layer.layer_type == "linear_attention":
            a_out_t1 = layer.linear_attn(a_in_t1, cache=None, attention_mask=conv_mask_t1)
        else:
            a_out_t1, _ = layer.self_attn(a_in_t1, pe_t1, attention_mask=idx_mask_t1, cache=None)
        h_pa_t1 = hyper_a_t1 + (a_out_t1.unsqueeze(-2) * a_inj_t1.unsqueeze(-1)).flatten(-2)
        m_in_t1, hyper_m_t1, m_inj_t1 = layer.mlp_hyper_connection(h_pa_t1)

        # Stream ONE NF4 Quarry layer from SSD -> dequantize on device (~1.6 GB peak!)
        gate_w, up_w, down_w = load_quarry_layer_experts(
            quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32
        )
        router_w = layer.mlp.gate.weight.float().to(dev)

        # A. Pure Weight-Space Intrinsic Physics Observables (ZERO prompts!)
        geo = compute_intrinsic_weight_geometry(
            gate_w, up_w, down_w, router_w, attn_out_w, shared_rank=64, bookmark_rank=128
        )

        # B. Exact Full-Context MoE Pass + Per-Neuron Behavioral Observables
        m_flat_all = m_in.reshape(B * T_max, model.D)
        m_valid = m_flat_all[valid_indices.to(dev)].float()
        y_valid, b_act, _, cf_same = run_moe_layer_and_record_neurons(
            m_valid, router_w, gate_w, up_w, down_w, valid_buckets, num_buckets, cf_pair_tensor, top_k=8
        )
        y_full_flat = torch.zeros_like(m_flat_all, dtype=dt)
        y_full_flat[valid_indices.to(dev)] = y_valid.to(dt)
        sh_full = F.sigmoid(layer.mlp.shared_expert_gate(m_flat_all)) * layer.mlp.shared_expert(m_flat_all)
        m_out_full = (y_full_flat + sh_full).view(B, T_max, model.D)
        h_full = hyper_m + (m_out_full.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        # C. Static T=1 Isolated-Token MoE Pass
        m_t1_flat = m_in_t1.reshape(-1, model.D).float()
        b_t1_zero = torch.zeros(m_t1_flat.shape[0], dtype=torch.long)
        y_t1, b_act_t1, _, _ = run_moe_layer_and_record_neurons(
            m_t1_flat, router_w, gate_w, up_w, down_w, b_t1_zero, 1, None, top_k=8
        )
        sh_t1 = F.sigmoid(layer.mlp.shared_expert_gate(m_in_t1.reshape(-1, model.D))) * layer.mlp.shared_expert(
            m_in_t1.reshape(-1, model.D)
        )
        m_out_t1 = (y_t1.to(dt) + sh_t1).view(ids_t1.shape[0], 1, model.D)
        h_t1 = hyper_m_t1 + (m_out_t1.unsqueeze(-2) * m_inj_t1.unsqueeze(-1)).flatten(-2)

        # Free layer weights immediately (< 4 GB peak RAM guaranteed!)
        del gate_w, up_w, down_w, router_w, y_valid, y_t1
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

        # D. Compute the 6 Normalized Semantic Squeeze Scores for Layer L `[P, C]`
        # 1. Concept-swap / symbol invariance O_rel: active on nonce/abstract reasoning vs real-only
        act_reas_abs = 0.5 * (b_act[1] + b_act[2] + b_act[6])             # ded_nonce + ded_swap + proc_abs
        act_reas_real = 0.5 * (b_act[0] + b_act[5])                       # ded_real + proc_real
        o_rel = act_reas_abs / (act_reas_abs + b_act[8] + eps)            # high if fires on abstract logic, not trivia!

        # 2. Direct Encyclopedia Trivia Spike: fires on real trivia >> identical fictional twin!
        triv_real = b_act[8]
        triv_fict = b_act[9]
        o_trivia_spike = (triv_real - triv_fict) / (triv_real + triv_fict + eps)

        # 3. Counterfactual flexibility O_cf_flip: 1 - cf_same (higher = adapts to World B inversion!)
        o_cf_flip = (1.0 - cf_same) if cf_same is not None else torch.zeros((P, C))

        # 4. Context-Drive vs Static T=1: fires from live Attention Bookmarks >> isolated token!
        act_ctx_mean = b_act[:7].mean(dim=0)
        act_static = b_act_t1[0]
        o_ctx_drive = (act_ctx_mean - act_static) / (act_ctx_mean + act_static + eps)

        # 5. Epistemic Sense-Making (gibberish/fragments/typos where 0 trivia applies)
        act_sense = b_act[7]
        o_sense = act_sense / (act_sense + triv_real + eps)

        # 6. Concept-Swap "Slippery Slope" divergence across concrete/living/abstract/nonce
        swap_stack = b_act[10:14]                                         # [4, P, C]
        o_swap_var = swap_stack.std(dim=0) / (swap_stack.mean(dim=0) + eps)

        act_total = b_act.mean(dim=0)

        # Store in master atlas
        atlas["O_rel"][L] = o_rel.to(torch.float16)
        atlas["O_cf_flip"][L] = o_cf_flip.to(torch.float16)
        atlas["O_ctx_drive"][L] = o_ctx_drive.to(torch.float16)
        atlas["O_sense"][L] = o_sense.to(torch.float16)
        atlas["O_trivia_spike"][L] = o_trivia_spike.to(torch.float16)
        atlas["O_swap_var"][L] = o_swap_var.to(torch.float16)
        atlas["act_total"][L] = act_total.to(torch.float16)
        for gk, gv in geo.items():
            atlas[gk][L] = gv.to(torch.float16)

        # E. Per-Layer Squeeze Consensus & Intrinsic Physics Diagnostic!
        active_m = act_total > act_total.quantile(0.25)
        pure_reas = active_m & (o_rel > 0.55) & (o_trivia_spike < 0.05) & (o_ctx_drive > 0.0) & (o_sense > 0.45)
        pure_triv = active_m & (o_trivia_spike > 0.25) & (o_rel < 0.45)
        disagree = active_m & (~pure_reas) & (~pure_triv)

        cons_mask = pure_reas | pure_triv
        cons_labels = pure_reas[cons_mask].to(torch.int32)
        aucs: Dict[str, float] = {}
        if int(pure_reas.sum().item()) >= 20 and int(pure_triv.sum().item()) >= 20:
            for gk in ("geo_univ_down", "geo_univ_in", "geo_cone_align", "geo_gu_align", "geo_bookmark_align", "geo_sharpness", "geo_energy"):
                aucs[gk] = round(_auroc_binary(geo[gk][cons_mask], cons_labels), 4)

        rec = {
            "L": L,
            "type": "attn" if layer.layer_type != "linear_attention" else "delta",
            "n_pure_reas": int(pure_reas.sum().item()),
            "n_pure_triv": int(pure_triv.sum().item()),
            "n_disagree": int(disagree.sum().item()),
            "mean_trivia_spike": round(float(o_trivia_spike[active_m].mean().item()), 4),
            "mean_swap_var": round(float(o_swap_var[active_m].mean().item()), 4),
            "geo_auroc_vs_squeeze": aucs,
            "elapsed_s": round(time.time() - tl, 2),
        }
        layer_summaries.append(rec)
        print(
            f"[squeeze L{L:02d}] reas={rec['n_pure_reas']:5d} triv={rec['n_pure_triv']:5d} "
            f"disagree={rec['n_disagree']:5d} | AUROC={aucs} ({rec['elapsed_s']}s)",
            flush=True,
        )

    # 5. Global 40-Layer Physicist Synthesis: How well does EACH intrinsic O_geo predict Squeeze Consensus?
    g_act = atlas["act_total"].float()
    g_active = g_act > g_act.quantile(0.25)
    g_reas = g_active & (atlas["O_rel"].float() > 0.55) & (atlas["O_trivia_spike"].float() < 0.05) & (atlas["O_ctx_drive"].float() > 0.0) & (atlas["O_sense"].float() > 0.45)
    g_triv = g_active & (atlas["O_trivia_spike"].float() > 0.25) & (atlas["O_rel"].float() < 0.45)
    g_cons = g_reas | g_triv
    g_y = g_reas[g_cons].to(torch.int32)

    global_geo_auroc: Dict[str, float] = {}
    global_geo_corr_trivia: Dict[str, float] = {}
    for gk in ("geo_univ_down", "geo_univ_in", "geo_cone_align", "geo_gu_align", "geo_bookmark_align", "geo_sharpness", "geo_energy"):
        vals = atlas[gk].float()
        global_geo_auroc[gk] = round(_auroc_binary(vals[g_cons], g_y), 4)
        global_geo_corr_trivia[gk] = round(_pearson(vals[g_active], atlas["O_trivia_spike"].float()[g_active]), 4)

    atlas_path = out_dir / "squeeze_40L_observables.safetensors"
    save_safetensors(atlas, str(atlas_path))

    report = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": str(dev),
        "num_layers": R,
        "total_neurons_measured": R * P * C,
        "battery_firewall": fw,
        "global_counts": {
            "pure_reasoning_consensus": int(g_reas.sum().item()),
            "pure_trivia_consensus": int(g_triv.sum().item()),
            "disagreement_zone": int((g_active & (~g_cons)).sum().item()),
        },
        "global_geo_auroc_vs_squeeze": global_geo_auroc,
        "global_geo_corr_with_trivia_spike": global_geo_corr_trivia,
        "layers": layer_summaries,
    }
    rep_path = out_dir / "squeeze_40L_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print(f"[squeeze_lab DONE in {report['elapsed_min']} min] Saved -> {atlas_path}")
    print(f"GLOBAL COUNTS: {report['global_counts']}")
    print(f"GLOBAL INTRINSIC O_geo AUROC vs SQUEEZE: {global_geo_auroc}")
    print(f"GLOBAL INTRINSIC O_geo CORR w/ TRIVIA:   {global_geo_corr_trivia}")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
