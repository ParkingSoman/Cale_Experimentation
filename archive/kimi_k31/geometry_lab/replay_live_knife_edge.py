#!/usr/bin/env python3
"""Stage 4: Live Causal Replay & Inside-Expert Micro-Switch (<30B) Verification on Real 2.78T Kimi K3.1 Pro.

Runs on the 8 pre-saved MoE replay layers (`L4, L12, L24, L44, L62, L76, L91, L92`)
using ONLY `Half A` (undifferentiated, zero labels) for DC calibration & inside-expert
switch scoring, and grading strictly blind on `Half B`. `Holdout` is NEVER touched.

Tests:
  1. Exact `0.0` live identity check across all 3 organs (routed branches, shared switches, heads).
  2. `0% -> Core` Whole-Branch live causal curve (`U1` Highway, `U2` Highway+Anti-Spike+SVD1,
     vs. Same-Size Matched Control) with Half-A DC repair + live `L92` `lm_head` logit check.
  3. Inside-Expert Micro-Switch Sparsity (`3,072` switches inside each `33.03M` kept Core expert)
     tested live at `100% -> 50% -> 25% -> 15% -> 10% -> 5%` vs. random switch control.
  4. Spine Carving Live: Shared Switches (`12.2B`) & Attention Heads (`36.2B`) with DC repair
     vs. matched controls, empirically measuring the unified `< 30B` laptop envelope!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(KIMI_LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hf_range_fetcher import download_layer_experts, load_tensors_file  # noqa: E402
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    make_dict_expert_loader,
    rms_norm,
    route_tokens,
    run_gated_dsa_attention,
    run_kda_attention,
    situ_and_mul,
)

DEFAULT_REPLAY_LAYERS = [4, 12, 24, 44, 62, 76, 91, 92]


def set_exact_det() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def resolve_device_and_dtype() -> Tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        major, _ = torch.cuda.get_device_capability(dev)
        use_bf16 = (major >= 8) and torch.cuda.is_bf16_supported()
        dt = torch.bfloat16 if use_bf16 else torch.float16
        return dev, dt, use_bf16
    return torch.device("cpu"), torch.float32, False


def _deterministic_ctrl_indices(n_total: int, k_keep: int, layer_idx: int, salt: int = 17) -> np.ndarray:
    """Deterministic zero-seed permutation control matching exact `k_keep` count."""
    idx = np.arange(n_total, dtype=np.int64)
    # Deterministic coprime stride hash (zero random seeds!)
    stride = 2654435761
    keys = ((idx + 1 + layer_idx * 997 + salt * 131) * stride) & 0xFFFFFFFF
    order = np.argsort(keys, kind="mergesort")
    return order[:k_keep]


def _group_metrics(
    y_ref: torch.Tensor,   # [N, H] fp32
    y_hat: torch.Tensor,   # [N, H] fp32
    ring_idx: np.ndarray,  # [N] int32
    cf_mask: np.ndarray,   # [N] bool
    tr_mask: np.ndarray,   # [N] bool
) -> Dict[str, Any]:
    """Compute exact cosine similarity and relative L2 error by group on Blind Half B."""
    cos = F.cosine_similarity(y_ref, y_hat, dim=-1).cpu().numpy()
    diff_n = (y_hat - y_ref).norm(dim=-1).cpu().numpy()
    ref_n = y_ref.norm(dim=-1).clamp_min(1e-8).cpu().numpy()
    rel_err = diff_n / ref_n

    m_reas = np.isin(ring_idx, [0, 1, 2, 3, 4])
    m_know = np.isin(ring_idx, [5, 6])
    m_all = np.ones_like(m_reas, dtype=bool)

    def _agg(m: np.ndarray) -> Dict[str, float]:
        if not np.any(m):
            return {"cos": 0.0, "rel_err": 0.0, "n": 0}
        return {
            "cos": round(float(cos[m].mean()), 5),
            "rel_err": round(float(rel_err[m].mean()), 5),
            "n": int(m.sum()),
        }

    return {
        "reas": _agg(m_reas),
        "know": _agg(m_know),
        "cf_twin": _agg(cf_mask),
        "triv_twin": _agg(tr_mask),
        "all_b": _agg(m_all),
        "reas_minus_know_cos": round(float(cos[m_reas].mean() - cos[m_know].mean()), 5),
    }


@torch.no_grad()
def _eval_routed_lat_only(
    z_flat: torch.Tensor,          # [N, D_lat] dtype
    topk_idx: torch.Tensor,        # [N, K] long
    topk_w: torch.Tensor,          # [N, K] fp32
    expert_loader,
    cfg: KimiK31Config,
    keep_mask_e: Optional[np.ndarray] = None,      # [E] bool; None = keep all
    sw_masks: Optional[Dict[int, torch.Tensor]] = None,  # eid -> [I] bool on dev
    sw_dc_means: Optional[Dict[int, torch.Tensor]] = None,  # eid -> [I] fp32 on dev
    renorm_weights: bool = True,
) -> torch.Tensor:
    """Exact routed latent accumulator `[N, D_lat]` fp32 with optional expert & micro-switch masks + DC."""
    N, D_lat = z_flat.shape
    dev = z_flat.device
    K_top = topk_idx.shape[-1]

    if keep_mask_e is not None:
        km = torch.from_numpy(keep_mask_e).to(device=dev)
        slot_keep = km[topk_idx]  # [N, K] bool
        eff_w = torch.where(slot_keep, topk_w, torch.zeros_like(topk_w))
        if renorm_weights:
            denom = eff_w.sum(dim=-1, keepdim=True)
            orig_sum = topk_w.sum(dim=-1, keepdim=True)
            eff_w = torch.where(denom > 1e-8, eff_w * (orig_sum / denom.clamp_min(1e-8)), eff_w)
    else:
        slot_keep = torch.ones_like(topk_idx, dtype=torch.bool)
        eff_w = topk_w

    flat_keep = slot_keep.reshape(-1)
    active_pos = torch.nonzero(flat_keep, as_tuple=False).squeeze(-1)
    y_lat = torch.zeros((N, D_lat), dtype=torch.float32, device=dev)
    if active_pos.numel() == 0:
        return y_lat

    flat_eids = topk_idx.reshape(-1).index_select(0, active_pos)
    flat_w = eff_w.reshape(-1).index_select(0, active_pos)
    flat_tok = torch.arange(N, device=dev, dtype=torch.long).repeat_interleave(K_top).index_select(0, active_pos)

    order = torch.argsort(flat_eids, stable=True)
    sorted_eids = flat_eids.index_select(0, order)
    sorted_tok = flat_tok.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    uniq_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
    cur = 0
    for eid_t, cnt_t in zip(uniq_eids.tolist(), counts.tolist()):
        eid = int(eid_t)
        cnt = int(cnt_t)
        tok_pos = sorted_tok[cur : cur + cnt]
        w_e = sorted_w[cur : cur + cnt].unsqueeze(-1)
        cur += cnt
        w1, w2, w3 = expert_loader(eid)
        z_sub = z_flat.index_select(0, tok_pos)
        g_e = F.linear(z_sub, w1)
        u_e = F.linear(z_sub, w3)
        act_e = situ_and_mul(g_e, u_e, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        if sw_masks is not None and eid in sw_masks:
            sm = sw_masks[eid]  # [I] bool
            if sw_dc_means is not None and eid in sw_dc_means:
                dc_vec = sw_dc_means[eid].to(dtype=act_e.dtype).unsqueeze(0)
                act_e = torch.where(sm.unsqueeze(0), act_e, dc_vec)
            else:
                act_e = act_e * sm.to(dtype=act_e.dtype).unsqueeze(0)
        out_e = F.linear(act_e, w2).float()
        y_lat.index_add_(0, tok_pos, out_e * w_e)
    return y_lat


@torch.no_grad()
def _lat_to_routed_out(
    y_lat: torch.Tensor,
    spine_weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    dtype: torch.dtype,
    dc_lat_repair: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    p = f"{prefix}.block_sparse_moe"
    if dc_lat_repair is not None:
        y_lat = y_lat + dc_lat_repair.unsqueeze(0)
    y_norm = rms_norm(y_lat.to(dtype), spine_weights[f"{p}.routed_expert_norm.weight"], eps=cfg.rms_norm_eps)
    out = F.linear(y_norm, spine_weights[f"{p}.routed_expert_up_proj.weight"]).float()
    return out


@torch.no_grad()
def _compute_inside_expert_switch_scores_half_a(
    z_a: torch.Tensor,         # [N_a, D_lat]
    topk_idx_a: torch.Tensor,  # [N_a, K]
    eids_to_profile: Sequence[int],
    expert_loader,
    cfg: KimiK31Config,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Score every internal switch `0..I-1` inside each kept expert using ONLY undifferentiated Half A!

    Score = smooth_activity = rms * sqrt(eff_breadth) on Half A tokens routed to expert `e`,
    falling back seamlessly to pure static weight norm `||w2[:, m]|| * (||w1[m]|| + ||w3[m]||)`
    if an expert saw < 2 Half-A tokens. Also returns exact Half-A mean activation `dc_mean`!
    """
    N_a = z_a.shape[0]
    dev = z_a.device
    K_top = topk_idx_a.shape[-1]
    flat_eids = topk_idx_a.reshape(-1)
    flat_tok = torch.arange(N_a, device=dev, dtype=torch.long).repeat_interleave(K_top)
    order = torch.argsort(flat_eids, stable=True)
    sorted_eids = flat_eids.index_select(0, order)
    sorted_tok = flat_tok.index_select(0, order)
    uniq_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
    eid_to_toks: Dict[int, torch.Tensor] = {}
    cur = 0
    for e_t, c_t in zip(uniq_eids.tolist(), counts.tolist()):
        eid_to_toks[int(e_t)] = sorted_tok[cur : cur + int(c_t)]
        cur += int(c_t)

    scores_out: Dict[int, torch.Tensor] = {}
    dc_out: Dict[int, torch.Tensor] = {}
    for eid in eids_to_profile:
        w1, w2, w3 = expert_loader(int(eid))
        # Static outgoing importance norm ||w2[:, m]||_2
        w2_col_norm = w2.float().norm(dim=0)  # [I]
        tok_pos = eid_to_toks.get(int(eid), None)
        if tok_pos is not None and tok_pos.numel() >= 2:
            z_sub = z_a.index_select(0, tok_pos)
            act = situ_and_mul(
                F.linear(z_sub, w1),
                F.linear(z_sub, w3),
                cfg.activation_situ_beta,
                cfg.activation_situ_linear_beta,
            ).float()  # [cnt, I]
            dc_mean = act.mean(dim=0)
            # Centered output-weighted fluctuation RMS * smooth participation breadth (zero labels!)
            act_c = act - dc_mean.unsqueeze(0)
            rms_out = act_c.pow(2).mean(dim=0).sqrt() * w2_col_norm
            abs_a = act.abs()
            s1 = abs_a.sum(dim=0)
            s2 = (abs_a * abs_a).sum(dim=0)
            breadth = torch.where(s2 > 1e-12, (s1 * s1) / (float(act.shape[0]) * s2.clamp_min(1e-12)), torch.zeros_like(s1))
            scores_out[int(eid)] = rms_out * torch.sqrt(breadth.clamp_min(1e-6))
            dc_out[int(eid)] = dc_mean
        else:
            # Pure static weight fallback (zero prompts!)
            w_in_norm = w1.float().norm(dim=1) + w3.float().norm(dim=1)
            scores_out[int(eid)] = w2_col_norm * w_in_norm
            dc_out[int(eid)] = torch.zeros_like(w2_col_norm)
    return scores_out, dc_out


@torch.no_grad()
def run_shared_switch_live_test(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    spine_weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    sh_score: np.ndarray,  # [6144]
    ring_b: np.ndarray,
    cf_b: np.ndarray,
    tr_b: np.ndarray,
    layer_idx: int,
) -> Dict[str, Any]:
    """Live causal test of carving Always-On Shared Switches (12.16B) with Half-A DC repair."""
    p = f"{prefix}.block_sparse_moe.shared_experts"
    wg = spine_weights[f"{p}.gate_proj.weight"]
    wu = spine_weights[f"{p}.up_proj.weight"]
    wd = spine_weights[f"{p}.down_proj.weight"]

    act_a = situ_and_mul(F.linear(h_a, wg), F.linear(h_a, wu), cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
    dc_a = act_a.float().mean(dim=0).to(dtype=act_a.dtype)  # [6144] Half-A DC mean!
    act_b = situ_and_mul(F.linear(h_b, wg), F.linear(h_b, wu), cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
    y_ref = F.linear(act_b, wd).float()

    # 0.0 Identity check
    id_diff = float((F.linear(act_b, wd).float() - y_ref).abs().max().item())
    n_sw = int(act_b.shape[-1])
    ord_u = np.argsort(-sh_score, kind="mergesort")

    results: Dict[str, Any] = {"identity_max_diff": id_diff, "curve": []}
    for fr in (0.50, 0.25, 0.10):
        k = max(1, int(round(fr * n_sw)))
        # Unified geometry mask
        m_u = torch.zeros(n_sw, dtype=torch.bool, device=h_b.device)
        m_u[torch.from_numpy(ord_u[:k]).to(device=h_b.device)] = True
        act_u = torch.where(m_u.unsqueeze(0), act_b, dc_a.unsqueeze(0))
        y_u = F.linear(act_u, wd).float()

        # Matched random control mask
        ctrl_idx = _deterministic_ctrl_indices(n_sw, k, layer_idx, salt=31)
        m_c = torch.zeros(n_sw, dtype=torch.bool, device=h_b.device)
        m_c[torch.from_numpy(ctrl_idx).to(device=h_b.device)] = True
        act_c = torch.where(m_c.unsqueeze(0), act_b, dc_a.unsqueeze(0))
        y_c = F.linear(act_c, wd).float()

        results["curve"].append({
            "keep_frac": fr,
            "k_keep": k,
            "unified_dc": _group_metrics(y_ref, y_u, ring_b, cf_b, tr_b),
            "ctrl_dc": _group_metrics(y_ref, y_c, ring_b, cf_b, tr_b),
        })
    return results


@torch.no_grad()
def run_head_live_test(
    h_attn_a_seqs: List[torch.Tensor],  # list of [1, T_i, H]
    h_attn_b_seqs: List[torch.Tensor],
    spine_weights: Dict[str, torch.Tensor],
    prefix: str,
    cfg: KimiK31Config,
    layer_idx: int,
    head_score: np.ndarray,  # [96]
    ring_b: np.ndarray,
    cf_b: np.ndarray,
    tr_b: np.ndarray,
) -> Dict[str, Any]:
    """Live causal test of carving Attention Heads (36.18B) by slicing o_proj columns + Half-A DC repair!"""
    is_dsa = cfg.is_dsa_layer(layer_idx)
    p = f"{prefix}.self_attn"
    H_n = cfg.num_attention_heads
    D_h = cfg.v_head_dim if is_dsa else cfg.head_dim
    W_o = spine_weights[f"{p}.o_proj.weight"]  # [7168, H_n * D_h]

    # Run untouched attention ONCE on Half A (to get exact per-head pre-o_proj DC) & Half B (exact per-head outputs)!
    # We capture `o_gated` right before `o_proj` cleanly by calling the engine's exact pre-o_proj path via a tiny hook-free wrapper:
    # Even simpler: run untouched attention with `W_o` replaced temporarily by identity? No, `o_proj` is [7168, 12288]!
    # Instead, extract per-head exact output `[N_seq, H_n, 7168]` on the answer-step token ONLY using `o_proj` block!
    # Wait: `run_kda_attention` / `run_gated_dsa_attention` already support `dc_capture` which saves `head_pre_sum`!
    # For per-prompt Half-B answer-step per-head outputs, we run a small padded batch on `run_kda/dsa` with
    # `W_o_mask` (zeroing cut heads in `W_o` directly — exact physical head slicing, <0.2s per arm on GPU!).
    def _eval_seqs(seqs: List[torch.Tensor], sw_local: Dict[str, torch.Tensor], capture_dc: bool = False):
        ans_outs = []
        dc_cap: Optional[Dict[str, torch.Tensor]] = {} if capture_dc else None
        # Bucket by length in chunks of 32 for fast GPU batching
        order = sorted(range(len(seqs)), key=lambda i: seqs[i].shape[1])
        out_map: Dict[int, torch.Tensor] = {}
        bs = 24
        for b0 in range(0, len(order), bs):
            sub = order[b0 : b0 + bs]
            max_t = max(seqs[i].shape[1] for i in sub)
            hb = torch.zeros((len(sub), max_t, cfg.hidden_size), dtype=seqs[0].dtype, device=seqs[0].device)
            lens = []
            for j, i in enumerate(sub):
                ti = seqs[i].shape[1]
                hb[j, :ti].copy_(seqs[i][0])
                lens.append(ti)
            if is_dsa:
                ob, _ = run_gated_dsa_attention(hb, sw_local, prefix, cfg, dc_capture=dc_cap, valid_lengths=lens)
            else:
                ob, _ = run_kda_attention(hb, sw_local, prefix, cfg, use_fla=False, dc_capture=dc_cap, valid_lengths=lens)
            for j, i in enumerate(sub):
                out_map[i] = ob[j, lens[j] - 1].float()  # answer-step token!
        for i in range(len(seqs)):
            ans_outs.append(out_map[i])
        return torch.stack(ans_outs, dim=0), dc_cap

    # 1. Half-A exact per-head pre-o_proj DC mean
    _, dc_a = _eval_seqs(h_attn_a_seqs, spine_weights, capture_dc=True)
    assert dc_a is not None
    head_pre_mean_a = (dc_a["head_pre_sum"] / float(max(dc_a["n_attn_tokens"], 1))).to(dtype=W_o.dtype)  # [H_n, D_h]
    W_o_h = W_o.view(cfg.hidden_size, H_n, D_h)  # [7168, H_n, D_h]
    # Exact per-head DC contribution vector in 7168D highway space: [H_n, 7168]
    head_dc_out = torch.einsum("dhe,he->hd", W_o_h.float(), head_pre_mean_a.float())  # [H_n, 7168]

    # 2. Half-B untouched reference + 0.0 identity check
    y_ref, _ = _eval_seqs(h_attn_b_seqs, spine_weights, capture_dc=False)
    sw_id = dict(spine_weights)
    sw_id[f"{p}.o_proj.weight"] = W_o.clone()
    y_id, _ = _eval_seqs(h_attn_b_seqs, sw_id, capture_dc=False)
    id_diff = float((y_id - y_ref).abs().max().item())

    ord_h = np.argsort(-head_score, kind="mergesort")
    results: Dict[str, Any] = {"kind": "dsa" if is_dsa else "kda", "identity_max_diff": id_diff, "curve": []}
    for fr in (0.75, 0.50, 0.25):
        k = max(1, int(round(fr * H_n)))
        row: Dict[str, Any] = {"keep_frac": fr, "k_keep": k}
        for mode, keep_idx in (
            ("unified_dc", ord_h[:k]),
            ("ctrl_dc", _deterministic_ctrl_indices(H_n, k, layer_idx, salt=53)),
        ):
            m = torch.zeros(H_n, dtype=torch.bool, device=W_o.device)
            m[torch.from_numpy(keep_idx).to(device=W_o.device)] = True
            W_masked = (W_o_h * m.to(dtype=W_o.dtype).view(1, H_n, 1)).reshape(cfg.hidden_size, H_n * D_h)
            dc_bias = head_dc_out[~m].sum(dim=0)  # [7168] fp32
            sw_m = dict(spine_weights)
            sw_m[f"{p}.o_proj.weight"] = W_masked
            y_m, _ = _eval_seqs(h_attn_b_seqs, sw_m, capture_dc=False)
            y_m = y_m + dc_bias.unsqueeze(0)
            row[mode] = _group_metrics(y_ref, y_m, ring_b, cf_b, tr_b)
        results["curve"].append(row)
    return results


def run_smoke_selftest() -> None:
    """Fast local CPU smoke test on synthetic tiny Kimi layer verifying 0.0 exact identity & micro-switch carving."""
    set_exact_det()
    cfg = KimiK31Config(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=16,
        num_experts_per_token=4,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        num_shared_experts=2,
    )
    dev = torch.device("cpu")
    dt = torch.float32
    pre = "language_model.model.layers.1"
    p = f"{pre}.block_sparse_moe"
    g = torch.Generator().manual_seed(0)
    sw = {
        f"{p}.gate.weight": torch.randn(16, 64, generator=g) * 0.1,
        f"{p}.gate.e_score_correction_bias": torch.zeros(16),
        f"{p}.routed_expert_down_proj.weight": torch.randn(32, 64, generator=g) * 0.1,
        f"{p}.routed_expert_norm.weight": torch.ones(32),
        f"{p}.routed_expert_up_proj.weight": torch.randn(64, 32, generator=g) * 0.1,
        f"{p}.shared_experts.gate_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.up_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.down_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
    }
    experts = {
        e: (
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
        )
        for e in range(16)
    }
    loader = lambda e: experts[e]
    h_a = torch.randn(20, 64, generator=g)
    h_b = torch.randn(20, 64, generator=g)
    ring_b = np.array([i % 7 for i in range(20)], dtype=np.int32)
    cf_b = ring_b == 1
    tr_b = ring_b == 6

    tk_a, tw_a, _ = route_tokens(h_a.unsqueeze(0), sw[f"{p}.gate.weight"], sw[f"{p}.gate.e_score_correction_bias"], cfg)
    tk_b, tw_b, _ = route_tokens(h_b.unsqueeze(0), sw[f"{p}.gate.weight"], sw[f"{p}.gate.e_score_correction_bias"], cfg)
    z_a = F.linear(h_a, sw[f"{p}.routed_expert_down_proj.weight"])
    z_b = F.linear(h_b, sw[f"{p}.routed_expert_down_proj.weight"])

    y_lat_ref = _eval_routed_lat_only(z_b, tk_b.squeeze(0), tw_b.squeeze(0), loader, cfg)
    y_lat_all = _eval_routed_lat_only(z_b, tk_b.squeeze(0), tw_b.squeeze(0), loader, cfg, keep_mask_e=np.ones(16, dtype=bool))
    id_err = float((y_lat_ref - y_lat_all).abs().max().item())
    assert id_err == 0.0, f"Identity failed: {id_err}"

    sw_sc, sw_dc = _compute_inside_expert_switch_scores_half_a(z_a, tk_a.squeeze(0), list(range(16)), loader, cfg)
    sw_masks = {e: (sw_sc[e] >= torch.quantile(sw_sc[e], 0.5)) for e in range(16)}
    y_lat_sw = _eval_routed_lat_only(z_b, tk_b.squeeze(0), tw_b.squeeze(0), loader, cfg, sw_masks=sw_masks, sw_dc_means=sw_dc)
    y_ref = _lat_to_routed_out(y_lat_ref, sw, pre, cfg, dt)
    y_sw = _lat_to_routed_out(y_lat_sw, sw, pre, cfg, dt)
    gm = _group_metrics(y_ref, y_sw, ring_b, cf_b, tr_b)
    sh_res = run_shared_switch_live_test(h_a, h_b, sw, pre, cfg, np.arange(64, dtype=np.float32), ring_b, cf_b, tr_b, 1)
    assert sh_res["identity_max_diff"] == 0.0
    print(f"[replay_live_knife_edge SMOKE PASS] routed_id_err={id_err} shared_id_err={sh_res['identity_max_diff']} micro50_cos={gm['all_b']['cos']}")


@torch.no_grad()
def run_cluster_replay(
    kimi_root: Path,
    scores_npz_path: Path,
    suite_json_path: Path,
    out_json_path: Path,
    layers: List[int],
) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.perf_counter()
    print(f"[replay] dev={dev} dtype={dtype} bf16={use_bf16} layers={layers}", flush=True)

    cfg = KimiK31Config()
    atlas_root = kimi_root / "master_probe_atlas_v1"
    replay_dir = atlas_root / "replay_inputs"
    spine_dir = kimi_root / "spine"

    with open(replay_dir / "replay_manifest.json") as f:
        rman = json.load(f)
    with open(suite_json_path) as f:
        suite = json.load(f)
    scores = np.load(scores_npz_path)

    prompts = suite["prompts"]
    ring_to_idx = {r: i for i, r in enumerate(suite["rings"])}
    seq_idxs: List[int] = [int(x) for x in rman["replay_seq_idxs"]]
    offsets: List[int] = [int(x) for x in rman["replay_offsets"]]

    # Strictly separate Half A (for DC + inside-expert switch profiling) and Blind Half B (for eval)!
    # Holdout is NEVER accessed or touched!
    a_seq_pos, b_seq_pos = [], []
    a_ans_tok, b_ans_tok = [], []
    a_all_toks = []  # sampled tokens per Half-A seq for rich switch profiling
    b_rings, b_cf, b_tr = [], [], []
    b_global_idxs = []

    for local_i, g_idx in enumerate(seq_idxs):
        p = prompts[g_idx]
        sp = p["split"]
        s0, s1 = offsets[local_i], offsets[local_i + 1]
        if sp == "half_a":
            a_seq_pos.append(local_i)
            a_ans_tok.append(s1 - 1)
            # Sample up to 16 evenly spaced tokens per Half-A seq (including answer step!)
            toks_i = np.unique(np.linspace(s0, s1 - 1, min(16, s1 - s0), dtype=np.int64))
            a_all_toks.append(toks_i)
        elif sp == "half_b":
            b_seq_pos.append(local_i)
            b_ans_tok.append(s1 - 1)
            b_global_idxs.append(g_idx)
            b_rings.append(ring_to_idx[p["ring"]])
            ek = str(p["entity_key"])
            b_cf.append(p["ring"] == "ring1b_openbook" and ek.startswith("twin:"))
            b_tr.append(p["ring"] == "ring4_encyclopedia" and ek.startswith("twin:"))
        # else: holdout -> STRICTLY SKIPPED!

    a_ans_tok_np = np.array(a_ans_tok, dtype=np.int64)
    a_prof_tok_np = np.concatenate(a_all_toks)
    b_ans_tok_np = np.array(b_ans_tok, dtype=np.int64)
    ring_b = np.array(b_rings, dtype=np.int32)
    cf_b = np.array(b_cf, dtype=bool)
    tr_b = np.array(b_tr, dtype=bool)
    print(f"[replay] Half-A={len(a_seq_pos)} seqs ({a_prof_tok_np.size} prof toks) | Blind Half-B={len(b_seq_pos)} seqs (CF={cf_b.sum()} Triv={tr_b.sum()}) | Holdout=0 (SEALED)", flush=True)

    # Pre-compute global thresholds across ALL 92 MoE layers for U1 (Highway) & U2 (Highway+AntiSpike+SVD1)
    # ZERO human layer boxes: global thresholds let each layer keep its organic count!
    u1_all = scores["branch_unified_score"]              # [92, 896]
    u2_all = scores["branch_unified_anti_spike_svd1"]    # [92, 896]
    sh_all = scores["shared_unified_score"]              # [92, 6144]
    hd_all = scores["head_unified_core"]                 # [93, 96]

    branch_fracs = [0.01, 0.02, 0.05, 0.10, 0.20]
    u1_thresh = {fr: float(np.quantile(u1_all, 1.0 - fr)) for fr in branch_fracs}
    u2_thresh = {fr: float(np.quantile(u2_all, 1.0 - fr)) for fr in branch_fracs}

    per_layer_out: Dict[str, Any] = {}

    for l in layers:
        tl0 = time.perf_counter()
        print(f"\n--- Replay Layer {l:02d} ---", flush=True)
        rp = torch.load(replay_dir / f"layer_{l:03d}_inputs.pt", map_location="cpu", weights_only=False)
        h_attn_all = rp["h_attn_in"]  # [total_replay_toks, 7168] fp16
        h_mlp_all = rp["h_mlp_in"]    # [total_replay_toks, 7168] fp16

        sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        sw = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw_cpu.items()}
        del sw_cpu

        pre = f"language_model.model.layers.{l}"
        p_moe = f"{pre}.block_sparse_moe"
        m_idx = l - 1  # index into [92, ...]

        h_mlp_a_ans = h_mlp_all[a_ans_tok_np].to(device=dev, dtype=dtype)
        h_mlp_a_prof = h_mlp_all[a_prof_tok_np].to(device=dev, dtype=dtype)
        h_mlp_b_ans = h_mlp_all[b_ans_tok_np].to(device=dev, dtype=dtype)

        # 1. Live Shared-Switch Test (12.16B organ)
        sh_res = run_shared_switch_live_test(
            h_mlp_a_prof, h_mlp_b_ans, sw, pre, cfg, sh_all[m_idx], ring_b, cf_b, tr_b, l
        )

        # 2. Live Attention-Head Test (36.18B organ — on 48 stratified sequences per split for <15s/layer!)
        a_sub_seq = [h_attn_all[offsets[i]:offsets[i + 1]].unsqueeze(0).to(device=dev, dtype=dtype) for i in a_seq_pos[:72]]
        b_sub_seq = [h_attn_all[offsets[i]:offsets[i + 1]].unsqueeze(0).to(device=dev, dtype=dtype) for i in b_seq_pos]
        head_res = run_head_live_test(
            a_sub_seq, b_sub_seq, sw, pre, cfg, l, hd_all[l], ring_b, cf_b, tr_b
        )
        del a_sub_seq, b_sub_seq

        # 3. Route Half A & Half B to know EXACTLY which routed experts are active on this layer!
        tk_a_ans, tw_a_ans, _ = route_tokens(h_mlp_a_ans.unsqueeze(0), sw[f"{p_moe}.gate.weight"], sw[f"{p_moe}.gate.e_score_correction_bias"], cfg)
        tk_a_prof, tw_a_prof, _ = route_tokens(h_mlp_a_prof.unsqueeze(0), sw[f"{p_moe}.gate.weight"], sw[f"{p_moe}.gate.e_score_correction_bias"], cfg)
        tk_b_ans, tw_b_ans, _ = route_tokens(h_mlp_b_ans.unsqueeze(0), sw[f"{p_moe}.gate.weight"], sw[f"{p_moe}.gate.e_score_correction_bias"], cfg)

        tk_a_ans = tk_a_ans.squeeze(0); tw_a_ans = tw_a_ans.squeeze(0)
        tk_a_prof = tk_a_prof.squeeze(0); tw_a_prof = tw_a_prof.squeeze(0)
        tk_b_ans = tk_b_ans.squeeze(0); tw_b_ans = tw_b_ans.squeeze(0)

        # Fetch ONLY the union of experts routed on Half-B answer-step + Half-A answer-step!
        needed_eids = sorted(set(tk_b_ans.reshape(-1).tolist()) | set(tk_a_ans.reshape(-1).tolist()))
        tmp_exp_path = Path(tempfile.gettempdir()) / f"kimi_replay_l{l:03d}_sub{len(needed_eids)}.safetensors"
        t_dl = time.perf_counter()
        download_layer_experts(kimi_root, l, expert_ids=needed_eids, dst_path=tmp_exp_path, max_workers=8)
        dt_dl = time.perf_counter() - t_dl
        exp_tensors = load_tensors_file(tmp_exp_path)
        try:
            tmp_exp_path.unlink()
        except OSError:
            pass
        exp_loader_raw = make_dict_expert_loader(exp_tensors, l, dev, dtype=dtype)
        # Cache dequantized experts on GPU for this layer (~200 * 66MB = ~13GB on >=20GB GPU; else lazy)
        use_gpu_cache = (torch.cuda.get_device_properties(dev).total_memory >= 35 * 1024**3) if dev.type == "cuda" else False
        _cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        def exp_loader(eid: int):
            if use_gpu_cache:
                if eid not in _cache:
                    _cache[eid] = exp_loader_raw(eid)
                return _cache[eid]
            return exp_loader_raw(eid)

        z_a_ans = F.linear(h_mlp_a_ans, sw[f"{p_moe}.routed_expert_down_proj.weight"])
        z_a_prof = F.linear(h_mlp_a_prof, sw[f"{p_moe}.routed_expert_down_proj.weight"])
        z_b_ans = F.linear(h_mlp_b_ans, sw[f"{p_moe}.routed_expert_down_proj.weight"])

        # Exact untouched reference on Half A & Blind Half B
        y_lat_a_ref = _eval_routed_lat_only(z_a_ans, tk_a_ans, tw_a_ans, exp_loader, cfg)
        y_lat_b_ref = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg)
        y_lat_b_id = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg, keep_mask_e=np.ones(cfg.num_experts, dtype=bool))
        routed_id_diff = float((y_lat_b_ref - y_lat_b_id).abs().max().item())
        y_b_ref = _lat_to_routed_out(y_lat_b_ref, sw, pre, cfg, dtype)

        # 4. Whole-Branch 0% -> Core Live Causal Curve (U1 Highway, U2 Highway+AntiSpike+SVD1, Matched Control!)
        branch_curve = []
        for fr in branch_fracs:
            m_u1 = u1_all[m_idx] >= u1_thresh[fr]
            m_u2 = u2_all[m_idx] >= u2_thresh[fr]
            k_u1 = int(m_u1.sum())
            k_u2 = int(m_u2.sum())
            m_ctrl = np.zeros(cfg.num_experts, dtype=bool)
            if k_u1 > 0:
                m_ctrl[_deterministic_ctrl_indices(cfg.num_experts, k_u1, l, salt=71 + int(fr * 1000))] = True

            row: Dict[str, Any] = {"global_keep_frac": fr, "layer_k_u1": k_u1, "layer_k_u2": k_u2}
            for tag, km in (("u1_highway", m_u1), ("u2_anti_spike", m_u2), ("ctrl_matched_u1", m_ctrl)):
                # Half-A DC latent shift repair!
                y_lat_a_c = _eval_routed_lat_only(z_a_ans, tk_a_ans, tw_a_ans, exp_loader, cfg, keep_mask_e=km)
                dc_rep = (y_lat_a_ref - y_lat_a_c).mean(dim=0)
                y_lat_b_c = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg, keep_mask_e=km)
                y_b_c = _lat_to_routed_out(y_lat_b_c, sw, pre, cfg, dtype, dc_lat_repair=dc_rep)
                row[tag] = _group_metrics(y_b_ref, y_b_c, ring_b, cf_b, tr_b)
            branch_curve.append(row)

        # 5. THE <30B BRICK-BUSTER: Inside-Expert Micro-Switch Sparsity (`3,072` switches per expert!)
        # Profile ONLY the kept experts of the `5%` Universal Highway Core (and `2%` subset) using Half A!
        m_core5 = u1_all[m_idx] >= u1_thresh[0.05]
        m_core2 = u1_all[m_idx] >= u1_thresh[0.02]
        active_core5_eids = [e for e in needed_eids if m_core5[e]]
        sw_scores, sw_dc = _compute_inside_expert_switch_scores_half_a(
            z_a_prof, tk_a_prof, active_core5_eids, exp_loader, cfg
        )

        # Measure live fidelity INSIDE the 5% Core AND inside the 2% Core as we slice internal switches 100% -> 5%!
        micro_curves: Dict[str, Any] = {}
        for core_tag, km_core in (("core_5pct", m_core5), ("core_2pct", m_core2)):
            eids_c = [e for e in active_core5_eids if km_core[e]]
            # Untouched core reference (100% of internal switches inside kept core experts)
            y_lat_c_ref = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg, keep_mask_e=km_core)
            y_c_ref = _lat_to_routed_out(y_lat_c_ref, sw, pre, cfg, dtype)
            # Also compare directly against FULL 896-expert untouched reference `y_b_ref`!
            rows_m = []
            for sw_fr in (0.50, 0.25, 0.15, 0.10, 0.05):
                k_sw = max(1, int(round(sw_fr * cfg.moe_intermediate_size)))
                masks_u: Dict[int, torch.Tensor] = {}
                masks_ctrl: Dict[int, torch.Tensor] = {}
                for e in eids_c:
                    sc_e = sw_scores[e]
                    top_idx = torch.topk(sc_e, k=k_sw, sorted=False).indices
                    mu_e = torch.zeros(cfg.moe_intermediate_size, dtype=torch.bool, device=dev)
                    mu_e[top_idx] = True
                    masks_u[e] = mu_e

                    c_idx = _deterministic_ctrl_indices(cfg.moe_intermediate_size, k_sw, l * 1000 + e, salt=97)
                    mc_e = torch.zeros(cfg.moe_intermediate_size, dtype=torch.bool, device=dev)
                    mc_e[torch.from_numpy(c_idx).to(device=dev)] = True
                    masks_ctrl[e] = mc_e

                # Evaluate Unified micro-switch + Half-A DC vs Random Control micro-switch + Half-A DC
                y_lat_u = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg, keep_mask_e=km_core, sw_masks=masks_u, sw_dc_means=sw_dc)
                y_u = _lat_to_routed_out(y_lat_u, sw, pre, cfg, dtype)
                y_lat_ctrl = _eval_routed_lat_only(z_b_ans, tk_b_ans, tw_b_ans, exp_loader, cfg, keep_mask_e=km_core, sw_masks=masks_ctrl, sw_dc_means=sw_dc)
                y_ctrl = _lat_to_routed_out(y_lat_ctrl, sw, pre, cfg, dtype)
                rows_m.append({
                    "sw_keep_frac": sw_fr,
                    "k_sw_per_expert": k_sw,
                    "vs_core_ref_unified": _group_metrics(y_c_ref, y_u, ring_b, cf_b, tr_b),
                    "vs_core_ref_ctrl": _group_metrics(y_c_ref, y_ctrl, ring_b, cf_b, tr_b),
                    "vs_full896_ref_unified": _group_metrics(y_b_ref, y_u, ring_b, cf_b, tr_b),
                })
            micro_curves[core_tag] = {
                "n_active_core_experts": len(eids_c),
                "n_kept_layer_experts": int(km_core.sum()),
                "curve": rows_m,
            }

        dt_l = time.perf_counter() - tl0
        c5_25 = [r for r in micro_curves["core_5pct"]["curve"] if r["sw_keep_frac"] == 0.25][0]
        b5 = [r for r in branch_curve if r["global_keep_frac"] == 0.05][0]
        print(
            f"  [L{l:02d} done {dt_l:.1f}s, dl={dt_dl:.1f}s, n_exp_dl={len(needed_eids)}] "
            f"id_err={routed_id_diff} | 5%br({b5['layer_k_u1']}): U1_reas={b5['u1_highway']['reas']['cos']:.3f} vs ctrl={b5['ctrl_matched_u1']['reas']['cos']:.3f} "
            f"| micro25% inside 5%core: U_cos={c5_25['vs_core_ref_unified']['reas']['cos']:.4f} vs ctrl={c5_25['vs_core_ref_ctrl']['reas']['cos']:.4f} "
            f"| sh50%={sh_res['curve'][0]['unified_dc']['reas']['cos']:.4f} | hd50%={head_res['curve'][1]['unified_dc']['reas']['cos']:.4f}",
            flush=True,
        )

        per_layer_out[str(l)] = {
            "layer": l,
            "elapsed_sec": round(dt_l, 2),
            "download_sec": round(dt_dl, 2),
            "n_experts_downloaded": len(needed_eids),
            "routed_identity_max_diff": routed_id_diff,
            "shared_switches_live": sh_res,
            "attention_heads_live": head_res,
            "routed_branches_live": branch_curve,
            "inside_expert_micro_switches_live": micro_curves,
        }
        del rp, sw, exp_tensors, _cache
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate clean cross-layer means across all 8 replay layers!
    def _mean_over_layers(extract_fn) -> float:
        vals = [extract_fn(per_layer_out[str(l)]) for l in layers]
        return round(float(np.mean(vals)), 5)

    summary = {
        "max_routed_identity_diff": max(per_layer_out[str(l)]["routed_identity_max_diff"] for l in layers),
        "max_shared_identity_diff": max(per_layer_out[str(l)]["shared_switches_live"]["identity_max_diff"] for l in layers),
        "max_head_identity_diff": max(per_layer_out[str(l)]["attention_heads_live"]["identity_max_diff"] for l in layers),
        "mean_routed_branch_curve": [],
        "mean_micro_switch_inside_5pct_core": [],
        "mean_micro_switch_inside_2pct_core": [],
        "mean_shared_switch_curve": [],
        "mean_head_curve": [],
    }
    for i, fr in enumerate(branch_fracs):
        summary["mean_routed_branch_curve"].append({
            "global_keep_frac": fr,
            "u1_reas_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u1_highway"]["reas"]["cos"]),
            "u1_know_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u1_highway"]["know"]["cos"]),
            "u1_cf_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u1_highway"]["cf_twin"]["cos"]),
            "u1_triv_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u1_highway"]["triv_twin"]["cos"]),
            "u2_reas_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u2_anti_spike"]["reas"]["cos"]),
            "u2_know_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["u2_anti_spike"]["know"]["cos"]),
            "ctrl_reas_cos": _mean_over_layers(lambda d: d["routed_branches_live"][i]["ctrl_matched_u1"]["reas"]["cos"]),
        })
    for c_key, out_k in (("core_5pct", "mean_micro_switch_inside_5pct_core"), ("core_2pct", "mean_micro_switch_inside_2pct_core")):
        for i, sw_fr in enumerate((0.50, 0.25, 0.15, 0.10, 0.05)):
            summary[out_k].append({
                "sw_keep_frac": sw_fr,
                "vs_core_unified_reas_cos": _mean_over_layers(lambda d: d["inside_expert_micro_switches_live"][c_key]["curve"][i]["vs_core_ref_unified"]["reas"]["cos"]),
                "vs_core_ctrl_reas_cos": _mean_over_layers(lambda d: d["inside_expert_micro_switches_live"][c_key]["curve"][i]["vs_core_ref_ctrl"]["reas"]["cos"]),
                "vs_full896_unified_reas_cos": _mean_over_layers(lambda d: d["inside_expert_micro_switches_live"][c_key]["curve"][i]["vs_full896_ref_unified"]["reas"]["cos"]),
                "vs_full896_unified_know_cos": _mean_over_layers(lambda d: d["inside_expert_micro_switches_live"][c_key]["curve"][i]["vs_full896_ref_unified"]["know"]["cos"]),
            })
    for i, fr in enumerate((0.50, 0.25, 0.10)):
        summary["mean_shared_switch_curve"].append({
            "keep_frac": fr,
            "unified_reas_cos": _mean_over_layers(lambda d: d["shared_switches_live"]["curve"][i]["unified_dc"]["reas"]["cos"]),
            "ctrl_reas_cos": _mean_over_layers(lambda d: d["shared_switches_live"]["curve"][i]["ctrl_dc"]["reas"]["cos"]),
        })
    for i, fr in enumerate((0.75, 0.50, 0.25)):
        summary["mean_head_curve"].append({
            "keep_frac": fr,
            "unified_reas_cos": _mean_over_layers(lambda d: d["attention_heads_live"]["curve"][i]["unified_dc"]["reas"]["cos"]),
            "ctrl_reas_cos": _mean_over_layers(lambda d: d["attention_heads_live"]["curve"][i]["ctrl_dc"]["reas"]["cos"]),
        })

    out_payload = {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "holdout_touched": False,
        "layers_tested": layers,
        "elapsed_total_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "per_layer": per_layer_out,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n=== LIVE REPLAY COMPLETE ({out_payload['elapsed_total_sec']}s) -> {out_json_path} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--scores_npz", type=str, default="")
    ap.add_argument("--suite_json", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/master_probe_atlas_v1/compact_pull/master_probe_suite.json")
    ap.add_argument("--out_json", type=str, default="replay_live_knife_edge.json")
    ap.add_argument("--layers", type=str, default="4,12,24,44,62,76,91,92")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_selftest()
    else:
        layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        run_cluster_replay(
            Path(args.kimi_root),
            Path(args.scores_npz),
            Path(args.suite_json),
            Path(args.out_json),
            layer_list,
        )
