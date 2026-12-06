#!/usr/bin/env python3
"""Phase 2: Unified Network-Lens Breaking-Cliff Sweep & Micro-Expert Switch Zoom (`phase2_true_size_sweep.py`).

Tests Shonu's `< 1%` (`< 27.8B` of `2.78T`) Reasoning Core hypothesis honestly with ZERO human-architecture
free passes and ZERO prompt-probing leakage:
  1. Ranks EVERY unit across all 3 organs (KDA+DSA Attention Heads, Always-On Shared Switches,
     Routed Experts, AND 32-switch MXFP4 blocks INSIDE surviving experts) strictly from 100% Zero-Text
     Natural-Trail geometry (`macro_tree_atlas.npz` + `trail_states/`).
  2. Calibrates zero-text resting-signal (`DC`) biases strictly from `trail_states/` (ZERO benchmark text!).
  3. Measures exact live signal preservation on strictly read-only disjoint `Half B` of Sprint-1's
     cached untouched `2.78T` 4-Ring replay checkpoints (`R1A Abstract + R1B Open-Book + R2 Math`
     vs. `R3 Coding Craft + R4 Encyclopedia Trivia`) against exact Same-Size Matched Controls.
  4. Computes the exact 93-layer parameter budget (`B` params & `%` of `2.78T`) at every frontier point!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = SCRIPT_DIR.parent / "kimi_k31_lab"
for _p in (str(SCRIPT_DIR), str(KIMI_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from four_ring_probe_suite import build_four_ring_suite  # noqa: E402
from hf_range_fetcher import (  # noqa: E402
    fetch_tensors_by_range,
    load_cached_header,
    load_tensors_file,
    shard_name_for_layer,
)
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    causal_depthwise_conv1d_silu,
    kda_recurrent_pytorch,
    rms_norm,
    situ_and_mul,
)
from kimi_macro_tree_mesh import (  # noqa: E402
    atomic_json_save,
    build_next_layer_read_gram,
    build_trail_token_metadata,
    compute_token_pinning_and_ooc_stats,
    safe_best_dtype,
    set_exact_determinism,
    z_rank_1d,
)
from mxfp4_ops import dequantize_mxfp4  # noqa: E402
from unified_geometry_carver import (  # noqa: E402
    slice_attention_heads_physical,
    slice_mxfp4_expert_switch_blocks_bitexact,
    slice_routed_experts_physical,
    slice_shared_or_dense_switches_physical,
)

RINGS: Tuple[str, ...] = (
    "ring1a_abstract",
    "ring1b_openbook",
    "ring2_math",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "control_everyday",
)


# =============================================================================
# 1. Exact Zero-Text Network-Lens Path/Bookmark Scores (Zero Labels, Zero Tuning!)
# =============================================================================
def compute_zero_text_keep_scores(atlas: Dict[str, np.ndarray], layer_idx: int) -> Dict[str, np.ndarray]:
    """Compute pure Zero-Text Network-Lens keep scores (`higher = Reasoning Path / Bookmark; lower = Cloud / fluff`)
    for every Attention Head, Shared Switch, and Routed Expert in `layer_idx`.
    ZERO human-layer cutoffs, ZERO prompt labels, ZERO arbitrary weights!
    """
    l = int(layer_idx)
    # 1) Attention Heads (96): keep high downstream reuse + high punctuation bookmarks + high open-book copy
    #    (inc_logit_push) + deeper dag_rung + active energy; cut dead/low-energy & closed-book OOC memory heads!
    h_ooc_gap = atlas["head_ooc_logit_push"][l] - atlas["head_inc_logit_push"][l]
    h_log_e = np.log(np.maximum(atlas["head_energy"][l], 1e-12))
    head_keep = (
        z_rank_1d(atlas["head_next_reuse"][l])
        + z_rank_1d(atlas["head_punct_ratio"][l])
        + z_rank_1d(atlas["head_inc_logit_push"][l])
        + z_rank_1d(atlas["head_dag_rung"][l])
        + z_rank_1d(h_log_e)
        - z_rank_1d(h_ooc_gap)
        - z_rank_1d(atlas["head_tok_rarity"][l])
    ) / 7.0

    out: Dict[str, np.ndarray] = {"head_keep": head_keep.astype(np.float32)}
    if l == 0:
        return out

    mi = l - 1
    # 2) Always-On Shared Switches (6,144): keep deep dag_rung + high next_reuse + low root/token pinning +
    #    low rarity + low OOC associative lookup + active energy!
    sh_ooc_gap = atlas["sh_ooc_logit_push"][mi] - atlas["sh_inc_logit_push"][mi]
    sh_log_e = np.log(np.maximum(atlas["sh_energy"][mi], 1e-12))
    sh_keep = (
        z_rank_1d(atlas["sh_dag_rung"][mi])
        + z_rank_1d(atlas["sh_next_reuse"][mi])
        + z_rank_1d(sh_log_e)
        - z_rank_1d(atlas["sh_root_share"][mi])
        - z_rank_1d(atlas["sh_tok_r2"][mi])
        - z_rank_1d(atlas["sh_tok_rarity"][mi])
        - z_rank_1d(atlas["sh_ooc_share"][mi])
        - z_rank_1d(sh_ooc_gap)
    ) / 8.0
    out["shared_keep"] = sh_keep.astype(np.float32)

    # 3) Routed Experts (896): exact same physical Path-vs-Cloud coordinates + rail parallelism + active firing!
    ex_ooc_gap = atlas["exp_ooc_logit_push"][mi] - atlas["exp_inc_logit_push"][mi]
    ex_fired = (atlas["exp_fire_count"][mi] > 0).astype(np.float64)
    ex_log_e = np.log(np.maximum(atlas["exp_energy"][mi], 1e-12))
    ex_keep_active = (
        z_rank_1d(atlas["exp_dag_rung"][mi])
        + z_rank_1d(atlas["exp_next_reuse"][mi])
        + z_rank_1d(atlas["exp_rail_parallelism"][mi])
        + z_rank_1d(ex_log_e)
        - z_rank_1d(atlas["exp_root_share"][mi])
        - z_rank_1d(atlas["exp_tok_r2"][mi])
        - z_rank_1d(atlas["exp_tok_rarity"][mi])
        - z_rank_1d(atlas["exp_ooc_share"][mi])
        - z_rank_1d(ex_ooc_gap)
    ) / 9.0
    # Dormant experts that never woke up across Natural Trails rank cleanly below active paths
    ex_keep = np.where(ex_fired > 0.5, ex_keep_active, ex_keep_active - 4.0)
    out["expert_keep"] = ex_keep.astype(np.float32)
    return out


# =============================================================================
# 2. Exact 93-Layer Parameter Budget Calculator
# =============================================================================
def compute_93layer_param_budget_B(
    head_keep_frac: float,
    shared_keep_frac: float,
    expert_keep_frac: float,
    inside_switch_keep_frac: float = 1.0,
    cfg: Optional[KimiK31Config] = None,
) -> Dict[str, float]:
    """Compute exact 93-layer Kimi K3.1 Pro parameter count (`B` params and `%` of `2.78T`)."""
    cfg = cfg or KimiK31Config()
    H = cfg.hidden_size
    V = cfg.vocab_size
    D_lat = cfg.routed_expert_hidden_size
    I_exp = cfg.moe_intermediate_size
    I_sh = cfg.num_shared_experts * I_exp
    nH = cfg.num_attention_heads
    D_hd = cfg.head_dim

    p_dict = 2 * V * H
    # 69 KDA layers: q,k,v,g,o,b,f_b scale linearly with kept heads; f_a (D_hd*H) fixed
    p_kda = 69 * (head_keep_frac * (5 * nH * D_hd * H + nH * H + nH * D_hd * D_hd) + D_hd * H)
    # 24 DSA layers: q_b, kv_b, g, o scale linearly with kept heads; q_a, kv_a fixed
    p_dsa = 24 * (
        head_keep_frac * (nH * 192 * cfg.q_lora_rank + nH * 256 * cfg.kv_lora_rank + 2 * nH * D_hd * H)
        + (cfg.q_lora_rank * H + (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * H)
    )
    p_attn = p_kda + p_dsa
    p_l0_mlp = shared_keep_frac * (3 * H * cfg.intermediate_size)
    p_shared = 92 * shared_keep_frac * (3 * H * I_sh)
    p_lat_doors = (92 * 2 * H * D_lat) if expert_keep_frac > 0 else 0
    p_routers = 92 * expert_keep_frac * cfg.num_experts * H
    p_routed = 92 * expert_keep_frac * cfg.num_experts * inside_switch_keep_frac * (3 * D_lat * I_exp)

    tot = p_dict + p_attn + p_l0_mlp + p_shared + p_lat_doors + p_routers + p_routed
    orig_tot = 2779.47e9
    return {
        "dict_B": round(p_dict / 1e9, 3),
        "attn_B": round(p_attn / 1e9, 3),
        "shared_B": round((p_l0_mlp + p_shared) / 1e9, 3),
        "doors_routers_B": round((p_lat_doors + p_routers) / 1e9, 3),
        "routed_B": round(p_routed / 1e9, 3),
        "total_B": round(tot / 1e9, 3),
        "pct_of_2p78T": round(100.0 * tot / orig_tot, 4),
        "est_q4_gb": round((p_routed * 0.52 + (tot - p_routed) * 0.55) / (1024.0 ** 3), 2),
    }


# =============================================================================
# 3. Sequence-Packed Replay Helpers & Single-Layer Organ Frontier Sweeps
# =============================================================================
def _cos_sim_mean(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    if not bool(mask.any()):
        return float("nan")
    aa = a[mask].float()
    bb = b[mask].float()
    c = F.cosine_similarity(aa, bb, dim=-1, eps=1e-12)
    return round(float(c.mean().item()), 5)


def _rel_l2_err(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    if not bool(mask.any()):
        return float("nan")
    aa = a[mask].float()
    bb = b[mask].float()
    num = (aa - bb).pow(2).sum().sqrt().item()
    den = bb.pow(2).sum().sqrt().clamp_min(1e-12).item()
    return round(float(num / den), 5)


@torch.no_grad()
def _run_attn_packed(
    h_in_flat: torch.Tensor,
    spine_w: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    offsets: np.ndarray,
    *,
    use_fla: bool = True,
) -> torch.Tensor:
    """Run exact KDA or Gated DSA attention grouped by exact sequence length (zero cross-prompt leak)."""
    pre = f"language_model.model.layers.{layer_idx}"
    sa = f"{pre}.self_attn"
    is_dsa = cfg.is_dsa_layer(layer_idx) or (f"{sa}.q_a_proj.weight" in spine_w)
    out = torch.zeros_like(h_in_flat)

    by_len: Dict[int, List[int]] = {}
    for i in range(len(offsets) - 1):
        L = int(offsets[i + 1] - offsets[i])
        by_len.setdefault(L, []).append(i)

    for L, sids in by_len.items():
        for b0 in range(0, len(sids), 64):
            sub = sids[b0 : b0 + 64]
            B = len(sub)
            h_b = torch.stack([h_in_flat[offsets[i] : offsets[i + 1]] for i in sub], dim=0)  # [B, L, H]
            if not is_dsa:
                D = int(spine_w[f"{sa}.o_norm.weight"].shape[0])
                H = int(spine_w[f"{sa}.b_proj.weight"].shape[0])
                q = causal_depthwise_conv1d_silu(F.linear(h_b, spine_w[f"{sa}.q_proj.weight"]), spine_w[f"{sa}.q_conv1d.weight"]).view(B, L, H, D)
                k = causal_depthwise_conv1d_silu(F.linear(h_b, spine_w[f"{sa}.k_proj.weight"]), spine_w[f"{sa}.k_conv1d.weight"]).view(B, L, H, D)
                v = causal_depthwise_conv1d_silu(F.linear(h_b, spine_w[f"{sa}.v_proj.weight"]), spine_w[f"{sa}.v_conv1d.weight"]).view(B, L, H, D)
                beta = torch.sigmoid(F.linear(h_b, spine_w[f"{sa}.b_proj.weight"]).float())
                a = F.linear(F.linear(h_b, spine_w[f"{sa}.f_a_proj.weight"]), spine_w[f"{sa}.f_b_proj.weight"]).view(B, L, H, D).float()
                A_log = spine_w[f"{sa}.A_log"].float().reshape(-1)[:H].view(1, 1, H, 1)
                dt_b = spine_w[f"{sa}.dt_bias"].float().view(1, 1, H, D)
                g = cfg.kda_gate_lower_bound * torch.sigmoid(torch.exp(A_log) * (a + dt_b))
                o = None
                if use_fla and h_b.is_cuda:
                    try:
                        from fla.ops.kda import chunk_kda
                        o, _ = chunk_kda(
                            q=q, k=k, v=v, g=g, beta=beta, scale=D ** -0.5,
                            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                        )
                    except Exception:
                        o = None
                if o is None:
                    o = kda_recurrent_pytorch(q, k, v, g, beta, scale=D ** -0.5, use_qk_l2norm=True)
                g_out = F.linear(h_b, spine_w[f"{sa}.g_proj.weight"]).view(B, L, H, D)
                og = rms_norm(o, spine_w[f"{sa}.o_norm.weight"], eps=cfg.rms_norm_eps) * torch.sigmoid(g_out.float()).to(o.dtype)
                o_b = spine_w.get(f"{sa}.o_proj.bias")
                y_b = F.linear(og.reshape(B, L, H * D), spine_w[f"{sa}.o_proj.weight"], o_b.to(og.dtype) if o_b is not None else None)
            else:
                D_v, D_nope, D_rope = cfg.v_head_dim, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
                D_qk = D_nope + D_rope
                H = int(spine_w[f"{sa}.g_proj.weight"].shape[0]) // D_v
                q_c = rms_norm(F.linear(h_b, spine_w[f"{sa}.q_a_proj.weight"]), spine_w[f"{sa}.q_a_layernorm.weight"], eps=cfg.rms_norm_eps)
                q = F.linear(q_c, spine_w[f"{sa}.q_b_proj.weight"]).view(B, L, H, D_qk)
                kv_raw = F.linear(h_b, spine_w[f"{sa}.kv_a_proj_with_mqa.weight"])
                kv_c, k_pe = torch.split(kv_raw, [cfg.kv_lora_rank, D_rope], dim=-1)
                kv_c = rms_norm(kv_c, spine_w[f"{sa}.kv_a_layernorm.weight"], eps=cfg.rms_norm_eps)
                kv = F.linear(kv_c, spine_w[f"{sa}.kv_b_proj.weight"]).view(B, L, H, D_nope + D_v)
                k_nope, v = torch.split(kv, [D_nope, D_v], dim=-1)
                k = torch.cat([k_nope, k_pe.unsqueeze(2).expand(B, L, H, D_rope)], dim=-1)
                scores = torch.matmul(q.transpose(1, 2).float(), k.transpose(1, 2).float().transpose(-2, -1)) * (D_qk ** -0.5)
                cmask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=h_b.device), diagonal=1)
                probs = torch.softmax(scores.masked_fill(cmask[None, None, :, :], float("-inf")), dim=-1)
                o = torch.matmul(probs, v.transpose(1, 2).float()).transpose(1, 2).to(h_b.dtype)
                g_out = F.linear(h_b, spine_w[f"{sa}.g_proj.weight"]).view(B, L, H, D_v)
                og = o * torch.sigmoid(g_out.float()).to(o.dtype)
                o_b = spine_w.get(f"{sa}.o_proj.bias")
                y_b = F.linear(og.reshape(B, L, H * D_v), spine_w[f"{sa}.o_proj.weight"], o_b.to(og.dtype) if o_b is not None else None)

            for bi, sid in enumerate(sub):
                out[offsets[sid] : offsets[sid + 1]] = y_b[bi]
    return out


@torch.no_grad()
def _run_shared_mlp(h_in_flat: torch.Tensor, spine_w: Dict[str, torch.Tensor], layer_idx: int, cfg: KimiK31Config) -> torch.Tensor:
    mp = f"language_model.model.layers.{layer_idx}.block_sparse_moe.shared_experts"
    act = situ_and_mul(
        F.linear(h_in_flat, spine_w[f"{mp}.gate_proj.weight"]),
        F.linear(h_in_flat, spine_w[f"{mp}.up_proj.weight"]),
        cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
    )
    b = spine_w.get(f"{mp}.down_proj.bias")
    return F.linear(act, spine_w[f"{mp}.down_proj.weight"], b.to(act.dtype) if b is not None else None)


@torch.no_grad()
def _run_routed_moe_flat(
    h_in_flat: torch.Tensor,
    spine_w: Dict[str, torch.Tensor],
    expert_w: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    effective_top_k: int = 16,
    keep_switch_blocks: Optional[Dict[int, List[int]]] = None,
    keep_switch_indices: Optional[Dict[int, List[int]]] = None,
) -> torch.Tensor:
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    W_gate = spine_w[f"{moe_p}.gate.weight"]
    E_cur = int(W_gate.shape[0])
    up_b = spine_w.get(f"{moe_p}.routed_expert_up_proj.bias")
    if E_cur == 0:
        return up_b.to(h_in_flat.dtype).unsqueeze(0).expand_as(h_in_flat) if up_b is not None else torch.zeros_like(h_in_flat)

    k_eff = min(int(effective_top_k), E_cur)
    scores = torch.sigmoid(F.linear(h_in_flat.float(), W_gate.float()))
    e_bias = spine_w.get(f"{moe_p}.gate.e_score_correction_bias")
    sel = scores + e_bias.float().unsqueeze(0) if e_bias is not None else scores
    _, topk_idx = torch.topk(sel, k=k_eff, dim=-1, sorted=True)
    topk_w = torch.gather(scores, 1, topk_idx)
    if cfg.moe_renormalize:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)

    z = F.linear(h_in_flat, spine_w[f"{moe_p}.routed_expert_down_proj.weight"])
    routed_lat = torch.zeros_like(z, dtype=torch.float32)
    exp_p = f"{moe_p}.experts"
    dev = h_in_flat.device

    for eid in sorted(set(topk_idx.reshape(-1).cpu().tolist())):
        tok_pos, slot_pos = torch.nonzero(topk_idx == eid, as_tuple=True)
        w1_p = expert_w[f"{exp_p}.{eid}.w1.weight_packed"]
        w1_s = expert_w[f"{exp_p}.{eid}.w1.weight_scale"]
        w2_p = expert_w[f"{exp_p}.{eid}.w2.weight_packed"]
        w2_s = expert_w[f"{exp_p}.{eid}.w2.weight_scale"]
        w3_p = expert_w[f"{exp_p}.{eid}.w3.weight_packed"]
        w3_s = expert_w[f"{exp_p}.{eid}.w3.weight_scale"]
        if keep_switch_blocks is not None and eid in keep_switch_blocks:
            w1_p, w1_s, w2_p, w2_s, w3_p, w3_s = slice_mxfp4_expert_switch_blocks_bitexact(
                w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, keep_switch_blocks[eid]
            )
        w1 = dequantize_mxfp4(w1_p.to(dev), w1_s.to(dev), out_dtype=h_in_flat.dtype)
        w3 = dequantize_mxfp4(w3_p.to(dev), w3_s.to(dev), out_dtype=h_in_flat.dtype)
        w2 = dequantize_mxfp4(w2_p.to(dev), w2_s.to(dev), out_dtype=h_in_flat.dtype)
        if keep_switch_indices is not None and eid in keep_switch_indices:
            idx_s = torch.tensor(keep_switch_indices[eid], dtype=torch.long, device=dev)
            w1 = w1.index_select(0, idx_s)
            w3 = w3.index_select(0, idx_s)
            w2 = w2.index_select(1, idx_s)
        act_e = situ_and_mul(F.linear(z[tok_pos], w1), F.linear(z[tok_pos], w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        y_e = F.linear(act_e, w2).float() * topk_w[tok_pos, slot_pos].float().unsqueeze(-1)
        routed_lat.index_add_(0, tok_pos, y_e)

    rn = rms_norm(routed_lat.to(h_in_flat.dtype), spine_w[f"{moe_p}.routed_expert_norm.weight"], eps=cfg.rms_norm_eps)
    return F.linear(rn, spine_w[f"{moe_p}.routed_expert_up_proj.weight"], up_b.to(h_in_flat.dtype) if up_b is not None else None)


@torch.no_grad()
def score_inside_expert_32blocks_zero_text(
    h_trail_flat: torch.Tensor,          # [N_tr, H] zero-text Natural Trail inputs!
    spine_w: Dict[str, torch.Tensor],
    expert_w: Dict[str, torch.Tensor],
    layer_idx: int,
    target_eids: Sequence[int],
    tok_meta: Dict[str, Any],
    G_down_next: Optional[torch.Tensor],
    cfg: KimiK31Config,
    dev: torch.device,
) -> Dict[int, np.ndarray]:
    """Micro-Zoom Inside Surviving Experts (100% Zero-Text Natural Trails!):
    Scores all `I_exp // 32` (`96`) contiguous 32-switch MXFP4 blocks inside each surviving expert
    using ONLY Natural-Trail energy, downstream reuse (`next_reuse`), token pinning, rarity, and
    out-of-context associative share — ZERO prompt labels!
    """
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    exp_p = f"{moe_p}.experts"
    z = F.linear(h_trail_flat, spine_w[f"{moe_p}.routed_expert_down_proj.weight"])  # [N_tr, D_lat]
    W_up_eff = (
        spine_w[f"{moe_p}.routed_expert_up_proj.weight"].float()
        * spine_w[f"{moe_p}.routed_expert_norm.weight"].float().unsqueeze(0)
    )
    G_down_lat = (W_up_eff.T @ (G_down_next @ W_up_eff)) if G_down_next is not None else None
    W_gate = spine_w[f"{moe_p}.gate.weight"]
    e_bias = spine_w.get(f"{moe_p}.gate.e_score_correction_bias")
    scores_r = torch.sigmoid(F.linear(h_trail_flat.float(), W_gate.float()))
    sel_r = scores_r + e_bias.float().unsqueeze(0) if e_bias is not None else scores_r
    _, topk_idx = torch.topk(sel_r, k=min(cfg.num_experts_per_token, int(W_gate.shape[0])), dim=-1)

    blk_scores: Dict[int, np.ndarray] = {}
    for eid in target_eids:
        w1 = dequantize_mxfp4(expert_w[f"{exp_p}.{eid}.w1.weight_packed"].to(dev), expert_w[f"{exp_p}.{eid}.w1.weight_scale"].to(dev), out_dtype=h_trail_flat.dtype)
        w3 = dequantize_mxfp4(expert_w[f"{exp_p}.{eid}.w3.weight_packed"].to(dev), expert_w[f"{exp_p}.{eid}.w3.weight_scale"].to(dev), out_dtype=h_trail_flat.dtype)
        w2 = dequantize_mxfp4(expert_w[f"{exp_p}.{eid}.w2.weight_packed"].to(dev), expert_w[f"{exp_p}.{eid}.w2.weight_scale"].to(dev), out_dtype=h_trail_flat.dtype)
        I_exp = int(w1.shape[0])
        n_blk = I_exp // 32

        # Compute switch firing strictly on tokens routed to `eid` (or all tokens if sparse < 16)
        tok_pos = torch.nonzero((topk_idx == eid).any(dim=-1), as_tuple=False).squeeze(-1)
        z_use = z[tok_pos] if int(tok_pos.numel()) >= 16 else z
        act = situ_and_mul(F.linear(z_use, w1), F.linear(z_use, w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta).float()  # [M_t, I_exp]
        w2_f = w2.float()
        col_norm = w2_f.norm(dim=0)  # [I_exp]
        sw_mag = act.abs() * col_norm.unsqueeze(0)  # [M_t, I_exp]
        # Aggregate energy per 32-switch block [M_t, n_blk]
        blk_mag = sw_mag.view(-1, n_blk, 32).pow(2).sum(dim=-1).sqrt()
        blk_en = blk_mag.pow(2).mean(dim=0).cpu().numpy()

        # Downstream reuse of each 32-switch block's outgoing wires
        if G_down_lat is not None:
            w2_u = w2_f / col_norm.clamp_min(1e-18).unsqueeze(0)
            sw_reuse = (w2_u * (G_down_lat @ w2_u)).sum(dim=0).clamp_min(0.0).sqrt()
            blk_reuse = sw_reuse.view(n_blk, 32).mean(dim=-1).cpu().numpy()
        else:
            blk_reuse = np.zeros(n_blk, dtype=np.float32)

        # If computed on full z, also compute Natural-Trail OOC & rarity per block
        if int(tok_pos.numel()) < 16:
            st = compute_token_pinning_and_ooc_stats(blk_mag, tok_meta, dev)
            sc = (
                z_rank_1d(np.log(np.maximum(blk_en, 1e-12)))
                + z_rank_1d(blk_reuse)
                - z_rank_1d(st["tok_pinning_r2"])
                - z_rank_1d(st["tok_pinning_rarity"])
                - z_rank_1d(st["ooc_assoc_share"])
            ) / 5.0
        else:
            # Slice metadata arrays cleanly to tok_pos
            tp_np = tok_pos.cpu().numpy()
            rar = torch.from_numpy(tok_meta["tok_rarity_flat"][tp_np]).to(dev)
            ooc = torch.from_numpy((tok_meta["has_next_flat"] & tok_meta["is_ooc_next_flat"])[tp_np]).to(dev)
            inc = torch.from_numpy((tok_meta["has_next_flat"] & (~tok_meta["is_ooc_next_flat"]))[tp_np]).to(dev)
            b_sum = blk_mag.sum(dim=0).clamp_min(1e-18)
            b_rar = ((blk_mag * rar.unsqueeze(1)).sum(dim=0) / b_sum).cpu().numpy()
            b_ooc = (blk_mag[ooc].sum(dim=0) / (blk_mag[ooc].sum(dim=0) + blk_mag[inc].sum(dim=0)).clamp_min(1e-18)).cpu().numpy() if bool(ooc.any()) else np.zeros(n_blk)
            sc = (
                z_rank_1d(np.log(np.maximum(blk_en, 1e-12)))
                + z_rank_1d(blk_reuse)
                - z_rank_1d(b_rar)
                - z_rank_1d(b_ooc)
            ) / 4.0
        blk_scores[int(eid)] = sc.astype(np.float32)
        del w1, w2, w3, act
    return blk_scores


def run_smoke() -> Dict[str, Any]:
    """Local CPU smoke check verifying exact 93-layer parameter budgets & zero-text scoring."""
    b_full = compute_93layer_param_budget_B(1.0, 1.0, 1.0, 1.0)
    b_sub1 = compute_93layer_param_budget_B(0.20, 0.20, 0.015, 0.20)
    b_mid = compute_93layer_param_budget_B(0.35, 0.30, 0.015, 0.50)
    assert abs(b_full["total_B"] - 2779.47) < 1.0, f"Full budget mismatch: {b_full}"
    assert b_sub1["pct_of_2p78T"] < 1.0, f"Expected <1% budget: {b_sub1}"
    return {
        "status": "PASS",
        "budget_full": b_full,
        "budget_sub1pct_example": b_sub1,
        "budget_mid_example": b_mid,
    }


@torch.no_grad()
def run_uva_frontier_sweep(
    kimi_root: Path,
    atlas_npz: Path,
    trail_states_dir: Path,
    trails_raw_json: Path,
    out_json: Path,
    layers: Sequence[int],
    *,
    max_range_workers: int = 8,
) -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    dtype = safe_best_dtype(dev)
    cfg = KimiK31Config()
    at_f = np.load(atlas_npz)
    atlas = {k: at_f[k] for k in at_f.files}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(kimi_root / "meta"), trust_remote_code=True)

    # Reconstruct 4-ring suite token index (read-only Half B masks!)
    suite = build_four_ring_suite()
    ring_to_idx = {r: i for i, r in enumerate(RINGS)}
    offsets = [0]
    flat_ring: List[int] = []
    flat_half: List[int] = []
    flat_is_fin: List[bool] = []
    for item in suite:
        ids = tok.encode(item["prompt"], add_special_tokens=True)
        ri = ring_to_idx[item["ring"]]
        hi = 0 if item["half"] == "A" else 1
        for ti in range(len(ids)):
            flat_ring.append(ri)
            flat_half.append(hi)
            flat_is_fin.append(ti == len(ids) - 1)
        offsets.append(len(flat_ring))
    offsets_np = np.asarray(offsets, dtype=np.int64)
    fr_t = torch.tensor(flat_ring, dtype=torch.int32, device=dev)
    fh_t = torch.tensor(flat_half, dtype=torch.int32, device=dev)
    ff_t = torch.tensor(flat_is_fin, dtype=torch.bool, device=dev)

    # Strictly read-only Half B masks: Core Intelligence = R1A + R1B + R2; Knowledge = R3 + R4
    m_b_reas_all = (fh_t == 1) & ((fr_t == 0) | (fr_t == 1) | (fr_t == 2))
    m_b_reas_fin = m_b_reas_all & ff_t
    m_b_know_fin = (fh_t == 1) & ((fr_t == 3) | (fr_t == 4)) & ff_t

    # Build Natural-Trail metadata for inside-expert zero-text switch scoring (auto-match trail_states batch size!)
    sample_tr_in = torch.load(trail_states_dir / f"layer_{layers[0]:03d}_trail_in.pt", map_location="cpu", weights_only=True)
    B_tr_saved, T_tr_saved, _ = sample_tr_in["h_attn_in"].shape
    del sample_tr_in
    raw = json.loads(trails_raw_json.read_text(encoding="utf-8"))
    n_tr_each = int(B_tr_saved) // 2
    sel_tr = [t for t in raw["trails"] if t["mode"] == "root_attractor"][:n_tr_each] + [t for t in raw["trails"] if t["mode"] == "dict_uniform"][:n_tr_each]
    pad_id = int(getattr(tok, "eos_token_id", 0) or 0)
    tr_rows = []
    for t in sel_tr:
        ids = tok.encode(t["full_text"], add_special_tokens=False)[:T_tr_saved]
        tr_rows.append(ids + [pad_id] * (T_tr_saved - len(ids)))
    tok_meta_tr = build_trail_token_metadata(torch.tensor(tr_rows, dtype=torch.long), tokenizer=tok)

    from fast_expert_stream import StreamingKimiExpertLoader
    streamer = StreamingKimiExpertLoader(kimi_root, max_range_workers=max_range_workers, hf_chunk_size=64)

    per_layer_results: Dict[str, Any] = {}
    for l_idx in layers:
        tl0 = time.perf_counter()
        print(f"\n[phase2] === Sweeping Layer {l_idx} (Zero-Text Network-Lens Frontier) ===", flush=True)
        scores = compute_zero_text_keep_scores(atlas, l_idx)
        from run_phase3_carve_and_signoff import _load_or_stream_spine
        spine_cpu = _load_or_stream_spine(kimi_root, l_idx, max_range_workers=max_range_workers)
        spine_dev = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in spine_cpu.items()}
        G_down_next = (
            build_next_layer_read_gram(_load_or_stream_spine(kimi_root, l_idx + 1, max_range_workers=max_range_workers), l_idx + 1, cfg, dev)
            if l_idx + 1 < cfg.num_hidden_layers
            else None
        )

        # Load cached untouched 2.78T 4-ring replay inputs + Zero-Text Natural-Trail DC states
        rp = torch.load(kimi_root / "stage2_anatomy" / "replay_inputs" / f"layer_{l_idx:03d}_inputs.pt", map_location="cpu", weights_only=True)
        h_a_rp = rp["h_attn_in"].to(device=dev, dtype=dtype)
        h_m_rp = rp["h_mlp_in"].to(device=dev, dtype=dtype)
        tr_in = torch.load(trail_states_dir / f"layer_{l_idx:03d}_trail_in.pt", map_location="cpu", weights_only=True)
        h_a_tr = tr_in["h_attn_in"].to(device=dev, dtype=dtype)  # [B_tr, T_tr, H]
        h_m_tr = tr_in["h_mlp_in"].to(device=dev, dtype=dtype).reshape(-1, cfg.hidden_size)
        B_tr, T_tr, _ = h_a_tr.shape
        tr_offsets = np.arange(0, (B_tr + 1) * T_tr, T_tr, dtype=np.int64)
        h_a_tr_flat = h_a_tr.reshape(-1, cfg.hidden_size)

        # ---- 1. Attention Head Frontier (KDA OR Gated DSA — zero free passes!) ----
        base_attn_rp = _run_attn_packed(h_a_rp, spine_dev, l_idx, cfg, offsets_np, use_fla=True)
        base_attn_tr = _run_attn_packed(h_a_tr_flat, spine_dev, l_idx, cfg, tr_offsets, use_fla=True)
        base_attn_tr_mean = base_attn_tr.float().mean(dim=0)

        h_order = np.argsort(-scores["head_keep"], kind="mergesort").tolist()
        head_curve: List[Dict[str, Any]] = []
        for h_frac in (1.0, 0.75, 0.50, 0.35, 0.25, 0.15):
            k_h = max(1, int(round(h_frac * len(h_order))))
            keep_pure = sorted(h_order[:k_h])
            keep_ctrl = sorted(h_order[-k_h:])
            row_h: Dict[str, Any] = {"keep_frac": h_frac, "k_kept": k_h}
            for tag, kh in (("pure", keep_pure), ("ctrl", keep_ctrl)):
                sp_cut, _ = slice_attention_heads_physical(spine_cpu, l_idx, kh, cfg)
                sp_cut_d = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp_cut.items()}
                # Zero-text DC calibration strictly from Natural Trails!
                tr_out_c = _run_attn_packed(h_a_tr_flat, sp_cut_d, l_idx, cfg, tr_offsets, use_fla=True)
                dc_b = (base_attn_tr_mean - tr_out_c.float().mean(dim=0)).to(dtype)
                rp_out_c = _run_attn_packed(h_a_rp, sp_cut_d, l_idx, cfg, offsets_np, use_fla=True) + dc_b.unsqueeze(0)
                row_h[f"{tag}_reas_all_cos"] = _cos_sim_mean(rp_out_c, base_attn_rp, m_b_reas_all)
                row_h[f"{tag}_reas_fin_cos"] = _cos_sim_mean(rp_out_c, base_attn_rp, m_b_reas_fin)
                row_h[f"{tag}_know_fin_cos"] = _cos_sim_mean(rp_out_c, base_attn_rp, m_b_know_fin)
                del sp_cut, sp_cut_d, tr_out_c, rp_out_c
            head_curve.append(row_h)
            print(
                f"  [L{l_idx:02d} Heads {int(h_frac*100):3d}% ({k_h:2d}/96)] "
                f"pure_reas={row_h['pure_reas_fin_cos']:.4f} vs ctrl={row_h['ctrl_reas_fin_cos']:.4f} | "
                f"pure_know={row_h['pure_know_fin_cos']:.4f}",
                flush=True,
            )

        # ---- 2. Always-On Shared Switch Frontier ----
        base_sh_rp = _run_shared_mlp(h_m_rp, spine_dev, l_idx, cfg)
        base_sh_tr_mean = _run_shared_mlp(h_m_tr, spine_dev, l_idx, cfg).float().mean(dim=0)
        sh_order = np.argsort(-scores["shared_keep"], kind="mergesort").tolist()
        shared_curve: List[Dict[str, Any]] = []
        for s_frac in (1.0, 0.50, 0.30, 0.20, 0.10, 0.05):
            k_s = max(1, int(round(s_frac * len(sh_order))))
            keep_pure = sorted(sh_order[:k_s])
            keep_ctrl = sorted(sh_order[-k_s:])
            row_s: Dict[str, Any] = {"keep_frac": s_frac, "k_kept": k_s}
            for tag, ks in (("pure", keep_pure), ("ctrl", keep_ctrl)):
                sp_cut, _ = slice_shared_or_dense_switches_physical(spine_cpu, l_idx, ks, True)
                sp_cut_d = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp_cut.items()}
                dc_b = (base_sh_tr_mean - _run_shared_mlp(h_m_tr, sp_cut_d, l_idx, cfg).float().mean(dim=0)).to(dtype)
                rp_out_c = _run_shared_mlp(h_m_rp, sp_cut_d, l_idx, cfg) + dc_b.unsqueeze(0)
                row_s[f"{tag}_reas_all_cos"] = _cos_sim_mean(rp_out_c, base_sh_rp, m_b_reas_all)
                row_s[f"{tag}_reas_fin_cos"] = _cos_sim_mean(rp_out_c, base_sh_rp, m_b_reas_fin)
                row_s[f"{tag}_know_fin_cos"] = _cos_sim_mean(rp_out_c, base_sh_rp, m_b_know_fin)
                del sp_cut, sp_cut_d, rp_out_c
            shared_curve.append(row_s)
            print(
                f"  [L{l_idx:02d} Shared {int(s_frac*100):3d}% ({k_s:4d}/6144)] "
                f"pure_reas={row_s['pure_reas_fin_cos']:.4f} vs ctrl={row_s['ctrl_reas_fin_cos']:.4f} | "
                f"pure_know={row_s['pure_know_fin_cos']:.4f}",
                flush=True,
            )

        # ---- 3. Routed Expert Frontier (Pull-Only-Active via Byte-Range!) + Micro Switch Zoom ----
        # First determine exact untouched active experts on Half-B replay + top-96 pure & bottom-96 ctrl!
        moe_p = f"language_model.model.layers.{l_idx}.block_sparse_moe"
        W_gate = spine_dev[f"{moe_p}.gate.weight"]
        e_bias = spine_dev.get(f"{moe_p}.gate.e_score_correction_bias")
        # Evaluate routed baseline on final tokens of Half B (fast: ~144 tokens -> only ~150 experts needed!)
        fin_b_idx = torch.nonzero((fh_t == 1) & ff_t, as_tuple=False).squeeze(-1)
        h_m_fin = h_m_rp[fin_b_idx]  # [144, H]
        m_fin_reas = (fr_t[fin_b_idx] == 0) | (fr_t[fin_b_idx] == 1) | (fr_t[fin_b_idx] == 2)
        m_fin_know = (fr_t[fin_b_idx] == 3) | (fr_t[fin_b_idx] == 4)

        sc_fin = torch.sigmoid(F.linear(h_m_fin.float(), W_gate.float()))
        sel_fin = sc_fin + e_bias.float().unsqueeze(0) if e_bias is not None else sc_fin
        _, topk_base = torch.topk(sel_fin, k=16, dim=-1)
        ex_order = np.argsort(-scores["expert_keep"], kind="mergesort").tolist()

        # Stream ONLY the union of untouched fin_b experts + top-96 pure + bottom-96 ctrl via local mmap + keep-alive!
        need_eids = sorted(set(topk_base.reshape(-1).cpu().tolist()) | set(ex_order[:96]) | set(ex_order[-96:]))
        exp_bank = streamer.load_experts_dict(l_idx, need_eids)

        base_rt_fin = _run_routed_moe_flat(h_m_fin, spine_dev, exp_bank, l_idx, cfg, effective_top_k=16)
        base_mlp_fin = base_sh_rp[fin_b_idx] + base_rt_fin

        expert_curve: List[Dict[str, Any]] = []
        for k_e, k_top in ((96, 16), (48, 16), (32, 16), (24, 12), (16, 8), (12, 6), (8, 4), (4, 4), (0, 0)):
            row_e: Dict[str, Any] = {"k_experts_kept": k_e, "keep_frac": round(k_e / 896.0, 5), "effective_top_k": k_top}
            if k_e == 0:
                rp_mlp = base_sh_rp[fin_b_idx]
                row_e["pure_mlp_reas_fin_cos"] = _cos_sim_mean(rp_mlp, base_mlp_fin, m_fin_reas)
                row_e["pure_mlp_know_fin_cos"] = _cos_sim_mean(rp_mlp, base_mlp_fin, m_fin_know)
                expert_curve.append(row_e)
                continue
            for tag, ke_list in (("pure", sorted(ex_order[:k_e])), ("ctrl", sorted(ex_order[-k_e:]))):
                sp_c, ex_c, _ = slice_routed_experts_physical(spine_cpu, exp_bank, l_idx, ke_list)
                sp_cd = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp_c.items()}
                rt_c = _run_routed_moe_flat(h_m_fin, sp_cd, ex_c, l_idx, cfg, effective_top_k=k_top)
                mlp_c = base_sh_rp[fin_b_idx] + rt_c
                row_e[f"{tag}_rt_reas_fin_cos"] = _cos_sim_mean(rt_c, base_rt_fin, m_fin_reas)
                row_e[f"{tag}_mlp_reas_fin_cos"] = _cos_sim_mean(mlp_c, base_mlp_fin, m_fin_reas)
                row_e[f"{tag}_mlp_know_fin_cos"] = _cos_sim_mean(mlp_c, base_mlp_fin, m_fin_know)
                del sp_c, sp_cd, ex_c, rt_c, mlp_c
            expert_curve.append(row_e)
            print(
                f"  [L{l_idx:02d} Experts {k_e:2d}/896 ({100*k_e/896:4.2f}%, topk={k_top:2d})] "
                f"pure_mlp_reas={row_e['pure_mlp_reas_fin_cos']:.4f} vs ctrl={row_e['ctrl_mlp_reas_fin_cos']:.4f} | "
                f"pure_know={row_e['pure_mlp_know_fin_cos']:.4f}",
                flush=True,
            )

        # ---- 4. Micro-Zoom Inside Top-24 Surviving Experts (INDIVIDUAL Switches, Unblurred by 32-Block Storage!) ----
        top24_eids = sorted(ex_order[:24])
        sp_24, ex_24, _ = slice_routed_experts_physical(spine_cpu, exp_bank, l_idx, top24_eids)
        sp_24d = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp_24.items()}
        base_rt_24 = _run_routed_moe_flat(h_m_fin, sp_24d, ex_24, l_idx, cfg, effective_top_k=12)

        # Score all 3,072 individual switches inside each top-24 expert strictly on Zero-Text Natural Trails!
        z_tr_24 = F.linear(h_m_tr, sp_24d[f"{moe_p}.routed_expert_down_proj.weight"])
        W_up_eff24 = (
            sp_24d[f"{moe_p}.routed_expert_up_proj.weight"].float()
            * sp_24d[f"{moe_p}.routed_expert_norm.weight"].float().unsqueeze(0)
        )
        G_down_lat24 = (W_up_eff24.T @ (G_down_next @ W_up_eff24)) if G_down_next is not None else None
        indiv_scores: Dict[int, np.ndarray] = {}
        exp_p24 = f"{moe_p}.experts"
        for ei in range(len(top24_eids)):
            w1 = dequantize_mxfp4(ex_24[f"{exp_p24}.{ei}.w1.weight_packed"].to(dev), ex_24[f"{exp_p24}.{ei}.w1.weight_scale"].to(dev), out_dtype=dtype)
            w3 = dequantize_mxfp4(ex_24[f"{exp_p24}.{ei}.w3.weight_packed"].to(dev), ex_24[f"{exp_p24}.{ei}.w3.weight_scale"].to(dev), out_dtype=dtype)
            w2 = dequantize_mxfp4(ex_24[f"{exp_p24}.{ei}.w2.weight_packed"].to(dev), ex_24[f"{exp_p24}.{ei}.w2.weight_scale"].to(dev), out_dtype=dtype)
            act_t = situ_and_mul(F.linear(z_tr_24, w1), F.linear(z_tr_24, w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta).float()
            w2_f = w2.float()
            cn = w2_f.norm(dim=0)
            sw_en = (act_t.pow(2).mean(dim=0) * cn.pow(2)).cpu().numpy()
            if G_down_lat24 is not None:
                w2_u = w2_f / cn.clamp_min(1e-18).unsqueeze(0)
                sw_reuse = (w2_u * (G_down_lat24 @ w2_u)).sum(dim=0).clamp_min(0.0).sqrt().cpu().numpy()
                sc_i = 0.65 * z_rank_1d(np.log(np.maximum(sw_en, 1e-12))) + 0.35 * z_rank_1d(sw_reuse)
            else:
                sc_i = z_rank_1d(np.log(np.maximum(sw_en, 1e-12)))
            indiv_scores[ei] = sc_i.astype(np.float32)
            del w1, w2, w3, act_t, w2_f

        micro_curve: List[Dict[str, Any]] = []
        for sw_frac in (1.0, 0.50, 0.25, 0.125):
            k_sw = max(32, int(round(sw_frac * cfg.moe_intermediate_size)))
            keep_pure_i = {e: sorted(np.argsort(-indiv_scores[e], kind="mergesort")[:k_sw].tolist()) for e in range(len(top24_eids))}
            keep_ctrl_i = {e: sorted(np.argsort(indiv_scores[e], kind="mergesort")[:k_sw].tolist()) for e in range(len(top24_eids))}
            row_m: Dict[str, Any] = {"inside_sw_frac": sw_frac, "switches_per_expert": k_sw, "mode": "individual_switch"}
            for tag, ki in (("pure", keep_pure_i), ("ctrl", keep_ctrl_i)):
                rt_m = _run_routed_moe_flat(h_m_fin, sp_24d, ex_24, l_idx, cfg, effective_top_k=12, keep_switch_indices=ki)
                mlp_m = base_sh_rp[fin_b_idx] + rt_m
                row_m[f"{tag}_vs_top24_reas_cos"] = _cos_sim_mean(rt_m, base_rt_24, m_fin_reas)
                row_m[f"{tag}_vs_full_mlp_reas_cos"] = _cos_sim_mean(mlp_m, base_mlp_fin, m_fin_reas)
                row_m[f"{tag}_vs_full_mlp_know_cos"] = _cos_sim_mean(mlp_m, base_mlp_fin, m_fin_know)
            micro_curve.append(row_m)
            print(
                f"  [L{l_idx:02d} Micro-Zoom Indiv Inside Top-24 ({k_sw:4d}/3072 sw)] "
                f"pure_vs_top24={row_m['pure_vs_top24_reas_cos']:.4f} vs ctrl={row_m['ctrl_vs_top24_reas_cos']:.4f}",
                flush=True,
            )

        per_layer_results[str(l_idx)] = {
            "layer_idx": int(l_idx),
            "is_dsa": bool(cfg.is_dsa_layer(l_idx)),
            "n_fetched_experts": len(need_eids),
            "head_curve": head_curve,
            "shared_curve": shared_curve,
            "expert_curve": expert_curve,
            "micro_zoom_top24_curve": micro_curve,
            "elapsed_s": round(time.perf_counter() - tl0, 2),
        }
        del spine_cpu, spine_dev, exp_bank, sp_24, sp_24d, ex_24, G_down_next, rp, tr_in
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out = {
        "status": "OK",
        "layers_swept": list(layers),
        "zero_text_ranking": True,
        "zero_text_dc_calibration": True,
        "read_only_half_b_eval": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_layer": per_layer_results,
    }
    atomic_json_save(out, out_json)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--atlas_npz", type=str, default="/tmp/gpu_scratch/kimi_tree_core/phase1_macro_tree/macro_tree_atlas.npz")
    ap.add_argument("--trail_states_dir", type=str, default="/tmp/gpu_scratch/kimi_tree_core/phase1_macro_tree/trail_states")
    ap.add_argument("--trails_raw_json", type=str, default="natural_trails_raw.json")
    ap.add_argument("--out_json", type=str, default="/tmp/gpu_scratch/kimi_tree_core/phase2_true_size_sweep.json")
    ap.add_argument("--layers", type=str, default="4,12,28,44,60,76,92")
    ap.add_argument("--max_range_workers", type=int, default=8)
    args = ap.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(), indent=2))
        return

    layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    res = run_uva_frontier_sweep(
        Path(args.kimi_root),
        Path(args.atlas_npz),
        Path(args.trail_states_dir),
        Path(args.trails_raw_json),
        Path(args.out_json),
        layer_list,
        max_range_workers=args.max_range_workers,
    )
    print(json.dumps({"status": res["status"], "elapsed_s": res["elapsed_s"], "layers": res["layers_swept"]}, indent=2))


if __name__ == "__main__":
    main()
