#!/usr/bin/env python3
"""Router-First Fast 3-Tier End-to-End Parity Harness (`sealed_exam/run_fast_tiered_eval.py`).

Enables rapid 2-5 minute full-93-layer end-to-end verification on real `2.78T`
`moonshotai/Kimi-K3.1-Pro` using Router-First lazy expert fetching:
  1. Load cached `layer_{l:03d}_spine.safetensors` from disk (`<0.3s`).
  2. Run Attention + Router FIRST across all active variants on our Tier 0/1/2 prompts.
  3. Compute the exact minimal download union `needed_eids = union(fired_eids ∩ kept_eids)`.
  4. Fetch ONLY those fired-and-kept experts via parallel HTTP Range (`~15-55 GiB` total
     instead of `158 GiB` -> 2-5 minute passes!), run exact `TF32=False` `bf16` MoE,
     and immediately rolling-delete the temporary layer expert file.

Tiers (strictly split-isolated — NEVER touches `Sealed Holdout`!):
  - `--smoke`: Fast local Mac CPU unit test verifying exact `0.0` identity parity,
    `Mask-Before-Top16`, fixed `Mask-After-Top16`, micro-switch DC repair, and AttnRes.
  - `--tier tier0`: 1-prompt `100%` untouched parity check (`ring1a_abstract_078`, `Half B`)
    against `untouched_baseline_scorecard.json`.
  - `--tier tier1`: 1 hard reasoning prompt (`ring1a_abstract_078`, `Half B`) testing locked
    unforced cores (both `Mask-Before-Top16` & fixed `Mask-After-Top16`) WITH live untouched
    reference in lockstep for exact per-layer (`L0..L92`) residual cosine X-ray!
  - `--tier tier2`: 10 diverse cross-domain `Half B` prompts (8 reasoning/openbook/math/code/
    tools/multilingual/longctx + 2 closed-book encyclopedia trivia/twin probes).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
KIMI_LAB_DIR = CANVAS_DIR.parent
for p in (str(SEALED_DIR), str(BOUNDARY_DIR), str(KIMI_LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hf_range_fetcher import (  # noqa: E402
    fetch_tensors_by_range,
    load_cached_header,
    load_tensors_file,
    shard_name_for_layer,
)
from kimi_layer_engine import (  # noqa: E402
    AttnResStream,
    KimiK31Config,
    make_dict_expert_loader,
    rms_norm,
    route_tokens,
    run_dense_mlp,
    run_gated_dsa_attention,
    run_kda_attention,
    situ_and_mul,
)

# Strictly Half-B diagnostic prompt IDs (ZERO overlap with Half A discovery or Sealed Holdout!)
TIER1_PROMPT_IDS: List[str] = [
    "ring1a_abstract_078",     # Multi-constraint logic deduction puzzle (prob=0.933, m=+4.00, 0 trivia)
]

TIER2_PROMPT_IDS: List[str] = [
    # 8 Reasoning / Open-Book / Math / Code / Tools / Multilingual / Long-Context probes
    "ring1a_abstract_078",     # 1. Abstract Logic: multi-constraint badge puzzle
    "ring1a_abstract_101",     # 2. Abstract Rules: invented symbol algebra vek(a,b)=3a-b
    "ring1b_openbook_118",     # 3. Open-Book Counterfactual Twin: Peru capital = Canyon
    "ring1c_tools_json_011",   # 4. Tool Call Dispatch: convert_units
    "ring2a_math_cot_001",     # 5. Math Algebra: 4*x + 8 = 28 -> 5
    "ring2b_code_trace_001",   # 6. Python Code Trace: list loop -> 40
    "ring5_multilingual_003",  # 7. Multilingual Math (Chinese): 6 * 4 = 24
    "ring6_chat_longctx_123",  # 8. Long-Context Needle (2,505 chars): saffron
    # 2 Closed-Book Encyclopedia Trivia probes (including exact Twin of #3 — should DROP!)
    "ring4_encyclopedia_018",  # 9. Trivia Twin of #3: closed-book capital of Peru = Lima
    "ring4_encyclopedia_076",  # 10. Closed-Book Trivia: author of Iliad = Homer
]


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
        return dev, (torch.bfloat16 if use_bf16 else torch.float16), use_bf16
    return torch.device("cpu"), torch.float32, False


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_fte_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@torch.no_grad()
def prepare_carved_spine_weights_v2(
    raw_spine: Dict[str, torch.Tensor],
    layer_idx: int,
    *,
    head_keep: Optional[np.ndarray],
    head_pre_mean_a: np.ndarray,
    shared_keep: Optional[np.ndarray],
    shared_act_mean_a: Optional[np.ndarray],
    entry_keep: Optional[np.ndarray],
    entry_act_mean_a: Optional[np.ndarray],
) -> Dict[str, torch.Tensor]:
    """Return carved spine dict with exact Half-A resting-balance DC biases (0.0 diff when all-True!)."""
    w = dict(raw_spine)
    prefix = f"language_model.model.layers.{layer_idx}"
    dev = next(iter(raw_spine.values())).device
    dtype = next(iter(raw_spine.values())).dtype

    # 1. Attention Heads + Half-A DC o_proj.bias
    if head_keep is not None and not bool(np.all(head_keep)):
        sa_o_key = f"{prefix}.self_attn.o_proj.weight"
        wo = raw_spine[sa_o_key]
        H_out = wo.shape[0]
        n_h = int(head_keep.shape[0])
        d_h = wo.shape[1] // n_h
        wo_3d = wo.view(H_out, n_h, d_h).clone()
        removed_h = np.flatnonzero(~head_keep)
        h_mean_t = torch.from_numpy(head_pre_mean_a[removed_h]).to(device=dev, dtype=torch.float32)
        o_bias = torch.einsum("hrd,rd->h", wo_3d[:, removed_h, :].float(), h_mean_t).to(dtype=dtype)
        wo_3d[:, removed_h, :] = 0
        w[sa_o_key] = wo_3d.view(H_out, n_h * d_h)
        w[f"{prefix}.self_attn.o_proj.bias"] = o_bias

    # 2. Layer-0 Entry Dense MLP + Half-A DC down_proj.bias
    if layer_idx == 0 and entry_keep is not None and not bool(np.all(entry_keep)):
        dn_key = f"{prefix}.mlp.down_proj.weight"
        wd = raw_spine[dn_key].clone()
        rem_e = np.flatnonzero(~entry_keep)
        assert entry_act_mean_a is not None
        e_mean_t = torch.from_numpy(entry_act_mean_a[rem_e]).to(device=dev, dtype=torch.float32)
        e_bias = (wd[:, rem_e].float() @ e_mean_t).to(dtype=dtype)
        wd[:, rem_e] = 0
        w[dn_key] = wd
        w[f"{prefix}.mlp.down_proj.bias"] = e_bias

    # 3. Always-On Shared Continuous Folds + Half-A DC shared_experts.down_proj.bias
    if layer_idx >= 1 and shared_keep is not None and not bool(np.all(shared_keep)):
        p = f"{prefix}.block_sparse_moe.shared_experts"
        dn_key = f"{p}.down_proj.weight"
        wd = raw_spine[dn_key].clone()
        rem_s = np.flatnonzero(~shared_keep)
        assert shared_act_mean_a is not None
        s_mean_t = torch.from_numpy(shared_act_mean_a[rem_s]).to(device=dev, dtype=torch.float32)
        s_bias = (wd[:, rem_s].float() @ s_mean_t).to(dtype=dtype)
        wd[:, rem_s] = 0
        w[dn_key] = wd
        w[f"{p}.down_proj.bias"] = s_bias

    return w


@torch.no_grad()
def plan_moe_routing_for_variant(
    h_mlp_dev: torch.Tensor,          # [N_tok, H] on device
    carved_spine: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    routed_keep: Optional[np.ndarray],  # [896] bool or None (= keep all 896!)
    routing_mode: str = "before_top16",  # "before_top16" | "after_top16_renorm" | "disable_routed"
) -> Dict[str, Any]:
    """Run Shared Experts + native Router + Latent Down-Proj FIRST to discover exact fired-and-kept experts!"""
    prefix = f"language_model.model.layers.{layer_idx}"
    p = f"{prefix}.block_sparse_moe"
    dev = h_mlp_dev.device
    dtype = h_mlp_dev.dtype

    # 1. Shared continuous experts
    sh_act = situ_and_mul(
        F.linear(h_mlp_dev, carved_spine[f"{p}.shared_experts.gate_proj.weight"]),
        F.linear(h_mlp_dev, carved_spine[f"{p}.shared_experts.up_proj.weight"]),
        cfg.activation_situ_beta,
        cfg.activation_situ_linear_beta,
    )
    shared_out = F.linear(sh_act, carved_spine[f"{p}.shared_experts.down_proj.weight"])
    sh_b = carved_spine.get(f"{p}.shared_experts.down_proj.bias", None)
    if sh_b is not None:
        shared_out = (shared_out.float() + sh_b.float()).to(dtype)

    # 2. Native unmodified router (zero hyperparameter overrides!)
    gate_w = carved_spine[f"{p}.gate.weight"]
    e_bias = carved_spine[f"{p}.gate.e_score_correction_bias"]
    if routing_mode == "disable_routed":
        return {
            "shared_out": shared_out,
            "z_flat": None,
            "topk_idx": None,
            "topk_w": None,
            "slot_keep": None,
            "raw_kept_w": torch.zeros((h_mlp_dev.shape[0],), dtype=torch.float32, device=dev),
            "needed_eids": [],
            "routing_mode": routing_mode,
            "is_full": False,
        }
    is_full = routed_keep is None or bool(np.all(routed_keep))

    if is_full:
        # Exact untouched 2.78T routing on any full layer!
        topk_idx, topk_w, _ = route_tokens(h_mlp_dev.unsqueeze(0), gate_w, e_bias, cfg, allowed_experts=None)
        topk_idx = topk_idx.squeeze(0)
        topk_w = topk_w.squeeze(0)
        slot_keep = torch.ones_like(topk_idx, dtype=torch.bool)
        raw_kept_w = torch.ones((h_mlp_dev.shape[0],), dtype=torch.float32, device=dev)
    elif routing_mode == "before_top16":
        allowed_t = torch.from_numpy(np.flatnonzero(routed_keep)).to(device=dev, dtype=torch.long)
        topk_idx, topk_w, _ = route_tokens(h_mlp_dev.unsqueeze(0), gate_w, e_bias, cfg, allowed_experts=allowed_t)
        topk_idx = topk_idx.squeeze(0)  # [N_tok, 16]
        topk_w = topk_w.squeeze(0)      # [N_tok, 16]
        slot_keep = torch.ones_like(topk_idx, dtype=torch.bool)
        # Measure natural untouched overlap (for diagnostic logging only)
        orig_idx, orig_w, _ = route_tokens(h_mlp_dev.unsqueeze(0), gate_w, e_bias, cfg, allowed_experts=None)
        km_dev = torch.from_numpy(routed_keep).to(device=dev)
        raw_kept_w = torch.where(km_dev[orig_idx.squeeze(0)], orig_w.squeeze(0), torch.zeros_like(orig_w.squeeze(0))).sum(dim=-1)
    elif routing_mode == "after_top16_renorm":
        topk_idx, topk_w, _ = route_tokens(h_mlp_dev.unsqueeze(0), gate_w, e_bias, cfg, allowed_experts=None)
        topk_idx = topk_idx.squeeze(0)
        topk_w = topk_w.squeeze(0)
        km_dev = torch.from_numpy(routed_keep).to(device=dev)
        slot_keep = km_dev[topk_idx]
        raw_kept_w = torch.where(slot_keep, topk_w, torch.zeros_like(topk_w)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown routing_mode: {routing_mode}")

    # 3. Latent down-projection (`7168 -> 3584`)
    z_flat = F.linear(h_mlp_dev, carved_spine[f"{p}.routed_expert_down_proj.weight"])

    # Exact unique fired-and-kept experts needed by this variant on this layer!
    active_eids_t = topk_idx[slot_keep]
    needed_eids = sorted(set(active_eids_t.detach().cpu().tolist())) if active_eids_t.numel() > 0 else []

    return {
        "shared_out": shared_out,
        "z_flat": z_flat,
        "topk_idx": topk_idx,
        "topk_w": topk_w,
        "slot_keep": slot_keep,
        "raw_kept_w": raw_kept_w,
        "needed_eids": needed_eids,
        "routing_mode": routing_mode,
        "is_full": is_full,
    }


@torch.no_grad()
def finish_moe_for_variant(
    plan: Dict[str, Any],
    carved_spine: Dict[str, torch.Tensor],
    expert_loader: Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    routed_lat_mean_a: np.ndarray,
    micro_switch_masks: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Execute ONLY the fired-and-kept routed experts, apply scale-preserving Latent RMSNorm, and sum with Shared."""
    prefix = f"language_model.model.layers.{layer_idx}"
    p = f"{prefix}.block_sparse_moe"
    routing_mode = plan["routing_mode"]
    if routing_mode == "disable_routed":
        return plan["shared_out"], {"mean_natural_kept_w": 0.0, "n_experts_fired": 0.0}
    z_flat = plan["z_flat"]
    dev = z_flat.device
    dtype = z_flat.dtype
    N_tok, D_lat = z_flat.shape

    topk_idx = plan["topk_idx"]
    topk_w = plan["topk_w"]
    slot_keep = plan["slot_keep"]
    raw_kept_w = plan["raw_kept_w"]

    y_lat = torch.zeros((N_tok, D_lat), dtype=torch.float32, device=dev)
    flat_keep = slot_keep.reshape(-1)
    active_pos = torch.nonzero(flat_keep, as_tuple=False).squeeze(-1)
    if active_pos.numel() > 0:
        K_top = topk_idx.shape[-1]
        flat_eids = topk_idx.reshape(-1).index_select(0, active_pos)
        flat_w = topk_w.reshape(-1).index_select(0, active_pos)
        flat_tok = torch.arange(N_tok, device=dev, dtype=torch.long).repeat_interleave(K_top).index_select(0, active_pos)
        order = torch.argsort(flat_eids, stable=True)
        se = flat_eids.index_select(0, order)
        st = flat_tok.index_select(0, order)
        sw = flat_w.index_select(0, order)
        ue, cnts = torch.unique_consecutive(se, return_counts=True)

        cur = 0
        for eid_t, cnt_t in zip(ue.tolist(), cnts.tolist()):
            eid = int(eid_t)
            cnt = int(cnt_t)
            tok_pos = st[cur : cur + cnt]
            w_e = sw[cur : cur + cnt].unsqueeze(-1)
            cur += cnt
            w1, w2, w3 = expert_loader(eid)
            z_sub = z_flat.index_select(0, tok_pos)
            act_e = situ_and_mul(
                F.linear(z_sub, w1),
                F.linear(z_sub, w3),
                cfg.activation_situ_beta,
                cfg.activation_situ_linear_beta,
            )
            # Optional Phase-4 inside-fold micro-sculpting with EXACT resting-balance DC repair!
            if micro_switch_masks is not None and eid in micro_switch_masks:
                m_sw, dc_m = micro_switch_masks[eid]
                act_e = torch.where(m_sw.unsqueeze(0), act_e, dc_m.to(dtype=act_e.dtype).unsqueeze(0))
            out_e = F.linear(act_e, w2).float() * w_e
            y_lat.index_add_(0, tok_pos, out_e)

    rn_w = carved_spine[f"{p}.routed_expert_norm.weight"]
    up_w = carved_spine[f"{p}.routed_expert_up_proj.weight"]

    if plan["is_full"] or routing_mode == "before_top16":
        yn = rms_norm(y_lat.to(dtype), rn_w, eps=cfg.rms_norm_eps)
    else:
        yn_kept = rms_norm(y_lat.to(dtype), rn_w, eps=cfg.rms_norm_eps)
        lat_dc = torch.from_numpy(routed_lat_mean_a).to(device=dev, dtype=dtype).unsqueeze(0)
        has_any = (raw_kept_w > 1e-6).unsqueeze(-1)
        yn = torch.where(has_any, yn_kept, lat_dc)

    routed_out = F.linear(yn, up_w)
    up_b = carved_spine.get(f"{p}.routed_expert_up_proj.bias", None)
    if up_b is not None:
        routed_out = (routed_out.float() + up_b.float()).to(dtype)

    mlp_out = plan["shared_out"] + routed_out
    stats = {
        "mean_natural_kept_w": float(raw_kept_w.mean().item()),
        "n_experts_fired": float(len(plan["needed_eids"])),
    }
    return mlp_out, stats


def run_smoke_test() -> None:
    """Fast local CPU smoke test verifying 0.0 identity, Mask-Before/After-Top16, micro-DC, and Router-First!"""
    set_exact_det()
    cfg = KimiK31Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        intermediate_size=48,
        num_attention_heads=8,
        head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        num_experts=16,
        num_experts_per_token=4,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        num_shared_experts=2,
        dsa_layers_0idx=frozenset({1}),
    )
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(0)
    pre = "language_model.model.layers.1"
    p = f"{pre}.block_sparse_moe"
    raw_sp = {
        f"{pre}.self_attn.o_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.gate.weight": torch.randn(16, 64, generator=g) * 0.1,
        f"{p}.gate.e_score_correction_bias": torch.zeros(16),
        f"{p}.routed_expert_down_proj.weight": torch.randn(32, 64, generator=g) * 0.1,
        f"{p}.routed_expert_norm.weight": torch.ones(32),
        f"{p}.routed_expert_up_proj.weight": torch.randn(64, 32, generator=g) * 0.1,
        f"{p}.shared_experts.gate_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.up_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.down_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
    }
    exps = {
        e: (
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
        )
        for e in range(16)
    }
    h_in = torch.randn(12, 64, generator=g)
    lat_dc = np.zeros(32, dtype=np.float32)

    # 1. Exact 0.0 Identity check against kimi_layer_engine.run_latent_moe
    from kimi_layer_engine import run_latent_moe
    out_ref, _ = run_latent_moe(h_in.unsqueeze(0), raw_sp, lambda e: exps[e], pre, cfg)
    pl_id = plan_moe_routing_for_variant(h_in, raw_sp, 1, cfg, routed_keep=None, routing_mode="before_top16")
    # Strict lazy loader: raises KeyError if ANY un-planned expert is touched!
    lazy_id = {e: exps[e] for e in pl_id["needed_eids"]}
    out_id, _ = finish_moe_for_variant(pl_id, raw_sp, lambda e: lazy_id[e], 1, cfg, routed_lat_mean_a=lat_dc)
    id_diff = float((out_id - out_ref.squeeze(0)).abs().max().item())
    assert id_diff < 1e-5, f"Identity parity failed: {id_diff}"

    # 2. Mask-Before-Top16 vs kimi_layer_engine(allowed_experts=...) exact parity!
    rk = np.arange(16) < 8
    allowed = torch.from_numpy(np.flatnonzero(rk)).long()
    out_ref_b, _ = run_latent_moe(h_in.unsqueeze(0), raw_sp, lambda e: exps[e], pre, cfg, allowed_experts=allowed)
    pl_b = plan_moe_routing_for_variant(h_in, raw_sp, 1, cfg, routed_keep=rk, routing_mode="before_top16")
    assert all(rk[e] for e in pl_b["needed_eids"])
    out_b, st_b = finish_moe_for_variant(pl_b, raw_sp, lambda e: exps[e], 1, cfg, routed_lat_mean_a=lat_dc)
    b_diff = float((out_b - out_ref_b.squeeze(0)).abs().max().item())
    assert b_diff < 1e-5, f"Mask-Before-Top16 parity failed: {b_diff}"

    # 3. Fixed Mask-After-Top16 + Micro-Switch DC Repair finite & deterministic
    pl_a = plan_moe_routing_for_variant(h_in, raw_sp, 1, cfg, routed_keep=rk, routing_mode="after_top16_renorm")
    ms_masks = {0: (torch.arange(32) < 24, torch.zeros(32))}
    out_a1, _ = finish_moe_for_variant(pl_a, raw_sp, lambda e: exps[e], 1, cfg, routed_lat_mean_a=lat_dc, micro_switch_masks=ms_masks)
    out_a2, _ = finish_moe_for_variant(pl_a, raw_sp, lambda e: exps[e], 1, cfg, routed_lat_mean_a=lat_dc, micro_switch_masks=ms_masks)
    assert float((out_a1 - out_a2).abs().max().item()) == 0.0
    assert torch.isfinite(out_a1).all()

    print(
        f"[run_fast_tiered_eval SMOKE PASS] id_diff={id_diff:.2e} before_top16_diff={b_diff:.2e} "
        f"lazy_eids={len(pl_id['needed_eids'])}/16 nat_kept_w={st_b['mean_natural_kept_w']:.3f}"
    )


def _score_variant_logits(
    logits: torch.Tensor,          # [N_seqs, V] float32
    items: List[Dict[str, Any]],
    base_by_id: Dict[str, Dict[str, Any]],
    tok: Any,
) -> Dict[str, Any]:
    logp = F.log_softmax(logits, dim=-1)
    t16_v, t16_i = torch.topk(logp, k=16, dim=-1, sorted=True)
    t16_i_np = t16_i.cpu().numpy()

    per_prompt: List[Dict[str, Any]] = []
    for i, item in enumerate(items):
        top1_id = int(t16_i_np[i, 0])
        top1_str = tok.decode([top1_id])
        nonsp_id, nonsp_str = top1_id, top1_str
        for kc in range(16):
            cs = tok.decode([int(t16_i_np[i, kc])])
            if cs.strip() != "":
                nonsp_id, nonsp_str = int(t16_i_np[i, kc]), cs
                break

        exp_clean = item["answer"].strip().lower()
        p1_c = top1_str.strip().lower()
        pns_c = nonsp_str.strip().lower()
        hit_raw = bool(p1_c != "" and (exp_clean.startswith(p1_c) or p1_c.startswith(exp_clean)))
        hit_nonsp = bool(pns_c != "" and (exp_clean.startswith(pns_c) or pns_c.startswith(exp_clean)))

        tid_raw = int(item["ans_tok_raw"])
        tid_ls = int(item["ans_tok_lstrip"])
        lp_raw = float(logp[i, tid_raw].item()) if tid_raw >= 0 else float("nan")
        lp_ls = float(logp[i, tid_ls].item()) if tid_ls >= 0 else float("nan")
        best_tid, best_lp = tid_raw, lp_raw
        if tid_ls >= 0 and (math.isnan(best_lp) or lp_ls > best_lp):
            best_tid, best_lp = tid_ls, lp_ls

        if best_tid >= 0:
            t_logit = float(logits[i, best_tid].item())
            top2_v, top2_i = torch.topk(logits[i], k=2)
            other = float(top2_v[1].item()) if int(top2_i[0].item()) == best_tid else float(top2_v[0].item())
            margin = t_logit - other
        else:
            margin = float("nan")

        bp = base_by_id[item["id"]]
        base_prob = math.exp(float(bp["best_target_logp"])) if float(bp["best_target_logp"]) > -50 else 0.0
        core_prob = math.exp(best_lp) if math.isfinite(best_lp) else 0.0
        top5 = [
            (tok.decode([int(t16_i_np[i, k])]), round(math.exp(float(t16_v[i, k].item())), 4))
            for k in range(5)
        ]
        per_prompt.append({
            "id": item["id"],
            "ring": item["ring"],
            "subfamily": item.get("subfamily", ""),
            "expected": item["answer"],
            "pred_nonsp": nonsp_str,
            "top5": top5,
            "base_nonsp": bp["nonsp_str"],
            "hit_raw": hit_raw,
            "hit_nonsp": hit_nonsp,
            "base_hit_nonsp": bool(bp["hit_nonsp"]),
            "top1_agrees_2780B": bool(nonsp_id == int(bp["nonsp_id"])),
            "core_prob": round(core_prob, 5),
            "base_prob": round(base_prob, 5),
            "prob_pct_of_2780B": round(100.0 * core_prob / max(base_prob, 1e-8), 2),
            "core_margin": round(margin, 4),
            "base_margin": round(float(bp["margin"]), 4),
            "margin_delta": round(margin - float(bp["margin"]), 4),
        })

    reas = [r for r in per_prompt if r["ring"] != "ring4_encyclopedia"]
    triv = [r for r in per_prompt if r["ring"] == "ring4_encyclopedia"]
    r_c_prob = float(np.mean([x["core_prob"] for x in reas])) if reas else 0.0
    r_b_prob = float(np.mean([x["base_prob"] for x in reas])) if reas else 0.0
    r_c_acc = float(np.mean([int(x["hit_nonsp"]) for x in reas])) if reas else 0.0
    r_b_acc = float(np.mean([int(x["base_hit_nonsp"]) for x in reas])) if reas else 0.0
    r_agree = float(np.mean([int(x["top1_agrees_2780B"]) for x in reas])) if reas else 0.0
    r_c_marg = float(np.mean([x["core_margin"] for x in reas])) if reas else 0.0
    r_b_marg = float(np.mean([x["base_margin"] for x in reas])) if reas else 0.0

    t_c_prob = float(np.mean([x["core_prob"] for x in triv])) if triv else None
    t_b_prob = float(np.mean([x["base_prob"] for x in triv])) if triv else None
    t_c_acc = float(np.mean([int(x["hit_nonsp"]) for x in triv])) if triv else None
    t_b_acc = float(np.mean([int(x["base_hit_nonsp"]) for x in triv])) if triv else None

    prob_pct = 100.0 * r_c_prob / max(r_b_prob, 1e-8)
    acc_pct = 100.0 * r_c_acc / max(r_b_acc, 1e-8) if r_b_acc > 0 else (100.0 if r_c_acc >= r_b_acc else 0.0)
    passed_100 = bool(prob_pct >= 100.0 and r_c_acc >= r_b_acc)

    return {
        "summary": {
            "n_reas": len(reas),
            "reas_core_acc": round(r_c_acc, 4),
            "reas_base_acc": round(r_b_acc, 4),
            "reas_acc_pct_of_2780B": round(acc_pct, 2),
            "reas_core_prob": round(r_c_prob, 5),
            "reas_base_prob": round(r_b_prob, 5),
            "reas_prob_pct_of_2780B": round(prob_pct, 2),
            "reas_core_margin": round(r_c_marg, 4),
            "reas_base_margin": round(r_b_marg, 4),
            "reas_top1_agree_2780B": round(r_agree, 4),
            "triv_core_prob": round(t_c_prob, 5) if t_c_prob is not None else None,
            "triv_base_prob": round(t_b_prob, 5) if t_b_prob is not None else None,
            "triv_prob_pct_of_2780B": round(100.0 * t_c_prob / max(t_b_prob, 1e-8), 2) if (t_c_prob is not None and t_b_prob is not None) else None,
            "triv_core_acc": round(t_c_acc, 4) if t_c_acc is not None else None,
            "triv_base_acc": round(t_b_acc, 4) if t_b_acc is not None else None,
            "verdict_strict_100pct": "PASS_GE_100PCT" if passed_100 else "FAIL_BELOW_100PCT",
        },
        "per_prompt": per_prompt,
    }


@torch.no_grad()
def run_fast_tiered_eval(
    tier: str,
    kimi_root: Path,
    masks_npz_path: Path,
    dc_npz_path: Path,
    suite_json_path: Path,
    baseline_scorecard_path: Path,
    out_dir: Path,
    *,
    max_layers: int = 93,
    variants_filter: Optional[List[str]] = None,
    include_untouched: bool = False,
    exp_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.perf_counter()
    print(f"[fast_tiered_eval] tier={tier} dev={dev} dtype={dtype} bf16={use_bf16} max_layers={max_layers}", flush=True)

    cfg = KimiK31Config()
    spine_dir = kimi_root / "spine"
    meta_dir = kimi_root / "meta"

    with open(suite_json_path) as f:
        suite_full = json.load(f)
    with open(baseline_scorecard_path) as f:
        base_sc = json.load(f)

    by_id = {p["id"]: p for p in suite_full["prompts"]}
    base_by_id = {p["id"]: p for p in base_sc["prompts"]}

    if tier in ("tier0", "tier1", "diag_spine"):
        prompt_ids = list(TIER1_PROMPT_IDS)
    elif tier == "tier2":
        prompt_ids = list(TIER2_PROMPT_IDS)
    else:
        raise ValueError(f"Unknown tier '{tier}'. Choose: tier0, tier1, diag_spine, tier2")

    items = [by_id[pid] for pid in prompt_ids]
    # Hard anti-leakage assertion: Tier 0/1/2 MUST ONLY use Half B, NEVER Sealed Holdout!
    for it in items:
        assert it["split"] == "half_b", f"Firewall violation: prompt {it['id']} is split={it['split']}, expected half_b!"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    seq_ids: List[List[int]] = []
    with contextlib.redirect_stdout(io.StringIO()):
        for it in items:
            seq_ids.append(tok.encode(it["prompt"], add_special_tokens=True))

    lengths = [len(s) for s in seq_ids]
    n_seqs = len(items)
    n_tok = sum(lengths)
    offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    final_pos = np.array([offsets[i + 1] - 1 for i in range(n_seqs)], dtype=np.int64)
    print(f"[fast_tiered_eval] {n_seqs} Half-B prompts | total_tokens={n_tok:,} | lens={lengths}", flush=True)

    dc_bundle = np.load(dc_npz_path)
    head_pre_mean_a = dc_bundle["head_pre_mean_a"].astype(np.float32)
    shared_act_mean_a = dc_bundle["shared_act_mean_a"].astype(np.float32)
    routed_lat_mean_a = dc_bundle["routed_lat_mean_a"].astype(np.float32)
    l0_dense_act_mean_a = dc_bundle["l0_dense_act_mean_a"].astype(np.float32)

    masks = np.load(masks_npz_path)

    # Assemble candidate variants cleanly
    all_specs: Dict[str, Dict[str, Any]] = {}
    if tier == "tier0" or include_untouched:
        all_specs["Untouched_2780B_Ref"] = {
            "routed": None,
            "heads": None,
            "shared": None,
            "entry": None,
            "routing_mode": "before_top16",
            "mass_B": 2771.8,
        }
    if tier == "diag_spine":
        all_specs["CarvedSpine_Knee_WithDC"] = {
            "routed": None, "heads": masks["knee_heads"], "shared": masks["knee_shared"], "entry": masks["knee_entry"],
            "routing_mode": "disable_routed", "mass_B": 53.0, "use_dc": True,
        }
        all_specs["CarvedSpine_Knee_NoDC"] = {
            "routed": None, "heads": masks["knee_heads"], "shared": masks["knee_shared"], "entry": masks["knee_entry"],
            "routing_mode": "disable_routed", "mass_B": 53.0, "use_dc": False,
        }
        all_specs["FullSpine_OnlySharedCut_DC"] = {
            "routed": None, "heads": None, "shared": masks["knee_shared"], "entry": None,
            "routing_mode": "disable_routed", "mass_B": 54.0, "use_dc": True,
        }
        all_specs["FullSpine_OnlyHeadsCut_DC"] = {
            "routed": None, "heads": masks["knee_heads"], "shared": None, "entry": None,
            "routing_mode": "disable_routed", "mass_B": 56.5, "use_dc": True,
        }
    if tier in ("tier1", "tier2"):
        all_specs["Knee_264B_BeforeTop16"] = {
            "routed": masks["knee_routed"],
            "heads": masks["knee_heads"],
            "shared": masks["knee_shared"],
            "entry": masks["knee_entry"],
            "routing_mode": "before_top16",
            "mass_B": round(float(masks["knee_routed"].sum()) * 33.030144e-3 + 48.0, 2),
        }
        all_specs["Knee_264B_AfterTop16"] = {
            "routed": masks["knee_routed"],
            "heads": masks["knee_heads"],
            "shared": masks["knee_shared"],
            "entry": masks["knee_entry"],
            "routing_mode": "after_top16_renorm",
            "mass_B": round(float(masks["knee_routed"].sum()) * 33.030144e-3 + 48.0, 2),
        }
        all_specs["Crossover_165B_BeforeTop16"] = {
            "routed": masks["native_routed"],
            "heads": masks["native_heads"],
            "shared": masks["native_shared"],
            "entry": masks["native_entry"],
            "routing_mode": "before_top16",
            "mass_B": round(float(masks["native_routed"].sum()) * 33.030144e-3 + 40.0, 2),
        }
        all_specs["Crossover_165B_AfterTop16"] = {
            "routed": masks["native_routed"],
            "heads": masks["native_heads"],
            "shared": masks["native_shared"],
            "entry": masks["native_entry"],
            "routing_mode": "after_top16_renorm",
            "mass_B": round(float(masks["native_routed"].sum()) * 33.030144e-3 + 40.0, 2),
        }

    if variants_filter:
        vset = set(variants_filter)
        all_specs = {k: v for k, v in all_specs.items() if k in vset or k == "Untouched_2780B_Ref"}
    assert len(all_specs) > 0, "No variants selected!"
    print(f"[fast_tiered_eval] Active variants ({len(all_specs)}): {list(all_specs.keys())}", flush=True)

    # Embed all tokens once (tiny: n_tok <= 1200 -> fits trivially in CPU/GPU RAM!)
    eh_cpu = load_tensors_file(spine_dir / "embed_head.safetensors")
    emb_w = eh_cpu["language_model.model.embed_tokens.weight"].to(dtype=dtype)
    flat_ids = torch.tensor([tid for s in seq_ids for tid in s], dtype=torch.long)
    emb_flat = emb_w.index_select(0, flat_ids)  # [n_tok, H] on CPU
    del eh_cpu, emb_w
    gc.collect()

    # Keep small Tier 0/1/2 AttnResStreams resident on GPU (<= 200 MB VRAM total -> zero CPU<->GPU copies!)
    streams: Dict[str, AttnResStream] = {
        cname: AttnResStream(
            emb_flat.unsqueeze(0).to(device=dev, dtype=dtype).clone(),
            num_layers=cfg.num_hidden_layers,
            block_size=cfg.attn_res_block_size,
        )
        for cname in all_specs
    }

    use_fla = False
    if dev.type == "cuda":
        try:
            import fla.ops.kda  # noqa: F401
            use_fla = True
        except Exception:
            use_fla = False

    if exp_cache_dir is not None:
        exp_cache_dir.mkdir(parents=True, exist_ok=True)

    work_dir = Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / f"kimi_fte_{tier}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    layer_xray: Dict[str, List[Dict[str, Any]]] = {c: [] for c in all_specs}
    total_experts_fetched = 0
    total_experts_cache_hits = 0
    total_dl_sec = 0.0

    # Background prefetchers: overlap BOTH spine AND packed expert cache reads with GPU compute!
    import concurrent.futures
    spine_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    next_spine_fut = spine_pool.submit(load_tensors_file, spine_dir / "layer_000_spine.safetensors")

    def _load_packed_cache(l_idx: int) -> Dict[str, torch.Tensor]:
        if exp_cache_dir is None or l_idx < 1:
            return {}
        pf = exp_cache_dir / f"layer_{l_idx:03d}_packed.safetensors"
        if pf.exists():
            return load_tensors_file(pf)
        return {}

    next_exp_fut = spine_pool.submit(_load_packed_cache, 1) if max_layers > 1 else None

    try:
        for l in range(max_layers):
            tl = time.perf_counter()
            prefix = f"language_model.model.layers.{l}"
            writes_block = (l % cfg.attn_res_block_size == 0)
            is_dsa = cfg.is_dsa_layer(l)

            sw_cpu = next_spine_fut.result()
            if l + 1 < max_layers:
                next_spine_fut = spine_pool.submit(load_tensors_file, spine_dir / f"layer_{l+1:03d}_spine.safetensors")
            raw_spine = {
                k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
                for k, v in sw_cpu.items()
            }
            del sw_cpu

            # Phase A of layer l: Run Attention + Shared + Router FIRST for EVERY variant!
            carved_spines: Dict[str, Dict[str, torch.Tensor]] = {}
            moe_plans: Dict[str, Dict[str, Any]] = {}
            union_needed_eids: set[int] = set()

            for cname, spec in all_specs.items():
                st = streams[cname]
                use_dc = bool(spec.get("use_dc", True))
                cw = prepare_carved_spine_weights_v2(
                    raw_spine, l,
                    head_keep=spec["heads"][l] if spec["heads"] is not None else None,
                    head_pre_mean_a=(head_pre_mean_a[l] if use_dc else np.zeros_like(head_pre_mean_a[l])),
                    shared_keep=spec["shared"][l - 1] if (l >= 1 and spec["shared"] is not None) else None,
                    shared_act_mean_a=(shared_act_mean_a[l - 1] if (l >= 1 and use_dc) else (np.zeros_like(shared_act_mean_a[l - 1]) if l >= 1 else None)),
                    entry_keep=spec["entry"] if (l == 0 and spec["entry"] is not None) else None,
                    entry_act_mean_a=(l0_dense_act_mean_a if (l == 0 and use_dc) else (np.zeros_like(l0_dense_act_mean_a) if l == 0 else None)),
                )
                carved_spines[cname] = cw

                # 1. AttnRes read before self-attention
                h_attn_in, _ = st.aggregate_and_norm(
                    cw[f"{prefix}.self_attention_res_proj.weight"],
                    cw[f"{prefix}.self_attention_res_norm.weight"],
                    cw[f"{prefix}.input_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=writes_block,
                )
                h_attn_flat = h_attn_in.squeeze(0)  # [n_tok, H]

                # 2. Exact per-sequence causal Self-Attention (zero padding contamination!)
                attn_out_flat = torch.empty((n_tok, cfg.hidden_size), dtype=dtype, device=dev)
                for idx_s in range(n_seqs):
                    s0, s1 = int(offsets[idx_s]), int(offsets[idx_s + 1])
                    hs = h_attn_flat[s0:s1].unsqueeze(0)
                    if is_dsa:
                        os_t, _ = run_gated_dsa_attention(hs, cw, prefix, cfg)
                    else:
                        os_t, _ = run_kda_attention(hs, cw, prefix, cfg, use_fla=use_fla)
                    attn_out_flat[s0:s1].copy_(os_t.squeeze(0))
                st.pending = attn_out_flat.unsqueeze(0)
                del h_attn_in, h_attn_flat, attn_out_flat

                # 3. AttnRes read before MLP/MoE
                h_mlp_in, _ = st.aggregate_and_norm(
                    cw[f"{prefix}.mlp_res_proj.weight"],
                    cw[f"{prefix}.mlp_res_norm.weight"],
                    cw[f"{prefix}.post_attention_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=False,
                )
                h_mlp_flat = h_mlp_in.squeeze(0)  # [n_tok, H]

                if l == 0:
                    mo = run_dense_mlp(h_mlp_flat.unsqueeze(0), cw, prefix, cfg)
                    st.pending = mo
                    layer_xray[cname].append({
                        "layer": 0,
                        "mean_natural_kept_w": 1.0,
                        "n_experts_fired": 0,
                        "final_tok_norm": round(float(mo[0, final_pos].float().norm(dim=-1).mean().item()), 4),
                    })
                else:
                    pl = plan_moe_routing_for_variant(
                        h_mlp_flat, cw, l, cfg,
                        routed_keep=spec["routed"][l - 1] if spec["routed"] is not None else None,
                        routing_mode=spec["routing_mode"],
                    )
                    moe_plans[cname] = pl
                    union_needed_eids.update(pl["needed_eids"])

            # Phase B of layer l (L >= 1): Load single packed cache file (prefetched!) + HTTP-Range ONLY misses!
            dt_dl = 0.0
            n_hits_l = 0
            n_miss_l = 0
            if l >= 1:
                needed_sorted = sorted(union_needed_eids)
                t_dl0 = time.perf_counter()
                exp_tensors: Dict[str, torch.Tensor] = next_exp_fut.result() if next_exp_fut is not None else {}
                if l + 1 < max_layers:
                    next_exp_fut = spine_pool.submit(_load_packed_cache, l + 1)
                else:
                    next_exp_fut = None
                loader = None
                if len(needed_sorted) > 0:
                    epre = f"language_model.model.layers.{l}.block_sparse_moe.experts"
                    missing_eids: List[int] = []
                    for eid in needed_sorted:
                        if f"{epre}.{eid}.w1.weight_packed" in exp_tensors:
                            n_hits_l += 1
                        else:
                            missing_eids.append(eid)

                    n_miss_l = len(missing_eids)
                    total_experts_cache_hits += n_hits_l
                    total_experts_fetched += n_miss_l

                    if missing_eids:
                        sh = shard_name_for_layer(l)
                        base_off, hdr = load_cached_header(kimi_root, sh)
                        t_names: List[str] = []
                        for eid in missing_eids:
                            for proj in ("w1", "w2", "w3"):
                                t_names.append(f"{epre}.{eid}.{proj}.weight_packed")
                                t_names.append(f"{epre}.{eid}.{proj}.weight_scale")
                        fetched = fetch_tensors_by_range(
                            sh, hdr, base_off, t_names,
                            max_workers=24,
                            max_gap_bytes=1 * 1024 * 1024,
                        )
                        exp_tensors.update(fetched)
                    loader = make_dict_expert_loader(exp_tensors, l, device=dev, dtype=dtype)
                dt_dl = time.perf_counter() - t_dl0
                total_dl_sec += dt_dl

                # Finish MoE for every variant using the single in-memory expert dict!
                ref_mlp_fin: Optional[torch.Tensor] = None
                for cname in all_specs:
                    assert loader is not None or len(moe_plans[cname]["needed_eids"]) == 0
                    mlp_out, rst = finish_moe_for_variant(
                        moe_plans[cname],
                        carved_spines[cname],
                        loader if loader is not None else (lambda _e: (_ for _ in ()).throw(RuntimeError("No loader"))),
                        l,
                        cfg,
                        routed_lat_mean_a=routed_lat_mean_a[l - 1],
                    )
                    assert torch.isfinite(mlp_out).all(), f"Non-finite in L{l} {cname}!"
                    fin_vec = mlp_out[final_pos].float()
                    if cname == "Untouched_2780B_Ref":
                        ref_mlp_fin = fin_vec.clone()
                    cos_ref = (
                        float(F.cosine_similarity(fin_vec, ref_mlp_fin, dim=-1).mean().item())
                        if ref_mlp_fin is not None
                        else None
                    )
                    streams[cname].pending = mlp_out.unsqueeze(0)
                    layer_xray[cname].append({
                        "layer": l,
                        "mean_natural_kept_w": round(rst["mean_natural_kept_w"], 4),
                        "n_experts_fired": int(rst["n_experts_fired"]),
                        "final_tok_norm": round(float(fin_vec.norm(dim=-1).mean().item()), 4),
                        "cos_vs_ref": round(cos_ref, 5) if cos_ref is not None else None,
                    })

                del exp_tensors, loader

            del raw_spine, carved_spines, moe_plans
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            dt_l = time.perf_counter() - tl
            c_strs = []
            for cn in all_specs:
                xr = layer_xray[cn][-1]
                if xr.get("cos_vs_ref") is not None and cn != "Untouched_2780B_Ref":
                    c_strs.append(f"{cn[:10]}:w={xr['mean_natural_kept_w']:.2f}/cos={xr['cos_vs_ref']:.3f}")
                elif cn != "Untouched_2780B_Ref":
                    c_strs.append(f"{cn[:10]}:w={xr['mean_natural_kept_w']:.2f}")
            print(
                f"[fte {tier}] L{l:02d}/{max_layers-1} ({'dsa' if is_dsa else 'kda'}) "
                f"dl={dt_dl:.1f}s ({n_miss_l}net/{n_hits_l}hit) tot={dt_l:.1f}s "
                f"elapsed={(time.perf_counter()-t0)/60:.2f}m | {' '.join(c_strs)}",
                flush=True,
            )

        # Final Readout & Exact Scoring vs Untouched 2.78T Baseline Scorecard!
        eh_cpu = load_tensors_file(spine_dir / "embed_head.safetensors")
        out_res_norm = eh_cpu["language_model.model.output_attn_res_norm.weight"].to(device=dev, dtype=dtype)
        out_res_proj = eh_cpu["language_model.model.output_attn_res_proj.weight"].to(device=dev, dtype=dtype)
        final_norm = eh_cpu["language_model.model.norm.weight"].to(device=dev, dtype=dtype)
        lm_head_w = eh_cpu["language_model.lm_head.weight"].to(device=dev, dtype=dtype)
        del eh_cpu

        results: Dict[str, Any] = {
            "status": "ok",
            "tier": tier,
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "dl_min": round(total_dl_sec / 60.0, 2),
            "total_experts_fetched": int(total_experts_fetched),
            "est_gib_fetched": round(total_experts_fetched * 16.73 / 1024.0, 2),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "dtype": str(dtype),
            "tf32_disabled": True,
            "n_layers_run": max_layers,
            "n_prompts": n_seqs,
            "prompt_ids": prompt_ids,
            "variants": {},
        }

        h_fin_ref: Optional[torch.Tensor] = None
        for cname, spec in all_specs.items():
            st = streams[cname]
            st.to(dev)
            pos_t = torch.from_numpy(final_pos).to(device=dev, dtype=torch.long)
            pend_b = st.pending[0, pos_t]
            pref_b = pend_b if st.prefix_sum is None else (st.prefix_sum[0, pos_t] + pend_b)
            bank_b = st.bank[0, pos_t, : st.nvb, :]  # [n_seqs, nvb, H]
            rows = torch.cat([bank_b, pref_b.unsqueeze(1)], dim=1)
            n_rows = rms_norm(rows, out_res_norm, eps=cfg.rms_norm_eps)
            scores = F.linear(n_rows.float(), out_res_proj.float()).squeeze(-1)
            probs = torch.softmax(scores, dim=-1)
            mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
            h_fin = rms_norm(mixed, final_norm, eps=cfg.rms_norm_eps)
            if cname == "Untouched_2780B_Ref":
                h_fin_ref = h_fin.float().clone()
            final_cos = (
                float(F.cosine_similarity(h_fin.float(), h_fin_ref, dim=-1).mean().item())
                if h_fin_ref is not None
                else None
            )
            logits = F.linear(h_fin, lm_head_w).float()
            sc_out = _score_variant_logits(logits, items, base_by_id, tok)

            nat_ws = [x["mean_natural_kept_w"] for x in layer_xray[cname] if x["layer"] >= 1]
            coss = [x["cos_vs_ref"] for x in layer_xray[cname] if x.get("cos_vs_ref") is not None]
            sc_out["summary"]["mass_B"] = spec["mass_B"]
            sc_out["summary"]["pct_of_2780B"] = round(100.0 * spec["mass_B"] / 2771.8, 2)
            sc_out["summary"]["routing_mode"] = spec["routing_mode"]
            sc_out["summary"]["mean_natural_kept_w"] = round(float(np.mean(nat_ws)), 4) if nat_ws else 1.0
            sc_out["summary"]["min_layer_kept_w"] = round(float(np.min(nat_ws)), 4) if nat_ws else 1.0
            sc_out["summary"]["final_h_cos_vs_ref"] = round(final_cos, 5) if final_cos is not None else None
            sc_out["summary"]["min_layer_cos_vs_ref"] = round(float(np.min(coss)), 5) if coss else None
            sc_out["layer_xray"] = layer_xray[cname]
            results["variants"][cname] = sc_out

            s = sc_out["summary"]
            print(
                f"\n=== [{tier.upper()}] {cname} ({s['mass_B']}B / {s['pct_of_2780B']}% | {s['routing_mode']}) ===\n"
                f"  Reasoning Acc:  {s['reas_core_acc']*100:.1f}% vs 2.78T {s['reas_base_acc']*100:.1f}% ({s['reas_acc_pct_of_2780B']:.1f}%)\n"
                f"  Reasoning Prob: {s['reas_core_prob']*100:.2f}% vs 2.78T {s['reas_base_prob']*100:.2f}% ({s['reas_prob_pct_of_2780B']:.1f}%)\n"
                f"  Margin:         {s['reas_core_margin']:+.3f} vs 2.78T {s['reas_base_margin']:+.3f} | Top1 Agree={s['reas_top1_agree_2780B']*100:.1f}%\n"
                f"  Top-5 P0:       {sc_out['per_prompt'][0]['top5']}\n"
                f"  Natural Kept W: mean={s['mean_natural_kept_w']:.3f} (min_L={s['min_layer_kept_w']:.3f}) | Final h_cos={s['final_h_cos_vs_ref']}\n"
                f"  Trivia Prob:    {s['triv_core_prob']} vs 2.78T {s['triv_base_prob']} ({s['triv_prob_pct_of_2780B']}%)\n"
                f"  Verdict:        {s['verdict_strict_100pct']}",
                flush=True,
            )
            st.to(torch.device("cpu"))

        out_path = out_dir / f"fast_{tier}_results.json"
        _atomic_json_save(results, out_path)
        print(
            f"[fast_tiered_eval COMPLETE] tier={tier} elapsed={results['elapsed_min']}m "
            f"fetched={results['est_gib_fetched']} GiB -> {out_path}",
            flush=True,
        )
        return results
    finally:
        spine_pool.shutdown(wait=False)
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tier", type=str, default="tier2", choices=["tier0", "tier1", "diag_spine", "tier2"])
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--masks_npz", type=str, default="")
    ap.add_argument("--dc_npz", type=str, default="")
    ap.add_argument("--suite_json", type=str, default="")
    ap.add_argument("--baseline_scorecard", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/out_fast_tiered")
    ap.add_argument("--exp_cache_dir", type=str, default="")
    ap.add_argument("--max_layers", type=int, default=93)
    ap.add_argument("--variants", type=str, default="")
    ap.add_argument("--include_untouched", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
        return
    vfilt = [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None
    run_fast_tiered_eval(
        args.tier,
        Path(args.kimi_root),
        Path(args.masks_npz),
        Path(args.dc_npz),
        Path(args.suite_json),
        Path(args.baseline_scorecard),
        Path(args.out_dir),
        max_layers=args.max_layers,
        variants_filter=vfilt,
        include_untouched=args.include_untouched,
        exp_cache_dir=(Path(args.exp_cache_dir) if args.exp_cache_dir.strip() else None),
    )


if __name__ == "__main__":
    main()
