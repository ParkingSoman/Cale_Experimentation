#!/usr/bin/env python3
"""Parallel Experiment A: Live All-93-Layer 'MoE Deleted' (`57.1B` Always-On Spine Only) Evaluation.

Uses ONLY the already-cached `106 GiB` Always-On Spine (`spine/`, ZERO network downloads,
runs all 93 layers across all 288 4-Ring prompts in ~3-5 minutes on 1 remote GPU!) to directly
test the extreme bound of the MoE-collapse hypothesis:
  - Arm 0 (`raw_spine_only`): `disable_routed=True` on all 92 MoE layers (`0 / 896` routed experts).
  - Arm 1 (`norm_matched_spine`): `disable_routed=True` + scales `shared_out` by `2.0x` (matching
    empirical ~50% shared MLP energy share from Layers 1..29) so we separate simple magnitude drop
    from genuinely missing routed circuits!

Outputs exact per-ring accuracy, target answer log-probabilities, and verbatim word-for-word
predictions across all 6 Rings (1A Abstract, 1B Open-Book, 2 Math, 3 Coding, 4 Trivia, Control).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from four_ring_probe_suite import build_four_ring_suite
from hf_range_fetcher import load_tensors_file
from kimi_layer_engine import (
    KimiK31Config,
    rms_norm,
    run_dense_mlp,
    run_gated_dsa_attention,
    run_kda_attention,
    situ_and_mul,
)

RINGS = (
    "ring1a_abstract",
    "ring1b_openbook",
    "ring2_math",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "control_everyday",
)
RING_TO_IDX = {r: i for i, r in enumerate(RINGS)}


def run_spine_arm(
    kimi_root: str,
    suite: List[Dict[str, Any]],
    tok: Any,
    shared_scale: float = 1.0,
    use_fla: bool = True,
) -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float32
    cfg = KimiK31Config()
    root = Path(kimi_root)
    spine_dir = root / "spine"

    seq_ids_list = [tok.encode(it["prompt"], add_special_tokens=True) for it in suite]
    ans_first_tok = []
    for it in suite:
        aids = tok.encode(it["answer"], add_special_tokens=False)
        ans_first_tok.append(int(aids[0]) if aids else -1)
    lengths = [len(s) for s in seq_ids_list]
    max_T = max(lengths)
    n_seqs = len(suite)
    total_toks = sum(lengths)
    offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    fin_pos = torch.tensor([int(offsets[i + 1]) - 1 for i in range(n_seqs)], dtype=torch.long, device=device)

    t0 = time.time()
    eh = load_tensors_file(spine_dir / "embed_head.safetensors")
    flat_ids = torch.tensor([tid for s in seq_ids_list for tid in s], dtype=torch.long)
    pending_flat = F.embedding(flat_ids, eh["language_model.model.embed_tokens.weight"]).to(device=device, dtype=dtype)
    bank_flat = torch.empty(
        (total_toks, math.ceil(cfg.num_hidden_layers / cfg.attn_res_block_size), cfg.hidden_size),
        dtype=dtype,
        device=device,
    )
    nvb = 0
    prefix_flat = None
    del flat_ids

    order_by_len = sorted(range(n_seqs), key=lambda i: lengths[i])

    for l in range(cfg.num_hidden_layers):
        sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        sw = {k: v.to(device=device, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw_cpu.items()}
        del sw_cpu
        pre = f"language_model.model.layers.{l}"
        writes_block = (l % cfg.attn_res_block_size == 0)

        # 1. AttnRes before Attention
        if nvb == 0:
            prefix_cur = pending_flat
            if writes_block:
                bank_flat[:, 0, :].copy_(prefix_cur)
                nvb = 1
                prefix_flat = None
            else:
                prefix_flat = prefix_cur
            h_attn_in = rms_norm(prefix_cur, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
        else:
            prefix_cur = pending_flat if prefix_flat is None else (prefix_flat + pending_flat)
            rows = torch.cat([bank_flat[:, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)
            n_rows = rms_norm(rows, sw[f"{pre}.self_attention_res_norm.weight"], eps=cfg.rms_norm_eps)
            scores = F.linear(n_rows.float(), sw[f"{pre}.self_attention_res_proj.weight"].float()).squeeze(-1)
            probs = torch.softmax(scores, dim=-1)
            mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
            if writes_block:
                bank_flat[:, nvb, :].copy_(prefix_cur)
                nvb += 1
                prefix_flat = None
            else:
                prefix_flat = prefix_cur
            h_attn_in = rms_norm(mixed, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
            del rows, n_rows, scores, probs, mixed

        # 2. Batched Attention
        attn_out_flat = torch.empty_like(h_attn_in)
        for b0 in range(0, n_seqs, 96):
            sub = order_by_len[b0 : b0 + 96]
            B_sub = len(sub)
            T_sub = max_T if use_fla else max(lengths[i] for i in sub)
            h_b = torch.zeros((B_sub, T_sub, cfg.hidden_size), dtype=dtype, device=device)
            for j, i in enumerate(sub):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                h_b[j, : (s1 - s0)].copy_(h_attn_in[s0:s1])
            if cfg.is_dsa_layer(l):
                out_b, _ = run_gated_dsa_attention(h_b, sw, pre, cfg, return_per_head_out=False)
            else:
                out_b, _ = run_kda_attention(h_b, sw, pre, cfg, use_fla=use_fla, return_per_head_out=False)
            for j, i in enumerate(sub):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                attn_out_flat[s0:s1].copy_(out_b[j, : (s1 - s0)])
            del h_b, out_b

        pending_flat = attn_out_flat

        # 3. AttnRes before MLP
        prefix_cur = pending_flat if prefix_flat is None else (prefix_flat + pending_flat)
        rows = torch.cat([bank_flat[:, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)
        n_rows = rms_norm(rows, sw[f"{pre}.mlp_res_norm.weight"], eps=cfg.rms_norm_eps)
        scores = F.linear(n_rows.float(), sw[f"{pre}.mlp_res_proj.weight"].float()).squeeze(-1)
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
        prefix_flat = prefix_cur
        h_mlp_in = rms_norm(mixed, sw[f"{pre}.post_attention_layernorm.weight"], eps=cfg.rms_norm_eps)
        del rows, n_rows, scores, probs, mixed

        # 4. Dense L0 OR Always-On Shared Experts ONLY (0 / 896 routed experts!)
        if cfg.is_moe_layer(l):
            p = f"{pre}.block_sparse_moe.shared_experts"
            g = F.linear(h_mlp_in, sw[f"{p}.gate_proj.weight"])
            u = F.linear(h_mlp_in, sw[f"{p}.up_proj.weight"])
            act = situ_and_mul(g, u, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
            mlp_out = F.linear(act, sw[f"{p}.down_proj.weight"])
            if shared_scale != 1.0:
                mlp_out = (mlp_out.float() * shared_scale).to(dtype)
            del g, u, act
        else:
            mlp_out = run_dense_mlp(h_mlp_in.unsqueeze(0), sw, pre, cfg).squeeze(0)

        pending_flat = mlp_out
        del sw, h_attn_in, h_mlp_in, attn_out_flat, mlp_out
        if l % 15 == 0 or l == cfg.num_hidden_layers - 1:
            print(f"[spine-only scale={shared_scale}] layer {l:02d}/92 elapsed={time.time()-t0:.1f}s", flush=True)

    # Final Readout
    prefix_cur = pending_flat[fin_pos] if prefix_flat is None else (prefix_flat[fin_pos] + pending_flat[fin_pos])
    rows = torch.cat([bank_flat[fin_pos, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)
    n_rows = rms_norm(rows, eh["language_model.model.output_attn_res_norm.weight"].to(device=device, dtype=dtype), eps=cfg.rms_norm_eps)
    scores = F.linear(n_rows.float(), eh["language_model.model.output_attn_res_proj.weight"].to(device=device, dtype=torch.float32)).squeeze(-1)
    probs = torch.softmax(scores, dim=-1)
    mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
    h_final = rms_norm(mixed, eh["language_model.model.norm.weight"].to(device=device, dtype=dtype), eps=cfg.rms_norm_eps)
    logits = F.linear(h_final, eh["language_model.lm_head.weight"].to(device=device, dtype=dtype)).float()
    logp = F.log_softmax(logits, dim=-1)
    top1_ids = logits.argmax(dim=-1).cpu().tolist()
    top1_probs = torch.softmax(logits, dim=-1).max(dim=-1).values.cpu().tolist()
    ent = (-(torch.softmax(logits, dim=-1) * logp).sum(dim=-1)).cpu().tolist()

    per_ring: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []
    for ri, rname in enumerate(RINGS):
        idxs = [i for i, it in enumerate(suite) if it["ring"] == rname]
        hits = 0
        lps = []
        ents = []
        for i in idxs:
            pred = tok.decode([top1_ids[i]])
            ps = pred.strip().lower()
            es = suite[i]["answer"].strip().lower()
            hit = (ps != "" and (es.startswith(ps) or ps.startswith(es)))
            hits += int(hit)
            if ans_first_tok[i] >= 0:
                lps.append(float(logp[i, ans_first_tok[i]].item()))
            ents.append(float(ent[i]))
            if (i % 16) in (0, 1):
                samples.append({
                    "id": suite[i]["id"],
                    "ring": rname,
                    "expected": suite[i]["answer"].strip(),
                    "top1": pred,
                    "top1_prob": round(float(top1_probs[i]), 4),
                    "hit": bool(hit),
                })
        per_ring[rname] = {
            "n": len(idxs),
            "top1_prefix_acc": round(hits / max(1, len(idxs)), 4),
            "mean_target_logp": round(float(np.mean(lps)) if lps else 0.0, 4),
            "mean_entropy": round(float(np.mean(ents)), 3),
        }

    del bank_flat, pending_flat, prefix_flat, eh, logits, logp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shared_scale": shared_scale,
        "elapsed_s": round(time.time() - t0, 2),
        "per_ring": per_ring,
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/kimi_k31_lab/out/spine_only_57b_eval.json")
    ap.add_argument("--scales", default="1.0,1.6,2.0")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Path(args.kimi_root) / "meta"), trust_remote_code=True)
    suite = build_four_ring_suite()
    scales = [float(x) for x in args.scales.split(",") if x.strip()]

    results = {}
    for sc in scales:
        res = run_spine_arm(args.kimi_root, suite, tok, shared_scale=sc, use_fla=True)
        results[f"scale_{sc:.1f}"] = res
        print(f"\n=== SPINE-ONLY (0/896 experts, scale={sc:.1f}) ===", flush=True)
        print(json.dumps(res["per_ring"], indent=2), flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"arms": results}, indent=2), encoding="utf-8")
    print("Saved ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
