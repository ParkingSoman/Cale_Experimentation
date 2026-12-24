#!/usr/bin/env python3
"""Stage-2 Exact 4-Ring Nested Onion Teacher Pass & Self-Carving Anatomy Audit (`Kimi K3.1 Pro` 2.8T).

Streams the untouched `2.78T` Kimi K3.1 Pro ONE LAYER AT A TIME on 1 remote GPU (`TF32=False`, `bf16`)
over the strictly disjoint `288`-prompt 4-Ring Nested Onion Suite (`Half A` vs `Half B`, 6 families):
  - Ring 1A (`48`): Pure Zero-Prior Abstract Reasoning & Invented-Symbol Rules
  - Ring 1B (`48`): Open-Book Reading & Counterfactual Override
  - Ring 2  (`48`): Math & Formal Symbolic Execution
  - Ring 3  (`48`): Memorized Coding & Domain Craft
  - Ring 4  (`48`): Closed-Book Encyclopedia Trivia
  - Control (`48`): Everyday Grammar & Basic Language

Features:
  - Rolling prefetch + immediate deletion (`--rolling_delete`): prefetches layer `l+1` raw
    shard in a background thread while GPU executes layer `l`, then unlinks layer `l`'s
    `16.2 GiB` raw shard immediately (peak `/tmp/gpu_scratch` overhead ~33 GiB above the spine!).
  - Atomic per-layer telemetry (`layer_{l:03d}_telem.pt`) + block-12 stream checkpoints
    for lossless `--resume` across wall-time boundaries.
  - Saves compact `fp16` layer-input replay checkpoints (`~98 MiB`/layer on 24 evenly spaced
    probe layers = `~2.3 GiB`, or all 93 layers = `~9.1 GiB`) to unlock 2-second Sprint-2 replay!
  - Produces the complete MoE Collapse & 4-Ring Onion Verdict JSON (`stage2_four_ring_anatomy.json`),
    including out-of-sample AUROC grading of our Stage-1 Pure-Weight Map (zero leakage!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from four_ring_probe_suite import build_four_ring_suite
from hf_range_fetcher import (
    download_full_shard_raw,
    download_metadata_and_headers,
    load_tensors_file,
)
from kimi_layer_engine import (
    AttnResStream,
    KimiK31Config,
    finalize_stream_logits,
    make_safetensors_expert_loader,
    run_gated_dsa_attention,
    run_kda_attention,
    run_dense_mlp,
    run_latent_moe,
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


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-safe Mann-Whitney U AUROC (zero scipy dependency)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos_r = float(ranks[labels == 1].sum())
    return float((sum_pos_r - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg))


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(x) < 3:
        return 0.0
    def _rank(a):
        o = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=np.float64)
        s = a[o]
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and s[j] == s[i]:
                j += 1
            r[o[i:j]] = 0.5 * (i + j - 1)
            i = j
        return r
    rx = _rank(x)
    ry = _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-18 else 0.0


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _effective_count(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    tot = float(w.sum())
    if tot <= 1e-18:
        return 0.0
    p = w / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _topk_cover_count(weights: np.ndarray, frac: float) -> int:
    w = np.sort(np.asarray(weights, dtype=np.float64))[::-1]
    tot = float(w.sum())
    if tot <= 1e-18:
        return 0
    cs = np.cumsum(w) / tot
    idx = int(np.searchsorted(cs, frac))
    return min(idx + 1, len(w))


def run_stage2_audit(
    kimi_root: str,
    out_dir: str,
    *,
    rolling_delete: bool = True,
    save_replay_mode: str = "probe24",  # "none" | "probe24" | "all93"
    use_fla: bool = True,
    max_dl_workers: int = 8,
    max_layers: int = 93,
    prompt_batch_chunk: int = 32,
) -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float32
    print(f"[stage2] device={device} dtype={dtype} rolling_delete={rolling_delete} replay={save_replay_mode}", flush=True)

    root = Path(kimi_root)
    meta_dir = root / "meta"
    spine_dir = root / "spine"
    out_path = Path(out_dir)
    telem_dir = out_path / "layer_telem"
    replay_dir = out_path / "replay_inputs"
    ckpt_dir = out_path / "stream_ckpts"
    for d in (out_path, telem_dir, replay_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    download_metadata_and_headers(root)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    cfg = KimiK31Config()
    n_layers_run = min(cfg.num_hidden_layers, int(max_layers))

    # Build 288-prompt 4-Ring Nested Onion Suite
    suite = build_four_ring_suite()
    seq_ids_list: List[List[int]] = []
    ring_idx_per_seq: List[int] = []
    half_idx_per_seq: List[int] = []  # 0=A, 1=B
    ans_first_tok_per_seq: List[int] = []

    for item in suite:
        ids = tok.encode(item["prompt"], add_special_tokens=True)
        ans_ids = tok.encode(item["answer"], add_special_tokens=False)
        seq_ids_list.append(ids)
        ring_idx_per_seq.append(RING_TO_IDX[item["ring"]])
        half_idx_per_seq.append(0 if item["half"] == "A" else 1)
        ans_first_tok_per_seq.append(int(ans_ids[0]) if ans_ids else -1)

    lengths = [len(s) for s in seq_ids_list]
    max_T = max(lengths)
    n_seqs = len(seq_ids_list)
    total_valid_toks = sum(lengths)
    print(f"[stage2] 288 prompts tokenized: total_tokens={total_valid_toks}, min_len={min(lengths)}, max_len={max_T}", flush=True)

    # Pack all 288 prompts cleanly as a flat token stream for MLP/MoE, while keeping exact per-sequence
    # boundaries for padding-free KDA & Gated DSA!
    offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    flat_ring = np.empty(total_valid_toks, dtype=np.int32)
    flat_half = np.empty(total_valid_toks, dtype=np.int32)
    flat_is_final = np.zeros(total_valid_toks, dtype=np.bool_)
    final_tok_positions = np.empty(n_seqs, dtype=np.int64)
    for i in range(n_seqs):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        flat_ring[s0:s1] = ring_idx_per_seq[i]
        flat_half[s0:s1] = half_idx_per_seq[i]
        flat_is_final[s1 - 1] = True
        final_tok_positions[i] = s1 - 1

    # Determine resume point from saved stream checkpoints (every 6 layers)
    start_layer = 0
    latest_ckpt: Optional[Path] = None
    for l_cand in range(n_layers_run, 0, -1):
        p = ckpt_dir / f"stream_after_layer_{l_cand - 1:03d}.pt"
        if p.exists():
            # Verify telemetry for 0..l_cand-1 also exists
            if all((telem_dir / f"layer_{j:03d}_telem.pt").exists() for j in range(l_cand)):
                start_layer = l_cand
                latest_ckpt = p
                break

    t0 = time.time()
    # Flat-token AttnRes state on CPU pinned/bf16 (`bank [N_tok, 8, 7168]`, `prefix_sum [N_tok, 7168]`, `pending [N_tok, 7168]`)
    # Total size: ~1.0 GiB! Kept on GPU during compute!
    eh = load_tensors_file(spine_dir / "embed_head.safetensors")
    if latest_ckpt is not None:
        print(f"[stage2] RESUMING from {latest_ckpt.name} (start_layer={start_layer})", flush=True)
        ck = torch.load(str(latest_ckpt), map_location="cpu", weights_only=True)
        bank_flat = ck["bank"].to(device=device, dtype=dtype)
        nvb = int(ck["nvb"])
        prefix_flat = None if ck["prefix_sum"] is None else ck["prefix_sum"].to(device=device, dtype=dtype)
        pending_flat = ck["pending"].to(device=device, dtype=dtype)
        del ck
    else:
        flat_ids = torch.tensor([tid for s in seq_ids_list for tid in s], dtype=torch.long)
        emb_w = eh["language_model.model.embed_tokens.weight"]
        pending_flat = F.embedding(flat_ids, emb_w).to(device=device, dtype=dtype)
        bank_flat = torch.empty((total_valid_toks, math.ceil(cfg.num_hidden_layers / cfg.attn_res_block_size), cfg.hidden_size), dtype=dtype, device=device)
        nvb = 0
        prefix_flat = None
        del flat_ids, emb_w

    probe24_set = set(range(0, cfg.num_hidden_layers, 4)) | {cfg.num_hidden_layers - 1}

    # Pick fastest local scratch for 16.2 GiB rolling shard (use node-local /tmp NVMe if >=45 GiB free!)
    import shutil
    roll_dir_override: Optional[Path] = None
    for cand in ("/tmp/kimi_k31_roll", "/scratch/kimi_k31_roll"):
        parent = Path(cand).parent
        if parent.exists():
            try:
                free_gib = shutil.disk_usage(str(parent)).free / (1024**3)
                if free_gib >= 45.0:
                    roll_dir_override = Path(cand)
                    print(f"[stage2] Using fast local scratch {roll_dir_override} ({free_gib:.1f} GiB free)", flush=True)
                    break
            except OSError:
                pass
    if roll_dir_override is None:
        print(f"[stage2] Local /tmp <45 GiB free; using {root / 'raw_rolling'}", flush=True)

    # Background 1-layer-ahead shard prefetcher for MoE layers!
    dl_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    prefetch_fut: Optional[concurrent.futures.Future] = None
    prefetch_layer: Optional[int] = None

    def _schedule_prefetch(l_next: int) -> None:
        nonlocal prefetch_fut, prefetch_layer
        if l_next < n_layers_run and cfg.is_moe_layer(l_next):
            prefetch_layer = l_next
            prefetch_fut = dl_executor.submit(
                download_full_shard_raw, root, l_next, max_workers=max_dl_workers, roll_dir_override=roll_dir_override
            )
        else:
            prefetch_layer = None
            prefetch_fut = None

    if start_layer < n_layers_run and cfg.is_moe_layer(start_layer):
        _schedule_prefetch(start_layer)

    from safetensors import safe_open
    from kimi_layer_engine import rms_norm

    for l in range(start_layer, n_layers_run):
        tl = time.time()
        # Wait for current layer's raw expert shard (if MoE), and IMMEDIATELY kick off l+1 prefetch!
        raw_shard_path: Optional[Path] = None
        if cfg.is_moe_layer(l):
            if prefetch_fut is not None and prefetch_layer == l:
                raw_shard_path = prefetch_fut.result()
                prefetch_fut = None
                prefetch_layer = None
            else:
                raw_shard_path = download_full_shard_raw(
                    root, l, max_workers=max_dl_workers, roll_dir_override=roll_dir_override
                )
            _schedule_prefetch(l + 1)
        else:
            _schedule_prefetch(l + 1)

        t_dl_done = time.time()
        sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        sw = {k: v.to(device=device, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw_cpu.items()}
        del sw_cpu

        pre = f"language_model.model.layers.{l}"
        writes_block = (l % cfg.attn_res_block_size == 0)

        # ---- 1. Flat AttnRes read before Attention ----
        if nvb == 0:
            prefix_cur = pending_flat
            if writes_block:
                bank_flat[:, 0, :].copy_(prefix_cur)
                nvb = 1
                prefix_flat = None
            else:
                prefix_flat = prefix_cur
            h_attn_in = rms_norm(prefix_cur, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
            attn_res_probs_mean = [1.0]
        else:
            prefix_cur = pending_flat if prefix_flat is None else (prefix_flat + pending_flat)
            rows = torch.cat([bank_flat[:, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)  # [N, nvb+1, H]
            n_rows = rms_norm(rows, sw[f"{pre}.self_attention_res_norm.weight"], eps=cfg.rms_norm_eps)
            scores = F.linear(n_rows.float(), sw[f"{pre}.self_attention_res_proj.weight"].float()).squeeze(-1)
            probs = torch.softmax(scores, dim=-1)
            mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
            attn_res_probs_mean = probs.mean(dim=0).detach().cpu().tolist()
            if writes_block:
                bank_flat[:, nvb, :].copy_(prefix_cur)
                nvb += 1
                prefix_flat = None
            else:
                prefix_flat = prefix_cur
            h_attn_in = rms_norm(mixed, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
            del rows, n_rows, scores, probs, mixed

        # Optional replay checkpoint save (saves exact pre-attention & pre-MLP highway inputs!)
        save_this_replay = (
            (save_replay_mode == "all93")
            or (save_replay_mode == "probe24" and l in probe24_set)
        )

        # ---- 2. Exact Strictly-Causal Batched Self-Attention (right-padded -> 0.0 identical on valid tokens!) ----
        attn_out_flat = torch.empty_like(h_attn_in)
        head_norm_flat = torch.empty((total_valid_toks, cfg.num_attention_heads), dtype=torch.float32, device=device)

        # Sort sequences by length, pad to uniform fixed T_sub=max_T so Triton FLA compiles ONCE for 1 shape!
        order_by_len = sorted(range(n_seqs), key=lambda i: lengths[i])
        attn_bs = 96
        for b0 in range(0, n_seqs, attn_bs):
            sub = order_by_len[b0 : b0 + attn_bs]
            B_sub = len(sub)
            T_sub = max_T if use_fla else max(lengths[i] for i in sub)
            h_b = torch.zeros((B_sub, T_sub, cfg.hidden_size), dtype=dtype, device=device)
            for j, i in enumerate(sub):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                h_b[j, : (s1 - s0)].copy_(h_attn_in[s0:s1])
            if cfg.is_dsa_layer(l):
                out_b, hn_b = run_gated_dsa_attention(h_b, sw, pre, cfg, return_per_head_out=True)
            else:
                out_b, hn_b = run_kda_attention(h_b, sw, pre, cfg, use_fla=use_fla, return_per_head_out=True)
            for j, i in enumerate(sub):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                L_i = s1 - s0
                attn_out_flat[s0:s1].copy_(out_b[j, :L_i])
                head_norm_flat[s0:s1].copy_(hn_b[j, :L_i])
            del h_b, out_b, hn_b

        pending_flat = attn_out_flat

        # ---- 3. Flat AttnRes read before MLP/MoE ----
        prefix_cur = pending_flat if prefix_flat is None else (prefix_flat + pending_flat)
        rows = torch.cat([bank_flat[:, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)
        n_rows = rms_norm(rows, sw[f"{pre}.mlp_res_norm.weight"], eps=cfg.rms_norm_eps)
        scores = F.linear(n_rows.float(), sw[f"{pre}.mlp_res_proj.weight"].float()).squeeze(-1)
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
        mlp_res_probs_mean = probs.mean(dim=0).detach().cpu().tolist()
        prefix_flat = prefix_cur
        h_mlp_in = rms_norm(mixed, sw[f"{pre}.post_attention_layernorm.weight"], eps=cfg.rms_norm_eps)
        del rows, n_rows, scores, probs, mixed

        if save_this_replay:
            rp = replay_dir / f"layer_{l:03d}_inputs.pt"
            if not rp.exists():
                tmp_rp = rp.with_suffix(".pt.tmp")
                torch.save({"h_attn_in": h_attn_in.half().cpu(), "h_mlp_in": h_mlp_in.half().cpu()}, str(tmp_rp))
                os.replace(tmp_rp, rp)

        # ---- 4. Dense MLP (L0) or Exact LatentMoE (L1..92) ----
        attn_norm_np = attn_out_flat.float().norm(dim=-1).cpu().numpy()
        head_norm_np = head_norm_flat.cpu().numpy()  # [N_tok, 96]

        telem_payload: Dict[str, Any] = {
            "layer": l,
            "kind": "dsa" if cfg.is_dsa_layer(l) else "kda",
            "attn_res_probs_mean": attn_res_probs_mean,
            "mlp_res_probs_mean": mlp_res_probs_mean,
        }

        # Aggregate per-head write norms by (Ring=6, Half=2) for both All tokens and Final answer token!
        head_ring_all = np.zeros((6, 2, cfg.num_attention_heads), dtype=np.float64)
        head_ring_fin = np.zeros((6, 2, cfg.num_attention_heads), dtype=np.float64)
        attn_energy_all = np.zeros((6, 2), dtype=np.float64)
        attn_energy_fin = np.zeros((6, 2), dtype=np.float64)
        for ri in range(6):
            for hi in range(2):
                m_all = (flat_ring == ri) & (flat_half == hi)
                m_fin = m_all & flat_is_final
                head_ring_all[ri, hi] = head_norm_np[m_all].mean(axis=0)
                head_ring_fin[ri, hi] = head_norm_np[m_fin].mean(axis=0)
                attn_energy_all[ri, hi] = float(attn_norm_np[m_all].mean())
                attn_energy_fin[ri, hi] = float(attn_norm_np[m_fin].mean())

        telem_payload["head_ring_all"] = head_ring_all.astype(np.float32)
        telem_payload["head_ring_fin"] = head_ring_fin.astype(np.float32)
        telem_payload["attn_energy_all"] = attn_energy_all.astype(np.float32)
        telem_payload["attn_energy_fin"] = attn_energy_fin.astype(np.float32)

        if cfg.is_moe_layer(l):
            assert raw_shard_path is not None
            with safe_open(str(raw_shard_path), framework="pt", device="cpu") as st_h:
                exp_loader = make_safetensors_expert_loader(st_h, l, device, dtype)
                mlp_out_3d, moe_t = run_latent_moe(
                    h_mlp_in.unsqueeze(0), sw, exp_loader, pre, cfg, record_telemetry=True
                )
            mlp_out_flat = mlp_out_3d.squeeze(0)

            # Aggregate complete MoE telemetry per (Ring=6, Half=2) for All & Final tokens!
            topk_idx_np = moe_t["topk_idx"].numpy()   # [N_tok, 16]
            topk_w_np = moe_t["topk_w"].numpy()       # [N_tok, 16]
            sh_norm_np = moe_t["shared_out_norm"].cpu().numpy()
            rt_norm_np = moe_t["routed_out_norm"].cpu().numpy()
            sh_rt_cos_np = moe_t["shared_routed_cos"].cpu().numpy()
            sh_act_abs_np = moe_t["shared_act_abs"].cpu().numpy()  # [N_tok, 6144]
            mlp_norm_np = mlp_out_flat.float().norm(dim=-1).cpu().numpy()

            exp_wmass_all = np.zeros((6, 2, cfg.num_experts), dtype=np.float64)
            exp_count_all = np.zeros((6, 2, cfg.num_experts), dtype=np.int32)
            exp_wmass_fin = np.zeros((6, 2, cfg.num_experts), dtype=np.float64)
            exp_count_fin = np.zeros((6, 2, cfg.num_experts), dtype=np.int32)
            shared_sw_all = np.zeros((6, 2, 6144), dtype=np.float32)
            shared_sw_fin = np.zeros((6, 2, 6144), dtype=np.float32)
            sh_energy_all = np.zeros((6, 2), dtype=np.float32)
            rt_energy_all = np.zeros((6, 2), dtype=np.float32)
            sh_energy_fin = np.zeros((6, 2), dtype=np.float32)
            rt_energy_fin = np.zeros((6, 2), dtype=np.float32)
            cos_sr_all = np.zeros((6, 2), dtype=np.float32)
            cos_sr_fin = np.zeros((6, 2), dtype=np.float32)
            mlp_energy_all = np.zeros((6, 2), dtype=np.float32)

            for ri in range(6):
                for hi in range(2):
                    m_all = (flat_ring == ri) & (flat_half == hi)
                    m_fin = m_all & flat_is_final
                    np.add.at(exp_wmass_all[ri, hi], topk_idx_np[m_all].reshape(-1), topk_w_np[m_all].reshape(-1))
                    np.add.at(exp_count_all[ri, hi], topk_idx_np[m_all].reshape(-1), 1)
                    np.add.at(exp_wmass_fin[ri, hi], topk_idx_np[m_fin].reshape(-1), topk_w_np[m_fin].reshape(-1))
                    np.add.at(exp_count_fin[ri, hi], topk_idx_np[m_fin].reshape(-1), 1)
                    shared_sw_all[ri, hi] = sh_act_abs_np[m_all].mean(axis=0)
                    shared_sw_fin[ri, hi] = sh_act_abs_np[m_fin].mean(axis=0)
                    sh_energy_all[ri, hi] = float(sh_norm_np[m_all].mean())
                    rt_energy_all[ri, hi] = float(rt_norm_np[m_all].mean())
                    sh_energy_fin[ri, hi] = float(sh_norm_np[m_fin].mean())
                    rt_energy_fin[ri, hi] = float(rt_norm_np[m_fin].mean())
                    cos_sr_all[ri, hi] = float(sh_rt_cos_np[m_all].mean())
                    cos_sr_fin[ri, hi] = float(sh_rt_cos_np[m_fin].mean())
                    mlp_energy_all[ri, hi] = float(mlp_norm_np[m_all].mean())

            telem_payload.update({
                "n_unique_experts": int(moe_t["n_unique_experts"]),
                "exp_wmass_all": exp_wmass_all.astype(np.float32),
                "exp_count_all": exp_count_all,
                "exp_wmass_fin": exp_wmass_fin.astype(np.float32),
                "exp_count_fin": exp_count_fin,
                "shared_sw_all": shared_sw_all,
                "shared_sw_fin": shared_sw_fin,
                "sh_energy_all": sh_energy_all,
                "rt_energy_all": rt_energy_all,
                "sh_energy_fin": sh_energy_fin,
                "rt_energy_fin": rt_energy_fin,
                "cos_sr_all": cos_sr_all,
                "cos_sr_fin": cos_sr_fin,
                "mlp_energy_all": mlp_energy_all,
            })
            del moe_t, topk_idx_np, topk_w_np, sh_act_abs_np

            # Rolling delete raw shard immediately to keep /tmp/gpu_scratch lean!
            if rolling_delete and raw_shard_path.exists():
                try:
                    raw_shard_path.unlink()
                except OSError:
                    pass
        else:
            mlp_out_flat = run_dense_mlp(h_mlp_in.unsqueeze(0), sw, pre, cfg).squeeze(0)
            mlp_norm_np = mlp_out_flat.float().norm(dim=-1).cpu().numpy()
            telem_payload["mlp_energy_all"] = np.array(
                [[float(mlp_norm_np[(flat_ring == ri) & (flat_half == hi)].mean()) for hi in range(2)] for ri in range(6)],
                dtype=np.float32,
            )

        pending_flat = mlp_out_flat

        # Save atomic per-layer telemetry (< 5 MiB!)
        tp = telem_dir / f"layer_{l:03d}_telem.pt"
        tmp_tp = tp.with_suffix(".pt.tmp")
        torch.save(telem_payload, str(tmp_tp))
        os.replace(tmp_tp, tp)

        # Periodic stream checkpoint for lossless --resume (every 6 layers & final layer)
        if (l + 1) % 6 == 0 or l == n_layers_run - 1:
            cp = ckpt_dir / f"stream_after_layer_{l:03d}.pt"
            tmp_cp = cp.with_suffix(".pt.tmp")
            torch.save({
                "layer_done": l,
                "nvb": nvb,
                "bank": bank_flat.cpu(),
                "prefix_sum": None if prefix_flat is None else prefix_flat.cpu(),
                "pending": pending_flat.cpu(),
            }, str(tmp_cp))
            os.replace(tmp_cp, cp)
            # Clean older stream checkpoints to keep disk lean
            for old_l in range(0, l):
                old_cp = ckpt_dir / f"stream_after_layer_{old_l:03d}.pt"
                if old_cp.exists():
                    old_cp.unlink()

        del sw, h_attn_in, h_mlp_in, attn_out_flat, head_norm_flat, mlp_out_flat
        if device.type == "cuda":
            torch.cuda.empty_cache()

        sh_str = ""
        if cfg.is_moe_layer(l):
            sh_e = float(telem_payload["sh_energy_all"].mean())
            rt_e = float(telem_payload["rt_energy_all"].mean())
            sh_str = f" uniqE={telem_payload['n_unique_experts']}/896 sh/rt={sh_e:.2f}/{rt_e:.2f}"
        print(
            f"[stage2] layer {l:02d}/{n_layers_run-1} ({telem_payload['kind']}){sh_str} "
            f"dl={t_dl_done-tl:.1f}s compute={time.time()-t_dl_done:.1f}s elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    dl_executor.shutdown(wait=False)

    # ---- 5. Final Readout & Untouched 288-Prompt Accuracy (if full 93 layers ran) ----
    baseline_eval: Dict[str, Any] = {}
    if n_layers_run == cfg.num_hidden_layers:
        fin_pos_t = torch.tensor(final_tok_positions, dtype=torch.long, device=device)
        prefix_cur = pending_flat[fin_pos_t] if prefix_flat is None else (prefix_flat[fin_pos_t] + pending_flat[fin_pos_t])
        rows = torch.cat([bank_flat[fin_pos_t, :nvb, :], prefix_cur.unsqueeze(1)], dim=1)
        out_res_norm = eh["language_model.model.output_attn_res_norm.weight"].to(device=device, dtype=dtype)
        out_res_proj = eh["language_model.model.output_attn_res_proj.weight"].to(device=device, dtype=dtype)
        final_norm = eh["language_model.model.norm.weight"].to(device=device, dtype=dtype)
        lm_head_w = eh["language_model.lm_head.weight"].to(device=device, dtype=dtype)

        n_rows = rms_norm(rows, out_res_norm, eps=cfg.rms_norm_eps)
        scores = F.linear(n_rows.float(), out_res_proj.float()).squeeze(-1)
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
        h_final = rms_norm(mixed, final_norm, eps=cfg.rms_norm_eps)
        logits = F.linear(h_final, lm_head_w).float()  # [288, V]
        logp = F.log_softmax(logits, dim=-1)
        top1_ids = logits.argmax(dim=-1).cpu().tolist()

        per_ring_acc: Dict[str, Dict[str, Any]] = {}
        sample_preds: List[Dict[str, Any]] = []
        for ri, rname in enumerate(RINGS):
            idxs = [i for i in range(n_seqs) if ring_idx_per_seq[i] == ri]
            hits = 0
            lps = []
            for i in idxs:
                pred_str = tok.decode([top1_ids[i]]).strip().lower()
                exp_str = suite[i]["answer"].strip().lower()
                hit = (pred_str != "" and (exp_str.startswith(pred_str) or pred_str.startswith(exp_str)))
                hits += int(hit)
                if ans_first_tok_per_seq[i] >= 0:
                    lps.append(float(logp[i, ans_first_tok_per_seq[i]].item()))
                if len(sample_preds) < 24 and (i % 12 == 0):
                    sample_preds.append({
                        "id": suite[i]["id"],
                        "ring": rname,
                        "expected": suite[i]["answer"].strip(),
                        "top1": tok.decode([top1_ids[i]]),
                        "hit": bool(hit),
                    })
            per_ring_acc[rname] = {
                "n": len(idxs),
                "top1_prefix_acc": round(hits / max(1, len(idxs)), 4),
                "mean_target_logp": round(float(np.mean(lps)) if lps else 0.0, 4),
            }
        baseline_eval = {"per_ring": per_ring_acc, "samples": sample_preds}
        print("[stage2] Untouched 288-prompt baseline:", json.dumps(per_ring_acc, indent=2), flush=True)

    # ---- 6. Compile Complete 4-Ring Nested Onion & MoE Collapse Anatomy Report ----
    summary = compile_anatomy_report(kimi_root, out_path, n_layers_run, baseline_eval)
    return summary


def compile_anatomy_report(
    kimi_root: str,
    out_path: Path,
    n_layers_run: int,
    baseline_eval: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate all per-layer telemetry into the complete MoE Collapse + 4-Ring Onion verdict."""
    telem_dir = out_path / "layer_telem"
    cfg = KimiK31Config()
    moe_layers = [l for l in range(1, n_layers_run)]
    n_moe = len(moe_layers)

    # Load all MoE layers' routing tensors [n_moe, 6, 2, 896], heads [n_layers_run, 6, 2, 96], shared [n_moe, 6, 2, 6144]
    exp_w_all = np.zeros((n_moe, 6, 2, cfg.num_experts), dtype=np.float64)
    exp_w_fin = np.zeros((n_moe, 6, 2, cfg.num_experts), dtype=np.float64)
    exp_c_all = np.zeros((n_moe, 6, 2, cfg.num_experts), dtype=np.int64)
    exp_c_fin = np.zeros((n_moe, 6, 2, cfg.num_experts), dtype=np.int64)
    head_all = np.zeros((n_layers_run, 6, 2, cfg.num_attention_heads), dtype=np.float64)
    head_fin = np.zeros((n_layers_run, 6, 2, cfg.num_attention_heads), dtype=np.float64)
    shared_all = np.zeros((n_moe, 6, 2, 6144), dtype=np.float32)
    shared_fin = np.zeros((n_moe, 6, 2, 6144), dtype=np.float32)

    attn_e_all = np.zeros((n_layers_run, 6, 2), dtype=np.float64)
    sh_e_all = np.zeros((n_moe, 6, 2), dtype=np.float64)
    rt_e_all = np.zeros((n_moe, 6, 2), dtype=np.float64)
    sh_e_fin = np.zeros((n_moe, 6, 2), dtype=np.float64)
    rt_e_fin = np.zeros((n_moe, 6, 2), dtype=np.float64)
    cos_sr_all = np.zeros((n_moe, 6, 2), dtype=np.float64)

    for l in range(n_layers_run):
        t = torch.load(str(telem_dir / f"layer_{l:03d}_telem.pt"), map_location="cpu", weights_only=False)
        head_all[l] = t["head_ring_all"]
        head_fin[l] = t["head_ring_fin"]
        attn_e_all[l] = t["attn_energy_all"]
        if l >= 1:
            m = l - 1
            exp_w_all[m] = t["exp_wmass_all"]
            exp_w_fin[m] = t["exp_wmass_fin"]
            exp_c_all[m] = t["exp_count_all"]
            exp_c_fin[m] = t["exp_count_fin"]
            shared_all[m] = t["shared_sw_all"]
            shared_fin[m] = t["shared_sw_fin"]
            sh_e_all[m] = t["sh_energy_all"]
            rt_e_all[m] = t["rt_energy_all"]
            sh_e_fin[m] = t["sh_energy_fin"]
            rt_e_fin[m] = t["rt_energy_fin"]
            cos_sr_all[m] = t["cos_sr_all"]

    # 1. Shared vs. Routed vs. Attention Energy Split per Ring
    energy_split: Dict[str, Any] = {}
    for ri, rname in enumerate(RINGS):
        a_m = float(attn_e_all[1:, ri].mean())
        s_m = float(sh_e_all[:, ri].mean())
        r_m = float(rt_e_all[:, ri].mean())
        s_f = float(sh_e_fin[:, ri].mean())
        r_f = float(rt_e_fin[:, ri].mean())
        c_m = float(cos_sr_all[:, ri].mean())
        energy_split[rname] = {
            "all_tokens": {
                "attn_norm": round(a_m, 4),
                "shared_expert_norm": round(s_m, 4),
                "routed_expert_norm": round(r_m, 4),
                "shared_share_of_mlp_pct": round(100.0 * s_m / max(1e-12, s_m + r_m), 2),
                "shared_routed_cos": round(c_m, 4),
            },
            "final_answer_token": {
                "shared_expert_norm": round(s_f, 4),
                "routed_expert_norm": round(r_f, 4),
                "shared_share_of_mlp_pct": round(100.0 * s_f / max(1e-12, s_f + r_f), 2),
            },
        }

    # 2. MoE Concentration & Effective Expert Count Curves per Ring (All tokens & Final answer token!)
    def _ring_concentration(w_arr: np.ndarray, c_arr: np.ndarray) -> Dict[str, Any]:
        # w_arr: [n_moe, 6, 2, 896]
        res: Dict[str, Any] = {}
        for ri, rname in enumerate(RINGS):
            w_tot = w_arr[:, ri, 0, :] + w_arr[:, ri, 1, :]  # [n_moe, 896]
            c_tot = c_arr[:, ri, 0, :] + c_arr[:, ri, 1, :]
            eff_n = [_effective_count(w_tot[m]) for m in range(n_moe)]
            k50 = [_topk_cover_count(w_tot[m], 0.50) for m in range(n_moe)]
            k80 = [_topk_cover_count(w_tot[m], 0.80) for m in range(n_moe)]
            k90 = [_topk_cover_count(w_tot[m], 0.90) for m in range(n_moe)]
            k95 = [_topk_cover_count(w_tot[m], 0.95) for m in range(n_moe)]
            k99 = [_topk_cover_count(w_tot[m], 0.99) for m in range(n_moe)]
            k100 = [int((c_tot[m] > 0).sum()) for m in range(n_moe)]
            # Split-half stability (Half A vs Half B weighted cosine across layers)
            sh_cos = [_cosine_vec(w_arr[m, ri, 0], w_arr[m, ri, 1]) for m in range(n_moe)]
            res[rname] = {
                "eff_experts_mean": round(float(np.mean(eff_n)), 2),
                "eff_experts_early_1_30": round(float(np.mean(eff_n[:30])), 2) if n_moe >= 30 else None,
                "eff_experts_mid_31_61": round(float(np.mean(eff_n[30:61])), 2) if n_moe >= 61 else None,
                "eff_experts_late_62_92": round(float(np.mean(eff_n[61:])), 2) if n_moe >= 62 else None,
                "cover_50pct_mean": round(float(np.mean(k50)), 2),
                "cover_80pct_mean": round(float(np.mean(k80)), 2),
                "cover_90pct_mean": round(float(np.mean(k90)), 2),
                "cover_95pct_mean": round(float(np.mean(k95)), 2),
                "cover_99pct_mean": round(float(np.mean(k99)), 2),
                "nonzero_100pct_mean": round(float(np.mean(k100)), 2),
                "split_half_cos_mean": round(float(np.mean(sh_cos)), 4),
            }
        # Union of Ring 1A + 1B (Pure Abstract Reasoning + Open-Book) vs ALL 6 Rings!
        w_r1 = (w_arr[:, 0].sum(axis=1) + w_arr[:, 1].sum(axis=1))  # [n_moe, 896]
        c_r1 = (c_arr[:, 0].sum(axis=1) + c_arr[:, 1].sum(axis=1))
        w_r12 = w_r1 + w_arr[:, 2].sum(axis=1)
        c_r12 = c_r1 + c_arr[:, 2].sum(axis=1)
        w_all6 = w_arr.sum(axis=(1, 2))
        c_all6 = c_arr.sum(axis=(1, 2))
        for tag, ww, cc in (("UNION_ring1_abstract_openbook", w_r1, c_r1), ("UNION_ring1_plus_math", w_r12, c_r12), ("UNION_all_6_rings", w_all6, c_all6)):
            res[tag] = {
                "eff_experts_mean": round(float(np.mean([_effective_count(ww[m]) for m in range(n_moe)])), 2),
                "cover_80pct_mean": round(float(np.mean([_topk_cover_count(ww[m], 0.80) for m in range(n_moe)])), 2),
                "cover_95pct_mean": round(float(np.mean([_topk_cover_count(ww[m], 0.95) for m in range(n_moe)])), 2),
                "cover_99pct_mean": round(float(np.mean([_topk_cover_count(ww[m], 0.99) for m in range(n_moe)])), 2),
                "nonzero_100pct_mean": round(float(np.mean([int((cc[m] > 0).sum()) for m in range(n_moe)])), 2),
            }
        return res

    # 3. Cross-Ring 6x6 Overlap Matrix (Half A of Ring i vs Half B of Ring j -> apples-to-apples diagonal ceiling!)
    def _cross_ring_matrix(arr_6_2_d: np.ndarray, *, center_across_rings: bool = False) -> Dict[str, Any]:
        # arr_6_2_d: [L, 6, 2, D]
        L_dim = arr_6_2_d.shape[0]
        mat = np.zeros((6, 6), dtype=np.float64)
        for m in range(L_dim):
            A = arr_6_2_d[m, :, 0, :].astype(np.float64)  # [6, D]
            B = arr_6_2_d[m, :, 1, :].astype(np.float64)  # [6, D]
            if center_across_rings:
                A = A - A.mean(axis=0, keepdims=True)
                B = B - B.mean(axis=0, keepdims=True)
            for i in range(6):
                for j in range(6):
                    mat[i, j] += _cosine_vec(A[i], B[j])
        mat /= max(1, L_dim)
        return {
            "rings": list(RINGS),
            "halfA_vs_halfB_cosine": [[round(float(mat[i, j]), 4) for j in range(6)] for i in range(6)],
        }

    # 4. Natural Exclusivity Census (How many experts fire ONLY on Ring 3/4 and NEVER on Ring 1A/1B?)
    c_r1_tot = exp_c_all[:, 0].sum(axis=1) + exp_c_all[:, 1].sum(axis=1)  # [n_moe, 896]
    c_r2_tot = exp_c_all[:, 2].sum(axis=1)
    c_r3_tot = exp_c_all[:, 3].sum(axis=1)
    c_r4_tot = exp_c_all[:, 4].sum(axis=1)
    c_all_tot = exp_c_all.sum(axis=(1, 2))

    # Also on Final Answer Token (where retrieval/decision peaks!)
    f_r1_tot = exp_c_fin[:, 0].sum(axis=1) + exp_c_fin[:, 1].sum(axis=1)
    f_r3_tot = exp_c_fin[:, 3].sum(axis=1)
    f_r4_tot = exp_c_fin[:, 4].sum(axis=1)
    f_all_tot = exp_c_fin.sum(axis=(1, 2))

    tot_exp_slots = int(n_moe * cfg.num_experts)
    exclusivity = {
        "total_expert_slots": tot_exp_slots,
        "all_tokens": {
            "fired_on_any_ring": int((c_all_tot > 0).sum()),
            "fired_on_ring1_abstract_openbook": int((c_r1_tot > 0).sum()),
            "zero_fire_on_ring1_pct": round(100.0 * float((c_r1_tot == 0).sum()) / tot_exp_slots, 2),
            "ring3_coding_only_vs_ring1": int(((c_r3_tot > 0) & (c_r1_tot == 0)).sum()),
            "ring4_trivia_only_vs_ring1": int(((c_r4_tot > 0) & (c_r1_tot == 0)).sum()),
            "ring2_math_only_vs_ring1": int(((c_r2_tot > 0) & (c_r1_tot == 0)).sum()),
        },
        "final_answer_token": {
            "fired_on_any_ring": int((f_all_tot > 0).sum()),
            "fired_on_ring1_abstract_openbook": int((f_r1_tot > 0).sum()),
            "zero_fire_on_ring1_pct": round(100.0 * float((f_r1_tot == 0).sum()) / tot_exp_slots, 2),
            "ring3_coding_only_vs_ring1": int(((f_r3_tot > 0) & (f_r1_tot == 0)).sum()),
            "ring4_trivia_only_vs_ring1": int(((f_r4_tot > 0) & (f_r1_tot == 0)).sum()),
        },
    }

    # 5. Depth Profile (per-layer effective experts & Ring-1 vs Ring-4 divergence across all 92 MoE layers!)
    depth_profile: List[Dict[str, Any]] = []
    for m in range(n_moe):
        l = m + 1
        w1 = exp_w_fin[m, 0].sum(axis=0) + exp_w_fin[m, 1].sum(axis=0)
        w3 = exp_w_fin[m, 3].sum(axis=0)
        w4 = exp_w_fin[m, 4].sum(axis=0)
        depth_profile.append({
            "layer": l,
            "kind": "dsa" if cfg.is_dsa_layer(l) else "kda",
            "sh_share_pct_r1": round(100.0 * float(sh_e_fin[m, 0].mean()) / max(1e-12, float(sh_e_fin[m, 0].mean() + rt_e_fin[m, 0].mean())), 2),
            "sh_share_pct_r4": round(100.0 * float(sh_e_fin[m, 4].mean()) / max(1e-12, float(sh_e_fin[m, 4].mean() + rt_e_fin[m, 4].mean())), 2),
            "eff_exp_fin_r1": round(_effective_count(w1), 2),
            "eff_exp_fin_r3": round(_effective_count(w3), 2),
            "eff_exp_fin_r4": round(_effective_count(w4), 2),
            "cos_fin_r1_vs_r3": round(_cosine_vec(w1, w3), 4),
            "cos_fin_r1_vs_r4": round(_cosine_vec(w1, w4), 4),
            "cos_fin_r3_vs_r4": round(_cosine_vec(w3, w4), 4),
        })

    # 6. Out-of-Sample Pure-Weight Stage-1 Grading (if stage1_xray exists!)
    stage1_grade: Dict[str, Any] = {}
    s1_dir = Path(kimi_root) / "stage1_xray"
    if (s1_dir / "stage1_routers.npz").exists() and (s1_dir / "stage1_heads.npz").exists():
        s1_r = np.load(s1_dir / "stage1_routers.npz")
        s1_h = np.load(s1_dir / "stage1_heads.npz")

        # Build strictly disjoint Half-B continuous contrast: log((w_ring4 + eps) / (w_ring1a + eps)) on active experts!
        # Plus Half-A vs Half-B real oracle ceiling!
        eps = 1e-4
        r4_B = exp_w_all[:, 4, 1, :]
        r1_B = exp_w_all[:, 0, 1, :]
        r3_B = exp_w_all[:, 3, 1, :]
        r4_A = exp_w_all[:, 4, 0, :]
        r1_A = exp_w_all[:, 0, 0, :]
        r3_A = exp_w_all[:, 3, 0, :]

        # Evaluate on experts that fired on at least 1 token in Half B (avoid 0/0 noise)
        active_14 = ((r4_B + r1_B) > 0)
        y_14_B = np.log((r4_B[active_14] + eps) / (r1_B[active_14] + eps))
        y_14_A = np.log((r4_A[active_14] + eps) / (r1_A[active_14] + eps))
        # Binary top/bottom 25% of Half-B trivia-vs-abstract experts
        q75, q25 = np.quantile(y_14_B, 0.75), np.quantile(y_14_B, 0.25)
        keep_bin = (y_14_B >= q75) | (y_14_B <= q25)
        lbl_14 = (y_14_B[keep_bin] >= q75).astype(np.int32)

        router_feats = {}
        for fk in ("norm", "e_bias", "emb_top16_cos", "emb_kurt", "lm_top16_cos", "lm_kurt",
                   "latent_down_capture", "shared_gate_capture", "shared_up_capture", "top1_twin_cos"):
            arr = s1_r[fk][1 : 1 + n_moe][active_14]
            router_feats[fk] = {
                "auroc_r4_vs_r1a_halfB": round(_auroc_binary(arr[keep_bin], lbl_14), 4),
                "spearman_r4_vs_r1a_halfB": round(_spearman_corr(arr, y_14_B), 4),
            }
        oracle_14_auroc = _auroc_binary(y_14_A[keep_bin], lbl_14)
        oracle_14_rho = _spearman_corr(y_14_A, y_14_B)

        # Also grade Stage-1 Heads predicting Ring 4 (Trivia) vs Ring 1A (Abstract) on Half B!
        h_r4_B = head_fin[:, 4, 1, :]
        h_r1_B = head_fin[:, 0, 1, :]
        h_r4_A = head_fin[:, 4, 0, :]
        h_r1_A = head_fin[:, 0, 0, :]
        hy_B = np.log((h_r4_B + 1e-6) / (h_r1_B + 1e-6)).reshape(-1)
        hy_A = np.log((h_r4_A + 1e-6) / (h_r1_A + 1e-6)).reshape(-1)
        hq75, hq25 = np.quantile(hy_B, 0.75), np.quantile(hy_B, 0.25)
        hkeep = (hy_B >= hq75) | (hy_B <= hq25)
        hlbl = (hy_B[hkeep] >= hq75).astype(np.int32)

        head_feats = {}
        for fk in ("o_erank", "o_frob", "qk_self_align", "v_erank", "o_lm_top16_cos", "o_lm_kurt", "v_emb_top16_cos", "prev_h2h_in_max"):
            arr = s1_h[fk][:n_layers_run].reshape(-1)
            head_feats[fk] = {
                "auroc_r4_vs_r1a_halfB": round(_auroc_binary(arr[hkeep], hlbl), 4),
                "spearman_r4_vs_r1a_halfB": round(_spearman_corr(arr, hy_B), 4),
            }

        stage1_grade = {
            "routers_r4_trivia_vs_r1a_abstract": {
                "n_active_experts_halfB": int(active_14.sum()),
                "split_half_oracle_auroc": round(oracle_14_auroc, 4),
                "split_half_oracle_spearman": round(oracle_14_rho, 4),
                "pure_weight_features": router_feats,
            },
            "heads_r4_trivia_vs_r1a_abstract": {
                "n_heads": int(len(hy_B)),
                "split_half_oracle_auroc": round(_auroc_binary(hy_A[hkeep], hlbl), 4),
                "split_half_oracle_spearman": round(_spearman_corr(hy_A, hy_B), 4),
                "pure_weight_features": head_feats,
            },
        }

    # Save compact aggregated routing & head ledger (< 25 MiB!) for Sprint-2 instant exploration
    np.savez_compressed(
        out_path / "stage2_4ring_ledger.npz",
        exp_w_all=exp_w_all.astype(np.float32),
        exp_w_fin=exp_w_fin.astype(np.float32),
        exp_c_all=exp_c_all.astype(np.int32),
        exp_c_fin=exp_c_fin.astype(np.int32),
        head_all=head_all.astype(np.float32),
        head_fin=head_fin.astype(np.float32),
        attn_e_all=attn_e_all.astype(np.float32),
        sh_e_all=sh_e_all.astype(np.float32),
        rt_e_all=rt_e_all.astype(np.float32),
        sh_e_fin=sh_e_fin.astype(np.float32),
        rt_e_fin=rt_e_fin.astype(np.float32),
    )

    summary = {
        "n_layers_run": n_layers_run,
        "rings": list(RINGS),
        "baseline_288_eval": baseline_eval,
        "energy_split_by_ring": energy_split,
        "moe_concentration_all_tokens": _ring_concentration(exp_w_all, exp_c_all),
        "moe_concentration_final_answer_token": _ring_concentration(exp_w_fin, exp_c_fin),
        "cross_ring_overlap_routed_experts_all_raw": _cross_ring_matrix(exp_w_all, center_across_rings=False),
        "cross_ring_overlap_routed_experts_all_centered": _cross_ring_matrix(exp_w_all, center_across_rings=True),
        "cross_ring_overlap_routed_experts_final_raw": _cross_ring_matrix(exp_w_fin, center_across_rings=False),
        "cross_ring_overlap_routed_experts_final_centered": _cross_ring_matrix(exp_w_fin, center_across_rings=True),
        "cross_ring_overlap_heads_final_centered": _cross_ring_matrix(head_fin, center_across_rings=True),
        "cross_ring_overlap_shared_switches_final_centered": _cross_ring_matrix(shared_fin, center_across_rings=True),
        "exclusivity_census": exclusivity,
        "stage1_pure_weight_out_of_sample_grade": stage1_grade,
        "depth_profile": depth_profile,
        "ledger_mib": round((out_path / "stage2_4ring_ledger.npz").stat().st_size / (1024**2), 3),
    }
    (out_path / "stage2_four_ring_anatomy.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[stage2] Anatomy report written ->", out_path / "stage2_four_ring_anatomy.json", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/kimi_k31_lab/stage2_anatomy")
    ap.add_argument("--keep_raw", action="store_true", help="Do not delete raw 16GB shards after each layer")
    ap.add_argument("--replay_mode", choices=["none", "probe24", "all93"], default="probe24")
    ap.add_argument("--use_fla", action="store_true", help="Enable Triton FLA chunk_kda (default False for <=45-token prompts)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_layers", type=int, default=93)
    ap.add_argument("--compile_only", action="store_true")
    args = ap.parse_args()

    if args.compile_only:
        compile_anatomy_report(args.kimi_root, Path(args.out_dir), args.max_layers, {})
    else:
        run_stage2_audit(
            args.kimi_root,
            args.out_dir,
            rolling_delete=not args.keep_raw,
            save_replay_mode=args.replay_mode,
            use_fla=args.use_fla,
            max_dl_workers=args.workers,
            max_layers=args.max_layers,
        )


if __name__ == "__main__":
    main()
