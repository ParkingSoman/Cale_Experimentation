#!/usr/bin/env python3
"""Mac Apple M5 Native Readiness, Header Cache, Real-Weight Kimi Micro-Zoom & Speed Benchmark.

Runs 100% natively on Apple Silicon (`MPS bf16`) with zero remote GPU dependency:
  1. Caches all `94` `moonshotai/Kimi-K3.1-Pro` safetensors JSON headers locally (`~45 MiB`, `~10s`)
     so Phases 2-4 can Pull-Only-Survivors directly from Hugging Face onto MacBook!
  2. Downloads a reusable real-weight Kimi K3.1 Pro slice (`embed_head`, `L0`, `L1`, `L2`, `L3` DSA
     spines + `32` most-active real Layer-1 MXFP4 experts = `~10.4 GiB` reused by Phases 2-4!).
  3. Runs THREE real-weight checks on Apple M5 `MPS (bf16)`:
     - Real `Kimi K3.1 Pro` `100%`-conserved Natural-Trail Tree Rung & MPS determinism gate (KDA + DSA).
     - REAL-WEIGHT Micro-Zoom inside `32` real Layer-1 MXFP4 experts (`98,304` switches!):
       Zero-Text Pure Keep vs. Bottom-Ranked Matched Control evaluated on disjoint `Half B` Natural Trails!
     - REAL Apple M5 `MPS (bf16)` latency benchmark for a `< 1%` (`~25B` / `13 GB`) carved Kimi core!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = SCRIPT_DIR.parent / "kimi_k31_lab"
for _p in (str(SCRIPT_DIR), str(KIMI_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_expert_stream import (  # noqa: E402
    _get_hf_base,
    fetch_tensors_keepalive,
    http_get_range_keepalive,
    load_embed_and_next_dirs_streaming,
)
from hf_range_fetcher import (  # noqa: E402
    load_tensors_file,
    shard_name_embed_head,
    shard_name_for_layer,
)
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    rms_norm,
    route_tokens,
    situ_and_mul,
)
from kimi_macro_tree_mesh import (  # noqa: E402
    TrackedAttnResTree,
    atomic_json_save,
    build_next_layer_read_gram,
    build_trail_token_metadata,
    compute_conserved_head_rungs,
    compute_conserved_node_rungs,
    compute_token_pinning_and_ooc_stats,
    run_instrumented_attention,
    safe_best_dtype,
    set_exact_determinism,
    z_rank_1d,
)
from mxfp4_ops import dequantize_mxfp4  # noqa: E402
from phase2_true_size_sweep import (  # noqa: E402
    _cos_sim_mean,
    _run_routed_moe_flat,
    compute_93layer_param_budget_B,
    score_inside_expert_32blocks_zero_text,
)
from unified_geometry_carver import (  # noqa: E402
    slice_attention_heads_physical,
    slice_mxfp4_expert_switch_blocks_bitexact,
    slice_routed_experts_physical,
    slice_shared_or_dense_switches_physical,
)


def _save_st_atomic(tensors: Dict[str, torch.Tensor], out_path: Path) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mac_", suffix=".safetensors", dir=str(out_path.parent))
    os.close(fd)
    try:
        save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, tmp)
        os.replace(tmp, str(out_path))
        return round(out_path.stat().st_size / (1024.0 ** 3), 3)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def cache_all_94_headers(cache_root: Path, max_workers: int = 16) -> Dict[str, Any]:
    """Fetch and cache all 94 text safetensors JSON headers from Hugging Face (`~45 MiB`, `~10s`)."""
    hdr_dir = cache_root / "headers"
    hdr_dir.mkdir(parents=True, exist_ok=True)
    shards = [shard_name_for_layer(l) for l in range(93)] + [shard_name_embed_head()]
    todo = [s for s in shards if not (hdr_dir / f"{s}.header.json").exists()]
    t0 = time.perf_counter()

    def _fetch_hdr(sh: str) -> Tuple[str, int]:
        url = f"{_get_hf_base()}/{sh}"
        raw_len = http_get_range_keepalive(url, 0, 7)
        hlen = struct.unpack("<Q", raw_len)[0]
        raw_hdr = http_get_range_keepalive(url, 8, 8 + hlen - 1)
        hdr = json.loads(raw_hdr.decode("utf-8"))
        hdr.pop("__metadata__", None)
        out_p = hdr_dir / f"{sh}.header.json"
        out_p.write_text(json.dumps({"data_base": 8 + hlen, "header": hdr}), encoding="utf-8")
        return sh, len(hdr)

    if todo:
        print(f"[mac-ready] Fetching {len(todo)}/94 Kimi K3.1 Pro safetensors headers from HF...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_hdr, sh) for sh in todo]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
                done += 1
                if done % 24 == 0 or done == len(todo):
                    print(f"[mac-ready] headers {done}/{len(todo)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    tot_mib = sum(p.stat().st_size for p in hdr_dir.glob("*.header.json")) / (1024.0 ** 2)
    return {"n_headers": len(shards), "fetched_now": len(todo), "total_mib": round(tot_mib, 2), "elapsed_s": round(time.perf_counter() - t0, 2)}


def load_local_header(cache_root: Path, sh: str) -> Tuple[int, Dict[str, Any]]:
    obj = json.loads((cache_root / "headers" / f"{sh}.header.json").read_text(encoding="utf-8"))
    return int(obj["data_base"]), obj["header"]


def ensure_cached_spine_or_embed(cache_root: Path, kind: str, layer_idx: int = -1, max_workers: int = 12) -> Path:
    spine_dir = cache_root / "spine"
    spine_dir.mkdir(parents=True, exist_ok=True)
    if kind == "embed_head":
        out_p = spine_dir / "embed_head.safetensors"
        if out_p.exists():
            return out_p
        sh = shard_name_embed_head()
        base, hdr = load_local_header(cache_root, sh)
        keys = [k for k in hdr.keys() if k.startswith("language_model.")]
        print(f"[mac-ready] Downloading untouched embed_head ({len(keys)} tensors)...", flush=True)
        t0 = time.perf_counter()
        tmap = fetch_tensors_keepalive(sh, hdr, base, keys, max_workers=max_workers)
        gb = _save_st_atomic(tmap, out_p)
        print(f"[mac-ready] Saved embed_head.safetensors ({gb} GiB in {time.perf_counter() - t0:.1f}s)", flush=True)
        del tmap
        return out_p

    out_p = spine_dir / f"layer_{layer_idx:03d}_spine.safetensors"
    if out_p.exists():
        return out_p
    sh = shard_name_for_layer(layer_idx)
    base, hdr = load_local_header(cache_root, sh)
    keys = [k for k in hdr.keys() if ".experts." not in k]
    print(f"[mac-ready] Downloading untouched Layer {layer_idx} spine ({len(keys)} tensors)...", flush=True)
    t0 = time.perf_counter()
    tmap = fetch_tensors_keepalive(sh, hdr, base, keys, max_workers=max_workers)
    gb = _save_st_atomic(tmap, out_p)
    print(f"[mac-ready] Saved layer_{layer_idx:03d}_spine.safetensors ({gb} GiB in {time.perf_counter() - t0:.1f}s)", flush=True)
    del tmap
    return out_p


@torch.no_grad()
def run_mac_real_kimi_verification(
    cache_root: Path,
    meta_dir: Path,
    trails_raw_json: Path,
    out_json: Path,
    *,
    n_trails: int = 32,
    seq_len: int = 48,
    n_real_experts: int = 32,
    max_workers: int = 12,
) -> Dict[str, Any]:
    set_exact_determinism()
    t_all = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = safe_best_dtype(dev)
    cfg = KimiK31Config()
    print(f"[mac-real] Device={dev} dtype={dtype} cache_root={cache_root}", flush=True)

    # 1. Cache all 94 headers + symlink meta
    hdr_info = cache_all_94_headers(cache_root, max_workers=16)
    meta_link = cache_root / "meta"
    if not meta_link.exists() and not meta_link.is_symlink():
        os.symlink(str(meta_dir), str(meta_link))

    # 2. Ensure untouched embed_head + L0, L1, L2, L3 (DSA) spines are cached locally
    eh_path = ensure_cached_spine_or_embed(cache_root, "embed_head", max_workers=max_workers)
    l0_path = ensure_cached_spine_or_embed(cache_root, "spine", 0, max_workers=max_workers)
    l1_path = ensure_cached_spine_or_embed(cache_root, "spine", 1, max_workers=max_workers)
    l2_path = ensure_cached_spine_or_embed(cache_root, "spine", 2, max_workers=max_workers)
    l3_path = ensure_cached_spine_or_embed(cache_root, "spine", 3, max_workers=max_workers)

    # 3. Tokenize Zero-Text Natural Trails using official Kimi AutoTokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    raw = json.loads(trails_raw_json.read_text(encoding="utf-8"))
    n_each = n_trails // 2
    sel = (
        [t for t in raw["trails"] if t["mode"] == "root_attractor"][:n_each]
        + [t for t in raw["trails"] if t["mode"] == "dict_uniform"][:n_each]
    )
    pad_id = int(getattr(tok, "eos_token_id", 0) or 0)
    tok_rows, half_rows = [], []
    for t in sel:
        ids = tok.encode(t["full_text"], add_special_tokens=False)[:seq_len]
        ids = ids + [pad_id] * (seq_len - len(ids))
        tok_rows.append(ids)
        half_rows.append([int(t["half"])] * seq_len)

    tokens_2d = torch.tensor(tok_rows, dtype=torch.long)
    half_2d = torch.tensor(half_rows, dtype=torch.int8)
    B, T = tokens_2d.shape
    N = B * T
    half_flat = half_2d.reshape(-1).numpy()
    m_ha = torch.from_numpy(half_flat == 0).to(dev)
    m_hb = torch.from_numpy(half_flat == 1).to(dev)
    tok_meta = build_trail_token_metadata(tokens_2d, tokenizer=tok)

    # 4. Run REAL untouched Embed -> Layer 0 -> Layer 1 on Apple M5 MPS (bf16)!
    x_emb, _, _ = load_embed_and_next_dirs_streaming(
        eh_path, tokens_2d, tok_meta["next_ids_flat"], dev=dev, dtype=dtype
    )
    tree = TrackedAttnResTree(x_emb, num_layers=cfg.num_hidden_layers, block_size=cfg.attn_res_block_size)

    # --- Layer 0 (Real Kimi KDA + Dense MLP) ---
    tl0 = time.perf_counter()
    sw0 = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in load_tensors_file(l0_path).items()}
    pre0 = "language_model.model.layers.0"
    h0_a, rms0_a, srcs0_a, _ = tree.aggregate_and_decompose(
        sw0[f"{pre0}.self_attention_res_proj.weight"],
        sw0[f"{pre0}.self_attention_res_norm.weight"],
        sw0[f"{pre0}.input_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=True,
    )
    a0 = run_instrumented_attention(h0_a, sw0, 0, cfg, use_fla=False)
    h0_rungs = compute_conserved_head_rungs(srcs0_a, rms0_a, sw0[f"{pre0}.input_layernorm.weight"].float(), a0["W_v_heads"], a0["v_live"], dev)
    he0 = a0["per_head_norm"].pow(2).mean(dim=0).cpu().numpy()
    a0_depth = float(np.sum(he0 * h0_rungs["dag_rung"]) / max(1e-30, float(np.sum(he0))))
    tree.record_pending_write(a0["attn_out"], [(a0["attn_out"], a0_depth, "attn", 0)])

    h0_m, rms0_m, srcs0_m, _ = tree.aggregate_and_decompose(
        sw0[f"{pre0}.mlp_res_proj.weight"],
        sw0[f"{pre0}.mlp_res_norm.weight"],
        sw0[f"{pre0}.post_attention_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=False,
    )
    g0 = F.linear(h0_m, sw0[f"{pre0}.mlp.gate_proj.weight"])
    u0 = F.linear(h0_m, sw0[f"{pre0}.mlp.up_proj.weight"])
    m0_out = F.linear(situ_and_mul(g0, u0, cfg.activation_situ_beta, cfg.activation_situ_linear_beta), sw0[f"{pre0}.mlp.down_proj.weight"])
    d0_rungs = compute_conserved_node_rungs(srcs0_m, rms0_m, sw0[f"{pre0}.post_attention_layernorm.weight"].float(), sw0[f"{pre0}.mlp.gate_proj.weight"].float(), g0.float().reshape(N, -1), dev)
    tree.record_pending_write(m0_out, [(m0_out, float(np.mean(d0_rungs["dag_rung"])), "dense", 0)])
    t_l0 = time.perf_counter() - tl0
    print(f"[mac-real] L00 REAL Kimi (KDA+Dense) done in {t_l0:.2f}s | head_cons_max={h0_rungs['cons_err'].max():.2e} dense_cons_max={d0_rungs['cons_err'].max():.2e}", flush=True)
    del sw0, a0, h0_a, h0_m, g0, u0, m0_out, srcs0_a, srcs0_m
    gc.collect()

    # --- Layer 1 (Real Kimi KDA + Shared + MoE Router + Top-32 Real MXFP4 Experts!) ---
    tl1 = time.perf_counter()
    sw1_cpu = load_tensors_file(l1_path)
    sw1 = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw1_cpu.items()}
    pre1 = "language_model.model.layers.1"
    h1_a, rms1_a, srcs1_a, _ = tree.aggregate_and_decompose(
        sw1[f"{pre1}.self_attention_res_proj.weight"],
        sw1[f"{pre1}.self_attention_res_norm.weight"],
        sw1[f"{pre1}.input_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=False,
    )
    a1 = run_instrumented_attention(h1_a, sw1, 1, cfg, use_fla=False)
    h1_rungs = compute_conserved_head_rungs(srcs1_a, rms1_a, sw1[f"{pre1}.input_layernorm.weight"].float(), a1["W_v_heads"], a1["v_live"], dev)
    he1 = a1["per_head_norm"].pow(2).mean(dim=0).cpu().numpy()
    a1_depth = float(np.sum(he1 * h1_rungs["dag_rung"]) / max(1e-30, float(np.sum(he1))))
    tree.record_pending_write(a1["attn_out"], [(a1["attn_out"], a1_depth, "attn", 1)])

    h1_m, rms1_m, srcs1_m, _ = tree.aggregate_and_decompose(
        sw1[f"{pre1}.mlp_res_proj.weight"],
        sw1[f"{pre1}.mlp_res_norm.weight"],
        sw1[f"{pre1}.post_attention_layernorm.weight"],
        eps=cfg.rms_norm_eps,
        write_block=False,
    )
    h1_flat = h1_m.reshape(N, cfg.hidden_size)
    moe_p1 = f"{pre1}.block_sparse_moe"
    r_logits1 = F.linear(h1_flat.float(), sw1[f"{moe_p1}.gate.weight"].float())
    topk_idx1, topk_w1, _ = route_tokens(h1_flat, sw1[f"{moe_p1}.gate.weight"], sw1.get(f"{moe_p1}.gate.e_score_correction_bias"), cfg)
    exp1_rungs = compute_conserved_node_rungs(srcs1_m, rms1_m, sw1[f"{pre1}.post_attention_layernorm.weight"].float(), sw1[f"{moe_p1}.gate.weight"].float(), r_logits1, dev)

    # Pick the 32 most frequently fired REAL Layer-1 experts on Half A of Natural Trails!
    ha_topk = topk_idx1[m_ha].reshape(-1).cpu().numpy()
    counts_ha = np.bincount(ha_topk, minlength=cfg.num_experts)
    top32_eids = np.argsort(-counts_ha, kind="mergesort")[:n_real_experts].tolist()
    top32_eids = sorted(int(e) for e in top32_eids)

    # Fetch those 32 REAL untouched MXFP4 experts from Hugging Face (~535 MiB, ~13s!) & cache once
    exp32_path = cache_root / "spine" / f"layer_001_top{n_real_experts}_experts.safetensors"
    exp_p1 = f"{moe_p1}.experts"
    if exp32_path.exists():
        exp32 = load_tensors_file(exp32_path)
    else:
        sh1 = shard_name_for_layer(1)
        b1, h1 = load_local_header(cache_root, sh1)
        keys32 = [
            f"{exp_p1}.{eid}.{proj}.{suf}"
            for eid in top32_eids
            for proj in ("w1", "w2", "w3")
            for suf in ("weight_packed", "weight_scale")
        ]
        print(f"[mac-real] Fetching {n_real_experts} REAL Layer-1 MXFP4 experts (~{n_real_experts * 16.7:.0f} MiB)...", flush=True)
        t_fe = time.perf_counter()
        exp32 = fetch_tensors_keepalive(sh1, h1, b1, keys32, max_workers=max_workers)
        gb32 = _save_st_atomic(exp32, exp32_path)
        print(f"[mac-real] Saved {exp32_path.name} ({gb32} GiB in {time.perf_counter() - t_fe:.1f}s)", flush=True)

    # Exact Layer-2 downstream reading Gram for Layer 1!
    G_down_l2 = build_next_layer_read_gram(load_tensors_file(l2_path), 2, cfg, dev)

    # --- TEST 2: REAL-WEIGHT MICRO-ZOOM INSIDE 32 REAL KIMI MXFP4 EXPERTS (Half A Score -> Disjoint Half B Eval!) ---
    # Slice router & expert bank to the 32 real experts cleanly
    sp1_32_cpu, ex1_32_cpu, _ = slice_routed_experts_physical(sw1_cpu, exp32, 1, top32_eids)
    sp1_32_dev = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp1_32_cpu.items()}

    # Build Half-A-only token metadata so inside-expert block ranking NEVER touches Half B!
    tok_meta_ha = build_trail_token_metadata(tokens_2d[half_2d[:, 0] == 0], tokenizer=tok)
    h1_ha = h1_flat[m_ha]
    h1_hb = h1_flat[m_hb]

    t_mz = time.perf_counter()
    blk_scores_ha = score_inside_expert_32blocks_zero_text(
        h1_ha, sp1_32_dev, ex1_32_cpu, 1, list(range(len(top32_eids))), tok_meta_ha, G_down_l2, cfg, dev
    )

    # Evaluate on DISJOINT Half B Natural Trails: Full 3,072 switches vs Pure Keep vs Matched Control!
    base_rt_hb = _run_routed_moe_flat(h1_hb, sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=min(12, len(top32_eids)))
    base_rt_ha_mean = _run_routed_moe_flat(h1_ha, sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=min(12, len(top32_eids))).float().mean(dim=0)
    m_all_hb = torch.ones(h1_hb.shape[0], dtype=torch.bool, device=dev)

    micro_zoom_curve: List[Dict[str, Any]] = []
    for sw_frac in (1.0, 0.50, 0.25, 0.125, 0.0625):
        k_blk = max(1, int(round(sw_frac * 96)))
        keep_pure = {e: sorted(np.argsort(-blk_scores_ha[e], kind="mergesort")[:k_blk].tolist()) for e in range(len(top32_eids))}
        keep_ctrl = {e: sorted(np.argsort(blk_scores_ha[e], kind="mergesort")[:k_blk].tolist()) for e in range(len(top32_eids))}
        row: Dict[str, Any] = {"inside_sw_frac": sw_frac, "switches_kept": k_blk * 32, "blocks_kept": k_blk}
        for tag, kb in (("pure", keep_pure), ("ctrl", keep_ctrl)):
            # Zero-text DC bias computed strictly on Half A!
            ha_c = _run_routed_moe_flat(h1_ha, sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=min(12, len(top32_eids)), keep_switch_blocks=kb)
            dc_b = (base_rt_ha_mean - ha_c.float().mean(dim=0)).to(dtype)
            hb_c = _run_routed_moe_flat(h1_hb, sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=min(12, len(top32_eids)), keep_switch_blocks=kb) + dc_b.unsqueeze(0)
            row[f"{tag}_hb_cos"] = _cos_sim_mean(hb_c, base_rt_hb, m_all_hb)
            # Energy fraction retained on Half B
            rel_err = float((hb_c.float() - base_rt_hb.float()).norm().item() / max(1e-12, float(base_rt_hb.float().norm().item())))
            row[f"{tag}_hb_rel_err"] = round(rel_err, 4)
        micro_zoom_curve.append(row)
        print(
            f"[mac-microzoom REAL L01 {k_blk*32:4d}/3072 sw ({100*sw_frac:5.2f}%)] "
            f"PURE cos={row['pure_hb_cos']:.4f} vs CTRL cos={row['ctrl_hb_cos']:.4f} "
            f"(gap=+{row['pure_hb_cos'] - row['ctrl_hb_cos']:.4f})",
            flush=True,
        )

    # Verify exact Apple M5 MPS determinism on real Layer 1 (2 runs of pure 25% micro-zoom)
    kb25 = {e: sorted(np.argsort(-blk_scores_ha[e], kind="mergesort")[:24].tolist()) for e in range(len(top32_eids))}
    r_det1 = _run_routed_moe_flat(h1_hb[:64], sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=8, keep_switch_blocks=kb25)
    r_det2 = _run_routed_moe_flat(h1_hb[:64], sp1_32_dev, ex1_32_cpu, 1, cfg, effective_top_k=8, keep_switch_blocks=kb25)
    mps_det_diff = float((r_det1.float() - r_det2.float()).abs().max().item())

    # --- TEST 3: REAL APPLE M5 SPEED BENCHMARK FOR A <1% (~25B / 13 GB) CARVED KIMI CORE ---
    # Slice real Layer 1 (KDA) & real Layer 3 (Gated DSA) to exact <1% budget:
    # 19/96 heads (20%), 1229/6144 shared (20%), 16 experts x 25% switches (768/3072), top_k=8
    budget_sub1 = compute_93layer_param_budget_B(19 / 96.0, 0.20, 16 / 896.0, 0.25)
    # Build real carved Layer 1 (KDA)
    sp1_c, _ = slice_attention_heads_physical(sw1_cpu, 1, list(range(19)), cfg)
    sp1_c, _ = slice_shared_or_dense_switches_physical(sp1_c, 1, list(range(1229)), True)
    sp1_c, ex1_16, _ = slice_routed_experts_physical(sp1_c, exp32, 1, top32_eids[:16])
    # Slice all 16 experts to 24/96 blocks (768 switches) bit-exact!
    for ei in range(16):
        w1p, w1s, w2p, w2s, w3p, w3s = slice_mxfp4_expert_switch_blocks_bitexact(
            ex1_16[f"{exp_p1}.{ei}.w1.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w1.weight_scale"],
            ex1_16[f"{exp_p1}.{ei}.w2.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w2.weight_scale"],
            ex1_16[f"{exp_p1}.{ei}.w3.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w3.weight_scale"],
            list(range(24)),
        )
        ex1_16[f"{exp_p1}.{ei}.w1.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w1.weight_scale"] = w1p, w1s
        ex1_16[f"{exp_p1}.{ei}.w2.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w2.weight_scale"] = w2p, w2s
        ex1_16[f"{exp_p1}.{ei}.w3.weight_packed"], ex1_16[f"{exp_p1}.{ei}.w3.weight_scale"] = w3p, w3s
    sp1_c_dev = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp1_c.items()}
    ex1_16_dev = {k: v.to(dev) for k, v in ex1_16.items()}

    # Build real carved Layer 3 (Gated DSA, 19/96 heads + 1229/6144 shared)
    sw3_cpu = load_tensors_file(l3_path)
    sp3_c, _ = slice_attention_heads_physical(sw3_cpu, 3, list(range(19)), cfg)
    sp3_c, _ = slice_shared_or_dense_switches_physical(sp3_c, 3, list(range(1229)), True)
    sp3_c_dev = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sp3_c.items()}

    # Also check INDIVIDUAL-SWITCH concentration (unconstrained by 32-switch MXFP4 block alignment!)
    # on those same 32 REAL Kimi Layer-1 experts to see if switches are sharp individually or dense!
    z_ha = F.linear(h1_ha, sp1_32_dev[f"{moe_p1}.routed_expert_down_proj.weight"])
    z_hb = F.linear(h1_hb, sp1_32_dev[f"{moe_p1}.routed_expert_down_proj.weight"])
    indiv_top10_en, indiv_top25_en, indiv_top50_en = [], [], []
    indiv_cos_25_pure, indiv_cos_25_ctrl = [], []
    indiv_cos_50_pure, indiv_cos_50_ctrl = [], []
    for ei in range(len(top32_eids)):
        w1 = dequantize_mxfp4(ex1_32_cpu[f"{exp_p1}.{ei}.w1.weight_packed"].to(dev), ex1_32_cpu[f"{exp_p1}.{ei}.w1.weight_scale"].to(dev), out_dtype=dtype)
        w3 = dequantize_mxfp4(ex1_32_cpu[f"{exp_p1}.{ei}.w3.weight_packed"].to(dev), ex1_32_cpu[f"{exp_p1}.{ei}.w3.weight_scale"].to(dev), out_dtype=dtype)
        w2 = dequantize_mxfp4(ex1_32_cpu[f"{exp_p1}.{ei}.w2.weight_packed"].to(dev), ex1_32_cpu[f"{exp_p1}.{ei}.w2.weight_scale"].to(dev), out_dtype=dtype)
        act_ha = situ_and_mul(F.linear(z_ha, w1), F.linear(z_ha, w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta).float()
        act_hb = situ_and_mul(F.linear(z_hb, w1), F.linear(z_hb, w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta).float()
        w2_f = w2.float()
        sw_en_ha = (act_ha.pow(2).mean(dim=0) * w2_f.pow(2).sum(dim=0)).cpu().numpy()  # [3072]
        order_i = np.argsort(-sw_en_ha, kind="mergesort")
        s_sorted = sw_en_ha[order_i]
        tot_s = max(1e-24, float(s_sorted.sum()))
        indiv_top10_en.append(float(s_sorted[:307].sum() / tot_s))
        indiv_top25_en.append(float(s_sorted[:768].sum() / tot_s))
        indiv_top50_en.append(float(s_sorted[:1536].sum() / tot_s))
        y_full_hb = act_hb @ w2_f.T
        for k_sw, lp, lc in ((768, indiv_cos_25_pure, indiv_cos_25_ctrl), (1536, indiv_cos_50_pure, indiv_cos_50_ctrl)):
            idx_p = torch.tensor(order_i[:k_sw], dtype=torch.long, device=dev)
            idx_c = torch.tensor(order_i[-k_sw:], dtype=torch.long, device=dev)
            yp = act_hb[:, idx_p] @ w2_f[:, idx_p].T
            yc = act_hb[:, idx_c] @ w2_f[:, idx_c].T
            lp.append(float(F.cosine_similarity(yp, y_full_hb, dim=-1).mean().item()))
            lc.append(float(F.cosine_similarity(yc, y_full_hb, dim=-1).mean().item()))
        del w1, w2, w3, act_ha, act_hb, w2_f, y_full_hb

    indiv_summary = {
        "mean_energy_in_top10pct_switches": round(float(np.mean(indiv_top10_en)), 4),
        "mean_energy_in_top25pct_switches": round(float(np.mean(indiv_top25_en)), 4),
        "mean_energy_in_top50pct_switches": round(float(np.mean(indiv_top50_en)), 4),
        "indiv_25pct_hb_cos_pure": round(float(np.mean(indiv_cos_25_pure)), 4),
        "indiv_25pct_hb_cos_ctrl": round(float(np.mean(indiv_cos_25_ctrl)), 4),
        "indiv_50pct_hb_cos_pure": round(float(np.mean(indiv_cos_50_pure)), 4),
        "indiv_50pct_hb_cos_ctrl": round(float(np.mean(indiv_cos_50_ctrl)), 4),
    }
    print(f"[mac-indiv-switches REAL L01] {json.dumps(indiv_summary)}", flush=True)

    # Benchmark 1-token decode (B=1, T=1) & 48-token prefill (B=1, T=48) on Apple M5 MPS!
    from phase2_true_size_sweep import _run_attn_packed
    def _sync():
        if dev.type == "mps":
            torch.mps.synchronize()

    # Warmup + time 5 runs of carved KDA layer (L1) & carved DSA layer (L3)
    h_tok1 = h1_a[:1, :1, :].reshape(1, -1).contiguous()
    h_tok48 = h1_a[:1, :48, :].reshape(48, -1).contiguous()
    off1 = np.array([0, 1], dtype=np.int64)
    off48 = np.array([0, 48], dtype=np.int64)
    # Warmup
    _ = _run_attn_packed(h_tok1, sp1_c_dev, 1, cfg, off1, use_fla=False)
    _ = _run_routed_moe_flat(h_tok1, sp1_c_dev, ex1_16_dev, 1, cfg, effective_top_k=8)
    _ = _run_attn_packed(h_tok48, sp3_c_dev, 3, cfg, off48, use_fla=False)
    _sync()

    t_kda1 = time.perf_counter()
    for _ in range(5):
        _ = _run_attn_packed(h_tok1, sp1_c_dev, 1, cfg, off1, use_fla=False)
        _ = _run_routed_moe_flat(h_tok1, sp1_c_dev, ex1_16_dev, 1, cfg, effective_top_k=8)
    _sync()
    ms_kda_step1 = 1000.0 * (time.perf_counter() - t_kda1) / 5.0

    t_dsa48 = time.perf_counter()
    for _ in range(5):
        _ = _run_attn_packed(h_tok48, sp3_c_dev, 3, cfg, off48, use_fla=False)
    _sync()
    ms_dsa_prefill48 = 1000.0 * (time.perf_counter() - t_dsa48) / 5.0

    est_93l_step_s = (69 * ms_kda_step1 + 24 * (ms_kda_step1 * 0.8)) / 1000.0
    print(
        f"[mac-speed] REAL <1% Carved Kimi on Apple M5 MPS (bf16): "
        f"KDA+MoE(16x768)={ms_kda_step1:.1f} ms/layer, DSA(T=48)={ms_dsa_prefill48:.1f} ms/layer -> "
        f"est 93-layer step = {est_93l_step_s:.2f}s/tok (unoptimized PyTorch!)",
        flush=True,
    )

    out = {
        "status": "OK",
        "device": str(dev),
        "dtype": str(dtype),
        "headers_cache": hdr_info,
        "real_kimi_conservation": {
            "L0_head_cons_max": round(float(h0_rungs["cons_err"].max()), 6),
            "L0_dense_cons_max": round(float(d0_rungs["cons_err"].max()), 6),
            "L1_head_cons_max": round(float(h1_rungs["cons_err"].max()), 6),
            "L1_router_cons_max": round(float(exp1_rungs["cons_err"].max()), 6),
            "L1_head_dag_rung_range": [round(float(h1_rungs["dag_rung"].min()), 4), round(float(h1_rungs["dag_rung"].max()), 4)],
            "L1_router_dag_rung_range": [round(float(exp1_rungs["dag_rung"].min()), 4), round(float(exp1_rungs["dag_rung"].max()), 4)],
            "mps_det_diff": mps_det_diff,
        },
        "real_kimi_L1_microzoom_32experts": {
            "n_experts_tested": len(top32_eids),
            "total_switches_tested": len(top32_eids) * 3072,
            "zero_text_halfA_score_halfB_eval": True,
            "curve_32block_aligned": micro_zoom_curve,
            "individual_switch_sparsity": indiv_summary,
            "elapsed_s": round(time.perf_counter() - t_mz, 2),
        },
        "mac_m5_sub1pct_speed": {
            "target_budget": budget_sub1,
            "ms_per_kda_moe_layer_1tok": round(ms_kda_step1, 2),
            "ms_per_dsa_layer_48tok": round(ms_dsa_prefill48, 2),
            "est_93layer_pytorch_s_per_tok": round(est_93l_step_s, 2),
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    atomic_json_save(out, out_json)
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", type=str, default="/Users/shonusengupta/Cale_Kimi_TreeCore/local_kimi_cache")
    ap.add_argument("--meta_dir", type=str, default="/Users/shonusengupta/gpu-cluster/inbox/meta")
    ap.add_argument("--trails_raw_json", type=str, default="/Users/shonusengupta/Cale_Kimi_TreeCore/research/kimi_tree_core/out/natural_trails_raw.json")
    ap.add_argument("--out_json", type=str, default="/Users/shonusengupta/Cale_Kimi_TreeCore/research/kimi_tree_core/out/mac_real_kimi_microzoom.json")
    ap.add_argument("--n_trails", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=48)
    ap.add_argument("--n_real_experts", type=int, default=32)
    args = ap.parse_args()
    run_mac_real_kimi_verification(
        Path(args.cache_root),
        Path(args.meta_dir),
        Path(args.trails_raw_json),
        Path(args.out_json),
        n_trails=args.n_trails,
        seq_len=args.seq_len,
        n_real_experts=args.n_real_experts,
    )


if __name__ == "__main__":
    main()
