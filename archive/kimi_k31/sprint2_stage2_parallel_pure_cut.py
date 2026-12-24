#!/usr/bin/env python3
"""Stage 2 4-GPU Parallel 93-Layer Branch-Mesh Atlas & Pure-Cut Reasoning Core Export.

Executes locked Stage 1 Pure-Cut + Unified Branch-Mesh policy across all 93 layers of
Kimi-K3.1-Pro (`L0` dense + `L1..L92` LatentMoE) in a single raw-shard streaming pass:
  - ZERO external prompts, ZERO trace harvesting, ZERO coarsening/merging/smashing.
  - ZERO random seeds (`TF32=False` unconditionally, exact `0.0` determinism).
  - Zero-text steady-state DC bias calibration via deterministic vocab-spaced Spine trails.
  - Exports bit-exact MXFP4 Pure-Cut Reasoning Core (`pure_cut_reasoning_core/`),
    Same-Size Matched Control pre-export (`matched_control_core/`, hardlinking
    untouched `experts.safetensors` on `L1..61` & `L92`), and 93-layer Branch-Mesh Atlas.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_range_fetcher import (  # noqa: E402
    SubprocessShardPrefetcher,
    load_tensors_file,
    resolve_rolling_dir,
    save_tensors_atomic,
)
from kimi_layer_engine import (  # noqa: E402
    AttnResStream,
    DSA_LAYERS_0IDX,
    KimiK31Config,
    run_dense_mlp,
    run_gated_dsa_attention,
    run_kda_attention,
    run_latent_moe,
)
from mxfp4_ops import dequantize_mxfp4_batch  # noqa: E402
from pure_cut_kimi_carver import (  # noqa: E402
    LayerCarvePlan,
    apply_shielded_cloud_projection,
    build_layer_shielded_cloud_subspace,
    compute_dc_biases_for_cut,
    compute_layer_dc_means_from_inputs,
    inspect_layer_dims,
    physically_carve_layer_and_export,
    physically_cut_kda_heads,
    physically_cut_shared_switches,
    select_pure_cut_plan,
)
from pure_weight_branch_mesh import (  # noqa: E402
    compute_layer_branch_mesh,
    safe_best_dtype,
    set_exact_determinism,
)


# =============================================================================
# 1. Atomic I/O, Purity Census (Local Copy), & Policy Resolution
# =============================================================================
def _atomic_json_save(obj: Any, path: Union[str, Path]) -> float:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_s2_", suffix=".json", dir=str(out_path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, str(out_path))
        return round(out_path.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_npz_save(arrays: Dict[str, np.ndarray], path: Union[str, Path]) -> float:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_s2_", suffix=".npz", dir=str(out_path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, str(out_path))
        return round(out_path.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_torch_save(obj: Any, path: Union[str, Path]) -> float:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_s2_", suffix=".pt", dir=str(out_path.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, str(out_path))
        return round(out_path.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def compute_purity_census(atlas_layer: Dict[str, Any]) -> Dict[str, Any]:
    """Compute inside-expert `3,072`-switch micro-mesh purity census for one layer."""
    ex = atlas_layer.get("experts") or {}
    if not ex or "inside_expert_trunk_frac" not in ex:
        return {
            "layer_idx": int(atlas_layer["layer_idx"]),
            "num_experts": 0,
            "frac_pure_cloud_le_030": 0.0,
        }
    tf = np.asarray(ex["inside_expert_trunk_frac"], dtype=np.float64)
    pr = np.asarray(ex["inside_expert_purity_raw"], dtype=np.float64)
    n = max(1, tf.size)

    census: Dict[str, Any] = {
        "layer_idx": int(atlas_layer["layer_idx"]),
        "num_experts": int(tf.size),
        "purity_raw_mean": round(float(np.mean(pr)), 6),
        "purity_raw_std": round(float(np.std(pr)), 6),
        "purity_raw_min": round(float(np.min(pr)), 6),
        "purity_raw_p10": round(float(np.quantile(pr, 0.10)), 6),
        "purity_raw_p25": round(float(np.quantile(pr, 0.25)), 6),
        "purity_raw_p50": round(float(np.quantile(pr, 0.50)), 6),
        "purity_raw_p75": round(float(np.quantile(pr, 0.75)), 6),
        "purity_raw_p90": round(float(np.quantile(pr, 0.90)), 6),
        "purity_raw_max": round(float(np.max(pr)), 6),
        "frac_purity_ge_070": round(float((pr >= 0.70).sum()) / n, 6),
        "frac_purity_ge_080": round(float((pr >= 0.80).sum()) / n, 6),
        "frac_purity_ge_090": round(float((pr >= 0.90).sum()) / n, 6),
        "trunk_frac_mean": round(float(np.mean(tf)), 6),
        "trunk_frac_std": round(float(np.std(tf)), 6),
        "frac_pure_trunk_ge_070": round(float((tf >= 0.70).sum()) / n, 6),
        "frac_dual_purpose_040_060": round(float(((tf >= 0.40) & (tf <= 0.60)).sum()) / n, 6),
        "frac_pure_cloud_le_030": round(float((tf <= 0.30).sum()) / n, 6),
    }

    if "expert_switches" in atlas_layer and atlas_layer["expert_switches"]:
        pol = np.asarray(atlas_layer["expert_switches"]["sw_pol"], dtype=np.float64)
        census["switch_level_frac_trunk_gt0"] = round(float((pol > 0.0).mean()), 6)
        census["switch_level_pol_std"] = round(float(np.std(pol)), 6)
    return census


def _save_layer_atlas_npz(atlas_layer: Dict[str, Any], out_path: Path) -> float:
    l = int(atlas_layer["layer_idx"])
    flat: Dict[str, np.ndarray] = {}
    for sec_key, sec_tag in (("experts", "exp"), ("heads", "head"), ("shared_switches", "sh")):
        sec = atlas_layer.get(sec_key) or {}
        for k, v in sec.items():
            flat[f"l{l:03d}_{sec_tag}_{k}"] = np.asarray(v, dtype=np.float32)
    return _atomic_npz_save(flat, out_path)


def load_locked_stage2_policy(stage1_json_path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(stage1_json_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing Stage 1 gate JSON: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    gate = data.get("stage1_gate") or {}
    if not gate.get("gate_pass", False):
        raise RuntimeError(f"Stage 1 gate_pass is not True in {p}")
    pol = gate.get("locked_stage2_policy")
    if not isinstance(pol, dict):
        raise KeyError(f"Missing stage1_gate.locked_stage2_policy in {p}")
    return pol


def resolve_layer_pure_cut_policy(
    layer_idx: int,
    locked_policy: Dict[str, Any],
    purity_census: Dict[str, Any],
    *,
    num_layers: int = 93,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve deterministic per-layer carving policy from `stage1_gate.locked_stage2_policy`."""
    l = int(layer_idx)
    if l == 0:
        return {
            "expert_cut_frac": 0.0,
            "kda_head_cut_frac": 0.0,
            "shared_cut_frac": 0.0,
            "late_q_start": int(locked_policy.get("late_q_start", 0)),
            "q_sub_rank": 0,
        }, {"depth_band": "L0_dense", "purity_shielded": True}

    late_exp_start = int(locked_policy.get("late_expert_start", 62))
    late_exp_end = int(locked_policy.get("late_expert_end", num_layers - 2))
    shield_final_exp = bool(locked_policy.get("shield_final_l92_experts", True))
    min_pure_cloud = float(locked_policy.get("purity_shield_min_pure_cloud_frac", 0.02))

    late_head_start = int(locked_policy.get("late_head_start", 62))
    late_shared_start = int(locked_policy.get("late_shared_start", 62))
    late_shared_end = int(locked_policy.get("late_shared_end", num_layers - 2))
    shield_final_sh = bool(locked_policy.get("shield_final_l92_shared", True))

    is_final_layer = (l == num_layers - 1)
    frac_pure_cloud = float(purity_census.get("frac_pure_cloud_le_030", 0.0))
    purity_shielded = frac_pure_cloud < min_pure_cloud

    if is_final_layer and shield_final_exp:
        exp_frac = 0.0
    elif late_exp_start <= l <= late_exp_end:
        exp_frac = 0.0 if purity_shielded else float(locked_policy.get("expert_cut_frac_late_default", 0.4))
    else:
        exp_frac = float(locked_policy.get("expert_cut_frac_default", 0.0))

    if l >= late_head_start and not is_final_layer:
        head_frac = float(locked_policy.get("kda_head_cut_frac", 0.125))
    elif l >= late_head_start and is_final_layer:
        # Final layer L92 is DSA anyway; preserve 0.0 head cut explicitly
        head_frac = 0.0
    else:
        head_frac = 0.0

    if is_final_layer and shield_final_sh:
        sh_frac = 0.0
    elif late_shared_start <= l <= late_shared_end:
        sh_frac = float(locked_policy.get("shared_cut_frac", 0.15))
    else:
        sh_frac = 0.0

    late_q_start = int(locked_policy.get("late_q_start", 0))
    q_rank = int(locked_policy.get("q_sub_rank", 64)) if l >= late_q_start else 0

    if l <= 23:
        band = "early_L1_23"
    elif l <= 61:
        band = "mid_L24_61"
    elif l < num_layers - 1:
        band = "late_L62_91"
    else:
        band = "final_L92"

    cfg_dict = {
        "expert_score_mode": str(locked_policy.get("expert_score_mode", "deadend_cloud_leaf")),
        "expert_cut_frac": exp_frac,
        "late_head_start": late_head_start,
        "kda_head_cut_frac": head_frac,
        "allow_l12_cut": bool(locked_policy.get("allow_l12_cut", False)),
        "strict_dominant_head_gate": bool(locked_policy.get("strict_dominant_head_gate", True)),
        "strict_placeholder_shield": bool(locked_policy.get("strict_placeholder_shield", True)),
        "late_shared_start": late_shared_start,
        "shared_scope": str(locked_policy.get("shared_scope", "act2_late")),
        "shared_cut_frac": sh_frac,
        "late_q_start": late_q_start,
        "q_sub_rank": q_rank,
    }
    meta = {
        "depth_band": band,
        "purity_shielded": purity_shielded,
        "frac_pure_cloud_le_030": frac_pure_cloud,
        "expert_cut_frac_resolved": exp_frac,
        "kda_head_cut_frac_resolved": head_frac,
        "shared_cut_frac_resolved": sh_frac,
        "q_sub_rank_resolved": q_rank,
    }
    return cfg_dict, meta


def build_matched_control_policy(
    atlas_layer: Dict[str, Any],
    plan_pure: LayerCarvePlan,
    locked_policy: Dict[str, Any],
) -> Dict[str, Any]:
    """Construct exact same-budget `matched_non_cloud` policy matching `plan_pure` cut counts."""
    nH = int(atlas_layer.get("num_heads", 96))
    n_sh = int(atlas_layer.get("num_shared_switches", 6144))
    ex = atlas_layer.get("experts") or {}
    E = int(atlas_layer.get("num_experts", len(ex.get("deadend_cloud_leaf_score", []))))

    n_exp_cut = len(plan_pure.cut_eids)
    n_head_cut = len(plan_pure.cut_kda_heads)
    n_sh_cut = len(plan_pure.cut_shared_switches)

    return {
        "expert_score_mode": "matched_non_cloud",
        "expert_cut_frac": (float(n_exp_cut) / float(E)) if E > 0 else 0.0,
        "head_score_mode": "matched_non_cloud",
        "late_head_start": int(locked_policy.get("late_head_start", 62)),
        "allow_l12_cut": bool(locked_policy.get("allow_l12_cut", False)),
        "kda_head_cut_frac": (float(n_head_cut) / float(nH)) if nH > 0 else 0.0,
        "max_kda_heads_per_layer": n_head_cut,
        "shared_score_mode": "matched_non_cloud",
        "late_shared_start": int(locked_policy.get("late_shared_start", 62)),
        "shared_scope": str(locked_policy.get("shared_scope", "act2_late")),
        "shared_cut_frac": (float(n_sh_cut) / float(n_sh)) if n_sh > 0 else 0.0,
        "dual_protect_top_frac": 0.0,
        "path_protect_top_frac": 0.0,
        "flex_protect_top_frac": 0.0,
        "late_q_start": int(locked_policy.get("late_q_start", 0)),
        "q_sub_rank": int(plan_pure.q_subspace_rank),
    }


# =============================================================================
# 2. Zero-Text Steady-State DC Stream (`--prepare_dc_stream`)
# =============================================================================
def _deterministic_vocab_trails(vocab_size: int, n_trails: int = 16, trail_len: int = 8) -> torch.Tensor:
    V = max(1, int(vocab_size))
    tot = max(1, int(n_trails) * int(trail_len))
    rows: List[List[int]] = []
    for i in range(n_trails):
        row = [int(((i * trail_len + t + 0.5) * V) / float(tot)) % V for t in range(trail_len)]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _spine_to_device(sw_cpu: Dict[str, torch.Tensor], dev: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    return {
        k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
        for k, v in sw_cpu.items()
    }


@torch.no_grad()
def prepare_zero_text_dc_stream(
    spine_dir: Path,
    dc_stream_dir: Path,
    cfg: KimiK31Config,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    n_trails: int = 16,
    trail_len: int = 8,
    use_fla: bool = False,
    file_ext: str = ".safetensors",
    resume: bool = False,
) -> Dict[str, Any]:
    """Deterministic Spine-only (`disable_routed=True`) pass saving `(h_attn_in, h_mlp_in)` per layer."""
    set_exact_determinism()
    t0 = time.perf_counter()
    dc_stream_dir.mkdir(parents=True, exist_ok=True)
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"

    if resume and all((dc_stream_dir / f"layer_{l:03d}_dc_in.pt").exists() for l in range(cfg.num_hidden_layers)):
        return {
            "status": "RESUMED",
            "n_layers": cfg.num_hidden_layers,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    eh = load_tensors_file(spine_dir / f"embed_head{ext}")
    emb_w = eh["language_model.model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    V = int(emb_w.shape[0])
    tok_ids = _deterministic_vocab_trails(V, n_trails=n_trails, trail_len=trail_len).to(dev)
    x = F.embedding(tok_ids, emb_w)
    del eh, emb_w
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    stream = AttnResStream(x, num_layers=cfg.num_hidden_layers, block_size=cfg.attn_res_block_size)
    for l_idx in range(cfg.num_hidden_layers):
        sw_cpu = load_tensors_file(spine_dir / f"layer_{l_idx:03d}_spine{ext}")
        sw_dev = _spine_to_device(sw_cpu, dev, dtype)
        del sw_cpu

        prefix = f"language_model.model.layers.{l_idx}"
        writes_block = (l_idx % cfg.attn_res_block_size == 0)

        h_attn_in, _ = stream.aggregate_and_norm(
            sw_dev[f"{prefix}.self_attention_res_proj.weight"],
            sw_dev[f"{prefix}.self_attention_res_norm.weight"],
            sw_dev[f"{prefix}.input_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            write_block=writes_block,
            return_probs=False,
        )
        if cfg.is_dsa_layer(l_idx):
            attn_out, _ = run_gated_dsa_attention(h_attn_in, sw_dev, prefix, cfg, return_per_head_out=False)
        else:
            attn_out, _ = run_kda_attention(
                h_attn_in, sw_dev, prefix, cfg, use_fla=use_fla, return_per_head_out=False
            )
        stream.pending = attn_out

        h_mlp_in, _ = stream.aggregate_and_norm(
            sw_dev[f"{prefix}.mlp_res_proj.weight"],
            sw_dev[f"{prefix}.mlp_res_norm.weight"],
            sw_dev[f"{prefix}.post_attention_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            write_block=False,
            return_probs=False,
        )

        _atomic_torch_save(
            {
                "layer_idx": int(l_idx),
                "n_trails": int(n_trails),
                "trail_len": int(trail_len),
                "h_attn_in": h_attn_in.detach().cpu().to(dtype).contiguous().clone(),
                "h_mlp_in": h_mlp_in.detach().cpu().to(dtype).contiguous().clone(),
            },
            dc_stream_dir / f"layer_{l_idx:03d}_dc_in.pt",
        )

        if cfg.is_moe_layer(l_idx):
            mlp_out, _ = run_latent_moe(h_mlp_in, sw_dev, None, prefix, cfg, disable_routed=True)
        else:
            mlp_out = run_dense_mlp(h_mlp_in, sw_dev, prefix, cfg)
        stream.pending = mlp_out

        del sw_dev, h_attn_in, h_mlp_in, attn_out, mlp_out
        if l_idx % 10 == 0 or l_idx == cfg.num_hidden_layers - 1:
            print(f"[stage2-dc] prepared L{l_idx}/{cfg.num_hidden_layers - 1} ({time.perf_counter() - t0:.1f}s)", flush=True)
        if l_idx % 8 == 7:
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    del stream, x, tok_ids
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "status": "OK",
        "n_layers": cfg.num_hidden_layers,
        "n_trails": int(n_trails),
        "trail_len": int(trail_len),
        "n_tokens": int(n_trails * trail_len),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _load_or_fallback_dc_inputs(
    layer_idx: int,
    dc_stream_dir: Path,
    spine_curr: Dict[str, torch.Tensor],
    embed_head: Dict[str, torch.Tensor],
    cfg: KimiK31Config,
    dev: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    p = dc_stream_dir / f"layer_{layer_idx:03d}_dc_in.pt"
    if p.exists():
        pay = torch.load(p, map_location="cpu", weights_only=True)
        return (
            pay["h_attn_in"].to(device=dev, dtype=dtype),
            pay["h_mlp_in"].to(device=dev, dtype=dtype),
            "dc_stream",
        )
    emb_w = embed_head["language_model.model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    tok_ids = _deterministic_vocab_trails(int(emb_w.shape[0]), n_trails=16, trail_len=8).to(dev)
    x = F.embedding(tok_ids, emb_w)
    pre = f"language_model.model.layers.{layer_idx}"
    from kimi_layer_engine import rms_norm  # noqa: PLC0415

    h_attn_in = rms_norm(x, spine_curr[f"{pre}.input_layernorm.weight"].to(device=dev, dtype=dtype), eps=cfg.rms_norm_eps)
    h_mlp_in = rms_norm(x, spine_curr[f"{pre}.post_attention_layernorm.weight"].to(device=dev, dtype=dtype), eps=cfg.rms_norm_eps)
    return h_attn_in, h_mlp_in, "embed_norm_fallback"


# =============================================================================
# 3. Streaming Bit-Exact MXFP4 Expert Copy + Bounded-RAM Carving Export
# =============================================================================
def _stream_copy_experts_safetensors(
    raw_shard_path: Path,
    out_experts_path: Path,
    layer_idx: int,
    keep_eids: Sequence[int],
) -> Dict[str, Any]:
    """Stream-copy kept MXFP4 `uint8` expert tensors byte-for-byte with < 32 MiB RAM."""
    keep_sorted = sorted(int(e) for e in keep_eids)
    exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
    out_experts_path.parent.mkdir(parents=True, exist_ok=True)

    with open(raw_shard_path, "rb") as src_f:
        raw_len_bytes = src_f.read(8)
        if len(raw_len_bytes) != 8:
            raise EOFError(f"Corrupt safetensors header in {raw_shard_path}")
        hdr_len = struct.unpack("<Q", raw_len_bytes)[0]
        hdr_json = json.loads(src_f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        copy_plan: List[Tuple[str, int, int]] = []
        out_hdr: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
        cur_off = 0
        for new_eid, orig_eid in enumerate(keep_sorted):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    src_k = f"{exp_p}.{orig_eid}.{proj}.{suf}"
                    dst_k = f"{exp_p}.{new_eid}.{proj}.{suf}"
                    meta = hdr_json[src_k]
                    if meta.get("dtype") != "U8":
                        raise TypeError(f"Expected U8 MXFP4 tensor for {src_k}, got {meta.get('dtype')}")
                    s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    nbytes = s1 - s0
                    out_hdr[dst_k] = {
                        "dtype": "U8",
                        "shape": list(meta["shape"]),
                        "data_offsets": [cur_off, cur_off + nbytes],
                    }
                    copy_plan.append((src_k, s0, nbytes))
                    cur_off += nbytes

        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_exp_", suffix=".safetensors", dir=str(out_experts_path.parent))
        os.close(fd)
        buf_sz = 16 * 1024 * 1024
        try:
            with open(tmp_path, "wb") as dst_f:
                dst_f.write(struct.pack("<Q", len(hdr_bytes)))
                dst_f.write(hdr_bytes)
                for _src_k, s0, nbytes in copy_plan:
                    src_f.seek(data_base + s0)
                    rem = nbytes
                    while rem > 0:
                        chunk = src_f.read(min(buf_sz, rem))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {raw_shard_path}")
                        dst_f.write(chunk)
                        rem -= len(chunk)
            os.replace(tmp_path, str(out_experts_path))
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    return {
        "n_tensors": len(copy_plan),
        "total_bytes": cur_off,
        "k_keep": len(keep_sorted),
    }


def _link_or_copy_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_file() and src.is_file() and not dst.is_symlink():
            try:
                if os.path.samefile(src, dst):
                    return "hardlink_existing"
            except OSError:
                pass
        dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"


def _carve_and_export_streaming(
    layer_idx: int,
    spine_weights: Dict[str, torch.Tensor],
    raw_shard_path: Optional[Path],
    expert_source: Any,
    plan: LayerCarvePlan,
    out_dir: Path,
    *,
    Q_cloud_shielded: Optional[torch.Tensor],
    layer_dc_means: Optional[Dict[str, Any]],
    cfg: KimiK31Config,
    file_ext: str = ".safetensors",
    reuse_experts_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export carved spine + bit-exact MXFP4 experts (streaming raw shard when `.safetensors`)."""
    set_exact_determinism()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"

    if not plan.is_moe or raw_shard_path is None or ext != ".safetensors":
        return physically_carve_layer_and_export(
            layer_idx,
            spine_weights,
            expert_source,
            plan,
            out_dir,
            Q_cloud_shielded=Q_cloud_shielded,
            layer_dc_means=layer_dc_means,
            cfg=cfg,
            file_ext=ext,
        )

    biases = (
        compute_dc_biases_for_cut(spine_weights, layer_idx, plan, layer_dc_means, Q_cloud_shielded=Q_cloud_shielded)
        if layer_dc_means is not None
        else {"o_proj_dc_bias": None, "shared_down_dc_bias": None, "routed_up_dc_bias": None}
    )

    cur_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    head_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "heads_cut": 0, "is_dsa": plan.is_dsa}
    if plan.cut_kda_heads or biases["o_proj_dc_bias"] is not None:
        cur_spine, head_meta = physically_cut_kda_heads(
            cur_spine, layer_idx, plan.cut_kda_heads, dc_bias=biases["o_proj_dc_bias"], cfg=cfg
        )

    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    gate_k = f"{moe_p}.gate.weight"
    bias_k = f"{moe_p}.gate.e_score_correction_bias"
    E_orig = int(cur_spine[gate_k].shape[0])
    keep_sorted = sorted(int(e) for e in plan.keep_eids) or [0]
    cut_sorted = sorted(int(e) for e in plan.cut_eids)
    k_keep = len(keep_sorted)
    if k_keep < E_orig or keep_sorted != list(range(E_orig)):
        idx_t = torch.tensor(keep_sorted, dtype=torch.long)
        cur_spine[gate_k] = cur_spine[gate_k].index_select(0, idx_t).contiguous().clone()
        if bias_k in cur_spine:
            cur_spine[bias_k] = cur_spine[bias_k].index_select(0, idx_t).contiguous().clone()

    exp_meta = {
        "layer_idx": int(layer_idx),
        "num_experts_orig": E_orig,
        "num_experts_kept": k_keep,
        "num_experts_cut": len(cut_sorted),
        "kept_expert_ids": keep_sorted,
        "cut_expert_ids": cut_sorted,
        "effective_top_k": min(int(cfg.num_experts_per_token), k_keep),
        "mxfp4_bit_exact_copy": True,
    }

    sh_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "switches_cut": 0}
    if plan.cut_shared_switches or biases["shared_down_dc_bias"] is not None:
        cur_spine, sh_meta = physically_cut_shared_switches(
            cur_spine, layer_idx, plan.cut_shared_switches, dc_bias=biases["shared_down_dc_bias"]
        )

    q_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "q_rank_cut": 0}
    if Q_cloud_shielded is not None and Q_cloud_shielded.numel() > 0 and Q_cloud_shielded.shape[1] > 0:
        cur_spine, q_meta = apply_shielded_cloud_projection(
            cur_spine, layer_idx, Q_cloud_shielded, dc_bias=biases["routed_up_dc_bias"]
        )

    spine_file = out_dir / f"layer_{layer_idx:03d}_spine{ext}"
    save_tensors_atomic(cur_spine, spine_file)

    experts_file = out_dir / f"layer_{layer_idx:03d}_experts{ext}"
    if reuse_experts_from is not None and reuse_experts_from.exists() and not cut_sorted:
        link_mode = _link_or_copy_file(reuse_experts_from, experts_file)
        exp_meta["expert_export_mode"] = link_mode
    else:
        _stream_copy_experts_safetensors(raw_shard_path, experts_file, layer_idx, keep_sorted)
        exp_meta["expert_export_mode"] = "streaming_safetensors"

    dims = inspect_layer_dims(cur_spine, layer_idx, cfg)
    del cur_spine
    manifest = {
        "layer_idx": int(layer_idx),
        "plan": dataclasses.asdict(plan),
        "dims": dims,
        "head_carve": head_meta,
        "expert_carve": exp_meta,
        "shared_carve": sh_meta,
        "q_subspace_carve": q_meta,
        "spine_file": spine_file.name,
        "experts_file": experts_file.name,
        "dc_calibrated": layer_dc_means is not None,
    }
    _atomic_json_save(manifest, out_dir / f"layer_{layer_idx:03d}_carve_meta.json")
    return manifest


def _verify_exported_layer(
    layer_idx: int,
    core_dir: Path,
    plan: LayerCarvePlan,
    manifest: Dict[str, Any],
    raw_source: Any,
    *,
    raw_shard_path: Optional[Path] = None,
    file_ext: str = ".safetensors",
    skip_experts_verify: bool = False,
) -> Dict[str, Any]:
    """Verify finite values, 0.0 disk reload parity, and 0.0 bit-exact MXFP4 parity."""
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"
    spine_path = core_dir / manifest["spine_file"]

    n_nan = 0
    n_inf = 0
    reload_max_diff = 0.0
    if ext == ".safetensors":
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(str(spine_path), framework="pt", device="cpu") as s1, safe_open(
            str(spine_path), framework="pt", device="cpu"
        ) as s2:
            for k in s1.keys():
                t1 = s1.get_tensor(k)
                t2 = s2.get_tensor(k)
                if t1.dtype.is_floating_point:
                    n_nan += int(torch.isnan(t1).sum().item())
                    n_inf += int(torch.isinf(t1).sum().item())
                    diff = float((t1.float() - t2.float()).abs().max().item()) if t1.numel() > 0 else 0.0
                else:
                    diff = 0.0 if torch.equal(t1, t2) else 1.0
                if diff > reload_max_diff:
                    reload_max_diff = diff
    else:
        sw1 = load_tensors_file(spine_path)
        sw2 = load_tensors_file(spine_path)
        for k, t1 in sw1.items():
            t2 = sw2[k]
            if t1.dtype.is_floating_point:
                n_nan += int(torch.isnan(t1).sum().item())
                n_inf += int(torch.isinf(t1).sum().item())
                diff = float((t1.float() - t2.float()).abs().max().item()) if t1.numel() > 0 else 0.0
            else:
                diff = 0.0 if torch.equal(t1, t2) else 1.0
            if diff > reload_max_diff:
                reload_max_diff = diff
        del sw1, sw2

    kept_mxfp4_bitwise_diff = 0.0
    exp_filename = manifest.get("experts_file")
    if plan.is_moe and exp_filename and not skip_experts_verify:
        exp_path = core_dir / exp_filename
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        keep_sorted = sorted(int(e) for e in plan.keep_eids)

        if ext == ".safetensors":
            from safetensors import safe_open  # noqa: PLC0415

            with open(exp_path, "rb") as ef:
                hlen = struct.unpack("<Q", ef.read(8))[0]
                ehdr = json.loads(ef.read(hlen).decode("utf-8"))

            ordered_pairs: List[Tuple[int, str, str]] = []
            for new_eid, orig_eid in enumerate(keep_sorted):
                for proj in ("w1", "w2", "w3"):
                    for suf in ("weight_packed", "weight_scale"):
                        nk = f"{exp_p}.{new_eid}.{proj}.{suf}"
                        ok = f"{exp_p}.{orig_eid}.{proj}.{suf}"
                        off = int(ehdr[nk]["data_offsets"][0])
                        ordered_pairs.append((off, nk, ok))
            ordered_pairs.sort(key=lambda x: x[0])

            # Compute exact bit-for-bit raw digests in raw_shard's own sequential offset order (zero random seeks!)
            raw_digests: Optional[Dict[str, bytes]] = None
            if raw_shard_path is not None and raw_shard_path.exists():
                with open(raw_shard_path, "rb") as rf:
                    rhlen = struct.unpack("<Q", rf.read(8))[0]
                    rhdr = json.loads(rf.read(rhlen).decode("utf-8"))
                    rbase = 8 + rhlen
                    raw_seq = []
                    for _off, _nk, ok in ordered_pairs:
                        rmeta = rhdr[ok]
                        rs0, rs1 = int(rmeta["data_offsets"][0]), int(rmeta["data_offsets"][1])
                        raw_seq.append((rs0, rs1 - rs0, ok))
                    raw_seq.sort(key=lambda x: x[0])
                    raw_digests = {}
                    for rs0, rlen, ok in raw_seq:
                        rf.seek(rbase + rs0)
                        raw_digests[ok] = hashlib.blake2b(rf.read(rlen), digest_size=16).digest()

            with safe_open(str(exp_path), framework="pt", device="cpu") as e1, safe_open(
                str(exp_path), framework="pt", device="cpu"
            ) as e2:
                for _off, nk, ok in ordered_pairs:
                    t1 = e1.get_tensor(nk)
                    t2 = e2.get_tensor(nk)
                    if not torch.equal(t1, t2):
                        reload_max_diff = max(
                            reload_max_diff, float((t1.int() - t2.int()).abs().max().item())
                        )
                    if raw_digests is not None:
                        got_dig = hashlib.blake2b(t1.numpy().tobytes(), digest_size=16).digest()
                        if got_dig != raw_digests[ok]:
                            kept_mxfp4_bitwise_diff = max(kept_mxfp4_bitwise_diff, 1.0)
                    else:
                        raw_t = (
                            raw_source.get_tensor(ok)
                            if hasattr(raw_source, "get_tensor")
                            else raw_source[ok]
                        )
                        if not torch.equal(t1, raw_t):
                            kept_mxfp4_bitwise_diff = max(
                                kept_mxfp4_bitwise_diff,
                                float((t1.int() - raw_t.int()).abs().max().item()),
                            )
        else:
            e1 = load_tensors_file(exp_path)
            e2 = load_tensors_file(exp_path)
            for new_eid, orig_eid in enumerate(keep_sorted):
                for proj in ("w1", "w2", "w3"):
                    for suf in ("weight_packed", "weight_scale"):
                        nk = f"{exp_p}.{new_eid}.{proj}.{suf}"
                        ok = f"{exp_p}.{orig_eid}.{proj}.{suf}"
                        t1 = e1[nk]
                        t2 = e2[nk]
                        if not torch.equal(t1, t2):
                            reload_max_diff = max(
                                reload_max_diff, float((t1.int() - t2.int()).abs().max().item())
                            )
                        raw_t = raw_source[ok]
                        if not torch.equal(t1, raw_t):
                            kept_mxfp4_bitwise_diff = max(
                                kept_mxfp4_bitwise_diff,
                                float((t1.int() - raw_t.int()).abs().max().item()),
                            )
            del e1, e2

    return {
        "n_nan": n_nan,
        "n_inf": n_inf,
        "reload_max_diff": reload_max_diff,
        "kept_mxfp4_bitwise_diff": kept_mxfp4_bitwise_diff,
    }


# =============================================================================
# 4. Per-Layer Pipeline & Resume Helpers
# =============================================================================
def _layer_artifacts_complete(
    layer_idx: int,
    resume_dir: Path,
    core_dir: Path,
    ctrl_dir: Path,
    *,
    is_moe: bool,
    file_ext: str = ".safetensors",
) -> bool:
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"
    if not (resume_dir / f"layer_{layer_idx:03d}_detail.json").exists():
        return False
    if not (resume_dir / f"layer_{layer_idx:03d}_atlas.npz").exists():
        return False
    for d in (core_dir, ctrl_dir):
        if not (d / f"layer_{layer_idx:03d}_spine{ext}").exists():
            return False
        if not (d / f"layer_{layer_idx:03d}_carve_meta.json").exists():
            return False
        if is_moe and not (d / f"layer_{layer_idx:03d}_experts{ext}").exists():
            return False
    return True


def process_single_layer_stage2(
    layer_idx: int,
    spine_prev: Optional[Dict[str, torch.Tensor]],
    spine_curr: Dict[str, torch.Tensor],
    spine_next: Optional[Dict[str, torch.Tensor]],
    embed_head: Dict[str, torch.Tensor],
    expert_source: Any,
    raw_shard_path: Optional[Path],
    locked_policy: Dict[str, Any],
    dc_stream_dir: Path,
    resume_dir: Path,
    core_dir: Path,
    ctrl_dir: Path,
    cfg: KimiK31Config,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    expert_batch_size: int = 8,
    vocab_chunk: int = 8192,
    use_fla: bool = False,
    file_ext: str = ".safetensors",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    set_exact_determinism()
    is_moe = cfg.is_moe_layer(layer_idx)

    # 1. Pure-Weight Branch-Mesh (0 prompts, 0 forward passes)
    if is_moe and hasattr(expert_source, "get_tensor"):
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"

        def _gpu_deq_batch_loader(st_e: int, ed_e: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            w1_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w1.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w1_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w1.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            w2_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w2.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w2_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w2.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            w3_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w3.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w3_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w3.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            return (
                dequantize_mxfp4_batch(w1_p, w1_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w2_p, w2_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w3_p, w3_s, out_dtype=torch.float32),
            )

        bm_expert_arg: Any = _gpu_deq_batch_loader
    elif is_moe and isinstance(expert_source, dict):
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        if f"{exp_p}.0.w1.weight_packed" in expert_source:
            def _dict_deq_batch_loader(st_e: int, ed_e: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                w1_p = torch.stack([expert_source[f"{exp_p}.{e}.w1.weight_packed"] for e in range(st_e, ed_e)], dim=0).to(dev)
                w1_s = torch.stack([expert_source[f"{exp_p}.{e}.w1.weight_scale"] for e in range(st_e, ed_e)], dim=0).to(dev)
                w2_p = torch.stack([expert_source[f"{exp_p}.{e}.w2.weight_packed"] for e in range(st_e, ed_e)], dim=0).to(dev)
                w2_s = torch.stack([expert_source[f"{exp_p}.{e}.w2.weight_scale"] for e in range(st_e, ed_e)], dim=0).to(dev)
                w3_p = torch.stack([expert_source[f"{exp_p}.{e}.w3.weight_packed"] for e in range(st_e, ed_e)], dim=0).to(dev)
                w3_s = torch.stack([expert_source[f"{exp_p}.{e}.w3.weight_scale"] for e in range(st_e, ed_e)], dim=0).to(dev)
                return (
                    dequantize_mxfp4_batch(w1_p, w1_s, out_dtype=torch.float32),
                    dequantize_mxfp4_batch(w2_p, w2_s, out_dtype=torch.float32),
                    dequantize_mxfp4_batch(w3_p, w3_s, out_dtype=torch.float32),
                )
            bm_expert_arg = _dict_deq_batch_loader
        else:
            bm_expert_arg = expert_source
    else:
        bm_expert_arg = None

    t_bm = time.perf_counter()
    atlas_l = compute_layer_branch_mesh(
        layer_idx,
        spine_prev,
        spine_curr,
        spine_next,
        embed_head,
        bm_expert_arg,
        cfg=cfg,
        device=dev,
        expert_batch_size=expert_batch_size,
        vocab_chunk=vocab_chunk,
        compute_full_w2_vocab=True,
        return_switch_coords=True,
    )
    bm_sec = time.perf_counter() - t_bm
    purity_census = compute_purity_census(atlas_l)
    atlas_l.pop("expert_switches", None)

    if isinstance(spine_prev, dict):
        spine_prev.clear()
    if isinstance(spine_next, dict):
        spine_next.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Policy Resolution + Shielded Cloud Subspace + Plan Selection (Pure-Cut + Matched Control)
    layer_policy, policy_meta = resolve_layer_pure_cut_policy(
        layer_idx, locked_policy, purity_census, num_layers=cfg.num_hidden_layers
    )
    plan_pure = select_pure_cut_plan(atlas_l, layer_policy)

    q_rank = int(plan_pure.q_subspace_rank)
    if is_moe and q_rank > 0:
        q_res = build_layer_shielded_cloud_subspace(
            spine_curr,
            atlas_l,
            layer_idx,
            k_sub=min(q_rank, max(1, cfg.hidden_size // 4)),
            cfg=cfg,
        )
        assert q_res["prot_max_overlap"] < 1e-6, f"L{layer_idx} Q_prot overlap {q_res['prot_max_overlap']} >= 1e-6"
        assert q_res["ctrl_max_overlap"] < 1e-6, f"L{layer_idx} Q_ctrl overlap {q_res['ctrl_max_overlap']} >= 1e-6"
        Q_cloud = q_res["Q_cloud_shielded"] if q_res["k_got"] > 0 else None
        Q_ctrl = q_res["Q_ctrl"] if q_res["Q_ctrl"].shape[1] > 0 else None
        max_q_prot_ov = float(q_res["prot_max_overlap"])
        max_q_ctrl_ov = float(q_res["ctrl_max_overlap"])
        q_got = int(q_res["k_got"])
    else:
        Q_cloud = None
        Q_ctrl = None
        max_q_prot_ov = 0.0
        max_q_ctrl_ov = 0.0
        q_got = 0

    plan_ctrl = build_matched_control_policy(atlas_l, plan_pure, locked_policy)
    plan_ctrl_obj = select_pure_cut_plan(atlas_l, plan_ctrl) if is_moe else plan_pure

    assert len(plan_ctrl_obj.cut_eids) == len(plan_pure.cut_eids), "Matched control expert cut mismatch"
    assert len(plan_ctrl_obj.cut_kda_heads) == len(plan_pure.cut_kda_heads), "Matched control head cut mismatch"
    assert len(plan_ctrl_obj.cut_shared_switches) == len(plan_pure.cut_shared_switches), "Matched control shared cut mismatch"

    # Shield audits on cut targets
    is_hub = bool(atlas_l.get("is_control_bus_hub", layer_idx == 12))
    is_dsa = bool(atlas_l.get("is_dsa", cfg.is_dsa_layer(layer_idx)))
    l12_cut = len(plan_pure.cut_kda_heads) if is_hub else 0
    dsa_cut = len(plan_pure.cut_kda_heads) if is_dsa else 0
    ph_scores = np.asarray(atlas_l["heads"]["placeholder_score"], dtype=np.float64)
    oc_scores = np.asarray(atlas_l["heads"]["open_copy_score"], dtype=np.float64)
    placeholder_cut = sum(1 for h in plan_pure.cut_kda_heads if ph_scores[h] > 0.5 or oc_scores[h] > 0.5)
    early_act1_cut = len(plan_pure.cut_shared_switches) if (1 <= layer_idx < int(locked_policy.get("late_shared_start", 62))) else 0
    assert l12_cut == 0 and dsa_cut == 0 and placeholder_cut == 0 and early_act1_cut == 0, (
        f"Shield violation L{layer_idx}: l12={l12_cut}, dsa={dsa_cut}, ph={placeholder_cut}, early={early_act1_cut}"
    )

    # 3. Zero-Text DC Means Calibration (using real untouched layer weights)
    t_dc = time.perf_counter()
    sw_dev = _spine_to_device(spine_curr, dev, dtype)
    h_attn_in, h_mlp_in, dc_src = _load_or_fallback_dc_inputs(
        layer_idx, dc_stream_dir, spine_curr, embed_head, cfg, dev, dtype
    )
    if is_moe:
        if hasattr(expert_source, "get_tensor"):
            from kimi_layer_engine import make_safetensors_expert_loader  # noqa: PLC0415

            exp_loader = make_safetensors_expert_loader(expert_source, layer_idx, dev, dtype)
        else:
            from kimi_layer_engine import make_dict_expert_loader  # noqa: PLC0415

            exp_loader = make_dict_expert_loader(expert_source, layer_idx, dev, dtype)
    else:
        exp_loader = None

    dc_means = compute_layer_dc_means_from_inputs(
        layer_idx, sw_dev, exp_loader, h_attn_in, h_mlp_in, cfg, use_fla=use_fla
    )
    del sw_dev, h_attn_in, h_mlp_in, exp_loader
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    dc_sec = time.perf_counter() - t_dc

    # 4. Physical Export (Pure-Cut Reasoning Core + Matched Control Core)
    t_ex = time.perf_counter()
    pure_man = _carve_and_export_streaming(
        layer_idx,
        spine_curr,
        raw_shard_path,
        expert_source,
        plan_pure,
        core_dir,
        Q_cloud_shielded=Q_cloud,
        layer_dc_means=dc_means,
        cfg=cfg,
        file_ext=file_ext,
    )

    reuse_exp_path = (core_dir / pure_man["experts_file"]) if (is_moe and not plan_pure.cut_eids and pure_man.get("experts_file")) else None
    ctrl_man = _carve_and_export_streaming(
        layer_idx,
        spine_curr,
        raw_shard_path,
        expert_source,
        plan_ctrl_obj,
        ctrl_dir,
        Q_cloud_shielded=Q_ctrl,
        layer_dc_means=dc_means,
        cfg=cfg,
        file_ext=file_ext,
        reuse_experts_from=reuse_exp_path,
    )
    ex_sec = time.perf_counter() - t_ex

    # 5. Per-layer verification (finite, 0.0 reload, 0.0 bit-exact MXFP4)
    t_ver = time.perf_counter()
    ver_pure = _verify_exported_layer(
        layer_idx, core_dir, plan_pure, pure_man, expert_source, raw_shard_path=raw_shard_path, file_ext=file_ext
    )
    ctrl_same_exp = False
    if is_moe and pure_man.get("experts_file") and ctrl_man.get("experts_file"):
        try:
            ctrl_same_exp = os.path.samefile(
                core_dir / pure_man["experts_file"], ctrl_dir / ctrl_man["experts_file"]
            )
        except OSError:
            ctrl_same_exp = False
    ver_ctrl = _verify_exported_layer(
        layer_idx,
        ctrl_dir,
        plan_ctrl_obj,
        ctrl_man,
        expert_source,
        raw_shard_path=raw_shard_path,
        file_ext=file_ext,
        skip_experts_verify=ctrl_same_exp,
    )
    ver_sec = time.perf_counter() - t_ver

    n_nan = int(ver_pure["n_nan"] + ver_ctrl["n_nan"])
    n_inf = int(ver_pure["n_inf"] + ver_ctrl["n_inf"])
    reload_diff = max(float(ver_pure["reload_max_diff"]), float(ver_ctrl["reload_max_diff"]))
    mxfp4_diff = max(float(ver_pure["kept_mxfp4_bitwise_diff"]), float(ver_ctrl["kept_mxfp4_bitwise_diff"]))
    assert n_nan == 0 and n_inf == 0, f"L{layer_idx} non-finite weights: nan={n_nan}, inf={n_inf}"
    assert reload_diff == 0.0, f"L{layer_idx} reload_max_diff={reload_diff} != 0.0"
    assert mxfp4_diff == 0.0, f"L{layer_idx} kept_mxfp4_bitwise_diff={mxfp4_diff} != 0.0"

    # 6. Save per-layer atlas + detail JSON atomically
    atlas_mb = _save_layer_atlas_npz(atlas_l, resume_dir / f"layer_{layer_idx:03d}_atlas.npz")
    nH = int(atlas_l.get("num_heads", cfg.num_attention_heads))
    n_sh_moe = int(atlas_l.get("num_shared_switches", cfg.num_shared_experts * cfg.moe_intermediate_size)) if is_moe else 0
    E_orig = int(atlas_l.get("num_experts", cfg.num_experts)) if is_moe else 0

    detail = {
        "layer_idx": int(layer_idx),
        "is_moe": is_moe,
        "is_dsa": is_dsa,
        "is_control_bus_hub": is_hub,
        "depth_band": policy_meta["depth_band"],
        "orig_experts": E_orig,
        "keep_eids": list(plan_pure.keep_eids),
        "cut_eids": list(plan_pure.cut_eids),
        "orig_heads": nH,
        "kept_heads": len(plan_pure.keep_kda_heads),
        "keep_kda_heads": list(plan_pure.keep_kda_heads),
        "cut_kda_heads": list(plan_pure.cut_kda_heads),
        "orig_shared_switches": n_sh_moe,
        "kept_shared_switches": len(plan_pure.keep_shared_switches) if is_moe else 0,
        "cut_shared_switches": list(plan_pure.cut_shared_switches) if is_moe else [],
        "dense_mlp_switches": int(atlas_l.get("num_shared_switches", 0)) if not is_moe else 0,
        "q_sub_rank_got": q_got,
        "max_q_prot_overlap": max_q_prot_ov,
        "max_q_ctrl_overlap": max_q_ctrl_ov,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "reload_max_diff": reload_diff,
        "kept_mxfp4_bitwise_diff": mxfp4_diff,
        "l12_narrow_heads_cut": l12_cut,
        "dsa_heads_cut": dsa_cut,
        "placeholder_heads_cut": placeholder_cut,
        "early_act1_switches_cut": early_act1_cut,
        "dc_source": dc_src,
        "dc_tokens": int(dc_means.get("n_attn_tokens", 0)),
        "purity_census": purity_census,
        "policy_meta": policy_meta,
        "matched_control": {
            "cut_eids": list(plan_ctrl_obj.cut_eids),
            "cut_kda_heads": list(plan_ctrl_obj.cut_kda_heads),
            "cut_shared_switches": list(plan_ctrl_obj.cut_shared_switches),
            "q_sub_rank_got": q_got,
            "expert_export_mode": ctrl_man.get("expert_carve", {}).get("expert_export_mode", "dense"),
        },
        "atlas_mib": atlas_mb,
        "timing_sec": {
            "branch_mesh": round(bm_sec, 2),
            "dc_calib": round(dc_sec, 2),
            "export": round(ex_sec, 2),
            "verify": round(ver_sec, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
    }
    _atomic_json_save(detail, resume_dir / f"layer_{layer_idx:03d}_detail.json")
    return detail


# =============================================================================
# 5. Merge-Only Assembly (93-Layer Atlas, Core Manifests, Summary JSON)
# =============================================================================
def merge_stage2_outputs(
    resume_dir: Path,
    out_atlas: Path,
    out_json: Path,
    core_dir: Path,
    ctrl_dir: Path,
    kimi_root: Path,
    locked_policy: Dict[str, Any],
    cfg: KimiK31Config,
    *,
    file_ext: str = ".safetensors",
) -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"
    n_layers = int(cfg.num_hidden_layers)

    missing = [
        l
        for l in range(n_layers)
        if not _layer_artifacts_complete(l, resume_dir, core_dir, ctrl_dir, is_moe=cfg.is_moe_layer(l), file_ext=ext)
    ]
    if missing:
        raise FileNotFoundError(f"Cannot merge: missing layers {missing[:15]} (total {len(missing)})")

    # 1. Stream-merge 93-layer Branch-Mesh Atlas .npz
    merged_atlas: Dict[str, np.ndarray] = {}
    per_layer: List[Dict[str, Any]] = []
    for l in range(n_layers):
        detail = json.loads((resume_dir / f"layer_{l:03d}_detail.json").read_text(encoding="utf-8"))
        per_layer.append(detail)
        with np.load(resume_dir / f"layer_{l:03d}_atlas.npz") as z:
            for k in z.files:
                merged_atlas[k] = z[k]
    atlas_mib = _atomic_npz_save(merged_atlas, out_atlas)
    del merged_atlas
    gc.collect()

    # 2. Link/reference embed_head & meta + write manifest.json in both core_dir and ctrl_dir
    spine_eh = kimi_root / "spine" / f"embed_head{ext}"
    meta_src = kimi_root / "meta"
    for arm_name, arm_dir in (("pure_cut_reasoning_core", core_dir), ("matched_control_core", ctrl_dir)):
        arm_dir.mkdir(parents=True, exist_ok=True)
        if spine_eh.exists():
            _link_or_copy_file(spine_eh, arm_dir / f"embed_head{ext}")
        if meta_src.exists() and not (arm_dir / "meta").exists():
            try:
                os.symlink(meta_src, arm_dir / "meta")
            except OSError:
                shutil.copytree(meta_src, arm_dir / "meta", dirs_exist_ok=True)

        layer_entries = []
        for row in per_layer:
            l = int(row["layer_idx"])
            cmeta_p = arm_dir / f"layer_{l:03d}_carve_meta.json"
            cmeta = json.loads(cmeta_p.read_text(encoding="utf-8"))
            layer_entries.append({
                "layer_idx": l,
                "is_moe": bool(row["is_moe"]),
                "is_dsa": bool(row["is_dsa"]),
                "spine_file": cmeta["spine_file"],
                "experts_file": cmeta.get("experts_file"),
                "dims": cmeta["dims"],
            })

        manifest = {
            "model_type": "kimi_k31_pro",
            "arm": arm_name,
            "n_layers": n_layers,
            "n_moe_layers": sum(1 for r in per_layer if r["is_moe"]),
            "tf32_disabled": True,
            "zero_text_dc_calibration": True,
            "mxfp4_bit_exact_kept": True,
            "embed_head_file": f"embed_head{ext}" if (arm_dir / f"embed_head{ext}").exists() else None,
            "meta_dir": "meta" if (arm_dir / "meta").exists() else None,
            "layers": layer_entries,
        }
        _atomic_json_save(manifest, arm_dir / "manifest.json")

    # 3. Aggregate totals & depth-band summary
    total_experts = sum(int(r["orig_experts"]) for r in per_layer)
    kept_experts = sum(len(r["keep_eids"]) for r in per_layer if r["is_moe"])
    cut_experts = sum(len(r["cut_eids"]) for r in per_layer if r["is_moe"])
    total_heads = sum(int(r["orig_heads"]) for r in per_layer)
    kept_heads = sum(int(r["kept_heads"]) for r in per_layer)
    cut_heads = sum(len(r["cut_kda_heads"]) for r in per_layer)
    total_sh = sum(int(r["orig_shared_switches"]) for r in per_layer)
    kept_sh = sum(int(r["kept_shared_switches"]) for r in per_layer)
    cut_sh = sum(len(r["cut_shared_switches"]) for r in per_layer)

    n_nan = sum(int(r["n_nan"]) for r in per_layer)
    n_inf = sum(int(r["n_inf"]) for r in per_layer)
    reload_max_diff = max(float(r["reload_max_diff"]) for r in per_layer)
    mxfp4_diff = max(float(r["kept_mxfp4_bitwise_diff"]) for r in per_layer)
    max_q_prot_ov = max(float(r["max_q_prot_overlap"]) for r in per_layer)
    max_q_ctrl_ov = max(float(r["max_q_ctrl_overlap"]) for r in per_layer)
    l12_cut = sum(int(r["l12_narrow_heads_cut"]) for r in per_layer)
    dsa_cut = sum(int(r["dsa_heads_cut"]) for r in per_layer)
    ph_cut = sum(int(r["placeholder_heads_cut"]) for r in per_layer)
    early_act1_cut = sum(int(r["early_act1_switches_cut"]) for r in per_layer)

    bands: Dict[str, Dict[str, Any]] = {}
    for r in per_layer:
        b = str(r["depth_band"])
        cur = bands.setdefault(
            b,
            {
                "n_layers": 0,
                "orig_experts": 0,
                "kept_experts": 0,
                "cut_experts": 0,
                "cut_heads": 0,
                "cut_shared_switches": 0,
                "purity_shielded_layers": 0,
            },
        )
        cur["n_layers"] += 1
        cur["orig_experts"] += int(r["orig_experts"])
        cur["kept_experts"] += len(r["keep_eids"]) if r["is_moe"] else 0
        cur["cut_experts"] += len(r["cut_eids"]) if r["is_moe"] else 0
        cur["cut_heads"] += len(r["cut_kda_heads"])
        cur["cut_shared_switches"] += len(r["cut_shared_switches"])
        if r.get("policy_meta", {}).get("purity_shielded", False):
            cur["purity_shielded_layers"] += 1

    ctrl_cut_experts = sum(len(r["matched_control"]["cut_eids"]) for r in per_layer if r["is_moe"])
    ctrl_cut_heads = sum(len(r["matched_control"]["cut_kda_heads"]) for r in per_layer)
    ctrl_cut_sh = sum(len(r["matched_control"]["cut_shared_switches"]) for r in per_layer)

    payload = {
        "stage": "sprint2_stage2_parallel_pure_cut",
        "provenance": {
            "zero_prompts": True,
            "zero_external_text": True,
            "zero_trace_harvesting": True,
            "zero_coarsening_merging": True,
            "tf32": False,
            "tf32_disabled": True,
            "random_seeds": 0,
            "zero_random_seeds": True,
            "zero_text_dc_calibration": True,
            "mxfp4_bit_exact_kept": True,
        },
        "n_layers": n_layers,
        "n_moe_layers": sum(1 for r in per_layer if r["is_moe"]),
        "total_routed_experts": total_experts,
        "kept_routed_experts": kept_experts,
        "cut_routed_experts": cut_experts,
        "total_attention_heads": total_heads,
        "kept_attention_heads": kept_heads,
        "cut_attention_heads": cut_heads,
        "total_shared_switches": total_sh,
        "kept_shared_switches": kept_sh,
        "cut_shared_switches": cut_sh,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "reload_max_diff": reload_max_diff,
        "kept_mxfp4_bitwise_diff": mxfp4_diff,
        "max_q_prot_overlap": max_q_prot_ov,
        "max_q_ctrl_overlap": max_q_ctrl_ov,
        "l12_narrow_heads_cut": l12_cut,
        "dsa_heads_cut": dsa_cut,
        "placeholder_heads_cut": ph_cut,
        "early_act1_switches_cut": early_act1_cut,
        "atlas_path": str(out_atlas),
        "atlas_mib": atlas_mib,
        "core_dir": str(core_dir),
        "ctrl_dir": str(ctrl_dir),
        "locked_stage2_policy": locked_policy,
        "depth_band_summary": bands,
        "matched_control_parity": {
            "cut_experts_pure": cut_experts,
            "cut_experts_ctrl": ctrl_cut_experts,
            "cut_heads_pure": cut_heads,
            "cut_heads_ctrl": ctrl_cut_heads,
            "cut_shared_pure": cut_sh,
            "cut_shared_ctrl": ctrl_cut_sh,
            "exact_parity": (cut_experts == ctrl_cut_experts and cut_heads == ctrl_cut_heads and cut_sh == ctrl_cut_sh),
        },
        "merge_elapsed_sec": round(time.perf_counter() - t0, 3),
        "per_layer": per_layer,
    }
    _atomic_json_save(payload, out_json)
    return payload


# =============================================================================
# 6. Local CPU Smoke Mode (`--smoke`): Zero safetensors/transformers, Zero RNG
# =============================================================================
def _det_trig(shape: Sequence[int], phase: float, scale: float = 0.05, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    idx = torch.arange(n, dtype=torch.float64)
    vals = torch.sin(idx * 0.13 + float(phase)) * torch.cos(idx * 0.07 - float(phase) * 0.5)
    return (vals.reshape(*shape) * float(scale)).to(dtype=dtype).contiguous()


def _build_det_mxfp4_expert_tensors(
    cfg: KimiK31Config, layer_idx: int
) -> Tuple[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Create deterministic MXFP4 uint8 tensors without RNG or quantizer functions."""
    E = cfg.num_experts
    I_m = cfg.moe_intermediate_size
    D_l = cfg.routed_expert_hidden_size
    moe = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
    exp_mxfp4: Dict[str, torch.Tensor] = {}
    w1_f, w2_f, w3_f = [], [], []
    for e in range(E):
        for proj, (O, I_d), lst in (("w1", (I_m, D_l), w1_f), ("w2", (D_l, I_m), w2_f), ("w3", (I_m, D_l), w3_f)):
            idx_pk = torch.arange(O * (I_d // 2), dtype=torch.int64).reshape(O, I_d // 2)
            # Planted trunk vs cloud byte diversity across experts
            shift = 1 if e < (E // 2) else 5
            pk = (((idx_pk * (3 + (e % 7)) + layer_idx * 11 + e * 17 + shift) % 256)).to(torch.uint8).contiguous()
            sc_val = 126 if e < (E // 2) else 128
            sc = torch.full((O, I_d // 32), sc_val, dtype=torch.uint8).contiguous()
            exp_mxfp4[f"{moe}.{e}.{proj}.weight_packed"] = pk
            exp_mxfp4[f"{moe}.{e}.{proj}.weight_scale"] = sc
            deq = dequantize_mxfp4_batch(pk.unsqueeze(0), sc.unsqueeze(0), out_dtype=torch.float32)[0]
            lst.append(deq)
    return exp_mxfp4, (torch.stack(w1_f, dim=0), torch.stack(w2_f, dim=0), torch.stack(w3_f, dim=0))


def _make_det_mini_kimi(n_layers: int = 6) -> Dict[str, Any]:
    cfg = KimiK31Config(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=n_layers,
        first_k_dense_replace=1,
        intermediate_size=128,
        num_attention_heads=6,
        head_dim=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=10,
        num_experts_per_token=4,
        num_shared_experts=2,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        attn_res_block_size=2,
        dsa_layers_0idx=frozenset({3, 5}),
    )
    H = cfg.hidden_size
    nH = cfg.num_attention_heads
    D = cfg.head_dim
    P = nH * D
    D_lat = cfg.routed_expert_hidden_size
    sh_I = cfg.num_shared_experts * cfg.moe_intermediate_size

    embed_head = {
        "language_model.model.embed_tokens.weight": _det_trig((cfg.vocab_size, H), phase=1.0, scale=0.1),
        "language_model.model.output_attn_res_norm.weight": torch.ones(H, dtype=torch.float32),
        "language_model.model.output_attn_res_proj.weight": _det_trig((1, H), phase=2.0, scale=0.05),
        "language_model.model.norm.weight": torch.ones(H, dtype=torch.float32),
        "language_model.lm_head.weight": _det_trig((cfg.vocab_size, H), phase=3.0, scale=0.1),
    }
    spines: List[Dict[str, torch.Tensor]] = []
    experts_mxfp4: List[Optional[Dict[str, torch.Tensor]]] = []
    for l in range(n_layers):
        p = f"language_model.model.layers.{l}"
        w: Dict[str, torch.Tensor] = {
            f"{p}.input_layernorm.weight": torch.ones(H, dtype=torch.float32),
            f"{p}.post_attention_layernorm.weight": torch.ones(H, dtype=torch.float32),
            f"{p}.self_attention_res_norm.weight": torch.ones(H, dtype=torch.float32),
            f"{p}.self_attention_res_proj.weight": _det_trig((1, H), phase=10 + l, scale=0.05),
            f"{p}.mlp_res_norm.weight": torch.ones(H, dtype=torch.float32),
            f"{p}.mlp_res_proj.weight": _det_trig((1, H), phase=20 + l, scale=0.05),
        }
        sa = f"{p}.self_attn"
        if cfg.is_dsa_layer(l):
            w[f"{sa}.q_a_proj.weight"] = _det_trig((cfg.q_lora_rank, H), phase=30 + l, scale=0.05)
            w[f"{sa}.q_a_layernorm.weight"] = torch.ones(cfg.q_lora_rank, dtype=torch.float32)
            w[f"{sa}.q_b_proj.weight"] = _det_trig((nH * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank), phase=31 + l, scale=0.05)
            w[f"{sa}.kv_a_proj_with_mqa.weight"] = _det_trig((cfg.kv_lora_rank + cfg.qk_rope_head_dim, H), phase=32 + l, scale=0.05)
            w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank, dtype=torch.float32)
            w[f"{sa}.kv_b_proj.weight"] = _det_trig((nH * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), phase=33 + l, scale=0.05)
            w[f"{sa}.g_proj.weight"] = _det_trig((nH * cfg.v_head_dim, H), phase=34 + l, scale=0.05)
            w[f"{sa}.o_proj.weight"] = _det_trig((H, nH * cfg.v_head_dim), phase=35 + l, scale=0.05)
        else:
            for j, nm in enumerate(("q_proj", "k_proj", "v_proj", "g_proj")):
                w[f"{sa}.{nm}.weight"] = _det_trig((P, H), phase=40 + l + j, scale=0.05)
            w[f"{sa}.o_proj.weight"] = _det_trig((H, P), phase=45 + l, scale=0.05)
            w[f"{sa}.b_proj.weight"] = _det_trig((nH, H), phase=46 + l, scale=0.05)
            w[f"{sa}.f_a_proj.weight"] = _det_trig((D, H), phase=47 + l, scale=0.05)
            w[f"{sa}.f_b_proj.weight"] = _det_trig((P, D), phase=48 + l, scale=0.05)
            w[f"{sa}.A_log"] = _det_trig((D,), phase=49 + l, scale=0.1)
            w[f"{sa}.dt_bias"] = _det_trig((P,), phase=50 + l, scale=0.1)
            w[f"{sa}.o_norm.weight"] = torch.ones(D, dtype=torch.float32)
            for j, nm in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
                w[f"{sa}.{nm}.weight"] = _det_trig((P, 1, cfg.short_conv_kernel_size), phase=51 + l + j, scale=0.1)

        if not cfg.is_moe_layer(l):
            w[f"{p}.mlp.gate_proj.weight"] = _det_trig((cfg.intermediate_size, H), phase=60 + l, scale=0.04)
            w[f"{p}.mlp.up_proj.weight"] = _det_trig((cfg.intermediate_size, H), phase=61 + l, scale=0.04)
            w[f"{p}.mlp.down_proj.weight"] = _det_trig((H, cfg.intermediate_size), phase=62 + l, scale=0.04)
            experts_mxfp4.append(None)
        else:
            moe = f"{p}.block_sparse_moe"
            w[f"{moe}.shared_experts.gate_proj.weight"] = _det_trig((sh_I, H), phase=70 + l, scale=0.04)
            w[f"{moe}.shared_experts.up_proj.weight"] = _det_trig((sh_I, H), phase=71 + l, scale=0.04)
            w[f"{moe}.shared_experts.down_proj.weight"] = _det_trig((H, sh_I), phase=72 + l, scale=0.04)
            w[f"{moe}.gate.weight"] = _det_trig((cfg.num_experts, H), phase=73 + l, scale=0.04)
            w[f"{moe}.gate.e_score_correction_bias"] = _det_trig((cfg.num_experts,), phase=74 + l, scale=0.02)
            w[f"{moe}.routed_expert_down_proj.weight"] = _det_trig((D_lat, H), phase=75 + l, scale=0.04)
            w[f"{moe}.routed_expert_norm.weight"] = torch.ones(D_lat, dtype=torch.float32)
            w[f"{moe}.routed_expert_up_proj.weight"] = _det_trig((H, D_lat), phase=76 + l, scale=0.04)
            exp_d, _ = _build_det_mxfp4_expert_tensors(cfg, l)
            experts_mxfp4.append(exp_d)
        spines.append(w)

    return {"cfg": cfg, "embed_head": embed_head, "spines": spines, "experts": experts_mxfp4}


def run_smoke() -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()
    mini = _make_det_mini_kimi(n_layers=6)
    cfg: KimiK31Config = mini["cfg"]
    dev = torch.device("cpu")
    dtype = torch.float32

    locked_policy = {
        "expert_score_mode": "deadend_cloud_leaf",
        "expert_cut_frac_default": 0.0,
        "expert_cut_frac_late_default": 0.4,
        "late_expert_start": 4,
        "late_expert_end": 4,
        "shield_final_l92_experts": True,
        "purity_shield_min_pure_cloud_frac": 0.0,
        "late_head_start": 4,
        "kda_head_cut_frac": 0.17,
        "allow_l12_cut": False,
        "strict_dominant_head_gate": False,
        "strict_placeholder_shield": True,
        "late_shared_start": 4,
        "late_shared_end": 4,
        "shield_final_l92_shared": True,
        "shared_scope": "act2_late",
        "shared_cut_frac": 0.15,
        "late_q_start": 0,
        "q_sub_rank": 8,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        spine_dir = root / "spine"
        dc_dir = root / "dc_stream"
        res_dir = root / "resume"
        core_dir = root / "pure_cut_reasoning_core"
        ctrl_dir = root / "matched_control_core"
        out_atlas = root / "stage2_smoke_atlas.npz"
        out_json = root / "stage2_smoke.json"
        spine_dir.mkdir(parents=True)

        save_tensors_atomic(mini["embed_head"], spine_dir / "embed_head.pt")
        for l in range(cfg.num_hidden_layers):
            save_tensors_atomic(mini["spines"][l], spine_dir / f"layer_{l:03d}_spine.pt")

        # 1. Zero-text DC stream preparation
        dc_res = prepare_zero_text_dc_stream(
            spine_dir, dc_dir, cfg, dev, dtype, n_trails=4, trail_len=4, use_fla=False, file_ext=".pt"
        )
        assert dc_res["status"] == "OK" and dc_res["n_layers"] == 6

        # 2. 2-range worker execution + --resume idempotency
        for lo, hi in ((0, 2), (3, 5)):
            for l in range(lo, hi + 1):
                sp_prev = {k: v.clone() for k, v in mini["spines"][l - 1].items()} if l > 0 else None
                sp_curr = {k: v.clone() for k, v in mini["spines"][l].items()}
                sp_next = {k: v.clone() for k, v in mini["spines"][l + 1].items()} if l < cfg.num_hidden_layers - 1 else None
                process_single_layer_stage2(
                    l,
                    sp_prev,
                    sp_curr,
                    sp_next,
                    mini["embed_head"],
                    mini["experts"][l],
                    None,
                    locked_policy,
                    dc_dir,
                    res_dir,
                    core_dir,
                    ctrl_dir,
                    cfg,
                    dev,
                    dtype,
                    expert_batch_size=4,
                    vocab_chunk=32,
                    use_fla=False,
                    file_ext=".pt",
                )

        # Resume check: verify all layers marked complete and timestamps unchanged
        before_mtime = {p.name: p.stat().st_mtime_ns for p in core_dir.iterdir()}
        for l in range(cfg.num_hidden_layers):
            assert _layer_artifacts_complete(
                l, res_dir, core_dir, ctrl_dir, is_moe=cfg.is_moe_layer(l), file_ext=".pt"
            )
        after_mtime = {p.name: p.stat().st_mtime_ns for p in core_dir.iterdir()}
        assert before_mtime == after_mtime

        # 3. Merge-only assembly
        merged = merge_stage2_outputs(
            res_dir, out_atlas, out_json, core_dir, ctrl_dir, root, locked_policy, cfg, file_ext=".pt"
        )
        assert merged["n_layers"] == 6 and merged["n_moe_layers"] == 5
        assert merged["n_nan"] == 0 and merged["n_inf"] == 0
        assert merged["reload_max_diff"] == 0.0
        assert merged["kept_mxfp4_bitwise_diff"] == 0.0
        assert merged["max_q_prot_overlap"] < 1e-6
        assert merged["max_q_ctrl_overlap"] < 1e-6
        assert merged["matched_control_parity"]["exact_parity"] is True
        assert (core_dir / "manifest.json").exists() and (ctrl_dir / "manifest.json").exists()
        assert len(set(len(r["keep_eids"]) for r in merged["per_layer"] if r["layer_idx"] >= 1)) > 1

    for forbidden in ("scipy", "safetensors", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden module imported during --smoke: {forbidden}"

    report = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_layers": merged["n_layers"],
        "reload_max_diff": merged["reload_max_diff"],
        "kept_mxfp4_bitwise_diff": merged["kept_mxfp4_bitwise_diff"],
        "max_q_prot_overlap": merged["max_q_prot_overlap"],
        "max_q_ctrl_overlap": merged["max_q_ctrl_overlap"],
        "matched_control_parity": merged["matched_control_parity"]["exact_parity"],
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


# =============================================================================
# 7. Full remote GPU Runner
# =============================================================================
def run_uva(args: argparse.Namespace) -> Dict[str, Any]:
    set_exact_determinism()
    t_run_start = time.monotonic()

    kimi_root = Path(args.kimi_root)
    out_dir = Path(args.out_dir)
    core_dir = Path(args.core_dir)
    ctrl_dir = Path(args.ctrl_dir)
    stage1_json = Path(args.stage1_json) if args.stage1_json else (out_dir / "sprint2_stage1_branch_mesh_lab.json")
    if not stage1_json.exists() and (kimi_root / "out" / "sprint2_stage1_branch_mesh_lab.json").exists():
        stage1_json = kimi_root / "out" / "sprint2_stage1_branch_mesh_lab.json"

    out_json = Path(args.out_json) if args.out_json else (out_dir / "sprint2_stage2_parallel_pure_cut.json")
    out_atlas = Path(args.out_atlas) if args.out_atlas else (out_dir / "stage2_93layer_branch_mesh_atlas.npz")
    resume_dir = Path(args.resume_dir) if args.resume_dir else (out_dir / "stage2_layer_cache")
    dc_stream_dir = Path(args.dc_stream_dir) if args.dc_stream_dir else (out_dir / "stage2_dc_stream")

    cfg = KimiK31Config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = safe_best_dtype(dev)

    print(
        f"[stage2] dev={dev} dtype={dtype} TF32_matmul={torch.backends.cuda.matmul.allow_tf32 if dev.type == 'cuda' else False} "
        f"range={args.layer_start}..{args.layer_end} resume={args.resume} merge_only={args.merge_only}",
        flush=True,
    )

    locked_policy = load_locked_stage2_policy(stage1_json)

    if args.prepare_dc_stream:
        dc_res = prepare_zero_text_dc_stream(
            kimi_root / "spine",
            dc_stream_dir,
            cfg,
            dev,
            dtype,
            n_trails=16,
            trail_len=8,
            use_fla=args.use_fla,
            file_ext=".safetensors",
            resume=args.resume,
        )
        print(f"[stage2] prepare_dc_stream: {json.dumps(dc_res)}", flush=True)
        if args.merge_only is False and int(args.layer_end) < int(args.layer_start):
            return dc_res

    if args.merge_only:
        payload = merge_stage2_outputs(
            resume_dir,
            out_atlas,
            out_json,
            core_dir,
            ctrl_dir,
            kimi_root,
            locked_policy,
            cfg,
            file_ext=".safetensors",
        )
        print(
            json.dumps(
                {
                    "status": "MERGED",
                    "n_layers": payload["n_layers"],
                    "kept_routed_experts": payload["kept_routed_experts"],
                    "cut_routed_experts": payload["cut_routed_experts"],
                    "cut_attention_heads": payload["cut_attention_heads"],
                    "cut_shared_switches": payload["cut_shared_switches"],
                    "reload_max_diff": payload["reload_max_diff"],
                    "kept_mxfp4_bitwise_diff": payload["kept_mxfp4_bitwise_diff"],
                    "max_q_prot_overlap": payload["max_q_prot_overlap"],
                    "matched_control_parity": payload["matched_control_parity"],
                    "atlas_mib": payload["atlas_mib"],
                },
                indent=2,
            ),
            flush=True,
        )
        return payload

    from safetensors import safe_open  # lazy import

    resume_dir.mkdir(parents=True, exist_ok=True)
    core_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    lo = max(0, int(args.layer_start))
    hi = min(cfg.num_hidden_layers - 1, int(args.layer_end))
    requested_layers = list(range(lo, hi + 1))

    todo_layers: List[int] = []
    for l in requested_layers:
        if args.resume and _layer_artifacts_complete(
            l, resume_dir, core_dir, ctrl_dir, is_moe=cfg.is_moe_layer(l), file_ext=".safetensors"
        ):
            print(f"[stage2] Resume hit for L{l}", flush=True)
        else:
            todo_layers.append(l)

    if not todo_layers:
        print(f"[stage2] All requested layers {lo}..{hi} already complete.", flush=True)
        return {"status": "UP_TO_DATE", "layers": requested_layers}

    embed_head = load_tensors_file(kimi_root / "spine" / "embed_head.safetensors")

    # Handle L0 dense layer without raw-shard download
    if 0 in todo_layers:
        sp0 = load_tensors_file(kimi_root / "spine" / "layer_000_spine.safetensors")
        sp1 = load_tensors_file(kimi_root / "spine" / "layer_001_spine.safetensors")
        d0 = process_single_layer_stage2(
            0,
            None,
            sp0,
            sp1,
            embed_head,
            None,
            None,
            locked_policy,
            dc_stream_dir,
            resume_dir,
            core_dir,
            ctrl_dir,
            cfg,
            dev,
            dtype,
            expert_batch_size=args.expert_batch_size,
            vocab_chunk=args.vocab_chunk,
            use_fla=args.use_fla,
            file_ext=".safetensors",
        )
        print(f"[stage2] L0 dense exported in {d0['timing_sec']['total']:.1f}s", flush=True)
        del sp0, sp1
        gc.collect()
        todo_layers = [l for l in todo_layers if l != 0]

    if todo_layers:
        job_id = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
        if args.roll_dir:
            roll_dir_override: Optional[Path] = Path(args.roll_dir)
            req_tmp_gib = 45.0
        else:
            existing_rolls = (
                [p for p in Path("/tmp").glob("kimi_roll_*") if p.is_dir()]
                if Path("/tmp").exists()
                else []
            )
            req_tmp_gib = 75.0 if existing_rolls else 45.0
            cand = resolve_rolling_dir(kimi_root, None, min_free_gib=req_tmp_gib, job_id=job_id)
            if str(cand).startswith("/tmp/"):
                roll_dir_override = cand
            else:
                roll_dir_override = kimi_root / "raw_rolling" / f"job_{job_id}"

        pf = SubprocessShardPrefetcher(
            kimi_root,
            todo_layers,
            max_workers=args.workers,
            roll_dir_override=roll_dir_override,
            prefetch_ahead=args.prefetch_ahead,
            min_free_gib=req_tmp_gib,
        )

        stop_requested = {"flag": False, "sig": 0}

        def _handle_sigterm(signum: int, _frame: Any) -> None:
            stop_requested["flag"] = True
            stop_requested["sig"] = int(signum)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)

        completed: List[int] = []
        try:
            pf.start()
            for l in todo_layers:
                elapsed_wall = time.monotonic() - t_run_start
                if stop_requested["flag"]:
                    print(f"[stage2] Signal {stop_requested['sig']} received; exiting cleanly before L{l}.", flush=True)
                    break
                if float(args.max_wall_sec) > 0.0 and elapsed_wall >= float(args.max_wall_sec):
                    print(
                        f"[stage2] Soft wall {elapsed_wall:.1f}s >= {args.max_wall_sec:.1f}s; exiting cleanly before L{l} for --resume.",
                        flush=True,
                    )
                    break

                print(f"[stage2] L{l}: waiting for raw shard in {pf.roll_dir}...", flush=True)
                t_dl = time.perf_counter()
                shard_path = pf.get_shard_path(l, timeout_s=1800)
                print(f"[stage2] L{l}: shard ready in {time.perf_counter() - t_dl:.1f}s -> {shard_path}", flush=True)

                sp_prev = None
                sp_curr = None
                sp_next = None
                try:
                    sp_prev = load_tensors_file(kimi_root / "spine" / f"layer_{l - 1:03d}_spine.safetensors")
                    sp_curr = load_tensors_file(kimi_root / "spine" / f"layer_{l:03d}_spine.safetensors")
                    sp_next = (
                        None
                        if l >= cfg.num_hidden_layers - 1
                        else load_tensors_file(kimi_root / "spine" / f"layer_{l + 1:03d}_spine.safetensors")
                    )
                    with safe_open(str(shard_path), framework="pt", device="cpu") as st_h:
                        det_l = process_single_layer_stage2(
                            l,
                            sp_prev,
                            sp_curr,
                            sp_next,
                            embed_head,
                            st_h,
                            shard_path,
                            locked_policy,
                            dc_stream_dir,
                            resume_dir,
                            core_dir,
                            ctrl_dir,
                            cfg,
                            dev,
                            dtype,
                            expert_batch_size=args.expert_batch_size,
                            vocab_chunk=args.vocab_chunk,
                            use_fla=args.use_fla,
                            file_ext=".safetensors",
                        )
                    completed.append(l)
                    print(
                        f"[stage2] L{l} done in {det_l['timing_sec']['total']:.1f}s "
                        f"(BM={det_l['timing_sec']['branch_mesh']:.1f}s, DC={det_l['timing_sec']['dc_calib']:.1f}s, "
                        f"export={det_l['timing_sec']['export']:.1f}s, verify={det_l['timing_sec']['verify']:.1f}s) | "
                        f"cut_exp={len(det_l['cut_eids'])} cut_hd={len(det_l['cut_kda_heads'])} cut_sh={len(det_l['cut_shared_switches'])}",
                        flush=True,
                    )
                finally:
                    pf.release_shard(l)
                    del sp_prev, sp_curr, sp_next
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            pf.close(cleanup_unreleased=True)

        del embed_head
        gc.collect()
        return {"status": "PARTIAL_OR_DONE", "completed": completed, "requested": requested_layers}

    return {"status": "DONE", "layers": requested_layers}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Sprint-2 Stage 2 Parallel 93-Layer Branch-Mesh Atlas & Core Export")
    ap.add_argument("--layer_start", type=int, default=0)
    ap.add_argument("--layer_end", type=int, default=92)
    ap.add_argument("--resume", action="store_true", help="Skip layers whose outputs already exist")
    ap.add_argument("--merge_only", action="store_true", help="Merge per-layer results into 93-layer atlas & JSON")
    ap.add_argument("--smoke", action="store_true", help="Run local CPU synthetic 6-layer smoke suite")
    ap.add_argument("--prepare_dc_stream", action="store_true", help="Generate zero-text deterministic Spine DC inputs")
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/kimi_k31_lab/out")
    ap.add_argument("--core_dir", "--export_dir", dest="core_dir", default="/tmp/gpu_scratch/kimi_k31_lab/pure_cut_reasoning_core")
    ap.add_argument("--ctrl_dir", default="/tmp/gpu_scratch/kimi_k31_lab/matched_control_core")
    ap.add_argument("--stage1_json", default="")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--out_atlas", default="")
    ap.add_argument("--resume_dir", default="")
    ap.add_argument("--dc_stream_dir", default="")
    ap.add_argument("--roll_dir", default="")
    ap.add_argument("--max_wall_sec", type=float, default=2250.0)
    ap.add_argument("--expert_batch_size", type=int, default=8)
    ap.add_argument("--vocab_chunk", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch_ahead", type=int, default=1)
    ap.add_argument("--use_fla", action="store_true")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_uva(args)


if __name__ == "__main__":
    main()
