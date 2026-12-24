#!/usr/bin/env python3
"""One-Time Offline Packer: Local Qwen4-35B-A3B BF16 -> 100% RAM-Resident Native MLX Quant-4.

Reads ONLY files already on this Mac's SSD ($0, zero download):
  - local_mac_lab/kit/qwen4_backbone_1.81B_bf16.safetensors
  - purification_campaign/out/weights/11..31.safetensors (exact BF16 MoE experts)
  - out/stage0_gold_bar/structural_ple_023_r16_bf16.safetensors (0.205M zero-trivia PLE)
  - local_mac_lab/kit/ple_stream_3gram_bf16.safetensors (0.015B 4-stream PLE)

Produces a permanent native MLX 4-bit checkpoint in `fast_mac_lab/qwen4_35b_mlx_q4/`
that loads straight into Apple M5 unified memory via `mx.load` and executes with fused
hardware 4-bit Metal kernels (`mx.gather_qmm` + `mx.quantized_matmul`) — ZERO SSD shard
streaming ever again!

Usage:
  python3 -B pack_qwen4_mlx_q4.py                  # Full 4-bit (~18.7 GB total)
  python3 -B pack_qwen4_mlx_q4.py --late-moe-bits 3  # 4-bit L00-25 + 3-bit L26-39 (~17.3 GB)
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
KIT_DIR = MAC_DIR / "kit"
P2_DIR = MAC_DIR / "pillar2_lab"
CAMP_OUT = LAB_DIR / "purification_campaign" / "out"
STRUCT_PLE_PATH = LAB_DIR / "out" / "stage0_gold_bar" / "structural_ple_023_r16_bf16.safetensors"
PLE_3GRAM_PATH = KIT_DIR / "ple_stream_3gram_bf16.safetensors"
DEFAULT_OUT_DIR = THIS_DIR / "qwen4_35b_mlx_q4"

for _p in (str(P2_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlx_qwen4_ops import LazySafetensorsDict, mx_clear_cache  # noqa: E402


# Heavy 2D backbone matrices quantized to native MLX 4-bit (group_size=64).
# Small sensitive weights (norms, routers, conv1d, A_log, dt_bias, in_proj_a/b,
# block_inject_weight, shared_expert_gate, PLE) stay exact BF16/FP32!
BACKBONE_QUANT_SUFFIXES: Tuple[str, ...] = (
    "embed_tokens.weight",
    "lm_head.weight",
    "input_mix_weight_down.weight",
    "input_mix_weight_up.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
)


def _should_quant_backbone(key: str, shape: Tuple[int, ...], group_size: int) -> bool:
    if len(shape) != 2 or (shape[1] % group_size) != 0:
        return False
    return any(key.endswith(sfx) for sfx in BACKBONE_QUANT_SUFFIXES)


def _read_bf16_moe_tensor(weight_map: Dict[str, str], weights_dir: Path, layer: int, part: str) -> mx.array:
    tkey = f"model.language_model.layers.{layer}.mlp.experts.{part}_proj"
    shard_num = int(weight_map[tkey].split("-")[1])
    path = weights_dir / f"{shard_num}.safetensors"
    with path.open("rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        spec = json.loads(f.read(hdr_len))[tkey]
    assert spec["dtype"] == "BF16" and int(spec["shape"][0]) == 256, f"Bad spec {spec} for {tkey}"
    mm = np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
        shape=tuple(int(s) for s in spec["shape"]),
        offset=8 + hdr_len + int(spec["data_offsets"][0]),
    )
    arr = mx.array(np.array(mm, copy=True)).view(mx.bfloat16)
    mx.eval(arr)
    del mm
    return arr


def pack_backbone(out_dir: Path, bb_bits: int = 4, bb_gs: int = 64) -> Dict[str, Any]:
    t0 = time.perf_counter()
    src = LazySafetensorsDict(KIT_DIR / "qwen4_backbone_1.81B_bf16.safetensors")
    out_tensors: Dict[str, mx.array] = {}
    quant_keys = []
    skipped_indexer = 0

    for key in sorted(src.keys()):
        if ".self_attn.indexer." in key:
            skipped_indexer += 1
            continue
        arr = src[key]
        if _should_quant_backbone(key, tuple(int(s) for s in arr.shape), bb_gs):
            base = key[: -len(".weight")]
            w_q, scales, biases = mx.quantize(arr.astype(mx.bfloat16), group_size=bb_gs, bits=bb_bits, mode="affine")
            mx.eval(w_q, scales, biases)
            out_tensors[f"{base}.q_weight"] = w_q
            out_tensors[f"{base}.q_scales"] = scales.astype(mx.bfloat16)
            out_tensors[f"{base}.q_biases"] = biases.astype(mx.bfloat16)
            quant_keys.append(base)
        else:
            dt = mx.float32 if (key.endswith(".A_log") or key.endswith(".dt_bias")) else mx.bfloat16
            t = arr.astype(dt)
            mx.eval(t)
            out_tensors[key] = t
        del arr

    # Bundle both local PLE modules directly inside backbone_q4.safetensors (~25 MB total)
    has_struct_ple = False
    if STRUCT_PLE_PATH.exists():
        s_ple = LazySafetensorsDict(STRUCT_PLE_PATH)
        for k in sorted(s_ple.keys()):
            v = s_ple[k]
            dt = mx.float32 if "law4." in k else mx.bfloat16
            t = v.astype(dt)
            mx.eval(t)
            out_tensors[f"structural_ple023.{k}"] = t
        has_struct_ple = True

    has_3gram_ple = False
    if PLE_3GRAM_PATH.exists():
        p3 = LazySafetensorsDict(PLE_3GRAM_PATH)
        for k in sorted(p3.keys()):
            t = p3[k].astype(mx.bfloat16)
            mx.eval(t)
            out_tensors[f"ple_3gram.{k}"] = t
        has_3gram_ple = True

    out_path = out_dir / "backbone_q4.safetensors"
    mx.save_safetensors(str(out_path), out_tensors)
    size_gb = out_path.stat().st_size / (1024**3)
    del out_tensors
    mx_clear_cache()
    gc.collect()
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[Pack Backbone] Wrote {out_path.name} ({size_gb:.2f} GiB, {len(quant_keys)} quantized linears, "
        f"skipped {skipped_indexer} indexer tensors, struct_ple={has_struct_ple}, ple_3gram={has_3gram_ple}) in {elapsed}s",
        flush=True,
    )
    return {
        "file": out_path.name,
        "size_gb": round(size_gb, 3),
        "bb_bits": bb_bits,
        "bb_group_size": bb_gs,
        "num_quant_linears": len(quant_keys),
        "has_structural_ple023": has_struct_ple,
        "has_ple_3gram": has_3gram_ple,
        "elapsed_s": elapsed,
    }


def pack_moe_chunks(
    out_dir: Path,
    moe_bits: int = 4,
    late_moe_bits: int = 4,
    late_start_layer: int = 26,
    moe_gs: int = 128,
    layers_per_file: int = 10,
    resume: bool = False,
) -> Dict[str, Any]:
    weight_map: Dict[str, str] = json.loads((CAMP_OUT / "model.index.json").read_text())["weight_map"]
    weights_dir = CAMP_OUT / "weights"

    chunk_files = []
    bits_per_layer = []
    t_all = time.perf_counter()

    for chunk_idx, L0 in enumerate(range(0, 40, layers_per_file)):
        L1 = min(40, L0 + layers_per_file)
        out_path = out_dir / f"moe_q4_p{chunk_idx}.safetensors"
        layer_bits_chunk = [late_moe_bits if L >= late_start_layer else moe_bits for L in range(L0, L1)]
        bits_per_layer.extend(layer_bits_chunk)

        if resume and out_path.exists():
            sz = out_path.stat().st_size / (1024**3)
            print(f"[Pack MoE p{chunk_idx}] Resuming — keeping existing {out_path.name} ({sz:.2f} GiB)", flush=True)
            chunk_files.append({"file": out_path.name, "layers": [L0, L1 - 1], "size_gb": round(sz, 3)})
            continue

        t0 = time.perf_counter()
        tensors: Dict[str, mx.array] = {}
        for L in range(L0, L1):
            bL = late_moe_bits if L >= late_start_layer else moe_bits
            for part in ("gate_up", "down"):
                w_bf16 = _read_bf16_moe_tensor(weight_map, weights_dir, L, part)
                w_q, scales, biases = mx.quantize(w_bf16, group_size=moe_gs, bits=bL, mode="affine")
                scales_bf = scales.astype(mx.bfloat16)
                biases_bf = biases.astype(mx.bfloat16)
                mx.eval(w_q, scales_bf, biases_bf)
                pfx = f"L{L:02d}.{part}"
                tensors[f"{pfx}.w"] = w_q
                tensors[f"{pfx}.s"] = scales_bf
                tensors[f"{pfx}.b"] = biases_bf
                del w_bf16, scales, biases
            mx_clear_cache()

        mx.save_safetensors(str(out_path), tensors)
        sz = out_path.stat().st_size / (1024**3)
        del tensors
        mx_clear_cache()
        gc.collect()
        dt = round(time.perf_counter() - t0, 2)
        print(
            f"[Pack MoE p{chunk_idx}] L{L0:02d}..L{L1-1:02d} -> {out_path.name} ({sz:.2f} GiB, bits={set(layer_bits_chunk)}) in {dt}s",
            flush=True,
        )
        chunk_files.append({"file": out_path.name, "layers": [L0, L1 - 1], "size_gb": round(sz, 3)})

    return {
        "chunks": chunk_files,
        "moe_group_size": moe_gs,
        "moe_bits_per_layer": bits_per_layer,
        "total_moe_gb": round(sum(c["size_gb"] for c in chunk_files), 3),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="One-time local BF16 -> Resident Native MLX Quant-4 Packer")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--bb-bits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--bb-gs", type=int, default=64)
    ap.add_argument("--moe-bits", type=int, default=4, choices=(3, 4))
    ap.add_argument("--late-moe-bits", type=int, default=4, choices=(3, 4), help="Optional 3-bit for L26..39 to trim ~1.4 GiB on 24GB Mac")
    ap.add_argument("--late-start", type=int, default=26)
    ap.add_argument("--moe-gs", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    try:
        mx.set_cache_limit(512 * 1024 * 1024)
    except Exception:
        pass

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(KIT_DIR / "config.json", args.out_dir / "config.json")

    t_start = time.perf_counter()
    bb_info = pack_backbone(args.out_dir, bb_bits=args.bb_bits, bb_gs=args.bb_gs)
    moe_info = pack_moe_chunks(
        args.out_dir,
        moe_bits=args.moe_bits,
        late_moe_bits=args.late_moe_bits,
        late_start_layer=args.late_start,
        moe_gs=args.moe_gs,
        resume=args.resume,
    )

    total_gb = round(bb_info["size_gb"] + moe_info["total_moe_gb"], 3)
    manifest = {
        "schema": "qwen4_35b_mlx_q4_v1",
        "total_size_gib": total_gb,
        "backbone": bb_info,
        "moe": moe_info,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Packed native MLX Quant-4 checkpoint -> {args.out_dir} ({total_gb:.2f} GiB total in {manifest['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
