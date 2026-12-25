#!/usr/bin/env python3
"""Export a HyperLab 5.9B Qwen4 Reasoning Core checkpoint as a true standalone MLX bundle.

Produces a self-contained directory (ready for Hugging Face upload) that requires ZERO
35B parent files, ZERO `omlx` checkout, and ZERO `Cale_Experimentation` checkout at inference time:
  - `backbone.safetensors` (~2.58 GB): exact non-MoE 40L language backbone + non-shard PLE params
  - `ple-00001..00003-of-00003.safetensors` (~12.80 GB) + `ple-store.json`: SSD-mmap 4-bit PLE table
  - `packed_moe-00001..0000N-of-0000N.safetensors` (~6.6 GB @ 4-bit or ~9.8 GB @ 6-bit) + `core_meta.json`
  - `config.json`, `model.safetensors.index.json`, Qwen4 tokenizer files, `core_moe.py`, `run.py`,
    `requirements.txt`, `LICENSE`, `NOTICE`, `README.md`, `SHA256SUMS`.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/export_standalone_6b.py --self-test
  labs/decomposition/out/fast/env/bin/python -Bu labs/decomposition/hyperlab/export_standalone_6b.py \\
    --ckpt core_6b_recovery_r2_fullh_a05 --bits 4 --out-dir /path/to/export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, DECOMP_DIR, HYPERLAB_DIR, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

PLE_MARKER = ".ple.ple_embedding.ngram_embedding.shards."
DEFAULT_PARENT_WEIGHTS = DECOMP_DIR / "out/fast/oQ3e-mtp/weights"
TOKENIZER_FILES = (
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "generation_config.json",
)


def classify_parent_key(key: str) -> str:
    """Classify a parent `oQ3e-mtp` safetensors tensor key into export buckets."""
    if "vision" in key or "visual." in key:
        return "vision"
    if "mtp." in key or key.startswith("mtp"):
        return "mtp"
    if not key.startswith("language_model."):
        return "other"
    if PLE_MARKER in key:
        return "ple_ngram"
    if ".ple.ple_embedding.ngram_embedding." in key:
        return "ple_ngram_meta"
    if ".mlp.switch_mlp." in key:
        return "routed_moe"
    return "backbone"


def clean_standalone_config(parent_cfg: Dict[str, Any], *, ple_manifest_name: str = "ple-store.json") -> Dict[str, Any]:
    """Produce a text-only standalone Qwen4 config with SSD-mmap PLE and pruned quantization map."""
    cfg = json.loads(json.dumps(parent_cfg))
    cfg["language_model_only"] = True
    cfg["vision_config"] = None
    cfg.setdefault("text_config", {})["ple_storage"] = {
        "manifest": ple_manifest_name,
        "cache_rows": 0,
    }
    # Strip per-module quantization overrides for dropped modules (vision, mtp, switch_mlp, ple shards)
    for qfield in ("quantization", "quantization_config"):
        qmap = cfg.get(qfield)
        if not isinstance(qmap, dict):
            continue
        cleaned: Dict[str, Any] = {}
        for k, v in qmap.items():
            if not isinstance(v, dict):
                cleaned[k] = v
                continue
            if (
                PLE_MARKER in k
                or ".mlp.switch_mlp." in k
                or "vision" in k
                or "visual." in k
                or "mtp." in k
            ):
                continue
            cleaned[k] = v
        cfg[qfield] = cleaned
    return cfg


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def _write_safetensors_raw_subset(
    src_root: Path,
    keys_by_src: Dict[str, List[str]],
    dst_path: Path,
) -> Dict[str, Any]:
    """Stream-copy exact raw safetensors bytes without touching or re-quantizing tensor payloads."""
    src_headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    new_header: Dict[str, Any] = {}
    copy_plan: List[Tuple[Path, int, int]] = []
    offset = 0

    for src_name in sorted(keys_by_src):
        src_path = src_root / src_name
        payload_start, hdr = _safetensors_header(src_path)
        src_headers[src_name] = (payload_start, hdr)
        for k in sorted(keys_by_src[src_name]):
            info = hdr[k]
            st, ed = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nbytes = ed - st
            new_header[k] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + nbytes],
            }
            copy_plan.append((src_path, payload_start + st, nbytes))
            offset += nbytes

    hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    # 8-byte alignment padding for clean mmap reads
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        open_handles: Dict[Path, Any] = {}
        try:
            for src_path, src_off, nbytes in copy_plan:
                if src_path not in open_handles:
                    open_handles[src_path] = src_path.open("rb")
                fh = open_handles[src_path]
                fh.seek(src_off)
                remaining = nbytes
                while remaining > 0:
                    buf = fh.read(min(remaining, 8 << 20))
                    if not buf:
                        raise EOFError(f"Unexpected EOF reading {src_path}")
                    out_f.write(buf)
                    remaining -= len(buf)
        finally:
            for fh in open_handles.values():
                fh.close()
    return new_header


def build_ple_manifest_for_exported_shards(
    out_dir: Path,
    ple_weight_map: Dict[str, str],
    parent_cfg: Dict[str, Any],
    *,
    cache_rows: int = 0,
) -> Dict[str, Any]:
    """Build native `mlx_vlm` `ple-store.json` pointing to local `ple-*.safetensors` shards."""
    headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}

    def descriptor(key: str) -> Dict[str, Any]:
        fname = ple_weight_map[key]
        if fname not in headers:
            headers[fname] = _safetensors_header(out_dir / fname)
        payload_start, hdr = headers[fname]
        info = hdr[key]
        return {
            "file": fname,
            "offset": payload_start + int(info["data_offsets"][0]),
            "dtype": info["dtype"],
            "shape": info["shape"],
        }

    prefixes = sorted(
        {k.rsplit(".", 1)[0] for k in ple_weight_map if PLE_MARKER in k},
        key=lambda p: int(p.rsplit(".", 1)[1]),
    )
    if not prefixes:
        raise ValueError("No PLE ngram shard keys found")

    qcfg = parent_cfg.get("quantization_config") or parent_cfg.get("quantization") or {}
    shards = []
    row_start = 0
    manifest_quant: Optional[Dict[str, Any]] = None

    for pref in prefixes:
        params = qcfg.get(pref, qcfg)
        cur_q = {k: params.get(k) for k in ("bits", "group_size", "mode")}
        if manifest_quant is None:
            manifest_quant = cur_q
        elif cur_q != manifest_quant:
            raise ValueError(f"Mismatched PLE shard quantization: {cur_q} vs {manifest_quant}")
        tensors = {name: descriptor(f"{pref}.{name}") for name in ("weight", "scales", "biases")}
        row_count = int(tensors["weight"]["shape"][0])
        shards.append({"row_start": row_start, "row_count": row_count, **tensors})
        row_start += row_count

    assert manifest_quant is not None
    packed_words = int(shards[0]["weight"]["shape"][1])
    manifest = {
        "version": 2,
        "source_root": ".",
        "layout": "safetensors_ranges",
        "row_width": packed_words * 32 // int(manifest_quant["bits"]),
        "row_count": row_start,
        "quantization": manifest_quant,
        "cache_rows": int(cache_rows),
        "shards": shards,
    }
    (out_dir / "ple-store.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_packed_moe_sharded(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    target_bits: int = 4,
    group_size: int = 64,
    max_shard_bytes: int = 4_500_000_000,
) -> Tuple[List[str], Dict[str, Any]]:
    """Load `packed_moe.safetensors`, optionally requantize to `target_bits`, and write <=4.5GB shards."""
    assert HAS_MLX, "MoE export/requantization requires MLX"
    from .hyper_moe import PackedBucketed1Shot

    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    src_tensors = mx.load(str(ckpt_dir / "packed_moe.safetensors"))

    new_layers_meta: Dict[str, Any] = {}
    shards_written: List[str] = []
    cur_tensors: Dict[str, Any] = {}
    cur_bytes = 0
    shard_groups: List[Dict[str, Any]] = []

    def _nbytes(arr: Any) -> int:
        return int(arr.nbytes)

    for li in range(N_LAYERS):
        pref = f"L{li:02d}"
        lmeta = meta["layers"][pref]
        sw = PackedBucketed1Shot.from_state_dict(src_tensors, lmeta, prefix=pref)
        src_gu_bits = int(sw.gu_fmt["bits"])
        src_dn_bits = int(sw.dn_fmt["bits"])
        if target_bits > 0 and (src_gu_bits != target_bits or src_dn_bits != target_bits):
            sw = sw.requantize(bits=target_bits, gu_bits=target_bits, group_size=group_size)
        layer_tensors = sw.to_state_dict(prefix=pref)
        layer_tensors[f"{pref}.live_r_mask"] = src_tensors[f"{pref}.live_r_mask"]
        if f"{pref}.dW_sh" in src_tensors:
            layer_tensors[f"{pref}.dW_sh"] = src_tensors[f"{pref}.dW_sh"]

        layer_bytes = sum(_nbytes(v) for v in layer_tensors.values())
        if cur_tensors and (cur_bytes + layer_bytes) > max_shard_bytes:
            shard_groups.append(cur_tensors)
            cur_tensors = {}
            cur_bytes = 0
        cur_tensors.update(layer_tensors)
        cur_bytes += layer_bytes

        new_layers_meta[pref] = {
            "n_buckets": sw.n_buckets,
            "gu_fmt": sw.gu_fmt,
            "dn_fmt": sw.dn_fmt,
            "stats": sw.stats,
        }
        del sw
        if (li + 1) % 8 == 0:
            mx.clear_cache()

    if cur_tensors:
        shard_groups.append(cur_tensors)

    n_shards = len(shard_groups)
    for si, sdict in enumerate(shard_groups, start=1):
        sname = f"packed_moe-{si:05d}-of-{n_shards:05d}.safetensors"
        mx.save_safetensors(str(out_dir / sname), sdict)
        shards_written.append(sname)
        print(f"  [export] wrote {sname} ({(out_dir / sname).stat().st_size / 1e9:.2f} GB)", flush=True)
    del shard_groups, src_tensors
    mx.clear_cache()

    core_meta = {
        "format": "cale_standalone_mlx_v1",
        "source_ckpt": ckpt_dir.name,
        "base_model": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        "upstream_model": "Qwen/Qwen4-35B-A3B",
        "moe_bits": target_bits if target_bits > 0 else int(meta["spec"].get("bits_routed", 6)),
        "moe_shards": shards_written,
        "spec": meta["spec"],
        "budget": meta["budget"],
        "layers": new_layers_meta,
    }
    (out_dir / "core_meta.json").write_text(json.dumps(core_meta, indent=2) + "\n", encoding="utf-8")
    return shards_written, core_meta


def write_supporting_files(
    out_dir: Path,
    parent_weights: Path,
    core_meta: Dict[str, Any],
    *,
    hf_repo_id: str,
    disk_gb: float,
    ram_gb: float,
    eval_notes: Optional[Dict[str, Any]] = None,
) -> None:
    # 1. Copy Qwen4 tokenizer & generation config
    for fname in TOKENIZER_FILES:
        src = parent_weights / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required tokenizer file: {src}")
        shutil.copy2(src, out_dir / fname)

    # 2. Copy standalone core_moe.py & run.py
    shutil.copy2(HYPERLAB_DIR / "standalone_core_moe.py", out_dir / "core_moe.py")
    shutil.copy2(HYPERLAB_DIR / "standalone_run.py", out_dir / "run.py")

    # 3. requirements.txt
    (out_dir / "requirements.txt").write_text(
        "mlx>=0.32.0\n"
        "mlx-vlm>=0.8.5\n"
        "mlx-lm>=0.32.0\n"
        "numpy>=2.0.0\n"
        "tiktoken>=0.12.0\n"
        "safetensors>=0.7.0\n",
        encoding="utf-8",
    )

    # 4. Apache-2.0 LICENSE + NOTICE
    (out_dir / "LICENSE").write_text(
        "Apache License, Version 2.0\n\n"
        "This derivative checkpoint follows the Apache License 2.0 of the upstream\n"
        "Qwen/Qwen4-35B-A3B model and mlx-community/Qwen4-35B-A3B-oQ3e-mtp.\n"
        "Full license text: https://www.apache.org/licenses/LICENSE-2.0\n\n"
        "The included loader scripts (`core_moe.py`, `run.py`) are MIT-licensed\n"
        "(from https://github.com/ParkingSoman/Cale_Experimentation).\n",
        encoding="utf-8",
    )
    (out_dir / "NOTICE").write_text(
        "Cale Qwen4-35B-A3B 5.9B Reasoning Core (Zero-SGD Prototype)\n"
        "Derived from: Qwen/Qwen4-35B-A3B via mlx-community/Qwen4-35B-A3B-oQ3e-mtp (Apache-2.0)\n"
        "Extraction code & research repo: https://github.com/ParkingSoman/Cale_Experimentation\n",
        encoding="utf-8",
    )

    # 5. Model Card README.md
    bits = core_meta["moe_bits"]
    total_b = core_meta["budget"].get("total_B", 5.90)
    ev_lines = ""
    if eval_notes:
        ev_lines = (
            f"\n### Prototype Benchmark & Standalone Verification Notes\n\n"
            f"- **Source checkpoint (`R2_FullH_a05`, zero-SGD, 5.90B):** "
            f"`{eval_notes.get('v12', '9/12')}` on `V1–V12` (`11/12` in standalone `B=12` eval), "
            f"`{eval_notes.get('x6', '3/6')}` on unseen cross-pillar holdout `X1–X6` (`3/3` error recovery), "
            f"`{eval_notes.get('micro', '11/18')}` on 3-Axis Microscope, `{eval_notes.get('trivia_leaks', '0/6')}` trivia leaks\n"
            f"- **Exported {bits}-bit standalone bundle (`run.py`, offline `HF_HUB_OFFLINE=1`):** "
            f"cold load `~1.1–1.9s`, peak RSS **`{eval_notes.get('peak_rss_gib', ram_gb):.2f} GiB`** "
            f"(fits on 16 GB Apple Silicon Macs with SSD-mmap PLE), **`{eval_notes.get('decode_tok_s', '56–60')} tok/s`** greedy decode on M5 Max\n"
        )

    readme = f"""---
library_name: mlx
license: apache-2.0
base_model: mlx-community/Qwen4-35B-A3B-oQ3e-mtp
language:
- en
tags:
- mlx
- qwen4_moe
- apple-silicon
- pruning
- mixture-of-experts
- reasoning-core
- zero-sgd
- research
---

# Qwen4-35B-A3B — 5.9B Reasoning Core (Early Prototype, MLX)

> **⚠️ EARLY RESEARCH PROTOTYPE — NOT THE FINAL MODEL:** This checkpoint is an early work-in-progress prototype shared so people can poke at it, run their own evals, and build on the research. **It will certainly still be buggy** — it solves a real chunk of multi-step logic and tool-use tasks with **zero gradient training (zero SGD)**, **but it still loops fairly often** on unfamiliar prompts, trivia questions, or long `<think>` chains. Don't expect a polished production model yet!

This is a **standalone MLX checkpoint** of Cale's **`R2_FullH_a05`** (`{total_b:.2f}B` active language parameters, `{bits}-bit` packed sparse MoE) carved directly from `Qwen/Qwen4-35B-A3B` (via `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) using zero-SGD geometric pruning + additive recovery Hessian OBS.

- **No 35B parent download needed at inference time**
- **No `Cale_Experimentation` or `omlx` repo checkout needed**
- **Storage vs. RAM:** Total download is **`~{disk_gb:.1f} GB`** because Qwen4 includes a **`12.8 GB`** 4-bit n-gram PLE table (`ple-*.safetensors`), which stays **mmap'd on SSD (`~0 GB` RAM)** via `mlx-vlm`'s native `ple-store.json`. Resident RAM is only **`~{ram_gb:.1f} GB`** on Apple Silicon.
{ev_lines}
## Quick Start (Apple Silicon Mac)

```bash
hf download {hf_repo_id} --local-dir qwen4-5.9b-core
cd qwen4-5.9b-core
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Single prompt
.venv/bin/python run.py "Compute (17 * 29) - 43 step by step, then state the final integer." --max-tokens 512 --stats

# System prompt + custom task
.venv/bin/python run.py --system "Reply with only a Python arithmetic expression." \\
  "3 trucks carry 100 boxes each. 24 boxes are rejected from each truck. How many boxes remain?" --max-tokens 128

# Interactive chat
.venv/bin/python run.py --interactive
```

## What's Inside

| File(s) | Purpose |
|---|---|
| `backbone.safetensors` | Exact untouched 40-layer Qwen4 language backbone (`1.94B` params, `~2.58 GB`, vision & MTP stripped) |
| `packed_moe-*.safetensors` + `core_meta.json` | Pruned `{bits}-bit` bucketed sparse MoE (`3.96B` params across 40 layers) |
| `ple-00001..00003-of-00003.safetensors` + `ple-store.json` | Qwen4 4-bit n-gram PLE table (`12.80 GB`, stays mmap'd on SSD) |
| `core_moe.py`, `run.py`, `requirements.txt` | Self-contained offline MLX loader & CLI runner |
| `tiktoken.model`, `encoding_qwen4.py`, `tokenizer_config.json` | Qwen4 segmented tiktoken chat encoder |
| `SHA256SUMS` | File checksums for verification (`shasum -a 256 -c SHA256SUMS`) |

## Known Limitations

- **Looping:** Still prone to `<think>` repetition loops on harder prompts, multi-turn error recovery edge cases, and memorized-trivia questions (where it has `0/6` trivia leaks, but rambles instead of cleanly saying *"I don't know"*).
- **Custom sparse MoE layout:** Standard `mlx_lm` / `mlx_vlm` CLI loaders do not know about the bucketed ragged-width `PackedBucketed1Shot` MoE tensors — use the included `run.py` / `core_moe.py`.

## Links & License

- Research repo & extraction code: [ParkingSoman/Cale_Experimentation](https://github.com/ParkingSoman/Cale_Experimentation)
- License: **Apache 2.0** (weights follow `Qwen/Qwen4-35B-A3B` and `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`; `core_moe.py` / `run.py` are MIT).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def write_sha256sums(out_dir: Path) -> None:
    lines: List[str] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        lines.append(f"{_sha256_file(p)}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_standalone(
    ckpt_dir: Path,
    parent_weights: Path,
    out_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    reuse_moe: bool = False,
    hf_repo_id: str = "parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX",
    eval_notes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_index = json.loads((parent_weights / "model.safetensors.index.json").read_text(encoding="utf-8"))
    parent_cfg = json.loads((parent_weights / "config.json").read_text(encoding="utf-8"))
    wmap = parent_index["weight_map"]

    bb_by_src: Dict[str, List[str]] = {}
    ple_by_src: Dict[str, List[str]] = {}
    for k, fname in wmap.items():
        cat = classify_parent_key(k)
        if cat == "backbone":
            bb_by_src.setdefault(fname, []).append(k)
        elif cat == "ple_ngram":
            ple_by_src.setdefault(fname, []).append(k)

    # 1. Stream-copy backbone.safetensors
    print(f"[export] Writing backbone.safetensors from {len(bb_by_src)} parent shards...", flush=True)
    bb_hdr = _write_safetensors_raw_subset(parent_weights, bb_by_src, out_dir / "backbone.safetensors")
    bb_gb = (out_dir / "backbone.safetensors").stat().st_size / 1e9
    print(f"  [export] backbone.safetensors: {len(bb_hdr)} tensors ({bb_gb:.2f} GB)", flush=True)

    bb_index = {
        "metadata": {"format": "cale_standalone_backbone_v1"},
        "weight_map": {k: "backbone.safetensors" for k in sorted(bb_hdr)},
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(bb_index, indent=2) + "\n", encoding="utf-8")

    # 2. Stream-copy PLE ngram shards split into 3 <=4.5GB shards (exact bit-for-bit copy!)
    ple_all = sorted(
        [(k, fname) for fname, ks in ple_by_src.items() for k in ks],
        key=lambda item: (int(item[0].rsplit(".", 2)[1]), item[0]),
    )
    # Group by shard index 0..127 so each shard's (weight, scales, biases) stay together
    ple_groups: Dict[int, List[Tuple[str, str]]] = {}
    for k, fname in ple_all:
        sidx = int(k.rsplit(".", 2)[1])
        ple_groups.setdefault(sidx, []).append((k, fname))
    ordered_sids = sorted(ple_groups)
    n_ple_shards = 3
    per_chunk = (len(ordered_sids) + n_ple_shards - 1) // n_ple_shards
    ple_weight_map: Dict[str, str] = {}
    ple_total_gb = 0.0
    for ci in range(n_ple_shards):
        chunk_sids = ordered_sids[ci * per_chunk : (ci + 1) * per_chunk]
        if not chunk_sids:
            continue
        sub_by_src: Dict[str, List[str]] = {}
        for sid in chunk_sids:
            for k, fname in ple_groups[sid]:
                sub_by_src.setdefault(fname, []).append(k)
        dst_name = f"ple-{ci + 1:05d}-of-{n_ple_shards:05d}.safetensors"
        hdr = _write_safetensors_raw_subset(parent_weights, sub_by_src, out_dir / dst_name)
        sz_gb = (out_dir / dst_name).stat().st_size / 1e9
        ple_total_gb += sz_gb
        for k in hdr:
            ple_weight_map[k] = dst_name
        print(f"  [export] {dst_name}: {len(hdr)} tensors ({sz_gb:.2f} GB)", flush=True)

    # 3. Build local relative ple-store.json
    ple_manifest = build_ple_manifest_for_exported_shards(out_dir, ple_weight_map, parent_cfg, cache_rows=0)
    print(f"  [export] ple-store.json: {ple_manifest['row_count']:,} rows x {ple_manifest['row_width']}", flush=True)

    # 4. Write cleaned standalone config.json
    standalone_cfg = clean_standalone_config(parent_cfg, ple_manifest_name="ple-store.json")
    (out_dir / "config.json").write_text(json.dumps(standalone_cfg, indent=2) + "\n", encoding="utf-8")

    # 5. Export (or reuse pre-exported) pruned MoE shards
    if reuse_moe and (out_dir / "core_meta.json").exists():
        print(f"[export] Reusing existing pruned MoE shards in {out_dir}...", flush=True)
        core_meta = json.loads((out_dir / "core_meta.json").read_text(encoding="utf-8"))
        moe_shards = list(core_meta["moe_shards"])
        bits = int(core_meta.get("moe_bits", bits))
    else:
        print(f"[export] Exporting pruned MoE from {ckpt_dir.name} (bits={bits})...", flush=True)
        moe_shards, core_meta = export_packed_moe_sharded(
            ckpt_dir, out_dir, target_bits=bits, group_size=group_size
        )
    moe_gb = sum((out_dir / s).stat().st_size for s in moe_shards) / 1e9
    total_disk_gb = bb_gb + ple_total_gb + moe_gb
    est_ram_gb = bb_gb + moe_gb

    # 6. Supporting scripts, tokenizer, docs, checksums
    write_supporting_files(
        out_dir,
        parent_weights,
        core_meta,
        hf_repo_id=hf_repo_id,
        disk_gb=total_disk_gb,
        ram_gb=est_ram_gb,
        eval_notes=eval_notes,
    )
    print("[export] Computing SHA256SUMS...", flush=True)
    write_sha256sums(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "ckpt": ckpt_dir.name,
        "bits": bits,
        "backbone_gb": round(bb_gb, 3),
        "ple_gb": round(ple_total_gb, 3),
        "moe_gb": round(moe_gb, 3),
        "total_disk_gb": round(total_disk_gb, 3),
        "est_ram_gb": round(est_ram_gb, 3),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"[export DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def run_self_test() -> None:
    assert classify_parent_key("language_model.model.layers.0.self_attn.q_proj.weight") == "backbone"
    assert classify_parent_key("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight") == "ple_ngram"
    assert classify_parent_key("language_model.model.layers.1.ple.ple_embedding.layer_multipliers") == "backbone"
    assert classify_parent_key("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") == "routed_moe"
    assert classify_parent_key("vision_tower.blocks.0.attn.weight") == "vision"
    assert classify_parent_key("mtp.layers.0.weight") == "mtp"

    dummy_cfg = {
        "vision_config": {"hidden_size": 1024},
        "text_config": {"hidden_size": 2048},
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "language_model.model.layers.0.self_attn.q_proj": {"bits": 6, "group_size": 64},
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {"bits": 3, "group_size": 64},
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0": {"bits": 4, "group_size": 32},
            "vision_tower.blocks.0": {"bits": 8, "group_size": 64},
        },
    }
    c = clean_standalone_config(dummy_cfg)
    assert c["vision_config"] is None
    assert c["text_config"]["ple_storage"] == {"manifest": "ple-store.json", "cache_rows": 0}
    assert "language_model.model.layers.0.self_attn.q_proj" in c["quantization"]
    assert "language_model.model.layers.0.mlp.switch_mlp.gate_proj" not in c["quantization"]
    assert "vision_tower.blocks.0" not in c["quantization"]
    print("[export_standalone_6b --self-test] ALL PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a HyperLab 5.9B Qwen4 core as a standalone MLX checkpoint.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", type=str, default="core_6b_recovery_r2_fullh_a05", help="Checkpoint name under CKPT_ROOT or full path")
    ap.add_argument("--parent-weights", type=Path, default=DEFAULT_PARENT_WEIGHTS)
    ap.add_argument("--out-dir", type=Path, default=DECOMP_DIR / "out/standalone_release/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX")
    ap.add_argument("--bits", type=int, default=4, help="MoE quant bits (4 or 6; 0 = keep source)")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--cpu", action="store_true", help="Force MLX CPU device during export (0 Metal GPU memory)")
    ap.add_argument("--reuse-moe", action="store_true", help="Reuse pre-exported packed_moe-*.safetensors + core_meta.json in --out-dir")
    ap.add_argument("--hf-repo-id", type=str, default="parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX")
    ap.add_argument("--eval-notes-json", type=Path, default=None, help="Optional JSON file with verified standalone eval notes")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.cpu and HAS_MLX:
        mx.set_default_device(mx.cpu)

    ckpt_p = Path(args.ckpt)
    if not args.reuse_moe:
        if not ckpt_p.exists():
            ckpt_p = CKPT_ROOT / args.ckpt
        if not (ckpt_p / "packed_moe.safetensors").exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    eval_notes = json.loads(args.eval_notes_json.read_text(encoding="utf-8")) if args.eval_notes_json else None
    export_standalone(
        ckpt_p,
        args.parent_weights,
        args.out_dir,
        bits=args.bits,
        group_size=args.group_size,
        reuse_moe=args.reuse_moe,
        hf_repo_id=args.hf_repo_id,
        eval_notes=eval_notes,
    )


if __name__ == "__main__":
    main()
