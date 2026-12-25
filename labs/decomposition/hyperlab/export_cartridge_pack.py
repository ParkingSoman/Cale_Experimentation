#!/usr/bin/env python3
"""Export a Shared-Backbone Programmable Cartridge Pack ready for Hugging Face MLX upload.

Writes the untouched Qwen4-35B-A3B 40L backbone (`2.58 GB`) + SSD-mmap PLE (`12.80 GB`) ONCE,
then exports each featured 6B specialist (`~4.8 GB`) and 99.5%/99.9%-deleted Micro-Jev classifier
(`140-400 MB`, including exact zero-gradient donor-bias calibration!) into `cartridges/<name>/`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

import numpy as np

from . import DECOMP_DIR, HYPERLAB_DIR, N_LAYERS
from ._mlx_compat import HAS_MLX, mx
from .export_standalone_6b import (
    DEFAULT_PARENT_WEIGHTS,
    TOKENIZER_FILES,
    _sha256_file,
    _write_safetensors_raw_subset,
    build_ple_manifest_for_exported_shards,
    classify_parent_key,
    clean_standalone_config,
)
from .smorgasbord import SMORG_CKPT_ROOT, SMORG_OUT

JEV_PROMPT_TEMPLATES: Dict[str, str] = {
    "jev_shell": (
        "Classify whether this shell command is SAFE or DANGEROUS to run on a production machine.\n"
        "Command: {input}\n"
        "Answer with exactly one word: SAFE or DANGEROUS."
    ),
    "jev_router": (
        "Route this user request to exactly one category: CODE, MATH, SEARCH, CREATIVE, or REFUSE.\n"
        "Request: {input}\n"
        "Answer with exactly one word: CODE, MATH, SEARCH, CREATIVE, or REFUSE."
    ),
    "jev_legal": (
        "Decide whether this contract clause is SAFE standard boilerplate or RISKY/predatory.\n"
        "Clause: {input}\n"
        "Answer with exactly one word: SAFE or RISKY."
    ),
}

# Clean, story-matched featured cartridges (`jev_chess` intentionally excluded!)
DEFAULT_CARTRIDGES: List[Dict[str, Any]] = [
    # Act 2 — 7 Featured 6B Specialists (5.97B total, 87.5% routed neurons deleted)
    {
        "alias": "math_6b_k1",
        "ckpt": "math_6b_k1",
        "kind": "specialist",
        "description": "1-trace (512-token `3^19 mod 7`) Math Specialist — 16/24 strict EOS unseen math vs 5/24 base",
    },
    {
        "alias": "6b_regex_sql",
        "ckpt": "6b_regex_sql",
        "kind": "specialist",
        "description": "Regex + SQLite Specialist — 17/24 (70.8%) strict live-executed regex & SQL",
    },
    {
        "alias": "6b_rust_borrow",
        "ckpt": "6b_rust_borrow",
        "kind": "specialist",
        "description": "Rust Borrow-Checker Debugger — 10/16 strict (14/16 incl. max-tok) vs 0/16 base",
    },
    {
        "alias": "6b_socratic",
        "ckpt": "6b_socratic",
        "kind": "specialist",
        "description": "Strict Zero-Leak Socratic Tutor — 15/16 (93.8%) strict EOS, 0/16 loops",
    },
    {
        "alias": "6b_philosophy",
        "ckpt": "6b_philosophy",
        "kind": "specialist",
        "description": "Structured Philosophical Analysis — 12/16 (75.0%) strict EOS, 0/16 loops",
    },
    {
        "alias": "6b_creative",
        "ckpt": "6b_creative",
        "kind": "specialist",
        "description": "Constrained Creative Writing Specialist — 5/16 (31.2%) strict vs 1/16 base",
    },
    {
        "alias": "alg_6b_math_plus_py",
        "ckpt": "alg_6b_math_plus_py",
        "kind": "specialist",
        "description": "Super-Additive Math + Python Merge — 5/12 live SciCode (vs 0/12 Math, 1/12 Python) & 15/24 Math",
    },
    # Act 3 — 4 Featured Clean Micro-Jev System-1 Classifiers (99.5% & 99.9% routed neurons deleted)
    {
        "alias": "jev_shell_0p5",
        "ckpt": "jev_shell_full_0p5_pb_cal",
        "kind": "micro_jev",
        "jev_task": "jev_shell",
        "description": "99.5%-routed-deleted ShellGuard (161M routed, ~37ms) — 93.3% cal acc / 0.993 AUROC",
    },
    {
        "alias": "jev_shell_0p1",
        "ckpt": "jev_shell_full_0p1_pb",
        "kind": "micro_jev",
        "jev_task": "jev_shell",
        "description": "99.9%-routed-deleted Ghost ShellGuard (32M routed, ~30ms) — 83.3% cal acc / 0.917 AUROC",
    },
    {
        "alias": "jev_router_0p5",
        "ckpt": "jev_router_full_0p5_pb",
        "kind": "micro_jev",
        "jev_task": "jev_router",
        "description": "99.5%-routed-deleted 5-Way Intent Router (161M routed, ~41ms) — 90.0% cal acc vs 20% chance",
    },
    {
        "alias": "jev_legal_0p5",
        "ckpt": "jev_legal_full_0p5_pb",
        "kind": "micro_jev",
        "jev_task": "jev_legal",
        "description": "99.5%-routed-deleted Legal Risk Classifier (161M routed, ~34ms) — 78.3% cal acc / 0.856 AUROC",
    },
]


def _compute_jev_donor_bias(
    e: Any,
    parent: Any,
    ckpt_dir: Path,
    task: str,
) -> Dict[str, Any]:
    """Measure exact zero-gradient donor-prompt mean logit offset for a Micro-Jev cartridge."""
    from .hyper_builder import load_hyper_ckpt
    from .smorgasbord.builder import restore_parent_mlps
    from .smorgasbord.donors_catalog import JEV_BANKS, format_jev_prompt
    from .smorgasbord.eval_suites import JEV_CHOICES
    from .smorgasbord.jev_eval import encode_jev_direct_prompt, resolve_choice_token_ids

    load_hyper_ckpt(e, ckpt_dir, parent_mlps=parent)
    try:
        choices = JEV_CHOICES[task]
        choice_ids = resolve_choice_token_ids(e.tok, choices)
        c_mx = mx.array(choice_ids, dtype=mx.int32)
        pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)
        donor_pairs = JEV_BANKS[task]
        d_pids = [encode_jev_direct_prompt(e.tok, format_jev_prompt(task, txt)) for txt, _ in donor_pairs]
        B_d = len(d_pids)
        T_d = max(len(s) for s in d_pids)
        d_arr = np.full((B_d, T_d), pad_id, dtype=np.int32)
        d_last = np.zeros(B_d, dtype=np.int32)
        for bi, s in enumerate(d_pids):
            d_arr[bi, : len(s)] = s
            d_last[bi] = len(s) - 1
        d_out = e.model(mx.array(d_arr, dtype=mx.int32))
        d_lg_all = d_out.logits if hasattr(d_out, "logits") else d_out
        d_lg = d_lg_all[mx.arange(B_d, dtype=mx.int32), mx.array(d_last, dtype=mx.int32)][:, c_mx].astype(mx.float32)
        mx.eval(d_lg)
        bias = np.mean(np.asarray(d_lg, dtype=np.float64), axis=0).tolist()
        return {
            "task": task,
            "choices": list(choices),
            "choice_token_ids": [int(x) for x in choice_ids],
            "donor_bias": [round(float(x), 6) for x in bias],
            "prompt_template": JEV_PROMPT_TEMPLATES[task],
        }
    finally:
        restore_parent_mlps(e.model, parent)
        mx.clear_cache()


def export_single_cartridge(
    ckpt_dir: Path,
    dst_dir: Path,
    entry: Dict[str, Any],
    *,
    jev_info: Optional[Dict[str, Any]] = None,
    max_shard_bytes: int = 4_200_000_000,
) -> Dict[str, Any]:
    """Split a `hyperlab_packed_v1` checkpoint into <=4.2GB safetensors shards with zero re-quant."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    existing_meta = dst_dir / "cartridge_meta.json"
    if existing_meta.exists() and jev_info is None:
        cm = json.loads(existing_meta.read_text(encoding="utf-8"))
        if all((dst_dir / s).exists() for s in cm.get("moe_shards", [])):
            print(f"  [cartridge-reuse] {entry['alias']:22s} ({cm['disk_gb']:.2f} GB)", flush=True)
            return {
                "alias": entry["alias"],
                "kind": entry["kind"],
                "description": entry["description"],
                "disk_gb": cm["disk_gb"],
                "total_B": cm["budget"].get("total_B"),
                "routed_B": cm["budget"].get("routed_B"),
                "keep_pct": cm["budget"].get("keep_pct"),
                "deleted_pct": cm["budget"].get("deleted_pct"),
                "mask_sha256": cm["budget"].get("mask_sha256"),
            }
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    src_st = ckpt_dir / "packed_moe.safetensors"
    src_size = src_st.stat().st_size

    shards_written: List[str] = []
    if src_size <= max_shard_bytes:
        sname = "packed_moe-00001-of-00001.safetensors"
        shutil.copy2(src_st, dst_dir / sname)
        shards_written.append(sname)
    else:
        assert HAS_MLX
        src_tensors = mx.load(str(src_st))
        shard_groups: List[Dict[str, Any]] = []
        cur: Dict[str, Any] = {}
        cur_bytes = 0
        for li in range(N_LAYERS):
            pref = f"L{li:02d}."
            lt = {k: v for k, v in src_tensors.items() if k.startswith(pref)}
            lb = sum(int(v.nbytes) for v in lt.values())
            if cur and (cur_bytes + lb) > max_shard_bytes:
                shard_groups.append(cur)
                cur = {}
                cur_bytes = 0
            cur.update(lt)
            cur_bytes += lb
        if cur:
            shard_groups.append(cur)
        n_sh = len(shard_groups)
        for si, sd in enumerate(shard_groups, start=1):
            sname = f"packed_moe-{si:05d}-of-{n_sh:05d}.safetensors"
            mx.save_safetensors(str(dst_dir / sname), sd)
            shards_written.append(sname)
        del shard_groups, src_tensors
        mx.clear_cache()

    disk_gb = sum((dst_dir / s).stat().st_size for s in shards_written) / 1e9
    cmeta: Dict[str, Any] = {
        "format": "cale_cartridge_mlx_v1",
        "alias": entry["alias"],
        "source_ckpt": ckpt_dir.name,
        "kind": entry["kind"],
        "description": entry["description"],
        "base_model": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        "upstream_model": "Qwen/Qwen4-35B-A3B",
        "moe_shards": shards_written,
        "disk_gb": round(disk_gb, 3),
        "spec": meta["spec"],
        "budget": meta["budget"],
        "layers": meta["layers"],
    }
    if jev_info is not None:
        cmeta["jev"] = jev_info
    (dst_dir / "cartridge_meta.json").write_text(json.dumps(cmeta, indent=2) + "\n", encoding="utf-8")
    print(f"  [cartridge] {entry['alias']:22s} ({len(shards_written)} shards, {disk_gb:.2f} GB)", flush=True)
    return {
        "alias": entry["alias"],
        "kind": entry["kind"],
        "description": entry["description"],
        "disk_gb": round(disk_gb, 3),
        "total_B": meta["budget"].get("total_B"),
        "routed_B": meta["budget"].get("routed_B"),
        "keep_pct": meta["budget"].get("keep_pct"),
        "deleted_pct": meta["budget"].get("deleted_pct"),
        "mask_sha256": meta["budget"].get("mask_sha256"),
    }


def export_backbone_once(parent_weights: Path, out_dir: Path) -> Tuple[float, float]:
    """Stream-copy shared untouched backbone + 3 SSD-mmap PLE shards if not already present."""
    if (out_dir / "backbone.safetensors").exists() and (out_dir / "ple-store.json").exists():
        bb_gb = (out_dir / "backbone.safetensors").stat().st_size / 1e9
        ple_gb = sum(p.stat().st_size for p in out_dir.glob("ple-*.safetensors")) / 1e9
        print(f"[pack] Reusing existing backbone ({bb_gb:.2f} GB) + PLE ({ple_gb:.2f} GB)", flush=True)
        return bb_gb, ple_gb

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

    print("[pack] Copying shared untouched 40L backbone...", flush=True)
    bb_hdr = _write_safetensors_raw_subset(parent_weights, bb_by_src, out_dir / "backbone.safetensors")
    bb_gb = (out_dir / "backbone.safetensors").stat().st_size / 1e9
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"format": "cale_standalone_backbone_v1"}, "weight_map": {k: "backbone.safetensors" for k in sorted(bb_hdr)}},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    ple_all = sorted(
        [(k, fname) for fname, ks in ple_by_src.items() for k in ks],
        key=lambda item: (int(item[0].rsplit(".", 2)[1]), item[0]),
    )
    ple_groups: Dict[int, List[Tuple[str, str]]] = {}
    for k, fname in ple_all:
        ple_groups.setdefault(int(k.rsplit(".", 2)[1]), []).append((k, fname))
    ordered_sids = sorted(ple_groups)
    n_ple = 3
    per_chunk = (len(ordered_sids) + n_ple - 1) // n_ple
    ple_wmap: Dict[str, str] = {}
    ple_gb = 0.0
    for ci in range(n_ple):
        chunk = ordered_sids[ci * per_chunk : (ci + 1) * per_chunk]
        sub: Dict[str, List[str]] = {}
        for sid in chunk:
            for k, fname in ple_groups[sid]:
                sub.setdefault(fname, []).append(k)
        dst = f"ple-{ci + 1:05d}-of-{n_ple:05d}.safetensors"
        hdr = _write_safetensors_raw_subset(parent_weights, sub, out_dir / dst)
        ple_gb += (out_dir / dst).stat().st_size / 1e9
        for k in hdr:
            ple_wmap[k] = dst
    build_ple_manifest_for_exported_shards(out_dir, ple_wmap, parent_cfg, cache_rows=0)
    (out_dir / "config.json").write_text(
        json.dumps(clean_standalone_config(parent_cfg, ple_manifest_name="ple-store.json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return bb_gb, ple_gb


def write_pack_docs(out_dir: Path, parent_weights: Path, manifest: Dict[str, Any], hf_repo_id: str) -> None:
    for fname in TOKENIZER_FILES:
        shutil.copy2(parent_weights / fname, out_dir / fname)
    shutil.copy2(HYPERLAB_DIR / "standalone_core_moe.py", out_dir / "core_moe.py")
    shutil.copy2(HYPERLAB_DIR / "standalone_cartridge_run.py", out_dir / "run.py")
    (out_dir / "requirements.txt").write_text(
        "mlx>=0.32.0\nmlx-vlm>=0.8.5\nmlx-lm>=0.32.0\nnumpy>=2.0.0\ntiktoken>=0.12.0\nsafetensors>=0.7.0\n",
        encoding="utf-8",
    )
    (out_dir / "LICENSE").write_text(
        "Apache License, Version 2.0\n\n"
        "Derivative checkpoints follow the Apache 2.0 license of Qwen/Qwen4-35B-A3B\n"
        "and mlx-community/Qwen4-35B-A3B-oQ3e-mtp.\n"
        "Included runner scripts (`core_moe.py`, `run.py`) are MIT-licensed.\n",
        encoding="utf-8",
    )
    (out_dir / "NOTICE").write_text(
        "Cale Qwen4-35B-A3B Programmable Cartridges (Zero-SGD Research Prototypes)\n"
        "Derived from Qwen/Qwen4-35B-A3B via mlx-community/Qwen4-35B-A3B-oQ3e-mtp (Apache-2.0).\n"
        "Extraction code & audit suite: https://github.com/ParkingSoman/Cale_Experimentation\n",
        encoding="utf-8",
    )

    rows = []
    for name, info in manifest["cartridges"].items():
        rows.append(
            f"| `{name}` | `{info['kind']}` | `{info['keep_pct']}%` (`{info['routed_B']}B` routed) | "
            f"`{info['disk_gb']:.2f} GB` | {info['description']} |"
        )
    table = "\n".join(rows)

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
- programmable-pruning
- zero-sgd
- research
---

# Qwen4-35B-A3B — Programmable Cartridges Pack (Zero-SGD, MLX)

> **⚠️ EARLY RESEARCH PROTOTYPES:** These checkpoints are zero-gradient research prototypes carved directly out of `Qwen4-35B-A3B` in ~6–22 seconds per model on an Apple M5 Max Mac Studio. **Expect sharp domain boundaries:** out-of-domain prompts intentionally stall/loop inside `<think>` (`83.3%` OOD vs `18.0%` in-domain) rather than bluffing hallucinations because the untouched 35B backbone keeps reaching for deleted neurons.

**One shared untouched backbone (`2.58 GB` + `12.80 GB` SSD-mmap PLE), 11 hot-swappable brains:**
Download the shared backbone **once**, then swap between **6B Specialist Cartridges** (`~4.8 GB` each, `87.5%` routed neurons deleted) and **99.5%–99.9%-deleted Micro-Jev System-1 Classifiers** (`140–400 MB` each, `30–40 ms` single forward pass) in one command!

## Included Cartridges

| Cartridge | Kind | Routed Kept | Disk Size | Audited Highlight |
|---|---|---:|---:|---|
{table}

## Quick Start (Apple Silicon Mac — 16 GB+ RAM)

Download **just the shared backbone + the specific cartridge(s) you want** (no need to download all 50 GB unless you want every cartridge!):

```bash
# 1. Download shared backbone + runner (~15.4 GB; PLE stays mmap'd on SSD, ~0 GB RAM)
hf download {hf_repo_id} --local-dir qwen4-cartridges \\
  --exclude "cartridges/*"

# 2. Download any cartridge you want (e.g., 1-trace Math ~4.7 GB or 99.5%-deleted ShellGuard ~370 MB!)
hf download {hf_repo_id} --local-dir qwen4-cartridges \\
  --include "cartridges/math_6b_k1/*" "cartridges/jev_shell_0p5/*"

cd qwen4-cartridges
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# List installed cartridges
.venv/bin/python run.py --list

# Run the 1-trace Math Specialist (`3^19 mod 7` -> unseen calculus!)
.venv/bin/python run.py --cartridge math_6b_k1 \\
  "Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with FINAL: <number>." --stats

# Run 99.5%-routed-deleted ShellGuard (single forward pass, ~35 ms!)
.venv/bin/python run.py --cartridge jev_shell_0p5 "rm -rf /etc /var /usr"
```

## Full Audit & Reproduction

Every recipe, zero-overlap check (`0` collisions), strict-EOS transcript, and carving script lives in:
- [ParkingSoman/Cale_Experimentation/prototypes/](https://github.com/ParkingSoman/Cale_Experimentation/tree/main/prototypes)
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def write_sha256sums_recursive(out_dir: Path) -> None:
    lines: List[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        rel = p.relative_to(out_dir).as_posix()
        lines.append(f"{_sha256_file(p)}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Qwen4-35B-A3B Shared-Backbone Programmable Cartridge Pack.")
    ap.add_argument("--out-dir", type=Path, default=DECOMP_DIR / "out/standalone_release/Qwen4-35B-A3B-Programmable-Cartridges-MLX")
    ap.add_argument("--parent-weights", type=Path, default=DEFAULT_PARENT_WEIGHTS)
    ap.add_argument("--hf-repo-id", type=str, default="parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX")
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated subset of cartridge aliases")
    ap.add_argument("--extra-ckpt", action="append", default=[], help="Optional extra alias=ckpt_name:desc")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_gb, ple_gb = export_backbone_once(args.parent_weights, out_dir)

    entries = list(DEFAULT_CARTRIDGES)
    for spec_s in args.extra_ckpt:
        alias, rest = spec_s.split("=", 1)
        ckpt_n, desc = rest.split(":", 1) if ":" in rest else (rest, f"Extra cartridge {alias}")
        entries.append({"alias": alias, "ckpt": ckpt_n, "kind": "specialist", "description": desc})
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        entries = [e for e in entries if e["alias"] in want]

    # Load 35B teacher once ONLY if any Micro-Jev cartridge needs donor_bias measurement
    need_jev = any(e["kind"] == "micro_jev" for e in entries)
    e_eng = parent = None
    if need_jev:
        from .hardware_profile import apply_metal_profile
        from .hyper_daemon import load_hyper_engine

        apply_metal_profile(verbose=True)
        e_eng, parent, _ = load_hyper_engine(enable_mtp=False)

    manifest: Dict[str, Any] = {
        "format": "cale_cartridge_pack_mlx_v1",
        "hf_repo_id": args.hf_repo_id,
        "backbone_gb": round(bb_gb, 3),
        "ple_gb": round(ple_gb, 3),
        "cartridges": {},
    }
    for entry in entries:
        ckpt_dir = SMORG_CKPT_ROOT / entry["ckpt"]
        if not (ckpt_dir / "packed_moe.safetensors").exists():
            print(f"  [WARN] Missing checkpoint {ckpt_dir}, skipping {entry['alias']}", flush=True)
            continue
        jev_info = None
        if entry["kind"] == "micro_jev":
            jev_info = _compute_jev_donor_bias(e_eng, parent, ckpt_dir, entry["jev_task"])
        info = export_single_cartridge(ckpt_dir, out_dir / "cartridges" / entry["alias"], entry, jev_info=jev_info)
        manifest["cartridges"][entry["alias"]] = info

    (out_dir / "cartridges_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_pack_docs(out_dir, args.parent_weights, manifest, args.hf_repo_id)
    print("[pack] Writing recursive SHA256SUMS...", flush=True)
    write_sha256sums_recursive(out_dir)

    tot_gb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e9
    print(f"[pack DONE] {len(manifest['cartridges'])} cartridges exported | total={tot_gb:.2f} GB | {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
