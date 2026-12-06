#!/usr/bin/env python3
"""Multi-GPU Parallel Stage-and-Baton Relay for Phase 1 (`kimi_macro_tree_mesh.py`).

Cuts the one-time untouched `2.78T` Zero-Text Natural-Trail 93-layer mapping from `~3.8 hours`
on 1 GPU down to `~30-45 minutes` wall-clock with `0.0` exact numerical equivalence:
  1. Each parallel GPU stage (`stage_id`, owning `[start_layer, end_layer)`) IMMEDIATELY copies
     its assigned `8-10` layers from `/tmp/gpu_scratch` onto ultra-fast local NVMe (`/localtmp` or `/tmp`)
     in parallel across all GPUs — AND for the 21 late layers (`L67..91`), simultaneously pre-fetches
     the missing `358` experts from Hugging Face onto local NVMe!
  2. Once the tiny (`~180 MiB`) `TrackedAttnResTree` baton arrives from the previous stage, each
     GPU blasts through its pre-staged local NVMe layers at `~8-15s/layer`, deletes each layer's
     local NVMe files immediately upon completion, and passes the baton to the next stage!
  3. Final stage (`end_layer == 93`) writes the permanent reusable `< 40 MiB` `macro_tree_atlas.npz`
     and `macro_tree_summary.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = SCRIPT_DIR.parent / "kimi_k31_lab"
for _p in (str(SCRIPT_DIR), str(KIMI_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_expert_stream import (  # noqa: E402
    StreamingKimiExpertLoader,
    _iter_local_experts_sequential,
    fetch_tensors_keepalive,
)
from hf_range_fetcher import (  # noqa: E402
    load_cached_header,
    load_tensors_file,
    shard_name_for_layer,
)
from kimi_layer_engine import KimiK31Config  # noqa: E402
from kimi_macro_tree_mesh import (  # noqa: E402
    run_macro_tree_pass,
    safe_best_dtype,
    set_exact_determinism,
)


def _free_gb(path: Path) -> float:
    try:
        st = shutil.disk_usage(str(path))
        return st.free / (1024.0 ** 3)
    except OSError:
        return 0.0


def _pick_local_stage_root(min_gb: float = 35.0) -> Optional[Path]:
    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    cands = [Path("/localtmp"), Path(os.environ.get("TMPDIR", "/tmp")), Path("/tmp")]
    best: Optional[Tuple[float, Path]] = None
    for c in cands:
        if c.exists() and os.access(str(c), os.W_OK):
            fg = _free_gb(c)
            if best is None or fg > best[0]:
                best = (fg, c)
    if best is None or best[0] < min_gb:
        return None
    d = best[1] / f"ktc_stage_{job_tag}_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _copy_file_fast(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(src, "rb", buffering=16 * 1024 * 1024) as fi, open(tmp, "wb", buffering=16 * 1024 * 1024) as fo:
        shutil.copyfileobj(fi, fo, length=16 * 1024 * 1024)
    os.replace(str(tmp), str(dst))


def _save_st_atomic(tensors: Dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp))
    os.replace(str(tmp), str(dst))


class PreStagedNVMeExpertLoader:
    """Streams active experts strictly from local NVMe pre-staged files (fallback to StreamingKimiExpertLoader)."""

    def __init__(
        self,
        kimi_root: Path,
        stage_dir: Optional[Path],
        max_range_workers: int = 12,
    ):
        self.kimi_root = kimi_root
        self.stage_dir = stage_dir
        self.fallback = StreamingKimiExpertLoader(kimi_root, max_range_workers=max_range_workers, hf_chunk_size=64)
        self.last_layer_stats: Dict[str, int] = {"n_local": 0, "n_hf": 0}

    def iter_active_experts(
        self,
        layer_idx: int,
        active_eids: Sequence[int],
    ) -> Iterator[Tuple[int, Dict[str, torch.Tensor]]]:
        eids = sorted(set(int(e) for e in active_eids))
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        if self.stage_dir is None:
            yield from self.fallback.iter_active_experts(layer_idx, eids)
            self.last_layer_stats = dict(self.fallback.last_layer_stats)
            return

        loc_sf = self.stage_dir / f"layer_{layer_idx:03d}_experts.safetensors"
        loc_meta = self.stage_dir / f"layer_{layer_idx:03d}_carve_meta.json"
        hf_sf = self.stage_dir / f"layer_{layer_idx:03d}_hf_missing.safetensors"
        if not (loc_sf.exists() and loc_meta.exists()):
            yield from self.fallback.iter_active_experts(layer_idx, eids)
            self.last_layer_stats = dict(self.fallback.last_layer_stats)
            return

        meta = json.loads(loc_meta.read_text(encoding="utf-8"))
        kept_ids = meta["expert_carve"]["kept_expert_ids"]
        orig_to_loc = {int(o): int(i) for i, o in enumerate(kept_ids)}
        loc_pairs = [(e, orig_to_loc[e]) for e in eids if e in orig_to_loc]
        miss_eids = [e for e in eids if e not in orig_to_loc]

        if miss_eids and hf_sf.exists():
            self.last_layer_stats = {"n_local": len(eids), "n_hf": 0}
            yield from _iter_local_experts_sequential(loc_sf, exp_p, loc_pairs)
            # In hf_missing.safetensors, keys keep their original HF expert IDs!
            yield from _iter_local_experts_sequential(hf_sf, exp_p, [(e, e) for e in miss_eids])
            return

        # If hf_missing wasn't staged, stream local from NVMe + missing from HF keepalive
        self.last_layer_stats = {"n_local": len(loc_pairs), "n_hf": len(miss_eids)}
        if loc_pairs:
            yield from _iter_local_experts_sequential(loc_sf, exp_p, loc_pairs)
        if miss_eids:
            yield from self.fallback.iter_active_experts(layer_idx, miss_eids)


def prestage_layers_to_nvme(
    kimi_root: Path,
    stage_dir: Optional[Path],
    start_layer: int,
    end_layer: int,
    *,
    max_range_workers: int = 12,
    reserve_gb: float = 25.0,
) -> Dict[str, Any]:
    """Copy assigned layers (`[start_layer, end_layer)`) + any missing HF late experts onto local NVMe."""
    if stage_dir is None:
        return {"staged_layers": 0, "reason": "no_local_stage_dir"}
    t0 = time.perf_counter()
    src_core = kimi_root / "pure_cut_reasoning_core"
    src_spine = kimi_root / "spine"
    staged_e: List[int] = []
    staged_hf: List[int] = []

    # Copy needed spines (including end_layer for G_down_next!)
    for l in range(start_layer, min(93, end_layer + 1)):
        sp_src = src_spine / f"layer_{l:03d}_spine.safetensors"
        sp_dst = stage_dir / f"layer_{l:03d}_spine.safetensors"
        if sp_src.exists() and not sp_dst.exists() and _free_gb(stage_dir) > reserve_gb + 2.0:
            _copy_file_fast(sp_src, sp_dst)

    for l in range(max(1, start_layer), end_layer):
        ex_src = src_core / f"layer_{l:03d}_experts.safetensors"
        mt_src = src_core / f"layer_{l:03d}_carve_meta.json"
        if not (ex_src.exists() and mt_src.exists()):
            continue
        need_gb = ex_src.stat().st_size / (1024.0 ** 3)
        free_now = _free_gb(stage_dir)
        if free_now < reserve_gb + need_gb + 1.0:
            print(f"[relay-stage] Stopping local NVMe prestage at L{l:02d} (free={free_now:.1f} GiB < need {need_gb + reserve_gb:.1f} GiB)", flush=True)
            break

        tl = time.perf_counter()
        _copy_file_fast(mt_src, stage_dir / mt_src.name)
        _copy_file_fast(ex_src, stage_dir / ex_src.name)
        staged_e.append(l)

        # If this is one of the 21 late cut layers (538/896 local), pre-download the missing 358 from HF right now!
        meta = json.loads(mt_src.read_text(encoding="utf-8"))
        kept_set = set(int(x) for x in meta["expert_carve"]["kept_expert_ids"])
        missing = [e for e in range(896) if e not in kept_set]
        if missing and _free_gb(stage_dir) > reserve_gb + 7.0:
            sh = shard_name_for_layer(l)
            base, hdr = load_cached_header(kimi_root, sh)
            exp_p = f"language_model.model.layers.{l}.block_sparse_moe.experts"
            hf_out: Dict[str, torch.Tensor] = {}
            for st in range(0, len(missing), 64):
                sub_e = missing[st : st + 64]
                keys = [
                    f"{exp_p}.{eid}.{proj}.{suf}"
                    for eid in sub_e
                    for proj in ("w1", "w2", "w3")
                    for suf in ("weight_packed", "weight_scale")
                ]
                hf_out.update(
                    fetch_tensors_keepalive(
                        sh, hdr, base, keys,
                        max_workers=max_range_workers,
                        max_gap_bytes=4 * 1024 * 1024,
                        max_chunk_bytes=64 * 1024 * 1024,
                    )
                )
            _save_st_atomic(hf_out, stage_dir / f"layer_{l:03d}_hf_missing.safetensors")
            del hf_out
            gc.collect()
            staged_hf.append(l)

        print(
            f"[relay-stage] Pre-staged L{l:02d} onto {stage_dir.parent} "
            f"(+hf_miss={len(missing)}) in {time.perf_counter() - tl:.1f}s | free={_free_gb(stage_dir):.1f} GiB",
            flush=True,
        )

    return {
        "staged_layers": len(staged_e),
        "staged_hf_missing": len(staged_hf),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--trails_raw_json", type=str, default="natural_trails_raw.json")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_tree_core/phase1_macro_tree_v3")
    ap.add_argument("--start_layer", type=int, required=True)
    ap.add_argument("--end_layer", type=int, required=True)
    ap.add_argument("--n_trails", type=int, default=48)
    ap.add_argument("--seq_len", type=int, default=48)
    ap.add_argument("--max_range_workers", type=int, default=12)
    ap.add_argument("--watch_ckpt", action="store_true", help="Wait for out_dir/macro_tree_ckpt.pt to reach start_layer")
    ap.add_argument("--no_prestage", action="store_true", help="Stream directly from /tmp/gpu_scratch (best for Stage 1 that already has its baton!)")
    ap.add_argument("--clean_stale_ids", type=str, default="", help="Comma-separated cancelled job IDs whose /localtmp/ktc_stage_<id>_* dirs should be removed first")
    ap.add_argument("--save_states", action="store_true")
    args = ap.parse_args()

    if args.clean_stale_ids.strip():
        stale_ids = [s.strip() for s in args.clean_stale_ids.split(",") if s.strip()]
        for root_c in (Path("/localtmp"), Path("/tmp")):
            if not root_c.exists():
                continue
            for sid in stale_ids:
                for p in root_c.glob(f"ktc_stage_{sid}_*"):
                    try:
                        shutil.rmtree(p, ignore_errors=True)
                        print(f"[relay-clean] Removed stale dir {p}", flush=True)
                    except OSError:
                        pass

    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = safe_best_dtype(dev)
    kimi_root = Path(args.kimi_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = KimiK31Config()

    stage_dir = None if args.no_prestage else _pick_local_stage_root(min_gb=35.0)
    print(
        f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] host={os.uname().nodename} "
        f"dev={dev} no_prestage={args.no_prestage} stage_dir={stage_dir} (free={_free_gb(stage_dir) if stage_dir else 0:.1f} GiB)",
        flush=True,
    )

    try:
        # 1. Pre-stage assigned layers onto local NVMe in parallel across GPUs 2..6!
        if not args.no_prestage:
            st_info = prestage_layers_to_nvme(
                kimi_root, stage_dir, args.start_layer, args.end_layer, max_range_workers=args.max_range_workers
            )
            print(f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] Pre-staging complete: {json.dumps(st_info)}", flush=True)

        # 2. Wait for incoming baton (skip if start_layer == 0)
        baton_in: Optional[Path] = None
        if args.start_layer > 0:
            target_baton = out_dir / f"baton_ready_L{args.start_layer:03d}.pt"
            ckpt_file = out_dir / "macro_tree_ckpt.pt"
            t_wait = time.perf_counter()
            while True:
                if target_baton.exists():
                    baton_in = target_baton
                    break
                if args.watch_ckpt and ckpt_file.exists():
                    try:
                        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                        nxt = int(ck.get("next_layer", 0))
                        if nxt >= args.start_layer:
                            # Freeze an immutable local copy so single-GPU job can't overwrite it mid-read!
                            frozen = out_dir / f"baton_from_ckpt_L{nxt:03d}.pt"
                            if not frozen.exists():
                                _copy_file_fast(ckpt_file, frozen)
                            baton_in = frozen
                            print(f"[relay] Captured live checkpoint at next_layer={nxt}!", flush=True)
                            break
                    except Exception:
                        pass
                if int(time.perf_counter() - t_wait) % 30 < 3:
                    print(f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] Waiting for baton {target_baton.name} ({time.perf_counter() - t_wait:.0f}s)...", flush=True)
                time.sleep(3.0)
            print(f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] Baton received: {baton_in.name} (waited {time.perf_counter() - t_wait:.1f}s)", flush=True)

        # 3. Tokenize Natural Trails identically to kimi_macro_tree_mesh.py
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(kimi_root / "meta"), trust_remote_code=True)
        raw = json.loads(Path(args.trails_raw_json).read_text(encoding="utf-8"))
        n_each = args.n_trails // 2
        sel = [t for t in raw["trails"] if t["mode"] == "root_attractor"][:n_each] + [t for t in raw["trails"] if t["mode"] == "dict_uniform"][:n_each]
        pad_id = int(getattr(tok, "eos_token_id", 0) or 0)
        T = int(args.seq_len)
        tok_rows, half_rows = [], []
        for t in sel:
            ids = tok.encode(t["full_text"], add_special_tokens=False)[:T]
            ids = ids + [pad_id] * (T - len(ids))
            tok_rows.append(ids)
            half_rows.append([int(t["half"])] * T)
        tokens_2d = torch.tensor(tok_rows, dtype=torch.long)
        half_2d = torch.tensor(half_rows, dtype=torch.int8)

        # 4. Run assigned slice reading strictly from local NVMe, deleting each layer right after!
        loader = PreStagedNVMeExpertLoader(kimi_root, stage_dir, max_range_workers=args.max_range_workers)

        def _load_spine(l_idx: int) -> Dict[str, torch.Tensor]:
            if stage_dir is not None:
                p = stage_dir / f"layer_{l_idx:03d}_spine.safetensors"
                if p.exists():
                    return load_tensors_file(p)
            return load_tensors_file(kimi_root / "spine" / f"layer_{l_idx:03d}_spine.safetensors")

        def _cleanup_layer(l_idx: int) -> None:
            if stage_dir is None:
                return
            for suf in ("_experts.safetensors", "_hf_missing.safetensors", "_carve_meta.json", "_spine.safetensors"):
                p = stage_dir / f"layer_{l_idx:03d}{suf}"
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        baton_out = (out_dir / f"baton_ready_L{args.end_layer:03d}.pt") if args.end_layer < cfg.num_hidden_layers else None
        if baton_in is not None:
            ck_peek = torch.load(baton_in, map_location="cpu", weights_only=False)
            if int(ck_peek.get("next_layer", 0)) >= args.end_layer and baton_out is not None:
                _copy_file_fast(baton_in, baton_out)
                print(f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] Upstream already at L{ck_peek['next_layer']}, forwarded baton!", flush=True)
                return
            del ck_peek
        res = run_macro_tree_pass(
            tokens_2d,
            half_2d,
            cfg,
            load_spine_layer=_load_spine,
            embed_head_path=kimi_root / "spine" / "embed_head.safetensors",
            iter_active_experts=lambda l, eids: loader.iter_active_experts(l, eids),
            expert_stream_stats=lambda: loader.last_layer_stats,
            tokenizer=tok,
            dev=dev,
            dtype=dtype,
            out_dir=out_dir,
            save_states=args.save_states,
            baton_in_path=baton_in,
            baton_out_path=baton_out,
            end_layer_exclusive=args.end_layer,
            on_layer_done=_cleanup_layer,
            use_fla=True,
        )
        print(f"[relay L{args.start_layer:02d}..{args.end_layer-1:02d}] DONE!", flush=True)
        if "summary" in res:
            print(json.dumps({k: v for k, v in res["summary"].items() if k != "layers"}, indent=2), flush=True)
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
            print(f"[relay] Cleaned up local stage dir {stage_dir}", flush=True)


if __name__ == "__main__":
    main()
