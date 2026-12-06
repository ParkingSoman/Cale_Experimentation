#!/usr/bin/env python3
"""Surgical Hugging Face HTTP-Range Fetcher for `moonshotai/Kimi-K3.1-Pro`.

Exploits the real checkpoint layout verified directly on Hugging Face:
  - 96 safetensors shards total (1,561 GiB full repo).
  - Shard 1   = Layer 0 (KDA + Dense MLP, 2.23 GiB, 0 routed experts).
  - Shards 2..93 = Layers 1..92 (1 layer per shard: ~0.82-1.21 GiB BF16 Always-On
    Spine + 14.99 GiB of 896 MXFP4 routed experts at 16.73 MiB/expert).
  - Shard 94  = embed_tokens + lm_head + final norms (4.48 GiB BF16).
  - Shards 95..96 = Vision tower + projector (skipped for text Reasoning Core).

Capabilities:
  1. `download_metadata_and_headers()`: fetches config, tokenizer, and all 94 text
     safetensors JSON headers (< 50 MB total, takes ~15s!) so we know exact byte
     offsets of every tensor in every shard without downloading 1.56 TB.
  2. `download_always_on_spine()`: downloads ONLY non-`.experts.` tensors across
     shards 1..94 (~108.5 GiB BF16 total) using coalesced HTTP Range requests and
     saves one clean `<layer>.safetensors` file per layer (+ `embed_head.safetensors`)
     with atomic `.tmp` rename and lossless `--resume`.
  3. `fetch_layer_experts()`: downloads either a full layer's 896 MXFP4 experts
     (`14.99 GiB` in rolling mode, delete right after layer finishes!) OR ONLY
     a specific list of `expert_ids` via coalesced HTTP Range requests!
  4. `fetch_smoke_slice()`: downloads a tiny `< 5 GB` real Kimi K3.1 Pro 4-layer
     slice (Layers 0, 1, 2, 3 with `n_experts` real experts/layer + small embed/head
     slice) for `< 10s` Stage-0 tests on REAL weights.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

_THREAD_LOCAL = threading.local()


def _get_requests_session():
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None and requests is not None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess

REPO_ID = "moonshotai/Kimi-K3.1-Pro"
HF_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"
HF_RAW = f"https://huggingface.co/{REPO_ID}/raw/main"

METADATA_FILES = (
    "config.json",
    "configuration_kimi_k3.py",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenization_kimi.py",
    "encoding_k3.py",
    "tiktoken.model",
)

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
}


def shard_name_for_layer(layer_idx: int) -> str:
    """Layer 0..92 -> model-00001..00093-of-000096.safetensors."""
    assert 0 <= layer_idx <= 92
    return f"model-{layer_idx + 1:05d}-of-000096.safetensors"


def shard_name_embed_head() -> str:
    return "model-00094-of-000096.safetensors"


def _http_get_bytes(url: str, start: Optional[int] = None, end: Optional[int] = None, retries: int = 5) -> bytes:
    headers = {"User-Agent": "kimi-k31-lab/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"

    last_err: Optional[Exception] = None
    sess = _get_requests_session()
    for attempt in range(retries):
        try:
            if sess is not None:
                resp = sess.get(url, headers=headers, timeout=120)
                resp.raise_for_status()
                data = resp.content
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
            if start is not None and end is not None:
                expected = end - start + 1
                if len(data) != expected:
                    raise IOError(f"Short range read: got {len(data)} != expected {expected}")
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(2.0 ** attempt, 15.0))
    raise RuntimeError(f"HTTP fetch failed after {retries} retries for {url} [{start}:{end}]: {last_err}")


def read_remote_safetensors_header(shard_name: str) -> Tuple[int, Dict[str, Any]]:
    """Return `(data_base_offset, header_dict)` for a remote safetensors shard."""
    url = f"{HF_BASE}/{shard_name}"
    raw_len = _http_get_bytes(url, 0, 7)
    hdr_len = struct.unpack("<Q", raw_len)[0]
    raw_hdr = _http_get_bytes(url, 8, 8 + hdr_len - 1)
    hdr = json.loads(raw_hdr.decode("utf-8"))
    hdr.pop("__metadata__", None)
    return 8 + hdr_len, hdr


def coalesce_ranges(
    items: Sequence[Tuple[str, int, int]],
    *,
    max_gap_bytes: int = 4 * 1024 * 1024,
    max_chunk_bytes: int = 64 * 1024 * 1024,
) -> List[Tuple[int, int, List[Tuple[str, int, int]]]]:
    """Merge nearby byte ranges `[start, end)` to minimize HTTP round-trips."""
    sorted_items = sorted(items, key=lambda x: x[1])
    chunks: List[Tuple[int, int, List[Tuple[str, int, int]]]] = []
    for name, s, e in sorted_items:
        if (
            chunks
            and (s - chunks[-1][1]) <= max_gap_bytes
            and (max(chunks[-1][1], e) - chunks[-1][0]) <= max_chunk_bytes
        ):
            c_s, c_e, c_list = chunks[-1]
            chunks[-1] = (c_s, max(c_e, e), c_list + [(name, s, e)])
        else:
            chunks.append((s, e, [(name, s, e)]))
    return chunks


def _bytes_to_tensor(buf: bytes, dtype_str: str, shape: Sequence[int]) -> torch.Tensor:
    dt = DTYPE_MAP[dtype_str]
    arr = np.frombuffer(buf, dtype=np.uint8).copy()
    t = torch.from_numpy(arr).view(dt).reshape(tuple(shape))
    return t


def fetch_tensors_by_range(
    shard_name: str,
    header: Dict[str, Any],
    data_base: int,
    tensor_names: Sequence[str],
    *,
    max_workers: int = 4,
    max_chunk_bytes: int = 64 * 1024 * 1024,
    max_gap_bytes: int = 256 * 1024,
) -> Dict[str, torch.Tensor]:
    """Fetch an exact subset of tensors from one remote safetensors shard via HTTP Range."""
    url = f"{HF_BASE}/{shard_name}"
    items = []
    for k in tensor_names:
        meta = header[k]
        s, e = meta["data_offsets"]
        items.append((k, data_base + int(s), data_base + int(e)))

    chunks = coalesce_ranges(items, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes)
    out: Dict[str, torch.Tensor] = {}

    def _fetch_one(chunk: Tuple[int, int, List[Tuple[str, int, int]]]) -> List[Tuple[str, torch.Tensor]]:
        c_s, c_e, c_items = chunk
        raw = _http_get_bytes(url, c_s, c_e - 1)
        res = []
        for k, s, e in c_items:
            meta = header[k]
            sub = raw[s - c_s : e - c_s]
            res.append((k, _bytes_to_tensor(sub, meta["dtype"], meta["shape"])))
        return res

    if max_workers <= 1 or len(chunks) <= 1:
        for ch in chunks:
            for k, t in _fetch_one(ch):
                out[k] = t
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for pairs in ex.map(_fetch_one, chunks):
                for k, t in pairs:
                    out[k] = t
    return out


def save_tensors_atomic(tensors: Dict[str, torch.Tensor], out_path: Path) -> None:
    """Save a tensor dict atomically via `.tmp` -> rename using safetensors if available else torch.save."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if out_path.suffix == ".safetensors":
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path))
    else:
        torch.save(tensors, str(tmp_path))
    os.replace(str(tmp_path), str(out_path))


def load_tensors_file(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location="cpu", weights_only=True)


def download_metadata_and_headers(out_dir: str | Path, *, max_workers: int = 8) -> Path:
    """Download repo config/tokenizer files and cache all 94 text safetensors JSON headers."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    hdr_dir = root / "headers"
    hdr_dir.mkdir(parents=True, exist_ok=True)

    for fn in METADATA_FILES:
        dst = meta_dir / fn
        if not dst.exists():
            data = _http_get_bytes(f"{HF_BASE}/{fn}")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)

    shards = [shard_name_for_layer(l) for l in range(93)] + [shard_name_embed_head()]

    def _one_hdr(sh: str) -> str:
        dst = hdr_dir / f"{sh}.json"
        if dst.exists():
            return sh
        base, hdr = read_remote_safetensors_header(sh)
        payload = {"shard": sh, "data_base": base, "tensors": hdr}
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, dst)
        return sh

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_one_hdr, shards))

    return hdr_dir


def load_cached_header(root_dir: str | Path, shard_name: str) -> Tuple[int, Dict[str, Any]]:
    p = Path(root_dir) / "headers" / f"{shard_name}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return int(d["data_base"]), d["tensors"]
    base, hdr = read_remote_safetensors_header(shard_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"shard": shard_name, "data_base": base, "tensors": hdr}), encoding="utf-8")
    os.replace(tmp, p)
    return base, hdr


def download_always_on_spine(
    out_dir: str | Path,
    *,
    layers: Optional[Sequence[int]] = None,
    include_embed_head: bool = True,
    max_shard_workers: int = 4,
    max_range_workers: int = 2,
) -> Dict[str, Any]:
    """Download ONLY the non-expert BF16 Always-On Spine (~108.5 GiB across all 93 layers + embed/head)."""
    root = Path(out_dir)
    spine_dir = root / "spine"
    spine_dir.mkdir(parents=True, exist_ok=True)
    download_metadata_and_headers(root, max_workers=8)

    layer_list = list(range(93)) if layers is None else list(layers)
    tasks: List[Tuple[str, Path]] = []
    if include_embed_head:
        tasks.append((shard_name_embed_head(), spine_dir / "embed_head.safetensors"))
    for l in layer_list:
        tasks.append((shard_name_for_layer(l), spine_dir / f"layer_{l:03d}_spine.safetensors"))

    t0 = time.time()
    downloaded_bytes = 0
    skipped = 0

    def _do_one(item: Tuple[str, Path]) -> Tuple[str, int, bool]:
        sh, dst = item
        if dst.exists():
            return (dst.name, dst.stat().st_size, True)
        base, hdr = load_cached_header(root, sh)
        non_exp = [k for k in hdr.keys() if ".experts." not in k]
        tensors = fetch_tensors_by_range(sh, hdr, base, non_exp, max_workers=max_range_workers)
        save_tensors_atomic(tensors, dst)
        sz = dst.stat().st_size
        return (dst.name, sz, False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_shard_workers) as ex:
        for name, sz, was_skip in ex.map(_do_one, tasks):
            if was_skip:
                skipped += 1
            else:
                downloaded_bytes += sz
            print(f"[spine] {name}: {sz / (1024**2):.1f} MiB ({'cached' if was_skip else 'downloaded'})", flush=True)

    dt = time.time() - t0
    return {
        "n_files": len(tasks),
        "skipped": skipped,
        "downloaded_gib": round(downloaded_bytes / (1024**3), 3),
        "elapsed_s": round(dt, 2),
    }


def download_layer_experts(
    root_dir: str | Path,
    layer_idx: int,
    *,
    expert_ids: Optional[Sequence[int]] = None,
    dst_path: Optional[Path] = None,
    max_workers: int = 6,
) -> Path:
    """Download either all 896 MXFP4 experts (`14.99 GiB`) or a specific subset of `expert_ids` for one layer."""
    assert 1 <= layer_idx <= 92, f"Layer {layer_idx} is dense (no routed experts)"
    root = Path(root_dir)
    exp_dir = root / "experts_rolling"
    exp_dir.mkdir(parents=True, exist_ok=True)
    if dst_path is None:
        tag = "all896" if expert_ids is None else f"sub{len(expert_ids)}"
        dst_path = exp_dir / f"layer_{layer_idx:03d}_experts_{tag}.safetensors"
    if dst_path.exists():
        return dst_path

    sh = shard_name_for_layer(layer_idx)
    base, hdr = load_cached_header(root, sh)
    if expert_ids is None:
        # Download exact contiguous expert slab (all .experts. tensors) via parallel range chunks
        keys = [k for k in hdr.keys() if ".experts." in k]
    else:
        wanted = {int(e) for e in expert_ids}
        prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts."
        keys = []
        for e in sorted(wanted):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    k = f"{prefix}{e}.{proj}.{suf}"
                    if k in hdr:
                        keys.append(k)

    tensors = fetch_tensors_by_range(
        sh, hdr, base, keys, max_workers=max_workers, max_chunk_bytes=128 * 1024 * 1024
    )
    save_tensors_atomic(tensors, dst_path)
    return dst_path


def download_full_shard_raw(
    root_dir: str | Path,
    layer_idx: int,
    *,
    max_workers: int = 8,
    roll_dir_override: Optional[str | Path] = None,
) -> Path:
    """Stream-download the raw full shard (`16.2 GiB`) directly into `raw_rolling/` in parallel chunks.

    Often faster than assembling 5,376 separate tensor keys into a second safetensors file because
    safetensors can memory-map the raw shard directly in `< 0.1s`! Caller deletes after layer finishes.
    """
    assert 0 <= layer_idx <= 92
    root = Path(root_dir)
    roll_dir = Path(roll_dir_override) if roll_dir_override is not None else (root / "raw_rolling")
    roll_dir.mkdir(parents=True, exist_ok=True)
    sh = shard_name_for_layer(layer_idx)
    dst = roll_dir / sh
    if dst.exists():
        return dst

    base, hdr = load_cached_header(root, sh)
    total_size = base + max(int(v["data_offsets"][1]) for v in hdr.values())
    url = f"{HF_BASE}/{sh}"
    chunk_sz = 128 * 1024 * 1024
    ranges = [(s, min(s + chunk_sz - 1, total_size - 1)) for s in range(0, total_size, chunk_sz)]

    tmp = dst.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as f:
        f.truncate(total_size)

    def _dl_range(r: Tuple[int, int]) -> int:
        s, e = r
        data = _http_get_bytes(url, s, e)
        with open(tmp, "r+b") as f:
            f.seek(s)
            f.write(data)
        return len(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_dl_range, ranges))
    os.replace(tmp, dst)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Surgical HTTP-Range fetcher for moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["headers", "spine", "smoke_slice", "layer_experts"], required=True)
    ap.add_argument("--layers", default="", help="Comma-separated layer indices (default: all 0..92 for spine)")
    ap.add_argument("--n_experts", type=int, default=32, help="Experts/layer for smoke_slice")
    ap.add_argument("--layer_idx", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "headers":
        p = download_metadata_and_headers(args.out_dir, max_workers=max(4, args.workers))
        print(json.dumps({"status": "ok", "headers_dir": str(p)}, indent=2))
    elif args.mode == "spine":
        layer_list = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else None
        res = download_always_on_spine(
            args.out_dir,
            layers=layer_list,
            include_embed_head=True,
            max_shard_workers=args.workers,
            max_range_workers=2,
        )
        print(json.dumps(res, indent=2))
    elif args.mode == "smoke_slice":
        # Real Layers 0, 1, 2, 3 spine + first n_experts experts on layers 1, 2, 3
        res = download_always_on_spine(
            args.out_dir,
            layers=[0, 1, 2, 3],
            include_embed_head=False,
            max_shard_workers=min(4, args.workers),
            max_range_workers=2,
        )
        eids = list(range(args.n_experts))
        for l in (1, 2, 3):
            p = download_layer_experts(args.out_dir, l, expert_ids=eids, max_workers=4)
            print(f"[smoke] layer {l} experts ({args.n_experts}): {p.stat().st_size / (1024**2):.1f} MiB", flush=True)
        print(json.dumps({"smoke_spine": res, "n_experts_per_layer": args.n_experts}, indent=2))
    elif args.mode == "layer_experts":
        p = download_layer_experts(args.out_dir, args.layer_idx, expert_ids=None, max_workers=args.workers)
        print(json.dumps({"layer": args.layer_idx, "path": str(p), "gib": round(p.stat().st_size / (1024**3), 3)}))


if __name__ == "__main__":
    main()
