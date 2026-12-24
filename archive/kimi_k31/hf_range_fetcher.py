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
import hashlib
import http.server
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

_THREAD_LOCAL = threading.local()


def _get_requests_session(pool_size: int = 16):
    if requests is None:
        raise RuntimeError("requests package is required for HTTP Range streaming")
    sess = getattr(_THREAD_LOCAL, "session", None)
    cur_size = getattr(_THREAD_LOCAL, "pool_size", 0)
    if sess is None or cur_size < pool_size:
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
        size = max(16, int(pool_size))
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=size, pool_maxsize=size)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
        _THREAD_LOCAL.pool_size = size
    return sess

REPO_ID = "moonshotai/Kimi-K3.1-Pro"
HF_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"
HF_RAW = f"https://huggingface.co/{REPO_ID}/raw/main"


def _get_hf_base() -> str:
    return (os.environ.get("KIMI_HF_BASE") or HF_BASE).rstrip("/")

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


class _PermanentHTTPError(RuntimeError):
    """Non-retryable HTTP error (e.g. 400/401/403/404/416 or 200 ignoring Range)."""


_TRANSIENT_HTTP_STATUSES = frozenset({408, 429})


def _http_get_bytes(url: str, start: Optional[int] = None, end: Optional[int] = None, retries: int = 5) -> bytes:
    if (start is None) != (end is None):
        raise ValueError(f"Both start and end must be provided together (got start={start}, end={end})")
    is_range = start is not None and end is not None
    if is_range and (start < 0 or end < start):  # type: ignore[operator]
        raise ValueError(f"Invalid byte range [{start}, {end}]")

    headers = {"User-Agent": "kimi-k31-lab/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if is_range:
        headers["Range"] = f"bytes={start}-{end}"

    last_err: Optional[Exception] = None
    sess = _get_requests_session()
    for attempt in range(max(1, int(retries))):
        try:
            resp = sess.get(url, headers=headers, timeout=120, stream=is_range)
            try:
                status = resp.status_code
                if status in _TRANSIENT_HTTP_STATUSES or 500 <= status < 600:
                    raise IOError(f"Transient HTTP {status} for {url} [{start}:{end}]")
                if is_range:
                    if status != 206:
                        raise _PermanentHTTPError(
                            f"Expected HTTP 206 Partial Content for bytes={start}-{end}, got HTTP {status} ({url})"
                        )
                    chunks: List[bytes] = []
                    for ch in resp.iter_content(chunk_size=1024 * 1024):
                        if ch:
                            chunks.append(ch)
                    data = b"".join(chunks)
                    expected = end - start + 1  # type: ignore[operator]
                    if len(data) != expected:
                        raise IOError(f"Short range read: got {len(data)} != expected {expected}")
                else:
                    if status != 200:
                        raise _PermanentHTTPError(f"Expected HTTP 200 OK, got HTTP {status} ({url})")
                    data = resp.content
                return data
            finally:
                resp.close()
        except _PermanentHTTPError:
            raise
        except Exception as e:
            last_err = e
            if attempt + 1 < max(1, int(retries)):
                time.sleep(min(2.0 ** attempt, 15.0))
    raise RuntimeError(f"HTTP fetch failed after {retries} retries for {url} [{start}:{end}]: {last_err}")


def read_remote_safetensors_header(shard_name: str) -> Tuple[int, Dict[str, Any]]:
    """Return `(data_base_offset, header_dict)` for a remote safetensors shard."""
    url = f"{_get_hf_base()}/{shard_name}"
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
    url = f"{_get_hf_base()}/{shard_name}"
    # Resolve HuggingFace 302 CDN redirect ONCE per shard so parallel chunks skip redundant round-trips!
    if requests is not None and len(tensor_names) > 2:
        try:
            sess = _get_requests_session(pool_size=max(16, max_workers))
            hdr_r = {"User-Agent": "kimi-k31-lab/1.0"}
            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if tok:
                hdr_r["Authorization"] = f"Bearer {tok}"
            resp = sess.head(url, headers=hdr_r, allow_redirects=True, timeout=15)
            if resp.url and resp.status_code in (200, 206):
                url = resp.url
        except Exception:
            pass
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
            data = _http_get_bytes(f"{_get_hf_base()}/{fn}")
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


def _expected_shard_size(header: Dict[str, Any], data_base: int, shard_name: str) -> int:
    if not header:
        raise ValueError(f"Empty safetensors header for {shard_name}")
    total_size = int(data_base) + max(int(v["data_offsets"][1]) for v in header.values())
    if total_size <= 0:
        raise ValueError(f"Invalid safetensors total_size={total_size} for {shard_name}")
    return total_size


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
    hdr_json = root / "headers" / f"{sh}.json"

    if dst.exists():
        if hdr_json.exists():
            base_cached, hdr_cached = load_cached_header(root, sh)
            expected_size = _expected_shard_size(hdr_cached, base_cached, sh)
            if dst.stat().st_size == expected_size:
                return dst
            dst.unlink(missing_ok=True)
        elif dst.stat().st_size > 0:
            return dst
        else:
            dst.unlink(missing_ok=True)

    base, hdr = load_cached_header(root, sh)
    total_size = _expected_shard_size(hdr, base, sh)
    url = f"{_get_hf_base()}/{sh}"
    chunk_sz = int(os.environ.get("KIMI_RAW_CHUNK_BYTES") or (128 * 1024 * 1024))
    if chunk_sz <= 0:
        raise ValueError(f"KIMI_RAW_CHUNK_BYTES must be positive, got {chunk_sz}")
    ranges = [(s, min(s + chunk_sz - 1, total_size - 1)) for s in range(0, total_size, chunk_sz)]

    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")

    def _dl_range(r: Tuple[int, int]) -> int:
        s, e = r
        data = _http_get_bytes(url, s, e)
        with open(tmp, "r+b") as f:
            f.seek(s)
            f.write(data)
        return len(data)

    try:
        with open(tmp, "wb") as f:
            f.truncate(total_size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            list(ex.map(_dl_range, ranges))
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def resolve_rolling_dir(
    root_dir: str | Path,
    roll_dir_override: Optional[str | Path] = None,
    *,
    min_free_gib: float = 45.0,
    job_id: Optional[str] = None,
) -> Path:
    """Resolve rolling shard directory: override, `/tmp/kimi_roll_<jobid>` if free >= min_free_gib, else `{root_dir}/raw_rolling`."""
    if roll_dir_override is not None:
        return Path(roll_dir_override)
    jid = str(job_id) if job_id is not None else (os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}")
    tmp_root = Path("/tmp")
    try:
        if tmp_root.exists() and os.access(str(tmp_root), os.W_OK):
            free_gib = shutil.disk_usage(str(tmp_root)).free / (1024 ** 3)
            if free_gib >= float(min_free_gib):
                return tmp_root / f"kimi_roll_{jid}"
    except OSError:
        pass
    return Path(root_dir) / "raw_rolling"


class SubprocessShardPrefetcher:
    """Rolling OS-subprocess raw shard prefetcher using `--mode raw_shard` (`requests` HTTP 206).

    Maintains at most `1 + prefetch_ahead` rolling shards on disk/in-flight with zero Python GIL
    contention against GPU safetensors mmap / dequantization, and surfaces child exit errors promptly.
    """

    def __init__(
        self,
        root_dir: str | Path,
        layer_indices: Sequence[int],
        max_workers: int = 8,
        roll_dir_override: Optional[str | Path] = None,
        prefetch_ahead: int = 1,
        *,
        min_free_gib: float = 45.0,
        poll_interval_s: float = 0.1,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.layer_indices: List[int] = [int(x) for x in layer_indices]
        self.max_workers = max(1, int(max_workers))
        self.roll_dir = resolve_rolling_dir(
            self.root_dir, roll_dir_override, min_free_gib=min_free_gib
        )
        self.prefetch_ahead = max(0, int(prefetch_ahead))
        self.poll_interval_s = max(0.01, float(poll_interval_s))

        self._procs: Dict[int, subprocess.Popen[bytes]] = {}
        self._logs: Dict[int, Tuple[Any, Path]] = {}
        self._released: set[int] = set()
        self._closed = False

    def _window_cap(self) -> int:
        return 1 + self.prefetch_ahead

    def _in_window_count(self) -> int:
        count = 0
        for l in self.layer_indices:
            if l in self._released:
                continue
            dst = self.roll_dir / shard_name_for_layer(l)
            if l in self._procs or dst.exists():
                count += 1
        return count

    def _launch_layer(self, layer_idx: int) -> None:
        if self._closed or layer_idx in self._released or layer_idx in self._procs:
            return
        self.roll_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.roll_dir / f".prefetch_layer_{layer_idx:03d}.log"
        log_f = open(log_path, "wb")
        child_env = os.environ.copy()
        child_env["KIMI_HF_BASE"] = _get_hf_base()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out_dir",
            str(self.root_dir),
            "--mode",
            "raw_shard",
            "--layer_idx",
            str(layer_idx),
            "--workers",
            str(self.max_workers),
            "--roll_dir",
            str(self.roll_dir),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
        except Exception:
            log_f.close()
            log_path.unlink(missing_ok=True)
            raise
        self._procs[layer_idx] = proc
        self._logs[layer_idx] = (log_f, log_path)

    def _fill_window(self, anchor_layer: Optional[int] = None) -> None:
        if self._closed:
            return
        cap = self._window_cap()
        start_idx = 0
        if anchor_layer is not None and anchor_layer in self.layer_indices:
            start_idx = self.layer_indices.index(anchor_layer)
        ordered = self.layer_indices[start_idx:] + self.layer_indices[:start_idx]
        active = self._in_window_count()
        for l in ordered:
            if active >= cap:
                break
            if l in self._released or l in self._procs:
                continue
            dst = self.roll_dir / shard_name_for_layer(l)
            if dst.exists():
                continue
            self._launch_layer(l)
            active += 1

    def _read_log_tail(self, layer_idx: int, max_chars: int = 2000) -> str:
        entry = self._logs.get(layer_idx)
        if entry is None:
            return ""
        log_f, log_path = entry
        try:
            log_f.flush()
        except Exception:
            pass
        try:
            return log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        except OSError:
            return ""

    def _close_log(self, layer_idx: int, *, unlink: bool = True) -> None:
        entry = self._logs.pop(layer_idx, None)
        if entry is None:
            return
        log_f, log_path = entry
        try:
            log_f.close()
        except Exception:
            pass
        if unlink:
            log_path.unlink(missing_ok=True)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
        except Exception:
            pass

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("SubprocessShardPrefetcher is closed")
        self.roll_dir.mkdir(parents=True, exist_ok=True)
        self._fill_window()

    def get_shard_path(self, layer_idx: int, timeout_s: float = 1800) -> Path:
        if self._closed:
            raise RuntimeError("SubprocessShardPrefetcher is closed")
        layer_idx = int(layer_idx)
        if layer_idx in self._released:
            raise RuntimeError(f"Layer {layer_idx} was already released")

        sh = shard_name_for_layer(layer_idx)
        dst = self.roll_dir / sh
        if layer_idx not in self._procs and not dst.exists():
            self._launch_layer(layer_idx)
        self._fill_window(anchor_layer=layer_idx)

        deadline = time.monotonic() + float(timeout_s)
        while True:
            proc = self._procs.get(layer_idx)
            if proc is None:
                if dst.exists() and dst.stat().st_size > 0:
                    return dst
                raise RuntimeError(f"No active prefetch process or shard file for layer {layer_idx}")

            rc = proc.poll()
            if rc is not None:
                if rc != 0:
                    tail = self._read_log_tail(layer_idx)
                    self._close_log(layer_idx, unlink=True)
                    self._procs.pop(layer_idx, None)
                    raise RuntimeError(
                        f"raw_shard subprocess failed for layer {layer_idx} (exit={rc}):\n{tail}"
                    )
                self._close_log(layer_idx, unlink=True)
                self._procs.pop(layer_idx, None)
                if not dst.exists() or dst.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"raw_shard exited 0 for layer {layer_idx}, but shard is missing/empty: {dst}"
                    )
                return dst

            if time.monotonic() >= deadline:
                self._terminate_proc(proc)
                self._close_log(layer_idx, unlink=True)
                self._procs.pop(layer_idx, None)
                raise TimeoutError(
                    f"Timed out after {timeout_s}s waiting for raw_shard layer {layer_idx}"
                )
            time.sleep(self.poll_interval_s)

    def release_shard(self, layer_idx: int) -> None:
        layer_idx = int(layer_idx)
        proc = self._procs.pop(layer_idx, None)
        if proc is not None:
            self._terminate_proc(proc)
        self._close_log(layer_idx, unlink=True)

        sh = shard_name_for_layer(layer_idx)
        dst = self.roll_dir / sh
        dst.unlink(missing_ok=True)
        if self.roll_dir.exists():
            for tmp in self.roll_dir.glob(f"{sh}.*.tmp"):
                tmp.unlink(missing_ok=True)
            (self.roll_dir / f"{sh}.tmp").unlink(missing_ok=True)

        self._released.add(layer_idx)
        if not self._closed:
            self._fill_window()

    def close(self, cleanup_unreleased: bool = False) -> None:
        self._closed = True
        for layer_idx, proc in list(self._procs.items()):
            self._terminate_proc(proc)
            self._close_log(layer_idx, unlink=True)
        self._procs.clear()
        for layer_idx in list(self._logs.keys()):
            self._close_log(layer_idx, unlink=True)

        if self.roll_dir.exists():
            for p in self.roll_dir.glob(".prefetch_layer_*.log"):
                p.unlink(missing_ok=True)
            for p in self.roll_dir.glob("*.tmp"):
                p.unlink(missing_ok=True)
            if cleanup_unreleased:
                for l in self.layer_indices:
                    (self.roll_dir / shard_name_for_layer(l)).unlink(missing_ok=True)
            try:
                self.roll_dir.rmdir()
            except OSError:
                pass

    def __enter__(self) -> "SubprocessShardPrefetcher":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close(cleanup_unreleased=(exc_type is not None))
        return False


def _build_synthetic_safetensors_bytes(seed: int, payload_bytes: int = 180_000) -> bytes:
    rng = np.random.default_rng(seed)
    n1 = payload_bytes // 2
    n2 = payload_bytes - n1
    b1 = rng.integers(0, 256, size=n1, dtype=np.uint8).tobytes()
    b2 = rng.integers(0, 256, size=n2, dtype=np.uint8).tobytes()
    hdr_obj = {
        "layer.weight_packed": {"dtype": "U8", "shape": [n1], "data_offsets": [0, n1]},
        "layer.weight_scale": {"dtype": "U8", "shape": [n2], "data_offsets": [n1, n1 + n2]},
    }
    hdr_raw = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_raw)) % 8
    hdr_raw = hdr_raw + (b" " * pad)
    return struct.pack("<Q", len(hdr_raw)) + hdr_raw + b1 + b2


def run_selftest() -> Dict[str, Any]:
    """Self-contained HTTP 206 Range + SubprocessShardPrefetcher verification (no safetensors/network needed)."""
    synth_files: Dict[str, bytes] = {
        shard_name_for_layer(l): _build_synthetic_safetensors_bytes(100 + l)
        for l in (1, 2, 3)
    }
    synth_sha = {k: hashlib.sha256(v).hexdigest() for k, v in synth_files.items()}

    class _MockRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].lstrip("/")
            if path == "ignore-range/test.bin":
                payload = b"X" * 4096
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            blob = synth_files.get(path)
            if blob is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            rng_hdr = self.headers.get("Range")
            if not rng_hdr:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            if not rng_hdr.startswith("bytes="):
                self.send_response(416)
                self.end_headers()
                return
            spec = rng_hdr[len("bytes="):].split(",", 1)[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str)
            end = int(e_str) if e_str else len(blob) - 1
            if start < 0 or end < start or end >= len(blob):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(blob)}")
                self.end_headers()
                return

            chunk = blob[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockRangeHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    prev_hf_base = os.environ.get("KIMI_HF_BASE")
    prev_chunk = os.environ.get("KIMI_RAW_CHUNK_BYTES")
    base_url = f"http://127.0.0.1:{port}"
    os.environ["KIMI_HF_BASE"] = base_url
    os.environ["KIMI_RAW_CHUNK_BYTES"] = "65536"

    try:
        # 1. _http_get_bytes 206 success + fast-fail on 404 and 200-ignoring-Range
        sh1 = shard_name_for_layer(1)
        got = _http_get_bytes(f"{base_url}/{sh1}", 0, 15)
        assert got == synth_files[sh1][:16], "HTTP 206 range bytes mismatch"

        t0 = time.monotonic()
        try:
            _http_get_bytes(f"{base_url}/{shard_name_for_layer(90)}", 0, 7)
            raise AssertionError("Expected 404 failure")
        except RuntimeError:
            pass
        dt_404 = time.monotonic() - t0
        assert dt_404 < 1.0, f"404 did not fast-fail ({dt_404:.2f}s)"

        t0 = time.monotonic()
        try:
            _http_get_bytes(f"{base_url}/ignore-range/test.bin", 0, 7)
            raise AssertionError("Expected 200-ignoring-Range failure")
        except RuntimeError:
            pass
        dt_200 = time.monotonic() - t0
        assert dt_200 < 1.0, f"200-ignoring-Range did not fast-fail ({dt_200:.2f}s)"

        with tempfile.TemporaryDirectory(prefix="kimi_hf_selftest_") as tmp_dir:
            tmp_root = Path(tmp_dir)

            # 2. resolve_rolling_dir checks
            r_tmp = resolve_rolling_dir(tmp_root, min_free_gib=0.0001, job_id="selftest")
            assert r_tmp == Path("/tmp/kimi_roll_selftest"), f"Unexpected tmp roll dir: {r_tmp}"
            r_fb = resolve_rolling_dir(tmp_root, min_free_gib=1e12, job_id="selftest")
            assert r_fb == tmp_root / "raw_rolling", f"Unexpected fallback roll dir: {r_fb}"
            r_ov = resolve_rolling_dir(tmp_root, roll_dir_override=tmp_root / "custom_roll")
            assert r_ov == tmp_root / "custom_roll"

            # 3. --mode raw_shard isolated subprocess exact SHA-256 match
            cli_out = tmp_root / "cli_out"
            cli_roll = tmp_root / "cli_roll"
            cp = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--out_dir",
                    str(cli_out),
                    "--mode",
                    "raw_shard",
                    "--layer_idx",
                    "1",
                    "--workers",
                    "3",
                    "--roll_dir",
                    str(cli_roll),
                ],
                capture_output=True,
                text=True,
                check=True,
                env=os.environ.copy(),
            )
            cli_info = json.loads(cp.stdout.strip())
            cli_path = Path(cli_info["path"])
            assert cli_path.exists()
            assert hashlib.sha256(cli_path.read_bytes()).hexdigest() == synth_sha[sh1]

            # 4. SubprocessShardPrefetcher rolling prefetch -> release -> close
            pf_out = tmp_root / "pf_out"
            pf_roll = tmp_root / "pf_roll"
            with SubprocessShardPrefetcher(
                pf_out,
                [1, 2, 3],
                max_workers=3,
                roll_dir_override=pf_roll,
                prefetch_ahead=1,
                poll_interval_s=0.05,
            ) as pf:
                for l in (1, 2, 3):
                    p = pf.get_shard_path(l, timeout_s=30)
                    sh = shard_name_for_layer(l)
                    assert hashlib.sha256(p.read_bytes()).hexdigest() == synth_sha[sh], f"SHA mismatch L{l}"
                    if l == 1:
                        # Rolling window <= 1 + prefetch_ahead (layer 3 must not be downloaded yet)
                        assert not (pf_roll / shard_name_for_layer(3)).exists(), "Exceeded prefetch window"
                    pf.release_shard(l)
                    assert not p.exists(), f"Shard {l} not removed on release_shard"

            assert not pf_roll.exists() or list(pf_roll.iterdir()) == [], "Leftover files after close()"

            # 5. Subprocess failure on HTTP 404 surfaces promptly (<< timeout_s)
            err_out = tmp_root / "err_out"
            err_roll = tmp_root / "err_roll"
            t0 = time.monotonic()
            pf_err = SubprocessShardPrefetcher(
                err_out,
                [90],
                max_workers=2,
                roll_dir_override=err_roll,
                prefetch_ahead=0,
                poll_interval_s=0.05,
            )
            try:
                pf_err.start()
                try:
                    pf_err.get_shard_path(90, timeout_s=1800)
                    raise AssertionError("Expected RuntimeError on 404 subprocess failure")
                except RuntimeError:
                    pass
            finally:
                pf_err.close(cleanup_unreleased=True)
            dt_subproc_404 = time.monotonic() - t0
            assert dt_subproc_404 < 10.0, f"Subprocess 404 failure took too long: {dt_subproc_404:.2f}s"
            assert not err_roll.exists() or list(err_roll.iterdir()) == [], "Leftovers after error close()"

        return {
            "status": "ok",
            "checks": [
                "http_206_range_and_fast_fail_404_200",
                "resolve_rolling_dir_tmp_and_fallback",
                "cli_raw_shard_sha256_exact",
                "subprocess_prefetcher_rolling_sha256_release_close",
                "subprocess_404_prompt_failure",
            ],
            "dt_404_s": round(dt_404, 4),
            "dt_200_ignore_range_s": round(dt_200, 4),
            "dt_subproc_404_s": round(dt_subproc_404, 4),
        }
    finally:
        if prev_hf_base is None:
            os.environ.pop("KIMI_HF_BASE", None)
        else:
            os.environ["KIMI_HF_BASE"] = prev_hf_base
        if prev_chunk is None:
            os.environ.pop("KIMI_RAW_CHUNK_BYTES", None)
        else:
            os.environ["KIMI_RAW_CHUNK_BYTES"] = prev_chunk
        server.shutdown()
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Surgical HTTP-Range fetcher for moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument(
        "--mode",
        choices=["headers", "spine", "smoke_slice", "layer_experts", "raw_shard"],
        default=None,
    )
    ap.add_argument("--layers", default="", help="Comma-separated layer indices (default: all 0..92 for spine)")
    ap.add_argument("--n_experts", type=int, default=32, help="Experts/layer for smoke_slice")
    ap.add_argument("--layer_idx", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--roll_dir", default=None, help="Optional rolling shard directory override for raw_shard")
    ap.add_argument("--selftest", action="store_true", help="Run local HTTP 206 Range & prefetcher self-test")
    args = ap.parse_args()

    if args.selftest:
        res = run_selftest()
        print(json.dumps(res, indent=2))
        return

    if not args.out_dir or not args.mode:
        ap.error("--out_dir and --mode are required unless --selftest is specified")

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
    elif args.mode == "raw_shard":
        p = download_full_shard_raw(
            args.out_dir,
            args.layer_idx,
            max_workers=args.workers,
            roll_dir_override=args.roll_dir,
        )
        sz = p.stat().st_size
        print(json.dumps({"layer": args.layer_idx, "path": str(p), "bytes": sz, "gib": round(sz / (1024**3), 3)}))


if __name__ == "__main__":
    main()
