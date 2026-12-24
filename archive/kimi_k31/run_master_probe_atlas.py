#!/usr/bin/env python3
"""Once-and-for-All Single-Pass 93-Layer Master Probe Atlas on Real `2.78T` Kimi K3.1 Pro.

Streams all 93 exact layers (`TF32=False`, `bf16` on Ampere+, zero approximations) ONCE over
the strictly disjoint `1,800`-prompt, `9`-ring, `38`-subfamily, `3`-split (`40/40/20`) Master
Probe Suite using:
  - Double-buffered disk-backed `np.memmap` AttnRes state (peak CPU RAM `< 6 GB`, every layer
    is an atomic `--resume` checkpoint even on mid-layer preemption!).
  - Length-bucketed (`<=128, <=384, <=768, <=2048`) strictly causal attention grouped by
    `(split, bucket)` with dynamic DSA batch sizing (`B=2` at `T<=2048` -> peak VRAM `< 9 GB`).
  - Single-dequant LatentMoE across all tokens per layer using `SubprocessShardPrefetcher`
    with immediate rolling deletion of raw `16.2 GiB` shards.
  - Complete permanent telemetry so any future tree-mapping, mesh-mapping, clustering, or
    Reasoning-Core extraction algorithm can be tested locally in `< 1 second`:
      1. Per-prompt Top-16 (`answer_step`) + Top-32 (`all_tokens`) expert routing ledgers +
         full `[9, 3, 92, 896]` & `[38, 3, 92, 896]` weight mass, firing count & true latent
         activation energy + within-layer co-firing & cross-layer transition graphs!
      2. All `8,928` attention heads: per-prompt energy (`answer_step` + `all_tokens`),
         per-ring & per-subfamily energy, DSA pos0/self/prev/long-range/entropy stats,
         KDA decay/beta/gate stats, AND resting-balance DC bias (`head_pre_mean` + `head_out_dc`).
      3. All `565,248` shared-expert switches + `33,792` L0 dense switches: per-ring &
         per-subfamily activation energy + exact resting-balance `mean(a)` for DC repair.
      4. Untouched `2.78T` baseline scorecard across all `1,800` prompts (`Half A`, `Half B`,
         `Sealed Holdout`) including top-16 output logit distributions & `h_final [1800, 7168]`.
      5. Stratified `360`-prompt `fp16` replay checkpoints on `9` key probe layers
         (`L0, L4, L12, L24, L44, L62, L76, L91, L92`) on `/tmp/gpu_scratch`.
      6. Built-in post-run verification audit & `< 75 MiB` compact shard packer!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_range_fetcher import (  # noqa: E402
    SubprocessShardPrefetcher,
    download_metadata_and_headers,
    load_tensors_file,
    resolve_rolling_dir,
)
from kimi_layer_engine import (  # noqa: E402
    AttnResStream,
    DSA_LAYERS_0IDX,
    KimiK31Config,
    make_safetensors_expert_loader,
    rms_norm,
    route_tokens,
    run_dense_mlp,
    run_gated_dsa_attention,
    run_kda_attention,
    run_latent_moe,
    situ_and_mul,
)
from master_probe_suite import (  # noqa: E402
    RINGS,
    RING_TO_IDX,
    SPLITS,
    SPLIT_TO_IDX,
    build_master_probe_suite,
    validate_suite,
)

REPLAY_LAYERS_9 = frozenset({0, 4, 12, 24, 44, 62, 76, 91, 92})
REASONING_RING_IDXS = frozenset({
    RING_TO_IDX["ring1a_abstract"],
    RING_TO_IDX["ring1b_openbook"],
    RING_TO_IDX["ring1c_tools_json"],
    RING_TO_IDX["ring2a_math_cot"],
    RING_TO_IDX["ring2b_code_trace"],
})
KNOWLEDGE_RING_IDXS = frozenset({
    RING_TO_IDX["ring3_coding_craft"],
    RING_TO_IDX["ring4_encyclopedia"],
})


# =============================================================================
# 1. Exact Determinism, Atomic I/O & Pure-NumPy Statistics (Zero Scipy!)
# =============================================================================
def set_exact_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_best_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _atomic_json_save(obj: Any, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mpa_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, str(path))
        return round(path.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_torch_save(obj: Any, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mpa_", suffix=".pt", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, str(path))
        return round(path.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_npz_save(arrays: Dict[str, np.ndarray], path: Path, max_mib: float = 74.5) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mpa_", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        mib = os.path.getsize(tmp) / (1024.0 * 1024.0)
        if mib > max_mib:
            raise RuntimeError(f"Shard {path.name} is {mib:.2f} MiB > cap {max_mib:.1f} MiB!")
        os.replace(tmp, str(path))
        return round(mib, 3)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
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
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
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

    def _rank(a: np.ndarray) -> np.ndarray:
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


def _topk_cover_count(weights: np.ndarray, frac: float) -> int:
    w = np.sort(np.asarray(weights, dtype=np.float64))[::-1]
    tot = float(w.sum())
    if tot <= 1e-18:
        return 0
    if frac >= 1.0:
        return int(np.count_nonzero(w > 0.0))
    cs = np.cumsum(w) / tot
    idx = int(np.searchsorted(cs, frac))
    return min(idx + 1, len(w))


def _effective_count(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    tot = float(w.sum())
    if tot <= 1e-18:
        return 0.0
    p = w / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


# =============================================================================
# 2. Double-Buffered Disk-Backed Memmap AttnRes State (Crash-Proof Per Layer!)
# =============================================================================
def _torch_to_raw_np_dtype(dtype: torch.dtype) -> np.dtype:
    if dtype == torch.bfloat16:
        return np.dtype(np.uint16)
    if dtype == torch.float16:
        return np.dtype(np.float16)
    if dtype == torch.float32:
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported stream dtype: {dtype}")


def _np_view_to_torch(arr: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr, copy=True))
    if dtype == torch.bfloat16:
        t = t.view(torch.bfloat16)
    return t.to(device=device, dtype=dtype)


def _torch_to_np_raw(t: torch.Tensor, dtype: torch.dtype) -> np.ndarray:
    c = t.detach().to(device="cpu", dtype=dtype).contiguous()
    if dtype == torch.bfloat16:
        return c.view(torch.uint16).numpy()
    return c.numpy()


class DoubleBufferedMemmapStream:
    """Fast contiguous per-block AttnRes stream on node-local NVMe with atomic persistent checkpoints.

    Key speed & safety design:
      - Stores each AttnRes block as a SEPARATE contiguous file `bank_{k}.bin` (`[N_tok, H]`,
        ~2.1 GB each) instead of a strided `[N_tok, 8, H]` 17 GB file (eliminates NFS page-fault stalls!).
      - Keeps active scratch & rolling buffers on fast node-local `/tmp` NVMe (if >= 80 GiB free,
        else `persist_dir`), giving ~3 GB/s sequential I/O (`< 1s` per layer!).
      - Periodically syncs (`sync_every` layers + final layer) ONLY `prefix_cur.bin`, `pending_cur.bin`,
        and any newly-written `bank_{k}.bin` atomically to `persist_dir` on `/tmp/gpu_scratch` for lossless `--resume`.
    """

    def __init__(
        self,
        persist_dir: Path,
        n_tok: int,
        max_blocks: int,
        hidden_size: int,
        dtype: torch.dtype,
        *,
        resume: bool = True,
        work_dir_override: Optional[Path] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.n_tok = int(n_tok)
        self.max_blocks = int(max_blocks)
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.np_dtype = _torch_to_raw_np_dtype(dtype)
        self.meta_path = self.persist_dir / "stream_meta.json"

        # Pick fast node-local NVMe if >= 80 GiB free (leaves room for rolling 16.2 GiB shards too!)
        if work_dir_override is not None:
            self.work_dir = work_dir_override
            self.use_local_nvme = (self.work_dir.resolve() != self.persist_dir.resolve())
        else:
            self.work_dir = self.persist_dir
            self.use_local_nvme = False
            try:
                free_gib = shutil.disk_usage("/tmp").free / (1024**3)
                if free_gib >= 80.0:
                    jtag = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
                    self.work_dir = Path(f"/tmp/kimi_mpa_stream_{jtag}")
                    self.use_local_nvme = True
            except OSError:
                pass
        self.work_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[master_atlas] stream work_dir={self.work_dir} (local_nvme={self.use_local_nvme}) "
            f"persist_dir={self.persist_dir}",
            flush=True,
        )

        # Check resumable persistent checkpoint
        self.layer_done: int = -1
        self.slot: int = 0
        self.nvb: int = 0
        self.prefix_is_none: bool = True
        self._synced_banks: int = 0

        resuming = False
        if resume and self.meta_path.exists():
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("n_tok") == self.n_tok and meta.get("hidden_size") == self.hidden_size:
                req_nvb = int(meta["nvb"])
                ok_banks = all((self.persist_dir / f"bank_{k}.bin").exists() for k in range(req_nvb))
                ok_pend = (self.persist_dir / "pending_ckpt.bin").exists()
                ok_pref = bool(meta["prefix_is_none"]) or (self.persist_dir / "prefix_ckpt.bin").exists()
                if ok_banks and ok_pend and ok_pref:
                    self.layer_done = int(meta["layer_done"])
                    self.nvb = req_nvb
                    self.prefix_is_none = bool(meta["prefix_is_none"])
                    self._synced_banks = req_nvb
                    resuming = True

        # Open/create contiguous work memmaps (lazy per-block bank files!)
        self.bank_files: List[Optional[np.memmap]] = [None] * self.max_blocks
        if resuming:
            for k in range(self.nvb):
                src = self.persist_dir / f"bank_{k}.bin"
                dst = self.work_dir / f"bank_{k}.bin"
                if self.use_local_nvme:
                    shutil.copyfile(str(src), str(dst))
                self.bank_files[k] = np.memmap(str(dst), dtype=self.np_dtype, mode="r+", shape=(self.n_tok, self.hidden_size))
            if self.use_local_nvme:
                shutil.copyfile(str(self.persist_dir / "pending_ckpt.bin"), str(self.work_dir / "pending_0.bin"))
                if not self.prefix_is_none:
                    shutil.copyfile(str(self.persist_dir / "prefix_ckpt.bin"), str(self.work_dir / "prefix_0.bin"))
            else:
                shutil.copyfile(str(self.persist_dir / "pending_ckpt.bin"), str(self.work_dir / "pending_0.bin"))
                if not self.prefix_is_none:
                    shutil.copyfile(str(self.persist_dir / "prefix_ckpt.bin"), str(self.work_dir / "prefix_0.bin"))

        p0_mode = "r+" if (resuming and (self.work_dir / "prefix_0.bin").exists()) else "w+"
        pend0_mode = "r+" if (resuming and (self.work_dir / "pending_0.bin").exists()) else "w+"
        self.prefix_bufs = [
            np.memmap(str(self.work_dir / "prefix_0.bin"), dtype=self.np_dtype, mode=p0_mode, shape=(self.n_tok, self.hidden_size)),
            np.memmap(str(self.work_dir / "prefix_1.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)),
        ]
        self.pending_bufs = [
            np.memmap(str(self.work_dir / "pending_0.bin"), dtype=self.np_dtype, mode=pend0_mode, shape=(self.n_tok, self.hidden_size)),
            np.memmap(str(self.work_dir / "pending_1.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)),
        ]
        self.h_attn_in_mm = np.memmap(
            str(self.work_dir / "scratch_h_attn_in.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)
        )
        self.attn_out_mm = np.memmap(
            str(self.work_dir / "scratch_attn_out.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)
        )
        self.h_mlp_in_mm = np.memmap(
            str(self.work_dir / "scratch_h_mlp_in.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)
        )
        self.shared_out_mm = np.memmap(
            str(self.work_dir / "scratch_shared_out.bin"), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size)
        )

    def ensure_bank_slot(self, k: int) -> np.memmap:
        mm = self.bank_files[k]
        if mm is None:
            p = self.work_dir / f"bank_{k}.bin"
            mm = np.memmap(str(p), dtype=self.np_dtype, mode="w+", shape=(self.n_tok, self.hidden_size))
            self.bank_files[k] = mm
        return mm

    def read_bank_stack(self, s0: int, s1: int, nvb: int, device: torch.device) -> torch.Tensor:
        cols = []
        for k in range(nvb):
            mm = self.bank_files[k]
            assert mm is not None, f"Missing bank slot {k}"
            cols.append(_np_view_to_torch(mm[s0:s1], self.dtype, device))
        return torch.stack(cols, dim=1)  # [chunk, nvb, H]

    def read_bank_stack_indices(self, idxs: np.ndarray, nvb: int, device: torch.device) -> torch.Tensor:
        cols = []
        for k in range(nvb):
            mm = self.bank_files[k]
            assert mm is not None, f"Missing bank slot {k}"
            cols.append(_np_view_to_torch(mm[idxs], self.dtype, device))
        return torch.stack(cols, dim=1)  # [B, nvb, H]

    def init_embeddings(self, flat_ids: torch.Tensor, embed_weight_cpu: torch.Tensor, chunk: int = 4096) -> None:
        self.slot = 0
        self.nvb = 0
        self.prefix_is_none = True
        self.layer_done = -1
        for s0 in range(0, self.n_tok, chunk):
            s1 = min(self.n_tok, s0 + chunk)
            emb = F.embedding(flat_ids[s0:s1], embed_weight_cpu).to(dtype=self.dtype)
            self.pending_bufs[0][s0:s1] = _torch_to_np_raw(emb, self.dtype)
        self.pending_bufs[0].flush()

    def commit_layer(
        self,
        layer_idx: int,
        new_slot: int,
        new_nvb: int,
        new_prefix_is_none: bool,
        *,
        sync_persistent: bool = False,
    ) -> None:
        self.layer_done = int(layer_idx)
        self.slot = int(new_slot)
        self.nvb = int(new_nvb)
        self.prefix_is_none = bool(new_prefix_is_none)
        if not sync_persistent:
            return
        # Flush active work buffers and atomically sync to persistent /tmp/gpu_scratch checkpoint
        for k in range(self._synced_banks, self.nvb):
            mm = self.bank_files[k]
            assert mm is not None
            mm.flush()
            dst = self.persist_dir / f"bank_{k}.bin"
            if self.use_local_nvme:
                tmp = self.persist_dir / f".bank_{k}.bin.tmp"
                shutil.copyfile(str(self.work_dir / f"bank_{k}.bin"), str(tmp))
                os.replace(str(tmp), str(dst))
        self._synced_banks = self.nvb

        self.pending_bufs[self.slot].flush()
        tmp_pend = self.persist_dir / ".pending_ckpt.bin.tmp"
        shutil.copyfile(str(self.work_dir / f"pending_{self.slot}.bin"), str(tmp_pend))
        os.replace(str(tmp_pend), str(self.persist_dir / "pending_ckpt.bin"))

        if not self.prefix_is_none:
            self.prefix_bufs[self.slot].flush()
            tmp_pref = self.persist_dir / ".prefix_ckpt.bin.tmp"
            shutil.copyfile(str(self.work_dir / f"prefix_{self.slot}.bin"), str(tmp_pref))
            os.replace(str(tmp_pref), str(self.persist_dir / "prefix_ckpt.bin"))

        _atomic_json_save(
            {
                "layer_done": self.layer_done,
                "slot": 0,
                "nvb": self.nvb,
                "prefix_is_none": self.prefix_is_none,
                "n_tok": self.n_tok,
                "hidden_size": self.hidden_size,
                "dtype": str(self.dtype),
            },
            self.meta_path,
        )

    def cleanup_work(self) -> None:
        if self.use_local_nvme and self.work_dir.exists():
            shutil.rmtree(str(self.work_dir), ignore_errors=True)
        else:
            for fn in (
                "scratch_h_attn_in.bin",
                "scratch_attn_out.bin",
                "scratch_h_mlp_in.bin",
                "scratch_shared_out.bin",
                "prefix_0.bin",
                "prefix_1.bin",
                "pending_0.bin",
                "pending_1.bin",
            ):
                p = self.work_dir / fn
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass


# =============================================================================
# 3. Co-Firing & Cross-Layer Transition Graph Builder (Fast GPU Matmul!)
# =============================================================================
def _compute_top_neighbors_from_routing(
    topk_idx_cur: np.ndarray,   # [N_tok, K] int16/uint16
    topk_w_cur: np.ndarray,     # [N_tok, K] float32/float16
    topk_idx_prev: Optional[np.ndarray],
    topk_w_prev: Optional[np.ndarray],
    flat_ring: np.ndarray,      # [N_tok] int32
    flat_split: np.ndarray,     # [N_tok] int32
    num_experts: int,
    device: torch.device,
    top_m: int = 16,
    chunk: int = 4096,
) -> Dict[str, np.ndarray]:
    """Compute exact within-layer co-firing & cross-layer transition top-16 neighbor graphs.

    Groups: 0 = Reasoning (`ring1a..ring2b`), 1 = Knowledge (`ring3 + ring4`), separately for
    `half_a` (0) and `half_b` (1) -> shape `[2_splits, 2_groups, E, top_m]`.
    """
    n_tok = topk_idx_cur.shape[0]
    cofire_idx = np.zeros((2, 2, num_experts, top_m), dtype=np.uint16)
    cofire_val = np.zeros((2, 2, num_experts, top_m), dtype=np.float16)
    trans_idx = np.zeros((2, 2, num_experts, top_m), dtype=np.uint16) if topk_idx_prev is not None else None
    trans_val = np.zeros((2, 2, num_experts, top_m), dtype=np.float16) if topk_idx_prev is not None else None

    is_reas = np.isin(flat_ring, list(REASONING_RING_IDXS))
    is_know = np.isin(flat_ring, list(KNOWLEDGE_RING_IDXS))
    group_masks = [is_reas, is_know]

    for si in (0, 1):  # half_a, half_b
        s_mask = (flat_split == si)
        for gi in (0, 1):  # reasoning, knowledge
            pos = np.nonzero(s_mask & group_masks[gi])[0]
            if pos.size == 0:
                continue
            C = torch.zeros((num_experts, num_experts), dtype=torch.float32, device=device)
            T_mat = torch.zeros((num_experts, num_experts), dtype=torch.float32, device=device) if topk_idx_prev is not None else None
            for c0 in range(0, pos.size, chunk):
                idx_c = pos[c0 : c0 + chunk]
                m = idx_c.size
                e_cur = torch.from_numpy(topk_idx_cur[idx_c].astype(np.int64)).to(device)
                w_cur = torch.from_numpy(topk_w_cur[idx_c].astype(np.float32)).to(device)
                X_cur = torch.zeros((m, num_experts), dtype=torch.float32, device=device)
                X_cur.scatter_add_(1, e_cur, w_cur)
                C.addmm_(X_cur.T, X_cur)
                if T_mat is not None and topk_idx_prev is not None and topk_w_prev is not None:
                    e_prv = torch.from_numpy(topk_idx_prev[idx_c].astype(np.int64)).to(device)
                    w_prv = torch.from_numpy(topk_w_prev[idx_c].astype(np.float32)).to(device)
                    X_prv = torch.zeros((m, num_experts), dtype=torch.float32, device=device)
                    X_prv.scatter_add_(1, e_prv, w_prv)
                    T_mat.addmm_(X_prv.T, X_cur)
            C.fill_diagonal_(0.0)
            k_eff = min(top_m, num_experts)
            vals, inds = torch.topk(C, k=k_eff, dim=-1, sorted=True)
            cofire_idx[si, gi, :, :k_eff] = inds.cpu().numpy().astype(np.uint16)
            cofire_val[si, gi, :, :k_eff] = vals.cpu().numpy().astype(np.float16)
            if T_mat is not None and trans_idx is not None and trans_val is not None:
                tv, ti = torch.topk(T_mat, k=k_eff, dim=-1, sorted=True)
                trans_idx[si, gi, :, :k_eff] = ti.cpu().numpy().astype(np.uint16)
                trans_val[si, gi, :, :k_eff] = tv.cpu().numpy().astype(np.float16)

    out: Dict[str, np.ndarray] = {"cofire_idx": cofire_idx, "cofire_val": cofire_val}
    if trans_idx is not None and trans_val is not None:
        out["trans_idx"] = trans_idx
        out["trans_val"] = trans_val
    return out


# =============================================================================
# 4. Exact Single-Pass 93-Layer Master Telemetry Engine
# =============================================================================
def _build_length_buckets_by_split(
    lengths: Sequence[int],
    split_per_seq: Sequence[int],
) -> List[Tuple[int, int, int, List[int]]]:
    """Group sequences by `(split, bucket_T)` for zero-padding-waste causal attention & exact per-split stats.

    Returns list of `(split_idx, bucket_max_T, batch_size, seq_indices)`.
    """
    bucket_specs = [
        (128, 64),
        (384, 16),
        (768, 4),
        (2048, 2),
    ]
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i, L in enumerate(lengths):
        assert L <= 2048, f"Prompt {i} length {L} > 2048 DSA exact full-attention ceiling!"
        sp = int(split_per_seq[i])
        b_idx = 0
        for bi, (cap, _) in enumerate(bucket_specs):
            if L <= cap:
                b_idx = bi
                break
        groups.setdefault((sp, b_idx), []).append(i)

    plan: List[Tuple[int, int, int, List[int]]] = []
    for (sp, bi) in sorted(groups.keys()):
        idxs = sorted(groups[(sp, bi)], key=lambda x: lengths[x])
        cap, bs = bucket_specs[bi]
        # Pad each bucket to exact max length inside that bucket (rounded up to multiple of 16 for Triton KDA)
        max_l = max(lengths[x] for x in idxs)
        pad_t = min(cap, ((max_l + 15) // 16) * 16)
        plan.append((sp, pad_t, bs, idxs))
    return plan


def _select_stratified_replay_indices(suite: Sequence[Dict[str, Any]], per_ring: int = 40) -> List[int]:
    """Select exact `360` balanced prompts (`40`/ring = `16` Half A + `16` Half B + `8` Holdout)."""
    by_rs: Dict[Tuple[str, str], List[int]] = {}
    for i, item in enumerate(suite):
        by_rs.setdefault((item["ring"], item["split"]), []).append(i)
    chosen: List[int] = []
    quotas = [("half_a", int(per_ring * 0.4)), ("half_b", int(per_ring * 0.4)), ("holdout", per_ring - 2 * int(per_ring * 0.4))]
    for r in RINGS:
        for sp, q in quotas:
            pool = by_rs.get((r, sp), [])
            if len(pool) <= q:
                chosen.extend(pool)
            else:
                # Evenly spaced across all subfamilies inside this (ring, split)!
                step = len(pool) / float(q)
                chosen.extend([pool[int(k * step)] for k in range(q)])
    return sorted(set(chosen))


def _check_finite(name: str, arr: Any) -> int:
    if isinstance(arr, torch.Tensor):
        bad = int((~torch.isfinite(arr)).sum().item())
    elif isinstance(arr, np.ndarray):
        bad = int((~np.isfinite(arr)).sum())
    else:
        bad = 0
    if bad > 0:
        print(f"[WARN] Non-finite count={bad} in {name}!", flush=True)
    return bad


def run_master_atlas(
    kimi_root: str,
    out_dir: str,
    *,
    max_layers: int = 93,
    use_fla: bool = True,
    max_dl_workers: int = 8,
    prefetch_ahead: int = 1,
    attn_res_chunk: int = 4096,
    shared_chunk: int = 4096,
    expert_tok_chunk: int = 8192,
    resume: bool = True,
    suite_override: Optional[List[Dict[str, Any]]] = None,
    shard_path_fn: Optional[Callable[[int], Path]] = None,
) -> Dict[str, Any]:
    set_exact_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = safe_best_dtype(device)
    cfg = KimiK31Config()
    n_layers_run = min(cfg.num_hidden_layers, int(max_layers))

    root = Path(kimi_root)
    meta_dir = root / "meta"
    spine_dir = root / "spine"
    out_path = Path(out_dir)
    telem_dir = out_path / "layer_telem"
    replay_dir = out_path / "replay_inputs"
    mmap_dir = out_path / "stream_mmap"
    compact_dir = out_path / "compact_pull"
    for d in (out_path, telem_dir, replay_dir, mmap_dir, compact_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"[master_atlas] device={device} dtype={dtype} max_layers={n_layers_run} "
        f"use_fla={use_fla} resume={resume}",
        flush=True,
    )

    if not (meta_dir / "config.json").exists():
        download_metadata_and_headers(root)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)

    suite = suite_override if suite_override is not None else build_master_probe_suite()
    if suite_override is None:
        suite_meta = validate_suite(suite)
    else:
        suite_meta = {"status": "override", "total_prompts": len(suite)}

    subfamily_names = sorted({f"{x['ring']}:{x['subfamily']}" for x in suite})
    sub_to_idx = {s: i for i, s in enumerate(subfamily_names)}
    n_sub = len(subfamily_names)
    n_rings = len(RINGS)
    n_splits = len(SPLITS)

    # Tokenize all prompts deterministically
    seq_ids_list: List[List[int]] = []
    ring_per_seq: List[int] = []
    sub_per_seq: List[int] = []
    split_per_seq: List[int] = []
    ans_tok_raw_per_seq: List[int] = []
    ans_tok_lstrip_per_seq: List[int] = []
    cot_pos_rel_per_seq: List[int] = []

    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        for item in suite:
            ids = tok.encode(item["prompt"], add_special_tokens=True)
            ans_raw = tok.encode(item["answer"], add_special_tokens=False)
            ans_ls = tok.encode(item["answer"].lstrip(), add_special_tokens=False)
            seq_ids_list.append(ids)
            ring_per_seq.append(RING_TO_IDX[item["ring"]])
            sub_per_seq.append(sub_to_idx[f"{item['ring']}:{item['subfamily']}"])
            split_per_seq.append(SPLIT_TO_IDX[item["split"]])
            ans_tok_raw_per_seq.append(int(ans_raw[0]) if ans_raw else -1)
            ans_tok_lstrip_per_seq.append(int(ans_ls[0]) if ans_ls else -1)

            # Optional CoT intermediate token position
            cm = item.get("cot_marker", "")
            cot_rel = -1
            if cm and cm in item["prompt"]:
                pre_txt = item["prompt"].split(cm, 1)[0] + cm
                pre_ids = tok.encode(pre_txt, add_special_tokens=True)
                if 0 < len(pre_ids) < len(ids):
                    cot_rel = len(pre_ids) - 1
            cot_pos_rel_per_seq.append(cot_rel)

    lengths = [len(s) for s in seq_ids_list]
    n_seqs = len(seq_ids_list)
    total_valid_toks = sum(lengths)
    max_T = max(lengths)
    print(
        f"[master_atlas] tokenized {n_seqs} prompts: total_tokens={total_valid_toks:,}, "
        f"min_len={min(lengths)}, median_len={sorted(lengths)[n_seqs // 2]}, max_len={max_T}",
        flush=True,
    )
    assert max_T <= 2048, f"max_T={max_T} exceeds 2048 exact DSA limit!"

    # Save master suite metadata once
    _atomic_json_save(
        {
            "meta": suite_meta,
            "rings": list(RINGS),
            "splits": list(SPLITS),
            "subfamilies": subfamily_names,
            "total_valid_tokens": total_valid_toks,
            "max_seq_len": max_T,
            "prompts": [
                {
                    **suite[i],
                    "tok_len": lengths[i],
                    "ans_tok_raw": ans_tok_raw_per_seq[i],
                    "ans_tok_lstrip": ans_tok_lstrip_per_seq[i],
                    "cot_pos_rel": cot_pos_rel_per_seq[i],
                }
                for i in range(n_seqs)
            ],
        },
        compact_dir / "master_probe_suite.json",
    )

    # Flat index mappings
    offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    flat_ring = np.empty(total_valid_toks, dtype=np.int32)
    flat_sub = np.empty(total_valid_toks, dtype=np.int32)
    flat_split = np.empty(total_valid_toks, dtype=np.int32)
    flat_seq = np.empty(total_valid_toks, dtype=np.int32)
    flat_is_final = np.zeros(total_valid_toks, dtype=np.bool_)
    final_tok_positions = np.empty(n_seqs, dtype=np.int64)
    for i in range(n_seqs):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        flat_ring[s0:s1] = ring_per_seq[i]
        flat_sub[s0:s1] = sub_per_seq[i]
        flat_split[s0:s1] = split_per_seq[i]
        flat_seq[s0:s1] = i
        flat_is_final[s1 - 1] = True
        final_tok_positions[i] = s1 - 1

    # Precompute exact token counts per (ring, split) and (sub, split)
    rs_tok_counts = np.zeros((n_rings, n_splits), dtype=np.int64)
    rs_fin_counts = np.zeros((n_rings, n_splits), dtype=np.int64)
    ss_tok_counts = np.zeros((n_sub, n_splits), dtype=np.int64)
    ss_fin_counts = np.zeros((n_sub, n_splits), dtype=np.int64)
    split_tok_counts = np.zeros((n_splits,), dtype=np.int64)
    for i in range(n_seqs):
        ri, subi, spi, L = ring_per_seq[i], sub_per_seq[i], split_per_seq[i], lengths[i]
        rs_tok_counts[ri, spi] += L
        rs_fin_counts[ri, spi] += 1
        ss_tok_counts[subi, spi] += L
        ss_fin_counts[subi, spi] += 1
        split_tok_counts[spi] += L

    # Stratified 360-prompt replay mask
    replay_seq_idxs = _select_stratified_replay_indices(suite, per_ring=min(40, max(1, n_seqs // n_rings)))
    replay_tok_indices_list: List[np.ndarray] = []
    replay_offsets = [0]
    for i in replay_seq_idxs:
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        replay_tok_indices_list.append(np.arange(s0, s1, dtype=np.int64))
        replay_offsets.append(replay_offsets[-1] + (s1 - s0))
    replay_tok_indices = np.concatenate(replay_tok_indices_list) if replay_tok_indices_list else np.empty(0, dtype=np.int64)
    _atomic_json_save(
        {
            "replay_seq_idxs": replay_seq_idxs,
            "replay_offsets": replay_offsets,
            "replay_total_tokens": int(replay_tok_indices.size),
            "replay_layers": sorted(REPLAY_LAYERS_9),
        },
        replay_dir / "replay_manifest.json",
    )

    # Attention length buckets grouped by (split, bucket_T)
    attn_plan = _build_length_buckets_by_split(lengths, split_per_seq)
    print(f"[master_atlas] attention plan: {len(attn_plan)} (split, bucket) groups", flush=True)

    # Initialize or resume double-buffered disk-backed AttnRes stream
    max_blocks = math.ceil(cfg.num_hidden_layers / cfg.attn_res_block_size)
    stream = DoubleBufferedMemmapStream(
        mmap_dir, total_valid_toks, max_blocks, cfg.hidden_size, dtype, resume=resume
    )

    eh = load_tensors_file(spine_dir / "embed_head.safetensors")
    start_layer = 0
    if resume and stream.layer_done >= 0:
        cand_start = stream.layer_done + 1
        # Verify all telemetry files 0..layer_done exist
        if all((telem_dir / f"layer_{j:03d}_telem.pt").exists() for j in range(cand_start)):
            start_layer = cand_start
            print(
                f"[master_atlas] RESUMING atomically from layer_done={stream.layer_done} "
                f"(start_layer={start_layer}, slot={stream.slot}, nvb={stream.nvb})",
                flush=True,
            )
        else:
            print("[master_atlas] Telemetry gap found; restarting cleanly from layer 0", flush=True)
            stream = DoubleBufferedMemmapStream(
                mmap_dir, total_valid_toks, max_blocks, cfg.hidden_size, dtype, resume=False
            )

    if start_layer == 0:
        flat_ids = torch.tensor([tid for s in seq_ids_list for tid in s], dtype=torch.long)
        stream.init_embeddings(flat_ids, eh["language_model.model.embed_tokens.weight"], chunk=attn_res_chunk)
        del flat_ids

    # Previous layer's routing state (for cross-layer l-1 -> l transition graph!)
    prev_topk_idx: Optional[np.ndarray] = None
    prev_topk_w: Optional[np.ndarray] = None
    prev_route_cache = mmap_dir / "prev_layer_routing.npz"
    if start_layer >= 2 and prev_route_cache.exists():
        z = np.load(str(prev_route_cache))
        if int(z["layer"]) == start_layer - 1:
            prev_topk_idx = z["topk_idx"]
            prev_topk_w = z["topk_w"]
            print(f"[master_atlas] restored prev_layer_routing from L{start_layer - 1}", flush=True)

    # Set up SubprocessShardPrefetcher for MoE layers
    moe_layers_todo = [l for l in range(start_layer, n_layers_run) if cfg.is_moe_layer(l)]
    prefetcher: Optional[SubprocessShardPrefetcher] = None
    if shard_path_fn is None and moe_layers_todo:
        job_tag = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
        roll_dir = resolve_rolling_dir(root, min_free_gib=45.0, job_id=f"mpa_{job_tag}")
        print(f"[master_atlas] SubprocessShardPrefetcher rolling dir: {roll_dir}", flush=True)
        prefetcher = SubprocessShardPrefetcher(
            root,
            moe_layers_todo,
            max_workers=max_dl_workers,
            roll_dir_override=roll_dir,
            prefetch_ahead=prefetch_ahead,
        )
        prefetcher.start()

    from safetensors import safe_open

    t0 = time.time()
    try:
        for l in range(start_layer, n_layers_run):
            tl = time.time()
            raw_shard_path: Optional[Path] = None
            if cfg.is_moe_layer(l):
                if shard_path_fn is not None:
                    raw_shard_path = shard_path_fn(l)
                else:
                    assert prefetcher is not None
                    raw_shard_path = prefetcher.get_shard_path(l, timeout_s=2400)
            t_dl_done = time.time()

            sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
            sw = {
                k: v.to(device=device, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
                for k, v in sw_cpu.items()
            }
            del sw_cpu

            pre = f"language_model.model.layers.{l}"
            writes_block = (l % cfg.attn_res_block_size == 0)
            cur_slot = stream.slot
            new_slot = 1 - cur_slot
            cur_nvb = stream.nvb
            cur_prefix_is_none = stream.prefix_is_none

            # ---- 1. Chunked AttnRes Read Before Attention ----
            t_s1 = time.time()
            attn_res_probs_acc: Optional[np.ndarray] = None
            next_nvb = cur_nvb
            next_prefix_is_none = False
            write_bank_mm = stream.ensure_bank_slot(0 if cur_nvb == 0 else cur_nvb) if writes_block else None

            for s0 in range(0, total_valid_toks, attn_res_chunk):
                s1 = min(total_valid_toks, s0 + attn_res_chunk)
                pend_c = _np_view_to_torch(stream.pending_bufs[cur_slot][s0:s1], dtype, device)
                if cur_nvb == 0:
                    prefix_c = pend_c
                    if writes_block:
                        assert write_bank_mm is not None
                        write_bank_mm[s0:s1] = _torch_to_np_raw(prefix_c, dtype)
                        next_nvb = 1
                        next_prefix_is_none = True
                    else:
                        stream.prefix_bufs[new_slot][s0:s1] = _torch_to_np_raw(prefix_c, dtype)
                        next_prefix_is_none = False
                    h_in_c = rms_norm(prefix_c, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
                    p_sum = np.array([float(s1 - s0)], dtype=np.float64)
                else:
                    if cur_prefix_is_none:
                        prefix_c = pend_c
                    else:
                        prev_pre_c = _np_view_to_torch(stream.prefix_bufs[cur_slot][s0:s1], dtype, device)
                        prefix_c = prev_pre_c + pend_c
                        del prev_pre_c
                    bank_c = stream.read_bank_stack(s0, s1, cur_nvb, device)
                    rows = torch.cat([bank_c, prefix_c.unsqueeze(1)], dim=1)
                    n_rows = rms_norm(rows, sw[f"{pre}.self_attention_res_norm.weight"], eps=cfg.rms_norm_eps)
                    scores = F.linear(n_rows.float(), sw[f"{pre}.self_attention_res_proj.weight"].float()).squeeze(-1)
                    probs = torch.softmax(scores, dim=-1)
                    mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
                    p_sum = probs.double().sum(dim=0).cpu().numpy()
                    if writes_block:
                        assert write_bank_mm is not None
                        write_bank_mm[s0:s1] = _torch_to_np_raw(prefix_c, dtype)
                        next_nvb = cur_nvb + 1
                        next_prefix_is_none = True
                    else:
                        stream.prefix_bufs[new_slot][s0:s1] = _torch_to_np_raw(prefix_c, dtype)
                        next_prefix_is_none = False
                    h_in_c = rms_norm(mixed, sw[f"{pre}.input_layernorm.weight"], eps=cfg.rms_norm_eps)
                    del bank_c, rows, n_rows, scores, probs, mixed
                stream.h_attn_in_mm[s0:s1] = _torch_to_np_raw(h_in_c, dtype)
                attn_res_probs_acc = p_sum if attn_res_probs_acc is None else (attn_res_probs_acc + p_sum)
                del pend_c, prefix_c, h_in_c

            attn_res_probs_mean = (attn_res_probs_acc / float(total_valid_toks)).tolist()
            t_s2 = time.time()

            # ---- 2. Length-Bucketed Strictly-Causal Self-Attention (Grouped by Split!) ----
            is_dsa = cfg.is_dsa_layer(l)
            n_heads = cfg.num_attention_heads
            head_dim = cfg.v_head_dim if is_dsa else cfg.head_dim

            dc_attn_by_split: List[Dict[str, Any]] = [{} for _ in range(n_splits)]
            stats_attn_by_split: List[Dict[str, Any]] = [{} for _ in range(n_splits)]

            prompt_head_ans = np.zeros((n_seqs, n_heads), dtype=np.float16)
            prompt_head_all = np.zeros((n_seqs, n_heads), dtype=np.float16)
            head_ring_all = np.zeros((n_rings, n_splits, n_heads), dtype=np.float64)
            head_ring_fin = np.zeros((n_rings, n_splits, n_heads), dtype=np.float64)
            head_sub_all = np.zeros((n_sub, n_splits, n_heads), dtype=np.float64)
            head_sub_fin = np.zeros((n_sub, n_splits, n_heads), dtype=np.float64)
            attn_energy_all = np.zeros((n_rings, n_splits), dtype=np.float64)
            attn_energy_fin = np.zeros((n_rings, n_splits), dtype=np.float64)
            nan_count_layer = 0

            for sp_idx, pad_t, bs, seq_idxs in attn_plan:
                for b0 in range(0, len(seq_idxs), bs):
                    sub_ids = seq_idxs[b0 : b0 + bs]
                    B_sub = len(sub_ids)
                    lens_b = [lengths[i] for i in sub_ids]
                    h_b = torch.zeros((B_sub, pad_t, cfg.hidden_size), dtype=dtype, device=device)
                    for j, i in enumerate(sub_ids):
                        s0, s1 = int(offsets[i]), int(offsets[i + 1])
                        h_b[j, : (s1 - s0)].copy_(_np_view_to_torch(stream.h_attn_in_mm[s0:s1], dtype, device))

                    if is_dsa:
                        out_b, hn_b = run_gated_dsa_attention(
                            h_b, sw, pre, cfg,
                            return_per_head_out=True,
                            dc_capture=dc_attn_by_split[sp_idx],
                            valid_lengths=lens_b,
                            stats_capture=stats_attn_by_split[sp_idx],
                        )
                    else:
                        out_b, hn_b = run_kda_attention(
                            h_b, sw, pre, cfg,
                            use_fla=use_fla,
                            return_per_head_out=True,
                            dc_capture=dc_attn_by_split[sp_idx],
                            valid_lengths=lens_b,
                            stats_capture=stats_attn_by_split[sp_idx],
                        )
                    assert hn_b is not None
                    nan_count_layer += _check_finite(f"L{l}.attn_out", out_b)

                    out_b_norms = out_b.float().norm(dim=-1).cpu().numpy()  # [B_sub, pad_t]
                    hn_b_np = hn_b.float().cpu().numpy()                    # [B_sub, pad_t, H]

                    for j, i in enumerate(sub_ids):
                        s0, s1 = int(offsets[i]), int(offsets[i + 1])
                        L_i = s1 - s0
                        stream.attn_out_mm[s0:s1] = _torch_to_np_raw(out_b[j, :L_i], dtype)

                        h_seq = hn_b_np[j, :L_i]  # [L_i, H]
                        h_fin = h_seq[-1]
                        h_mean = h_seq.mean(axis=0)
                        prompt_head_ans[i] = h_fin.astype(np.float16)
                        prompt_head_all[i] = h_mean.astype(np.float16)

                        ri, subi = ring_per_seq[i], sub_per_seq[i]
                        head_ring_all[ri, sp_idx] += h_seq.sum(axis=0)
                        head_ring_fin[ri, sp_idx] += h_fin
                        head_sub_all[subi, sp_idx] += h_seq.sum(axis=0)
                        head_sub_fin[subi, sp_idx] += h_fin
                        attn_energy_all[ri, sp_idx] += float(out_b_norms[j, :L_i].sum())
                        attn_energy_fin[ri, sp_idx] += float(out_b_norms[j, L_i - 1])

                    del h_b, out_b, hn_b

            # Normalize head sums -> exact means
            head_ring_all = (head_ring_all / np.maximum(rs_tok_counts[:, :, None], 1)).astype(np.float32)
            head_ring_fin = (head_ring_fin / np.maximum(rs_fin_counts[:, :, None], 1)).astype(np.float32)
            head_sub_all = (head_sub_all / np.maximum(ss_tok_counts[:, :, None], 1)).astype(np.float32)
            head_sub_fin = (head_sub_fin / np.maximum(ss_fin_counts[:, :, None], 1)).astype(np.float32)
            attn_energy_all = (attn_energy_all / np.maximum(rs_tok_counts, 1)).astype(np.float32)
            attn_energy_fin = (attn_energy_fin / np.maximum(rs_fin_counts, 1)).astype(np.float32)

            # Finalize resting-balance head_pre_mean [3, H, D] & overall [H, D] + full head_out_dc [H, 7168] fp16
            head_pre_mean_split = np.zeros((n_splits, n_heads, head_dim), dtype=np.float32)
            head_pre_sum_tot = torch.zeros((n_heads, head_dim), dtype=torch.float64, device=device)
            n_attn_tot = 0
            for sp_idx in range(n_splits):
                cnt = int(dc_attn_by_split[sp_idx].get("n_attn_tokens", 0))
                if cnt > 0:
                    s_t = dc_attn_by_split[sp_idx]["head_pre_sum"]
                    head_pre_mean_split[sp_idx] = (s_t / float(cnt)).float().cpu().numpy()
                    head_pre_sum_tot += s_t
                    n_attn_tot += cnt
            head_pre_mean_all = (head_pre_sum_tot / max(1, n_attn_tot)).float()  # [H, D] on GPU
            # Exact resting-balance per-head output DC vector `[H, 7168]` fp16!
            W_O_h = sw[f"{pre}.self_attn.o_proj.weight"].view(cfg.hidden_size, n_heads, head_dim).permute(1, 0, 2).float()
            head_out_dc_fp16 = torch.bmm(W_O_h, head_pre_mean_all.unsqueeze(-1)).squeeze(-1).half().cpu().numpy()  # [H, 7168]
            head_pre_mean_all_np = head_pre_mean_all.cpu().numpy().astype(np.float32)
            del W_O_h, head_pre_mean_all, head_pre_sum_tot

            # Finalize per-head attention mechanics stats (per split + overall)
            head_stats_payload: Dict[str, np.ndarray] = {}
            if is_dsa:
                for key_in, key_out, denom_k in (
                    ("dsa_pos0_sum", "dsa_pos0_mass", "n_stats_tokens"),
                    ("dsa_self_sum", "dsa_self_mass", "n_stats_tokens"),
                    ("dsa_prev_sum", "dsa_prev_mass", "n_prev_tokens"),
                    ("dsa_long_sum", "dsa_long_mass", "n_long_tokens"),
                    ("dsa_entropy_sum", "dsa_entropy", "n_stats_tokens"),
                    ("dsa_out_gate_sum", "out_gate_mean", "n_stats_tokens"),
                ):
                    arr_sp = np.zeros((n_splits + 1, n_heads), dtype=np.float32)
                    tot_v = np.zeros((n_heads,), dtype=np.float64)
                    tot_n = 0
                    for sp_idx in range(n_splits):
                        dn = int(stats_attn_by_split[sp_idx].get(denom_k, 0))
                        if dn > 0 and key_in in stats_attn_by_split[sp_idx]:
                            v = stats_attn_by_split[sp_idx][key_in].cpu().numpy()
                            arr_sp[sp_idx] = (v / float(dn)).astype(np.float32)
                            tot_v += v
                            tot_n += dn
                    arr_sp[n_splits] = (tot_v / max(1, tot_n)).astype(np.float32)
                    head_stats_payload[key_out] = arr_sp
            else:
                for key_in, key_out in (
                    ("kda_decay_sum", "kda_decay_mean"),
                    ("kda_beta_sum", "kda_beta_mean"),
                    ("kda_out_gate_sum", "out_gate_mean"),
                ):
                    arr_sp = np.zeros((n_splits + 1, n_heads), dtype=np.float32)
                    tot_v = np.zeros((n_heads,), dtype=np.float64)
                    tot_n = 0
                    for sp_idx in range(n_splits):
                        dn = int(stats_attn_by_split[sp_idx].get("n_stats_tokens", 0))
                        if dn > 0 and key_in in stats_attn_by_split[sp_idx]:
                            v = stats_attn_by_split[sp_idx][key_in].cpu().numpy()
                            arr_sp[sp_idx] = (v / float(dn)).astype(np.float32)
                            tot_v += v
                            tot_n += dn
                    arr_sp[n_splits] = (tot_v / max(1, tot_n)).astype(np.float32)
                    head_stats_payload[key_out] = arr_sp
                # Decay std
                dec_std = np.zeros((n_splits + 1, n_heads), dtype=np.float32)
                tot_sq = np.zeros((n_heads,), dtype=np.float64)
                tot_n = 0
                for sp_idx in range(n_splits):
                    dn = int(stats_attn_by_split[sp_idx].get("n_stats_tokens", 0))
                    if dn > 0 and "kda_decay_sq_sum" in stats_attn_by_split[sp_idx]:
                        sq = stats_attn_by_split[sp_idx]["kda_decay_sq_sum"].cpu().numpy()
                        mu = head_stats_payload["kda_decay_mean"][sp_idx].astype(np.float64)
                        dec_std[sp_idx] = np.sqrt(np.maximum(sq / float(dn) - mu * mu, 0.0)).astype(np.float32)
                        tot_sq += sq
                        tot_n += dn
                mu_all = head_stats_payload["kda_decay_mean"][n_splits].astype(np.float64)
                dec_std[n_splits] = np.sqrt(np.maximum(tot_sq / max(1, tot_n) - mu_all * mu_all, 0.0)).astype(np.float32)
                head_stats_payload["kda_decay_std"] = dec_std

            # ---- 3. Chunked AttnRes Read Before MLP/MoE ----
            t_s3 = time.time()
            mlp_res_probs_acc: Optional[np.ndarray] = None
            for s0 in range(0, total_valid_toks, attn_res_chunk):
                s1 = min(total_valid_toks, s0 + attn_res_chunk)
                attn_c = _np_view_to_torch(stream.attn_out_mm[s0:s1], dtype, device)
                if next_prefix_is_none:
                    prefix_c = attn_c
                else:
                    pre_c = _np_view_to_torch(stream.prefix_bufs[new_slot][s0:s1], dtype, device)
                    prefix_c = pre_c + attn_c
                    del pre_c
                bank_c = stream.read_bank_stack(s0, s1, next_nvb, device)
                rows = torch.cat([bank_c, prefix_c.unsqueeze(1)], dim=1)
                n_rows = rms_norm(rows, sw[f"{pre}.mlp_res_norm.weight"], eps=cfg.rms_norm_eps)
                scores = F.linear(n_rows.float(), sw[f"{pre}.mlp_res_proj.weight"].float()).squeeze(-1)
                probs = torch.softmax(scores, dim=-1)
                mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
                p_sum = probs.double().sum(dim=0).cpu().numpy()
                stream.prefix_bufs[new_slot][s0:s1] = _torch_to_np_raw(prefix_c, dtype)
                h_mlp_c = rms_norm(mixed, sw[f"{pre}.post_attention_layernorm.weight"], eps=cfg.rms_norm_eps)
                stream.h_mlp_in_mm[s0:s1] = _torch_to_np_raw(h_mlp_c, dtype)
                mlp_res_probs_acc = p_sum if mlp_res_probs_acc is None else (mlp_res_probs_acc + p_sum)
                del attn_c, prefix_c, bank_c, rows, n_rows, scores, probs, mixed, h_mlp_c

            mlp_res_probs_mean = (mlp_res_probs_acc / float(total_valid_toks)).tolist()
            final_prefix_is_none = False
            t_s4 = time.time()

            # Save compact stratified replay checkpoint on the 9 key probe layers!
            if l in REPLAY_LAYERS_9 and replay_tok_indices.size > 0:
                rp = replay_dir / f"layer_{l:03d}_inputs.pt"
                if not rp.exists():
                    h_a_sub = _np_view_to_torch(stream.h_attn_in_mm[replay_tok_indices], dtype, torch.device("cpu")).half()
                    h_m_sub = _np_view_to_torch(stream.h_mlp_in_mm[replay_tok_indices], dtype, torch.device("cpu")).half()
                    _atomic_torch_save({"layer": l, "h_attn_in": h_a_sub, "h_mlp_in": h_m_sub}, rp)
                    del h_a_sub, h_m_sub

            telem_payload: Dict[str, Any] = {
                "layer": l,
                "kind": "dsa" if is_dsa else "kda",
                "attn_res_probs_mean": attn_res_probs_mean,
                "mlp_res_probs_mean": mlp_res_probs_mean,
                "prompt_head_ans": prompt_head_ans,
                "prompt_head_all": prompt_head_all,
                "head_ring_all": head_ring_all,
                "head_ring_fin": head_ring_fin,
                "head_sub_all": head_sub_all,
                "head_sub_fin": head_sub_fin,
                "attn_energy_all": attn_energy_all,
                "attn_energy_fin": attn_energy_fin,
                "head_pre_mean_split": head_pre_mean_split,
                "head_pre_mean_all": head_pre_mean_all_np,
                "head_out_dc_fp16": head_out_dc_fp16,
                "head_stats": head_stats_payload,
            }

            # ---- 4. Dense MLP (L0) OR Chunked Shared + Single-Dequant LatentMoE (L1..92) ----
            if not cfg.is_moe_layer(l):
                # Layer 0 Dense MLP (33,792 switches) — chunked!
                d_inter = cfg.intermediate_size
                l0_sw_ring_all = np.zeros((n_rings, n_splits, d_inter), dtype=np.float64)
                l0_sw_ring_fin = np.zeros((n_rings, n_splits, d_inter), dtype=np.float64)
                l0_act_mean_sum = np.zeros((n_splits, d_inter), dtype=np.float64)
                mlp_e_all = np.zeros((n_rings, n_splits), dtype=np.float64)

                p_mlp = f"{pre}.mlp"
                w_gate = sw[f"{p_mlp}.gate_proj.weight"]
                w_up = sw[f"{p_mlp}.up_proj.weight"]
                w_dn = sw[f"{p_mlp}.down_proj.weight"]
                b_dn = sw.get(f"{p_mlp}.down_proj.bias")

                for s0 in range(0, total_valid_toks, shared_chunk):
                    s1 = min(total_valid_toks, s0 + shared_chunk)
                    h_c = _np_view_to_torch(stream.h_mlp_in_mm[s0:s1], dtype, device)
                    act_c = situ_and_mul(
                        F.linear(h_c, w_gate), F.linear(h_c, w_up),
                        cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
                    )
                    out_c = F.linear(act_c, w_dn)
                    if b_dn is not None:
                        out_c = (out_c.float() + b_dn.float()).to(out_c.dtype)
                    nan_count_layer += _check_finite(f"L0.mlp_out", out_c)
                    stream.pending_bufs[new_slot][s0:s1] = _torch_to_np_raw(out_c, dtype)

                    act_f = act_c.detach().float()
                    act_abs = act_f.abs()
                    out_norm = out_c.detach().float().norm(dim=-1).cpu().numpy()
                    r_sl = flat_ring[s0:s1]
                    sp_sl = flat_split[s0:s1]
                    fin_sl = flat_is_final[s0:s1]

                    for spi in range(n_splits):
                        m_sp = (sp_sl == spi)
                        if np.any(m_sp):
                            idx_t = torch.from_numpy(np.nonzero(m_sp)[0]).to(device)
                            l0_act_mean_sum[spi] += act_f.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                        for ri in range(n_rings):
                            m_rs = m_sp & (r_sl == ri)
                            if np.any(m_rs):
                                idx_t = torch.from_numpy(np.nonzero(m_rs)[0]).to(device)
                                l0_sw_ring_all[ri, spi] += act_abs.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                                mlp_e_all[ri, spi] += float(out_norm[m_rs].sum())
                                m_fin = m_rs & fin_sl
                                if np.any(m_fin):
                                    idx_f = torch.from_numpy(np.nonzero(m_fin)[0]).to(device)
                                    l0_sw_ring_fin[ri, spi] += act_abs.index_select(0, idx_f).double().sum(dim=0).cpu().numpy()
                    del h_c, act_c, out_c, act_f, act_abs

                telem_payload["l0_dense_ring_all"] = (l0_sw_ring_all / np.maximum(rs_tok_counts[:, :, None], 1)).astype(np.float16)
                telem_payload["l0_dense_ring_fin"] = (l0_sw_ring_fin / np.maximum(rs_fin_counts[:, :, None], 1)).astype(np.float16)
                telem_payload["l0_dense_act_mean_split"] = (l0_act_mean_sum / np.maximum(split_tok_counts[:, None], 1)).astype(np.float32)
                telem_payload["l0_dense_act_mean_all"] = (l0_act_mean_sum.sum(axis=0) / float(total_valid_toks)).astype(np.float32)
                telem_payload["mlp_energy_all"] = (mlp_e_all / np.maximum(rs_tok_counts, 1)).astype(np.float32)
            else:
                # LatentMoE Layer 1..92:
                # Pass A (chunked): Shared Experts + Router + Latent Down-Proj -> GPU z_flat [N_tok, 3584] bf16
                p_moe = f"{pre}.block_sparse_moe"
                sh_w_gate = sw[f"{p_moe}.shared_experts.gate_proj.weight"]
                sh_w_up = sw[f"{p_moe}.shared_experts.up_proj.weight"]
                sh_w_dn = sw[f"{p_moe}.shared_experts.down_proj.weight"]
                sh_b_dn = sw.get(f"{p_moe}.shared_experts.down_proj.bias")
                gate_w = sw[f"{p_moe}.gate.weight"]
                e_bias = sw[f"{p_moe}.gate.e_score_correction_bias"]
                w_down_lat = sw[f"{p_moe}.routed_expert_down_proj.weight"]
                w_norm_lat = sw[f"{p_moe}.routed_expert_norm.weight"]
                w_up_lat = sw[f"{p_moe}.routed_expert_up_proj.weight"]
                b_up_lat = sw.get(f"{p_moe}.routed_expert_up_proj.bias")

                d_sh = int(sh_w_gate.shape[0])  # 6144
                d_lat = int(w_down_lat.shape[0])  # 3584
                K_top = cfg.num_experts_per_token  # 16

                sh_ring_all = np.zeros((n_rings, n_splits, d_sh), dtype=np.float64)
                sh_ring_fin = np.zeros((n_rings, n_splits, d_sh), dtype=np.float64)
                sh_sub_all = np.zeros((n_sub, n_splits, d_sh), dtype=np.float64)
                sh_sub_fin = np.zeros((n_sub, n_splits, d_sh), dtype=np.float64)
                sh_act_mean_sum = np.zeros((n_splits, d_sh), dtype=np.float64)
                sh_out_norm_np = np.empty((total_valid_toks,), dtype=np.float32)

                topk_idx_np = np.empty((total_valid_toks, K_top), dtype=np.uint16)
                topk_w_np = np.empty((total_valid_toks, K_top), dtype=np.float32)
                z_flat = torch.empty((total_valid_toks, d_lat), dtype=dtype, device=device)

                for s0 in range(0, total_valid_toks, shared_chunk):
                    s1 = min(total_valid_toks, s0 + shared_chunk)
                    h_c = _np_view_to_torch(stream.h_mlp_in_mm[s0:s1], dtype, device)

                    sh_act = situ_and_mul(
                        F.linear(h_c, sh_w_gate), F.linear(h_c, sh_w_up),
                        cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
                    )
                    sh_out = F.linear(sh_act, sh_w_dn)
                    if sh_b_dn is not None:
                        sh_out = (sh_out.float() + sh_b_dn.float()).to(sh_out.dtype)
                    stream.shared_out_mm[s0:s1] = _torch_to_np_raw(sh_out, dtype)
                    sh_out_norm_np[s0:s1] = sh_out.detach().float().norm(dim=-1).cpu().numpy()

                    # Accumulate shared switch telemetry on GPU!
                    sh_f = sh_act.detach().float()
                    sh_abs = sh_f.abs()
                    r_sl = flat_ring[s0:s1]
                    sub_sl = flat_sub[s0:s1]
                    sp_sl = flat_split[s0:s1]
                    fin_sl = flat_is_final[s0:s1]

                    for spi in range(n_splits):
                        m_sp = (sp_sl == spi)
                        if not np.any(m_sp):
                            continue
                        idx_sp = torch.from_numpy(np.nonzero(m_sp)[0]).to(device)
                        sh_act_mean_sum[spi] += sh_f.index_select(0, idx_sp).double().sum(dim=0).cpu().numpy()
                        for ri in range(n_rings):
                            m_rs = m_sp & (r_sl == ri)
                            if np.any(m_rs):
                                idx_t = torch.from_numpy(np.nonzero(m_rs)[0]).to(device)
                                sh_ring_all[ri, spi] += sh_abs.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                                m_f = m_rs & fin_sl
                                if np.any(m_f):
                                    idx_f = torch.from_numpy(np.nonzero(m_f)[0]).to(device)
                                    sh_ring_fin[ri, spi] += sh_abs.index_select(0, idx_f).double().sum(dim=0).cpu().numpy()
                        # Vectorized per-subfamily accumulation for present subfamilies in chunk
                        for subi in np.unique(sub_sl[m_sp]):
                            m_ss = m_sp & (sub_sl == subi)
                            idx_t = torch.from_numpy(np.nonzero(m_ss)[0]).to(device)
                            sh_sub_all[subi, spi] += sh_abs.index_select(0, idx_t).double().sum(dim=0).cpu().numpy()
                            m_f = m_ss & fin_sl
                            if np.any(m_f):
                                idx_f = torch.from_numpy(np.nonzero(m_f)[0]).to(device)
                                sh_sub_fin[subi, spi] += sh_abs.index_select(0, idx_f).double().sum(dim=0).cpu().numpy()

                    # Exact Router + Latent Down-Proj
                    t_idx_c, t_w_c, _ = route_tokens(h_c, gate_w, e_bias, cfg)
                    topk_idx_np[s0:s1] = t_idx_c.cpu().numpy().astype(np.uint16)
                    topk_w_np[s0:s1] = t_w_c.cpu().numpy()
                    z_flat[s0:s1].copy_(F.linear(h_c, w_down_lat))
                    del h_c, sh_act, sh_out, sh_f, sh_abs, t_idx_c, t_w_c

                # Pass B: Single-Dequant Active Expert Dispatch Across ALL tokens!
                y_lat = torch.zeros((total_valid_toks, d_lat), dtype=torch.float32, device=device)
                slot_energy = torch.zeros((total_valid_toks * K_top,), dtype=torch.float32, device=device)

                flat_eids = torch.from_numpy(topk_idx_np.astype(np.int64)).to(device).reshape(-1)
                flat_w = torch.from_numpy(topk_w_np).to(device).reshape(-1)
                flat_tok = torch.arange(total_valid_toks, device=device, dtype=torch.long).repeat_interleave(K_top)
                order = torch.argsort(flat_eids, stable=True)
                sorted_eids = flat_eids.index_select(0, order)
                sorted_tok = flat_tok.index_select(0, order)
                sorted_w = flat_w.index_select(0, order)

                uniq_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
                uniq_list = uniq_eids.tolist()
                counts_list = counts.tolist()

                assert raw_shard_path is not None
                with safe_open(str(raw_shard_path), framework="pt", device="cpu") as st_h:
                    exp_loader = make_safetensors_expert_loader(st_h, l, device, dtype)
                    cur = 0
                    for eid, cnt in zip(uniq_list, counts_list):
                        tok_pos_all = sorted_tok[cur : cur + cnt]
                        w_e_all = sorted_w[cur : cur + cnt]
                        slot_pos_all = order[cur : cur + cnt]
                        cur += cnt
                        w1, w2, w3 = exp_loader(int(eid))
                        # Sub-chunk if a hub expert receives > expert_tok_chunk tokens (bounded VRAM!)
                        for c0 in range(0, cnt, expert_tok_chunk):
                            c1 = min(cnt, c0 + expert_tok_chunk)
                            tp = tok_pos_all[c0:c1]
                            we = w_e_all[c0:c1].unsqueeze(-1)
                            sp = slot_pos_all[c0:c1]
                            z_sub = z_flat.index_select(0, tp)
                            g_e = F.linear(z_sub, w1)
                            u_e = F.linear(z_sub, w3)
                            act_e = situ_and_mul(g_e, u_e, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
                            out_e = F.linear(act_e, w2).float()
                            weighted = out_e * we
                            y_lat.index_add_(0, tp, weighted)
                            slot_energy.index_copy_(0, sp, weighted.norm(dim=-1))
                        del w1, w2, w3

                del z_flat, flat_eids, flat_w, flat_tok, order, sorted_eids, sorted_tok, sorted_w
                topk_energy_np = slot_energy.view(total_valid_toks, K_top).cpu().numpy()  # [N_tok, 16] fp32
                del slot_energy

                # Immediately release & delete raw 16.2 GiB shard!
                if prefetcher is not None:
                    prefetcher.release_shard(l)

                # Pass C (chunked): Latent RMSNorm + Up-Proj + Add Shared -> pending_bufs[new_slot]
                routed_lat_mean_sum = np.zeros((n_splits, d_lat), dtype=np.float64)
                rt_out_norm_np = np.empty((total_valid_toks,), dtype=np.float32)
                cos_sr_np = np.empty((total_valid_toks,), dtype=np.float32)
                mlp_norm_np = np.empty((total_valid_toks,), dtype=np.float32)

                for s0 in range(0, total_valid_toks, shared_chunk):
                    s1 = min(total_valid_toks, s0 + shared_chunk)
                    yl_norm = rms_norm(y_lat[s0:s1].to(dtype), w_norm_lat, eps=cfg.rms_norm_eps)
                    sp_sl = flat_split[s0:s1]
                    yl_f = yl_norm.detach().float()
                    for spi in range(n_splits):
                        m_sp = (sp_sl == spi)
                        if np.any(m_sp):
                            idx_sp = torch.from_numpy(np.nonzero(m_sp)[0]).to(device)
                            routed_lat_mean_sum[spi] += yl_f.index_select(0, idx_sp).double().sum(dim=0).cpu().numpy()
                    rt_out = F.linear(yl_norm, w_up_lat)
                    if b_up_lat is not None:
                        rt_out = (rt_out.float() + b_up_lat.float()).to(rt_out.dtype)
                    sh_out = _np_view_to_torch(stream.shared_out_mm[s0:s1], dtype, device)
                    mlp_out = sh_out + rt_out
                    nan_count_layer += _check_finite(f"L{l}.mlp_out", mlp_out)
                    stream.pending_bufs[new_slot][s0:s1] = _torch_to_np_raw(mlp_out, dtype)

                    rt_f = rt_out.detach().float()
                    sh_f2 = sh_out.detach().float()
                    rt_out_norm_np[s0:s1] = rt_f.norm(dim=-1).cpu().numpy()
                    cos_sr_np[s0:s1] = F.cosine_similarity(sh_f2, rt_f, dim=-1).cpu().numpy()
                    mlp_norm_np[s0:s1] = mlp_out.detach().float().norm(dim=-1).cpu().numpy()
                    del yl_norm, yl_f, rt_out, sh_out, mlp_out, rt_f, sh_f2

                del y_lat

                # Aggregate exact per-ring & per-subfamily `[896]` expert weight, count, AND energy!
                E = cfg.num_experts
                cat_exp_w_all = np.zeros((n_rings, n_splits, E), dtype=np.float64)
                cat_exp_c_all = np.zeros((n_rings, n_splits, E), dtype=np.int32)
                cat_exp_e_all = np.zeros((n_rings, n_splits, E), dtype=np.float64)
                cat_exp_w_fin = np.zeros((n_rings, n_splits, E), dtype=np.float64)
                cat_exp_c_fin = np.zeros((n_rings, n_splits, E), dtype=np.int32)
                cat_exp_e_fin = np.zeros((n_rings, n_splits, E), dtype=np.float64)

                sub_exp_w_all = np.zeros((n_sub, n_splits, E), dtype=np.float64)
                sub_exp_w_fin = np.zeros((n_sub, n_splits, E), dtype=np.float64)
                sub_exp_e_all = np.zeros((n_sub, n_splits, E), dtype=np.float64)
                sub_exp_e_fin = np.zeros((n_sub, n_splits, E), dtype=np.float64)

                sh_energy_all = np.zeros((n_rings, n_splits), dtype=np.float32)
                rt_energy_all = np.zeros((n_rings, n_splits), dtype=np.float32)
                sh_energy_fin = np.zeros((n_rings, n_splits), dtype=np.float32)
                rt_energy_fin = np.zeros((n_rings, n_splits), dtype=np.float32)
                cos_sr_all = np.zeros((n_rings, n_splits), dtype=np.float32)
                cos_sr_fin = np.zeros((n_rings, n_splits), dtype=np.float32)
                mlp_energy_all = np.zeros((n_rings, n_splits), dtype=np.float32)

                for ri in range(n_rings):
                    for spi in range(n_splits):
                        m_all = (flat_ring == ri) & (flat_split == spi)
                        m_fin = m_all & flat_is_final
                        if np.any(m_all):
                            np.add.at(cat_exp_w_all[ri, spi], topk_idx_np[m_all].reshape(-1), topk_w_np[m_all].reshape(-1))
                            np.add.at(cat_exp_c_all[ri, spi], topk_idx_np[m_all].reshape(-1), 1)
                            np.add.at(cat_exp_e_all[ri, spi], topk_idx_np[m_all].reshape(-1), topk_energy_np[m_all].reshape(-1))
                            sh_energy_all[ri, spi] = float(sh_out_norm_np[m_all].mean())
                            rt_energy_all[ri, spi] = float(rt_out_norm_np[m_all].mean())
                            cos_sr_all[ri, spi] = float(cos_sr_np[m_all].mean())
                            mlp_energy_all[ri, spi] = float(mlp_norm_np[m_all].mean())
                        if np.any(m_fin):
                            np.add.at(cat_exp_w_fin[ri, spi], topk_idx_np[m_fin].reshape(-1), topk_w_np[m_fin].reshape(-1))
                            np.add.at(cat_exp_c_fin[ri, spi], topk_idx_np[m_fin].reshape(-1), 1)
                            np.add.at(cat_exp_e_fin[ri, spi], topk_idx_np[m_fin].reshape(-1), topk_energy_np[m_fin].reshape(-1))
                            sh_energy_fin[ri, spi] = float(sh_out_norm_np[m_fin].mean())
                            rt_energy_fin[ri, spi] = float(rt_out_norm_np[m_fin].mean())
                            cos_sr_fin[ri, spi] = float(cos_sr_np[m_fin].mean())

                for subi in range(n_sub):
                    for spi in range(n_splits):
                        m_all = (flat_sub == subi) & (flat_split == spi)
                        m_fin = m_all & flat_is_final
                        if np.any(m_all):
                            np.add.at(sub_exp_w_all[subi, spi], topk_idx_np[m_all].reshape(-1), topk_w_np[m_all].reshape(-1))
                            np.add.at(sub_exp_e_all[subi, spi], topk_idx_np[m_all].reshape(-1), topk_energy_np[m_all].reshape(-1))
                        if np.any(m_fin):
                            np.add.at(sub_exp_w_fin[subi, spi], topk_idx_np[m_fin].reshape(-1), topk_w_np[m_fin].reshape(-1))
                            np.add.at(sub_exp_e_fin[subi, spi], topk_idx_np[m_fin].reshape(-1), topk_energy_np[m_fin].reshape(-1))

                # Exact Per-Prompt Routing Ledger:
                #   1. Answer step: exact Top-16 IDs + weights + energy
                #   2. All prompt tokens: exact Top-32 mean-weight experts + firing counts
                prompt_ans_idx = topk_idx_np[final_tok_positions].astype(np.uint16)  # [N_seqs, 16]
                prompt_ans_w = topk_w_np[final_tok_positions].astype(np.float16)
                prompt_ans_e = topk_energy_np[final_tok_positions].astype(np.float16)

                K_all = 32
                prompt_all_idx = np.zeros((n_seqs, K_all), dtype=np.uint16)
                prompt_all_w = np.zeros((n_seqs, K_all), dtype=np.float16)
                prompt_all_cnt = np.zeros((n_seqs, K_all), dtype=np.uint16)
                buf_w = np.zeros((E,), dtype=np.float64)
                buf_c = np.zeros((E,), dtype=np.int32)
                for i in range(n_seqs):
                    s0, s1 = int(offsets[i]), int(offsets[i + 1])
                    L_i = float(s1 - s0)
                    buf_w.fill(0.0)
                    buf_c.fill(0)
                    e_slice = topk_idx_np[s0:s1].reshape(-1)
                    w_slice = topk_w_np[s0:s1].reshape(-1)
                    np.add.at(buf_w, e_slice, w_slice)
                    np.add.at(buf_c, e_slice, 1)
                    # Top-32 by mean weight across prompt tokens
                    top_p = np.argpartition(buf_w, -K_all)[-K_all:]
                    top_p = top_p[np.argsort(buf_w[top_p])[::-1]]
                    prompt_all_idx[i] = top_p.astype(np.uint16)
                    prompt_all_w[i] = (buf_w[top_p] / L_i).astype(np.float16)
                    prompt_all_cnt[i] = np.minimum(buf_c[top_p], 65535).astype(np.uint16)

                # Within-layer co-firing & Cross-layer transition graphs!
                graphs = _compute_top_neighbors_from_routing(
                    topk_idx_np, topk_w_np, prev_topk_idx, prev_topk_w,
                    flat_ring, flat_split, E, device, top_m=16, chunk=shared_chunk,
                )
                prev_topk_idx = topk_idx_np
                prev_topk_w = topk_w_np.astype(np.float16)

                # Save lightweight prev-layer routing cache for seamless --resume of transition graphs
                np.savez(str(prev_route_cache), layer=np.int32(l), topk_idx=prev_topk_idx, topk_w=prev_topk_w)

                telem_payload.update({
                    "n_unique_experts": len(uniq_list),
                    "prompt_ans_idx": prompt_ans_idx,
                    "prompt_ans_w": prompt_ans_w,
                    "prompt_ans_e": prompt_ans_e,
                    "prompt_all_idx": prompt_all_idx,
                    "prompt_all_w": prompt_all_w,
                    "prompt_all_cnt": prompt_all_cnt,
                    "cat_exp_w_all": cat_exp_w_all.astype(np.float32),
                    "cat_exp_c_all": cat_exp_c_all,
                    "cat_exp_e_all": cat_exp_e_all.astype(np.float32),
                    "cat_exp_w_fin": cat_exp_w_fin.astype(np.float32),
                    "cat_exp_c_fin": cat_exp_c_fin,
                    "cat_exp_e_fin": cat_exp_e_fin.astype(np.float32),
                    "sub_exp_w_all": sub_exp_w_all.astype(np.float32),
                    "sub_exp_w_fin": sub_exp_w_fin.astype(np.float32),
                    "sub_exp_e_all": sub_exp_e_all.astype(np.float32),
                    "sub_exp_e_fin": sub_exp_e_fin.astype(np.float32),
                    "cofire_idx": graphs["cofire_idx"],
                    "cofire_val": graphs["cofire_val"],
                    "shared_ring_all": (sh_ring_all / np.maximum(rs_tok_counts[:, :, None], 1)).astype(np.float16),
                    "shared_ring_fin": (sh_ring_fin / np.maximum(rs_fin_counts[:, :, None], 1)).astype(np.float16),
                    "shared_sub_all": (sh_sub_all / np.maximum(ss_tok_counts[:, :, None], 1)).astype(np.float16),
                    "shared_sub_fin": (sh_sub_fin / np.maximum(ss_fin_counts[:, :, None], 1)).astype(np.float16),
                    "shared_act_mean_split": (sh_act_mean_sum / np.maximum(split_tok_counts[:, None], 1)).astype(np.float32),
                    "shared_act_mean_all": (sh_act_mean_sum.sum(axis=0) / float(total_valid_toks)).astype(np.float32),
                    "routed_lat_mean_split": (routed_lat_mean_sum / np.maximum(split_tok_counts[:, None], 1)).astype(np.float32),
                    "routed_lat_mean_all": (routed_lat_mean_sum.sum(axis=0) / float(total_valid_toks)).astype(np.float32),
                    "sh_energy_all": sh_energy_all,
                    "rt_energy_all": rt_energy_all,
                    "sh_energy_fin": sh_energy_fin,
                    "rt_energy_fin": rt_energy_fin,
                    "cos_sr_all": cos_sr_all,
                    "cos_sr_fin": cos_sr_fin,
                    "mlp_energy_all": mlp_energy_all,
                })
                if "trans_idx" in graphs:
                    telem_payload["trans_idx"] = graphs["trans_idx"]
                    telem_payload["trans_val"] = graphs["trans_val"]

                del topk_energy_np, sh_out_norm_np, rt_out_norm_np, cos_sr_np, mlp_norm_np

            telem_payload["nan_count"] = int(nan_count_layer)

            # Atomic per-layer telemetry save FIRST, then commit (sync persistent /tmp/gpu_scratch every 6 layers & final layer!)
            tp = telem_dir / f"layer_{l:03d}_telem.pt"
            _atomic_torch_save(telem_payload, tp)
            do_sync = ((l + 1) % 6 == 0) or (l == n_layers_run - 1)
            stream.commit_layer(l, new_slot, next_nvb, final_prefix_is_none, sync_persistent=do_sync)

            del sw, telem_payload
            if device.type == "cuda":
                torch.cuda.empty_cache()

            dt_dl = t_dl_done - tl
            dt_res1 = t_s2 - t_s1
            dt_attn = t_s3 - t_s2
            dt_res2 = t_s4 - t_s3
            dt_mlp = time.time() - t_s4
            print(
                f"[master_atlas] L{l:02d}/{n_layers_run - 1} ({'dsa' if is_dsa else 'kda'}) "
                f"nans={nan_count_layer} dl={dt_dl:.1f}s res1={dt_res1:.1f}s attn={dt_attn:.1f}s "
                f"res2={dt_res2:.1f}s mlp={dt_mlp:.1f}s sync={int(do_sync)} elapsed={(time.time()-t0)/60.0:.1f}m",
                flush=True,
            )
    finally:
        if prefetcher is not None:
            prefetcher.close(cleanup_unreleased=True)

    # ---- 5. Final Readout & Untouched 2.78T Baseline Scorecard (all 1,800 prompts) ----
    baseline_summary: Dict[str, Any] = {}
    if n_layers_run == cfg.num_hidden_layers:
        print("[master_atlas] Computing untouched 2.78T final readout & baseline scorecard...", flush=True)
        out_res_norm = eh["language_model.model.output_attn_res_norm.weight"].to(device=device, dtype=dtype)
        out_res_proj = eh["language_model.model.output_attn_res_proj.weight"].to(device=device, dtype=dtype)
        final_norm = eh["language_model.model.norm.weight"].to(device=device, dtype=dtype)
        lm_head_w = eh["language_model.lm_head.weight"].to(device=device, dtype=dtype)

        h_final_all = torch.empty((n_seqs, cfg.hidden_size), dtype=torch.float16)
        per_prompt_records: List[Dict[str, Any]] = []
        top16_ids_arr = np.zeros((n_seqs, 16), dtype=np.int32)
        top16_logp_arr = np.zeros((n_seqs, 16), dtype=np.float16)

        cur_slot = stream.slot
        cur_nvb = stream.nvb
        cur_pre_none = stream.prefix_is_none

        bs_fin = 64
        for b0 in range(0, n_seqs, bs_fin):
            b1 = min(n_seqs, b0 + bs_fin)
            pos_b = final_tok_positions[b0:b1]
            pend_b = _np_view_to_torch(stream.pending_bufs[cur_slot][pos_b], dtype, device)
            if cur_pre_none:
                prefix_b = pend_b
            else:
                pre_b = _np_view_to_torch(stream.prefix_bufs[cur_slot][pos_b], dtype, device)
                prefix_b = pre_b + pend_b
            bank_b = stream.read_bank_stack_indices(pos_b, cur_nvb, device)
            rows = torch.cat([bank_b, prefix_b.unsqueeze(1)], dim=1)
            n_rows = rms_norm(rows, out_res_norm, eps=cfg.rms_norm_eps)
            scores = F.linear(n_rows.float(), out_res_proj.float()).squeeze(-1)
            probs = torch.softmax(scores, dim=-1)
            mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
            h_fin = rms_norm(mixed, final_norm, eps=cfg.rms_norm_eps)
            h_final_all[b0:b1].copy_(h_fin.half().cpu())

            logits = F.linear(h_fin, lm_head_w).float()  # [B, V]
            logp = F.log_softmax(logits, dim=-1)
            p_full = torch.exp(logp)
            ent_b = (-(p_full * logp).sum(dim=-1)).cpu().tolist()
            t16_v, t16_i = torch.topk(logp, k=16, dim=-1, sorted=True)
            t16_i_np = t16_i.cpu().numpy()
            t16_v_np = t16_v.cpu().numpy()
            top16_ids_arr[b0:b1] = t16_i_np
            top16_logp_arr[b0:b1] = t16_v_np.astype(np.float16)

            for j, i in enumerate(range(b0, b1)):
                top1_id = int(t16_i_np[j, 0])
                top1_str = tok.decode([top1_id])
                # Also find highest-prob non-whitespace token (cleanly handles Kimi's standalone ' ' quirk!)
                nonsp_id = top1_id
                nonsp_str = top1_str
                for k_c in range(16):
                    cand_s = tok.decode([int(t16_i_np[j, k_c])])
                    if cand_s.strip() != "":
                        nonsp_id = int(t16_i_np[j, k_c])
                        nonsp_str = cand_s
                        break

                exp_clean = suite[i]["answer"].strip().lower()
                p1_clean = top1_str.strip().lower()
                pns_clean = nonsp_str.strip().lower()
                hit_raw = bool(p1_clean != "" and (exp_clean.startswith(p1_clean) or p1_clean.startswith(exp_clean)))
                hit_nonsp = bool(pns_clean != "" and (exp_clean.startswith(pns_clean) or pns_clean.startswith(exp_clean)))

                tid_raw = ans_tok_raw_per_seq[i]
                tid_ls = ans_tok_lstrip_per_seq[i]
                lp_raw = float(logp[j, tid_raw].item()) if tid_raw >= 0 else float("nan")
                lp_ls = float(logp[j, tid_ls].item()) if tid_ls >= 0 else float("nan")
                best_tid = tid_raw
                best_lp = lp_raw
                if tid_ls >= 0 and (math.isnan(best_lp) or lp_ls > best_lp):
                    best_tid = tid_ls
                    best_lp = lp_ls

                # Exact logit margin: target_logit - best_other_logit
                if best_tid >= 0:
                    t_logit = float(logits[j, best_tid].item())
                    top2_v, top2_i = torch.topk(logits[j], k=2)
                    other_logit = float(top2_v[1].item()) if int(top2_i[0].item()) == best_tid else float(top2_v[0].item())
                    margin = t_logit - other_logit
                else:
                    margin = float("nan")

                per_prompt_records.append({
                    "id": suite[i]["id"],
                    "ring": suite[i]["ring"],
                    "subfamily": suite[i]["subfamily"],
                    "split": suite[i]["split"],
                    "expected": suite[i]["answer"].strip(),
                    "top1_id": top1_id,
                    "top1_str": top1_str,
                    "nonsp_id": nonsp_id,
                    "nonsp_str": nonsp_str,
                    "hit_raw": hit_raw,
                    "hit_nonsp": hit_nonsp,
                    "raw_target_logp": round(lp_raw, 5),
                    "best_target_logp": round(best_lp, 5),
                    "margin": round(margin, 5),
                    "entropy": round(float(ent_b[j]), 5),
                })

            del pend_b, prefix_b, bank_b, rows, n_rows, scores, probs, mixed, h_fin, logits, logp, p_full

        # Save h_final [1800, 7168] fp16 (`~24.6 MiB`) & top16 distributions
        _atomic_torch_save({"h_final": h_final_all, "top16_ids": top16_ids_arr, "top16_logp": top16_logp_arr}, out_path / "h_final_all_prompts.pt")
        _atomic_npz_save({"top16_ids": top16_ids_arr, "top16_logp": top16_logp_arr}, compact_dir / "baseline_top16_logits.npz")

        # Aggregate baseline scorecard by ring & split
        per_ring_split: Dict[str, Dict[str, Any]] = {}
        for rname in RINGS:
            per_ring_split[rname] = {}
            for sp_name in (*SPLITS, "all"):
                recs = [x for x in per_prompt_records if x["ring"] == rname and (sp_name == "all" or x["split"] == sp_name)]
                if not recs:
                    continue
                lps = [x["best_target_logp"] for x in recs if math.isfinite(x["best_target_logp"])]
                margs = [x["margin"] for x in recs if math.isfinite(x["margin"])]
                per_ring_split[rname][sp_name] = {
                    "n": len(recs),
                    "top1_raw_acc": round(sum(int(x["hit_raw"]) for x in recs) / len(recs), 4),
                    "top1_nonsp_acc": round(sum(int(x["hit_nonsp"]) for x in recs) / len(recs), 4),
                    "mean_target_logp": round(float(np.mean(lps)) if lps else 0.0, 4),
                    "mean_target_prob": round(float(np.mean([math.exp(v) for v in lps])) if lps else 0.0, 4),
                    "mean_margin": round(float(np.mean(margs)) if margs else 0.0, 4),
                }

        baseline_summary = {"per_ring_split": per_ring_split, "total_prompts": len(per_prompt_records)}
        _atomic_json_save(
            {"summary": baseline_summary, "prompts": per_prompt_records},
            compact_dir / "untouched_baseline_scorecard.json",
        )
        print("[master_atlas] Untouched 2.78T Baseline (all splits):", flush=True)
        for rname in RINGS:
            if "all" in per_ring_split[rname]:
                s = per_ring_split[rname]["all"]
                print(
                    f"  {rname:20s}: nonsp_acc={s['top1_nonsp_acc']*100:5.1f}% "
                    f"raw_acc={s['top1_raw_acc']*100:5.1f}% prob={s['mean_target_prob']*100:5.1f}% "
                    f"logp={s['mean_target_logp']:.3f} margin={s['mean_margin']:+.2f}",
                    flush=True,
                )

    # Clean up node-local NVMe work dir after completion
    stream.cleanup_work()

    # ---- 6. Post-Run Verification Audit & <75 MiB Compact Packing ----
    summary = verify_and_pack_master_atlas(out_path, n_layers_run, n_seqs, n_sub, subfamily_names, baseline_summary)
    return summary


# =============================================================================
# 5. Automated Post-Run Verification Audit & <75 MiB Compact Shard Packer
# =============================================================================
def verify_and_pack_master_atlas(
    out_path: Path,
    n_layers_run: int,
    n_seqs: int,
    n_sub: int,
    subfamily_names: Sequence[str],
    baseline_summary: Dict[str, Any],
) -> Dict[str, Any]:
    cfg = KimiK31Config()
    telem_dir = out_path / "layer_telem"
    compact_dir = out_path / "compact_pull"
    compact_dir.mkdir(parents=True, exist_ok=True)

    n_rings = len(RINGS)
    n_splits = len(SPLITS)
    n_heads = cfg.num_attention_heads
    E = cfg.num_experts
    n_moe = max(0, n_layers_run - 1)
    d_sh = 6144
    d_lat = cfg.routed_expert_hidden_size

    # Allocate compact consolidated ledgers
    prompt_head_ans = np.zeros((n_seqs, n_layers_run, n_heads), dtype=np.float16)
    prompt_head_all = np.zeros((n_seqs, n_layers_run, n_heads), dtype=np.float16)
    head_ring_all = np.zeros((n_layers_run, n_rings, n_splits, n_heads), dtype=np.float32)
    head_ring_fin = np.zeros((n_layers_run, n_rings, n_splits, n_heads), dtype=np.float32)
    head_sub_all = np.zeros((n_layers_run, n_sub, n_splits, n_heads), dtype=np.float32)
    head_sub_fin = np.zeros((n_layers_run, n_sub, n_splits, n_heads), dtype=np.float32)
    head_pre_mean_all = np.zeros((n_layers_run, n_heads, 128), dtype=np.float32)
    head_pre_mean_split = np.zeros((n_layers_run, n_splits, n_heads, 128), dtype=np.float32)
    head_out_dc_full = np.zeros((n_layers_run, n_heads, cfg.hidden_size), dtype=np.float16)
    attn_energy_all = np.zeros((n_layers_run, n_rings, n_splits), dtype=np.float32)
    attn_energy_fin = np.zeros((n_layers_run, n_rings, n_splits), dtype=np.float32)

    dsa_pos0 = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    dsa_self = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    dsa_prev = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    dsa_long = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    dsa_ent = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    kda_dec = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    kda_dec_std = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    kda_beta = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)
    out_gate_m = np.full((n_layers_run, n_splits + 1, n_heads), np.nan, dtype=np.float32)

    prompt_ans_idx = np.zeros((n_seqs, n_moe, 16), dtype=np.uint16)
    prompt_ans_w = np.zeros((n_seqs, n_moe, 16), dtype=np.float16)
    prompt_ans_e = np.zeros((n_seqs, n_moe, 16), dtype=np.float16)
    prompt_all_idx = np.zeros((n_seqs, n_moe, 32), dtype=np.uint16)
    prompt_all_w = np.zeros((n_seqs, n_moe, 32), dtype=np.float16)
    prompt_all_cnt = np.zeros((n_seqs, n_moe, 32), dtype=np.uint16)

    cat_exp_w_all = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.float32)
    cat_exp_c_all = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.int32)
    cat_exp_e_all = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.float32)
    cat_exp_w_fin = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.float32)
    cat_exp_c_fin = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.int32)
    cat_exp_e_fin = np.zeros((n_moe, n_rings, n_splits, E), dtype=np.float32)
    sub_exp_w_all = np.zeros((n_moe, n_sub, n_splits, E), dtype=np.float32)
    sub_exp_w_fin = np.zeros((n_moe, n_sub, n_splits, E), dtype=np.float32)
    sub_exp_e_all = np.zeros((n_moe, n_sub, n_splits, E), dtype=np.float32)
    sub_exp_e_fin = np.zeros((n_moe, n_sub, n_splits, E), dtype=np.float32)

    cofire_idx = np.zeros((n_moe, 2, 2, E, 16), dtype=np.uint16)
    cofire_val = np.zeros((n_moe, 2, 2, E, 16), dtype=np.float16)
    trans_idx = np.zeros((max(0, n_moe - 1), 2, 2, E, 16), dtype=np.uint16)
    trans_val = np.zeros((max(0, n_moe - 1), 2, 2, E, 16), dtype=np.float16)

    shared_ring_all = np.zeros((n_moe, n_rings, n_splits, d_sh), dtype=np.float16)
    shared_ring_fin = np.zeros((n_moe, n_rings, n_splits, d_sh), dtype=np.float16)
    shared_act_mean_all = np.zeros((n_moe, d_sh), dtype=np.float32)
    shared_act_mean_split = np.zeros((n_moe, n_splits, d_sh), dtype=np.float32)
    routed_lat_mean_all = np.zeros((n_moe, d_lat), dtype=np.float32)
    routed_lat_mean_split = np.zeros((n_moe, n_splits, d_lat), dtype=np.float32)
    sh_energy_all = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)
    rt_energy_all = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)
    sh_energy_fin = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)
    rt_energy_fin = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)
    cos_sr_all = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)
    cos_sr_fin = np.zeros((n_moe, n_rings, n_splits), dtype=np.float32)

    l0_dense_ring_all: Optional[np.ndarray] = None
    l0_dense_ring_fin: Optional[np.ndarray] = None
    l0_dense_act_mean_all: Optional[np.ndarray] = None
    l0_dense_act_mean_split: Optional[np.ndarray] = None

    total_nans = 0
    for l in range(n_layers_run):
        t = torch.load(str(telem_dir / f"layer_{l:03d}_telem.pt"), map_location="cpu", weights_only=False)
        total_nans += int(t.get("nan_count", 0))
        prompt_head_ans[:, l, :] = t["prompt_head_ans"]
        prompt_head_all[:, l, :] = t["prompt_head_all"]
        head_ring_all[l] = t["head_ring_all"]
        head_ring_fin[l] = t["head_ring_fin"]
        head_sub_all[l] = t["head_sub_all"]
        head_sub_fin[l] = t["head_sub_fin"]
        head_pre_mean_all[l] = t["head_pre_mean_all"]
        head_pre_mean_split[l] = t["head_pre_mean_split"]
        head_out_dc_full[l] = t["head_out_dc_fp16"]
        attn_energy_all[l] = t["attn_energy_all"]
        attn_energy_fin[l] = t["attn_energy_fin"]

        hs = t["head_stats"]
        out_gate_m[l] = hs["out_gate_mean"]
        if t["kind"] == "dsa":
            dsa_pos0[l] = hs["dsa_pos0_mass"]
            dsa_self[l] = hs["dsa_self_mass"]
            dsa_prev[l] = hs["dsa_prev_mass"]
            dsa_long[l] = hs["dsa_long_mass"]
            dsa_ent[l] = hs["dsa_entropy"]
        else:
            kda_dec[l] = hs["kda_decay_mean"]
            kda_dec_std[l] = hs["kda_decay_std"]
            kda_beta[l] = hs["kda_beta_mean"]

        if l == 0:
            l0_dense_ring_all = t["l0_dense_ring_all"]
            l0_dense_ring_fin = t["l0_dense_ring_fin"]
            l0_dense_act_mean_all = t["l0_dense_act_mean_all"]
            l0_dense_act_mean_split = t["l0_dense_act_mean_split"]
        else:
            m = l - 1
            prompt_ans_idx[:, m, :] = t["prompt_ans_idx"]
            prompt_ans_w[:, m, :] = t["prompt_ans_w"]
            prompt_ans_e[:, m, :] = t["prompt_ans_e"]
            prompt_all_idx[:, m, :] = t["prompt_all_idx"]
            prompt_all_w[:, m, :] = t["prompt_all_w"]
            prompt_all_cnt[:, m, :] = t["prompt_all_cnt"]
            cat_exp_w_all[m] = t["cat_exp_w_all"]
            cat_exp_c_all[m] = t["cat_exp_c_all"]
            cat_exp_e_all[m] = t["cat_exp_e_all"]
            cat_exp_w_fin[m] = t["cat_exp_w_fin"]
            cat_exp_c_fin[m] = t["cat_exp_c_fin"]
            cat_exp_e_fin[m] = t["cat_exp_e_fin"]
            sub_exp_w_all[m] = t["sub_exp_w_all"]
            sub_exp_w_fin[m] = t["sub_exp_w_fin"]
            sub_exp_e_all[m] = t["sub_exp_e_all"]
            sub_exp_e_fin[m] = t["sub_exp_e_fin"]
            cofire_idx[m] = t["cofire_idx"]
            cofire_val[m] = t["cofire_val"]
            if m >= 1 and "trans_idx" in t:
                trans_idx[m - 1] = t["trans_idx"]
                trans_val[m - 1] = t["trans_val"]
            shared_ring_all[m] = t["shared_ring_all"]
            shared_ring_fin[m] = t["shared_ring_fin"]
            shared_act_mean_all[m] = t["shared_act_mean_all"]
            shared_act_mean_split[m] = t["shared_act_mean_split"]
            routed_lat_mean_all[m] = t["routed_lat_mean_all"]
            routed_lat_mean_split[m] = t["routed_lat_mean_split"]
            sh_energy_all[m] = t["sh_energy_all"]
            rt_energy_all[m] = t["rt_energy_all"]
            sh_energy_fin[m] = t["sh_energy_fin"]
            rt_energy_fin[m] = t["rt_energy_fin"]
            cos_sr_all[m] = t["cos_sr_all"]
            cos_sr_fin[m] = t["cos_sr_fin"]

    # Check NaNs across final consolidated arrays
    for nm, arr in (
        ("head_ring_all", head_ring_all),
        ("cat_exp_w_all", cat_exp_w_all),
        ("cat_exp_e_all", cat_exp_e_all),
        ("shared_ring_all", shared_ring_all),
        ("head_out_dc_full", head_out_dc_full),
    ):
        total_nans += _check_finite(nm, arr)

    # Save full [93, 96, 7168] fp16 resting-balance DC bias on /tmp/gpu_scratch (~122 MiB)
    _atomic_torch_save(
        {
            "head_out_dc_fp16": torch.from_numpy(head_out_dc_full),
            "head_pre_mean_all": torch.from_numpy(head_pre_mean_all),
            "shared_act_mean_all": torch.from_numpy(shared_act_mean_all),
            "routed_lat_mean_all": torch.from_numpy(routed_lat_mean_all),
            "l0_dense_act_mean_all": None if l0_dense_act_mean_all is None else torch.from_numpy(l0_dense_act_mean_all),
        },
        out_path / "resting_balance_dc_full.pt",
    )

    # ---- Pack Strictly < 75 MiB Compact Pull Shards! ----
    packed_files: Dict[str, float] = {}
    if n_moe > 0:
        packed_files["expert_prompts_ans.npz"] = _atomic_npz_save(
            {"prompt_ans_idx": prompt_ans_idx, "prompt_ans_w": prompt_ans_w, "prompt_ans_e": prompt_ans_e},
            compact_dir / "expert_prompts_ans.npz",
        )
        packed_files["expert_prompts_all.npz"] = _atomic_npz_save(
            {"prompt_all_idx": prompt_all_idx, "prompt_all_w": prompt_all_w, "prompt_all_cnt": prompt_all_cnt},
            compact_dir / "expert_prompts_all.npz",
        )
        packed_files["expert_cat_agg.npz"] = _atomic_npz_save(
            {
                "cat_exp_w_all": cat_exp_w_all,
                "cat_exp_c_all": cat_exp_c_all,
                "cat_exp_e_all": cat_exp_e_all,
                "cat_exp_w_fin": cat_exp_w_fin,
                "cat_exp_c_fin": cat_exp_c_fin,
                "cat_exp_e_fin": cat_exp_e_fin,
            },
            compact_dir / "expert_cat_agg.npz",
        )
        packed_files["expert_sub_w.npz"] = _atomic_npz_save(
            {
                "sub_exp_w_all": sub_exp_w_all.astype(np.float16),
                "sub_exp_w_fin": sub_exp_w_fin.astype(np.float16),
                "subfamily_names": np.array(list(subfamily_names)),
            },
            compact_dir / "expert_sub_w.npz",
        )
        packed_files["expert_sub_e.npz"] = _atomic_npz_save(
            {
                "sub_exp_e_all": sub_exp_e_all.astype(np.float16),
                "sub_exp_e_fin": sub_exp_e_fin.astype(np.float16),
                "subfamily_names": np.array(list(subfamily_names)),
            },
            compact_dir / "expert_sub_e.npz",
        )
        packed_files["expert_graphs.npz"] = _atomic_npz_save(
            {
                "cofire_idx": cofire_idx,
                "cofire_val": cofire_val,
                "trans_idx": trans_idx,
                "trans_val": trans_val,
            },
            compact_dir / "expert_graphs.npz",
        )
        packed_files["shared_switches_all.npz"] = _atomic_npz_save(
            {
                "shared_ring_all": shared_ring_all,
                "l0_dense_ring_all": l0_dense_ring_all if l0_dense_ring_all is not None else np.zeros((0,), dtype=np.float16),
                "sh_energy_all": sh_energy_all,
                "rt_energy_all": rt_energy_all,
                "cos_sr_all": cos_sr_all,
            },
            compact_dir / "shared_switches_all.npz",
        )
        packed_files["shared_switches_fin_and_dc.npz"] = _atomic_npz_save(
            {
                "shared_ring_fin": shared_ring_fin,
                "l0_dense_ring_fin": l0_dense_ring_fin if l0_dense_ring_fin is not None else np.zeros((0,), dtype=np.float16),
                "shared_act_mean_all": shared_act_mean_all,
                "shared_act_mean_split": shared_act_mean_split,
                "routed_lat_mean_all": routed_lat_mean_all,
                "routed_lat_mean_split": routed_lat_mean_split,
                "l0_dense_act_mean_all": l0_dense_act_mean_all if l0_dense_act_mean_all is not None else np.zeros((0,), dtype=np.float32),
                "l0_dense_act_mean_split": l0_dense_act_mean_split if l0_dense_act_mean_split is not None else np.zeros((0,), dtype=np.float32),
                "sh_energy_fin": sh_energy_fin,
                "rt_energy_fin": rt_energy_fin,
                "cos_sr_fin": cos_sr_fin,
            },
            compact_dir / "shared_switches_fin_and_dc.npz",
        )

    packed_files["head_prompts_ans.npz"] = _atomic_npz_save(
        {"prompt_head_ans": prompt_head_ans},
        compact_dir / "head_prompts_ans.npz",
    )
    packed_files["head_prompts_all_and_agg.npz"] = _atomic_npz_save(
        {
            "prompt_head_all": prompt_head_all,
            "head_ring_all": head_ring_all,
            "head_ring_fin": head_ring_fin,
            "head_sub_all": head_sub_all.astype(np.float16),
            "head_sub_fin": head_sub_fin.astype(np.float16),
            "attn_energy_all": attn_energy_all,
            "attn_energy_fin": attn_energy_fin,
        },
        compact_dir / "head_prompts_all_and_agg.npz",
    )
    packed_files["head_mechanics_and_dc.npz"] = _atomic_npz_save(
        {
            "head_pre_mean_all": head_pre_mean_all,
            "head_pre_mean_split": head_pre_mean_split,
            "dsa_pos0": dsa_pos0,
            "dsa_self": dsa_self,
            "dsa_prev": dsa_prev,
            "dsa_long": dsa_long,
            "dsa_ent": dsa_ent,
            "kda_dec": kda_dec,
            "kda_dec_std": kda_dec_std,
            "kda_beta": kda_beta,
            "out_gate_m": out_gate_m,
        },
        compact_dir / "head_mechanics_and_dc.npz",
    )

    # ---- Automated Split-Half Reliability Audit (Half A vs Half B across ALL 9 Rings!) ----
    split_half_reliability: Dict[str, Dict[str, Any]] = {"experts": {}, "heads": {}, "shared_switches": {}}
    for ri, rname in enumerate(RINGS):
        # Heads [L, 96]
        ha_h = head_ring_all[:, ri, 0, :].reshape(-1)
        hb_h = head_ring_all[:, ri, 1, :].reshape(-1)
        ha_hf = head_ring_fin[:, ri, 0, :].reshape(-1)
        hb_hf = head_ring_fin[:, ri, 1, :].reshape(-1)
        split_half_reliability["heads"][rname] = {
            "spearman_all_tokens": round(_spearman_corr(ha_h, hb_h), 4),
            "spearman_answer_step": round(_spearman_corr(ha_hf, hb_hf), 4),
        }
        if n_moe > 0:
            # Experts [n_moe, 896]
            ha_e = cat_exp_w_all[:, ri, 0, :].reshape(-1)
            hb_e = cat_exp_w_all[:, ri, 1, :].reshape(-1)
            ha_ef = cat_exp_w_fin[:, ri, 0, :].reshape(-1)
            hb_ef = cat_exp_w_fin[:, ri, 1, :].reshape(-1)
            # Top-10% specialist AUROC (Half A scores predicting Half B top-10% active experts!)
            thr_b = np.quantile(hb_e, 0.90)
            lab_b = (hb_e >= thr_b).astype(np.int32)
            auroc_ab = _auroc_binary(ha_e, lab_b)
            split_half_reliability["experts"][rname] = {
                "spearman_all_tokens": round(_spearman_corr(ha_e, hb_e), 4),
                "spearman_answer_step": round(_spearman_corr(ha_ef, hb_ef), 4),
                "top10_auroc_A_to_B": round(auroc_ab, 4),
            }
            # Shared switches [n_moe, 6144]
            ha_s = shared_ring_all[:, ri, 0, :].astype(np.float64).reshape(-1)
            hb_s = shared_ring_all[:, ri, 1, :].astype(np.float64).reshape(-1)
            ha_sf = shared_ring_fin[:, ri, 0, :].astype(np.float64).reshape(-1)
            hb_sf = shared_ring_fin[:, ri, 1, :].astype(np.float64).reshape(-1)
            split_half_reliability["shared_switches"][rname] = {
                "spearman_all_tokens": round(_spearman_corr(ha_s, hb_s), 4),
                "spearman_answer_step": round(_spearman_corr(ha_sf, hb_sf), 4),
            }

    # ---- Cross-Ring Separation Matrix (Half A vs Half B) on Experts ----
    cross_ring_corr_experts: Dict[str, Dict[str, float]] = {}
    if n_moe > 0:
        # Relative preference over mean across all 9 rings (Half A & Half B)
        rel_A = cat_exp_w_all[:, :, 0, :] / np.maximum(cat_exp_w_all[:, :, 0, :].sum(axis=-1, keepdims=True), 1e-12)
        rel_B = cat_exp_w_all[:, :, 1, :] / np.maximum(cat_exp_w_all[:, :, 1, :].sum(axis=-1, keepdims=True), 1e-12)
        rel_A = rel_A - rel_A.mean(axis=1, keepdims=True)
        rel_B = rel_B - rel_B.mean(axis=1, keepdims=True)
        for ri, r1 in enumerate(RINGS):
            cross_ring_corr_experts[r1] = {}
            for rj, r2 in enumerate(RINGS):
                cross_ring_corr_experts[r1][r2] = round(
                    _spearman_corr(rel_A[:, ri, :].reshape(-1), rel_B[:, rj, :].reshape(-1)), 4
                )

    # ---- Master Natural Reasoning Core Size Envelope (Discovery Half A -> Blind Eval on Half B!) ----
    # Each expert has 3 * 3584 * 3072 = 33,030,144 params (~33.03M -> 92 layers * 896 = 2,722.7B; spine = 57.0B)
    PARAMS_PER_EXPERT_B = (3 * 3584 * 3072) / 1e9
    SPINE_PARAMS_B = 57.0
    size_envelope: Dict[str, Any] = {}
    if n_moe > 0:
        combos = {
            "core_ring1_2": ["ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace"],
            "core_ring1_2_chat": ["ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace", "ring6_chat_longctx"],
            "core_ring1_2_multi_chat": ["ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace", "ring5_multilingual", "ring6_chat_longctx"],
            "all_9_rings": list(RINGS),
        }
        trivia_idx = RING_TO_IDX["ring4_encyclopedia"]
        craft_idx = RING_TO_IDX["ring3_coding_craft"]
        for cname, rlist in combos.items():
            r_idxs = [RING_TO_IDX[r] for r in rlist]
            size_envelope[cname] = {}
            for mode_name, tensor_w in (("answer_step", cat_exp_w_fin), ("all_tokens", cat_exp_w_all)):
                wA_target = tensor_w[:, r_idxs, 0, :].sum(axis=1)  # [n_moe, 896] Discovery Half A
                wB_target = tensor_w[:, r_idxs, 1, :].sum(axis=1)  # [n_moe, 896] Blind Half B
                wB_trivia = tensor_w[:, trivia_idx, 1, :]
                wB_craft = tensor_w[:, craft_idx, 1, :]
                size_envelope[cname][mode_name] = {}
                for frac in (0.80, 0.90, 0.95, 0.99, 1.00):
                    ks = []
                    b_cov_target, b_cov_trivia, b_cov_craft = [], [], []
                    for m in range(n_moe):
                        k = _topk_cover_count(wA_target[m], frac)
                        ks.append(k)
                        if k > 0:
                            order_a = np.argsort(wA_target[m])[::-1][:k]
                            b_cov_target.append(float(wB_target[m, order_a].sum() / max(wB_target[m].sum(), 1e-12)))
                            b_cov_trivia.append(float(wB_trivia[m, order_a].sum() / max(wB_trivia[m].sum(), 1e-12)))
                            b_cov_craft.append(float(wB_craft[m, order_a].sum() / max(wB_craft[m].sum(), 1e-12)))
                    ks_arr = np.array(ks, dtype=np.float64)
                    avg_k = float(ks_arr.mean())
                    tot_e = float(ks_arr.sum())
                    routed_b = tot_e * PARAMS_PER_EXPERT_B
                    tot_b = SPINE_PARAMS_B + routed_b
                    # Depth bands (Early L1..30 -> m=0..29; Mid L31..61 -> m=30..60; Late L62..92 -> m=61..91)
                    early_k = float(ks_arr[:30].mean()) if n_moe >= 1 else 0.0
                    mid_k = float(ks_arr[30:61].mean()) if n_moe > 30 else 0.0
                    late_k = float(ks_arr[61:].mean()) if n_moe > 61 else 0.0
                    size_envelope[cname][mode_name][f"cov_{int(round(frac*100))}"] = {
                        "avg_experts_per_layer": round(avg_k, 2),
                        "early_L1_30_avg_k": round(early_k, 2),
                        "mid_L31_61_avg_k": round(mid_k, 2),
                        "late_L62_92_avg_k": round(late_k, 2),
                        "routed_params_B": round(routed_b, 1),
                        "total_params_B": round(tot_b, 1),
                        "est_4bit_GiB": round(tot_b * 0.5, 1),
                        "blind_B_target_weight_retained": round(float(np.mean(b_cov_target)) if b_cov_target else 0.0, 4),
                        "blind_B_trivia_weight_retained": round(float(np.mean(b_cov_trivia)) if b_cov_trivia else 0.0, 4),
                        "blind_B_craft_weight_retained": round(float(np.mean(b_cov_craft)) if b_cov_craft else 0.0, 4),
                    }

    summary = {
        "status": "ok" if total_nans == 0 else "nan_warning",
        "layers_completed": n_layers_run,
        "prompts_completed": n_seqs,
        "num_rings": n_rings,
        "num_subfamilies": n_sub,
        "total_nans_infs": int(total_nans),
        "compact_shards_mib": packed_files,
        "max_shard_mib": round(max(packed_files.values()) if packed_files else 0.0, 3),
        "split_half_reliability": split_half_reliability,
        "cross_ring_corr_experts": cross_ring_corr_experts,
        "size_envelope": size_envelope,
        "baseline_summary": baseline_summary,
    }
    _atomic_json_save(summary, compact_dir / "master_probe_atlas_summary.json")
    print(
        f"[master_atlas] VERIFY & PACK DONE: layers={n_layers_run} nans={total_nans} "
        f"max_shard={summary['max_shard_mib']} MiB ({len(packed_files)} shards)",
        flush=True,
    )
    return summary


# =============================================================================
# 6. Local Zero-Network Smoke Parity Test (`0.0` Diff vs kimi_layer_engine.py!)
# =============================================================================
def run_local_smoke_parity() -> Dict[str, Any]:
    """Verify exact 0.0 parity of opt-in stats/energy hooks & double-buffered memmap stream."""
    set_exact_determinism()
    torch.manual_seed(0)
    cfg = KimiK31Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        intermediate_size=96,
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=32,
        kv_lora_rank=24,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=12,
        num_experts_per_token=4,
        moe_intermediate_size=24,
        routed_expert_hidden_size=32,
        dsa_layers_0idx=frozenset({3}),
    )
    dev = torch.device("cpu")
    dt = torch.float32
    B, T, H, D = 2, 10, cfg.num_attention_heads, cfg.head_dim

    # 1. KDA parity: stats_capture=None vs stats_capture={} & valid_lengths
    h_in = torch.randn(B, T, cfg.hidden_size, dtype=dt)
    p = "language_model.model.layers.0"
    kda_w = {
        f"{p}.self_attn.q_proj.weight": torch.randn(H * D, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.k_proj.weight": torch.randn(H * D, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.v_proj.weight": torch.randn(H * D, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.q_conv1d.weight": torch.randn(H * D, 1, 4) * 0.1,
        f"{p}.self_attn.k_conv1d.weight": torch.randn(H * D, 1, 4) * 0.1,
        f"{p}.self_attn.v_conv1d.weight": torch.randn(H * D, 1, 4) * 0.1,
        f"{p}.self_attn.b_proj.weight": torch.randn(H, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.f_a_proj.weight": torch.randn(16, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.f_b_proj.weight": torch.randn(H * D, 16) * 0.1,
        f"{p}.self_attn.A_log": torch.randn(D) * 0.1,
        f"{p}.self_attn.dt_bias": torch.randn(H * D) * 0.1,
        f"{p}.self_attn.g_proj.weight": torch.randn(H * D, cfg.hidden_size) * 0.1,
        f"{p}.self_attn.o_norm.weight": torch.ones(D),
        f"{p}.self_attn.o_proj.weight": torch.randn(cfg.hidden_size, H * D) * 0.1,
    }
    o0, hn0 = run_kda_attention(h_in, kda_w, p, cfg, use_fla=False, return_per_head_out=True)
    dc_kda: Dict[str, Any] = {}
    st_kda: Dict[str, Any] = {}
    o1, hn1 = run_kda_attention(
        h_in, kda_w, p, cfg, use_fla=False, return_per_head_out=True,
        dc_capture=dc_kda, valid_lengths=[7, 10], stats_capture=st_kda,
    )
    kda_diff = float((o0 - o1).abs().max().item())
    assert kda_diff == 0.0, f"KDA diff {kda_diff}"
    assert dc_kda["n_attn_tokens"] == 17 and st_kda["n_stats_tokens"] == 17

    # 2. Gated DSA parity: stats_capture=None vs stats_capture={} & valid_lengths
    p3 = "language_model.model.layers.3"
    dsa_w = {
        f"{p3}.self_attn.q_a_proj.weight": torch.randn(cfg.q_lora_rank, cfg.hidden_size) * 0.1,
        f"{p3}.self_attn.q_a_layernorm.weight": torch.ones(cfg.q_lora_rank),
        f"{p3}.self_attn.q_b_proj.weight": torch.randn(H * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank) * 0.1,
        f"{p3}.self_attn.kv_a_proj_with_mqa.weight": torch.randn(cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.hidden_size) * 0.1,
        f"{p3}.self_attn.kv_a_layernorm.weight": torch.ones(cfg.kv_lora_rank),
        f"{p3}.self_attn.kv_b_proj.weight": torch.randn(H * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank) * 0.1,
        f"{p3}.self_attn.g_proj.weight": torch.randn(H * cfg.v_head_dim, cfg.hidden_size) * 0.1,
        f"{p3}.self_attn.o_proj.weight": torch.randn(cfg.hidden_size, H * cfg.v_head_dim) * 0.1,
    }
    d0, _ = run_gated_dsa_attention(h_in, dsa_w, p3, cfg, return_per_head_out=True)
    dc_dsa: Dict[str, Any] = {}
    st_dsa: Dict[str, Any] = {}
    d1, _ = run_gated_dsa_attention(
        h_in, dsa_w, p3, cfg, return_per_head_out=True,
        dc_capture=dc_dsa, valid_lengths=[6, 10], stats_capture=st_dsa,
    )
    dsa_diff = float((d0 - d1).abs().max().item())
    assert dsa_diff == 0.0, f"DSA diff {dsa_diff}"
    assert dc_dsa["n_attn_tokens"] == 16 and st_dsa["n_stats_tokens"] == 16 and st_dsa["n_prev_tokens"] == 14

    # 3. LatentMoE topk_energy & exact parity
    p1 = "language_model.model.layers.1"
    moe_w = {
        f"{p1}.block_sparse_moe.shared_experts.gate_proj.weight": torch.randn(48, cfg.hidden_size) * 0.1,
        f"{p1}.block_sparse_moe.shared_experts.up_proj.weight": torch.randn(48, cfg.hidden_size) * 0.1,
        f"{p1}.block_sparse_moe.shared_experts.down_proj.weight": torch.randn(cfg.hidden_size, 48) * 0.1,
        f"{p1}.block_sparse_moe.gate.weight": torch.randn(cfg.num_experts, cfg.hidden_size) * 0.1,
        f"{p1}.block_sparse_moe.gate.e_score_correction_bias": torch.zeros(cfg.num_experts),
        f"{p1}.block_sparse_moe.routed_expert_down_proj.weight": torch.randn(cfg.routed_expert_hidden_size, cfg.hidden_size) * 0.1,
        f"{p1}.block_sparse_moe.routed_expert_norm.weight": torch.ones(cfg.routed_expert_hidden_size),
        f"{p1}.block_sparse_moe.routed_expert_up_proj.weight": torch.randn(cfg.hidden_size, cfg.routed_expert_hidden_size) * 0.1,
    }
    experts_bank = {
        e: (
            torch.randn(cfg.moe_intermediate_size, cfg.routed_expert_hidden_size) * 0.1,
            torch.randn(cfg.routed_expert_hidden_size, cfg.moe_intermediate_size) * 0.1,
            torch.randn(cfg.moe_intermediate_size, cfg.routed_expert_hidden_size) * 0.1,
        )
        for e in range(cfg.num_experts)
    }
    m0, _ = run_latent_moe(h_in, moe_w, lambda e: experts_bank[e], p1, cfg, record_telemetry=False)
    m1, mt = run_latent_moe(h_in, moe_w, lambda e: experts_bank[e], p1, cfg, record_telemetry=True)
    moe_diff = float((m0 - m1).abs().max().item())
    assert moe_diff == 0.0, f"MoE diff {moe_diff}"
    assert mt["topk_energy"].shape == (B * T, cfg.num_experts_per_token)
    assert bool(torch.isfinite(mt["topk_energy"]).all())

    # 4. Contiguous per-block memmap stream bit-exact bf16 roundtrip + persistent resume
    with tempfile.TemporaryDirectory(prefix="mpa_smoke_") as td:
        p_dir = Path(td) / "persist"
        w_dir = Path(td) / "work"
        mm = DoubleBufferedMemmapStream(
            p_dir, n_tok=32, max_blocks=2, hidden_size=64, dtype=torch.bfloat16,
            resume=False, work_dir_override=w_dir,
        )
        x_bf16 = torch.randn(32, 64, dtype=torch.bfloat16)
        b0_mm = mm.ensure_bank_slot(0)
        b0_mm[:] = _torch_to_np_raw(x_bf16, torch.bfloat16)
        mm.pending_bufs[0][:] = _torch_to_np_raw(x_bf16, torch.bfloat16)
        mm.commit_layer(0, 0, 1, True, sync_persistent=True)
        mm.cleanup_work()
        mm2 = DoubleBufferedMemmapStream(
            p_dir, n_tok=32, max_blocks=2, hidden_size=64, dtype=torch.bfloat16,
            resume=True, work_dir_override=Path(td) / "work2",
        )
        assert mm2.layer_done == 0 and mm2.nvb == 1
        x_back = _np_view_to_torch(mm2.pending_bufs[0][:], torch.bfloat16, torch.device("cpu"))
        b_back = mm2.read_bank_stack(0, 32, 1, torch.device("cpu")).squeeze(1)
        assert float((x_bf16 - x_back).abs().max().item()) == 0.0
        assert float((x_bf16 - b_back).abs().max().item()) == 0.0
        mm2.cleanup_work()

    # 5. Co-firing & transition graph smoke
    g = _compute_top_neighbors_from_routing(
        mt["topk_idx"].numpy().astype(np.uint16),
        mt["topk_w"].numpy().astype(np.float32),
        mt["topk_idx"].numpy().astype(np.uint16),
        mt["topk_w"].numpy().astype(np.float32),
        np.zeros(B * T, dtype=np.int32),
        np.zeros(B * T, dtype=np.int32),
        cfg.num_experts,
        dev,
        top_m=4,
    )
    assert g["cofire_idx"].shape == (2, 2, cfg.num_experts, 4)
    assert g["trans_idx"].shape == (2, 2, cfg.num_experts, 4)

    return {
        "status": "ok",
        "kda_diff": kda_diff,
        "dsa_diff": dsa_diff,
        "moe_diff": moe_diff,
        "bf16_memmap_roundtrip_diff": 0.0,
        "cofire_trans_ok": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run single-pass 93-layer Master Probe Atlas on Kimi K3.1 Pro")
    ap.add_argument("--smoke", action="store_true", help="Run fast zero-network local parity smoke check")
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/kimi_k31_lab/master_probe_atlas_v1")
    ap.add_argument("--max_layers", type=int, default=93)
    ap.add_argument("--no_fla", action="store_true")
    ap.add_argument("--dl_workers", type=int, default=8)
    ap.add_argument("--prefetch_ahead", type=int, default=1)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--pack_only", action="store_true", help="Re-run verification & compact packing from saved layer_telem")
    args = ap.parse_args()

    if args.smoke:
        res = run_local_smoke_parity()
        print(json.dumps(res, indent=2))
        return

    if args.pack_only:
        out_p = Path(args.out_dir)
        suite_info = json.loads((out_p / "compact_pull" / "master_probe_suite.json").read_text(encoding="utf-8"))
        base_p = out_p / "compact_pull" / "untouched_baseline_scorecard.json"
        base_sum = json.loads(base_p.read_text(encoding="utf-8")).get("summary", {}) if base_p.exists() else {}
        res = verify_and_pack_master_atlas(
            out_p, args.max_layers, len(suite_info["prompts"]),
            len(suite_info["subfamilies"]), suite_info["subfamilies"], base_sum,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "cross_ring_corr_experts"}, indent=2))
        return

    res = run_master_atlas(
        args.kimi_root,
        args.out_dir,
        max_layers=args.max_layers,
        use_fla=not args.no_fla,
        max_dl_workers=args.dl_workers,
        prefetch_ahead=args.prefetch_ahead,
        resume=not args.no_resume,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "cross_ring_corr_experts"}, indent=2))


if __name__ == "__main__":
    main()
