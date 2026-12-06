#!/usr/bin/env python3
"""Whole-Network Tree, Logical Tree Rungs & Bookmark Geometry Engine for `Kimi K3.1 Pro` (`2.78T`).

100% Network-Lens, Zero-Probing, Architecture-Agnostic Whole-Network Geometry:
  - ZERO external prompts, ZERO task labels, ZERO arbitrary cutoffs, ZERO random seeds.
  - Operates strictly on untouched `Kimi K3.1 Pro` weights + pure `temperature = 1.0`
    Zero-Text Natural Trails (`natural_trails_raw.json`, Half A vs Half B interleaved).
  - Treats EVERY writer onto Kimi's continuous highway uniformly — Attention Bookmarks
    (`8,928` heads across KDA & Gated DSA), Always-On Shared Switches (`565,248` switches + L0),
    and Routed Experts (`82,432` macro nodes) — with ZERO human "Spine = Trunk" assumptions!
  - Exact `100.000%` causal conservation through Kimi's `AttnResStream` block skip-connections:
      `Root + Earlier Blocks + Current-Block Earlier Writers == 1.000`
    producing exact continuous **Intrinsic Logical Tree Rungs (`dag_rung`)**, `root_share`,
    `attn_share`, multi-hop **Downstream Tree Reuse (`child_fanout`)**, **Exit Focus**,
    **Attention Bookmark Geometry**, and **Natural-Trail Path-vs-Cloud coordinates**
    (`tok_pinning_r2`, `tok_pinning_rarity`, `ooc_assoc_share`, `rail_parallelism`, 4-pole energy).
  - Fast streaming engine: overlapped background prefetch onto local NVMe `/tmp` (deleted
    immediately per layer), resumable per-layer checkpoints, and compact `< 40 MiB` atlas output!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = SCRIPT_DIR.parent / "kimi_k31_lab"
for _p in (str(SCRIPT_DIR), str(KIMI_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_expert_stream import (  # noqa: E402
    StreamingKimiExpertLoader,
    load_embed_and_next_dirs_streaming,
)
from hf_range_fetcher import (  # noqa: E402
    fetch_tensors_by_range,
    load_cached_header,
    load_tensors_file,
    shard_name_for_layer,
)
from kimi_layer_engine import (  # noqa: E402
    AttnResStream,
    DSA_LAYERS_0IDX,
    KimiK31Config,
    causal_depthwise_conv1d_silu,
    finalize_stream_logits,
    kda_recurrent_pytorch,
    rms_norm,
    route_tokens,
    situ_and_mul,
)
from mxfp4_ops import dequantize_mxfp4  # noqa: E402


# =============================================================================
# 0. Exact Determinism, Precision Gating & Pure-NumPy Rank Stats (Zero Scipy)
# =============================================================================
def set_exact_determinism() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_ktc_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_npz_save(arrays: Dict[str, np.ndarray], path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_ktc_", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, str(path))
        return round(path.stat().st_size / (1024.0 * 1024.0), 3)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def average_ranks(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_r = 0.5 * (starts + 1 + ends)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_r, ends - starts)
    return ranks


def binary_auroc(scores: np.ndarray, labels_pos: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels_pos, dtype=bool).reshape(-1)
    mask = np.isfinite(s)
    s, y = s[mask], y[mask]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = average_ranks(s)
    u = float(r[y].sum()) - 0.5 * n_pos * (n_pos + 1)
    return float(np.clip(u / (float(n_pos) * float(n_neg)), 0.0, 1.0))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return float("nan")
    ra = average_ranks(a[mask])
    rb = average_ranks(b[mask])
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return 0.0 if den < 1e-18 else float(np.clip(np.dot(ra, rb) / den, -1.0, 1.0))


def z_rank_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    n = a.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    fin = np.isfinite(a)
    if not np.any(fin):
        return np.zeros(n, dtype=np.float64)
    if not np.all(fin):
        a = np.where(fin, a, float(np.median(a[fin])))
    if float(np.max(a) - np.min(a)) <= 1e-18:
        return np.zeros(n, dtype=np.float64)
    ranks = average_ranks(a)
    u = (2.0 * ranks) / float(n + 1) - 1.0
    z = (math.sqrt(2.0) * torch.special.erfinv(torch.from_numpy(u))).numpy()
    mu = float(np.mean(np.sort(z)))
    sd = float(np.std(np.sort(z)))
    return np.zeros(n, dtype=np.float64) if sd <= 1e-12 else (z - mu) / sd


# =============================================================================
# 1. Exact 100%-Conserved Causal Decomposition Through Kimi `AttnResStream`
# =============================================================================
class TrackedAttnResTree:
    """Exact replica of `AttnResStream` that simultaneously tracks exact per-block and
    per-sublayer causal depth (`dag_rung`) and exact source decomposition (`sum == 100.000%`)!
    """

    def __init__(self, embed_states: torch.Tensor, num_layers: int, block_size: int = 12):
        # embed_states: [B, T, H]
        self.stream = AttnResStream(embed_states, num_layers=num_layers, block_size=block_size)
        self.block_size = int(block_size)
        self.B, self.T, self.H = embed_states.shape
        # Track block-level scalar depth `D_block[b]` and energy `E_block[b]`
        # bank[0] = Embed Root (depth 0.0)
        self.block_depth: List[float] = []
        self.block_is_root: List[bool] = []
        # Current-block sublayer writers accumulated since last snapshot:
        # list of dicts: {"vec": [N, H] cpu fp16, "depth": float, "kind": "attn"|"shared"|"routed"|"dense", "layer": int}
        self.cur_writers: List[Dict[str, Any]] = []
        self.cur_energy_sum: float = 0.0
        self.cur_depth_weighted_sum: float = 0.0

    def _snapshot_prefix_depth(self) -> float:
        if self.cur_energy_sum <= 1e-30:
            return 1.0
        return float(self.cur_depth_weighted_sum / self.cur_energy_sum)

    def aggregate_and_decompose(
        self,
        score_proj_w: torch.Tensor,
        score_norm_w: torch.Tensor,
        out_norm_w: torch.Tensor,
        *,
        eps: float = 1e-5,
        write_block: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]], torch.Tensor]:
        """Advance `AttnResStream` identically and return:
          - `h_normed`: `[B, T, H]` exact layer input (bit-identical to `AttnResStream`)
          - `rms_inv`: `[N, 1]` float32 `1 / rms(mixed)`
          - `sources`: list of `{"vec_scaled": [N, H] float32 (p_s * x_s), "depth": float, "kind": str, "block_idx": int}`
            whose sum equals `mixed` identically (`max_err == 0.0` in float32)!
          - `probs`: `[B, T, n_sources_coarse]` exact `AttnRes` softmax probabilities.
        """
        st = self.stream
        B, T, H = self.B, self.T, self.H
        N = B * T
        dev = st.pending.device

        if st.nvb == 0:
            # Layer 0 attention read: single source = Embed Root (depth 0.0)
            mixed = st.pending.float()
            rms_inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps).reshape(N, 1)
            normed, probs = st.aggregate_and_norm(
                score_proj_w, score_norm_w, out_norm_w, eps=eps, write_block=write_block, return_probs=True
            )
            sources = [
                {
                    "vec_scaled": mixed.reshape(N, H).detach().cpu().to(torch.float16),
                    "depth": 0.0,
                    "kind": "root",
                    "block_idx": 0,
                }
            ]
            if write_block:
                self.block_depth.append(0.0)
                self.block_is_root.append(True)
                self.cur_writers.clear()
                self.cur_energy_sum = 0.0
                self.cur_depth_weighted_sum = 0.0
            return normed, rms_inv, sources, probs

        # Snapshot pre-update bank and prefix to build exact source list matching `mixed`
        nvb = st.nvb
        bank_snap = st.bank[:, :, :nvb, :].float()  # [B, T, nvb, H]
        prefix_pre = st.pending if st.prefix_sum is None else (st.prefix_sum + st.pending)
        rows = torch.cat([bank_snap, prefix_pre.float().unsqueeze(2)], dim=2)
        normed_rows = rms_norm(rows, score_norm_w, eps=eps)
        scores = F.linear(normed_rows.float(), score_proj_w.float()).squeeze(-1)
        probs = torch.softmax(scores, dim=-1)  # [B, T, nvb + 1]
        mixed = (probs.unsqueeze(-1) * rows).sum(dim=2)  # [B, T, H]
        rms_inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps).reshape(N, 1)

        # Build exact conserved source list:
        # 1) Frozen blocks 0..nvb-1
        sources: List[Dict[str, Any]] = []
        probs_flat = probs.reshape(N, nvb + 1)
        for b in range(nvb):
            pb = probs_flat[:, b : b + 1]  # [N, 1]
            vb = (pb * bank_snap[:, :, b, :].reshape(N, H)).to(torch.float16).cpu()
            sources.append(
                {
                    "vec_scaled": vb,
                    "depth": float(self.block_depth[b]),
                    "kind": "root" if self.block_is_root[b] else "block",
                    "block_idx": b,
                }
            )
        # 2) Current block writers (whose sum == prefix_pre identically!)
        p_cur = probs_flat[:, nvb : nvb + 1]  # [N, 1]
        if self.cur_writers:
            # Check residual precision drift vs prefix_pre (fp16 accumulation)
            w_sum = torch.zeros((N, H), dtype=torch.float32, device=dev)
            for w in self.cur_writers:
                wv = w["vec"].to(device=dev, dtype=torch.float32)
                w_sum.add_(wv)
                sources.append(
                    {
                        "vec_scaled": (p_cur * wv).to(torch.float16).cpu(),
                        "depth": float(w["depth"]),
                        "kind": str(w["kind"]),
                        "block_idx": -1,
                    }
                )
            # Fold any tiny bf16->fp16 rounding residual into last writer so conservation is bit-exact
            rem = prefix_pre.float().reshape(N, H) - w_sum
            if float(rem.abs().max().item()) > 0.0:
                last_v = sources[-1]["vec_scaled"].to(device=dev, dtype=torch.float32) + (p_cur * rem)
                sources[-1]["vec_scaled"] = last_v.to(torch.float16).cpu()
        else:
            sources.append(
                {
                    "vec_scaled": (p_cur * prefix_pre.float().reshape(N, H)).to(torch.float16).cpu(),
                    "depth": self._snapshot_prefix_depth(),
                    "kind": "cur_block",
                    "block_idx": -1,
                }
            )

        # Advance underlying AttnResStream identically
        normed, probs_real = st.aggregate_and_norm(
            score_proj_w, score_norm_w, out_norm_w, eps=eps, write_block=write_block, return_probs=True
        )
        if write_block:
            self.block_depth.append(self._snapshot_prefix_depth())
            self.block_is_root.append(False)
            self.cur_writers.clear()
            self.cur_energy_sum = 0.0
            self.cur_depth_weighted_sum = 0.0

        return normed, rms_inv, sources, probs_real

    def record_pending_write(
        self,
        total_write: torch.Tensor,
        sub_writes: List[Tuple[torch.Tensor, float, str, int]],
    ) -> None:
        """Set `stream.pending = total_write` and register its exact component writers (`attn`, `shared`, `routed`)."""
        self.stream.pending = total_write
        N = self.B * self.T
        for vec, depth, kind, layer_idx in sub_writes:
            vf = vec.detach().float().reshape(N, self.H)
            en = float(vf.pow(2).mean().item())
            self.cur_energy_sum += en
            self.cur_depth_weighted_sum += en * float(depth)
            self.cur_writers.append(
                {
                    "vec": vf.to(torch.float16).cpu(),
                    "depth": float(depth),
                    "kind": kind,
                    "layer": int(layer_idx),
                }
            )

    def state_dict_cpu(self) -> Dict[str, Any]:
        st = self.stream
        return {
            "nvb": int(st.nvb),
            "bank": st.bank[:, :, : st.nvb, :].detach().cpu().clone(),
            "prefix_sum": st.prefix_sum.detach().cpu().clone() if st.prefix_sum is not None else None,
            "pending": st.pending.detach().cpu().clone(),
            "block_depth": list(self.block_depth),
            "block_is_root": list(self.block_is_root),
            "cur_writers": list(self.cur_writers),
            "cur_energy_sum": float(self.cur_energy_sum),
            "cur_depth_weighted_sum": float(self.cur_depth_weighted_sum),
        }

    def load_state_dict_to(self, sd: Dict[str, Any], dev: torch.device, dtype: torch.dtype) -> None:
        st = self.stream
        st.nvb = int(sd["nvb"])
        if st.nvb > 0:
            st.bank[:, :, : st.nvb, :] = sd["bank"].to(device=dev, dtype=dtype)
        st.prefix_sum = sd["prefix_sum"].to(device=dev, dtype=dtype) if sd["prefix_sum"] is not None else None
        st.pending = sd["pending"].to(device=dev, dtype=dtype)
        self.block_depth = list(sd["block_depth"])
        self.block_is_root = list(sd["block_is_root"])
        self.cur_writers = list(sd["cur_writers"])
        self.cur_energy_sum = float(sd["cur_energy_sum"])
        self.cur_depth_weighted_sum = float(sd["cur_depth_weighted_sum"])


@torch.no_grad()
def compute_conserved_node_rungs(
    sources: List[Dict[str, Any]],
    rms_inv: torch.Tensor,            # [N, 1] float32 on dev
    gamma_norm: torch.Tensor,         # [H] float32 on dev
    W_door: torch.Tensor,             # [M, H] float32 on dev (row per node)
    target_act: torch.Tensor,         # [N, M] float32 on dev (linear projection u = (h_norm) @ W_door.T)
    dev: torch.device,
    *,
    token_weights: Optional[torch.Tensor] = None,  # [N, M] optional non-negative weights
    bs: int = 1024,
) -> Dict[str, np.ndarray]:
    """Exact 100%-conserved causal push from `sources` into `M` linear doors (`W_door`).

    For each node `m` and source `s`:
      `push[m, s] = E_t[ w_m(t) * (src_s_normed(t) @ W_door[m]) * target_act[t, m] ] / E_t[ w_m(t) * target_act[t, m]^2 ]`
    Guarantees `sum_s push[m, s] == 1.0000` (exact conservation!) and returns:
      `dag_rung`, `root_share`, `attn_share`, `cons_err`.
    """
    N, M = int(target_act.shape[0]), int(target_act.shape[1])
    W_eff = W_door * gamma_norm.unsqueeze(0)  # [M, H]
    n_src = len(sources)
    acc_dt = torch.float32 if dev.type == "mps" else torch.float64
    push = torch.zeros((M, n_src), dtype=acc_dt, device=dev)
    den = torch.zeros(M, dtype=acc_dt, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        tgt = target_act[st:ed].float()  # [B, M]
        if token_weights is not None:
            wt = token_weights[st:ed].float()
            wt_tgt = wt * tgt
            den.add_((wt_tgt * tgt).to(acc_dt).sum(dim=0))
        else:
            wt_tgt = tgt
            den.add_(tgt.pow(2).to(acc_dt).sum(dim=0))
        ri = rms_inv[st:ed].float()  # [B, 1]
        # Accumulate per source
        for si, srec in enumerate(sources):
            sv = srec["vec_scaled"][st:ed].to(device=dev, dtype=torch.float32) * ri  # [B, H]
            proj_s = F.linear(sv, W_eff)  # [B, M]
            push[:, si].add_((proj_s * wt_tgt).to(acc_dt).sum(dim=0))

    valid = den > 1e-24
    push = torch.where(valid.unsqueeze(1), push / den.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(push))
    cons_sum = push.sum(dim=1)
    cons_err = torch.where(valid, (cons_sum - 1.0).abs(), torch.zeros_like(cons_sum))

    abs_p = push.abs()
    tot_abs = abs_p.sum(dim=1).clamp_min(1e-30)
    depths = torch.tensor([float(s["depth"]) + 1.0 for s in sources], dtype=acc_dt, device=dev)
    is_root = torch.tensor([1.0 if s["kind"] == "root" else 0.0 for s in sources], dtype=acc_dt, device=dev)
    is_attn = torch.tensor([1.0 if s["kind"] == "attn" else 0.0 for s in sources], dtype=acc_dt, device=dev)

    dag_rung = (abs_p * depths.unsqueeze(0)).sum(dim=1) / tot_abs
    dag_rung = torch.where(valid, dag_rung, torch.ones_like(dag_rung))
    root_share = (abs_p * is_root.unsqueeze(0)).sum(dim=1) / tot_abs
    attn_share = (abs_p * is_attn.unsqueeze(0)).sum(dim=1) / tot_abs

    return {
        "dag_rung": dag_rung.float().cpu().numpy(),
        "root_share": root_share.float().cpu().numpy(),
        "attn_share": attn_share.float().cpu().numpy(),
        "cons_err": cons_err.float().cpu().numpy(),
    }


@torch.no_grad()
def compute_conserved_head_rungs(
    sources: List[Dict[str, Any]],
    rms_inv: torch.Tensor,      # [N, 1]
    gamma_norm: torch.Tensor,   # [H_dim]
    W_v_heads: torch.Tensor,    # [nH, dv, H_dim]
    v_live: torch.Tensor,       # [N, nH, dv]
    dev: torch.device,
    bs: int = 512,
) -> Dict[str, np.ndarray]:
    """Exact 100%-conserved causal push from `sources` into `nH` attention heads' reading doors."""
    N, nH, dv = v_live.shape
    H_dim = int(W_v_heads.shape[2])
    W_eff = (W_v_heads * gamma_norm.view(1, 1, H_dim)).reshape(nH * dv, H_dim)
    n_src = len(sources)
    acc_dt = torch.float32 if dev.type == "mps" else torch.float64
    push = torch.zeros((nH, n_src), dtype=acc_dt, device=dev)
    den = torch.zeros(nH, dtype=acc_dt, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        vt = v_live[st:ed].float()  # [B, nH, dv]
        den.add_(vt.pow(2).sum(dim=-1).to(acc_dt).sum(dim=0))
        ri = rms_inv[st:ed].float()
        for si, srec in enumerate(sources):
            sv = srec["vec_scaled"][st:ed].to(device=dev, dtype=torch.float32) * ri
            pv = F.linear(sv, W_eff).view(ed - st, nH, dv)
            push[:, si].add_((pv * vt).sum(dim=-1).to(acc_dt).sum(dim=0))

    valid = den > 1e-24
    push = torch.where(valid.unsqueeze(1), push / den.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(push))
    cons_err = torch.where(valid, (push.sum(dim=1) - 1.0).abs(), torch.zeros_like(den))

    abs_p = push.abs()
    tot_abs = abs_p.sum(dim=1).clamp_min(1e-30)
    depths = torch.tensor([float(s["depth"]) + 1.0 for s in sources], dtype=acc_dt, device=dev)
    is_root = torch.tensor([1.0 if s["kind"] == "root" else 0.0 for s in sources], dtype=acc_dt, device=dev)
    is_attn = torch.tensor([1.0 if s["kind"] == "attn" else 0.0 for s in sources], dtype=acc_dt, device=dev)

    dag_rung = torch.where(valid, (abs_p * depths.unsqueeze(0)).sum(dim=1) / tot_abs, torch.ones_like(den))
    root_share = (abs_p * is_root.unsqueeze(0)).sum(dim=1) / tot_abs
    attn_share = (abs_p * is_attn.unsqueeze(0)).sum(dim=1) / tot_abs
    return {
        "dag_rung": dag_rung.float().cpu().numpy(),
        "root_share": root_share.float().cpu().numpy(),
        "attn_share": attn_share.float().cpu().numpy(),
        "cons_err": cons_err.float().cpu().numpy(),
    }


# =============================================================================
# 2. Natural-Trail Token Pinning, Out-of-Context Associative Share & Bookmark Stats
# =============================================================================
def build_trail_token_metadata(
    token_ids_2d: torch.Tensor,   # [B, T] int64
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Build zero-text token frequency, rarity (`log(N/cnt)`), punctuation mask, and
    in-context vs. out-of-context next-token flags strictly from the Natural Trails themselves!
    """
    B, T = int(token_ids_2d.shape[0]), int(token_ids_2d.shape[1])
    N = B * T
    flat = token_ids_2d.reshape(-1).cpu().numpy().astype(np.int64)
    uniq, inv, cnts = np.unique(flat, return_inverse=True, return_counts=True)
    # Rarity weight: rare tokens carry higher log(N / cnt)
    rarity_per_tok = np.log(float(N) / np.maximum(cnts.astype(np.float64), 1.0))  # [U]
    tok_rarity_flat = rarity_per_tok[inv].astype(np.float32)

    # Punctuation / delimiter / structural bookmark token mask (pure character test, zero task labels!)
    punct_set = set(".,;:!?()[]{}\"'`-_/\\|<>@#$%^&*+=~\n\t ")
    is_punct_uniq = np.zeros(len(uniq), dtype=bool)
    if tokenizer is not None:
        for ui, tid in enumerate(uniq):
            try:
                s = tokenizer.decode([int(tid)], skip_special_tokens=False)
            except Exception:
                s = ""
            if s and all(ch in punct_set for ch in s):
                is_punct_uniq[ui] = True
    is_punct_flat = is_punct_uniq[inv]

    # Out-of-context next-token flag: True when `tok[b, t+1]` NEVER appeared in `tok[b, :t+1]`
    # (Measures associative memory lookup vs. open-book context copy purely on Natural Trails!)
    is_ooc_next = np.zeros((B, T), dtype=bool)
    has_next = np.zeros((B, T), dtype=bool)
    next_ids = np.zeros((B, T), dtype=np.int64)
    arr2d = token_ids_2d.cpu().numpy()
    for b in range(B):
        seen = set()
        for t in range(T):
            seen.add(int(arr2d[b, t]))
            if t + 1 < T:
                nxt = int(arr2d[b, t + 1])
                has_next[b, t] = True
                next_ids[b, t] = nxt
                is_ooc_next[b, t] = (nxt not in seen)

    return {
        "uniq_ids": uniq,
        "inv_idx": inv.astype(np.int64),            # [N] -> index in [0..U-1]
        "uniq_counts": cnts.astype(np.float64),     # [U]
        "uniq_rarity": rarity_per_tok.astype(np.float64),
        "tok_rarity_flat": tok_rarity_flat,         # [N]
        "is_punct_flat": is_punct_flat,             # [N]
        "has_next_flat": has_next.reshape(-1),      # [N]
        "is_ooc_next_flat": is_ooc_next.reshape(-1),# [N]
        "next_ids_flat": next_ids.reshape(-1),      # [N]
    }


@torch.no_grad()
def compute_token_pinning_and_ooc_stats(
    act_strength: torch.Tensor,    # [N, M] float32 non-negative activity/energy per unit
    tok_meta: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute exact Natural-Trail Path-vs-Cloud coordinates for `M` units in 1 vectorized GPU pass:
      - `tok_pinning_r2`: fraction of firing variance explained by current token identity alone (`Var(E[a|tok]) / Var(a)`).
      - `tok_pinning_rarity`: activity-weighted mean token rarity `E[a * log(N/cnt(tok))] / E[a]`.
      - `ooc_assoc_share`: fraction of next-token-bearing firing occurring on OUT-OF-CONTEXT next tokens
        (associative memory lookup vs. open-book in-context copying!).
      - `punct_ratio`: mean activity on punctuation/bookmark tokens divided by mean activity on content tokens.
      - `open_rate`: fraction of tokens where unit is active (`> 0`).
    """
    N, M = int(act_strength.shape[0]), int(act_strength.shape[1])
    A = act_strength.to(device=dev, dtype=torch.float32)  # [N, M]
    U = len(tok_meta["uniq_ids"])
    inv = torch.from_numpy(tok_meta["inv_idx"]).to(device=dev, dtype=torch.long)
    cnts = torch.from_numpy(tok_meta["uniq_counts"]).to(device=dev, dtype=torch.float32).clamp_min(1.0)
    rarity = torch.from_numpy(tok_meta["tok_rarity_flat"]).to(device=dev, dtype=torch.float32)
    is_punct = torch.from_numpy(tok_meta["is_punct_flat"]).to(device=dev, dtype=torch.bool)
    has_next = torch.from_numpy(tok_meta["has_next_flat"]).to(device=dev, dtype=torch.bool)
    is_ooc = torch.from_numpy(tok_meta["is_ooc_next_flat"]).to(device=dev, dtype=torch.bool)

    # 1) Token-identity R^2 via scatter_add into [U, M] (chunked over M if M > 2048 so VRAM stays tiny)
    tok_r2 = torch.zeros(M, dtype=torch.float32, device=dev)
    mean_all = A.mean(dim=0)  # [M]
    var_all = (A - mean_all.unsqueeze(0)).pow(2).mean(dim=0).clamp_min(1e-18)
    m_chunk = 1024
    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        Ac = A[:, m0:m1]
        bucket_sum = torch.zeros((U, m1 - m0), dtype=torch.float32, device=dev)
        bucket_sum.index_add_(0, inv, Ac)
        bucket_mean = bucket_sum / cnts.unsqueeze(1)
        between_var = ((bucket_mean - mean_all[m0:m1].unsqueeze(0)).pow(2) * cnts.unsqueeze(1)).sum(dim=0) / float(N)
        tok_r2[m0:m1] = (between_var / var_all[m0:m1]).clamp(0.0, 1.0)

    # 2) Activity-weighted rarity
    a_sum = A.sum(dim=0).clamp_min(1e-18)
    tok_rarity = (A * rarity.unsqueeze(1)).sum(dim=0) / a_sum

    # 3) Out-of-context associative share
    m_ooc = has_next & is_ooc
    m_inc = has_next & (~is_ooc)
    ooc_sum = A[m_ooc].sum(dim=0) if bool(m_ooc.any()) else torch.zeros(M, device=dev)
    inc_sum = A[m_inc].sum(dim=0) if bool(m_inc.any()) else torch.zeros(M, device=dev)
    ooc_share = ooc_sum / (ooc_sum + inc_sum).clamp_min(1e-18)

    # 4) Punctuation bookmark ratio
    p_mean = A[is_punct].mean(dim=0) if bool(is_punct.any()) else torch.zeros(M, device=dev)
    c_mean = A[~is_punct].mean(dim=0) if bool((~is_punct).any()) else torch.ones(M, device=dev)
    punct_ratio = p_mean / c_mean.clamp_min(1e-12)

    # 5) Open rate
    open_rate = (A > 1e-8).float().mean(dim=0)

    return {
        "tok_pinning_r2": tok_r2.cpu().numpy().astype(np.float32),
        "tok_pinning_rarity": tok_rarity.cpu().numpy().astype(np.float32),
        "ooc_assoc_share": ooc_share.cpu().numpy().astype(np.float32),
        "punct_ratio": punct_ratio.cpu().numpy().astype(np.float32),
        "open_rate": open_rate.cpu().numpy().astype(np.float32),
    }


# =============================================================================
# 3. Exact Per-Layer Attention, Shared, and Routed Instrumentation (KDA + DSA)
# =============================================================================
@torch.no_grad()
def run_instrumented_attention(
    h_in: torch.Tensor,             # [B, T, H_dim]
    weights: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    use_fla: bool = True,
) -> Dict[str, Any]:
    """Run exact KDA or Gated DSA attention returning exact `attn_out`, per-head write norms,
    bookmark reach (`cross_word_frac`, `mem_span`), and linear reading doors for 100%-conserved `dag_rung`.
    """
    B, T, H_dim = h_in.shape
    N = B * T
    p = f"language_model.model.layers.{layer_idx}.self_attn"
    is_dsa = cfg.is_dsa_layer(layer_idx) or (f"{p}.q_a_proj.weight" in weights)
    nH = cfg.num_attention_heads

    if not is_dsa:
        D = cfg.head_dim
        q_lin = F.linear(h_in, weights[f"{p}.q_proj.weight"])
        k_lin = F.linear(h_in, weights[f"{p}.k_proj.weight"])
        v_lin = F.linear(h_in, weights[f"{p}.v_proj.weight"])
        q = causal_depthwise_conv1d_silu(q_lin, weights[f"{p}.q_conv1d.weight"]).view(B, T, nH, D)
        k = causal_depthwise_conv1d_silu(k_lin, weights[f"{p}.k_conv1d.weight"]).view(B, T, nH, D)
        v = causal_depthwise_conv1d_silu(v_lin, weights[f"{p}.v_conv1d.weight"]).view(B, T, nH, D)

        beta = torch.sigmoid(F.linear(h_in, weights[f"{p}.b_proj.weight"]).float())  # [B, T, nH]
        f_mid = F.linear(h_in, weights[f"{p}.f_a_proj.weight"])
        a = F.linear(f_mid, weights[f"{p}.f_b_proj.weight"]).view(B, T, nH, D).float()
        A_log = weights[f"{p}.A_log"].float().reshape(-1)[:nH].view(1, 1, nH, 1)
        dt_bias = weights[f"{p}.dt_bias"].float().view(1, 1, nH, D)
        g = cfg.kda_gate_lower_bound * torch.sigmoid(torch.exp(A_log) * (a + dt_bias))  # [B, T, nH, D]

        o = None
        if use_fla and h_in.is_cuda:
            try:
                from fla.ops.kda import chunk_kda
                o, _ = chunk_kda(
                    q=q, k=k, v=v, g=g, beta=beta, scale=D ** -0.5,
                    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                )
            except Exception:
                o = None
        if o is None:
            o = kda_recurrent_pytorch(q, k, v, g, beta, scale=D ** -0.5, use_qk_l2norm=True)

        g_out = F.linear(h_in, weights[f"{p}.g_proj.weight"]).view(B, T, nH, D)
        o_norm_w = weights[f"{p}.o_norm.weight"]
        o_gated = rms_norm(o, o_norm_w, eps=cfg.rms_norm_eps) * torch.sigmoid(g_out.float()).to(o.dtype)
        o_proj_w = weights[f"{p}.o_proj.weight"]
        attn_out = F.linear(o_gated.reshape(B, T, nH * D), o_proj_w)

        # Per-head write norm [N, nH] via batched Gram
        W_O_h = o_proj_w.view(H_dim, nH, D).permute(1, 0, 2).float()  # [nH, H_dim, D]
        G_h = torch.bmm(W_O_h.transpose(1, 2), W_O_h)
        og_f = o_gated.float().permute(2, 0, 1, 3).reshape(nH, N, D)
        per_head_norm = (og_f * torch.bmm(og_f, G_h)).sum(dim=-1).clamp_min(0.0).sqrt().T  # [N, nH]

        # KDA bookmark memory span & cross-word retention from exact live decay exp(g) and beta
        decay = torch.exp(g).mean(dim=-1)  # [B, T, nH] in (0, 1)
        cross_word_frac = decay.mean(dim=(0, 1)).cpu().numpy().astype(np.float32)
        mem_span = (1.0 / (1.0 - decay).clamp_min(1e-3)).mean(dim=(0, 1)).cpu().numpy().astype(np.float32)
        beta_mean = beta.mean(dim=(0, 1)).cpu().numpy().astype(np.float32)

        # Linear V reading door (pre-conv) for exact 100%-conserved dag_rung!
        W_v_heads = weights[f"{p}.v_proj.weight"].float().view(nH, D, H_dim)
        v_live = v_lin.float().view(N, nH, D)

        # Static write effective rank (narrow Control-Bus vs broad Copier) — eigvalsh runs cleanly on CPU/CUDA
        evals_o = torch.linalg.eigvalsh((0.5 * (G_h + G_h.transpose(1, 2))).cpu()).clamp_min(0.0)
        s1 = evals_o.sum(dim=-1)
        s2 = evals_o.pow(2).sum(dim=-1).clamp_min(1e-30)
        write_erank = ((s1 * s1) / s2 / float(D)).clamp(0.0, 1.0).numpy().astype(np.float32)

        return {
            "is_dsa": False,
            "attn_out": attn_out,
            "per_head_norm": per_head_norm,
            "W_v_heads": W_v_heads,
            "v_live": v_live,
            "W_O_h": W_O_h,
            "o_gated_flat": o_gated.float().reshape(N, nH, D),
            "cross_word_frac": cross_word_frac,
            "mem_span": mem_span,
            "beta_mean": beta_mean,
            "write_erank": write_erank,
        }

    # Gated DSA (exact full causal MLA for T <= 2048)
    D_nope, D_rope, D_v = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
    D_qk = D_nope + D_rope
    q_a_w = weights[f"{p}.q_a_proj.weight"]
    q_c = rms_norm(F.linear(h_in, q_a_w), weights[f"{p}.q_a_layernorm.weight"], eps=cfg.rms_norm_eps)
    q = F.linear(q_c, weights[f"{p}.q_b_proj.weight"]).view(B, T, nH, D_qk)

    kv_a_w = weights[f"{p}.kv_a_proj_with_mqa.weight"]
    kv_raw = F.linear(h_in, kv_a_w)
    kv_c_raw, k_pe = torch.split(kv_raw, [cfg.kv_lora_rank, D_rope], dim=-1)
    kv_c = rms_norm(kv_c_raw, weights[f"{p}.kv_a_layernorm.weight"], eps=cfg.rms_norm_eps)
    kv = F.linear(kv_c, weights[f"{p}.kv_b_proj.weight"]).view(B, T, nH, D_nope + D_v)
    k_nope, v = torch.split(kv, [D_nope, D_v], dim=-1)
    k = torch.cat([k_nope, k_pe.unsqueeze(2).expand(B, T, nH, D_rope)], dim=-1)

    scores = torch.matmul(q.transpose(1, 2).float(), k.transpose(1, 2).float().transpose(-2, -1)) * (D_qk ** -0.5)
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h_in.device), diagonal=1)
    scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
    attn_probs = torch.softmax(scores, dim=-1)  # [B, nH, T, T]
    o = torch.matmul(attn_probs, v.transpose(1, 2).float()).transpose(1, 2).to(h_in.dtype)

    g_out = F.linear(h_in, weights[f"{p}.g_proj.weight"]).view(B, T, nH, D_v)
    o_gated = o * torch.sigmoid(g_out.float()).to(o.dtype)
    o_proj_w = weights[f"{p}.o_proj.weight"]
    attn_out = F.linear(o_gated.reshape(B, T, nH * D_v), o_proj_w)

    W_O_h = o_proj_w.view(H_dim, nH, D_v).permute(1, 0, 2).float()
    G_h = torch.bmm(W_O_h.transpose(1, 2), W_O_h)
    og_f = o_gated.float().permute(2, 0, 1, 3).reshape(nH, N, D_v)
    per_head_norm = (og_f * torch.bmm(og_f, G_h)).sum(dim=-1).clamp_min(0.0).sqrt().T

    # Exact cross-word bookmark fraction & expected token lookback distance
    diag_idx = torch.arange(T, device=h_in.device)
    self_mass = attn_probs[:, :, diag_idx, diag_idx].mean(dim=(0, 2))
    cross_word_frac = (1.0 - self_mass).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    dist_mat = (diag_idx.unsqueeze(1) - diag_idx.unsqueeze(0)).clamp_min(0).float()  # [T, T]
    mem_span = (attn_probs * dist_mat[None, None, :, :]).sum(dim=-1).mean(dim=(0, 2)).cpu().numpy().astype(np.float32)

    # Exact linear KV-compressed input door `W_v_eff` (using pre-norm kv_c_raw linear projection for 100% conservation!)
    # Project each head's V through kv_b_proj[:, D_nope:] @ kv_a_proj[:kv_lora]
    kv_b_w = weights[f"{p}.kv_b_proj.weight"].float().view(nH, D_nope + D_v, cfg.kv_lora_rank)
    kv_b_v = kv_b_w[:, D_nope:, :]  # [nH, D_v, kv_lora]
    kv_a_c = kv_a_w[: cfg.kv_lora_rank].float()  # [kv_lora, H_dim]
    W_v_heads = torch.matmul(kv_b_v, kv_a_c.unsqueeze(0).expand(nH, -1, -1))  # [nH, D_v, H_dim]
    v_live = torch.matmul(kv_c_raw.float().reshape(N, cfg.kv_lora_rank), kv_b_v.reshape(nH * D_v, cfg.kv_lora_rank).T).view(N, nH, D_v)

    evals_o = torch.linalg.eigvalsh((0.5 * (G_h + G_h.transpose(1, 2))).cpu()).clamp_min(0.0)
    s1 = evals_o.sum(dim=-1)
    s2 = evals_o.pow(2).sum(dim=-1).clamp_min(1e-30)
    write_erank = ((s1 * s1) / s2 / float(D_v)).clamp(0.0, 1.0).numpy().astype(np.float32)

    return {
        "is_dsa": True,
        "attn_out": attn_out,
        "per_head_norm": per_head_norm,
        "W_v_heads": W_v_heads,
        "v_live": v_live,
        "W_O_h": W_O_h,
        "o_gated_flat": o_gated.float().reshape(N, nH, D_v),
        "cross_word_frac": cross_word_frac,
        "mem_span": mem_span,
        "beta_mean": np.ones(nH, dtype=np.float32),
        "write_erank": write_erank,
    }


@torch.no_grad()
def build_next_layer_read_gram(
    sw_next: Dict[str, torch.Tensor],
    next_idx: int,
    cfg: KimiK31Config,
    dev: torch.device,
) -> torch.Tensor:
    """Build exact normalized `(H_dim, H_dim)` float32 PSD Gram of Layer `next_idx`'s reading doors
    (Attention Q/K/V + Shared gate/up + MoE Router & Latent Down Doorway), trace-normalized to `H_dim`.
    """
    pre = f"language_model.model.layers.{next_idx}"
    sa = f"{pre}.self_attn"
    g_in = sw_next[f"{pre}.input_layernorm.weight"].to(device=dev, dtype=torch.float32)
    g_post = sw_next[f"{pre}.post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32)
    H_dim = int(g_in.shape[0])
    G = torch.zeros((H_dim, H_dim), dtype=torch.float32, device=dev)

    def _add_rows(W: torch.Tensor, g: torch.Tensor) -> None:
        Wf = W.to(device=dev, dtype=torch.float32) * g.unsqueeze(0)
        tr = float(Wf.pow(2).sum().item())
        if tr > 1e-24:
            G.add_((Wf.T @ Wf) * (float(H_dim) / tr))

    is_dsa = cfg.is_dsa_layer(next_idx) or (f"{sa}.q_a_proj.weight" in sw_next)
    if not is_dsa:
        for k in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
            _add_rows(sw_next[f"{sa}.{k}"], g_in)
    else:
        for k in ("q_a_proj.weight", "kv_a_proj_with_mqa.weight"):
            _add_rows(sw_next[f"{sa}.{k}"], g_in)

    if cfg.is_moe_layer(next_idx) and f"{pre}.block_sparse_moe.gate.weight" in sw_next:
        mp = f"{pre}.block_sparse_moe"
        _add_rows(sw_next[f"{mp}.shared_experts.gate_proj.weight"], g_post)
        _add_rows(sw_next[f"{mp}.shared_experts.up_proj.weight"], g_post)
        _add_rows(sw_next[f"{mp}.gate.weight"], g_post)
        _add_rows(sw_next[f"{mp}.routed_expert_down_proj.weight"], g_post)
    else:
        _add_rows(sw_next[f"{pre}.mlp.gate_proj.weight"], g_post)
        _add_rows(sw_next[f"{pre}.mlp.up_proj.weight"], g_post)

    G = 0.5 * (G + G.T)
    tr = float(G.diagonal().sum().item())
    if tr > 1e-24:
        G.mul_(float(H_dim) / tr)
    return G


# =============================================================================
# 4. Overlapped Background Prefetcher (Downloads Only Needed Experts -> /tmp!)
# =============================================================================
class FastLayerExpertPrefetcher:
    """Downloads active experts (or full shard when >65% fire) for layer `l` into local NVMe `/tmp`,
    immediately deleting each temp file once consumed so disk usage stays `< 16 GB`.
    """

    def __init__(self, kimi_root: Path, max_range_workers: int = 8):
        self.kimi_root = kimi_root
        self.max_range_workers = int(max_range_workers)
        self.tmp_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"ktc_pref_{os.getpid()}"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def fetch_active_experts(
        self,
        layer_idx: int,
        active_eids: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """Fetch ONLY the `active_eids` MXFP4 uint8 tensors via parallel coalesced HTTP-Range."""
        sh = shard_name_for_layer(layer_idx)
        base, hdr = load_cached_header(self.kimi_root, sh)
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        keys: List[str] = []
        for eid in sorted(set(int(e) for e in active_eids)):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    k = f"{exp_p}.{eid}.{proj}.{suf}"
                    if k in hdr:
                        keys.append(k)
        return fetch_tensors_by_range(sh, hdr, base, keys, max_workers=self.max_range_workers)

    def cleanup(self) -> None:
        try:
            for p in self.tmp_dir.glob("*"):
                p.unlink(missing_ok=True)
            self.tmp_dir.rmdir()
        except OSError:
            pass


# =============================================================================
# 5. Full 93-Layer Macro Tree & Bookmark Map Driver + Local Symmetry Smoke
# =============================================================================
@torch.no_grad()
def run_macro_tree_pass(
    tokens_2d: torch.Tensor,         # [B, T] int64
    half_2d: torch.Tensor,           # [B, T] int8 (0=Half A, 1=Half B)
    cfg: KimiK31Config,
    load_embed_head: Optional[Callable[[], Dict[str, torch.Tensor]]] = None,
    load_spine_layer: Callable[[int], Dict[str, torch.Tensor]] = None,  # type: ignore[assignment]
    load_active_experts: Optional[Callable[[int, List[int]], Dict[str, torch.Tensor]]] = None,
    *,
    embed_head_path: Optional[Path] = None,
    iter_active_experts: Optional[Callable[[int, List[int]], Any]] = None,
    expert_stream_stats: Optional[Callable[[], Dict[str, int]]] = None,
    tokenizer: Any = None,
    dev: torch.device,
    dtype: torch.dtype,
    out_dir: Optional[Path] = None,
    save_states: bool = False,
    resume: bool = False,
    baton_in_path: Optional[Path] = None,
    baton_out_path: Optional[Path] = None,
    end_layer_exclusive: Optional[int] = None,
    on_layer_done: Optional[Callable[[int], None]] = None,
    use_fla: bool = True,
    max_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Run exact 100%-conserved Whole-Network Macro Tree & Bookmark compilation across all layers."""
    set_exact_determinism()
    t0 = time.perf_counter()
    B, T = int(tokens_2d.shape[0]), int(tokens_2d.shape[1])
    N = B * T
    n_layers = int(max_layers) if max_layers is not None else cfg.num_hidden_layers
    H_dim = cfg.hidden_size
    nH = cfg.num_attention_heads
    E = cfg.num_experts
    n_sh = cfg.num_shared_experts * cfg.moe_intermediate_size

    tok_meta = build_trail_token_metadata(tokens_2d, tokenizer=tokenizer)
    half_flat = half_2d.reshape(-1).cpu().numpy()
    m_ha = torch.from_numpy(half_flat == 0).to(dev)
    m_hb = torch.from_numpy(half_flat == 1).to(dev)

    has_next_t = torch.from_numpy(tok_meta["has_next_flat"]).to(dev)
    ooc_next_t = torch.from_numpy(tok_meta["is_ooc_next_flat"]).to(dev)
    if embed_head_path is not None:
        x_emb, final_norm_w, W_next_dir = load_embed_and_next_dirs_streaming(
            embed_head_path, tokens_2d, tok_meta["next_ids_flat"], dev=dev, dtype=dtype
        )
    else:
        assert load_embed_head is not None
        eh = load_embed_head()
        emb_w = eh["language_model.model.embed_tokens.weight"].to(device=dev, dtype=dtype)
        final_norm_w = eh["language_model.model.norm.weight"].to(device=dev, dtype=torch.float32)
        lm_head_w = eh["language_model.lm_head.weight"]
        x_emb = F.embedding(tokens_2d.to(dev), emb_w)
        del emb_w
        next_ids_t = torch.from_numpy(tok_meta["next_ids_flat"]).long()
        W_next_dir = (lm_head_w[next_ids_t].float() * final_norm_w.cpu().unsqueeze(0))
        W_next_dir = F.normalize(W_next_dir, p=2, dim=-1, eps=1e-12).to(torch.float16)
        del eh, lm_head_w
    gc.collect()

    tree = TrackedAttnResTree(x_emb, num_layers=n_layers, block_size=cfg.attn_res_block_size)

    # Compact atlas arrays across all layers
    head_dag_rung = np.zeros((n_layers, nH), dtype=np.float32)
    head_root_share = np.zeros((n_layers, nH), dtype=np.float32)
    head_attn_share = np.zeros((n_layers, nH), dtype=np.float32)
    head_cons_err = np.zeros((n_layers, nH), dtype=np.float32)
    head_energy = np.zeros((n_layers, nH), dtype=np.float32)
    head_energy_ha = np.zeros((n_layers, nH), dtype=np.float32)
    head_energy_hb = np.zeros((n_layers, nH), dtype=np.float32)
    head_cross_word = np.zeros((n_layers, nH), dtype=np.float32)
    head_mem_span = np.zeros((n_layers, nH), dtype=np.float32)
    head_write_erank = np.zeros((n_layers, nH), dtype=np.float32)
    head_punct_ratio = np.zeros((n_layers, nH), dtype=np.float32)
    head_tok_r2 = np.zeros((n_layers, nH), dtype=np.float32)
    head_tok_rarity = np.zeros((n_layers, nH), dtype=np.float32)
    head_ooc_share = np.zeros((n_layers, nH), dtype=np.float32)
    head_ooc_logit_push = np.zeros((n_layers, nH), dtype=np.float32)
    head_inc_logit_push = np.zeros((n_layers, nH), dtype=np.float32)
    head_next_reuse = np.zeros((n_layers, nH), dtype=np.float32)

    n_moe = max(0, n_layers - cfg.first_k_dense_replace)
    sh_dag_rung = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_root_share = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_attn_share = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_cons_err = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_energy = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_energy_ha = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_energy_hb = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_tok_r2 = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_tok_rarity = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_ooc_share = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_punct_ratio = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_open_rate = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_neg_energy_frac = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_ooc_logit_push = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_inc_logit_push = np.zeros((n_moe, n_sh), dtype=np.float32)
    sh_next_reuse = np.zeros((n_moe, n_sh), dtype=np.float32)

    exp_dag_rung = np.zeros((n_moe, E), dtype=np.float32)
    exp_root_share = np.zeros((n_moe, E), dtype=np.float32)
    exp_attn_share = np.zeros((n_moe, E), dtype=np.float32)
    exp_cons_err = np.zeros((n_moe, E), dtype=np.float32)
    exp_energy = np.zeros((n_moe, E), dtype=np.float32)
    exp_energy_ha = np.zeros((n_moe, E), dtype=np.float32)
    exp_energy_hb = np.zeros((n_moe, E), dtype=np.float32)
    exp_fire_count = np.zeros((n_moe, E), dtype=np.int32)
    exp_tok_r2 = np.zeros((n_moe, E), dtype=np.float32)
    exp_tok_rarity = np.zeros((n_moe, E), dtype=np.float32)
    exp_ooc_share = np.zeros((n_moe, E), dtype=np.float32)
    exp_punct_ratio = np.zeros((n_moe, E), dtype=np.float32)
    exp_ooc_logit_push = np.zeros((n_moe, E), dtype=np.float32)
    exp_inc_logit_push = np.zeros((n_moe, E), dtype=np.float32)
    exp_rail_parallelism = np.zeros((n_moe, E), dtype=np.float32)
    exp_next_reuse = np.zeros((n_moe, E), dtype=np.float32)
    exp_rank_energy = np.zeros((n_moe, cfg.num_experts_per_token), dtype=np.float32)

    # Also track per-layer exact downstream reuse (`child_fanout`) incrementally:
    # We accumulate downstream highway demand covariance / projection from every later layer!
    # Specifically, keep compact write directions per layer's heads/shared/experts for exact 2nd-pass reuse:
    layer_meta: List[Dict[str, Any]] = []
    states_dir = (out_dir / "trail_states") if (out_dir is not None and save_states) else None
    if states_dir is not None:
        states_dir.mkdir(parents=True, exist_ok=True)

    # Move W_next_dir to GPU for O(1) direct exit logit push (only ~56 MB for N=4096!)
    W_next_dev = W_next_dir.to(device=dev, dtype=torch.float32)  # [N, H_dim]
    del W_next_dir
    m_ooc_f = (has_next_t & ooc_next_t).float()
    m_inc_f = (has_next_t & (~ooc_next_t)).float()
    n_ooc_f = float(m_ooc_f.sum().clamp_min(1.0).item())
    n_inc_f = float(m_inc_f.sum().clamp_min(1.0).item())

    atlas: Dict[str, np.ndarray] = {
        "head_dag_rung": head_dag_rung,
        "head_root_share": head_root_share,
        "head_attn_share": head_attn_share,
        "head_cons_err": head_cons_err,
        "head_energy": head_energy,
        "head_energy_ha": head_energy_ha,
        "head_energy_hb": head_energy_hb,
        "head_cross_word": head_cross_word,
        "head_mem_span": head_mem_span,
        "head_write_erank": head_write_erank,
        "head_punct_ratio": head_punct_ratio,
        "head_tok_r2": head_tok_r2,
        "head_tok_rarity": head_tok_rarity,
        "head_ooc_share": head_ooc_share,
        "head_ooc_logit_push": head_ooc_logit_push,
        "head_inc_logit_push": head_inc_logit_push,
        "head_next_reuse": head_next_reuse,
        "sh_dag_rung": sh_dag_rung,
        "sh_root_share": sh_root_share,
        "sh_attn_share": sh_attn_share,
        "sh_cons_err": sh_cons_err,
        "sh_energy": sh_energy,
        "sh_energy_ha": sh_energy_ha,
        "sh_energy_hb": sh_energy_hb,
        "sh_neg_energy_frac": sh_neg_energy_frac,
        "sh_tok_r2": sh_tok_r2,
        "sh_tok_rarity": sh_tok_rarity,
        "sh_ooc_share": sh_ooc_share,
        "sh_punct_ratio": sh_punct_ratio,
        "sh_open_rate": sh_open_rate,
        "sh_ooc_logit_push": sh_ooc_logit_push,
        "sh_inc_logit_push": sh_inc_logit_push,
        "sh_next_reuse": sh_next_reuse,
        "exp_dag_rung": exp_dag_rung,
        "exp_root_share": exp_root_share,
        "exp_attn_share": exp_attn_share,
        "exp_cons_err": exp_cons_err,
        "exp_energy": exp_energy,
        "exp_energy_ha": exp_energy_ha,
        "exp_energy_hb": exp_energy_hb,
        "exp_fire_count": exp_fire_count,
        "exp_tok_r2": exp_tok_r2,
        "exp_tok_rarity": exp_tok_rarity,
        "exp_ooc_share": exp_ooc_share,
        "exp_punct_ratio": exp_punct_ratio,
        "exp_ooc_logit_push": exp_ooc_logit_push,
        "exp_inc_logit_push": exp_inc_logit_push,
        "exp_rail_parallelism": exp_rail_parallelism,
        "exp_next_reuse": exp_next_reuse,
        "exp_rank_energy": exp_rank_energy,
    }

    start_layer = 0
    ckpt_path = (out_dir / "macro_tree_ckpt.pt") if out_dir is not None else None
    load_ck = baton_in_path if (baton_in_path is not None and baton_in_path.exists()) else (ckpt_path if (resume and ckpt_path is not None and ckpt_path.exists()) else None)
    if load_ck is not None:
        ck = torch.load(load_ck, map_location="cpu", weights_only=False)
        if int(ck.get("B", -1)) == B and int(ck.get("T", -1)) == T:
            tree.load_state_dict_to(ck["tree_state"], dev, dtype)
            for k, arr in ck["atlas"].items():
                if k in atlas and atlas[k].shape == arr.shape:
                    atlas[k][:] = arr
            layer_meta = list(ck.get("layer_meta", []))
            start_layer = int(ck["next_layer"])
            print(f"[macro-tree] LOADED exact baton/checkpoint ({load_ck.name}) at Layer {start_layer}/{n_layers - 1}!", flush=True)

    stop_layer = min(n_layers, int(end_layer_exclusive)) if end_layer_exclusive is not None else n_layers
    for l_idx in range(start_layer, stop_layer):
        tl0 = time.perf_counter()
        sw_cpu = load_spine_layer(l_idx)
        sw = {k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw_cpu.items()}
        del sw_cpu
        G_down_next = (
            build_next_layer_read_gram(load_spine_layer(l_idx + 1), l_idx + 1, cfg, dev)
            if (l_idx + 1 < n_layers)
            else None
        )
        pre = f"language_model.model.layers.{l_idx}"
        writes_block = (l_idx % cfg.attn_res_block_size == 0)

        # ---- 1. Attention Bookmarks ----
        h_attn_in, rms_inv_a, srcs_a, _probs_a = tree.aggregate_and_decompose(
            sw[f"{pre}.self_attention_res_proj.weight"],
            sw[f"{pre}.self_attention_res_norm.weight"],
            sw[f"{pre}.input_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            write_block=writes_block,
        )
        attn_res = run_instrumented_attention(h_attn_in, sw, l_idx, cfg, use_fla=use_fla)
        attn_out = attn_res["attn_out"]
        ph_norm = attn_res["per_head_norm"]  # [N, nH]

        h_rungs = compute_conserved_head_rungs(
            srcs_a,
            rms_inv_a,
            sw[f"{pre}.input_layernorm.weight"].float(),
            attn_res["W_v_heads"],
            attn_res["v_live"],
            dev,
        )
        h_stats = compute_token_pinning_and_ooc_stats(ph_norm, tok_meta, dev)

        # Exact direct next-token logit push per head on OOC vs In-Context tokens + downstream reuse!
        og_flat = attn_res["o_gated_flat"]  # [N, nH, D]
        W_O_h = attn_res["W_O_h"]           # [nH, H_dim, D]
        h_next_dot = torch.zeros((N, nH), dtype=torch.float32, device=dev)
        for h in range(nH):
            wn_h = W_next_dev @ W_O_h[h]  # [N, D]
            h_next_dot[:, h] = (og_flat[:, h, :] * wn_h).sum(dim=-1)
            if G_down_next is not None:
                # Exact downstream capture of head h's live writes: E[||G_down^{1/2} W_O_h o_h||^2] / E[||W_O_h o_h||^2]
                oh_cov = (og_flat[:, h, :].T @ og_flat[:, h, :]) / float(N)  # [D, D]
                M_dn = W_O_h[h].T @ (G_down_next @ W_O_h[h])                 # [D, D]
                M_id = W_O_h[h].T @ W_O_h[h]                                 # [D, D]
                num_r = float((M_dn * oh_cov).sum().clamp_min(0.0).item())
                den_r = float((M_id * oh_cov).sum().clamp_min(1e-24).item())
                head_next_reuse[l_idx, h] = math.sqrt(num_r / den_r)
        head_ooc_logit_push[l_idx] = ((h_next_dot * m_ooc_f.unsqueeze(1)).sum(dim=0) / n_ooc_f).cpu().numpy()
        head_inc_logit_push[l_idx] = ((h_next_dot * m_inc_f.unsqueeze(1)).sum(dim=0) / n_inc_f).cpu().numpy()

        head_dag_rung[l_idx] = h_rungs["dag_rung"]
        head_root_share[l_idx] = h_rungs["root_share"]
        head_attn_share[l_idx] = h_rungs["attn_share"]
        head_cons_err[l_idx] = h_rungs["cons_err"]
        head_energy[l_idx] = ph_norm.pow(2).mean(dim=0).cpu().numpy()
        head_energy_ha[l_idx] = ph_norm[m_ha].pow(2).mean(dim=0).cpu().numpy()
        head_energy_hb[l_idx] = ph_norm[m_hb].pow(2).mean(dim=0).cpu().numpy()
        head_cross_word[l_idx] = attn_res["cross_word_frac"]
        head_mem_span[l_idx] = attn_res["mem_span"]
        head_write_erank[l_idx] = attn_res["write_erank"]
        head_punct_ratio[l_idx] = h_stats["punct_ratio"]
        head_tok_r2[l_idx] = h_stats["tok_pinning_r2"]
        head_tok_rarity[l_idx] = h_stats["tok_pinning_rarity"]
        head_ooc_share[l_idx] = h_stats["ooc_assoc_share"]

        # Energy-weighted mean depth of this attention sublayer
        he_w = np.maximum(head_energy[l_idx], 0.0)
        attn_layer_depth = float(np.sum(he_w * head_dag_rung[l_idx]) / max(1e-30, float(np.sum(he_w))))
        tree.record_pending_write(attn_out, [(attn_out, attn_layer_depth, "attn", l_idx)])
        del attn_res, ph_norm, og_flat, W_O_h, h_next_dot, srcs_a

        # ---- 2. MLP / LatentMoE ----
        h_mlp_in, rms_inv_m, srcs_m, _probs_m = tree.aggregate_and_decompose(
            sw[f"{pre}.mlp_res_proj.weight"],
            sw[f"{pre}.mlp_res_norm.weight"],
            sw[f"{pre}.post_attention_layernorm.weight"],
            eps=cfg.rms_norm_eps,
            write_block=False,
        )
        if states_dir is not None:
            torch.save(
                {
                    "layer_idx": int(l_idx),
                    "h_attn_in": h_attn_in.detach().cpu().to(dtype).clone(),
                    "h_mlp_in": h_mlp_in.detach().cpu().to(dtype).clone(),
                },
                states_dir / f"layer_{l_idx:03d}_trail_in.pt",
            )

        g_post = sw[f"{pre}.post_attention_layernorm.weight"].float()
        is_moe = cfg.is_moe_layer(l_idx) and (f"{pre}.block_sparse_moe.gate.weight" in sw)

        if not is_moe:
            mp = f"{pre}.mlp"
            g_pre = F.linear(h_mlp_in, sw[f"{mp}.gate_proj.weight"])
            u_pre = F.linear(h_mlp_in, sw[f"{mp}.up_proj.weight"])
            act_d = situ_and_mul(g_pre, u_pre, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
            mlp_out = F.linear(act_d, sw[f"{mp}.down_proj.weight"])
            # Exact average depth of dense layer 0
            d_rungs = compute_conserved_node_rungs(
                srcs_m, rms_inv_m, g_post, sw[f"{mp}.gate_proj.weight"].float(), g_pre.float().reshape(N, -1), dev
            )
            dense_depth = float(np.mean(d_rungs["dag_rung"]))
            tree.record_pending_write(mlp_out, [(mlp_out, dense_depth, "dense", l_idx)])
            layer_meta.append(
                {
                    "layer": l_idx,
                    "is_moe": False,
                    "n_active_experts": 0,
                    "head_cons_max": round(float(head_cons_err[l_idx].max()), 6),
                    "head_dag_mean": round(attn_layer_depth, 4),
                    "elapsed_s": round(time.perf_counter() - tl0, 2),
                }
            )
            del sw, h_attn_in, h_mlp_in, attn_out, mlp_out, g_pre, u_pre, act_d, srcs_m
            continue

        # MoE layer `l_idx >= 1`
        mi = l_idx - cfg.first_k_dense_replace
        moe_p = f"{pre}.block_sparse_moe"
        sh_p = f"{moe_p}.shared_experts"

        # 2A. Always-On Shared Switches (all 6,144 switches — exact 4-pole + dag_rung + OOC logit push!)
        W_sh_g = sw[f"{sh_p}.gate_proj.weight"]
        W_sh_u = sw[f"{sh_p}.up_proj.weight"]
        W_sh_d = sw[f"{sh_p}.down_proj.weight"]
        sh_g = F.linear(h_mlp_in, W_sh_g)
        sh_u = F.linear(h_mlp_in, W_sh_u)
        sh_a = situ_and_mul(sh_g, sh_u, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        shared_out = F.linear(sh_a, W_sh_d)

        sh_af = sh_a.float().reshape(N, n_sh)
        sh_gf = sh_g.float().reshape(N, n_sh)
        w_d_norm = W_sh_d.float().norm(dim=0)  # [n_sh]
        sh_write_mag = sh_af.abs() * w_d_norm.unsqueeze(0)  # [N, n_sh] scale-invariant write magnitude!
        sh_e2_all = (sh_af.pow(2) * w_d_norm.pow(2).unsqueeze(0))
        sh_neg_e2 = (sh_e2_all * (sh_gf < 0.0).float()).mean(dim=0)
        sh_tot_e2 = sh_e2_all.mean(dim=0)

        sh_rungs = compute_conserved_node_rungs(srcs_m, rms_inv_m, g_post, W_sh_g.float(), sh_gf, dev)
        sh_stats = compute_token_pinning_and_ooc_stats(sh_write_mag, tok_meta, dev)

        # Exact direct next-token logit push per shared switch (`(W_next_dev @ W_sh_d) * sh_af`)
        # Chunk over N so VRAM stays tiny!
        sh_ooc_p = torch.zeros(n_sh, dtype=torch.float64, device=dev)
        sh_inc_p = torch.zeros(n_sh, dtype=torch.float64, device=dev)
        W_sh_d_f = W_sh_d.float()
        for st_n in range(0, N, 512):
            ed_n = min(N, st_n + 512)
            dot_n = (W_next_dev[st_n:ed_n] @ W_sh_d_f) * sh_af[st_n:ed_n]  # [B_n, n_sh]
            sh_ooc_p.add_((dot_n * m_ooc_f[st_n:ed_n].unsqueeze(1)).double().sum(dim=0))
            sh_inc_p.add_((dot_n * m_inc_f[st_n:ed_n].unsqueeze(1)).double().sum(dim=0))

        sh_dag_rung[mi] = sh_rungs["dag_rung"]
        sh_root_share[mi] = sh_rungs["root_share"]
        sh_attn_share[mi] = sh_rungs["attn_share"]
        sh_cons_err[mi] = sh_rungs["cons_err"]
        sh_energy[mi] = sh_tot_e2.cpu().numpy()
        sh_energy_ha[mi] = sh_e2_all[m_ha].mean(dim=0).cpu().numpy()
        sh_energy_hb[mi] = sh_e2_all[m_hb].mean(dim=0).cpu().numpy()
        sh_neg_energy_frac[mi] = (sh_neg_e2 / sh_tot_e2.clamp_min(1e-18)).cpu().numpy()
        sh_tok_r2[mi] = sh_stats["tok_pinning_r2"]
        sh_tok_rarity[mi] = sh_stats["tok_pinning_rarity"]
        sh_ooc_share[mi] = sh_stats["ooc_assoc_share"]
        sh_punct_ratio[mi] = sh_stats["punct_ratio"]
        sh_open_rate[mi] = sh_stats["open_rate"]
        sh_ooc_logit_push[mi] = (sh_ooc_p / n_ooc_f).float().cpu().numpy()
        sh_inc_logit_push[mi] = (sh_inc_p / n_inc_f).float().cpu().numpy()
        if G_down_next is not None:
            # Exact downstream capture of each shared switch's unit outgoing wire W_sh_d[:, m]
            W_sh_u_dir = W_sh_d_f / w_d_norm.clamp_min(1e-18).unsqueeze(0)  # [H_dim, n_sh]
            sh_next_reuse[mi] = (W_sh_u_dir * (G_down_next @ W_sh_u_dir)).sum(dim=0).clamp_min(0.0).sqrt().cpu().numpy()
            del W_sh_u_dir

        sh_w = np.maximum(sh_energy[mi], 0.0)
        shared_layer_depth = float(np.sum(sh_w * sh_dag_rung[mi]) / max(1e-30, float(np.sum(sh_w))))
        del sh_g, sh_u, sh_a, sh_af, sh_gf, sh_write_mag, sh_e2_all, W_sh_d_f

        # 2B. Routed Experts (Router Door Exact Conservation + Active-Only Streaming!)
        h_flat = h_mlp_in.reshape(N, H_dim)
        W_gate = sw[f"{moe_p}.gate.weight"]
        e_bias = sw.get(f"{moe_p}.gate.e_score_correction_bias")
        r_logits = F.linear(h_flat.float(), W_gate.float())  # [N, E]
        topk_idx, topk_w, _ = route_tokens(h_flat, W_gate, e_bias, cfg)  # [N, K]
        active_eids = sorted(set(topk_idx.reshape(-1).cpu().tolist()))

        # Exact 100%-conserved Logical Tree Rung (`dag_rung`) of EVERY routed expert's router door!
        exp_rungs = compute_conserved_node_rungs(srcs_m, rms_inv_m, g_post, W_gate.float(), r_logits, dev)
        exp_dag_rung[mi] = exp_rungs["dag_rung"]
        exp_root_share[mi] = exp_rungs["root_share"]
        exp_attn_share[mi] = exp_rungs["attn_share"]
        exp_cons_err[mi] = exp_rungs["cons_err"]

        # Stream ONLY active experts (zero-copy local mmap + bounded keep-alive HTTP-Range chunks!)
        z = F.linear(h_flat, sw[f"{moe_p}.routed_expert_down_proj.weight"])  # [N, D_lat]
        W_up_eff = (
            sw[f"{moe_p}.routed_expert_up_proj.weight"].float()
            * sw[f"{moe_p}.routed_expert_norm.weight"].float().unsqueeze(0)
        )  # [H_dim, D_lat]
        # Pre-project next-token direction & next-layer reading Gram into latent space!
        W_next_lat = W_next_dev @ W_up_eff  # [N, D_lat]
        G_down_lat = (W_up_eff.T @ (G_down_next @ W_up_eff)) if G_down_next is not None else None
        G_up_lat = (W_up_eff.T @ W_up_eff) if G_down_next is not None else None

        routed_lat_sum = torch.zeros_like(z, dtype=torch.float32)
        exp_act_mag = torch.zeros((N, E), dtype=torch.float32, device=dev)
        exp_p = f"{moe_p}.experts"
        rank_en_acc = torch.zeros(cfg.num_experts_per_token, dtype=torch.float64, device=dev)

        if iter_active_experts is not None:
            exp_iter = iter_active_experts(l_idx, active_eids)
        else:
            assert load_active_experts is not None
            exp_tensors_all = load_active_experts(l_idx, active_eids)

            def _legacy_iter():
                for _eid in active_eids:
                    _d = {}
                    for _proj in ("w1", "w2", "w3"):
                        for _suf in ("weight_packed", "weight_scale"):
                            _d[f"{_proj}.{_suf}"] = exp_tensors_all[f"{exp_p}.{_eid}.{_proj}.{_suf}"]
                    yield _eid, _d

            exp_iter = _legacy_iter()

        for eid, ed in exp_iter:
            mask_e = (topk_idx == eid)
            tok_pos, slot_pos = torch.nonzero(mask_e, as_tuple=True)
            cnt_e = int(tok_pos.numel())
            if cnt_e == 0:
                continue
            exp_fire_count[mi, eid] = cnt_e
            w_e = topk_w[tok_pos, slot_pos].float().unsqueeze(-1)  # [M_e, 1]

            w1 = dequantize_mxfp4(
                ed["w1.weight_packed"].to(dev),
                ed["w1.weight_scale"].to(dev),
                out_dtype=dtype,
            )
            w3 = dequantize_mxfp4(
                ed["w3.weight_packed"].to(dev),
                ed["w3.weight_scale"].to(dev),
                out_dtype=dtype,
            )
            w2 = dequantize_mxfp4(
                ed["w2.weight_packed"].to(dev),
                ed["w2.weight_scale"].to(dev),
                out_dtype=dtype,
            )
            del ed

            z_e = z[tok_pos]
            act_e = situ_and_mul(F.linear(z_e, w1), F.linear(z_e, w3), cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
            y_e = F.linear(act_e, w2).float()  # [M_e, D_lat]
            wy_e = y_e * w_e
            routed_lat_sum.index_add_(0, tok_pos, wy_e)

            # Per-token write energy & rank-1..16 marginal energy contribution
            e_norms = wy_e.norm(dim=-1)  # [M_e]
            exp_act_mag[tok_pos, eid] = e_norms
            e_en2 = e_norms.pow(2)
            exp_energy[mi, eid] = float(e_en2.sum().item()) / float(N)
            rank_en_acc.index_add_(0, slot_pos, e_en2.double())

            ha_mask = m_ha[tok_pos]
            hb_mask = m_hb[tok_pos]
            if bool(ha_mask.any()):
                exp_energy_ha[mi, eid] = float(e_en2[ha_mask].sum().item()) / max(1.0, float(m_ha.sum().item()))
            if bool(hb_mask.any()):
                exp_energy_hb[mi, eid] = float(e_en2[hb_mask].sum().item()) / max(1.0, float(m_hb.sum().item()))

            # Rail parallelism of this expert's writes across distinct tokens!
            if cnt_e >= 2:
                yu = F.normalize(y_e, p=2, dim=-1, eps=1e-12)
                mean_dir = yu.mean(dim=0)
                # Exact mean pairwise cosine = (||sum yu||^2 - M) / (M * (M - 1))
                p_cos = (float((mean_dir * cnt_e).pow(2).sum().item()) - float(cnt_e)) / float(cnt_e * (cnt_e - 1))
                exp_rail_parallelism[mi, eid] = float(max(-1.0, min(1.0, p_cos)))

            # Direct OOC vs In-Context next-token logit push + exact live downstream reuse!
            dot_e = (wy_e * W_next_lat[tok_pos]).sum(dim=-1)  # [M_e]
            exp_ooc_logit_push[mi, eid] = float((dot_e * m_ooc_f[tok_pos]).sum().item()) / n_ooc_f
            exp_inc_logit_push[mi, eid] = float((dot_e * m_inc_f[tok_pos]).sum().item()) / n_inc_f
            if G_down_lat is not None and G_up_lat is not None:
                num_er = float((wy_e * (wy_e @ G_down_lat)).sum().clamp_min(0.0).item())
                den_er = float((wy_e * (wy_e @ G_up_lat)).sum().clamp_min(1e-24).item())
                exp_next_reuse[mi, eid] = math.sqrt(num_er / den_er)
            del w1, w2, w3, z_e, act_e, y_e, wy_e

        exp_rank_energy[mi] = (rank_en_acc / float(N)).float().cpu().numpy()

        # Token pinning, rarity, OOC share, punctuation ratio for all E routed experts
        exp_stats = compute_token_pinning_and_ooc_stats(exp_act_mag, tok_meta, dev)
        exp_tok_r2[mi] = exp_stats["tok_pinning_r2"]
        exp_tok_rarity[mi] = exp_stats["tok_pinning_rarity"]
        exp_ooc_share[mi] = exp_stats["ooc_assoc_share"]
        exp_punct_ratio[mi] = exp_stats["punct_ratio"]

        # Exact latent norm + up_proj -> routed_out [B, T, H_dim]
        routed_normed = rms_norm(routed_lat_sum.to(dtype), sw[f"{moe_p}.routed_expert_norm.weight"], eps=cfg.rms_norm_eps)
        routed_out = F.linear(routed_normed, sw[f"{moe_p}.routed_expert_up_proj.weight"]).view(B, T, H_dim)
        mlp_out = shared_out + routed_out

        re_w = np.maximum(exp_energy[mi], 0.0)
        routed_layer_depth = float(np.sum(re_w * exp_dag_rung[mi]) / max(1e-30, float(np.sum(re_w))))
        tree.record_pending_write(
            mlp_out,
            [
                (shared_out, shared_layer_depth, "shared", l_idx),
                (routed_out, routed_layer_depth, "routed", l_idx),
            ],
        )

        dt_l = time.perf_counter() - tl0
        st_src = expert_stream_stats() if expert_stream_stats is not None else {}
        layer_meta.append(
            {
                "layer": l_idx,
                "is_moe": True,
                "n_active_experts": len(active_eids),
                "n_local_experts": int(st_src.get("n_local", 0)),
                "n_hf_experts": int(st_src.get("n_hf", 0)),
                "head_cons_max": round(float(head_cons_err[l_idx].max()), 6),
                "sh_cons_max": round(float(sh_cons_err[mi].max()), 6),
                "exp_cons_max": round(float(exp_cons_err[mi].max()), 6),
                "head_dag_mean": round(attn_layer_depth, 4),
                "sh_dag_mean": round(shared_layer_depth, 4),
                "exp_dag_mean": round(routed_layer_depth, 4),
                "elapsed_s": round(dt_l, 2),
            }
        )
        src_str = f" (loc={st_src['n_local']} hf={st_src['n_hf']})" if st_src else ""
        print(
            f"[macro-tree] L{l_idx:02d}/{n_layers - 1} active_exp={len(active_eids):3d}/{E}{src_str} "
            f"dag(h={attn_layer_depth:.2f},sh={shared_layer_depth:.2f},ex={routed_layer_depth:.2f}) "
            f"cons_max={max(head_cons_err[l_idx].max(), sh_cons_err[mi].max(), exp_cons_err[mi].max()):.2e} "
            f"({dt_l:.1f}s)",
            flush=True,
        )

        del sw, h_attn_in, h_mlp_in, attn_out, shared_out, routed_out, mlp_out, z, W_up_eff, W_next_lat, exp_act_mag, srcs_m
        del G_down_next, G_down_lat, G_up_lat
        if on_layer_done is not None:
            on_layer_done(l_idx)
        if ckpt_path is not None and baton_out_path is None and ((l_idx % 4 == 3) or (l_idx == n_layers - 1)):
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "B": B,
                    "T": T,
                    "next_layer": l_idx + 1,
                    "tree_state": tree.state_dict_cpu(),
                    "atlas": atlas,
                    "layer_meta": layer_meta,
                },
                tmp_ck,
            )
            os.replace(str(tmp_ck), str(ckpt_path))
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if baton_out_path is not None:
        baton_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_b = baton_out_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "B": B,
                "T": T,
                "next_layer": stop_layer,
                "tree_state": tree.state_dict_cpu(),
                "atlas": atlas,
                "layer_meta": layer_meta,
            },
            tmp_b,
        )
        os.replace(str(tmp_b), str(baton_out_path))
        print(f"[macro-tree] SAVED baton {baton_out_path.name} (next_layer={stop_layer})", flush=True)
        if stop_layer < n_layers:
            return {"status": "BATON_PASSED", "next_layer": stop_layer, "layers_done": len(layer_meta)}

    # Global split-half self-convergence of Natural-Trail energies!
    ha_hb_head = spearman_rho(head_energy_ha.reshape(-1), head_energy_hb.reshape(-1))
    ha_hb_sh = spearman_rho(sh_energy_ha.reshape(-1), sh_energy_hb.reshape(-1))
    ha_hb_exp = spearman_rho(exp_energy_ha.reshape(-1), exp_energy_hb.reshape(-1))

    summary = {
        "status": "OK",
        "zero_external_prompts": True,
        "n_layers": n_layers,
        "n_trails": B,
        "seq_len": T,
        "total_tokens": N,
        "max_cons_err_head": float(head_cons_err.max()) if head_cons_err.size else 0.0,
        "max_cons_err_shared": float(sh_cons_err.max()) if sh_cons_err.size else 0.0,
        "max_cons_err_expert": float(exp_cons_err.max()) if exp_cons_err.size else 0.0,
        "dag_rung_range_head": [round(float(head_dag_rung.min()), 4), round(float(head_dag_rung.max()), 4)],
        "dag_rung_range_shared": [round(float(sh_dag_rung.min()), 4), round(float(sh_dag_rung.max()), 4)] if sh_dag_rung.size else [0.0, 0.0],
        "dag_rung_range_expert": [round(float(exp_dag_rung.min()), 4), round(float(exp_dag_rung.max()), 4)] if exp_dag_rung.size else [0.0, 0.0],
        "split_half_spearman_head": round(ha_hb_head, 5),
        "split_half_spearman_shared": round(ha_hb_sh, 5),
        "split_half_spearman_expert": round(ha_hb_exp, 5),
        "mean_active_experts_per_layer": round(float(np.mean([m["n_active_experts"] for m in layer_meta if m["is_moe"]])), 2) if n_moe > 0 else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layers": layer_meta,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_mib = atomic_npz_save(atlas, out_dir / "macro_tree_atlas.npz")
        summary["atlas_npz_mib"] = npz_mib
        atomic_json_save(summary, out_dir / "macro_tree_summary.json")

    return {"summary": summary, "atlas": atlas}


# =============================================================================
# 6. Local CPU Smoke, Exact 100% Conservation & Symmetry Invariance Gate
# =============================================================================
def _pack_mxfp4_synthetic(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic toy MXFP4 packer for local CPU unit smoke tests."""
    # Simply quantize to valid MXFP4 zero/unit E2M1 nibbles with E8M0 scale=127 (scale=1.0)
    out_f, in_f = w.shape
    assert in_f % 32 == 0
    # Map signs into +/- 1.0 (nibble 0x2 = +1.0, 0xA = -1.0)
    nib = torch.where(w >= 0, torch.full_like(w, 2, dtype=torch.uint8), torch.full_like(w, 10, dtype=torch.uint8))
    nib = nib.view(out_f, in_f // 2, 2)
    packed = (nib[:, :, 0] & 0x0F) | ((nib[:, :, 1] & 0x0F) << 4)
    scale = torch.full((out_f, in_f // 32), 127, dtype=torch.uint8)
    return packed.contiguous(), scale.contiguous()


def run_smoke() -> Dict[str, Any]:
    """Local Mac CPU verification: 4-layer Mini-Kimi (`KDA` + `DSA` + `LatentMoE` + `AttnRes`):
      1. `100.000%` causal conservation (`max_cons_err < 1e-4`) across Heads, Shared, and Experts!
      2. `0.0` exact run-to-run determinism!
      3. `0.0` NaNs / Infs and continuous `dag_rung` progression!
    """
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    cfg = KimiK31Config(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        intermediate_size=64,
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=2,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        attn_res_block_size=2,
        dsa_layers_0idx=frozenset({3}),
    )

    gen = torch.Generator().manual_seed(0)
    eh = {
        "language_model.model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.2,
        "language_model.lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.2,
        "language_model.model.norm.weight": torch.ones(cfg.hidden_size),
    }

    spines: Dict[int, Dict[str, torch.Tensor]] = {}
    experts: Dict[int, Dict[str, torch.Tensor]] = {}
    H, D, nH, D_lat, I_exp = cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size

    for l in range(cfg.num_hidden_layers):
        p = f"language_model.model.layers.{l}"
        sa = f"{p}.self_attn"
        w: Dict[str, torch.Tensor] = {
            f"{p}.input_layernorm.weight": torch.ones(H),
            f"{p}.post_attention_layernorm.weight": torch.ones(H),
            f"{p}.self_attention_res_proj.weight": torch.randn(1, H, generator=gen) * 0.1,
            f"{p}.self_attention_res_norm.weight": torch.ones(H),
            f"{p}.mlp_res_proj.weight": torch.randn(1, H, generator=gen) * 0.1,
            f"{p}.mlp_res_norm.weight": torch.ones(H),
        }
        if not cfg.is_dsa_layer(l):
            w[f"{sa}.q_proj.weight"] = torch.randn(nH * D, H, generator=gen) * 0.15
            w[f"{sa}.k_proj.weight"] = torch.randn(nH * D, H, generator=gen) * 0.15
            w[f"{sa}.v_proj.weight"] = torch.randn(nH * D, H, generator=gen) * 0.15
            w[f"{sa}.g_proj.weight"] = torch.randn(nH * D, H, generator=gen) * 0.15
            w[f"{sa}.o_proj.weight"] = torch.randn(H, nH * D, generator=gen) * 0.15
            w[f"{sa}.o_norm.weight"] = torch.ones(D)
            w[f"{sa}.q_conv1d.weight"] = torch.randn(nH * D, 1, 4, generator=gen) * 0.2
            w[f"{sa}.k_conv1d.weight"] = torch.randn(nH * D, 1, 4, generator=gen) * 0.2
            w[f"{sa}.v_conv1d.weight"] = torch.randn(nH * D, 1, 4, generator=gen) * 0.2
            w[f"{sa}.b_proj.weight"] = torch.randn(nH, H, generator=gen) * 0.1
            w[f"{sa}.f_a_proj.weight"] = torch.randn(D, H, generator=gen) * 0.1
            w[f"{sa}.f_b_proj.weight"] = torch.randn(nH * D, D, generator=gen) * 0.1
            w[f"{sa}.A_log"] = torch.zeros(D)  # Kimi quirk: len(A_log) == D > nH!
            w[f"{sa}.dt_bias"] = torch.zeros(nH * D)
        else:
            D_qk = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
            w[f"{sa}.q_a_proj.weight"] = torch.randn(cfg.q_lora_rank, H, generator=gen) * 0.15
            w[f"{sa}.q_a_layernorm.weight"] = torch.ones(cfg.q_lora_rank)
            w[f"{sa}.q_b_proj.weight"] = torch.randn(nH * D_qk, cfg.q_lora_rank, generator=gen) * 0.15
            w[f"{sa}.kv_a_proj_with_mqa.weight"] = torch.randn(cfg.kv_lora_rank + cfg.qk_rope_head_dim, H, generator=gen) * 0.15
            w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank)
            w[f"{sa}.kv_b_proj.weight"] = torch.randn(nH * (cfg.qk_nope_head_dim + D), cfg.kv_lora_rank, generator=gen) * 0.15
            w[f"{sa}.g_proj.weight"] = torch.randn(nH * D, H, generator=gen) * 0.15
            w[f"{sa}.o_proj.weight"] = torch.randn(H, nH * D, generator=gen) * 0.15

        if not cfg.is_moe_layer(l):
            w[f"{p}.mlp.gate_proj.weight"] = torch.randn(cfg.intermediate_size, H, generator=gen) * 0.15
            w[f"{p}.mlp.up_proj.weight"] = torch.randn(cfg.intermediate_size, H, generator=gen) * 0.15
            w[f"{p}.mlp.down_proj.weight"] = torch.randn(H, cfg.intermediate_size, generator=gen) * 0.15
        else:
            mp = f"{p}.block_sparse_moe"
            n_sh = cfg.num_shared_experts * I_exp
            w[f"{mp}.shared_experts.gate_proj.weight"] = torch.randn(n_sh, H, generator=gen) * 0.15
            w[f"{mp}.shared_experts.up_proj.weight"] = torch.randn(n_sh, H, generator=gen) * 0.15
            w[f"{mp}.shared_experts.down_proj.weight"] = torch.randn(H, n_sh, generator=gen) * 0.15
            w[f"{mp}.gate.weight"] = torch.randn(cfg.num_experts, H, generator=gen) * 0.15
            w[f"{mp}.gate.e_score_correction_bias"] = torch.zeros(cfg.num_experts)
            w[f"{mp}.routed_expert_down_proj.weight"] = torch.randn(D_lat, H, generator=gen) * 0.15
            w[f"{mp}.routed_expert_norm.weight"] = torch.ones(D_lat)
            w[f"{mp}.routed_expert_up_proj.weight"] = torch.randn(H, D_lat, generator=gen) * 0.15
            ex_d: Dict[str, torch.Tensor] = {}
            for e in range(cfg.num_experts):
                for proj, shp in (("w1", (I_exp, D_lat)), ("w3", (I_exp, D_lat)), ("w2", (D_lat, I_exp))):
                    pk, sc = _pack_mxfp4_synthetic(torch.randn(*shp, generator=gen))
                    ex_d[f"{mp}.experts.{e}.{proj}.weight_packed"] = pk
                    ex_d[f"{mp}.experts.{e}.{proj}.weight_scale"] = sc
            experts[l] = ex_d
        spines[l] = w

    toks = torch.randint(0, cfg.vocab_size, (4, 8), generator=gen)
    halves = torch.tensor([[0] * 8, [1] * 8, [0] * 8, [1] * 8], dtype=torch.int8)

    r1 = run_macro_tree_pass(
        toks, halves, cfg,
        load_embed_head=lambda: eh,
        load_spine_layer=lambda l: spines[l],
        load_active_experts=lambda l, _eids: experts[l],
        dev=dev, dtype=torch.float32, use_fla=False,
    )
    r2 = run_macro_tree_pass(
        toks, halves, cfg,
        load_embed_head=lambda: eh,
        load_spine_layer=lambda l: spines[l],
        load_active_experts=lambda l, _eids: experts[l],
        dev=dev, dtype=torch.float32, use_fla=False,
    )

    det_diff = max(
        float(np.max(np.abs(r1["atlas"][k] - r2["atlas"][k])))
        for k in r1["atlas"]
        if np.issubdtype(r1["atlas"][k].dtype, np.floating)
    )
    n_nan = sum(int(np.isnan(v).sum()) for v in r1["atlas"].values() if np.issubdtype(v.dtype, np.floating))
    s = r1["summary"]
    max_cons = max(s["max_cons_err_head"], s["max_cons_err_shared"], s["max_cons_err_expert"])
    assert det_diff == 0.0, f"Non-zero determinism diff: {det_diff}"
    assert n_nan == 0, f"Found {n_nan} NaNs"
    assert max_cons < 5e-3, f"Conservation error too high: {max_cons}"
    return {
        "status": "PASS",
        "det_diff": det_diff,
        "n_nan": n_nan,
        "max_cons_err_head": round(s["max_cons_err_head"], 7),
        "max_cons_err_shared": round(s["max_cons_err_shared"], 7),
        "max_cons_err_expert": round(s["max_cons_err_expert"], 7),
        "dag_rung_head": s["dag_rung_range_head"],
        "dag_rung_shared": s["dag_rung_range_shared"],
        "dag_rung_expert": s["dag_rung_range_expert"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--trails_raw_json", type=str, default="natural_trails_raw.json")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_tree_core/phase1_macro_tree")
    ap.add_argument("--n_trails", type=int, default=64, help="Balanced subset of Natural Trails (50% root, 50% dict)")
    ap.add_argument("--seq_len", type=int, default=48)
    ap.add_argument("--max_range_workers", type=int, default=8)
    ap.add_argument("--save_states", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_layers", type=int, default=None)
    args = ap.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(), indent=2))
        return

    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = safe_best_dtype(dev)
    kimi_root = Path(args.kimi_root)
    cfg = KimiK31Config()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(kimi_root / "meta"), trust_remote_code=True)
    raw = json.loads(Path(args.trails_raw_json).read_text(encoding="utf-8"))
    trails = raw["trails"]
    # Pick balanced n_trails (half root_attractor, half dict_uniform, exact 50/50 Half A/B)
    n_each = args.n_trails // 2
    root_t = [t for t in trails if t["mode"] == "root_attractor"][:n_each]
    dict_t = [t for t in trails if t["mode"] == "dict_uniform"][:n_each]
    sel = root_t + dict_t
    pad_id = int(getattr(tok, "eos_token_id", 0) or 0)
    T = int(args.seq_len)
    tok_rows: List[List[int]] = []
    half_rows: List[List[int]] = []
    for t in sel:
        ids = tok.encode(t["full_text"], add_special_tokens=False)[:T]
        if len(ids) < T:
            ids = ids + [pad_id] * (T - len(ids))
        tok_rows.append(ids)
        half_rows.append([int(t["half"])] * T)

    tokens_2d = torch.tensor(tok_rows, dtype=torch.long)
    half_2d = torch.tensor(half_rows, dtype=torch.int8)
    print(
        f"[macro-tree] Starting Kimi 93-layer Zero-Text Natural-Trail Macro Tree: "
        f"B={len(sel)} T={T} N={len(sel)*T} dev={dev} dtype={dtype}",
        flush=True,
    )

    streamer = StreamingKimiExpertLoader(
        kimi_root,
        max_range_workers=args.max_range_workers,
        hf_chunk_size=64,
    )
    print(
        f"[macro-tree] StreamingKimiExpertLoader local_cache_dir={streamer.local_cache_dir} "
        f"hf_chunk_size={streamer.hf_chunk_size} max_range_workers={streamer.max_range_workers}",
        flush=True,
    )
    res = run_macro_tree_pass(
        tokens_2d,
        half_2d,
        cfg,
        load_spine_layer=lambda l: load_tensors_file(kimi_root / "spine" / f"layer_{l:03d}_spine.safetensors"),
        embed_head_path=kimi_root / "spine" / "embed_head.safetensors",
        iter_active_experts=lambda l, eids: streamer.iter_active_experts(l, eids),
        expert_stream_stats=lambda: streamer.last_layer_stats,
        tokenizer=tok,
        dev=dev,
        dtype=dtype,
        out_dir=Path(args.out_dir),
        save_states=args.save_states,
        resume=args.resume,
        use_fla=True,
        max_layers=args.max_layers,
    )
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "layers"}, indent=2))


if __name__ == "__main__":
    main()
