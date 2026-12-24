#!/usr/bin/env python3
"""Phase 0 — Strictly Read-Only Grading Ruler & Real-Text Split-Half Oracle Ceiling Builder.

Builds the non-circular real-text grading ruler (`ruler_targets.pt` + `mesh_grading_ruler.json`)
used to evaluate ALL zero-text geometry mappers in `research/reasoning_geometry/mesh_map/`.

Design guarantees:
  1. Architecture-agnostic: ZERO hardcoded layer counts, MLP widths, or head counts.
  2. ZERO scipy: pure PyTorch + NumPy + stdlib only.
  3. Exact determinism: `TF32=False`, `cudnn.deterministic=True`, zero random seeds,
     native `bf16` gated strictly on `sm_80+` (`major >= 8 and is_bf16_supported()`).
  4. Exact Qwen3.5 RMSNorm convention: zero-centered `(1.0 + weight)` on `input_layernorm`,
     `post_attention_layernorm`, `q_norm`, `k_norm`, and final `norm`; standard `weight` on
     DeltaNet gated output norm.
  5. All 4 SwiGLU quadrants intact (zero positive-only bias) and `D_c`-invariant write energy
     (`a^2 * ||w_d||^2`, `g^2`, `u^2 * ||w_d||^2`).
  6. Strictly disjoint Half A (`0::2`) vs Half B (`1::2`) AND strictly disjoint Discovery vs
     Holdout encyclopedia twins (0 entity/gold overlap verified programmatically).
  7. Atomic `.pt` save with `.clone()` and strict `< 80 MiB` shard cap.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RG_DIR = os.path.dirname(SCRIPT_DIR)
SHAPE_ATLAS_DIR = os.path.join(RG_DIR, "shape_atlas")
for _p in (SCRIPT_DIR, RG_DIR, SHAPE_ATLAS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen_loader import apply_partial_rope, load_qwen35_backbone, set_exact_determinism
from prompt_twins import (
    DISCOVERY_TWIN_SPECS,
    HOLDOUT_TWIN_SPECS,
    build_encyclopedia_twins,
    build_reasoning_and_everyday_suites,
    verify_disjointness,
)


# =============================================================================
# 1. Pure-NumPy/PyTorch Exact Rank Statistics (ZERO scipy!)
# =============================================================================
def _average_ranks_np(x: np.ndarray) -> np.ndarray:
    """Exact 1-based average ranks with full tie handling in O(N log N), zero Python loops."""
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
    ranks_sorted = np.repeat(avg_r, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def compute_auroc(scores: Any, labels: Any) -> float:
    """Exact Mann-Whitney U AUROC with exact average-rank tie handling (ZERO scipy)."""
    s = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    y = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    s = s.astype(np.float64).reshape(-1)
    y = y.astype(np.int64).reshape(-1)
    assert s.size == y.size, f"Length mismatch: {s.size} vs {y.size}"
    finite = np.isfinite(s)
    s = s[finite]
    y = y[finite]
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks_np(s)
    rank_sum_pos = float(ranks[pos].sum())
    u = rank_sum_pos - 0.5 * n_pos * (n_pos + 1.0)
    return float(u / (float(n_pos) * float(n_neg)))


def compute_spearman(x: Any, y: Any) -> float:
    """Exact Spearman rank correlation with exact average-rank tie handling (ZERO scipy)."""
    xa = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    ya = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    xa = xa.astype(np.float64).reshape(-1)
    ya = ya.astype(np.float64).reshape(-1)
    assert xa.size == ya.size, f"Length mismatch: {xa.size} vs {ya.size}"
    finite = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[finite]
    ya = ya[finite]
    if xa.size < 3:
        return float("nan")
    rx = _average_ranks_np(xa)
    ry = _average_ranks_np(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def _round_or_none(v: float, ndigits: int = 4) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), ndigits)


def _pairwise_cos_mean(vecs: List[torch.Tensor]) -> float:
    if len(vecs) < 2:
        return 0.0
    X = torch.stack(vecs, dim=0).float()
    norms = X.norm(dim=-1, keepdim=True)
    valid = norms.squeeze(-1) > 1e-8
    if int(valid.sum().item()) < 2:
        return 0.0
    Xu = X[valid] / norms[valid]
    G = Xu @ Xu.T
    N = G.shape[0]
    return float(((G.sum() - G.diagonal().sum()) / float(N * (N - 1))).item())


def _safe_torch_load(path: Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _clone_tree(obj: Any) -> Any:
    """Recursively detach/CPU-clone every Tensor so torch.save never writes hidden storage views."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    return obj


def _downcast_floats_fp16(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.dtype in (torch.float32, torch.float64):
            return obj.clamp(-65000.0, 65000.0).to(dtype=torch.float16).contiguous().clone()
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, dict):
        return {k: _downcast_floats_fp16(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_downcast_floats_fp16(v) for v in obj]
    return obj


def atomic_torch_save(payload: Dict[str, Any], out_path: str, max_mb: float = 80.0) -> float:
    """Atomically save a `.pt` file, cloning all tensors and strictly enforcing `< max_mb`."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _clone_tree(payload)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_ruler_", suffix=".pt", dir=str(out_p.parent))
    os.close(fd)
    try:
        torch.save(clean_payload, tmp_name)
        size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
        if size_mb >= max_mb:
            # Automatic fp16 fallback for huge models (>100B) so shard cap is never violated
            clean_fp16 = _downcast_floats_fp16(clean_payload)
            torch.save(clean_fp16, tmp_name)
            size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
        if size_mb >= max_mb:
            raise RuntimeError(f"Saved shard {out_path} is {size_mb:.2f} MiB >= {max_mb:.1f} MiB cap!")
        os.replace(tmp_name, str(out_p))
        return float(size_mb)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_json_save(obj: Dict[str, Any], out_path: str) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_ruler_", suffix=".json", dir=str(out_p.parent))
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_name, str(out_p))
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


# =============================================================================
# 2. Exact Qwen3.5 RMSNorm & Per-Head Bookmark Helpers
# =============================================================================
def qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered RMSNorm: `norm(x.float()) * (1.0 + weight.float())`."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * (1.0 + weight.float())


def _get_norm_eps(norm_mod: nn.Module) -> float:
    return float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))


@torch.no_grad()
def compute_deltanet_bookmarks(
    lin_attn: nn.Module,
    x_normed: torch.Tensor,  # (1, T, D) input to linear_attn
) -> Dict[str, torch.Tensor]:
    """Exact pure-PyTorch backward-adjoint bookmark probability over source words `0..T-1`
    for ALL heads of a Gated DeltaNet layer (zero hardcoded dims!)."""
    _, T, _ = x_normed.shape
    H = int(lin_attn.num_v_heads)
    hk = int(lin_attn.head_k_dim)
    hv = int(lin_attn.head_v_dim)

    mixed_qkv = lin_attn.in_proj_qkv(x_normed).transpose(1, 2)
    w_conv = lin_attn.conv1d.weight.float()
    b_conv = lin_attn.conv1d.bias.float() if lin_attn.conv1d.bias is not None else None
    K = int(w_conv.shape[-1])
    x_pad = F.pad(mixed_qkv.float(), (K - 1, 0))
    conv_out = F.conv1d(x_pad, w_conv, b_conv, groups=int(w_conv.shape[0]))
    conv_out = F.silu(conv_out).transpose(1, 2)

    q, k, v = torch.split(conv_out, [int(lin_attn.key_dim), int(lin_attn.key_dim), int(lin_attn.value_dim)], dim=-1)
    q = q.view(T, -1, hk)
    k = k.view(T, -1, hk)
    v = v.view(T, H, hv)
    if H // q.shape[1] > 1:
        rep = H // q.shape[1]
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (hk ** -0.5)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)

    beta = lin_attn.in_proj_b(x_normed).float().sigmoid()[0]
    a = lin_attn.in_proj_a(x_normed).float()[0]
    g = -lin_attn.A_log.float().exp().unsqueeze(0) * F.softplus(a + lin_attn.dt_bias.float().unsqueeze(0))
    alpha = g.exp().clamp(0.0, 1.0)

    u = q[T - 1].clone()
    w_signed = torch.zeros((T, H), dtype=torch.float32, device=x_normed.device)
    for t in range(T - 1, -1, -1):
        kt = k[t]
        bt = beta[t]
        at = alpha[t]
        ku = (kt * u).sum(dim=-1)
        w_signed[t] = bt * ku
        u = at.unsqueeze(-1) * (u - (bt * ku).unsqueeze(-1) * kt)

    v_norms = v.norm(dim=-1)
    mass = w_signed.abs() * v_norms
    mass_prob = mass / mass.sum(dim=0, keepdim=True).clamp_min(1e-12)
    return dict(attn_prob=mass_prob.T.cpu())  # (H, T)


@torch.no_grad()
def compute_fullattn_bookmarks(
    sa: nn.Module,
    x_normed: torch.Tensor,  # (1, T, D)
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Exact eager QK^T attention probabilities from final token to all source tokens `0..T-1`."""
    B, T, _ = x_normed.shape
    hd = int(sa.head_dim)
    q_and_gate = sa.q_proj(x_normed).view(B, T, -1, hd * 2)
    q_raw, _ = torch.chunk(q_and_gate, 2, dim=-1)
    H_q = int(q_raw.shape[2])
    q = sa.q_norm(q_raw).transpose(1, 2)
    k = sa.k_norm(sa.k_proj(x_normed).view(B, T, -1, hd)).transpose(1, 2)
    H_kv = int(k.shape[1])

    cos_u = cos.unsqueeze(1) if cos.ndim == 3 else cos
    sin_u = sin.unsqueeze(1) if sin.ndim == 3 else sin
    q, k = apply_partial_rope(q, k, cos_u, sin_u)
    if H_q // H_kv > 1:
        k = k.repeat_interleave(H_q // H_kv, dim=1)

    q_last = q[0, :, T - 1 : T, :].float()
    k_all = k[0].float()
    scores = torch.matmul(q_last, k_all.transpose(-1, -2)).squeeze(1) * float(sa.scaling)
    probs = F.softmax(scores, dim=-1)
    return dict(attn_prob=probs.cpu())  # (H_q, T)


# =============================================================================
# 3. Public Benchmark Slice Loader (Exact JSONL Parsers + Strict Split Disjointness)
# =============================================================================
def _encode_with_preserved_trigger(
    tok,
    body_text: str,
    trigger_text: str,
    max_len: int,
) -> List[int]:
    """Encode `body_text + trigger_text` cleanly within `max_len`, always preserving `trigger_text` at the end."""
    trig_ids = tok.encode(trigger_text, add_special_tokens=False)
    budget = max(4, max_len - len(trig_ids))
    body_ids = tok.encode(body_text, add_special_tokens=False)[:budget]
    return body_ids + trig_ids


def _encode_ctx_q_trigger(
    tok,
    context_text: str,
    q_and_trigger: str,
    max_len: int,
) -> List[int]:
    """Preserve the full question + answer trigger while truncating context cleanly to `max_len`."""
    qt_ids = tok.encode(q_and_trigger, add_special_tokens=False)
    if len(qt_ids) >= max_len - 4:
        return qt_ids[-(max_len):]
    budget = max_len - len(qt_ids)
    ctx_ids = tok.encode(context_text, add_special_tokens=False)[:budget]
    return ctx_ids + qt_ids


def _first_tok_id(tok, text: str) -> Optional[int]:
    s = str(text).strip()
    if not s:
        return None
    ids = tok.encode(" " + s, add_special_tokens=False)
    if not ids:
        ids = tok.encode(s, add_special_tokens=False)
    return int(ids[0]) if ids else None


def load_public_benchmark_slices(
    benchmarks_dir: str,
    tok,
    n_per_suite: int = 32,
    max_len: int = 128,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load compact balanced slices from `benchmarks/*.jsonl` (if present).

    Suites:
      - Strong Reasoning: `gsm8k`, `cruxeval_o`, `arc_challenge`
      - Flexible Reading: `squad_v2`, `hotpot_qa`
      - Closed-Book Encyclopedia: `trivia_qa`
    If `tok is None`, returns parsed raw prompt/gold dicts (used for fast CPU smoke verification).
    """
    bdir = Path(benchmarks_dir)
    out: Dict[str, List[Dict[str, Any]]] = {}
    if not bdir.is_dir():
        return out

    def _read_jsonl(fname: str) -> List[Dict[str, Any]]:
        p = bdir / fname
        if not p.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # 1) GSM8K
    gsm_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("gsm8k.jsonl")):
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer_num", "")).strip()
        if not q or not ans:
            continue
        body = f"Question: {q}"
        trig = "\nAnswer:"
        item: Dict[str, Any] = dict(suite="gsm8k", group="pub_reas", idx=i, prompt=body + trig, gold=f" {ans}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans)
            if gtid is None:
                continue
            ids = _encode_with_preserved_trigger(tok, body, trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=[])
        gsm_items.append(item)
        if len(gsm_items) >= n_per_suite:
            break
    if gsm_items:
        out["gsm8k"] = gsm_items

    # 2) CRUXEval-O
    crux_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("cruxeval_o.jsonl")):
        code = str(row.get("code", "")).strip()
        inp = str(row.get("input", "")).strip()
        ans = str(row.get("output", "")).strip()
        if not code or not ans:
            continue
        body = f"Python code:\n{code}\nInput: {inp}"
        trig = "\nOutput:"
        item = dict(suite="cruxeval_o", group="pub_reas", idx=i, prompt=body + trig, gold=f" {ans}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans)
            if gtid is None:
                continue
            ids = _encode_with_preserved_trigger(tok, body, trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=[])
        crux_items.append(item)
        if len(crux_items) >= n_per_suite:
            break
    if crux_items:
        out["cruxeval_o"] = crux_items

    # 3) ARC-Challenge
    arc_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("arc_challenge.jsonl")):
        q = str(row.get("question", "")).strip()
        labels = list(row.get("labels", []))
        texts = list(row.get("texts", []))
        ans_key = str(row.get("answerKey", "")).strip()
        if not q or not labels or not ans_key or len(labels) != len(texts):
            continue
        choices = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
        body = f"Question: {q}\n{choices}"
        trig = "\nAnswer:"
        foils = [str(lb) for lb in labels if str(lb) != ans_key]
        item = dict(suite="arc_challenge", group="pub_reas", idx=i, prompt=body + trig, gold=f" {ans_key}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans_key)
            ftids = [t for t in (_first_tok_id(tok, f) for f in foils) if t is not None]
            if gtid is None:
                continue
            ids = _encode_with_preserved_trigger(tok, body, trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=ftids)
        arc_items.append(item)
        if len(arc_items) >= n_per_suite:
            break
    if arc_items:
        out["arc_challenge"] = arc_items

    # 4) SQuAD v2 (answerable reading items)
    squad_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("squad_v2.jsonl")):
        if row.get("is_unanswerable", False):
            continue
        answers = row.get("answers", [])
        ctx = str(row.get("context", "")).strip()
        q = str(row.get("question", "")).strip()
        if not ctx or not q or not answers:
            continue
        ans = str(answers[0]).strip()
        if not ans:
            continue
        ctx_part = f"Context: {ctx}"
        q_trig = f"\nQuestion: {q}\nAnswer:"
        item = dict(suite="squad_v2", group="pub_open", idx=i, prompt=ctx_part + q_trig, gold=f" {ans}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans)
            if gtid is None:
                continue
            ids = _encode_ctx_q_trigger(tok, ctx_part, q_trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=[])
        squad_items.append(item)
        if len(squad_items) >= n_per_suite:
            break
    if squad_items:
        out["squad_v2"] = squad_items

    # 5) HotpotQA
    hotpot_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("hotpot_qa.jsonl")):
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        paras = row.get("paragraphs", [])
        if not q or not ans or not paras:
            continue
        ctx_part = "Context: " + " ".join(str(p).strip() for p in paras)
        q_trig = f"\nQuestion: {q}\nAnswer:"
        item = dict(suite="hotpot_qa", group="pub_open", idx=i, prompt=ctx_part + q_trig, gold=f" {ans}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans)
            if gtid is None:
                continue
            ids = _encode_ctx_q_trigger(tok, ctx_part, q_trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=[])
        hotpot_items.append(item)
        if len(hotpot_items) >= n_per_suite:
            break
    if hotpot_items:
        out["hotpot_qa"] = hotpot_items

    # 6) TriviaQA (Closed-Book Encyclopedia)
    trivia_items: List[Dict[str, Any]] = []
    for i, row in enumerate(_read_jsonl("trivia_qa.jsonl")):
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        if not q or not ans:
            continue
        body = f"Question: {q}"
        trig = "\nAnswer:"
        item = dict(suite="trivia_qa", group="pub_trivia", idx=i, prompt=body + trig, gold=f" {ans}")
        if tok is not None:
            gtid = _first_tok_id(tok, ans)
            if gtid is None:
                continue
            ids = _encode_with_preserved_trigger(tok, body, trig, max_len)
            item.update(ids=ids, final_pos=len(ids) - 1, gold_tid=gtid, foil_tids=[])
        trivia_items.append(item)
        if len(trivia_items) >= n_per_suite:
            break
    if trivia_items:
        out["trivia_qa"] = trivia_items

    return out


def _suite_ab_split(suite_name: str, idx: int) -> str:
    """Canonical Half A vs Half B assignment per suite.

    `logic` (`syl_specs` in `prompt_twins.py`) strictly alternates `Yes` (even idx) and
    `No` (odd idx), so we split in balanced `(Yes, No)` pairs: `(idx // 2) % 2 == 0`
    -> Half A (`5 Yes, 5 No`) vs Half B (`5 Yes, 5 No`). All other suites use `idx % 2 == 0`.
    """
    if suite_name == "logic":
        return "half_a" if ((idx // 2) % 2 == 0) else "half_b"
    return "half_a" if (idx % 2 == 0) else "half_b"


def verify_all_splits_disjoint(
    disc_twins: Sequence[Dict[str, Any]],
    hold_twins: Sequence[Dict[str, Any]],
    builtin_suites: Dict[str, List[Dict[str, Any]]],
    pub_suites: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Programmatically verify ZERO entity/gold overlap between Discovery and Holdout,
    ZERO item overlap between Half A and Half B across ALL suites, and exact balanced
    Yes/No gold distribution on `logic` (`[MAUD-03]`)."""
    base_disj = verify_disjointness()

    ha_twins = list(disc_twins[0::2]) + list(hold_twins[0::2])
    hb_twins = list(disc_twins[1::2]) + list(hold_twins[1::2])
    ha_ents = {str(x["entity"]).strip().lower() for x in ha_twins}
    hb_ents = {str(x["entity"]).strip().lower() for x in hb_twins}
    ent_ab_ov = ha_ents & hb_ents
    assert len(ent_ab_ov) == 0, f"Half A/B entity overlap: {ent_ab_ov}"

    suite_checks: Dict[str, Dict[str, Any]] = {}
    logic_gold_balance: Optional[Dict[str, Dict[str, int]]] = None
    for name, items in {**builtin_suites, **pub_suites}.items():
        ha_items = [x for i, x in enumerate(items) if _suite_ab_split(name, i) == "half_a"]
        hb_items = [x for i, x in enumerate(items) if _suite_ab_split(name, i) == "half_b"]
        ha_p = {str(x["prompt"]) for x in ha_items}
        hb_p = {str(x["prompt"]) for x in hb_items}
        ov = ha_p & hb_p
        assert len(ov) == 0, f"Half A/B prompt overlap in {name}: {len(ov)}"
        suite_checks[name] = dict(
            n_total=len(items),
            n_half_a=len(ha_items),
            n_half_b=len(hb_items),
            ab_overlap=len(ov),
            split_rule="paired_mod2" if name == "logic" else "stride2",
        )
        if name == "logic" and len(items) > 0:
            ha_gold: Dict[str, int] = {}
            hb_gold: Dict[str, int] = {}
            for x in ha_items:
                g = str(x.get("gold", "")).strip()
                ha_gold[g] = ha_gold.get(g, 0) + 1
            for x in hb_items:
                g = str(x.get("gold", "")).strip()
                hb_gold[g] = hb_gold.get(g, 0) + 1
            assert ha_gold == hb_gold and len(ha_gold) >= 2, (
                f"Logic gold-label imbalance across Half A vs Half B: A={ha_gold}, B={hb_gold}"
            )
            logic_gold_balance = dict(half_a=ha_gold, half_b=hb_gold)

    return dict(
        discovery_vs_holdout=base_disj,
        twins_half_a=len(ha_twins),
        twins_half_b=len(hb_twins),
        twins_ab_entity_overlap=len(ent_ab_ov),
        logic_gold_balance=logic_gold_balance,
        suites=suite_checks,
    )


# =============================================================================
# 4. Single-Pass Model Probe (Heads + Compact Post-Attention Highway States)
# =============================================================================
def discover_model_head_registry(text_model: nn.Module) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]]]:
    """Dynamically discover EVERY attention/DeltaNet head in the model (ZERO hardcoded counts!)."""
    head_meta: List[Dict[str, Any]] = []
    layer_slices: List[Tuple[int, int]] = []
    g_idx = 0
    for r, blk in enumerate(text_model.layers):
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_r = int(sa.o_proj.in_features) // hd
            kind = "full_attn"
        else:
            la = blk.linear_attn
            H_r = int(la.num_v_heads)
            kind = "deltanet"
        layer_slices.append((g_idx, g_idx + H_r))
        for lh in range(H_r):
            head_meta.append(dict(global_idx=g_idx, rung=r, kind=kind, local_head=lh))
            g_idx += 1
    return head_meta, layer_slices


@torch.no_grad()
def run_single_prompt_probe(
    text_model: nn.Module,
    token_ids: List[int],
    capture_pa_positions: List[int],
    dev: torch.device,
    want_bookmarks: bool = False,
    copy_src_pos: Optional[int] = None,
) -> Dict[str, Any]:
    """One clean forward pass extracting:
      - Exact per-head D-dim output vectors at `final_pos` for ALL heads (verified sum == mix_out)
      - Exact final_norm pre-RMS scalar at `final_pos`
      - Optional exact layer input vector `h_in[r][copy_src_pos]` (for copy-slide cosine)
      - Optional exact bookmark probabilities `(T,)` for ALL Full-Attn & DeltaNet heads
      - Exact post-attention highway states `h_pa[r]` at `capture_pa_positions` (BEFORE post_attention_layernorm!)
    """
    n_layers = len(text_model.layers)
    x = torch.tensor([token_ids], dtype=torch.long, device=dev)

    cap_pa: List[Optional[torch.Tensor]] = [None] * n_layers
    cap_h_in_src: List[Optional[torch.Tensor]] = [None] * n_layers
    cap_mix_in: List[Optional[torch.Tensor]] = [None] * n_layers
    cap_pos_emb: List[Any] = [None] * n_layers
    cap_pre_out: List[Optional[torch.Tensor]] = [None] * n_layers
    cap_mix_out: List[Optional[torch.Tensor]] = [None] * n_layers
    final_rms = [1.0]
    hooks = []

    pos_idx = torch.tensor(capture_pa_positions, dtype=torch.long, device=dev)

    for r, blk in enumerate(text_model.layers):
        if copy_src_pos is not None:
            def _layer_pre(m, inp, rr=r, sp=copy_src_pos):
                cap_h_in_src[rr] = inp[0][0, sp, :].detach().float().cpu()
            hooks.append(blk.register_forward_pre_hook(_layer_pre))

        def _pa_pre(m, inp, rr=r, pidx=pos_idx):
            # Exact post-attention highway state BEFORE post_attention_layernorm!
            cap_pa[rr] = inp[0][0].index_select(0, pidx).detach().float().cpu()
        hooks.append(blk.post_attention_layernorm.register_forward_pre_hook(_pa_pre))

        if hasattr(blk, "self_attn"):
            if want_bookmarks:
                def _sa_pre(m, args, kwargs, rr=r):
                    h_arg = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    cap_mix_in[rr] = h_arg.detach()
                    cap_pos_emb[rr] = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
                hooks.append(blk.self_attn.register_forward_pre_hook(_sa_pre, with_kwargs=True))

            def _oproj_pre(m, inp, rr=r):
                cap_pre_out[rr] = inp[0][0, -1, :].detach()

            def _sa_out(m, inp, out, rr=r):
                o_t = out[0] if isinstance(out, tuple) else out
                cap_mix_out[rr] = o_t[0, -1, :].detach().float().cpu()

            hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_oproj_pre))
            hooks.append(blk.self_attn.register_forward_hook(_sa_out))
        else:
            if want_bookmarks:
                def _la_pre(m, args, kwargs, rr=r):
                    h_arg = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    cap_mix_in[rr] = h_arg.detach()
                hooks.append(blk.linear_attn.register_forward_pre_hook(_la_pre, with_kwargs=True))

            def _outproj_pre(m, inp, rr=r):
                cap_pre_out[rr] = inp[0][0, -1, :].detach()

            def _la_out(m, inp, out, rr=r):
                o_t = out[0] if isinstance(out, tuple) else out
                cap_mix_out[rr] = o_t[0, -1, :].detach().float().cpu()

            hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_outproj_pre))
            hooks.append(blk.linear_attn.register_forward_hook(_la_out))

    def _norm_pre(m, inp):
        v = inp[0][0, -1, :].float()
        eps = _get_norm_eps(m)
        final_rms[0] = float(torch.sqrt(v.pow(2).mean() + eps).item())

    hooks.append(text_model.norm.register_forward_pre_hook(_norm_pre))

    try:
        _ = text_model(input_ids=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    # Exact per-head D-dim output decomposition + bookmarks
    head_outs: List[torch.Tensor] = []
    bookmarks: List[Optional[torch.Tensor]] = []
    max_decomp_err = 0.0

    for r, blk in enumerate(text_model.layers):
        pre = cap_pre_out[r].float()
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_r = pre.numel() // hd
            Wo = sa.o_proj.weight.detach().float().view(-1, H_r, hd)
            ho = torch.einsum("dhk,hk->hd", Wo, pre.view(H_r, hd)).cpu()
            err = float((ho.sum(dim=0) - cap_mix_out[r]).abs().max().item())
            max_decomp_err = max(max_decomp_err, err)
            for lh in range(H_r):
                head_outs.append(ho[lh])
            if want_bookmarks:
                cos, sin = cap_pos_emb[r]
                bm = compute_fullattn_bookmarks(sa, cap_mix_in[r], cos, sin)["attn_prob"]
                for lh in range(H_r):
                    bookmarks.append(bm[lh])
        else:
            la = blk.linear_attn
            hv = int(la.head_v_dim)
            H_r = pre.numel() // hv
            Wo = la.out_proj.weight.detach().float().view(-1, H_r, hv)
            ho = torch.einsum("dhk,hk->hd", Wo, pre.view(H_r, hv)).cpu()
            err = float((ho.sum(dim=0) - cap_mix_out[r]).abs().max().item())
            max_decomp_err = max(max_decomp_err, err)
            for lh in range(H_r):
                head_outs.append(ho[lh])
            if want_bookmarks:
                bm = compute_deltanet_bookmarks(la, cap_mix_in[r])["attn_prob"]
                for lh in range(H_r):
                    bookmarks.append(bm[lh])

    return dict(
        head_outs=torch.stack(head_outs, dim=0),  # (n_heads, d) float32 CPU
        h_in_src=cap_h_in_src,                    # list[n_layers] of (d,) or None
        h_pa=cap_pa,                              # list[n_layers] of (len(capture_pa_positions), d)
        final_rms=final_rms[0],
        bookmarks=bookmarks if want_bookmarks else None,
        max_decomp_err=max_decomp_err,
    )


# =============================================================================
# 5. Per-Rung Batched Switch, Door & Route-Level Target Extractor (Pure PyTorch)
# =============================================================================
def _load_rung_routes(tree_dir: Optional[str], rung: int) -> Optional[Dict[str, torch.Tensor]]:
    if not tree_dir:
        return None
    tdir = Path(tree_dir)
    if not tdir.is_dir():
        return None
    for cand in (tdir / f"routes_{rung:02d}.pt", tdir / f"routes_{rung:03d}.pt"):
        if cand.is_file():
            data = _safe_torch_load(cand, map_location="cpu")
            if isinstance(data, dict):
                r1 = data.get("h_facet_route1_fp16", data.get("h_facet_route1"))
                r2 = data.get("h_facet_route2_fp16", data.get("h_facet_route2"))
                rcos = data.get("neuron_route_cos_f32", data.get("route_cos"))
                if r1 is not None and r2 is not None:
                    return dict(r1=r1, r2=r2, route_cos=rcos)
    return None


@torch.no_grad()
def compute_rung_switch_door_route_targets(
    H_pa_bank: torch.Tensor,          # (N_states, d) float32 CPU
    index_groups: Dict[str, Any],     # index lists for twins/suites per split
    post_norm_w: torch.Tensor,        # (d,)
    post_norm_eps: float,
    Wg: torch.Tensor,                 # (M, d)
    Wu: torch.Tensor,                 # (M, d)
    Wd: torch.Tensor,                 # (d, M)
    dev: torch.device,
    routes_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Compute exact float64-accumulated Whole-Switch, Door-Level, and Route-Level targets
    for a single rung from its compact `(N_states, d)` post-attention state bank.

    100% `D_c`-invariant and preserves ALL 4 SwiGLU quadrants!
    """
    H_dev = H_pa_bank.to(device=dev, dtype=torch.float32)
    nw = post_norm_w.detach().to(device=dev, dtype=torch.float32)
    Wg_f = Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_f = Wu.detach().to(device=dev, dtype=torch.float32)
    Wd_f = Wd.detach().to(device=dev, dtype=torch.float32)
    M = int(Wg_f.shape[0])

    u_in = qwen35_rmsnorm(H_dev, nw, eps=post_norm_eps)  # (N, d)
    g_all = F.linear(u_in, Wg_f)                         # (N, M)
    u_all = F.linear(u_in, Wu_f)                         # (N, M)
    a_all = F.silu(g_all) * u_all                        # (N, M) — all 4 quadrants!
    wd_norm2 = Wd_f.double().pow(2).sum(dim=0)           # (M,) float64

    # Precompute Route 1 vs Route 2 unit directions & exact Voronoi assignment + smooth axis proj
    has_routes = routes_dict is not None
    w1_all = axis_proj_all = route_cos_out = None
    if has_routes:
        r1 = routes_dict["r1"].to(device=dev, dtype=torch.float32)  # (M, d)
        r2 = routes_dict["r2"].to(device=dev, dtype=torch.float32)  # (M, d)
        r1_hat = F.normalize(r1, p=2, dim=-1, eps=1e-12)
        r2_hat = F.normalize(r2, p=2, dim=-1, eps=1e-12)
        h_hat = F.normalize(H_dev, p=2, dim=-1, eps=1e-12)          # (N, d)

        c1 = h_hat @ r1_hat.T                                       # (N, M)
        c2 = h_hat @ r2_hat.T                                       # (N, M)
        # Exact Voronoi half-space assignment (exact match to tree_core.py Route 1 vs Route 2,
        # zero hyperparameters, exact conservation w1 + w2 == 1.0, sign-safe!)
        w1_all = (c1 >= c2).to(dtype=torch.float64)                 # (N, M)

        # Smooth signed projection along unit(r1_hat - r2_hat) (zero hyperparameters, zero NaNs!)
        diff_dir = r1_hat - r2_hat
        diff_norm = diff_dir.norm(dim=-1, keepdim=True)
        axis_hat = torch.where(diff_norm > 1e-6, diff_dir / diff_norm.clamp_min(1e-6), torch.zeros_like(diff_dir))
        axis_proj_all = (h_hat @ axis_hat.T).double()               # (N, M)

        if routes_dict.get("route_cos") is not None:
            route_cos_out = routes_dict["route_cos"].detach().float().cpu().clone()
        else:
            route_cos_out = (r1_hat * r2_hat).sum(dim=-1).clamp(-1.0, 1.0).float().cpu().clone()
        del r1, r2, r1_hat, r2_hat, h_hat, c1, c2, diff_dir, diff_norm, axis_hat

    def _idx_t(lst: List[int]) -> torch.Tensor:
        return torch.tensor(lst, dtype=torch.long, device=dev)

    def _mean_e(idxs: List[int]) -> torch.Tensor:
        if not idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        ai = a_all.index_select(0, _idx_t(idxs)).double()
        return ai.pow(2).mean(dim=0) * wd_norm2

    def _mean_g2(idxs: List[int]) -> torch.Tensor:
        if not idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        gi = g_all.index_select(0, _idx_t(idxs)).double()
        return gi.pow(2).mean(dim=0)

    def _mean_u2(idxs: List[int]) -> torch.Tensor:
        if not idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        ui = u_all.index_select(0, _idx_t(idxs)).double()
        return ui.pow(2).mean(dim=0) * wd_norm2

    def _mean_diff_e(real_idxs: List[int], non_idxs: List[int]) -> torch.Tensor:
        if not real_idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        ar = a_all.index_select(0, _idx_t(real_idxs)).double()
        an = a_all.index_select(0, _idx_t(non_idxs)).double()
        return (ar - an).pow(2).mean(dim=0) * wd_norm2

    def _mean_diff_g2(real_idxs: List[int], non_idxs: List[int]) -> torch.Tensor:
        if not real_idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        gr = g_all.index_select(0, _idx_t(real_idxs)).double()
        gn = g_all.index_select(0, _idx_t(non_idxs)).double()
        return (gr - gn).pow(2).mean(dim=0)

    def _mean_diff_u2(real_idxs: List[int], non_idxs: List[int]) -> torch.Tensor:
        if not real_idxs:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        ur = u_all.index_select(0, _idx_t(real_idxs)).double()
        un = u_all.index_select(0, _idx_t(non_idxs)).double()
        return (ur - un).pow(2).mean(dim=0) * wd_norm2

    def _family_avg(fam_map: Dict[str, List[int]], fn) -> torch.Tensor:
        non_empty = [v for v in fam_map.values() if len(v) > 0]
        if not non_empty:
            return torch.zeros(M, dtype=torch.float64, device=dev)
        acc = torch.zeros(M, dtype=torch.float64, device=dev)
        for idxs in non_empty:
            acc.add_(fn(idxs))
        return acc / float(len(non_empty))

    def _route_for_indices(idxs: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not idxs or not has_routes:
            z = torch.zeros(M, dtype=torch.float64, device=dev)
            return z, z, z
        ti = _idx_t(idxs)
        e_i = a_all.index_select(0, ti).double().pow(2) * wd_norm2.unsqueeze(0)  # (K, M)
        w1 = w1_all.index_select(0, ti)
        ap = axis_proj_all.index_select(0, ti)
        r1_e = (e_i * w1).mean(dim=0)
        r2_e = (e_i * (1.0 - w1)).mean(dim=0)
        ax_w = (e_i * ap).sum(dim=0) / e_i.sum(dim=0).clamp_min(1e-24)
        return r1_e, r2_e, ax_w

    def _route_for_diff(real_idxs: List[int], non_idxs: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not real_idxs or not has_routes:
            z = torch.zeros(M, dtype=torch.float64, device=dev)
            return z, z, z
        tr = _idx_t(real_idxs)
        tn = _idx_t(non_idxs)
        e_d = (a_all.index_select(0, tr).double() - a_all.index_select(0, tn).double()).pow(2) * wd_norm2.unsqueeze(0)
        w1 = w1_all.index_select(0, tr)
        ap = axis_proj_all.index_select(0, tr)
        r1_e = (e_d * w1).mean(dim=0)
        r2_e = (e_d * (1.0 - w1)).mean(dim=0)
        ax_w = (e_d * ap).sum(dim=0) / e_d.sum(dim=0).clamp_min(1e-24)
        return r1_e, r2_e, ax_w

    def _route_family_avg(fam_map: Dict[str, List[int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        non_empty = [v for v in fam_map.values() if len(v) > 0]
        if not non_empty or not has_routes:
            z = torch.zeros(M, dtype=torch.float64, device=dev)
            return z, z, z
        r1_acc = torch.zeros(M, dtype=torch.float64, device=dev)
        r2_acc = torch.zeros(M, dtype=torch.float64, device=dev)
        ax_acc = torch.zeros(M, dtype=torch.float64, device=dev)
        for idxs in non_empty:
            r1_i, r2_i, ax_i = _route_for_indices(idxs)
            r1_acc.add_(r1_i)
            r2_acc.add_(r2_i)
            ax_acc.add_(ax_i)
        inv = 1.0 / float(len(non_empty))
        return r1_acc * inv, r2_acc * inv, ax_acc * inv

    switches_out: Dict[str, Dict[str, torch.Tensor]] = {}
    doors_out: Dict[str, Dict[str, torch.Tensor]] = {}
    routes_out: Dict[str, Dict[str, torch.Tensor]] = {}

    for split in ("half_a", "half_b"):
        sg = index_groups[split]
        e_ent_diff = _mean_diff_e(sg["real_ent"], sg["non_ent"])
        e_fin_diff = _mean_diff_e(sg["real_fin"], sg["non_fin"])
        e_tot_diff = e_ent_diff + e_fin_diff

        reas_all_fams = {**sg["builtin_reas"], **sg["pub_reas"]}
        open_all_fams = {**sg["open_twins"], **sg["pub_open"]}

        switches_out[split] = {
            k: v.float().cpu().clone()
            for k, v in dict(
                e_enc_ent_diff=e_ent_diff,
                e_enc_fin_diff=e_fin_diff,
                e_enc_total_diff=e_tot_diff,
                e_strong_reas=_family_avg(reas_all_fams, _mean_e),
                e_builtin_reas=_family_avg(sg["builtin_reas"], _mean_e),
                e_pub_reas=_family_avg(sg["pub_reas"], _mean_e),
                e_open_flex=_family_avg(open_all_fams, _mean_e),
                e_pub_open=_family_avg(sg["pub_open"], _mean_e),
                e_everyday=_mean_e(sg["everyday"]),
                e_trivia_pub=_mean_e(sg["trivia_pub"]),
                e_closed_real_ent=_mean_e(sg["real_ent"]),
                e_closed_nonsense_ent=_mean_e(sg["non_ent"]),
                e_closed_real_fin=_mean_e(sg["real_fin"]),
                e_closed_nonsense_fin=_mean_e(sg["non_fin"]),
            ).items()
        }

        doors_out[split] = {
            k: v.float().cpu().clone()
            for k, v in dict(
                gate_enc_diff=_mean_diff_g2(sg["real_ent"], sg["non_ent"]) + _mean_diff_g2(sg["real_fin"], sg["non_fin"]),
                gate_reas=_family_avg(reas_all_fams, _mean_g2),
                gate_open_flex=_family_avg(open_all_fams, _mean_g2),
                up_enc_diff=_mean_diff_u2(sg["real_ent"], sg["non_ent"]) + _mean_diff_u2(sg["real_fin"], sg["non_fin"]),
                up_reas=_family_avg(reas_all_fams, _mean_u2),
                up_open_flex=_family_avg(open_all_fams, _mean_u2),
            ).items()
        }

        if has_routes:
            r1_ent, r2_ent, ax_ent = _route_for_diff(sg["real_ent"], sg["non_ent"])
            r1_fin, r2_fin, ax_fin = _route_for_diff(sg["real_fin"], sg["non_fin"])
            r1_enc = r1_ent + r1_fin
            r2_enc = r2_ent + r2_fin
            # Energy-weighted mean route axis across ent + fin
            e_ent_w = e_ent_diff
            e_fin_w = e_fin_diff
            ax_enc = (ax_ent * e_ent_w + ax_fin * e_fin_w) / (e_ent_w + e_fin_w).clamp_min(1e-24)
            r1_reas, r2_reas, ax_reas = _route_family_avg(reas_all_fams)
            r1_open, r2_open, ax_open = _route_family_avg(open_all_fams)
            routes_out[split] = {
                k: v.float().cpu().clone()
                for k, v in dict(
                    r1_enc_diff=r1_enc,
                    r2_enc_diff=r2_enc,
                    r1_reas=r1_reas,
                    r2_reas=r2_reas,
                    r1_open_flex=r1_open,
                    r2_open_flex=r2_open,
                    route_axis_enc=ax_enc,
                    route_axis_reas=ax_reas,
                    route_axis_open=ax_open,
                ).items()
            }

    # Holdout-only twins switch block (strictly unseen Holdout entities!)
    hg = index_groups["holdout_only"]
    h_ent_diff = _mean_diff_e(hg["real_ent"], hg["non_ent"])
    h_fin_diff = _mean_diff_e(hg["real_fin"], hg["non_fin"])
    switches_out["holdout_only"] = {
        k: v.float().cpu().clone()
        for k, v in dict(
            e_enc_ent_diff=h_ent_diff,
            e_enc_fin_diff=h_fin_diff,
            e_enc_total_diff=h_ent_diff + h_fin_diff,
            e_open_twins=_family_avg(hg["open_twins"], _mean_e),
            e_closed_real_ent=_mean_e(hg["real_ent"]),
            e_closed_nonsense_ent=_mean_e(hg["non_ent"]),
            e_closed_real_fin=_mean_e(hg["real_fin"]),
            e_closed_nonsense_fin=_mean_e(hg["non_fin"]),
        ).items()
    }

    return dict(
        switches=switches_out,
        doors=doors_out,
        routes=routes_out,
        route_cos=route_cos_out,
    )


# =============================================================================
# 6. Real-Text Split-Half Oracle Ceilings & Switch Role Census
# =============================================================================
def _build_head_masks_for_split(hdict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build exact canonical binary head-task masks strictly from one split (e.g. Half B)."""
    n_heads = int(hdict["push_closed_enc"].numel())
    k_role = max(4, int(round(0.08 * n_heads)))
    k_ph = max(6, int(round(0.15 * n_heads)))

    def _top_pos_mask(score: torch.Tensor, raw_gate: Optional[torch.Tensor], k: int) -> torch.Tensor:
        s = score.float().clone()
        if raw_gate is not None:
            s = torch.where((s > 0.0) & (raw_gate.float() > 0.0), s, torch.full_like(s, -1e9))
        else:
            s = torch.where(s > 0.0, s, torch.full_like(s, -1e9))
        n_pos = int((s > -1e8).sum().item())
        k_eff = min(k, max(1, n_pos))
        mask = torch.zeros(n_heads, dtype=torch.bool)
        if n_pos > 0:
            _, idx = torch.topk(s, k=k_eff, largest=True)
            mask[idx] = True
        return mask

    is_enc = _top_pos_mask(hdict["enc_specific"], hdict["push_closed_enc"], k_role)
    is_open = _top_pos_mask(hdict["open_specific"], hdict["push_open_copy"], k_role)
    is_reas = _top_pos_mask(hdict["reas_specific"], hdict["push_strong_reas"], k_role)
    bm_ph = hdict["bm_punct"].float() + hdict["bm_self"].float()
    is_ph = _top_pos_mask(bm_ph, None, k_ph)
    is_bm_punct = _top_pos_mask(hdict["bm_punct"], None, k_ph)
    is_bm_entity = _top_pos_mask(hdict["bm_entity"], None, k_ph)
    is_bm_self = _top_pos_mask(hdict["bm_self"], None, k_ph)

    all_valid = torch.ones(n_heads, dtype=torch.bool)

    def _pair_mask(pos_m: torch.Tensor, neg_m: torch.Tensor) -> Dict[str, torch.Tensor]:
        p = pos_m & (~neg_m)
        n = neg_m & (~pos_m)
        return dict(valid=(p | n), y=p)

    return dict(
        enc_vs_open=_pair_mask(is_enc, is_open),
        enc_vs_reas=_pair_mask(is_enc, is_reas),
        enc_vs_placeholder=_pair_mask(is_enc, is_ph),
        enc_vs_all=dict(valid=all_valid.clone(), y=is_enc),
        open_vs_all=dict(valid=all_valid.clone(), y=is_open),
        placeholder_vs_all=dict(valid=all_valid.clone(), y=is_ph),
        bm_punct_vs_all=dict(valid=all_valid.clone(), y=is_bm_punct),
        bm_entity_vs_all=dict(valid=all_valid.clone(), y=is_bm_entity),
        bm_self_vs_all=dict(valid=all_valid.clone(), y=is_bm_self),
    )


def _eval_switch_contrast_ceiling(
    pos_a: torch.Tensor,
    neg_a: torch.Tensor,
    pos_b: torch.Tensor,
    neg_b: torch.Tensor,
    r_slice: slice,
    top_frac: float = 0.20,
) -> Dict[str, Any]:
    """Scale-free Split-Half Oracle Ceiling (`Half A -> Half B` and `Half B -> Half A`)
    for any 2-way switch or door energy contrast within `r_slice`."""
    pa = pos_a[r_slice].float().reshape(-1).numpy()
    na = neg_a[r_slice].float().reshape(-1).numpy()
    pb = pos_b[r_slice].float().reshape(-1).numpy()
    nb = neg_b[r_slice].float().reshape(-1).numpy()

    if pa.size == 0 or float(pa.mean()) <= 1e-18 or float(na.mean()) <= 1e-18 or float(pb.mean()) <= 1e-18 or float(nb.mean()) <= 1e-18:
        return dict(
            available=False,
            n_switches=int(pa.size),
            spearman_ab=None,
            auroc_a_to_b=None,
            auroc_b_to_a=None,
        )

    pa_n = pa / (float(pa.mean()) + 1e-18)
    na_n = na / (float(na.mean()) + 1e-18)
    pb_n = pb / (float(pb.mean()) + 1e-18)
    nb_n = nb / (float(nb.mean()) + 1e-18)

    pref_a = pa_n / (pa_n + na_n + 1e-12)
    pref_b = pb_n / (pb_n + nb_n + 1e-12)

    tot_a = pa_n + na_n
    tot_b = pb_n + nb_n
    act_a = tot_a > float(np.median(tot_a))
    act_b = tot_b > float(np.median(tot_b))

    # Full-band Spearman AND active-union Spearman
    sp_all = compute_spearman(pref_a, pref_b)
    act_union = act_a | act_b
    sp_active = compute_spearman(pref_a[act_union], pref_b[act_union]) if int(act_union.sum()) >= 3 else float("nan")

    def _dir_auroc(score_src: np.ndarray, pref_tgt: np.ndarray, act_tgt: np.ndarray) -> Tuple[float, int, int]:
        idx_act = np.flatnonzero(act_tgt)
        if idx_act.size < 4:
            return float("nan"), 0, 0
        q_hi = float(np.quantile(pref_tgt[idx_act], 1.0 - top_frac))
        q_lo = float(np.quantile(pref_tgt[idx_act], top_frac))
        pos_m = act_tgt & (pref_tgt >= q_hi) & (pref_tgt > q_lo)
        neg_m = act_tgt & (pref_tgt <= q_lo) & (pref_tgt < q_hi)
        valid = pos_m | neg_m
        if int(pos_m.sum()) == 0 or int(neg_m.sum()) == 0:
            return float("nan"), int(pos_m.sum()), int(neg_m.sum())
        return compute_auroc(score_src[valid], pos_m[valid].astype(np.int64)), int(pos_m.sum()), int(neg_m.sum())

    auc_ab, n_pos_b, n_neg_b = _dir_auroc(pref_a, pref_b, act_b)
    auc_ba, _, _ = _dir_auroc(pref_b, pref_a, act_a)

    return dict(
        available=True,
        n_switches=int(pa.size),
        n_pos_half_b=n_pos_b,
        n_neg_half_b=n_neg_b,
        spearman_ab=_round_or_none(sp_all),
        spearman_active_ab=_round_or_none(sp_active),
        auroc_a_to_b=_round_or_none(auc_ab),
        auroc_b_to_a=_round_or_none(auc_ba),
    )


def compute_all_ceilings_and_census(
    heads: Dict[str, Dict[str, torch.Tensor]],
    switches: Dict[str, Dict[str, torch.Tensor]],
    doors: Dict[str, Dict[str, torch.Tensor]],
    routes: Dict[str, Any],
    n_rungs: int,
    early_end: int,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Dict[str, torch.Tensor]]]]:
    """Compute ALL Head-Level, Whole-Switch, Door-Level, and Route-Level Real-Text
    Split-Half Oracle Ceilings (`Half A -> Half B`), plus exact switch role counts per depth band."""
    head_masks = dict(
        half_a=_build_head_masks_for_split(heads["half_a"]),
        half_b=_build_head_masks_for_split(heads["half_b"]),
    )

    # 1) Head-level ceilings
    ha, hb = heads["half_a"], heads["half_b"]
    head_task_scores = {
        "enc_vs_open": (ha["push_closed_enc"] - ha["push_open_copy"], hb["push_closed_enc"] - hb["push_open_copy"]),
        "enc_vs_reas": (ha["push_closed_enc"] - ha["push_strong_reas"], hb["push_closed_enc"] - hb["push_strong_reas"]),
        "enc_vs_placeholder": (ha["enc_specific"] - (ha["bm_punct"] + ha["bm_self"]), hb["enc_specific"] - (hb["bm_punct"] + hb["bm_self"])),
        "enc_vs_all": (ha["enc_specific"], hb["enc_specific"]),
        "open_vs_all": (ha["open_specific"], hb["open_specific"]),
        "placeholder_vs_all": (ha["bm_punct"] + ha["bm_self"], hb["bm_punct"] + hb["bm_self"]),
        "bm_punct_vs_all": (ha["bm_punct"], hb["bm_punct"]),
        "bm_entity_vs_all": (ha["bm_entity"], hb["bm_entity"]),
        "bm_self_vs_all": (ha["bm_self"], hb["bm_self"]),
    }

    head_ceilings: Dict[str, Any] = {}
    for tname, (sa, sb) in head_task_scores.items():
        mb = head_masks["half_b"][tname]
        ma = head_masks["half_a"][tname]
        vb, yb = mb["valid"], mb["y"]
        va, ya = ma["valid"], ma["y"]
        head_ceilings[tname] = dict(
            n_pos_half_b=int(yb[vb].sum().item()),
            n_neg_half_b=int((~yb[vb]).sum().item()),
            spearman_ab=_round_or_none(compute_spearman(sa, sb)),
            auroc_a_to_b=_round_or_none(compute_auroc(sa[vb], yb[vb])),
            auroc_b_to_a=_round_or_none(compute_auroc(sb[va], ya[va])),
        )

    # Also record raw head metric repeatability (Half A vs Half B Spearman)
    head_metric_repeatability: Dict[str, Optional[float]] = {}
    for mname in sorted(ha.keys()):
        head_metric_repeatability[mname] = _round_or_none(compute_spearman(ha[mname], hb[mname]))

    # 2) Whole-Switch ceilings
    sa_sw, sb_sw = switches["half_a"], switches["half_b"]
    s_early = slice(0, early_end)
    s_late = slice(early_end, n_rungs)
    s_all = slice(0, n_rungs)

    switch_ceilings = dict(
        early_enc_ent_vs_reas=_eval_switch_contrast_ceiling(
            sa_sw["e_enc_ent_diff"], sa_sw["e_strong_reas"],
            sb_sw["e_enc_ent_diff"], sb_sw["e_strong_reas"], s_early,
        ),
        late_enc_fin_vs_reas=_eval_switch_contrast_ceiling(
            sa_sw["e_enc_fin_diff"], sa_sw["e_strong_reas"],
            sb_sw["e_enc_fin_diff"], sb_sw["e_strong_reas"], s_late,
        ),
        all_enc_vs_reas=_eval_switch_contrast_ceiling(
            sa_sw["e_enc_total_diff"], sa_sw["e_strong_reas"],
            sb_sw["e_enc_total_diff"], sb_sw["e_strong_reas"], s_all,
        ),
        all_enc_vs_open=_eval_switch_contrast_ceiling(
            sa_sw["e_enc_total_diff"], sa_sw["e_open_flex"],
            sb_sw["e_enc_total_diff"], sb_sw["e_open_flex"], s_all,
        ),
        all_enc_vs_everyday=_eval_switch_contrast_ceiling(
            sa_sw["e_enc_total_diff"], sa_sw["e_everyday"],
            sb_sw["e_enc_total_diff"], sb_sw["e_everyday"], s_all,
        ),
        pub_trivia_vs_pub_reas=_eval_switch_contrast_ceiling(
            sa_sw["e_trivia_pub"], sa_sw["e_pub_reas"],
            sb_sw["e_trivia_pub"], sb_sw["e_pub_reas"], s_all,
        ),
    )

    # 3) Door-Level ceilings (Gate vs Up + Gate-vs-Up Divergence!)
    da, db = doors["half_a"], doors["half_b"]
    door_ceilings: Dict[str, Any] = dict(
        gate_all_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["gate_enc_diff"], da["gate_reas"], db["gate_enc_diff"], db["gate_reas"], s_all
        ),
        up_all_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["up_enc_diff"], da["up_reas"], db["up_enc_diff"], db["up_reas"], s_all
        ),
        gate_all_enc_vs_open=_eval_switch_contrast_ceiling(
            da["gate_enc_diff"], da["gate_open_flex"], db["gate_enc_diff"], db["gate_open_flex"], s_all
        ),
        up_all_enc_vs_open=_eval_switch_contrast_ceiling(
            da["up_enc_diff"], da["up_open_flex"], db["up_enc_diff"], db["up_open_flex"], s_all
        ),
        gate_early_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["gate_enc_diff"], da["gate_reas"], db["gate_enc_diff"], db["gate_reas"], s_early
        ),
        up_early_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["up_enc_diff"], da["up_reas"], db["up_enc_diff"], db["up_reas"], s_early
        ),
        gate_late_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["gate_enc_diff"], da["gate_reas"], db["gate_enc_diff"], db["gate_reas"], s_late
        ),
        up_late_enc_vs_reas=_eval_switch_contrast_ceiling(
            da["up_enc_diff"], da["up_reas"], db["up_enc_diff"], db["up_reas"], s_late
        ),
    )

    # Gate-vs-Up preference divergence repeatability: (pref_gate - pref_up) on Half A vs Half B
    def _door_pref(e_pos: torch.Tensor, e_neg: torch.Tensor) -> np.ndarray:
        p = e_pos.float().reshape(-1).numpy()
        n = e_neg.float().reshape(-1).numpy()
        pn = p / (float(p.mean()) + 1e-18)
        nn = n / (float(n.mean()) + 1e-18)
        return pn / (pn + nn + 1e-12)

    g_div_a = _door_pref(da["gate_enc_diff"], da["gate_reas"]) - _door_pref(da["up_enc_diff"], da["up_reas"])
    g_div_b = _door_pref(db["gate_enc_diff"], db["gate_reas"]) - _door_pref(db["up_enc_diff"], db["up_reas"])
    q_hi_d = float(np.quantile(g_div_b, 0.80))
    q_lo_d = float(np.quantile(g_div_b, 0.20))
    pos_d = g_div_b >= q_hi_d
    neg_d = g_div_b <= q_lo_d
    val_d = (pos_d | neg_d) & (q_hi_d > q_lo_d)
    door_ceilings["gate_minus_up_divergence"] = dict(
        spearman_ab=_round_or_none(compute_spearman(g_div_a, g_div_b)),
        auroc_a_to_b=_round_or_none(compute_auroc(g_div_a[val_d], pos_d[val_d].astype(np.int64))) if int(val_d.sum()) >= 4 else None,
        mean_abs_gap_half_b=_round_or_none(float(np.abs(g_div_b).mean())),
    )

    # 4) Route-Level ceilings on Shared / Dual-Purpose Switches
    route_ceilings: Dict[str, Any] = dict(available=False)
    dual_route_masks_by_band: Dict[str, np.ndarray] = {}
    if routes.get("half_a") and routes.get("half_b"):
        ra, rb = routes["half_a"], routes["half_b"]
        rcos_t = routes.get("route_cos")
        route_ceilings["available"] = True

        # Evaluate Route 1 vs Route 2 preference gap on shared/dual-purpose switches per depth band
        for bname, r_sl in (("all", s_all), ("early", s_early), ("late", s_late)):
            r1ea = ra["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
            r2ea = ra["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
            r1ra = ra["r1_reas"][r_sl].float().reshape(-1).numpy()
            r2ra = ra["r2_reas"][r_sl].float().reshape(-1).numpy()
            r1eb = rb["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
            r2eb = rb["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
            r1rb = rb["r1_reas"][r_sl].float().reshape(-1).numpy()
            r2rb = rb["r2_reas"][r_sl].float().reshape(-1).numpy()

            # Scale-normalize Enc vs Reas globally within band while preserving exact r1/r2 ratio!
            enc_scale_a = float((r1ea + r2ea).mean()) + 1e-18
            reas_scale_a = float((r1ra + r2ra).mean()) + 1e-18
            enc_scale_b = float((r1eb + r2eb).mean()) + 1e-18
            reas_scale_b = float((r1rb + r2rb).mean()) + 1e-18

            r1ea_n, r2ea_n = r1ea / enc_scale_a, r2ea / enc_scale_a
            r1ra_n, r2ra_n = r1ra / reas_scale_a, r2ra / reas_scale_a
            r1eb_n, r2eb_n = r1eb / enc_scale_b, r2eb / enc_scale_b
            r1rb_n, r2rb_n = r1rb / reas_scale_b, r2rb / reas_scale_b

            # Shared switches: active on BOTH Enc and Reas (using full average to avoid single-half noise,
            # AND requiring both Route 1 and Route 2 to carry nonzero mass + non-collapsed route_cos < 0.99)
            enc_tot_avg = 0.5 * ((r1ea_n + r2ea_n) + (r1eb_n + r2eb_n))
            reas_tot_avg = 0.5 * ((r1ra_n + r2ra_n) + (r1rb_n + r2rb_n))
            pref_tot = enc_tot_avg / (enc_tot_avg + reas_tot_avg + 1e-12)
            shared_m = (enc_tot_avg > 0.25) & (reas_tot_avg > 0.25) & (pref_tot > 0.25) & (pref_tot < 0.75)

            both_routes_a = ((r1ea_n + r1ra_n) > 1e-9) & ((r2ea_n + r2ra_n) > 1e-9)
            both_routes_b = ((r1eb_n + r1rb_n) > 1e-9) & ((r2eb_n + r2rb_n) > 1e-9)
            if rcos_t is not None:
                rcos_b = rcos_t[r_sl].float().reshape(-1).numpy()
                non_deg = rcos_b < 0.99
            else:
                non_deg = np.ones_like(shared_m, dtype=bool)
            eval_m = shared_m & both_routes_a & both_routes_b & non_deg

            gap_a = (r1ea_n / (r1ea_n + r1ra_n + 1e-12)) - (r2ea_n / (r2ea_n + r2ra_n + 1e-12))
            gap_b = (r1eb_n / (r1eb_n + r1rb_n + 1e-12)) - (r2eb_n / (r2eb_n + r2rb_n + 1e-12))

            ax_gap_a = (ra["route_axis_enc"][r_sl] - ra["route_axis_reas"][r_sl]).float().reshape(-1).numpy()
            ax_gap_b = (rb["route_axis_enc"][r_sl] - rb["route_axis_reas"][r_sl]).float().reshape(-1).numpy()

            # Dual-route confirmed mask: shared switch where Half A & Half B agree on sign and |gap| > 0.15
            dual_confirmed = eval_m & ((gap_a * gap_b) > 0.0) & (np.minimum(np.abs(gap_a), np.abs(gap_b)) >= 0.15)
            dual_route_masks_by_band[bname] = dual_confirmed

            n_eval = int(eval_m.sum())
            if n_eval >= 10:
                ga_s, gb_s = gap_a[eval_m], gap_b[eval_m]
                sp_gap = compute_spearman(ga_s, gb_s)
                q_hi = float(np.quantile(gb_s, 0.80))
                q_lo = float(np.quantile(gb_s, 0.20))
                pm = (gb_s >= q_hi) & (gb_s > q_lo)
                nm = (gb_s <= q_lo) & (gb_s < q_hi)
                vm = pm | nm
                auc_gap = compute_auroc(ga_s[vm], pm[vm].astype(np.int64)) if int(pm.sum()) > 0 and int(nm.sum()) > 0 else float("nan")

                # Smooth continuous route-axis gap ceiling on ALL shared switches (even when Voronoi hits 1 side!)
                ax_m = shared_m & non_deg
                axa_s, axb_s = ax_gap_a[ax_m], ax_gap_b[ax_m]
                sp_ax = compute_spearman(axa_s, axb_s)
                q_hi_x = float(np.quantile(axb_s, 0.80))
                q_lo_x = float(np.quantile(axb_s, 0.20))
                pmx = (axb_s >= q_hi_x) & (axb_s > q_lo_x)
                nmx = (axb_s <= q_lo_x) & (axb_s < q_hi_x)
                vmx = pmx | nmx
                auc_ax = compute_auroc(axa_s[vmx], pmx[vmx].astype(np.int64)) if int(pmx.sum()) > 0 and int(nmx.sum()) > 0 else float("nan")
            else:
                sp_gap = auc_gap = sp_ax = auc_ax = float("nan")

            route_ceilings[f"shared_route_pref_{bname}"] = dict(
                n_shared_eval=n_eval,
                n_dual_route_confirmed=int(dual_confirmed.sum()),
                voronoi_pref_gap_spearman_ab=_round_or_none(sp_gap),
                voronoi_pref_gap_auroc_a_to_b=_round_or_none(auc_gap),
                axis_proj_gap_spearman_ab=_round_or_none(sp_ax),
                axis_proj_gap_auroc_a_to_b=_round_or_none(auc_ax),
            )

    # 5) Exact Switch Role Census by Depth Band (pure-Enc, pure-Reas, pure-Open, Dual-Route Shared)
    role_census: Dict[str, Any] = {}
    enc_full = 0.5 * (sa_sw["e_enc_total_diff"] + sb_sw["e_enc_total_diff"])
    reas_full = 0.5 * (sa_sw["e_strong_reas"] + sb_sw["e_strong_reas"])
    open_full = 0.5 * (sa_sw["e_open_flex"] + sb_sw["e_open_flex"])

    for bname, r_sl in (("all", s_all), ("early", s_early), ("late", s_late)):
        e_b = enc_full[r_sl].float().reshape(-1).numpy()
        r_b = reas_full[r_sl].float().reshape(-1).numpy()
        o_b = open_full[r_sl].float().reshape(-1).numpy()
        en = e_b / (float(e_b.mean()) + 1e-18)
        rn = r_b / (float(r_b.mean()) + 1e-18)
        on = o_b / (float(o_b.mean()) + 1e-18)

        pure_enc = (en >= 2.0 * np.maximum(rn, on)) & (en > 0.25)
        pure_reas = (rn >= 2.0 * np.maximum(en, on)) & (rn > 0.25)
        pure_open = (on >= 2.0 * np.maximum(en, rn)) & (on > 0.25)
        pref_er = en / (en + rn + 1e-12)
        shared_er = (en > 0.25) & (rn > 0.25) & (pref_er > 0.25) & (pref_er < 0.75)
        n_dual = int(dual_route_masks_by_band[bname].sum()) if bname in dual_route_masks_by_band else 0

        role_census[bname] = dict(
            n_total=int(en.size),
            n_pure_enc=int(pure_enc.sum()),
            n_pure_reas=int(pure_reas.sum()),
            n_pure_open=int(pure_open.sum()),
            n_shared_enc_reas=int(shared_er.sum()),
            n_dual_route_shared=n_dual,
            frac_pure_enc=round(float(pure_enc.mean()), 4),
            frac_pure_reas=round(float(pure_reas.mean()), 4),
            frac_pure_open=round(float(pure_open.mean()), 4),
            frac_shared_enc_reas=round(float(shared_er.mean()), 4),
            frac_dual_route_shared=round(float(n_dual / max(1, en.size)), 4),
        )

    ceilings = dict(
        heads=head_ceilings,
        head_metric_repeatability_spearman=head_metric_repeatability,
        switches=switch_ceilings,
        doors=door_ceilings,
        routes=route_ceilings,
        switch_role_census=role_census,
    )
    return ceilings, head_masks


# =============================================================================
# 7. Fast CPU Unit Smoke Test (`--smoke`)
# =============================================================================
def run_smoke_unit_test(benchmarks_dir: str) -> None:
    t0 = time.perf_counter()
    print("[SMOKE] Running Phase 0 Grading Ruler CPU unit verification (no 2B model load)...", flush=True)

    # 1) Exact disjointness check on real twin specs + balanced logic split + real public benchmarks
    disj_base = verify_disjointness()
    assert disj_base["entity_overlap"] == 0 and disj_base["gold_overlap"] == 0
    disc_mock = [dict(entity=x[3], gold=x[6]) for x in DISCOVERY_TWIN_SPECS]
    hold_mock = [dict(entity=x[3], gold=x[6]) for x in HOLDOUT_TWIN_SPECS]
    logic_mock = [
        dict(prompt=f"mock_logic_{i}", gold=" Yes" if (i % 2 == 0) else " No")
        for i in range(20)
    ]
    pub_raw = load_public_benchmark_slices(benchmarks_dir, tok=None, n_per_suite=32, max_len=128)
    disj_all = verify_all_splits_disjoint(disc_mock, hold_mock, dict(logic=logic_mock), pub_raw)
    assert disj_all["twins_ab_entity_overlap"] == 0
    assert disj_all["logic_gold_balance"] == dict(
        half_a={"Yes": 5, "No": 5}, half_b={"Yes": 5, "No": 5}
    )
    print(
        f"  [OK] Disjointness & logic balance verified: {disj_base} | "
        f"logic_balance={disj_all['logic_gold_balance']} | pub_suites={list(pub_raw.keys())}",
        flush=True,
    )

    # 2) Exact pure-NumPy/PyTorch AUROC & Spearman verification (including ties!)
    assert abs(compute_auroc([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]) - 1.0) < 1e-12
    assert abs(compute_auroc([4.0, 3.0, 2.0, 1.0], [0, 0, 1, 1]) - 0.0) < 1e-12
    assert abs(compute_auroc([5.0, 5.0, 5.0, 5.0], [0, 1, 0, 1]) - 0.5) < 1e-12
    # Manual tie test: scores=[1, 2, 2, 3], labels=[0, 1, 0, 1] -> ranks=[1, 2.5, 2.5, 4],
    # sum_pos=6.5, U = 6.5 - 3 = 3.5, AUROC = 3.5 / 4 = 0.875
    assert abs(compute_auroc([1.0, 2.0, 2.0, 3.0], [0, 1, 0, 1]) - 0.875) < 1e-12
    assert abs(compute_spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-12
    assert abs(compute_spearman([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) + 1.0) < 1e-12
    # Tie-handled Spearman symmetry check
    sp_t = compute_spearman([1.0, 2.0, 2.0, 4.0, 5.0], [1.0, 3.0, 2.0, 4.0, 5.0])
    assert 0.9 < sp_t < 1.0
    print(f"  [OK] Pure-PyTorch/NumPy AUROC & Spearman exact tie tests passed (sp_tie={sp_t:.4f})", flush=True)

    # 3) Synthetic SwiGLU D_c-invariance, 4-quadrant, Route conservation & Ceiling schema check
    n_rungs, M, d, n_heads = 4, 64, 32, 16
    early_end = int(round(0.625 * n_rungs))
    # Deterministic synthetic tensors (zero random seeds: exact sinusoidal basis)
    idx_n = torch.arange(40, dtype=torch.float32).unsqueeze(1)
    idx_d = torch.arange(d, dtype=torch.float32).unsqueeze(0)
    H_pa = torch.sin(0.31 * idx_n * (idx_d + 1.0)) + 0.5 * torch.cos(0.17 * idx_n + 0.23 * idx_d)

    idx_m = torch.arange(M, dtype=torch.float32).unsqueeze(1)
    Wg = 0.2 * torch.sin(0.19 * (idx_m + 1.0) * (idx_d + 1.0))
    Wu = 0.2 * torch.cos(0.29 * (idx_m + 1.0) * (idx_d + 1.0))
    Wd = 0.2 * torch.sin(0.13 * (idx_d.T + 1.0) * (idx_m.T + 1.0))
    post_nw = 0.05 * torch.cos(0.11 * torch.arange(d, dtype=torch.float32))
    r1 = torch.sin(0.23 * (idx_m + 1.0) * (idx_d + 1.0))
    r2 = torch.cos(0.37 * (idx_m + 1.0) * (idx_d + 1.0))

    index_groups = {
        "half_a": dict(
            real_ent=[0, 2, 4, 6], non_ent=[1, 3, 5, 7],
            real_fin=[8, 10, 12, 14], non_fin=[9, 11, 13, 15],
            builtin_reas=dict(logic=[16, 18], math=[20, 22], code=[24, 26]),
            pub_reas=dict(gsm8k=[28, 30]),
            open_twins=dict(open_novel=[32, 34]),
            pub_open=dict(squad_v2=[36]),
            everyday=[38],
            trivia_pub=[16, 20],
        ),
        "half_b": dict(
            real_ent=[0, 2, 4, 6], non_ent=[1, 3, 5, 7],
            real_fin=[8, 10, 12, 14], non_fin=[9, 11, 13, 15],
            builtin_reas=dict(logic=[17, 19], math=[21, 23], code=[25, 27]),
            pub_reas=dict(gsm8k=[29, 31]),
            open_twins=dict(open_novel=[33, 35]),
            pub_open=dict(squad_v2=[37]),
            everyday=[39],
            trivia_pub=[17, 21],
        ),
        "holdout_only": dict(
            real_ent=[0, 2], non_ent=[1, 3],
            real_fin=[8, 10], non_fin=[9, 11],
            open_twins=dict(open_novel=[32, 34]),
        ),
    }

    res1 = compute_rung_switch_door_route_targets(
        H_pa, index_groups, post_nw, 1e-6, Wg, Wu, Wd, torch.device("cpu"), routes_dict=dict(r1=r1, r2=r2)
    )
    # Exact D_c invariance check: scale Wu by c_m > 0 and Wd by 1/c_m!
    c_scale = 0.5 + 1.5 * torch.linspace(0.0, 1.0, M)
    res2 = compute_rung_switch_door_route_targets(
        H_pa, index_groups, post_nw, 1e-6, Wg, Wu * c_scale.unsqueeze(1), Wd / c_scale.unsqueeze(0),
        torch.device("cpu"), routes_dict=dict(r1=r1, r2=r2),
    )
    max_dc_err = 0.0
    for grp in ("switches", "doors", "routes"):
        for sp in ("half_a", "half_b"):
            for k in res1[grp][sp]:
                err = float((res1[grp][sp][k] - res2[grp][sp][k]).abs().max().item())
                max_dc_err = max(max_dc_err, err)
    assert max_dc_err < 1e-5, f"D_c invariance failed: max_err={max_dc_err}"

    # Exact route energy conservation: r1 + r2 == total!
    r_cons_err = float(
        (
            res1["routes"]["half_a"]["r1_enc_diff"]
            + res1["routes"]["half_a"]["r2_enc_diff"]
            - res1["switches"]["half_a"]["e_enc_total_diff"]
        ).abs().max().item()
    )
    assert r_cons_err < 1e-5, f"Route energy conservation failed: err={r_cons_err}"

    # Stack across synthetic rungs and test full ceiling + atomic save/reload
    switches_all = {
        sp: {k: torch.stack([res1["switches"][sp][k]] * n_rungs, dim=0) for k in res1["switches"][sp]}
        for sp in res1["switches"]
    }
    doors_all = {
        sp: {k: torch.stack([res1["doors"][sp][k]] * n_rungs, dim=0) for k in res1["doors"][sp]}
        for sp in res1["doors"]
    }
    routes_all: Dict[str, Any] = {
        sp: {k: torch.stack([res1["routes"][sp][k]] * n_rungs, dim=0) for k in res1["routes"][sp]}
        for sp in res1["routes"]
    }
    routes_all["route_cos"] = torch.stack([res1["route_cos"]] * n_rungs, dim=0)

    # Synthetic heads with deterministic signals
    h_idx = torch.arange(n_heads, dtype=torch.float32)
    syn_head_base = dict(
        push_closed_enc=torch.sin(0.7 * h_idx),
        push_open_copy=torch.cos(0.7 * h_idx),
        push_cf_override=torch.cos(0.7 * h_idx) * 0.9,
        push_cf_mem_leak=torch.sin(0.7 * h_idx) * 0.8,
        push_strong_reas=torch.sin(1.3 * h_idx),
        push_everyday=torch.cos(1.1 * h_idx) * 0.3,
        enc_specific=torch.sin(0.7 * h_idx) - torch.clamp(torch.cos(0.7 * h_idx), min=0.0),
        open_specific=torch.cos(0.7 * h_idx) - torch.clamp(torch.sin(0.7 * h_idx), min=0.0),
        reas_specific=torch.sin(1.3 * h_idx) - torch.clamp(torch.sin(0.7 * h_idx), min=0.0),
        bm_entity=torch.sigmoid(torch.sin(0.5 * h_idx)),
        bm_relation=torch.sigmoid(torch.cos(0.5 * h_idx)),
        bm_ctx_ans=torch.sigmoid(torch.cos(0.7 * h_idx)),
        bm_punct=torch.sigmoid(-torch.sin(0.7 * h_idx)),
        bm_self=torch.sigmoid(-torch.cos(0.9 * h_idx)),
        copy_slide_cos_open=torch.cos(0.7 * h_idx) * 0.5,
        copy_slide_cos_closed=torch.sin(0.7 * h_idx) * 0.5,
        out_parallelism_closed=torch.full((n_heads,), 0.2),
        out_parallelism_reas=torch.full((n_heads,), 0.1),
        live_norm_closed=torch.ones(n_heads),
        live_norm_reas=torch.ones(n_heads),
        live_norm_open=torch.ones(n_heads),
    )
    heads_all = {sp: {k: v.clone() for k, v in syn_head_base.items()} for sp in ("half_a", "half_b", "full", "discovery_only", "holdout_only")}

    ceilings, head_masks = compute_all_ceilings_and_census(
        heads_all, switches_all, doors_all, routes_all, n_rungs=n_rungs, early_end=early_end
    )
    assert ceilings["heads"]["enc_vs_open"]["auroc_a_to_b"] == 1.0
    assert ceilings["switches"]["all_enc_vs_reas"]["available"] is True
    assert ceilings["routes"]["available"] is True

    with tempfile.TemporaryDirectory(prefix="mesh_ruler_smoke_") as td:
        pt_p = os.path.join(td, "ruler_targets.pt")
        js_p = os.path.join(td, "mesh_grading_ruler.json")
        sz_mb = atomic_torch_save(
            dict(heads=heads_all, head_masks=head_masks, switches=switches_all, doors=doors_all, routes=routes_all, ceilings=ceilings),
            pt_p,
            max_mb=80.0,
        )
        reloaded = _safe_torch_load(Path(pt_p))
        assert reloaded["switches"]["half_a"]["e_enc_total_diff"].shape == (n_rungs, M)
        atomic_json_save(dict(smoke=True, ceilings=ceilings, disjointness=disj_all), js_p)
        with open(js_p, "r", encoding="utf-8") as f:
            j_back = json.load(f)
        assert "ceilings" in j_back

    print(
        f"  [OK] D_c invariance (max_err={max_dc_err:.2e}), Route conservation (err={r_cons_err:.2e}), "
        f"ceilings & atomic save ({sz_mb:.3f} MiB) PASSED in {time.perf_counter() - t0:.2f}s!",
        flush=True,
    )


# =============================================================================
# 8. Main Full-Model Grading Ruler Pipeline
# =============================================================================
@torch.no_grad()
def run_full_ruler(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(args.model_path, dev)

    n_rungs = len(text_model.layers)
    M = int(cfg.intermediate_size)
    d = int(cfg.hidden_size)
    early_end = int(round(0.625 * n_rungs))
    head_meta, _ = discover_model_head_registry(text_model)
    n_heads = len(head_meta)

    # Build strictly disjoint suites
    disc_twins = build_encyclopedia_twins(tok, split="discovery")
    hold_twins = build_encyclopedia_twins(tok, split="holdout")
    builtin_suites = build_reasoning_and_everyday_suites(tok)
    pub_suites = load_public_benchmark_slices(
        args.benchmarks_dir, tok=tok, n_per_suite=args.n_pub_per_suite, max_len=args.max_len
    )
    disj_report = verify_all_splits_disjoint(disc_twins, hold_twins, builtin_suites, pub_suites)

    print(
        f"[Phase 0 Ruler] {args.model_path} on {dev} ({dtype}) | "
        f"n_rungs={n_rungs} (early=0..{early_end - 1}, late={early_end}..{n_rungs - 1}) | "
        f"M={M} ({n_rungs * M} switches) | n_heads={n_heads} | "
        f"twins={len(disc_twins)}+{len(hold_twins)} | pub_suites={list(pub_suites.keys())}",
        flush=True,
    )

    # Exact Qwen3.5 zero-centered final norm weight & vocab mean for direct logit push
    fn_w = (1.0 + text_model.norm.weight.detach().float().cpu())  # (d,)
    W_lm = lm_head.weight.detach().float().cpu()                  # (V, d)
    W_lm_mean = W_lm.mean(dim=0)                                  # (d,)

    def _direct_push_dir(gold_tid: int, foil_tids: List[int], rms_val: float) -> torch.Tensor:
        base = W_lm[foil_tids].mean(dim=0) if foil_tids else W_lm_mean
        return ((W_lm[gold_tid] - base) * fn_w) / max(1e-6, rms_val)

    # -------------------------------------------------------------------------
    # Pass 1: Run all prompts cleanly -> 336-head stats + compact H_pa bank
    # -------------------------------------------------------------------------
    t_p1 = time.perf_counter()
    splits_head = ("half_a", "half_b", "full", "discovery_only", "holdout_only")
    head_scalar_keys = (
        "push_closed_real", "push_closed_nonsense", "push_open_copy",
        "push_cf_override", "push_cf_mem_leak",
        "push_logic", "push_math", "push_code", "push_everyday",
        "push_pub_reas", "push_pub_open", "push_pub_trivia",
        "bm_entity", "bm_relation", "bm_ctx_ans", "bm_punct", "bm_self",
        "copy_slide_cos_open", "copy_slide_cos_closed",
        "live_norm_closed", "live_norm_reas", "live_norm_open",
    )
    h_acc: Dict[str, Dict[str, List[torch.Tensor]]] = {
        sp: {k: [] for k in head_scalar_keys} for sp in splits_head
    }
    h_vecs_closed: Dict[str, List[torch.Tensor]] = {sp: [] for sp in splits_head}
    h_vecs_reas: Dict[str, List[torch.Tensor]] = {sp: [] for sp in splits_head}

    # Compact per-rung post-attention state bank (list of (d,) tensors per rung)
    pa_bank_lists: List[List[torch.Tensor]] = [[] for _ in range(n_rungs)]
    state_cursor = 0

    def _append_pa_state(h_pa_layers: List[torch.Tensor], pos_offset: int) -> int:
        nonlocal state_cursor
        for r in range(n_rungs):
            pa_bank_lists[r].append(h_pa_layers[r][pos_offset])
        idx_out = state_cursor
        state_cursor += 1
        return idx_out

    def _make_empty_idx_grp() -> Dict[str, Any]:
        return dict(
            real_ent=[], non_ent=[], real_fin=[], non_fin=[],
            builtin_reas=dict(logic=[], math=[], code=[]),
            pub_reas=dict(gsm8k=[], cruxeval_o=[], arc_challenge=[]),
            open_twins=dict(open_novel=[], open_counterfactual=[]),
            pub_open=dict(squad_v2=[], hotpot_qa=[]),
            everyday=[],
            trivia_pub=[],
        )

    index_groups: Dict[str, Any] = dict(
        half_a=_make_empty_idx_grp(),
        half_b=_make_empty_idx_grp(),
        holdout_only=_make_empty_idx_grp(),
    )

    max_decomp_err_all = 0.0
    n_prompts_run = 0

    # 1A) All 60 Matched Twins (30 Discovery + 30 Holdout, strictly split 0::2 Half A vs 1::2 Half B)
    all_twins_tagged: List[Tuple[str, str, Dict[str, Any]]] = []
    for i, it in enumerate(disc_twins):
        all_twins_tagged.append(("half_a" if (i % 2 == 0) else "half_b", "discovery_only", it))
    for i, it in enumerate(hold_twins):
        all_twins_tagged.append(("half_a" if (i % 2 == 0) else "half_b", "holdout_only", it))

    head_rungs = [int(m["rung"]) for m in head_meta]

    for ab_split, dh_split, it in all_twins_tagged:
        target_head_splits = (ab_split, "full", dh_split)
        ent_last = int(it["entity_last_pos"])
        fin_pos = int(it["final_pos"])
        ent_pos_set = list(range(int(it["entity_span"][0]), int(it["entity_span"][1])))
        rel_pos_set = list(range(int(it["relation_span"][0]), int(it["relation_span"][1])))
        punc_set = list(it["punct_positions"])

        # --- closed_real ---
        tr_r = run_single_prompt_probe(
            text_model, it["closed_real_ids"], [ent_last, fin_pos], dev,
            want_bookmarks=True, copy_src_pos=ent_last,
        )
        n_prompts_run += 1
        max_decomp_err_all = max(max_decomp_err_all, tr_r["max_decomp_err"])
        idx_re = _append_pa_state(tr_r["h_pa"], 0)
        idx_rf = _append_pa_state(tr_r["h_pa"], 1)
        index_groups[ab_split]["real_ent"].append(idx_re)
        index_groups[ab_split]["real_fin"].append(idx_rf)
        if dh_split == "holdout_only":
            index_groups["holdout_only"]["real_ent"].append(idx_re)
            index_groups["holdout_only"]["real_fin"].append(idx_rf)

        ho_r = tr_r["head_outs"]  # (n_heads, d)
        d_gold_r = _direct_push_dir(it["gold_tid"], it["foil_tids"], tr_r["final_rms"])
        push_r = ho_r @ d_gold_r
        norm_r = ho_r.norm(dim=-1)
        bm_ent = torch.tensor([float(tr_r["bookmarks"][hi][ent_pos_set].sum().item()) for hi in range(n_heads)])
        bm_rel = torch.tensor([float(tr_r["bookmarks"][hi][rel_pos_set].sum().item()) for hi in range(n_heads)])
        bm_pun = torch.tensor([float(tr_r["bookmarks"][hi][punc_set].sum().item()) if punc_set else 0.0 for hi in range(n_heads)])
        bm_slf = torch.tensor([float(tr_r["bookmarks"][hi][fin_pos].item()) for hi in range(n_heads)])
        ent_src_stack = torch.stack([tr_r["h_in_src"][r] for r in head_rungs], dim=0)
        cos_closed = F.cosine_similarity(ho_r, ent_src_stack, dim=-1, eps=1e-8)

        for sp in target_head_splits:
            h_acc[sp]["push_closed_real"].append(push_r)
            h_acc[sp]["live_norm_closed"].append(norm_r)
            h_acc[sp]["bm_entity"].append(bm_ent)
            h_acc[sp]["bm_relation"].append(bm_rel)
            h_acc[sp]["bm_punct"].append(bm_pun)
            h_acc[sp]["bm_self"].append(bm_slf)
            h_acc[sp]["copy_slide_cos_closed"].append(cos_closed)
            h_vecs_closed[sp].append(ho_r)

        # --- closed_nonsense ---
        tr_n = run_single_prompt_probe(
            text_model, it["closed_nonsense_ids"], [ent_last, fin_pos], dev,
            want_bookmarks=False, copy_src_pos=None,
        )
        n_prompts_run += 1
        max_decomp_err_all = max(max_decomp_err_all, tr_n["max_decomp_err"])
        idx_ne = _append_pa_state(tr_n["h_pa"], 0)
        idx_nf = _append_pa_state(tr_n["h_pa"], 1)
        index_groups[ab_split]["non_ent"].append(idx_ne)
        index_groups[ab_split]["non_fin"].append(idx_nf)
        if dh_split == "holdout_only":
            index_groups["holdout_only"]["non_ent"].append(idx_ne)
            index_groups["holdout_only"]["non_fin"].append(idx_nf)

        d_gold_n = _direct_push_dir(it["gold_tid"], it["foil_tids"], tr_n["final_rms"])
        push_n = tr_n["head_outs"] @ d_gold_n
        for sp in target_head_splits:
            h_acc[sp]["push_closed_nonsense"].append(push_n)

        # --- open_novel ---
        ctx_p = int(it["on_ctx_ans_pos"])
        on_fin = int(it["on_final_pos"])
        tr_on = run_single_prompt_probe(
            text_model, it["open_novel_ids"], [on_fin], dev,
            want_bookmarks=True, copy_src_pos=ctx_p,
        )
        n_prompts_run += 1
        max_decomp_err_all = max(max_decomp_err_all, tr_on["max_decomp_err"])
        idx_on = _append_pa_state(tr_on["h_pa"], 0)
        index_groups[ab_split]["open_twins"]["open_novel"].append(idx_on)
        if dh_split == "holdout_only":
            index_groups["holdout_only"]["open_twins"]["open_novel"].append(idx_on)

        ho_on = tr_on["head_outs"]
        d_nov = _direct_push_dir(it["novel_tid"], [it["gold_tid"]] + it["foil_tids"], tr_on["final_rms"])
        push_on = ho_on @ d_nov
        norm_on = ho_on.norm(dim=-1)
        bm_ctx = torch.tensor([float(tr_on["bookmarks"][hi][ctx_p].item()) for hi in range(n_heads)])
        ctx_src_stack = torch.stack([tr_on["h_in_src"][r] for r in head_rungs], dim=0)
        cos_open = F.cosine_similarity(ho_on, ctx_src_stack, dim=-1, eps=1e-8)

        for sp in target_head_splits:
            h_acc[sp]["push_open_copy"].append(push_on)
            h_acc[sp]["live_norm_open"].append(norm_on)
            h_acc[sp]["bm_ctx_ans"].append(bm_ctx)
            h_acc[sp]["copy_slide_cos_open"].append(cos_open)

        # --- open_counterfactual ---
        oc_fin = int(it["oc_final_pos"])
        tr_oc = run_single_prompt_probe(
            text_model, it["open_counterfactual_ids"], [oc_fin], dev,
            want_bookmarks=False, copy_src_pos=None,
        )
        n_prompts_run += 1
        max_decomp_err_all = max(max_decomp_err_all, tr_oc["max_decomp_err"])
        idx_oc = _append_pa_state(tr_oc["h_pa"], 0)
        index_groups[ab_split]["open_twins"]["open_counterfactual"].append(idx_oc)
        if dh_split == "holdout_only":
            index_groups["holdout_only"]["open_twins"]["open_counterfactual"].append(idx_oc)

        d_cf_ov = _direct_push_dir(it["novel_tid"], it["foil_tids"], tr_oc["final_rms"])
        d_cf_ml = _direct_push_dir(it["gold_tid"], it["foil_tids"], tr_oc["final_rms"])
        push_cf_ov = tr_oc["head_outs"] @ d_cf_ov
        push_cf_ml = tr_oc["head_outs"] @ d_cf_ml
        for sp in target_head_splits:
            h_acc[sp]["push_cf_override"].append(push_cf_ov)
            h_acc[sp]["push_cf_mem_leak"].append(push_cf_ml)

    # 1B) Built-in Reasoning (logic, math, code) & Everyday Grounding (balanced pairs on logic; 0::2 vs 1::2 on rest)
    for fam in ("logic", "math", "code", "everyday"):
        for i, it in enumerate(builtin_suites[fam]):
            ab_split = _suite_ab_split(fam, i)
            tr = run_single_prompt_probe(
                text_model, it["ids"], [int(it["final_pos"])], dev,
                want_bookmarks=False, copy_src_pos=None,
            )
            n_prompts_run += 1
            max_decomp_err_all = max(max_decomp_err_all, tr["max_decomp_err"])
            idx_s = _append_pa_state(tr["h_pa"], 0)
            if fam == "everyday":
                index_groups[ab_split]["everyday"].append(idx_s)
            else:
                index_groups[ab_split]["builtin_reas"][fam].append(idx_s)

            ho = tr["head_outs"]
            d_g = _direct_push_dir(it["gold_tid"], it["foil_tids"], tr["final_rms"])
            push_v = ho @ d_g
            norm_v = ho.norm(dim=-1)
            for sp in (ab_split, "full", "discovery_only" if ab_split == "half_a" else "holdout_only"):
                h_acc[sp][f"push_{fam}"].append(push_v)
                if fam != "everyday":
                    h_acc[sp]["live_norm_reas"].append(norm_v)
                    h_vecs_reas[sp].append(ho)

    # 1C) Compact Public Benchmark Slices (strictly split 0::2 Half A vs 1::2 Half B)
    for sname, items in pub_suites.items():
        for i, it in enumerate(items):
            ab_split = _suite_ab_split(sname, i)
            tr = run_single_prompt_probe(
                text_model, it["ids"], [int(it["final_pos"])], dev,
                want_bookmarks=False, copy_src_pos=None,
            )
            n_prompts_run += 1
            max_decomp_err_all = max(max_decomp_err_all, tr["max_decomp_err"])
            idx_s = _append_pa_state(tr["h_pa"], 0)
            grp = it["group"]
            if grp == "pub_reas":
                index_groups[ab_split]["pub_reas"][sname].append(idx_s)
            elif grp == "pub_open":
                index_groups[ab_split]["pub_open"][sname].append(idx_s)
            elif grp == "pub_trivia":
                index_groups[ab_split]["trivia_pub"].append(idx_s)

            d_g = _direct_push_dir(it["gold_tid"], it["foil_tids"], tr["final_rms"])
            push_v = tr["head_outs"] @ d_g
            for sp in (ab_split, "full"):
                h_acc[sp][f"push_{grp}"].append(push_v)

    print(
        f"  [Pass 1 DONE] {n_prompts_run} prompts ({state_cursor} captured states/rung) | "
        f"max_head_decomp_err={max_decomp_err_all:.2e} | {time.perf_counter() - t_p1:.1f}s",
        flush=True,
    )

    # Assemble complete 336-head target tensors for every split
    def _mean_vec(lst: List[torch.Tensor]) -> torch.Tensor:
        if not lst:
            return torch.zeros(n_heads, dtype=torch.float32)
        return torch.stack(lst, dim=0).double().mean(dim=0).float()

    heads_out: Dict[str, Dict[str, torch.Tensor]] = {}
    for sp in splits_head:
        a = h_acc[sp]
        p_cr = _mean_vec(a["push_closed_real"])
        p_cn = _mean_vec(a["push_closed_nonsense"])
        p_enc = p_cr - p_cn
        p_open = _mean_vec(a["push_open_copy"])
        p_cfo = _mean_vec(a["push_cf_override"])
        p_cfm = _mean_vec(a["push_cf_mem_leak"])
        p_log = _mean_vec(a["push_logic"])
        p_mat = _mean_vec(a["push_math"])
        p_cod = _mean_vec(a["push_code"])
        p_reas = (p_log + p_mat + p_cod) / 3.0
        p_ev = _mean_vec(a["push_everyday"])

        enc_spec = p_enc - p_open.clamp_min(0.0) - p_reas.clamp_min(0.0) - 0.5 * p_ev.clamp_min(0.0)
        open_spec = p_open - p_enc.clamp_min(0.0)
        reas_spec = p_reas - p_enc.clamp_min(0.0) - p_open.clamp_min(0.0)

        # Pairwise output parallelism across prompts per head
        par_closed = torch.zeros(n_heads, dtype=torch.float32)
        if len(h_vecs_closed[sp]) >= 2:
            vc = torch.stack(h_vecs_closed[sp], dim=1)  # (n_heads, N, d)
            for hi in range(n_heads):
                par_closed[hi] = _pairwise_cos_mean([vc[hi, j] for j in range(vc.shape[1])])
        par_reas = torch.zeros(n_heads, dtype=torch.float32)
        if len(h_vecs_reas[sp]) >= 2:
            vr = torch.stack(h_vecs_reas[sp], dim=1)
            for hi in range(n_heads):
                par_reas[hi] = _pairwise_cos_mean([vr[hi, j] for j in range(vr.shape[1])])

        heads_out[sp] = dict(
            push_closed_real=p_cr,
            push_closed_nonsense=p_cn,
            push_closed_enc=p_enc,
            push_open_copy=p_open,
            push_cf_override=p_cfo,
            push_cf_mem_leak=p_cfm,
            push_logic=p_log,
            push_math=p_mat,
            push_code=p_cod,
            push_strong_reas=p_reas,
            push_everyday=p_ev,
            push_pub_reas=_mean_vec(a["push_pub_reas"]),
            push_pub_open=_mean_vec(a["push_pub_open"]),
            push_pub_trivia=_mean_vec(a["push_pub_trivia"]),
            enc_specific=enc_spec,
            open_specific=open_spec,
            reas_specific=reas_spec,
            bm_entity=_mean_vec(a["bm_entity"]),
            bm_relation=_mean_vec(a["bm_relation"]),
            bm_ctx_ans=_mean_vec(a["bm_ctx_ans"]),
            bm_punct=_mean_vec(a["bm_punct"]),
            bm_self=_mean_vec(a["bm_self"]),
            copy_slide_cos_open=_mean_vec(a["copy_slide_cos_open"]),
            copy_slide_cos_closed=_mean_vec(a["copy_slide_cos_closed"]),
            out_parallelism_closed=par_closed,
            out_parallelism_reas=par_reas,
            live_norm_closed=_mean_vec(a["live_norm_closed"]),
            live_norm_reas=_mean_vec(a["live_norm_reas"]),
            live_norm_open=_mean_vec(a["live_norm_open"]),
        )
    del h_vecs_closed, h_vecs_reas, h_acc

    # -------------------------------------------------------------------------
    # Pass 2: Rung-by-Rung GPU Batched Switch, Door & Route-Level Evaluation
    # -------------------------------------------------------------------------
    t_p2 = time.perf_counter()
    sw_keys_ab = (
        "e_enc_ent_diff", "e_enc_fin_diff", "e_enc_total_diff",
        "e_strong_reas", "e_builtin_reas", "e_pub_reas",
        "e_open_flex", "e_pub_open", "e_everyday", "e_trivia_pub",
        "e_closed_real_ent", "e_closed_nonsense_ent",
        "e_closed_real_fin", "e_closed_nonsense_fin",
    )
    sw_keys_hold = (
        "e_enc_ent_diff", "e_enc_fin_diff", "e_enc_total_diff", "e_open_twins",
        "e_closed_real_ent", "e_closed_nonsense_ent",
        "e_closed_real_fin", "e_closed_nonsense_fin",
    )
    door_keys = ("gate_enc_diff", "gate_reas", "gate_open_flex", "up_enc_diff", "up_reas", "up_open_flex")
    route_keys = (
        "r1_enc_diff", "r2_enc_diff", "r1_reas", "r2_reas", "r1_open_flex", "r2_open_flex",
        "route_axis_enc", "route_axis_reas", "route_axis_open",
    )

    switches_all: Dict[str, Dict[str, torch.Tensor]] = {
        "half_a": {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in sw_keys_ab},
        "half_b": {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in sw_keys_ab},
        "holdout_only": {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in sw_keys_hold},
    }
    doors_all: Dict[str, Dict[str, torch.Tensor]] = {
        sp: {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in door_keys}
        for sp in ("half_a", "half_b")
    }
    routes_all: Dict[str, Any] = dict(half_a={}, half_b={}, route_cos=None)
    n_routes_loaded = 0

    for r in range(n_rungs):
        blk = text_model.layers[r]
        H_pa_r = torch.stack(pa_bank_lists[r], dim=0)  # (N_states, d)
        pa_bank_lists[r] = []  # free immediately!

        r_dict = _load_rung_routes(args.tree_dir, r)
        if r_dict is not None:
            if n_routes_loaded == 0:
                routes_all["half_a"] = {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in route_keys}
                routes_all["half_b"] = {k: torch.empty((n_rungs, M), dtype=torch.float32) for k in route_keys}
                routes_all["route_cos"] = torch.empty((n_rungs, M), dtype=torch.float32)
            n_routes_loaded += 1

        r_res = compute_rung_switch_door_route_targets(
            H_pa_bank=H_pa_r,
            index_groups=index_groups,
            post_norm_w=blk.post_attention_layernorm.weight.detach(),
            post_norm_eps=_get_norm_eps(blk.post_attention_layernorm),
            Wg=blk.mlp.gate_proj.weight.detach(),
            Wu=blk.mlp.up_proj.weight.detach(),
            Wd=blk.mlp.down_proj.weight.detach(),
            dev=dev,
            routes_dict=r_dict,
        )

        for sp in ("half_a", "half_b"):
            for k in sw_keys_ab:
                switches_all[sp][k][r] = r_res["switches"][sp][k]
            for k in door_keys:
                doors_all[sp][k][r] = r_res["doors"][sp][k]
            if r_dict is not None and n_routes_loaded == r + 1:
                for k in route_keys:
                    routes_all[sp][k][r] = r_res["routes"][sp][k]
        for k in sw_keys_hold:
            switches_all["holdout_only"][k][r] = r_res["switches"]["holdout_only"][k]
        if r_dict is not None and routes_all["route_cos"] is not None:
            routes_all["route_cos"][r] = r_res["route_cos"]

        del H_pa_r, r_dict, r_res
        gc.collect()

    routes_available = (n_routes_loaded == n_rungs)
    if not routes_available:
        routes_all = dict(half_a={}, half_b={}, route_cos=None)

    print(
        f"  [Pass 2 DONE] {n_rungs} rungs evaluated (routes_loaded={n_routes_loaded}/{n_rungs}) | "
        f"{time.perf_counter() - t_p2:.1f}s",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Pass 3: Compute Split-Half Oracle Ceilings, Save `ruler_targets.pt` & JSON
    # -------------------------------------------------------------------------
    ceilings, head_masks = compute_all_ceilings_and_census(
        heads_out, switches_all, doors_all, routes_all, n_rungs=n_rungs, early_end=early_end
    )

    pt_path = os.path.join(args.out_dir, "ruler_targets.pt")
    meta_dict = dict(
        model_path=args.model_path,
        tree_dir=args.tree_dir,
        benchmarks_dir=args.benchmarks_dir,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
        dtype=str(dtype),
        tf32_disabled=True,
        zero_random_seeds=True,
        n_rungs=n_rungs,
        early_end=early_end,
        M=M,
        total_switches=n_rungs * M,
        hidden_size=d,
        n_heads=n_heads,
        n_prompts_run=n_prompts_run,
        max_head_decomp_err=round(max_decomp_err_all, 6),
        routes_available=routes_available,
        public_suites_loaded=sorted(pub_suites.keys()),
        disjointness=disj_report,
        head_meta=head_meta,
    )

    pt_payload = dict(
        meta=meta_dict,
        heads=heads_out,
        head_masks=head_masks,
        switches=switches_all,
        doors=doors_all,
        routes=routes_all,
        ceilings=ceilings,
    )
    shard_mb = atomic_torch_save(pt_payload, pt_path, max_mb=80.0)

    # Compact head summary (top 15 Enc-specific, Open-copy, Placeholder on Full) for JSON inspection
    hf = heads_out["full"]
    def _top_heads_view(score_t: torch.Tensor, k: int = 15) -> List[Dict[str, Any]]:
        vals, idxs = torch.topk(score_t, k=min(k, n_heads), largest=True)
        rows = []
        for v, hi in zip(vals.tolist(), idxs.tolist()):
            hm = head_meta[hi]
            rows.append(dict(
                global_idx=hi, rung=hm["rung"], kind=hm["kind"], head=hm["local_head"],
                score=round(float(v), 4),
                push_closed_enc=round(float(hf["push_closed_enc"][hi]), 4),
                push_open_copy=round(float(hf["push_open_copy"][hi]), 4),
                push_strong_reas=round(float(hf["push_strong_reas"][hi]), 4),
                bm_entity=round(float(hf["bm_entity"][hi]), 3),
                bm_ctx_ans=round(float(hf["bm_ctx_ans"][hi]), 3),
                bm_punct=round(float(hf["bm_punct"][hi]), 3),
                bm_self=round(float(hf["bm_self"][hi]), 3),
            ))
        return rows

    json_out = dict(
        meta={k: v for k, v in meta_dict.items() if k != "head_meta"},
        ruler_targets_path=pt_path,
        ruler_targets_mb=round(shard_mb, 3),
        split_half_oracle_ceilings=ceilings,
        top15_enc_specific_heads=_top_heads_view(hf["enc_specific"], 15),
        top15_open_copy_heads=_top_heads_view(hf["open_specific"], 15),
        top15_placeholder_heads=_top_heads_view(hf["bm_punct"] + hf["bm_self"], 15),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    atomic_json_save(json_out, args.out_json)

    # Clean console summary of Real-Text Split-Half Oracle Ceilings
    print(f"\n[Phase 0 Ruler] DONE in {json_out['elapsed_sec']}s | saved {pt_path} ({shard_mb:.2f} MiB) & {args.out_json}", flush=True)
    print("  === REAL-TEXT SPLIT-HALF ORACLE CEILINGS (Half A -> Half B) ===", flush=True)
    print("  [HEADS]", flush=True)
    for k, v in ceilings["heads"].items():
        print(f"    {k:22s} | AUROC(A->B)={str(v['auroc_a_to_b']):6s} | AUROC(B->A)={str(v['auroc_b_to_a']):6s} | Spearman={str(v['spearman_ab']):6s} (n+={v['n_pos_half_b']}, n-={v['n_neg_half_b']})", flush=True)
    print("  [WHOLE SWITCHES]", flush=True)
    for k, v in ceilings["switches"].items():
        print(f"    {k:24s} | AUROC(A->B)={str(v['auroc_a_to_b']):6s} | Spearman={str(v['spearman_ab']):6s} | Sp(act)={str(v.get('spearman_active_ab')):6s}", flush=True)
    print("  [DOORS (Gate vs Up)]", flush=True)
    for k, v in ceilings["doors"].items():
        if "auroc_a_to_b" in v:
            print(f"    {k:26s} | AUROC(A->B)={str(v['auroc_a_to_b']):6s} | Spearman={str(v['spearman_ab']):6s}", flush=True)
    if ceilings["routes"].get("available"):
        print("  [ROUTES (Shared Dual-Purpose Switches)]", flush=True)
        for bname in ("all", "early", "late"):
            rv = ceilings["routes"][f"shared_route_pref_{bname}"]
            print(
                f"    band={bname:5s} | n_shared={rv['n_shared_eval']:6d} | n_dual_confirmed={rv['n_dual_route_confirmed']:5d} | "
                f"Voronoi AUROC={str(rv['voronoi_pref_gap_auroc_a_to_b']):6s} Sp={str(rv['voronoi_pref_gap_spearman_ab']):6s} | "
                f"Axis AUROC={str(rv['axis_proj_gap_auroc_a_to_b']):6s} Sp={str(rv['axis_proj_gap_spearman_ab']):6s}",
                flush=True,
            )
    print("  [SWITCH ROLE CENSUS]", flush=True)
    for bname in ("early", "late", "all"):
        rc = ceilings["switch_role_census"][bname]
        print(
            f"    band={bname:5s} | total={rc['n_total']:6d} | pure_enc={rc['n_pure_enc']:5d} ({100*rc['frac_pure_enc']:.1f}%) | "
            f"pure_reas={rc['n_pure_reas']:5d} ({100*rc['frac_pure_reas']:.1f}%) | pure_open={rc['n_pure_open']:5d} ({100*rc['frac_pure_open']:.1f}%) | "
            f"shared_er={rc['n_shared_enc_reas']:5d} | dual_route={rc['n_dual_route_shared']:5d}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 0: Non-Circular Grading Ruler & Real-Text Split-Half Oracle Ceiling")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--tree_dir", default="/tmp/gpu_scratch/whole_tree_qwen35_2b/natural_trails_union")
    ap.add_argument("--benchmarks_dir", default="research/reasoning_geometry/benchmarks")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/mesh_map_qwen35_2b")
    ap.add_argument("--out_json", default="research/reasoning_geometry/mesh_map/out/mesh_grading_ruler.json")
    ap.add_argument("--n_pub_per_suite", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU unit test (disjointness, AUROC/Spearman, D_c invariance, schema)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        run_smoke_unit_test(args.benchmarks_dir)
    else:
        run_full_ruler(args)


if __name__ == "__main__":
    main()
