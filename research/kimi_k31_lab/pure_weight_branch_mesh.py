#!/usr/bin/env python3
"""Pure-Weight Branch-Mesh Operators, Coordinates & Inside-Expert Micro-Census (`pure_weight_branch_mesh.py`).

1-to-1 unification of `mesh_core.py` + `unified_mesh_compiler.py` into Kimi K3.1 Pro's
`3584`-dim LatentMoE + `7168`-dim AttnRes Spine geometry:
  - ZERO external prompts, ZERO forward passes, ZERO scipy, ZERO safetensors/transformers at top level.
  - ZERO arbitrary constants, ZERO random seeds (`0.0` bit-for-bit determinism, `TF32=False`).
  - Exact standard RMSNorm folding (`* weight`, NEVER `1.0 + weight`).
  - Exact KDA `A_log[:H]` narrowing quirk and unified KDA + Gated DSA head door extraction.
  - Streamed 2-pass expert processing (`expert_batch_size=32`) with `float64` Grams & canonicalized
    row reductions for bounded VRAM (`< 4 GiB`) and exact `0.0` internal switch-permutation invariance.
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mxfp4_ops import dequantize_mxfp4_batch  # noqa: E402
from kimi_layer_engine import DSA_LAYERS_0IDX, KimiK31Config  # noqa: E402


# =============================================================================
# 0. Exact Determinism, Precision Gating, I/O, and Zero-Scipy Rank Statistics
# =============================================================================
HEAD_REQUIRED_COORDS: Tuple[str, ...] = (
    "cloud_memory_score",
    "open_copy_score",
    "placeholder_score",
    "entity_bookmark_score",
    "control_bus_score",
    "enc_vs_open_score",
    "enc_vs_placeholder_score",
    "enc_vs_reas_score",
)

SWITCH_REQUIRED_COORDS: Tuple[str, ...] = (
    "act1_entity_cloud_score",
    "act2_assoc_exit_cloud_score",
    "cloud_unified_score",
    "strong_path_score",
    "flex_open_path_score",
    "door_cloud_vs_path_score",
    "path_vs_cloud_score",
    "is_dual_route_strength",
)

EXPERT_REQUIRED_COORDS: Tuple[str, ...] = (
    "trunk_in_score",
    "trunk_out_score",
    "branch_chain_score",
    "h2e_reasoning_vs_memory_score",
    "act2_deadend_exit_score",
    "act1_input_pin_score",
    "door_w1_vs_w3_score",
    "inside_expert_purity_ratio",
    "trunk_reasoning_branch_score",
    "deadend_cloud_leaf_score",
)


def set_exact_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (`sm_80+` & `is_bf16_supported`), else fp16/fp32."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def clone_tensors_recursive(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, dict):
        return {k: clone_tensors_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_tensors_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_tensors_recursive(v) for v in obj)
    return obj


def atomic_torch_save(payload: Any, path: Union[str, Path], max_mb: float = 80.0) -> float:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = clone_tensors_recursive(payload)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_bm_", suffix=".pt", dir=str(out_path.parent))
    os.close(fd)
    try:
        torch.save(clean, tmp)
        mb = os.path.getsize(tmp) / (1024.0 * 1024.0)
        if mb >= max_mb:
            raise RuntimeError(f"Shard {out_path} size {mb:.2f} MiB exceeds cap {max_mb:.1f} MiB!")
        os.replace(tmp, str(out_path))
        return mb
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_json_save(payload: Any, path: Union[str, Path]) -> float:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_bm_", suffix=".json", dir=str(out_path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        mb = os.path.getsize(tmp) / (1024.0 * 1024.0)
        os.replace(tmp, str(out_path))
        return mb
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact vectorized 1-based average ranks with full tie handling in O(N log N) (zero scipy)."""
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


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation in pure NumPy (zero scipy)."""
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
    if den < 1e-18:
        return 0.0
    return float(np.clip(np.dot(ra, rb) / den, -1.0, 1.0))


def binary_auroc(scores: np.ndarray, labels_pos: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC in pure NumPy (zero scipy)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels_pos, dtype=bool).reshape(-1)
    mask = np.isfinite(s)
    s = s[mask]
    y = y[mask]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = average_ranks(s)
    u = float(r[y].sum()) - 0.5 * n_pos * (n_pos + 1)
    return float(np.clip(u / (float(n_pos) * float(n_neg)), 0.0, 1.0))


def _z_rank(arr: np.ndarray) -> np.ndarray:
    """Exact Van der Waerden normal-score rank standardization `Phi^{-1}(rank / (N + 1))` (zero scipy).

    Computes `mu` and `sd` from sorted `z` so output is strictly permutation-equivariant to `0.0`!
    """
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
    z_sorted = np.sort(z)
    mu = float(np.mean(z_sorted))
    sd = float(np.std(z_sorted))
    if sd <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    return (z - mu) / sd


def _rank_sum_equal(
    feat_map: Dict[str, np.ndarray],
    terms: Sequence[Tuple[str, float]],
    n_items: int,
    fallback_map: Optional[Dict[str, np.ndarray]] = None,
    fallback_terms: Optional[Sequence[Tuple[str, float]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Equal-weight rank-standardized sum `mean_k z_rank(sgn_k * x_k)`."""
    acc = np.zeros(n_items, dtype=np.float64)
    used: List[str] = []
    for fname, sgn in terms:
        arr = feat_map.get(fname)
        if arr is None or arr.size != n_items:
            continue
        z = _z_rank(float(sgn) * np.asarray(arr, dtype=np.float64))
        if float(np.std(np.sort(z))) > 1e-12:
            acc += z
            used.append(f"{'+' if sgn >= 0 else '-'}{fname}")

    if not used and fallback_map is not None and fallback_terms is not None:
        return _rank_sum_equal(fallback_map, fallback_terms, n_items)

    if used:
        acc /= float(len(used))
    return acc.astype(np.float32), used


def _sorted_row_mean(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact permutation-invariant row mean (`float64` sorted along last dim)."""
    return torch.sort(x.double(), dim=-1).values.mean(dim=-1)


def _canonical_row_order(W: torch.Tensor) -> torch.Tensor:
    """Deterministic row permutation order for `W [R, D]` so `W^T W` is `0.0` Pi-invariant."""
    R, D = int(W.shape[0]), int(W.shape[1])
    if R <= 1:
        return torch.arange(R, device=W.device, dtype=torch.long)
    idx = torch.arange(D, device=W.device, dtype=torch.float64)
    k1_proj = torch.cos(0.37 * idx + 0.13).to(dtype=W.dtype)
    k2_proj = torch.sin(0.73 * idx + 0.41).to(dtype=W.dtype)
    k1 = W @ k1_proj
    k2 = W @ k2_proj
    order = torch.argsort(k2, stable=True)
    order = order[torch.argsort(k1[order], stable=True)]
    return order


def _canonicalize_batched_rows(W: torch.Tensor) -> torch.Tensor:
    """Canonicalize row order independently per batch item for `[B, R, D]` (`0.0` Pi-invariant)."""
    B, R, D = int(W.shape[0]), int(W.shape[1]), int(W.shape[2])
    if R <= 1:
        return W
    idx = torch.arange(D, device=W.device, dtype=torch.float64)
    k1_proj = torch.cos(0.37 * idx + 0.13).to(dtype=W.dtype)
    k2_proj = torch.sin(0.73 * idx + 0.41).to(dtype=W.dtype)
    k1 = W @ k1_proj  # [B, R]
    k2 = W @ k2_proj  # [B, R]
    o2 = torch.argsort(k2, dim=1, stable=True)
    k1_s2 = torch.gather(k1, 1, o2)
    o1 = torch.argsort(k1_s2, dim=1, stable=True)
    order = torch.gather(o2, 1, o1)
    return torch.gather(W, 1, order.unsqueeze(-1).expand(B, R, D))


# =============================================================================
# 1. Exact Gauge-Invariant Gram & Head Operators (FP32 matmul + float64 tr == d)
# =============================================================================
def unit_row_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    """Exact `D_c`, `Pi` invariant (`0.0` via row canonicalization) & `Q`-equivariant `(d, d)` Gram (`tr == d`)."""
    Wf = W.to(dtype=torch.float64)
    norms = Wf.norm(dim=1, keepdim=True)
    valid = norms.squeeze(1) > 1e-18
    if not bool(valid.any()):
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    Wu = (Wf[valid] / norms[valid].clamp_min(1e-18)).float()
    del Wf, norms, valid
    order = _canonical_row_order(Wu)
    Wu = Wu.index_select(0, order)
    G = (Wu.T @ Wu).double() * (float(d) / float(Wu.shape[0]))
    return 0.5 * (G + G.T)


def unit_col_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    """Exact `D_c`, `Pi` invariant `(d, d)` unit-column Gram (`tr == d`)."""
    return unit_row_gram(W.T, d)


def frob_gram_from_cols(W_cols: torch.Tensor, d: int) -> torch.Tensor:
    """For `(d, k)` column matrix `W_cols`, compute Frobenius-normalized `W W^T` with `tr == d`."""
    Wf = W_cols.to(dtype=torch.float32)
    n2 = float(Wf.pow(2).sum(dtype=torch.float64).item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf @ Wf.T).double() * (float(d) / n2)
    return 0.5 * (G + G.T)


def frob_gram_from_rows(W_rows: torch.Tensor, d: int) -> torch.Tensor:
    """For `(k, d)` row matrix `W_rows`, compute Frobenius-normalized `W^T W` with `tr == d`."""
    Wf = W_rows.to(dtype=torch.float32)
    n2 = float(Wf.pow(2).sum(dtype=torch.float64).item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf.T @ Wf).double() * (float(d) / n2)
    return 0.5 * (G + G.T)


@torch.no_grad()
def compute_chunked_vocab_gram(
    W_vocab: torch.Tensor,
    dev: torch.device,
    col_scale: Optional[torch.Tensor] = None,
    chunk: int = 16384,
) -> torch.Tensor:
    """Compute exact `(D, D)` float64 normalized Gram `W_eff^T W_eff` (`tr == D`) in bounded VRAM."""
    V, D = int(W_vocab.shape[0]), int(W_vocab.shape[1])
    scale = col_scale.to(device=dev, dtype=torch.float32).unsqueeze(0) if col_scale is not None else None
    G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        wb = W_vocab[st:ed].to(device=dev, dtype=torch.float32)
        if scale is not None:
            wb = wb * scale
        G.add_((wb.T @ wb).double())
        del wb
    G = 0.5 * (G + G.T)
    tr = float(G.diagonal().sum().item())
    if tr > 1e-24:
        G.mul_(float(D) / tr)
    return G


@torch.no_grad()
def _factor_psd_gram_f32(
    G_f64: Optional[torch.Tensor],
    rel_tol: float = 1e-12,
) -> Optional[Tuple[str, torch.Tensor]]:
    """Factor PSD `[D, D]` float64 Gram into `("factor", M_f32 [r, D])` when `r < 0.85 * D`,
    else `("full", G_f32 [D, D])` (`||w @ M.T||_2^2 == w^T G w` identically).
    """
    if G_f64 is None:
        return None
    D = int(G_f64.shape[0])
    Gs = 0.5 * (G_f64 + G_f64.T)
    evals, evecs = torch.linalg.eigh(Gs)
    max_ev = float(evals[-1].item()) if D > 0 else 0.0
    if max_ev <= 1e-24:
        return ("zero", torch.empty((0, D), dtype=torch.float32, device=G_f64.device))
    keep = evals > (rel_tol * max_ev)
    r = int(keep.sum().item())
    if r == 0:
        return ("zero", torch.empty((0, D), dtype=torch.float32, device=G_f64.device))
    if r < int(0.85 * D):
        M = (evecs[:, keep] * evals[keep].clamp_min(0.0).sqrt()).T.float().contiguous()
        return ("factor", M)
    return ("full", Gs.float().contiguous())


@torch.no_grad()
def compute_head_copy_id(O: torch.Tensor, V: torch.Tensor) -> float:
    """Exact symmetry-invariant OV copy retention: `tr(W_O W_V) / (sqrt(d_v) * ||W_O W_V||_F)`."""
    Od = O.double()   # (D, d_v)
    Vd = V.double()   # (d_v, D)
    dv = float(Od.shape[1])
    tr_ov = float((Vd @ Od).diagonal().sum().item())
    Go = Od.T @ Od    # (d_v, d_v)
    Gv = Vd @ Vd.T    # (d_v, d_v)
    frob_sq = float((Go * Gv).sum().item())
    if frob_sq <= 1e-30:
        return 0.0
    return float(max(-1.0, min(1.0, tr_ov / (math.sqrt(dv) * math.sqrt(frob_sq)))))


@torch.no_grad()
def compute_head_qk_self_align(Q_mat: torch.Tensor, K_mat: torch.Tensor) -> Tuple[float, float]:
    """Exact QK self-alignment invariants (`qk_self_align`, `qk_frob_cos`)."""
    Qd = Q_mat.double()
    Kd = K_mat.double()
    dk = float(Qd.shape[0])
    tr_qk = float((Qd * Kd).sum().item())
    Gq = Qd @ Qd.T
    Gk = Kd @ Kd.T
    frob_b = math.sqrt(max(0.0, float((Gq * Gk).sum().item())))
    qk_self = float(max(-1.0, min(1.0, tr_qk / (math.sqrt(dk) * frob_b)))) if frob_b > 1e-18 else 0.0
    nq = float(Qd.norm().item())
    nk = float(Kd.norm().item())
    qk_cos = float(max(-1.0, min(1.0, tr_qk / (nq * nk)))) if (nq > 1e-18 and nk > 1e-18) else 0.0
    return qk_self, qk_cos


@torch.no_grad()
def compute_write_erank(O: torch.Tensor) -> float:
    """Exact participation ratio effective rank of `W_O` normalized by `d_v` in `(0, 1]`."""
    Od = O.double()
    dv = float(Od.shape[1])
    Go = Od.T @ Od
    evals = torch.linalg.eigvalsh(0.5 * (Go + Go.T)).clamp_min(0.0)
    s1 = float(evals.sum().item())
    s2 = float(evals.pow(2).sum().item())
    if s2 <= 1e-30:
        return 0.0
    pr = (s1 * s1) / s2
    return float(max(0.0, min(1.0, pr / dv)))


@torch.no_grad()
def _effective_rank_from_gram(gram: torch.Tensor) -> float:
    """Exact Roy-Vetterli spectral entropy effective rank from a PSD matrix (float64)."""
    evals = torch.linalg.eigvalsh(0.5 * (gram.double() + gram.double().T)).clamp(min=0.0)
    tot = float(evals.sum().item())
    if tot <= 1e-30:
        return 0.0
    p = evals / tot
    p = p[p > 1e-30]
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


# =============================================================================
# 2. Kimi K3.1 Pro Unified KDA & Gated DSA Door Extraction
# =============================================================================
def _is_dsa_from_weights(spine_w: Dict[str, torch.Tensor], layer_idx: int, cfg: KimiK31Config) -> bool:
    sa = f"language_model.model.layers.{layer_idx}.self_attn"
    if f"{sa}.q_a_proj.weight" in spine_w:
        return True
    if f"{sa}.b_proj.weight" in spine_w:
        return False
    return cfg.is_dsa_layer(layer_idx)


@torch.no_grad()
def _extract_kimi_head_doors(
    spine_w: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    dev: torch.device,
) -> Dict[str, Any]:
    """Extract folded attention door tensors for Layer `layer_idx` (KDA or Gated DSA).

    Uses Kimi standard RMSNorm folding (`* weight`, NEVER `1.0 + weight`) and KDA `A_log[:nH]`.
    Returns tensors in `float32` on `dev`:
      `Q, K, V, Q_signed, K_signed, V_signed, V_dc, gate, O, beta, alpha, alpha_0, conv_lag0_frac, is_dsa`
    """
    pre = f"language_model.model.layers.{layer_idx}"
    sa = f"{pre}.self_attn"
    g_in = spine_w[f"{pre}.input_layernorm.weight"].to(device=dev, dtype=torch.float32)
    H_dim = int(g_in.shape[0])
    is_dsa = _is_dsa_from_weights(spine_w, layer_idx, cfg)

    if not is_dsa:
        D_hd = int(spine_w[f"{sa}.o_norm.weight"].shape[0])
        nH = int(spine_w[f"{sa}.b_proj.weight"].shape[0])

        q_w = spine_w[f"{sa}.q_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
        k_w = spine_w[f"{sa}.k_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
        v_w = spine_w[f"{sa}.v_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
        g_w = spine_w[f"{sa}.g_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)

        wc_q = spine_w[f"{sa}.q_conv1d.weight"].to(device=dev, dtype=torch.float32)
        wc_k = spine_w[f"{sa}.k_conv1d.weight"].to(device=dev, dtype=torch.float32)
        wc_v = spine_w[f"{sa}.v_conv1d.weight"].to(device=dev, dtype=torch.float32)
        if wc_q.ndim == 3:
            wc_q = wc_q[:, 0, :]
            wc_k = wc_k[:, 0, :]
            wc_v = wc_v[:, 0, :]

        cg_q = wc_q.norm(dim=-1).clamp_min(1e-12)
        cg_k = wc_k.norm(dim=-1).clamp_min(1e-12)
        cg_v = wc_v.norm(dim=-1).clamp_min(1e-12)

        Q = (q_w * cg_q.unsqueeze(1)).view(nH, D_hd, H_dim)
        K = (k_w * cg_k.unsqueeze(1)).view(nH, D_hd, H_dim)
        V = (v_w * cg_v.unsqueeze(1)).view(nH, D_hd, H_dim)

        Q_signed = (q_w * wc_q[:, -1].unsqueeze(1)).view(nH, D_hd, H_dim)
        K_signed = (k_w * wc_k[:, -1].unsqueeze(1)).view(nH, D_hd, H_dim)
        V_signed = (v_w * wc_v[:, -1].unsqueeze(1)).view(nH, D_hd, H_dim)
        V_dc = (v_w * wc_v.sum(dim=-1).unsqueeze(1)).view(nH, D_hd, H_dim)

        lag_q = (wc_q[:, -1].pow(2) / wc_q.pow(2).sum(dim=-1).clamp_min(1e-18)).view(nH, D_hd).mean(dim=-1)
        lag_k = (wc_k[:, -1].pow(2) / wc_k.pow(2).sum(dim=-1).clamp_min(1e-18)).view(nH, D_hd).mean(dim=-1)
        lag_v = (wc_v[:, -1].pow(2) / wc_v.pow(2).sum(dim=-1).clamp_min(1e-18)).view(nH, D_hd).mean(dim=-1)
        conv_lag0_frac = ((lag_q + lag_k + lag_v) / 3.0).contiguous()

        b_w = spine_w[f"{sa}.b_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
        beta = b_w.view(nH, 1, H_dim)

        fa_w = spine_w[f"{sa}.f_a_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)  # [D_hd, H]
        fb_w = spine_w[f"{sa}.f_b_proj.weight"].to(device=dev, dtype=torch.float32).view(nH, D_hd, D_hd)
        alpha = torch.bmm(fb_w, fa_w.unsqueeze(0).expand(nH, -1, -1))  # [nH, D_hd, H]

        A_log = spine_w[f"{sa}.A_log"].to(device=dev, dtype=torch.float32).reshape(-1)[:nH]
        dt_b = spine_w[f"{sa}.dt_bias"].to(device=dev, dtype=torch.float32).view(nH, D_hd)
        g0 = float(cfg.kda_gate_lower_bound) * torch.sigmoid(torch.exp(A_log).unsqueeze(-1) * dt_b)
        alpha_0 = torch.exp(g0).mean(dim=-1).contiguous()

        gate = g_w.view(nH, D_hd, H_dim)
        o_norm_w = spine_w[f"{sa}.o_norm.weight"].to(device=dev, dtype=torch.float32)
        o_w = spine_w[f"{sa}.o_proj.weight"].to(device=dev, dtype=torch.float32)
        O = o_w.view(H_dim, nH, D_hd).permute(1, 0, 2) * o_norm_w.view(1, 1, D_hd)

        return {
            "is_dsa": False,
            "num_heads": nH,
            "head_dim": D_hd,
            "Q": Q,
            "K": K,
            "V": V,
            "Q_signed": Q_signed,
            "K_signed": K_signed,
            "V_signed": V_signed,
            "V_dc": V_dc,
            "gate": gate,
            "beta": beta,
            "alpha": alpha,
            "O": O.contiguous(),
            "alpha_0": alpha_0,
            "conv_lag0_frac": conv_lag0_frac,
        }

    # Gated DSA (MLA + output gate, skip_rope=True)
    D_v = int(cfg.v_head_dim)
    g_w_raw = spine_w[f"{sa}.g_proj.weight"].to(device=dev, dtype=torch.float32)
    nH = int(g_w_raw.shape[0]) // D_v
    qb_w = spine_w[f"{sa}.q_b_proj.weight"].to(device=dev, dtype=torch.float32)
    kvb_w = spine_w[f"{sa}.kv_b_proj.weight"].to(device=dev, dtype=torch.float32)
    D_qk = int(qb_w.shape[0]) // nH
    D_kv_out = int(kvb_w.shape[0]) // nH
    D_nope = D_kv_out - D_v
    D_rope = D_qk - D_nope

    qa_w = spine_w[f"{sa}.q_a_proj.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
    g_qa = spine_w[f"{sa}.q_a_layernorm.weight"].to(device=dev, dtype=torch.float32)
    Q = ((qb_w * g_qa.unsqueeze(0)) @ qa_w).view(nH, D_qk, H_dim)

    kva_w = spine_w[f"{sa}.kv_a_proj_with_mqa.weight"].to(device=dev, dtype=torch.float32) * g_in.unsqueeze(0)
    kv_lora = int(kva_w.shape[0]) - D_rope
    W_kvc, W_kpe = torch.split(kva_w, [kv_lora, D_rope], dim=0)
    g_kv = spine_w[f"{sa}.kv_a_layernorm.weight"].to(device=dev, dtype=torch.float32)
    KV = ((kvb_w * g_kv.unsqueeze(0)) @ W_kvc).view(nH, D_nope + D_v, H_dim)
    K_nope, V = torch.split(KV, [D_nope, D_v], dim=1)
    K = torch.cat([K_nope, W_kpe.unsqueeze(0).expand(nH, -1, -1)], dim=1).contiguous()

    gate = (g_w_raw * g_in.unsqueeze(0)).view(nH, D_v, H_dim)
    o_w = spine_w[f"{sa}.o_proj.weight"].to(device=dev, dtype=torch.float32)
    O = o_w.view(H_dim, nH, D_v).permute(1, 0, 2).contiguous()

    return {
        "is_dsa": True,
        "num_heads": nH,
        "head_dim": D_v,
        "Q": Q,
        "K": K,
        "V": V,
        "Q_signed": Q,
        "K_signed": K,
        "V_signed": V,
        "V_dc": V,
        "gate": gate,
        "beta": None,
        "alpha": None,
        "O": O,
        "alpha_0": torch.ones(nH, dtype=torch.float32, device=dev),
        "conv_lag0_frac": torch.ones(nH, dtype=torch.float32, device=dev),
    }


# =============================================================================
# 3. Pure-Weight Head & Shared-Switch Coordinates
# =============================================================================
HEAD_TIERA_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "cloud_memory_score": [
        ("o_lm_subspace_top16", +1.0),
        ("o_lm_subspace_kurt", +1.0),
        ("vo_exit_align", +1.0),
        ("conv_lag0_frac", -1.0),
        ("o_gate_dn_align", +1.0),
        ("h2h_in_mean", -1.0),
    ],
    "open_copy_score": [
        ("write_erank", +1.0),
        ("v_erank", +1.0),
        ("qk_self_align", +1.0),
        ("copy_id", +1.0),
        ("conv_lag0_frac", +1.0),
        ("o_lm_subspace_kurt", -1.0),
        ("h2h_control_bus_in", -1.0),
    ],
    "placeholder_score": [
        ("qk_self_align", +1.0),
        ("alpha_0", -1.0),
        ("h2h_out_minus_in", +1.0),
        ("h2h_in_mean", -1.0),
        ("o_lm_subspace_top16", -1.0),
    ],
    "control_bus_score": [
        ("write_erank", -1.0),
        ("v_erank", -1.0),
        ("h2h_control_bus_out", +1.0),
        ("h2h_to_q_out", +1.0),
        ("h2h_to_k_out", +1.0),
    ],
    "entity_bookmark_score": [
        ("v_emb_subspace_top16", +1.0),
        ("v_embed_align", +1.0),
        ("h2h_control_bus_out", -1.0),
        ("alpha_0", +1.0),
    ],
    "enc_vs_open_score": [
        ("o_lm_subspace_top16", +1.0),
        ("o_lm_subspace_kurt", +1.0),
        ("vo_exit_align", +1.0),
        ("conv_lag0_frac", -1.0),
        ("qk_self_align", -1.0),
        ("copy_id", -1.0),
    ],
    "enc_vs_placeholder_score": [
        ("alpha_0", +1.0),
        ("o_lm_subspace_top16", +1.0),
        ("o_lm_subspace_kurt", +1.0),
        ("h2h_to_k_out", -1.0),
        ("o_gate_dn_align", +1.0),
    ],
    "enc_vs_reas_score": [
        ("o_lm_subspace_top16", +1.0),
        ("write_erank", +1.0),
        ("vo_exit_align", +1.0),
        ("h2h_in_mean", -1.0),
        ("h2h_control_bus_in", -1.0),
        ("h2h_to_q_out", -1.0),
    ],
}

SWITCH_TIERA_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "act1_entity_cloud_score": [
        ("wg_embed_align_static", +1.0),
        ("wu_embed_align_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("exit_spikiness_max_rms", +1.0),
    ],
    "act2_assoc_exit_cloud_score": [
        ("door_ug_asym_static", +1.0),
        ("wd_exit_align_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("exit_kurtosis_static", +1.0),
    ],
    "cloud_unified_score": [
        ("door_ug_asym_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("wd_exit_align_static", +1.0),
        ("wg_embed_align_static", +1.0),
    ],
    "strong_path_score": [
        ("door_ug_asym_static", -1.0),
        ("w_gate_up_abs_cos", +1.0),
        ("wd_exit_align_static", -1.0),
        ("wg_embed_align_static", -1.0),
    ],
    "flex_open_path_score": [
        ("door_ug_asym_static", -1.0),
        ("w_gate_up_abs_cos", +1.0),
        ("wg_embed_align_static", -1.0),
    ],
    "door_cloud_vs_path_score": [
        ("door_ug_asym_static", -1.0),
        ("door_self_gram_ratio_static", +1.0),
    ],
}


@torch.no_grad()
def _dict_specificity_stats_vecs(
    query_vecs: torch.Tensor,
    dict_w: torch.Tensor,
    dev: torch.device,
    *,
    col_scale: Optional[torch.Tensor] = None,
    vocab_chunk: int = 16384,
    topk: int = 16,
) -> Dict[str, np.ndarray]:
    """Chunked cosine-tail specificity of `query_vecs [N, H]` against `[V, H]` dictionary."""
    q_unit = F.normalize(query_vecs.to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=1e-12)
    N = int(q_unit.shape[0])
    V = int(dict_w.shape[0])
    k_eff = min(int(topk), V)
    top_vals = torch.full((N, k_eff), -2.0, dtype=torch.float32, device=dev)
    sum_abs = torch.zeros(N, dtype=torch.float64, device=dev)
    sum_c2 = torch.zeros(N, dtype=torch.float64, device=dev)
    sum_c4 = torch.zeros(N, dtype=torch.float64, device=dev)
    scale = col_scale.to(device=dev, dtype=torch.float32).unsqueeze(0) if col_scale is not None else None

    for st in range(0, V, vocab_chunk):
        ed = min(V, st + vocab_chunk)
        wb = dict_w[st:ed].to(device=dev, dtype=torch.float32)
        if scale is not None:
            wb = wb * scale
        wb_unit = F.normalize(wb, p=2, dim=-1, eps=1e-12)
        c = q_unit @ wb_unit.T
        sum_abs.add_(c.abs().sum(dim=-1, dtype=torch.float64))
        c2 = c * c
        sum_c2.add_(c2.sum(dim=-1, dtype=torch.float64))
        sum_c4.add_((c2 * c2).sum(dim=-1, dtype=torch.float64))
        cand = torch.topk(c, k=min(k_eff, int(c.shape[1])), dim=-1).values
        top_vals = torch.topk(torch.cat([top_vals, cand], dim=-1), k=k_eff, dim=-1).values
        del wb, wb_unit, c, c2, cand

    mean_abs = (sum_abs / float(max(1, V))).float()
    m2 = (sum_c2 / float(max(1, V))).clamp_min(1e-24)
    kurt = ((sum_c4 / float(max(1, V))) / (m2 * m2)).float()
    return {
        "max_cos": top_vals[:, 0].cpu().numpy().astype(np.float32),
        "top16_mean_cos": top_vals.mean(dim=-1).cpu().numpy().astype(np.float32),
        "mean_abs_cos": mean_abs.cpu().numpy().astype(np.float32),
        "kurtosis": kurt.cpu().numpy().astype(np.float32),
    }


@torch.no_grad()
def _subspace_vocab_sharpness(
    mats: torch.Tensor,  # [nH, D_sub, H] (rows are subspace axes, e.g. O^T or V)
    dict_w: torch.Tensor,
    dev: torch.device,
    *,
    col_scale: Optional[torch.Tensor] = None,
    vocab_chunk: int = 16384,
    topk: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gauge-exact `Q` and `U_v` invariant subspace vocab sharpness:
    `s_v = ||W_unit[v] @ M_h^T||_2 / ||M_h||_F`.
    Returns `(top16_mean, kurtosis)` each `[nH]` float32.
    """
    nH, d_sub, H_dim = int(mats.shape[0]), int(mats.shape[1]), int(mats.shape[2])
    V = int(dict_w.shape[0])
    k_eff = min(int(topk), V)
    mats_f32 = mats.float()
    frob = mats_f32.pow(2).sum(dim=(1, 2), dtype=torch.float64).sqrt().clamp_min(1e-18)  # [nH]
    mats_norm = mats_f32 / frob.float().view(nH, 1, 1)  # [nH, d_sub, H_dim]
    M_T = mats_norm.reshape(nH * d_sub, H_dim).T.contiguous()    # [H_dim, nH * d_sub]
    del mats_f32, mats_norm

    top_vals = torch.full((nH, k_eff), -1.0, dtype=torch.float32, device=dev)
    sum_s2 = torch.zeros(nH, dtype=torch.float64, device=dev)
    sum_s4 = torch.zeros(nH, dtype=torch.float64, device=dev)
    scale = col_scale.to(device=dev, dtype=torch.float32).unsqueeze(0) if col_scale is not None else None

    for st in range(0, V, vocab_chunk):
        ed = min(V, st + vocab_chunk)
        wb = dict_w[st:ed].to(device=dev, dtype=torch.float32)
        if scale is not None:
            wb = wb * scale
        wb_unit = F.normalize(wb, p=2, dim=-1, eps=1e-12)  # [Vc, H_dim]
        proj = (wb_unit @ M_T).view(ed - st, nH, d_sub)     # [Vc, nH, d_sub]
        s2 = proj.pow(2).sum(dim=-1, dtype=torch.float64)   # [Vc, nH]
        s = s2.clamp_min(0.0).sqrt().float()                # [Vc, nH]
        sum_s2.add_(s2.sum(dim=0))
        sum_s4.add_(s2.pow(2).sum(dim=0))
        cand = torch.topk(s.T, k=min(k_eff, ed - st), dim=-1).values  # [nH, k_c]
        top_vals = torch.topk(torch.cat([top_vals, cand], dim=-1), k=k_eff, dim=-1).values
        del wb, wb_unit, proj, s2, s, cand

    m2 = (sum_s2 / float(max(1, V))).clamp_min(1e-24)
    kurt = ((sum_s4 / float(max(1, V))) / (m2 * m2)).float()
    return top_vals.mean(dim=-1).cpu().numpy().astype(np.float32), kurt.cpu().numpy().astype(np.float32)


@torch.no_grad()
def _enrichment_matrix(
    A_list: torch.Tensor,  # [n_dst, d_a, H]
    O_list: torch.Tensor,  # [n_src, H, d_o]
) -> np.ndarray:
    """Exact gauge-invariant enrichment `[n_src, n_dst]`:
    `sqrt(H) * ||A_dst @ O_src||_F / (||A_dst||_F * ||O_src||_F)`.
    """
    n_dst, d_a, H_dim = A_list.shape
    n_src, _, d_o = O_list.shape
    Af = A_list.float()
    Of = O_list.float()
    na = Af.pow(2).sum(dim=(1, 2), dtype=torch.float64).sqrt().clamp_min(1e-18)  # [n_dst]
    no = Of.pow(2).sum(dim=(1, 2), dtype=torch.float64).sqrt().clamp_min(1e-18)  # [n_src]
    # [n_dst*d_a, H] @ [H, n_src*d_o] -> [n_dst, d_a, n_src, d_o]
    prod = (Af.reshape(n_dst * d_a, H_dim) @ Of.permute(1, 0, 2).reshape(H_dim, n_src * d_o))
    prod = prod.view(n_dst, d_a, n_src, d_o)
    frob = prod.pow(2).sum(dim=(1, 3), dtype=torch.float64).sqrt().T  # [n_src, n_dst]
    enr = math.sqrt(float(H_dim)) * frob / (no.unsqueeze(1) * na.unsqueeze(0))
    return enr.cpu().numpy()


@torch.no_grad()
def _compute_head_coords(
    layer_idx: int,
    doors_curr: Dict[str, Any],
    doors_prev: Optional[Dict[str, Any]],
    doors_next: Optional[Dict[str, Any]],
    spine_next: Optional[Dict[str, torch.Tensor]],
    W_emb_hw: torch.Tensor,
    W_lm_hw: torch.Tensor,
    final_norm_w: torch.Tensor,
    G_exit_hw: torch.Tensor,
    G_embed_hw: torch.Tensor,
    H_dim: int,
    dev: torch.device,
    vocab_chunk: int = 16384,
) -> Dict[str, np.ndarray]:
    nH = int(doors_curr["num_heads"])
    copy_id = np.zeros(nH, dtype=np.float32)
    copy_id_dc = np.zeros(nH, dtype=np.float32)
    qk_self_align = np.zeros(nH, dtype=np.float32)
    qk_frob_cos = np.zeros(nH, dtype=np.float32)
    write_erank = np.zeros(nH, dtype=np.float32)
    o_erank = np.zeros(nH, dtype=np.float32)
    v_erank = np.zeros(nH, dtype=np.float32)
    vo_exit_align = np.zeros(nH, dtype=np.float32)
    v_embed_align = np.zeros(nH, dtype=np.float32)
    o_gate_dn_align = np.zeros(nH, dtype=np.float32)
    o_up_dn_align = np.zeros(nH, dtype=np.float32)

    # Next-layer shared expert door Grams (if spine_next is available)
    G_gate_n = None
    G_up_n = None
    if spine_next is not None:
        pre_n = f"language_model.model.layers.{layer_idx + 1}"
        g_post_n = spine_next[f"{pre_n}.post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32)
        if f"{pre_n}.block_sparse_moe.shared_experts.gate_proj.weight" in spine_next:
            W_g_n = spine_next[f"{pre_n}.block_sparse_moe.shared_experts.gate_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
            W_u_n = spine_next[f"{pre_n}.block_sparse_moe.shared_experts.up_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
        else:
            W_g_n = spine_next[f"{pre_n}.mlp.gate_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
            W_u_n = spine_next[f"{pre_n}.mlp.up_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
        G_gate_n = unit_row_gram(W_g_n, H_dim)
        G_up_n = unit_row_gram(W_u_n, H_dim)
        del W_g_n, W_u_n, g_post_n

    G_exit_f32 = G_exit_hw.float()
    G_embed_f32 = G_embed_hw.float()
    G_gate_n_f32 = G_gate_n.float() if G_gate_n is not None else None
    G_up_n_f32 = G_up_n.float() if G_up_n is not None else None

    O_top1_list = []
    for h in range(nH):
        O_h_f32 = doors_curr["O"][h]
        V_m_f32 = doors_curr["V"][h]
        O_h = O_h_f32.double()
        V_m = V_m_f32.double()
        V_s = doors_curr["V_signed"][h].double()
        V_dc = doors_curr["V_dc"][h].double()
        Q_s = doors_curr["Q_signed"][h].double()
        K_s = doors_curr["K_signed"][h].double()

        copy_id[h] = compute_head_copy_id(O_h, V_s)
        copy_id_dc[h] = compute_head_copy_id(O_h, V_dc)
        qks, qkc = compute_head_qk_self_align(Q_s, K_s)
        qk_self_align[h] = qks
        qk_frob_cos[h] = qkc
        write_erank[h] = compute_write_erank(O_h)

        Go_h = O_h.T @ O_h
        Gv_h = V_m @ V_m.T
        o_erank[h] = _effective_rank_from_gram(Go_h)
        v_erank[h] = _effective_rank_from_gram(Gv_h)

        # Principal write vector for stage1 comparability telemetry
        _, ev_o = torch.linalg.eigh(0.5 * (Go_h + Go_h.T))
        O_top1_list.append((O_h @ ev_o[:, -1]).float())

        o_f2 = float(O_h.pow(2).sum().item())
        if o_f2 > 1e-24:
            vo_exit_align[h] = math.sqrt(max(0.0, float((O_h_f32 * (G_exit_f32 @ O_h_f32)).sum(dtype=torch.float64).item()) / o_f2))
            if G_gate_n_f32 is not None and G_up_n_f32 is not None:
                o_gate_dn_align[h] = math.sqrt(max(0.0, float((O_h_f32 * (G_gate_n_f32 @ O_h_f32)).sum(dtype=torch.float64).item()) / o_f2))
                o_up_dn_align[h] = math.sqrt(max(0.0, float((O_h_f32 * (G_up_n_f32 @ O_h_f32)).sum(dtype=torch.float64).item()) / o_f2))

        v_f2 = float(V_m.pow(2).sum().item())
        if v_f2 > 1e-24:
            v_embed_align[h] = math.sqrt(max(0.0, float((V_m_f32 * (V_m_f32 @ G_embed_f32)).sum(dtype=torch.float64).item()) / v_f2))

    del G_exit_f32, G_embed_f32, G_gate_n, G_up_n, G_gate_n_f32, G_up_n_f32

    # Gauge-exact subspace vocab sharpness
    O_T = doors_curr["O"].permute(0, 2, 1).contiguous()  # [nH, D_hd, H]
    o_lm_sub_top16, o_lm_sub_kurt = _subspace_vocab_sharpness(
        O_T, W_lm_hw, dev, col_scale=final_norm_w, vocab_chunk=vocab_chunk
    )
    del O_T
    v_emb_sub_top16, _ = _subspace_vocab_sharpness(
        doors_curr["V"], W_emb_hw, dev, col_scale=None, vocab_chunk=vocab_chunk
    )

    O_top1_stack = torch.stack(O_top1_list, dim=0)
    del O_top1_list
    o_lm_stats = _dict_specificity_stats_vecs(
        O_top1_stack, W_lm_hw, dev, col_scale=final_norm_w, vocab_chunk=vocab_chunk
    )
    del O_top1_stack

    # Outgoing H2H (layer l -> layer l+1)
    h2h_out_mean = np.zeros(nH, dtype=np.float32)
    h2h_to_q_out = np.zeros(nH, dtype=np.float32)
    h2h_to_k_out = np.zeros(nH, dtype=np.float32)
    h2h_control_bus_out = np.zeros(nH, dtype=np.float32)
    if doors_next is not None:
        e_q = _enrichment_matrix(doors_next["Q"], doors_curr["O"]).mean(axis=1)
        e_k = _enrichment_matrix(doors_next["K"], doors_curr["O"]).mean(axis=1)
        e_v = _enrichment_matrix(doors_next["V"], doors_curr["O"]).mean(axis=1)
        e_g = _enrichment_matrix(doors_next["gate"], doors_curr["O"]).mean(axis=1)
        h2h_to_q_out = e_q.astype(np.float32)
        h2h_to_k_out = e_k.astype(np.float32)
        if doors_next["beta"] is not None and doors_next["alpha"] is not None:
            e_b = _enrichment_matrix(doors_next["beta"], doors_curr["O"]).mean(axis=1)
            e_a = _enrichment_matrix(doors_next["alpha"], doors_curr["O"]).mean(axis=1)
            h2h_control_bus_out = (0.5 * (e_b + e_a)).astype(np.float32)
            h2h_out_mean = np.sqrt((e_q**2 + e_k**2 + e_v**2 + e_g**2 + e_b**2 + e_a**2) / 6.0).astype(np.float32)
        else:
            h2h_out_mean = np.sqrt((e_q**2 + e_k**2 + e_v**2 + e_g**2) / 4.0).astype(np.float32)

    # Incoming H2H (layer l-1 -> layer l)
    h2h_in_mean = np.zeros(nH, dtype=np.float32)
    h2h_control_bus_in = np.zeros(nH, dtype=np.float32)
    if doors_prev is not None:
        i_q = _enrichment_matrix(doors_curr["Q"], doors_prev["O"]).mean(axis=0)
        i_k = _enrichment_matrix(doors_curr["K"], doors_prev["O"]).mean(axis=0)
        i_v = _enrichment_matrix(doors_curr["V"], doors_prev["O"]).mean(axis=0)
        i_g = _enrichment_matrix(doors_curr["gate"], doors_prev["O"]).mean(axis=0)
        if doors_curr["beta"] is not None and doors_curr["alpha"] is not None:
            i_b = _enrichment_matrix(doors_curr["beta"], doors_prev["O"]).mean(axis=0)
            i_a = _enrichment_matrix(doors_curr["alpha"], doors_prev["O"]).mean(axis=0)
            h2h_control_bus_in = (0.5 * (i_b + i_a)).astype(np.float32)
            h2h_in_mean = np.sqrt((i_q**2 + i_k**2 + i_v**2 + i_g**2 + i_b**2 + i_a**2) / 6.0).astype(np.float32)
        else:
            h2h_in_mean = np.sqrt((i_q**2 + i_k**2 + i_v**2 + i_g**2) / 4.0).astype(np.float32)

    h2h_out_minus_in = (h2h_out_mean - h2h_in_mean).astype(np.float32)
    alpha_0 = doors_curr["alpha_0"].cpu().numpy().astype(np.float32)
    conv_lag0_frac = doors_curr["conv_lag0_frac"].cpu().numpy().astype(np.float32)
    is_dsa_arr = np.full(nH, 1.0 if doors_curr["is_dsa"] else 0.0, dtype=np.float32)

    raw_feats: Dict[str, np.ndarray] = {
        "copy_id": copy_id,
        "copy_id_dc": copy_id_dc,
        "qk_self_align": qk_self_align,
        "qk_frob_cos": qk_frob_cos,
        "write_erank": write_erank,
        "o_erank": o_erank,
        "v_erank": v_erank,
        "vo_exit_align": vo_exit_align,
        "v_embed_align": v_embed_align,
        "o_gate_dn_align": o_gate_dn_align,
        "o_up_dn_align": o_up_dn_align,
        "o_lm_subspace_top16": o_lm_sub_top16,
        "o_lm_subspace_kurt": o_lm_sub_kurt,
        "v_emb_subspace_top16": v_emb_sub_top16,
        "o_lm_top16_cos": o_lm_stats["top16_mean_cos"],
        "o_lm_kurt": o_lm_stats["kurtosis"],
        "h2h_out_mean": h2h_out_mean,
        "h2h_in_mean": h2h_in_mean,
        "h2h_out_minus_in": h2h_out_minus_in,
        "h2h_to_q_out": h2h_to_q_out,
        "h2h_to_k_out": h2h_to_k_out,
        "h2h_control_bus_out": h2h_control_bus_out,
        "h2h_control_bus_in": h2h_control_bus_in,
        "alpha_0": alpha_0,
        "conv_lag0_frac": conv_lag0_frac,
        "is_dsa": is_dsa_arr,
    }

    for cname in HEAD_REQUIRED_COORDS:
        sc, _ = _rank_sum_equal(raw_feats, HEAD_TIERA_FORMULAS[cname], nH)
        raw_feats[cname] = sc
    return raw_feats


@torch.no_grad()
def _compute_shared_switch_coords(
    W_g_eff: torch.Tensor,
    W_u_eff: torch.Tensor,
    W_d: torch.Tensor,
    W_lm_hw: torch.Tensor,
    final_norm_w: torch.Tensor,
    G_exit_hw: torch.Tensor,
    G_embed_hw: torch.Tensor,
    dev: torch.device,
    vocab_chunk: int = 16384,
) -> Dict[str, np.ndarray]:
    """Exact 1-to-1 port of `mesh_core.py:944-1003` + `SWITCH_TIERA_FORMULAS` for Kimi Shared/Dense MLP."""
    M, H_dim = int(W_g_eff.shape[0]), int(W_g_eff.shape[1])
    Wg = W_g_eff.to(device=dev, dtype=torch.float64)
    wg_norm = Wg.norm(dim=1, keepdim=True)
    w_g_hat = (Wg / wg_norm.clamp_min(1e-18)).float()
    G_g = unit_row_gram(Wg, H_dim)
    del Wg

    Wu = W_u_eff.to(device=dev, dtype=torch.float64)
    wu_norm = Wu.norm(dim=1, keepdim=True)
    w_u_hat = (Wu / wu_norm.clamp_min(1e-18)).float()
    G_u = unit_row_gram(Wu, H_dim)
    del Wu

    Wd = W_d.to(device=dev, dtype=torch.float64)
    wd_norm = Wd.norm(dim=0, keepdim=True)
    w_d_hat = (Wd / wd_norm.clamp_min(1e-18)).float()
    del Wd

    down_norm = wd_norm.squeeze(0).float().cpu().numpy().astype(np.float32)
    door_ratio_up_over_gate = (wu_norm.squeeze(1) / wg_norm.squeeze(1).clamp_min(1e-12)).float().cpu().numpy().astype(np.float32)
    del wg_norm, wu_norm, wd_norm

    cos_gu = (w_g_hat * w_u_hat).sum(dim=1, dtype=torch.float64).clamp(-1.0, 1.0)
    w_gate_up_cos = cos_gu.float().cpu().numpy().astype(np.float32)
    w_gate_up_abs_cos = cos_gu.abs().float().cpu().numpy().astype(np.float32)
    del cos_gu

    Delta_UG = 0.5 * ((G_u - G_g) + (G_u - G_g).T)
    Delta_UG_f32 = Delta_UG.float()
    G_u_f32 = G_u.float()
    G_g_f32 = G_g.float()
    G_exit_f32 = G_exit_hw.float()
    G_embed_f32 = G_embed_hw.float()

    u_dug = (w_u_hat * (w_u_hat @ Delta_UG_f32)).sum(dim=1, dtype=torch.float64)
    g_dug = (w_g_hat * (w_g_hat @ Delta_UG_f32)).sum(dim=1, dtype=torch.float64)
    door_ug_asym_static = (u_dug - g_dug).float().cpu().numpy().astype(np.float32)

    u_self = (w_u_hat * (w_u_hat @ G_u_f32)).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt()
    g_self = (w_g_hat * (w_g_hat @ G_g_f32)).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt()
    door_self_gram_ratio_static = (u_self - g_self).float().cpu().numpy().astype(np.float32)

    wd_exit_align_static = (w_d_hat * (G_exit_f32 @ w_d_hat)).sum(dim=0, dtype=torch.float64).clamp_min(0.0).sqrt().float().cpu().numpy().astype(np.float32)
    wg_embed_align_static = (w_g_hat * (w_g_hat @ G_embed_f32)).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt().float().cpu().numpy().astype(np.float32)
    wu_embed_align_static = (w_u_hat * (w_u_hat @ G_embed_f32)).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt().float().cpu().numpy().astype(np.float32)

    del G_g, G_u, Delta_UG, Delta_UG_f32, G_u_f32, G_g_f32, G_exit_f32, G_embed_f32, w_g_hat, w_u_hat, u_dug, g_dug, u_self, g_self

    # Chunked exit spikiness & kurtosis on `W_lm_eff @ w_d_hat`
    wd_f32 = w_d_hat
    V = int(W_lm_hw.shape[0])
    fg_d = final_norm_w.to(device=dev, dtype=torch.float32).unsqueeze(0)
    sum_z2 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_z4 = torch.zeros(M, dtype=torch.float64, device=dev)
    max_abs = torch.zeros(M, dtype=torch.float32, device=dev)
    for st in range(0, V, vocab_chunk):
        ed = min(V, st + vocab_chunk)
        wb = W_lm_hw[st:ed].to(device=dev, dtype=torch.float32) * fg_d
        z = wb @ wd_f32
        z2 = z * z
        sum_z2.add_(z2.sum(dim=0, dtype=torch.float64))
        sum_z4.add_((z2 * z2).sum(dim=0, dtype=torch.float64))
        max_abs = torch.maximum(max_abs, z.abs().amax(dim=0))
        del wb, z, z2
    mean_z2 = (sum_z2 / float(max(1, V))).clamp_min(1e-30)
    mean_z4 = sum_z4 / float(max(1, V))
    rms_z = mean_z2.sqrt().float()
    exit_spikiness_max_rms = (max_abs / rms_z.clamp_min(1e-18)).cpu().numpy().astype(np.float32)
    exit_kurtosis_static = (mean_z4 / mean_z2.pow(2)).float().cpu().numpy().astype(np.float32)

    # Stage1-compatible raw telemetry (not part of D_c-invariant coords)
    lm_stats = _dict_specificity_stats_vecs(w_d_hat.T, W_lm_hw, dev, col_scale=final_norm_w, vocab_chunk=vocab_chunk)
    del w_d_hat, wd_f32

    feats: Dict[str, np.ndarray] = {
        "w_gate_up_cos": w_gate_up_cos,
        "w_gate_up_abs_cos": w_gate_up_abs_cos,
        "door_ug_asym_static": door_ug_asym_static,
        "door_self_gram_ratio_static": door_self_gram_ratio_static,
        "wd_exit_align_static": wd_exit_align_static,
        "wg_embed_align_static": wg_embed_align_static,
        "wu_embed_align_static": wu_embed_align_static,
        "exit_spikiness_max_rms": exit_spikiness_max_rms,
        "exit_kurtosis_static": exit_kurtosis_static,
        "lm_top16_cos": lm_stats["top16_mean_cos"],
        "lm_kurt": lm_stats["kurtosis"],
        "down_norm": down_norm,
        "door_ratio_up_over_gate": door_ratio_up_over_gate,
    }
    for cname, terms in SWITCH_TIERA_FORMULAS.items():
        sc, _ = _rank_sum_equal(feats, terms, M)
        feats[cname] = sc
    feats["path_vs_cloud_score"] = (
        _z_rank(feats["strong_path_score"]) - _z_rank(feats["cloud_unified_score"])
    ).astype(np.float32)
    feats["is_dual_route_strength"] = (
        average_ranks(w_gate_up_abs_cos) / float(max(1, M))
    ).astype(np.float32)
    return feats


# =============================================================================
# 4. Expert Batch Normalization & Streamed Layer Branch-Mesh Compiler
# =============================================================================
def _normalize_expert_source(
    expert_weights: Any,
    layer_idx: int,
    num_experts: int,
) -> Callable[[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Return `batch_loader(start_e, end_e) -> (w1_b, w2_b, w3_b)` in float32/bf16."""
    if callable(expert_weights):
        return expert_weights

    if isinstance(expert_weights, (tuple, list)) and len(expert_weights) == 3:
        w1_all, w2_all, w3_all = expert_weights

        def _tuple_batch(st: int, ed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return w1_all[st:ed], w2_all[st:ed], w3_all[st:ed]

        return _tuple_batch

    if isinstance(expert_weights, dict):
        if "w1" in expert_weights and "w2" in expert_weights and "w3" in expert_weights:
            w1_all, w2_all, w3_all = expert_weights["w1"], expert_weights["w2"], expert_weights["w3"]

            def _dict_deq_batch(st: int, ed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return w1_all[st:ed], w2_all[st:ed], w3_all[st:ed]

            return _dict_deq_batch

        if "w1_packed" in expert_weights and "w1_scale" in expert_weights:
            def _dict_packed_batch(st: int, ed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                w1_b = dequantize_mxfp4_batch(expert_weights["w1_packed"][st:ed], expert_weights["w1_scale"][st:ed], out_dtype=torch.float32)
                w2_b = dequantize_mxfp4_batch(expert_weights["w2_packed"][st:ed], expert_weights["w2_scale"][st:ed], out_dtype=torch.float32)
                w3_b = dequantize_mxfp4_batch(expert_weights["w3_packed"][st:ed], expert_weights["w3_scale"][st:ed], out_dtype=torch.float32)
                return w1_b, w2_b, w3_b

            return _dict_packed_batch

        prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        if f"{prefix}.0.w1.weight_packed" in expert_weights:
            def _dict_mxfp4_batch(st: int, ed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                w1_p = torch.stack([expert_weights[f"{prefix}.{e}.w1.weight_packed"] for e in range(st, ed)], dim=0)
                w1_s = torch.stack([expert_weights[f"{prefix}.{e}.w1.weight_scale"] for e in range(st, ed)], dim=0)
                w2_p = torch.stack([expert_weights[f"{prefix}.{e}.w2.weight_packed"] for e in range(st, ed)], dim=0)
                w2_s = torch.stack([expert_weights[f"{prefix}.{e}.w2.weight_scale"] for e in range(st, ed)], dim=0)
                w3_p = torch.stack([expert_weights[f"{prefix}.{e}.w3.weight_packed"] for e in range(st, ed)], dim=0)
                w3_s = torch.stack([expert_weights[f"{prefix}.{e}.w3.weight_scale"] for e in range(st, ed)], dim=0)
                return (
                    dequantize_mxfp4_batch(w1_p, w1_s, out_dtype=torch.float32),
                    dequantize_mxfp4_batch(w2_p, w2_s, out_dtype=torch.float32),
                    dequantize_mxfp4_batch(w3_p, w3_s, out_dtype=torch.float32),
                )

            return _dict_mxfp4_batch

    # Support safetensors `safe_open`-like object with `.get_tensor(key)`
    if hasattr(expert_weights, "get_tensor"):
        prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"

        def _st_batch(st: int, ed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            w1_p = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w1.weight_packed") for e in range(st, ed)], dim=0)
            w1_s = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w1.weight_scale") for e in range(st, ed)], dim=0)
            w2_p = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w2.weight_packed") for e in range(st, ed)], dim=0)
            w2_s = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w2.weight_scale") for e in range(st, ed)], dim=0)
            w3_p = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w3.weight_packed") for e in range(st, ed)], dim=0)
            w3_s = torch.stack([expert_weights.get_tensor(f"{prefix}.{e}.w3.weight_scale") for e in range(st, ed)], dim=0)
            return (
                dequantize_mxfp4_batch(w1_p, w1_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w2_p, w2_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w3_p, w3_s, out_dtype=torch.float32),
            )

        return _st_batch

    raise TypeError(f"Unsupported expert_weights type for layer {layer_idx}: {type(expert_weights)}")


@torch.no_grad()
def compute_layer_branch_mesh(
    layer_idx: int,
    spine_prev: Optional[Dict[str, torch.Tensor]],
    spine_curr: Dict[str, torch.Tensor],
    spine_next: Optional[Dict[str, torch.Tensor]],
    embed_head_weights: Dict[str, torch.Tensor],
    expert_weights: Any = None,
    *,
    cfg: Optional[KimiK31Config] = None,
    device: Optional[torch.device] = None,
    expert_batch_size: int = 32,
    vocab_chunk: int = 16384,
    compute_full_w2_vocab: bool = True,
    return_switch_coords: bool = False,
) -> Dict[str, Any]:
    """Compute complete pure-weight Branch-Mesh coordinates for Layer `layer_idx`."""
    set_exact_determinism()
    cfg = cfg or KimiK31Config()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pre_l = f"language_model.model.layers.{layer_idx}"
    g_post_l = spine_curr[f"{pre_l}.post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32)
    H_dim = int(g_post_l.shape[0])
    is_dsa = _is_dsa_from_weights(spine_curr, layer_idx, cfg)
    is_moe = cfg.is_moe_layer(layer_idx) and (f"{pre_l}.block_sparse_moe.gate.weight" in spine_curr)

    W_emb_hw = embed_head_weights["language_model.model.embed_tokens.weight"]
    W_lm_hw = embed_head_weights["language_model.lm_head.weight"]
    final_norm_w = embed_head_weights["language_model.model.norm.weight"].to(device=dev, dtype=torch.float32)

    # 1. Highway Dictionary Grams
    G_embed_hw = compute_chunked_vocab_gram(W_emb_hw, dev, col_scale=None, chunk=vocab_chunk)
    G_exit_hw = compute_chunked_vocab_gram(W_lm_hw, dev, col_scale=final_norm_w, chunk=vocab_chunk)

    # 2. Extract attention doors (prev, curr, next) & immediately slim unused fields
    doors_curr = _extract_kimi_head_doors(spine_curr, layer_idx, cfg, dev)
    doors_prev = _extract_kimi_head_doors(spine_prev, layer_idx - 1, cfg, dev) if spine_prev is not None else None
    if doors_prev is not None:
        doors_prev = {"O": doors_prev["O"]}
    doors_next = _extract_kimi_head_doors(spine_next, layer_idx + 1, cfg, dev) if spine_next is not None else None
    if doors_next is not None:
        for _k in ("Q_signed", "K_signed", "V_signed", "V_dc", "O", "alpha_0", "conv_lag0_frac"):
            doors_next.pop(_k, None)

    # 3. Head coordinates ([nH])
    head_coords = _compute_head_coords(
        layer_idx=layer_idx,
        doors_curr=doors_curr,
        doors_prev=doors_prev,
        doors_next=doors_next,
        spine_next=spine_next,
        W_emb_hw=W_emb_hw,
        W_lm_hw=W_lm_hw,
        final_norm_w=final_norm_w,
        G_exit_hw=G_exit_hw,
        G_embed_hw=G_embed_hw,
        H_dim=H_dim,
        dev=dev,
        vocab_chunk=vocab_chunk,
    )
    del doors_prev
    nH = int(doors_curr["num_heads"])
    D_hd = int(doors_curr["head_dim"])
    O_curr = doors_curr["O"]
    del doors_curr
    n_narrow_heads = int((head_coords["o_erank"] < 40.0).sum())
    is_control_bus_hub = bool(layer_idx == 12 or (not is_dsa and n_narrow_heads >= max(1, nH // 2)))
    if not is_moe:
        del doors_next, O_curr
    elif doors_next is not None:
        doors_next.pop("gate", None)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Shared-Switch (or Layer 0 Dense MLP) coordinates
    if is_moe:
        moe_p = f"{pre_l}.block_sparse_moe"
        W_sh_g = spine_curr[f"{moe_p}.shared_experts.gate_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_l.unsqueeze(0)
        W_sh_u = spine_curr[f"{moe_p}.shared_experts.up_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_l.unsqueeze(0)
        W_sh_d = spine_curr[f"{moe_p}.shared_experts.down_proj.weight"].to(device=dev, dtype=torch.float32)
    else:
        mlp_p = f"{pre_l}.mlp"
        W_sh_g = spine_curr[f"{mlp_p}.gate_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_l.unsqueeze(0)
        W_sh_u = spine_curr[f"{mlp_p}.up_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_l.unsqueeze(0)
        W_sh_d = spine_curr[f"{mlp_p}.down_proj.weight"].to(device=dev, dtype=torch.float32)

    num_shared_switches = int(W_sh_g.shape[0])
    shared_coords = _compute_shared_switch_coords(
        W_g_eff=W_sh_g,
        W_u_eff=W_sh_u,
        W_d=W_sh_d,
        W_lm_hw=W_lm_hw,
        final_norm_w=final_norm_w,
        G_exit_hw=G_exit_hw,
        G_embed_hw=G_embed_hw,
        dev=dev,
        vocab_chunk=vocab_chunk,
    )
    del W_sh_g, W_sh_u, W_sh_d

    if not is_moe:
        del G_embed_hw, G_exit_hw, g_post_l, final_norm_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "layer_idx": int(layer_idx),
            "is_dsa": bool(is_dsa),
            "is_moe": False,
            "is_control_bus_hub": is_control_bus_hub,
            "n_narrow_heads": n_narrow_heads,
            "num_heads": nH,
            "num_experts": 0,
            "num_shared_switches": num_shared_switches,
            "heads": head_coords,
            "shared_switches": shared_coords,
            "experts": {},
        }

    # 5. LatentMoE operators in Layer l's `D_lat` space (3584-dim) in float32
    moe_p = f"{pre_l}.block_sparse_moe"
    W_down_eff = (
        spine_curr[f"{moe_p}.routed_expert_down_proj.weight"].to(device=dev, dtype=torch.float32)
        * g_post_l.unsqueeze(0)
    )  # [D_lat, H]
    g_lat_norm = spine_curr[f"{moe_p}.routed_expert_norm.weight"].to(device=dev, dtype=torch.float32)
    W_up_eff = (
        spine_curr[f"{moe_p}.routed_expert_up_proj.weight"].to(device=dev, dtype=torch.float32)
        * g_lat_norm.unsqueeze(0)
    )  # [H, D_lat]
    R_eff = (
        spine_curr[f"{moe_p}.gate.weight"].to(device=dev, dtype=torch.float32)
        * g_post_l.unsqueeze(0)
    )  # [E, H]
    D_lat = int(W_down_eff.shape[0])
    E = int(R_eff.shape[0])

    # 5a. Prev_Trunk_hw & Prev_Trunk_lat
    G_prev_trunk_hw = None
    G_prev_trunk_lat = None
    if spine_prev is not None:
        if layer_idx == 1:
            Prev_Trunk_hw = spine_prev["language_model.model.layers.0.mlp.down_proj.weight"].to(device=dev, dtype=torch.float32)
        else:
            Prev_Trunk_hw = spine_prev[
                f"language_model.model.layers.{layer_idx - 1}.block_sparse_moe.shared_experts.down_proj.weight"
            ].to(device=dev, dtype=torch.float32)
        G_prev_trunk_hw = unit_col_gram(Prev_Trunk_hw, H_dim)
        Prev_Trunk_lat = W_down_eff @ Prev_Trunk_hw
        G_prev_trunk_lat = unit_col_gram(Prev_Trunk_lat, D_lat)
        del Prev_Trunk_hw, Prev_Trunk_lat

    # 5b. Next_Trunk_lat, Next_Router_lat, Next_Attn_lat
    G_next_trunk_gate_lat = None
    G_next_trunk_up_lat = None
    G_next_router_lat = None
    G_next_attn_lat = None
    G_next_ctrl_lat = None
    if spine_next is not None:
        pre_n = f"language_model.model.layers.{layer_idx + 1}"
        g_post_n = spine_next[f"{pre_n}.post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32)
        W_sh_g_n = spine_next[f"{pre_n}.block_sparse_moe.shared_experts.gate_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
        W_sh_u_n = spine_next[f"{pre_n}.block_sparse_moe.shared_experts.up_proj.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
        G_next_trunk_gate_lat = unit_row_gram(W_sh_g_n @ W_up_eff, D_lat)
        G_next_trunk_up_lat = unit_row_gram(W_sh_u_n @ W_up_eff, D_lat)
        del W_sh_g_n, W_sh_u_n

        R_n_eff = spine_next[f"{pre_n}.block_sparse_moe.gate.weight"].to(device=dev, dtype=torch.float32) * g_post_n.unsqueeze(0)
        G_next_router_lat = unit_row_gram(R_n_eff @ W_up_eff, D_lat)
        del R_n_eff, g_post_n

        assert doors_next is not None
        nH_n = int(doors_next["num_heads"])
        G_next_Q = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
        G_next_K = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
        G_next_V = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
        has_ba = doors_next["beta"] is not None and doors_next["alpha"] is not None
        G_next_B = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev) if has_ba else None
        G_next_A = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev) if has_ba else None
        for h in range(nH_n):
            G_next_Q.add_(frob_gram_from_rows(doors_next["Q"][h] @ W_up_eff, D_lat))
            G_next_K.add_(frob_gram_from_rows(doors_next["K"][h] @ W_up_eff, D_lat))
            G_next_V.add_(frob_gram_from_rows(doors_next["V"][h] @ W_up_eff, D_lat))
            if has_ba:
                G_next_B.add_(frob_gram_from_rows(doors_next["beta"][h] @ W_up_eff, D_lat))
                G_next_A.add_(frob_gram_from_rows(doors_next["alpha"][h] @ W_up_eff, D_lat))
        inv_nh = 1.0 / float(max(1, nH_n))
        G_next_Q.mul_(inv_nh)
        G_next_K.mul_(inv_nh)
        G_next_V.mul_(inv_nh)
        G_next_attn_lat = (G_next_Q + G_next_K + G_next_V) / 3.0
        if has_ba:
            G_next_ctrl_lat = 0.5 * (G_next_B * inv_nh + G_next_A * inv_nh)
        else:
            G_next_ctrl_lat = G_next_Q
        del G_next_Q, G_next_K, G_next_V, G_next_B, G_next_A
    del doors_next

    # 5c. Prev_Head_lat (Head-to-Branch operators in hw & lat spaces)
    def _norm_pos(arr: np.ndarray) -> np.ndarray:
        pos = np.maximum(0.0, arr.astype(np.float64))
        s = float(pos.sum())
        if s <= 1e-18:
            return np.full(len(pos), 1.0 / float(max(1, len(pos))), dtype=np.float64)
        return pos / s

    p_mem = _norm_pos(_z_rank(head_coords["cloud_memory_score"]))
    p_open = _norm_pos(_z_rank(head_coords["open_copy_score"]))
    p_ctrl = _norm_pos(_z_rank(head_coords["control_bus_score"]))
    p_reas = _norm_pos(0.5 * p_open + 0.5 * p_ctrl)

    O_hw_all = O_curr  # [nH, H, D_hd] float32
    del O_curr
    O_lat_all = (W_down_eff @ O_hw_all.permute(1, 0, 2).reshape(H_dim, nH * D_hd)).view(D_lat, nH, D_hd).permute(1, 0, 2)

    G_mem_hw = torch.zeros((H_dim, H_dim), dtype=torch.float64, device=dev)
    G_reas_hw = torch.zeros((H_dim, H_dim), dtype=torch.float64, device=dev)
    G_mem_lat = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
    G_reas_lat = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
    for h in range(nH):
        Gh_hw = frob_gram_from_cols(O_hw_all[h], H_dim)
        Gh_lat = frob_gram_from_cols(O_lat_all[h], D_lat)
        G_mem_hw.add_(Gh_hw, alpha=float(p_mem[h]))
        G_reas_hw.add_(Gh_hw, alpha=float(p_reas[h]))
        G_mem_lat.add_(Gh_lat, alpha=float(p_mem[h]))
        G_reas_lat.add_(Gh_lat, alpha=float(p_reas[h]))
        del Gh_hw, Gh_lat
    del O_hw_all, O_lat_all

    # 5d. Exact Factored Latent Dictionary Grams E_emb_lat, E_lm_lat (+ W_lm_hw chunks ONLY if compute_full_w2_vocab)
    G_emb_lat = (W_down_eff @ G_embed_hw.float() @ W_down_eff.T).double()
    G_emb_lat = 0.5 * (G_emb_lat + G_emb_lat.T)
    tr_e = float(G_emb_lat.diagonal().sum().item())
    if tr_e > 1e-24:
        G_emb_lat.mul_(float(D_lat) / tr_e)

    G_lm_lat = (W_up_eff.T @ G_exit_hw.float() @ W_up_eff).double()
    G_lm_lat = 0.5 * (G_lm_lat + G_lm_lat.T)
    tr_l = float(G_lm_lat.diagonal().sum().item())
    if tr_l > 1e-24:
        G_lm_lat.mul_(float(D_lat) / tr_l)

    V = int(W_emb_hw.shape[0])
    E_lm_lat_unit_chunks: List[torch.Tensor] = []
    vocab_out_dtype = torch.bfloat16 if (dev.type == "cuda" and V > 8192 and safe_best_dtype(dev) == torch.bfloat16) else torch.float32
    if compute_full_w2_vocab:
        fg_d = final_norm_w.unsqueeze(0)
        for st in range(0, V, vocab_chunk):
            ed = min(V, st + vocab_chunk)
            lb_hw = W_lm_hw[st:ed].to(device=dev, dtype=torch.float32) * fg_d
            lb = lb_hw @ W_up_eff
            E_lm_lat_unit_chunks.append(F.normalize(lb, p=2, dim=-1, eps=1e-12).to(dtype=vocab_out_dtype))
            del lb_hw, lb
    del G_embed_hw, G_exit_hw, W_up_eff, g_lat_norm

    # 6. Router-level features ([E])
    R_hat = R_eff / R_eff.pow(2).sum(dim=1, keepdim=True, dtype=torch.float64).sqrt().clamp_min(1e-18).float()
    router_trunk_in = (
        (R_hat * (R_hat @ G_prev_trunk_hw.float())).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt().float().cpu().numpy().astype(np.float32)
        if G_prev_trunk_hw is not None
        else np.zeros(E, dtype=np.float32)
    )
    r_reas = (R_hat * (R_hat @ G_reas_hw.float())).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt()
    r_mem = (R_hat * (R_hat @ G_mem_hw.float())).sum(dim=1, dtype=torch.float64).clamp_min(0.0).sqrt()
    router_h2e_reas_vs_mem = (r_reas - r_mem).float().cpu().numpy().astype(np.float32)

    r_emb_st = _dict_specificity_stats_vecs(R_hat, W_emb_hw, dev, col_scale=None, vocab_chunk=vocab_chunk)
    r_lm_st = _dict_specificity_stats_vecs(R_hat, W_lm_hw, dev, col_scale=final_norm_w, vocab_chunk=vocab_chunk)

    # Orthonormal row span of W_down_eff for router_latent_capture (exact float64 SVD)
    _, s_wd, vh_wd = torch.linalg.svd(W_down_eff.double(), full_matrices=False)
    del W_down_eff
    keep_s = s_wd > (1e-12 * s_wd[0].clamp_min(1e-18))
    Q_lat_span = vh_wd[keep_s].T.float()
    router_latent_capture = (R_hat @ Q_lat_span).pow(2).sum(dim=1, dtype=torch.float64).clamp(0.0, 1.0).float().cpu().numpy().astype(np.float32)
    if E > 1:
        S_r = R_hat @ R_hat.T
        S_r.fill_diagonal_(-2.0)
        router_top1_twin_cos = S_r.max(dim=1).values.float().cpu().numpy().astype(np.float32)
        del S_r
    else:
        router_top1_twin_cos = np.zeros(E, dtype=np.float32)
    del R_hat, s_wd, vh_wd, Q_lat_span, G_prev_trunk_hw, G_reas_hw, G_mem_hw, R_eff, g_post_l, final_norm_w
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 7. Two-pass batched expert processing (FP32 TF32=False matmuls, factored low-rank PSD Grams, 0.0 switch-perm invariance)
    batch_loader = _normalize_expert_source(expert_weights, layer_idx, E)
    # Peek first expert to determine I_exp
    w1_0, _, _ = batch_loader(0, 1)
    I_exp = int(w1_0.shape[1])
    del w1_0

    # Per-switch [E, I_exp] buffers on CPU (896 x 3072 x 4B = 10.5 MiB each)
    sw_w1_trunk_in = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w3_trunk_in = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_next_trunk_gate = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_next_trunk_up = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_next_router = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_next_attn = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_next_ctrl = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w1_h2e_reas = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w1_h2e_mem = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w3_h2e_reas = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w3_h2e_mem = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w1_emb = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w3_emb = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w1_w3_abs_cos = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_exit_align = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_exit_spikiness = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_w2_exit_kurtosis = torch.zeros((E, I_exp), dtype=torch.float32)
    w2_exit_erank = np.zeros(E, dtype=np.float32)

    # Pre-factor PSD Grams (`r < 0.85 * D_lat`) & concatenate wide GEMM banks for Pass 1
    row_grams_in = [
        ("trunk_in", G_prev_trunk_lat),
        ("h2e_reas", G_reas_lat),
        ("h2e_mem", G_mem_lat),
        ("emb", G_emb_lat),
    ]
    row_full_names: List[str] = []
    row_full_mats: List[torch.Tensor] = []
    row_fac_slices: List[Tuple[str, int, int]] = []
    row_fac_mats_t: List[torch.Tensor] = []
    row_fac_off = 0
    for rname, G_r in row_grams_in:
        spec = _factor_psd_gram_f32(G_r)
        if spec is None or spec[0] == "zero":
            continue
        if spec[0] == "full":
            row_full_names.append(rname)
            row_full_mats.append(spec[1])
        else:
            M_r = spec[1]
            r_dim = int(M_r.shape[0])
            row_fac_slices.append((rname, row_fac_off, row_fac_off + r_dim))
            row_fac_mats_t.append(M_r.T)
            row_fac_off += r_dim
    G_row_bank = torch.cat(row_full_mats, dim=1).contiguous() if row_full_mats else None
    M_row_bank = torch.cat(row_fac_mats_t, dim=1).contiguous() if row_fac_mats_t else None
    del row_grams_in, row_full_mats, row_fac_mats_t
    del G_prev_trunk_lat, G_reas_lat, G_mem_lat, G_emb_lat

    col_grams_in = [
        ("next_trunk_gate", G_next_trunk_gate_lat),
        ("next_trunk_up", G_next_trunk_up_lat),
        ("next_router", G_next_router_lat),
        ("next_attn", G_next_attn_lat),
        ("next_ctrl", G_next_ctrl_lat),
        ("exit_align", G_lm_lat),
    ]
    col_full_names: List[str] = []
    col_full_mats: List[torch.Tensor] = []
    col_fac_slices: List[Tuple[str, int, int]] = []
    col_fac_mats: List[torch.Tensor] = []
    col_fac_off = 0
    for cname, G_c in col_grams_in:
        spec = _factor_psd_gram_f32(G_c)
        if spec is None or spec[0] == "zero":
            continue
        if spec[0] == "full":
            col_full_names.append(cname)
            col_full_mats.append(spec[1])
        else:
            M_c = spec[1]
            r_dim = int(M_c.shape[0])
            col_fac_slices.append((cname, col_fac_off, col_fac_off + r_dim))
            col_fac_mats.append(M_c)
            col_fac_off += r_dim
    G_col_bank = torch.cat(col_full_mats, dim=0).contiguous() if col_full_mats else None
    M_col_bank = torch.cat(col_fac_mats, dim=0).contiguous() if col_fac_mats else None
    del col_grams_in, col_full_mats, col_fac_mats
    del G_next_trunk_gate_lat, G_next_trunk_up_lat, G_next_router_lat, G_next_attn_lat, G_next_ctrl_lat, G_lm_lat

    G_w1_all = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)
    G_w3_all = torch.zeros((D_lat, D_lat), dtype=torch.float64, device=dev)

    def _run_row_bank(w_hat_sub: torch.Tensor, n_sub: int) -> Dict[str, torch.Tensor]:
        out_r: Dict[str, torch.Tensor] = {}
        flat = w_hat_sub.reshape(n_sub * I_exp, D_lat)
        if G_row_bank is not None:
            prod = flat @ G_row_bank
            for k_idx, rname in enumerate(row_full_names):
                sl = prod[:, k_idx * D_lat:(k_idx + 1) * D_lat]
                val = (flat * sl).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).sqrt()
                out_r[rname] = val.view(n_sub, I_exp).float().cpu()
            del prod
        if M_row_bank is not None:
            proj = flat @ M_row_bank
            for rname, st_r, ed_r in row_fac_slices:
                val = proj[:, st_r:ed_r].pow(2).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).sqrt()
                out_r[rname] = val.view(n_sub, I_exp).float().cpu()
            del proj
        return out_r

    def _run_col_bank(w2_hat_sub: torch.Tensor, n_sub: int) -> Dict[str, torch.Tensor]:
        out_c: Dict[str, torch.Tensor] = {}
        flat = w2_hat_sub.permute(1, 0, 2).reshape(D_lat, n_sub * I_exp)
        if G_col_bank is not None:
            prod = G_col_bank @ flat
            for k_idx, cname in enumerate(col_full_names):
                sl = prod[k_idx * D_lat:(k_idx + 1) * D_lat, :]
                val = (flat * sl).sum(dim=0, dtype=torch.float64).clamp_min(0.0).sqrt()
                out_c[cname] = val.view(n_sub, I_exp).float().cpu()
            del prod
        if M_col_bank is not None:
            proj = M_col_bank @ flat
            for cname, st_c, ed_c in col_fac_slices:
                val = proj[st_c:ed_c, :].pow(2).sum(dim=0, dtype=torch.float64).clamp_min(0.0).sqrt()
                out_c[cname] = val.view(n_sub, I_exp).float().cpu()
            del proj
        return out_c

    # Pass 1: per-switch projections + global door Grams G_w1_all, G_w3_all + w2 vocab spikiness
    b_step = max(1, int(expert_batch_size))
    for st_e in range(0, E, b_step):
        ed_e = min(E, st_e + b_step)
        B_e = ed_e - st_e
        w1_b, w2_b, w3_b = batch_loader(st_e, ed_e)

        sub_step = min(B_e, 8) if (D_lat * I_exp > 100000) else B_e
        for ss in range(0, B_e, sub_step):
            se = min(B_e, ss + sub_step)
            gs, ge = st_e + ss, st_e + se
            n_sub = se - ss

            w1_d = w1_b[ss:se].to(device=dev, dtype=torch.float64)
            w1_hat = (w1_d / w1_d.norm(dim=-1, keepdim=True).clamp_min(1e-18)).float()  # [n_sub, I_exp, D_lat]
            del w1_d
            w3_d = w3_b[ss:se].to(device=dev, dtype=torch.float64)
            w3_hat = (w3_d / w3_d.norm(dim=-1, keepdim=True).clamp_min(1e-18)).float()
            del w3_d

            sw_w1_w3_abs_cos[gs:ge] = (w1_hat * w3_hat).sum(dim=-1, dtype=torch.float64).abs().float().cpu()

            # Canonicalize rows per expert for bit-exact 0.0 switch-permutation invariance in G_w1_all, G_w3_all
            w1_can = _canonicalize_batched_rows(w1_hat)
            for bi in range(n_sub):
                w1_bi = w1_can[bi]
                G_w1_all.add_((w1_bi.T @ w1_bi).double())
            del w1_can

            w3_can = _canonicalize_batched_rows(w3_hat)
            for bi in range(n_sub):
                w3_bi = w3_can[bi]
                G_w3_all.add_((w3_bi.T @ w3_bi).double())
            del w3_can

            r1_map = _run_row_bank(w1_hat, n_sub)
            del w1_hat
            if "trunk_in" in r1_map:
                sw_w1_trunk_in[gs:ge] = r1_map["trunk_in"]
            if "h2e_reas" in r1_map:
                sw_w1_h2e_reas[gs:ge] = r1_map["h2e_reas"]
            if "h2e_mem" in r1_map:
                sw_w1_h2e_mem[gs:ge] = r1_map["h2e_mem"]
            if "emb" in r1_map:
                sw_w1_emb[gs:ge] = r1_map["emb"]
            del r1_map

            r3_map = _run_row_bank(w3_hat, n_sub)
            del w3_hat
            if "trunk_in" in r3_map:
                sw_w3_trunk_in[gs:ge] = r3_map["trunk_in"]
            if "h2e_reas" in r3_map:
                sw_w3_h2e_reas[gs:ge] = r3_map["h2e_reas"]
            if "h2e_mem" in r3_map:
                sw_w3_h2e_mem[gs:ge] = r3_map["h2e_mem"]
            if "emb" in r3_map:
                sw_w3_emb[gs:ge] = r3_map["emb"]
            del r3_map

            w2_d = w2_b[ss:se].to(device=dev, dtype=torch.float64)
            w2_hat = (w2_d / w2_d.norm(dim=1, keepdim=True).clamp_min(1e-18)).float()  # [n_sub, D_lat, I_exp]
            del w2_d

            c2_map = _run_col_bank(w2_hat, n_sub)
            if "next_trunk_gate" in c2_map:
                sw_w2_next_trunk_gate[gs:ge] = c2_map["next_trunk_gate"]
            if "next_trunk_up" in c2_map:
                sw_w2_next_trunk_up[gs:ge] = c2_map["next_trunk_up"]
            if "next_router" in c2_map:
                sw_w2_next_router[gs:ge] = c2_map["next_router"]
            if "next_attn" in c2_map:
                sw_w2_next_attn[gs:ge] = c2_map["next_attn"]
            if "next_ctrl" in c2_map:
                sw_w2_next_ctrl[gs:ge] = c2_map["next_ctrl"]
            if "exit_align" in c2_map:
                sw_w2_exit_align[gs:ge] = c2_map["exit_align"]
            del c2_map

            # Exact trace identity for w2_exit_erank (zero eigvalsh, 0.0 switch-permutation invariant!)
            denom_rank = float(min(D_lat, I_exp))
            for bi in range(n_sub):
                wm = w2_hat[bi]
                # Canonicalize columns before Gram for bit-exact 0.0 permutation invariance
                wm_can = wm[:, _canonical_row_order(wm.T)]
                if D_lat <= I_exp:
                    Gw = wm_can @ wm_can.T
                else:
                    Gw = wm_can.T @ wm_can
                f2 = float(Gw.pow(2).sum(dtype=torch.float64).item())
                pr = (float(I_exp) * float(I_exp)) / f2 if f2 > 1e-30 else 0.0
                w2_exit_erank[gs + bi] = float(max(0.0, min(1.0, pr / max(1.0, denom_rank))))
                del wm_can, Gw

            if compute_full_w2_vocab and E_lm_lat_unit_chunks:
                # Sub-chunk columns so intermediate [Vc, col_chunk] stays bounded
                w2_flat = w2_hat.permute(1, 0, 2).reshape(D_lat, n_sub * I_exp).to(dtype=vocab_out_dtype)
                N_cols = n_sub * I_exp
                sum_z2 = torch.zeros(N_cols, dtype=torch.float64, device=dev)
                sum_z4 = torch.zeros(N_cols, dtype=torch.float64, device=dev)
                max_abs = torch.zeros(N_cols, dtype=torch.float32, device=dev)
                col_step = 16384
                for cs in range(0, N_cols, col_step):
                    ce = min(N_cols, cs + col_step)
                    w2_c = w2_flat[:, cs:ce]
                    s2_c = torch.zeros(ce - cs, dtype=torch.float64, device=dev)
                    s4_c = torch.zeros(ce - cs, dtype=torch.float64, device=dev)
                    ma_c = torch.zeros(ce - cs, dtype=torch.float32, device=dev)
                    for vc in E_lm_lat_unit_chunks:
                        z = vc @ w2_c
                        zf = z.float()
                        z2 = zf * zf
                        s2_c.add_(z2.sum(dim=0, dtype=torch.float64))
                        s4_c.add_((z2 * z2).sum(dim=0, dtype=torch.float64))
                        ma_c = torch.maximum(ma_c, zf.abs().amax(dim=0))
                        del z, zf, z2
                    sum_z2[cs:ce] = s2_c
                    sum_z4[cs:ce] = s4_c
                    max_abs[cs:ce] = ma_c
                m2 = (sum_z2 / float(max(1, V))).clamp_min(1e-30)
                m4 = sum_z4 / float(max(1, V))
                rms = m2.sqrt().float()
                sw_w2_exit_spikiness[gs:ge] = (max_abs / rms.clamp_min(1e-18)).view(n_sub, I_exp).cpu()
                sw_w2_exit_kurtosis[gs:ge] = (m4 / m2.pow(2)).float().view(n_sub, I_exp).cpu()
                del w2_flat
            del w2_hat

        del w1_b, w2_b, w3_b

    del E_lm_lat_unit_chunks, G_row_bank, M_row_bank, G_col_bank, M_col_bank
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Normalize global layer-level G_w1_all & G_w3_all to tr == D_lat in float64
    G_w1_all = 0.5 * (G_w1_all + G_w1_all.T)
    G_w3_all = 0.5 * (G_w3_all + G_w3_all.T)
    tr1 = float(G_w1_all.diagonal().sum().item())
    tr3 = float(G_w3_all.diagonal().sum().item())
    if tr1 > 1e-24:
        G_w1_all.mul_(float(D_lat) / tr1)
    if tr3 > 1e-24:
        G_w3_all.mul_(float(D_lat) / tr3)
    Delta_W3W1_lat = 0.5 * ((G_w3_all - G_w1_all) + (G_w3_all - G_w1_all).T)  # indefinite: keep unfactored

    G_p2_w1 = torch.cat([Delta_W3W1_lat.float(), G_w1_all.float()], dim=1).contiguous()
    G_p2_w3 = torch.cat([Delta_W3W1_lat.float(), G_w3_all.float()], dim=1).contiguous()
    del Delta_W3W1_lat, G_w1_all, G_w3_all

    # Pass 2: batched door asymmetry against global layer G_w1_all, G_w3_all (concatenated FP32 GEMM)
    sw_door_asym = torch.zeros((E, I_exp), dtype=torch.float32)
    sw_door_self = torch.zeros((E, I_exp), dtype=torch.float32)
    for st_e in range(0, E, b_step):
        ed_e = min(E, st_e + b_step)
        B_e = ed_e - st_e
        w1_b, _, w3_b = batch_loader(st_e, ed_e)
        sub_step = min(B_e, 8) if (D_lat * I_exp > 100000) else B_e
        for ss in range(0, B_e, sub_step):
            se = min(B_e, ss + sub_step)
            gs, ge = st_e + ss, st_e + se
            n_sub = se - ss

            w1_d = w1_b[ss:se].to(device=dev, dtype=torch.float64)
            w1_hat = (w1_d / w1_d.norm(dim=-1, keepdim=True).clamp_min(1e-18)).float().reshape(n_sub * I_exp, D_lat)
            del w1_d
            p1 = w1_hat @ G_p2_w1
            a1 = (w1_hat * p1[:, :D_lat]).sum(dim=-1, dtype=torch.float64)
            s1 = (w1_hat * p1[:, D_lat:]).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).sqrt()
            del w1_hat, p1

            w3_d = w3_b[ss:se].to(device=dev, dtype=torch.float64)
            w3_hat = (w3_d / w3_d.norm(dim=-1, keepdim=True).clamp_min(1e-18)).float().reshape(n_sub * I_exp, D_lat)
            del w3_d
            p3 = w3_hat @ G_p2_w3
            a3 = (w3_hat * p3[:, :D_lat]).sum(dim=-1, dtype=torch.float64)
            s3 = (w3_hat * p3[:, D_lat:]).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).sqrt()
            del w3_hat, p3

            sw_door_asym[gs:ge] = (a1 - a3).view(n_sub, I_exp).float().cpu()
            sw_door_self[gs:ge] = (s1 - s3).view(n_sub, I_exp).float().cpu()
        del w1_b, w3_b

    del G_p2_w1, G_p2_w3
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 8. Inside-expert 3,072-switch micro-census (0.0 switch-permutation equivariant)
    N_sw = E * I_exp
    sw_trunk_in_arr = (0.5 * (sw_w1_trunk_in + sw_w3_trunk_in)).numpy().reshape(-1)
    sw_trunk_out_arr = (0.5 * (sw_w2_next_trunk_gate + sw_w2_next_trunk_up)).numpy().reshape(-1)
    sw_branch_chain_arr = ((sw_w2_next_router + sw_w2_next_attn + sw_w2_next_ctrl) / 3.0).numpy().reshape(-1)
    sw_h2e_arr = (0.5 * ((sw_w1_h2e_reas - sw_w1_h2e_mem) + (sw_w3_h2e_reas - sw_w3_h2e_mem))).numpy().reshape(-1)
    sw_door_arr = sw_door_asym.numpy().reshape(-1)
    sw_act1_emb_arr = (0.5 * (sw_w1_emb + sw_w3_emb)).numpy().reshape(-1)

    sw_raw_map: Dict[str, np.ndarray] = {
        "sw_trunk_in": sw_trunk_in_arr,
        "sw_trunk_out": sw_trunk_out_arr,
        "sw_branch_chain": sw_branch_chain_arr,
        "sw_h2e_reas_minus_mem": sw_h2e_arr,
        "sw_door_path_minus_cloud": sw_door_arr,
        "sw_w2_exit_align": sw_w2_exit_align.numpy().reshape(-1),
        "sw_w2_exit_spikiness": sw_w2_exit_spikiness.numpy().reshape(-1),
        "sw_w2_exit_kurtosis": sw_w2_exit_kurtosis.numpy().reshape(-1),
        "sw_act1_emb": sw_act1_emb_arr,
    }
    sw_act2_exit, _ = _rank_sum_equal(
        sw_raw_map,
        [("sw_w2_exit_align", +1.0), ("sw_w2_exit_spikiness", +1.0), ("sw_w2_exit_kurtosis", +1.0)],
        N_sw,
    )
    sw_raw_map["sw_act2_exit"] = sw_act2_exit

    has_spine_next = spine_next is not None
    if has_spine_next:
        sw_trunk_terms: List[Tuple[str, float]] = [
            ("sw_trunk_in", +1.0),
            ("sw_trunk_out", +1.0),
            ("sw_branch_chain", +1.0),
            ("sw_h2e_reas_minus_mem", +1.0),
            ("sw_door_path_minus_cloud", +1.0),
        ]
        sw_cloud_terms: List[Tuple[str, float]] = [
            ("sw_act2_exit", +1.0),
            ("sw_act1_emb", +1.0),
            ("sw_trunk_out", -1.0),
            ("sw_branch_chain", -1.0),
            ("sw_h2e_reas_minus_mem", -1.0),
            ("sw_door_path_minus_cloud", -1.0),
        ]
    else:
        sw_trunk_terms = [
            ("sw_trunk_in", +1.0),
            ("sw_door_path_minus_cloud", +1.0),
        ]
        sw_cloud_terms = [
            ("sw_trunk_in", -1.0),
            ("sw_door_path_minus_cloud", -1.0),
        ]
    sw_trunk, _ = _rank_sum_equal(sw_raw_map, sw_trunk_terms, N_sw)
    sw_cloud, _ = _rank_sum_equal(sw_raw_map, sw_cloud_terms, N_sw)
    sw_pol = (sw_trunk - sw_cloud).reshape(E, I_exp)
    inside_expert_trunk_frac = ((sw_pol > 0.0).sum(axis=1) / float(max(1, I_exp))).astype(np.float32)
    inside_expert_purity_raw = np.maximum(inside_expert_trunk_frac, 1.0 - inside_expert_trunk_frac).astype(np.float32)
    inside_expert_purity_ratio = _z_rank(inside_expert_purity_raw).astype(np.float32)

    # 9. Exact [E] per-expert raw aggregations (sorted float64 reduction -> 0.0 Pi-invariant!)
    def _exp_mean(t: torch.Tensor) -> np.ndarray:
        return _sorted_row_mean(t).float().numpy().astype(np.float32)

    w1_emb_p95 = torch.quantile(sw_w1_emb.double(), 0.95, dim=-1).float().numpy().astype(np.float32)

    exp_raw: Dict[str, np.ndarray] = {
        "router_trunk_in": router_trunk_in,
        "router_h2e_reas_vs_mem": router_h2e_reas_vs_mem,
        "router_emb_max_cos": r_emb_st["max_cos"],
        "router_emb_top16_cos": r_emb_st["top16_mean_cos"],
        "router_emb_kurt": r_emb_st["kurtosis"],
        "router_lm_top16_cos": r_lm_st["top16_mean_cos"],
        "router_lm_kurt": r_lm_st["kurtosis"],
        "router_latent_capture": router_latent_capture,
        "router_top1_twin_cos": router_top1_twin_cos,
        "w1_trunk_in_mean": _exp_mean(sw_w1_trunk_in),
        "w3_trunk_in_mean": _exp_mean(sw_w3_trunk_in),
        "w2_next_trunk_gate_mean": _exp_mean(sw_w2_next_trunk_gate),
        "w2_next_trunk_up_mean": _exp_mean(sw_w2_next_trunk_up),
        "w2_next_router_mean": _exp_mean(sw_w2_next_router),
        "w2_next_attn_mean": _exp_mean(sw_w2_next_attn),
        "w2_next_ctrl_mean": _exp_mean(sw_w2_next_ctrl),
        "w1_h2e_reas_vs_mem_mean": _exp_mean(sw_w1_h2e_reas - sw_w1_h2e_mem),
        "w3_h2e_reas_vs_mem_mean": _exp_mean(sw_w3_h2e_reas - sw_w3_h2e_mem),
        "w2_exit_align_mean": _exp_mean(sw_w2_exit_align),
        "w2_exit_spikiness_mean": _exp_mean(sw_w2_exit_spikiness),
        "w2_exit_kurtosis_mean": _exp_mean(sw_w2_exit_kurtosis),
        "w2_exit_erank": w2_exit_erank,
        "w1_emb_align_mean": _exp_mean(sw_w1_emb),
        "w3_emb_align_mean": _exp_mean(sw_w3_emb),
        "w1_emb_align_p95": w1_emb_p95,
        "w1_w3_abs_cos_mean": _exp_mean(sw_w1_w3_abs_cos),
        "door_w1_minus_w3_global_asym_mean": _exp_mean(sw_door_asym),
        "door_w1_vs_w3_self_ratio_mean": _exp_mean(sw_door_self),
        "inside_expert_trunk_frac": inside_expert_trunk_frac,
        "inside_expert_purity_raw": inside_expert_purity_raw,
        "inside_expert_purity_ratio": inside_expert_purity_ratio,
    }

    # 10. Exact [E] Rank-Standardized Branch-Mesh Coordinates
    exp_raw["trunk_in_score"], _ = _rank_sum_equal(
        exp_raw,
        [("router_trunk_in", +1.0), ("w1_trunk_in_mean", +1.0), ("w3_trunk_in_mean", +1.0)],
        E,
    )
    exp_raw["trunk_out_score"], _ = _rank_sum_equal(
        exp_raw,
        [("w2_next_trunk_gate_mean", +1.0), ("w2_next_trunk_up_mean", +1.0)],
        E,
    )
    exp_raw["branch_chain_score"], _ = _rank_sum_equal(
        exp_raw,
        [("w2_next_router_mean", +1.0), ("w2_next_attn_mean", +1.0), ("w2_next_ctrl_mean", +1.0)],
        E,
    )
    exp_raw["h2e_reasoning_vs_memory_score"], _ = _rank_sum_equal(
        exp_raw,
        [("router_h2e_reas_vs_mem", +1.0), ("w1_h2e_reas_vs_mem_mean", +1.0), ("w3_h2e_reas_vs_mem_mean", +1.0)],
        E,
    )
    exp_raw["act2_deadend_exit_score"], _ = _rank_sum_equal(
        exp_raw,
        [
            ("w2_exit_align_mean", +1.0),
            ("w2_exit_spikiness_mean", +1.0),
            ("w2_exit_kurtosis_mean", +1.0),
            ("router_lm_top16_cos", +1.0),
            ("router_lm_kurt", +1.0),
            ("w2_exit_erank", -1.0),
        ],
        E,
    )
    exp_raw["act1_input_pin_score"], _ = _rank_sum_equal(
        exp_raw,
        [
            ("router_emb_max_cos", +1.0),
            ("router_emb_top16_cos", +1.0),
            ("router_emb_kurt", +1.0),
            ("w1_emb_align_mean", +1.0),
            ("w3_emb_align_mean", +1.0),
            ("w1_emb_align_p95", +1.0),
            ("w1_w3_abs_cos_mean", -1.0),
        ],
        E,
    )
    exp_raw["door_w1_vs_w3_score"], _ = _rank_sum_equal(
        exp_raw,
        [
            ("door_w1_minus_w3_global_asym_mean", +1.0),
            ("door_w1_vs_w3_self_ratio_mean", +1.0),
            ("w1_w3_abs_cos_mean", +1.0),
        ],
        E,
    )
    has_spine_next = spine_next is not None
    if has_spine_next:
        trb_terms: List[Tuple[str, float]] = [
            ("trunk_in_score", +1.0),
            ("trunk_out_score", +1.0),
            ("branch_chain_score", +1.0),
            ("h2e_reasoning_vs_memory_score", +1.0),
            ("door_w1_vs_w3_score", +1.0),
            ("inside_expert_trunk_frac", +1.0),
            ("act2_deadend_exit_score", -1.0),
        ]
        dcl_terms: List[Tuple[str, float]] = [
            ("act2_deadend_exit_score", +1.0),
            ("act1_input_pin_score", +1.0),
            ("trunk_in_score", -1.0),
            ("trunk_out_score", -1.0),
            ("branch_chain_score", -1.0),
            ("h2e_reasoning_vs_memory_score", -1.0),
            ("door_w1_vs_w3_score", -1.0),
            ("inside_expert_trunk_frac", -1.0),
        ]
    else:
        # Final layer (spine_next is None, e.g. L92): no downstream layer exists,
        # so W_lm exit alignment reflects active output-ready computation rather than
        # a dead-end bypass; doors_next=None + DSA constant conv_lag0_frac/alpha_0
        # degrades h2e; and L92 act1_input_pin_score opposes door_w1_vs_w3_score.
        trb_terms = [
            ("trunk_in_score", +1.0),
            ("door_w1_vs_w3_score", +1.0),
            ("inside_expert_trunk_frac", +1.0),
        ]
        dcl_terms = [
            ("trunk_in_score", -1.0),
            ("door_w1_vs_w3_score", -1.0),
            ("inside_expert_trunk_frac", -1.0),
        ]

    exp_raw["trunk_reasoning_branch_score"], _ = _rank_sum_equal(
        exp_raw,
        trb_terms,
        E,
        fallback_map=exp_raw,
        fallback_terms=[("inside_expert_purity_ratio", +1.0)],
    )
    exp_raw["deadend_cloud_leaf_score"], _ = _rank_sum_equal(
        exp_raw,
        dcl_terms,
        E,
        fallback_map=exp_raw,
        fallback_terms=[("inside_expert_purity_ratio", -1.0)],
    )

    out: Dict[str, Any] = {
        "layer_idx": int(layer_idx),
        "is_dsa": bool(is_dsa),
        "is_moe": True,
        "is_control_bus_hub": is_control_bus_hub,
        "n_narrow_heads": n_narrow_heads,
        "num_heads": nH,
        "num_experts": E,
        "num_shared_switches": num_shared_switches,
        "heads": head_coords,
        "shared_switches": shared_coords,
        "experts": exp_raw,
    }
    if return_switch_coords:
        out["expert_switches"] = {
            "sw_trunk": sw_trunk.reshape(E, I_exp).astype(np.float32),
            "sw_cloud": sw_cloud.reshape(E, I_exp).astype(np.float32),
            "sw_pol": sw_pol.astype(np.float32),
        }
    return out


# =============================================================================
# 5. Self-Test (`--selftest`): Local Mac CPU, Zero scipy/safetensors/transformers
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    # 1. Zero-scipy stats check
    r_chk = average_ranks(np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0]))
    assert np.allclose(r_chk, np.array([5.0, 1.5, 3.5, 3.5, 6.0, 1.5]), atol=1e-12)
    z_test = _z_rank(np.array([0.5, -2.0, 3.1, 3.1, -0.4, 7.2]))
    z_neg = _z_rank(-np.array([0.5, -2.0, 3.1, 3.1, -0.4, 7.2]))
    assert float(np.max(np.abs(z_test + z_neg))) < 1e-12
    assert abs(spearman_rho(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])) - 1.0) < 1e-12
    assert abs(binary_auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) - 0.75) < 1e-12

    # 2. Mini-Kimi configuration covering l=0 (Dense+KDA), l=1 (MoE+KDA), l=3 (MoE+DSA), l=92 (MoE+DSA, spine_next=None)
    H, D_lat, E, I_exp, I_sh, I_dense, nH, D_hd, V = 32, 16, 8, 256, 32, 48, 4, 8, 64
    q_lora, kv_lora, qk_nope, qk_rope = 16, 16, 8, 4
    cfg = KimiK31Config(
        vocab_size=V,
        hidden_size=H,
        num_hidden_layers=93,
        first_k_dense_replace=1,
        intermediate_size=I_dense,
        num_attention_heads=nH,
        head_dim=D_hd,
        q_lora_rank=q_lora,
        kv_lora_rank=kv_lora,
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=qk_rope,
        v_head_dim=D_hd,
        num_experts=E,
        num_experts_per_token=2,
        num_shared_experts=2,
        moe_intermediate_size=I_exp,
        routed_expert_hidden_size=D_lat,
        dsa_layers_0idx=frozenset({3, 92}),
    )

    gen = torch.Generator().manual_seed(2026)

    def _make_spine(layer_idx: int, *, uniform_head_internals: bool = False) -> Dict[str, torch.Tensor]:
        p = f"language_model.model.layers.{layer_idx}"
        sa = f"{p}.self_attn"
        w: Dict[str, torch.Tensor] = {}
        w[f"{p}.input_layernorm.weight"] = torch.ones(H)
        w[f"{p}.post_attention_layernorm.weight"] = torch.ones(H)
        if cfg.is_dsa_layer(layer_idx):
            w[f"{sa}.q_a_proj.weight"] = torch.randn(q_lora, H, generator=gen)
            w[f"{sa}.q_a_layernorm.weight"] = torch.ones(q_lora)
            w[f"{sa}.q_b_proj.weight"] = torch.randn(nH * (qk_nope + qk_rope), q_lora, generator=gen)
            w[f"{sa}.kv_a_proj_with_mqa.weight"] = torch.randn(kv_lora + qk_rope, H, generator=gen)
            w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(kv_lora)
            w[f"{sa}.kv_b_proj.weight"] = torch.randn(nH * (qk_nope + D_hd), kv_lora, generator=gen)
            w[f"{sa}.g_proj.weight"] = torch.randn(nH * D_hd, H, generator=gen)
            w[f"{sa}.o_proj.weight"] = torch.randn(H, nH * D_hd, generator=gen)
        else:
            for nm in ("q_proj", "k_proj", "v_proj", "g_proj"):
                w[f"{sa}.{nm}.weight"] = torch.randn(nH * D_hd, H, generator=gen)
            w[f"{sa}.o_proj.weight"] = torch.randn(H, nH * D_hd, generator=gen)
            w[f"{sa}.b_proj.weight"] = torch.randn(nH, H, generator=gen)
            w[f"{sa}.f_a_proj.weight"] = torch.randn(D_hd, H, generator=gen)
            if uniform_head_internals:
                fb_h = torch.randn(nH, 1, D_hd, generator=gen).expand(nH, D_hd, D_hd).reshape(nH * D_hd, D_hd).clone()
                w[f"{sa}.f_b_proj.weight"] = fb_h
                w[f"{sa}.dt_bias"] = torch.randn(nH, 1, generator=gen).expand(nH, D_hd).reshape(nH * D_hd).clone()
                for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
                    c_h = torch.randn(nH, 1, 1, 4, generator=gen).expand(nH, D_hd, 1, 4).reshape(nH * D_hd, 1, 4).clone()
                    w[f"{sa}.{nm}.weight"] = c_h
            else:
                w[f"{sa}.f_b_proj.weight"] = torch.randn(nH * D_hd, D_hd, generator=gen)
                w[f"{sa}.dt_bias"] = torch.randn(nH * D_hd, generator=gen) * 0.2
                for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
                    w[f"{sa}.{nm}.weight"] = torch.randn(nH * D_hd, 1, 4, generator=gen)
            w[f"{sa}.A_log"] = torch.randn(D_hd, generator=gen) * 0.2  # [D_hd] > nH quirk!
            w[f"{sa}.o_norm.weight"] = torch.ones(D_hd)

        if cfg.is_moe_layer(layer_idx):
            moe = f"{p}.block_sparse_moe"
            w[f"{moe}.shared_experts.gate_proj.weight"] = torch.randn(I_sh, H, generator=gen)
            w[f"{moe}.shared_experts.up_proj.weight"] = torch.randn(I_sh, H, generator=gen)
            w[f"{moe}.shared_experts.down_proj.weight"] = torch.randn(H, I_sh, generator=gen)
            w[f"{moe}.gate.weight"] = torch.randn(E, H, generator=gen)
            w[f"{moe}.routed_expert_down_proj.weight"] = torch.randn(D_lat, H, generator=gen)
            w[f"{moe}.routed_expert_norm.weight"] = torch.ones(D_lat)
            w[f"{moe}.routed_expert_up_proj.weight"] = torch.randn(H, D_lat, generator=gen)
        else:
            w[f"{p}.mlp.gate_proj.weight"] = torch.randn(I_dense, H, generator=gen)
            w[f"{p}.mlp.up_proj.weight"] = torch.randn(I_dense, H, generator=gen)
            w[f"{p}.mlp.down_proj.weight"] = torch.randn(H, I_dense, generator=gen)
        return w

    def _make_experts(spine_prev: Dict[str, torch.Tensor], spine_curr: Dict[str, torch.Tensor], l_idx: int):
        w1 = torch.randn(E, I_exp, D_lat, generator=gen)
        w2 = torch.randn(E, D_lat, I_exp, generator=gen)
        w3 = torch.randn(E, I_exp, D_lat, generator=gen)
        # Add varied per-expert latent alignment with embed/lm_head vs prev_trunk so
        # experts span distinct Trunk-vs-Cloud purities across all regimes (l=1, l=3, l=92).
        moe_p = f"language_model.model.layers.{l_idx}.block_sparse_moe"
        wd_e = spine_curr[f"{moe_p}.routed_expert_down_proj.weight"]  # [D_lat, H]
        wu_e = spine_curr[f"{moe_p}.routed_expert_up_proj.weight"]    # [H, D_lat]
        emb_dir = (embed_w["language_model.model.embed_tokens.weight"][0] @ wd_e.T)  # [D_lat]
        lm_dir = (embed_w["language_model.lm_head.weight"][0] @ wu_e)               # [D_lat]
        if l_idx == 1:
            prev_hw = spine_prev["language_model.model.layers.0.mlp.down_proj.weight"][:, 0]
        else:
            prev_hw = spine_prev[f"language_model.model.layers.{l_idx - 1}.block_sparse_moe.shared_experts.down_proj.weight"][:, 0]
        prev_dir = (wd_e @ prev_hw)  # [D_lat]
        emb_dir = emb_dir / emb_dir.norm().clamp_min(1e-6)
        lm_dir = lm_dir / lm_dir.norm().clamp_min(1e-6)
        prev_dir = prev_dir / prev_dir.norm().clamp_min(1e-6)
        for e in range(E):
            frac = ((e / float(max(1, E - 1))) ** 1.65) * 0.95
            n_c = int(round(frac * I_exp))
            if n_c > 0:
                w1[e, :n_c] = (2.5 + 0.15 * e) * emb_dir.unsqueeze(0) + 0.25 * w1[e, :n_c]
                w2[e, :, :n_c] = (2.5 + 0.15 * e) * lm_dir.unsqueeze(1) + 0.20 * w2[e, :, :n_c]
                w3[e, :n_c] = -2.0 * emb_dir.unsqueeze(0) + 0.45 * w3[e, :n_c]
            if n_c < I_exp:
                w1[e, n_c:] = (2.0 + 0.12 * e) * prev_dir.unsqueeze(0) + 0.45 * w1[e, n_c:]
                w3[e, n_c:] = 1.0 * prev_dir.unsqueeze(0) + 0.75 * w3[e, n_c:]
        return (w1, w2, w3)

    embed_w = {
        "language_model.model.embed_tokens.weight": torch.randn(V, H, generator=gen),
        "language_model.model.norm.weight": torch.ones(H),
        "language_model.lm_head.weight": torch.randn(V, H, generator=gen),
    }

    s0 = _make_spine(0, uniform_head_internals=True)
    s1 = _make_spine(1, uniform_head_internals=True)
    s2 = _make_spine(2, uniform_head_internals=True)
    s3 = _make_spine(3, uniform_head_internals=True)
    s4 = _make_spine(4, uniform_head_internals=True)
    s91 = _make_spine(91, uniform_head_internals=True)
    s92 = _make_spine(92, uniform_head_internals=True)
    exp1 = _make_experts(s0, s1, 1)
    exp3 = _make_experts(s2, s3, 3)
    exp92 = _make_experts(s91, s92, 92)

    # Run all 4 regimes: l=0, l=1, l=3, l=92
    res0 = compute_layer_branch_mesh(0, None, s0, s1, embed_w, None, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32)
    assert (not res0["is_moe"]) and res0["num_experts"] == 0 and res0["num_shared_switches"] == I_dense
    res1 = compute_layer_branch_mesh(1, s0, s1, s2, embed_w, exp1, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True)
    res1_b = compute_layer_branch_mesh(1, s0, s1, s2, embed_w, exp1, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True)
    res3 = compute_layer_branch_mesh(3, s2, s3, s4, embed_w, exp3, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32)
    res92 = compute_layer_branch_mesh(92, s91, s92, None, embed_w, exp92, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True)
    res92_b = compute_layer_branch_mesh(92, s91, s92, None, embed_w, exp92, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True)

    assert res3["is_dsa"] and res92["is_dsa"]
    assert float(np.max(np.abs(res92["experts"]["trunk_out_score"]))) == 0.0
    assert float(np.max(np.abs(res92["experts"]["branch_chain_score"]))) == 0.0

    # Also verify MXFP4 packed/scale dict input
    # Use D_lat=32, I_exp=32 for MXFP4 divisibility (I % 32 == 0)
    cfg_mx = KimiK31Config(
        vocab_size=V, hidden_size=H, num_hidden_layers=93, first_k_dense_replace=1,
        intermediate_size=I_dense, num_attention_heads=nH, head_dim=D_hd,
        q_lora_rank=q_lora, kv_lora_rank=kv_lora, qk_nope_head_dim=qk_nope, qk_rope_head_dim=qk_rope, v_head_dim=D_hd,
        num_experts=4, num_experts_per_token=2, num_shared_experts=2, moe_intermediate_size=32, routed_expert_hidden_size=32,
        dsa_layers_0idx=frozenset({3}),
    )
    s1_mx = {k: v.clone() for k, v in s1.items()}
    p1 = "language_model.model.layers.1.block_sparse_moe"
    s1_mx[f"{p1}.gate.weight"] = torch.randn(4, H, generator=gen)
    s1_mx[f"{p1}.routed_expert_down_proj.weight"] = torch.randn(32, H, generator=gen)
    s1_mx[f"{p1}.routed_expert_norm.weight"] = torch.ones(32)
    s1_mx[f"{p1}.routed_expert_up_proj.weight"] = torch.randn(H, 32, generator=gen)
    mx_dict: Dict[str, torch.Tensor] = {}
    for e in range(4):
        for proj in ("w1", "w2", "w3"):
            mx_dict[f"{p1}.experts.{e}.{proj}.weight_packed"] = torch.randint(0, 256, (32, 16), generator=gen, dtype=torch.uint8)
            mx_dict[f"{p1}.experts.{e}.{proj}.weight_scale"] = torch.randint(123, 127, (32, 1), generator=gen, dtype=torch.uint8)
    res_mx = compute_layer_branch_mesh(1, s0, s1_mx, s2, embed_w, mx_dict, cfg=cfg_mx, device=dev, expert_batch_size=2, vocab_chunk=32)
    assert res_mx["num_experts"] == 4 and np.all(np.isfinite(res_mx["experts"]["deadend_cloud_leaf_score"]))

    def _compare_meshes(a: Dict[str, Any], b: Dict[str, Any], *, check_shared: bool = True, check_raw_telemetry: bool = True) -> float:
        md = 0.0
        for k, va in a["heads"].items():
            if not check_raw_telemetry and k in ("o_lm_top16_cos", "o_lm_kurt"):
                continue
            md = max(md, float(np.max(np.abs(va - b["heads"][k]))))
        if check_shared:
            for k, va in a["shared_switches"].items():
                if not check_raw_telemetry and k in ("lm_top16_cos", "lm_kurt", "down_norm", "door_ratio_up_over_gate"):
                    continue
                md = max(md, float(np.max(np.abs(va - b["shared_switches"][k]))))
        for k, va in a["experts"].items():
            if not check_raw_telemetry and k in ("router_emb_max_cos", "router_emb_top16_cos", "router_emb_kurt", "router_lm_top16_cos", "router_lm_kurt"):
                continue
            md = max(md, float(np.max(np.abs(va - b["experts"][k]))))
        return md

    # Check non-constancy & finite values across all regimes
    for name, r_obj in (("l0", res0), ("l1", res1), ("l3", res3), ("l92", res92)):
        for cname in HEAD_REQUIRED_COORDS:
            v = r_obj["heads"][cname]
            assert np.all(np.isfinite(v)) and float(np.std(v)) > 0.1, f"{name}.heads.{cname} degenerate"
        for cname in SWITCH_REQUIRED_COORDS:
            v = r_obj["shared_switches"][cname]
            assert np.all(np.isfinite(v)) and float(np.std(v)) > 0.1, f"{name}.shared.{cname} degenerate"
        if r_obj["is_moe"]:
            for cname in EXPERT_REQUIRED_COORDS:
                v = r_obj["experts"][cname]
                assert np.all(np.isfinite(v)), f"{name}.experts.{cname} non-finite"
                if name == "l92" and cname in ("trunk_out_score", "branch_chain_score"):
                    continue
                assert float(np.std(v)) > 0.1, f"{name}.experts.{cname} degenerate"
                assert (len(np.unique(v)) / float(len(v))) > 0.85, f"{name}.experts.{cname} low uniqueness"

    # 3. 0.0 Determinism
    det_diff = _compare_meshes(res1, res1_b)

    # 4. 0.0 Internal Switch-Permutation Invariance (experts + shared switches)
    perms_e = [torch.randperm(I_exp, generator=gen) for _ in range(E)]
    w1_p = torch.stack([exp1[0][e][perms_e[e]] for e in range(E)], dim=0)
    w2_p = torch.stack([exp1[1][e][:, perms_e[e]] for e in range(E)], dim=0)
    w3_p = torch.stack([exp1[2][e][perms_e[e]] for e in range(E)], dim=0)
    perm_sh = torch.randperm(I_sh, generator=gen)
    perm_sh2 = torch.randperm(I_sh, generator=gen)
    perm_dense = torch.randperm(I_dense, generator=gen)
    s0_p = dict(s0)
    s0_p["language_model.model.layers.0.mlp.down_proj.weight"] = s0["language_model.model.layers.0.mlp.down_proj.weight"][:, perm_dense]
    s1_p = dict(s1)
    s1_p[f"{p1}.shared_experts.gate_proj.weight"] = s1[f"{p1}.shared_experts.gate_proj.weight"][perm_sh]
    s1_p[f"{p1}.shared_experts.up_proj.weight"] = s1[f"{p1}.shared_experts.up_proj.weight"][perm_sh]
    s1_p[f"{p1}.shared_experts.down_proj.weight"] = s1[f"{p1}.shared_experts.down_proj.weight"][:, perm_sh]
    p2_moe = "language_model.model.layers.2.block_sparse_moe"
    s2_p = dict(s2)
    s2_p[f"{p2_moe}.shared_experts.gate_proj.weight"] = s2[f"{p2_moe}.shared_experts.gate_proj.weight"][perm_sh2]
    s2_p[f"{p2_moe}.shared_experts.up_proj.weight"] = s2[f"{p2_moe}.shared_experts.up_proj.weight"][perm_sh2]
    s2_p[f"{p2_moe}.shared_experts.down_proj.weight"] = s2[f"{p2_moe}.shared_experts.down_proj.weight"][:, perm_sh2]

    res1_perm = compute_layer_branch_mesh(
        1, s0_p, s1_p, s2_p, embed_w, (w1_p, w2_p, w3_p),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True,
    )
    perm_diff = _compare_meshes(res1, res1_perm, check_shared=False)
    for k in SWITCH_REQUIRED_COORDS:
        perm_diff = max(perm_diff, float(np.max(np.abs(res1["shared_switches"][k][perm_sh.numpy()] - res1_perm["shared_switches"][k]))))
    for e in range(E):
        pe = perms_e[e].numpy()
        perm_diff = max(perm_diff, float(np.max(np.abs(res1["expert_switches"]["sw_pol"][e][pe] - res1_perm["expert_switches"]["sw_pol"][e]))))

    # 5. Positive wire rescaling D_c (< 1e-5)
    c_e1 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    c_e3 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    c_e2 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    w1_dc = exp1[0] * c_e1.unsqueeze(-1)
    w3_dc = exp1[2] * c_e3.unsqueeze(-1)
    w2_dc = exp1[1] / c_e2.unsqueeze(1)
    c_sh = torch.exp(torch.randn(I_sh, generator=gen) * 0.6)
    c_sh2 = torch.exp(torch.randn(I_sh, generator=gen) * 0.6)
    c_dn0 = torch.exp(torch.randn(I_dense, generator=gen) * 0.6)
    s0_dc = dict(s0)
    s0_dc["language_model.model.layers.0.mlp.down_proj.weight"] = s0["language_model.model.layers.0.mlp.down_proj.weight"] / c_dn0.unsqueeze(0)
    s1_dc = dict(s1)
    s1_dc[f"{p1}.shared_experts.gate_proj.weight"] = s1[f"{p1}.shared_experts.gate_proj.weight"] * c_sh.unsqueeze(1)
    s1_dc[f"{p1}.shared_experts.up_proj.weight"] = s1[f"{p1}.shared_experts.up_proj.weight"] * c_sh.unsqueeze(1)
    s1_dc[f"{p1}.shared_experts.down_proj.weight"] = s1[f"{p1}.shared_experts.down_proj.weight"] / c_sh.unsqueeze(0)
    s2_dc = dict(s2)
    s2_dc[f"{p2_moe}.shared_experts.gate_proj.weight"] = s2[f"{p2_moe}.shared_experts.gate_proj.weight"] * c_sh2.unsqueeze(1)
    s2_dc[f"{p2_moe}.shared_experts.up_proj.weight"] = s2[f"{p2_moe}.shared_experts.up_proj.weight"] * c_sh2.unsqueeze(1)
    s2_dc[f"{p2_moe}.shared_experts.down_proj.weight"] = s2[f"{p2_moe}.shared_experts.down_proj.weight"] / c_sh2.unsqueeze(0)
    res1_dc = compute_layer_branch_mesh(1, s0_dc, s1_dc, s2_dc, embed_w, (w1_dc, w2_dc, w3_dc), cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32)
    dc_diff = _compare_meshes(res1, res1_dc, check_raw_telemetry=False)

    # 6. Orthogonal gauge rotation Q_hw & Q_lat (< 1e-5)
    Q_hw64, _ = torch.linalg.qr(torch.randn(H, H, dtype=torch.float64, generator=gen))
    Q_lat64, _ = torch.linalg.qr(torch.randn(D_lat, D_lat, dtype=torch.float64, generator=gen))
    Q_hw = Q_hw64.float()
    Q_lat = Q_lat64.float()

    def _rot_spine(sp: Dict[str, torch.Tensor], l_idx: int) -> Dict[str, torch.Tensor]:
        out_sp = {k: v.clone() for k, v in sp.items()}
        pr = f"language_model.model.layers.{l_idx}"
        sa = f"{pr}.self_attn"
        if cfg.is_dsa_layer(l_idx):
            for nm in ("q_a_proj", "kv_a_proj_with_mqa", "g_proj"):
                out_sp[f"{sa}.{nm}.weight"] = sp[f"{sa}.{nm}.weight"] @ Q_hw.T
        else:
            for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj"):
                out_sp[f"{sa}.{nm}.weight"] = sp[f"{sa}.{nm}.weight"] @ Q_hw.T
        out_sp[f"{sa}.o_proj.weight"] = Q_hw @ sp[f"{sa}.o_proj.weight"]
        if cfg.is_moe_layer(l_idx):
            mp = f"{pr}.block_sparse_moe"
            out_sp[f"{mp}.shared_experts.gate_proj.weight"] = sp[f"{mp}.shared_experts.gate_proj.weight"] @ Q_hw.T
            out_sp[f"{mp}.shared_experts.up_proj.weight"] = sp[f"{mp}.shared_experts.up_proj.weight"] @ Q_hw.T
            out_sp[f"{mp}.shared_experts.down_proj.weight"] = Q_hw @ sp[f"{mp}.shared_experts.down_proj.weight"]
            out_sp[f"{mp}.gate.weight"] = sp[f"{mp}.gate.weight"] @ Q_hw.T
            out_sp[f"{mp}.routed_expert_down_proj.weight"] = Q_lat @ sp[f"{mp}.routed_expert_down_proj.weight"] @ Q_hw.T
            out_sp[f"{mp}.routed_expert_up_proj.weight"] = Q_hw @ sp[f"{mp}.routed_expert_up_proj.weight"] @ Q_lat.T
        else:
            out_sp[f"{pr}.mlp.gate_proj.weight"] = sp[f"{pr}.mlp.gate_proj.weight"] @ Q_hw.T
            out_sp[f"{pr}.mlp.up_proj.weight"] = sp[f"{pr}.mlp.up_proj.weight"] @ Q_hw.T
            out_sp[f"{pr}.mlp.down_proj.weight"] = Q_hw @ sp[f"{pr}.mlp.down_proj.weight"]
        return out_sp

    embed_q = {
        "language_model.model.embed_tokens.weight": embed_w["language_model.model.embed_tokens.weight"] @ Q_hw.T,
        "language_model.model.norm.weight": embed_w["language_model.model.norm.weight"],
        "language_model.lm_head.weight": embed_w["language_model.lm_head.weight"] @ Q_hw.T,
    }
    exp1_q = (exp1[0] @ Q_lat.T, Q_lat @ exp1[1], exp1[2] @ Q_lat.T)
    res1_q = compute_layer_branch_mesh(
        1, _rot_spine(s0, 0), _rot_spine(s1, 1), _rot_spine(s2, 2),
        embed_q, exp1_q, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    q_diff = _compare_meshes(res1, res1_q, check_raw_telemetry=False)

    # 7. Internal head rotations U_k, U_v, U_g (< 1e-5) on raw weights
    def _rot_heads(sp: Dict[str, torch.Tensor], l_idx: int) -> Dict[str, torch.Tensor]:
        out_sp = {k: v.clone() for k, v in sp.items()}
        sa = f"language_model.model.layers.{l_idx}.self_attn"
        U_k = torch.block_diag(*[torch.linalg.qr(torch.randn(D_hd, D_hd, dtype=torch.float64, generator=gen))[0].float() for _ in range(nH)])
        U_v = torch.block_diag(*[torch.linalg.qr(torch.randn(D_hd, D_hd, dtype=torch.float64, generator=gen))[0].float() for _ in range(nH)])
        U_g = torch.block_diag(*[torch.linalg.qr(torch.randn(D_hd, D_hd, dtype=torch.float64, generator=gen))[0].float() for _ in range(nH)])
        out_sp[f"{sa}.q_proj.weight"] = U_k @ sp[f"{sa}.q_proj.weight"]
        out_sp[f"{sa}.k_proj.weight"] = U_k @ sp[f"{sa}.k_proj.weight"]
        out_sp[f"{sa}.v_proj.weight"] = U_v @ sp[f"{sa}.v_proj.weight"]
        out_sp[f"{sa}.g_proj.weight"] = U_g @ sp[f"{sa}.g_proj.weight"]
        out_sp[f"{sa}.o_proj.weight"] = sp[f"{sa}.o_proj.weight"] @ U_v.T
        return out_sp

    res1_u = compute_layer_branch_mesh(
        1, _rot_heads(s0, 0), _rot_heads(s1, 1), _rot_heads(s2, 2),
        embed_w, exp1, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    u_diff = _compare_meshes(res1, res1_u, check_raw_telemetry=False)

    # 8. l=92_boundary (spine_next is None) determinism, permutation, D_c, and Q_hw/Q_lat invariance
    l92_det_diff = _compare_meshes(res92, res92_b)

    perms_e92 = [torch.randperm(I_exp, generator=gen) for _ in range(E)]
    w1_92p = torch.stack([exp92[0][e][perms_e92[e]] for e in range(E)], dim=0)
    w2_92p = torch.stack([exp92[1][e][:, perms_e92[e]] for e in range(E)], dim=0)
    w3_92p = torch.stack([exp92[2][e][perms_e92[e]] for e in range(E)], dim=0)
    perm_sh91 = torch.randperm(I_sh, generator=gen)
    perm_sh92 = torch.randperm(I_sh, generator=gen)
    p91_moe = "language_model.model.layers.91.block_sparse_moe"
    p92_moe = "language_model.model.layers.92.block_sparse_moe"
    s91_p = dict(s91)
    s91_p[f"{p91_moe}.shared_experts.gate_proj.weight"] = s91[f"{p91_moe}.shared_experts.gate_proj.weight"][perm_sh91]
    s91_p[f"{p91_moe}.shared_experts.up_proj.weight"] = s91[f"{p91_moe}.shared_experts.up_proj.weight"][perm_sh91]
    s91_p[f"{p91_moe}.shared_experts.down_proj.weight"] = s91[f"{p91_moe}.shared_experts.down_proj.weight"][:, perm_sh91]
    s92_p = dict(s92)
    s92_p[f"{p92_moe}.shared_experts.gate_proj.weight"] = s92[f"{p92_moe}.shared_experts.gate_proj.weight"][perm_sh92]
    s92_p[f"{p92_moe}.shared_experts.up_proj.weight"] = s92[f"{p92_moe}.shared_experts.up_proj.weight"][perm_sh92]
    s92_p[f"{p92_moe}.shared_experts.down_proj.weight"] = s92[f"{p92_moe}.shared_experts.down_proj.weight"][:, perm_sh92]
    res92_perm = compute_layer_branch_mesh(
        92, s91_p, s92_p, None, embed_w, (w1_92p, w2_92p, w3_92p),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32, return_switch_coords=True,
    )
    l92_perm_diff = _compare_meshes(res92, res92_perm, check_shared=False)
    for k in SWITCH_REQUIRED_COORDS:
        l92_perm_diff = max(l92_perm_diff, float(np.max(np.abs(res92["shared_switches"][k][perm_sh92.numpy()] - res92_perm["shared_switches"][k]))))
    for e in range(E):
        pe = perms_e92[e].numpy()
        l92_perm_diff = max(l92_perm_diff, float(np.max(np.abs(res92["expert_switches"]["sw_pol"][e][pe] - res92_perm["expert_switches"]["sw_pol"][e]))))

    c92_e1 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    c92_e3 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    c92_e2 = torch.exp(torch.randn(E, I_exp, generator=gen) * 0.6)
    w1_92dc = exp92[0] * c92_e1.unsqueeze(-1)
    w3_92dc = exp92[2] * c92_e3.unsqueeze(-1)
    w2_92dc = exp92[1] / c92_e2.unsqueeze(1)
    c91_sh = torch.exp(torch.randn(I_sh, generator=gen) * 0.6)
    c92_sh = torch.exp(torch.randn(I_sh, generator=gen) * 0.6)
    s91_dc = dict(s91)
    s91_dc[f"{p91_moe}.shared_experts.gate_proj.weight"] = s91[f"{p91_moe}.shared_experts.gate_proj.weight"] * c91_sh.unsqueeze(1)
    s91_dc[f"{p91_moe}.shared_experts.up_proj.weight"] = s91[f"{p91_moe}.shared_experts.up_proj.weight"] * c91_sh.unsqueeze(1)
    s91_dc[f"{p91_moe}.shared_experts.down_proj.weight"] = s91[f"{p91_moe}.shared_experts.down_proj.weight"] / c91_sh.unsqueeze(0)
    s92_dc = dict(s92)
    s92_dc[f"{p92_moe}.shared_experts.gate_proj.weight"] = s92[f"{p92_moe}.shared_experts.gate_proj.weight"] * c92_sh.unsqueeze(1)
    s92_dc[f"{p92_moe}.shared_experts.up_proj.weight"] = s92[f"{p92_moe}.shared_experts.up_proj.weight"] * c92_sh.unsqueeze(1)
    s92_dc[f"{p92_moe}.shared_experts.down_proj.weight"] = s92[f"{p92_moe}.shared_experts.down_proj.weight"] / c92_sh.unsqueeze(0)
    res92_dc = compute_layer_branch_mesh(
        92, s91_dc, s92_dc, None, embed_w, (w1_92dc, w2_92dc, w3_92dc),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    l92_dc_diff = _compare_meshes(res92, res92_dc, check_raw_telemetry=False)

    exp92_q = (exp92[0] @ Q_lat.T, Q_lat @ exp92[1], exp92[2] @ Q_lat.T)
    res92_q = compute_layer_branch_mesh(
        92, _rot_spine(s91, 91), _rot_spine(s92, 92), None,
        embed_q, exp92_q, cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    l92_q_diff = _compare_meshes(res92, res92_q, check_raw_telemetry=False)

    det_diff = max(det_diff, l92_det_diff)
    perm_diff = max(perm_diff, l92_perm_diff)
    dc_diff = max(dc_diff, l92_dc_diff)
    q_diff = max(q_diff, l92_q_diff)

    # 9. Synthetic isolated-expert checks:
    # (a) trunk_in_score contributes negatively to deadend_cloud_leaf_score for BOTH l=1 and l=92
    # (b) act2_deadend_exit_score is excluded when spine_next is None (l=92)
    I_iso = 64

    def _make_iso_spine(l_idx: int) -> Dict[str, torch.Tensor]:
        pr = f"language_model.model.layers.{l_idx}"
        sa = f"{pr}.self_attn"
        w: Dict[str, torch.Tensor] = {
            f"{pr}.input_layernorm.weight": torch.ones(H),
            f"{pr}.post_attention_layernorm.weight": torch.ones(H),
        }
        if cfg.is_dsa_layer(l_idx):
            w[f"{sa}.q_a_proj.weight"] = torch.zeros(q_lora, H)
            w[f"{sa}.q_a_proj.weight"][:, 16:24] = torch.randn(q_lora, 8, generator=gen)
            w[f"{sa}.q_a_layernorm.weight"] = torch.ones(q_lora)
            w[f"{sa}.q_b_proj.weight"] = torch.randn(nH * (qk_nope + qk_rope), q_lora, generator=gen)
            w[f"{sa}.kv_a_proj_with_mqa.weight"] = torch.zeros(kv_lora + qk_rope, H)
            w[f"{sa}.kv_a_proj_with_mqa.weight"][:, 16:24] = torch.randn(kv_lora + qk_rope, 8, generator=gen)
            w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(kv_lora)
            w[f"{sa}.kv_b_proj.weight"] = torch.randn(nH * (qk_nope + D_hd), kv_lora, generator=gen)
            w[f"{sa}.g_proj.weight"] = torch.zeros(nH * D_hd, H)
            w[f"{sa}.g_proj.weight"][:, 16:24] = torch.randn(nH * D_hd, 8, generator=gen)
            w[f"{sa}.o_proj.weight"] = torch.zeros(H, nH * D_hd)
            w[f"{sa}.o_proj.weight"][16:24, :] = torch.randn(8, nH * D_hd, generator=gen)
        else:
            for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj"):
                r_dim = D_hd if nm == "f_a_proj" else nH * D_hd
                mat = torch.zeros(r_dim, H)
                mat[:, 16:24] = torch.randn(r_dim, 8, generator=gen)
                if l_idx == 2:
                    mat[:, 12] = 0.5
                w[f"{sa}.{nm}.weight"] = mat
            b_mat = torch.zeros(nH, H)
            b_mat[:, 16:24] = torch.randn(nH, 8, generator=gen)
            if l_idx == 2:
                b_mat[:, 12] = 0.5
            w[f"{sa}.b_proj.weight"] = b_mat
            w[f"{sa}.o_proj.weight"] = torch.zeros(H, nH * D_hd)
            w[f"{sa}.o_proj.weight"][16:24, :] = torch.randn(8, nH * D_hd, generator=gen)
            w[f"{sa}.f_b_proj.weight"] = torch.randn(nH * D_hd, D_hd, generator=gen)
            w[f"{sa}.dt_bias"] = torch.randn(nH * D_hd, generator=gen) * 0.2
            for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
                w[f"{sa}.{nm}.weight"] = torch.randn(nH * D_hd, 1, 4, generator=gen)
            w[f"{sa}.A_log"] = torch.randn(D_hd, generator=gen) * 0.2
            w[f"{sa}.o_norm.weight"] = torch.ones(D_hd)

        if cfg.is_moe_layer(l_idx):
            mp = f"{pr}.block_sparse_moe"
            w[f"{mp}.shared_experts.gate_proj.weight"] = torch.zeros(I_sh, H)
            w[f"{mp}.shared_experts.up_proj.weight"] = torch.zeros(I_sh, H)
            w[f"{mp}.shared_experts.down_proj.weight"] = torch.zeros(H, I_sh)
            w[f"{mp}.shared_experts.gate_proj.weight"][:, 12] = 1.0
            w[f"{mp}.shared_experts.up_proj.weight"][:, 12] = 1.0
            w[f"{mp}.shared_experts.down_proj.weight"][0, :] = 1.0
            w[f"{mp}.gate.weight"] = torch.zeros(E, H)
            w[f"{mp}.gate.weight"][:, 4] = 1.0
            w[f"{mp}.routed_expert_down_proj.weight"] = torch.eye(D_lat, H)
            w[f"{mp}.routed_expert_norm.weight"] = torch.ones(D_lat)
            w[f"{mp}.routed_expert_up_proj.weight"] = torch.eye(H, D_lat)
        else:
            w[f"{pr}.mlp.gate_proj.weight"] = torch.zeros(I_dense, H)
            w[f"{pr}.mlp.up_proj.weight"] = torch.zeros(I_dense, H)
            w[f"{pr}.mlp.down_proj.weight"] = torch.zeros(H, I_dense)
            w[f"{pr}.mlp.down_proj.weight"][0, :] = 1.0
        return w

    embed_iso = {
        "language_model.model.embed_tokens.weight": torch.zeros(V, H),
        "language_model.model.norm.weight": torch.ones(H),
        "language_model.lm_head.weight": torch.zeros(V, H),
    }
    embed_iso["language_model.model.embed_tokens.weight"][0, 10] = 1.0
    embed_iso["language_model.model.embed_tokens.weight"][1:, 11] = 0.05
    embed_iso["language_model.lm_head.weight"][0, 8] = 1.0
    embed_iso["language_model.lm_head.weight"][1:, 9] = 0.05

    s0_iso = _make_iso_spine(0)
    s1_iso = _make_iso_spine(1)
    s2_iso = _make_iso_spine(2)
    s91_iso = _make_iso_spine(91)
    s92_iso = _make_iso_spine(92)

    for l_idx, sp_c in ((1, s1_iso), (92, s92_iso)):
        g_iso = torch.zeros(E, H)
        for e in range(E):
            a_e = 0.05 + 0.90 * (e / float(max(1, E - 1)))
            g_iso[e, 0] = a_e
            g_iso[e, 4] = math.sqrt(max(0.0, 1.0 - a_e * a_e))
        sp_c[f"language_model.model.layers.{l_idx}.block_sparse_moe.gate.weight"] = g_iso

    w1_iso_c = torch.zeros(E, I_iso, D_lat)
    w1_iso_c[:, :, 4] = 1.0
    w3_iso_c = torch.zeros(E, I_iso, D_lat)
    w3_iso_c[:, :, 4] = 1.0
    w2_iso_c = torch.zeros(E, D_lat, I_iso)
    w2_iso_c[:, 4, :] = 1.0

    res_iso1 = compute_layer_branch_mesh(
        1, s0_iso, s1_iso, s2_iso, embed_iso, (w1_iso_c, w2_iso_c, w3_iso_c),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    res_iso92 = compute_layer_branch_mesh(
        92, s91_iso, s92_iso, None, embed_iso, (w1_iso_c, w2_iso_c, w3_iso_c),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    l1_trunk_in_dcl_rho = spearman_rho(
        res_iso1["experts"]["trunk_in_score"],
        res_iso1["experts"]["deadend_cloud_leaf_score"],
    )
    l92_trunk_in_dcl_rho = spearman_rho(
        res_iso92["experts"]["trunk_in_score"],
        res_iso92["experts"]["deadend_cloud_leaf_score"],
    )
    assert l1_trunk_in_dcl_rho < -0.9, f"l1 trunk_in->dcl rho expected < -0.9, got {l1_trunk_in_dcl_rho}"
    assert l92_trunk_in_dcl_rho < -0.9, f"l92 trunk_in->dcl rho expected < -0.9, got {l92_trunk_in_dcl_rho}"

    # (b) Verify act2_deadend_exit_score is excluded when spine_next is None (l=92)
    s92_no_act2 = {k: v.clone() for k, v in s92_iso.items()}
    s92_no_act2["language_model.model.layers.92.block_sparse_moe.gate.weight"] = torch.zeros(E, H)
    s92_no_act2["language_model.model.layers.92.block_sparse_moe.gate.weight"][:, 4] = 1.0
    half_sw = I_iso // 2
    w1_no_act2 = torch.zeros(E, I_iso, D_lat)
    w1_no_act2[:, :half_sw, 0] = 1.0
    w1_no_act2[:, half_sw:, 10] = 1.0
    w3_no_act2 = w1_no_act2.clone()
    w2_no_act2 = torch.zeros(E, D_lat, I_iso)
    for e in range(E):
        a_e = 0.25 + 0.70 * (e / float(max(1, E - 1)))
        b_e = math.sqrt(max(0.0, 1.0 - a_e * a_e))
        w2_no_act2[e, 8, :] = a_e
        w2_no_act2[e, 9, 0::2] = b_e
        w2_no_act2[e, 9, 1::2] = -b_e

    res_no_act2 = compute_layer_branch_mesh(
        92, s91_iso, s92_no_act2, None, embed_iso, (w1_no_act2, w2_no_act2, w3_no_act2),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    l92_act2_excluded_act2_std = float(np.std(res_no_act2["experts"]["act2_deadend_exit_score"]))
    l92_act2_excluded_dcl_max = float(np.max(np.abs(res_no_act2["experts"]["deadend_cloud_leaf_score"])))
    assert l92_act2_excluded_act2_std > 0.5, f"Expected std(act2) > 0.5, got {l92_act2_excluded_act2_std}"
    assert l92_act2_excluded_dcl_max == 0.0, f"Expected max(|dcl|) == 0.0 when act2 excluded, got {l92_act2_excluded_dcl_max}"

    # (c) Planted Cloud (w1 != w3 divergent: both w3-sharp e=0..1 and w1-sharp e=2..3, non-trunk gate)
    # vs Planted Trunk (w1 == w3 aligned e=4..7, trunk gate) at L92 (spine_next is None)
    s92_9c = {k: v.clone() for k, v in s92_iso.items()}
    g_9c = torch.zeros(E, H)
    g_9c[:4, 4] = 1.0  # non-trunk gate for Cloud e=0..3
    g_9c[4:, 0] = 1.0  # trunk gate for Trunk e=4..7
    s92_9c["language_model.model.layers.92.block_sparse_moe.gate.weight"] = g_9c
    w1_9c = torch.zeros(E, I_iso, D_lat)
    w3_9c = torch.zeros(E, I_iso, D_lat)
    w2_9c = torch.zeros(E, D_lat, I_iso)
    # e=0..1: w3 sharp along dim 2, w1 diffuse over dims 5..8
    for e in (0, 1):
        w3_9c[e, :, 2] = 1.0
        for s_idx in range(I_iso):
            w1_9c[e, s_idx, 5 + (s_idx % 4)] = 1.0
        w2_9c[e, 4, :] = 1.0
    # e=2..3: w1 sharp along dim 3, w3 diffuse over dims 9..12
    for e in (2, 3):
        w1_9c[e, :, 3] = 1.0
        for s_idx in range(I_iso):
            w3_9c[e, s_idx, 9 + (s_idx % 4)] = 1.0
        w2_9c[e, 4, :] = 1.0
    # e=4..7: aligned w1 == w3 along Prev_Trunk_lat (dim 0) with slightly varied trunk mixing
    for e in range(4, E):
        t_mix = 0.05 * (e - 4)
        w1_9c[e, :, 0] = 1.0
        w1_9c[e, :, 13] = t_mix
        w3_9c[e] = w1_9c[e].clone()
        w2_9c[e, 8, :] = 1.0

    res_9c = compute_layer_branch_mesh(
        92, s91_iso, s92_9c, None, embed_iso, (w1_9c, w2_9c, w3_9c),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    dcl_9c = res_9c["experts"]["deadend_cloud_leaf_score"]
    trb_9c = res_9c["experts"]["trunk_reasoning_branch_score"]
    door_9c = res_9c["experts"]["door_w1_vs_w3_score"]
    assert float(np.min(dcl_9c[:4])) > float(np.max(dcl_9c[4:])), f"9c dcl separation failed: {dcl_9c}"
    assert float(np.min(trb_9c[4:])) > float(np.max(trb_9c[:4])), f"9c trb separation failed: {trb_9c}"
    assert float(np.min(door_9c[4:])) > float(np.max(door_9c[:4])), f"9c door separation failed: {door_9c}"
    top4_9c = set(np.argsort(-dcl_9c, kind="mergesort")[:4].tolist())
    l92_planted_cloud_selected = (top4_9c == {0, 1, 2, 3})
    assert l92_planted_cloud_selected, f"9c top-4 Cloud selection failed: {top4_9c}, dcl={dcl_9c}"

    # (d) W_lm / W_emb / O_proj invariance at L92 (spine_next is None) when sw_act2_exit flips active
    s92_9d_a = {k: v.clone() for k, v in s92_9c.items()}
    s92_9d_a["language_model.model.layers.92.self_attn.o_proj.weight"] = torch.zeros(H, nH * D_hd)
    embed_9d_a = {
        "language_model.model.embed_tokens.weight": torch.zeros(V, H),
        "language_model.model.norm.weight": torch.ones(H),
        "language_model.lm_head.weight": torch.zeros(V, H),
    }
    s92_9d_b = {k: v.clone() for k, v in s92_9d_a.items()}
    s92_9d_b["language_model.model.layers.92.self_attn.o_proj.weight"] = torch.randn(H, nH * D_hd, generator=gen) * 5.0
    embed_9d_b = {
        "language_model.model.embed_tokens.weight": torch.zeros(V, H),
        "language_model.model.norm.weight": torch.ones(H),
        "language_model.lm_head.weight": torch.zeros(V, H),
    }
    embed_9d_b["language_model.model.embed_tokens.weight"][0, 10] = 1e4
    embed_9d_b["language_model.model.embed_tokens.weight"][1:, 11] = 0.05
    embed_9d_b["language_model.lm_head.weight"][0, 8] = 1e4
    embed_9d_b["language_model.lm_head.weight"][1:, 9] = 0.05

    w1_9d = w1_9c.clone()
    w3_9d = w3_9c.clone()
    w1_9d[:4, :half_sw, 10] = 0.5
    w3_9d[:4, :half_sw, 10] = 0.25
    w2_9d = torch.zeros(E, D_lat, I_iso)
    for e in range(E):
        a_e = 0.20 + 0.75 * (e / float(max(1, E - 1)))
        b_e = math.sqrt(max(0.0, 1.0 - a_e * a_e))
        w2_9d[e, 8, :] = a_e
        w2_9d[e, 9, 0::2] = b_e
        w2_9d[e, 9, 1::2] = -b_e

    res_9d_a = compute_layer_branch_mesh(
        92, s91_iso, s92_9d_a, None, embed_9d_a, (w1_9d, w2_9d, w3_9d),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    res_9d_b = compute_layer_branch_mesh(
        92, s91_iso, s92_9d_b, None, embed_9d_b, (w1_9d, w2_9d, w3_9d),
        cfg=cfg, device=dev, expert_batch_size=4, vocab_chunk=32,
    )
    act2_flip = float(np.max(np.abs(res_9d_b["experts"]["act2_deadend_exit_score"] - res_9d_a["experts"]["act2_deadend_exit_score"])))
    l92_wlm_frac_diff = float(np.max(np.abs(res_9d_b["experts"]["inside_expert_trunk_frac"] - res_9d_a["experts"]["inside_expert_trunk_frac"])))
    l92_wlm_purity_diff = float(np.max(np.abs(res_9d_b["experts"]["inside_expert_purity_ratio"] - res_9d_a["experts"]["inside_expert_purity_ratio"])))
    l92_wlm_ti_diff = float(np.max(np.abs(res_9d_b["experts"]["trunk_in_score"] - res_9d_a["experts"]["trunk_in_score"])))
    l92_wlm_door_diff = float(np.max(np.abs(res_9d_b["experts"]["door_w1_vs_w3_score"] - res_9d_a["experts"]["door_w1_vs_w3_score"])))
    l92_wlm_dcl_diff = float(np.max(np.abs(res_9d_b["experts"]["deadend_cloud_leaf_score"] - res_9d_a["experts"]["deadend_cloud_leaf_score"])))
    l92_wlm_trb_diff = float(np.max(np.abs(res_9d_b["experts"]["trunk_reasoning_branch_score"] - res_9d_a["experts"]["trunk_reasoning_branch_score"])))
    l92_wlm_sym_diff = float(np.max(np.abs(res_9d_b["experts"]["trunk_reasoning_branch_score"] + res_9d_b["experts"]["deadend_cloud_leaf_score"])))
    assert act2_flip > 0.5, f"9d expected act2 flip > 0.5, got {act2_flip}"
    assert l92_wlm_frac_diff == 0.0, f"9d inside_expert_trunk_frac drifted: {l92_wlm_frac_diff}"
    assert l92_wlm_purity_diff == 0.0, f"9d inside_expert_purity_ratio drifted: {l92_wlm_purity_diff}"
    assert l92_wlm_ti_diff == 0.0, f"9d trunk_in_score drifted: {l92_wlm_ti_diff}"
    assert l92_wlm_door_diff == 0.0, f"9d door_w1_vs_w3_score drifted: {l92_wlm_door_diff}"
    assert l92_wlm_dcl_diff == 0.0, f"9d deadend_cloud_leaf_score drifted: {l92_wlm_dcl_diff}"
    assert l92_wlm_trb_diff == 0.0, f"9d trunk_reasoning_branch_score drifted: {l92_wlm_trb_diff}"
    assert l92_wlm_sym_diff == 0.0, f"9d trb + dcl != 0: {l92_wlm_sym_diff}"

    for forbidden in ("scipy", "safetensors", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden top-level import detected: {forbidden}"

    passed = (
        (det_diff == 0.0)
        and (perm_diff == 0.0)
        and (dc_diff < 1e-5)
        and (q_diff < 1e-5)
        and (u_diff < 1e-5)
        and (l1_trunk_in_dcl_rho < -0.9)
        and (l92_trunk_in_dcl_rho < -0.9)
        and (l92_act2_excluded_act2_std > 0.5)
        and (l92_act2_excluded_dcl_max == 0.0)
        and l92_planted_cloud_selected
        and (act2_flip > 0.5)
        and (l92_wlm_frac_diff == 0.0)
        and (l92_wlm_purity_diff == 0.0)
        and (l92_wlm_ti_diff == 0.0)
        and (l92_wlm_door_diff == 0.0)
        and (l92_wlm_dcl_diff == 0.0)
        and (l92_wlm_trb_diff == 0.0)
        and (l92_wlm_sym_diff == 0.0)
    )
    report = {
        "status": "PASS" if passed else "FAIL",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "det_diff": det_diff,
        "perm_diff": perm_diff,
        "dc_diff": dc_diff,
        "q_diff": q_diff,
        "u_diff": u_diff,
        "l92_det_diff": l92_det_diff,
        "l92_perm_diff": l92_perm_diff,
        "l92_dc_diff": l92_dc_diff,
        "l92_q_diff": l92_q_diff,
        "l1_trunk_in_dcl_rho": l1_trunk_in_dcl_rho,
        "l92_trunk_in_dcl_rho": l92_trunk_in_dcl_rho,
        "l92_act2_excluded_act2_std": l92_act2_excluded_act2_std,
        "l92_act2_excluded_dcl_max": l92_act2_excluded_dcl_max,
        "l92_planted_cloud_selected": l92_planted_cloud_selected,
        "l92_wlm_act2_flip": act2_flip,
        "l92_wlm_frac_diff": l92_wlm_frac_diff,
        "l92_wlm_purity_diff": l92_wlm_purity_diff,
        "l92_wlm_ti_diff": l92_wlm_ti_diff,
        "l92_wlm_door_diff": l92_wlm_door_diff,
        "l92_wlm_dcl_diff": l92_wlm_dcl_diff,
        "l92_wlm_trb_diff": l92_wlm_trb_diff,
        "l92_wlm_sym_diff": l92_wlm_sym_diff,
        "regimes_verified": ["l=0_dense_kda", "l=1_moe_kda", "l=3_moe_dsa", "l=92_boundary", "mxfp4_dict"],
        "threshold": 1e-5,
    }
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise AssertionError(f"pure_weight_branch_mesh --selftest FAILED: {report}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Weight Branch-Mesh Engine")
    ap.add_argument("--selftest", action="store_true", help="Run fast local CPU invariance & boundary self-test")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
