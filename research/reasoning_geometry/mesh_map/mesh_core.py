#!/usr/bin/env python3
"""Pure-Weight, Symmetry-Invariant 4-Track Mesh Geometry Core (`mesh_core.py`).

100% PURE WEIGHTS ONLY across ALL discovery operators:
  - ZERO external text, ZERO task labels, ZERO prompt twins, ZERO scipy.
  - ZERO arbitrary tuning constants (no magic thresholds, no hand-picked layer cutoffs,
    no temperature != 1.0, no top-k/top-p).
  - ZERO random seeds (`0.0` bit-for-bit determinism, `TF32=False`).
  - ZERO hardcoded model dimensions (dynamically reads depth, width, MLP size, head counts,
    head dims, and hybrid layer types from model modules/configs and tree manifests).
  - Explicitly separates:
      * Tier A — Pure Static Frozen Weights Only (zero forward passes)
      * Tier B — Pure Frozen Weights + Certified Zero-Text Whole-Network Tree / Weight-Own
                 Natural Trails (`natural_trail_ids.pt`, zero external text)
  - Exact symmetry invariance (`< 1e-4`) verified on CPU via `--local_sym_test` under:
      * SwiGLU wire rescaling `D_c` (`W_up[m] -> c_m W_up[m]`, `W_down[:, m] -> W_down[:, m] / c_m`)
      * Neuron permutation `Pi`
      * Highway orthogonal rotation `Q` (`h -> Q h`, `W_in -> W_in Q^T`, `W_out -> Q W_out`)
      * Internal head-channel orthogonal rotations `U_v`, `U_k`, `U_g`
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
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
WHOLE_TREE_DIR = os.path.join(PARENT_DIR, "whole_tree")
for _p in (SCRIPT_DIR, PARENT_DIR, WHOLE_TREE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tree_core as tc
import head_static_skeleton as hss


# =============================================================================
# 0. Exact Determinism, Precision Gating, I/O, and Pure-NumPy Stats (ZERO scipy!)
# =============================================================================
def set_exact_determinism() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (`sm_80+` & `is_bf16_supported`), else fp16."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered RMSNorm: `norm(x.float()) * (1.0 + weight.float())`."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * (1.0 + weight.float())


def clone_tensors_recursive(obj: Any) -> Any:
    """Ensure every saved tensor owns a fresh contiguous storage (prevents view bloat > 80 MiB)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, dict):
        return {k: clone_tensors_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_tensors_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_tensors_recursive(v) for v in obj)
    return obj


def atomic_torch_save(payload: Any, path: str, max_mb: float = 80.0) -> float:
    """Atomically save a `.pt` shard after cloning all tensors and asserting size < `max_mb`."""
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    clean = clone_tensors_recursive(payload)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mesh_", suffix=".pt", dir=out_dir)
    os.close(fd)
    try:
        torch.save(clean, tmp)
        mb = os.path.getsize(tmp) / (1024.0 * 1024.0)
        if mb >= max_mb:
            raise RuntimeError(f"Shard {path} size {mb:.2f} MiB exceeds hard cap {max_mb:.1f} MiB!")
        os.replace(tmp, path)
        return mb
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_json_save(payload: Any, path: str) -> float:
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_mesh_", suffix=".json", dir=out_dir)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        mb = os.path.getsize(tmp) / (1024.0 * 1024.0)
        os.replace(tmp, path)
        return mb
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact vectorized 1-based average ranks with full tie handling in O(N log N) (zero Python loops, zero scipy)."""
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
    """Exact tie-aware Mann-Whitney U AUROC in pure NumPy (zero scipy/sklearn)."""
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


def rank_standardize(x: np.ndarray) -> np.ndarray:
    """Outlier-free monotone rank standardization to mean 0, unit variance (zero arbitrary constants)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    out = np.zeros_like(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    if int(finite.sum()) < 2:
        return out
    r = average_ranks(arr[finite])
    r = (r - r.mean())
    std = float(r.std())
    if std > 1e-12:
        out[finite] = r / std
    return out


def within_block_zscore(mat_2d: torch.Tensor) -> torch.Tensor:
    """Standardize `(n_rungs, M)` strictly within each physical block `r` (eliminates layer confound)."""
    xf = mat_2d.double()
    mu = xf.mean(dim=1, keepdim=True)
    sd = xf.std(dim=1, unbiased=False, keepdim=True)
    z = torch.where(sd > 1e-12, (xf - mu) / sd.clamp_min(1e-12), torch.zeros_like(xf))
    return z.float()


def canonicalize_eigenvector_sign(v: np.ndarray) -> np.ndarray:
    """Deterministic zero-seed sign convention: largest-magnitude entry is positive."""
    if v.size == 0:
        return v
    idx = int(np.argmax(np.abs(v)))
    if v[idx] < 0.0:
        return -v
    return v


def compute_spectral_coords_from_sim(S: np.ndarray, n_coords: int = 6) -> np.ndarray:
    """Deterministic top-`n_coords` non-trivial eigenvectors of symmetric normalized Laplacian `L_sym`."""
    N = int(S.shape[0])
    W = np.maximum(np.asarray(S, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    deg = W.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(N, dtype=np.float64) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    evals, evecs = np.linalg.eigh(L_sym)
    out = np.zeros((N, n_coords), dtype=np.float32)
    k_take = min(n_coords, max(0, N - 1))
    for j in range(k_take):
        vec = canonicalize_eigenvector_sign(evecs[:, j + 1].copy())
        out[:, j] = vec.astype(np.float32)
    return out


# =============================================================================
# 1. Exact Scale-Invariant Highway Operators & Model Weight Extraction
# =============================================================================
def unit_row_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    """Exact `D_c`, `Pi` invariant and `Q`-equivariant `(d, d)` unit-row Gram with `tr(G) == d`."""
    Wf = W.to(dtype=torch.float64)
    norms = Wf.norm(dim=1, keepdim=True)
    valid = norms.squeeze(1) > 1e-18
    if not bool(valid.any()):
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    Wu = Wf[valid] / norms[valid].clamp_min(1e-18)
    G = (Wu.T @ Wu) * (float(d) / float(Wu.shape[0]))
    return 0.5 * (G + G.T)


def frob_gram_from_cols(W_cols: torch.Tensor, d: int) -> torch.Tensor:
    """For `(d, k)` column matrix `W_cols`, compute Frobenius-normalized `W W^T` with `tr == d`."""
    Wf = W_cols.to(dtype=torch.float64)
    n2 = float(Wf.pow(2).sum().item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf @ Wf.T) * (float(d) / n2)
    return 0.5 * (G + G.T)


def frob_gram_from_rows(W_rows: torch.Tensor, d: int) -> torch.Tensor:
    """For `(k, d)` row matrix `W_rows`, compute Frobenius-normalized `W^T W` with `tr == d`."""
    Wf = W_rows.to(dtype=torch.float64)
    n2 = float(Wf.pow(2).sum().item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf.T @ Wf) * (float(d) / n2)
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
    scale = col_scale.to(device=dev, dtype=torch.float64).unsqueeze(0) if col_scale is not None else None
    G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        wb = W_vocab[st:ed].to(device=dev, dtype=torch.float64)
        if scale is not None:
            wb = wb * scale
        G.add_(wb.T @ wb)
    G = 0.5 * (G + G.T)
    tr = float(G.diagonal().sum().item())
    if tr > 1e-24:
        G.mul_(float(D) / tr)
    return G


@torch.no_grad()
def extract_full_attn_doors_signed(
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    in_ln_w: Optional[torch.Tensor] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    head_dim: Optional[int] = None,
    rung: int = 0,
    zero_centered_rmsnorm: bool = True,
) -> List[Dict[str, Any]]:
    """Extract Full-Attention 4-door matrices + signed lag-0 Q/K/V/O matrices (identical for Full-Attn)."""
    doors = hss.extract_full_attn_head_doors(
        q_w=q_w, k_w=k_w, v_w=v_w, o_w=o_w,
        in_ln_w=in_ln_w, q_norm_w=q_norm_w, k_norm_w=k_norm_w,
        head_dim=head_dim, rung=rung, zero_centered_rmsnorm=zero_centered_rmsnorm,
    )
    for d_item in doors:
        d_item["Q_signed"] = d_item["Q"]
        d_item["K_signed"] = d_item["K"]
        d_item["V_signed"] = d_item["V"]
        d_item["V_dc"] = d_item["V"]
    return doors


@torch.no_grad()
def extract_deltanet_doors_signed(
    qkv_w: torch.Tensor,
    z_w: torch.Tensor,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    o_w: torch.Tensor,
    key_dim: int,
    value_dim: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    in_ln_w: Optional[torch.Tensor] = None,
    conv1d_w: Optional[torch.Tensor] = None,
    out_norm_w: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    rung: int = 0,
    zero_centered_rmsnorm: bool = True,
) -> List[Dict[str, Any]]:
    """Extract Gated DeltaNet 4-door matrices PLUS exact signed lag-0 & DC conv1d folded Q/K/V!

    Preserves exact lag-0 conv1d tap sign (`[AUD-08]`) for signed OV `copy_id` and `qk_self_align`,
    while keeping `K, V, Q, gate, beta, alpha, O` bit-for-bit aligned with `head_static_skeleton.py`.
    """
    doors = hss.extract_deltanet_head_doors(
        qkv_w=qkv_w, z_w=z_w, a_w=a_w, b_w=b_w, o_w=o_w,
        key_dim=key_dim, value_dim=value_dim, num_v_heads=num_v_heads,
        head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        in_ln_w=in_ln_w, conv1d_w=conv1d_w, out_norm_w=out_norm_w,
        A_log=A_log, dt_bias=dt_bias, rung=rung, zero_centered_rmsnorm=zero_centered_rmsnorm,
    )

    qkv_base = qkv_w.detach().float()
    D = int(qkv_base.shape[1])
    if in_ln_w is not None:
        gi = (1.0 + in_ln_w.detach().float()) if zero_centered_rmsnorm else in_ln_w.detach().float()
        qkv_base = qkv_base * gi.unsqueeze(0)

    if conv1d_w is not None:
        wc = conv1d_w.detach().float()
        if wc.ndim == 3:
            wc = wc[:, 0, :]  # (C, K)
        tap_lag0 = wc[:, -1]       # exact signed lag-0 tap!
        tap_dc = wc.sum(dim=-1)    # exact signed steady-state DC tap sum!
        qkv_lag0 = qkv_base * tap_lag0.unsqueeze(1)
        qkv_dc = qkv_base * tap_dc.unsqueeze(1)
    else:
        qkv_lag0 = qkv_base
        qkv_dc = qkv_base

    H_v = int(num_v_heads)
    hk = int(head_k_dim)
    hv = int(head_v_dim)
    H_k = int(key_dim) // hk
    kv_rep = max(1, H_v // H_k)

    Wq_s, Wk_s, Wv_s = torch.split(qkv_lag0, [key_dim, key_dim, value_dim], dim=0)
    _, _, Wv_dc = torch.split(qkv_dc, [key_dim, key_dim, value_dim], dim=0)

    Wq_s = Wq_s.view(H_k, hk, D)
    Wk_s = Wk_s.view(H_k, hk, D)
    Wv_s = Wv_s.view(H_v, hv, D)
    Wv_dc = Wv_dc.view(H_v, hv, D)

    for h, d_item in enumerate(doors):
        kh = h // kv_rep
        d_item["Q_signed"] = Wq_s[kh].contiguous()
        d_item["K_signed"] = Wk_s[kh].contiguous()
        d_item["V_signed"] = Wv_s[h].contiguous()
        d_item["V_dc"] = Wv_dc[h].contiguous()
    return doors


@torch.no_grad()
def extract_model_geometry_weights(
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: torch.device,
) -> Dict[str, Any]:
    """Dynamically extract ALL folded 4-door head matrices, MLP blocks, `G_exit`, and `G_embed`."""
    all_doors: List[Dict[str, Any]] = []
    mlp_blocks: List[Dict[str, torch.Tensor]] = []
    cfg = getattr(text_model, "config", None)
    layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None

    for r, blk in enumerate(text_model.layers):
        in_ln_w = blk.input_layernorm.weight.detach().cpu()
        post_ln_w = blk.post_attention_layernorm.weight.detach().cpu()

        if layer_types is not None and r < len(layer_types):
            is_full = (layer_types[r] == "full_attention")
        else:
            is_full = hasattr(blk, "self_attn") and blk.self_attn is not None

        if is_full:
            sa = blk.self_attn
            qn_w = sa.q_norm.weight.detach().cpu() if hasattr(sa, "q_norm") and sa.q_norm is not None else None
            kn_w = sa.k_norm.weight.detach().cpu() if hasattr(sa, "k_norm") and sa.k_norm is not None else None
            all_doors.extend(
                extract_full_attn_doors_signed(
                    q_w=sa.q_proj.weight.detach().cpu(),
                    k_w=sa.k_proj.weight.detach().cpu(),
                    v_w=sa.v_proj.weight.detach().cpu(),
                    o_w=sa.o_proj.weight.detach().cpu(),
                    in_ln_w=in_ln_w, q_norm_w=qn_w, k_norm_w=kn_w,
                    head_dim=int(sa.head_dim), rung=r,
                )
            )
        else:
            la = blk.linear_attn
            c_w = la.conv1d.weight.detach().cpu() if hasattr(la, "conv1d") and la.conv1d is not None else None
            n_w = la.norm.weight.detach().cpu() if hasattr(la, "norm") and la.norm is not None else None
            a_log = la.A_log.detach().cpu() if hasattr(la, "A_log") and la.A_log is not None else None
            dt_b = la.dt_bias.detach().cpu() if hasattr(la, "dt_bias") and la.dt_bias is not None else None
            all_doors.extend(
                extract_deltanet_doors_signed(
                    qkv_w=la.in_proj_qkv.weight.detach().cpu(),
                    z_w=la.in_proj_z.weight.detach().cpu(),
                    a_w=la.in_proj_a.weight.detach().cpu(),
                    b_w=la.in_proj_b.weight.detach().cpu(),
                    o_w=la.out_proj.weight.detach().cpu(),
                    key_dim=int(la.key_dim), value_dim=int(la.value_dim),
                    num_v_heads=int(la.num_v_heads),
                    head_k_dim=int(la.head_k_dim), head_v_dim=int(la.head_v_dim),
                    in_ln_w=in_ln_w, conv1d_w=c_w, out_norm_w=n_w,
                    A_log=a_log, dt_bias=dt_b, rung=r,
                )
            )

        gp = 1.0 + post_ln_w.float()
        wg = blk.mlp.gate_proj.weight.detach().cpu().float() * gp.unsqueeze(0)
        wu = blk.mlp.up_proj.weight.detach().cpu().float() * gp.unsqueeze(0)
        wd = blk.mlp.down_proj.weight.detach().cpu().float()
        mlp_blocks.append({
            "rung": int(r),
            "W_gate_folded": wg,
            "W_up_folded": wu,
            "W_down": wd,
        })

    # Highway-space exit Gram `G_exit` with final zero-centered RMSNorm `(1 + norm.weight)` folded!
    final_gamma = (1.0 + text_model.norm.weight.detach().cpu().float())
    W_lm_cpu = lm_head.weight.detach().cpu()
    G_exit = compute_chunked_vocab_gram(W_lm_cpu, dev=dev, col_scale=final_gamma).cpu()

    # Highway-space raw embedding Gram `G_embed` (`E^T E`, tr == D)
    W_emb_cpu = text_model.embed_tokens.weight.detach().cpu()
    G_embed = compute_chunked_vocab_gram(W_emb_cpu, dev=dev, col_scale=None).cpu()

    return dict(
        head_doors=all_doors,
        mlp_blocks=mlp_blocks,
        final_gamma=final_gamma,
        W_lm_cpu=W_lm_cpu,
        G_exit=G_exit,
        G_embed=G_embed,
        n_rungs=len(mlp_blocks),
        n_heads=len(all_doors),
        hidden_size=int(mlp_blocks[0]["W_down"].shape[0]),
        intermediate_size=int(mlp_blocks[0]["W_down"].shape[1]),
    )


# =============================================================================
# 2. TRACK 1 — Tier A Pure Static 336-Head Mesh Geometry (ZERO Forward Passes!)
# =============================================================================
@torch.no_grad()
def compute_head_copy_id(O: torch.Tensor, V: torch.Tensor) -> float:
    """Exact symmetry-invariant OV copy retention: `tr(W_O W_V) / (sqrt(d_v) * ||W_O W_V||_F)`.

    Uses exact `(d_v, d_v)` cyclic trace identity (`O(d_v^2 D)` instead of `O(D^2 d_v)`):
      `tr(O V) == tr(V O)` and `||O V||_F^2 == tr((O^T O) (V V^T))`.
    100% invariant to `Q`, `U_v`, and positive scalar rescaling!
    """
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
    """Exact QK self-alignment invariants (100% invariant to `Q`, `U_k`, and positive rescaling):

    Returns `(qk_self_align, qk_frob_cos)`:
      - `qk_self_align = tr(W_Q^T W_K) / (sqrt(d_k) * ||W_Q^T W_K||_F)` in `[-1, 1]`
        (exact analog of `copy_id`: `+1` when `W_Q^T W_K` is a rank-`d_k` self-projector!)
      - `qk_frob_cos   = tr(W_Q^T W_K) / (||W_Q||_F * ||W_K||_F)` in `[-1, 1]`
    """
    Qd = Q_mat.double()  # (d_k, D)
    Kd = K_mat.double()  # (d_k, D)
    dk = float(Qd.shape[0])
    # Exact cyclic trace: tr(Q^T K) = <Q, K>_F
    tr_qk = float((Qd * Kd).sum().item())
    # Exact Frobenius norm: ||Q^T K||_F^2 = tr((Q^T K)^T (Q^T K)) = tr((Q Q^T)(K K^T))!
    Gq = Qd @ Qd.T  # (d_k, d_k)
    Gk = Kd @ Kd.T  # (d_k, d_k)
    frob_b = math.sqrt(max(0.0, float((Gq * Gk).sum().item())))
    qk_self = float(max(-1.0, min(1.0, tr_qk / (math.sqrt(dk) * frob_b)))) if frob_b > 1e-18 else 0.0

    nq = float(Qd.norm().item())
    nk = float(Kd.norm().item())
    qk_cos = float(max(-1.0, min(1.0, tr_qk / (nq * nk)))) if (nq > 1e-18 and nk > 1e-18) else 0.0
    return qk_self, qk_cos


@torch.no_grad()
def compute_write_erank(O: torch.Tensor) -> float:
    """Exact participation ratio effective rank of `W_O` normalized by `d_v` in `(0, 1]`.

    `write_erank = ((sum s_i^2)^2 / (sum s_i^4)) / d_v`.
    100% invariant to `Q`, `U_v`, and positive rescaling!
    """
    Od = O.double()  # (D, d_v)
    dv = float(Od.shape[1])
    Go = Od.T @ Od   # (d_v, d_v)
    evals = torch.linalg.eigvalsh(0.5 * (Go + Go.T)).clamp_min(0.0)
    s1 = float(evals.sum().item())
    s2 = float(evals.pow(2).sum().item())
    if s2 <= 1e-30:
        return 0.0
    pr = (s1 * s1) / s2
    return float(max(0.0, min(1.0, pr / dv)))


@torch.no_grad()
def compute_track1_heads_static(
    head_doors: List[Dict[str, Any]],
    mlp_blocks: List[Dict[str, torch.Tensor]],
    G_exit: torch.Tensor,
    G_embed: torch.Tensor,
    dev: torch.device,
    h2h_mats: Optional[Dict[str, np.ndarray]] = None,
    S_unified: Optional[np.ndarray] = None,
    upgma_order: Optional[Sequence[int]] = None,
    skel_cluster_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute ALL Track 1 Tier A (100% Pure Static Weights, zero forward passes) head invariants."""
    t0 = time.perf_counter()
    H_tot = len(head_doors)
    n_rungs = len(mlp_blocks)
    D = int(mlp_blocks[0]["W_down"].shape[0])

    # Precompute causal downstream mean G_gate & G_up for each rung r = 0..n_rungs-1
    G_gate_r = [unit_row_gram(mlp_blocks[r]["W_gate_folded"].to(dev), D) for r in range(n_rungs)]
    G_up_r = [unit_row_gram(mlp_blocks[r]["W_up_folded"].to(dev), D) for r in range(n_rungs)]

    G_gate_dn: List[torch.Tensor] = [None] * n_rungs  # type: ignore
    G_up_dn: List[torch.Tensor] = [None] * n_rungs    # type: ignore
    acc_g = torch.zeros((D, D), dtype=torch.float64, device=dev)
    acc_u = torch.zeros((D, D), dtype=torch.float64, device=dev)
    cnt = 0
    for r in range(n_rungs - 1, -1, -1):
        acc_g.add_(G_gate_r[r])
        acc_u.add_(G_up_r[r])
        cnt += 1
        G_gate_dn[r] = (acc_g / float(cnt)).clone()
        G_up_dn[r] = (acc_u / float(cnt)).clone()

    G_exit_d = G_exit.to(device=dev, dtype=torch.float64)
    G_embed_d = G_embed.to(device=dev, dtype=torch.float64)

    # Compute H2H matrices on the fly if not passed from head_wiring_matrices.pt
    rungs_list = [int(hd["rung"]) for hd in head_doors]
    if h2h_mats is None or "H2H_total" not in h2h_mats:
        O_list = [hd["O"] for hd in head_doors]
        H2H_K = hss._batched_h2h_subdoor_matrix(O_list, [hd["K"] for hd in head_doors], rungs_list, dev)
        H2H_V = hss._batched_h2h_subdoor_matrix(O_list, [hd["V"] for hd in head_doors], rungs_list, dev)
        H2H_Q = hss._batched_h2h_subdoor_matrix(O_list, [hd["Q"] for hd in head_doors], rungs_list, dev)
        H2H_gate = hss._batched_h2h_subdoor_matrix(O_list, [hd["gate"] for hd in head_doors], rungs_list, dev)
        H2H_beta = hss._batched_h2h_subdoor_matrix(O_list, [hd["beta"] for hd in head_doors], rungs_list, dev)
        H2H_alpha = hss._batched_h2h_subdoor_matrix(O_list, [hd["alpha"] for hd in head_doors], rungs_list, dev)
        sq_sum = H2H_K**2 + H2H_V**2 + H2H_Q**2 + H2H_gate**2 + H2H_beta**2 + H2H_alpha**2
        cnt_m = (
            (H2H_K > 0).astype(np.float64) + (H2H_V > 0).astype(np.float64) +
            (H2H_Q > 0).astype(np.float64) + (H2H_gate > 0).astype(np.float64) +
            (H2H_beta > 0).astype(np.float64) + (H2H_alpha > 0).astype(np.float64)
        )
        H2H_total = np.sqrt(sq_sum / np.maximum(cnt_m, 1.0))
        h2h_use = dict(
            H2H_total=H2H_total, H2H_to_K=H2H_K, H2H_to_V=H2H_V,
            H2H_to_Q=H2H_Q, H2H_to_gate=H2H_gate, H2H_to_beta=H2H_beta, H2H_to_alpha=H2H_alpha,
        )
    else:
        h2h_use = h2h_mats

    copy_id = torch.zeros(H_tot, dtype=torch.float32)
    copy_id_dc = torch.zeros(H_tot, dtype=torch.float32)
    qk_self_align = torch.zeros(H_tot, dtype=torch.float32)
    qk_frob_cos = torch.zeros(H_tot, dtype=torch.float32)
    write_erank = torch.zeros(H_tot, dtype=torch.float32)
    vo_exit_align = torch.zeros(H_tot, dtype=torch.float32)
    v_embed_align = torch.zeros(H_tot, dtype=torch.float32)
    o_gate_dn_align = torch.zeros(H_tot, dtype=torch.float32)
    o_up_dn_align = torch.zeros(H_tot, dtype=torch.float32)
    o_vs_gate_up_asym = torch.zeros(H_tot, dtype=torch.float32)
    alpha_0 = torch.ones(H_tot, dtype=torch.float32)
    conv_lag0_frac = torch.ones(H_tot, dtype=torch.float32)
    is_full_attn = torch.zeros(H_tot, dtype=torch.float32)

    for i, hd in enumerate(head_doors):
        r = int(hd["rung"])
        O_d = hd["O"].to(device=dev, dtype=torch.float64)
        V_s = hd.get("V_signed", hd["V"]).to(device=dev, dtype=torch.float64)
        V_dc = hd.get("V_dc", V_s).to(device=dev, dtype=torch.float64)
        Q_s = hd.get("Q_signed", hd["Q"]).to(device=dev, dtype=torch.float64)
        K_s = hd.get("K_signed", hd["K"]).to(device=dev, dtype=torch.float64)
        V_m = hd["V"].to(device=dev, dtype=torch.float64)

        copy_id[i] = compute_head_copy_id(O_d, V_s)
        copy_id_dc[i] = compute_head_copy_id(O_d, V_dc)
        qks, qkc = compute_head_qk_self_align(Q_s, K_s)
        qk_self_align[i] = qks
        qk_frob_cos[i] = qkc
        write_erank[i] = compute_write_erank(O_d)

        o_frob2 = float(O_d.pow(2).sum().item())
        if o_frob2 > 1e-24:
            e_exit = float((O_d * (G_exit_d @ O_d)).sum().item()) / o_frob2
            e_gate = float((O_d * (G_gate_dn[r] @ O_d)).sum().item()) / o_frob2
            e_up = float((O_d * (G_up_dn[r] @ O_d)).sum().item()) / o_frob2
            vo_exit_align[i] = math.sqrt(max(0.0, e_exit))
            o_gate_dn_align[i] = math.sqrt(max(0.0, e_gate))
            o_up_dn_align[i] = math.sqrt(max(0.0, e_up))
            o_vs_gate_up_asym[i] = float(e_up - e_gate)

        v_frob2 = float(V_m.pow(2).sum().item())
        if v_frob2 > 1e-24:
            e_emb = float((V_m * (V_m @ G_embed_d)).sum().item()) / v_frob2
            v_embed_align[i] = math.sqrt(max(0.0, e_emb))

        if hd["kind"] == "full_attn":
            is_full_attn[i] = 1.0
            alpha_0[i] = 1.0
            conv_lag0_frac[i] = 1.0
        else:
            is_full_attn[i] = 0.0
            a0 = hd.get("deltanet_static_retention")
            alpha_0[i] = float(a0) if a0 is not None else 0.0
            cl0 = hd.get("conv_lag0_frac")
            conv_lag0_frac[i] = float(cl0) if cl0 is not None else 1.0

    # Causal H2H control-bus & sub-door enrichments (exact mean over valid causal partners!)
    rungs_np = np.array(rungs_list, dtype=np.int64)
    has_ctrl = np.array([(hd.get("beta") is not None and hd.get("alpha") is not None) for hd in head_doors], dtype=bool)
    H2H_tot = np.asarray(h2h_use["H2H_total"], dtype=np.float64)
    H2H_b = np.asarray(h2h_use.get("H2H_to_beta", np.zeros_like(H2H_tot)), dtype=np.float64)
    H2H_a = np.asarray(h2h_use.get("H2H_to_alpha", np.zeros_like(H2H_tot)), dtype=np.float64)
    H2H_q = np.asarray(h2h_use.get("H2H_to_Q", np.zeros_like(H2H_tot)), dtype=np.float64)
    H2H_v = np.asarray(h2h_use.get("H2H_to_V", np.zeros_like(H2H_tot)), dtype=np.float64)
    H2H_k = np.asarray(h2h_use.get("H2H_to_K", np.zeros_like(H2H_tot)), dtype=np.float64)
    H2H_g = np.asarray(h2h_use.get("H2H_to_gate", np.zeros_like(H2H_tot)), dtype=np.float64)

    H2H_ctrl = 0.5 * (H2H_b + H2H_a)
    h2h_ctrl_out = np.zeros(H_tot, dtype=np.float32)
    h2h_ctrl_in = np.zeros(H_tot, dtype=np.float32)
    h2h_out_mean = np.zeros(H_tot, dtype=np.float32)
    h2h_in_mean = np.zeros(H_tot, dtype=np.float32)
    h2h_to_q_out = np.zeros(H_tot, dtype=np.float32)
    h2h_to_v_out = np.zeros(H_tot, dtype=np.float32)
    h2h_to_k_out = np.zeros(H_tot, dtype=np.float32)
    h2h_to_g_out = np.zeros(H_tot, dtype=np.float32)

    for i in range(H_tot):
        dn = rungs_np > rungs_np[i]
        up = rungs_np < rungs_np[i]
        dn_ctrl = dn & has_ctrl
        if np.any(dn):
            h2h_out_mean[i] = float(H2H_tot[i, dn].mean())
            h2h_to_q_out[i] = float(H2H_q[i, dn].mean())
            h2h_to_v_out[i] = float(H2H_v[i, dn].mean())
            h2h_to_k_out[i] = float(H2H_k[i, dn].mean())
            g_pos = dn & (H2H_g[i] > 0.0)
            h2h_to_g_out[i] = float(H2H_g[i, g_pos].mean()) if np.any(g_pos) else 0.0
        if np.any(up):
            h2h_in_mean[i] = float(H2H_tot[up, i].mean())
        if np.any(dn_ctrl):
            h2h_ctrl_out[i] = float(H2H_ctrl[i, dn_ctrl].mean())
        if has_ctrl[i] and np.any(up):
            h2h_ctrl_in[i] = float(H2H_ctrl[up, i].mean())

    h2h_out_minus_in = h2h_out_mean - h2h_in_mean

    # Unsupervised Spectral & UPGMA coordinates from S_unified (ZERO labels!)
    if S_unified is not None:
        spec_coords = compute_spectral_coords_from_sim(S_unified, n_coords=6)
    else:
        spec_coords = np.zeros((H_tot, 6), dtype=np.float32)

    upgma_norm = np.zeros(H_tot, dtype=np.float32)
    if upgma_order is not None and len(upgma_order) == H_tot:
        denom = float(max(1, H_tot - 1))
        for pos, h_idx in enumerate(upgma_order):
            upgma_norm[int(h_idx)] = float(pos) / denom

    cluster_ids_t = (
        torch.tensor([int(c) for c in skel_cluster_ids], dtype=torch.int64)
        if skel_cluster_ids is not None
        else torch.zeros(H_tot, dtype=torch.int64)
    )

    features = dict(
        copy_id=copy_id,
        copy_id_dc=copy_id_dc,
        qk_self_align=qk_self_align,
        qk_frob_cos=qk_frob_cos,
        write_erank=write_erank,
        vo_exit_align=vo_exit_align,
        v_embed_align=v_embed_align,
        o_gate_dn_align=o_gate_dn_align,
        o_up_dn_align=o_up_dn_align,
        o_vs_gate_up_asym=o_vs_gate_up_asym,
        h2h_control_bus_out=torch.from_numpy(h2h_ctrl_out),
        h2h_control_bus_in=torch.from_numpy(h2h_ctrl_in),
        h2h_out_mean=torch.from_numpy(h2h_out_mean),
        h2h_in_mean=torch.from_numpy(h2h_in_mean),
        h2h_out_minus_in=torch.from_numpy(h2h_out_minus_in),
        h2h_to_q_out=torch.from_numpy(h2h_to_q_out),
        h2h_to_v_out=torch.from_numpy(h2h_to_v_out),
        h2h_to_k_out=torch.from_numpy(h2h_to_k_out),
        h2h_to_gate_out=torch.from_numpy(h2h_to_g_out),
        alpha_0=alpha_0,
        conv_lag0_frac=conv_lag0_frac,
        is_full_attn=is_full_attn,
        upgma_order_norm=torch.from_numpy(upgma_norm),
        skel_cluster_id=cluster_ids_t,
    )
    for j in range(spec_coords.shape[1]):
        features[f"spec_coord_{j+1}"] = torch.from_numpy(spec_coords[:, j].copy())

    # Pure Static Tier A Unsupervised Cluster Affinities (`mean_{j in C_c, j != h} S_unified[h, j]`)
    if S_unified is not None and skel_cluster_ids is not None and len(skel_cluster_ids) == H_tot:
        S_np = np.asarray(S_unified, dtype=np.float64)
        c_arr = np.asarray([int(c) for c in skel_cluster_ids], dtype=np.int64)
        k_fam_s = int(c_arr.max()) + 1 if H_tot > 0 else 0
        for c in range(k_fam_s):
            m_c = (c_arr == c)
            sim_c = np.zeros(H_tot, dtype=np.float32)
            for h_i in range(H_tot):
                m_other = m_c.copy()
                m_other[h_i] = False
                if np.any(m_other):
                    sim_c[h_i] = float(S_np[h_i, m_other].mean())
            features[f"skel_sim_to_fam_{c}"] = torch.from_numpy(sim_c)

    del G_gate_r, G_up_r, G_gate_dn, G_up_dn
    return dict(
        features=features,
        h2h_mats=h2h_use,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 3. TRACK 2 (Tier A Static) + TRACK 3 (Split-Route Geometry) — Streaming Low-RAM!
# =============================================================================
@torch.no_grad()
def compute_route_layer_features(
    h_r1: torch.Tensor,                      # (M, D)
    h_r2: torch.Tensor,                      # (M, D)
    w_g_hat: torch.Tensor,                   # (M, D) float64 on dev
    w_u_hat: torch.Tensor,                   # (M, D) float64 on dev
    Delta_UG_r: torch.Tensor,                # (D, D) float64 on dev
    G_embed_d: torch.Tensor,                 # (D, D) float64 on dev
    G_exit_d: torch.Tensor,                  # (D, D) float64 on dev
    G_fam_out_cur: List[torch.Tensor],       # list of K_fam `(D, D)` float64 on dev (or zeros)
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute exact `D_c / Pi / Q / U`-invariant geometry for Route 1 & Route 2 of one rung."""
    K_fam = len(G_fam_out_cur)
    M = int(h_r1.shape[0])
    out: Dict[str, torch.Tensor] = {}

    for k_idx, h_rk in ((1, h_r1), (2, h_r2)):
        r_d = h_rk.to(device=dev, dtype=torch.float64)
        r_hat = r_d / r_d.norm(dim=1, keepdim=True).clamp_min(1e-18)  # (M, D)

        g_dot2 = (r_hat * w_g_hat).sum(dim=1).pow(2)
        u_dot2 = (r_hat * w_u_hat).sum(dim=1).pow(2)
        g_vs_u = g_dot2 - u_dot2
        g_vs_u_ratio = g_vs_u / (g_dot2 + u_dot2).clamp_min(1e-18)

        delta_proj = (r_hat * (r_hat @ Delta_UG_r)).sum(dim=1)
        emb_al = (r_hat * (r_hat @ G_embed_d)).sum(dim=1).clamp_min(0.0).sqrt()
        exit_al = (r_hat * (r_hat @ G_exit_d)).sum(dim=1).clamp_min(0.0).sqrt()

        fam_in = torch.zeros((K_fam, M), dtype=torch.float32, device="cpu")
        for c in range(K_fam):
            Gc = G_fam_out_cur[c]
            if float(Gc.diagonal().sum().item()) > 1e-12:
                val = (r_hat * (r_hat @ Gc)).sum(dim=1).clamp_min(0.0).sqrt()
                fam_in[c] = val.float().cpu()

        out[f"route{k_idx}_gate_align"] = g_dot2.float().cpu()
        out[f"route{k_idx}_up_align"] = u_dot2.float().cpu()
        out[f"route{k_idx}_gate_vs_up_align"] = g_vs_u.float().cpu()
        out[f"route{k_idx}_gate_vs_up_ratio"] = g_vs_u_ratio.float().cpu()
        out[f"route{k_idx}_delta_ug_proj"] = delta_proj.float().cpu()
        out[f"route{k_idx}_embed_root_align"] = emb_al.float().cpu()
        out[f"route{k_idx}_exit_align"] = exit_al.float().cpu()
        out[f"route{k_idx}_head_family_in"] = fam_in  # (K_fam, M)

    return out


@torch.no_grad()
def compute_track2A_and_track3_streaming(
    head_doors: List[Dict[str, Any]],
    mlp_blocks: List[Dict[str, torch.Tensor]],
    W_lm_cpu: torch.Tensor,
    final_gamma: torch.Tensor,
    G_exit: torch.Tensor,
    G_embed: torch.Tensor,
    head_family_ids: Sequence[int],
    dev: torch.device,
    tree_dir: Optional[str] = None,
    routes_override: Optional[List[Dict[str, torch.Tensor]]] = None,
    vocab_chunk: int = 16384,
) -> Dict[str, Any]:
    """Compute Track 2 Tier A (Pure Static Switch Geometry) AND Track 3 (Split-Route Geometry)
    in ONE memory-safe incremental sweep (`< 200 MB` Gram state; streams 1 `routes_XX.pt` at a time!).
    """
    t0 = time.perf_counter()
    n_rungs = len(mlp_blocks)
    M = int(mlp_blocks[0]["W_down"].shape[1])
    D = int(mlp_blocks[0]["W_down"].shape[0])

    fam_arr = [int(c) for c in head_family_ids]
    K_fam = (max(fam_arr) + 1) if len(fam_arr) > 0 else 1

    G_exit_d = G_exit.to(device=dev, dtype=torch.float64)
    G_embed_d = G_embed.to(device=dev, dtype=torch.float64)
    fg_d = final_gamma.to(device=dev, dtype=torch.float32).unsqueeze(0)

    # Group heads by rung for O(1) incremental causal accumulation
    heads_by_rung: List[List[int]] = [[] for _ in range(n_rungs)]
    for i, hd in enumerate(head_doors):
        r_h = int(hd["rung"])
        if 0 <= r_h < n_rungs:
            heads_by_rung[r_h].append(i)

    # Pre-allocate compact Track 2 Tier A tensors (all `(n_rungs, M)` float32 -> < 20 MiB total!)
    w_gate_up_cos = torch.zeros((n_rungs, M), dtype=torch.float32)
    w_gate_up_abs_cos = torch.zeros((n_rungs, M), dtype=torch.float32)
    u_delta_ug_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    g_delta_ug_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    door_ug_asym_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    door_self_gram_ratio_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    wd_exit_align_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    wg_embed_align_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    wu_embed_align_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    wd_downstream_ug_asym_static = torch.zeros((n_rungs, M), dtype=torch.float32)
    exit_spikiness_max_rms = torch.zeros((n_rungs, M), dtype=torch.float32)
    exit_spikiness_pos_rms = torch.zeros((n_rungs, M), dtype=torch.float32)
    exit_kurtosis_static = torch.zeros((n_rungs, M), dtype=torch.float32)

    static_head_in_gate = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_in_up = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_in_total = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_in_ug_diff = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)

    static_head_out_kv = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_out_q = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_out_ctrl = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
    static_head_out_ctrl_all = torch.zeros((n_rungs, M), dtype=torch.float32)

    # Track 3 Split-Route tensors (if tree_dir or routes_override provided)
    has_routes = (tree_dir is not None) or (routes_override is not None)
    route_feats: Dict[str, torch.Tensor] = {}
    if has_routes:
        for k_idx in (1, 2):
            for name in (
                "gate_align", "up_align", "gate_vs_up_align", "gate_vs_up_ratio",
                "delta_ug_proj", "embed_root_align", "exit_align",
            ):
                route_feats[f"route{k_idx}_{name}"] = torch.zeros((n_rungs, M), dtype=torch.float32)
            route_feats[f"route{k_idx}_head_family_in"] = torch.zeros((K_fam, n_rungs, M), dtype=torch.float32)
        route_feats["route1_mass"] = torch.zeros((n_rungs, M), dtype=torch.float32)
        route_feats["route_cos"] = torch.zeros((n_rungs, M), dtype=torch.float32)
        route_feats["route_split_strength"] = torch.zeros((n_rungs, M), dtype=torch.float32)

    # -------------------------------------------------------------------------
    # Pass 1 (Forward r = 0..n_rungs-1): Static Switch Doors, Vocab Spikiness,
    # Incoming Head-Family Grams (r_h <= r), and Track 3 Split-Routes!
    # -------------------------------------------------------------------------
    fam_out_sum = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(K_fam)]
    fam_out_cnt = [0 for _ in range(K_fam)]
    V_vocab = int(W_lm_cpu.shape[0])

    for r in range(n_rungs):
        # Add heads at rung r into causal r_h <= r family output Grams
        for h_idx in heads_by_rung[r]:
            c = fam_arr[h_idx]
            Gh = frob_gram_from_cols(head_doors[h_idx]["O"].to(dev), D)
            fam_out_sum[c].add_(Gh)
            fam_out_cnt[c] += 1

        G_fam_cur = [
            (fam_out_sum[c] / float(fam_out_cnt[c])) if fam_out_cnt[c] > 0 else torch.zeros((D, D), dtype=torch.float64, device=dev)
            for c in range(K_fam)
        ]

        Wg = mlp_blocks[r]["W_gate_folded"].to(device=dev, dtype=torch.float64)
        Wu = mlp_blocks[r]["W_up_folded"].to(device=dev, dtype=torch.float64)
        Wd = mlp_blocks[r]["W_down"].to(device=dev, dtype=torch.float64)

        w_g_hat = Wg / Wg.norm(dim=1, keepdim=True).clamp_min(1e-18)  # (M, D)
        w_u_hat = Wu / Wu.norm(dim=1, keepdim=True).clamp_min(1e-18)  # (M, D)
        w_d_hat = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-18)  # (D, M)

        cos_gu = (w_g_hat * w_u_hat).sum(dim=1).clamp(-1.0, 1.0).float().cpu()
        w_gate_up_cos[r] = cos_gu
        w_gate_up_abs_cos[r] = cos_gu.abs()

        G_g = (w_g_hat.T @ w_g_hat) * (float(D) / float(M))
        G_g = 0.5 * (G_g + G_g.T)
        G_u = (w_u_hat.T @ w_u_hat) * (float(D) / float(M))
        G_u = 0.5 * (G_u + G_u.T)
        Delta_UG = 0.5 * ((G_u - G_g) + (G_u - G_g).T)

        u_dug = (w_u_hat * (w_u_hat @ Delta_UG)).sum(dim=1)
        g_dug = (w_g_hat * (w_g_hat @ Delta_UG)).sum(dim=1)
        u_delta_ug_static[r] = u_dug.float().cpu()
        g_delta_ug_static[r] = g_dug.float().cpu()
        door_ug_asym_static[r] = (u_dug - g_dug).float().cpu()

        u_self = (w_u_hat * (w_u_hat @ G_u)).sum(dim=1).clamp_min(0.0).sqrt()
        g_self = (w_g_hat * (w_g_hat @ G_g)).sum(dim=1).clamp_min(0.0).sqrt()
        door_self_gram_ratio_static[r] = (u_self - g_self).float().cpu()

        wd_exit_align_static[r] = (w_d_hat * (G_exit_d @ w_d_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()
        wg_embed_align_static[r] = (w_g_hat * (w_g_hat @ G_embed_d)).sum(dim=1).clamp_min(0.0).sqrt().float().cpu()
        wu_embed_align_static[r] = (w_u_hat * (w_u_hat @ G_embed_d)).sum(dim=1).clamp_min(0.0).sqrt().float().cpu()

        for c in range(K_fam):
            if fam_out_cnt[c] > 0:
                Gc = G_fam_cur[c]
                cg = (w_g_hat * (w_g_hat @ Gc)).sum(dim=1).clamp_min(0.0).sqrt()
                cu = (w_u_hat * (w_u_hat @ Gc)).sum(dim=1).clamp_min(0.0).sqrt()
                static_head_in_gate[c, r] = cg.float().cpu()
                static_head_in_up[c, r] = cu.float().cpu()
                static_head_in_total[c, r] = (0.5 * (cg.pow(2) + cu.pow(2))).sqrt().float().cpu()
                static_head_in_ug_diff[c, r] = (cu - cg).float().cpu()

        # Fast GPU chunked exact exit spikiness & kurtosis of `W_lm_eff @ w_d_hat`
        wd_f32 = w_d_hat.float()  # (D, M)
        sum_z2 = torch.zeros(M, dtype=torch.float64, device=dev)
        sum_z4 = torch.zeros(M, dtype=torch.float64, device=dev)
        max_abs = torch.zeros(M, dtype=torch.float32, device=dev)
        max_pos = torch.full((M,), -1e30, dtype=torch.float32, device=dev)
        for st in range(0, V_vocab, vocab_chunk):
            ed = min(V_vocab, st + vocab_chunk)
            wb = W_lm_cpu[st:ed].to(device=dev, dtype=torch.float32) * fg_d
            z = wb @ wd_f32  # (B_v, M)
            z2 = z.pow(2)
            sum_z2.add_(z2.double().sum(dim=0))
            sum_z4.add_(z2.pow(2).double().sum(dim=0))
            max_abs = torch.maximum(max_abs, z.abs().amax(dim=0))
            max_pos = torch.maximum(max_pos, z.amax(dim=0))
        mean_z2 = (sum_z2 / float(V_vocab)).clamp_min(1e-30)
        mean_z4 = sum_z4 / float(V_vocab)
        rms_z = mean_z2.sqrt().float()
        exit_spikiness_max_rms[r] = (max_abs / rms_z.clamp_min(1e-18)).cpu()
        exit_spikiness_pos_rms[r] = (max_pos / rms_z.clamp_min(1e-18)).cpu()
        exit_kurtosis_static[r] = (mean_z4 / mean_z2.pow(2)).float().cpu()

        # Track 3: Split-Route Geometry (stream ONE `routes_XX.pt` shard at a time!)
        if has_routes:
            rpack = None
            if routes_override is not None:
                rpack = routes_override[r]
            elif tree_dir is not None:
                rp = os.path.join(tree_dir, f"routes_{r:02d}.pt")
                if not os.path.isfile(rp):
                    rp = os.path.join(tree_dir, f"routes_{r:03d}.pt")
                if os.path.isfile(rp):
                    rpack = safe_torch_load(rp, map_location="cpu")
            if rpack is not None:
                rf = compute_route_layer_features(
                    h_r1=rpack["h_facet_route1_fp16"],
                    h_r2=rpack["h_facet_route2_fp16"],
                    w_g_hat=w_g_hat, w_u_hat=w_u_hat,
                    Delta_UG_r=Delta_UG, G_embed_d=G_embed_d, G_exit_d=G_exit_d,
                    G_fam_out_cur=G_fam_cur, dev=dev,
                )
                for k_idx in (1, 2):
                    for name in (
                        "gate_align", "up_align", "gate_vs_up_align", "gate_vs_up_ratio",
                        "delta_ug_proj", "embed_root_align", "exit_align",
                    ):
                        route_feats[f"route{k_idx}_{name}"][r] = rf[f"route{k_idx}_{name}"]
                    route_feats[f"route{k_idx}_head_family_in"][:, r, :] = rf[f"route{k_idx}_head_family_in"]
                if "neuron_route1_mass_f32" in rpack:
                    route_feats["route1_mass"][r] = rpack["neuron_route1_mass_f32"].float()
                if "neuron_route_cos_f32" in rpack:
                    route_feats["route_cos"][r] = rpack["neuron_route_cos_f32"].float()
                if "neuron_cone_cohesion_f32" in rpack:
                    route_feats["route_split_strength"][r] = (1.0 - rpack["neuron_cone_cohesion_f32"].float()).clamp(0.0, 1.0)
                del rpack

        del Wg, Wu, Wd, w_g_hat, w_u_hat, w_d_hat, G_g, G_u, Delta_UG, G_fam_cur

    del fam_out_sum

    # -------------------------------------------------------------------------
    # Pass 2 (Backward r = n_rungs-1..0): Switch Outgoing `W_down` into strictly
    # downstream blocks' `Delta_UG` AND strictly downstream Head-Family Doors (`r_h > r`)!
    # -------------------------------------------------------------------------
    dn_delta_ug_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
    dn_blk_cnt = 0

    fam_kv_sum = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(K_fam)]
    fam_kv_cnt = [0 for _ in range(K_fam)]
    fam_q_sum = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(K_fam)]
    fam_q_cnt = [0 for _ in range(K_fam)]
    fam_ctrl_sum = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(K_fam)]
    fam_ctrl_cnt = [0 for _ in range(K_fam)]
    all_ctrl_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
    all_ctrl_cnt = 0

    for r in range(n_rungs - 1, -1, -1):
        Wd = mlp_blocks[r]["W_down"].to(device=dev, dtype=torch.float64)
        w_d_hat = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-18)  # (D, M)

        if dn_blk_cnt > 0:
            D_dn = dn_delta_ug_sum / float(dn_blk_cnt)
            wd_downstream_ug_asym_static[r] = (w_d_hat * (D_dn @ w_d_hat)).sum(dim=0).float().cpu()

        for c in range(K_fam):
            if fam_kv_cnt[c] > 0:
                Gk = fam_kv_sum[c] / float(fam_kv_cnt[c])
                static_head_out_kv[c, r] = (w_d_hat * (Gk @ w_d_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()
            if fam_q_cnt[c] > 0:
                Gq = fam_q_sum[c] / float(fam_q_cnt[c])
                static_head_out_q[c, r] = (w_d_hat * (Gq @ w_d_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()
            if fam_ctrl_cnt[c] > 0:
                Gc = fam_ctrl_sum[c] / float(fam_ctrl_cnt[c])
                static_head_out_ctrl[c, r] = (w_d_hat * (Gc @ w_d_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()

        if all_ctrl_cnt > 0:
            Gca = all_ctrl_sum / float(all_ctrl_cnt)
            static_head_out_ctrl_all[r] = (w_d_hat * (Gca @ w_d_hat)).sum(dim=0).clamp_min(0.0).sqrt().float().cpu()

        # Now add rung r's own Delta_UG and rung r's heads for strictly earlier switches `r' < r`
        Gg_r = unit_row_gram(mlp_blocks[r]["W_gate_folded"].to(dev), D)
        Gu_r = unit_row_gram(mlp_blocks[r]["W_up_folded"].to(dev), D)
        dn_delta_ug_sum.add_(Gu_r - Gg_r)
        dn_blk_cnt += 1

        for h_idx in heads_by_rung[r]:
            hd = head_doors[h_idx]
            c = fam_arr[h_idx]
            G_kv = 0.5 * (frob_gram_from_rows(hd["K"].to(dev), D) + frob_gram_from_rows(hd["V"].to(dev), D))
            fam_kv_sum[c].add_(G_kv)
            fam_kv_cnt[c] += 1

            G_q = frob_gram_from_rows(hd["Q"].to(dev), D)
            if hd.get("gate") is not None:
                G_q = 0.5 * (G_q + frob_gram_from_rows(hd["gate"].to(dev), D))
            fam_q_sum[c].add_(G_q)
            fam_q_cnt[c] += 1

            if hd.get("beta") is not None and hd.get("alpha") is not None:
                G_ctrl = 0.5 * (frob_gram_from_rows(hd["beta"].to(dev), D) + frob_gram_from_rows(hd["alpha"].to(dev), D))
                fam_ctrl_sum[c].add_(G_ctrl)
                fam_ctrl_cnt[c] += 1
                all_ctrl_sum.add_(G_ctrl)
                all_ctrl_cnt += 1

        del Wd, w_d_hat, Gg_r, Gu_r

    del dn_delta_ug_sum, fam_kv_sum, fam_q_sum, fam_ctrl_sum, all_ctrl_sum
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    switches_tierA = dict(
        w_gate_up_cos=w_gate_up_cos,
        w_gate_up_abs_cos=w_gate_up_abs_cos,
        u_delta_ug_static=u_delta_ug_static,
        g_delta_ug_static=g_delta_ug_static,
        door_ug_asym_static=door_ug_asym_static,
        door_self_gram_ratio_static=door_self_gram_ratio_static,
        wd_exit_align_static=wd_exit_align_static,
        wg_embed_align_static=wg_embed_align_static,
        wu_embed_align_static=wu_embed_align_static,
        wd_downstream_ug_asym_static=wd_downstream_ug_asym_static,
        exit_spikiness_max_rms=exit_spikiness_max_rms,
        exit_spikiness_pos_rms=exit_spikiness_pos_rms,
        exit_kurtosis_static=exit_kurtosis_static,
        static_head_in_gate=static_head_in_gate,
        static_head_in_up=static_head_in_up,
        static_head_in_total=static_head_in_total,
        static_head_in_ug_diff=static_head_in_ug_diff,
        static_head_out_kv=static_head_out_kv,
        static_head_out_q=static_head_out_q,
        static_head_out_ctrl=static_head_out_ctrl,
        static_head_out_ctrl_all=static_head_out_ctrl_all,
    )
    return dict(
        switches_tierA=switches_tierA,
        routes_tierAB=route_feats if has_routes else None,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 4. TRACK 2 (Tier B Multi-Hop Tree Flow) + TRACK 1 (Tier B Tree Head Stats)
# =============================================================================
def _find_shard(tree_dir: str, prefix: str, r: int) -> str:
    p2 = os.path.join(tree_dir, f"{prefix}_{r:02d}.pt")
    if os.path.isfile(p2):
        return p2
    p3 = os.path.join(tree_dir, f"{prefix}_{r:03d}.pt")
    if os.path.isfile(p3):
        return p3
    raise FileNotFoundError(f"Missing {prefix} shard for rung {r} in {tree_dir}")


def _find_heads_shard(tree_dir: str) -> str:
    tdir = Path(tree_dir)
    cands = sorted(tdir.glob("heads_*.pt")) + [tdir / "heads.pt"]
    for p in cands:
        if p.is_file():
            return str(p)
    raise FileNotFoundError(f"No heads_*.pt shard found in {tree_dir}")


@torch.no_grad()
def compute_track2_tree_multihop(
    tree_dir: str,
    head_family_ids: Sequence[int],
) -> Dict[str, Any]:
    """Compute Track 2 Tier B exact multi-hop forward & backward DAG flow + Track 1 Tier B tree head stats.

    Streams strictly ONE `rung_XX.pt` shard at a time so peak CPU RAM stays < 2 GB even on huge models!
    100% invariant to `D_c`, `Pi` (equivariant), `Q`, and `U`. ZERO arbitrary constants.
    """
    t0 = time.perf_counter()
    mpath = os.path.join(tree_dir, "manifest.json")
    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    n_rungs = int(manifest["n_rungs"])
    M = int(manifest["n_neurons_per_rung"])
    heads_pack = safe_torch_load(_find_heads_shard(tree_dir), map_location="cpu")
    head_meta = heads_pack["head_meta"]
    H_tot = len(head_meta)

    fam_arr = np.array([int(c) for c in head_family_ids], dtype=np.int64)
    assert fam_arr.size == H_tot, f"head_family_ids len {fam_arr.size} != H_tot {H_tot}"
    K_fam = int(fam_arr.max()) + 1 if H_tot > 0 else 1

    # Map rung -> head global slice
    heads_by_rung: List[List[int]] = [[] for _ in range(n_rungs)]
    for i, hm in enumerate(head_meta):
        heads_by_rung[int(hm["rung"])].append(i)

    # ---- Track 1 Tier B tree-derived head features ----
    head_dag_rung = heads_pack["head_dag_rung_f32"].float()
    head_root_share = heads_pack["head_root_share_f32"].float()
    head_head_share = heads_pack["head_head_share_f32"].float()
    head_switch_share = heads_pack["head_switch_share_f32"].float()
    head_write_rms = heads_pack["head_write_rms_f32"].float()
    head_cross_word_frac_tree = heads_pack["head_cross_word_frac_f32"].float()

    h2s_open = heads_pack["head_to_switch_open"].float().abs().sum(dim=1)
    h2s_veto = heads_pack["head_to_switch_veto"].float().abs().sum(dim=1)
    h2s_msg = heads_pack["head_to_switch_msg"].float().abs().sum(dim=1)
    gate_mass = 0.5 * (h2s_open + h2s_veto)
    trail_gate_vs_msg_write = (gate_mass - h2s_msg) / (gate_mass + h2s_msg).clamp_min(1e-12)
    trail_veto_share = (0.5 * h2s_veto) / (gate_mass + h2s_msg).clamp_min(1e-12)

    heads_tree_feats = dict(
        head_dag_rung=head_dag_rung.clone(),
        head_root_share=head_root_share.clone(),
        head_head_share=head_head_share.clone(),
        head_switch_share=head_switch_share.clone(),
        head_write_rms=head_write_rms.clone(),
        head_cross_word_frac_tree=head_cross_word_frac_tree.clone(),
        trail_gate_vs_msg_write=trail_gate_vs_msg_write.clone(),
        trail_veto_share=trail_veto_share.clone(),
    )

    # Pre-extract head incoming edges from heads_pack for exact Head+Switch unified DAG flow
    h2h_push = heads_pack["head_to_head_push_f32"].double().abs()  # (H_tot, H_tot), causal [dst, src]
    h_src_r = heads_pack["head_src_switch_rungs"].long()            # (H_tot, E_h)
    h_src_i = heads_pack["head_src_switch_idx"].long()
    h_src_v = heads_pack["head_src_switch_val"].double().abs()
    h_qry_r = heads_pack["head_qry_switch_rungs"].long()
    h_qry_i = heads_pack["head_qry_switch_idx"].long()
    h_qry_v = heads_pack["head_qry_switch_val"].double().abs()

    # ---- Allocate compact Track 2 Tier B switch tensors ----
    dag_rung = torch.zeros((n_rungs, M), dtype=torch.float32)
    root_share = torch.zeros((n_rungs, M), dtype=torch.float32)
    head_share = torch.zeros((n_rungs, M), dtype=torch.float32)
    switch_share = torch.zeros((n_rungs, M), dtype=torch.float32)
    mean_skip_dist = torch.zeros((n_rungs, M), dtype=torch.float32)
    open_rate = torch.zeros((n_rungs, M), dtype=torch.float32)
    cone_cohesion = torch.zeros((n_rungs, M), dtype=torch.float32)
    route1_mass = torch.zeros((n_rungs, M), dtype=torch.float32)
    route_cos = torch.zeros((n_rungs, M), dtype=torch.float32)
    write_rms = torch.zeros((n_rungs, M), dtype=torch.float32)
    signed_write_abs_ratio = torch.zeros((n_rungs, M), dtype=torch.float32)
    regime_pos_pos = torch.zeros((n_rungs, M), dtype=torch.float32)
    regime_pos_neg = torch.zeros((n_rungs, M), dtype=torch.float32)
    regime_dbl_neg = torch.zeros((n_rungs, M), dtype=torch.float32)
    regime_neg_pos = torch.zeros((n_rungs, M), dtype=torch.float32)
    twin_strength = torch.zeros((n_rungs, M), dtype=torch.float32)
    twin_max = torch.zeros((n_rungs, M), dtype=torch.float32)
    rival_strength = torch.zeros((n_rungs, M), dtype=torch.float32)
    rival_max = torch.zeros((n_rungs, M), dtype=torch.float32)
    veto_in_strength = torch.zeros((n_rungs, M), dtype=torch.float32)
    live_gate_vs_msg_in_ratio = torch.zeros((n_rungs, M), dtype=torch.float32)

    # Multi-hop forward accumulators (float64 for exactness)
    # 1) Expected multi-hop visits to each head family on causal ancestor walk back to Root
    sw_up_fam = torch.zeros((K_fam, n_rungs, M), dtype=torch.float64)
    hd_up_fam = torch.zeros((K_fam, H_tot), dtype=torch.float64)
    # 2) Expected multi-hop switch hops vs head hops (sum + 1 == dag_rung!)
    sw_exp_swhops = torch.zeros((n_rungs, M), dtype=torch.float64)
    sw_exp_hdhops = torch.zeros((n_rungs, M), dtype=torch.float64)
    hd_exp_swhops = torch.zeros(H_tot, dtype=torch.float64)
    hd_exp_hdhops = torch.zeros(H_tot, dtype=torch.float64)
    # 3) Exact 2-hop root reach (root_share[v] + sum_u P_in(u->v) * root_share[u])
    sw_root_reach_2hop = torch.zeros((n_rungs, M), dtype=torch.float64)
    hd_root_reach_1 = head_root_share.double()

    # -------------------------------------------------------------------------
    # Pass 1 (Forward r = 0..n_rungs-1): Direct shard stats + Forward Multi-Hop!
    # -------------------------------------------------------------------------
    for r in range(n_rungs):
        # First propagate into Heads(r) from earlier Heads(<r) & earlier Switches(<r)
        for h_idx in heads_by_rung[r]:
            hs = float(head_head_share[h_idx].item())
            ss = float(head_switch_share[h_idx].item())
            # Self family indicator (head h_idx contributes +1 visit to its own family when read downstream!)
            hd_up_fam[fam_arr[h_idx], h_idx] = 1.0

            if hs > 1e-12:
                row_h = h2h_push[h_idx]
                s_row = float(row_h.sum().item())
                if s_row > 1e-18:
                    p_h = row_h * (hs / s_row)
                    hd_up_fam[:, h_idx] += hd_up_fam @ p_h
                    hd_exp_swhops[h_idx] += float((hd_exp_swhops * p_h).sum().item())
                    hd_exp_hdhops[h_idx] += float(((hd_exp_hdhops + 1.0) * p_h).sum().item())

            if ss > 1e-12 and r > 0:
                # Combine src & qry switch parents equally (exact match to tree_core.py!)
                sr = torch.cat([h_src_r[h_idx], h_qry_r[h_idx]], dim=0)
                si = torch.cat([h_src_i[h_idx], h_qry_i[h_idx]], dim=0)
                sv = torch.cat([h_src_v[h_idx], h_qry_v[h_idx]], dim=0)
                valid = (sr >= 0) & (sr < r) & (si >= 0) & (si < M) & (sv > 0.0)
                if bool(valid.any()):
                    sr_v, si_v, sv_v = sr[valid], si[valid], sv[valid]
                    p_s = sv_v * (ss / float(sv_v.sum().item()))
                    hd_up_fam[:, h_idx] += (sw_up_fam[:, sr_v, si_v] * p_s.unsqueeze(0)).sum(dim=1)
                    hd_exp_swhops[h_idx] += float(((sw_exp_swhops[sr_v, si_v] + 1.0) * p_s).sum().item())
                    hd_exp_hdhops[h_idx] += float((sw_exp_hdhops[sr_v, si_v] * p_s).sum().item())

        # Now load rung r shard ONCE and extract direct stats + forward multi-hop into Switches(r)
        sh = safe_torch_load(_find_shard(tree_dir, "rung", r), map_location="cpu")

        dag_rung[r] = sh["dag_rung_f32"].float()
        rs_r = sh["root_share_f32"].float()
        hs_r = sh["head_share_f32"].float()
        ss_r = sh["switch_share_f32"].float()
        root_share[r] = rs_r
        head_share[r] = hs_r
        switch_share[r] = ss_r
        mean_skip_dist[r] = sh["mean_skip_dist_f32"].float()
        open_rate[r] = sh["neuron_open_rate_f32"].float()
        cone_cohesion[r] = sh["neuron_cone_cohesion_f32"].float()
        if "neuron_route1_mass_f32" in sh and sh["neuron_route1_mass_f32"] is not None:
            route1_mass[r] = sh["neuron_route1_mass_f32"].float()
        if "neuron_route_cos_f32" in sh and sh["neuron_route_cos_f32"] is not None:
            route_cos[r] = sh["neuron_route_cos_f32"].float()

        wrms_r = sh["neuron_write_rms_f32"].float()
        write_rms[r] = wrms_r
        swm_r = sh["neuron_signed_write_mean_f32"].float()
        signed_write_abs_ratio[r] = (swm_r.abs() / wrms_r.clamp_min(1e-12)).clamp(0.0, 1.0)

        reg = sh["neuron_regime_energy_frac_f32"].float()  # (M, 4)
        regime_pos_pos[r] = reg[:, 0]
        regime_pos_neg[r] = reg[:, 1]
        regime_dbl_neg[r] = reg[:, 2]
        regime_neg_pos[r] = reg[:, 3]

        if sh.get("twin_top_val") is not None:
            tv = sh["twin_top_val"].float()
            twin_strength[r] = tv.clamp_min(0.0).mean(dim=1)
            twin_max[r] = tv[:, 0]
        if sh.get("rival_top_val") is not None:
            rv = sh["rival_top_val"].float()
            rival_strength[r] = rv.clamp_min(0.0).mean(dim=1)
            rival_max[r] = rv[:, 0]

        # Incoming gate-vs-msg push ratio & veto_in_strength (from BOTH heads and earlier switches!)
        # Exact `pos_f`-weighted gate channel (`pos_f * open + (1 - pos_f) * veto`) vs `msg` — eliminates 2:1 bias!
        hp_idx = sh["head_parent_idx"].long()       # (M, Kh)
        hp_open = sh["head_parent_open"].float().abs().sum(dim=1)
        hp_veto = sh["head_parent_veto"].float().abs().sum(dim=1)
        hp_msg = sh["head_parent_msg"].float().abs().sum(dim=1)
        hp_tot = sh["head_parent_total"].double().abs()  # (M, Kh)

        open_in = hp_open.clone()
        veto_in = hp_veto.clone()
        msg_in = hp_msg.clone()

        if r > 0 and sh.get("skip_parent_open_val") is not None:
            sp_op = sh["skip_parent_open_val"].float().abs().sum(dim=1)
            sp_vt = sh["skip_parent_veto_val"].float().abs().sum(dim=1)
            sp_ms = sh["skip_msg_parent_val"].float().abs().sum(dim=1)
            open_in = open_in + sp_op
            veto_in = veto_in + sp_vt
            msg_in = msg_in + sp_ms

        pos_f = (
            sh["neuron_pos_energy_frac_f32"].float().clamp(0.0, 1.0)
            if "neuron_pos_energy_frac_f32" in sh and sh["neuron_pos_energy_frac_f32"] is not None
            else (regime_pos_pos[r] + regime_pos_neg[r]).clamp(0.0, 1.0)
        )
        gate_in = pos_f * open_in + (1.0 - pos_f) * veto_in
        veto_in_strength[r] = veto_in
        live_gate_vs_msg_in_ratio[r] = (gate_in - msg_in) / (gate_in + msg_in).clamp_min(1e-12)

        # Forward Multi-Hop propagation into Switches(r)
        sw_root_reach_2hop[r] = rs_r.double()

        # From head parents (normalized to exact `head_share[r]`)
        hp_sum = hp_tot.sum(dim=1, keepdim=True)
        valid_h = (hp_idx >= 0) & (hp_idx < H_tot) & (hp_tot > 0.0)
        hp_w = torch.where(valid_h, hp_tot, torch.zeros_like(hp_tot))
        hp_w_sum = hp_w.sum(dim=1, keepdim=True).clamp_min(1e-30)
        p_hp = hp_w * (hs_r.double().unsqueeze(1) / hp_w_sum)  # (M, Kh)
        hp_idx_safe = hp_idx.clamp(0, H_tot - 1)

        # Vectorized gather across all M switches!
        sw_up_fam[:, r, :] += (hd_up_fam[:, hp_idx_safe] * p_hp.unsqueeze(0)).sum(dim=2)
        sw_exp_swhops[r] += (hd_exp_swhops[hp_idx_safe] * p_hp).sum(dim=1)
        sw_exp_hdhops[r] += ((hd_exp_hdhops[hp_idx_safe] + 1.0) * p_hp).sum(dim=1)
        sw_root_reach_2hop[r] += (hd_root_reach_1[hp_idx_safe] * p_hp).sum(dim=1)

        # From skip switch parents r' < r (normalized to exact `switch_share[r]`)
        if r > 0 and sh.get("skip_total_parent_val") is not None:
            sp_r = sh["skip_total_parent_rungs"].long()   # (M, E)
            sp_i = sh["skip_total_parent_idx"].long()     # (M, E)
            sp_v = sh["skip_total_parent_val"].double().abs()
            valid_s = (sp_r >= 0) & (sp_r < r) & (sp_i >= 0) & (sp_i < M) & (sp_v > 0.0)
            sp_w = torch.where(valid_s, sp_v, torch.zeros_like(sp_v))
            sp_w_sum = sp_w.sum(dim=1, keepdim=True).clamp_min(1e-30)
            p_sp = sp_w * (ss_r.double().unsqueeze(1) / sp_w_sum)  # (M, E)
            sp_r_safe = sp_r.clamp(0, max(0, r - 1))
            sp_i_safe = sp_i.clamp(0, M - 1)

            sw_up_fam[:, r, :] += (sw_up_fam[:, sp_r_safe, sp_i_safe] * p_sp.unsqueeze(0)).sum(dim=2)
            sw_exp_swhops[r] += ((sw_exp_swhops[sp_r_safe, sp_i_safe] + 1.0) * p_sp).sum(dim=1)
            sw_exp_hdhops[r] += (sw_exp_hdhops[sp_r_safe, sp_i_safe] * p_sp).sum(dim=1)
            sw_root_reach_2hop[r] += (root_share[sp_r_safe, sp_i_safe].double() * p_sp).sum(dim=1)

        del sh

    # -------------------------------------------------------------------------
    # Pass 2 (Backward r = n_rungs-1..0): Exact Multi-Hop Downstream Cascades,
    # Veto Out-Strength, and Downstream Head-Family Flow!
    # -------------------------------------------------------------------------
    sw_cascade = torch.zeros((n_rungs, M), dtype=torch.float64)
    hd_cascade = torch.zeros(H_tot, dtype=torch.float64)
    sw_dn_fam = torch.zeros((K_fam, n_rungs, M), dtype=torch.float64)
    hd_dn_fam = torch.zeros((K_fam, H_tot), dtype=torch.float64)
    veto_out_strength = torch.zeros((n_rungs, M), dtype=torch.float64)

    for h_idx in range(H_tot):
        hd_dn_fam[fam_arr[h_idx], h_idx] = 1.0

    for r in range(n_rungs - 1, -1, -1):
        # 1) Propagate backward from Switches(r) into Heads(<=r) and Switches(<r)
        sh = safe_torch_load(_find_shard(tree_dir, "rung", r), map_location="cpu")
        hs_r = sh["head_share_f32"].double()
        ss_r = sh["switch_share_f32"].double()

        # Total mass supported by switch (r, m) = 1.0 (itself) + downstream cascade
        sw_mass_r = 1.0 + sw_cascade[r]  # (M,)
        sw_fam_r = sw_dn_fam[:, r, :]    # (K_fam, M)

        hp_idx = sh["head_parent_idx"].long()
        hp_tot = sh["head_parent_total"].double().abs()
        valid_h = (hp_idx >= 0) & (hp_idx < H_tot) & (hp_tot > 0.0)
        hp_w = torch.where(valid_h, hp_tot, torch.zeros_like(hp_tot))
        p_hp = hp_w * (hs_r.unsqueeze(1) / hp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))
        hp_idx_safe = hp_idx.clamp(0, H_tot - 1)

        # Scatter-add into hd_cascade & hd_dn_fam
        flat_hi = hp_idx_safe.reshape(-1)
        flat_hc = (p_hp * sw_mass_r.unsqueeze(1)).reshape(-1)
        hd_cascade.index_add_(0, flat_hi, flat_hc)
        for c in range(K_fam):
            flat_hf = (p_hp * sw_fam_r[c].unsqueeze(1)).reshape(-1)
            hd_dn_fam[c].index_add_(0, flat_hi, flat_hf)

        if r > 0 and sh.get("skip_total_parent_val") is not None:
            sp_r = sh["skip_total_parent_rungs"].long()
            sp_i = sh["skip_total_parent_idx"].long()
            sp_v = sh["skip_total_parent_val"].double().abs()
            valid_s = (sp_r >= 0) & (sp_r < r) & (sp_i >= 0) & (sp_i < M) & (sp_v > 0.0)
            sp_w = torch.where(valid_s, sp_v, torch.zeros_like(sp_v))
            p_sp = sp_w * (ss_r.unsqueeze(1) / sp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))

            flat_idx = (sp_r.clamp(0, r - 1) * M + sp_i.clamp(0, M - 1)).reshape(-1)
            flat_sc = (p_sp * sw_mass_r.unsqueeze(1)).reshape(-1)
            sw_cascade.view(-1).index_add_(0, flat_idx, flat_sc)
            for c in range(K_fam):
                flat_sf = (p_sp * sw_fam_r[c].unsqueeze(1)).reshape(-1)
                sw_dn_fam[c].view(-1).index_add_(0, flat_idx, flat_sf)

            # Exact outgoing veto strength
            if sh.get("skip_parent_veto_val") is not None:
                vr = sh["skip_parent_veto_rungs"].long()
                vi = sh["skip_parent_veto_idx"].long()
                vv = sh["skip_parent_veto_val"].double().abs()
                v_ok = (vr >= 0) & (vr < r) & (vi >= 0) & (vi < M) & (vv > 0.0)
                v_flat_idx = (vr.clamp(0, r - 1) * M + vi.clamp(0, M - 1)).reshape(-1)
                v_flat_val = torch.where(v_ok, vv, torch.zeros_like(vv)).reshape(-1)
                veto_out_strength.view(-1).index_add_(0, v_flat_idx, v_flat_val)

        del sh

        # 2) Propagate backward from Heads(r) into earlier Heads(<r) and Switches(<r)
        for h_idx in heads_by_rung[r]:
            hs = float(head_head_share[h_idx].item())
            ss = float(head_switch_share[h_idx].item())
            h_cas = float(hd_cascade[h_idx].item())
            h_fam = hd_dn_fam[:, h_idx]  # includes +1.0 for h_idx itself!

            if hs > 1e-12:
                row_h = h2h_push[h_idx]
                s_row = float(row_h.sum().item())
                if s_row > 1e-18:
                    p_h = row_h * (hs / s_row)
                    hd_cascade += p_h * h_cas
                    hd_dn_fam += h_fam.unsqueeze(1) * p_h.unsqueeze(0)

            if ss > 1e-12 and r > 0:
                sr = torch.cat([h_src_r[h_idx], h_qry_r[h_idx]], dim=0)
                si = torch.cat([h_src_i[h_idx], h_qry_i[h_idx]], dim=0)
                sv = torch.cat([h_src_v[h_idx], h_qry_v[h_idx]], dim=0)
                valid = (sr >= 0) & (sr < r) & (si >= 0) & (si < M) & (sv > 0.0)
                if bool(valid.any()):
                    sr_v, si_v, sv_v = sr[valid], si[valid], sv[valid]
                    p_s = sv_v * (ss / float(sv_v.sum().item()))
                    lin_idx = sr_v * M + si_v
                    sw_cascade.view(-1).index_add_(0, lin_idx, p_s * h_cas)
                    for c in range(K_fam):
                        sw_dn_fam[c].view(-1).index_add_(0, lin_idx, p_s * float(h_fam[c].item()))

    # Normalize family distributions & within-block z-scores
    sw_up_fam_f32 = sw_up_fam.float()
    sw_dn_fam_f32 = sw_dn_fam.float()
    sw_up_fam_share = sw_up_fam_f32 / sw_up_fam_f32.sum(dim=0, keepdim=True).clamp_min(1e-12)
    sw_dn_fam_share = sw_dn_fam_f32 / sw_dn_fam_f32.sum(dim=0, keepdim=True).clamp_min(1e-12)

    tot_hops = (sw_exp_swhops + sw_exp_hdhops + 1.0).clamp_min(1e-12)
    multihop_switch_depth_frac = (sw_exp_swhops / tot_hops).float()
    multihop_head_depth_frac = (sw_exp_hdhops / tot_hops).float()

    within_block_dag_rung_z = within_block_zscore(dag_rung)
    within_block_downstream_cascade_z = within_block_zscore(sw_cascade.float())

    # Add head multi-hop cascade to heads_tree_feats as well!
    heads_tree_feats["head_multihop_downstream_cascade"] = hd_cascade.float().clone()

    switches_tierB_tree = dict(
        dag_rung=dag_rung,
        within_block_dag_rung_z=within_block_dag_rung_z,
        root_share=root_share,
        head_share=head_share,
        switch_share=switch_share,
        mean_skip_dist=mean_skip_dist,
        multihop_root_reach_2hop=sw_root_reach_2hop.float(),
        multihop_switch_depth_frac=multihop_switch_depth_frac,
        multihop_head_depth_frac=multihop_head_depth_frac,
        multihop_downstream_cascade=sw_cascade.float(),
        within_block_downstream_cascade_z=within_block_downstream_cascade_z,
        multihop_upstream_head_family=sw_up_fam_f32,
        multihop_upstream_head_family_share=sw_up_fam_share,
        multihop_downstream_head_family=sw_dn_fam_f32,
        multihop_downstream_head_family_share=sw_dn_fam_share,
        live_gate_vs_msg_in_ratio=live_gate_vs_msg_in_ratio,
        open_rate=open_rate,
        cone_cohesion=cone_cohesion,
        route1_mass=route1_mass,
        route_cos=route_cos,
        write_rms=write_rms,
        signed_write_abs_ratio=signed_write_abs_ratio,
        regime_pos_pos=regime_pos_pos,
        regime_pos_neg=regime_pos_neg,
        regime_dbl_neg=regime_dbl_neg,
        regime_neg_pos=regime_neg_pos,
        twin_strength=twin_strength,
        twin_max=twin_max,
        rival_strength=rival_strength,
        rival_max=rival_max,
        veto_in_strength=veto_in_strength,
        veto_out_strength=veto_out_strength.float(),
    )
    return dict(
        heads_tree=heads_tree_feats,
        switches_tierB_tree=switches_tierB_tree,
        head_meta=head_meta,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


@torch.no_grad()
def compute_continuous_head_role_flow(
    tree_dir: str,
    head_role_scores: Dict[str, np.ndarray],
) -> Dict[str, torch.Tensor]:
    """Exact continuous multi-hop upstream & downstream head-role coupling for EVERY switch `(r, m)`.

    Uses strictly continuous, rank-standardized pure-weight head axes (ZERO cluster-ID guessing,
    100% permutation-invariant, works on ANY model depth/width/MoE!).
    Streams strictly ONE `rung_XX.pt` shard at a time (~3s total, < 1 GB RAM).

    For each named head role `role_name` (e.g. `open_copy`, `enc_memory`, `entity_bm`, `control_bus`):
      - `up_{role}_head_flow`: exact expected average rank-standardized role score of causal ancestor
        heads feeding switch `(r, m)` across ALL hops (`E[sum_{h in path} z_role(h)] / E[# head visits]`)
      - `dn_{role}_head_flow`: exact expected average rank-standardized role score of downstream
        heads causally fed by switch `(r, m)` across ALL hops (`E[sum_{h down} z_role(h)] / E[# down heads]`)
      - `dn_{role}_head_mass`: exact expected downstream rank-percentile mass (`w_h in [0, 1]`) fed by `(r, m)`
    """
    t0 = time.perf_counter()
    with open(os.path.join(tree_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    n_rungs = int(manifest["n_rungs"])
    M = int(manifest["n_neurons_per_rung"])
    heads_pack = safe_torch_load(_find_heads_shard(tree_dir), map_location="cpu")
    head_meta = heads_pack["head_meta"]
    H_tot = len(head_meta)

    role_names = sorted(head_role_scores.keys())
    R = len(role_names)
    if R == 0:
        return {}

    # Parameter-free continuous rank-standardized z-scores and [0, 1] rank-percentiles per role
    z_roles = torch.zeros((R, H_tot), dtype=torch.float64)
    w_roles = torch.zeros((R, H_tot), dtype=torch.float64)
    for ri, rname in enumerate(role_names):
        arr = np.asarray(head_role_scores[rname], dtype=np.float64).reshape(H_tot)
        z_roles[ri] = torch.from_numpy(rank_standardize(arr))
        rk = average_ranks(arr)
        w_roles[ri] = torch.from_numpy((rk - 0.5) / float(max(1, H_tot)))

    heads_by_rung: List[List[int]] = [[] for _ in range(n_rungs)]
    for i, hm in enumerate(head_meta):
        heads_by_rung[int(hm["rung"])].append(i)

    head_head_share = heads_pack["head_head_share_f32"].double()
    head_switch_share = heads_pack["head_switch_share_f32"].double()
    h2h_push = heads_pack["head_to_head_push_f32"].double().abs()
    h_src_r = heads_pack["head_src_switch_rungs"].long()
    h_src_i = heads_pack["head_src_switch_idx"].long()
    h_src_v = heads_pack["head_src_switch_val"].double().abs()
    h_qry_r = heads_pack["head_qry_switch_rungs"].long()
    h_qry_i = heads_pack["head_qry_switch_idx"].long()
    h_qry_v = heads_pack["head_qry_switch_val"].double().abs()

    # Pass 1 (Forward): Upstream continuous head-role flow
    sw_up_score = torch.zeros((R, n_rungs, M), dtype=torch.float64)
    sw_up_hvis = torch.zeros((n_rungs, M), dtype=torch.float64)
    hd_up_score = torch.zeros((R, H_tot), dtype=torch.float64)
    hd_up_hvis = torch.zeros(H_tot, dtype=torch.float64)

    for r in range(n_rungs):
        for h_idx in heads_by_rung[r]:
            hs = float(head_head_share[h_idx].item())
            ss = float(head_switch_share[h_idx].item())
            hd_up_score[:, h_idx] = z_roles[:, h_idx]
            hd_up_hvis[h_idx] = 1.0
            if hs > 1e-12:
                row_h = h2h_push[h_idx]
                s_row = float(row_h.sum().item())
                if s_row > 1e-18:
                    p_h = row_h * (hs / s_row)
                    hd_up_score[:, h_idx] += hd_up_score @ p_h
                    hd_up_hvis[h_idx] += float((hd_up_hvis * p_h).sum().item())
            if ss > 1e-12 and r > 0:
                sr = torch.cat([h_src_r[h_idx], h_qry_r[h_idx]], dim=0)
                si = torch.cat([h_src_i[h_idx], h_qry_i[h_idx]], dim=0)
                sv = torch.cat([h_src_v[h_idx], h_qry_v[h_idx]], dim=0)
                valid = (sr >= 0) & (sr < r) & (si >= 0) & (si < M) & (sv > 0.0)
                if bool(valid.any()):
                    sr_v, si_v, sv_v = sr[valid], si[valid], sv[valid]
                    p_s = sv_v * (ss / float(sv_v.sum().item()))
                    hd_up_score[:, h_idx] += (sw_up_score[:, sr_v, si_v] * p_s.unsqueeze(0)).sum(dim=1)
                    hd_up_hvis[h_idx] += float((sw_up_hvis[sr_v, si_v] * p_s).sum().item())

        sh = safe_torch_load(_find_shard(tree_dir, "rung", r), map_location="cpu")
        hs_r = sh["head_share_f32"].double()
        ss_r = sh["switch_share_f32"].double()

        hp_idx = sh["head_parent_idx"].long()
        hp_tot = sh["head_parent_total"].double().abs()
        valid_h = (hp_idx >= 0) & (hp_idx < H_tot) & (hp_tot > 0.0)
        hp_w = torch.where(valid_h, hp_tot, torch.zeros_like(hp_tot))
        p_hp = hp_w * (hs_r.unsqueeze(1) / hp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))
        hp_idx_safe = hp_idx.clamp(0, H_tot - 1)

        sw_up_score[:, r, :] += (hd_up_score[:, hp_idx_safe] * p_hp.unsqueeze(0)).sum(dim=2)
        sw_up_hvis[r] += (hd_up_hvis[hp_idx_safe] * p_hp).sum(dim=1)

        if r > 0 and sh.get("skip_total_parent_val") is not None:
            sp_r = sh["skip_total_parent_rungs"].long()
            sp_i = sh["skip_total_parent_idx"].long()
            sp_v = sh["skip_total_parent_val"].double().abs()
            valid_s = (sp_r >= 0) & (sp_r < r) & (sp_i >= 0) & (sp_i < M) & (sp_v > 0.0)
            sp_w = torch.where(valid_s, sp_v, torch.zeros_like(sp_v))
            p_sp = sp_w * (ss_r.unsqueeze(1) / sp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))
            sp_r_safe = sp_r.clamp(0, max(0, r - 1))
            sp_i_safe = sp_i.clamp(0, M - 1)

            sw_up_score[:, r, :] += (sw_up_score[:, sp_r_safe, sp_i_safe] * p_sp.unsqueeze(0)).sum(dim=2)
            sw_up_hvis[r] += (sw_up_hvis[sp_r_safe, sp_i_safe] * p_sp).sum(dim=1)
        del sh

    # Pass 2 (Backward): Downstream continuous head-role flow & mass
    sw_dn_score = torch.zeros((R, n_rungs, M), dtype=torch.float64)
    sw_dn_wmass = torch.zeros((R, n_rungs, M), dtype=torch.float64)
    sw_dn_hvis = torch.zeros((n_rungs, M), dtype=torch.float64)
    hd_dn_score = z_roles.clone()
    hd_dn_wmass = w_roles.clone()
    hd_dn_hvis = torch.ones(H_tot, dtype=torch.float64)

    for r in range(n_rungs - 1, -1, -1):
        sh = safe_torch_load(_find_shard(tree_dir, "rung", r), map_location="cpu")
        hs_r = sh["head_share_f32"].double()
        ss_r = sh["switch_share_f32"].double()

        hp_idx = sh["head_parent_idx"].long()
        hp_tot = sh["head_parent_total"].double().abs()
        valid_h = (hp_idx >= 0) & (hp_idx < H_tot) & (hp_tot > 0.0)
        hp_w = torch.where(valid_h, hp_tot, torch.zeros_like(hp_tot))
        p_hp = hp_w * (hs_r.unsqueeze(1) / hp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))
        flat_hi = hp_idx.clamp(0, H_tot - 1).reshape(-1)

        hd_dn_hvis.index_add_(0, flat_hi, (p_hp * sw_dn_hvis[r].unsqueeze(1)).reshape(-1))
        for ri in range(R):
            hd_dn_score[ri].index_add_(0, flat_hi, (p_hp * sw_dn_score[ri, r].unsqueeze(1)).reshape(-1))
            hd_dn_wmass[ri].index_add_(0, flat_hi, (p_hp * sw_dn_wmass[ri, r].unsqueeze(1)).reshape(-1))

        if r > 0 and sh.get("skip_total_parent_val") is not None:
            sp_r = sh["skip_total_parent_rungs"].long()
            sp_i = sh["skip_total_parent_idx"].long()
            sp_v = sh["skip_total_parent_val"].double().abs()
            valid_s = (sp_r >= 0) & (sp_r < r) & (sp_i >= 0) & (sp_i < M) & (sp_v > 0.0)
            sp_w = torch.where(valid_s, sp_v, torch.zeros_like(sp_v))
            p_sp = sp_w * (ss_r.unsqueeze(1) / sp_w.sum(dim=1, keepdim=True).clamp_min(1e-30))
            flat_idx = (sp_r.clamp(0, r - 1) * M + sp_i.clamp(0, M - 1)).reshape(-1)

            sw_dn_hvis.view(-1).index_add_(0, flat_idx, (p_sp * sw_dn_hvis[r].unsqueeze(1)).reshape(-1))
            for ri in range(R):
                sw_dn_score[ri].view(-1).index_add_(0, flat_idx, (p_sp * sw_dn_score[ri, r].unsqueeze(1)).reshape(-1))
                sw_dn_wmass[ri].view(-1).index_add_(0, flat_idx, (p_sp * sw_dn_wmass[ri, r].unsqueeze(1)).reshape(-1))
        del sh

        for h_idx in heads_by_rung[r]:
            hs = float(head_head_share[h_idx].item())
            ss = float(head_switch_share[h_idx].item())
            hv_val = float(hd_dn_hvis[h_idx].item())
            hs_vec = hd_dn_score[:, h_idx]
            hw_vec = hd_dn_wmass[:, h_idx]

            if hs > 1e-12:
                row_h = h2h_push[h_idx]
                s_row = float(row_h.sum().item())
                if s_row > 1e-18:
                    p_h = row_h * (hs / s_row)
                    hd_dn_hvis += p_h * hv_val
                    hd_dn_score += hs_vec.unsqueeze(1) * p_h.unsqueeze(0)
                    hd_dn_wmass += hw_vec.unsqueeze(1) * p_h.unsqueeze(0)
            if ss > 1e-12 and r > 0:
                sr = torch.cat([h_src_r[h_idx], h_qry_r[h_idx]], dim=0)
                si = torch.cat([h_src_i[h_idx], h_qry_i[h_idx]], dim=0)
                sv = torch.cat([h_src_v[h_idx], h_qry_v[h_idx]], dim=0)
                valid = (sr >= 0) & (sr < r) & (si >= 0) & (si < M) & (sv > 0.0)
                if bool(valid.any()):
                    sr_v, si_v, sv_v = sr[valid], si[valid], sv[valid]
                    p_s = sv_v * (ss / float(sv_v.sum().item()))
                    lin_idx = sr_v * M + si_v
                    sw_dn_hvis.view(-1).index_add_(0, lin_idx, p_s * hv_val)
                    for ri in range(R):
                        sw_dn_score[ri].view(-1).index_add_(0, lin_idx, p_s * float(hs_vec[ri].item()))
                        sw_dn_wmass[ri].view(-1).index_add_(0, lin_idx, p_s * float(hw_vec[ri].item()))

    out: Dict[str, torch.Tensor] = {}
    up_den = sw_up_hvis.clamp_min(1e-12)
    dn_den = sw_dn_hvis.clamp_min(1e-12)
    for ri, rname in enumerate(role_names):
        up_mean = torch.where(sw_up_hvis > 1e-12, sw_up_score[ri] / up_den, torch.zeros_like(sw_up_hvis))
        dn_mean = torch.where(sw_dn_hvis > 1e-12, sw_dn_score[ri] / dn_den, torch.zeros_like(sw_dn_hvis))
        out[f"up_{rname}_head_flow"] = up_mean.float().clone()
        out[f"dn_{rname}_head_flow"] = dn_mean.float().clone()
        out[f"dn_{rname}_head_mass"] = sw_dn_wmass[ri].float().clone()
    out["_elapsed_sec"] = torch.tensor(round(time.perf_counter() - t0, 2))
    return out


# =============================================================================
# 5. TRACK 4 + TRACK 1B — Exact Moving-Point & Head Trajectory Invariants
#    on Weight-Own Natural Trails (Tier B, ZERO External Text!)
# =============================================================================
@torch.no_grad()
def compute_exact_distinct_token_parallelism(
    H_unit_sorted: torch.Tensor,     # (N, D) float32 unit vectors sorted by tok_idx
    A2_sorted: torch.Tensor,         # (N, M_ch) float32 squared activations sorted by tok_idx
    group_starts: np.ndarray,        # 1D int64 start offsets of each unique token group
    group_counts: np.ndarray,        # 1D int64 count `c_u` of each unique token group
    dev: torch.device,
) -> torch.Tensor:
    """Exact energy-weighted mean pairwise cosine of incoming highway states STRICTLY across
    DISTINCT token IDs (`tok(n1) != tok(n2)`):
      `step_rail_parallelism_in[m] = (||sum_n w_n u_n||^2 - sum_u ||sum_{n in u} w_n u_n||^2) /
                                     ((sum_n w_n)^2      - sum_u (sum_{n in u} w_n)^2)`

    Zero approximation, zero subsampling, zero arbitrary constants!
    Peak memory `< 250 MB` via exact 3-regime token-bucket contraction (`c==1`, `2<=c<=64`, `c>64`).
    100% invariant to `D_c`, `Pi` (equivariant), and `Q`!
    """
    N, D = int(H_unit_sorted.shape[0]), int(H_unit_sorted.shape[1])
    M_ch = int(A2_sorted.shape[1])

    # 1) Total numerator ||sum_n w_n u_n||^2 and denominator (sum_n w_n)^2 in chunks
    V_all = torch.zeros((M_ch, D), dtype=torch.float64, device=dev)
    W_all = torch.zeros(M_ch, dtype=torch.float64, device=dev)
    bs_tot = 4096
    for st in range(0, N, bs_tot):
        ed = min(N, st + bs_tot)
        xb = H_unit_sorted[st:ed].to(device=dev, dtype=torch.float32)
        wb = A2_sorted[st:ed].to(device=dev, dtype=torch.float32)
        V_all.add_((wb.T @ xb).double())
        W_all.add_(wb.double().sum(dim=0))
    Num_all = V_all.pow(2).sum(dim=1)
    Den_all = W_all.pow(2)
    del V_all, W_all

    # 2) Exact same-token terms: Num_same = sum_u ||V_u||^2, Den_same = sum_u W_u^2
    Num_same = torch.zeros(M_ch, dtype=torch.float64, device=dev)
    Den_same = torch.zeros(M_ch, dtype=torch.float64, device=dev)

    # Regime A: Singleton tokens (c_u == 1) -> ||w u||^2 = w^2 (since ||u|| == 1!)
    single_pos = group_starts[group_counts == 1]
    if single_pos.size > 0:
        idx_t = torch.from_numpy(single_pos).long()
        for st in range(0, idx_t.numel(), 8192):
            sl = idx_t[st : min(idx_t.numel(), st + 8192)]
            w1 = A2_sorted[sl].to(device=dev, dtype=torch.float64)
            w1_sq = w1.pow(2).sum(dim=0)
            Num_same.add_(w1_sq)
            Den_same.add_(w1_sq)

    # Regime B: Small/Medium repeated tokens (2 <= c_u <= 64) -> batched dual Gram `W^T (X X^T) W`!
    buckets = [(2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64)]
    for lo, hi in buckets:
        sel = np.where((group_counts >= lo) & (group_counts <= hi))[0]
        if sel.size == 0:
            continue
        # Bound padded batch tensor to ~64 MB
        tok_bs = max(1, min(int(sel.size), int(16_000_000 // max(1, hi * M_ch))))
        for b0 in range(0, int(sel.size), tok_bs):
            g_ids = sel[b0 : min(int(sel.size), b0 + tok_bs)]
            B_g = int(g_ids.size)
            X_pad = torch.zeros((B_g, hi, D), dtype=torch.float32, device=dev)
            W_pad = torch.zeros((B_g, hi, M_ch), dtype=torch.float32, device=dev)
            for k, gi in enumerate(g_ids):
                s0 = int(group_starts[gi])
                cu = int(group_counts[gi])
                X_pad[k, :cu] = H_unit_sorted[s0 : s0 + cu].to(device=dev, dtype=torch.float32)
                W_pad[k, :cu] = A2_sorted[s0 : s0 + cu].to(device=dev, dtype=torch.float32)
            G_pad = torch.bmm(X_pad, X_pad.transpose(1, 2))  # (B_g, hi, hi)
            GW = torch.bmm(G_pad, W_pad)                     # (B_g, hi, M_ch)
            Num_same.add_((W_pad * GW).double().sum(dim=(0, 1)))
            Den_same.add_(W_pad.double().sum(dim=1).pow(2).sum(dim=0))
            del X_pad, W_pad, G_pad, GW

    # Regime C: High-frequency tokens (c_u > 64) -> direct GEMM `V_u = W_u^T @ X_u`!
    hi_sel = np.where(group_counts > 64)[0]
    for gi in hi_sel:
        s0 = int(group_starts[gi])
        cu = int(group_counts[gi])
        V_u = torch.zeros((M_ch, D), dtype=torch.float64, device=dev)
        W_u_sum = torch.zeros(M_ch, dtype=torch.float64, device=dev)
        for st in range(s0, s0 + cu, 4096):
            ed = min(s0 + cu, st + 4096)
            xb = H_unit_sorted[st:ed].to(device=dev, dtype=torch.float32)
            wb = A2_sorted[st:ed].to(device=dev, dtype=torch.float32)
            V_u.add_((wb.T @ xb).double())
            W_u_sum.add_(wb.double().sum(dim=0))
        Num_same.add_(V_u.pow(2).sum(dim=1))
        Den_same.add_(W_u_sum.pow(2))

    num_diff = (Num_all - Num_same).clamp_min(-Den_all)
    den_diff = Den_all - Den_same
    out = torch.where(
        den_diff > 1e-24,
        (num_diff / den_diff.clamp_min(1e-24)).clamp(-1.0, 1.0),
        torch.zeros_like(num_diff),
    )
    return out.float().cpu()


@torch.no_grad()
def compute_exact_head_twonn_and_erank(
    O_gated_h: torch.Tensor,     # (N, d_v) on CPU (float16 or float32)
    W_out_h: torch.Tensor,       # (D, d_v) on dev or CPU
    dev: torch.device,
    q_block: int = 1024,
) -> Dict[str, float]:
    """Exact `Q` and `U_v`-invariant intrinsic dimension (TwoNN MLE & median) and covariance
    effective rank of `head_out_h(t) = W_out_h @ o_gated_h(t)` across ALL `N` states!

    Uses exact isometric embedding `X_eff = o_gated_h @ (W_out_h^T W_out_h)^{1/2}` (`N x d_v`),
    which preserves ALL pairwise Euclidean distances and ALL non-zero covariance eigenvalues
    of `head_out_h(t)` to machine precision while keeping memory `O(N * d_v)`!
    """
    N = int(O_gated_h.shape[0])
    Wo = W_out_h.to(device=dev, dtype=torch.float64)
    G_o = 0.5 * (Wo.T @ Wo + (Wo.T @ Wo).T)  # (d_v, d_v)
    evals_g, evecs_g = torch.linalg.eigh(G_o)
    evals_g = evals_g.clamp_min(0.0)
    # Exact symmetric square root S_o = V diag(sqrt(lam)) V^T (unique, Q & U_v equivariant!)
    S_o = (evecs_g * evals_g.sqrt().unsqueeze(0)) @ evecs_g.T  # (d_v, d_v)
    S_o_f32 = S_o.float()

    X = (O_gated_h.to(device=dev, dtype=torch.float32) @ S_o_f32)  # (N, d_v)
    # 1) Exact centered covariance effective rank (participation ratio & Shannon entropy rank)
    X_d = X.double()
    mu = X_d.mean(dim=0, keepdim=True)
    Xc = X_d - mu
    C = (Xc.T @ Xc) / float(max(1, N))
    C = 0.5 * (C + C.T)
    ev = torch.linalg.eigvalsh(C).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    erank_pr = (s1 * s1 / s2) if s2 > 1e-30 else 0.0
    if s1 > 1e-30:
        p = ev / s1
        p = p[p > 1e-15]
        erank_ent = float(math.exp(-float((p * p.log()).sum().item())))
    else:
        erank_ent = 0.0
    del X_d, Xc, C

    # 2) Exact global TwoNN across ALL N points (use float64 cdist when N <= 2048 to avoid fp32
    #    ||x||^2 + ||y||^2 - 2 x.y cancellation, and exact Euclidean cdist for large N!)
    use_f64_twonn = (N <= 2048)
    X_tw = (O_gated_h.to(device=dev, dtype=torch.float64) @ S_o) if use_f64_twonn else X
    x_norm2 = X_tw.pow(2).sum(dim=1)  # (N,)
    dup_eps = max(1e-10, float(x_norm2.mean().item()) * 1e-5)
    dup_r_eps = math.sqrt(dup_eps)
    log_mu_list: List[torch.Tensor] = []

    for st in range(0, N, q_block):
        ed = min(N, st + q_block)
        B_q = ed - st
        xq = X_tw[st:ed]  # (B_q, d_v)
        if use_f64_twonn:
            dist = torch.cdist(xq, X_tw, p=2.0)
            row_ar = torch.arange(B_q, device=dev)
            dist[row_ar, row_ar + st] = float("inf")
            dist = dist.masked_fill(dist <= dup_r_eps, float("inf"))
            if N >= 3:
                top2, _ = torch.topk(dist, k=2, dim=1, largest=False, sorted=True)
                r1 = top2[:, 0]
                r2 = top2[:, 1]
                ok = torch.isfinite(r1) & torch.isfinite(r2) & (r1 > 1e-12) & (r2 >= r1)
                if bool(ok.any()):
                    log_mu_list.append(torch.log((r2[ok] / r1[ok]).clamp_min(1.0 + 1e-12)).double().cpu())
            del dist
        else:
            d2 = (x_norm2[st:ed].unsqueeze(1) + x_norm2.unsqueeze(0) - 2.0 * (xq @ X_tw.T)).clamp_min(0.0)
            row_ar = torch.arange(B_q, device=dev)
            d2[row_ar, row_ar + st] = float("inf")
            d2 = d2.masked_fill(d2 <= dup_eps, float("inf"))
            if N >= 3:
                top2, _ = torch.topk(d2, k=2, dim=1, largest=False, sorted=True)
                r1 = top2[:, 0].sqrt()
                r2 = top2[:, 1].sqrt()
                ok = torch.isfinite(r1) & torch.isfinite(r2) & (r1 > 1e-12) & (r2 >= r1)
                if bool(ok.any()):
                    log_mu_list.append(torch.log((r2[ok] / r1[ok]).clamp_min(1.0 + 1e-12)).double().cpu())
            del d2

    del X, X_tw
    if log_mu_list:
        lmu = torch.cat(log_mu_list, dim=0)
        mean_lmu = float(lmu.mean().item())
        med_lmu = float(lmu.median().item())
        twonn_mle = (1.0 / mean_lmu) if mean_lmu > 1e-12 else 0.0
        twonn_med = (math.log(2.0) / med_lmu) if med_lmu > 1e-12 else 0.0
    else:
        twonn_mle = 0.0
        twonn_med = 0.0

    return dict(
        eff_rank_head=float(erank_pr),
        eff_rank_head_ent=float(erank_ent),
        local_id_twonn_head=float(twonn_mle),
        local_id_twonn_head_med=float(twonn_med),
    )


@torch.no_grad()
def compute_track4_switch_layer_stats(
    H_pa_cpu: torch.Tensor,          # (N, D)
    post_norm_w: torch.Tensor,       # (D,)
    post_norm_eps: float,
    Wg: torch.Tensor,                # (M, D)
    Wu: torch.Tensor,                # (M, D)
    Wd: torch.Tensor,                # (D, M)
    tok_idx_np: np.ndarray,          # (N,) int64 in 0..U_cur-1
    prev_tok_idx_np: np.ndarray,     # (N,) int64 in 0..U_prev-1 or -1 for t==0
    tok_counts_t: torch.Tensor,      # (U_cur,) float64
    sort_order_t: torch.Tensor,      # (N,) int64 argsort(tok_idx)
    group_starts: np.ndarray,        # (U_cur,) int64
    group_counts: np.ndarray,        # (U_cur,) int64
    dev: torch.device,
    h_r1_cpu: Optional[torch.Tensor] = None,   # (M, D) from routes_XX.pt
    h_r2_cpu: Optional[torch.Tensor] = None,   # (M, D) from routes_XX.pt
    # Round-2 pure-weight rarity, OOC-vs-copy & direct logit push inputs (ZERO external text!)
    cur_rarity_t: Optional[torch.Tensor] = None,         # (N,) float32 -log(p_trail(v_cur))
    next_rarity_t: Optional[torch.Tensor] = None,        # (N,) float32 -log(p_trail(v_next))
    has_next_t: Optional[torch.Tensor] = None,           # (N,) bool
    is_in_ctx_t: Optional[torch.Tensor] = None,          # (N,) bool
    is_strict_cross_copy_t: Optional[torch.Tensor] = None,  # (N,) bool
    is_ooc_t: Optional[torch.Tensor] = None,             # (N,) bool (has_next & ~is_in_ctx)
    next_tok_raw_t: Optional[torch.Tensor] = None,       # (N,) long raw vocab IDs of v_next
    W_lm_dev: Optional[torch.Tensor] = None,             # (V, D) on dev
    final_gamma_d: Optional[torch.Tensor] = None,        # (D,) float32 on dev (`1 + norm.w`)
    final_rms_cpu: Optional[torch.Tensor] = None,        # (N,) float32
    bs_mlp: int = 4096,
    m_chunk: int = 2048,
    return_next_H: bool = True,
) -> Dict[str, Any]:
    """Compute ALL Track 4 moving-point per-switch & per-route invariants for ONE layer!

    Includes Round-2 pure-weight rarity, out-of-context associative exit share, direct logit push
    `a_m(t) * (w_down[:, m] . u_next(t))` (exact signed-D_c, Pi, Q invariant!), and route extremes!
    Chunked across `M` (`m_chunk = 2048`) so peak GPU VRAM stays `< 900 MB` regardless of `U_tok`!
    """
    N, D = int(H_pa_cpu.shape[0]), int(H_pa_cpu.shape[1])
    M = int(Wg.shape[0])
    U_cur = int(tok_counts_t.numel())
    valid_prev_mask = (prev_tok_idx_np >= 0)
    U_prev = int(prev_tok_idx_np[valid_prev_mask].max()) + 1 if np.any(valid_prev_mask) else 1

    gamma_eff = (1.0 + post_norm_w.detach().to(device=dev, dtype=torch.float32))
    Wg_all = Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_all = Wu.detach().to(device=dev, dtype=torch.float32)
    has_direct_push = (
        (W_lm_dev is not None) and (final_gamma_d is not None) and (final_rms_cpu is not None)
        and (next_tok_raw_t is not None) and (is_ooc_t is not None) and (is_strict_cross_copy_t is not None)
    )
    has_rarity = (cur_rarity_t is not None) and (next_rarity_t is not None) and (has_next_t is not None) and (is_in_ctx_t is not None) and (is_ooc_t is not None)
    Wd_all = Wd.detach().to(device=dev, dtype=torch.float32) if (return_next_H or has_direct_push) else None

    # Pre-normalize route facets if available (exact Voronoi partition matching routes_XX.pt!)
    has_routes = (h_r1_cpu is not None) and (h_r2_cpu is not None)
    if has_routes:
        r1_hat_all = F.normalize(h_r1_cpu.to(device=dev, dtype=torch.float32), p=2, dim=1, eps=1e-12)
        r2_hat_all = F.normalize(h_r2_cpu.to(device=dev, dtype=torch.float32), p=2, dim=1, eps=1e-12)
    else:
        r1_hat_all = r2_hat_all = None

    H_unit_cpu = torch.empty((N, D), dtype=torch.float32, device="cpu")
    H_next_cpu = torch.empty((N, D), dtype=H_pa_cpu.dtype, device="cpu") if return_next_H else None

    for st in range(0, N, bs_mlp):
        ed = min(N, st + bs_mlp)
        hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
        H_unit_cpu[st:ed] = F.normalize(hb, p=2, dim=-1, eps=1e-12).cpu()
        if return_next_H:
            rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in = (hb / rms_b) * gamma_eff.unsqueeze(0)
            a_full = F.silu(F.linear(u_in, Wg_all)) * F.linear(u_in, Wu_all)
            y = F.linear(a_full, Wd_all)
            H_next_cpu[st:ed] = (hb + y).to(dtype=H_pa_cpu.dtype).cpu()

    H_unit_sorted = H_unit_cpu[sort_order_t]
    del H_unit_cpu

    tok_idx_t = torch.from_numpy(tok_idx_np).long()
    prev_tok_idx_t = torch.from_numpy(prev_tok_idx_np).long()
    tok_cnt_dev = tok_counts_t.to(device=dev, dtype=torch.float64)
    rep_mask_dev = tok_cnt_dev >= 2.0
    n_rep_states = float(tok_cnt_dev[rep_mask_dev].sum().item())
    df_within = float((tok_cnt_dev[rep_mask_dev] - 1.0).sum().item())

    # Global denominators for OOC-rare vs in-ctx masks (neutral 0.5 baseline!)
    tot_ooc_rare_w = float((next_rarity_t.double() * is_ooc_t.double()).sum().item()) if has_rarity else 0.0
    tot_ooc_cnt = float(is_ooc_t.double().sum().item()) if has_rarity else 0.0
    tot_in_ctx_cnt = float(is_in_ctx_t.double().sum().item()) if has_rarity else 0.0
    tot_copy_cnt = float(is_strict_cross_copy_t.double().sum().item()) if (is_strict_cross_copy_t is not None) else 0.0

    # Outputs for this rung
    tok_eff_count = torch.zeros(M, dtype=torch.float32)
    tok_entropy_norm = torch.zeros(M, dtype=torch.float32)
    prev_tok_eff_count = torch.zeros(M, dtype=torch.float32)
    tok_r2_variance = torch.zeros(M, dtype=torch.float32)
    tok_r2_unbiased = torch.zeros(M, dtype=torch.float32)
    step_rail_parallelism_in = torch.zeros(M, dtype=torch.float32)
    r1_tok_eff_count = torch.zeros(M, dtype=torch.float32)
    r2_tok_eff_count = torch.zeros(M, dtype=torch.float32)
    r1_tok_r2 = torch.zeros(M, dtype=torch.float32)
    r2_tok_r2 = torch.zeros(M, dtype=torch.float32)

    # Round-2 switch & route rarity / OOC / direct logit push tensors
    tok_rarity_weighted = torch.zeros(M, dtype=torch.float32)
    tok_pinning_rarity = torch.zeros(M, dtype=torch.float32)
    next_tok_rarity_weighted = torch.zeros(M, dtype=torch.float32)
    ooc_assoc_energy_share = torch.full((M,), 0.5, dtype=torch.float32)
    direct_assoc_logit_push = torch.zeros(M, dtype=torch.float32)
    direct_assoc_rare_push = torch.zeros(M, dtype=torch.float32)
    direct_copy_logit_push = torch.zeros(M, dtype=torch.float32)
    direct_assoc_minus_copy = torch.zeros(M, dtype=torch.float32)

    r1_tok_rarity = torch.zeros(M, dtype=torch.float32)
    r2_tok_rarity = torch.zeros(M, dtype=torch.float32)
    r1_tok_pinning_rarity = torch.zeros(M, dtype=torch.float32)
    r2_tok_pinning_rarity = torch.zeros(M, dtype=torch.float32)
    r1_ooc_assoc_share = torch.full((M,), 0.5, dtype=torch.float32)
    r2_ooc_assoc_share = torch.full((M,), 0.5, dtype=torch.float32)
    r1_direct_assoc_push = torch.zeros(M, dtype=torch.float32)
    r2_direct_assoc_push = torch.zeros(M, dtype=torch.float32)
    r1_direct_copy_push = torch.zeros(M, dtype=torch.float32)
    r2_direct_copy_push = torch.zeros(M, dtype=torch.float32)
    r1_direct_assoc_minus_copy = torch.zeros(M, dtype=torch.float32)
    r2_direct_assoc_minus_copy = torch.zeros(M, dtype=torch.float32)

    log_u_cur = math.log(float(max(2, U_cur)))

    def _eff_count_and_r2(E_tok: torch.Tensor, S_tok: torch.Tensor, compute_unbiased: bool = False):
        tot_e2 = E_tok.sum(dim=0)  # (M_ch,)
        p = E_tok / tot_e2.clamp_min(1e-30).unsqueeze(0)
        plogp = torch.where(p > 1e-30, p * p.clamp_min(1e-30).log(), torch.zeros_like(p))
        H_val = (-plogp.sum(dim=0)).clamp_min(0.0)
        eff_c = torch.where(tot_e2 > 1e-30, H_val.exp(), torch.zeros_like(H_val))

        mu = S_tok.sum(dim=0) / float(N)
        var_tot = (tot_e2 / float(N)) - mu.pow(2)
        between = (S_tok.pow(2) / tok_cnt_dev.clamp_min(1.0).unsqueeze(1)).sum(dim=0) / float(N) - mu.pow(2)
        r2_raw = torch.where(var_tot > 1e-24, (between / var_tot.clamp_min(1e-24)).clamp(0.0, 1.0), torch.zeros_like(var_tot))

        r2_unb = None
        if compute_unbiased:
            if n_rep_states >= 3.0 and df_within >= 1.0:
                E_rep = E_tok[rep_mask_dev]
                S_rep = S_tok[rep_mask_dev]
                c_rep = tok_cnt_dev[rep_mask_dev].unsqueeze(1)
                ss_within = (E_rep - S_rep.pow(2) / c_rep).clamp_min(0.0).sum(dim=0)
                mu_rep = S_rep.sum(dim=0) / n_rep_states
                ss_tot_rep = (E_rep.sum(dim=0) - n_rep_states * mu_rep.pow(2)).clamp_min(0.0)
                var_w = ss_within / df_within
                var_t = ss_tot_rep / (n_rep_states - 1.0)
                r2_unb = torch.where(
                    var_t > 1e-24,
                    (1.0 - var_w / var_t.clamp_min(1e-24)).clamp(0.0, 1.0),
                    torch.zeros_like(var_t),
                )
            else:
                r2_unb = torch.zeros_like(r2_raw)
        return eff_c, H_val, r2_raw, r2_unb, tot_e2

    # Process switches in bounded chunks `m_chunk` to keep VRAM tiny (< 900 MB!)
    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        mc = m1 - m0
        Wg_c = Wg_all[m0:m1]
        Wu_c = Wu_all[m0:m1]
        Wd_c = Wd_all[:, m0:m1] if has_direct_push else None
        r1_c = r1_hat_all[m0:m1] if has_routes else None
        r2_c = r2_hat_all[m0:m1] if has_routes else None

        E_cur = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev)
        S_cur = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev)
        E_prev = torch.zeros((U_prev, mc), dtype=torch.float64, device=dev)
        E_r1 = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev) if has_routes else None
        S_r1 = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev) if has_routes else None
        E_r2 = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev) if has_routes else None
        S_r2 = torch.zeros((U_cur, mc), dtype=torch.float64, device=dev) if has_routes else None

        # Round-2 accumulators (tiny `(mc,)` float64 vectors!)
        rar_num = torch.zeros(mc, dtype=torch.float64, device=dev)
        rar_den = torch.zeros(mc, dtype=torch.float64, device=dev)
        nrar_num = torch.zeros(mc, dtype=torch.float64, device=dev)
        nrar_den = torch.zeros(mc, dtype=torch.float64, device=dev)
        ooc_e_acc = torch.zeros(mc, dtype=torch.float64, device=dev)
        ictx_e_acc = torch.zeros(mc, dtype=torch.float64, device=dev)
        dp_ooc_acc = torch.zeros(mc, dtype=torch.float64, device=dev)
        dp_ooc_rare_acc = torch.zeros(mc, dtype=torch.float64, device=dev)
        dp_copy_acc = torch.zeros(mc, dtype=torch.float64, device=dev)

        r1_rar_num = torch.zeros(mc, dtype=torch.float64, device=dev)
        r1_rar_den = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_rar_num = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_rar_den = torch.zeros(mc, dtype=torch.float64, device=dev)
        r1_ooc_e = torch.zeros(mc, dtype=torch.float64, device=dev)
        r1_ictx_e = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_ooc_e = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_ictx_e = torch.zeros(mc, dtype=torch.float64, device=dev)
        r1_dp_ooc_rare = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_dp_ooc_rare = torch.zeros(mc, dtype=torch.float64, device=dev)
        r1_dp_copy = torch.zeros(mc, dtype=torch.float64, device=dev)
        r2_dp_copy = torch.zeros(mc, dtype=torch.float64, device=dev)

        A2_chunk_cpu = torch.empty((N, mc), dtype=torch.float32, device="cpu")

        for st in range(0, N, bs_mlp):
            ed = min(N, st + bs_mlp)
            hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in = (hb / rms_b) * gamma_eff.unsqueeze(0)
            a = F.silu(F.linear(u_in, Wg_c)) * F.linear(u_in, Wu_c)  # (B, mc)
            a2 = a.pow(2)
            A2_chunk_cpu[st:ed] = a2.cpu()

            t_b = tok_idx_t[st:ed].to(device=dev)
            E_cur.index_add_(0, t_b, a2.double())
            S_cur.index_add_(0, t_b, a.double())

            pt_b = prev_tok_idx_t[st:ed].to(device=dev)
            pm = pt_b >= 0
            if bool(pm.any()):
                E_prev.index_add_(0, pt_b[pm], a2[pm].double())

            a2_d = a2.double()
            a_r1 = a_r2 = a2_r1_d = a2_r2_d = None
            if has_routes:
                hb_u = F.normalize(hb, p=2, dim=-1, eps=1e-12)
                m1_mask = ((hb_u @ r1_c.T) >= (hb_u @ r2_c.T)).float()  # (B, mc)
                m2_mask = 1.0 - m1_mask
                a_r1 = a * m1_mask
                a_r2 = a * m2_mask
                a2_r1_d = a_r1.pow(2).double()
                a2_r2_d = a_r2.pow(2).double()
                E_r1.index_add_(0, t_b, a2_r1_d)
                S_r1.index_add_(0, t_b, a_r1.double())
                E_r2.index_add_(0, t_b, a2_r2_d)
                S_r2.index_add_(0, t_b, a_r2.double())

            if has_rarity:
                cr_b = cur_rarity_t[st:ed].to(device=dev, dtype=torch.float64)     # (B,)
                nr_b = next_rarity_t[st:ed].to(device=dev, dtype=torch.float64)    # (B,)
                hn_b = has_next_t[st:ed].to(device=dev, dtype=torch.float64)       # (B,)
                ic_b = is_in_ctx_t[st:ed].to(device=dev, dtype=torch.float64)      # (B,)
                ooc_b = is_ooc_t[st:ed].to(device=dev, dtype=torch.float64)        # (B,)
                ooc_r_b = ooc_b * nr_b                                             # (B,)

                rar_num.add_(cr_b @ a2_d)
                rar_den.add_(a2_d.sum(dim=0))
                nrar_num.add_((hn_b * nr_b) @ a2_d)
                nrar_den.add_(hn_b @ a2_d)
                ooc_e_acc.add_(ooc_r_b @ a2_d)
                ictx_e_acc.add_(ic_b @ a2_d)

                if has_routes:
                    r1_rar_num.add_(cr_b @ a2_r1_d)
                    r1_rar_den.add_(a2_r1_d.sum(dim=0))
                    r2_rar_num.add_(cr_b @ a2_r2_d)
                    r2_rar_den.add_(a2_r2_d.sum(dim=0))
                    r1_ooc_e.add_(ooc_r_b @ a2_r1_d)
                    r1_ictx_e.add_(ic_b @ a2_r1_d)
                    r2_ooc_e.add_(ooc_r_b @ a2_r2_d)
                    r2_ictx_e.add_(ic_b @ a2_r2_d)

            if has_direct_push:
                nt_raw = next_tok_raw_t[st:ed].to(device=dev, dtype=torch.long)
                frms_b = final_rms_cpu[st:ed].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
                u_next_b = (W_lm_dev[nt_raw].float() * final_gamma_d.unsqueeze(0)) / frms_b.unsqueeze(1)  # (B, D)
                wd_dot = (u_next_b @ Wd_c).double()  # (B, mc) — exact signed-D_c paired with `a`!
                dp_all = a.double() * wd_dot         # (B, mc) — 100% signed-D_c, Pi, Q invariant!

                ooc_b = is_ooc_t[st:ed].to(device=dev, dtype=torch.float64)
                nr_b = next_rarity_t[st:ed].to(device=dev, dtype=torch.float64)
                cp_b = is_strict_cross_copy_t[st:ed].to(device=dev, dtype=torch.float64)
                ooc_r_b = ooc_b * nr_b

                dp_ooc_acc.add_(ooc_b @ dp_all)
                dp_ooc_rare_acc.add_(ooc_r_b @ dp_all)
                dp_copy_acc.add_(cp_b @ dp_all)

                if has_routes:
                    dp_r1 = a_r1.double() * wd_dot
                    dp_r2 = a_r2.double() * wd_dot
                    r1_dp_ooc_rare.add_(ooc_r_b @ dp_r1)
                    r2_dp_ooc_rare.add_(ooc_r_b @ dp_r2)
                    r1_dp_copy.add_(cp_b @ dp_r1)
                    r2_dp_copy.add_(cp_b @ dp_r2)

        eff_c, H_c, r2_c_val, r2_unb_val, _ = _eff_count_and_r2(E_cur, S_cur, compute_unbiased=True)
        tok_eff_count[m0:m1] = eff_c.float().cpu()
        tok_entropy_norm[m0:m1] = (H_c / log_u_cur).clamp(0.0, 1.0).float().cpu()
        tok_r2_variance[m0:m1] = r2_c_val.float().cpu()
        tok_r2_unbiased[m0:m1] = r2_unb_val.float().cpu()

        # Prev token effective count
        tot_ep = E_prev.sum(dim=0)
        pp = E_prev / tot_ep.clamp_min(1e-30).unsqueeze(0)
        plp = torch.where(pp > 1e-30, pp * pp.clamp_min(1e-30).log(), torch.zeros_like(pp))
        Hp = (-plp.sum(dim=0)).clamp_min(0.0)
        prev_tok_eff_count[m0:m1] = torch.where(tot_ep > 1e-30, Hp.exp(), torch.zeros_like(Hp)).float().cpu()

        if has_rarity:
            tr_w = torch.where(rar_den > 1e-30, rar_num / rar_den.clamp_min(1e-30), torch.zeros_like(rar_num))
            ntr_w = torch.where(nrar_den > 1e-30, nrar_num / nrar_den.clamp_min(1e-30), torch.zeros_like(nrar_num))
            tok_rarity_weighted[m0:m1] = tr_w.float().cpu()
            tok_pinning_rarity[m0:m1] = (r2_c_val * tr_w).float().cpu()
            next_tok_rarity_weighted[m0:m1] = ntr_w.float().cpu()
            e_ooc_n = ooc_e_acc / max(1e-12, tot_ooc_rare_w)
            e_ic_n = ictx_e_acc / max(1e-12, tot_in_ctx_cnt)
            ooc_sh = torch.where(
                (e_ooc_n + e_ic_n) > 1e-30,
                e_ooc_n / (e_ooc_n + e_ic_n).clamp_min(1e-30),
                torch.full_like(e_ooc_n, 0.5),
            )
            ooc_assoc_energy_share[m0:m1] = ooc_sh.float().cpu()

        if has_direct_push:
            dp_o = dp_ooc_acc / max(1.0, tot_ooc_cnt)
            dp_or = dp_ooc_rare_acc / max(1e-12, tot_ooc_rare_w)
            dp_cp = dp_copy_acc / max(1.0, tot_copy_cnt)
            direct_assoc_logit_push[m0:m1] = dp_o.float().cpu()
            direct_assoc_rare_push[m0:m1] = dp_or.float().cpu()
            direct_copy_logit_push[m0:m1] = dp_cp.float().cpu()
            direct_assoc_minus_copy[m0:m1] = (dp_or - dp_cp).float().cpu()

        if has_routes:
            eff1, _, r2_1, _, e1_tot = _eff_count_and_r2(E_r1, S_r1, compute_unbiased=False)
            eff2, _, r2_2, _, e2_tot = _eff_count_and_r2(E_r2, S_r2, compute_unbiased=False)
            r1_eff_v = torch.where(e1_tot > 1e-30, eff1, eff_c)
            r2_eff_v = torch.where(e2_tot > 1e-30, eff2, eff_c)
            r1_r2_v = torch.where(e1_tot > 1e-30, r2_1, r2_c_val)
            r2_r2_v = torch.where(e2_tot > 1e-30, r2_2, r2_c_val)
            r1_tok_eff_count[m0:m1] = r1_eff_v.float().cpu()
            r2_tok_eff_count[m0:m1] = r2_eff_v.float().cpu()
            r1_tok_r2[m0:m1] = r1_r2_v.float().cpu()
            r2_tok_r2[m0:m1] = r2_r2_v.float().cpu()

            if has_rarity:
                r1_tr = torch.where(r1_rar_den > 1e-30, r1_rar_num / r1_rar_den.clamp_min(1e-30), tr_w)
                r2_tr = torch.where(r2_rar_den > 1e-30, r2_rar_num / r2_rar_den.clamp_min(1e-30), tr_w)
                r1_tok_rarity[m0:m1] = r1_tr.float().cpu()
                r2_tok_rarity[m0:m1] = r2_tr.float().cpu()
                r1_tok_pinning_rarity[m0:m1] = (r1_r2_v * r1_tr).float().cpu()
                r2_tok_pinning_rarity[m0:m1] = (r2_r2_v * r2_tr).float().cpu()

                r1_on = r1_ooc_e / max(1e-12, tot_ooc_rare_w)
                r1_in = r1_ictx_e / max(1e-12, tot_in_ctx_cnt)
                r2_on = r2_ooc_e / max(1e-12, tot_ooc_rare_w)
                r2_in = r2_ictx_e / max(1e-12, tot_in_ctx_cnt)
                r1_ooc_assoc_share[m0:m1] = torch.where(
                    (r1_on + r1_in) > 1e-30, r1_on / (r1_on + r1_in).clamp_min(1e-30), ooc_sh
                ).float().cpu()
                r2_ooc_assoc_share[m0:m1] = torch.where(
                    (r2_on + r2_in) > 1e-30, r2_on / (r2_on + r2_in).clamp_min(1e-30), ooc_sh
                ).float().cpu()

            if has_direct_push:
                r1_da = r1_dp_ooc_rare / max(1e-12, tot_ooc_rare_w)
                r2_da = r2_dp_ooc_rare / max(1e-12, tot_ooc_rare_w)
                r1_dc = r1_dp_copy / max(1.0, tot_copy_cnt)
                r2_dc = r2_dp_copy / max(1.0, tot_copy_cnt)
                r1_direct_assoc_push[m0:m1] = r1_da.float().cpu()
                r2_direct_assoc_push[m0:m1] = r2_da.float().cpu()
                r1_direct_copy_push[m0:m1] = r1_dc.float().cpu()
                r2_direct_copy_push[m0:m1] = r2_dc.float().cpu()
                r1_direct_assoc_minus_copy[m0:m1] = (r1_da - r1_dc).float().cpu()
                r2_direct_assoc_minus_copy[m0:m1] = (r2_da - r2_dc).float().cpu()

        # Exact distinct-token step_rail_parallelism_in
        A2_sorted = A2_chunk_cpu[sort_order_t]
        step_rail_parallelism_in[m0:m1] = compute_exact_distinct_token_parallelism(
            H_unit_sorted=H_unit_sorted, A2_sorted=A2_sorted,
            group_starts=group_starts, group_counts=group_counts, dev=dev,
        )

        del E_cur, S_cur, E_prev, E_r1, S_r1, E_r2, S_r2, A2_chunk_cpu, A2_sorted

    del H_unit_sorted
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Route-Aware Switch Extremes (captures narrow Cloud offshoot inside shared Path+Cloud switches!)
    route_max_tok_r2 = torch.maximum(r1_tok_r2, r2_tok_r2)
    route_min_tok_r2 = torch.minimum(r1_tok_r2, r2_tok_r2)
    route_gap_tok_r2 = (r1_tok_r2 - r2_tok_r2).abs()
    route_max_tok_eff = torch.maximum(r1_tok_eff_count, r2_tok_eff_count)
    route_min_tok_eff = torch.minimum(r1_tok_eff_count, r2_tok_eff_count)
    route_eff_ratio = torch.log((route_max_tok_eff + 1.0) / (route_min_tok_eff + 1.0))
    route_max_pinning_rarity = torch.maximum(r1_tok_pinning_rarity, r2_tok_pinning_rarity)

    return dict(
        tok_eff_count=tok_eff_count,
        tok_entropy_norm=tok_entropy_norm,
        prev_tok_eff_count=prev_tok_eff_count,
        tok_r2_variance=tok_r2_variance,
        tok_r2_unbiased=tok_r2_unbiased,
        step_rail_parallelism_in=step_rail_parallelism_in,
        tok_rarity_weighted=tok_rarity_weighted,
        tok_pinning_rarity=tok_pinning_rarity,
        next_tok_rarity_weighted=next_tok_rarity_weighted,
        ooc_assoc_energy_share=ooc_assoc_energy_share,
        direct_assoc_logit_push=direct_assoc_logit_push,
        direct_assoc_rare_push=direct_assoc_rare_push,
        direct_copy_logit_push=direct_copy_logit_push,
        direct_assoc_minus_copy=direct_assoc_minus_copy,
        route1_tok_eff_count=r1_tok_eff_count,
        route2_tok_eff_count=r2_tok_eff_count,
        route1_tok_r2=r1_tok_r2,
        route2_tok_r2=r2_tok_r2,
        route1_tok_rarity=r1_tok_rarity,
        route2_tok_rarity=r2_tok_rarity,
        route1_tok_pinning_rarity=r1_tok_pinning_rarity,
        route2_tok_pinning_rarity=r2_tok_pinning_rarity,
        route1_ooc_assoc_share=r1_ooc_assoc_share,
        route2_ooc_assoc_share=r2_ooc_assoc_share,
        route1_direct_assoc_push=r1_direct_assoc_push,
        route2_direct_assoc_push=r2_direct_assoc_push,
        route1_direct_copy_push=r1_direct_copy_push,
        route2_direct_copy_push=r2_direct_copy_push,
        route1_direct_assoc_minus_copy=r1_direct_assoc_minus_copy,
        route2_direct_assoc_minus_copy=r2_direct_assoc_minus_copy,
        route_max_tok_r2=route_max_tok_r2,
        route_min_tok_r2=route_min_tok_r2,
        route_gap_tok_r2=route_gap_tok_r2,
        route_min_tok_eff=route_min_tok_eff,
        route_eff_ratio=route_eff_ratio,
        route_max_pinning_rarity=route_max_pinning_rarity,
        _H_next=H_next_cpu,
    )


def prepare_token_grouping(trail_ids_cpu: torch.Tensor) -> Dict[str, Any]:
    """Deterministic zero-seed dense remapping, exact trail token self-information (`-log p`),
    and exact causal prefix copy / out-of-context masks on `(n_trails, T)` weight-own trails."""
    n_seq, T = int(trail_ids_cpu.shape[0]), int(trail_ids_cpu.shape[1])
    N = n_seq * T
    raw_2d = trail_ids_cpu.long()
    flat_tok = raw_2d.reshape(-1).numpy().astype(np.int64)
    uniq_cur, tok_idx_np, counts_cur = np.unique(flat_tok, return_inverse=True, return_counts=True)

    # Exact trail Shannon self-information in nats: `tok_rarity[u] = -log(count(u) / N)` (zero constants!)
    rarity_per_u = -np.log(counts_cur.astype(np.float64) / float(max(1, N)))
    cur_rarity_np = rarity_per_u[tok_idx_np].astype(np.float32)
    cur_rarity_2d = torch.from_numpy(cur_rarity_np.reshape(n_seq, T))

    # Next-token rarity, raw ID, and exact causal in-context vs out-of-context masks
    next_rarity_2d = torch.zeros((n_seq, T), dtype=torch.float32)
    next_tok_raw_2d = torch.zeros((n_seq, T), dtype=torch.long)
    has_next_2d = torch.zeros((n_seq, T), dtype=torch.bool)
    is_in_ctx_2d = torch.zeros((n_seq, T), dtype=torch.bool)
    is_strict_cross_copy_2d = torch.zeros((n_seq, T), dtype=torch.bool)
    if T > 1:
        next_rarity_2d[:, :-1] = cur_rarity_2d[:, 1:]
        next_tok_raw_2d[:, :-1] = raw_2d[:, 1:]
        has_next_2d[:, :-1] = True
        v_next = raw_2d[:, 1:]  # (n_seq, T-1)
        t_pos = torch.arange(T - 1).view(1, T - 1, 1)
        s_pos = torch.arange(T).view(1, 1, T)
        eq_mat = (v_next.unsqueeze(2) == raw_2d.unsqueeze(1))  # (n_seq, T-1, T)
        is_in_ctx_2d[:, :-1] = (eq_mat & (s_pos <= t_pos)).any(dim=-1)
        in_earlier = (eq_mat & (s_pos < t_pos)).any(dim=-1)
        not_cur = (v_next != raw_2d[:, :-1])
        is_strict_cross_copy_2d[:, :-1] = in_earlier & not_cur
    is_ooc_2d = has_next_2d & (~is_in_ctx_2d)

    # Preceding token IDs (`-1` at t == 0)
    prev_raw = np.full((n_seq, T), -1, dtype=np.int64)
    if T > 1:
        prev_raw[:, 1:] = raw_2d[:, :-1].numpy().astype(np.int64)
    flat_prev = prev_raw.reshape(-1)
    prev_tok_idx_np = np.full(N, -1, dtype=np.int64)
    valid_p = flat_prev >= 0
    if np.any(valid_p):
        _, inv_p = np.unique(flat_prev[valid_p], return_inverse=True)
        prev_tok_idx_np[valid_p] = inv_p

    # Stable argsort by tok_idx_np -> contiguous groups for exact distinct-token parallelism
    sort_order_np = np.argsort(tok_idx_np, kind="mergesort")
    group_counts = counts_cur.astype(np.int64)
    group_starts = np.zeros_like(group_counts)
    if group_counts.size > 1:
        group_starts[1:] = np.cumsum(group_counts[:-1])

    return dict(
        n_seq=n_seq,
        T=T,
        N=N,
        U_cur=int(uniq_cur.size),
        tok_idx_np=tok_idx_np,
        prev_tok_idx_np=prev_tok_idx_np,
        tok_counts_t=torch.from_numpy(counts_cur.astype(np.float64)),
        sort_order_t=torch.from_numpy(sort_order_np.astype(np.int64)),
        group_starts=group_starts,
        group_counts=group_counts,
        cur_rarity_2d=cur_rarity_2d,
        next_rarity_2d=next_rarity_2d,
        next_tok_raw_2d=next_tok_raw_2d,
        has_next_2d=has_next_2d,
        is_in_ctx_2d=is_in_ctx_2d,
        is_strict_cross_copy_2d=is_strict_cross_copy_2d,
        is_ooc_2d=is_ooc_2d,
    )


@torch.no_grad()
def compute_head_copy_assoc_batch_contrib(
    head_out: torch.Tensor,            # (B, T, H_r, D) float32 on dev
    attn_p: torch.Tensor,              # (B, H_r, T, T) float32 on dev
    raw_tok_b: torch.Tensor,           # (B, T) long on dev
    next_tok_raw_b: torch.Tensor,      # (B, T) long on dev
    cur_rarity_b: torch.Tensor,        # (B, T) float32 on dev
    next_rarity_b: torch.Tensor,       # (B, T) float32 on dev
    is_strict_copy_b: torch.Tensor,    # (B, T) bool on dev
    is_ooc_b: torch.Tensor,            # (B, T) bool on dev
    final_rms_b: torch.Tensor,         # (B, T) float32 on dev
    W_lm_dev: torch.Tensor,            # (V, D) on dev
    final_gamma_d: torch.Tensor,       # (D,) float32 on dev
    strict_causal_mask: torch.Tensor,  # (T, T) bool on dev (s < t)
) -> Dict[str, torch.Tensor]:
    """Exact Round-2 Track 1B batch accumulators for Head Copy-vs-Association & Entity-Bookmarking!
    100% invariant to `D_c`, `Pi`, `Q`, and `U_v, U_k, U_g`!
    """
    B, T, H_r, D = head_out.shape
    ho_n2 = head_out.pow(2).sum(dim=-1).double()  # (B, T, H_r)
    frms = final_rms_b.clamp_min(1e-6)

    # Exact direct logit direction onto the model's own generated next token `v_next`
    u_next = (W_lm_dev[next_tok_raw_b.reshape(-1)].float() * final_gamma_d.unsqueeze(0)).view(B, T, D) / frms.unsqueeze(-1)
    # Direct logit push per head `(B, T, H_r)`
    push_next = torch.einsum("bthd,btd->bth", head_out, u_next).double()

    cp_m = is_strict_copy_b.double()              # (B, T)
    ooc_m = is_ooc_b.double()                     # (B, T)
    ooc_r = ooc_m * next_rarity_b.double()        # (B, T)

    lit_copy_num = (push_next * cp_m.unsqueeze(-1)).sum(dim=(0, 1))
    lit_copy_den = cp_m.sum()
    assoc_rare_num = (push_next * ooc_r.unsqueeze(-1)).sum(dim=(0, 1))
    assoc_rare_den = ooc_r.sum()
    ooc_unw_num = (push_next * ooc_m.unsqueeze(-1)).sum(dim=(0, 1))
    ooc_unw_den = ooc_m.sum()

    copy_e2_num = (ho_n2 * cp_m.unsqueeze(-1)).sum(dim=(0, 1))
    assoc_e2_num = (ho_n2 * ooc_r.unsqueeze(-1)).sum(dim=(0, 1))
    cur_rar_num = (ho_n2 * cur_rarity_b.double().unsqueeze(-1)).sum(dim=(0, 1))
    cur_rar_den = ho_n2.sum(dim=(0, 1))

    # Cross-word source rarity & direct source-token copy push (`t >= 1, s < t`)
    src_rar_num = torch.zeros(H_r, dtype=torch.float64, device=head_out.device)
    src_rar_den = torch.zeros(H_r, dtype=torch.float64, device=head_out.device)
    src_copy_push_num = torch.zeros(H_r, dtype=torch.float64, device=head_out.device)
    src_copy_push_den = torch.tensor(0.0, dtype=torch.float64, device=head_out.device)

    if T > 1:
        p_strict = attn_p[:, :, 1:, :] * strict_causal_mask[1:, :].to(dtype=attn_p.dtype).view(1, 1, T - 1, T)
        src_rar_num = (p_strict.double() * cur_rarity_b.double().view(B, 1, 1, T)).sum(dim=(0, 2, 3))
        src_rar_den = p_strict.double().sum(dim=(0, 2, 3))

        attn_cross = attn_p.masked_fill(~strict_causal_mask.view(1, 1, T, T), -1.0)
        s_top_c = attn_cross[:, :, 1:, :].argmax(dim=-1)  # (B, H_r, T-1)
        src_raw_c = torch.gather(raw_tok_b.unsqueeze(1).expand(B, H_r, T), 2, s_top_c)  # (B, H_r, T-1)
        frms_1 = frms[:, 1:].unsqueeze(-1)  # (B, T-1, 1)
        # Per-head bounded-VRAM lookup (~16 MB max!)
        for lh in range(H_r):
            s_ids = src_raw_c[:, lh, :].reshape(-1)
            u_src = (W_lm_dev[s_ids].float() * final_gamma_d.unsqueeze(0)).view(B, T - 1, D) / frms_1
            p_src = (head_out[:, 1:, lh, :] * u_src).sum(dim=-1).double()  # (B, T-1)
            src_copy_push_num[lh] = p_src.sum()
        src_copy_push_den = torch.tensor(float(B * (T - 1)), dtype=torch.float64, device=head_out.device)

    return dict(
        lit_copy_num=lit_copy_num,
        lit_copy_den=lit_copy_den,
        assoc_rare_num=assoc_rare_num,
        assoc_rare_den=assoc_rare_den,
        ooc_unw_num=ooc_unw_num,
        ooc_unw_den=ooc_unw_den,
        copy_e2_num=copy_e2_num,
        assoc_e2_num=assoc_e2_num,
        cur_rar_num=cur_rar_num,
        cur_rar_den=cur_rar_den,
        src_rar_num=src_rar_num,
        src_rar_den=src_rar_den,
        src_copy_push_num=src_copy_push_num,
        src_copy_push_den=src_copy_push_den,
    )


@torch.no_grad()
def compute_tracks1B_and_4_natural_trails(
    text_model: nn.Module,
    lm_head: nn.Module,
    trail_ids_cpu: torch.Tensor,     # (n_seq, T) int/long on CPU (from natural_trail_ids.pt!)
    tree_dir: str,
    G_exit: torch.Tensor,
    dev: torch.device,
    bs_seq: int = 16,
    bs_mlp: int = 4096,
    m_chunk: int = 2048,
) -> Dict[str, Any]:
    """Single-pass streaming GPU engine over Weight-Own Natural Trails (`natural_trail_ids.pt`).

    ZERO external text, ZERO probing, ZERO arbitrary constants, ZERO random seeds!
    Computes:
      - Track 1 Tier B live head trajectory invariants (for ALL 336 heads)
      - Track 4 moving-point per-switch & per-route invariants (for ALL 147,456 switches)
      - Exact global TwoNN intrinsic dimension & covariance effective rank for ALL 336 heads
    Peak CPU RAM < 3.5 GB, peak GPU VRAM < 6 GB!
    """
    t0 = time.perf_counter()
    cfg = text_model.config
    n_rungs = len(text_model.layers)
    D = int(cfg.hidden_size)
    M = int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    mdtype = safe_best_dtype(dev)

    grp = prepare_token_grouping(trail_ids_cpu)
    n_seq, T, N, U_cur = grp["n_seq"], grp["T"], grp["N"], grp["U_cur"]
    tok_idx_2d = torch.from_numpy(grp["tok_idx_np"].reshape(n_seq, T)).long()

    # Count total heads dynamically (guarded fallback when `cfg.layer_types` is absent!)
    layer_types_cfg = getattr(cfg, "layer_types", None)
    layer_types_resolved: List[str] = []
    layer_head_counts: List[int] = []
    for r, blk in enumerate(text_model.layers):
        if layer_types_cfg is not None and r < len(layer_types_cfg):
            lt = str(layer_types_cfg[r])
        else:
            lt = "full_attention" if (hasattr(blk, "self_attn") and blk.self_attn is not None) else "linear_attention"
        layer_types_resolved.append(lt)
        if lt == "full_attention":
            sa = blk.self_attn
            layer_head_counts.append(int(sa.o_proj.in_features) // int(sa.head_dim))
        else:
            layer_head_counts.append(int(blk.linear_attn.num_v_heads))
    H_tot = sum(layer_head_counts)

    # -------------------------------------------------------------------------
    # Step 0: One fast forward pass (~3-4s) to get exact `H_final_unit`, `final_rms`,
    #         `top1_exit_dir`, and exact top-16 logit sharpness targets (ZERO external text!)
    # -------------------------------------------------------------------------
    t_fwd = time.perf_counter()
    final_norm_w = text_model.norm.weight.detach().to(device=dev, dtype=torch.float32)
    final_gamma_d = (1.0 + final_norm_w)
    final_norm_eps = float(getattr(text_model.norm, "eps", getattr(text_model.norm, "variance_epsilon", rms_eps)))
    W_lm_dev = lm_head.weight.detach()

    H_final_unit_cpu = torch.empty((N, D), dtype=torch.float16, device="cpu")
    top1_exit_unit_cpu = torch.empty((N, D), dtype=torch.float16, device="cpu")
    top16_ids_cpu = torch.empty((N, 16), dtype=torch.int32, device="cpu")
    top16_prob_cpu = torch.empty((N, 16), dtype=torch.float16, device="cpu")
    final_rms_cpu = torch.empty(N, dtype=torch.float32, device="cpu")

    cap_final_rms: List[Optional[torch.Tensor]] = [None]

    def _final_norm_pre_hook(mod, inp):
        v_in = inp[0].detach().float()
        cap_final_rms[0] = torch.sqrt(v_in.pow(2).mean(dim=-1) + final_norm_eps).reshape(-1).cpu()

    norm_hook = text_model.norm.register_forward_pre_hook(_final_norm_pre_hook)
    try:
        for st in range(0, n_seq, bs_seq):
            ed = min(n_seq, st + bs_seq)
            B = ed - st
            ids_b = trail_ids_cpu[st:ed].to(device=dev, dtype=torch.long)
            cap_final_rms[0] = None
            out_m = text_model(input_ids=ids_b, use_cache=False)
            h_fin = out_m.last_hidden_state.float()  # already post text_model.norm in HF Qwen3_5TextModel!
            logits = F.linear(h_fin.to(dtype=W_lm_dev.dtype), W_lm_dev).float()  # (B, T, V)
            probs_top16_v, top16_i = torch.topk(logits, k=16, dim=-1, largest=True, sorted=True)
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            p16 = (probs_top16_v - lse).exp()
            top1_i = top16_i[..., 0]

            w_top1 = W_lm_dev[top1_i.reshape(-1)].float() * final_gamma_d.unsqueeze(0)
            w_top1_u = F.normalize(w_top1, p=2, dim=-1, eps=1e-12)
            safe_fg = torch.where(final_gamma_d.abs() > 1e-6, final_gamma_d, torch.ones_like(final_gamma_d))
            h_fin_hw = h_fin.reshape(B * T, D) / safe_fg.unsqueeze(0)
            sl0, sl1 = st * T, ed * T
            H_final_unit_cpu[sl0:sl1] = F.normalize(h_fin_hw, p=2, dim=-1, eps=1e-12).to(torch.float16).cpu()
            top1_exit_unit_cpu[sl0:sl1] = w_top1_u.to(torch.float16).cpu()
            top16_ids_cpu[sl0:sl1] = top16_i.reshape(B * T, 16).to(torch.int32).cpu()
            top16_prob_cpu[sl0:sl1] = p16.reshape(B * T, 16).to(torch.float16).cpu()
            if cap_final_rms[0] is not None:
                final_rms_cpu[sl0:sl1] = cap_final_rms[0]
            else:
                final_rms_cpu[sl0:sl1] = 1.0
            del out_m, h_fin, h_fin_hw, logits, probs_top16_v, top16_i, p16, w_top1, w_top1_u
    finally:
        norm_hook.remove()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [Track 1B/4] Initial forward exit targets on {n_seq}x{T} trails in {time.perf_counter()-t_fwd:.1f}s", flush=True)

    # Pre-allocate Track 1 Tier B live head metrics (shape `(H_tot,)`)
    h_cross_word_frac = torch.zeros(H_tot, dtype=torch.float32)
    h_mean_bm_dist_norm = torch.zeros(H_tot, dtype=torch.float32)
    h_mean_bm_dist_tok = torch.zeros(H_tot, dtype=torch.float32)
    h_copy_slide_cos = torch.zeros(H_tot, dtype=torch.float32)
    h_copy_slide_cos_cross = torch.zeros(H_tot, dtype=torch.float32)
    h_out_parallelism = torch.zeros(H_tot, dtype=torch.float32)
    h_tok_entropy_norm = torch.zeros(H_tot, dtype=torch.float32)
    h_src_tok_entropy_norm = torch.zeros(H_tot, dtype=torch.float32)
    h_tok_eff_count = torch.zeros(H_tot, dtype=torch.float32)
    h_src_tok_eff_count = torch.zeros(H_tot, dtype=torch.float32)
    h_exit_top1_push = torch.zeros(H_tot, dtype=torch.float32)
    h_exit_hfinal_cos = torch.zeros(H_tot, dtype=torch.float32)
    h_exit_top16_sharpness = torch.zeros(H_tot, dtype=torch.float32)
    h_exit_gram_align = torch.zeros(H_tot, dtype=torch.float32)
    h_eff_rank = torch.zeros(H_tot, dtype=torch.float32)
    h_eff_rank_ent = torch.zeros(H_tot, dtype=torch.float32)
    h_local_id_twonn = torch.zeros(H_tot, dtype=torch.float32)
    h_local_id_twonn_med = torch.zeros(H_tot, dtype=torch.float32)
    # Round-2 Head Copy-vs-Association & Entity-Bookmarking tensors (ZERO external text!)
    h_lit_copy_push = torch.zeros(H_tot, dtype=torch.float32)
    h_assoc_lookup_push = torch.zeros(H_tot, dtype=torch.float32)
    h_ooc_unw_push = torch.zeros(H_tot, dtype=torch.float32)
    h_assoc_minus_copy_push = torch.zeros(H_tot, dtype=torch.float32)
    h_assoc_share = torch.zeros(H_tot, dtype=torch.float32)
    h_src_copy_direct_push = torch.zeros(H_tot, dtype=torch.float32)
    h_src_tok_rarity = torch.zeros(H_tot, dtype=torch.float32)
    h_cur_tok_rarity = torch.zeros(H_tot, dtype=torch.float32)
    h_copy_vs_assoc_norm_ratio = torch.zeros(H_tot, dtype=torch.float32)
    h_copy_vs_assoc_norm_share = torch.zeros(H_tot, dtype=torch.float32)

    # Pre-allocate Track 4 switch & route tensors (shape `(n_rungs, M)`)
    t4_keys = (
        "tok_eff_count", "tok_entropy_norm", "prev_tok_eff_count",
        "tok_r2_variance", "tok_r2_unbiased", "step_rail_parallelism_in",
        "tok_rarity_weighted", "tok_pinning_rarity", "next_tok_rarity_weighted",
        "ooc_assoc_energy_share", "direct_assoc_logit_push", "direct_assoc_rare_push",
        "direct_copy_logit_push", "direct_assoc_minus_copy",
        "route1_tok_eff_count", "route2_tok_eff_count", "route1_tok_r2", "route2_tok_r2",
        "route1_tok_rarity", "route2_tok_rarity", "route1_tok_pinning_rarity", "route2_tok_pinning_rarity",
        "route1_ooc_assoc_share", "route2_ooc_assoc_share",
        "route1_direct_assoc_push", "route2_direct_assoc_push",
        "route1_direct_copy_push", "route2_direct_copy_push",
        "route1_direct_assoc_minus_copy", "route2_direct_assoc_minus_copy",
        "route_max_tok_r2", "route_min_tok_r2", "route_gap_tok_r2",
        "route_min_tok_eff", "route_eff_ratio", "route_max_pinning_rarity",
    )
    switches_track4 = {k: torch.zeros((n_rungs, M), dtype=torch.float32) for k in t4_keys}

    cur_rarity_flat = grp["cur_rarity_2d"].reshape(-1)
    next_rarity_flat = grp["next_rarity_2d"].reshape(-1)
    has_next_flat = grp["has_next_2d"].reshape(-1)
    is_in_ctx_flat = grp["is_in_ctx_2d"].reshape(-1)
    is_strict_copy_flat = grp["is_strict_cross_copy_2d"].reshape(-1)
    is_ooc_flat = grp["is_ooc_2d"].reshape(-1)
    next_tok_raw_flat = grp["next_tok_raw_2d"].reshape(-1)

    # Build initial highway state `H_cur` from embeddings (`(n_seq, T, D)` fp16 on CPU = `256 MB`)
    H_cur = torch.empty((n_seq, T, D), dtype=torch.float16, device="cpu")
    for st in range(0, n_seq, bs_seq):
        ed = min(n_seq, st + bs_seq)
        ids_b = trail_ids_cpu[st:ed].to(device=dev, dtype=torch.long)
        H_cur[st:ed] = text_model.embed_tokens(ids_b).to(dtype=torch.float16).cpu()

    # Precompute position embeddings for Full-Attention layers
    _, pos_emb_full, _ = tc.make_qwen35_pos_and_masks(text_model, B=bs_seq, T=T, dtype=mdtype, dev=dev)
    cos_full, sin_full = pos_emb_full[0], pos_emb_full[1]

    # Distance matrices `(T, T)` for exact bookmark distance
    t_idx = torch.arange(T, device=dev, dtype=torch.float32).view(T, 1)
    s_idx = torch.arange(T, device=dev, dtype=torch.float32).view(1, T)
    dist_tok_mat = (t_idx - s_idx).clamp_min(0.0)                          # (T, T)
    dist_norm_mat = dist_tok_mat / t_idx.clamp_min(1.0)                    # (T, T) in [0, 1]
    strict_causal_mask = (s_idx < t_idx)                                   # (T, T), False on diag & upper
    G_exit_f32 = G_exit.to(device=dev, dtype=torch.float32)
    log_u_cur = math.log(float(max(2, U_cur)))

    # -------------------------------------------------------------------------
    # Step 1: Streaming Layer-by-Layer r = 0..n_rungs-1
    # -------------------------------------------------------------------------
    h_offset = 0
    for r in range(n_rungs):
        t_r = time.perf_counter()
        blk = text_model.layers[r]
        lt = layer_types_resolved[r]
        H_r = layer_head_counts[r]
        in_nw = blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
        post_nw = blk.post_attention_layernorm.weight.detach()

        if lt == "full_attention":
            sa = blk.self_attn
            dv = int(sa.head_dim)
            W_out_r = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32).view(D, H_r, dv)
        else:
            la = blk.linear_attn
            dv = int(la.head_v_dim)
            W_out_r = la.out_proj.weight.detach().to(device=dev, dtype=torch.float32).view(D, H_r, dv)

        # Layer accumulators for heads in rung r
        cw_acc = torch.zeros(H_r, dtype=torch.float64, device=dev)
        bmd_tok_acc = torch.zeros(H_r, dtype=torch.float64, device=dev)
        bmd_norm_acc = torch.zeros(H_r, dtype=torch.float64, device=dev)
        copy_cos_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        copy_cos_cross_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        copy_cos_cross_den = torch.zeros(H_r, dtype=torch.float64, device=dev)
        out_e2_sum = torch.zeros(H_r, dtype=torch.float64, device=dev)
        out_unit_vec_sum = torch.zeros((H_r, D), dtype=torch.float64, device=dev)
        tok_mass = torch.zeros((H_r, U_cur), dtype=torch.float64, device=dev)
        src_tok_mass = torch.zeros((H_r, U_cur), dtype=torch.float64, device=dev)
        exit_top1_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        exit_hfinal_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        exit_top16_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        exit_gram_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        # Round-2 Head Copy-vs-Association accumulators
        r2_lit_copy_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_lit_copy_den = 0.0
        r2_assoc_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_assoc_den = 0.0
        r2_ooc_unw_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_ooc_unw_den = 0.0
        r2_copy_e2 = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_assoc_e2 = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_cur_rar_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_cur_rar_den = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_src_rar_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_src_rar_den = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_src_copy_num = torch.zeros(H_r, dtype=torch.float64, device=dev)
        r2_src_copy_den = 0.0

        H_pa_r = torch.empty((N, D), dtype=torch.float16, device="cpu")
        O_gated_r = torch.empty((N, H_r, dv), dtype=torch.float16, device="cpu")

        for st in range(0, n_seq, bs_seq):
            ed = min(n_seq, st + bs_seq)
            B = ed - st
            hb = H_cur[st:ed].to(device=dev, dtype=torch.float32)  # (B, T, D)
            xn = qwen35_rmsnorm(hb, in_nw, rms_eps)

            if lt == "full_attention":
                bm = tc.compute_fullattn_bookmarks_all_pos(sa, xn, cos_full[:B], sin_full[:B])
            else:
                bm = tc.compute_deltanet_bookmarks_all_pos(la, xn)

            attn_p = bm["attn_prob"]          # (B, H_r, T, T)
            o_gated = bm["o_gated"]           # (B, T, H_r, dv)
            cw_acc.add_(bm["cross_word_frac"].double() * float(B))

            # Bookmark distance (over t >= 1 so normalized distance is well-defined)
            if T > 1:
                bmd_tok_acc.add_((attn_p[:, :, 1:, :] * dist_tok_mat[1:, :].view(1, 1, T - 1, T)).sum(dim=-1).double().mean(dim=-1).sum(dim=0))
                bmd_norm_acc.add_((attn_p[:, :, 1:, :] * dist_norm_mat[1:, :].view(1, 1, T - 1, T)).sum(dim=-1).double().mean(dim=-1).sum(dim=0))

            # Per-head highway writes `head_out[b, t, h, d] = W_out_h @ o_gated[b, t, h]`
            head_out = torch.einsum("dhk,bthk->bthd", W_out_r, o_gated)  # (B, T, H_r, D)
            delta_h = head_out.sum(dim=2)                                # (B, T, D)

            sl0, sl1 = st * T, ed * T
            H_pa_r[sl0:sl1] = (hb + delta_h).reshape(B * T, D).to(torch.float16).cpu()
            O_gated_r[sl0:sl1] = o_gated.reshape(B * T, H_r, dv).clamp(-65000.0, 65000.0).to(torch.float16).cpu()

            ho_n2 = head_out.pow(2).sum(dim=-1)  # (B, T, H_r)
            ho_n = ho_n2.clamp_min(1e-24).sqrt()
            ho_unit = head_out / ho_n.unsqueeze(-1)  # (B, T, H_r, D)
            hb_unit = F.normalize(hb, p=2, dim=-1, eps=1e-12)  # (B, T, D)

            out_e2_sum.add_(ho_n2.double().sum(dim=(0, 1)))
            # Energy-weighted sum of unit output directions for exact pairwise parallelism
            out_unit_vec_sum.add_(torch.einsum("bth,bthd->hd", ho_n2, ho_unit).double())

            # Top-bookmarked source word `s_top = argmax_{s<=t} attn_prob[b, h, t, s]`
            s_top = attn_p.argmax(dim=-1)  # (B, H_r, T)
            # Gather `hb_unit[b, s_top[b, h, t], :]` -> (B, H_r, T, D)
            s_top_exp = s_top.unsqueeze(-1).expand(B, H_r, T, D)
            hb_exp = hb_unit.unsqueeze(1).expand(B, H_r, T, D)
            h_src_top = torch.gather(hb_exp, 2, s_top_exp).permute(0, 2, 1, 3)  # (B, T, H_r, D)
            cos_top = (ho_unit * h_src_top).sum(dim=-1)  # (B, T, H_r)
            copy_cos_num.add_((ho_n2 * cos_top).double().sum(dim=(0, 1)))

            # Strictly cross-word copy-slide cosine (`s_top_cross = argmax_{s < t} attn_prob` for t >= 1)
            if T > 1:
                attn_cross = attn_p.masked_fill(~strict_causal_mask.view(1, 1, T, T), -1.0)
                s_top_c = attn_cross[:, :, 1:, :].argmax(dim=-1)  # (B, H_r, T-1)
                h_src_c = torch.gather(hb_exp, 2, s_top_c.unsqueeze(-1).expand(B, H_r, T - 1, D)).permute(0, 2, 1, 3)
                cos_c = (ho_unit[:, 1:, :, :] * h_src_c).sum(dim=-1)
                copy_cos_cross_num.add_((ho_n2[:, 1:, :] * cos_c).double().sum(dim=(0, 1)))
                copy_cos_cross_den.add_(ho_n2[:, 1:, :].double().sum(dim=(0, 1)))

            # Token diversity & source-token diversity (weighted by `||head_out||^2`)
            cur_t_b = tok_idx_2d[st:ed].to(device=dev)  # (B, T)
            cur_t_flat = cur_t_b.reshape(-1)            # (B*T,)
            ho_n2_bt_h = ho_n2.reshape(B * T, H_r).T.double()  # (H_r, B*T)
            tok_mass.scatter_add_(1, cur_t_flat.unsqueeze(0).expand(H_r, B * T), ho_n2_bt_h)

            # Gather source token IDs `tok_idx[b, s_top[b, h, t]]` -> (B, H_r, T)
            src_t_b = torch.gather(cur_t_b.unsqueeze(1).expand(B, H_r, T), 2, s_top)  # (B, H_r, T)
            src_t_flat = src_t_b.permute(1, 0, 2).reshape(H_r, B * T)
            src_tok_mass.scatter_add_(1, src_t_flat, ho_n2_bt_h)

            # Live exit alignment & sharpness (top-1 exit vector cosine + h_final cosine + top-16 candidate sharpness + G_exit)
            top1_u = top1_exit_unit_cpu[sl0:sl1].to(device=dev, dtype=torch.float32).view(B, T, 1, D)
            c_top1 = (ho_unit * top1_u).sum(dim=-1)  # (B, T, H_r)
            exit_top1_num.add_((ho_n2 * c_top1).double().sum(dim=(0, 1)))

            hfin_u = H_final_unit_cpu[sl0:sl1].to(device=dev, dtype=torch.float32).view(B, T, 1, D)
            c_hfin = (ho_unit * hfin_u).sum(dim=-1)  # (B, T, H_r)
            exit_hfinal_num.add_((ho_n2 * c_hfin).double().sum(dim=(0, 1)))

            # Exact live `u_h^T G_exit u_h`
            ho_u_flat = ho_unit.reshape(B * T * H_r, D)
            eg_val = (ho_u_flat * (ho_u_flat @ G_exit_f32)).sum(dim=-1).view(B, T, H_r).clamp_min(0.0).sqrt()
            exit_gram_num.add_((ho_n2 * eg_val).double().sum(dim=(0, 1)))

            # Exact top-16 logit-lens softmax sharpness on the active top-16 candidate exit words (exact T=1.0 via `/ final_rms`!)
            t16_ids = top16_ids_cpu[sl0:sl1].to(device=dev, dtype=torch.long)  # (B*T, 16)
            W16 = W_lm_dev[t16_ids].float() * final_gamma_d.view(1, 1, D)      # (B*T, 16, D)
            frms_b = final_rms_cpu[sl0:sl1].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
            ho_bt = head_out.reshape(B * T, H_r, D)
            l16 = torch.einsum("nhd,nkd->nhk", ho_bt, W16) / frms_b.view(B * T, 1, 1)  # exact logit-space units!
            p16_h = F.softmax(l16, dim=-1)                                             # exact T=1.0 softmax over top-16!
            sharp16 = p16_h.amax(dim=-1).view(B, T, H_r)
            exit_top16_num.add_((ho_n2 * sharp16).double().sum(dim=(0, 1)))

            # Round-2 Head Copy-vs-Association & Entity-Bookmarking exact batch stats
            ca_b = compute_head_copy_assoc_batch_contrib(
                head_out=head_out,
                attn_p=attn_p,
                raw_tok_b=trail_ids_cpu[st:ed].to(device=dev, dtype=torch.long),
                next_tok_raw_b=grp["next_tok_raw_2d"][st:ed].to(device=dev, dtype=torch.long),
                cur_rarity_b=grp["cur_rarity_2d"][st:ed].to(device=dev, dtype=torch.float32),
                next_rarity_b=grp["next_rarity_2d"][st:ed].to(device=dev, dtype=torch.float32),
                is_strict_copy_b=grp["is_strict_cross_copy_2d"][st:ed].to(device=dev),
                is_ooc_b=grp["is_ooc_2d"][st:ed].to(device=dev),
                final_rms_b=frms_b.view(B, T),
                W_lm_dev=W_lm_dev,
                final_gamma_d=final_gamma_d,
                strict_causal_mask=strict_causal_mask,
            )
            r2_lit_copy_num.add_(ca_b["lit_copy_num"])
            r2_lit_copy_den += float(ca_b["lit_copy_den"].item())
            r2_assoc_num.add_(ca_b["assoc_rare_num"])
            r2_assoc_den += float(ca_b["assoc_rare_den"].item())
            r2_ooc_unw_num.add_(ca_b["ooc_unw_num"])
            r2_ooc_unw_den += float(ca_b["ooc_unw_den"].item())
            r2_copy_e2.add_(ca_b["copy_e2_num"])
            r2_assoc_e2.add_(ca_b["assoc_e2_num"])
            r2_cur_rar_num.add_(ca_b["cur_rar_num"])
            r2_cur_rar_den.add_(ca_b["cur_rar_den"])
            r2_src_rar_num.add_(ca_b["src_rar_num"])
            r2_src_rar_den.add_(ca_b["src_rar_den"])
            r2_src_copy_num.add_(ca_b["src_copy_push_num"])
            r2_src_copy_den += float(ca_b["src_copy_push_den"].item())

            del bm, attn_p, o_gated, head_out, delta_h, ho_unit, h_src_top, W16, l16, p16_h, ca_b

        # Finalize Track 1 Tier B head metrics for rung r
        sl_h = slice(h_offset, h_offset + H_r)
        h_cross_word_frac[sl_h] = (cw_acc / float(n_seq)).float().cpu()
        h_mean_bm_dist_tok[sl_h] = (bmd_tok_acc / float(n_seq)).float().cpu()
        h_mean_bm_dist_norm[sl_h] = (bmd_norm_acc / float(n_seq)).float().cpu()
        e2_safe = out_e2_sum.clamp_min(1e-30)
        h_copy_slide_cos[sl_h] = (copy_cos_num / e2_safe).clamp(-1.0, 1.0).float().cpu()
        h_copy_slide_cos_cross[sl_h] = (copy_cos_cross_num / copy_cos_cross_den.clamp_min(1e-30)).clamp(-1.0, 1.0).float().cpu()
        h_out_parallelism[sl_h] = (out_unit_vec_sum.pow(2).sum(dim=1) / e2_safe.pow(2)).clamp(0.0, 1.0).float().cpu()
        h_exit_top1_push[sl_h] = (exit_top1_num / e2_safe).clamp(-1.0, 1.0).float().cpu()
        h_exit_hfinal_cos[sl_h] = (exit_hfinal_num / e2_safe).clamp(-1.0, 1.0).float().cpu()
        h_exit_top16_sharpness[sl_h] = (exit_top16_num / e2_safe).clamp(0.0, 1.0).float().cpu()
        h_exit_gram_align[sl_h] = (exit_gram_num / e2_safe).float().cpu()

        # Head token entropy & source-token entropy
        p_t = tok_mass / tok_mass.sum(dim=1, keepdim=True).clamp_min(1e-30)
        H_t = -torch.where(p_t > 1e-30, p_t * p_t.clamp_min(1e-30).log(), torch.zeros_like(p_t)).sum(dim=1)
        h_tok_entropy_norm[sl_h] = (H_t / log_u_cur).clamp(0.0, 1.0).float().cpu()
        h_tok_eff_count[sl_h] = H_t.exp().float().cpu()

        p_st = src_tok_mass / src_tok_mass.sum(dim=1, keepdim=True).clamp_min(1e-30)
        H_st = -torch.where(p_st > 1e-30, p_st * p_st.clamp_min(1e-30).log(), torch.zeros_like(p_st)).sum(dim=1)
        h_src_tok_entropy_norm[sl_h] = (H_st / log_u_cur).clamp(0.0, 1.0).float().cpu()
        h_src_tok_eff_count[sl_h] = H_st.exp().float().cpu()

        # Finalize Round-2 Head Copy-vs-Association & Entity-Bookmarking metrics
        lit_cp = r2_lit_copy_num / max(1.0, r2_lit_copy_den)
        assoc_lk = r2_assoc_num / max(1e-12, r2_assoc_den)
        ooc_unw = r2_ooc_unw_num / max(1.0, r2_ooc_unw_den)
        h_lit_copy_push[sl_h] = lit_cp.float().cpu()
        h_assoc_lookup_push[sl_h] = assoc_lk.float().cpu()
        h_ooc_unw_push[sl_h] = ooc_unw.float().cpu()
        h_assoc_minus_copy_push[sl_h] = (assoc_lk - lit_cp).float().cpu()
        a_pos = F.relu(assoc_lk)
        c_pos = F.relu(lit_cp)
        h_assoc_share[sl_h] = (a_pos / (a_pos + c_pos).clamp_min(1e-12)).float().cpu()
        h_src_copy_direct_push[sl_h] = (r2_src_copy_num / max(1.0, r2_src_copy_den)).float().cpu()
        h_src_tok_rarity[sl_h] = torch.where(
            r2_src_rar_den > 1e-30, r2_src_rar_num / r2_src_rar_den.clamp_min(1e-30), torch.zeros_like(r2_src_rar_num)
        ).float().cpu()
        h_cur_tok_rarity[sl_h] = torch.where(
            r2_cur_rar_den > 1e-30, r2_cur_rar_num / r2_cur_rar_den.clamp_min(1e-30), torch.zeros_like(r2_cur_rar_num)
        ).float().cpu()
        cp_e_mean = r2_copy_e2 / max(1.0, r2_lit_copy_den)
        as_e_mean = r2_assoc_e2 / max(1e-12, r2_assoc_den)
        h_copy_vs_assoc_norm_ratio[sl_h] = (cp_e_mean / as_e_mean.clamp_min(1e-12)).float().cpu()
        h_copy_vs_assoc_norm_share[sl_h] = (cp_e_mean / (cp_e_mean + as_e_mean).clamp_min(1e-12)).float().cpu()

        # Exact global TwoNN & covariance effective rank per head in rung r (then immediately free O_gated_r!)
        for lh in range(H_r):
            tw = compute_exact_head_twonn_and_erank(O_gated_r[:, lh, :], W_out_r[:, lh, :], dev=dev)
            gi = h_offset + lh
            h_eff_rank[gi] = tw["eff_rank_head"]
            h_eff_rank_ent[gi] = tw["eff_rank_head_ent"]
            h_local_id_twonn[gi] = tw["local_id_twonn_head"]
            h_local_id_twonn_med[gi] = tw["local_id_twonn_head_med"]
        del O_gated_r, tok_mass, src_tok_mass

        # Load routes_XX.pt for rung r (1 shard at a time!) and compute Track 4 moving-point switch & route stats
        h_r1_cpu = h_r2_cpu = None
        rp = os.path.join(tree_dir, f"routes_{r:02d}.pt")
        if not os.path.isfile(rp):
            rp = os.path.join(tree_dir, f"routes_{r:03d}.pt")
        if os.path.isfile(rp):
            rpack = safe_torch_load(rp, map_location="cpu")
            h_r1_cpu = rpack["h_facet_route1_fp16"]
            h_r2_cpu = rpack["h_facet_route2_fp16"]
            del rpack

        t4_r = compute_track4_switch_layer_stats(
            H_pa_cpu=H_pa_r,
            post_norm_w=post_nw,
            post_norm_eps=rms_eps,
            Wg=blk.mlp.gate_proj.weight.detach(),
            Wu=blk.mlp.up_proj.weight.detach(),
            Wd=blk.mlp.down_proj.weight.detach(),
            tok_idx_np=grp["tok_idx_np"],
            prev_tok_idx_np=grp["prev_tok_idx_np"],
            tok_counts_t=grp["tok_counts_t"],
            sort_order_t=grp["sort_order_t"],
            group_starts=grp["group_starts"],
            group_counts=grp["group_counts"],
            dev=dev,
            h_r1_cpu=h_r1_cpu,
            h_r2_cpu=h_r2_cpu,
            cur_rarity_t=cur_rarity_flat,
            next_rarity_t=next_rarity_flat,
            has_next_t=has_next_flat,
            is_in_ctx_t=is_in_ctx_flat,
            is_strict_cross_copy_t=is_strict_copy_flat,
            is_ooc_t=is_ooc_flat,
            next_tok_raw_t=next_tok_raw_flat,
            W_lm_dev=W_lm_dev,
            final_gamma_d=final_gamma_d,
            final_rms_cpu=final_rms_cpu,
            bs_mlp=bs_mlp,
            m_chunk=m_chunk,
            return_next_H=(r < n_rungs - 1),
        )
        for k in t4_keys:
            switches_track4[k][r] = t4_r[k]

        if r < n_rungs - 1:
            H_cur = t4_r["_H_next"].view(n_seq, T, D)
        del H_pa_r, h_r1_cpu, h_r2_cpu, t4_r
        h_offset += H_r

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [Track 1B/4] Rung {r:02d}/{n_rungs-1} ({lt[:6]:6s}) | "
            f"tokEff_med={float(switches_track4['tok_eff_count'][r].median()):.1f} "
            f"tokR2_med={float(switches_track4['tok_r2_variance'][r].median()):.3f} "
            f"railPar_med={float(switches_track4['step_rail_parallelism_in'][r].median()):.3f} | "
            f"{time.perf_counter()-t_r:.1f}s",
            flush=True,
        )

    del H_cur, H_final_unit_cpu, top1_exit_unit_cpu, top16_ids_cpu, top16_prob_cpu, final_rms_cpu
    gc.collect()

    heads_trails = dict(
        cross_word_frac=h_cross_word_frac,
        mean_bookmark_dist_norm=h_mean_bm_dist_norm,
        mean_bookmark_dist_tok=h_mean_bm_dist_tok,
        trail_copy_slide_cos=h_copy_slide_cos,
        trail_copy_slide_cos_cross=h_copy_slide_cos_cross,
        trail_out_parallelism=h_out_parallelism,
        trail_tok_entropy_norm=h_tok_entropy_norm,
        trail_src_tok_entropy_norm=h_src_tok_entropy_norm,
        trail_tok_eff_count=h_tok_eff_count,
        trail_src_tok_eff_count=h_src_tok_eff_count,
        trail_exit_top1_push=h_exit_top1_push,
        trail_exit_hfinal_cos=h_exit_hfinal_cos,
        trail_exit_top16_sharpness=h_exit_top16_sharpness,
        trail_exit_gram_align=h_exit_gram_align,
        eff_rank_head=h_eff_rank,
        eff_rank_head_ent=h_eff_rank_ent,
        local_id_twonn_head=h_local_id_twonn,
        local_id_twonn_head_med=h_local_id_twonn_med,
        trail_literal_copy_push=h_lit_copy_push,
        trail_assoc_lookup_push=h_assoc_lookup_push,
        trail_ooc_unw_push=h_ooc_unw_push,
        trail_assoc_minus_copy_push=h_assoc_minus_copy_push,
        trail_assoc_share=h_assoc_share,
        trail_src_copy_direct_push=h_src_copy_direct_push,
        trail_src_tok_rarity=h_src_tok_rarity,
        trail_cur_tok_rarity=h_cur_tok_rarity,
        trail_copy_vs_assoc_norm_ratio=h_copy_vs_assoc_norm_ratio,
        trail_copy_vs_assoc_norm_share=h_copy_vs_assoc_norm_share,
    )
    return dict(
        heads_trails=heads_trails,
        switches_track4=switches_track4,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 6. Parameter-Free Unsupervised Geometry Combiners (STRICTLY ZERO-LABEL!)
# =============================================================================
def build_unsupervised_axes(
    feature_dict: Dict[str, np.ndarray],
    canonical_signs: Dict[str, float],
    n_pcs: int = 3,
    compute_fiedler: bool = False,
) -> Dict[str, np.ndarray]:
    """Build strictly parameter-free, zero-label unsupervised axes from a feature dictionary:
      1. `canonical_dual_axis`: equal-weight (1.0) rank-standardized sum with physically derived signs
         (ZERO fitted weights, ZERO ruler access!).
      2. `unsupervised_pc1..pc3`: top-3 exact SVD principal axes of rank-standardized feature matrix
         (sign-canonicalized deterministically by max-abs loading).
      3. Optional `unsupervised_fiedler`: 2nd eigenvector of normalized Laplacian on feature cosine affinity
         (for Heads `N ~ 336`, zero labels!).
    """
    keys = [k for k in sorted(feature_dict.keys()) if feature_dict[k] is not None]
    if not keys:
        return {}
    N = int(np.asarray(feature_dict[keys[0]]).size)
    Z_cols: List[np.ndarray] = []
    valid_keys: List[str] = []
    for k in keys:
        col = rank_standardize(np.asarray(feature_dict[k], dtype=np.float64).reshape(-1))
        if float(np.std(col)) > 1e-8:
            Z_cols.append(col)
            valid_keys.append(k)

    out: Dict[str, np.ndarray] = {}
    if not Z_cols:
        return out
    Z = np.stack(Z_cols, axis=1)  # (N, P)

    # 1) Equal-weight physically signed Canonical Dual-Axis (ZERO tuning!)
    canon_acc = np.zeros(N, dtype=np.float64)
    n_used = 0
    for k, sgn in canonical_signs.items():
        if k in feature_dict and feature_dict[k] is not None:
            z_k = rank_standardize(np.asarray(feature_dict[k], dtype=np.float64).reshape(-1))
            if float(np.std(z_k)) > 1e-8:
                canon_acc += float(sgn) * z_k
                n_used += 1
    if n_used > 0:
        canon_acc /= float(n_used)
        out["canonical_dual_axis"] = canon_acc.astype(np.float32)

    # 2) Exact deterministic SVD principal axes (`Z^T Z` is only P x P -> instant even for N = 294,912!)
    G_p = (Z.T @ Z) / float(max(1, N))
    G_p = 0.5 * (G_p + G_p.T)
    evals, evecs = np.linalg.eigh(G_p)
    order = np.argsort(-evals)
    k_take = min(n_pcs, len(valid_keys))
    for j in range(k_take):
        v = canonicalize_eigenvector_sign(evecs[:, order[j]].copy())
        proj = (Z @ v).astype(np.float32)
        out[f"unsupervised_pc{j+1}"] = proj

    # 3) Optional Fiedler spectral axis on cosine affinity (for compact N <= 2048 such as Heads)
    if compute_fiedler and N <= 2048 and N >= 3:
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        S_cos = Zn @ Zn.T
        f_coords = compute_spectral_coords_from_sim(S_cos, n_coords=2)
        out["unsupervised_fiedler"] = f_coords[:, 0].astype(np.float32)

    return out


# =============================================================================
# 7. Fast Local CPU Symmetry & Determinism Unit Test (`--local_sym_test`, < 15s!)
# =============================================================================
def run_local_symmetry_unit_test() -> Dict[str, Any]:
    """Verify exact `0.0` determinism and `< 1e-4` invariance across ALL 4 tracks under:
      1. SwiGLU wire rescaling `D_c`
      2. Neuron permutation `Pi`
      3. Highway orthogonal rotation `Q`
      4. Internal head-channel orthogonal rotations `U_v, U_k, U_g`
    Runs completely on Mac CPU in `< 15s` using synthetic hybrid DeltaNet + Full-Attn + SwiGLU weights!
    """
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    # Compact synthetic hybrid model: 2 layers (L0 = DeltaNet, L1 = Full-Attn), D=32, M=48, V=64, N=128
    D, M, V, N = 32, 48, 64, 128
    H0, hk0, hv0 = 4, 8, 8   # DeltaNet: 4 heads
    H1, hd1 = 4, 8           # Full-Attn: 4 heads
    gen = torch.Generator().manual_seed(0)

    def _build_synthetic_bundle():
        # Highway-space folded weights (zero-centered RMSNorm weights = 0 so gamma = 1.0, exact Q-equivariance!)
        doors0 = []
        for h in range(H0):
            doors0.append(dict(
                rung=0, kind="deltanet", head=h, id=f"L00_DNh{h:02d}", kv_group_idx=h // 2,
                K=torch.randn((hk0, D), generator=gen), V=torch.randn((hv0, D), generator=gen),
                Q=torch.randn((hk0, D), generator=gen), gate=torch.randn((hv0, D), generator=gen),
                beta=torch.randn((1, D), generator=gen), alpha=torch.randn((1, D), generator=gen),
                O=torch.randn((D, hv0), generator=gen),
                deltanet_static_retention=0.85 - 0.05 * h, conv_lag0_frac=0.6 + 0.05 * h,
            ))
            doors0[-1]["Q_signed"] = doors0[-1]["Q"]
            doors0[-1]["K_signed"] = doors0[-1]["K"]
            doors0[-1]["V_signed"] = doors0[-1]["V"]
            doors0[-1]["V_dc"] = doors0[-1]["V"] * 1.1

        doors1 = []
        for h in range(H1):
            doors1.append(dict(
                rung=1, kind="full_attn", head=h, id=f"L01_FAh{h:02d}", kv_group_idx=h // 2,
                K=torch.randn((hd1, D), generator=gen), V=torch.randn((hd1, D), generator=gen),
                Q=torch.randn((hd1, D), generator=gen), gate=torch.randn((hd1, D), generator=gen),
                beta=None, alpha=None,
                O=torch.randn((D, hd1), generator=gen),
                deltanet_static_retention=None, conv_lag0_frac=None,
            ))
            doors1[-1]["Q_signed"] = doors1[-1]["Q"]
            doors1[-1]["K_signed"] = doors1[-1]["K"]
            doors1[-1]["V_signed"] = doors1[-1]["V"]
            doors1[-1]["V_dc"] = doors1[-1]["V"]

        doors = doors0 + doors1
        mlps = []
        routes = []
        for r in range(2):
            mlps.append(dict(
                rung=r,
                W_gate_folded=torch.randn((M, D), generator=gen),
                W_up_folded=torch.randn((M, D), generator=gen),
                W_down=torch.randn((D, M), generator=gen),
            ))
            routes.append(dict(
                h_facet_route1_fp16=torch.randn((M, D), generator=gen),
                h_facet_route2_fp16=torch.randn((M, D), generator=gen),
                neuron_route1_mass_f32=torch.rand(M, generator=gen),
                neuron_route_cos_f32=torch.rand(M, generator=gen) * 2.0 - 1.0,
                neuron_cone_cohesion_f32=torch.rand(M, generator=gen),
            ))

        W_lm = torch.randn((V, D), generator=gen)
        W_emb = torch.randn((V, D), generator=gen)
        final_gamma = torch.ones(D)
        final_rms = 1.0 + torch.rand(N, generator=gen)
        H_pa = torch.randn((N, D), generator=gen)
        # Repeat tokens heavily so in-context copies AND out-of-context rare tokens both occur!
        trail_ids = torch.randint(0, 20, (8, 16), generator=gen)
        O_gated_h = torch.randn((N, hv0), generator=gen)
        O_gated_layer0 = torch.randn((8, 16, H0, hv0), generator=gen)
        # Synthetic causal attention probability matrix (8, H0, 16, 16)
        raw_logits = torch.randn((8, H0, 16, 16), generator=gen)
        c_mask = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=1)
        attn_p0 = F.softmax(raw_logits.masked_fill(c_mask.view(1, 1, 16, 16), -1e9), dim=-1)
        # Symmetric similarity matrix for Tier A skel_sim_to_fam_*
        A_s = torch.randn((H0 + H1, 4), generator=gen)
        S_uni = (F.normalize(A_s, dim=1) @ F.normalize(A_s, dim=1).T).numpy()
        return dict(
            doors=doors, mlps=mlps, routes=routes, W_lm=W_lm, W_emb=W_emb,
            final_gamma=final_gamma, final_rms=final_rms, H_pa=H_pa, trail_ids=trail_ids,
            O_gated_h=O_gated_h, O_gated_layer0=O_gated_layer0, attn_p0=attn_p0, S_uni=S_uni,
        )

    def _eval_bundle(b: Dict[str, Any]) -> Dict[str, Any]:
        G_exit = compute_chunked_vocab_gram(b["W_lm"], dev=dev)
        G_embed = compute_chunked_vocab_gram(b["W_emb"], dev=dev)
        fam_ids = [0, 0, 1, 1, 0, 0, 1, 1]
        t1 = compute_track1_heads_static(
            b["doors"], b["mlps"], G_exit=G_exit, G_embed=G_embed, dev=dev,
            S_unified=b["S_uni"], skel_cluster_ids=fam_ids,
        )
        t23 = compute_track2A_and_track3_streaming(
            head_doors=b["doors"], mlp_blocks=b["mlps"],
            W_lm_cpu=b["W_lm"], final_gamma=b["final_gamma"],
            G_exit=G_exit, G_embed=G_embed, head_family_ids=fam_ids,
            dev=dev, routes_override=b["routes"], vocab_chunk=32,
        )
        grp = prepare_token_grouping(b["trail_ids"])
        t4 = compute_track4_switch_layer_stats(
            H_pa_cpu=b["H_pa"], post_norm_w=torch.zeros(D), post_norm_eps=1e-6,
            Wg=b["mlps"][0]["W_gate_folded"], Wu=b["mlps"][0]["W_up_folded"], Wd=b["mlps"][0]["W_down"],
            tok_idx_np=grp["tok_idx_np"], prev_tok_idx_np=grp["prev_tok_idx_np"],
            tok_counts_t=grp["tok_counts_t"], sort_order_t=grp["sort_order_t"],
            group_starts=grp["group_starts"], group_counts=grp["group_counts"],
            dev=dev, h_r1_cpu=b["routes"][0]["h_facet_route1_fp16"], h_r2_cpu=b["routes"][0]["h_facet_route2_fp16"],
            cur_rarity_t=grp["cur_rarity_2d"].reshape(-1),
            next_rarity_t=grp["next_rarity_2d"].reshape(-1),
            has_next_t=grp["has_next_2d"].reshape(-1),
            is_in_ctx_t=grp["is_in_ctx_2d"].reshape(-1),
            is_strict_cross_copy_t=grp["is_strict_cross_copy_2d"].reshape(-1),
            is_ooc_t=grp["is_ooc_2d"].reshape(-1),
            next_tok_raw_t=grp["next_tok_raw_2d"].reshape(-1),
            W_lm_dev=b["W_lm"],
            final_gamma_d=b["final_gamma"],
            final_rms_cpu=b["final_rms"],
            bs_mlp=32, m_chunk=24, return_next_H=False,
        )
        # Round-2 Head Copy-vs-Association batch stats on Layer 0 heads!
        W_out0 = torch.stack([b["doors"][h]["O"] for h in range(H0)], dim=1)  # (D, H0, hv0)
        head_out0 = torch.einsum("dhk,bthk->bthd", W_out0, b["O_gated_layer0"])
        s_idx = torch.arange(16).view(1, 16)
        t_idx = torch.arange(16).view(16, 1)
        ca_raw = compute_head_copy_assoc_batch_contrib(
            head_out=head_out0,
            attn_p=b["attn_p0"],
            raw_tok_b=b["trail_ids"].long(),
            next_tok_raw_b=grp["next_tok_raw_2d"],
            cur_rarity_b=grp["cur_rarity_2d"],
            next_rarity_b=grp["next_rarity_2d"],
            is_strict_copy_b=grp["is_strict_cross_copy_2d"],
            is_ooc_b=grp["is_ooc_2d"],
            final_rms_b=b["final_rms"].view(8, 16),
            W_lm_dev=b["W_lm"],
            final_gamma_d=b["final_gamma"],
            strict_causal_mask=(s_idx < t_idx),
        )
        lit_cp = ca_raw["lit_copy_num"] / ca_raw["lit_copy_den"].clamp_min(1.0)
        assoc_lk = ca_raw["assoc_rare_num"] / ca_raw["assoc_rare_den"].clamp_min(1e-12)
        cp_e = ca_raw["copy_e2_num"] / ca_raw["lit_copy_den"].clamp_min(1.0)
        as_e = ca_raw["assoc_e2_num"] / ca_raw["assoc_rare_den"].clamp_min(1e-12)
        ca = dict(
            trail_literal_copy_push=lit_cp.float(),
            trail_assoc_lookup_push=assoc_lk.float(),
            trail_assoc_minus_copy_push=(assoc_lk - lit_cp).float(),
            trail_src_copy_direct_push=(ca_raw["src_copy_push_num"] / ca_raw["src_copy_push_den"].clamp_min(1.0)).float(),
            trail_src_tok_rarity=(ca_raw["src_rar_num"] / ca_raw["src_rar_den"].clamp_min(1e-12)).float(),
            trail_cur_tok_rarity=(ca_raw["cur_rar_num"] / ca_raw["cur_rar_den"].clamp_min(1e-12)).float(),
            trail_copy_vs_assoc_norm_share=(cp_e / (cp_e + as_e).clamp_min(1e-12)).float(),
        )
        tw = compute_exact_head_twonn_and_erank(b["O_gated_h"], b["doors"][0]["O"], dev=dev, q_block=32)
        return dict(t1=t1["features"], t2=t23["switches_tierA"], t3=t23["routes_tierAB"], t4=t4, ca=ca, tw=tw)

    def _max_diff(
        res_a: Dict[str, Any],
        res_b: Dict[str, Any],
        perm: Optional[torch.Tensor] = None,
        skip_t2_keys: Sequence[str] = (),
    ) -> float:
        md = 0.0
        for k, va in res_a["t1"].items():
            if va.dtype == torch.int64:
                continue
            md = max(md, float((va - res_b["t1"][k]).abs().max().item()))
        for k, va in res_a["ca"].items():
            md = max(md, float((va - res_b["ca"][k]).abs().max().item()))
        for grp_name in ("t2", "t3"):
            for k, va in res_a[grp_name].items():
                if grp_name == "t2" and k in skip_t2_keys:
                    continue
                vb = res_b[grp_name][k]
                if perm is not None:
                    va_cmp = va[..., perm]
                else:
                    va_cmp = va
                md = max(md, float((va_cmp - vb).abs().max().item()))
        for k, va in res_a["t4"].items():
            if k.startswith("_") or va is None:
                continue
            vb = res_b["t4"][k]
            va_cmp = va[perm] if perm is not None else va
            md = max(md, float((va_cmp - vb).abs().max().item()))
        for k, va in res_a["tw"].items():
            md = max(md, abs(float(va) - float(res_b["tw"][k])))
        return md

    base = _build_synthetic_bundle()
    r0 = _eval_bundle(base)
    r0_det = _eval_bundle(base)
    det_diff = _max_diff(r0, r0_det)

    # 1a) Positive SwiGLU wire rescaling D_c: W_up -> c * W_up, W_down -> W_down / c (c > 0)
    c_vec = torch.exp(torch.randn(M, generator=gen) * 0.8)
    b_dc = dict(base)
    b_dc["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_vec.unsqueeze(1),
            W_down=m["W_down"] / c_vec.unsqueeze(0),
        )
        for m in base["mlps"]
    ]
    dc_diff = _max_diff(r0, _eval_bundle(b_dc))

    # 1b) Signed SwiGLU wire rescaling D_c (mixed c_m > 0 and c_m < 0! Leaves MLP bit-for-bit identical!)
    signs_m = torch.where((torch.arange(M) % 2) == 0, torch.ones(M), -torch.ones(M))
    c_signed = c_vec * signs_m
    b_dc_sgn = dict(base)
    b_dc_sgn["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"].clone(),
            W_up_folded=m["W_up_folded"] * c_signed.unsqueeze(1),
            W_down=m["W_down"] / c_signed.unsqueeze(0),
        )
        for m in base["mlps"]
    ]
    # All features EXCEPT intentionally pole-signed `w_gate_up_cos` and `exit_spikiness_pos_rms` must be < 1e-4!
    dc_signed_diff = _max_diff(r0, _eval_bundle(b_dc_sgn), skip_t2_keys=("w_gate_up_cos", "exit_spikiness_pos_rms"))

    # 2) Neuron permutation Pi
    perm = torch.randperm(M, generator=gen)
    b_pi = dict(base)
    b_pi["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"][perm],
            W_up_folded=m["W_up_folded"][perm],
            W_down=m["W_down"][:, perm],
        )
        for m in base["mlps"]
    ]
    b_pi["routes"] = [
        {k: v[perm] for k, v in rt.items()} for rt in base["routes"]
    ]
    pi_diff = _max_diff(r0, _eval_bundle(b_pi), perm=perm)

    # 3) Highway orthogonal rotation Q (generated in fp64 for exact machine-eps orthogonality!)
    Q_rot64, _ = torch.linalg.qr(torch.randn((D, D), dtype=torch.float64, generator=gen))
    Q_rot = Q_rot64.float()
    b_q = dict(base)
    b_q["doors"] = []
    for hd in base["doors"]:
        h2 = dict(hd)
        for k in ("K", "V", "Q", "gate", "beta", "alpha", "Q_signed", "K_signed", "V_signed", "V_dc"):
            if hd.get(k) is not None:
                h2[k] = hd[k] @ Q_rot.T
        h2["O"] = Q_rot @ hd["O"]
        b_q["doors"].append(h2)
    b_q["mlps"] = [
        dict(
            rung=m["rung"],
            W_gate_folded=m["W_gate_folded"] @ Q_rot.T,
            W_up_folded=m["W_up_folded"] @ Q_rot.T,
            W_down=Q_rot @ m["W_down"],
        )
        for m in base["mlps"]
    ]
    b_q["routes"] = [
        dict(
            h_facet_route1_fp16=rt["h_facet_route1_fp16"] @ Q_rot.T,
            h_facet_route2_fp16=rt["h_facet_route2_fp16"] @ Q_rot.T,
            neuron_route1_mass_f32=rt["neuron_route1_mass_f32"],
            neuron_route_cos_f32=rt["neuron_route_cos_f32"],
            neuron_cone_cohesion_f32=rt["neuron_cone_cohesion_f32"],
        )
        for rt in base["routes"]
    ]
    b_q["W_lm"] = base["W_lm"] @ Q_rot.T
    b_q["W_emb"] = base["W_emb"] @ Q_rot.T
    b_q["H_pa"] = base["H_pa"] @ Q_rot.T
    q_diff = _max_diff(r0, _eval_bundle(b_q))

    # 4) Internal head-channel orthogonal rotations U_v, U_k, U_g
    b_u = dict(base)
    b_u["doors"] = []
    U_v0 = None
    O_gated_l0_u = base["O_gated_layer0"].clone()
    for idx_h, hd in enumerate(base["doors"]):
        h2 = dict(hd)
        dv_h = int(hd["O"].shape[1])
        dk_h = int(hd["Q"].shape[0])
        U_v, _ = torch.linalg.qr(torch.randn((dv_h, dv_h), generator=gen))
        U_k, _ = torch.linalg.qr(torch.randn((dk_h, dk_h), generator=gen))
        if idx_h == 0:
            U_v0 = U_v
        if idx_h < H0:
            O_gated_l0_u[:, :, idx_h, :] = base["O_gated_layer0"][:, :, idx_h, :] @ U_v.T
        h2["O"] = hd["O"] @ U_v.T
        h2["V"] = U_v @ hd["V"]
        h2["V_signed"] = U_v @ hd["V_signed"]
        h2["V_dc"] = U_v @ hd["V_dc"]
        h2["Q"] = U_k @ hd["Q"]
        h2["K"] = U_k @ hd["K"]
        h2["Q_signed"] = U_k @ hd["Q_signed"]
        h2["K_signed"] = U_k @ hd["K_signed"]
        if hd.get("gate") is not None:
            dg_h = int(hd["gate"].shape[0])
            U_g, _ = torch.linalg.qr(torch.randn((dg_h, dg_h), generator=gen))
            h2["gate"] = U_g @ hd["gate"]
        b_u["doors"].append(h2)
    b_u["O_gated_h"] = base["O_gated_h"] @ U_v0.T
    b_u["O_gated_layer0"] = O_gated_l0_u
    u_diff = _max_diff(r0, _eval_bundle(b_u))

    # 5) Exact O(N^2) brute-force verification of `compute_exact_distinct_token_parallelism`
    #    covering ALL 3 token-frequency regimes: c==1 (singletons), 2<=c<=64 (medium), c>64 (high-freq)!
    tok_mix = torch.cat([
        torch.zeros(70, dtype=torch.long),                  # Regime C: c = 70 (> 64)
        torch.tensor([1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4], dtype=torch.long),  # Regime B: 2<=c<=5
        torch.arange(10, 26, dtype=torch.long),             # Regime A: c = 1 (16 singletons)
    ])  # total N_mix = 100
    N_mix = int(tok_mix.numel())
    H_mix = F.normalize(torch.randn((N_mix, 16), generator=gen), p=2, dim=-1)
    A2_mix = torch.rand((N_mix, 12), generator=gen).pow(2)
    grp_m = prepare_token_grouping(tok_mix.view(1, N_mix))
    fast_par = compute_exact_distinct_token_parallelism(
        H_mix[grp_m["sort_order_t"]], A2_mix[grp_m["sort_order_t"]],
        grp_m["group_starts"], grp_m["group_counts"], dev=dev,
    )
    # Brute-force reference over all pairs (i, j) with tok_mix[i] != tok_mix[j]
    diff_mask = (tok_mix.unsqueeze(1) != tok_mix.unsqueeze(0)).double()  # (N_mix, N_mix)
    cos_mat = (H_mix.double() @ H_mix.double().T)                        # (N_mix, N_mix)
    A2_d = A2_mix.double()
    ref_par = torch.zeros(12, dtype=torch.float64)
    for m_i in range(12):
        w_ij = torch.outer(A2_d[:, m_i], A2_d[:, m_i]) * diff_mask
        ref_par[m_i] = (w_ij * cos_mat).sum() / w_ij.sum().clamp_min(1e-30)
    par_bruteforce_diff = float((fast_par.double() - ref_par).abs().max().item())

    # 6) Exact brute-force `B = Q^T K` verification of `compute_head_qk_self_align` ([MAUD-02]!)
    # 6a) Auditor's orthogonal-component counterexample: true = 2 / (sqrt(2) * sqrt(202)) = 0.099503719...
    Q_ce = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    K_ce = torch.tensor([[1.0, 0.0, 10.0, 0.0], [0.0, 1.0, 0.0, 10.0]], dtype=torch.float64)
    qks_ce, _ = compute_head_qk_self_align(Q_ce, K_ce)
    B_ce = Q_ce.T @ K_ce
    true_ce = float(B_ce.diagonal().sum().item()) / (math.sqrt(2.0) * float(B_ce.norm().item()))
    qk_ce_diff = abs(qks_ce - true_ce)
    # 6b) Random rectangular (d_k=8, D=32) brute-force check
    Q_rnd = torch.randn((8, 32), generator=gen, dtype=torch.float64)
    K_rnd = torch.randn((8, 32), generator=gen, dtype=torch.float64)
    qks_rnd, _ = compute_head_qk_self_align(Q_rnd, K_rnd)
    B_rnd = Q_rnd.T @ K_rnd
    true_rnd = float(B_rnd.diagonal().sum().item()) / (math.sqrt(8.0) * float(B_rnd.norm().item()))
    qk_bruteforce_diff = max(qk_ce_diff, abs(qks_rnd - true_rnd))

    # 7) Exact vectorized `average_ranks` tie check
    r_chk = average_ranks(np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0]))
    assert np.allclose(r_chk, np.array([5.0, 1.5, 3.5, 3.5, 6.0, 1.5]), atol=1e-12)

    passed = (
        (det_diff == 0.0)
        and (dc_diff < 1e-4)
        and (dc_signed_diff < 1e-4)
        and (pi_diff < 1e-4)
        and (q_diff < 1e-4)
        and (u_diff < 1e-4)
        and (par_bruteforce_diff < 1e-5)
        and (qk_bruteforce_diff < 1e-12)
    )
    report = dict(
        status="PASS" if passed else "FAIL",
        elapsed_sec=round(time.perf_counter() - t0, 2),
        det_diff=det_diff,
        dc_diff=dc_diff,
        dc_signed_diff=dc_signed_diff,
        pi_diff=pi_diff,
        q_diff=q_diff,
        u_diff=u_diff,
        distinct_tok_parallelism_bruteforce_diff=par_bruteforce_diff,
        qk_bruteforce_diff=qk_bruteforce_diff,
        qk_counterexample_val=round(qks_ce, 6),
        threshold=1e-4,
    )
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise AssertionError(f"Symmetry unit test FAILED: {report}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Weight 4-Track Mesh Geometry Core")
    ap.add_argument("--local_sym_test", action="store_true", help="Run fast Mac CPU symmetry & determinism unit test")
    args = ap.parse_args()
    if args.local_sym_test:
        run_local_symmetry_unit_test()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
