#!/usr/bin/env python3
"""Pure-CPU Geometric Theory Falsification Suite (`cpu_falsify_theory.py`).

Tests 5 concrete, falsifiable hypotheses about the Qwen-35B parent and working
6B / 3B cores using ONLY existing cached artifacts on disk (zero GPU, <60s):

  T1. Squeezed Orange Dissection (3B & 6B kept vs. dropped across 5.24M neurons)
      - Are 3B/6B selecting reasoning-specific "juice" over trivia "peel", or
        mostly high-frequency generalist neurons while trivia dies in the rare tail?
  T2. Tilted Frame & Sharp-Cliff Detector (Global rotation vs. Local manifold vs. Power law)
      - Zero arbitrary "50% energy" slicing: spectral gap ratios, log-log power-law R^2,
        threshold-free effective rank, TwoNN intrinsic dimension, and local k-NN PCA.
  T3. 1D Push vs. 3D Rotation Split
      - Is 0.15 a natural valley or an arbitrary cut? Do 1D neurons actually drive
        cloud entry (`r_only_hat`/`p_R_1D`) while 3D neurons rotate inside `U_R_3D`,
        or are 1D neurons mostly gain/erasure control?
  T4. Reasoning Cloud Classifier: Address vs. Contents
      - Why did 0.999-AUROC cloud projection loop? Compare how much of the actual
        mind-changing reasoning steps (`dF_parent`) survive inside `U_R_3D`, `U_CPU_only`,
        `U_env`, and `U_Trivia_only`, plus principal angles between clouds.
  T5. Exact 4-Way Dissection of What's Missing in Working 6B Cores (`y_35B - y_6B`)
      - Pure-CPU bit-exact forward pass on `arm5_base_6p03B` and `obs_6b_v8_reanchored`
        across 8 layers (`L00..L39`) on held-out vault tokens, splitting MSE into:
        (1) radial/scale error, (2) global low-rank rotated correction `B A x`,
        (3) per-expert systematic bias, (4) irreducible nonlinear per-token residual.

Usage:
  python cpu_falsify_theory.py --self-test
  python cpu_falsify_theory.py --run
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from .hyper_vault import unpack_int8_g64_np

NT_FAST = DECOMP_DIR / "out/neuron_tree/nt_fast"
OUT_DIR = HYPERLAB_OUT / "cpu_falsify_theory"
VAULT_DIR = VAULT_ROOT / "vault_69babafcc456"
CKPT_ROOT = HYPERLAB_OUT / "ckpts"


# =============================================================================
# 0. Pure-CPU Safetensors Reader & Bit-Exact MLX Affine Dequantizer (Zero MLX)
# =============================================================================

def read_safetensors_cpu(path: Path) -> Dict[str, np.ndarray]:
    """Read a `.safetensors` file on pure CPU, converting BF16 -> float32 natively."""
    out: Dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "U32":
                arr = np.frombuffer(raw, dtype=np.uint32).reshape(shape).copy()
            elif dtype == "I32":
                arr = np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
            elif dtype == "BOOL":
                arr = np.frombuffer(raw, dtype=np.bool_).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
            out[name] = arr
    return out


def dequantize_mlx_affine_np(
    w_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int,
) -> np.ndarray:
    """Bit-exact pure-CPU MLX affine dequantizer for `bits in {3, 4, 6, 8}`.

    MLX packs quantized integers LSB-first into little-endian uint32 words along
    the last axis (`K = w_u32.shape[-1] * 32 // bits`), then applies:
        W = q * scales[..., g] + biases[..., g]
    """
    prefix = w_u32.shape[:-1]
    n_u32 = int(w_u32.shape[-1])
    k_dim = (n_u32 * 32) // int(bits)
    w_flat = np.ascontiguousarray(w_u32.reshape(-1, n_u32), dtype=np.uint32)
    n_rows = w_flat.shape[0]

    if bits == 8:
        q = w_flat.view(np.uint8).reshape(n_rows, k_dim).astype(np.float32)
    elif bits == 4:
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        q = ((w_flat[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(n_rows, k_dim).astype(np.float32)
    elif bits == 6:
        # 3 bytes = 24 bits = 4 values of 6 bits (LSB-first across little-endian bytes)
        b = w_flat.view(np.uint8).reshape(n_rows, -1, 3).astype(np.uint32)
        v24 = b[:, :, 0] | (b[:, :, 1] << np.uint32(8)) | (b[:, :, 2] << np.uint32(16))
        shifts = np.array([0, 6, 12, 18], dtype=np.uint32)
        q = ((v24[:, :, None] >> shifts[None, None, :]) & np.uint32(0x3F)).reshape(n_rows, k_dim).astype(np.float32)
    elif bits == 3:
        # 3 bytes = 24 bits = 8 values of 3 bits (LSB-first across little-endian bytes)
        b = w_flat.view(np.uint8).reshape(n_rows, -1, 3).astype(np.uint32)
        v24 = b[:, :, 0] | (b[:, :, 1] << np.uint32(8)) | (b[:, :, 2] << np.uint32(16))
        shifts = np.array([0, 3, 6, 9, 12, 15, 18, 21], dtype=np.uint32)
        q = ((v24[:, :, None] >> shifts[None, None, :]) & np.uint32(0x7)).reshape(n_rows, k_dim).astype(np.float32)
    else:
        raise ValueError(f"Unsupported affine bits={bits}")

    n_groups = k_dim // int(group_size)
    sc = scales.reshape(n_rows, n_groups, 1).astype(np.float32)
    bi = biases.reshape(n_rows, n_groups, 1).astype(np.float32)
    out = (q.reshape(n_rows, n_groups, int(group_size)) * sc + bi).reshape(*prefix, k_dim)
    return out


def _infer_bits_and_gs(w_u32: np.ndarray, scales: np.ndarray, k_dim: int) -> Tuple[int, int]:
    n_u32 = int(w_u32.shape[-1])
    n_groups = int(scales.shape[-1])
    bits = (n_u32 * 32) // int(k_dim)
    gs = int(k_dim) // n_groups
    return int(bits), int(gs)


def load_bucketed_layer_cpu(ckpt_dir: Path, layer_idx: int) -> List[Dict[str, Any]]:
    """Load and dequantize all buckets of one sharded 6B layer (`L{l:02d}.safetensors`)."""
    pref = f"L{layer_idx:02d}"
    tensors = read_safetensors_cpu(ckpt_dir / f"{pref}.safetensors")
    n_buckets = 0
    while f"{pref}.b{n_buckets}.active" in tensors:
        n_buckets += 1

    buckets: List[Dict[str, Any]] = []
    for bi in range(n_buckets):
        bp = f"{pref}.b{bi}."
        active = tensors[bp + "active"].astype(bool)
        remap = tensors[bp + "remap"].astype(np.int32)
        e_live = int(active.shape[0]) - 1
        w_pad = int(active.shape[1])

        gu_bits, gu_gs = _infer_bits_and_gs(tensors[bp + "gu.weight"], tensors[bp + "gu.scales"], D_MODEL)
        dn_bits, dn_gs = _infer_bits_and_gs(tensors[bp + "dn.weight"], tensors[bp + "dn.scales"], w_pad)

        # Dequantize only live experts (skip dummy row e_live)
        gu = dequantize_mlx_affine_np(
            tensors[bp + "gu.weight"][:e_live],
            tensors[bp + "gu.scales"][:e_live],
            tensors[bp + "gu.biases"][:e_live],
            bits=gu_bits,
            group_size=gu_gs,
        )  # (e_live, 2*w_pad, D)
        dn = dequantize_mlx_affine_np(
            tensors[bp + "dn.weight"][:e_live],
            tensors[bp + "dn.scales"][:e_live],
            tensors[bp + "dn.biases"][:e_live],
            bits=dn_bits,
            group_size=dn_gs,
        )  # (e_live, D, w_pad)
        buckets.append(
            dict(
                e_live=e_live,
                w_pad=w_pad,
                remap=remap,
                active=active[:e_live],
                G=gu[:, :w_pad, :],
                U=gu[:, w_pad:, :],
                D=dn,  # (e_live, D_MODEL, w_pad)
                gu_bits=gu_bits,
                dn_bits=dn_bits,
            )
        )
    return buckets


def _silu(z: np.ndarray) -> np.ndarray:
    z64 = np.clip(z.astype(np.float32), -40.0, 40.0)
    return z64 / (1.0 + np.exp(-z64))


def forward_bucketed_moe_cpu(
    x: np.ndarray,           # (N, D) float32
    top8_idx: np.ndarray,    # (N, 8) int
    top8_w: np.ndarray,      # (N, 8) float32
    buckets: Sequence[Dict[str, Any]],
    *,
    split_1d_3d_thr: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Dict[str, np.ndarray]]:
    """Exact pure-CPU forward pass through a bucketed 6B layer.

    Optionally returns exact `y_1D`, `y_3D` with `y_1D + y_3D == y_tot` and
    per-expert residual/output stats.
    """
    N, D = x.shape
    y_tot = np.zeros((N, D), dtype=np.float64)
    y_1d = np.zeros((N, D), dtype=np.float64) if split_1d_3d_thr is not None else None
    y_3d = np.zeros((N, D), dtype=np.float64) if split_1d_3d_thr is not None else None

    idx_i = top8_idx.astype(np.int32)
    w_f = top8_w.astype(np.float32)

    # Precompute expert -> list of (token_idx, weight)
    tok_ids = np.repeat(np.arange(N, dtype=np.int32), idx_i.shape[1])
    exp_ids = idx_i.ravel()
    w_flat = w_f.ravel()

    # Sort once by expert for fast batched GEMMs
    order = np.argsort(exp_ids, kind="mergesort")
    exp_s = exp_ids[order]
    tok_s = tok_ids[order]
    w_s = w_flat[order]
    uniq_e, starts, counts = np.unique(exp_s, return_index=True, return_counts=True)
    e_to_slice = {int(e): (int(st), int(st + c)) for e, st, c in zip(uniq_e, starts, counts)}

    exp_y_sum = np.zeros((N_EXPERTS, D), dtype=np.float64)
    exp_w_sum = np.zeros(N_EXPERTS, dtype=np.float64)

    for bk in buckets:
        e_live = bk["e_live"]
        remap = bk["remap"]
        active = bk["active"]
        G_b, U_b, D_b = bk["G"], bk["U"], bk["D"]

        orig_experts = np.flatnonzero(remap < e_live)
        for ex in orig_experts:
            ex_i = int(ex)
            sl = e_to_slice.get(ex_i)
            if sl is None:
                continue
            st, ed = sl
            t_loc = tok_s[st:ed]
            w_loc = w_s[st:ed]
            row = int(remap[ex_i])
            act_mask = active[row]
            if not np.any(act_mask):
                continue

            Ge = G_b[row, act_mask, :]        # (k, D)
            Ue = U_b[row, act_mask, :]        # (k, D)
            De = D_b[row, :, act_mask]        # (k, D) -> careful! numpy advanced idx on axis 2 returns (k, D)
            # Verify shape: D_b[row] is (D, w_pad); indexing [:, act_mask] gives (D, k)
            De_dk = D_b[row][:, act_mask]     # (D, k)

            xe = x[t_loc]                     # (m, D)
            h = _silu(xe @ Ge.T) * (xe @ Ue.T)  # (m, k)
            ye = h @ De_dk.T                  # (m, D)
            yw = ye * w_loc[:, None]
            np.add.at(y_tot, t_loc, yw)
            exp_y_sum[ex_i] += yw.sum(axis=0)
            exp_w_sum[ex_i] += float(w_loc.sum())

            if split_1d_3d_thr is not None:
                # Per-channel max(|cos(g, d)|, |cos(u, d)|) directly from layer weights
                gn = np.maximum(np.linalg.norm(Ge, axis=1), 1e-12)
                un = np.maximum(np.linalg.norm(Ue, axis=1), 1e-12)
                dn_col = De_dk.T  # (k, D)
                dn = np.maximum(np.linalg.norm(dn_col, axis=1), 1e-12)
                c_gd = np.abs(np.sum(Ge * dn_col, axis=1) / (gn * dn))
                c_ud = np.abs(np.sum(Ue * dn_col, axis=1) / (un * dn))
                is_1d = np.maximum(c_gd, c_ud) >= float(split_1d_3d_thr)
                if np.any(is_1d):
                    y1e = (h[:, is_1d] @ De_dk[:, is_1d].T) * w_loc[:, None]
                    np.add.at(y_1d, t_loc, y1e)
                if np.any(~is_1d):
                    y3e = (h[:, ~is_1d] @ De_dk[:, ~is_1d].T) * w_loc[:, None]
                    np.add.at(y_3d, t_loc, y3e)

    return (
        y_tot.astype(np.float32),
        (y_1d.astype(np.float32) if y_1d is not None else None),
        (y_3d.astype(np.float32) if y_3d is not None else None),
        dict(exp_y_sum=exp_y_sum, exp_w_sum=exp_w_sum),
    )


# =============================================================================
# 1. Core Analytic Math Detectors (Threshold-Free! Zero "50%-Energy" Slicing)
# =============================================================================

def analyze_spectrum_cliff(X: np.ndarray, *, center: bool = True, max_tail: int = 500) -> Dict[str, Any]:
    """Threshold-free spectral cliff & power-law detector.

    Returns:
      - eff_rank : Roy-Vetterli exp(H(s^2 / sum s^2))
      - part_ratio : (sum s^2)^2 / sum(s^4)
      - powerlaw_alpha, powerlaw_r2 : log-log slope & R^2 for i in [5, min(max_tail, r//2)]
      - max_cliff_ratio, max_cliff_idx : largest consecutive drop s_i / s_{i+1} for i >= 3
      - top_cliffs : top-3 consecutive drops (idx, ratio) for i >= 3
      - marchenko_pastur_outliers : count of singular values above MP random bulk edge
    """
    A = np.asarray(X, dtype=np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
    n, d = A.shape
    # Economy SVD via smaller Gram when faster
    if n <= d:
        G = A @ A.T
        ev = np.linalg.eigvalsh(G)[::-1]
        ev = np.maximum(ev, 0.0)
        s = np.sqrt(ev)
    else:
        G = A.T @ A
        ev = np.linalg.eigvalsh(G)[::-1]
        ev = np.maximum(ev, 0.0)
        s = np.sqrt(ev)

    # Filter numerical zeros (Gram eigvalsh has ~1e-15 * s0^2 floor -> ~1e-7 * s0)
    s_pos = s[s > 1e-5 * max(float(s[0]), 1e-12)]
    r = len(s_pos)
    if r < 4:
        return dict(rank=r, eff_rank=float(r), part_ratio=float(r), max_cliff_ratio=1.0, max_cliff_idx=0, powerlaw_r2=0.0, powerlaw_alpha=0.0)

    p = (s_pos ** 2) / max(float(np.sum(s_pos ** 2)), 1e-30)
    eff_rank = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30))))))
    part_ratio = float(1.0 / max(float(np.sum(p ** 2)), 1e-30))

    # Consecutive cliff ratios s_i / s_{i+1} for i >= 2 (1-indexed ranks 3..min(r-1, 512))
    hi_cliff = min(r - 1, 512)
    ratios = s_pos[:hi_cliff] / np.maximum(s_pos[1 : hi_cliff + 1], 1e-30)
    # Ignore rank 0->1 mean/outlier spike when looking for shape cutoff; check i>=2 (rank>=3)
    search_r = ratios[2:]
    ord_c = np.argsort(search_r)[::-1]
    top_cliffs = [(int(idx + 3), round(float(search_r[idx]), 3)) for idx in ord_c[:5]]
    max_cliff_idx, max_cliff_ratio = top_cliffs[0]

    # Also track global max cliff including rank 1..2 (in case true rank is 1 or 2)
    all_max_i = int(np.argmax(ratios))
    all_max_ratio = float(ratios[all_max_i])

    # Log-log power-law fit over bulk i = 5..hi_pl
    lo_pl = min(4, r - 2)
    hi_pl = min(max_tail, max(lo_pl + 5, int(0.8 * r)))
    xs = np.log(np.arange(lo_pl + 1, hi_pl + 1, dtype=np.float64))
    ys = np.log(np.maximum(s_pos[lo_pl:hi_pl], 1e-30))
    if len(xs) >= 5:
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = slope * xs + intercept
        ss_res = float(np.sum((ys - pred) ** 2))
        ss_tot = float(np.sum((ys - ys.mean()) ** 2))
        pl_r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
        pl_alpha = -float(slope)
    else:
        pl_r2, pl_alpha = 0.0, 0.0

    # Marchenko-Pastur bulk edge estimate using median eigenvalue (Gavish-Donoho 2014)
    ev_pos = s_pos ** 2
    beta = min(n, d) / max(n, d)
    med_ev = float(np.median(ev_pos))
    # Approximate MP upper edge relative to median for aspect ratio beta
    mp_edge = med_ev * ((1.0 + math.sqrt(beta)) ** 2) / max((1.0 - math.sqrt(beta)) ** 2 if beta < 0.7 else 1.0, 0.25)
    # Use clean Gavish-Donoho omega(beta) threshold on singular values directly!
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    gd_thresh = omega * float(np.median(s_pos))
    n_gd_outliers = int(np.sum(s_pos > gd_thresh))

    return dict(
        shape=[int(n), int(d)],
        eff_rank=round(eff_rank, 2),
        part_ratio=round(part_ratio, 2),
        powerlaw_alpha=round(pl_alpha, 3),
        powerlaw_r2=round(pl_r2, 4),
        max_cliff_idx=int(max_cliff_idx),
        max_cliff_ratio=round(float(max_cliff_ratio), 3),
        all_max_cliff_idx=int(all_max_i + 1),
        all_max_cliff_ratio=round(all_max_ratio, 3),
        top_cliffs=top_cliffs[:3],
        gd_outliers=n_gd_outliers,
        s_ratios_at_k={
            "s1/s2": round(float(s_pos[0] / s_pos[1]), 3),
            "s1/s10": round(float(s_pos[0] / s_pos[min(9, r - 1)]), 2),
            "s1/s64": round(float(s_pos[0] / s_pos[min(63, r - 1)]), 2),
            "s1/s256": round(float(s_pos[0] / s_pos[min(255, r - 1)]), 2),
        },
    )


def estimate_twonn_and_local_rank(
    X: np.ndarray,
    *,
    n_anchors: int = 100,
    k_nn: int = 64,
    seed: int = 7,
) -> Dict[str, Any]:
    """Compare global rank vs. local intrinsic dimension (TwoNN + k-NN local PCA).

    A coiled low-D manifold has high global rank, LOW TwoNN dimension, and LOW local PCA rank!
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(X, dtype=np.float32)
    N, D = A.shape
    # Exact pairwise Euclidean distances via Gram (N <= 4096 -> <0.2s on CPU!)
    sq = np.sum(A * A, axis=1, dtype=np.float64)
    dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (A.astype(np.float64) @ A.astype(np.float64).T), 0.0)
    np.fill_diagonal(dist2, np.inf)

    # TwoNN: r1, r2 per point
    part2 = np.partition(dist2, 2, axis=1)[:, :2]
    r1 = np.sqrt(np.maximum(part2[:, 0], 1e-24))
    r2 = np.sqrt(np.maximum(part2[:, 1], 1e-24))
    valid = r1 > 1e-8
    mu = r2[valid] / r1[valid]
    mu = mu[np.isfinite(mu) & (mu > 1.0 + 1e-9)]
    # MLE / Facco linear fit on empirical CDF (trim top 5% outliers)
    mu_s = np.sort(mu)
    n_m = len(mu_s)
    keep_n = max(10, int(0.95 * n_m))
    mu_trim = mu_s[:keep_n]
    F_emp = np.arange(1, keep_n + 1, dtype=np.float64) / (n_m + 1.0)
    x_tw = np.log(mu_trim)
    y_tw = -np.log(np.maximum(1.0 - F_emp, 1e-12))
    d_twonn = float(np.dot(x_tw, y_tw) / max(float(np.dot(x_tw, x_tw)), 1e-12))

    # Local k-NN tangent-space PCA around random anchors
    anchors = rng.choice(N, size=min(n_anchors, N), replace=False)
    k_use = min(k_nn, N - 1)
    loc_eff_ranks: List[float] = []
    loc_pr: List[float] = []
    loc_cliffs: List[float] = []
    for ai in anchors:
        nn_idx = np.argpartition(dist2[ai], k_use)[:k_use]
        patch = A[nn_idx].astype(np.float64)
        patch -= patch.mean(axis=0, keepdims=True)
        G_loc = patch @ patch.T
        ev = np.maximum(np.linalg.eigvalsh(G_loc)[::-1], 0.0)
        s = np.sqrt(ev)
        s = s[s > 1e-5 * max(float(s[0]), 1e-12)]
        if len(s) >= 4:
            p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-30)
            loc_eff_ranks.append(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30))))))
            loc_pr.append(1.0 / max(float(np.sum(p ** 2)), 1e-30))
            ratios = s[: min(len(s) - 1, 32)] / np.maximum(s[1 : min(len(s), 33)], 1e-30)
            loc_cliffs.append(float(np.max(ratios)))

    # Global spectrum on same matrix for direct apples-to-apples comparison
    glob = analyze_spectrum_cliff(A, center=True)

    return dict(
        n_samples=int(N),
        global_eff_rank=glob["eff_rank"],
        global_part_ratio=glob["part_ratio"],
        twonn_intrinsic_dim=round(d_twonn, 2),
        local_knn_eff_rank_med=round(float(np.median(loc_eff_ranks)), 2) if loc_eff_ranks else 0.0,
        local_knn_eff_rank_p10=round(float(np.percentile(loc_eff_ranks, 10)), 2) if loc_eff_ranks else 0.0,
        local_knn_pr_med=round(float(np.median(loc_pr)), 2) if loc_pr else 0.0,
        local_max_cliff_med=round(float(np.median(loc_cliffs)), 3) if loc_cliffs else 0.0,
        global_to_local_ratio=round(glob["eff_rank"] / max(float(np.median(loc_eff_ranks)), 1e-6), 2) if loc_eff_ranks else 1.0,
    )


def decompose_error_4way_cpu(
    X_tr: np.ndarray,
    Y35_tr: np.ndarray,
    Y6_tr: np.ndarray,
    exp_tr: np.ndarray,     # (N_tr, 8)
    w_tr: np.ndarray,       # (N_tr, 8)
    X_te: np.ndarray,
    Y35_te: np.ndarray,
    Y6_te: np.ndarray,
    exp_te: np.ndarray,     # (N_te, 8)
    w_te: np.ndarray,       # (N_te, 8)
    ranks: Sequence[int] = (8, 32, 64, 128),
) -> Dict[str, Any]:
    """Exact 4-way held-out decomposition of `E = Y35 - Y6` summing to 100% of held-out MSE.

    Step 1: Optimal global scalar gain `alpha * Y6` (fitted on train, applied to held-out)
            -> radial/scale error reduction.
    Step 2: Optimal rotated low-rank linear map `E1 ≈ X @ W_r` (ridge-regularized reduced-rank
            regression fitted on train, evaluated on held-out) for ranks 8, 32, 64, 128.
            Tests: how much of the missing gap is a compact rotated linear operator?
    Step 3: Per-expert systematic bias `sum_k w_k * b_{e_k}` on the remaining error `E2`
            (fitted on train, evaluated on held-out).
    Step 4: Irreducible nonlinear / per-token high-rank residual `E3` (whatever remains!).

    Also decomposes the raw held-out error vector `E_te` geometrically into:
      - exact parallel-to-Y6 (pure per-token scale error) vs. orthogonal-to-Y6 (pure direction error),
      - spectral cliff / effective rank of `E_te` itself.
    """
    Y35_tr = Y35_tr.astype(np.float64); Y6_tr = Y6_tr.astype(np.float64); X_tr = X_tr.astype(np.float64)
    Y35_te = Y35_te.astype(np.float64); Y6_te = Y6_te.astype(np.float64); X_te = X_te.astype(np.float64)

    E0_tr = Y35_tr - Y6_tr
    E0_te = Y35_te - Y6_te
    mse0 = float(np.sum(E0_te ** 2))
    y35_energy = float(np.sum(Y35_te ** 2))
    rel0 = math.sqrt(mse0 / max(y35_energy, 1e-30))

    # Exact per-token radial vs angular split of raw error E0_te
    y6_norm2 = np.maximum(np.sum(Y6_te ** 2, axis=1, keepdims=True), 1e-24)
    proj_coeff = np.sum(E0_te * Y6_te, axis=1, keepdims=True) / y6_norm2
    E_rad_tok = proj_coeff * Y6_te
    E_ang_tok = E0_te - E_rad_tok
    frac_per_tok_radial = float(np.sum(E_rad_tok ** 2) / max(mse0, 1e-30))
    frac_per_tok_angular = float(np.sum(E_ang_tok ** 2) / max(mse0, 1e-30))

    # Mean cosine & norm ratio on held-out
    cos_raw = float(np.mean(
        np.sum(Y35_te * Y6_te, axis=1)
        / np.maximum(np.linalg.norm(Y35_te, axis=1) * np.linalg.norm(Y6_te, axis=1), 1e-12)
    ))
    norm_ratio = float(np.sqrt(np.sum(Y6_te ** 2) / max(y35_energy, 1e-30)))

    # Step 1: Global scalar gain alpha fitted on train
    alpha = float(np.sum(Y35_tr * Y6_tr) / max(float(np.sum(Y6_tr ** 2)), 1e-30))
    E1_tr = Y35_tr - alpha * Y6_tr
    E1_te = Y35_te - alpha * Y6_te
    mse1 = float(np.sum(E1_te ** 2))
    gain_global_scale = max(0.0, (mse0 - mse1) / max(mse0, 1e-30))

    # Step 2: Reduced-Rank Ridge Regression `E1 ≈ X @ W_r` (rotated low-rank linear operator!)
    # Solve ridge `(X^T X + lam I)^{-1} X^T E1` via SVD of X_tr (fast for N_tr=1024!)
    Ux, Sx, Vtx = np.linalg.svd(X_tr, full_matrices=False)
    # Cross-validate ridge strength on simple scale: lam = c * mean(Sx^2)
    lam = 0.05 * float(np.mean(Sx ** 2))
    filt = Sx / (Sx ** 2 + lam)
    # Full ridge prediction on train: Yhat_full_tr = Ux @ diag(Sx * filt) @ (Ux^T E1_tr)
    # Reduced-rank projection: take SVD of Yhat_full_tr = U_y S_y V_y^T -> optimal rank-r subspace!
    B_coeff = (filt[:, None] * (Ux.T @ E1_tr))  # (r_x, D)
    Yhat_tr_full = Ux @ (Sx[:, None] * B_coeff)
    _, Sy, Vty = np.linalg.svd(Yhat_tr_full, full_matrices=False)
    # Compute full ridge prediction on held-out once: X_te @ (Vtx.T @ B_coeff)
    Xte_V = X_te @ Vtx.T
    Yhat_te_full = Xte_V @ B_coeff  # (N_te, D)

    lowrank_gains: Dict[str, Any] = {}
    best_r = 64
    best_E2_tr = E1_tr
    best_E2_te = E1_te
    best_mse2 = mse1
    for r in ranks:
        r_use = min(int(r), Vty.shape[0])
        Vr = Vty[:r_use].T  # (D, r_use)
        pred_te = (Yhat_te_full @ Vr) @ Vr.T
        pred_tr = (Yhat_tr_full @ Vr) @ Vr.T
        E_rem_te = E1_te - pred_te
        mse_r = float(np.sum(E_rem_te ** 2))
        gain_r = (mse1 - mse_r) / max(mse0, 1e-30)
        lowrank_gains[f"rank_{r}"] = dict(
            heldout_mse_reduction_pct=round(100.0 * gain_r, 2),
            rel_err_after=round(math.sqrt(mse_r / max(y35_energy, 1e-30)), 4),
        )
        if r == 64:
            best_r = r_use
            best_E2_tr = E1_tr - pred_tr
            best_E2_te = E_rem_te
            best_mse2 = mse_r

    # Also check full-rank ridge prediction on held-out (upper bound of ANY global linear map X -> E1!)
    mse_full_lin = float(np.sum((E1_te - Yhat_te_full) ** 2))
    gain_full_lin = (mse1 - mse_full_lin) / max(mse0, 1e-30)

    # Also check static output-subspace projection of E1_te onto train SVD of E1_tr (upper bound of static basis)
    _, _, Vt_e1 = np.linalg.svd(E1_tr, full_matrices=False)
    U64_tr = Vt_e1[:64].T
    E1_te_in_U64 = (E1_te @ U64_tr) @ U64_tr.T
    static_u64_capture = float(np.sum(E1_te_in_U64 ** 2) / max(mse1, 1e-30))

    # Step 3: Per-expert systematic bias `sum_k w_k * b_{e_k}` fitted on train E2_tr
    A_tr = np.zeros((X_tr.shape[0], N_EXPERTS), dtype=np.float64)
    A_te = np.zeros((X_te.shape[0], N_EXPERTS), dtype=np.float64)
    for k in range(exp_tr.shape[1]):
        A_tr[np.arange(X_tr.shape[0]), exp_tr[:, k]] += w_tr[:, k]
        A_te[np.arange(X_te.shape[0]), exp_te[:, k]] += w_te[:, k]
    # Ridge solve `(A^T A + lam_e I) B_exp = A^T E2_tr`
    AtA = A_tr.T @ A_tr
    lam_e = 1.0
    B_exp = np.linalg.solve(AtA + lam_e * np.eye(N_EXPERTS), A_tr.T @ best_E2_tr)
    pred_exp_te = A_te @ B_exp
    E3_te = best_E2_te - pred_exp_te
    mse3 = float(np.sum(E3_te ** 2))
    gain_expert_bias = (best_mse2 - mse3) / max(mse0, 1e-30)

    # Exact accounting summing to 100.0% of mse0
    p1 = 100.0 * (mse0 - mse1) / max(mse0, 1e-30)
    p2 = 100.0 * (mse1 - best_mse2) / max(mse0, 1e-30)
    p3 = 100.0 * (best_mse2 - mse3) / max(mse0, 1e-30)
    p4 = 100.0 * mse3 / max(mse0, 1e-30)

    # Spectral shape of raw error E0_te itself
    err_spec = analyze_spectrum_cliff(E0_te, center=True)

    return dict(
        rel_err_raw=round(rel0, 4),
        cos_raw=round(cos_raw, 4),
        norm_ratio=round(norm_ratio, 4),
        alpha_opt=round(alpha, 4),
        per_token_geometry=dict(
            radial_scale_pct=round(100.0 * frac_per_tok_radial, 2),
            angular_direction_pct=round(100.0 * frac_per_tok_angular, 2),
        ),
        heldout_4way_sum_to_100=dict(
            step1_global_scale_pct=round(p1, 2),
            step2_rotated_lowrank64_map_pct=round(p2, 2),
            step3_per_expert_bias_pct=round(p3, 2),
            step4_irreducible_nonlinear_pct=round(p4, 2),
            checksum_pct=round(p1 + p2 + p3 + p4, 2),
        ),
        lowrank_maps=lowrank_gains,
        full_linear_map_upper_bound_pct=round(100.0 * gain_full_lin, 2),
        static_train_u64_capture_of_E1_pct=round(100.0 * static_u64_capture, 2),
        err_spectrum=dict(
            eff_rank=err_spec["eff_rank"],
            part_ratio=err_spec["part_ratio"],
            max_cliff_idx=err_spec["max_cliff_idx"],
            max_cliff_ratio=err_spec["max_cliff_ratio"],
            powerlaw_r2=err_spec["powerlaw_r2"],
        ),
    )


# =============================================================================
# 2. Synthetic Ground-Truth Self-Test (Verify Every Detector Before Real Data!)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(42)

    # (A) Verify MLX affine bit-packing round-trip for bits = 3, 4, 6, 8
    for bits in (3, 4, 6, 8):
        M, K, gs = 5, 128, 32
        max_q = (1 << bits) - 1
        q_true = rng.integers(0, max_q + 1, size=(M, K), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.2, size=(M, K // gs)).astype(np.float32)
        biases = rng.uniform(-1.0, 1.0, size=(M, K // gs)).astype(np.float32)
        w_true = (q_true.astype(np.float32).reshape(M, K // gs, gs) * scales[:, :, None] + biases[:, :, None]).reshape(M, K)

        # Pack LSB-first into bytes -> uint32
        n_bytes = (K * bits) // 8
        packed_b = np.zeros((M, n_bytes), dtype=np.uint8)
        for row in range(M):
            bit_acc = 0
            for j in range(K):
                bit_acc |= int(q_true[row, j]) << (j * bits)
            packed_b[row] = np.frombuffer(bit_acc.to_bytes(n_bytes, "little"), dtype=np.uint8)
        w_u32 = packed_b.view(np.uint32)
        w_rec = dequantize_mlx_affine_np(w_u32, scales, biases, bits=bits, group_size=gs)
        err = float(np.max(np.abs(w_true - w_rec)))
        assert err < 1e-6, f"Affine bits={bits} mismatch: {err}"

    # (B) Verify Spectral Cliff Detector: rotated rank-8 shape vs smooth power law
    D = 256
    Q, _ = np.linalg.qr(rng.standard_normal((D, 8)))
    X_cliff = rng.standard_normal((400, 8)) @ Q.T + rng.standard_normal((400, D)) * 0.02
    c_res = analyze_spectrum_cliff(X_cliff, center=True)
    assert c_res["max_cliff_idx"] == 8 and c_res["max_cliff_ratio"] > 10.0, c_res

    # Smooth power law (full-rank D, no cliff)
    U_pl, _ = np.linalg.qr(rng.standard_normal((400, D)))
    V_pl, _ = np.linalg.qr(rng.standard_normal((D, D)))
    s_pl = (np.arange(1, D + 1, dtype=np.float64)) ** (-0.7)
    X_pl = (U_pl * s_pl[None, :]) @ V_pl.T
    pl_res = analyze_spectrum_cliff(X_pl, center=False)
    assert pl_res["powerlaw_r2"] > 0.99 and pl_res["max_cliff_ratio"] < 1.5, pl_res

    # (C) Verify Coiled Nonlinear Manifold Detector (high global rank, LOW TwoNN & local rank!)
    t = rng.uniform(0.0, 2.0 * math.pi, size=(600, 2))
    # Embed 2D torus nonlinearly into 64D via harmonics (high global rank, 2D locally!)
    feats = []
    for f in range(1, 17):
        feats.extend([np.cos(f * t[:, 0]), np.sin(f * t[:, 0]), np.cos(f * t[:, 1]), np.sin(f * t[:, 1])])
    X_torus = np.stack(feats, axis=1)
    # Random orthogonal rotation into 128D
    Q_t, _ = np.linalg.qr(rng.standard_normal((128, X_torus.shape[1])))
    X_torus_rot = (X_torus @ Q_t.T).astype(np.float32)
    m_res = estimate_twonn_and_local_rank(X_torus_rot, n_anchors=40, k_nn=32)
    assert m_res["global_eff_rank"] > 30.0 and m_res["twonn_intrinsic_dim"] < 4.5, m_res
    assert m_res["global_to_local_ratio"] > 3.0 and m_res["local_knn_eff_rank_med"] < 20.0, m_res

    # (D) Verify 4-Way Held-Out Error Decomposition sums to 100% and recovers low-rank map
    N_tr, N_te, Dm = 600, 300, 64
    Xtr = rng.standard_normal((N_tr, Dm))
    Xte = rng.standard_normal((N_te, Dm))
    Y6tr = rng.standard_normal((N_tr, Dm))
    Y6te = rng.standard_normal((N_te, Dm))
    A_lr = rng.standard_normal((Dm, 4)) * 0.5
    B_lr = rng.standard_normal((4, Dm)) * 0.5
    # True Y35 = 1.25 * Y6 + X @ A_lr @ B_lr + small noise
    Y35tr = 1.25 * Y6tr + (Xtr @ A_lr) @ B_lr + rng.standard_normal((N_tr, Dm)) * 0.1
    Y35te = 1.25 * Y6te + (Xte @ A_lr) @ B_lr + rng.standard_normal((N_te, Dm)) * 0.1
    exp_tr = rng.integers(0, N_EXPERTS, size=(N_tr, 8))
    exp_te = rng.integers(0, N_EXPERTS, size=(N_te, 8))
    w_tr = np.full((N_tr, 8), 1.0 / 8.0)
    w_te = np.full((N_te, 8), 1.0 / 8.0)
    d4 = decompose_error_4way_cpu(Xtr, Y35tr, Y6tr, exp_tr, w_tr, Xte, Y35te, Y6te, exp_te, w_te, ranks=(4, 8, 16))
    assert abs(d4["heldout_4way_sum_to_100"]["checksum_pct"] - 100.0) < 0.05, d4
    assert abs(d4["alpha_opt"] - 1.25) < 0.05, d4
    assert d4["lowrank_maps"]["rank_4"]["heldout_mse_reduction_pct"] > 50.0, d4

    print(
        "[cpu_falsify_theory --self-test] PASS! "
        f"(affine 3/4/6/8b exact | cliff idx={c_res['max_cliff_idx']} ratio={c_res['max_cliff_ratio']} | "
        f"pl R2={pl_res['powerlaw_r2']} | torus glob={m_res['global_eff_rank']} vs TwoNN={m_res['twonn_intrinsic_dim']} | "
        f"4way checksum={d4['heldout_4way_sum_to_100']['checksum_pct']}%)"
    )


# =============================================================================
# 3. Real-Data Tests T1 .. T5
# =============================================================================

def _reconstruct_t0_6b_mask() -> np.ndarray:
    """Exact 25% (32,768 ch/L, floor 4/expert) 6B mask from vault score_energy."""
    mask = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    for li in range(N_LAYERS):
        z = np.load(VAULT_DIR / f"L{li:02d}.npz", mmap_mode="r")
        sc = np.asarray(z["score_energy"], dtype=np.float32)
        m = np.zeros((N_EXPERTS, N_CHANNELS), dtype=bool)
        for ei in range(N_EXPERTS):
            top_f = np.argpartition(sc[ei], N_CHANNELS - 4)[N_CHANNELS - 4 :]
            m[ei, top_f] = True
        rem = 32768 - int(m.sum())
        if rem > 0:
            flat = np.where(m, -1e30, sc).ravel()
            top_r = np.argpartition(flat, flat.size - rem)[flat.size - rem :]
            m.ravel()[top_r] = True
        mask[li] = m
    return mask


def run_test1_squeezed_orange(t0_6b: np.ndarray, m_3b: np.ndarray) -> Dict[str, Any]:
    """T1: What did 3B (3.17%) and 6B (25%) actually keep vs. throw away?"""
    t0 = time.monotonic()
    cm = np.load(HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_cloud_map.npz")
    # neu_energy: (4, 40, 256, 512) -> 0: R_pure, 1: E_plain, 2: T_trivia, 3: O_outer
    E = cm["neu_energy"].astype(np.float64)
    cm.close()
    names = ["R_pure", "E_plain", "T_trivia", "O_outer"]

    # 1. Domain energy concentration (why does trivia die first?)
    concentration: Dict[str, Any] = {}
    for i, nm in enumerate(names):
        v = E[i].ravel()
        tot = max(float(v.sum()), 1e-30)
        nz = int(np.sum(v > 0))
        # Top-3.17% and Top-25% energy capture if sorted purely by this domain
        n_tot = v.size
        k3 = int(round(0.03174 * n_tot))
        k25 = int(round(0.25 * n_tot))
        top3 = float(np.partition(v, n_tot - k3)[n_tot - k3 :].sum()) / tot
        top25 = float(np.partition(v, n_tot - k25)[n_tot - k25 :].sum()) / tot
        # Effective number of active neurons (participation ratio of energy)
        e_pr = (tot ** 2) / max(float(np.sum(v ** 2)), 1e-30)
        concentration[nm] = dict(
            nonzero_pct=round(100.0 * nz / n_tot, 2),
            top_3p17pct_energy_share=round(100.0 * top3, 2),
            top_25pct_energy_share=round(100.0 * top25, 2),
            effective_active_neurons=round(e_pr, 1),
        )

    # 2. Raw energy captured by actual 3B and 6B masks
    def _mask_capture(mask: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for i, nm in enumerate(names):
            tot = max(float(E[i].sum()), 1e-30)
            kept = float(E[i][mask].sum())
            out[nm] = round(100.0 * kept / tot, 2)
        out["R_over_T_capture_ratio"] = round(out["R_pure"] / max(out["T_trivia"], 1e-6), 3)
        out["R_over_O_capture_ratio"] = round(out["R_pure"] / max(out["O_outer"], 1e-6), 3)
        return out

    cap_3b = _mask_capture(m_3b)
    cap_6b = _mask_capture(t0_6b)

    # 3. CRITICAL RIVAL-HYPOTHESIS CONTROL: Frequency/Magnitude-Matched Deciles!
    # Normalize each domain so total energy = 1 before computing R vs T selectivity
    En = E / np.maximum(E.sum(axis=(1, 2, 3), keepdims=True), 1e-30)
    tot_n = En.sum(axis=0)  # (40, 256, 512) overall activity magnitude
    eR = En[0]; eE = En[1]; eT = En[2]; eO = En[3]
    active_any = tot_n > 0

    # Specialist labels (among active neurons)
    r_dom = active_any & (eR > 2.0 * np.maximum(eT, 1e-18)) & (eR > 1.5 * np.maximum(eO, 1e-18))
    t_dom = active_any & (eT > 2.0 * np.maximum(eR, 1e-18))
    shared_rt = active_any & (~r_dom) & (~t_dom)

    # Match total energy magnitude across 10 deciles of `tot_n[active_any]`
    edges = np.quantile(tot_n[active_any], np.linspace(0.0, 1.0, 11))
    edges[-1] += 1e-12
    decile_rows: List[Dict[str, Any]] = []
    matched_3b_R, matched_3b_T, matched_6b_R, matched_6b_T = [], [], [], []
    for di in range(10):
        in_d = active_any & (tot_n >= edges[di]) & (tot_n < edges[di + 1])
        mR = in_d & r_dom
        mT = in_d & t_dom
        mS = in_d & shared_rt
        kr3_R = 100.0 * float(m_3b[mR].mean()) if mR.any() else 0.0
        kr3_T = 100.0 * float(m_3b[mT].mean()) if mT.any() else 0.0
        kr3_S = 100.0 * float(m_3b[mS].mean()) if mS.any() else 0.0
        kr6_R = 100.0 * float(t0_6b[mR].mean()) if mR.any() else 0.0
        kr6_T = 100.0 * float(t0_6b[mT].mean()) if mT.any() else 0.0
        kr6_S = 100.0 * float(t0_6b[mS].mean()) if mS.any() else 0.0
        if di >= 5:  # top half of activity where most kept neurons live
            matched_3b_R.append(kr3_R); matched_3b_T.append(kr3_T)
            matched_6b_R.append(kr6_R); matched_6b_T.append(kr6_T)
        decile_rows.append(dict(
            decile=di + 1,
            n_Rdom=int(mR.sum()), n_Tdom=int(mT.sum()), n_Shared=int(mS.sum()),
            kr3b_R=round(kr3_R, 2), kr3b_T=round(kr3_T, 2), kr3b_Shared=round(kr3_S, 2),
            kr6b_R=round(kr6_R, 2), kr6b_T=round(kr6_T, 2), kr6b_Shared=round(kr6_S, 2),
        ))

    # Band-by-band capture for 3B and 6B
    bands: Dict[str, Any] = {}
    for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]:
        bname = f"L{s:02d}-{e-1:02d}"
        bands[bname] = dict(
            b3_R=round(100.0 * float(E[0, s:e][m_3b[s:e]].sum()) / max(float(E[0, s:e].sum()), 1e-30), 1),
            b3_T=round(100.0 * float(E[2, s:e][m_3b[s:e]].sum()) / max(float(E[2, s:e].sum()), 1e-30), 1),
            b6_R=round(100.0 * float(E[0, s:e][t0_6b[s:e]].sum()) / max(float(E[0, s:e].sum()), 1e-30), 1),
            b6_T=round(100.0 * float(E[2, s:e][t0_6b[s:e]].sum()) / max(float(E[2, s:e].sum()), 1e-30), 1),
        )

    # Top-half frequency-matched enrichment ratio (R-dominant vs T-dominant)
    ratio_3b_matched = float(np.mean(matched_3b_R)) / max(float(np.mean(matched_3b_T)), 1e-6)
    ratio_6b_matched = float(np.mean(matched_6b_R)) / max(float(np.mean(matched_6b_T)), 1e-6)

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        kept_counts=dict(n_3b=int(m_3b.sum()), pct_3b=round(100.0 * float(m_3b.mean()), 2), n_6b=int(t0_6b.sum()), pct_6b=round(100.0 * float(t0_6b.mean()), 2)),
        domain_concentration=concentration,
        raw_energy_capture_3b=cap_3b,
        raw_energy_capture_6b=cap_6b,
        top5_deciles_freq_matched=dict(
            kr3b_R_mean=round(float(np.mean(matched_3b_R)), 2),
            kr3b_T_mean=round(float(np.mean(matched_3b_T)), 2),
            enrichment_3b_R_over_T=round(ratio_3b_matched, 3),
            kr6b_R_mean=round(float(np.mean(matched_6b_R)), 2),
            kr6b_T_mean=round(float(np.mean(matched_6b_T)), 2),
            enrichment_6b_R_over_T=round(ratio_6b_matched, 3),
        ),
        deciles=decile_rows,
        bands=bands,
    )


def run_test2_tilted_frame_and_cliffs(arm5_dir: Path) -> Dict[str, Any]:
    """T2: Global rotation cliffs vs. local/curved manifold vs. smooth power law."""
    t0 = time.monotonic()
    rng = np.random.default_rng(7)
    df_z = np.load(HYPERLAB_OUT / "transition_microscope/transition_xray_v1_deltaf.npz")
    dF_all = df_z["dF_parent"].astype(np.float32)  # (40, 25, 2048)
    df_z.close()

    probe_layers = [0, 4, 8, 16, 24, 32, 38]
    manifold_layers = {4, 16, 24, 32}

    # Consistent random sample of 3,072 vault tokens across layers
    z0 = np.load(VAULT_DIR / "L00.npz", mmap_mode="r")
    n_tot = int(z0["x_q"].shape[0])
    sample_idx = np.sort(rng.choice(n_tot, size=min(3072, n_tot), replace=False))

    layer_rows: List[Dict[str, Any]] = []
    for li in probe_layers:
        z = np.load(VAULT_DIR / f"L{li:02d}.npz", mmap_mode="r")
        x_sub = unpack_int8_g64_np(np.asarray(z["x_q"][sample_idx]), np.asarray(z["x_s"][sample_idx]))
        y_sub = unpack_int8_g64_np(np.asarray(z["y_moe_q"][sample_idx]), np.asarray(z["y_moe_s"][sample_idx]))
        top1_e = np.asarray(z["top8_idx"][sample_idx, 0], dtype=np.int32)

        spec_y = analyze_spectrum_cliff(y_sub, center=True)
        spec_x = analyze_spectrum_cliff(x_sub, center=True)
        spec_df = analyze_spectrum_cliff(dF_all[li], center=False)  # 25 mind-changing transitions

        # Same-top1-expert local rank (for the top-5 most frequent experts in this layer)
        u_e, cnt_e = np.unique(top1_e, return_counts=True)
        top_exps = u_e[np.argsort(cnt_e)[::-1][:5]]
        same_exp_ranks = []
        for ex in top_exps:
            m_ex = top1_e == ex
            if int(m_ex.sum()) >= 32:
                same_exp_ranks.append(analyze_spectrum_cliff(y_sub[m_ex], center=True)["eff_rank"])

        # Actual 6B W_down weight spectrum (sample 4,096 active down-projection vectors)
        bks = load_bucketed_layer_cpu(arm5_dir, li)
        dn_cols = []
        for bk in bks:
            for r in range(bk["e_live"]):
                act = bk["active"][r]
                if np.any(act):
                    dn_cols.append(bk["D"][r][:, act].T)  # (k, D)
        W_dn = np.concatenate(dn_cols, axis=0)
        if W_dn.shape[0] > 4096:
            W_dn = W_dn[rng.choice(W_dn.shape[0], 4096, replace=False)]
        spec_w = analyze_spectrum_cliff(W_dn, center=False)

        row: Dict[str, Any] = dict(
            layer=li,
            y_moe_global=spec_y,
            x_global=spec_x,
            dF_25transitions=spec_df,
            w_down_6b=spec_w,
            same_top1_expert_y_eff_rank_med=round(float(np.median(same_exp_ranks)), 2) if same_exp_ranks else None,
        )
        if li in manifold_layers:
            # Local intrinsic dimension & local k-NN PCA on 2,048 tokens (fast!)
            row["manifold_x"] = estimate_twonn_and_local_rank(x_sub[:2048], n_anchors=80, k_nn=64, seed=7 + li)
            row["manifold_y"] = estimate_twonn_and_local_rank(y_sub[:2048], n_anchors=80, k_nn=64, seed=107 + li)
        layer_rows.append(row)

    return dict(wall_s=round(time.monotonic() - t0, 2), layers=layer_rows)


def run_test3_1d_push_vs_3d_rotate(t0_6b: np.ndarray, m_3b: np.ndarray, arm5_dir: Path) -> Dict[str, Any]:
    """T3: Is 1D vs 3D a real boundary, and do 1D push into the cloud while 3D rotate inside it?"""
    t0 = time.monotonic()
    ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
    cos_gd = ang["cos_gd"].astype(np.float32)
    cos_ud = ang["cos_ud"].astype(np.float32)
    cos_gu = ang["cos_gu"].astype(np.float32)
    ang.close()

    cm = np.load(HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_cloud_map.npz")
    E = cm["neu_energy"].astype(np.float64)  # (4, 40, 256, 512)
    cm.close()

    # 1. Natural valley / bimodality check on max(|cos_gd|, |cos_ud|)
    m_1d_stat = np.maximum(np.abs(cos_gd), np.abs(cos_ud))
    bins = np.linspace(0.0, 0.8, 33)  # step 0.025
    hist, _ = np.histogram(m_1d_stat.ravel(), bins=bins)
    hist_pct = [round(100.0 * float(h) / m_1d_stat.size, 3) for h in hist]
    # Check for any local minimum (valley) in bins 1..20 (0.025..0.50)
    valleys = []
    for bi in range(1, 20):
        if hist[bi] < hist[bi - 1] and hist[bi] < hist[bi + 1]:
            valleys.append(dict(center=round(float(0.5 * (bins[bi] + bins[bi + 1])), 4), pct=hist_pct[bi]))

    # Also check signed cos_ud histogram (negative erasers vs positive amplifiers)
    sbins = np.linspace(-0.6, 0.6, 25)
    shist, _ = np.histogram(cos_ud.ravel(), bins=sbins)

    # 2. Functional selectivity & 3B/6B keep rates by neuron species
    En = E / np.maximum(E.sum(axis=(1, 2, 3), keepdims=True), 1e-30)
    species_masks = {
        "Pure3D (max<0.15, |gu|<0.15)": (m_1d_stat < 0.15) & (np.abs(cos_gu) < 0.15),
        "2D_GU (max<0.15, |gu|>=0.15)": (m_1d_stat < 0.15) & (np.abs(cos_gu) >= 0.15),
        "1D_All (max>=0.15)": m_1d_stat >= 0.15,
        "1D_Strong (max>=0.30)": m_1d_stat >= 0.30,
        "1D_Erasers (cos_ud<=-0.15)": cos_ud <= -0.15,
        "1D_Amplifiers (cos_ud>=+0.15)": cos_ud >= 0.15,
        "1D_GD_Aligned (|cos_gd|>=0.15)": np.abs(cos_gd) >= 0.15,
    }
    species_stats: Dict[str, Any] = {}
    for nm, mk in species_masks.items():
        eR_s = float(En[0][mk].sum())
        eE_s = float(En[1][mk].sum())
        eT_s = float(En[2][mk].sum())
        eO_s = float(En[3][mk].sum())
        species_stats[nm] = dict(
            pct_of_35b=round(100.0 * float(mk.mean()), 2),
            kr_3b_pct=round(100.0 * float(m_3b[mk].mean()), 2),
            kr_6b_pct=round(100.0 * float(t0_6b[mk].mean()), 2),
            R_energy_pct=round(100.0 * eR_s, 2),
            E_energy_pct=round(100.0 * eE_s, 2),
            T_energy_pct=round(100.0 * eT_s, 2),
            O_energy_pct=round(100.0 * eO_s, 2),
            R_over_T_ratio=round(eR_s / max(eT_s, 1e-12), 3),
        )

    # 3. Live 1D vs 3D vector action on real vault tokens using arm5_base_6p03B weights!
    basis = np.load(HYPERLAB_OUT / "vector_reasoning_cloud/basis.npz")
    rng = np.random.default_rng(13)
    z0 = np.load(VAULT_DIR / "L00.npz", mmap_mode="r")
    n_tot = int(z0["x_q"].shape[0])
    tok_idx = np.sort(rng.choice(n_tot, size=1024, replace=False))

    live_layers: List[Dict[str, Any]] = []
    for li in [4, 8, 16, 24, 32]:
        z = np.load(VAULT_DIR / f"L{li:02d}.npz", mmap_mode="r")
        x_sub = unpack_int8_g64_np(np.asarray(z["x_q"][tok_idx]), np.asarray(z["x_s"][tok_idx]))
        t8_i = np.asarray(z["top8_idx"][tok_idx], dtype=np.int32)
        t8_w = np.asarray(z["top8_w"][tok_idx], dtype=np.float32)

        bks = load_bucketed_layer_cpu(arm5_dir, li)
        y_tot, y_1d, y_3d, _ = forward_bucketed_moe_cpu(x_sub, t8_i, t8_w, bks, split_1d_3d_thr=0.15)
        parity = float(np.max(np.abs((y_1d + y_3d) - y_tot)))

        # Norms & energy shares
        n_tot2 = float(np.sum(y_tot.astype(np.float64) ** 2))
        n_1d2 = float(np.sum(y_1d.astype(np.float64) ** 2))
        n_3d2 = float(np.sum(y_3d.astype(np.float64) ** 2))

        # Radial vs tangential relative to input residual x (signed & abs cosine!)
        xn = np.maximum(np.linalg.norm(x_sub, axis=1), 1e-12)
        y1n = np.maximum(np.linalg.norm(y_1d, axis=1), 1e-12)
        y3n = np.maximum(np.linalg.norm(y_3d, axis=1), 1e-12)
        cos_y1_x = np.sum(y_1d * x_sub, axis=1) / (y1n * xn)
        cos_y3_x = np.sum(y_3d * x_sub, axis=1) / (y3n * xn)

        # Alignment with pure reasoning push p_R_1D and residual cloud axis r_only_hat
        p_R = basis["p_R_1D"][li].astype(np.float64)
        p_R /= max(np.linalg.norm(p_R), 1e-12)
        r_hat = basis["r_only_hat"][li].astype(np.float64)
        r_hat /= max(np.linalg.norm(r_hat), 1e-12)
        U_R = basis["U_R_3D"][li].astype(np.float64)    # (2048, 256)
        U_env = basis["U_env"][li].astype(np.float64)   # (2048, 256)

        # Energy share inside U_R_3D (32D & 256D) and U_env (256D)
        def _in_sub(Y: np.ndarray, U: np.ndarray) -> float:
            Y64 = Y.astype(np.float64)
            return float(np.sum((Y64 @ U) ** 2) / max(float(np.sum(Y64 ** 2)), 1e-30))

        # Component along p_R and r_hat (RMS signed projection normalized by vector norm)
        live_layers.append(dict(
            layer=li,
            parity_1d_plus_3d=round(parity, 7),
            energy_1d_pct=round(100.0 * n_1d2 / max(n_tot2, 1e-30), 2),
            energy_3d_pct=round(100.0 * n_3d2 / max(n_tot2, 1e-30), 2),
            y1d_cos_with_x_mean=round(float(np.mean(cos_y1_x)), 4),
            y1d_abs_cos_with_x_mean=round(float(np.mean(np.abs(cos_y1_x))), 4),
            y3d_cos_with_x_mean=round(float(np.mean(cos_y3_x)), 4),
            y3d_abs_cos_with_x_mean=round(float(np.mean(np.abs(cos_y3_x))), 4),
            y1d_abs_cos_pR1D=round(float(np.mean(np.abs((y_1d @ p_R) / y1n))), 4),
            y3d_abs_cos_pR1D=round(float(np.mean(np.abs((y_3d @ p_R) / y3n))), 4),
            y1d_abs_cos_ronly=round(float(np.mean(np.abs((y_1d @ r_hat) / y1n))), 4),
            y3d_abs_cos_ronly=round(float(np.mean(np.abs((y_3d @ r_hat) / y3n))), 4),
            y1d_in_UR32_pct=round(100.0 * _in_sub(y_1d, U_R[:, :32]), 2),
            y3d_in_UR32_pct=round(100.0 * _in_sub(y_3d, U_R[:, :32]), 2),
            y1d_in_UR256_pct=round(100.0 * _in_sub(y_1d, U_R), 2),
            y3d_in_UR256_pct=round(100.0 * _in_sub(y_3d, U_R), 2),
            y3d_in_Uenv256_pct=round(100.0 * _in_sub(y_3d, U_env), 2),
        ))
    basis.close()

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        angle_distribution=dict(
            random_proj_1sigma=round(1.0 / math.sqrt(D_MODEL), 4),
            p50=round(float(np.percentile(m_1d_stat, 50)), 4),
            p75=round(float(np.percentile(m_1d_stat, 75)), 4),
            p90=round(float(np.percentile(m_1d_stat, 90)), 4),
            p95=round(float(np.percentile(m_1d_stat, 95)), 4),
            valleys_found=valleys,
            hist_bins_0_to_0p8_step0p025=hist_pct[:20],
            frac_erasers_lt_neg0p15_pct=round(100.0 * float(np.mean(cos_ud <= -0.15)), 2),
            frac_amps_gt_pos0p15_pct=round(100.0 * float(np.mean(cos_ud >= 0.15)), 2),
        ),
        species_stats=species_stats,
        live_1d_vs_3d_layers=live_layers,
    )


def run_test4_address_vs_contents() -> Dict[str, Any]:
    """T4: Cloud Classifier (Address) vs. Actual Reasoning Computation (Contents)."""
    t0 = time.monotonic()
    basis = np.load(HYPERLAB_OUT / "vector_reasoning_cloud/basis.npz")
    clouds = np.load(HYPERLAB_OUT / "cpu_cloud_smoke/cpu_cloud_v1_clouds.npz")
    cm = np.load(HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_cloud_map.npz")
    df_z = np.load(HYPERLAB_OUT / "transition_microscope/transition_xray_v1_deltaf.npz")

    dF_tot = df_z["dF_parent"].astype(np.float64)          # (40, 25, 2048)
    dF_in = df_z["dF_within_parent"].astype(np.float64)    # (40, 25, 2048)
    dF_rt = df_z["dF_route_parent"].astype(np.float64)     # (40, 25, 2048)
    df_z.close()

    # Check survival of actual mind-changing reasoning steps `dF_parent` inside each cloud basis!
    def _surv(V: np.ndarray, U: np.ndarray) -> float:
        return float(np.sum((V @ U) ** 2) / max(float(np.sum(V ** 2)), 1e-30))

    per_layer_surv = []
    principal_angle_summary = []

    for li in range(N_LAYERS):
        p_R = basis["p_R_1D"][li].astype(np.float64)[:, None]
        p_R /= max(np.linalg.norm(p_R), 1e-12)
        V1_R = basis["V_1D_R"][li].astype(np.float64)         # (2048, 32)
        U_R = basis["U_R_3D"][li].astype(np.float64)          # (2048, 256)
        U_env = basis["U_env"][li].astype(np.float64)         # (2048, 256)
        U_cpu = clouds["U_CPU_only"][li].astype(np.float64)   # (2048, 256)
        U_triv = clouds["U_Trivia_only"][li].astype(np.float64)
        U_eng = clouds["U_English_only"][li].astype(np.float64)
        U_RE1024 = cm["U_RE_cloud"][li].astype(np.float64)    # (2048, 1024)

        # Re-orthonormalize each basis cleanly (stored as fp16)
        def _orth(M: np.ndarray) -> np.ndarray:
            Q, _ = np.linalg.qr(M, mode="reduced")
            return Q

        V1_R = _orth(V1_R); U_R = _orth(U_R); U_env = _orth(U_env)
        U_cpu = _orth(U_cpu); U_triv = _orth(U_triv); U_eng = _orth(U_eng)
        U_RE1024 = _orth(U_RE1024)

        df_l = dF_tot[li]
        per_layer_surv.append(dict(
            layer=li,
            p_R_1D_pct=round(100.0 * _surv(df_l, p_R), 3),
            V_1D_R_32_pct=round(100.0 * _surv(df_l, V1_R), 2),
            U_R_3D_32_pct=round(100.0 * _surv(df_l, U_R[:, :32]), 2),
            U_R_3D_256_pct=round(100.0 * _surv(df_l, U_R), 2),
            U_env_256_pct=round(100.0 * _surv(df_l, U_env), 2),
            U_CPU_only_256_pct=round(100.0 * _surv(df_l, U_cpu), 2),
            U_Trivia_only_256_pct=round(100.0 * _surv(df_l, U_triv), 2),
            U_English_only_256_pct=round(100.0 * _surv(df_l, U_eng), 2),
            U_RE_1024_pct=round(100.0 * _surv(df_l, U_RE1024), 2),
            within_in_UR256_pct=round(100.0 * _surv(dF_in[li], U_R), 2),
            route_in_UR256_pct=round(100.0 * _surv(dF_rt[li], U_R), 2),
        ))

        if li in (4, 8, 16, 24, 32):
            # Principal angle cosines between U_R_3D(256) and U_env(256), and between U_R_3D and U_Trivia_only
            s_re = np.linalg.svd(U_R.T @ U_env, compute_uv=False)
            s_rt = np.linalg.svd(U_R.T @ U_triv, compute_uv=False)
            # Cloud center cosines (address geometry!)
            mu_R = basis["mu_R"][li].astype(np.float64); mu_R /= max(np.linalg.norm(mu_R), 1e-12)
            mu_E = basis["mu_E"][li].astype(np.float64); mu_E /= max(np.linalg.norm(mu_E), 1e-12)
            mu_T = basis["mu_T"][li].astype(np.float64); mu_T /= max(np.linalg.norm(mu_T), 1e-12)
            principal_angle_summary.append(dict(
                layer=li,
                cos_muR_muE=round(float(mu_R @ mu_E), 4),
                cos_muR_muT=round(float(mu_R @ mu_T), 4),
                cos_muE_muT=round(float(mu_E @ mu_T), 4),
                UR_vs_Uenv_shared_dims_gt0p7=int(np.sum(s_re > 0.7)),
                UR_vs_Uenv_orth_dims_lt0p2=int(np.sum(s_re < 0.2)),
                UR_vs_Uenv_mean_cos2=round(float(np.mean(s_re ** 2)), 4),
                UR_vs_Utriv_shared_dims_gt0p7=int(np.sum(s_rt > 0.7)),
                UR_vs_Utriv_mean_cos2=round(float(np.mean(s_rt ** 2)), 4),
            ))

    basis.close(); clouds.close(); cm.close()

    # Mean survival across all 40 layers & mid-layers (L08..L31)
    keys = [k for k in per_layer_surv[0].keys() if k != "layer"]
    mean_all40 = {k: round(float(np.mean([r[k] for r in per_layer_surv])), 2) for k in keys}
    mean_mid = {k: round(float(np.mean([r[k] for r in per_layer_surv if 8 <= r["layer"] <= 31])), 2) for k in keys}
    # Compare against random-subspace baseline: k / 2048
    random_baseline = dict(
        k1_pct=round(100.0 * 1 / D_MODEL, 3),
        k32_pct=round(100.0 * 32 / D_MODEL, 2),
        k256_pct=round(100.0 * 256 / D_MODEL, 2),
        k1024_pct=round(100.0 * 1024 / D_MODEL, 2),
    )

    return dict(
        wall_s=round(time.monotonic() - t0, 2),
        random_subspace_baseline=random_baseline,
        dF_survival_mean_all40=mean_all40,
        dF_survival_mean_L08_31=mean_mid,
        principal_angles_and_centers=principal_angle_summary,
    )


def run_test5_6b_error_dissection() -> Dict[str, Any]:
    """T5: Exact 4-way held-out dissection of `y_35B - y_6B` on real 6B checkpoints."""
    t0 = time.monotonic()
    rng = np.random.default_rng(19)
    z0 = np.load(VAULT_DIR / "L00.npz", mmap_mode="r")
    n_tot = int(z0["x_q"].shape[0])
    # Disjoint train (1,024) and held-out test (1,024) token indices
    perm = rng.choice(n_tot, size=2048, replace=False)
    idx_tr = np.sort(perm[:1024])
    idx_te = np.sort(perm[1024:])
    idx_all = np.concatenate([idx_tr, idx_te])

    basis = np.load(HYPERLAB_OUT / "vector_reasoning_cloud/basis.npz")
    df_z = np.load(HYPERLAB_OUT / "transition_microscope/transition_xray_v1_deltaf.npz")
    dF_all = df_z["dF_parent"].astype(np.float64)
    df_z.close()

    probe_layers = [0, 4, 8, 12, 16, 24, 32, 38, 39]
    ckpts = [
        ("arm5_base_6p03B", CKPT_ROOT / "arm5_base_6p03B"),
        ("obs_6b_v8_reanchored", CKPT_ROOT / "obs_6b_v8_reanchored"),
    ]
    out_ckpts: Dict[str, Any] = {}

    for cname, cdir in ckpts:
        if not cdir.exists():
            continue
        rows: List[Dict[str, Any]] = []
        for li in probe_layers:
            if not (cdir / f"L{li:02d}.safetensors").exists():
                continue
            z = np.load(VAULT_DIR / f"L{li:02d}.npz", mmap_mode="r")
            x_all = unpack_int8_g64_np(np.asarray(z["x_q"][idx_all]), np.asarray(z["x_s"][idx_all]))
            y35_all = unpack_int8_g64_np(np.asarray(z["y_moe_q"][idx_all]), np.asarray(z["y_moe_s"][idx_all]))
            t8_i = np.asarray(z["top8_idx"][idx_all], dtype=np.int32)
            t8_w = np.asarray(z["top8_w"][idx_all], dtype=np.float32)

            bks = load_bucketed_layer_cpu(cdir, li)
            y6_all, _, _, _ = forward_bucketed_moe_cpu(x_all, t8_i, t8_w, bks)

            dec = decompose_error_4way_cpu(
                x_all[:1024], y35_all[:1024], y6_all[:1024], t8_i[:1024], t8_w[:1024],
                x_all[1024:], y35_all[1024:], y6_all[1024:], t8_i[1024:], t8_w[1024:],
                ranks=(8, 32, 64, 128),
            )

            # Address vs Contents preservation by 6B on held-out tokens:
            # Does 6B preserve `r_only_hat` (cloud address) better than `dF_parent` (reasoning steps)?
            r_hat = basis["r_only_hat"][li].astype(np.float64)
            r_hat /= max(np.linalg.norm(r_hat), 1e-12)
            y35_te = y35_all[1024:].astype(np.float64)
            y6_te = y6_all[1024:].astype(np.float64)
            a35 = y35_te @ r_hat
            a6 = y6_te @ r_hat
            corr_address = float(np.corrcoef(a35, a6)[0, 1]) if np.std(a35) > 1e-9 and np.std(a6) > 1e-9 else 0.0

            # Project y35_te and y6_te onto the 25-D span of dF_parent[li] (actual mind-changing directions)
            Q_df, _ = np.linalg.qr(dF_all[li].T, mode="reduced")  # (2048, 25)
            p35 = y35_te @ Q_df
            p6 = y6_te @ Q_df
            rel_err_on_dF = math.sqrt(float(np.sum((p35 - p6) ** 2)) / max(float(np.sum(p35 ** 2)), 1e-30))
            cos_on_dF = float(np.sum(p35 * p6) / max(math.sqrt(float(np.sum(p35 ** 2)) * float(np.sum(p6 ** 2))), 1e-30))

            rows.append(dict(
                layer=li,
                **dec,
                address_r_only_corr=round(corr_address, 4),
                contents_dF_rel_err=round(rel_err_on_dF, 4),
                contents_dF_cos=round(cos_on_dF, 4),
            ))

        # Summary means across all 8 layers, early (L00,L04,L08), mid/late (L12..L39)
        def _avg(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return dict(
                rel_err_raw=round(float(np.mean([r["rel_err_raw"] for r in sub_rows])), 4),
                cos_raw=round(float(np.mean([r["cos_raw"] for r in sub_rows])), 4),
                norm_ratio=round(float(np.mean([r["norm_ratio"] for r in sub_rows])), 4),
                step1_scale_pct=round(float(np.mean([r["heldout_4way_sum_to_100"]["step1_global_scale_pct"] for r in sub_rows])), 2),
                step2_lowrank64_pct=round(float(np.mean([r["heldout_4way_sum_to_100"]["step2_rotated_lowrank64_map_pct"] for r in sub_rows])), 2),
                step3_expert_bias_pct=round(float(np.mean([r["heldout_4way_sum_to_100"]["step3_per_expert_bias_pct"] for r in sub_rows])), 2),
                step4_irreducible_pct=round(float(np.mean([r["heldout_4way_sum_to_100"]["step4_irreducible_nonlinear_pct"] for r in sub_rows])), 2),
                full_linear_ub_pct=round(float(np.mean([r["full_linear_map_upper_bound_pct"] for r in sub_rows])), 2),
                address_r_only_corr=round(float(np.mean([r["address_r_only_corr"] for r in sub_rows])), 4),
                contents_dF_cos=round(float(np.mean([r["contents_dF_cos"] for r in sub_rows])), 4),
            )

        out_ckpts[cname] = dict(
            summary_all8=_avg(rows),
            summary_early_L00_08=_avg([r for r in rows if r["layer"] <= 8]),
            summary_midlate_L12_39=_avg([r for r in rows if r["layer"] >= 12]),
            layers=rows,
        )

    basis.close()
    return dict(wall_s=round(time.monotonic() - t0, 2), checkpoints=out_ckpts)


def run_all_tests(*, save: bool = True) -> Dict[str, Any]:
    t_all = time.monotonic()
    print("[cpu_falsify_theory] Loading 3B & 6B neuron masks...", flush=True)
    m_3b = ~np.load(NT_FAST / "importance/Law3_SqrtDC_sp_t8.npz")["drop"].astype(bool)
    t0_6b = _reconstruct_t0_6b_mask()
    arm5_dir = CKPT_ROOT / "arm5_base_6p03B"

    print("[T1] Running Squeezed Orange Dissection (3B & 6B kept vs dropped)...", flush=True)
    t1 = run_test1_squeezed_orange(t0_6b, m_3b)
    print(f"     done in {t1['wall_s']}s | 3B R/T cap={t1['raw_energy_capture_3b']['R_pure']}%/{t1['raw_energy_capture_3b']['T_trivia']}% "
          f"| 6B R/T cap={t1['raw_energy_capture_6b']['R_pure']}%/{t1['raw_energy_capture_6b']['T_trivia']}% "
          f"| freq-matched 3B R/T={t1['top5_deciles_freq_matched']['enrichment_3b_R_over_T']}x, 6B={t1['top5_deciles_freq_matched']['enrichment_6b_R_over_T']}x", flush=True)

    print("[T2] Running Tilted Frame & Sharp-Cliff Detector (global vs local manifold)...", flush=True)
    t2 = run_test2_tilted_frame_and_cliffs(arm5_dir)
    for r in t2["layers"]:
        m_str = ""
        if "manifold_y" in r:
            my = r["manifold_y"]
            m_str = f" | TwoNN(y)={my['twonn_intrinsic_dim']} loc_kNN_rank={my['local_knn_eff_rank_med']} (glob/loc={my['global_to_local_ratio']}x)"
        print(f"     L{r['layer']:02d}: y_effRank={r['y_moe_global']['eff_rank']} plR2={r['y_moe_global']['powerlaw_r2']} "
              f"maxCliff={r['y_moe_global']['max_cliff_ratio']}@{r['y_moe_global']['max_cliff_idx']} "
              f"| dF25_effRank={r['dF_25transitions']['eff_rank']} | Wdn6B_effRank={r['w_down_6b']['eff_rank']}{m_str}", flush=True)

    print("[T3] Running 1D Push vs 3D Rotation Split...", flush=True)
    t3 = run_test3_1d_push_vs_3d_rotate(t0_6b, m_3b, arm5_dir)
    print(f"     done in {t3['wall_s']}s | valleys={len(t3['angle_distribution']['valleys_found'])} "
          f"| p50={t3['angle_distribution']['p50']} p90={t3['angle_distribution']['p90']}", flush=True)
    for r in t3["live_1d_vs_3d_layers"]:
        print(f"     L{r['layer']:02d}: parity={r['parity_1d_plus_3d']:.1e} | E_1D={r['energy_1d_pct']}% E_3D={r['energy_3d_pct']}% "
              f"| cos(y1,x)={r['y1d_cos_with_x_mean']:+.3f} (|.|={r['y1d_abs_cos_with_x_mean']:.3f}) "
              f"vs cos(y3,x)={r['y3d_cos_with_x_mean']:+.3f} (|.|={r['y3d_abs_cos_with_x_mean']:.3f}) "
              f"| y3 in UR256={r['y3d_in_UR256_pct']}% in Uenv256={r['y3d_in_Uenv256_pct']}%", flush=True)

    print("[T4] Running Reasoning Cloud Address vs Contents...", flush=True)
    t4 = run_test4_address_vs_contents()
    m40 = t4["dF_survival_mean_all40"]
    print(f"     done in {t4['wall_s']}s | dF25 survival (40L mean): p_R_1D={m40['p_R_1D_pct']}% "
          f"U_R32={m40['U_R_3D_32_pct']}% U_R256={m40['U_R_3D_256_pct']}% U_env256={m40['U_env_256_pct']}% "
          f"U_CPU256={m40['U_CPU_only_256_pct']}% U_Triv256={m40['U_Trivia_only_256_pct']}% U_RE1024={m40['U_RE_1024_pct']}%", flush=True)

    print("[T5] Running Exact 4-Way Held-Out Dissection of Working 6B Cores (`y_35B - y_6B`)...", flush=True)
    t5 = run_test5_6b_error_dissection()
    for cname, cd in t5["checkpoints"].items():
        s = cd["summary_all8"]
        se = cd["summary_early_L00_08"]
        sl = cd["summary_midlate_L12_39"]
        print(f"     [{cname}] All8: rel={s['rel_err_raw']} cos={s['cos_raw']} | 4-way: "
              f"scale={s['step1_scale_pct']}% + lowrank64={s['step2_lowrank64_pct']}% + expBias={s['step3_expert_bias_pct']}% + irred={s['step4_irreducible_pct']}% "
              f"(fullLinUB={s['full_linear_ub_pct']}%) | addrCorr={s['address_r_only_corr']} dFcos={s['contents_dF_cos']}", flush=True)
        print(f"       Early(L00-08): rel={se['rel_err_raw']} lowrank64={se['step2_lowrank64_pct']}% irred={se['step4_irreducible_pct']}% | "
              f"MidLate(L12-39): rel={sl['rel_err_raw']} lowrank64={sl['step2_lowrank64_pct']}% irred={sl['step4_irreducible_pct']}%", flush=True)

    report = dict(
        total_wall_s=round(time.monotonic() - t_all, 2),
        T1_squeezed_orange=t1,
        T2_tilted_frame_and_cliffs=t2,
        T3_1d_push_vs_3d_rotate=t3,
        T4_address_vs_contents=t4,
        T5_6b_error_dissection=t5,
    )
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_p = OUT_DIR / "report_v1.json"
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[cpu_falsify_theory] Saved full report -> {out_p} ({report['total_wall_s']}s total)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU geometric theory falsification suite.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic ground-truth unit tests.")
    ap.add_argument("--run", action="store_true", help="Run all 5 real-data CPU falsification tests.")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    if args.run:
        run_all_tests(save=True)
    if not args.self_test and not args.run:
        ap.print_help()


if __name__ == "__main__":
    main()
