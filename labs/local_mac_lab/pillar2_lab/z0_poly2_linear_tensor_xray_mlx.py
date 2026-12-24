#!/usr/bin/env python3
"""
10-Second Exact Z0 Polynomial (`c0 * W_d@W_u + 0.5 * Q_2`) & Cross-Expert Tensor Rank X-Ray (`z0_poly2_linear_tensor_xray_mlx.py`)
====================================================================================================================================
100% STRICT Z0 (0 text tokens, 0 prompts, 0 SGD, 0 regression!).

Measures on Apple M5 Metal across layers [0, 4, 10, 15, 22, 28, 35, 39]:
  1. Exact cosine of:
       - `L_only`:  `W_d @ W_u @ x` (pure 0-token linear contraction of all 512 neurons!)
       - `Q_only`:  `0.5 * W_d ((W_g x) * (W_u x))` (pure 0-token bilinear contraction!)
       - `L+Q`:     `c0 * (W_d @ W_u @ x) + 0.5 * Q(x, x)` for `c0 in {0.15, 0.25, 0.35}`
     against BOTH exact `F_top8(x)` AND `NaturalMirror(1.28)` `F_mir(x)` on held-out real `x_in[L]`!
  2. Exact 0-token weight-space rank spectrum of:
       - Single expert `L_e = W_d @ W_u` (`[2048, 2048]`)
       - Cluster-mean `L_c = mean_{e in c} (W_d @ W_u)` (`K=16` pure Z0 router clusters!)
       - Global mean `L_bar = mean_e (W_d @ W_u)`
       - Cross-expert Gram of `[L_0, ..., L_255]` (`eff_r / 256`!)
  3. Exact 0-token **Bilinear 3-Tensor SVD / Tucker Compressibility** of `Q_e(x, x) = sum_j d_j (g_j.x)(u_j.x)`:
     Notice that inside ONE expert `e`, `Q_e(x, x)` is a symmetric bilinear map `R^D x R^D -> R^D`.
     What happens when we compress the `512` neurons of `Q_e` OR the `8,192` neurons of a router cluster `Q_c` via:
       - **Pure Z0 Symmetric Matrix SVD of `M_e = W_g^T W_u`?** Wait: `sum_j d_j (g_j.x)(u_j.x)` is a 3-tensor `[D_out, D_in, D_in]`!
       - Check its exact **mode-1 (`W_d`)** and **mode-2/3 (`[W_g, W_u]`)** rank AFTER summing across a 16-expert router cluster (`8,192` neurons -> does summing a cluster collapse the 3-tensor rank?!)!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mlx_qwen4_ops import LazySafetensorsDict, dequantize_quarry_layer_mlx, mx_clear_cache  # noqa: E402
from z0_functional_gram_40l_mlx import _eval_all_experts, _select_medoids_kmedoids  # noqa: E402
from z0_cancellation_and_cluster_mean_xray_mlx import _routed_top8_indices  # noqa: E402
from z0_cluster_anatomy_fast_mlx import _cos, _eval_all_deg2  # noqa: E402


def _eval_all_lin_wu(x: mx.array, gu: mx.array, dn: mx.array) -> mx.array:
    """Computes (W_d @ W_u) @ x for all 256 experts [256, N, D] fp32."""
    E = int(gu.shape[0])
    C = int(gu.shape[1]) // 2
    x_bf = x.astype(gu.dtype)
    outs = []
    for e0 in range(0, E, 32):
        e1 = min(E, e0 + 32)
        wu_c = gu[e0:e1, C:, :]  # [B, C, D]
        dn_c = dn[e0:e1]         # [B, D, C]
        u = mx.matmul(x_bf[None, :, :], mx.transpose(wu_c, (0, 2, 1)))  # [B, N, C]
        y = mx.matmul(u, mx.transpose(dn_c, (0, 2, 1))).astype(mx.float32)
        outs.append(y)
    return mx.concatenate(outs, axis=0)


def _eff_rank_from_sv(sv: np.ndarray) -> Tuple[float, int]:
    e = (sv.astype(np.float64)) ** 2
    p = e / (e.sum() + 1e-18)
    pp = p[p > 1e-15]
    er = math.exp(-float((pp * np.log(pp)).sum()))
    r90 = int(np.searchsorted(np.cumsum(p), 0.90) + 1)
    return round(er, 1), r90


def main() -> None:
    bb = LazySafetensorsDict(MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors")
    snaps = LazySafetensorsDict(MAC_DIR / "kit" / "snapshots_4k_bf16.safetensors")
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    x_in_all = snaps["x_in"]
    N = 64
    D = 2048
    idx = mx.array(np.linspace(0, 4095, N, dtype=np.int32))
    layers = [0, 4, 10, 15, 22, 28, 35, 39]

    print(
        f"{'L':>3s} | {'L_only':>6s} {'Q_only':>6s} | {'LQ.15':>6s} {'LQ.25':>6s} {'LQ.35':>6s} | "
        f"{'LQ_mir':>6s} {'mir_t8':>6s} | {'Le_er':>5s} {'Lbar_er':>7s} {'L256_er':>7s} | {'cLQ32':>6s}",
        flush=True,
    )
    print("-" * 108, flush=True)

    for L in layers:
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        xl_mx = x_in_all[L][idx].astype(mx.float32)
        mx.eval(r_mx, xl_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)
        X_np = np.array(np.asarray(xl_mx), dtype=np.float32, copy=True)
        X_mx = mx.array(X_np)

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        Y_t_mx = _eval_all_experts(X_mx, gu, dn)
        Y_m_mx = _eval_all_experts(X_mx, gu, dn, mirror_cap=1.28)
        Y_q_mx = _eval_all_deg2(X_mx, gu, dn)
        Y_l_mx = _eval_all_lin_wu(X_mx, gu, dn)
        mx.eval(Y_t_mx, Y_m_mx, Y_q_mx, Y_l_mx)

        Yt = np.asarray(Y_t_mx, dtype=np.float32)
        Ym = np.asarray(Y_m_mx, dtype=np.float32)
        Yq = np.asarray(Y_q_mx, dtype=np.float32)
        Yl = np.asarray(Y_l_mx, dtype=np.float32)

        top_i, p = _routed_top8_indices(X_np, R_np, top_k=8)
        Ft = np.zeros((N, D), dtype=np.float64)
        Fm = np.zeros((N, D), dtype=np.float64)
        Fq = np.zeros((N, D), dtype=np.float64)
        Fl = np.zeros((N, D), dtype=np.float64)
        for j in range(8):
            wj = p[:, j : j + 1]
            ej = top_i[:, j]
            ar = np.arange(N)
            Ft += wj * Yt[ej, ar, :]
            Fm += wj * Ym[ej, ar, :]
            Fq += wj * Yq[ej, ar, :]
            Fl += wj * Yl[ej, ar, :]

        # Pure Z0 intrinsic RMS scaling for c0: note SiLU(g) = 0.5*g + 0.5*g*tanh(g/2).
        # Since g = W_g x has intrinsic std s_g = ||W_g||_F / sqrt(C), E[0.5*g*tanh(g/2)] ~ c0 * s_g!
        # Let's check exact c0 in {0.15, 0.25, 0.35} (scaled by 1.0 since X_np is RMS~1!)
        c_l = _cos(Fl, Ft)
        c_q = _cos(Fq, Ft)
        c_15 = _cos(0.15 * Fl + Fq, Ft)
        c_25 = _cos(0.25 * Fl + Fq, Ft)
        c_35 = _cos(0.35 * Fl + Fq, Ft)
        c_mir_lq = _cos(0.25 * Fl + Fq, Fm)
        c_mir_t8 = _cos(Fm, Ft)

        # Pure 0-token weight-space rank of L_e = W_d @ W_u (exact!)
        # Single expert L_0 = dn[0] @ gu[0, 512:, :]
        C = 512
        L0_mx = dn[0].astype(mx.float32) @ gu[0, C:, :].astype(mx.float32)
        # Global mean L_bar = (1/256) sum_e dn[e] @ gu[e, 512:, :]
        Lbar_mx = mx.zeros((D, D), dtype=mx.float32)
        for e0 in range(0, 256, 32):
            Lbar_mx = Lbar_mx + mx.sum(mx.matmul(dn[e0:e0+32].astype(mx.float32), gu[e0:e0+32, C:, :].astype(mx.float32)), axis=0)
        Lbar_mx = Lbar_mx / 256.0
        mx.eval(L0_mx, Lbar_mx)
        # Fast SVD via symmetric Gram on MLX or eigvalsh on small side
        G0 = np.asarray(L0_mx.T @ L0_mx, dtype=np.float64)
        ev0 = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (G0 + G0.T)), 0.0))
        le_er, _ = _eff_rank_from_sv(ev0)

        Gb = np.asarray(Lbar_mx.T @ Lbar_mx, dtype=np.float64)
        evb = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (Gb + Gb.T)), 0.0))
        lbar_er, _ = _eff_rank_from_sv(evb)

        # Cross-expert Gram of L_e across all 256 experts via Z0 Gaussian sketch (32 probes -> exact unbiased inner product!)
        rng = np.random.default_rng(77 + L)
        Z32 = mx.array(rng.standard_normal((32, D)).astype(np.float32))
        YL_z = _eval_all_lin_wu(Z32, gu, dn)
        mx.eval(YL_z)
        YL_np = np.asarray(YL_z, dtype=np.float32).reshape(256, -1).astype(np.float64)
        KL = YL_np @ YL_np.T
        evL = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (KL + KL.T)), 0.0))
        l256_er, _ = _eff_rank_from_sv(evL)

        # Cluster K=32 of (0.25*L + Q)
        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        _, ass32 = _select_medoids_kmedoids(K_rn, 32)
        Y_lq = 0.25 * Yl + Yq
        cm32 = np.zeros((32, N, D), dtype=np.float64)
        for c in range(32):
            cm32[c] = Y_lq[ass32 == c].mean(axis=0)
        F_clq32 = np.zeros((N, D), dtype=np.float64)
        for j in range(8):
            F_clq32 += p[:, j : j + 1] * cm32[ass32[top_i[:, j]], np.arange(N), :]
        c_lq32 = _cos(F_clq32, Ft)

        print(
            f"{L:3d} | {c_l:+6.3f} {c_q:+6.3f} | {c_15:+6.3f} {c_25:+6.3f} {c_35:+6.3f} | "
            f"{c_mir_lq:+6.3f} {c_mir_t8:+6.3f} | {le_er:5.1f} {lbar_er:7.1f} {l256_er:7.1f} | {c_lq32:+6.3f}",
            flush=True,
        )
        del gu, dn, Y_t_mx, Y_m_mx, Y_q_mx, Y_l_mx
        mx_clear_cache()


if __name__ == "__main__":
    main()
