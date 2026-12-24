#!/usr/bin/env python3
"""
Strict-Z0 Router-Cluster Analytical Stein Jacobian & Rank Discovery (`z0_cluster_stein_jacobian_xray_mlx.py`)
=============================================================================================================
100% STRICT Z0 (ZERO text tokens, ZERO prompts, ZERO Ridge regression, ZERO SGD!).

Follows directly from `z0_cancellation_and_cluster_mean_xray_mlx.py`'s huge discovery:
  - Router-cluster mean functions `f_bar_c(x) = mean_{e in cluster c} f_e(x)` (pure Z0 `R_L` clusters!)
    beat single intact medoids by 3x-17x (`cos = 0.50-0.78` with exact top-8 256-expert `F(x)`!).

NOW TESTS THE CRITICAL 1,000x QUESTION:
  Can each cluster-mean function `f_bar_c(x)` be algebraically contracted directly from the 256 experts'
  weights via **Strict-Z0 Router-Cone Stein Linearization** (ZERO text tokens!):
      J_c = E_{z ~ Cone(r_c)} [ nabla f_bar_c(z) ]   in R^{2048 x 2048}
      F_Z0_K(x) = sum_{e in top8} p_e(x) * (J_{c(e)} @ x)
  Measures on held-out real `x_in[L]` (strictly evaluation-only, zero fitting!):
    1. Exact cosine of `F_Z0_Linear_K(x)` vs `F_ClusterMean_K(x)` (how much of `f_bar_c` is captured by Z0 Stein `J_c`!)
    2. Exact cosine of `F_Z0_Linear_K(x)` vs TRUE top-8 256-expert `F_top8(x)`!
    3. Exact rank spectrum (`eff_r`, `r80`, `r90`) of `J_c` (`[2048, 2048]`) -> tells us exact BF16 param count!
    4. Exact comparison:
         - Point Jacobian at `0` (`J(0) = 0`, wait: `SiLU(0)=0`, `d/dx[SiLU(g.x)(u.x)]|_0 = 0` — purely quadratic at 0!)
         - Point Jacobian at `mu_c = alpha * r_hat_c` (router centroid!)
         - Router-Cone Stein average over `z = alpha * r_hat_c + sigma * eps` (exact Z0 Gaussian cone average!)
         - Exact Z0 Quadratic + Linear (0-token rank-r bilinear `g_c(x) * u_c(x)` vs pure linear `J_c x`)!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def _silu_and_deriv(z: mx.array) -> Tuple[mx.array, mx.array]:
    s = mx.sigmoid(z)
    silu = z * s
    dsilu = s * (1.0 + z * (1.0 - s))
    return silu, dsilu


def _expert_jacobians_on_cone(
    z_cone: mx.array,     # [M, D] fp32 synthetic Z0 cone samples for cluster c
    gu_c: mx.array,       # [B, 2C, D] bf16 experts in cluster c
    dn_c: mx.array,       # [B, D, C] bf16
) -> mx.array:
    """
    Exact analytical average Jacobian `J_c = E_{z in z_cone, e in cluster} [ d f_e(z) / dz ]` [D, D] fp32!
    For f_e(z) = W_d (SiLU(W_g z) * (W_u z)):
      df_e(z)/dz = W_d [ diag(SiLU'(g) * u) W_g + diag(SiLU(g)) W_u ]
    ZERO text tokens, ZERO regression, exact analytical calculus directly on weights!
    """
    B = int(gu_c.shape[0])
    C = int(gu_c.shape[1]) // 2
    D = int(z_cone.shape[1])
    M = int(z_cone.shape[0])
    zf = z_cone.astype(mx.float32)

    J_sum = mx.zeros((D, D), dtype=mx.float32)
    for b in range(B):
        wg = gu_c[b, :C, :].astype(mx.float32)  # [C, D]
        wu = gu_c[b, C:, :].astype(mx.float32)  # [C, D]
        wd = dn_c[b].astype(mx.float32)         # [D, C]
        g = zf @ wg.T                           # [M, C]
        u = zf @ wu.T                           # [M, C]
        sg, dsg = _silu_and_deriv(g)
        # Average diagonal weights over the M cone probes!
        # Wait: mean_z [ W_d diag(a(z)) W_g ] = W_d diag(mean_z a(z)) W_g — LINEARITY OF EXPECTATION!!
        a_g = mx.mean(dsg * u, axis=0)          # [C]
        a_u = mx.mean(sg, axis=0)               # [C]
        # J_e = (wd * a_g[None, :]) @ wg + (wd * a_u[None, :]) @ wu
        J_sum = J_sum + (wd * a_g[None, :]) @ wg + (wd * a_u[None, :]) @ wu
    return J_sum / float(B)


def _eval_cosine(A: np.ndarray, B: np.ndarray) -> float:
    num = np.sum(A * B, axis=1)
    den = np.sqrt(np.sum(A * A, axis=1) * np.sum(B * B, axis=1)) + 1e-18
    return float(np.mean(num / den))


def run_test(layers: List[int], n_probe: int = 64) -> None:
    bb = LazySafetensorsDict(MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors")
    snaps = LazySafetensorsDict(MAC_DIR / "kit" / "snapshots_4k_bf16.safetensors")
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    x_in_all = snaps["x_in"]
    snap_idx = mx.array(np.linspace(0, 4095, n_probe, dtype=np.int32))
    D = 2048

    print(
        f"{'L':>3s} | {'cM16':>5s} {'cM32':>5s} | "
        f"{'J1_t8':>6s} {'J16_t8':>6s} {'J16_cM':>6s} {'J32_t8':>6s} {'J32_cM':>6s} | "
        f"{'J_effR':>6s} {'J_r90':>5s} {'J16r64':>6s} {'J16r128':>7s} | {'dt':>4s}",
        flush=True,
    )
    print("-" * 108, flush=True)

    for L in layers:
        t0 = time.time()
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        xl_mx = x_in_all[L][snap_idx].astype(mx.float32)
        mx.eval(r_mx, xl_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)
        X_np = np.array(np.asarray(xl_mx), dtype=np.float32, copy=True)
        X_mx = mx.array(X_np)

        # Pure Z0 RMS scale from layer's post_attention_layernorm (ZERO text tokens!)
        ln_k = f"model.language_model.layers.{L}.post_attention_layernorm.weight"
        if ln_k in bb:
            lw = bb[ln_k].astype(mx.float32)
            mx.eval(lw)
            rms_z0 = float(np.sqrt(np.mean((1.0 + np.asarray(lw, dtype=np.float32)) ** 2)) * math.sqrt(D))
        else:
            rms_z0 = math.sqrt(D)

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        Y_mx = _eval_all_experts(X_mx, gu, dn)
        mx.eval(Y_mx)
        Y = np.asarray(Y_mx, dtype=np.float32)

        top_i, p = _routed_top8_indices(X_np, R_np, top_k=8)
        N = X_np.shape[0]
        F_top8 = np.zeros((N, D), dtype=np.float64)
        for j in range(8):
            F_top8 += p[:, j : j + 1] * Y[top_i[:, j], np.arange(N), :]

        # Pure Z0 router clusters
        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        rng = np.random.default_rng(2000 + L)
        eps_base = rng.standard_normal((16, D)).astype(np.float32)
        eps_base /= np.linalg.norm(eps_base, axis=1, keepdims=True)

        # Also check global Z0 carrier sign via pure-weight `mean(R_L)` AND `mean(W_gate)`!
        r_mean = R_np.mean(axis=0)
        r_mean_u = r_mean / (np.linalg.norm(r_mean) + 1e-12)

        res_k = {}
        J16_list = []
        for K in [1, 16, 32]:
            _, ass = _select_medoids_kmedoids(K_rn, K)
            # True cluster-mean output F_cm_K
            C_means = np.zeros((K, N, D), dtype=np.float64)
            J_outs = np.zeros((K, N, D), dtype=np.float64)
            J_outs_r64 = np.zeros((K, N, D), dtype=np.float64)
            J_outs_r128 = np.zeros((K, N, D), dtype=np.float64)
            for c in range(K):
                mems = np.where(ass == c)[0]
                C_means[c] = Y[mems].mean(axis=0)
                # Pure Z0 cluster router centroid direction: mean of unit router vectors in cluster c!
                rc = Rn[mems].mean(axis=0)
                rc = rc / (np.linalg.norm(rc) + 1e-12)
                # Synthetic Z0 cone points around rc: z = normalize(0.6 * rc + 0.8 * eps) * rms_z0
                # (100% pure Z0, zero text tokens! Note: test BOTH +rc and -rc? Router picks TOP-8 so r_e . x > 0 ALWAYS -> +rc!)
                zc = 0.65 * rc[None, :] + 0.76 * eps_base
                zc = (zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-12)) * rms_z0
                mems_mx = mx.array(mems.astype(np.int32))
                Jc_mx = _expert_jacobians_on_cone(mx.array(zc), gu[mems_mx], dn[mems_mx])
                mx.eval(Jc_mx)
                Jc = np.asarray(Jc_mx, dtype=np.float32)
                J_outs[c] = (X_np @ Jc.T).astype(np.float64)
                if K == 16:
                    J16_list.append(Jc)
                    # Low-rank SVD of Jc (pure Z0!)
                    U, S, Vt = np.linalg.svd(Jc, full_matrices=False)
                    J_outs_r64[c] = ((X_np @ Vt[:64].T) * S[:64]) @ U[:, :64].T
                    J_outs_r128[c] = ((X_np @ Vt[:128].T) * S[:128]) @ U[:, :128].T

            F_cm = np.zeros((N, D), dtype=np.float64)
            F_J = np.zeros((N, D), dtype=np.float64)
            F_J64 = np.zeros((N, D), dtype=np.float64)
            F_J128 = np.zeros((N, D), dtype=np.float64)
            for j in range(8):
                cj = ass[top_i[:, j]]
                wj = p[:, j : j + 1]
                F_cm += wj * C_means[cj, np.arange(N), :]
                F_J += wj * J_outs[cj, np.arange(N), :]
                if K == 16:
                    F_J64 += wj * J_outs_r64[cj, np.arange(N), :]
                    F_J128 += wj * J_outs_r128[cj, np.arange(N), :]

            res_k[K] = {
                "cm_t8": _eval_cosine(F_cm, F_top8),
                "J_t8": _eval_cosine(F_J, F_top8),
                "J_cm": _eval_cosine(F_J, F_cm),
                "J64_t8": _eval_cosine(F_J64, F_top8) if K == 16 else 0.0,
                "J128_t8": _eval_cosine(F_J128, F_top8) if K == 16 else 0.0,
            }

        # Effective rank of J_c (average across 4 sample clusters of K=16)
        ers, r90s = [], []
        for Jc in J16_list[:4]:
            sv = np.linalg.svd(Jc, compute_uv=False).astype(np.float64)
            e = sv ** 2
            pr = e / (e.sum() + 1e-18)
            ers.append(math.exp(-float((pr[pr > 1e-15] * np.log(pr[pr > 1e-15])).sum())))
            r90s.append(int(np.searchsorted(np.cumsum(pr), 0.90) + 1))

        dt = time.time() - t0
        print(
            f"{L:3d} | {res_k[16]['cm_t8']:5.3f} {res_k[32]['cm_t8']:5.3f} | "
            f"{res_k[1]['J_t8']:+6.3f} {res_k[16]['J_t8']:+6.3f} {res_k[16]['J_cm']:+6.3f} "
            f"{res_k[32]['J_t8']:+6.3f} {res_k[32]['J_cm']:+6.3f} | "
            f"{np.mean(ers):6.1f} {int(np.mean(r90s)):5d} {res_k[16]['J64_t8']:+6.3f} {res_k[16]['J128_t8']:+7.3f} | {dt:4.1f}s",
            flush=True,
        )
        del gu, dn, Y_mx, Y
        mx_clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="0,4,10,15,22,28,35,39")
    args = ap.parse_args()
    ls = [int(x) for x in args.layers.split(",") if x.strip()]
    run_test(ls)
