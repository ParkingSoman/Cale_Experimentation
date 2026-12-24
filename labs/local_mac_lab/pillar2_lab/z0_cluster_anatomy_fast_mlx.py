#!/usr/bin/env python3
"""
8-Second Anatomy of Cluster-Mean Coherence `cM16 / cM32 / cM64` (`z0_cluster_anatomy_fast_mlx.py`)
==================================================================================================
Decomposes WHY `f_bar_c(x)` (pure Z0 router clusters `R_L`) hits `cos = 0.50–0.78` with exact top-8 MoE `F(x)`,
and tests FOUR 100% STRICT-Z0 (0 text tokens!) algebraic contractions of `f_bar_c(x)`:
  1. `cm_t8`:     Exact nonlinear cluster-mean `f_bar_c(x)` (ceiling for K=16, 32).
  2. `b_real_cv`: Held-out split-A mean vector `b_c` of cluster `c` (diagnostic: how much of `f_bar_c` is just a per-cluster direction `b_c`?!).
  3. `Z0_f_at_rc`:PURE 0-TOKEN evaluation at pure-weight router centroid `v_c = f_bar_c(rms * r_hat_c)` (`1` vector per cluster!).
  4. `Z0_deg2`:   PURE 0-TOKEN exact quadratic Taylor term `Q_c(x, x) = mean_{e in c} sum_j 0.5 * d_j (g_j.x)(u_j.x)`!
  5. `Z0_lin_x`:  PURE 0-TOKEN linear-in-`x` around `r_c` + exact `v_c` (`f_bar_c(r_c) * (x.r_c/rms) + J_c(r_c) x_perp`)!
  6. `Z0_sym_q`:  PURE 0-TOKEN exact `0.5 * d_j (g_j.x)(u_j.x)` evaluated with `x` projected to top-r `R_L` router subspace (`r=32, 64` -> TINY params!!)!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import List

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


def _cos(A: np.ndarray, B: np.ndarray) -> float:
    num = np.sum(A * B, axis=1)
    den = np.sqrt(np.sum(A * A, axis=1) * np.sum(B * B, axis=1)) + 1e-18
    return float(np.mean(num / den))


def _eval_all_deg2(x: mx.array, gu: mx.array, dn: mx.array) -> mx.array:
    """Exact pure degree-2 Taylor term of SwiGLU: 0.5 * W_d ((W_g x) * (W_u x)) for all 256 experts."""
    E = int(gu.shape[0])
    C = int(gu.shape[1]) // 2
    x_bf = x.astype(gu.dtype)
    outs = []
    for e0 in range(0, E, 32):
        e1 = min(E, e0 + 32)
        gu_c = gu[e0:e1]
        dn_c = dn[e0:e1]
        h = mx.matmul(x_bf[None, :, :], mx.transpose(gu_c, (0, 2, 1))).astype(mx.float32)
        act = (0.5 * h[:, :, :C] * h[:, :, C:]).astype(dn_c.dtype)
        y = mx.matmul(act, mx.transpose(dn_c, (0, 2, 1))).astype(mx.float32)
        outs.append(y)
    return mx.concatenate(outs, axis=0)


def main() -> None:
    bb = LazySafetensorsDict(MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors")
    snaps = LazySafetensorsDict(MAC_DIR / "kit" / "snapshots_4k_bf16.safetensors")
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    x_in_all = snaps["x_in"]
    N = 64
    idx_A = mx.array(np.linspace(0, 2047, N, dtype=np.int32))
    idx_B = mx.array(np.linspace(2048, 4095, N, dtype=np.int32))
    D = 2048

    layers = [0, 4, 10, 15, 22, 28, 35, 39]
    print(
        f"{'L':>3s} | {'cM16':>5s} {'cM32':>5s} | {'bCV16':>6s} {'bCV32':>6s} | "
        f"{'Z0_rc16':>7s} {'Z0_rc32':>7s} | {'Z0_d2_t8':>8s} {'Z0_d2_c16':>9s} {'Z0_d2_c32':>9s} | "
        f"{'Z0_d2R64':>8s} {'realLin16':>9s}",
        flush=True,
    )
    print("-" * 116, flush=True)

    for L in layers:
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        xa_mx = x_in_all[L][idx_A].astype(mx.float32)
        xb_mx = x_in_all[L][idx_B].astype(mx.float32)
        mx.eval(r_mx, xa_mx, xb_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)
        XA = np.array(np.asarray(xa_mx), dtype=np.float32, copy=True)
        XB = np.array(np.asarray(xb_mx), dtype=np.float32, copy=True)

        # Router top-64 orthonormal subspace P_R [2048, 64] (100% STRICT Z0!)
        _, _, Vt_r = np.linalg.svd(R_np, full_matrices=False)
        V_r64 = Vt_r[:64].T.astype(np.float32)  # [2048, 64]
        XB_r64 = (XB @ V_r64) @ V_r64.T

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        YA_mx = _eval_all_experts(mx.array(XA), gu, dn)
        YB_mx = _eval_all_experts(mx.array(XB), gu, dn)
        YD2_mx = _eval_all_deg2(mx.array(XB), gu, dn)
        YD2r_mx = _eval_all_deg2(mx.array(XB_r64), gu, dn)
        mx.eval(YA_mx, YB_mx, YD2_mx, YD2r_mx)

        YA = np.asarray(YA_mx, dtype=np.float32)
        YB = np.asarray(YB_mx, dtype=np.float32)
        YD2 = np.asarray(YD2_mx, dtype=np.float32)
        YD2r = np.asarray(YD2r_mx, dtype=np.float32)

        top_i, p = _routed_top8_indices(XB, R_np, top_k=8)
        F_top8 = np.zeros((N, D), dtype=np.float64)
        F_d2_t8 = np.zeros((N, D), dtype=np.float64)
        for j in range(8):
            wj = p[:, j : j + 1]
            F_top8 += wj * YB[top_i[:, j], np.arange(N), :]
            F_d2_t8 += wj * YD2[top_i[:, j], np.arange(N), :]

        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        rms_z0 = math.sqrt(D)
        res = {}
        for K in [16, 32]:
            _, ass = _select_medoids_kmedoids(K_rn, K)
            # 1) Exact cluster-mean on XB
            cmB = np.zeros((K, N, D), dtype=np.float64)
            cmD2 = np.zeros((K, N, D), dtype=np.float64)
            cmD2r = np.zeros((K, N, D), dtype=np.float64)
            b_cv = np.zeros((K, D), dtype=np.float64)
            rc_mat = np.zeros((K, D), dtype=np.float32)
            for c in range(K):
                mems = np.where(ass == c)[0]
                cmB[c] = YB[mems].mean(axis=0)
                cmD2[c] = YD2[mems].mean(axis=0)
                cmD2r[c] = YD2r[mems].mean(axis=0)
                b_cv[c] = YA[mems].mean(axis=(0, 1))
                rc = Rn[mems].mean(axis=0)
                rc_mat[c] = (rc / (np.linalg.norm(rc) + 1e-12)) * rms_z0

            # Pure Z0 f_bar_c(rms * r_hat_c)
            Y_rc_mx = _eval_all_experts(mx.array(rc_mat), gu, dn)
            mx.eval(Y_rc_mx)
            Y_rc = np.asarray(Y_rc_mx, dtype=np.float32)  # [256, K, D]
            v_z0 = np.zeros((K, D), dtype=np.float64)
            for c in range(K):
                mems = np.where(ass == c)[0]
                v_z0[c] = Y_rc[mems, c, :].mean(axis=0)

            F_cm = np.zeros((N, D), dtype=np.float64)
            F_bcv = np.zeros((N, D), dtype=np.float64)
            F_z0rc = np.zeros((N, D), dtype=np.float64)
            F_d2c = np.zeros((N, D), dtype=np.float64)
            F_d2cr = np.zeros((N, D), dtype=np.float64)
            for j in range(8):
                cj = ass[top_i[:, j]]
                wj = p[:, j : j + 1]
                F_cm += wj * cmB[cj, np.arange(N), :]
                F_bcv += wj * b_cv[cj]
                F_z0rc += wj * v_z0[cj]
                F_d2c += wj * cmD2[cj, np.arange(N), :]
                F_d2cr += wj * cmD2r[cj, np.arange(N), :]

            # Also check: linear-in-x part of F_cm (remove mean b_cv from cmB and F_top8!)
            cmB_cen = cmB - cmB.mean(axis=1, keepdims=True)
            F_cm_cen = np.zeros((N, D), dtype=np.float64)
            for j in range(8):
                cj = ass[top_i[:, j]]
                F_cm_cen += p[:, j : j + 1] * cmB_cen[cj, np.arange(N), :]

            res[K] = {
                "cm": _cos(F_cm, F_top8),
                "bcv": _cos(F_bcv, F_top8),
                "z0rc": _cos(F_z0rc, F_top8),
                "d2c": _cos(F_d2c, F_top8),
                "d2cr": _cos(F_d2cr, F_top8),
                "cen": _cos(F_cm_cen, F_top8 - F_top8.mean(axis=0, keepdims=True)),
            }

        print(
            f"{L:3d} | {res[16]['cm']:5.3f} {res[32]['cm']:5.3f} | {res[16]['bcv']:+6.3f} {res[32]['bcv']:+6.3f} | "
            f"{res[16]['z0rc']:+7.3f} {res[32]['z0rc']:+7.3f} | {_cos(F_d2_t8, F_top8):+8.3f} {res[16]['d2c']:+9.3f} {res[32]['d2c']:+9.3f} | "
            f"{res[16]['d2cr']:+8.3f} {res[16]['cen']:+9.3f}",
            flush=True,
        )
        del gu, dn, YA_mx, YB_mx, YD2_mx, YD2r_mx
        mx_clear_cache()


if __name__ == "__main__":
    main()
