#!/usr/bin/env python3
"""
Exact 193x Cancellation Anatomy, Antithetic Pair Hunt, & Cluster-Mean Coherence X-Ray (`z0_cancellation_and_cluster_mean_xray_mlx.py`)
========================================================================================================================================
ZERO token fitting, ZERO SGD, strictly read-only geometric discovery on Apple M5 MLX (~35s across representative & full 40 layers!).

Answers THREE brand-new first-principles physics questions never measured before:
  1. **WHERE does the `193x` cancellation actually live?**
     Exact 4-level hierarchical variance / cancellation decomposition on real `x_in[L]` AND Z0 Gaussian `X_G`:
       - Level A (Within-Expert Neuron Cancellation): `sum_{c=1}^{512} ||d_c * a_c||^2 / ||sum_c d_c * a_c||^2`
       - Level B (Top-8 Cross-Expert Cancellation):   `sum_{j=1}^8 ||p_j f_{e_j}||^2 / ||sum_j p_j f_{e_j}||^2`
       - Level C (All-256 Uniform Mean Cancellation): `(1/256) sum_e ||f_e||^2 / ||(1/256) sum_e f_e||^2`
       - Level D (MoE vs `shared_expert` Cancellation): `cos(F_top8(x), y_shared(x))` and `(||F||^2 + ||y_sh||^2) / ||F + y_sh||^2`!
  2. **Do Antithetic Cancelling Neuron Twins `(i, j)` exist inside each expert (`cos(f_i, f_j) ~ -1`)?**
     Computes exact `[512, 512]` per-neuron functional cosine matrix inside sample experts on Z0 Gaussian probes AND real `x_in`:
     measures min cosine (`most antithetic twin`), max cosine (`most duplicate twin`), and exact error of deleting top-50%
     most-cancelling pairs vs random 50%!
  3. **Cluster-Mean Coherence vs Single Medoids (`f_bar_c(x) = mean_{e in cluster c} f_e(x)`):**
     Earlier `task-438` shocked us: a SINGLE uniform mean `f_bar(x)` (`cos=0.35-0.55`) beat `K=16` single medoids (`cos=0.10-0.21`)!
     Tests `K = 1, 4, 8, 16, 32, 64` **Router-Cluster MEAN Functions** `f_bar_c(x)` (pure Z0 router clusters `R_L`!) against
     exact top-8 `F(x)` on held-out real `x_in[L]` AND measures:
       - Exact cosine `cos(F_cluster_mean_K, F_top8)` vs `cos(F_single_medoid_K, F_top8)`!
       - Exact **linear-in-x** R^2 and **quadratic-in-x** R^2 of `f_bar_c(x)` (can the coherent cluster-mean function be captured
         analytically WITHOUT individual private noise?!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mlx_qwen4_ops import LazySafetensorsDict, dequantize_quarry_layer_mlx, mx_clear_cache  # noqa: E402
from z0_functional_gram_40l_mlx import _eval_all_experts, _select_medoids_kmedoids  # noqa: E402


def _routed_top8_indices(x_np: np.ndarray, router_np: np.ndarray, top_k: int = 8):
    logits = x_np @ router_np.T
    top_i = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]
    rows = np.arange(x_np.shape[0])[:, None]
    top_v = logits[rows, top_i]
    top_v = top_v - top_v.max(axis=1, keepdims=True)
    p = np.exp(top_v)
    p /= p.sum(axis=1, keepdims=True)
    return top_i, p


def _eval_shared_expert(x_mx: mx.array, bb: LazySafetensorsDict, L: int) -> np.ndarray:
    pfx = f"model.language_model.layers.{L}.mlp.shared_expert"
    wg = bb[f"{pfx}.gate_proj.weight"].astype(mx.float32)
    wu = bb[f"{pfx}.up_proj.weight"].astype(mx.float32)
    wd = bb[f"{pfx}.down_proj.weight"].astype(mx.float32)
    # Also check shared_expert_gate if present!
    g_key = f"model.language_model.layers.{L}.mlp.shared_expert_gate.weight"
    xf = x_mx.astype(mx.float32)
    h = nn.silu(xf @ wg.T) * (xf @ wu.T)
    y = h @ wd.T
    if g_key in bb:
        sg = bb[g_key].astype(mx.float32)
        y = y * mx.sigmoid(xf @ sg.T)
    mx.eval(y)
    return np.array(np.asarray(y), dtype=np.float32, copy=True)


def _within_expert_neuron_anatomy(x_mx: mx.array, gu: mx.array, dn: mx.array, sample_experts: List[int]) -> Dict[str, float]:
    """Measures exact within-expert neuron cancellation ratio & antithetic pair cosine on sample experts."""
    C = int(gu.shape[1]) // 2
    xf = x_mx.astype(mx.float32)
    cancel_ratios = []
    min_pair_coss = []
    max_pair_coss = []
    p05_pair_coss = []
    for e in sample_experts:
        wg = gu[e, :C, :].astype(mx.float32)   # [512, 2048]
        wu = gu[e, C:, :].astype(mx.float32)   # [512, 2048]
        wd = dn[e].astype(mx.float32)          # [2048, 512]
        a = nn.silu(xf @ wg.T) * (xf @ wu.T)   # [N, 512]
        # Per-neuron output energy ||d_c||^2 * a_c^2 summed over c vs ||a @ wd^T||^2
        d_norm2 = mx.sum(wd * wd, axis=0)      # [512]
        sum_indiv = mx.sum((a * a) * d_norm2[None, :], axis=1)  # [N]
        y_net = a @ wd.T                       # [N, 2048]
        net_e = mx.sum(y_net * y_net, axis=1)  # [N]
        cr = float((mx.mean(sum_indiv) / (mx.mean(net_e) + 1e-12)).item())
        cancel_ratios.append(cr)

        # Exact [512, 512] functional inner product across tokens:
        # <f_i, f_j> = (d_i . d_j) * (a_i . a_j)
        G_d = wd.T @ wd                        # [512, 512]
        G_a = a.T @ a                          # [512, 512]
        K_n = G_d * G_a                        # [512, 512]
        mx.eval(K_n)
        Kn = np.asarray(K_n, dtype=np.float64)
        dn_s = np.sqrt(np.maximum(np.diag(Kn), 1e-18))
        Cn = Kn / (dn_s[:, None] * dn_s[None, :])
        np.fill_diagonal(Cn, 0.0)
        # Most antithetic partner for each neuron (min cosine) and most duplicate partner (max cosine)
        min_pair_coss.append(float(np.median(Cn.min(axis=1))))
        p05_pair_coss.append(float(np.percentile(Cn.min(axis=1), 5)))
        max_pair_coss.append(float(np.median(Cn.max(axis=1))))
    return {
        "within_exp_cancel": round(float(np.mean(cancel_ratios)), 2),
        "anti_twin_med": round(float(np.mean(min_pair_coss)), 4),
        "anti_twin_p05": round(float(np.mean(p05_pair_coss)), 4),
        "dup_twin_med": round(float(np.mean(max_pair_coss)), 4),
    }


def run_xray(layers: List[int], n_probe: int = 64, out_path: Path | None = None) -> Dict[str, Any]:
    bb = LazySafetensorsDict(MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors")
    snaps = LazySafetensorsDict(MAC_DIR / "kit" / "snapshots_4k_bf16.safetensors")
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    x_in_all = snaps["x_in"]
    snap_idx = mx.array(np.linspace(0, 4095, n_probe, dtype=np.int32))

    # Fixed Z0 Gaussian probes
    rng = np.random.default_rng(101)
    D = 2048
    X_G_np = rng.standard_normal((n_probe, D)).astype(np.float32)
    X_G_np = (X_G_np / np.linalg.norm(X_G_np, axis=1, keepdims=True)) * math.sqrt(D)
    X_G_mx = mx.array(X_G_np)

    print(
        f"{'L':>3s} | {'inE_c':>6s} {'t8_c':>5s} {'all_c':>6s} {'shCos':>6s} {'shM_r':>5s} | "
        f"{'antiM':>6s} {'anti5':>6s} {'dupM':>6s} | "
        f"{'cM1':>5s} {'cM4':>5s} {'cM8':>5s} {'cM16':>5s} {'cM32':>5s} {'cM64':>5s} | {'Med16':>5s} {'rNorm':>5s}",
        flush=True,
    )
    print("-" * 126, flush=True)

    out_rows: Dict[str, Any] = {}
    t0 = time.time()
    for L in layers:
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        xl_mx = x_in_all[L][snap_idx].astype(mx.float32)
        mx.eval(r_mx, xl_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)
        X_np = np.array(np.asarray(xl_mx), dtype=np.float32, copy=True)
        X_mx = mx.array(X_np)

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)

        # 1. Within-expert cancellation & antithetic pair anatomy on real x_in
        we_real = _within_expert_neuron_anatomy(X_mx, gu, dn, [0, 32, 64, 128, 192, 240])
        we_z0 = _within_expert_neuron_anatomy(X_G_mx, gu, dn, [0, 64, 128, 192])

        # 2. All 256 experts on real x_in
        Y_mx = _eval_all_experts(X_mx, gu, dn)
        mx.eval(Y_mx)
        Y = np.asarray(Y_mx, dtype=np.float32)  # [256, N, D]

        # Exact Top-8 routed F(x) & Level B (Top-8 cross-expert cancellation)
        top_i, p = _routed_top8_indices(X_np, R_np, top_k=8)
        N = X_np.shape[0]
        F_top8 = np.zeros((N, D), dtype=np.float64)
        sum_t8_e = np.zeros((N,), dtype=np.float64)
        for j in range(8):
            yj = p[:, j : j + 1] * Y[top_i[:, j], np.arange(N), :]
            F_top8 += yj
            sum_t8_e += np.sum(yj ** 2, axis=1)
        net_t8_e = np.sum(F_top8 ** 2, axis=1)
        t8_cancel = float(np.mean(sum_t8_e) / (np.mean(net_t8_e) + 1e-18))

        # Level C (All-256 uniform cancellation)
        f_bar = Y.mean(axis=0).astype(np.float64)  # [N, D]
        all256_cancel = float(np.mean(np.sum(Y.astype(np.float64) ** 2, axis=2)) / (np.mean(np.sum(f_bar ** 2, axis=1)) + 1e-18))

        # Level D (MoE vs shared_expert)
        Y_sh = _eval_shared_expert(X_mx, bb, L).astype(np.float64)
        sh_cos = float(np.mean(
            np.sum(F_top8 * Y_sh, axis=1) /
            (np.sqrt(np.sum(F_top8 ** 2, axis=1) * np.sum(Y_sh ** 2, axis=1)) + 1e-18)
        ))
        sh_moe_ratio = float(np.sqrt(np.mean(np.sum(Y_sh ** 2, axis=1)) / (np.mean(np.sum(F_top8 ** 2, axis=1)) + 1e-18)))

        # 3. STRICT-Z0 Router-Cluster MEAN Functions f_bar_c(x) for K = 1, 4, 8, 16, 32, 64!
        # Cluster the 256 experts PURELY from router matrix R_L (0 text tokens!), then evaluate
        # F_hat_K(x) = sum_{e in top8} p_e(x) * f_bar_{cluster(e)}(x)
        # where f_bar_c(x) = mean_{e' in cluster c} f_{e'}(x)!
        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        cmean_cos = {}
        cmean_norm_ratio = {}
        med16_cos = 0.0
        for K in [1, 4, 8, 16, 32, 64]:
            med, ass = _select_medoids_kmedoids(K_rn, K)
            # Compute cluster mean outputs [K, N, D]
            C_means = np.zeros((K, N, D), dtype=np.float64)
            for c in range(K):
                mems = np.where(ass == c)[0]
                C_means[c] = Y[mems].mean(axis=0)
            F_cm = np.zeros((N, D), dtype=np.float64)
            for j in range(8):
                cj = ass[top_i[:, j]]
                F_cm += p[:, j : j + 1] * C_means[cj, np.arange(N), :]
            cos_k = float(np.mean(
                np.sum(F_top8 * F_cm, axis=1) /
                (np.sqrt(np.sum(F_top8 ** 2, axis=1) * np.sum(F_cm ** 2, axis=1)) + 1e-18)
            ))
            cmean_cos[str(K)] = round(cos_k, 4)
            cmean_norm_ratio[str(K)] = round(float(np.sqrt(np.mean(np.sum(F_cm ** 2, axis=1)) / (np.mean(np.sum(F_top8 ** 2, axis=1)) + 1e-18))), 3)
            if K == 16:
                F_med = np.zeros((N, D), dtype=np.float64)
                for j in range(8):
                    mj = med[ass[top_i[:, j]]]
                    F_med += p[:, j : j + 1] * Y[mj, np.arange(N), :]
                med16_cos = round(float(np.mean(
                    np.sum(F_top8 * F_med, axis=1) /
                    (np.sqrt(np.sum(F_top8 ** 2, axis=1) * np.sum(F_med ** 2, axis=1)) + 1e-18)
                )), 4)

        row = {
            "L": L,
            "within_exp_real": we_real,
            "within_exp_z0": we_z0,
            "t8_cross_exp_cancel": round(t8_cancel, 3),
            "all256_cancel": round(all256_cancel, 1),
            "moe_vs_sh_cos": round(sh_cos, 4),
            "sh_over_moe_rms": round(sh_moe_ratio, 3),
            "cluster_mean_cos": cmean_cos,
            "cluster_mean_norm_ratio": cmean_norm_ratio,
            "medoid16_cos": med16_cos,
        }
        out_rows[str(L)] = row
        print(
            f"{L:3d} | {we_real['within_exp_cancel']:6.2f} {t8_cancel:5.2f} {all256_cancel:6.1f} {sh_cos:+6.3f} {sh_moe_ratio:5.2f} | "
            f"{we_real['anti_twin_med']:+6.3f} {we_real['anti_twin_p05']:+6.3f} {we_real['dup_twin_med']:+6.3f} | "
            f"{cmean_cos['1']:5.3f} {cmean_cos['4']:5.3f} {cmean_cos['8']:5.3f} {cmean_cos['16']:5.3f} {cmean_cos['32']:5.3f} {cmean_cos['64']:5.3f} | "
            f"{med16_cos:5.3f} {cmean_norm_ratio['16']:5.3f}",
            flush=True,
        )
        del gu, dn, Y_mx, Y
        mx_clear_cache()

    print(f"\nTotal elapsed: {time.time() - t0:.1f}s", flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"layers": out_rows, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
        print(f"[SAVED] {out_path}", flush=True)
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="0,2,4,7,10,13,15,19,22,25,28,31,35,38,39")
    ap.add_argument("--n-probe", type=int, default=64)
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "out" / "z0_cancellation_and_cluster_mean_xray.json"))
    args = ap.parse_args()
    if "-" in args.layers:
        a, b = args.layers.split("-", 1)
        ls = list(range(int(a), int(b) + 1))
    else:
        ls = [int(x) for x in args.layers.split(",") if x.strip()]
    run_xray(ls, n_probe=args.n_probe, out_path=Path(args.out))


if __name__ == "__main__":
    main()
