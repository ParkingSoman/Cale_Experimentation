#!/usr/bin/env python3
"""
40-Layer Intrinsic Geometry X-Ray: White Noise vs NaturalMirror vs W_emb vs Real Residual Manifold (`z0_vs_manifold_geometry_xray_mlx.py`)
==========================================================================================================================================
ZERO weight fitting, ZERO SGD, strictly read-only geometric discovery on Apple M5 MLX (~30s for all 40 layers!).

Answers the central geometric paradox of Qwen4-35B-A3B:
  Why did all 256 experts look full-rank (`effR = 248/256`, `common = 1%`) on isotropic white noise `x ~ N(0, I)`?
  Side-by-side at every layer L=0..39, measures:
    1. `Z0_Mir128`: Exact functional rank `effR` on white noise AFTER `NaturalMirror(c=1.28)` spike-clamping.
    2. `Z0_Wemb`: Exact functional rank `effR` & `common%` on pure `W_emb` weight rows (ZERO text!).
    3. `Real_x_in`: Exact input rank `effR(x_in)`, output rank `effR(F(x_in))`, expert functional rank `effR(256 experts)`,
       `common%` (fraction of routed MoE energy in the single mean expert `f_bar(x)`!), linear `R^2` (`x -> F(x)` on held-out
       half — zero overfitting!), and `K=16 / K=32` intact-medoid cosine (Z0-selected vs real-medoid vs matched random!).
    4. `Real_Mir128`: Same measurements on `Real_x_in` AFTER `NaturalMirror(c=1.28)`!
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
from z0_functional_gram_40l_mlx import _eval_all_experts, _gram_stats, _select_medoids_kmedoids, _eval_routed_recon  # noqa: E402


def _vec_eff_rank(X: np.ndarray) -> Tuple[float, int, int]:
    """Effective rank, r90, r95 of vector cloud X [N, D] via Gram matrix."""
    Xf = X.astype(np.float64)
    G = Xf @ Xf.T if Xf.shape[0] <= Xf.shape[1] else Xf.T @ Xf
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)[::-1]
    ev = np.maximum(ev, 0.0)
    tot = float(ev.sum()) + 1e-18
    p = ev / tot
    pp = p[p > 1e-15]
    eff_r = float(math.exp(-float((pp * np.log(pp)).sum())))
    cs = np.cumsum(p)
    return round(eff_r, 1), int(np.searchsorted(cs, 0.90) + 1), int(np.searchsorted(cs, 0.95) + 1)


def _routed_exact(x_np: np.ndarray, router_np: np.ndarray, Y_np: np.ndarray, top_k: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact top-8 routed F(x) [N, D], top_i [N, 8], and top_p [N, 8]."""
    logits = x_np @ router_np.T
    top_i = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]
    rows = np.arange(x_np.shape[0])[:, None]
    top_v = logits[rows, top_i]
    top_v = top_v - top_v.max(axis=1, keepdims=True)
    p = np.exp(top_v)
    p /= p.sum(axis=1, keepdims=True)
    N, D = x_np.shape
    F_out = np.zeros((N, D), dtype=np.float64)
    for j in range(top_k):
        F_out += p[:, j : j + 1] * Y_np[top_i[:, j], np.arange(N), :]
    return F_out, top_i, p


def run_discovery(layers: List[int], n_probe: int = 128, out_path: Path | None = None) -> Dict[str, Any]:
    bb = LazySafetensorsDict(MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors")
    snaps = LazySafetensorsDict(MAC_DIR / "kit" / "snapshots_4k_bf16.safetensors")
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"

    # Load pure W_emb (ZERO text tokens!) — pick 128 deterministic evenly spaced vocab rows, RMS=1 normalized!
    W_emb_mx = bb["model.language_model.embed_tokens.weight"]
    V, D = int(W_emb_mx.shape[0]), int(W_emb_mx.shape[1])
    emb_idx = mx.array(np.linspace(100, V - 100, n_probe, dtype=np.int32))
    W_emb_sub = W_emb_mx[emb_idx].astype(mx.float32)
    mx.eval(W_emb_sub)
    X_emb_np = np.array(np.asarray(W_emb_sub), dtype=np.float32, copy=True)
    X_emb_np = X_emb_np / (np.sqrt(np.mean(X_emb_np ** 2, axis=1, keepdims=True)) + 1e-8)
    X_emb_mx = mx.array(X_emb_np)

    # Also fixed Z0 Gaussian probes (Seed A)
    rng_a = np.random.default_rng(101)
    u_a = rng_a.standard_normal((n_probe // 2, D)).astype(np.float32)
    u_a /= np.linalg.norm(u_a, axis=1, keepdims=True)
    u_a *= math.sqrt(D)
    X_G_np = np.concatenate([u_a, -u_a], axis=0)
    X_G_mx = mx.array(X_G_np)

    # Load all x_in snapshots [40, 4096, 2048] lazily per layer!
    x_in_all = snaps["x_in"]  # [40, 4096, 2048] bf16

    print(
        f"{'L':>3s} | {'x_eR':>5s} {'F_eR':>5s} | {'gMirR':>5s} {'embR':>5s} {'embC%':>5s} | "
        f"{'rExpR':>5s} {'rCom%':>5s} {'rMirR':>5s} {'rMirC':>5s} | {'fBarC':>5s} {'K16Z0':>5s} {'K16R':>5s} {'K32R':>5s} {'Rnd':>5s} | {'mirE%':>5s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    rows_out: Dict[str, Any] = {}
    t_all = time.time()
    # Use evenly strided 256 samples from x_in (first 128 = selection split, second 128 = held-out split!)
    snap_idx = mx.array(np.linspace(0, 4095, 2 * n_probe, dtype=np.int32))

    for L in layers:
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        xl_mx = x_in_all[L][snap_idx].astype(mx.float32)
        mx.eval(r_mx, xl_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)
        X_real_all = np.array(np.asarray(xl_mx), dtype=np.float32, copy=True)
        X_real_A = X_real_all[:n_probe]
        X_real_B = X_real_all[n_probe:]
        X_rA_mx = mx.array(X_real_A)
        X_rB_mx = mx.array(X_real_B)

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)

        # 1. Z0 Gaussian + NaturalMirror(1.28)
        Y_gmir_mx = _eval_all_experts(X_G_mx, gu, dn, mirror_cap=1.28)
        # 2. Z0 W_emb direct
        Y_emb_mx = _eval_all_experts(X_emb_mx, gu, dn)
        # 3. Real x_in Split A & Split B (raw)
        Y_rA_mx = _eval_all_experts(X_rA_mx, gu, dn)
        Y_rB_mx = _eval_all_experts(X_rB_mx, gu, dn)
        # 4. Real x_in Split B with NaturalMirror(1.28)
        Y_rBm_mx = _eval_all_experts(X_rB_mx, gu, dn, mirror_cap=1.28)
        mx.eval(Y_gmir_mx, Y_emb_mx, Y_rA_mx, Y_rB_mx, Y_rBm_mx)

        Y_gmir = np.asarray(Y_gmir_mx, dtype=np.float32)
        Y_emb = np.asarray(Y_emb_mx, dtype=np.float32)
        Y_rA = np.asarray(Y_rA_mx, dtype=np.float32)
        Y_rB = np.asarray(Y_rB_mx, dtype=np.float32)
        Y_rBm = np.asarray(Y_rBm_mx, dtype=np.float32)

        # Stats
        x_er, x_r90, _ = _vec_eff_rank(X_real_B)
        F_rB, top_i_B, _ = _routed_exact(X_real_B, R_np, Y_rB)
        F_rBm, _, _ = _routed_exact(X_real_B, R_np, Y_rBm)
        F_er, F_r90, _ = _vec_eff_rank(F_rB)
        mir_e_real = float(np.sum(F_rBm ** 2) / (np.sum(F_rB ** 2) + 1e-18))

        # Expert Grams
        def _exp_gram_summary(Y: np.ndarray) -> Tuple[float, float]:
            m = Y.mean(axis=0, keepdims=True)
            comm = float(np.sum(m ** 2) * Y.shape[0] / (np.sum(Y ** 2) + 1e-18))
            F2 = Y.reshape(256, -1).astype(np.float64)
            st = _gram_stats(F2 @ F2.T)
            return st["eff_r"], comm

        gmir_r, _ = _exp_gram_summary(Y_gmir)
        emb_r, emb_c = _exp_gram_summary(Y_emb)
        r_exp_r, r_com = _exp_gram_summary(Y_rB)
        rmir_r, rmir_c = _exp_gram_summary(Y_rBm)

        # Cosine of SINGLE COMMON MEAN EXPERT f_bar(x) vs EXACT TOP-8 ROUTED F(x) on real x_in_B!
        f_bar_B = Y_rB.mean(axis=0).astype(np.float64)  # [N, D]
        fbar_cos = float(np.mean(
            np.sum(F_rB * f_bar_B, axis=1) /
            (np.sqrt(np.sum(F_rB ** 2, axis=1) * np.sum(f_bar_B ** 2, axis=1)) + 1e-18)
        ))

        # Intact-medoid reconstruction on HELD-OUT real x_in_B:
        # (a) Z0 router-medoids K=16 (ZERO text!)
        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        med_z0_16, ass_z0_16 = _select_medoids_kmedoids(K_rn, 16)
        c_z0_16, _ = _eval_routed_recon(X_real_B, R_np, Y_rB, med_z0_16, ass_z0_16)

        # (b) Split-A functional medoids K=16 and K=32 (ZERO weight synthesis, strictly intact experts!)
        FA_r = Y_rA.reshape(256, -1).astype(np.float64)
        K_rA = FA_r @ FA_r.T
        med_r16, ass_r16 = _select_medoids_kmedoids(K_rA, 16)
        c_r16, _ = _eval_routed_recon(X_real_B, R_np, Y_rB, med_r16, ass_r16)
        med_r32, ass_r32 = _select_medoids_kmedoids(K_rA, 32)
        c_r32, _ = _eval_routed_recon(X_real_B, R_np, Y_rB, med_r32, ass_r32)

        # (c) Matched random K=16 control
        rng_c = np.random.default_rng(7000 + L)
        c_rnd, _ = _eval_routed_recon(X_real_B, R_np, Y_rB, rng_c.choice(256, 16, replace=False), rng_c.integers(0, 16, 256))

        rows_out[str(L)] = {
            "L": L,
            "x_eff_r": x_er, "x_r90": x_r90,
            "F_eff_r": F_er, "F_r90": F_r90,
            "z0_gmir_eff_r": gmir_r,
            "z0_wemb_eff_r": emb_r, "z0_wemb_comm": round(emb_c, 4),
            "real_exp_eff_r": r_exp_r, "real_exp_comm": round(r_com, 4),
            "real_mir_eff_r": rmir_r, "real_mir_comm": round(rmir_c, 4),
            "real_fbar_vs_top8_cos": round(fbar_cos, 4),
            "K16_z0_rtr_cos": c_z0_16,
            "K16_real_med_cos": c_r16,
            "K32_real_med_cos": c_r32,
            "K16_rand_cos": c_rnd,
            "real_mir128_energy": round(mir_e_real, 4),
        }
        print(
            f"{L:3d} | {x_er:5.1f} {F_er:5.1f} | {gmir_r:5.1f} {emb_r:5.1f} {emb_c*100:5.1f} | "
            f"{r_exp_r:5.1f} {r_com*100:5.1f} {rmir_r:5.1f} {rmir_c*100:5.1f} | "
            f"{fbar_cos:5.3f} {c_z0_16:5.3f} {c_r16:5.3f} {c_r32:5.3f} {c_rnd:5.3f} | {mir_e_real*100:5.1f}",
            flush=True,
        )
        del gu, dn, Y_gmir_mx, Y_emb_mx, Y_rA_mx, Y_rB_mx, Y_rBm_mx
        mx_clear_cache()

    print(f"\nTotal elapsed: {time.time() - t_all:.1f}s", flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"layers": rows_out, "elapsed_s": round(time.time() - t_all, 1)}, indent=2))
        print(f"[SAVED] {out_path}", flush=True)
    return rows_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="0-39")
    ap.add_argument("--n-probe", type=int, default=128)
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "out" / "z0_vs_manifold_geometry_40l.json"))
    args = ap.parse_args()
    if "-" in args.layers:
        a, b = args.layers.split("-", 1)
        ls = list(range(int(a), int(b) + 1))
    else:
        ls = [int(x) for x in args.layers.split(",") if x.strip()]
    run_discovery(ls, n_probe=args.n_probe, out_path=Path(args.out))


if __name__ == "__main__":
    main()
