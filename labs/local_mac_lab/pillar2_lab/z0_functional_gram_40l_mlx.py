#!/usr/bin/env python3
"""
Strict-Z0 (Zero-Token) 40-Layer Functional Gram & Intact-Medoid X-Ray on Apple M5 (`z0_functional_gram_40l_mlx.py`)
===================================================================================================================
Implements Astra's Strict-Z0 Experiment 1 across ALL 40 layers of `Qwen4-35B-A3B`:
  - ZERO text tokens, ZERO prompts, ZERO SGD, ZERO Ridge regression.
  - Uses local read-only `teacher_quarry_nf4/quarry_Lxx.safetensors` + pure BF16 `router_w` from
    `kit/qwen4_backbone_1.81B_bf16.safetensors` (strictly discovery; never exported to standalone checkpoints!).
  - Measures for every layer L=0..39:
      1. Common-expert energy fraction (single shared mean expert f_bar(x)).
      2. Even/Odd parity separation (f+(x) vs f-(x)) & effective ranks (raw, centered, even, odd).
      3. Nearest-neighbor functional cosine & correlation with centered router cosine.
      4. Strict Seed-A -> Held-Out Seed-B & Router-Cone reconstruction of the exact top-8 routed MoE
         using K in {1, 4, 8, 12, 16, 32} INTACT pretrained representatives (functional medoids vs
         router medoids vs matched random control!) with exact probability mass conservation:
             q_c(x) = sum_{e: c(e)=c} p_e(x),   F_hat(x) = sum_c q_c(x) f_{m_c}(x).
      5. NaturalMirror (cap=1.28) needle fraction: how much energy of common vs specialist lives in spikes.
"""
from __future__ import annotations

import argparse
import gc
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


def _eval_all_experts(x: mx.array, gu: mx.array, dn: mx.array, mirror_cap: float = 0.0) -> mx.array:
    """Evaluates all E=256 experts on inputs x [N, D] -> Y [E, N, D] in float32."""
    # gu: [E, 1024, 2048], dn: [E, 2048, 512]
    # Compute in chunks of 32 experts to keep peak Metal memory tiny!
    E = int(gu.shape[0])
    N, D = int(x.shape[0]), int(x.shape[1])
    C = int(gu.shape[1]) // 2
    x_bf = x.astype(gu.dtype)
    outs = []
    for e0 in range(0, E, 32):
        e1 = min(E, e0 + 32)
        gu_c = gu[e0:e1]  # [B, 2C, D]
        dn_c = dn[e0:e1]  # [B, D, C]
        # [B, N, 2C] = x_bf [1, N, D] @ gu_c^T [B, D, 2C]
        h = mx.matmul(x_bf[None, :, :], mx.transpose(gu_c, (0, 2, 1))).astype(mx.float32)
        g = nn.silu(h[:, :, :C])
        if mirror_cap > 0.0:
            c = float(mirror_cap)
            g = mx.where(g > 0.0, c * mx.tanh(g / c), g)
        u = h[:, :, C:]
        act = (g * u).astype(dn_c.dtype)  # [B, N, C]
        y = mx.matmul(act, mx.transpose(dn_c, (0, 2, 1))).astype(mx.float32)  # [B, N, D]
        outs.append(y)
    return mx.concatenate(outs, axis=0)  # [E, N, D] fp32


def _gram_stats(K: np.ndarray) -> Dict[str, float]:
    """Computes exact spectral effective rank, r90/r95/r99, and NN cosine from Gram matrix K [E, E]."""
    K = 0.5 * (K + K.T)
    ev = np.linalg.eigvalsh(K)[::-1]
    ev = np.maximum(ev, 0.0)
    tot = float(ev.sum()) + 1e-18
    p = ev / tot
    p_pos = p[p > 1e-15]
    eff_r = float(math.exp(-float((p_pos * np.log(p_pos)).sum())))
    cs = np.cumsum(p)
    r50 = int(np.searchsorted(cs, 0.50) + 1)
    r90 = int(np.searchsorted(cs, 0.90) + 1)
    r95 = int(np.searchsorted(cs, 0.95) + 1)
    r99 = int(np.searchsorted(cs, 0.99) + 1)

    d = np.sqrt(np.maximum(np.diag(K), 1e-18))
    cos = K / (d[:, None] * d[None, :])
    np.fill_diagonal(cos, -2.0)
    nn_c = cos.max(axis=1)
    return {
        "eff_r": round(eff_r, 2),
        "r50": r50,
        "r90": r90,
        "r95": r95,
        "r99": r99,
        "nn_med": round(float(np.median(nn_c)), 4),
        "nn_p90": round(float(np.percentile(nn_c, 90)), 4),
        "nn_max": round(float(np.max(nn_c)), 4),
    }


def _select_medoids_kmedoids(K: np.ndarray, k: int, n_iter: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point init + PAM/Lloyd medoid refinement purely from Gram matrix K [E, E]."""
    E = K.shape[0]
    diag = np.diag(K)
    # Pairwise squared L2 distance in Hilbert space: ||f_i - f_j||^2 = K_ii + K_jj - 2 K_ij
    dist2 = np.maximum(diag[:, None] + diag[None, :] - 2.0 * K, 0.0)
    if k == 1:
        # Single medoid minimizing total squared distance to all 256 experts!
        m = int(np.argmin(dist2.sum(axis=1)))
        return np.array([m], dtype=np.int64), np.zeros(E, dtype=np.int64)

    # Start with global medoid (best single representative), then greedy farthest-point in Hilbert distance
    medoids = [int(np.argmin(dist2.sum(axis=1)))]
    min_d = dist2[:, medoids[0]].copy()
    for _ in range(k - 1):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, dist2[:, nxt])
    med = np.array(medoids, dtype=np.int64)

    # Iterative exact medoid refinement (zero SGD, purely discrete Voronoi updates!)
    for _ in range(n_iter):
        assign = np.argmin(dist2[:, med], axis=1)
        changed = False
        for c in range(k):
            members = np.where(assign == c)[0]
            if len(members) == 0:
                continue
            sub_d = dist2[np.ix_(members, members)].sum(axis=1)
            best_m = int(members[int(np.argmin(sub_d))])
            if best_m != med[c]:
                med[c] = best_m
                changed = True
        if not changed:
            break
    assign = np.argmin(dist2[:, med], axis=1)
    return med, assign


def _eval_routed_recon(
    x_np: np.ndarray,         # [N, D]
    router_np: np.ndarray,    # [E, D]
    Y_np: np.ndarray,         # [E, N, D]
    med: np.ndarray,          # [K]
    assign: np.ndarray,       # [E] -> 0..K-1
    top_k: int = 8,
) -> Tuple[float, float]:
    """
    Exact top-8 routed MoE vs intact-representative remapping with conserved routing mass:
        F(x) = sum_{e in top8} p_e(x) f_e(x)
        F_hat(x) = sum_{e in top8} p_e(x) f_{med[assign[e]]}(x)
    Returns (mean_cosine, rel_l2_error).
    """
    logits = x_np @ router_np.T  # [N, E]
    top_i = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]  # [N, 8]
    rows = np.arange(x_np.shape[0])[:, None]
    top_v = logits[rows, top_i]
    top_v = top_v - top_v.max(axis=1, keepdims=True)
    p = np.exp(top_v)
    p /= p.sum(axis=1, keepdims=True)  # [N, 8]

    # Exact F(x) and F_hat(x)
    N, D = x_np.shape
    F_true = np.zeros((N, D), dtype=np.float64)
    F_hat = np.zeros((N, D), dtype=np.float64)
    map_e = med[assign]  # [E] -> representative expert ID
    for j in range(top_k):
        ej = top_i[:, j]
        mj = map_e[ej]
        wj = p[:, j : j + 1]
        F_true += wj * Y_np[ej, np.arange(N), :]
        F_hat += wj * Y_np[mj, np.arange(N), :]

    num = np.sum(F_true * F_hat, axis=1)
    den = np.sqrt(np.sum(F_true * F_true, axis=1) * np.sum(F_hat * F_hat, axis=1)) + 1e-18
    cos = float(np.mean(num / den))
    rel = float(np.sqrt(np.sum((F_true - F_hat) ** 2) / (np.sum(F_true ** 2) + 1e-18)))
    return round(cos, 4), round(rel, 4)


def run_xray(layers: List[int], n_half: int = 32, out_path: Path | None = None) -> Dict[str, Any]:
    bb_path = MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors"
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    bb = LazySafetensorsDict(bb_path)

    # Fixed Strict-Z0 synthetic probes: Seed A (selection) vs Seed B (held-out evaluation)
    rng_a = np.random.default_rng(101)
    rng_b = np.random.default_rng(202)
    D = 2048
    u_a = rng_a.standard_normal((n_half, D)).astype(np.float32)
    u_a /= np.linalg.norm(u_a, axis=1, keepdims=True)
    # Scale by sqrt(D) to match unit-RMS post-RMSNorm hidden states (||x||_rms = 1)!
    u_a *= math.sqrt(D)
    X_A_np = np.concatenate([u_a, -u_a], axis=0)  # [2*n_half, D]

    u_b = rng_b.standard_normal((n_half, D)).astype(np.float32)
    u_b /= np.linalg.norm(u_b, axis=1, keepdims=True)
    u_b *= math.sqrt(D)
    X_B_np = np.concatenate([u_b, -u_b], axis=0)  # [2*n_half, D]

    X_A_mx = mx.array(X_A_np)
    X_B_mx = mx.array(X_B_np)

    K_LIST = [1, 4, 8, 12, 16, 32]
    per_layer: Dict[str, Any] = {}
    t_all = time.time()

    print(
        f"{'L':>3s} | {'comm%':>5s} {'even%':>5s} | {'effR':>5s} {'r90':>3s} | {'c_eff':>5s} {'c90':>3s} {'nnC':>5s} {'rCor':>5s} | "
        f"{'K16_iso':>7s} {'K16_rc':>7s} {'R16_rc':>7s} {'Rnd_rc':>7s} | {'K32_rc':>7s} {'mir%':>5s} | {'dt':>4s}",
        flush=True,
    )
    print("-" * 114, flush=True)

    for L in layers:
        t0 = time.time()
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        mx.eval(r_mx)
        R_np = np.array(np.asarray(r_mx), dtype=np.float32, copy=True)  # [256, 2048]
        Rn = R_np / (np.linalg.norm(R_np, axis=1, keepdims=True) + 1e-12)

        # Router-cone synthetic probes (Seed B): 128 probes drawn inside random experts' positive router cones!
        rng_r = np.random.default_rng(1000 + L)
        pick_e = rng_r.choice(256, size=64, replace=False)
        eps_r = rng_r.standard_normal((64, D)).astype(np.float32)
        eps_r /= np.linalg.norm(eps_r, axis=1, keepdims=True)
        # x = normalize(r_e + 0.5 * eps) * sqrt(D) -> strictly inside positive router cone of expert e!
        X_R_np = Rn[pick_e] + 0.5 * eps_r
        X_R_np = (X_R_np / (np.linalg.norm(X_R_np, axis=1, keepdims=True) + 1e-12)) * math.sqrt(D)
        X_R_mx = mx.array(X_R_np)

        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        Y_A_mx = _eval_all_experts(X_A_mx, gu, dn)
        Y_B_mx = _eval_all_experts(X_B_mx, gu, dn)
        Y_R_mx = _eval_all_experts(X_R_mx, gu, dn)
        # Check NaturalMirror (cap=1.28) energy retained on X_R (router-cone probes)
        Y_R_mir = _eval_all_experts(X_R_mx, gu, dn, mirror_cap=1.28)
        mir_ratio = float((mx.sum(Y_R_mir * Y_R_mir) / (mx.sum(Y_R_mx * Y_R_mx) + 1e-12)).item())
        mx.eval(Y_A_mx, Y_B_mx, Y_R_mx)

        Y_A = np.asarray(Y_A_mx, dtype=np.float32)  # [256, 2*n_half, D]
        Y_B = np.asarray(Y_B_mx, dtype=np.float32)
        Y_R = np.asarray(Y_R_mx, dtype=np.float32)

        # Common expert & parity decomposition on Seed A
        mean_A = Y_A.mean(axis=0, keepdims=True)  # [1, N, D]
        tot_e = float(np.sum(Y_A ** 2)) + 1e-18
        comm_e = float(np.sum(mean_A ** 2) * Y_A.shape[0])
        common_frac = comm_e / tot_e

        Y_even = 0.5 * (Y_A[:, :n_half, :] + Y_A[:, n_half:, :])
        Y_odd = 0.5 * (Y_A[:, :n_half, :] - Y_A[:, n_half:, :])
        even_frac = float(np.sum(Y_even ** 2) / (np.sum(Y_even ** 2) + np.sum(Y_odd ** 2) + 1e-18))

        # Exact Functional Grams [256, 256]
        FA = Y_A.reshape(256, -1).astype(np.float64)
        FA_c = (Y_A - mean_A).reshape(256, -1).astype(np.float64)
        K_raw = FA @ FA.T
        K_cen = FA_c @ FA_c.T
        st_raw = _gram_stats(K_raw)
        st_cen = _gram_stats(K_cen)

        FE = Y_even.reshape(256, -1).astype(np.float64)
        FO = Y_odd.reshape(256, -1).astype(np.float64)
        st_even = _gram_stats(FE @ FE.T)
        st_odd = _gram_stats(FO @ FO.T)

        # Centered router Gram & router-to-functional similarity correlation
        Rc = R_np - R_np.mean(axis=0, keepdims=True)
        K_rtr = Rc.astype(np.float64) @ Rc.astype(np.float64).T
        dr = np.sqrt(np.maximum(np.diag(K_rtr), 1e-18))
        df = np.sqrt(np.maximum(np.diag(K_cen), 1e-18))
        C_r = K_rtr / (dr[:, None] * dr[None, :])
        C_f = K_cen / (df[:, None] * df[None, :])
        iu = np.triu_indices(256, k=1)
        r_corr = float(np.corrcoef(C_r[iu], C_f[iu])[0, 1])

        # Router-cone functional Gram on X_R (for comparison)
        FR = Y_R.reshape(256, -1).astype(np.float64)
        K_rc_func = FR @ FR.T

        # Intact Representative Reconstruction (Selected on Seed A -> Evaluated on Held-Out Seed B & Router-Cone X_R!)
        recon: Dict[str, Any] = {}
        rng_ctrl = np.random.default_rng(5000 + L)
        for k in K_LIST:
            # 1) Functional k-medoids (strict Z0 on Seed A!)
            med_f, ass_f = _select_medoids_kmedoids(K_raw, k)
            c_f_iso, e_f_iso = _eval_routed_recon(X_B_np, R_np, Y_B, med_f, ass_f)
            c_f_rc, e_f_rc = _eval_routed_recon(X_R_np, R_np, Y_R, med_f, ass_f)

            # 2) Router spherical k-medoids (pure R_L geometry, 0 forward passes!)
            K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
            med_r, ass_r = _select_medoids_kmedoids(K_rn, k)
            c_r_iso, e_r_iso = _eval_routed_recon(X_B_np, R_np, Y_B, med_r, ass_r)
            c_r_rc, e_r_rc = _eval_routed_recon(X_R_np, R_np, Y_R, med_r, ass_r)

            # 3) Matched random K representatives (control: random medoids + random assignment)
            med_rnd = rng_ctrl.choice(256, size=k, replace=False)
            ass_rnd = rng_ctrl.integers(0, k, size=256)
            c_x_rc, e_x_rc = _eval_routed_recon(X_R_np, R_np, Y_R, med_rnd, ass_rnd)

            recon[str(k)] = {
                "func_iso_cos": c_f_iso, "func_iso_rel": e_f_iso,
                "func_rc_cos": c_f_rc, "func_rc_rel": e_f_rc,
                "rtr_iso_cos": c_r_iso, "rtr_iso_rel": e_r_iso,
                "rtr_rc_cos": c_r_rc, "rtr_rc_rel": e_r_rc,
                "rand_rc_cos": c_x_rc, "rand_rc_rel": e_x_rc,
            }

        dt = time.time() - t0
        row = {
            "L": L,
            "common_frac": round(common_frac, 4),
            "even_frac": round(even_frac, 4),
            "mirror_128_energy": round(mir_ratio, 4),
            "raw": st_raw,
            "cen": st_cen,
            "even": st_even,
            "odd": st_odd,
            "router_func_corr": round(r_corr, 4),
            "recon": recon,
        }
        per_layer[str(L)] = row
        r16 = recon["16"]
        r32 = recon["32"]
        print(
            f"{L:3d} | {common_frac*100:5.1f} {even_frac*100:5.1f} | {st_raw['eff_r']:5.1f} {st_raw['r90']:3d} | "
            f"{st_cen['eff_r']:5.1f} {st_cen['r90']:3d} {st_cen['nn_med']:5.3f} {r_corr:+5.2f} | "
            f"{r16['func_iso_cos']:7.4f} {r16['func_rc_cos']:7.4f} {r16['rtr_rc_cos']:7.4f} {r16['rand_rc_cos']:7.4f} | "
            f"{r32['func_rc_cos']:7.4f} {mir_ratio*100:5.1f} | {dt:4.1f}s",
            flush=True,
        )
        del gu, dn, Y_A_mx, Y_B_mx, Y_R_mx, Y_R_mir, Y_A, Y_B, Y_R
        mx_clear_cache()

    # Band aggregates
    bands = {}
    for bname, lo, hi in [("L00_05", 0, 6), ("L06_15", 6, 16), ("L16_25", 16, 26), ("L26_38", 26, 39), ("L39", 39, 40)]:
        sub = [per_layer[str(L)] for L in layers if lo <= L < hi]
        if not sub:
            continue
        bands[bname] = {
            "common_pct": round(100.0 * sum(x["common_frac"] for x in sub) / len(sub), 2),
            "even_pct": round(100.0 * sum(x["even_frac"] for x in sub) / len(sub), 2),
            "eff_r_raw": round(sum(x["raw"]["eff_r"] for x in sub) / len(sub), 1),
            "eff_r_cen": round(sum(x["cen"]["eff_r"] for x in sub) / len(sub), 1),
            "router_func_corr": round(sum(x["router_func_corr"] for x in sub) / len(sub), 3),
            "K16_func_rc_cos": round(sum(x["recon"]["16"]["func_rc_cos"] for x in sub) / len(sub), 4),
            "K16_rtr_rc_cos": round(sum(x["recon"]["16"]["rtr_rc_cos"] for x in sub) / len(sub), 4),
            "K16_rand_rc_cos": round(sum(x["recon"]["16"]["rand_rc_cos"] for x in sub) / len(sub), 4),
            "K32_func_rc_cos": round(sum(x["recon"]["32"]["func_rc_cos"] for x in sub) / len(sub), 4),
            "mirror_128_pct": round(100.0 * sum(x["mirror_128_energy"] for x in sub) / len(sub), 1),
        }

    print("\n=== BAND SUMMARY (Strict-Z0, 0 text tokens!) ===", flush=True)
    for bname, bs in bands.items():
        print(f"  {bname:8s}: {json.dumps(bs)}", flush=True)
    print(f"Total elapsed: {time.time() - t_all:.1f}s", flush=True)

    payload = {"layers": per_layer, "bands": bands, "elapsed_s": round(time.time() - t_all, 1)}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="0-39")
    ap.add_argument("--n-half", type=int, default=32)
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "out" / "z0_functional_gram_40l.json"))
    args = ap.parse_args()
    if "-" in args.layers:
        a, b = args.layers.split("-", 1)
        ls = list(range(int(a), int(b) + 1))
    else:
        ls = [int(x) for x in args.layers.split(",") if x.strip()]
    run_xray(ls, n_half=args.n_half, out_path=Path(args.out))


if __name__ == "__main__":
    main()
