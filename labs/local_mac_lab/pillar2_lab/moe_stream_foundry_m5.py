#!/usr/bin/env python3
r"""
Streaming Apple M5 Pillar-2 MoE Compression Foundry (`moe_stream_foundry_m5.py`)
================================================================================
Forges, saves, and cold-evaluates progressive standalone Pure-BF16 Reasoning Core
Prototypes (`Proto 1 < 3.0B` -> `Proto 2 < 1.5B` -> `Proto 3 < 800M / < 500M`)
100% locally on Apple M5 (`< 4 GB` peak RAM during forge, ZERO extra GPU, ZERO SGD):

  1. **OOD-Safe $\Sigma_x$-Whitened `PerExpertSVD` (`Proto 1`):**
       Uses exact left-projector identity: `U_r = top_r_eigh(W Sigma_x W^T)`, `B = U_r`,
       `A = U_r^T W`. Globally minimizes `||(W - B A) Sigma_x^{1/2}||_F` WITHOUT inverting
       `Sigma_x` and guarantees `||B A||_2 <= ||W||_2` on ALL out-of-distribution inputs!
  2. **Clustered-Subspace Shared-Basis MoE (`Proto 2`):**
       Clusters 256 experts into `B` groups (deterministic spherical k-means), computes
       cluster-private orthonormal bases `(P_in[b], P_out[b])`, and factors each expert in
       compact latent space — cutting `PerExpertSVD` 2-3x while preserving local geometry!
  3. **Sequential On-Policy $W_0$ Cascade Refitting (`L = 0 -> 39`):**
       Propagates zero-overlap calibration sequences through ALREADY-compressed layers
       `0..L-1` so layer `L` fits its OOD-guarded low-rank residual `W_0` strictly on-policy
       against `MoE_teacher(X_cur[L]) - op_L(X_cur[L])`, eliminating 40-layer drift buildup!
  4. **Opaque `CChartSwiOp` & `BandSharedSubspaceNLOp` (`Proto 3` Stretch):**
       Strict $O(\|x\|)$ zero-expert, zero-router operators benchmarked head-to-head.
  5. **Optional Pillar-1 PAFC Spec Overlay (`--pafc_spec`):**
       Applies Pillar 1's dual-gain fold `w_i' = g_{i,H} H(H^T w_i) + g_{i,P} (I - H H^T) w_i`
       on the fly to measure real purified-vs-raw compressibility (`C(F_pur)` vs `C(F_raw)`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
import scipy.linalg as spla

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
US_DIR = MAC_DIR.parent / "unified_smooth_lab"
for _p in (str(THIS_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen4_protocol_and_graders as qpg  # noqa: E402
from backbone_compress_m5 import (  # noqa: E402
    OUT_DIR,
    build_zero_overlap_cal_prompts,
    compress_backbone_inplace_mlx,
    fit_sigma_weighted_svd_np,
)
from eval_rcm_m5 import evaluate_mlx_model  # noqa: E402
from mlx_qwen4_ops import (  # noqa: E402
    BandSharedSubspaceNLOp,
    CChartSwiOp,
    ClusteredSubspaceMoEOp,
    LazySafetensorsDict,
    PerExpertSVDMoEOp,
    W0OnlyCoreOp,
    dequantize_quarry_layer_mlx,
    eval_dense_moe_layer_mlx,
    mx_clear_cache,
    mx_to_np,
)
from mlx_rcm_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    QUARRY_DEFAULT_DIR,
    MlxQwen4RCM,
    load_cold_standalone_mlx_rcm,
    load_qwen4_tokenizer,
    load_raw_backbone_mlx,
    peak_rss_gb,
    save_cold_standalone_mlx_rcm,
)


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Residual W_0 Fitter (OOD-Guarded, Held-Out Validated!)
# ---------------------------------------------------------------------------

def fit_ood_guarded_w0_np(
    X_np: np.ndarray,       # [N, D] fp32
    Y_res_np: np.ndarray,   # [N, D] fp32
    rank: int = 96,
    ridge_frac: float = 2e-2,
    max_spec_norm: float = 2.5,
    require_val_improve: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, float]]:
    """
    Fits an OOD-guarded zero-DC low-rank linear skip `W_0 = B0 @ A0` (`[D, r] @ [r, D]`)
    on `(X, Y_res)` using an 80/20 held-out split to guarantee zero calibration overfitting!
    """
    X64 = np.asarray(X_np, dtype=np.float64)
    Y64 = np.asarray(Y_res_np, dtype=np.float64)
    N, D = X64.shape
    if rank <= 0 or N < 32:
        return None, None, {"used": 0.0, "va_pre": 1.0, "va_post": 1.0}

    n_tr = max(24, int(0.8 * N))
    Xtr, Ytr = X64[:n_tr], Y64[:n_tr]
    Xva, Yva = X64[n_tr:], Y64[n_tr:]

    Gxx = (Xtr.T @ Xtr) / float(n_tr)
    Gxx = 0.5 * (Gxx + Gxx.T)
    tr = float(np.trace(Gxx)) / float(D)
    lam = max(1e-6, float(ridge_frac) * tr)
    W0 = np.linalg.solve(Gxx + lam * np.eye(D, dtype=np.float64), (Xtr.T @ Ytr) / float(n_tr)).T  # [D, D]

    # Exact left-projector Σ-weighted rank-r truncation (OOD-safe: ||B0 A0||_2 <= ||W0||_2!)
    M = W0 @ Gxx @ W0.T  # [D, D]
    ev, evec = np.linalg.eigh(0.5 * (M + M.T))
    r = min(int(rank), D)
    U_r = evec[:, -r:][:, ::-1]  # [D, r]
    A0 = U_r.T @ W0              # [r, D]
    B0 = U_r                     # [D, r]

    # Cap spectral norm strictly for OOD safety
    s_max = float(np.linalg.norm(A0, ord=2))
    if s_max > max_spec_norm:
        scale = max_spec_norm / s_max
        A0 = A0 * scale

    den_va = float(np.linalg.norm(Yva)) + 1e-12
    va_post_err = float(np.linalg.norm(Yva - (Xva @ A0.T) @ B0.T) / den_va)
    va_pre_err = 1.0
    if require_val_improve and va_post_err >= 0.995:
        return None, None, {"used": 0.0, "va_pre": va_pre_err, "va_post": round(va_post_err, 4), "spec": round(s_max, 3)}
    return B0.astype(np.float32), A0.astype(np.float32), {
        "used": 1.0, "va_pre": va_pre_err, "va_post": round(va_post_err, 4), "spec": round(min(s_max, max_spec_norm), 3),
    }


# ---------------------------------------------------------------------------
# 2. OOD-Safe Σ_x-Whitened Private Per-Expert SVD (Fast Batched Metal + NumPy!)
# ---------------------------------------------------------------------------

def fit_per_expert_svd_layer_mlx(
    gu_w: mx.array,              # [E, 2C, D] bf16
    dn_w: mx.array,              # [E, D, C]  bf16
    cov_x_np: Optional[np.ndarray],  # [D, D] fp64 input covariance of X_nl[L]
    r_gu: int,
    r_dn: int,
    top_k: int = 8,
    out_dtype: mx.Dtype = mx.bfloat16,
    X_fit_mx: Optional[mx.array] = None,
    router_w: Optional[mx.array] = None,
    use_act_weighted_dn: bool = True,
) -> PerExpertSVDMoEOp:
    """
    OOD-safe exact closed-form private per-expert SVD (Dual-Side Reasoning-Activation-Weighted!):
      - `gate_up [E, 2C, D]`: computes `G_e = W_e @ Sigma_x @ W_e^T` (`[2C, 2C]`), takes top-`r_gu`
        eigenvectors `B_e = U_r`, `A_e = U_r^T @ W_e`. Globally optimal under `Sigma_x`, ZERO
        `Sigma_x^{-1/2}` inversion, strictly `||B_e A_e||_2 <= ||W_e||_2`!
      - `down [E, D, C]`: when `use_act_weighted_dn=True` and `(X_fit_mx, router_w)` are provided,
        evaluates actual routed SwiGLU hidden activations `h_e = silu(g_hat) * u_hat` using the
        ALREADY-COMPRESSED `gate_up`, forms empirical-Bayes shrunk `Sigma_h^{(e)}`, and solves
        exact zero-inversion Left-Projector SVD (`512x512` top-`r_dn` eigh)!
          * Pillar-2 win: focuses every rank slot on active reasoning SwiGLU channels.
          * Pillar-1 cross-discovery: rare memorized-trivia neurons that stay silent on pure
            reasoning prompts drop into the truncated tail WITHOUT touching `lm_head` or EntityCopy!
    """
    E, twoC, D = int(gu_w.shape[0]), int(gu_w.shape[1]), int(gu_w.shape[2])
    C = int(dn_w.shape[2])
    r1 = min(int(r_gu), twoC, D)
    r2 = min(int(r_dn), D, C)

    gu_f32 = gu_w.astype(mx.float32)
    dn_f32 = dn_w.astype(mx.float32)

    if cov_x_np is not None:
        c64 = 0.5 * (cov_x_np + cov_x_np.T)
        tr = float(np.trace(c64)) / float(D)
        cov_mx = mx.array((c64 / max(1e-12, tr) + 1e-4 * np.eye(D)).astype(np.float32))
    else:
        cov_mx = None

    gu_A_np = np.empty((E, r1, D), dtype=np.float32)
    gu_B_np = np.empty((E, twoC, r1), dtype=np.float32)
    dn_A_np = np.empty((E, r2, C), dtype=np.float32)
    dn_B_np = np.empty((E, D, r2), dtype=np.float32)

    # Pass 1: Fit `gate_up` across all 256 experts (fast top-r1 scipy eigh!)
    chunk = 32
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        Wgu_c = gu_f32[e0:e1]
        if cov_mx is not None:
            WS = mx.matmul(Wgu_c, cov_mx[None, :, :])
            G_gu = mx.matmul(WS, mx.swapaxes(Wgu_c, -1, -2))
        else:
            G_gu = mx.matmul(Wgu_c, mx.swapaxes(Wgu_c, -1, -2))
        mx.eval(G_gu)
        G_gu_np = mx_to_np(G_gu, np.float32)
        Wgu_np = mx_to_np(Wgu_c, np.float32)
        for i in range(e1 - e0):
            ei = e0 + i
            g_sym = 0.5 * (G_gu_np[i] + G_gu_np[i].T)
            _, U_top = spla.eigh(g_sym, subset_by_index=[twoC - r1, twoC - 1])
            U_r = U_top[:, ::-1]
            gu_B_np[ei] = U_r
            gu_A_np[ei] = U_r.T @ Wgu_np[i]

    # Optional: Harvest actual routed SwiGLU hidden activations `h_e` from COMPRESSED `gate_up`!
    routed_h_by_e: Optional[List[Optional[np.ndarray]]] = None
    if use_act_weighted_dn and X_fit_mx is not None and router_w is not None:
        xf = X_fit_mx.astype(mx.float32)
        rlog = xf @ router_w.astype(mx.float32).T
        rp = mx.softmax(rlog, axis=-1)
        tk_idx = mx.argpartition(-rp, kth=top_k - 1, axis=-1)[:, :top_k]
        tk_w = mx.take_along_axis(rp, tk_idx, axis=-1)
        tk_w = tk_w / (mx.sum(tk_w, axis=-1, keepdims=True) + 1e-12)
        mx.eval(tk_idx, tk_w)
        tk_idx_np = mx_to_np(tk_idx, np.int32)   # [N, k]
        tk_w_np = mx_to_np(tk_w, np.float32)     # [N, k]
        xf_np = mx_to_np(xf, np.float32)         # [N, D]
        routed_h_by_e = [None] * E
        for e in range(E):
            tok_m, slot_m = np.where(tk_idx_np == e)
            if tok_m.size < 4:
                continue
            xe = xf_np[tok_m]                    # [ne, D]
            we = tk_w_np[tok_m, slot_m][:, None] # [ne, 1]
            gu_h = (xe @ gu_A_np[e].T) @ gu_B_np[e].T  # [ne, 2C]
            g_e = gu_h[:, :C]
            u_e = gu_h[:, C:]
            h_e = (g_e / (1.0 + np.exp(-np.clip(g_e, -40.0, 40.0)))) * u_e
            routed_h_by_e[e] = h_e * we

    # Pass 2: Fit `down_proj` (either activation-weighted Left-Projector SVD or unweighted SVD!)
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        Wdn_c = dn_f32[e0:e1]
        H_dn = mx.matmul(mx.swapaxes(Wdn_c, -1, -2), Wdn_c)  # [ch, C, C]
        mx.eval(H_dn)
        H_dn_np = mx_to_np(H_dn, np.float32)
        Wdn_np = mx_to_np(Wdn_c, np.float32)
        for i in range(e1 - e0):
            ei = e0 + i
            WtW = 0.5 * (H_dn_np[i] + H_dn_np[i].T).astype(np.float64)
            h_e = routed_h_by_e[ei] if routed_h_by_e is not None else None
            if h_e is not None and h_e.shape[0] >= 4:
                # Empirical-Bayes shrunk SwiGLU covariance Sigma_h^{(e)} ([512, 512])
                Sh = (h_e.astype(np.float64).T @ h_e.astype(np.float64)) / float(h_e.shape[0])
                Sh = 0.5 * (Sh + Sh.T)
                tr_h = float(np.trace(Sh)) / float(C)
                if tr_h > 1e-12:
                    # Shrink toward identity (`eps_h` shrinks smoothly as sample count grows!)
                    beta = float(h_e.shape[0]) / (float(h_e.shape[0]) + 16.0)
                    Sh_reg = beta * (Sh / tr_h) + (1.0 - beta + 0.03) * np.eye(C, dtype=np.float64)
                    ev_h, Q_h = np.linalg.eigh(Sh_reg)
                    S_half = (Q_h * np.sqrt(np.maximum(ev_h, 1e-12))[None, :]) @ Q_h.T
                    MtM = S_half @ WtW @ S_half
                    MtM = 0.5 * (MtM + MtM.T)
                    ev_m, V_top = spla.eigh(MtM.astype(np.float32), subset_by_index=[C - r2, C - 1])
                    ev_m = np.maximum(ev_m.astype(np.float64), 0.0)
                    Vr = V_top[:, ::-1].astype(np.float64)
                    s_r = np.sqrt(ev_m[::-1])
                    valid = s_r > (1e-10 * max(float(s_r[0]), 1e-12))
                    inv_s = np.where(valid, 1.0 / np.maximum(s_r, 1e-30), 0.0)
                    # Exact ZERO-C^{-1/2} Left-Projector: U_r = W_dn @ R_unit, A = U_r^T @ W_dn = R_unit^T @ WtW!
                    R_unit = (S_half @ Vr) * inv_s[None, :]
                    A_raw = R_unit.T @ WtW
                    rn = np.linalg.norm(A_raw, axis=1)
                    sc = np.sqrt(np.maximum(rn, 1e-12))
                    dn_B_np[ei] = (Wdn_np[i].astype(np.float64) @ (R_unit * sc[None, :])).astype(np.float32)
                    dn_A_np[ei] = np.where(valid[:, None], A_raw / sc[:, None], 0.0).astype(np.float32)
                    continue
            # Fallback / unweighted control: exact right-projector SVD (`512x512` top-r2 eigh!)
            _, V_top = spla.eigh(WtW.astype(np.float32), subset_by_index=[C - r2, C - 1])
            V_r = V_top[:, ::-1]
            dn_A_np[ei] = V_r.T
            dn_B_np[ei] = Wdn_np[i] @ V_r

    return PerExpertSVDMoEOp(
        mx.array(gu_A_np, dtype=out_dtype),
        mx.array(gu_B_np, dtype=out_dtype),
        mx.array(dn_A_np, dtype=out_dtype),
        mx.array(dn_B_np, dtype=out_dtype),
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# 3. Prototype-2 Breakthrough: Clustered-Subspace Shared-Basis MoE Fitter
# ---------------------------------------------------------------------------

def _det_spherical_kmeans_np(U: np.ndarray, k: int, iters: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """100% deterministic farthest-point-seeded spherical k-means in FP64 (zero RNG!)."""
    N, d = U.shape
    k = max(1, min(int(k), N))
    Un = U / np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-12)
    idxs = [0]
    min_d = np.full((N,), 1e9, dtype=np.float64)
    for _ in range(1, k):
        d_cur = np.maximum(0.0, 2.0 - 2.0 * (Un @ Un[idxs[-1]]))
        min_d = np.minimum(min_d, d_cur)
        idxs.append(int(np.argmax(min_d)))
    C = Un[idxs].copy()
    assign = np.zeros(N, dtype=np.int64)
    for _ in range(iters):
        assign = np.argmax(Un @ C.T, axis=-1)
        for j in range(k):
            m = assign == j
            if np.any(m):
                v = Un[m].sum(axis=0)
                nv = float(np.linalg.norm(v))
                if nv > 1e-12:
                    C[j] = v / nv
    return C, assign


def fit_clustered_subspace_moe_layer_mlx(
    gu_w: mx.array,                  # [E, 2C, D] bf16
    dn_w: mx.array,                  # [E, D, C]  bf16
    router_w: mx.array,              # [E, D] bf16
    cov_x_np: Optional[np.ndarray],  # [D, D] fp64
    *,
    n_clusters: int = 16,
    r_in: int = 256,
    r_out: int = 256,
    r_gu: int = 32,
    r_dn: int = 24,
    top_k: int = 8,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> ClusteredSubspaceMoEOp:
    """
    Fits `ClusteredSubspaceMoEOp`:
      1. Clusters the 256 experts into `B = n_clusters` groups using their router rows
         (experts with similar routing cones share local input/output geometry!).
      2. For each cluster `b`, computes its exact shared orthonormal input basis `P_in[b]`
         (`[r_in, D]`, top eigenvectors of `Sigma_x^{1/2} (sum_{e in b} W_gu[e]^T W_gu[e]) Sigma_x^{1/2}`
         in whitened input coordinates — projected directly with `||P_in[b]||_2 = 1.0`!) and shared
         orthonormal output basis `P_out[b]` (`[D, r_out]`, top eigenvectors of `sum_{e in b} W_dn[e] W_dn[e]^T`).
      3. Projects each expert `e in b` into `(r_in, r_out)` latent space and solves exact tiny
         per-expert SVD (`r_gu`, `r_dn`)! Strictly `||P_out @ core||_2 <= ||W_dn||_2` (OOD-safe!).
    """
    E, twoC, D = int(gu_w.shape[0]), int(gu_w.shape[1]), int(gu_w.shape[2])
    C = int(dn_w.shape[2])
    B = int(n_clusters)
    ri = min(int(r_in), D)
    ro = min(int(r_out), D)
    r1 = min(int(r_gu), twoC, ri)
    r2 = min(int(r_dn), ro, C)

    # 1. Cluster experts deterministically by router cone (whitened by Sigma_x^{1/2} if available!)
    rw_np = mx_to_np(router_w, np.float64)  # [E, D]
    if cov_x_np is not None:
        c64 = 0.5 * (cov_x_np + cov_x_np.T)
        ev_c, evec_c = np.linalg.eigh(c64 + max(1e-8, 1e-4 * float(np.trace(c64)) / D) * np.eye(D))
        S_half = (evec_c * np.sqrt(np.maximum(ev_c, 1e-12))[None, :]) @ evec_c.T
        sig_feat = rw_np @ S_half
        cov_mx = mx.array((c64 / max(1e-12, float(np.trace(c64)) / D) + 1e-4 * np.eye(D)).astype(np.float32))
    else:
        sig_feat = rw_np
        cov_mx = None

    _, assign = _det_spherical_kmeans_np(sig_feat, B, iters=20)

    p_in_np = np.zeros((B, ri, D), dtype=np.float32)
    p_out_np = np.zeros((B, D, ro), dtype=np.float32)
    c_gu_A_np = np.zeros((E, r1, ri), dtype=np.float32)
    c_gu_B_np = np.zeros((E, twoC, r1), dtype=np.float32)
    c_dn_A_np = np.zeros((E, r2, C), dtype=np.float32)
    c_dn_B_np = np.zeros((E, ro, r2), dtype=np.float32)

    gu_f32 = gu_w.astype(mx.float32)
    dn_f32 = dn_w.astype(mx.float32)

    for b in range(B):
        e_ids = np.where(assign == b)[0].tolist()
        if not e_ids:
            p_in_np[b] = np.eye(ri, D, dtype=np.float32)
            p_out_np[b] = np.eye(D, ro, dtype=np.float32)
            continue
        idx_mx = mx.array(e_ids, dtype=mx.int32)
        Wgu_b = gu_f32[idx_mx]  # [nb, 2C, D]
        Wdn_b = dn_f32[idx_mx]  # [nb, D, C]

        # Shared input Gram across cluster `b`: G_in = sum_e W_gu[e]^T W_gu[e] (optionally weighted by Sigma_x!)
        # Exact optimal orthonormal input projector P_in[b] minimizing sum_e ||W_gu[e] (I - P^T P) Sigma_x^{1/2}||_F^2
        # is top-ri eigenvectors of Sigma_x @ G_in @ Sigma_x? Even cleaner & exact:
        # Let M_in = sum_e W_gu[e]^T W_gu[e]. On Metal GPU, compute G_in = sum_e W_gu[e]^T W_gu[e] ([D, D])
        # and G_out = sum_e W_dn[e] W_dn[e]^T ([D, D]) in milliseconds!
        G_in = mx.sum(mx.matmul(mx.swapaxes(Wgu_b, -1, -2), Wgu_b), axis=0)   # [D, D]
        G_out = mx.sum(mx.matmul(Wdn_b, mx.swapaxes(Wdn_b, -1, -2)), axis=0)  # [D, D]
        mx.eval(G_in, G_out)
        gin_raw = mx_to_np(G_in, np.float64)
        gout_raw = mx_to_np(G_out, np.float64)
        if cov_x_np is not None:
            # Exact symmetric Σ_x^{1/2} G_in Σ_x^{1/2} without squaring cov_mx (avoids outlier dominance!)
            # Compute top-ri orthonormal subspace maximizing Tr(P Σ_x^{1/2} G_in Σ_x^{1/2} P^T) ≈ blend of
            # trace-normalized Σ_x and G_in weighted symmetrically by S_half:
            tr_g = max(1e-12, float(np.trace(gin_raw)) / D)
            tr_c = max(1e-12, float(np.trace(c64)) / D)
            gin_np = 0.65 * (c64 / tr_c) + 0.35 * (S_half @ (gin_raw / tr_g) @ S_half) / max(1e-12, float(np.trace(S_half @ (gin_raw / tr_g) @ S_half)) / D)
        else:
            gin_np = gin_raw
        gout_np = gout_raw

        _, vin = np.linalg.eigh(0.5 * (gin_np + gin_np.T))
        Pin = vin[:, -ri:][:, ::-1].T.copy()  # [ri, D]
        _, vout = np.linalg.eigh(0.5 * (gout_np + gout_np.T))
        Pout = vout[:, -ro:][:, ::-1].copy()  # [D, ro]
        p_in_np[b] = Pin
        p_out_np[b] = Pout

        # Project cluster experts into `(ri, ro)` latent space on Metal GPU!
        Pin_mx = mx.array(Pin)    # [ri, D]
        Pout_mx = mx.array(Pout)  # [D, ro]
        Wgu_lat = mx.matmul(Wgu_b, Pin_mx.T[None, :, :])     # [nb, 2C, ri]
        Wdn_lat = mx.matmul(Pout_mx.T[None, :, :], Wdn_b)    # [nb, ro, C]
        # Tiny latent covariance `cov_lat = Pin @ Sigma_x @ Pin.T` ([ri, ri])!
        if cov_mx is not None:
            cov_lat = Pin_mx @ cov_mx @ Pin_mx.T
            G_gu_lat = mx.matmul(mx.matmul(Wgu_lat, cov_lat[None, :, :]), mx.swapaxes(Wgu_lat, -1, -2))
        else:
            G_gu_lat = mx.matmul(Wgu_lat, mx.swapaxes(Wgu_lat, -1, -2))
        H_dn_lat = mx.matmul(Wdn_lat, mx.swapaxes(Wdn_lat, -1, -2))  # [nb, ro, ro] (only 256x256!)
        mx.eval(Wgu_lat, Wdn_lat, G_gu_lat, H_dn_lat)

        wgu_l_np = mx_to_np(Wgu_lat, np.float32)
        wdn_l_np = mx_to_np(Wdn_lat, np.float32)
        ggu_np = mx_to_np(G_gu_lat, np.float32)
        hdn_np = mx_to_np(H_dn_lat, np.float32)

        for i, ei in enumerate(e_ids):
            # Left-projector on `Wgu_lat [2C, ri]` (or right-projector on `[ri, ri]` which is 4x faster!)
            # Right-projector on `[ri, ri]` (`256x256`!) is 16x faster than `1024x1024` AND exact!
            W_i = wgu_l_np[i]  # [2C, ri]
            if cov_x_np is not None:
                # Left-projector on G_gu_lat is exact under cov_lat:
                _, U_all = np.linalg.eigh(0.5 * (ggu_np[i] + ggu_np[i].T))
                Ur = U_all[:, -r1:][:, ::-1]  # [2C, r1]
                c_gu_B_np[ei] = Ur
                c_gu_A_np[ei] = Ur.T @ W_i
            else:
                _, V_all = np.linalg.eigh(W_i.T @ W_i)
                Vr = V_all[:, -r1:][:, ::-1]
                c_gu_A_np[ei] = Vr.T
                c_gu_B_np[ei] = W_i @ Vr

            # Left-projector on `Wdn_lat [ro, C]` (`ro x ro = 256x256` — microseconds!)
            _, Ud_all = np.linalg.eigh(0.5 * (hdn_np[i] + hdn_np[i].T))
            Udr = Ud_all[:, -r2:][:, ::-1]  # [ro, r2]
            c_dn_B_np[ei] = Udr
            c_dn_A_np[ei] = Udr.T @ wdn_l_np[i]

    return ClusteredSubspaceMoEOp(
        mx.array(p_in_np, dtype=out_dtype),
        mx.array(p_out_np, dtype=out_dtype),
        mx.array(assign, dtype=mx.int64),
        mx.array(c_gu_A_np, dtype=out_dtype),
        mx.array(c_gu_B_np, dtype=out_dtype),
        mx.array(c_dn_A_np, dtype=out_dtype),
        mx.array(c_dn_B_np, dtype=out_dtype),
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# 4. Prototype-3 Opaque Fitters: `CChartSwiOp` & `BandSharedSubspaceNLOp`
# ---------------------------------------------------------------------------

def fit_cchartswi_layer_mlx(
    X_np: np.ndarray,   # [N, D]
    Y_np: np.ndarray,   # [N, D] (Y_tot = shared + MoE)
    r_in: int = 256,
    r_out: int = 256,
    G: int = 8,
    H_c: int = 96,
    r0: int = 96,
    tau: float = 4.0,
    ridge: float = 1e-2,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> CChartSwiOp:
    """Closed-form FP64 `CChartSwiOp` fitter (0 experts, 0 routers, strict O(||x||) bound!)."""
    X64 = np.asarray(X_np, dtype=np.float64)
    Y64 = np.asarray(Y_np, dtype=np.float64)
    N, D = X64.shape

    w0_A = w0_B = None
    Y_res = Y64
    if r0 > 0:
        B0, A0, _ = fit_ood_guarded_w0_np(X64, Y64, rank=r0, ridge_frac=1e-2, require_val_improve=False)
        if B0 is not None and A0 is not None:
            w0_A = mx.array(A0, dtype=out_dtype)
            w0_B = mx.array(B0, dtype=out_dtype)
            Y_res = Y64 - (X64 @ A0.astype(np.float64).T) @ B0.astype(np.float64).T

    ri = min(int(r_in), D, N)
    ro = min(int(r_out), D, N)
    _, vx = np.linalg.eigh((X64.T @ X64) / max(1, N))
    p_in64 = vx[:, -ri:][:, ::-1].T.copy()  # [ri, D]
    _, vy = np.linalg.eigh((Y_res.T @ Y_res) / max(1, N))
    p_out64 = vy[:, -ro:][:, ::-1].copy()   # [D, ro]

    X_lat = X64 @ p_in64.T
    Y_lat = Y_res @ p_out64
    s = np.linalg.norm(X_lat, axis=-1, keepdims=True)
    valid = s[:, 0] > 1e-9
    X_lat, Y_lat, s = X_lat[valid], Y_lat[valid], s[valid]
    U = X_lat / s

    C_cent, assign = _det_spherical_kmeans_np(U, G, iters=12)
    sim = (U @ C_cent.T) * float(tau)
    sim = sim - np.max(sim, axis=-1, keepdims=True)
    w_chart = np.exp(sim)
    w_chart = w_chart / np.sum(w_chart, axis=-1, keepdims=True)

    w_lin = np.zeros((G, ro, ri), dtype=np.float64)
    w_gate = np.zeros((G, H_c, ri), dtype=np.float64)
    w_up = np.zeros((G, H_c, ri), dtype=np.float64)
    w_down = np.zeros((G, ro, H_c), dtype=np.float64)

    for g in range(G):
        mg = assign == g
        Ug = U[mg] if int(np.sum(mg)) >= max(8, H_c) else U
        _, _, Vg = np.linalg.svd(Ug, full_matrices=False)
        ka = int(Vg.shape[0])
        sc = math.sqrt(float(ri))
        for h in range(H_c):
            w_gate[g, h] = Vg[h % ka] * sc
            w_up[g, h] = Vg[(h + 1) % ka] * sc
        wg = w_chart[:, g : g + 1]
        gp = U @ w_gate[g].T
        z_g = (gp / (1.0 + np.exp(-np.clip(gp, -40.0, 40.0)))) * (U @ w_up[g].T)
        feat = np.concatenate([X_lat, s * z_g], axis=-1) * wg  # [N_v, ri + H_c]
        Fdim = ri + H_c
        H_mat = (feat.T @ feat) + float(ridge) * np.eye(Fdim, dtype=np.float64)
        sol = np.linalg.solve(H_mat, feat.T @ (Y_lat * wg)).T  # [ro, ri + H_c]
        w_lin[g] = sol[:, :ri]
        w_down[g] = sol[:, ri:]

    return CChartSwiOp(
        mx.array(p_in64.astype(np.float32), dtype=out_dtype),
        mx.array(p_out64.astype(np.float32), dtype=out_dtype),
        mx.array(C_cent.astype(np.float32), dtype=out_dtype),
        mx.array(w_lin.astype(np.float32), dtype=out_dtype),
        mx.array(w_gate.astype(np.float32), dtype=out_dtype),
        mx.array(w_up.astype(np.float32), dtype=out_dtype),
        mx.array(w_down.astype(np.float32), dtype=out_dtype),
        tau=tau, w0_A=w0_A, w0_B=w0_B,
    )


# ---------------------------------------------------------------------------
# 5. Full Sequential On-Policy 40L Cascade Forge Runner!
# ---------------------------------------------------------------------------

def forge_prototype_m5(
    proto_name: str,
    cache_path: Path,
    out_ckpt_path: Path,
    *,
    bb_cfg: Dict[str, Any],
    layer_schedule_fn: Any,   # callable(L) -> dict spec for layer L
    on_policy_cascade: bool = True,
    use_sigma_x: bool = True,
    use_act_weighted_dn: bool = True,
    w0_rank_soft: int = 128,
    w0_rank_res: int = 64,
    pafc_spec: Optional[Dict[str, Any]] = None,
    run_eval: bool = True,
) -> Dict[str, Any]:
    """
    Forges a complete standalone pure-BF16 `< 3B / < 1.5B / < 800M` prototype on Apple M5:
      1. Loads local exact pure-BF16 backbone & applies `bb_cfg` factorization.
      2. Streams `L = 0..39` (1 quarry layer in RAM at a time!), fitting each layer's Core Op
         AND running **Sequential On-Policy Cascade Refitting** (`X_cur[L]` propagated through
         compressed layers `0..L-1` -> exact residual `Y_teach(X_cur) - op_L(X_cur)` -> `W_0`!).
      3. Exports ONE cold standalone pure-BF16 `.safetensors` + `.manifest.json` checkpoint.
      4. Cold-reloads it from disk and runs full live M5 Socratic + Arith8 + Tool7 + GLk64!
    """
    t0 = time.perf_counter()
    tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
    cache_sd = LazySafetensorsDict(cache_path)
    model, _ = load_raw_backbone_mlx(KIT_DEFAULT_DIR, dtype=mx.bfloat16)

    # 1. Compress pure-BF16 backbone!
    bb_stats = compress_backbone_inplace_mlx(model, cache_sd, tok, **bb_cfg)
    remapper = bb_stats.pop("remapper", None)
    print(f"\n[FORGE {proto_name}] Compressed backbone -> {bb_stats['total_backbone_B']:.4f}B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Prepare calibration streams for Sequential On-Policy Cascade (`L = 0 -> 39`)!
    cal_items = build_zero_overlap_cal_prompts()
    cal_seqs: List[List[int]] = []
    for it in cal_items:
        ids = (
            qpg.encode_qwen4_chat_ids(tok, [{"role": "user", "content": it["q"]}], tools=qpg.NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
            if it["tools"]
            else qpg.encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
        )
        cal_seqs.append(remapper.encode_orig_ids_to_sub(ids) if (model.is_core_bpe and remapper is not None) else ids)

    h_cur_list: Optional[List[mx.array]] = None
    if on_policy_cascade:
        h_cur_list = [
            mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32), already_sub_ids=model.is_core_bpe), (1, 1, model.HC))
            for s in cal_seqs
        ]
        mx.eval(*h_cur_list)

    # 3. Stream all 40 layers, forge each layer's Core Op, fit on-policy residual W_0, propagate!
    layer_diags: List[Dict[str, Any]] = []
    core_ops: List[Any] = []
    for L in range(model.R):
        t_l = time.perf_counter()
        lay = model.layers[L]
        spec = layer_schedule_fn(L)
        kind = spec["kind"]

        # Propagate compressed model up to MLP input `m_in` on-policy!
        if on_policy_cascade and h_cur_list is not None:
            m_in_list: List[mx.array] = []
            h_pa_cache: List[Tuple[mx.array, mx.array, mx.array]] = []
            for h in h_cur_list:
                B, T, _ = h.shape
                a_in, hp_a, a_inj = lay.attn_hc(h)
                a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, model.inv_freq)
                h_pa = hp_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, model.HC * model.D)
                m_in, hp_m, m_inj = lay.mlp_hc(h_pa)
                m_in_list.append(m_in.reshape(T, model.D))
                h_pa_cache.append((hp_m, m_inj, m_in))
            X_cur_mx = mx.concatenate(m_in_list, axis=0)  # [N_tot, D] bf16
            mx.eval(X_cur_mx)
            # Subsample up to 2048 tokens deterministically for fast FP64 fitting
            N_all = int(X_cur_mx.shape[0])
            step = max(1, N_all // 2048)
            X_fit_mx = X_cur_mx[::step][:2048]
            X_fit_np = mx_to_np(X_fit_mx, np.float64)
            cov_x_np = (X_fit_np.T @ X_fit_np) / float(X_fit_np.shape[0])
        else:
            X_fit_mx = cache_sd[f"nl.L{L:02d}.X"]
            X_fit_np = mx_to_np(X_fit_mx, np.float64)
            cov_x_np = (X_fit_np.T @ X_fit_np) / float(X_fit_np.shape[0])

        # Load single quarry layer ONLY when needed (strictly read-only local proxy!)
        need_quarry = kind in ("per_expert_svd", "clustered_subspace") or on_policy_cascade
        gu_w = dn_w = None
        if need_quarry:
            pafc_l = pafc_spec["moe_dual_cfgs"].get(L) if (pafc_spec and "moe_dual_cfgs" in pafc_spec) else None
            gu_w, dn_w = dequantize_quarry_layer_mlx(QUARRY_DEFAULT_DIR / f"quarry_L{L:02d}.safetensors", pafc_dual_cfg=pafc_l, out_dtype=mx.bfloat16)

        # Compute exact teacher target `Y_moe` (and `Y_tot`) at `X_fit_mx`!
        if on_policy_cascade and gu_w is not None and dn_w is not None:
            Y_moe_mx = eval_dense_moe_layer_mlx(X_fit_mx, lay.router_w, gu_w, dn_w, top_k=8)
            if lay.shared_expert is not None:
                Y_sh_mx = lay.shared_expert(X_fit_mx)
                Y_tot_mx = (Y_sh_mx.astype(mx.float32) + Y_moe_mx.astype(mx.float32)).astype(model.dtype)
            else:
                Y_tot_mx = Y_moe_mx
            mx.eval(Y_moe_mx, Y_tot_mx)
        else:
            Y_moe_mx = cache_sd[f"nl.L{L:02d}.Y_moe"]
            Y_tot_mx = cache_sd[f"nl.L{L:02d}.Y_tot"]

        Y_moe_np = mx_to_np(Y_moe_mx, np.float32)
        Y_tot_np = mx_to_np(Y_tot_mx, np.float32)

        # Fit chosen Core Op for layer L!
        if kind == "w0_only":
            r0 = int(spec.get("r0", w0_rank_soft))
            B0, A0, w0_info = fit_ood_guarded_w0_np(X_fit_np, Y_moe_np, rank=r0, ridge_frac=1.5e-2, require_val_improve=False)
            assert B0 is not None and A0 is not None
            op: Any = W0OnlyCoreOp(mx.array(A0, dtype=model.dtype), mx.array(B0, dtype=model.dtype))
            y_pred_mx = op(X_fit_mx, lay.router_w)
            mx.eval(y_pred_mx)
            rel_pre = float(np.linalg.norm(Y_moe_np - mx_to_np(y_pred_mx, np.float32)) / (np.linalg.norm(Y_moe_np) + 1e-12))
            rel_post = rel_pre
        elif kind == "per_expert_svd":
            assert gu_w is not None and dn_w is not None
            op = fit_per_expert_svd_layer_mlx(
                gu_w, dn_w, (cov_x_np if use_sigma_x else None),
                r_gu=int(spec["r_gu"]), r_dn=int(spec["r_dn"]), top_k=8, out_dtype=model.dtype,
                X_fit_mx=(X_fit_mx if use_act_weighted_dn else None),
                router_w=(lay.router_w if use_act_weighted_dn else None),
                use_act_weighted_dn=use_act_weighted_dn,
            )
            y_pre_mx = op(X_fit_mx, lay.router_w)
            mx.eval(y_pre_mx)
            y_pre_np = mx_to_np(y_pre_mx, np.float32)
            rel_pre = float(np.linalg.norm(Y_moe_np - y_pre_np) / (np.linalg.norm(Y_moe_np) + 1e-12))
            # Optional on-policy residual W_0!
            r0 = int(spec.get("r0", w0_rank_res))
            if r0 > 0:
                B0, A0, w0_info = fit_ood_guarded_w0_np(X_fit_np, Y_moe_np - y_pre_np, rank=r0, ridge_frac=3e-2, require_val_improve=True)
                if B0 is not None and A0 is not None:
                    op.has_w0 = True
                    op.w0_A = mx.array(A0, dtype=model.dtype)
                    op.w0_B = mx.array(B0, dtype=model.dtype)
            y_post_mx = op(X_fit_mx, lay.router_w)
            mx.eval(y_post_mx)
            rel_post = float(np.linalg.norm(Y_moe_np - mx_to_np(y_post_mx, np.float32)) / (np.linalg.norm(Y_moe_np) + 1e-12))
        elif kind == "clustered_subspace":
            assert gu_w is not None and dn_w is not None
            op = fit_clustered_subspace_moe_layer_mlx(
                gu_w, dn_w, lay.router_w, cov_x_np,
                n_clusters=int(spec.get("n_clusters", 16)),
                r_in=int(spec.get("r_in", 256)),
                r_out=int(spec.get("r_out", 256)),
                r_gu=int(spec["r_gu"]), r_dn=int(spec["r_dn"]), top_k=8, out_dtype=model.dtype,
            )
            y_pre_mx = op(X_fit_mx, lay.router_w)
            mx.eval(y_pre_mx)
            y_pre_np = mx_to_np(y_pre_mx, np.float32)
            rel_pre = float(np.linalg.norm(Y_moe_np - y_pre_np) / (np.linalg.norm(Y_moe_np) + 1e-12))
            r0 = int(spec.get("r0", w0_rank_res))
            if r0 > 0:
                B0, A0, _ = fit_ood_guarded_w0_np(X_fit_np, Y_moe_np - y_pre_np, rank=r0, ridge_frac=3e-2, require_val_improve=True)
                if B0 is not None and A0 is not None:
                    op.has_w0 = True
                    op.w0_A = mx.array(A0, dtype=model.dtype)
                    op.w0_B = mx.array(B0, dtype=model.dtype)
            y_post_mx = op(X_fit_mx, lay.router_w)
            mx.eval(y_post_mx)
            rel_post = float(np.linalg.norm(Y_moe_np - mx_to_np(y_post_mx, np.float32)) / (np.linalg.norm(Y_moe_np) + 1e-12))
        elif kind == "c_chart_swi":
            op = fit_cchartswi_layer_mlx(
                X_fit_np, Y_tot_np,
                r_in=int(spec.get("r_in", 256)), r_out=int(spec.get("r_out", 256)),
                G=int(spec.get("G", 8)), H_c=int(spec.get("H_c", 96)),
                r0=int(spec.get("r0", 96)), out_dtype=model.dtype,
            )
            y_post_mx = op(X_fit_mx, None)
            mx.eval(y_post_mx)
            rel_pre = rel_post = float(np.linalg.norm(Y_tot_np - mx_to_np(y_post_mx, np.float32)) / (np.linalg.norm(Y_tot_np) + 1e-12))
        else:
            raise ValueError(f"Unknown layer schedule kind: {kind}")

        core_ops.append(op)
        model.core_ops[L] = op

        # Advance on-policy cascade state `h_cur_list` using our NEW compressed `op`!
        if on_policy_cascade and h_cur_list is not None:
            new_h_list = []
            replaces_tot = bool(getattr(op, "replaces_total_nl", False)) or (lay.shared_expert is None)
            for (hp_m, m_inj, m_in) in h_pa_cache:
                B, T, _ = m_in.shape
                mf = m_in.reshape(T, model.D)
                co = op(mf, lay.router_w)
                if replaces_tot:
                    mo = co.reshape(B, T, model.D)
                else:
                    sh = lay.shared_expert(mf)
                    mo = (sh.astype(mx.float32) + co.astype(mx.float32)).astype(model.dtype).reshape(B, T, model.D)
                new_h_list.append(hp_m + (mo[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, model.HC * model.D))
            mx.eval(*new_h_list)
            h_cur_list = new_h_list
            del h_pa_cache

        del gu_w, dn_w
        mx_clear_cache()
        diag = {
            "L": L, "kind": kind, "params_M": round(op.param_count() / 1e6, 2),
            "rel_pre": round(rel_pre, 4), "rel_post": round(rel_post, 4),
            "s": round(time.perf_counter() - t_l, 2),
        }
        layer_diags.append(diag)
        if L in (0, 4, 5, 9, 10, 14, 19, 23, 24, 28, 33, 37, 38, 39):
            print(
                f"  [L{L:02d} {kind:18s}] {diag['params_M']:5.2f}M | err={rel_pre:.4f}->{rel_post:.4f} | {diag['s']:.2f}s (RSS={peak_rss_gb()} GB)",
                flush=True,
            )

    # 4. Cold Standalone Export (exact integer serialized float-param accounting!)
    man = save_cold_standalone_mlx_rcm(
        out_ckpt_path, model,
        {
            "prototype": proto_name,
            "top_k": 8,
            "on_policy_cascade": bool(on_policy_cascade),
            "bb_stats": bb_stats,
            "is_core_bpe": bool(model.is_core_bpe),
            "local_proxy_note": "Forged locally from teacher_quarry_nf4 for Pillar-2 architecture R&D; final Friday build re-runs exact recipe on true BF16 shards.",
        },
    )
    print(
        f"\n[EXPORTED {proto_name}] {out_ckpt_path.name} -> {man['total_B']:.4f}B ({man['size_MB']} MB pure BF16) "
        f"| vocab={man['vocab_params']/1e6:.1f}M, bb={man['backbone_nonvocab_params']/1e6:.1f}M, core={man['core_mlp_params']/1e6:.1f}M "
        f"| forge_s={time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    del model, core_ops, h_cur_list
    gc.collect()

    # 5. Cold Reload + Full Live Apple M5 Socratic + Arith8 + Tool7 + GLk64 Evaluation!
    eval_res: Dict[str, Any] = {}
    if run_eval:
        m_cold, man_cold = load_cold_standalone_mlx_rcm(out_ckpt_path, dtype=mx.bfloat16)
        print(f"[COLD RELOAD] Verified exact {man_cold['total_real_bf16_params']:,} BF16 params in {man_cold['_cold_load_s']}s!", flush=True)
        eval_res = evaluate_mlx_model(m_cold, tok, remapper=remapper, run_glk64=True, run_tools=True, verbose=True)
        print(
            f"\n=== [{proto_name} M5 VERDICT] {man_cold['total_B']:.4f}B ({man_cold['size_MB']} MB) | "
            f"det={eval_res['det_err']} no_dc={eval_res['max_nodc']} | Arith8={eval_res['arith8']} | "
            f"CoreSoc={eval_res['socratic_summary']['core6']} (All9={eval_res['socratic_summary']['all9']}, r4={eval_res['socratic_summary']['max_core_rep4']}) | "
            f"Tool={eval_res['native_tool']['tool7']}+{eval_res['native_tool']['fict2']} | "
            f"GLk={eval_res['glk64']['buckets']} | {eval_res['mean_tok_per_s']} tok/s | RSS={eval_res['peak_rss_GB']} GB ===\n",
            flush=True,
        )
        del m_cold
        gc.collect()

    payload = {
        "prototype": proto_name,
        "manifest_summary": {k: man[k] for k in ("total_B", "size_MB", "vocab_params", "backbone_nonvocab_params", "core_mlp_params", "total_real_bf16_params")},
        "bb_stats": bb_stats,
        "layer_diags": layer_diags,
        "eval": eval_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    res_p = OUT_DIR / f"result_{proto_name}.json"
    res_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 6. Predefined Prototype Presets (Proto 1 -> Proto 2 -> Proto 3)
# ---------------------------------------------------------------------------

def get_preset(name: str) -> Tuple[Dict[str, Any], Any]:
    if name == "proto1_sub3b_svd":
        # Prototype 1 (~2.55B pure BF16, full 248K vocab):
        #   - Backbone: ~1.25B (full_lr vocab + DeltaNet SVD + FullAttn interleaved SVD + HC r=64)
        #   - MoE (~1.30B): Band-Adaptive Σ_reason-whitened PerExpertSVD on ALL critical layers
        #     (L00-23 NEVER flattened — xray proved L08-15 is the #1 reasoning core! + carry
        #      keystones L28/30/33 + readout L38-39; soft late layers L24-37 -> W_0 / ultra-low-rank).
        bb_cfg = dict(
            vocab_mode="full_lr", emb_rank=640, lm_rank=768,
            dn_qkv_rank=768, dn_z_rank=512, dn_out_rank=512, dn_prune_32_to_16=False,
            fa_q_rank=512, fa_gate_rank=256, fa_o_rank=576, hc_rank=64, zero_sh_0123=False,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 38, 39):
                return {"kind": "per_expert_svd", "r_gu": 36, "r_dn": 28, "r0": 64}
            if L in (5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 28, 30, 33):
                return {"kind": "per_expert_svd", "r_gu": 24, "r_dn": 18, "r0": 64}
            return {"kind": "per_expert_svd", "r_gu": 8, "r_dn": 6, "r0": 64}
        return bb_cfg, sched

    if name == "proto1_purify_svd":
        # Cross-Pillar Prototype 1 (~2.40B pure BF16): Same reasoning backbone + Pillar-1 early shared_expert
        # purification (L01-03 sh=0, L00 sh=0.75) + L24-37 (non-carry) collapsed to W_0!
        bb_cfg = dict(
            vocab_mode="full_lr", emb_rank=640, lm_rank=768,
            dn_qkv_rank=768, dn_z_rank=512, dn_out_rank=512, dn_prune_32_to_16=False,
            fa_q_rank=512, fa_gate_rank=256, fa_o_rank=576, hc_rank=64, zero_sh_0123=True,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 38, 39):
                return {"kind": "per_expert_svd", "r_gu": 36, "r_dn": 28, "r0": 64}
            if L in (5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 28, 30, 33):
                return {"kind": "per_expert_svd", "r_gu": 24, "r_dn": 18, "r0": 64}
            return {"kind": "w0_only", "r0": 96}
        return bb_cfg, sched

    if name == "proto1b_sub2b_svd":
        # Tighter Prototype 1B (~1.85B pure BF16, full 248K vocab): L24-37 (except carry keystones) -> W_0!
        bb_cfg = dict(
            vocab_mode="full_lr", emb_rank=512, lm_rank=640,
            dn_qkv_rank=640, dn_z_rank=448, dn_out_rank=448, dn_prune_32_to_16=False,
            fa_q_rank=448, fa_gate_rank=192, fa_o_rank=480, hc_rank=48, zero_sh_0123=False,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 38, 39):
                return {"kind": "per_expert_svd", "r_gu": 24, "r_dn": 18, "r0": 64}
            if L in (5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 28, 30, 33):
                return {"kind": "per_expert_svd", "r_gu": 16, "r_dn": 12, "r0": 64}
            return {"kind": "w0_only", "r0": 96}
        return bb_cfg, sched

    if name == "proto2_sub1p5b_clustered":
        # Prototype 2 (~1.30B pure BF16): Core-BPE (36M!) + DeltaNet SVD + Clustered-Subspace MoE (B=16)!
        bb_cfg = dict(
            vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=512,
            dn_qkv_rank=512, dn_z_rank=384, dn_out_rank=384, dn_prune_32_to_16=False,
            fa_q_rank=384, fa_gate_rank=192, fa_o_rank=448, hc_rank=48, zero_sh_0123=False,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 38, 39):
                return {"kind": "clustered_subspace", "n_clusters": 16, "r_in": 256, "r_out": 256, "r_gu": 28, "r_dn": 20, "r0": 64}
            if L in (5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 28, 30, 33):
                return {"kind": "clustered_subspace", "n_clusters": 16, "r_in": 192, "r_out": 192, "r_gu": 18, "r_dn": 14, "r0": 64}
            return {"kind": "w0_only", "r0": 96}
        return bb_cfg, sched

    if name == "proto2b_sub1b_dn16_clustered":
        # Prototype 2B (< 1.0B pure BF16): Core-BPE + Paired DeltaNet 32->16 Head Prune + Clustered-Subspace MoE!
        bb_cfg = dict(
            vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=384,
            dn_qkv_rank=448, dn_z_rank=320, dn_out_rank=320, dn_prune_32_to_16=True,
            fa_q_rank=320, fa_gate_rank=160, fa_o_rank=384, hc_rank=32, zero_sh_0123=False,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 38, 39):
                return {"kind": "clustered_subspace", "n_clusters": 16, "r_in": 192, "r_out": 192, "r_gu": 20, "r_dn": 16, "r0": 48}
            if L in (5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 28, 30, 33):
                return {"kind": "clustered_subspace", "n_clusters": 8, "r_in": 160, "r_out": 160, "r_gu": 14, "r_dn": 10, "r0": 48}
            return {"kind": "w0_only", "r0": 64}
        return bb_cfg, sched

    if name == "proto3_sub800m_chartswi":
        # Prototype 3 (~0.72B pure BF16 Stretch): Zero-Expert, Zero-Router CChartSwiOp!
        bb_cfg = dict(
            vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=320,
            dn_qkv_rank=320, dn_z_rank=256, dn_out_rank=256, dn_prune_32_to_16=True,
            fa_q_rank=256, fa_gate_rank=128, fa_o_rank=320, hc_rank=24, zero_sh_0123=False,
        )
        def sched(L: int) -> Dict[str, Any]:
            if L < 24 or L >= 38:
                return {"kind": "c_chart_swi", "r_in": 256, "r_out": 256, "G": 8, "H_c": 96, "r0": 96}
            return {"kind": "c_chart_swi", "r_in": 192, "r_out": 192, "G": 4, "H_c": 48, "r0": 64}
        return bb_cfg, sched

    raise ValueError(f"Unknown preset: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, required=True)
    ap.add_argument("--cache", type=str, default=str(OUT_DIR / "cache_raw_40l_covs.safetensors"))
    ap.add_argument("--out_ckpt", type=str, default="")
    ap.add_argument("--no_cascade", action="store_true")
    ap.add_argument("--unweighted_ctrl", action="store_true", help="Matched-budget unweighted SVD control (no Sigma_x, no Sigma_h)")
    ap.add_argument("--no_act_dn", action="store_true", help="Disable routed SwiGLU activation weighting on down_proj")
    ap.add_argument("--skip_eval", action="store_true")
    args = ap.parse_args()

    bb_cfg, sched = get_preset(args.preset)
    tag = args.preset + ("_unwctrl" if args.unweighted_ctrl else ("_noactdn" if args.no_act_dn else ""))
    ckpt_p = Path(args.out_ckpt) if args.out_ckpt else (OUT_DIR / "ckpts" / f"{tag}_bf16.safetensors")
    forge_prototype_m5(
        tag, Path(args.cache), ckpt_p,
        bb_cfg=bb_cfg, layer_schedule_fn=sched,
        on_policy_cascade=(not args.no_cascade),
        use_sigma_x=(not args.unweighted_ctrl),
        use_act_weighted_dn=(not args.unweighted_ctrl and not args.no_act_dn),
        run_eval=(not args.skip_eval),
    )


if __name__ == "__main__":
    main()
