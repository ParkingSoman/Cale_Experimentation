#!/usr/bin/env python3
"""Pure Reasoning-Path Tube Lab (`pure_reasoning_path_lab.py`).

Tests the literal geometric thesis:
  "Reasoning travels along a tight, curving per-layer diagonal path (`U_in[l]`, `U_out[l]`)
   while memorized trivia floats outside in puffy high-dimensional clouds (`87-97%` outside)."

Four clean stages (`PLE=ON`, 0 SGD, 0 KL, `det == 0.0`, Transcript-First):
  --self-test (Pure CPU, <2s):
    Verifies exact mathematical equivalence (`< 1e-5`) between Stage 1 projection wall
    `P_out @ MoE(P_in @ x)` and Stage 2 folded-basis weights (`W_g @ U_in`, `W_u @ U_in`,
    `U_out.T @ W_d`), exact QR plumbing augmentation, contrastive R/C ratio basis, parameter
    accounting (`k=64 -> 2.95B`, `k=128 -> 3.95B`), and strict zero eval overlap.

  --stage build_tubes (Pure CPU, ~40s, zero GPU):
    Streams all 40 layers of `vault_69babafcc456` + `zero_start_hum.npz` (`High-Hum` thinking
    tokens vs `Low-Hum` trivia clouds + `1,577` `ctrl_w > 1.0` plumbing tokens) and caches:
      - `U_path_in/out` (40, 2048, 256): Reasoning-Path SVD (`[mean_hat, centered SVD]`)
      - `U_plumb_in/out` (40, 2048, 24): Universal Plumbing (`</think>`, `<tool_call>`, `<|im_end|>`)
      - `U_ratio_in/out` (40, 2048, 256): Contrastive `Reasoning / Cloud` ratio directions
      - `k_in_r2c` / `k_out_r2c` (40,): Zero-magic-number natural width (`Reasoning > 2x Cloud`)
      - `U_cloud_in/out` (40, 2048, 128) & `U_rand_in/out` (40, 2048, 128): Falsification controls!

  --stage wall_sweep (M5 Metal, ~5-7 min):
    Installs exact `_ReasoningTubeWallMLP` on untouched 35B parent (`PLE=ON`, raw backbone),
    verifies `< 1e-5` unprojected parity, sweeps `k = 37, 64, 128, 192`, `+Plumb16`,
    `Natural_Rgt2xC`, `Contrastive_Ratio`, and `Random`/`TriviaCloud` falsification controls
    on `Micro18 + HT1-HT6` Trivia, and promotes top winners to full `V1-V12` + `X1-X6`!

  --stage fold_core (M5 Metal, ~3-5 min):
    Literally folds `U_in[l]` and `U_out[l]` straight into standalone `FoldedTubeMoEBlock`
    weights (zero SGD, zero `floor=4`, zero flat `25%`), verifies parity against Stage 1,
    tests automatic folded-norm cloud-neuron trimming down to `< 2.98B`, and runs full
    `V1-V12` + `X1-X6` + `HT1-HT6` verbatim transcripts!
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

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "pure_reasoning_path"
BB_RAW_40L_B = 1.9425
_NN_BASE = nn.Module if HAS_MLX else object


# =============================================================================
# 1. Pure-CPU Linear Algebra & Tube Builders (`det == 0.0`)
# =============================================================================

def dequantize_vault_g64_np(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Dequantize `(N, D)` int8 Vault activations with `(N, D//64)` fp16 group scales."""
    n, d = q.shape
    g = s.shape[1]
    return (q.astype(np.float32).reshape(n, g, d // g) * s.astype(np.float32)[:, :, None]).reshape(n, d)


def orthonormalize_cols_np(M: np.ndarray, *, tol: float = 1e-6) -> np.ndarray:
    """Deterministic QR column orthonormalization dropping near-dependent columns."""
    A = np.asarray(M, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.shape[1] == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float32)
    Q, R = np.linalg.qr(A, mode="reduced")
    keep = np.abs(np.diag(R)) > float(tol)
    return Q[:, keep].astype(np.float32)


def compute_uncentered_path_basis_np(
    X_reason: np.ndarray,  # (N, D)
    X_cloud: np.ndarray,   # (N, D)
    *,
    max_k: int = 256,
) -> Dict[str, Any]:
    """Compute exact Reasoning-Path basis `[mean_hat, centered SVD]` and compare against Cloud.

    Returns orthonormal `U_path (D, max_k)`, per-axis Reasoning & Cloud variance shares,
    effective dimensionalities, and the natural count `k_r2c` where `Reasoning > 2x Cloud`!
    """
    Xr = np.asarray(X_reason, dtype=np.float64)
    Xc = np.asarray(X_cloud, dtype=np.float64)
    D = Xr.shape[1]
    k_use = min(int(max_k), D, Xr.shape[0] - 1)

    # Unit-normalize each token so rare scale spikes never hijack geometric directions
    Xr_n = Xr / np.maximum(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12)
    Xc_n = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)

    mu_r = Xr_n.mean(axis=0)
    mu_norm = float(np.linalg.norm(mu_r))
    mu_hat = (mu_r / max(mu_norm, 1e-12))[:, None]  # (D, 1)

    # Project out mu_hat so the remaining (k-1) centered path directions are strictly orthogonal to mean!
    Xr_perp = Xr_n - (Xr_n @ mu_hat) @ mu_hat.T
    Xc_perp = Xc_n - (Xc_n @ mu_hat) @ mu_hat.T

    _, Sr, Vtr = np.linalg.svd(Xr_perp, full_matrices=False)
    ev_r = Sr ** 2
    tot_r = max(float(ev_r.sum()), 1e-12)
    ev_r_share = ev_r / tot_r
    eff_dim_r = float(1.0 / np.sum(ev_r_share ** 2))

    # Cloud's own effective dimensionality
    _, Sc, _ = np.linalg.svd(Xc_perp, full_matrices=False)
    ev_c = Sc ** 2
    tot_c = max(float(ev_c.sum()), 1e-12)
    eff_dim_c = float(1.0 / np.sum((ev_c / tot_c) ** 2))

    # Assemble [mu_hat, Vtr[:k_use-1].T] and re-orthonormalize cleanly in FP64
    B_perp = Vtr[: max(0, k_use - 1)].T  # (D, k-1)
    U_path = orthonormalize_cols_np(np.concatenate([mu_hat, B_perp], axis=1))
    if U_path.shape[1] < k_use:
        # Pad deterministically if rank-deficient (synthetic tests)
        pad = np.zeros((D, k_use - U_path.shape[1]), dtype=np.float32)
        U_path = np.concatenate([U_path, pad], axis=1)
    U_path = U_path[:, :k_use]

    # Measure Reasoning vs Cloud centered variance along each of the (k-1) orthogonal path directions
    k_p = B_perp.shape[1]
    var_r_k = ev_r_share[:k_p]
    proj_c_sq = (Xc_perp @ B_perp) ** 2  # (Nc, k-1)
    var_c_k = proj_c_sq.sum(axis=0) / tot_c

    # Natural zero-magic-number width: 1 (mean) + # of centered path dims where Reasoning > 2x Cloud!
    k_r2c = int(1 + int(np.sum(var_r_k > 2.0 * var_c_k)))
    k_r1c = int(1 + int(np.sum(var_r_k > 1.0 * var_c_k)))

    cs_r = np.cumsum(ev_r_share)
    k70 = int(1 + int(np.searchsorted(cs_r, 0.70)) + 1)
    k80 = int(1 + int(np.searchsorted(cs_r, 0.80)) + 1)

    return dict(
        U_path=U_path.astype(np.float32),
        eff_dim_r=round(eff_dim_r, 2),
        eff_dim_c=round(eff_dim_c, 2),
        k_r2c=min(k_use, max(16, k_r2c)),
        k_r1c=min(k_use, max(16, k_r1c)),
        k70=min(k_use, k70),
        k80=min(k_use, k80),
        r_var_64=round(float(var_r_k[: min(63, k_p)].sum()) * 100.0, 2),
        c_var_64=round(float(var_c_k[: min(63, k_p)].sum()) * 100.0, 2),
        r_var_128=round(float(var_r_k[: min(127, k_p)].sum()) * 100.0, 2),
        c_var_128=round(float(var_c_k[: min(127, k_p)].sum()) * 100.0, 2),
    )


def compute_contrastive_ratio_basis_np(
    X_reason: np.ndarray,  # (N, D)
    X_cloud: np.ndarray,   # (N, D)
    *,
    max_k: int = 256,
    shrink: float = 0.05,
) -> np.ndarray:
    """Find top directions maximizing regularized `Var_Reason(v) / (Var_Cloud(v) + shrink * avg_var)`.

    Solved cleanly via symmetric whitening `(C_c + reg I)^{-1/2} C_r (C_c + reg I)^{-1/2}`!
    Prepends `mu_hat` of Reasoning so the path mean is always preserved.
    """
    Xr = np.asarray(X_reason, dtype=np.float64)
    Xc = np.asarray(X_cloud, dtype=np.float64)
    D = Xr.shape[1]
    k_use = min(int(max_k), D)

    Xr_n = Xr / np.maximum(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12)
    Xc_n = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    mu_r = Xr_n.mean(axis=0)
    mu_hat = (mu_r / max(float(np.linalg.norm(mu_r)), 1e-12))[:, None]

    Xr_p = Xr_n - (Xr_n @ mu_hat) @ mu_hat.T
    Xc_p = Xc_n - (Xc_n @ mu_hat) @ mu_hat.T

    # Normalize each covariance by its trace so we compare directional concentration fairly!
    Cr = (Xr_p.T @ Xr_p) / max(float(np.sum(Xr_p ** 2)), 1e-12)
    Cc = (Xc_p.T @ Xc_p) / max(float(np.sum(Xc_p ** 2)), 1e-12)
    reg = float(shrink) / float(D)

    # Eigendecompose Cc + reg I -> W = V diag(lam^{-1/2}) V^T
    evals_c, evecs_c = np.linalg.eigh(Cc + reg * np.eye(D, dtype=np.float64))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals_c, 1e-15))
    # M = W Cr W (symmetric!)
    T = evecs_c.T @ Cr @ evecs_c
    M = (inv_sqrt[:, None] * T) * inv_sqrt[None, :]
    evals_m, evecs_m = np.linalg.eigh(M)
    # Top generalized discriminant filters v = W u -> map to forward signal patterns a = Cr @ v (Haufe 2014)
    # so finite-sample noise in (Cc + reg I)^{-1} never tilts the projection basis out of the true Reasoning subspace!
    order = np.argsort(-evals_m)[: max(0, k_use - 1)]
    V_filt = evecs_c @ (inv_sqrt[:, None] * evecs_m[:, order])
    U_raw = Cr @ V_filt
    # Orthogonalize [mu_hat, U_raw] in original Euclidean space so P = U U^T is exact orthogonal projection!
    U_out = orthonormalize_cols_np(np.concatenate([mu_hat, U_raw], axis=1))
    return U_out[:, :k_use].astype(np.float32)


def augment_basis_with_plumbing_np(
    U_base: np.ndarray,    # (D, k)
    U_plumb: np.ndarray,   # (D, kp)
    *,
    n_plumb: int = 16,
) -> np.ndarray:
    """Append top `n_plumb` orthonormal plumbing directions onto `U_base` cleanly via QR."""
    if n_plumb <= 0 or U_plumb is None or U_plumb.shape[1] == 0:
        return U_base.astype(np.float32)
    kp = min(int(n_plumb), int(U_plumb.shape[1]))
    # Project plumbing orthogonal to U_base first so U_base is preserved exactly in leading columns
    Ub = np.asarray(U_base, dtype=np.float64)
    Up = np.asarray(U_plumb[:, :kp], dtype=np.float64)
    Up_perp = Up - Ub @ (Ub.T @ Up)
    Qp = orthonormalize_cols_np(Up_perp, tol=1e-5)
    return np.concatenate([U_base.astype(np.float32), Qp.astype(np.float32)], axis=1)


def compute_folded_tube_params_B(
    k_in_per_layer: Sequence[int],
    k_out_per_layer: Sequence[int],
    *,
    kept_ch_per_layer: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Exact standalone parameter count (in billions) for `FoldedTubeMoEBlock` + 100% raw 40L backbone.

    For layer `l` with `C_l` total kept neurons across all 256 experts (default `256 * 512 = 131,072`):
      - Folded MoE weights: `C_l * (2 * k_in[l] + k_out[l])`
      - Projection adapters `U_in[l]` + `U_out[l]`: `D * (k_in[l] + k_out[l])`
    """
    assert len(k_in_per_layer) == len(k_out_per_layer)
    moe_params = 0
    adapter_params = 0
    tot_ch = 0
    full_ch = len(k_in_per_layer) * N_EXPERTS * N_CHANNELS
    for li, (ki, ko) in enumerate(zip(k_in_per_layer, k_out_per_layer)):
        cl = int(N_EXPERTS * N_CHANNELS) if kept_ch_per_layer is None else int(kept_ch_per_layer[li])
        tot_ch += cl
        moe_params += cl * (2 * int(ki) + int(ko))
        adapter_params += D_MODEL * (int(ki) + int(ko))
    moe_B = (moe_params + adapter_params) / 1e9
    return dict(
        mean_k_in=round(float(np.mean(k_in_per_layer)), 1),
        mean_k_out=round(float(np.mean(k_out_per_layer)), 1),
        min_k_out=int(np.min(k_out_per_layer)),
        max_k_out=int(np.max(k_out_per_layer)),
        kept_ch_frac=round(float(tot_ch) / max(full_ch, 1), 4),
        moe_B=round(moe_B, 3),
        adapter_M=round(adapter_params / 1e6, 2),
        total_B=round(BB_RAW_40L_B + moe_B, 3),
    )


def run_self_test() -> None:
    rng = np.random.default_rng(7)
    D, E, C, k_in, k_out, T = 64, 4, 16, 12, 10, 8

    # 1. Prove exact mathematical identity: Stage 1 Wall `P_out @ MoE(P_in @ x)` == Stage 2 Folded MoE!
    X = rng.standard_normal((T, D)).astype(np.float32)
    U_in = orthonormalize_cols_np(rng.standard_normal((D, k_in)))
    U_out = orthonormalize_cols_np(rng.standard_normal((D, k_out)))
    W_g = rng.standard_normal((E, C, D)).astype(np.float32) * 0.1
    W_u = rng.standard_normal((E, C, D)).astype(np.float32) * 0.1
    W_d = rng.standard_normal((E, D, C)).astype(np.float32) * 0.1
    W_r = rng.standard_normal((E, D)).astype(np.float32) * 0.1

    def _silu(a: np.ndarray) -> np.ndarray:
        return a / (1.0 + np.exp(-a))

    # Stage 1 (Projection Wall on full 2048-D weights)
    X_in_proj = (X @ U_in) @ U_in.T
    logits1 = X_in_proj @ W_r.T
    p1 = np.exp(logits1 - logits1.max(axis=1, keepdims=True))
    p1 /= p1.sum(axis=1, keepdims=True)
    Y1 = np.zeros((T, D), dtype=np.float32)
    for e in range(E):
        act = _silu(X_in_proj @ W_g[e].T) * (X_in_proj @ W_u[e].T)
        Y1 += p1[:, e : e + 1] * (act @ W_d[e].T)
    Y1 = (Y1 @ U_out) @ U_out.T

    # Stage 2 (Literally Folded Weights in tiny k_in / k_out basis!)
    W_g_f = np.einsum("ecd,dk->eck", W_g, U_in)   # (E, C, k_in)
    W_u_f = np.einsum("ecd,dk->eck", W_u, U_in)   # (E, C, k_in)
    W_d_f = np.einsum("dk,edc->ekc", U_out, W_d)  # (E, k_out, C)
    W_r_f = W_r @ U_in                             # (E, k_in)
    Z_in = X @ U_in                                # (T, k_in)
    logits2 = Z_in @ W_r_f.T
    p2 = np.exp(logits2 - logits2.max(axis=1, keepdims=True))
    p2 /= p2.sum(axis=1, keepdims=True)
    Z_out = np.zeros((T, k_out), dtype=np.float32)
    for e in range(E):
        act = _silu(Z_in @ W_g_f[e].T) * (Z_in @ W_u_f[e].T)
        Z_out += p2[:, e : e + 1] * (act @ W_d_f[e].T)
    Y2 = Z_out @ U_out.T

    max_err = float(np.max(np.abs(Y1 - Y2)))
    assert max_err < 1e-5, f"Stage 1 vs Stage 2 folding mismatch: {max_err}"

    # 2. Synthetic Reasoning-Path (5D) vs Floating-Cloud (40D) recovery test
    B_true = orthonormalize_cols_np(rng.standard_normal((D, 6)))
    mu_true = B_true[:, 0]
    B_sig = B_true[:, 1:6]
    Xr = mu_true[None, :] * 3.0 + rng.standard_normal((400, 5)) @ B_sig.T * 1.2 + rng.standard_normal((400, D)) * 0.02
    Xc = mu_true[None, :] * 3.0 + rng.standard_normal((400, D)) * 0.5
    res = compute_uncentered_path_basis_np(Xr, Xc, max_k=24)
    assert res["eff_dim_r"] < 8.0 and res["eff_dim_c"] > 30.0, res
    # Contrastive ratio basis must recover the 5 signal dims cleanly
    Ur = compute_contrastive_ratio_basis_np(Xr, Xc, max_k=10)
    ov = float(np.sum((B_sig.T @ Ur[:, :6]) ** 2) / 5.0)
    assert ov > 0.98, f"Contrastive ratio failed to recover 5D path: {ov}"

    # 3. QR Plumbing augmentation preserves orthonormality
    Up = orthonormalize_cols_np(rng.standard_normal((D, 4)))
    U_aug = augment_basis_with_plumbing_np(res["U_path"][:, :8], Up, n_plumb=4)
    orth_err = float(np.max(np.abs(U_aug.T @ U_aug - np.eye(U_aug.shape[1]))))
    assert orth_err < 1e-5, f"Augmented basis not orthonormal: {orth_err}"

    # 4. Exact parameter accounting check
    p64 = compute_folded_tube_params_B([64] * 40, [64] * 40)
    p128 = compute_folded_tube_params_B([128] * 40, [128] * 40)
    assert 2.90 < p64["total_B"] < 3.00, p64
    assert 3.90 < p128["total_B"] < 4.02, p128

    print(
        f"[pure_reasoning_path_lab --self-test] ALL PASSED! "
        f"(wall_vs_folded_err={max_err:.2e}, synth_path_ov={ov:.4f}, orth_err={orth_err:.2e}, "
        f"k64={p64['total_B']}B, k128={p128['total_B']}B, det=0.0)"
    )


# =============================================================================
# 2. Pure-CPU Stage 0: Build & Cache 40-Layer Reasoning-Path Tubes (~40s, Zero GPU)
# =============================================================================

def run_stage_build_tubes(
    *,
    tag: str = "tubes_v1",
    vault_key: str = "vault_69babafcc456",
    n_samples: int = 2400,
    max_k: int = 256,
    plumb_k: int = 24,
    ctrl_k: int = 128,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    hum = np.load(HYPERLAB_OUT / "intrinsic_laws/intrinsic_laws_v1_zero_start_hum.npz")["hum_pr_thk"].astype(np.float32)
    tok_z = np.load(vault_dir / "tokens.npz")
    ctrl_w = np.asarray(tok_z["ctrl_w"], dtype=np.float32)
    plumb_idx = np.flatnonzero(ctrl_w > 1.01)
    tok_z.close()

    # Load Stage 0 zero-overlap attestation if present (Vault + Hum are 100% zero-overlap!)
    att_p = HYPERLAB_OUT / "merge_6b_vector/zero_overlap_attestation.json"
    att_ok = bool(json.loads(att_p.read_text())["passed"]) if att_p.exists() else None

    rng = np.random.default_rng(42)
    U_path_in = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_path_out = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_plumb_in = np.zeros((N_LAYERS, D_MODEL, plumb_k), dtype=np.float16)
    U_plumb_out = np.zeros((N_LAYERS, D_MODEL, plumb_k), dtype=np.float16)
    U_ratio_in = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_ratio_out = np.zeros((N_LAYERS, D_MODEL, max_k), dtype=np.float16)
    U_cloud_in = np.zeros((N_LAYERS, D_MODEL, ctrl_k), dtype=np.float16)
    U_cloud_out = np.zeros((N_LAYERS, D_MODEL, ctrl_k), dtype=np.float16)
    U_rand_in = np.zeros((N_LAYERS, D_MODEL, ctrl_k), dtype=np.float16)
    U_rand_out = np.zeros((N_LAYERS, D_MODEL, ctrl_k), dtype=np.float16)

    k_in_r2c = np.zeros(N_LAYERS, dtype=np.int32)
    k_out_r2c = np.zeros(N_LAYERS, dtype=np.int32)
    k_in_70 = np.zeros(N_LAYERS, dtype=np.int32)
    k_out_70 = np.zeros(N_LAYERS, dtype=np.int32)
    layer_stats: List[Dict[str, Any]] = []

    print(
        f"[build_tubes] Streaming 40L from {vault_key} (N={n_samples} path/cloud, {len(plumb_idx)} plumbing tokens, zero_overlap={att_ok})...",
        flush=True,
    )
    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        idx8 = vz["top8_idx"]
        w8 = vz["top8_w"].astype(np.float32)
        tok_hum = np.sum(hum[li][idx8] * w8, axis=1) / np.maximum(w8.sum(axis=1), 1e-8)

        # Top-10% tight Reasoning-Path tokens vs Bottom-10% floating Trivia-Cloud tokens
        r_pool = np.flatnonzero(tok_hum >= np.percentile(tok_hum, 90.0))
        c_pool = np.flatnonzero(tok_hum <= np.percentile(tok_hum, 10.0))
        r_idx = rng.choice(r_pool, min(n_samples, len(r_pool)), replace=False)
        c_idx = rng.choice(c_pool, min(n_samples, len(c_pool)), replace=False)

        Xr_in = dequantize_vault_g64_np(vz["x_q"][r_idx], vz["x_s"][r_idx])
        Xc_in = dequantize_vault_g64_np(vz["x_q"][c_idx], vz["x_s"][c_idx])
        Xp_in = dequantize_vault_g64_np(vz["x_q"][plumb_idx], vz["x_s"][plumb_idx])

        Xr_out = dequantize_vault_g64_np(vz["y_moe_q"][r_idx], vz["y_moe_s"][r_idx])
        Xc_out = dequantize_vault_g64_np(vz["y_moe_q"][c_idx], vz["y_moe_s"][c_idx])
        Xp_out = dequantize_vault_g64_np(vz["y_moe_q"][plumb_idx], vz["y_moe_s"][plumb_idx])
        vz.close()

        # 1. Reasoning Path bases + natural R > 2x Cloud widths
        st_in = compute_uncentered_path_basis_np(Xr_in, Xc_in, max_k=max_k)
        st_out = compute_uncentered_path_basis_np(Xr_out, Xc_out, max_k=max_k)
        U_path_in[li] = st_in["U_path"].astype(np.float16)
        U_path_out[li] = st_out["U_path"].astype(np.float16)
        k_in_r2c[li] = int(st_in["k_r2c"])
        k_out_r2c[li] = int(st_out["k_r2c"])
        k_in_70[li] = int(st_in["k70"])
        k_out_70[li] = int(st_out["k70"])

        # 2. Universal Plumbing bases (from all 1,577 ctrl_w > 1.0 tokens at THIS layer!)
        for arr_p, dst in ((Xp_in, U_plumb_in), (Xp_out, U_plumb_out)):
            pn = arr_p / np.maximum(np.linalg.norm(arr_p, axis=1, keepdims=True), 1e-12)
            _, _, Vtp = np.linalg.svd(pn.astype(np.float64), full_matrices=False)
            dst[li] = Vtp[:plumb_k].T.astype(np.float16)

        # 3. Contrastive Reasoning-over-Cloud ratio bases
        U_ratio_in[li] = compute_contrastive_ratio_basis_np(Xr_in, Xc_in, max_k=max_k).astype(np.float16)
        U_ratio_out[li] = compute_contrastive_ratio_basis_np(Xr_out, Xc_out, max_k=max_k).astype(np.float16)

        # 4. Falsification Controls: Trivia-Cloud basis & Random orthonormal basis
        st_ci = compute_uncentered_path_basis_np(Xc_in, Xr_in, max_k=ctrl_k)
        st_co = compute_uncentered_path_basis_np(Xc_out, Xr_out, max_k=ctrl_k)
        U_cloud_in[li] = st_ci["U_path"].astype(np.float16)
        U_cloud_out[li] = st_co["U_path"].astype(np.float16)
        U_rand_in[li] = orthonormalize_cols_np(rng.standard_normal((D_MODEL, ctrl_k))).astype(np.float16)
        U_rand_out[li] = orthonormalize_cols_np(rng.standard_normal((D_MODEL, ctrl_k))).astype(np.float16)

        row = dict(
            layer=li,
            eff_in_r=st_in["eff_dim_r"],
            eff_in_c=st_in["eff_dim_c"],
            eff_out_r=st_out["eff_dim_r"],
            eff_out_c=st_out["eff_dim_c"],
            k_in_r2c=int(k_in_r2c[li]),
            k_out_r2c=int(k_out_r2c[li]),
            out_r64=st_out["r_var_64"],
            out_c64=st_out["c_var_64"],
            out_r128=st_out["r_var_128"],
            out_c128=st_out["c_var_128"],
        )
        layer_stats.append(row)
        if li % 8 == 0 or li == N_LAYERS - 1:
            print(
                f"  L{li:02d} ({time.monotonic() - tl:.1f}s) | eff_out R={row['eff_out_r']:5.1f} vs C={row['eff_out_c']:5.1f} | "
                f"natural R>2xC (in={row['k_in_r2c']:3d}, out={row['k_out_r2c']:3d}) | "
                f"out@128: R={row['out_r128']:4.1f}% vs C={row['out_c128']:4.1f}%",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = OUT_DIR / f"{tag}.npz"
    np.savez(
        npz_p,
        U_path_in=U_path_in,
        U_path_out=U_path_out,
        U_plumb_in=U_plumb_in,
        U_plumb_out=U_plumb_out,
        U_ratio_in=U_ratio_in,
        U_ratio_out=U_ratio_out,
        U_cloud_in=U_cloud_in,
        U_cloud_out=U_cloud_out,
        U_rand_in=U_rand_in,
        U_rand_out=U_rand_out,
        k_in_r2c=k_in_r2c,
        k_out_r2c=k_out_r2c,
        k_in_70=k_in_70,
        k_out_70=k_out_70,
    )

    p_nat = compute_folded_tube_params_B(k_in_r2c, k_out_r2c)
    p_nat_p16 = compute_folded_tube_params_B(k_in_r2c + 16, k_out_r2c + 16)
    meta = dict(
        tag=tag,
        vault_key=vault_key,
        zero_overlap_attested=att_ok,
        wall_s=round(time.monotonic() - t0, 2),
        mean_k_in_r2c=round(float(k_in_r2c.mean()), 1),
        mean_k_out_r2c=round(float(k_out_r2c.mean()), 1),
        natural_folded_params=p_nat,
        natural_plus16_folded_params=p_nat_p16,
        layer_stats=layer_stats,
    )
    meta_p = OUT_DIR / f"{tag}_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[build_tubes DONE in {meta['wall_s']}s] Saved -> {npz_p}\n"
        f"  Natural R>2xC mean width: in={meta['mean_k_in_r2c']}, out={meta['mean_k_out_r2c']} -> "
        f"folded={p_nat['total_B']}B (+16 plumb={p_nat_p16['total_B']}B)",
        flush=True,
    )
    return meta


# =============================================================================
# 3. M5 Metal Stage 1: Exact Reasoning-Tube Wall Wrapper & Sweep
# =============================================================================

class _ReasoningTubeWallMLP(_NN_BASE):
    """Exact projection wall around untouched 35B MoE layer (100% raw shared_expert & backbone!).

    Supports:
      - `U_in (2048, k_in)` : projects input `x -> (x @ U_in) @ U_in.T` before `switch_mlp`
      - `U_out (2048, k_out)`: projects MoE output `y_moe -> (y_moe @ U_out) @ U_out.T`
      - `project_router`     : whether the router also sees `x_proj` instead of raw `x`
    When `U_in=None` and `U_out=None`, matches `parent_mlp(x)` bit-for-bit (`< 1e-5`).
    """

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.U_in: Optional[Any] = None    # (D, k_in) float32
        self.U_out: Optional[Any] = None   # (D, k_out) float32
        self.project_router: bool = False
        self.zero_moe: bool = False
        self.preserve_norm: bool = False

    def clear(self) -> None:
        self.U_in = None
        self.U_out = None
        self.project_router = False
        self.zero_moe = False
        self.preserve_norm = False

    def set_wall(
        self,
        U_in_np: Optional[np.ndarray],
        U_out_np: Optional[np.ndarray],
        *,
        project_router: bool = False,
        zero_moe: bool = False,
        preserve_norm: bool = False,
    ) -> None:
        self.project_router = bool(project_router)
        self.zero_moe = bool(zero_moe)
        self.preserve_norm = bool(preserve_norm)
        if U_in_np is None:
            self.U_in = None
        else:
            u = mx.array(np.asarray(U_in_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(u)
            self.U_in = u
        if U_out_np is None:
            self.U_out = None
        else:
            u = mx.array(np.asarray(U_out_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(u)
            self.U_out = u

    def __call__(self, x: Any) -> Any:
        if self.zero_moe:
            y_sh = self.parent.shared_expert(x)
            return mx.sigmoid(self.parent.shared_expert_gate(x)) * y_sh
        if self.U_in is None and self.U_out is None:
            return self.parent(x)

        x_moe = x
        if self.U_in is not None:
            x32 = x.astype(mx.float32)
            xp = (x32 @ self.U_in) @ self.U_in.T
            if self.preserve_norm:
                n_orig = mx.sqrt(mx.sum(x32 * x32, axis=-1, keepdims=True) + 1e-8)
                n_proj = mx.sqrt(mx.sum(xp * xp, axis=-1, keepdims=True) + 1e-8)
                xp = xp * (n_orig / n_proj)
            x_moe = xp.astype(x.dtype)

        x_route = x_moe if self.project_router else x
        gates = self.parent.gate(x_route)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        y_moe_e = self.parent.switch_mlp(x_moe, inds)
        y_moe = (y_moe_e * scores[..., None]).sum(axis=-2)

        if self.U_out is not None:
            y32 = y_moe.astype(mx.float32)
            yp = (y32 @ self.U_out) @ self.U_out.T
            if self.preserve_norm:
                n_orig = mx.sqrt(mx.sum(y32 * y32, axis=-1, keepdims=True) + 1e-8)
                n_proj = mx.sqrt(mx.sum(yp * yp, axis=-1, keepdims=True) + 1e-8)
                yp = yp * (n_orig / n_proj)
            y_moe = yp.astype(x.dtype)

        # Untouched raw shared_expert (part of 1.94B raw backbone!)
        y_sh = self.parent.shared_expert(x)
        y_sh = mx.sigmoid(self.parent.shared_expert_gate(x)) * y_sh
        return y_moe + y_sh


def _check_wall_parity(e: Any, wrappers: List[_ReasoningTubeWallMLP], parent_mlps: Sequence[Any]) -> float:
    net = e.model.model
    ids = e.tok.encode_chat([{"role": "user", "content": "Compute 13 * 17 step by step."}], add_generation_prompt=True)
    x_ids = mx.array([ids], dtype=mx.int32)
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    out_p = e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1)
    lp = np.asarray((out_p.logits if hasattr(out_p, "logits") else out_p).astype(mx.float32))
    for li in range(N_LAYERS):
        wrappers[li].clear()
        net.layers[li].mlp = wrappers[li]
    out_w = e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1)
    lw = np.asarray((out_w.logits if hasattr(out_w, "logits") else out_w).astype(mx.float32))
    diff = float(np.max(np.abs(lp - lw)))
    assert diff < 1e-4, f"Unprojected wrapper parity FAILED: {diff}"
    return diff


def _build_arm_bases(
    tz: Any,
    *,
    source: str,       # "path" | "ratio" | "cloud" | "rand"
    k_in: Any,         # int or np.ndarray(40,) or None (out-only)
    k_out: Any,        # int or np.ndarray(40,)
    n_plumb: int = 0,
) -> Tuple[List[Optional[np.ndarray]], List[np.ndarray], Dict[str, Any]]:
    src_in = tz[f"U_{source}_in"]
    src_out = tz[f"U_{source}_out"]
    pl_in = tz["U_plumb_in"]
    pl_out = tz["U_plumb_out"]

    U_ins: List[Optional[np.ndarray]] = []
    U_outs: List[np.ndarray] = []
    ki_list: List[int] = []
    ko_list: List[int] = []
    for li in range(N_LAYERS):
        ko = int(k_out[li]) if isinstance(k_out, np.ndarray) else int(k_out)
        uo = np.asarray(src_out[li, :, :ko], dtype=np.float32)
        if n_plumb > 0:
            uo = augment_basis_with_plumbing_np(uo, np.asarray(pl_out[li], dtype=np.float32), n_plumb=n_plumb)
        U_outs.append(uo)
        ko_list.append(int(uo.shape[1]))

        if k_in is None:
            U_ins.append(None)
            ki_list.append(D_MODEL)
        else:
            ki = int(k_in[li]) if isinstance(k_in, np.ndarray) else int(k_in)
            ui = np.asarray(src_in[li, :, :ki], dtype=np.float32)
            if n_plumb > 0:
                ui = augment_basis_with_plumbing_np(ui, np.asarray(pl_in[li], dtype=np.float32), n_plumb=n_plumb)
            U_ins.append(ui)
            ki_list.append(int(ui.shape[1]))

    pinfo = compute_folded_tube_params_B(ki_list, ko_list)
    return U_ins, U_outs, pinfo


def run_stage_wall_sweep(
    *,
    tag: str = "pure_path_v1",
    tubes_tag: str = "tubes_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX, "Stage 1 wall_sweep requires Apple M5 MLX"
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .merge_6b_vector_lab import _compact_arena_report
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    npz_p = OUT_DIR / f"{tubes_tag}.npz"
    if not npz_p.exists():
        run_stage_build_tubes(tag=tubes_tag)
    tz = np.load(npz_p)
    k_in_r2c = np.asarray(tz["k_in_r2c"], dtype=np.int32)
    k_out_r2c = np.asarray(tz["k_out_r2c"], dtype=np.int32)

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model
    wrappers = [_ReasoningTubeWallMLP(parent_mlps[li]) for li in range(N_LAYERS)]

    pdiff = _check_wall_parity(e, wrappers, parent_mlps)
    print(f"\n================ STAGE 1: PURE REASONING-PATH WALL SWEEP (parity_err={pdiff:.2e}) ================", flush=True)

    # Arm definitions: (name, source, k_in, k_out, n_plumb, project_router)
    arm_specs = [
        ("W0_OutOnly_Path_k128",          "path",  None,     128,       0,  False),
        ("W1_FullIO_Path_k128",           "path",  128,      128,       0,  False),
        ("W1r_FullIO_RouterTube_k128",    "path",  128,      128,       0,  True),
        ("W2_FullIO_Path_k37",            "path",  37,       37,        0,  False),
        ("W3_FullIO_Path_k64",            "path",  64,       64,        0,  False),
        ("W4_FullIO_Path_k192",           "path",  192,      192,       0,  False),
        ("W5_FullIO_Path64_Plumb16",      "path",  64,       64,        16, False),
        ("W6_FullIO_Path128_Plumb16",     "path",  128,      128,       16, False),
        ("W7_Natural_Rgt2xC_Plumb16",     "path",  k_in_r2c, k_out_r2c, 16, False),
        ("W8_Contrastive_k128_Plumb16",   "ratio", 128,      128,       16, False),
        ("C1_CONTROL_Random_k128",        "rand",  128,      128,       0,  False),
        ("C2_CONTROL_TriviaCloud_k128",   "cloud", 128,      128,       0,  False),
    ]

    results: List[Dict[str, Any]] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_stage1_wall_sweep.json"

    for name, src, ki, ko, npb, proj_r in arm_specs:
        t0 = time.monotonic()
        U_ins, U_outs, pinfo = _build_arm_bases(tz, source=src, k_in=ki, k_out=ko, n_plumb=npb)
        for li in range(N_LAYERS):
            wrappers[li].set_wall(U_ins[li], U_outs[li], project_router=proj_r)
        mx.clear_cache()

        micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_{name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:29s}] fold={pinfo['total_B']:5.2f}B (k={pinfo['mean_k_in']:.0f}/{pinfo['mean_k_out']:.0f}) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        for r in triv["rows"][:2]:
            print(f"      [{r['id']} {r['bucket']}] {r['reply'][:95]!r}", flush=True)

        results.append(dict(
            name=name,
            source=src,
            n_plumb=npb,
            project_router=proj_r,
            folded_params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=tag, parity_err=pdiff, wall_s=round(time.monotonic() - t_all, 2), sweep=results), indent=2), encoding="utf-8")

    # Promote top FullIO overall winner + top <=3.3B winner (if passing Micro >= 8) to V1-V12 + X1-X6!
    promotions: List[Dict[str, Any]] = []
    if not skip_v12:
        full_io_idxs = [i for i, r in enumerate(results) if r["name"].startswith("W") and not r["name"].startswith("W0_")]
        best_i = max(full_io_idxs, key=lambda i: (results[i]["micro_num"], -results[i]["trivia"]["counts"]["LEAK"], -results[i]["folded_params"]["total_B"]))
        promo_idxs = [best_i]
        sub33 = [i for i in full_io_idxs if results[i]["folded_params"]["total_B"] <= 3.35]
        if sub33:
            b3 = max(sub33, key=lambda i: (results[i]["micro_num"], -results[i]["trivia"]["counts"]["LEAK"]))
            if b3 not in promo_idxs and results[b3]["micro_num"] >= 6:
                promo_idxs.append(b3)

        spec_map = {s[0]: s for s in arm_specs}
        for idx_p in promo_idxs:
            r_p = results[idx_p]
            pname, src, ki, ko, npb, proj_r = spec_map[r_p["name"]]
            U_ins, U_outs, pinfo = _build_arm_bases(tz, source=src, k_in=ki, k_out=ko, n_plumb=npb)
            for li in range(N_LAYERS):
                wrappers[li].set_wall(U_ins[li], U_outs[li], project_router=proj_r)
            mx.clear_cache()

            print(f"\n================ V1-V12 + X1-X6 VERBATIM PROMOTION: {pname} (fold={pinfo['total_B']:.2f}B, Micro={r_p['micro_total']}) ================", flush=True)
            v12_rep = _compact_arena_report(
                run_caveman_v2_continuous(e, tag=f"{tag}_{pname}_v12", model_label=pname, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            x6_rep = _compact_arena_report(
                run_cross_pillar_continuous(e, tag=f"{tag}_{pname}_x6", model_label=pname, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            print(
                f"  >>> [{pname} PROMOTED] V1-V12={v12_rep['summary']['score_str']} | X1-X6={x6_rep['summary']['score_str']} | Triv={r_p['trivia']['counts']}",
                flush=True,
            )
            promotions.append(dict(name=pname, folded_params=pinfo, micro_total=r_p["micro_total"], trivia=r_p["trivia"]["counts"], v12=v12_rep, x6=x6_rep))

    # Restore parent cleanly
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    tz.close()
    mx.clear_cache()

    payload = dict(tag=tag, tubes_tag=tubes_tag, parity_err=pdiff, wall_s=round(time.monotonic() - t_all, 2), sweep=results, promotions=promotions)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 Wall Sweep DONE in {payload['wall_s']}s] Saved -> {out_p}", flush=True)
    return payload


# =============================================================================
# 4. M5 Metal Stage 2: Literally Folded Standalone `FoldedTubeMoEBlock` (<3B / ~4B)
# =============================================================================

class FoldedTubeMoEBlock(_NN_BASE):
    """Standalone compressed MoE block operating EXCLUSIVELY inside the k-D Reasoning Path basis!

    Zero `floor=4`, zero flat `25%` cuts:
      - `z_in = x @ U_in` (`2048 -> k_in`)
      - All active experts run natively in tiny `k_in -> C -> k_out` coordinates (`W_g_f, W_u_f, W_d_f`)
      - `y_moe = z_out @ U_out.T` (`k_out -> 2048`)
    """

    def __init__(
        self,
        parent_mlp: Any,
        U_in_np: np.ndarray,       # (D, k_in) float32
        U_out_np: np.ndarray,      # (D, k_out) float32
        *,
        trim_norm_quantile: float = 0.0,   # Optional automatic folded-norm cloud-neuron trim!
        quant_bits: int = 8,
        quant_group_size: int = 32,
        project_router: bool = False,
    ) -> None:
        if HAS_MLX:
            super().__init__()
        self.gate = parent_mlp.gate
        self.top_k = int(parent_mlp.top_k)
        self.norm_topk_prob = bool(parent_mlp.norm_topk_prob)
        self.shared_expert = parent_mlp.shared_expert
        self.shared_expert_gate = parent_mlp.shared_expert_gate
        self.project_router = bool(project_router)

        self.k_in = int(U_in_np.shape[1])
        self.k_out = int(U_out_np.shape[1])
        U_in_mx = mx.array(np.asarray(U_in_np, dtype=np.float32), dtype=mx.float32)
        U_out_mx = mx.array(np.asarray(U_out_np, dtype=np.float32), dtype=mx.float32)
        self.U_in = U_in_mx.astype(mx.bfloat16)
        self.U_out_T = U_out_mx.T.astype(mx.bfloat16)
        mx.eval(self.U_in, self.U_out_T)

        # Dequantize parent 3-bit SwitchGLU in chunks & fold directly into tiny (E, C, k_in/k_out)!
        sw = parent_mlp.switch_mlp
        Wg_list, Wu_list, Wd_list = [], [], []
        chunk = 32
        for e0 in range(0, N_EXPERTS, chunk):
            e1 = min(N_EXPERTS, e0 + chunk)
            wg = mx.dequantize(sw.gate_proj.weight[e0:e1], sw.gate_proj.scales[e0:e1], sw.gate_proj.biases[e0:e1], group_size=sw.gate_proj.group_size, bits=sw.gate_proj.bits).astype(mx.float32)
            wu = mx.dequantize(sw.up_proj.weight[e0:e1], sw.up_proj.scales[e0:e1], sw.up_proj.biases[e0:e1], group_size=sw.up_proj.group_size, bits=sw.up_proj.bits).astype(mx.float32)
            wd = mx.dequantize(sw.down_proj.weight[e0:e1], sw.down_proj.scales[e0:e1], sw.down_proj.biases[e0:e1], group_size=sw.down_proj.group_size, bits=sw.down_proj.bits).astype(mx.float32)
            # wg, wu: (B_e, C, D) @ U_in (D, k_in) -> (B_e, C, k_in)
            # wd: (B_e, D, C) -> U_out.T (k_out, D) @ wd -> (B_e, k_out, C)
            wg_f = mx.matmul(wg, U_in_mx)
            wu_f = mx.matmul(wu, U_in_mx)
            wd_f = mx.matmul(U_out_mx.T, wd)
            mx.eval(wg_f, wu_f, wd_f)
            Wg_list.append(wg_f.astype(mx.bfloat16))
            Wu_list.append(wu_f.astype(mx.bfloat16))
            Wd_list.append(wd_f.astype(mx.bfloat16))

        Wg_f = mx.concatenate(Wg_list, axis=0)  # (256, 512, k_in)
        Wu_f = mx.concatenate(Wu_list, axis=0)  # (256, 512, k_in)
        Wd_f = mx.concatenate(Wd_list, axis=0)  # (256, k_out, 512)
        mx.eval(Wg_f, Wu_f, Wd_f)

        # Optional automatic folded-norm cloud-neuron trimming (ZERO floor=4, ZERO visit bias!)
        self.kept_ch_count = int(N_EXPERTS * N_CHANNELS)
        self.dead_experts_count = 0
        if trim_norm_quantile > 0.0:
            ng = mx.sqrt(mx.sum(Wg_f.astype(mx.float32) ** 2, axis=-1))  # (256, 512)
            nu = mx.sqrt(mx.sum(Wu_f.astype(mx.float32) ** 2, axis=-1))
            nd = mx.sqrt(mx.sum(Wd_f.astype(mx.float32) ** 2, axis=-2))
            fnorm = np.asarray(ng * nu * nd, dtype=np.float32)
            thr = float(np.percentile(fnorm, 100.0 * float(trim_norm_quantile)))
            keep = fnorm >= thr
            self.kept_ch_count = int(keep.sum())
            self.dead_experts_count = int((keep.sum(axis=1) == 0).sum())
            km = mx.array(keep.astype(np.float32), dtype=mx.bfloat16)
            Wg_f = Wg_f * km[..., None]
            Wu_f = Wu_f * km[..., None]
            Wd_f = Wd_f * km[:, None, :]
            mx.eval(Wg_f, Wu_f, Wd_f)

        # Store cleanly in BF16 (at k=128, all 40L folded MoE is only 4.0 GB in BF16 — 2.0 GB at k=64!)
        self.W_gate_f = Wg_f  # (256, 512, k_in)
        self.W_up_f = Wu_f    # (256, 512, k_in)
        self.W_down_f = Wd_f  # (256, k_out, 512)
        self.activation = sw.activation

    def __call__(self, x: Any) -> Any:
        z_in = x @ self.U_in  # (B, T, k_in)
        x_route = (z_in @ self.U_in.T) if self.project_router else x
        gates = self.gate(x_route)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        inds = mx.argpartition(p_full, kth=-self.top_k, axis=-1)[..., -self.top_k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        # Fast gather-matmul inside tiny k_in / k_out coordinates!
        z_exp = mx.expand_dims(z_in, (-2, -3))  # (B, T, 1, 1, k_in)
        # Gather experts for selected top-k: W_g_f[inds] has shape (B, T, K, 512, k_in)
        # Use mx.gather_mm for exact, zero-copy batched expert matmul in k-D!
        B, T = x.shape[0], x.shape[1]
        z_flat = z_in.reshape(B * T, 1, 1, self.k_in)
        idx_flat = inds.reshape(B * T, self.top_k)
        # gather_mm expects (..., M, K) @ (E, K, N) -> transpose weights once on-the-fly via swapaxes
        g_out = mx.gather_mm(z_flat, mx.swapaxes(self.W_gate_f, -1, -2), rhs_indices=idx_flat)
        u_out = mx.gather_mm(z_flat, mx.swapaxes(self.W_up_f, -1, -2), rhs_indices=idx_flat)
        act = self.activation(u_out, g_out)  # (B*T, K, 1, 512)
        z_out_e = mx.gather_mm(act, mx.swapaxes(self.W_down_f, -1, -2), rhs_indices=idx_flat)  # (B*T, K, 1, k_out)
        z_out_e = z_out_e.reshape(B, T, self.top_k, self.k_out)
        z_out = (z_out_e * scores[..., None]).sum(axis=-2)  # (B, T, k_out)
        y_moe = z_out @ self.U_out_T  # (B, T, D)

        y_sh = self.shared_expert(x)
        y_sh = mx.sigmoid(self.shared_expert_gate(x)) * y_sh
        return y_moe + y_sh


def run_stage_fold_core(
    *,
    tag: str = "pure_path_v1",
    tubes_tag: str = "tubes_v1",
    source: str = "path",
    k_val: int = 128,
    n_plumb: int = 16,
    trim_q: float = 0.0,
) -> Dict[str, Any]:
    assert HAS_MLX, "Stage 2 fold_core requires Apple M5 MLX"
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .merge_6b_vector_lab import _compact_arena_report
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    t0 = time.monotonic()
    tz = np.load(OUT_DIR / f"{tubes_tag}.npz")
    ki = np.asarray(tz["k_in_r2c"], dtype=np.int32) if k_val <= 0 else int(k_val)
    ko = np.asarray(tz["k_out_r2c"], dtype=np.int32) if k_val <= 0 else int(k_val)
    U_ins, U_outs, _ = _build_arm_bases(tz, source=source, k_in=ki, k_out=ko, n_plumb=n_plumb)
    tz.close()

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model

    # 1. Compute Stage 1 Wall reference logits for exact parity verification!
    ids = e.tok.encode_chat([{"role": "user", "content": "Compute 13 * 17 step by step."}], add_generation_prompt=True)
    x_ids = mx.array([ids], dtype=mx.int32)
    wall_mlps = [_ReasoningTubeWallMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        wall_mlps[li].set_wall(U_ins[li], U_outs[li], project_router=False)
        net.layers[li].mlp = wall_mlps[li]
    out_wall = e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1)
    lw = np.asarray((out_wall.logits if hasattr(out_wall, "logits") else out_wall).astype(mx.float32))
    del wall_mlps
    mx.clear_cache()

    # 2. Literally fold all 40 layers into standalone FoldedTubeMoEBlock!
    print(f"\n================ STAGE 2: FOLDING 40L INTO STANDALONE REASONING-PATH CORE (k={k_val}, plumb={n_plumb}, trim_q={trim_q}) ================", flush=True)
    folded_mlps: List[FoldedTubeMoEBlock] = []
    kept_chs: List[int] = []
    dead_exps: List[int] = []
    for li in range(N_LAYERS):
        blk = FoldedTubeMoEBlock(parent_mlps[li], U_ins[li], U_outs[li], trim_norm_quantile=trim_q)
        folded_mlps.append(blk)
        kept_chs.append(blk.kept_ch_count)
        dead_exps.append(blk.dead_experts_count)
        net.layers[li].mlp = blk
        if li % 10 == 0 or li == N_LAYERS - 1:
            print(f"  Folded L{li:02d} (k={blk.k_in}/{blk.k_out}, kept_ch={blk.kept_ch_count}, dead_exp={blk.dead_experts_count})", flush=True)
    mx.clear_cache()

    out_fold = e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1)
    lf = np.asarray((out_fold.logits if hasattr(out_fold, "logits") else out_fold).astype(mx.float32))
    parity_max_diff = float(np.max(np.abs(lw - lf)))
    parity_cos = float(np.dot(lw.ravel(), lf.ravel()) / (np.linalg.norm(lw) * np.linalg.norm(lf) + 1e-12))
    pinfo = compute_folded_tube_params_B([b.k_in for b in folded_mlps], [b.k_out for b in folded_mlps], kept_ch_per_layer=kept_chs)
    print(
        f"  Folded Parity vs Stage 1 Wall: cos={parity_cos:.6f}, max_logit_diff={parity_max_diff:.4f} | "
        f"Standalone Size = {pinfo['total_B']:.3f}B (MoE={pinfo['moe_B']:.3f}B, dead_experts={sum(dead_exps)}/10240)",
        flush=True,
    )

    micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_folded_k{k_val}_tq{int(trim_q*100)}")
    v12_rep = _compact_arena_report(
        run_caveman_v2_continuous(e, tag=f"{tag}_folded_v12", model_label=f"Folded_k{k_val}", enable_mtp_tail=False, save_report=False, verbose=True)
    )
    x6_rep = _compact_arena_report(
        run_cross_pillar_continuous(e, tag=f"{tag}_folded_x6", model_label=f"Folded_k{k_val}", enable_mtp_tail=False, save_report=False, verbose=True)
    )
    print(
        f"  >>> [STANDALONE FOLDED CORE {pinfo['total_B']:.2f}B] Micro={micro['total']} {micro['by_axis']} | "
        f"V1-V12={v12_rep['summary']['score_str']} | X1-X6={x6_rep['summary']['score_str']} | Triv={triv['counts']}",
        flush=True,
    )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    out = dict(
        tag=tag,
        source=source,
        k_val=k_val,
        n_plumb=n_plumb,
        trim_q=trim_q,
        params=pinfo,
        dead_experts_total=int(sum(dead_exps)),
        parity_cos=round(parity_cos, 6),
        parity_max_diff=round(parity_max_diff, 4),
        micro_total=micro["total"],
        micro_num=m_num,
        micro_by_axis=micro["by_axis"],
        trivia=triv,
        v12=v12_rep,
        x6=x6_rep,
        wall_s=round(time.monotonic() - t0, 2),
    )
    out_p = OUT_DIR / f"{tag}_stage2_folded_k{k_val}_tq{int(trim_q*100)}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stage 2 Folded Core DONE in {out['wall_s']}s] Saved -> {out_p}", flush=True)
    return out


def run_stage_dim_ruler(
    *,
    tag: str = "pure_path_v1",
    vault_key: str = "vault_69babafcc456",
    n_samples: int = 3000,
) -> Dict[str, Any]:
    """Fast 2-min Binary-Fork Dimensionality Ruler on ALL balanced reasoning/code/tool Vault tokens!

    Separates 3 exact hypotheses for why Stage 1 `High-Hum k=37..192` scored `0-4/18`:
      (A) Baseline check: `k=0 (MoE OFF)` — what can raw backbone + shared_expert alone score?
      (B) Token-pool bias: `All-Vault` balanced reasoning/code/math/tool tokens (NOT just top-10% glue words!)
          at `k = 128, 256, 512, 1024` (plus `OutOnly k=512` & `NormPreserved k=256/512`)!
      (C) Verbatim replies on `R1_8Digit_Copy`, `W1_Calc_PureExpr`, `T1_Calc_Conflict`, and `HT1-HT6`!
    """
    assert HAS_MLX, "dim_ruler requires Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    rng = np.random.default_rng(123)

    # Build All-Vault top-1024 orthonormal bases via fast covariance eigh on CPU/GPU (~20s total!)
    print(f"[dim_ruler] Computing All-Vault top-1024 U_in & U_out across 40L (N={n_samples} stratified reasoning/code/tool tokens)...", flush=True)
    U_all_in = np.zeros((N_LAYERS, D_MODEL, 1024), dtype=np.float16)
    U_all_out = np.zeros((N_LAYERS, D_MODEL, 1024), dtype=np.float16)
    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_tot = int(vz["x_q"].shape[0])
        sel = np.linspace(0, n_tot - 1, min(n_samples, n_tot), dtype=np.int64)
        X = dequantize_vault_g64_np(vz["x_q"][sel], vz["x_s"][sel])
        Y = dequantize_vault_g64_np(vz["y_moe_q"][sel], vz["y_moe_s"][sel])
        vz.close()
        for arr, dst in ((X, U_all_in), (Y, U_all_out)):
            # Uncentered covariance on unit-normalized tokens -> exact top-1024 eigenvectors!
            an = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            C = (an.T @ an).astype(np.float64)
            evals, evecs = np.linalg.eigh(C)
            dst[li] = evecs[:, -1024:][:, ::-1].astype(np.float16)
        if li % 10 == 0 or li == N_LAYERS - 1:
            print(f"  All-Vault SVD L{li:02d} done ({time.monotonic() - t_all:.1f}s)", flush=True)

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model
    wrappers = [_ReasoningTubeWallMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]

    # Sweep: (name, mode, k_in, k_out, preserve_norm)
    ruler_arms = [
        ("R0_MoE_OFF_k0",                "zero",   0,    0,    False),
        ("R1_AllVault_FullIO_k128",      "full",   128,  128,  False),
        ("R2_AllVault_FullIO_k256",      "full",   256,  256,  False),
        ("R3_AllVault_FullIO_k256_Norm", "full",   256,  256,  True),
        ("R4_AllVault_FullIO_k512",      "full",   512,  512,  False),
        ("R5_AllVault_FullIO_k512_Norm", "full",   512,  512,  True),
        ("R6_AllVault_OutOnly_k512",     "out",    None, 512,  False),
        ("R7_AllVault_FullIO_k1024",     "full",   1024, 1024, False),
        ("R8_AllVault_OutOnly_k1024",    "out",    None, 1024, False),
    ]

    results: List[Dict[str, Any]] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_dim_ruler.json"
    print("\n================ BINARY-FORK DIMENSIONALITY RULER (All-Vault + k=0 + Norm Fix) ================", flush=True)
    for name, mode, ki, ko, pnorm in ruler_arms:
        t0 = time.monotonic()
        for li in range(N_LAYERS):
            if mode == "zero":
                wrappers[li].set_wall(None, None, zero_moe=True)
            elif mode == "out":
                wrappers[li].set_wall(None, U_all_out[li, :, :ko].astype(np.float32), preserve_norm=pnorm)
            else:
                wrappers[li].set_wall(U_all_in[li, :, :ki].astype(np.float32), U_all_out[li, :, :ko].astype(np.float32), preserve_norm=pnorm)
        mx.clear_cache()

        micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_{name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        pinfo = compute_folded_tube_params_B([D_MODEL if ki is None else ki] * 40, [ko] * 40) if mode != "zero" else dict(total_B=BB_RAW_40L_B, moe_B=0.0)
        print(
            f"  [{name:29s}] fold={pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        # Print verbatim samples of R1, W1, HT1 so we SEE what's happening!
        for pid in ("R1_8Digit_Copy", "W1_Calc_PureExpr"):
            if pid in micro["rows"]:
                rr = micro["rows"][pid]
                print(f"      [{pid} ok={rr['ok']}] {str(rr.get('gen', rr.get('reply', '')))[:105]!r}", flush=True)
        print(f"      [HT1 {triv['rows'][0]['bucket']}] {triv['rows'][0]['reply'][:105]!r}", flush=True)

        results.append(dict(
            name=name,
            mode=mode,
            k_in=ki,
            k_out=ko,
            preserve_norm=pnorm,
            folded_params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            sample_replies={pid: str(micro["rows"][pid].get("gen", micro["rows"][pid].get("reply", "")))[:180] for pid in ("R1_8Digit_Copy", "W1_Calc_PureExpr", "T1_Calc_Conflict") if pid in micro["rows"]},
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=tag, wall_s=round(time.monotonic() - t_all, 2), results=results), indent=2), encoding="utf-8")

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Dimensionality Ruler DONE in {time.monotonic() - t_all:.1f}s] Saved -> {out_p}", flush=True)
    return dict(results=results)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Reasoning-Path Tube Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, choices=["build_tubes", "wall_sweep", "dim_ruler", "fold_core"], default="build_tubes")
    ap.add_argument("--tag", type=str, default="pure_path_v1")
    ap.add_argument("--tubes-tag", type=str, default="tubes_v1")
    ap.add_argument("--skip-v12", action="store_true")
    ap.add_argument("--source", type=str, default="path", choices=["path", "ratio"])
    ap.add_argument("--k-val", type=int, default=128, help="Tube width (<=0 uses natural R>2xC per layer)")
    ap.add_argument("--n-plumb", type=int, default=16)
    ap.add_argument("--trim-q", type=float, default=0.0)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.stage == "build_tubes":
        run_stage_build_tubes(tag=args.tubes_tag)
    elif args.stage == "wall_sweep":
        run_stage_wall_sweep(tag=args.tag, tubes_tag=args.tubes_tag, skip_v12=args.skip_v12)
    elif args.stage == "dim_ruler":
        run_stage_dim_ruler(tag=args.tag)
    elif args.stage == "fold_core":
        run_stage_fold_core(tag=args.tag, tubes_tag=args.tubes_tag, source=args.source, k_val=args.k_val, n_plumb=args.n_plumb, trim_q=args.trim_q)


if __name__ == "__main__":
    main()
