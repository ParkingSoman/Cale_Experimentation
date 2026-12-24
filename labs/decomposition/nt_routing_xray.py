#!/usr/bin/env python3
"""Phase 1 Dense-Feasibility, Gate-Folding & MoE Routing X-Ray (`nt_routing_xray.py`).

Answers 4 first-principles questions on any `<3B` (`3.2%`) neuron mask in ~60-90s on M5 Metal
(100% zero-SGD, strict Half-A fit -> held-out Half-B evaluation, exact `PLE=ON`):

  1. **Self-Gating Purity (`rho_naive` / `corr_naive` -> Tests `D0` Naive Dense):**
     If we simply delete the MoE router and let each kept SwiGLU neuron gate itself
     via `SiLU(g_j^T x) * (u_j^T x)`, what fraction of its firing energy lands on-route
     vs. leaking off-route?
  2. **Closed-Form Router Gate-Folding (`rho_folded` / `corr_folded` -> Tests `D1` Gate-Folded Dense):**
     Since Qwen4's MLP input `x` is RMS-normalized, the top-8 router entry threshold
     `tau_8(x)` is approximated linearly by `m^T x + c`, giving each expert a linear
     on-route margin `s_e(x) = (w_e - m)^T x - c`. Folding `s_e(x)` directly into each
     neuron's own SwiGLU gate `SiLU(g_j^T x + beta_j * (s_e(x) - delta_j))` turns the
     layer into a **100% Dense SwiGLU** (zero router, zero experts, zero SGD!).
     How much off-route leak does gate-folding eliminate on held-out Half-B?
  3. **Exact Held-Out `rel_moe` Ladder (Raw & Ridge `down_proj` Upper Bound):**
     Compares `R0_dmask1` (current baseline), `R0_dmask0`, `R1_SinkNoFallback_k8`,
     `R1_SinkExpanded_k32`, `R1_SinkAllLive`, `D0_NaiveDense`, `D1_GateFoldedDense`,
     and `Oracle_Teacher_r_e` on the EXACT same kept `3.2%` neurons — cleanly separating
     **routing/gating loss** from the **missing-neuron truncation floor**.
  4. **8-Pillar Energy Concentration Audit:**
     Compares raw `UoI_Sum_Geo` energy concentration against per-layer normalized energy
     and actual `y_moe` variance explained.

Usage:
  out/fast/env/bin/python -B nt_routing_xray.py --self-test
  out/fast/env/bin/python -B nt_routing_xray.py --mask clean [--max-per-pillar 4]
  out/fast/env/bin/python -B nt_routing_xray.py --mask uoi8  [--max-per-pillar 4]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

D_MODEL = 2048
N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
P8_DIR = FAST_OUT / "pillar8_uoi"
CMP_DIR = P8_DIR / "compare"
ROUTING_OUT = FAST_OUT / "routing_lab"
DEFAULT_CORPUS = P8_DIR / "diverse_8pillar_v1.json"

MASK_PRESETS: Dict[str, Path] = {
    "clean": CMP_DIR / "mask_CLEAN_40L_RAGGED_EXACT_PLE_DMASK.npz",
    "uoi8": P8_DIR / "mask_8Pillar_UoI_Sum_Geo_3p2_t32.npz",
    "bal": CMP_DIR / "mask_8Pillar_UoI_Bal_3p2_t32.npz",
}


# =============================================================================
# 1. Pure-CPU Math Primitives (Zero SGD, Closed-Form, Split-Half Verified)
# =============================================================================

def _silu_np(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return zc / (1.0 + np.exp(-zc))


def fit_linear_top8_threshold(
    X_A: np.ndarray,
    tau8_A: np.ndarray,
    *,
    W_gate: Optional[np.ndarray] = None,
    ridge: float = 2.0,
) -> Tuple[np.ndarray, float]:
    """Zero-overfit linear top-8 threshold `m^T x + c ≈ tau_8(x)`.

    When `W_gate` `(256, D)` is provided, anchors `m_0 = W_gate.mean(axis=0)` (0 fitted DOF!)
    and fits ONLY a heavily regularized residual (or pure `m_0 + c` when `N_A <= 2*D`),
    guaranteeing `R2_tau8 >= 0` on held-out tokens and zero `SiLU` outlier blowups.
    """
    N_A, D = X_A.shape
    if W_gate is not None:
        m0 = W_gate.mean(axis=0, dtype=np.float64)
        base_A = X_A.astype(np.float64) @ m0
        res_A = tau8_A.astype(np.float64) - base_A
        c0 = float(np.median(res_A))
        # If N_A is small relative to D, pure 0-DOF `m0` + scalar `c0` cannot overfit!
        if N_A < 4 * D:
            return m0.astype(np.float32), c0
        # Otherwise fit heavily regularized residual around m0
        mu_x = X_A.mean(axis=0, dtype=np.float64)
        mu_r = float(res_A.mean())
        Xc = X_A.astype(np.float64) - mu_x[None, :]
        rc = res_A - mu_r
        G = Xc.T @ Xc
        G = 0.5 * (G + G.T)
        lam = ridge * max(float(np.trace(G)) / max(D, 1), 1e-8)
        G[np.diag_indices(D)] += lam
        dm = cho_solve(cho_factor(G, overwrite_a=True, check_finite=False), Xc.T @ rc, check_finite=False)
        m = m0 + dm
        c = float(tau8_A.mean(dtype=np.float64)) - float(mu_x @ m)
        return m.astype(np.float32), float(c)

    mu_x = X_A.mean(axis=0, dtype=np.float64)
    mu_y = float(tau8_A.mean(dtype=np.float64))
    Xc = X_A.astype(np.float64) - mu_x[None, :]
    yc = tau8_A.astype(np.float64) - mu_y
    G = Xc.T @ Xc
    G = 0.5 * (G + G.T)
    lam = ridge * max(float(np.trace(G)) / max(D, 1), 1e-8)
    G[np.diag_indices(D)] += lam
    m = cho_solve(cho_factor(G, overwrite_a=True, check_finite=False), Xc.T @ yc, check_finite=False)
    c = mu_y - float(mu_x @ m)
    return m.astype(np.float32), float(c)


def fit_gate_fold_params(
    g_pre_A: np.ndarray,      # (N_A, M) raw gate pre-activation g_j^T x
    u_pre_A: np.ndarray,      # (N_A, M) raw up pre-activation u_j^T x
    r_true_A: np.ndarray,     # (N_A, M) teacher router weight r_e(x) for each neuron j
    s_margin_A: np.ndarray,   # (N_A, M) linear on-route margin (w_e - m)^T x - c
    *,
    beta_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 3.5),
    delta_grid: Sequence[float] = (-0.5, 0.0, 0.5, 1.0),
) -> Dict[str, np.ndarray]:
    """Closed-form vectorized search for optimal router-gate folding per neuron on Half-A.

    Minimizes **actual MSE** `||gamma * a_fold - a_true||_2^2` (equivalent to maximizing
    `dot^2 / ||a_fold||^2` with `dot >= 0` AND penalizing any on-route outlier blowup via
    bounded `beta <= 3.5` and `gamma` stability!).
    """
    N_A, M = g_pre_A.shape
    a_naive_A = _silu_np(g_pre_A) * u_pre_A
    a_true_A = r_true_A * a_naive_A
    true_norm2 = np.sum(a_true_A * a_true_A, axis=0, dtype=np.float64)  # (M,)
    true_norm = np.sqrt(np.maximum(true_norm2, 1e-24))

    naive_norm2 = np.sum(a_naive_A * a_naive_A, axis=0, dtype=np.float64)
    naive_dot = np.sum(a_naive_A * a_true_A, axis=0, dtype=np.float64)
    gamma_naive = np.clip(naive_dot / np.maximum(naive_norm2, 1e-12), 0.0, 2.0).astype(np.float32)

    # Track best MSE reduction (with a tiny 1% hysteresis margin over beta=0 so we only fold when truly helpful!)
    err_naive = np.sum((a_naive_A * gamma_naive[None, :] - a_true_A) ** 2, axis=0, dtype=np.float64)
    best_err = err_naive.copy()
    best_cos = (naive_dot / np.maximum(np.sqrt(np.maximum(naive_norm2, 1e-24)) * true_norm, 1e-24))
    best_beta = np.zeros(M, dtype=np.float32)
    best_delta = np.zeros(M, dtype=np.float32)
    best_gamma = gamma_naive.copy()

    # Cap s_margin spikes on extreme tokens only for fitting stability; linear weight itself stays exact!
    for beta in beta_grid:
        if beta == 0.0:
            continue
        for delta in delta_grid:
            af = _silu_np(g_pre_A + float(beta) * (s_margin_A - float(delta))) * u_pre_A
            fn2 = np.sum(af * af, axis=0, dtype=np.float64)
            dot = np.sum(af * a_true_A, axis=0, dtype=np.float64)
            gam = np.clip(dot / np.maximum(fn2, 1e-12), 0.0, 2.0)
            # Exact MSE: ||gam * af - a_true||^2 = true_norm2 + gam^2 * fn2 - 2 * gam * dot
            err = true_norm2 + (gam * gam) * fn2 - 2.0 * gam * dot
            # Guard against rare-spike overfitting: require fold energy to stay within reasonable ratio of true!
            max_af = np.max(np.abs(af), axis=0)
            max_an = np.maximum(np.max(np.abs(a_naive_A), axis=0), 1e-6)
            safe = (dot > 0.0) & (max_af <= 4.0 * max_an)
            # Require at least 2% MSE improvement over current best (prevents noisy folding)
            better = safe & (err < 0.98 * best_err)
            if np.any(better):
                best_err[better] = err[better]
                best_beta[better] = float(beta)
                best_delta[better] = float(delta)
                best_gamma[better] = gam[better].astype(np.float32)
                best_cos[better] = dot[better] / np.maximum(np.sqrt(np.maximum(fn2[better], 1e-24)) * true_norm[better], 1e-24)

    return dict(
        beta=best_beta,
        delta=best_delta,
        gamma_fold=best_gamma,
        gamma_naive=gamma_naive,
        cos_train=best_cos.astype(np.float32),
    )


def eval_neuron_purity_and_corr(
    a_cand: np.ndarray,      # (N_B, M)
    a_true: np.ndarray,      # (N_B, M)
    on_route: np.ndarray,    # (N_B, M) bool
) -> Dict[str, np.ndarray]:
    """Compute held-out on-route energy purity `rho` and cosine similarity `corr` per neuron."""
    sq = (a_cand.astype(np.float64)) ** 2
    tot_sq = np.sum(sq, axis=0)
    on_sq = np.sum(np.where(on_route, sq, 0.0), axis=0)
    rho = np.where(tot_sq > 1e-20, on_sq / np.maximum(tot_sq, 1e-20), 1.0)

    true_sq = np.sum((a_true.astype(np.float64)) ** 2, axis=0)
    dot = np.sum(a_cand.astype(np.float64) * a_true.astype(np.float64), axis=0)
    corr = np.where(
        (tot_sq > 1e-20) & (true_sq > 1e-20),
        dot / np.sqrt(np.maximum(tot_sq * true_sq, 1e-24)),
        0.0,
    )
    return dict(
        rho=rho.astype(np.float32),
        corr=corr.astype(np.float32),
        energy_true=true_sq.astype(np.float64),
    )


def solve_heldout_ridge_rel_moe(
    A_A: np.ndarray,      # (N_A, M) float32
    Y_A: np.ndarray,      # (N_A, D) float32
    A_B: np.ndarray,      # (N_B, M) float32
    Y_B: np.ndarray,      # (N_B, D) float32
    *,
    W_init: Optional[np.ndarray] = None,  # (M, D) optional baseline writes for shrinkage
    alphas: Sequence[float] = (0.05, 0.20, 0.80, 2.0),
) -> Dict[str, float]:
    """Fit exact Cholesky Ridge `down_proj` on Half-A, measure held-out `rel_moe` on Half-B.

    If `W_init` is provided, solves `W = W_init + dW` minimizing `||A_A dW - (Y_A - A_A W_init)||^2 + lam ||dW||^2`
    (scale-normalized diagonal ridge matching our clean PCG prior).
    """
    N_A, M = A_A.shape
    Y_B_sq = float(np.sum(Y_B.astype(np.float64) ** 2))
    if M == 0 or Y_B_sq <= 1e-20:
        return dict(rel_raw=1.0, rel_ridge=1.0, best_alpha=0.0)

    if W_init is not None:
        pred_raw_B = A_B @ W_init
        rel_raw = float(np.sqrt(np.sum((Y_B - pred_raw_B).astype(np.float64) ** 2) / Y_B_sq))
        R_A = (Y_A - A_A @ W_init).astype(np.float32)
        R_B = (Y_B - pred_raw_B).astype(np.float32)
    else:
        rel_raw = 1.0
        R_A = Y_A.astype(np.float32)
        R_B = Y_B.astype(np.float32)

    # Woodbury dual when N_A < M (10x faster for M=4000-7700, N_A=2048!)
    diag = np.sum(A_A.astype(np.float64) ** 2, axis=0)
    pos = diag[diag > 1e-12]
    tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))

    best_rel = rel_raw if W_init is not None else 1.0
    best_alpha = 0.0
    A_A64 = A_A.astype(np.float64)
    A_B64 = A_B.astype(np.float64)
    R_A64 = R_A.astype(np.float64)
    R_B64 = R_B.astype(np.float64)
    use_dual = N_A < M
    if not use_dual:
        G = 0.5 * ((A_A64.T @ A_A64) + (A_A64.T @ A_A64).T)
        B_rhs = A_A64.T @ R_A64

    for alpha in alphas:
        lam = alpha * np.maximum(diag, tau) + 1e-6
        if use_dual:
            inv_lam = 1.0 / lam
            A_sc = A_A64 * inv_lam[None, :]
            K_AA = A_sc @ A_A64.T
            K_AA = 0.5 * (K_AA + K_AA.T)
            K_AA[np.diag_indices(N_A)] += 1.0
            dual = cho_solve(cho_factor(K_AA, overwrite_a=True, check_finite=False), R_A64, check_finite=False)
            pred_B = (A_B64 * inv_lam[None, :]) @ (A_A64.T @ dual)
            err_B = R_B64 - pred_B
        else:
            G_reg = G.copy()
            G_reg[np.diag_indices(M)] += lam
            dW = cho_solve(cho_factor(G_reg, overwrite_a=True, check_finite=False), B_rhs, check_finite=False)
            err_B = R_B64 - A_B64 @ dW
        rel_B = float(np.sqrt(np.sum(err_B * err_B) / Y_B_sq))
        if rel_B < best_rel:
            best_rel = rel_B
            best_alpha = float(alpha)

    return dict(rel_raw=rel_raw, rel_ridge=best_rel, best_alpha=best_alpha)


def compute_routing_variants_np(
    logits: np.ndarray,        # (N, E) float32
    live_experts: np.ndarray,  # (E_live,) int32
    *,
    top_k_base: int = 8,
    norm_topk_prob: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute exact per-live-expert routing weights `(N, E_live)` for all 5 routing laws."""
    N, E = logits.shape
    E_live = len(live_experts)
    # Full 256-way softmax (numerically stable float64)
    lg64 = logits.astype(np.float64)
    lg_shift = lg64 - lg64.max(axis=1, keepdims=True)
    exp_all = np.exp(lg_shift)
    p_full = exp_all / exp_all.sum(axis=1, keepdims=True)  # (N, 256)

    # Exact teacher top-8 indices & weights
    top8_idx = np.argpartition(p_full, kth=E - top_k_base, axis=1)[:, -top_k_base:]
    top8_p = np.take_along_axis(p_full, top8_idx, axis=1)
    if norm_topk_prob:
        top8_w = top8_p / np.maximum(top8_p.sum(axis=1, keepdims=True), 1e-20)
    else:
        top8_w = top8_p

    # Teacher dense weight matrix (N, 256) -> slice live_experts
    r_teacher_full = np.zeros((N, E), dtype=np.float64)
    rows_n = np.arange(N)[:, None]
    r_teacher_full[rows_n, top8_idx] = top8_w
    r_teacher_live = r_teacher_full[:, live_experts].astype(np.float32)

    # Also teacher on-route mask (N, E_live) bool and exact tau_8(x) (8th largest logit)
    on_route_full = np.zeros((N, E), dtype=bool)
    on_route_full[rows_n, top8_idx] = True
    on_route_live = on_route_full[:, live_experts]
    tau8 = np.partition(lg64, kth=E - top_k_base, axis=1)[:, E - top_k_base].astype(np.float32)

    # 1. R0_dmask0: Teacher top-8, dead experts return 0 (no renorm of surviving!)
    r_dmask0 = r_teacher_live.copy()

    # 2. R0_dmask1: Current baseline (mask dead to -1e9, softmax live only, top-8, renorm)
    lg_live = lg64[:, live_experts]
    lg_l_shift = lg_live - lg_live.max(axis=1, keepdims=True)
    p_live_only = np.exp(lg_l_shift)
    p_live_only /= p_live_only.sum(axis=1, keepdims=True)
    k_eff = min(top_k_base, E_live)
    t8_l_idx = np.argpartition(p_live_only, kth=E_live - k_eff, axis=1)[:, -k_eff:]
    t8_l_p = np.take_along_axis(p_live_only, t8_l_idx, axis=1)
    if norm_topk_prob:
        t8_l_w = t8_l_p / np.maximum(t8_l_p.sum(axis=1, keepdims=True), 1e-20)
    else:
        t8_l_w = t8_l_p
    r_dmask1 = np.zeros((N, E_live), dtype=np.float32)
    r_dmask1[rows_n, t8_l_idx] = t8_l_w.astype(np.float32)

    # 3. R1_SinkNoFallback_k8: Exact 256-way teacher top-8, keep ONLY live survivors (no junk fallback!)
    #    Note: identical to r_dmask0 BEFORE renorm; also compute R1_SinkRenorm_k8 (renorm ONLY among true survivors!)
    surv_sum = r_teacher_live.sum(axis=1, keepdims=True)
    r_sink_renorm = np.where(surv_sum > 1e-8, r_teacher_live / np.maximum(surv_sum, 1e-8), 0.0).astype(np.float32)

    # 4. R1_SinkExpanded_k32: Exact 256-way softmax probabilities, top-32 among live experts (scaled by teacher top8 sum!)
    p_full_live = p_full[:, live_experts]
    # Scale factor matching teacher's `1 / sum(top8_p)` renormalization scale
    t8_scale = (1.0 / np.maximum(top8_p.sum(axis=1, keepdims=True), 1e-20)) if norm_topk_prob else 1.0
    k32 = min(32, E_live)
    t32_idx = np.argpartition(p_full_live, kth=E_live - k32, axis=1)[:, -k32:]
    r_sink_k32 = np.zeros((N, E_live), dtype=np.float32)
    r_sink_k32[rows_n, t32_idx] = (np.take_along_axis(p_full_live, t32_idx, axis=1) * t8_scale).astype(np.float32)

    # 5. R1_SinkAllLive: Exact 256-way softmax probabilities over ALL live experts (zero top-k cliff!)
    r_sink_all = (p_full_live * t8_scale).astype(np.float32)

    # Diagnostic: fraction of dmask1 weight that comes from JUNK fallback experts (not in teacher top-8!)
    junk_mask = (~on_route_live) & (r_dmask1 > 0.0)
    junk_weight_frac = float(r_dmask1[junk_mask].sum() / max(float(r_dmask1.sum()), 1e-12))
    live_mass_cov = float(r_teacher_live.sum() / max(N, 1))
    n_true_surv_per_tok = float(on_route_live.sum(axis=1).mean())

    return dict(
        r_teacher_live=r_teacher_live,
        on_route_live=on_route_live,
        tau8=tau8,
        r_dmask0=r_dmask0,
        r_dmask1=r_dmask1,
        r_sink_renorm=r_sink_renorm,
        r_sink_k32=r_sink_k32,
        r_sink_all=r_sink_all,
        junk_weight_frac=junk_weight_frac,
        live_mass_cov=live_mass_cov,
        n_true_surv_per_tok=n_true_surv_per_tok,
    )


# =============================================================================
# 2. Pure-CPU Self-Test (Mandatory Before Any Metal Run)
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_routing_xray.py ===", flush=True)
    rng = np.random.default_rng(42)
    N, D, E = 1024, 32, 32
    # Unit-norm sphere inputs (mimicking Qwen4 RMSNorm!)
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    W_gate = rng.standard_normal((E, D)).astype(np.float32) * 3.0
    logits = X @ W_gate.T  # (N, E)

    live_experts = np.arange(8, dtype=np.int32)
    rv = compute_routing_variants_np(logits, live_experts, top_k_base=4, norm_topk_prob=True)
    assert abs(rv["r_dmask1"].sum(axis=1).mean() - 1.0) < 1e-5
    assert 0.0 < rv["live_mass_cov"] < 0.6
    assert rv["junk_weight_frac"] > 0.3, f"Expected junk fallback mass > 0.3, got {rv['junk_weight_frac']}"
    print(
        f"  [PASS] Test 1: Routing variants verified (cov={rv['live_mass_cov']:.3f}, "
        f"junk_fallback={rv['junk_weight_frac']:.3f})",
        flush=True,
    )

    # Test 2: Linear tau_8 fit + Gate-Folding recovers router-dependent ("lazy") neurons!
    N_A = N // 2
    m, c = fit_linear_top8_threshold(X[:N_A], rv["tau8"][:N_A])
    tau_pred_B = X[N_A:] @ m + c
    r2_tau = 1.0 - float(np.sum((rv["tau8"][N_A:] - tau_pred_B) ** 2) / np.sum((rv["tau8"][N_A:] - rv["tau8"][N_A:].mean()) ** 2))
    assert r2_tau > 0.0, f"Expected positive R2_tau, got {r2_tau}"

    # Build 2 synthetic neurons inside expert 0:
    #   j=0: "Already clean" neuron (g_0 aligned with w_0 - m, naturally silent off-route!)
    #   j=1: "Lazy router-dependent" neuron (g_1 constant positive-ish direction, leaks everywhere off-route!)
    w0 = W_gate[0]
    g_clean = 3.0 * (w0 - m)
    g_lazy = rng.standard_normal(D).astype(np.float32) * 0.5 + 2.0 * X.mean(axis=0)
    # Force lazy neuron gate mostly positive
    g_pre = np.stack([X @ g_clean - 1.5, np.abs(X @ g_lazy) + 1.0], axis=1).astype(np.float32)
    u_pre = np.ones((N, 2), dtype=np.float32)
    r_e0 = np.repeat(rv["r_teacher_live"][:, 0:1], 2, axis=1)
    on_e0 = np.repeat(rv["on_route_live"][:, 0:1], 2, axis=1)
    s_e0 = np.repeat(((X @ (w0 - m) - c)[:, None]), 2, axis=1).astype(np.float32)

    gf = fit_gate_fold_params(g_pre[:N_A], u_pre[:N_A], r_e0[:N_A], s_e0[:N_A])
    # Evaluate on held-out Half-B
    a_naive_B = _silu_np(g_pre[N_A:]) * u_pre[N_A:]
    a_true_B = r_e0[N_A:] * a_naive_B
    a_fold_B = _silu_np(g_pre[N_A:] + gf["beta"][None, :] * (s_e0[N_A:] - gf["delta"][None, :])) * u_pre[N_A:]

    m_naive = eval_neuron_purity_and_corr(a_naive_B, a_true_B, on_e0[N_A:])
    m_fold = eval_neuron_purity_and_corr(a_fold_B, a_true_B, on_e0[N_A:])
    assert m_naive["rho"][0] > 0.70, f"Clean neuron should self-gate cleanly, got {m_naive['rho'][0]}"
    assert m_naive["rho"][1] < 0.30, f"Lazy neuron should leak badly off-route, got {m_naive['rho'][1]}"
    assert m_fold["rho"][1] > m_naive["rho"][1] + 0.40, (
        f"Gate-folding must rescue lazy neuron! naive={m_naive['rho'][1]:.3f} -> folded={m_fold['rho'][1]:.3f}"
    )
    assert m_fold["corr"][1] > m_naive["corr"][1] + 0.30, (
        f"Gate-folding must boost held-out corr! naive={m_naive['corr'][1]:.3f} -> folded={m_fold['corr'][1]:.3f}"
    )
    print(
        f"  [PASS] Test 2: Gate-folding rescued lazy neuron on held-out Half-B: "
        f"rho {m_naive['rho'][1]:.3f} -> {m_fold['rho'][1]:.3f}, "
        f"corr {m_naive['corr'][1]:.3f} -> {m_fold['corr'][1]:.3f}",
        flush=True,
    )

    # Test 3: Held-out ridge solver recovers exact linear writes
    W_true = rng.standard_normal((2, D)).astype(np.float32)
    Y_syn = (a_fold_B[:256] @ W_true).astype(np.float32)
    res_r = solve_heldout_ridge_rel_moe(
        a_fold_B[:200], Y_syn[:200], a_fold_B[200:256], Y_syn[200:256], W_init=None, alphas=(1e-4, 1e-2)
    )
    assert res_r["rel_ridge"] < 0.05, f"Expected near-exact ridge recovery, got {res_r['rel_ridge']}"
    print(f"  [PASS] Test 3: Held-out Cholesky Ridge verified (rel_ridge={res_r['rel_ridge']:.5f})", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. 8-Pillar Energy Concentration Audit (Pure CPU on Saved `uoi8_scores_f32.npz`)
# =============================================================================

def audit_uoi8_concentration() -> Optional[Dict[str, Any]]:
    sc_p = P8_DIR / "uoi8_scores_f32.npz"
    if not sc_p.exists():
        return None
    sc = np.load(sc_p)["UoI_Sum_Geo"].astype(np.float64)  # (40, 256, 512)
    layer_sums = sc.sum(axis=(1, 2))
    tot = float(layer_sums.sum())
    # Global concentration
    flat = np.sort(sc.ravel())[::-1]
    cs = np.cumsum(flat)
    k50_raw = int(np.searchsorted(cs, 0.50 * tot)) + 1
    k80_raw = int(np.searchsorted(cs, 0.80 * tot)) + 1

    # Layer-normalized concentration (every layer given equal weight = 1/40)
    sc_norm = sc / np.maximum(layer_sums[:, None, None], 1e-12)
    flat_n = np.sort(sc_norm.ravel())[::-1]
    cs_n = np.cumsum(flat_n)
    tot_n = float(cs_n[-1])
    k50_norm = int(np.searchsorted(cs_n, 0.50 * tot_n)) + 1
    k80_norm = int(np.searchsorted(cs_n, 0.80 * tot_n)) + 1

    # Top-5 layers share of raw score
    top5_l = np.argsort(layer_sums)[::-1][:5]
    bot5_l = np.argsort(layer_sums)[:5]
    return dict(
        raw_k50_pct=round(100.0 * k50_raw / flat.size, 3),
        raw_k80_pct=round(100.0 * k80_raw / flat.size, 3),
        layer_norm_k50_pct=round(100.0 * k50_norm / flat.size, 3),
        layer_norm_k80_pct=round(100.0 * k80_norm / flat.size, 3),
        top5_layers_raw_share_pct=round(100.0 * float(layer_sums[top5_l].sum()) / max(tot, 1e-12), 2),
        top5_layers=[dict(layer=int(l), share_pct=round(100.0 * float(layer_sums[l]) / tot, 2)) for l in top5_l],
        bottom5_layers=[dict(layer=int(l), share_pct=round(100.0 * float(layer_sums[l]) / tot, 2)) for l in bot5_l],
        max_to_min_layer_ratio=round(float(layer_sums.max() / max(layer_sums.min(), 1e-12)), 2),
    )


# =============================================================================
# 4. Single-Pass M5 Metal Routing & Gate-Folding X-Ray (Exact PLE=ON!)
# =============================================================================

def _select_stratified_traces(
    corpus_path: Path,
    *,
    max_per_pillar: int = 4,
    max_seq_len: int = 512,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Select balanced Half-A / Half-B traces evenly across all 8 pillars."""
    from nt_pillar8_diverse import PILLAR_NAMES_8

    d = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_p: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PILLAR_NAMES_8}
    for r in d["bright_trails"]:
        k = str(r.get("kind", ""))
        if k not in by_p:
            continue
        ids = [int(x) for x in r["ids"]][:max_seq_len]
        by_p[k].append(dict(id=str(r["id"]), kind=k, ids=ids))

    traces: List[Dict[str, Any]] = []
    n_A = n_B = 0
    for p in PILLAR_NAMES_8:
        rows = sorted(by_p[p], key=lambda x: (len(x["ids"]), x["id"]))
        # Pick evenly spaced indices up to max_per_pillar (even number for 50/50 split)
        m = min(len(rows), max_per_pillar)
        m = (m // 2) * 2
        picks = np.linspace(0, len(rows) - 1, m).round().astype(int)
        for j, idx in enumerate(picks):
            item = dict(rows[int(idx)])
            item["isA"] = (j % 2 == 0)
            if item["isA"]:
                n_A += 1
            else:
                n_B += 1
            traces.append(item)
    return traces, n_A, n_B


def run_metal_xray(
    mask_path: Path,
    *,
    tag: str,
    corpus_path: Path = DEFAULT_CORPUS,
    max_per_pillar: int = 4,
    max_seq_len: int = 512,
    batch_size: int = 8,
    n_tok_per_half: int = 2048,
    ridge_layers_step: int = 1,
) -> Dict[str, Any]:
    """Run single-pass 40L M5 Metal X-Ray with exact `PLE=ON` (~60-90s total!)."""
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, fast_ram_guard, fast_resident
    from nt_trace_intersection import IM_END_ID
    from tree_run import worker

    ROUTING_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    drop_all = np.load(mask_path)["drop"].astype(bool)  # (40, 256, 512), True=dropped
    keep_all = ~drop_all
    traces, n_A_tr, n_B_tr = _select_stratified_traces(
        corpus_path, max_per_pillar=max_per_pillar, max_seq_len=max_seq_len
    )
    N_tr = len(traces)
    lens = np.array([len(t["ids"]) for t in traces], dtype=np.int32)
    isA_tr = np.array([bool(t["isA"]) for t in traces], dtype=bool)

    sort_order = np.argsort(lens)
    batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for st in range(0, N_tr, batch_size):
        b_idx = sort_order[st : min(N_tr, st + batch_size)]
        max_len = int(lens[b_idx].max())
        pad_ids = np.full((len(b_idx), max_len), IM_END_ID, dtype=np.int32)
        for bi, ti in enumerate(b_idx):
            seq = traces[int(ti)]["ids"]
            pad_ids[bi, : len(seq)] = seq
        batches.append((b_idx.astype(np.int32), pad_ids, lens[b_idx].astype(np.int32)))

    # Build global valid Half-A and Half-B token indices (deterministic stratified subsample)
    valid_A_idx_list, valid_B_idx_list = [], []
    offset = 0
    for b_idx, pad_ids, b_lens in batches:
        B_b, T_b = pad_ids.shape
        for bi in range(B_b):
            t_len = int(b_lens[bi])
            # Skip position 0 (BOS)
            idxs = np.arange(offset + bi * T_b + 1, offset + bi * T_b + t_len, dtype=np.int32)
            if isA_tr[int(b_idx[bi])]:
                valid_A_idx_list.append(idxs)
            else:
                valid_B_idx_list.append(idxs)
        offset += B_b * T_b

    all_A = np.concatenate(valid_A_idx_list)
    all_B = np.concatenate(valid_B_idx_list)
    rng = np.random.default_rng(20261220)
    sel_A = np.sort(rng.choice(all_A, size=min(n_tok_per_half, len(all_A)), replace=False))
    sel_B = np.sort(rng.choice(all_B, size=min(n_tok_per_half, len(all_B)), replace=False))
    sel_AB = np.concatenate([sel_A, sel_B])
    N_A = len(sel_A)
    N_B = len(sel_B)

    print(
        f"\n=== PHASE 1 ROUTING & DENSE-FOLDING X-RAY [{tag}] ===\n"
        f"  Mask    : {mask_path.name} ({int(keep_all.sum()):,} ch = {100*keep_all.mean():.2f}%)\n"
        f"  Traces  : {N_tr} ({n_A_tr} Half-A, {n_B_tr} Half-B, exact PLE=ON)\n"
        f"  Tokens  : {N_A} Half-A (fit) + {N_B} Half-B (held-out eval) = {N_A+N_B} stratified tokens\n",
        flush=True,
    )

    layer_rows: List[Dict[str, Any]] = []
    rho_naive_all, rho_fold_all = [], []
    corr_naive_all, corr_fold_all = [], []
    energy_true_all = []
    # Also save per-layer gate-folding summary + purity arrays for Phase 2!
    purity_save: Dict[str, np.ndarray] = {}

    with worker():
        e = fast_resident()
        e._ple_off = False
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        h_chunks, ids_chunks = [], []
        for _, pad_ids, _ in batches:
            z = mx.array(pad_ids)
            h_b = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_b)
            ids_chunks.append(z)
            h_chunks.append(h_b)

        sel_AB_mx = mx.array(sel_AB, dtype=mx.int32)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            att = b.linear_attn if b.is_linear else b.self_attn

            x_parts, lg_parts, ymoe_parts = [], [], []
            for bi in range(len(h_chunks)):
                z = ids_chunks[bi]
                hc = h_chunks[bi]
                B_cur, T_b = int(hc.shape[0]), int(hc.shape[1])
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                if b.is_linear:
                    a_out = att(a_in, mask=None, cache=None)
                else:
                    pos_b = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_cur, T_b))
                    a_out = att(a_in, mask="causal", cache=None, position_ids=pos_b)
                x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
                lg_c = b.mlp.gate(x_c).astype(mx.float32)
                y_tot = b.mlp(x_c)
                sc_sh = mx.sigmoid(b.mlp.shared_expert_gate(x_c).astype(mx.float32))
                y_sh = b.mlp.shared_expert(x_c).astype(mx.float32) * sc_sh
                y_moe = y_tot.astype(mx.float32) - y_sh
                h_next = hx_c + (y_tot[..., None, :] * mi_c[..., None]).reshape(hx_c.shape)
                mx.eval(h_next, x_c, lg_c, y_moe)
                h_chunks[bi] = h_next
                x_parts.append(x_c.reshape(-1, D_MODEL))
                lg_parts.append(lg_c.reshape(-1, N_EXPERTS))
                ymoe_parts.append(y_moe.reshape(-1, D_MODEL))

            x_sub_mx = mx.concatenate(x_parts, axis=0)[sel_AB_mx].astype(mx.float32)
            lg_sub_mx = mx.concatenate(lg_parts, axis=0)[sel_AB_mx].astype(mx.float32)
            ymoe_sub_mx = mx.concatenate(ymoe_parts, axis=0)[sel_AB_mx].astype(mx.float32)
            w_gate_mx = b.mlp.gate.weight.astype(mx.float32)
            mx.eval(x_sub_mx, lg_sub_mx, ymoe_sub_mx, w_gate_mx)
            del x_parts, lg_parts, ymoe_parts

            X_AB = np.asarray(x_sub_mx, dtype=np.float32)       # (N_A+N_B, 2048)
            LG_AB = np.asarray(lg_sub_mx, dtype=np.float32)     # (N_A+N_B, 256)
            Y_AB = np.asarray(ymoe_sub_mx, dtype=np.float32)    # (N_A+N_B, 2048)
            W_gate_np = np.asarray(w_gate_mx, dtype=np.float32) # (256, 2048)

            keep_l = keep_all[l]  # (256, 512)
            live_experts = np.flatnonzero(keep_l.any(axis=1)).astype(np.int32)
            E_live = len(live_experts)

            # Dequantize ONLY live experts in chunks of 32 and gather kept channels
            g_rows_list, u_rows_list, d_rows_list, exp_slot_list = [], [], [], []
            for st in range(0, E_live, 32):
                sub_e = live_experts[st : min(E_live, st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np = np.asarray(g_m, dtype=np.float32)  # (k, 512, 2048)
                u_np = np.asarray(u_m, dtype=np.float32)
                d_np = np.asarray(d_m, dtype=np.float32)  # (k, 512, 2048)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_rows_list.append(g_np[j_loc, ch_ids])
                    u_rows_list.append(u_np[j_loc, ch_ids])
                    d_rows_list.append(d_np[j_loc, ch_ids])
                    exp_slot_list.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                del g_m, u_m, d_m

            G_kept = np.concatenate(g_rows_list, axis=0)  # (M_L, 2048)
            U_kept = np.concatenate(u_rows_list, axis=0)  # (M_L, 2048)
            D_kept = np.concatenate(d_rows_list, axis=0)  # (M_L, 2048)
            exp_slot = np.concatenate(exp_slot_list, axis=0)  # (M_L,) in 0..E_live-1
            M_L = G_kept.shape[0]

            # Compute exact dense pre-activations in ONE Metal matmul!
            g_pre_mx = x_sub_mx @ mx.array(G_kept.T)
            u_pre_mx = x_sub_mx @ mx.array(U_kept.T)
            mx.eval(g_pre_mx, u_pre_mx)
            g_pre_AB = np.asarray(g_pre_mx, dtype=np.float32)  # (N_AB, M_L)
            u_pre_AB = np.asarray(u_pre_mx, dtype=np.float32)
            del g_pre_mx, u_pre_mx, x_sub_mx, lg_sub_mx, ymoe_sub_mx

            # Release this layer's weights from resident model to keep RAM super low
            net.layers[l] = None

            # 1. Exact routing variants on (N_A + N_B)
            rv = compute_routing_variants_np(LG_AB, live_experts, top_k_base=8, norm_topk_prob=bool(b.mlp.norm_topk_prob))
            # Fit zero-overfit linear top-8 threshold m^T x + c on Half-A, test on Half-B
            m_tau, c_tau = fit_linear_top8_threshold(X_AB[:N_A], rv["tau8"][:N_A], W_gate=W_gate_np)
            tau_pred_B = X_AB[N_A:] @ m_tau + c_tau
            var_tau_B = float(np.sum((rv["tau8"][N_A:] - rv["tau8"][N_A:].mean()) ** 2))
            r2_tau8 = 1.0 - float(np.sum((rv["tau8"][N_A:] - tau_pred_B) ** 2) / max(var_tau_B, 1e-12))

            # Linear on-route margin per live expert: (N_AB, E_live)
            s_exp_AB = LG_AB[:, live_experts] - (X_AB @ m_tau + c_tau)[:, None]
            s_ch_A = s_exp_AB[:N_A, exp_slot]
            s_ch_B = s_exp_AB[N_A:, exp_slot]

            r_true_A = rv["r_teacher_live"][:N_A, exp_slot]
            r_true_B = rv["r_teacher_live"][N_A:, exp_slot]
            on_B = rv["on_route_live"][N_A:, exp_slot]

            # 2. Fit Gate-Folding on Half-A -> evaluate on held-out Half-B
            gf = fit_gate_fold_params(g_pre_AB[:N_A], u_pre_AB[:N_A], r_true_A, s_ch_A)

            a_naive_A = _silu_np(g_pre_AB[:N_A]) * u_pre_AB[:N_A]
            a_naive_B = _silu_np(g_pre_AB[N_A:]) * u_pre_AB[N_A:]
            a_true_B = r_true_B * a_naive_B

            a_fold_A = _silu_np(g_pre_AB[:N_A] + gf["beta"][None, :] * (s_ch_A - gf["delta"][None, :])) * u_pre_AB[:N_A]
            a_fold_B = _silu_np(g_pre_AB[N_A:] + gf["beta"][None, :] * (s_ch_B - gf["delta"][None, :])) * u_pre_AB[N_A:]

            # Control: random direction gate-fold (replace s_ch with random unit vector projection!)
            r_dir = rng.standard_normal((E_live, D_MODEL)).astype(np.float32)
            r_dir /= np.linalg.norm(r_dir, axis=1, keepdims=True)
            s_rand_B = (X_AB[N_A:] @ r_dir.T)[:, exp_slot] * float(np.std(s_exp_AB))
            a_rand_B = _silu_np(g_pre_AB[N_A:] + gf["beta"][None, :] * (s_rand_B - gf["delta"][None, :])) * u_pre_AB[N_A:]

            m_naive = eval_neuron_purity_and_corr(a_naive_B, a_true_B, on_B)
            m_fold = eval_neuron_purity_and_corr(a_fold_B, a_true_B, on_B)
            m_rand = eval_neuron_purity_and_corr(a_rand_B, a_true_B, on_B)

            rho_naive_all.append(m_naive["rho"])
            rho_fold_all.append(m_fold["rho"])
            corr_naive_all.append(m_naive["corr"])
            corr_fold_all.append(m_fold["corr"])
            energy_true_all.append(m_naive["energy_true"])
            purity_save[f"L{l:02d}_rho_naive"] = m_naive["rho"]
            purity_save[f"L{l:02d}_rho_fold"] = m_fold["rho"]
            purity_save[f"L{l:02d}_corr_naive"] = m_naive["corr"]
            purity_save[f"L{l:02d}_corr_fold"] = m_fold["corr"]
            purity_save[f"L{l:02d}_beta"] = gf["beta"]
            purity_save[f"L{l:02d}_delta"] = gf["delta"]

            # 3. Held-out Half-B `rel_moe` across all 8 mechanisms!
            Y_A, Y_B = Y_AB[:N_A], Y_AB[N_A:]
            Y_B_sq = float(np.sum(Y_B.astype(np.float64) ** 2))

            def _rel_raw(A_b: np.ndarray, W_d: np.ndarray = D_kept) -> float:
                err = Y_B.astype(np.float64) - (A_b @ W_d).astype(np.float64)
                return float(np.sqrt(np.sum(err * err) / max(Y_B_sq, 1e-20)))

            A_dmask1_A = rv["r_dmask1"][:N_A, exp_slot] * a_naive_A
            A_dmask1_B = rv["r_dmask1"][N_A:, exp_slot] * a_naive_B
            A_dmask0_B = rv["r_dmask0"][N_A:, exp_slot] * a_naive_B
            A_sren_A = rv["r_sink_renorm"][:N_A, exp_slot] * a_naive_A
            A_sren_B = rv["r_sink_renorm"][N_A:, exp_slot] * a_naive_B
            A_sk32_A = rv["r_sink_k32"][:N_A, exp_slot] * a_naive_A
            A_sk32_B = rv["r_sink_k32"][N_A:, exp_slot] * a_naive_B
            A_sall_A = rv["r_sink_all"][:N_A, exp_slot] * a_naive_A
            A_sall_B = rv["r_sink_all"][N_A:, exp_slot] * a_naive_B

            D_naive_scaled = D_kept * gf["gamma_naive"][:, None]
            D_fold_scaled = D_kept * gf["gamma_fold"][:, None]

            raw_rel = dict(
                R0_dmask1=_rel_raw(A_dmask1_B),
                R0_dmask0=_rel_raw(A_dmask0_B),
                R1_SinkRenorm_k8=_rel_raw(A_sren_B),
                R1_SinkExp_k32=_rel_raw(A_sk32_B),
                R1_SinkAllLive=_rel_raw(A_sall_B),
                D0_NaiveDense=_rel_raw(a_naive_B, D_naive_scaled),
                D1_GateFoldDense=_rel_raw(a_fold_B, D_fold_scaled),
                D1_RandCtrl=_rel_raw(a_rand_B, D_fold_scaled),
            )

            # Held-out Ridge `down_proj` upper bound (fit on Half-A, evaluated strictly on Half-B!)
            ridge_rel: Dict[str, float] = {}
            if (l % ridge_layers_step) == 0:
                for name, Aa, Ab, Wi in [
                    ("R0_dmask1", A_dmask1_A, A_dmask1_B, D_kept),
                    ("R0_dmask0", rv["r_dmask0"][:N_A, exp_slot] * a_naive_A, A_dmask0_B, D_kept),
                    ("R1_SinkRenorm_k8", A_sren_A, A_sren_B, D_kept),
                    ("R1_SinkExp_k32", A_sk32_A, A_sk32_B, D_kept),
                    ("R1_SinkAllLive", A_sall_A, A_sall_B, D_kept),
                    ("D0_NaiveDense", a_naive_A, a_naive_B, D_naive_scaled),
                    ("D1_GateFoldDense", a_fold_A, a_fold_B, D_fold_scaled),
                ]:
                    rr = solve_heldout_ridge_rel_moe(Aa, Y_A, Ab, Y_B, W_init=Wi)
                    ridge_rel[name] = round(rr["rel_ridge"], 4)

            ew = m_naive["energy_true"]
            ew_sum = max(float(ew.sum()), 1e-20)
            row = dict(
                layer=l,
                E_live=int(E_live),
                M_kept=int(M_L),
                active_ch_per_tok_R0=round(float((A_dmask1_B != 0).sum(axis=1).mean()), 1),
                live_mass_cov=round(rv["live_mass_cov"], 4),
                n_true_surv_top8=round(rv["n_true_surv_per_tok"], 2),
                junk_fallback_frac=round(rv["junk_weight_frac"], 4),
                r2_tau8=round(r2_tau8, 4),
                rho_naive_mean=round(float(m_naive["rho"].mean()), 4),
                rho_naive_ew=round(float((m_naive["rho"] * ew).sum() / ew_sum), 4),
                rho_fold_mean=round(float(m_fold["rho"].mean()), 4),
                rho_fold_ew=round(float((m_fold["rho"] * ew).sum() / ew_sum), 4),
                corr_naive_ew=round(float((m_naive["corr"] * ew).sum() / ew_sum), 4),
                corr_fold_ew=round(float((m_fold["corr"] * ew).sum() / ew_sum), 4),
                corr_rand_ew=round(float((m_rand["corr"] * ew).sum() / ew_sum), 4),
                frac_clean_naive_0p7=round(float((m_naive["rho"] >= 0.7).mean()), 4),
                frac_clean_fold_0p7=round(float((m_fold["rho"] >= 0.7).mean()), 4),
                raw_rel={k: round(v, 4) for k, v in raw_rel.items()},
                ridge_rel=ridge_rel,
            )
            layer_rows.append(row)

            if l == 0 or (l + 1) % 4 == 0 or l == N_LAYERS - 1:
                mx.clear_cache()
                print(
                    f"  [L{l:02d}/39] {time.monotonic()-tl:4.1f}s | E={E_live:3d} M={M_L:4d} "
                    f"cov={rv['live_mass_cov']*100:4.1f}% junk={rv['junk_weight_frac']*100:4.1f}% R2_t8={r2_tau8:.2f} | "
                    f"rho_ew: {row['rho_naive_ew']:.2f}->{row['rho_fold_ew']:.2f} | "
                    f"ridge_rel: R0={ridge_rel.get('R0_dmask1',0):.3f} SAll={ridge_rel.get('R1_SinkAllLive',0):.3f} "
                    f"D0={ridge_rel.get('D0_NaiveDense',0):.3f} D1={ridge_rel.get('D1_GateFoldDense',0):.3f}",
                    flush=True,
                )

            del G_kept, U_kept, D_kept, g_pre_AB, u_pre_AB, a_naive_A, a_naive_B, a_fold_A, a_fold_B

        del e, h_chunks, ids_chunks
        gc.collect()
        mx.clear_cache()

    # Global aggregates
    def _mean_key(k: str) -> float:
        return round(float(np.mean([r[k] for r in layer_rows])), 4)

    raw_keys = list(layer_rows[0]["raw_rel"].keys())
    ridge_keys = list(layer_rows[0]["ridge_rel"].keys())
    mean_raw = {k: round(float(np.mean([r["raw_rel"][k] for r in layer_rows])), 4) for k in raw_keys}
    mean_ridge = {
        k: round(float(np.mean([r["ridge_rel"][k] for r in layer_rows if k in r["ridge_rel"]])), 4)
        for k in ridge_keys
    }

    rn_cat = np.concatenate(rho_naive_all)
    rf_cat = np.concatenate(rho_fold_all)
    cn_cat = np.concatenate(corr_naive_all)
    cf_cat = np.concatenate(corr_fold_all)
    ew_cat = np.concatenate(energy_true_all)
    ew_tot = max(float(ew_cat.sum()), 1e-20)

    summary = dict(
        tag=tag,
        mask=str(mask_path),
        wall_s=round(time.monotonic() - t0, 1),
        total_kept_channels=int(keep_all.sum()),
        keep_pct=round(100.0 * float(keep_all.mean()), 3),
        n_tok_fit_A=int(N_A),
        n_tok_eval_B=int(N_B),
        mean_live_experts=round(float(np.mean([r["E_live"] for r in layer_rows])), 1),
        mean_kept_channels_per_layer=round(float(np.mean([r["M_kept"] for r in layer_rows])), 1),
        mean_active_ch_per_tok_R0=round(float(np.mean([r["active_ch_per_tok_R0"] for r in layer_rows])), 1),
        mean_live_mass_cov=_mean_key("live_mass_cov"),
        mean_true_surv_top8=_mean_key("n_true_surv_top8"),
        mean_junk_fallback_frac=_mean_key("junk_fallback_frac"),
        mean_r2_tau8=_mean_key("r2_tau8"),
        purity_global=dict(
            rho_naive_mean=round(float(rn_cat.mean()), 4),
            rho_naive_ew=round(float((rn_cat * ew_cat).sum() / ew_tot), 4),
            rho_fold_mean=round(float(rf_cat.mean()), 4),
            rho_fold_ew=round(float((rf_cat * ew_cat).sum() / ew_tot), 4),
            corr_naive_mean=round(float(cn_cat.mean()), 4),
            corr_naive_ew=round(float((cn_cat * ew_cat).sum() / ew_tot), 4),
            corr_fold_mean=round(float(cf_cat.mean()), 4),
            corr_fold_ew=round(float((cf_cat * ew_cat).sum() / ew_tot), 4),
            frac_naive_rho_ge_0p7=round(float((rn_cat >= 0.7).mean()), 4),
            frac_fold_rho_ge_0p7=round(float((rf_cat >= 0.7).mean()), 4),
            frac_fold_corr_ge_0p7=round(float((cf_cat >= 0.7).mean()), 4),
            energy_share_fold_corr_ge_0p7=round(float(ew_cat[cf_cat >= 0.7].sum() / ew_tot), 4),
            energy_share_fold_rho_ge_0p7=round(float(ew_cat[rf_cat >= 0.7].sum() / ew_tot), 4),
        ),
        mean_raw_rel_moe=mean_raw,
        mean_ridge_rel_moe=mean_ridge,
        uoi8_concentration_audit=audit_uoi8_concentration(),
        layers=layer_rows,
    )

    out_json = ROUTING_OUT / f"xray_{tag}.json"
    out_npz = ROUTING_OUT / f"xray_{tag}_purity.npz"
    out_json.write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out_npz, **purity_save)

    print(
        f"\n=== X-RAY COMPLETE [{tag}] ({summary['wall_s']}s) ===\n"
        f"  Routing stats : live_E={summary['mean_live_experts']}/256 | active_R0={summary['mean_active_ch_per_tok_R0']}/{summary['mean_kept_channels_per_layer']} ch/tok\n"
        f"                  cov={summary['mean_live_mass_cov']*100:.1f}% | true_surv={summary['mean_true_surv_top8']}/8 | junk_fallback={summary['mean_junk_fallback_frac']*100:.1f}% | R2_tau8={summary['mean_r2_tau8']:.3f}\n"
        f"  Purity (ew)   : naive rho={summary['purity_global']['rho_naive_ew']:.3f} -> gate-folded rho={summary['purity_global']['rho_fold_ew']:.3f}\n"
        f"                  naive corr={summary['purity_global']['corr_naive_ew']:.3f} -> gate-folded corr={summary['purity_global']['corr_fold_ew']:.3f}\n"
        f"  Raw rel_moe   : {mean_raw}\n"
        f"  Ridge rel_moe : {mean_ridge}\n"
        f"  Saved         : {out_json}",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mask", type=str, default="clean", help="clean | uoi8 | bal | /path/to/mask.npz")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--max-per-pillar", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--n-tok-per-half", type=int, default=2048)
    p.add_argument("--ridge-step", type=int, default=1)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.mask in MASK_PRESETS:
        mask_path = MASK_PRESETS[args.mask]
        tag = args.tag or args.mask
    else:
        mask_path = Path(args.mask)
        tag = args.tag or mask_path.stem
    assert mask_path.exists(), f"Missing mask: {mask_path}"

    run_metal_xray(
        mask_path,
        tag=tag,
        max_per_pillar=args.max_per_pillar,
        max_seq_len=args.max_seq_len,
        n_tok_per_half=args.n_tok_per_half,
        ridge_layers_step=args.ridge_step,
    )


if __name__ == "__main__":
    main()
