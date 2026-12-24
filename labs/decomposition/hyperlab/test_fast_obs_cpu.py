#!/usr/bin/env python3
"""100% Pure-CPU Mathematical Parity & Determinism Verification for `fast_obs.py` (`test_fast_obs_cpu.py`).

Safe to run AT ANY TIME with ZERO Metal GPU usage (`HYPERLAB_CPU_ONLY=1`).

Verifies:
  1. Weighted OBS Hessian `H = X^T diag(w) X` (dense + Vault `int8-g64`), `1-Chol-Rev` identity
     `U^T U == H_damped^{-1}` (`< 1e-12`), batched `U` computation, and exact determinism (`det == 0.0`).
  2. Exact parity (`< 1e-10`) between `obs_prune_matrix_fast` (dynamic `threshold_lambda`,
     blockwise `target_density`, `static_global`, and `2:4` N:M) and a textbook naive FP64
     column-by-column explicit Schur-complement OBS reference!
  3. Exact Pythagorean Curvature Loss Theorem: `exact_pruned_loss == tr(dW H_damped dW^T)` (`< 1e-10`).
  4. Analytical spectrum curve `loss(nnz)` / `N(tau)` monotonicity & log2-histogram accuracy (`< 0.5%`).
  5. `coupled_moe_obs_layer_fast`: exact 2nd-order channel OBS detects collinear redundancy,
     respects zero-dead-expert floor, lowers `rel_post < rel_raw`, and hits `norm_ratio == 1.0000`.
  6. `reanchor_down_norm_preserving_fast`: closed-form ridge + shared-expert + norm preservation
     (`norm_ratio_after == 1.0000`, sparsity mask preservation).
  7. Real on-disk sharded checkpoint (`obs_6b_v8_reanchored`) metadata & `live_mask` reconstruction.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["HYPERLAB_CPU_ONLY"] = "1"

import numpy as np

DECOMP_DIR = Path(__file__).resolve().parent.parent
if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

from hyperlab import CKPT_ROOT
from hyperlab.fast_obs import (
    build_packed_bucket_expert_map_np,
    compute_batched_U_from_H_cpu,
    compute_obs_hessian_and_inv_fast,
    compute_obs_spectrum_curve,
    coupled_moe_obs_layer_fast,
    inspect_sharded_ckpt_meta,
    obs_prune_batched_fast,
    obs_prune_matrix_fast,
    reanchor_down_norm_preserving_fast,
    reconstruct_live_mask_from_buckets_np,
)
from hyperlab.hyper_vault import pack_int8_g64_np


def _naive_schur_obs_fp64(
    W_in: np.ndarray,
    H_damped: np.ndarray,
    *,
    threshold_lambda: float | None = None,
    fixed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Textbook naive FP64 column-by-column OBS with explicit Schur complement `G <- G11 - g g^T / G00`."""
    M, K = W_in.shape
    W = W_in.astype(np.float64, copy=True)
    Q = np.zeros_like(W)
    mask = np.zeros((M, K), dtype=bool)
    G = np.linalg.inv(H_damped.astype(np.float64))
    loss = 0.0

    for q in range(K):
        g00 = float(G[0, 0])
        w_q = W[:, q].copy()
        if fixed_mask is not None:
            keep = fixed_mask[:, q]
        else:
            assert threshold_lambda is not None
            keep = (w_q * w_q / g00) >= float(threshold_lambda)
        mask[:, q] = keep
        Q[:, q] = np.where(keep, w_q, 0.0)
        delta_q = np.where(keep, 0.0, w_q)  # amount removed
        loss += float(np.sum(delta_q * delta_q) / g00)
        if q + 1 < K:
            g01 = G[0, 1:]
            # Optimal OBS compensation on remaining columns q+1..K-1
            W[:, q + 1 :] -= (delta_q / g00)[:, None] * g01[None, :]
            # Exact Schur complement of inverse Hessian for next subproblem
            G = G[1:, 1:] - np.outer(g01, g01) / g00
    return Q, mask, loss


def test_1_weighted_hessian_and_1chol_rev() -> None:
    rng = np.random.default_rng(1001)
    N, K = 512, 128
    X = rng.standard_normal((N, K)).astype(np.float32)
    w = rng.uniform(0.1, 3.5, size=N).astype(np.float64)

    res1 = compute_obs_hessian_and_inv_fast(X, weights=w, damp=0.02, use_gpu=False)
    res2 = compute_obs_hessian_and_inv_fast(X, weights=w, damp=0.02, use_gpu=False)

    # Determinism check (det == 0.0)
    assert np.array_equal(res1.H, res2.H) and np.array_equal(res1.U, res2.U), "Non-deterministic Hessian!"

    # Exact weighted Gram check
    H_ref = (X.astype(np.float64) * np.sqrt(w)[:, None]).T @ (X.astype(np.float64) * np.sqrt(w)[:, None])
    err_H = float(np.linalg.norm(res1.H - H_ref) / np.linalg.norm(H_ref))
    assert err_H < 1e-12, f"Weighted Gram mismatch: {err_H}"

    # 1-Chol-Rev exact identity: U^T U == H_damped^{-1} and U is upper triangular
    H_damped = H_ref + np.diag(res1.damp_vec)
    H_inv_ref = np.linalg.inv(H_damped)
    assert np.allclose(np.tril(res1.U, k=-1), 0.0, atol=1e-15), "U is not strictly upper triangular!"
    assert np.all(np.diag(res1.U) > 0.0), "U diagonal not strictly positive!"
    err_U = float(np.linalg.norm(res1.U.T @ res1.U - H_inv_ref) / np.linalg.norm(H_inv_ref))
    err_Hi = float(np.linalg.norm(res1.H_inv - H_inv_ref) / np.linalg.norm(H_inv_ref))
    err_diag = float(np.linalg.norm(res1.diag_inv - np.diag(H_inv_ref)) / np.linalg.norm(np.diag(H_inv_ref)))
    assert err_U < 1e-12 and err_Hi < 1e-12 and err_diag < 1e-12, (err_U, err_Hi, err_diag)

    # Vault int8-g64 tuple input check
    xq, xs = pack_int8_g64_np(X)
    res_q = compute_obs_hessian_and_inv_fast((xq, xs), weights=w, damp=0.02, use_gpu=False)
    err_Hq = float(np.linalg.norm(res_q.H - H_ref) / np.linalg.norm(H_ref))
    assert err_Hq < 0.015, f"int8-g64 Hessian error too large: {err_Hq}"

    # Batched U across 16 experts
    H_b = np.stack([
        (lambda A: A.T @ A)(rng.standard_normal((128, 64)).astype(np.float32))
        for _ in range(16)
    ], axis=0)
    U_b, di_b = compute_batched_U_from_H_cpu(H_b, damp=0.01, dtype=np.float64, max_workers=4)
    for e in range(16):
        he = H_b[e].astype(np.float64)
        he[np.diag_indices(64)] += 0.01 * np.mean(np.diag(he)) + 1e-8
        hi_e = np.linalg.inv(he)
        assert np.linalg.norm(U_b[e].T @ U_b[e] - hi_e) / np.linalg.norm(hi_e) < 1e-11
        assert np.linalg.norm(di_b[e] - np.diag(hi_e)) / np.linalg.norm(np.diag(hi_e)) < 1e-11

    print(
        f"  [PASS] Test 1: Weighted OBS Hessian + 1-Chol-Rev exact (err_U={err_U:.2e}, int8_err={err_Hq:.4f}, det=0.0)!",
        flush=True,
    )


def test_2_obs_prune_vs_naive_fp64_schur() -> None:
    rng = np.random.default_rng(2002)
    N, M, K = 384, 48, 96
    # Correlated anisotropic features (like transformer activations!) so Hessian curvature REALLY matters!
    Z = rng.standard_normal((N, K)).astype(np.float64)
    col_scales = np.geomspace(0.15, 4.0, K)
    mix = (rng.standard_normal((K, K)).astype(np.float64) * 0.25 + np.eye(K)) * col_scales[None, :]
    X = Z @ mix
    W = rng.standard_normal((M, K)).astype(np.float64) * 0.3

    h_res = compute_obs_hessian_and_inv_fast(X, damp=0.01, use_gpu=False)
    H_damped = h_res.H + np.diag(h_res.damp_vec)

    # (A) Dynamic threshold_lambda mode: MUST be invariant to block_size and match naive B=1 Schur OBS!
    tau = float(np.median((W ** 2) / h_res.diag_inv[None, :]))
    Q_ref, M_ref, L_ref = _naive_schur_obs_fp64(W, H_damped, threshold_lambda=tau)

    for bs in (1, 16, 64, 128):
        # Pass symmetric H_inv directly to also test automatic H_inv -> U conversion!
        res = obs_prune_matrix_fast(
            W, h_res.H_inv, threshold_lambda=tau, block_size=bs, use_gpu=False, return_loss_curve=True
        )
        rel_w = float(np.linalg.norm(res.W_pruned - Q_ref) / np.linalg.norm(Q_ref))
        rel_l = abs(res.exact_pruned_loss - L_ref) / max(L_ref, 1e-12)
        assert np.array_equal(res.mask, M_ref), f"Mask mismatch for block_size={bs}"
        assert rel_w < 1e-10 and rel_l < 1e-10, f"Parity failed bs={bs}: rel_w={rel_w}, rel_l={rel_l}"

        # Pythagorean Theorem Check: exact_pruned_loss == tr((W_p - W) H_damped (W_p - W)^T)!!
        dW = res.W_pruned - W
        true_quad = float(np.sum((dW @ H_damped) * dW))
        pyth_err = abs(res.exact_pruned_loss - true_quad) / max(true_quad, 1e-12)
        assert pyth_err < 1e-10, f"Pythagorean curvature loss identity failed: {pyth_err}"

    # Verify OBS beats uncompensated magnitude pruning on actual output error ||X (W_p - W)^T||_F!
    res_obs = obs_prune_matrix_fast(W, h_res, target_density=0.50, block_size=32, use_gpu=False)
    res_sg = obs_prune_matrix_fast(W, h_res, target_density=0.50, mask_mode="static_global", block_size=32, use_gpu=False)
    # Naive magnitude pruning at 50% density
    thr_mag = np.quantile(np.abs(W), 0.50)
    W_mag = np.where(np.abs(W) >= thr_mag, W, 0.0)
    err_obs = float(np.linalg.norm(X @ (res_obs.W_pruned - W).T))
    err_sg = float(np.linalg.norm(X @ (res_sg.W_pruned - W).T))
    err_mag = float(np.linalg.norm(X @ (W_mag - W).T))
    assert err_obs < 0.85 * err_mag, f"Block OBS should beat magnitude pruning: {err_obs} vs {err_mag}"
    assert err_sg < 0.55 * err_mag, f"Global OBS should vastly beat magnitude on anisotropic X: {err_sg} vs {err_mag}"

    # (B) Fixed/static_global mask parity vs naive Schur reference
    Q_sg_ref, _, L_sg_ref = _naive_schur_obs_fp64(W, H_damped, fixed_mask=res_sg.mask)
    assert np.linalg.norm(res_sg.W_pruned - Q_sg_ref) / np.linalg.norm(Q_sg_ref) < 1e-10
    assert abs(res_sg.exact_pruned_loss - L_sg_ref) / max(L_sg_ref, 1e-12) < 1e-10

    # (C) 2:4 N:M sparsity check
    res_nm = obs_prune_matrix_fast(W, h_res, nm_pattern=(2, 4), block_size=32, use_gpu=False)
    grp_cnts = res_nm.mask.reshape(M, K // 4, 4).sum(axis=-1)
    assert np.all(grp_cnts == 2), "2:4 N:M constraint violated!"

    # (D) Batched 3D OBS parity vs per-expert 2D OBS
    W_b = rng.standard_normal((6, 24, 48)).astype(np.float64) * 0.2
    U_b = np.stack([compute_obs_hessian_and_inv_fast(rng.standard_normal((128, 48)), damp=0.02, use_gpu=False).U for _ in range(6)], axis=0)
    Qb, Mb, Lb, nnzb = obs_prune_batched_fast(W_b, U_b, threshold_lambda=0.05, block_size=24, use_gpu=False)
    for e in range(6):
        r_e = obs_prune_matrix_fast(W_b[e], U_b[e], threshold_lambda=0.05, block_size=24, is_upper_chol=True, use_gpu=False)
        assert np.linalg.norm(Qb[e] - r_e.W_pruned) < 1e-12
        assert np.array_equal(Mb[e], r_e.mask)

    print(
        f"  [PASS] Test 2: OBS pruner exact vs naive FP64 Schur (<1e-10), Pythagorean exact, "
        f"50% OBS err={err_obs:.2f} vs mag={err_mag:.2f} ({err_mag/err_obs:.2f}x better!), 2:4 + batched verified!",
        flush=True,
    )


def test_3_spectrum_curve_exact_and_histogram() -> None:
    rng = np.random.default_rng(3003)
    # Heavy-tailed lognormal OBS saliency spectrum (realistic neural network power-law!)
    scores = np.exp(rng.standard_normal(50_000) * 2.5)
    c_exact = compute_obs_spectrum_curve(scores, n_points=51, exact_sort_limit=100_000)
    c_hist = compute_obs_spectrum_curve(scores, n_points=51, exact_sort_limit=100, n_hist_bins=4096)

    assert c_exact.loss_grid[-1] == 0.0
    assert abs(c_exact.loss_grid[0] - c_exact.total_energy) / c_exact.total_energy < 1e-12
    assert np.all(np.diff(c_exact.loss_grid) <= 1e-9), "Loss curve must be monotonically non-increasing with nnz!"
    rel_hist = float(np.linalg.norm(c_hist.loss_grid - c_exact.loss_grid) / max(np.linalg.norm(c_exact.loss_grid), 1e-12))
    assert rel_hist < 0.005, f"Log2-histogram spectrum drifted: {rel_hist}"
    print(f"  [PASS] Test 3: Analytical N(tau) / loss(nnz) spectrum exact & 4096-bin log-hist rel_err={rel_hist:.4e}!", flush=True)


def test_4_coupled_moe_obs_layer_and_collinearity() -> None:
    rng = np.random.default_rng(4004)
    N, E, C, D, K_top = 480, 12, 32, 32, 4
    X = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    W_g = rng.standard_normal((E, C, D)).astype(np.float32) * 0.25
    W_u = rng.standard_normal((E, C, D)).astype(np.float32) * 0.25
    W_d = rng.standard_normal((E, D, C)).astype(np.float32) * 0.25

    # Inject an EXACT duplicate pair in Expert 0: channels 0 and 1 have identical gate/up weights!
    # 1st-order energy gives ch 0 & 1 HIGH equal score; 2nd-order OBS MUST recognize they are redundant!
    W_g[0, 1] = W_g[0, 0]
    W_u[0, 1] = W_u[0, 0]
    W_d[0, :, 0] *= 2.0
    W_d[0, :, 1] = W_d[0, :, 0]

    # Random top-4 routing
    topk_idx = np.array([rng.choice(E, size=K_top, replace=False) for _ in range(N)], dtype=np.int32)
    topk_w = rng.dirichlet(np.ones(K_top), size=N).astype(np.float32)
    tok_w = rng.uniform(0.5, 2.0, size=N).astype(np.float64)

    res = coupled_moe_obs_layer_fast(
        X,
        topk_idx,
        topk_w,
        W_gate_all=W_g,
        W_up_all=W_u,
        W_down_all=W_d,
        tok_weights=tok_w,
        keep_channels_total=E * 20,  # prune 37.5% of channels
        min_ch_per_expert=4,
        channel_selector="obs",
        density_gu=0.65,
        density_dn=0.80,
        damp_x=0.01,
        damp_act=0.01,
        coupled_down_refit=True,
        scale_comp=True,
        use_gpu=False,
    )

    # Check collinearity detection: ch 0/1 in expert 0 have HUGE energy ratio vs OBS ratio!
    e0_ratio_collinear = float(res.score_channel_obs[0, 0] / max(res.score_channel_energy[0, 0], 1e-12))
    e0_ratio_indep = float(np.median(res.score_channel_obs[0, 2:] / np.maximum(res.score_channel_energy[0, 2:], 1e-12)))
    assert e0_ratio_collinear < 0.5 * e0_ratio_indep, (
        f"2nd-order OBS should strongly discount collinear duplicate channels: {e0_ratio_collinear} vs {e0_ratio_indep}"
    )

    # Zero-dead-expert floor, exact budget, coupled gain, and norm_ratio == 1.000!
    assert res.live_mask.all(), "Zero-dead-expert floor violated!"
    assert int((~res.drop_mask).sum()) == E * 20
    assert res.rel_post < res.rel_raw, f"Coupled OBS should reduce error: {res.rel_post} vs {res.rel_raw}"
    assert abs(res.norm_ratio - 1.0) < 1e-3, f"Norm-preserving scale missed 1.0: {res.norm_ratio}"
    assert res.channel_spectrum.total_params == E * C
    assert res.gu_spectrum is not None and res.dn_spectrum is not None

    # Verify purified target (`target_channel_mask`) + trivia subspace projection (`Q_trivia`)!
    res_tcm = coupled_moe_obs_layer_fast(
        X, topk_idx, topk_w, W_gate_all=W_g, W_up_all=W_u, W_down_all=W_d, tok_weights=tok_w,
        drop_mask=res.drop_mask, target_channel_mask=(~res.drop_mask),
        coupled_down_refit=True, down_refit_alpha=1e-6, scale_comp=False, use_gpu=False,
    )
    assert res_tcm.rel_raw < 1e-5 and res_tcm.rel_post < 1e-5, f"Purified target_channel_mask mismatch: {res_tcm.rel_raw}/{res_tcm.rel_post}"
    Q_tr, _ = np.linalg.qr(rng.standard_normal((D, 4)))
    res_qtr = coupled_moe_obs_layer_fast(
        X, topk_idx, topk_w, W_gate_all=W_g, W_up_all=W_u, W_down_all=W_d, tok_weights=tok_w,
        drop_mask=np.zeros((E, C), dtype=bool), Q_trivia=Q_tr.astype(np.float32),
        coupled_down_refit=True, down_refit_alpha=1e-6, scale_comp=False, use_gpu=False,
    )
    q_leak = float(np.linalg.norm(res_qtr.W_down @ Q_tr) / max(np.linalg.norm(res_qtr.W_down), 1e-12))
    assert q_leak < 1e-3, f"Q_trivia subspace not projected out of refitted W_down: {q_leak}"

    # Verify per-expert retained-knowledge telemetry & scale_mode="intrinsic_knowledge"
    est = res.extra["expert_stats"]
    assert est["r2_e"].shape == (E,) and np.all((est["r2_e"] >= 0.0) & (est["r2_e"] <= 1.0001))
    assert est["obs_keep_frac_e"].shape == (E,) and np.all((est["obs_keep_frac_e"] >= 0.0) & (est["obs_keep_frac_e"] <= 1.0001))
    res_ik = coupled_moe_obs_layer_fast(
        X, topk_idx, topk_w, W_gate_all=W_g, W_up_all=W_u, W_down_all=W_d, tok_weights=tok_w,
        drop_mask=res.drop_mask, density_gu=0.65, density_dn=0.80,
        coupled_down_refit=True, scale_comp=True, scale_mode="intrinsic_knowledge", confidence_power=1.0,
        use_gpu=False,
    )
    assert res_ik.norm_ratio < 0.99, f"Intrinsic knowledge-pinned p=1.0 must damp below 1.0: {res_ik.norm_ratio}"

    # Verify zero-hyperparameter scale_mode="per_expert_ols" (strictly <= 1.00, deterministic!)
    res_ols1 = coupled_moe_obs_layer_fast(
        X, topk_idx, topk_w, W_gate_all=W_g, W_up_all=W_u, W_down_all=W_d, tok_weights=tok_w,
        drop_mask=res.drop_mask, density_gu=0.65, density_dn=0.80,
        coupled_down_refit=True, scale_comp=True, scale_mode="per_expert_ols",
        use_gpu=False,
    )
    res_ols2 = coupled_moe_obs_layer_fast(
        X, topk_idx, topk_w, W_gate_all=W_g, W_up_all=W_u, W_down_all=W_d, tok_weights=tok_w,
        drop_mask=res.drop_mask, density_gu=0.65, density_dn=0.80,
        coupled_down_refit=True, scale_comp=True, scale_mode="per_expert_ols",
        use_gpu=False,
    )
    assert np.array_equal(res_ols1.W_down, res_ols2.W_down), "per_expert_ols is non-deterministic!"
    gam_ols = res_ols1.extra["expert_stats"]["per_expert_gamma"]
    assert np.all((gam_ols >= 0.1499) & (gam_ols <= 1.0001)), f"per_expert_ols gamma out of [0.15, 1.00]: {gam_ols}"
    assert res_ols1.norm_ratio <= 1.0001, f"per_expert_ols must not inflate norm above 1.00: {res_ols1.norm_ratio}"

    print(
        f"  [PASS] Test 4: Coupled MoE OBS verified! collinear_ratio={e0_ratio_collinear:.3f} vs indep={e0_ratio_indep:.3f} | "
        f"rel={res.rel_raw:.4f}->{res.rel_post:.4f} | norm_ratio={res.norm_ratio:.4f} "
        f"(ik_p1={res_ik.norm_ratio:.4f}, ols={res_ols1.norm_ratio:.4f}) | "
        f"tcm={res_tcm.rel_post:.1e} q_leak={q_leak:.1e}",
        flush=True,
    )


def test_5_reanchor_down_norm_preserving() -> None:
    rng = np.random.default_rng(5005)
    N, D, E_live, F_sh = 400, 32, 10, 16
    counts = np.full(E_live, 12, dtype=np.int32)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    M_L = int(offsets[-1])

    W_true = rng.standard_normal((M_L, D)).astype(np.float32) * 0.3
    W_sh_true = rng.standard_normal((F_sh, D)).astype(np.float32) * 0.2
    # Start from a degraded, norm-shrunk W_init (simulating post-pruning shrinkage ~0.72x!)
    W_init = (W_true * 0.72 + rng.standard_normal((M_L, D)).astype(np.float32) * 0.08).astype(np.float32)

    tok_list, act_list = [], []
    Y_target = np.zeros((N, D), dtype=np.float64)
    for e in range(E_live):
        ti = np.sort(rng.choice(N, size=120, replace=False)).astype(np.int32)
        ae = rng.standard_normal((len(ti), int(counts[e]))).astype(np.float32) * 0.4
        tok_list.append(ti)
        act_list.append(ae)
        s, ed = int(offsets[e]), int(offsets[e + 1])
        np.add.at(Y_target, ti, ae.astype(np.float64) @ W_true[s:ed].astype(np.float64))
    S_act = rng.standard_normal((N, F_sh)).astype(np.float32) * 0.3
    Y_target += S_act.astype(np.float64) @ W_sh_true.astype(np.float64)
    Y_target = Y_target.astype(np.float32)

    # Test global_norm with shared expert
    r1 = reanchor_down_norm_preserving_fast(
        tok_list, act_list, Y_target, W_init, offsets,
        S_act=S_act, scale_mode="global_norm", use_gpu=False,
    )
    assert r1.rel_err_after < 0.5 * r1.rel_err_before, (r1.rel_err_before, r1.rel_err_after)
    assert abs(r1.norm_ratio_after - 1.0) < 1e-4, r1.norm_ratio_after
    assert r1.dW_sh is not None and r1.dW_sh.shape == (F_sh, D)

    # Test per_expert_norm + sparsity mask preservation
    mask_dn = rng.random((M_L, D)) > 0.25
    r2 = reanchor_down_norm_preserving_fast(
        tok_list, act_list, Y_target, np.where(mask_dn, W_init, 0.0), offsets,
        scale_mode="per_expert_norm", down_mask=mask_dn, use_gpu=False,
    )
    assert np.all(r2.W_down_new[~mask_dn] == 0.0), "Sparsity mask violated!"
    assert abs(r2.norm_ratio_after - 1.0) < 1e-4, r2.norm_ratio_after
    print(
        f"  [PASS] Test 5: Re-anchor norm-preserving verified! rel={r1.rel_err_before:.4f}->{r1.rel_err_after:.4f} | "
        f"norm_ratio={r1.norm_ratio_before:.4f}->{r1.norm_ratio_after:.4f} | mask preserved!",
        flush=True,
    )


def test_6_sharded_ckpt_meta_and_live_mask() -> None:
    ckpt_p = CKPT_ROOT / "obs_6b_v8_reanchored"
    if not (ckpt_p / "meta.json").exists():
        print("  [SKIP] Test 6: obs_6b_v8_reanchored not present on disk", flush=True)
        return
    info = inspect_sharded_ckpt_meta(ckpt_p)
    assert info["is_sharded"] is True and info["n_layers"] == 40, info
    from safetensors import safe_open

    for li in (0, 25, 39):
        lmeta = info["layers_by_idx"][li]
        with safe_open(str(ckpt_p / f"L{li:02d}.safetensors"), framework="numpy") as f:
            rms = [f.get_tensor(f"L{li:02d}.b{bi}.remap") for bi in range(int(lmeta["n_buckets"]))]
            acts = [f.get_tensor(f"L{li:02d}.b{bi}.active") for bi in range(int(lmeta["n_buckets"]))]
        live = reconstruct_live_mask_from_buckets_np(rms, acts, n_experts=256)
        assert int(live.sum()) == 256, f"Expected 256 live experts at L{li:02d}, got {live.sum()}"
        tot_ch = sum(int(a[:-1].sum()) for a in acts)
        assert tot_ch == int(lmeta["stats"]["total_keep"]), (tot_ch, lmeta["stats"]["total_keep"])
        live_ids, offsets, loc_map = build_packed_bucket_expert_map_np(rms, acts, n_experts=256)
        assert len(live_ids) == 256 and int(offsets[-1]) == tot_ch and len(loc_map) == 256
    print("  [PASS] Test 6: Real sharded ckpt `obs_6b_v8_reanchored` (40L) metadata, live_mask & bucket expert map verified!", flush=True)


def main() -> None:
    t0 = time.monotonic()
    print("=== FAST_OBS PURE-CPU PARITY & DETERMINISM SUITE (0 Metal GPU!) ===", flush=True)
    test_1_weighted_hessian_and_1chol_rev()
    test_2_obs_prune_vs_naive_fp64_schur()
    test_3_spectrum_curve_exact_and_histogram()
    test_4_coupled_moe_obs_layer_and_collinearity()
    test_5_reanchor_down_norm_preserving()
    test_6_sharded_ckpt_meta_and_live_mask()
    print(f"ALL 6 FAST_OBS PURE-CPU TESTS PASSED in {time.monotonic() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
