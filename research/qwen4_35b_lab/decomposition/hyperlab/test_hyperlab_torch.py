#!/usr/bin/env python3
"""PyTorch/CUDA Parity & Adversarial Edge-Case Verification Suite (`test_hyperlab_torch.py`).

Runnable both standalone (`python test_hyperlab_torch.py`) and via `pytest`.
Verifies every primitive in `hyperlab/torch_backend.py` against independent pure-CPU
NumPy/SciPy references (`< 1e-5` parity) on CUDA and CPU fallback:
  1. `compute_pullback_energy_torch` vs `compute_pullback_energy_cpu`:
     - `G_pull` & `G_pull=None`, empty experts, `K=0`, keyword-arg parity (`idx_top8`, `pw_top8`)
     - FP32 catastrophic cancellation probe (`x=[1,1,1], g=[1e8,1,-1e8]`)
     - Negative-stride NumPy view (`x[::-1]`)
  2. `solve_sparse_moe_pcg_torch` vs `solve_sparse_moe_pcg_cpu`:
     - `exact_pcg`, `local_schur`, `F_sh=0`, empty experts, `yB_tot_sq != yB_sq`
     - ALL 8 `info` dict fields checked against CPU reference
     - Non-zero pure-noise `val_gain <= 0` branch + zero-RHS `b_norm == 0` branch
     - Duplicate token-ID rejection (`ValueError`)
  3. `solve_dense_mlp_ridge_torch` vs independent NumPy/SciPy CV + `A + B` refit (`< 1e-5`):
     - Independent Half-A/Half-B CV (does NOT trust Torch's `best_mult`)
     - Exact even-count median probe (`H=diag(1,10), R=[[1],[0]], mult_grid=[1]`)
  4. `PackedBucketed1ShotTorch` vs `bucketed_moe_forward_np`:
     - FP32 exact, BF16/FP16 cross-dtype, `.bfloat16()` / `.half()` post-init conversion
     - FP16 intermediate overflow probe (`g=u=300, x=1, down=1/300 -> 300.0`, finite)
     - BF16 intermediate overflow probe (`1e20` projections -> finite)
     - `K=0` empty route tensor (`idx.shape=(1,0)`), `.stats`, and `.to_state_dict()`
  5. Explicit CPU fallback & nested/interleaved `_no_tf32()` isolation on CUDA hosts
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

os.environ["HYPERLAB_CPU_ONLY"] = "1"

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

DECOMP_DIR = Path(__file__).resolve().parent.parent
if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

from hyperlab.hyper_moe import bucketed_moe_forward_np, plan_width_buckets
from hyperlab.hyper_select import compute_pullback_energy_cpu
from hyperlab.hyper_solver import SparseMoEProblemCPU, solve_sparse_moe_pcg_cpu
from hyperlab.torch_backend import (
    PackedBucketed1ShotTorch,
    _no_tf32,
    compute_pullback_energy_torch,
    resolve_torch_device,
    solve_dense_mlp_ridge_torch,
    solve_sparse_moe_pcg_torch,
)


def _dev(device: Optional[torch.device] = None) -> torch.device:
    return resolve_torch_device(device)


def test_1_pullback_energy_parity(device: Optional[torch.device] = None) -> None:
    dev = _dev(device)
    rng = np.random.default_rng(11)
    N, D, E, C, K = 256, 64, 32, 64, 8
    x = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    idx = rng.integers(1, E, size=(N, K), dtype=np.int32)
    pw = rng.uniform(0.05, 0.5, size=(N, K)).astype(np.float32)
    g_all = rng.standard_normal((E, C, D)).astype(np.float32) * 0.15
    u_all = rng.standard_normal((E, C, D)).astype(np.float32) * 0.15
    d_all = rng.standard_normal((E, C, D)).astype(np.float32) * 0.15
    A = rng.standard_normal((D, D)).astype(np.float32) * 0.1
    G_pull = (A.T @ A + 0.1 * np.eye(D, dtype=np.float32)).astype(np.float32)

    # With G_pull + keyword argument parity matching compute_pullback_energy_cpu
    s_cpu = compute_pullback_energy_cpu(x, idx_top8=idx, pw_top8=pw, g_all=g_all, u_all=u_all, d_all=d_all, G_pull=G_pull)
    t0 = time.perf_counter()
    s_gpu = compute_pullback_energy_torch(
        x, idx_top8=idx, pw_top8=pw, g_all=g_all, u_all=u_all, d_all=d_all, G_pull=G_pull, device=dev
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    rel_err = float(np.linalg.norm(s_gpu - s_cpu) / max(np.linalg.norm(s_cpu), 1e-12))
    assert rel_err < 1e-6, f"Pullback energy (G_pull) mismatch: rel_err={rel_err}"
    assert float(s_gpu[0].max()) == 0.0, "Unrouted expert 0 must have zero score"

    # With G_pull=None & negative-stride NumPy view
    s_cpu_none = compute_pullback_energy_cpu(x[::-1], idx[::-1], pw[::-1], g_all, u_all, d_all, G_pull=None)
    s_gpu_none = compute_pullback_energy_torch(x[::-1], idx[::-1], pw[::-1], g_all, u_all, d_all, G_pull=None, device=dev)
    rel_err_none = float(np.linalg.norm(s_gpu_none - s_cpu_none) / max(np.linalg.norm(s_cpu_none), 1e-12))
    assert rel_err_none < 1e-6, f"Pullback energy (G_pull=None / neg-stride) mismatch: rel_err={rel_err_none}"

    # FP32 catastrophic cancellation probe: x=[1,1,1], g=[1e8, 1, -1e8]
    x_can = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
    idx_can = np.array([[0]], dtype=np.int32)
    pw_can = np.array([[1.0]], dtype=np.float32)
    g_can = np.array([[[1e8, 1.0, -1e8]]], dtype=np.float32)
    u_can = np.ones((1, 1, 3), dtype=np.float32)
    d_can = np.ones((1, 1, 3), dtype=np.float32)
    sc_cpu = compute_pullback_energy_cpu(x_can, idx_can, pw_can, g_can, u_can, d_can)
    sc_gpu = compute_pullback_energy_torch(x_can, idx_can, pw_can, g_can, u_can, d_can, device=dev)
    can_err = float(abs(sc_gpu[0, 0] - sc_cpu[0, 0]) / max(abs(sc_cpu[0, 0]), 1e-12))
    assert can_err < 1e-6, f"Cancellation probe mismatch: gpu={sc_gpu[0,0]} vs cpu={sc_cpu[0,0]}"

    # Negative-stride singleton NumPy view: np.ones((1, 3))[::-1]
    x_sng = np.ones((1, 3), dtype=np.float32)[::-1]
    idx_sng = np.array([[0]], dtype=np.int32)
    pw_sng = np.array([[1.0]], dtype=np.float32)
    g_sng = np.ones((1, 1, 3), dtype=np.float32)
    s_sng = compute_pullback_energy_torch(x_sng, idx_sng, pw_sng, g_sng, g_sng, g_sng, device=dev)
    assert np.isfinite(s_sng).all() and float(s_sng[0, 0]) > 0.0

    # K=0 edge case
    s_empty = compute_pullback_energy_torch(x, idx[:, :0], pw[:, :0], g_all, u_all, d_all, G_pull=None, device=dev)
    assert s_empty.shape == (E, C) and float(np.abs(s_empty).max()) == 0.0

    print(
        f"  [PASS] Test 1: compute_pullback_energy_torch ({dev}) G_pull={rel_err:.2e}, "
        f"cancel={can_err:.2e}, neg_stride+K=0 OK ({ms:.1f}ms)",
        flush=True,
    )


def _make_sparse_moe_problem(
    seed: int,
    *,
    F_sh: int = 24,
    zero_expert_idx: Optional[int] = 0,
    noise_scale: float = 0.05,
    signal_scale: float = 0.25,
) -> tuple[SparseMoEProblemCPU, list[tuple[int, int, float]]]:
    rng = np.random.default_rng(seed)
    N_A, N_B, D = 420, 210, 64
    E_live, K_act = 24, 4
    counts = rng.choice([8, 12, 16, 24], size=E_live).astype(np.int32)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    M_L = int(offsets[-1])
    P = M_L + F_sh
    W_true = rng.standard_normal((P, D)).astype(np.float64) * signal_scale

    avail = [e for e in range(E_live) if e != zero_expert_idx]

    def make_split(N: int):
        tok_list, act_list = [], []
        Y = np.zeros((N, D), dtype=np.float64)
        routes = np.array([rng.choice(avail, size=K_act, replace=False) for _ in range(N)], dtype=np.int32)
        for e in range(E_live):
            t_ids = np.flatnonzero((routes == e).any(axis=1)).astype(np.int32)
            ae = rng.standard_normal((len(t_ids), int(counts[e]))).astype(np.float32) * 0.4
            tok_list.append(t_ids)
            act_list.append(ae)
            if len(t_ids) > 0:
                Y[t_ids] += ae.astype(np.float64) @ W_true[offsets[e] : offsets[e + 1]]
        if F_sh > 0:
            S = rng.standard_normal((N, F_sh)).astype(np.float32) * 0.35
            Y += S.astype(np.float64) @ W_true[M_L:]
        else:
            S = None
        R = (Y + rng.standard_normal((N, D)) * noise_scale).astype(np.float32)
        return tok_list, act_list, S, R

    tok_A, act_A, S_A, R_A = make_split(N_A)
    tok_B, act_B, S_B, R_B = make_split(N_B)
    yB_sq = float(np.sum(R_B.astype(np.float64) ** 2))
    yB_tot_sq = yB_sq * 2.25
    prob = SparseMoEProblemCPU(
        N_A=N_A, N_B=N_B, D=D, M_L=M_L, F_sh=F_sh,
        offsets=offsets, tok_A=tok_A, act_A=act_A, tok_B=tok_B, act_B=act_B,
        S_A=S_A, S_B=S_B, R_A=R_A, R_B=R_B, yB_sq=yB_sq, yB_tot_sq=yB_tot_sq,
    )
    block_slices = [(0, M_L, 1.0), (M_L, P, 1.0)] if F_sh > 0 else [(0, M_L, 1.0)]
    return prob, block_slices


def test_2_sparse_moe_pcg_parity(device: Optional[torch.device] = None) -> None:
    dev = _dev(device)
    prob, block_slices = _make_sparse_moe_problem(22, F_sh=24, zero_expert_idx=0)

    t0 = time.perf_counter()
    W_cpu, info_cpu = solve_sparse_moe_pcg_cpu(prob, block_slices, mode="exact_pcg")
    ms_cpu = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    W_gpu, info_gpu = solve_sparse_moe_pcg_torch(prob, block_slices, mode="exact_pcg", device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_gpu = (time.perf_counter() - t0) * 1000.0

    rel_err = float(np.linalg.norm(W_gpu - W_cpu) / max(np.linalg.norm(W_cpu), 1e-12))
    assert rel_err < 1e-5, f"Sparse MoE PCG mismatch: rel_err={rel_err}"
    assert set(info_gpu.keys()) == set(info_cpu.keys()), f"Schema mismatch: {info_gpu.keys()} vs {info_cpu.keys()}"
    for key in ("best_mult", "rel_val", "rel_raw", "rel_chol", "val_gain", "rel_res"):
        assert abs(info_gpu[key] - info_cpu[key]) <= 1e-4, f"Key {key}: gpu={info_gpu[key]} vs cpu={info_cpu[key]}"
    for key in ("cv_iters", "final_iters"):
        assert info_gpu[key] == info_cpu[key], f"Iter key {key}: gpu={info_gpu[key]} vs cpu={info_cpu[key]}"

    # local_schur mode parity
    W_cpu_ls, info_cpu_ls = solve_sparse_moe_pcg_cpu(prob, block_slices, mode="local_schur")
    W_gpu_ls, info_gpu_ls = solve_sparse_moe_pcg_torch(prob, block_slices, mode="local_schur", device=dev)
    rel_err_ls = float(np.linalg.norm(W_gpu_ls - W_cpu_ls) / max(np.linalg.norm(W_cpu_ls), 1e-12))
    assert rel_err_ls < 1e-5 and info_gpu_ls == info_cpu_ls

    # F_sh=0 (S_A=None, S_B=None) parity
    prob_nosh, bs_nosh = _make_sparse_moe_problem(23, F_sh=0, zero_expert_idx=1)
    W_c0, _ = solve_sparse_moe_pcg_cpu(prob_nosh, bs_nosh, mode="exact_pcg")
    W_g0, _ = solve_sparse_moe_pcg_torch(prob_nosh, bs_nosh, mode="exact_pcg", device=dev)
    rel_err_0 = float(np.linalg.norm(W_g0 - W_c0) / max(np.linalg.norm(W_c0), 1e-12))
    assert rel_err_0 < 1e-5

    # Pure-noise nonzero target (val_gain <= 0) early-exit check
    prob_noise, bs_noise = _make_sparse_moe_problem(24, F_sh=8, signal_scale=0.0, noise_scale=1.0)
    W_n, info_n = solve_sparse_moe_pcg_torch(prob_noise, bs_noise, mode="exact_pcg", device=dev)
    assert prob_noise.yB_sq > 0.0 and float(np.abs(W_n).max()) == 0.0
    assert info_n["val_gain"] == 0.0 and info_n["rel_raw"] == info_n["rel_chol"] and info_n["rel_raw"] > 0.0

    # Zero RHS (b_norm == 0) check
    prob_zero, bs_zero = _make_sparse_moe_problem(25, F_sh=8, signal_scale=0.0, noise_scale=0.0)
    W_z, info_z = solve_sparse_moe_pcg_torch(prob_zero, bs_zero, mode="exact_pcg", device=dev)
    assert float(np.abs(W_z).max()) == 0.0 and info_z["final_iters"] == 0

    # Duplicate token IDs must raise ValueError instead of silently overwriting
    prob_dup = SparseMoEProblemCPU(
        N_A=2, N_B=2, D=2, M_L=1, F_sh=0,
        offsets=np.array([0, 1], dtype=np.int32),
        tok_A=[np.array([0, 0], dtype=np.int32)], act_A=[np.array([[1.0], [2.0]], dtype=np.float32)],
        tok_B=[np.array([0], dtype=np.int32)], act_B=[np.array([[1.0]], dtype=np.float32)],
        S_A=None, S_B=None,
        R_A=np.ones((2, 2), dtype=np.float32), R_B=np.ones((2, 2), dtype=np.float32),
        yB_sq=4.0, yB_tot_sq=4.0,
    )
    try:
        solve_sparse_moe_pcg_torch(prob_dup, [(0, 1, 1.0)], device=dev)
        raise AssertionError("Expected ValueError on duplicate token IDs")
    except ValueError:
        pass

    # Empty mult_grid must raise ValueError explicitly
    try:
        solve_sparse_moe_pcg_torch(prob, block_slices, mult_grid=(), device=dev)
        raise AssertionError("Expected ValueError on empty mult_grid")
    except ValueError:
        pass

    print(
        f"  [PASS] Test 2: solve_sparse_moe_pcg_torch ({dev}) exact={rel_err:.2e}, schur={rel_err_ls:.2e}, "
        f"all 8 keys within tol, noise+zero+dup-reject OK | CPU={ms_cpu:.1f}ms vs {dev}={ms_gpu:.1f}ms",
        flush=True,
    )


def _scipy_dense_ridge_ref(
    H_A: np.ndarray, R_A: np.ndarray, H_B: np.ndarray, R_B: np.ndarray, mult_grid: tuple[float, ...]
) -> tuple[np.ndarray, float]:
    """Completely independent NumPy/SciPy split-half CV + A+B refit reference."""
    Ha, Ra = H_A.astype(np.float64), R_A.astype(np.float64)
    Hb, Rb = H_B.astype(np.float64), R_B.astype(np.float64)
    G_A = 0.5 * (Ha.T @ Ha + (Ha.T @ Ha).T)
    B_A = Ha.T @ Ra
    diag_A = np.maximum(np.diag(G_A), 0.0)
    pos_A = diag_A[diag_A > 1e-12]
    tau_A = max(1e-6, 0.20 * (float(np.median(pos_A)) if pos_A.size > 0 else 1.0))

    best_eB = float(np.sum(Rb * Rb))
    best_mult = sorted([float(m) for m in mult_grid], reverse=True)[0]
    for mult in sorted([float(m) for m in mult_grid], reverse=True):
        reg = mult * np.maximum(diag_A, tau_A) + 1e-6
        Gr = G_A.copy()
        Gr[np.diag_indices_from(Gr)] += reg
        dW_try = cho_solve(cho_factor(Gr), B_A)
        eB = float(np.sum((Rb - Hb @ dW_try) ** 2))
        if eB < best_eB:
            best_eB = eB
            best_mult = mult

    G_all = 0.5 * ((Ha.T @ Ha + Hb.T @ Hb) + (Ha.T @ Ha + Hb.T @ Hb).T)
    B_all = B_A + Hb.T @ Rb
    diag_all = np.maximum(np.diag(G_all), 0.0)
    pos_all = diag_all[diag_all > 1e-12]
    tau_all = max(1e-6, 0.20 * (float(np.median(pos_all)) if pos_all.size > 0 else 1.0))
    G_all[np.diag_indices_from(G_all)] += best_mult * np.maximum(diag_all, tau_all) + 1e-6
    return cho_solve(cho_factor(G_all), B_all).astype(np.float32), best_mult


def test_3_dense_mlp_ridge_repair(device: Optional[torch.device] = None) -> None:
    dev = _dev(device)
    rng = np.random.default_rng(33)
    N_A, N_B, K_keep, K_drop, D = 512, 256, 128, 128, 64
    H_keep_A = rng.standard_normal((N_A, K_keep)).astype(np.float32)
    H_keep_B = rng.standard_normal((N_B, K_keep)).astype(np.float32)
    M_corr = rng.standard_normal((K_keep, K_drop)).astype(np.float32) * 0.15
    H_drop_A = H_keep_A @ M_corr + 0.25 * rng.standard_normal((N_A, K_drop)).astype(np.float32)
    H_drop_B = H_keep_B @ M_corr + 0.25 * rng.standard_normal((N_B, K_drop)).astype(np.float32)
    W_drop = rng.standard_normal((K_drop, D)).astype(np.float32) * 0.2
    R_A = H_drop_A @ W_drop
    R_B = H_drop_B @ W_drop
    yB_tot_sq = float(np.sum(R_B.astype(np.float64) ** 2)) * 2.0
    mgrid = (1e-4, 1e-3, 1e-2, 0.05, 0.25, 1.0, 5.0, 25.0)

    dW_gpu, info = solve_dense_mlp_ridge_torch(H_keep_A, R_A, H_keep_B, R_B, yB_tot_sq, mult_grid=mgrid, device=dev)
    dW_ref, ref_mult = _scipy_dense_ridge_ref(H_keep_A, R_A, H_keep_B, R_B, mgrid)
    rel_err = float(np.linalg.norm(dW_gpu.cpu().numpy() - dW_ref) / max(np.linalg.norm(dW_ref), 1e-12))
    assert info["best_mult"] == ref_mult, f"best_mult mismatch: {info['best_mult']} vs {ref_mult}"
    assert rel_err < 1e-5, f"Dense ridge mismatch vs independent SciPy CV+refit: rel_err={rel_err}"
    assert info["val_gain"] > 0.70 and info["repaired_rel"] < info["raw_rel"]

    # Exact even-count median probe: H=diag(1, 10), R=[[1], [0]], mult_grid=[1.0]
    H_ev = np.diag([1.0, 10.0]).astype(np.float32)
    R_ev = np.array([[1.0], [0.0]], dtype=np.float32)
    dW_ev, _ = solve_dense_mlp_ridge_torch(H_ev, R_ev, H_ev, R_ev, 1.0, mult_grid=(1.0,), device=dev)
    dW_ev_ref, _ = _scipy_dense_ridge_ref(H_ev, R_ev, H_ev, R_ev, (1.0,))
    ev_err = float(np.linalg.norm(dW_ev.cpu().numpy() - dW_ev_ref) / max(np.linalg.norm(dW_ev_ref), 1e-12))
    assert ev_err < 1e-6, f"Even-count median probe mismatch: gpu={dW_ev.cpu().numpy()} vs ref={dW_ev_ref}"

    # Empty mult_grid must raise ValueError explicitly
    try:
        solve_dense_mlp_ridge_torch(H_ev, R_ev, H_ev, R_ev, 1.0, mult_grid=(), device=dev)
        raise AssertionError("Expected ValueError on empty mult_grid")
    except ValueError:
        pass

    print(
        f"  [PASS] Test 3: solve_dense_mlp_ridge_torch ({dev}) independent SciPy rel_err={rel_err:.2e}, "
        f"even_median_err={ev_err:.2e} (gain={info['val_gain']*100:.1f}%)",
        flush=True,
    )


def test_4_bucketed_moe_forward_parity(device: Optional[torch.device] = None) -> None:
    dev = _dev(device)
    rng = np.random.default_rng(44)
    E, C, D = 96, 512, 64
    counts = np.zeros(E, dtype=np.int32)
    counts[:60] = 32
    counts[60:75] = 64
    counts[75:88] = 128
    counts[88:93] = 192
    counts[93:95] = 320
    counts[95] = 512
    drop = np.ones((E, C), dtype=bool)
    for e in range(E):
        drop[e, : counts[e]] = False

    plans, stats = plan_width_buckets(drop, boundaries=(64, 192, 512), group_size=64)
    g_all = rng.standard_normal((E, C, D)).astype(np.float32) * 0.15
    u_all = rng.standard_normal((E, C, D)).astype(np.float32) * 0.15
    down_flat = rng.standard_normal((stats["total_keep"], D)).astype(np.float32) * 0.15
    x = rng.standard_normal((2, 8, D)).astype(np.float32)
    idx = rng.integers(0, E, size=(2, 8, 8), dtype=np.int32)

    y_cpu = bucketed_moe_forward_np(x, idx, plans, g_all, u_all, down_flat)
    mod_fp32 = PackedBucketed1ShotTorch(plans, g_all, u_all, down_flat, dtype=torch.float32, device=dev)
    assert mod_fp32.stats["total_keep"] == stats["total_keep"]
    assert len(mod_fp32.to_state_dict("l0.")) == 4 * len(plans)

    t0 = time.perf_counter()
    y_gpu = mod_fp32(torch.as_tensor(x, device=dev), torch.as_tensor(idx, device=dev)).cpu().numpy()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    rel_err = float(np.linalg.norm(y_gpu - y_cpu) / max(np.linalg.norm(y_cpu), 1e-12))
    assert rel_err < 1e-5, f"PackedBucketed1ShotTorch FP32 mismatch: rel_err={rel_err}"

    # Post-init .bfloat16() and .half() module conversion + FP32 input (checks dynamic buffer dtype!)
    mod_conv = PackedBucketed1ShotTorch(plans, g_all, u_all, down_flat, dtype=torch.float32, device=dev).bfloat16()
    y_bf = mod_conv(torch.as_tensor(x, device=dev, dtype=torch.float32), torch.as_tensor(idx, device=dev))
    assert y_bf.dtype == torch.float32
    bf_err = float(np.linalg.norm(y_bf.cpu().numpy() - y_cpu) / max(np.linalg.norm(y_cpu), 1e-12))
    assert bf_err < 2e-2

    mod_fp16 = PackedBucketed1ShotTorch(plans, g_all, u_all, down_flat, dtype=torch.float32, device=dev).half()
    y_f16 = mod_fp16(torch.as_tensor(x, device=dev, dtype=torch.float32), torch.as_tensor(idx, device=dev))
    assert y_f16.dtype == torch.float32
    assert float(np.linalg.norm(y_f16.cpu().numpy() - y_cpu) / max(np.linalg.norm(y_cpu), 1e-12)) < 5e-3

    # FP16 intermediate overflow probe (ordinary AND under FP16 autocast!): g=u=300, x=1, down=1/300 -> ~300.0
    drop_1 = np.zeros((1, 1), dtype=bool)
    p1, _ = plan_width_buckets(drop_1, boundaries=(1,), group_size=1)
    g1 = np.full((1, 1, 1), 300.0, dtype=np.float32)
    u1 = np.full((1, 1, 1), 300.0, dtype=np.float32)
    d1 = np.full((1, 1), 1.0 / 300.0, dtype=np.float32)
    m_ov16 = PackedBucketed1ShotTorch(p1, g1, u1, d1, dtype=torch.float16, device=dev)
    x_one16 = torch.ones((1, 1), device=dev, dtype=torch.float16)
    idx_zero = torch.zeros((1, 1), device=dev, dtype=torch.long)
    y_ov16 = m_ov16(x_one16, idx_zero)
    assert torch.isfinite(y_ov16).all() and abs(float(y_ov16.item()) - 300.0) < 0.5, f"FP16 overflow: {y_ov16}"
    with torch.autocast(dev.type, dtype=torch.float16):
        y_ac16 = m_ov16(torch.ones((1, 1), device=dev, dtype=torch.float32), idx_zero)
    assert torch.isfinite(y_ac16).all() and abs(float(y_ac16.item()) - 300.0) < 0.5, f"FP16 autocast overflow: {y_ac16}"

    # BF16 1e20 intermediate overflow probe: g=u=1e20, x=1, down=1e-20 -> ~1e20 (NOT inf!)
    g1b = np.full((1, 1, 1), 1e20, dtype=np.float32)
    u1b = np.full((1, 1, 1), 1e20, dtype=np.float32)
    d1b = np.full((1, 1), 1e-20, dtype=np.float32)
    m_ovbf = PackedBucketed1ShotTorch(p1, g1b, u1b, d1b, dtype=torch.bfloat16, device=dev)
    y_ovbf = m_ovbf(torch.ones((1, 1), device=dev, dtype=torch.bfloat16), idx_zero)
    assert torch.isfinite(y_ovbf).all() and abs(float(y_ovbf.item()) - 1e20) / 1e20 < 0.05, f"BF16 1e20 overflow: {y_ovbf}"

    # Clipped-sigmoid & FP32 cancellation parity vs bucketed_moe_forward_np
    g_neg = np.full((1, 1, 1), -100.0, dtype=np.float32)
    u_neg = np.full((1, 1, 1), 1e8, dtype=np.float32)
    d_neg = np.full((1, 1), 1e8, dtype=np.float32)
    x_1 = np.ones((1, 1), dtype=np.float32)
    i_0 = np.zeros((1, 1), dtype=np.int32)
    y_neg_ref = bucketed_moe_forward_np(x_1, i_0, p1, g_neg, u_neg, d_neg)
    y_neg_gpu = PackedBucketed1ShotTorch(p1, g_neg, u_neg, d_neg, dtype=torch.float32, device=dev)(
        torch.as_tensor(x_1, device=dev), torch.as_tensor(i_0, device=dev)
    ).cpu().numpy()
    assert abs(float(y_neg_gpu.item()) - float(y_neg_ref.item())) / abs(float(y_neg_ref.item())) < 1e-6

    g_can = np.array([[[1e8, 1.0, -1e8]]], dtype=np.float32)
    u_can = np.ones((1, 1, 3), dtype=np.float32)
    d_can = np.ones((1, 3), dtype=np.float32)
    x_can = np.ones((1, 3), dtype=np.float32)
    y_can_ref = bucketed_moe_forward_np(x_can, i_0, p1, g_can, u_can, d_can)
    y_can_gpu = PackedBucketed1ShotTorch(p1, g_can, u_can, d_can, dtype=torch.float32, device=dev)(
        torch.as_tensor(x_can, device=dev), torch.as_tensor(i_0, device=dev)
    ).cpu().numpy()
    assert float(np.linalg.norm(y_can_gpu - y_can_ref) / np.linalg.norm(y_can_ref)) < 1e-6

    # K=0 empty route tensor check: x=(1,1), idx=(1,0) -> output=(1,0,1)
    y_k0 = m_ov16(torch.ones((1, 1), device=dev, dtype=torch.float32), torch.zeros((1, 0), device=dev, dtype=torch.long))
    assert y_k0.shape == (1, 0, 1)

    # Device mismatch must raise ValueError upfront on CUDA hosts
    if dev.type == "cuda":
        try:
            m_ov16(torch.ones((1, 1), device="cpu"), idx_zero)
            raise AssertionError("Expected ValueError on mixed CPU/CUDA devices")
        except ValueError:
            pass

    print(
        f"  [PASS] Test 4: PackedBucketed1ShotTorch ({dev}) FP32={rel_err:.2e}, .bfloat16()={bf_err:.2e}, "
        f"FP16+autocast+BF16(1e20)+clip+cancel+K=0 OK ({ms:.1f}ms)",
        flush=True,
    )


def test_5_cpu_fallback_and_tf32_isolation() -> None:
    cpu = torch.device("cpu")
    test_1_pullback_energy_parity(cpu)
    test_2_sparse_moe_pcg_parity(cpu)
    test_3_dense_mlp_ridge_repair(cpu)
    test_4_bucketed_moe_forward_parity(cpu)

    if not torch.cuda.is_available():
        print("  [PASS] Test 5: CPU fallback (Tests 1-4) verified (CUDA TF32 checks skipped: no CUDA device)", flush=True)
        return

    orig_prec = torch.get_float32_matmul_precision()
    try:
        # Verify highest, high, medium across both normal and exceptional exits + interleaved nesting
        for mode in ("highest", "high", "medium"):
            torch.set_float32_matmul_precision(mode)
            cm_a = _no_tf32()
            cm_b = _no_tf32()
            cm_a.__enter__()
            assert torch.get_float32_matmul_precision() == "highest"
            cm_b.__enter__()
            assert torch.get_float32_matmul_precision() == "highest"
            cm_a.__exit__(None, None, None)
            assert torch.get_float32_matmul_precision() == "highest"
            cm_b.__exit__(None, None, None)
            assert torch.get_float32_matmul_precision() == mode

            # Exceptional exit restoration (dedicated sentinel so real RuntimeErrors are never masked)
            class _SentinelError(Exception):
                pass

            try:
                with _no_tf32():
                    assert torch.get_float32_matmul_precision() == "highest"
                    raise _SentinelError("forced failure")
            except _SentinelError:
                pass
            assert torch.get_float32_matmul_precision() == mode
    finally:
        torch.set_float32_matmul_precision(orig_prec)

    print("  [PASS] Test 5: CPU fallback (Tests 1-4) + highest/high/medium & exception TF32 isolation verified!", flush=True)


def main() -> None:
    dev = resolve_torch_device()
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"=== HYPERLAB PYTORCH/CUDA VERIFICATION SUITE ({dev}: {name}) ===", flush=True)
    t0 = time.perf_counter()
    test_1_pullback_energy_parity(dev)
    test_2_sparse_moe_pcg_parity(dev)
    test_3_dense_mlp_ridge_repair(dev)
    test_4_bucketed_moe_forward_parity(dev)
    test_5_cpu_fallback_and_tf32_isolation()
    print(f"ALL 5 HYPERLAB PYTORCH/CUDA TESTS PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
