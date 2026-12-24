#!/usr/bin/env python3
"""Iteration 32: Smooth Manifold Chart Atlas (`K=16/32/64` Local Linear Jacobians) + Atlas+UniSwiGLU Hybrid + Causal `J_mlp` Metric Bake-Off (`0` SGD, `0` of `256` Rooms!).

Directly attacks the two deepest discoveries of Iterations 28-31 on our 100% Public Clean River (`alpaca-cleaned + TinyStories + Python stdlib`, ZERO puzzle cousins):
  1. **Discovery from Iter 31:** The 256 experts are nearly orthogonal nonlinear operators (`eff_rank ~ 115-133`), and flat `UniSwiGLU` has ONLY ONE static linear matrix `W_0`, forcing quadratic `SiLU(g^T x)(u^T x)` neurons to awkwardly imitate the **router-dependent local linear Jacobian** `(sum_e p_e(x) L_e) x`!
  2. **Discovery from Iter 18:** We have NEVER tested **exact `J_mlp` causal output-space metric weighting** (`M_L^{1/2} y`, zero extra params!) inside our solver, nor measured `R2_J` (causal logit-reaching fidelity!) vs `R2_J256` vs `R2_Jperp`!

Tests 8 genuinely distinct `<= 33M/layer` (`< 3B` total) zero-SGD operators head-to-head on `L15` (`T=0.50, cap=0.0`) and `L28` (`T=0.75, cap=1.28`):
  - `C0_UniSwiGLU_M4608` (`33.0M` control)
  - `C1a_RiverSphereAtlas_K32_r192` (`29.4M`, pure input-manifold `q_k(x) = softmax(tau * <x_hat, c_k>)`, ZERO router needed!)
  - `C1b_RouterAtlas_K16_r384` (`29.4M`, 16 co-firing router charts x rank-384 local linear Jacobians!)
  - `C1c_RouterAtlas_K32_r192` (`29.4M`, 32 co-firing router charts x rank-192 local linear Jacobians!)
  - `C1d_RouterAtlas_K64_r96`  (`29.4M`, 64 co-firing router charts x rank-96 local linear Jacobians!)
  - `C3_AtlasK32r64_Plus_UniSwiGLU_M3072` (`31.8M`, exact Router-Dependent Local Linear Atlas + UniSwiGLU Nonlinear Curvature!)
  - `C4a_CausalJ_Sqrt_UniSwiGLU_M4608` (`33.0M`, smooth `J_mlp^{1/2}` causal output metric, 0 extra params!)
  - `C4b_CausalJ_Focus_UniSwiGLU_M4608` (`33.0M`, `3x` top-256 causal `J_mlp` priority, 0 extra params!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import PUBLIC_RIVER_CACHE, build_or_load_public_clean_river  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


# ---------------------------------------------------------------------------
# 1. Balanced Co-Activation & Spherical K-Means Partition Builders (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def spherical_kmeans_centroids(x_tr: torch.Tensor, K: int, n_iter: int = 20, seed: int = 3200) -> torch.Tensor:
    """Deterministic spherical k-means on unit-normalized input states -> `C [K, D]` unit centroids."""
    dev = x_tr.device
    N, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx_sub = torch.randperm(N, generator=gen)[: min(N, 32768)].to(dev)
    xn = F.normalize(x_tr[idx_sub].float(), dim=-1)
    # K-means++ deterministic seeding on cosine distance
    cent = torch.empty((K, D), dtype=torch.float32, device=dev)
    cent[0] = xn[0]
    min_dist = 1.0 - (xn @ cent[0])
    for k in range(1, K):
        pick = int(torch.argmax(min_dist).item())
        cent[k] = xn[pick]
        d_new = 1.0 - (xn @ cent[k])
        min_dist = torch.minimum(min_dist, d_new)
    for _ in range(n_iter):
        sims = xn @ cent.T  # [Ns, K]
        assign = torch.argmax(sims, dim=-1)
        new_c = torch.zeros_like(cent)
        new_c.index_add_(0, assign, xn)
        cnt = torch.bincount(assign, minlength=K).float()
        empty = cnt < 1.0
        if empty.any():
            # Re-seed empty cluster from furthest points
            max_s = sims.max(dim=-1).values
            worst = torch.topk(max_s, k=int(empty.sum().item()), largest=False).indices
            new_c[empty] = xn[worst]
        cent = F.normalize(new_c, dim=-1)
    return cent


@torch.no_grad()
def cluster_experts_coactivation(p_tr: torch.Tensor, K: int, n_iter: int = 25, seed: int = 3201) -> torch.Tensor:
    """Cluster `E` experts into `K` co-firing groups using exact normalized routing profiles `p_tr [N, E]`.

    Returns `assign [E]` in `0..K-1` with balanced non-empty clusters (no cluster starved!).
    """
    dev = p_tr.device
    N, E = int(p_tr.shape[0]), int(p_tr.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx_sub = torch.randperm(N, generator=gen)[: min(N, 16384)].to(dev)
    # Each expert e is represented by its centered, unit-normalized activation vector over tokens
    P = p_tr[idx_sub].float()
    P = P - P.mean(dim=0, keepdim=True)
    # Compute E x E co-activation correlation matrix and take top-64 spectral embedding
    Pn = F.normalize(P.T, dim=-1)  # [E, Ns]
    # Directly run spherical k-means on expert profiles Pn [E, Ns] via E x E similarity matrix!
    S_ee = (Pn @ Pn.T).clamp(-1.0, 1.0)  # [E, E]
    # K-means++ init in expert correlation space
    ev_c = [0]
    min_d = 1.0 - S_ee[:, 0]
    for _ in range(1, K):
        pick = int(torch.argmax(min_d).item())
        ev_c.append(pick)
        min_d = torch.minimum(min_d, 1.0 - S_ee[:, pick])
    cent = Pn[torch.tensor(ev_c, device=dev)].clone()  # [K, Ns]
    assign = torch.zeros((E,), dtype=torch.long, device=dev)
    for _ in range(n_iter):
        sims = Pn @ cent.T  # [E, K]
        assign = torch.argmax(sims, dim=-1)
        # Ensure no empty cluster
        cnt = torch.bincount(assign, minlength=K)
        if (cnt == 0).any():
            for k_e in (cnt == 0).nonzero(as_tuple=False).reshape(-1).tolist():
                # Steal the expert with lowest similarity to its assigned cluster
                own_s = sims[torch.arange(E, device=dev), assign]
                steal = int(torch.argmin(own_s).item())
                assign[steal] = k_e
                sims[steal, k_e] = 2.0
        new_c = torch.zeros_like(cent)
        new_c.index_add_(0, assign, Pn)
        cent = F.normalize(new_c, dim=-1)
    return assign  # [E] long in 0..K-1


@torch.no_grad()
def router_cluster_weights(p: torch.Tensor, M_ek: torch.Tensor) -> torch.Tensor:
    """Exact partition of unity `q_k(x) = sum_{e in C_k} p_e(x)` -> `[N, K]`, `sum_k q_k == 1.0`."""
    return p @ M_ek


@torch.no_grad()
def sphere_chart_weights(x: torch.Tensor, centroids: torch.Tensor, tau: float) -> torch.Tensor:
    """Pure input-manifold smooth partition of unity `q_k(x) = softmax(tau * <x_hat, c_k>)` -> `[N, K]`."""
    xn = F.normalize(x.float(), dim=-1)
    return F.softmax((xn @ centroids.T) * float(tau), dim=-1)


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD Smooth Linear Chart Atlas Solver (`W_0 x + sum_k q_k(x) B_k (A_k x)`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_smooth_linear_atlas(
    x: torch.Tensor,
    q: torch.Tensor,          # [N, K] smooth partition-of-unity weights
    w0: torch.Tensor,         # [D, D]
    A: torch.Tensor,          # [K, r, D]
    B: torch.Tensor,          # [K, D, r]
    chunk_n: int = 8192,
) -> torch.Tensor:
    """Exact `no_dc == 0.0` evaluation of `W_0 x + sum_k q_k(x) B_k (A_k x)`."""
    N, D = int(x.shape[0]), int(x.shape[1])
    K, r, _ = A.shape
    dev = x.device
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    A_flat = A.reshape(K * r, D).to(dt)
    B_flat = B.permute(1, 0, 2).reshape(D, K * r).to(dt)  # [D, K*r]
    out = torch.empty((N, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1]
        qb = q[i0:i1]  # [Nb, K]
        ax = F.linear(xb.to(dt), A_flat).float().view(i1 - i0, K, r)
        qax = (ax * qb.unsqueeze(-1)).reshape(i1 - i0, K * r)
        out[i0:i1] = F.linear(xb.float(), w0.float()) + F.linear(qax.to(dt), B_flat).float()
    return out


@torch.no_grad()
def fit_smooth_linear_atlas(
    x_tr: torch.Tensor, q_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, q_va: torch.Tensor, y_va: torch.Tensor,
    r: int,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    n_extra_batches: int = 2,
    n_refit_sweeps: int = 1,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact `0`-SGD closed-form solver for `W_0 x + sum_k q_k(x) B_k (A_k x)`.

    Step 1: Global exact `W_0` via ridge eigen-CV (`E = y - W_0 x`).
    Step 2: For each chart `k`, solve exact local `q_k^2`-weighted linear Jacobian `W_k*` via Cholesky
            (accumulated over `x_tr` + `n_extra_batches` fresh river batches!), then extract exact
            `G_k`-weighted optimal rank-`r` right factor `A_k = B_k^T W_k*` (`0` matrix inverse!).
    Step 3: Exact coupled global closed-form solve for ALL `[B_1, ..., B_K]` simultaneously (`Kr x Kr`
            Cholesky CV on `x_va`, `~0.4s` on A100!), handling ALL chart overlaps exactly!
    Step 4: Optional `1` alternating Gauss-Newton / exact local refit sweep on `A_k` (fixing `B_k`) +
            final coupled exact `B` solve!
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    K = int(q_tr.shape[1])
    Kr = K * r

    # Step 1: Initial global W_0 (re-solved JOINTLY with [B_1..B_K] in Steps 3-4 so W_0 never steals chart rank!)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)

    # Pre-draw extra fresh river batches once (keep RAW target y, subtract current w0 dynamically!)
    batches_raw: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [(x_tr, q_tr, y_tr)]
    if extra_batch_fn is not None:
        for bi in range(n_extra_batches):
            xe, qe, ye = extra_batch_fn(bi)
            batches_raw.append((xe, qe, ye))

    # Step 2: Exact per-chart weighted linear Jacobian W_k* on (y - w0 x) -> exact G_k-weighted optimal rank-r factor A_k!
    A = torch.empty((K, r, D), dtype=torch.float32, device=dev)
    B = torch.empty((K, D, r), dtype=torch.float32, device=dev)
    for k in range(K):
        Gk = torch.zeros((D, D), dtype=torch.float32, device=dev)
        Ck = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for xb_all, qb_all, yb_all in batches_raw:
            Nb = int(xb_all.shape[0])
            for i0 in range(0, Nb, chunk_n):
                i1 = min(i0 + chunk_n, Nb)
                xb = xb_all[i0:i1]
                eb = yb_all[i0:i1] - F.linear(xb, w0)
                qk = qb_all[i0:i1, k]
                qx = xb * qk.unsqueeze(1)
                Gk.addmm_(qx.T, qx)
                Ck.addmm_(qx.T, eb)
                del qx, eb
        Gk = 0.5 * (Gk + Gk.T)
        md = max(float(torch.diagonal(Gk).mean().item()), 1e-8)
        Gk_reg = Gk.clone()
        Gk_reg.diagonal().add_(0.05 * md)
        L_chol = torch.linalg.cholesky(Gk_reg)
        Wk = torch.cholesky_solve(Ck, L_chol).T.contiguous()
        del Gk_reg, L_chol, Ck
        Sk = Wk @ (Gk @ Wk.T)
        Sk = 0.5 * (Sk + Sk.T)
        _, evecs = torch.linalg.eigh(Sk)
        Bk = evecs[:, -r:].flip(1).contiguous()
        Ak = (Bk.T @ Wk).contiguous()
        row_n = Ak.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        A[k] = Ak / row_n
        B[k] = Bk * row_n.T
        del Gk, Sk, evecs, Wk, Bk, Ak

    def _solve_coupled_W0_and_B(A_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Exact globally coupled closed-form ridge CV for `[W_0, B_1, ..., B_K]` (`[D, D + Kr]`) simultaneously!"""
        dt_tc = torch.float16 if dev.type == "cuda" else torch.float32
        A_flat = A_cur.reshape(Kr, D).to(dt_tc)
        P_tot = D + Kr
        # Balance RMS between x and q_k A_k x so single ridge penalty applies cleanly to BOTH W_0 and B!
        rms_x = float(x_tr[:4096].pow(2).mean().sqrt().clamp_min(1e-5).item())
        phi0 = (F.linear(x_tr[:4096].to(dt_tc), A_flat).float().view(min(4096, int(x_tr.shape[0])), K, r) * q_tr[:4096].unsqueeze(-1))
        rms_p = float(phi0.pow(2).mean().sqrt().clamp_min(1e-5).item())
        sc_p = rms_x / rms_p
        del phi0

        G_big = torch.zeros((P_tot, P_tot), dtype=torch.float32, device=dev)
        C_big = torch.zeros((P_tot, D), dtype=torch.float32, device=dev)
        for xb_all, qb_all, yb_all in batches_raw:
            Nb = int(xb_all.shape[0])
            for i0 in range(0, Nb, chunk_n):
                i1 = min(i0 + chunk_n, Nb)
                xb = xb_all[i0:i1]
                qb = qb_all[i0:i1]
                yb = yb_all[i0:i1]
                phi = (F.linear(xb.to(dt_tc), A_flat).float().view(i1 - i0, K, r) * qb.unsqueeze(-1)).reshape(i1 - i0, Kr) * sc_p
                feat = torch.cat([xb, phi], dim=-1)
                G_big.addmm_(feat.T, feat)
                C_big.addmm_(feat.T, yb)
                del phi, feat
        G_big = 0.5 * (G_big + G_big.T)
        md_b = max(float(torch.diagonal(G_big).mean().item()), 1e-8)

        feat_va = torch.empty((int(x_va.shape[0]), P_tot), dtype=torch.float32, device=dev)
        for i0 in range(0, int(x_va.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(x_va.shape[0]))
            phi_b = (F.linear(x_va[i0:i1].to(dt_tc), A_flat).float().view(i1 - i0, K, r) * q_va[i0:i1].unsqueeze(-1)).reshape(i1 - i0, Kr) * sc_p
            feat_va[i0:i1] = torch.cat([x_va[i0:i1], phi_b], dim=-1)

        best_mse, best_rel, best_W = float("inf"), 1e-2, None
        for rel in (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0):
            Gr = G_big.clone()
            Gr.diagonal().add_(rel * md_b)
            try:
                Lc = torch.linalg.cholesky(Gr)
                W_T = torch.cholesky_solve(C_big, Lc)  # [P_tot, D]
            except RuntimeError:
                del Gr
                continue
            del Gr, Lc
            mse = 0.0
            for i0 in range(0, int(x_va.shape[0]), chunk_n):
                i1 = min(i0 + chunk_n, int(x_va.shape[0]))
                mse += float((y_va[i0:i1] - feat_va[i0:i1] @ W_T).pow(2).sum().item())
            if mse < best_mse:
                best_mse, best_rel, best_W = mse, rel, W_T.T.contiguous()  # [D, D + Kr]
            del W_T
        del G_big, C_big, feat_va
        assert best_W is not None
        w0_new = best_W[:, :D].contiguous()
        B_new = (best_W[:, D:] * sc_p).view(D, K, r).permute(1, 0, 2).contiguous()
        va_r2 = 1.0 - best_mse / max(float((y_va - y_va.mean(0, keepdim=True)).pow(2).sum().item()), 1e-12)
        return w0_new, B_new, best_rel, va_r2

    # Step 3: Exact global coupled solve for [W_0, B_1..B_K]!
    w0, B, best_rel, va_r2 = _solve_coupled_W0_and_B(A)

    # Step 4: Coupled Gauss-Seidel alternating refit of A_k + exact joint [W_0, B_1..B_K]!
    for _sw in range(n_refit_sweeps):
        preds_b = [eval_smooth_linear_atlas(xb, qb, w0, A, B, chunk_n=chunk_n) for xb, qb, _ in batches_raw]
        A_new = A.clone()
        for k in range(K):
            Bk = B[k]  # [D, r]
            BtB = Bk.T @ Bk  # [r, r]
            Gk = torch.zeros((D, D), dtype=torch.float32, device=dev)
            Rk = torch.zeros((D, r), dtype=torch.float32, device=dev)
            for (xb_all, qb_all, yb_all), pb_all in zip(batches_raw, preds_b):
                Nb = int(xb_all.shape[0])
                for i0 in range(0, Nb, chunk_n):
                    i1 = min(i0 + chunk_n, Nb)
                    xb = xb_all[i0:i1]
                    qk = qb_all[i0:i1, k]
                    own_k = (F.linear(xb, A_new[k]) @ Bk.T) * qk.unsqueeze(1)
                    e_rem = yb_all[i0:i1] - (pb_all[i0:i1] - own_k)
                    qx = xb * qk.unsqueeze(1)
                    Gk.addmm_(qx.T, qx)
                    Rk.addmm_(qx.T, e_rem @ Bk)
                    del own_k, e_rem, qx
            Gk = 0.5 * (Gk + Gk.T)
            md_g = max(float(torch.diagonal(Gk).mean().item()), 1e-8)
            Gk_r = Gk.clone()
            Gk_r.diagonal().add_(2e-3 * md_g)
            Lg = torch.linalg.cholesky(Gk_r)
            X_sol = torch.cholesky_solve(Rk, Lg)
            BtB_r = 0.5 * (BtB + BtB.T)
            md_b = max(float(torch.diagonal(BtB_r).mean().item()), 1e-8)
            BtB_r.diagonal().add_(1e-3 * md_b)
            Lb = torch.linalg.cholesky(BtB_r)
            Ak_opt = torch.cholesky_solve(X_sol.T, Lb)
            dA = Ak_opt - A_new[k]
            for (xb_all, qb_all, _), pb_all in zip(batches_raw, preds_b):
                Nb = int(xb_all.shape[0])
                for i0 in range(0, Nb, chunk_n):
                    i1 = min(i0 + chunk_n, Nb)
                    xb = xb_all[i0:i1]
                    qk = qb_all[i0:i1, k]
                    pb_all[i0:i1].add_((F.linear(xb, dA) @ Bk.T) * qk.unsqueeze(1))
            A_new[k] = Ak_opt
            del Gk, Gk_r, Lg, Rk, X_sol, BtB_r, Lb, Ak_opt, dA
        rn = A_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        A_new = A_new / rn
        del preds_b
        w0_c, B_c, rel_c, r2_c = _solve_coupled_W0_and_B(A_new)
        if r2_c > va_r2:
            w0, A, B, best_rel, va_r2 = w0_c, A_new, B_c, rel_c, r2_c
        else:
            break

    del batches_raw
    return {"w0": w0, "A": A, "B": B, "va_r2": va_r2, "best_rel": best_rel}


# ---------------------------------------------------------------------------
# 3. Causal `J_mlp` Metric Evaluation + Exact Causal-Weighted UniSwiGLU
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_causal_and_euclid_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    U_J: torch.Tensor,       # [D, D] eigenvectors of J_mlp sorted descending!
    lam_J: torch.Tensor,     # [D] eigenvalues of J_mlp sorted descending (clamped >= 0)!
) -> Dict[str, float]:
    """Compute BOTH unweighted Euclidean R2 AND causal `J_mlp` R2 (`R2_J`, `R2_J256`, `R2_Jperp`)!"""
    m_euc = eval_field_metrics(y_true, y_pred)
    # Project into J_mlp eigenbasis
    yt_j = y_true.float() @ U_J
    yp_j = y_pred.float() @ U_J
    err_sq = (yt_j - yp_j).pow(2)
    yc_sq = (yt_j - yt_j.mean(dim=0, keepdim=True)).pow(2)
    # Full J_mlp-weighted R2: sum_i lam_i ||e_i||^2 / sum_i lam_i ||y_i - mean||^2
    w = lam_J / lam_J.mean().clamp_min(1e-12)
    r2_j = 1.0 - float((err_sq * w.unsqueeze(0)).sum().item()) / max(float((yc_sq * w.unsqueeze(0)).sum().item()), 1e-12)
    r2_j256 = 1.0 - float(err_sq[:, :256].sum().item()) / max(float(yc_sq[:, :256].sum().item()), 1e-12)
    r2_jperp = 1.0 - float(err_sq[:, 256:].sum().item()) / max(float(yc_sq[:, 256:].sum().item()), 1e-12)
    return {
        "r2": round(float(m_euc["r2"]), 4),
        "r2_J": round(r2_j, 4),
        "r2_J256": round(r2_j256, 4),
        "r2_Jperp": round(r2_jperp, 4),
        "cos": round(float(m_euc["cos"]), 4),
        "rms": round(float(m_euc["rms_ratio"]), 4),
    }


@torch.no_grad()
def fit_causal_weighted_uniswiglu(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    G0: torch.Tensor, U0: torch.Tensor, R0: torch.Tensor,
    M_half: torch.Tensor,       # [D, D] symmetric positive-definite output metric M_L^{1/2}
    M_inv_half: torch.Tensor,   # [D, D] exact inverse M_L^{-1/2}
    mirror_cap: float = 0.0,
    n_sweeps: int = 5,
    n_cg: int = 6,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact `0`-SGD causal output-metric solver: fits `fit_uniswiglu_fast_tc` in `M^{1/2} y` space and analytically un-transforms `(W_0, D_mat)`!"""
    yt_tr = y_tr @ M_half.T
    yt_va = y_va @ M_half.T

    def _st_w(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert extra_batch_fn is not None
        xe, pre, ye = extra_batch_fn(sw)
        return xe, pre, ye @ M_half.T

    res = fit_uniswiglu_fast_tc(
        x_tr, pr_tr, yt_tr, x_va, pr_va, yt_va, G0, U0, R0,
        mirror_cap=mirror_cap, n_sweeps=n_sweeps, n_cg=n_cg,
        extra_batch_fn=_st_w if extra_batch_fn is not None else None,
        chunk_n=chunk_n,
    )
    # Analytically un-transform W_0 and D_mat back into original residual-stream coordinates!
    res["w0"] = (M_inv_half @ res["w0"]).contiguous()
    res["D_mat"] = (M_inv_half @ res["D_mat"]).contiguous()
    return res


# ---------------------------------------------------------------------------
# 4. Local Smoke Test (`--smoke`)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(32)
    N_tr, N_va, D, K, r = 4000, 400, 32, 4, 8
    x = torch.randn(N_tr + N_va, D)
    cent = spherical_kmeans_centroids(x[:N_tr], K=K)
    q = sphere_chart_weights(x, cent, tau=4.0)
    assert torch.allclose(q.sum(dim=-1), torch.ones(N_tr + N_va), atol=1e-5)

    w0_t = torch.randn(D, D) * 0.2
    A_t = torch.randn(K, r, D) * 0.3
    B_t = torch.randn(K, D, r) * 0.3
    y = eval_smooth_linear_atlas(x, q, w0_t, A_t, B_t)
    # Exact no_dc check!
    y0 = eval_smooth_linear_atlas(torch.zeros(2, D), torch.full((2, K), 1.0 / K), w0_t, A_t, B_t)
    assert float(y0.abs().max().item()) == 0.0, f"no_dc violated: {y0.abs().max()}"

    fit = fit_smooth_linear_atlas(x[:N_tr], q[:N_tr], y[:N_tr], x[N_tr:], q[N_tr:], y[N_tr:], r=r, n_refit_sweeps=3)
    yp = eval_smooth_linear_atlas(x[N_tr:], q[N_tr:], fit["w0"], fit["A"], fit["B"])
    r2 = eval_field_metrics(y[N_tr:], yp)["r2"]
    assert r2 > 0.995, f"SmoothLinearAtlas recovery failed: {r2}"

    # Verify causal M_half / M_inv_half identity
    Jm = torch.randn(D, D)
    Jm = Jm @ Jm.T + 0.1 * torch.eye(D)
    ev, ec = torch.linalg.eigh(Jm)
    w_s = torch.sqrt(0.05 + ev.clamp_min(0.0) / ev.mean())
    Mh = (ec * w_s.unsqueeze(0)) @ ec.T
    Mi = (ec * (1.0 / w_s).unsqueeze(0)) @ ec.T
    assert float((Mh @ Mi - torch.eye(D)).abs().max().item()) < 1e-5

    # Verify expert co-activation clustering
    p_syn = F.softmax(torch.randn(512, 16) * 2.0, dim=-1)
    asg = cluster_experts_coactivation(p_syn, K=4)
    assert int(asg.unique().numel()) == 4
    print(f"[iter32 SMOKE PASS — 0 SGD] SmoothLinearAtlas recovery R2={r2:.5f} | no_dc=0.0 | CausalM inverse exact | ClusterK=4 exact!")


# ---------------------------------------------------------------------------
# 5. Main A100 Bake-Off (`L15` & `L28` on 100% Public Clean River!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--j_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--layers", type=str, default="15,28")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_layers = [int(s.strip()) for s in args.layers.split(",") if s.strip()]

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_sd = load_safetensors(str(args.j_path))
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B = int(ids_all.shape[0])
    E = int(engine.moe_nf4[0].num_experts)

    # Probe tokens for strict OOD diagnostic (NEVER fed into ANY solver!)
    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 5:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True

    # Collect activations on test_layers ONCE from raw 35B forward pass (~30s!)
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in test_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in test_layers}
    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=test_layers)
        bm = ba.clone()
        bm[:, :4] = 0
        bm_cpu = bm.bool().cpu()
        for L in test_layers:
            mv = ro["m_in"][L][bm_cpu].float()
            if i0 < n_tr_d:
                x_tr_L[L].append(mv)
                if i0 < 64:
                    ym = ro["moe_out"][L][bm_cpu].float()
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
            elif i0 < n_tr_d + n_va_d:
                x_va_L[L].append(mv)
            else:
                x_od_L[L].append(mv)
        del ro
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=test_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in test_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in test_layers}
    x_td_L = {L: ro_p["m_in"][L][is_triv_dec].float().to(dev) for L in test_layers}
    del ro_p
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {}
    for L in test_layers:
        tp_L, mc_L = (0.50, 0.0) if L < 25 else (0.75, 1.28)
        mc_opt = None if mc_L <= 0.0 else mc_L
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        x_rb, x_rd, x_td = x_rb_L[L], x_rd_L[L], x_td_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L]

        # Exact J_mlp eigendecomposition for layer L!
        Jm = j_sd["J_mlp"][L].double().to(dev)
        ev_j, ec_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
        lam_J = ev_j.flip(0).clamp_min(0.0).float()      # [D] descending
        U_J = ec_j.flip(1).float().contiguous()          # [D, D] descending orthonormal
        del Jm, ev_j, ec_j
        j256_frac_spec = float(lam_J[:256].sum().item() / lam_J.sum().clamp_min(1e-12).item())

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        r_raw = math.sqrt(max(raw_sq_L[L] / max(raw_cnt_L[L], 1), 1e-12))
        sc_L = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", tp_L, mc_opt, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        tfn = lambda x, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, x, rw_L, "soft", _tp, _mc, _sc)

        p_tr = F.softmax(F.linear(x_tr, rw_f) / tp_L, dim=-1)
        p_va = F.softmax(F.linear(x_va, rw_f) / tp_L, dim=-1)
        p_od = F.softmax(F.linear(x_od, rw_f) / tp_L, dim=-1)
        p_rb = F.softmax(F.linear(x_rb, rw_f) / tp_L, dim=-1)
        p_rd = F.softmax(F.linear(x_rd, rw_f) / tp_L, dim=-1)
        p_td = F.softmax(F.linear(x_td, rw_f) / tp_L, dim=-1)

        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=96)
        pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            pp = F.softmax(F.linear(xi, rw_f) / tp_L, dim=-1)
            return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - pb_v.unsqueeze(0)) @ Cr_v) * inv_r], dim=-1)

        pr_rb, pr_rd, pr_td = _mk_pr(x_rb), _mk_pr(x_rd), _mk_pr(x_td)
        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd, y_td = tfn(x_rb), tfn(x_rd), tfn(x_td)
        mu_L, S_half_L = build_river_geometry(x_tr)

        def _st_pr(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=32000 + L * 50 + sw)
            return xe, _mk_pr(xe), tfn(xe)

        print(f"\n=== LAYER L{L:02d} (T={tp_L}, cap={mc_L}, N_tr={int(x_tr.shape[0]):,}, Top256 J_mlp energy={j256_frac_spec*100:.1f}%) ===", flush=True)

        def _record(name: str, params_M: float, dt_s: float, po: torch.Tensor, prb: torch.Tensor, prd: torch.Tensor, ptd: torch.Tensor) -> None:
            m_od = eval_causal_and_euclid_metrics(y_od, po, U_J, lam_J)
            m_rb = eval_causal_and_euclid_metrics(y_rb, prb, U_J, lam_J)
            m_rd = eval_causal_and_euclid_metrics(y_rd, prd, U_J, lam_J)
            m_td = eval_causal_and_euclid_metrics(y_td, ptd, U_J, lam_J)
            results[f"L{L:02d}_{name}"] = {
                "params_M": params_M, "time_s": round(dt_s, 1),
                "cal_ood": m_od, "reas_body": m_rb, "reas_dec": m_rd, "triv_dec": m_td,
            }
            print(
                f"  [{name:34s} ({params_M:4.1f}M, {dt_s:4.1f}s)] "
                f"CalOOD: R2={m_od['r2']:.4f} J={m_od['r2_J']:.4f} (J256={m_od['r2_J256']:.4f}/Jp={m_od['r2_Jperp']:.4f}) | "
                f"Reas: Body={m_rb['r2']:.4f} Dec={m_rd['r2']:.4f} (J={m_rd['r2_J']:.4f}) | TrivDec={m_td['r2']:.4f}",
                flush=True,
            )

        # C0: Control UniSwiGLU M=4608 (33.0M)
        tc = time.time()
        G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=4608, mirror_cap=mc_L)
        r0 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_pr, chunk_n=8192)
        _record(
            "C0_UniSwiGLU_M4608", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L),
        )
        del r0

        # C1a: Pure Input-Manifold Smooth Linear Chart Atlas (K=32, r=192 -> 29.4M, ZERO router needed!)
        tc = time.time()
        cent32 = spherical_kmeans_centroids(x_tr, K=32, n_iter=20, seed=3210 + L)
        tau_sp = 10.0
        q_tr_s = sphere_chart_weights(x_tr, cent32, tau_sp)
        q_va_s = sphere_chart_weights(x_va, cent32, tau_sp)

        def _st_sp(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=32200 + L * 50 + sw)
            return xe, sphere_chart_weights(xe, cent32, tau_sp), tfn(xe)

        f1a = fit_smooth_linear_atlas(x_tr, q_tr_s, y_tr, x_va, q_va_s, y_va, r=192, extra_batch_fn=_st_sp, n_extra_batches=2, n_refit_sweeps=1)
        _record(
            "C1a_RiverSphereAtlas_K32_r192", 29.4, time.time() - tc,
            eval_smooth_linear_atlas(x_od, sphere_chart_weights(x_od, cent32, tau_sp), f1a["w0"], f1a["A"], f1a["B"]),
            eval_smooth_linear_atlas(x_rb, sphere_chart_weights(x_rb, cent32, tau_sp), f1a["w0"], f1a["A"], f1a["B"]),
            eval_smooth_linear_atlas(x_rd, sphere_chart_weights(x_rd, cent32, tau_sp), f1a["w0"], f1a["A"], f1a["B"]),
            eval_smooth_linear_atlas(x_td, sphere_chart_weights(x_td, cent32, tau_sp), f1a["w0"], f1a["A"], f1a["B"]),
        )
        del f1a, cent32, q_tr_s, q_va_s

        # C1b / C1c / C1d: Router Co-Activation Partition-of-Unity Smooth Linear Chart Atlases!
        atlas32_meta: Optional[Dict[str, Any]] = None
        for tag, K_c, r_c, p_M in (
            ("C1b_RouterAtlas_K16_r384", 16, 384, 29.4),
            ("C1c_RouterAtlas_K32_r192", 32, 192, 29.4),
            ("C1d_RouterAtlas_K64_r96",  64,  96, 29.4),
        ):
            tc = time.time()
            asg = cluster_experts_coactivation(p_tr, K=K_c, n_iter=25, seed=3230 + L * 10 + K_c)
            M_ek = F.one_hot(asg, num_classes=K_c).float().to(dev)  # [E, K_c]
            q_tr_r = router_cluster_weights(p_tr, M_ek)
            q_va_r = router_cluster_weights(p_va, M_ek)

            def _st_rc(sw: int, _M=M_ek) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=32400 + L * 50 + sw)
                pe = F.softmax(F.linear(xe, rw_f) / tp_L, dim=-1)
                return xe, router_cluster_weights(pe, _M), tfn(xe)

            f_rc = fit_smooth_linear_atlas(x_tr, q_tr_r, y_tr, x_va, q_va_r, y_va, r=r_c, extra_batch_fn=_st_rc, n_extra_batches=2, n_refit_sweeps=1)
            _record(
                tag, p_M, time.time() - tc,
                eval_smooth_linear_atlas(x_od, router_cluster_weights(p_od, M_ek), f_rc["w0"], f_rc["A"], f_rc["B"]),
                eval_smooth_linear_atlas(x_rb, router_cluster_weights(p_rb, M_ek), f_rc["w0"], f_rc["A"], f_rc["B"]),
                eval_smooth_linear_atlas(x_rd, router_cluster_weights(p_rd, M_ek), f_rc["w0"], f_rc["A"], f_rc["B"]),
                eval_smooth_linear_atlas(x_td, router_cluster_weights(p_td, M_ek), f_rc["w0"], f_rc["A"], f_rc["B"]),
            )
            if K_c == 32:
                atlas32_meta = {"M_ek": M_ek.clone()}
            del f_rc, q_tr_r, q_va_r, M_ek

        # C3: 10,000x HYBRID — Router Smooth Linear Atlas (`K=32, r=64`, `8.4M`) + `UniSwiGLU` Curvature (`M=3072`, `19.2M`) + `W_0` (`4.2M`) = `31.8M`!
        assert atlas32_meta is not None
        tc = time.time()
        M_ek32 = atlas32_meta["M_ek"]
        q_tr_32 = router_cluster_weights(p_tr, M_ek32)
        q_va_32 = router_cluster_weights(p_va, M_ek32)

        def _st_rc32(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=32600 + L * 50 + sw)
            pe = F.softmax(F.linear(xe, rw_f) / tp_L, dim=-1)
            return xe, router_cluster_weights(pe, M_ek32), tfn(xe)

        f_lin = fit_smooth_linear_atlas(x_tr, q_tr_32, y_tr, x_va, q_va_32, y_va, r=64, extra_batch_fn=_st_rc32, n_extra_batches=2, n_refit_sweeps=1)
        ya_tr = eval_smooth_linear_atlas(x_tr, q_tr_32, f_lin["w0"], f_lin["A"], f_lin["B"])
        ya_va = eval_smooth_linear_atlas(x_va, q_va_32, f_lin["w0"], f_lin["A"], f_lin["B"])
        ya_od = eval_smooth_linear_atlas(x_od, router_cluster_weights(p_od, M_ek32), f_lin["w0"], f_lin["A"], f_lin["B"])
        ya_rb = eval_smooth_linear_atlas(x_rb, router_cluster_weights(p_rb, M_ek32), f_lin["w0"], f_lin["A"], f_lin["B"])
        ya_rd = eval_smooth_linear_atlas(x_rd, router_cluster_weights(p_rd, M_ek32), f_lin["w0"], f_lin["A"], f_lin["B"])
        ya_td = eval_smooth_linear_atlas(x_td, router_cluster_weights(p_td, M_ek32), f_lin["w0"], f_lin["A"], f_lin["B"])

        def _st_hyb(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=32700 + L * 50 + sw)
            pe = F.softmax(F.linear(xe, rw_f) / tp_L, dim=-1)
            pre = torch.cat([torch.ones((int(xe.shape[0]), 1), device=dev), ((pe - pb_v.unsqueeze(0)) @ Cr_v) * inv_r], dim=-1)
            yae = eval_smooth_linear_atlas(xe, router_cluster_weights(pe, M_ek32), f_lin["w0"], f_lin["A"], f_lin["B"])
            return xe, pre, tfn(xe) - yae

        r_curv = fit_uniswiglu_fast_tc(
            x_tr, pr_tr, y_tr - ya_tr, x_va, pr_va, y_va - ya_va,
            G0[:3072].clone(), U0[:3072].clone(), R0[:3072].clone(),
            mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_hyb, chunk_n=8192,
        )
        _record(
            "C3_AtlasK32r64_Plus_UniSwiGLU3072", 31.8, time.time() - tc,
            ya_od + _eval_uniswiglu_chunks(x_od, pr_od, r_curv["G"], r_curv["U"], r_curv["R"], r_curv["D_mat"], r_curv["w0"], mirror_cap=mc_L),
            ya_rb + _eval_uniswiglu_chunks(x_rb, pr_rb, r_curv["G"], r_curv["U"], r_curv["R"], r_curv["D_mat"], r_curv["w0"], mirror_cap=mc_L),
            ya_rd + _eval_uniswiglu_chunks(x_rd, pr_rd, r_curv["G"], r_curv["U"], r_curv["R"], r_curv["D_mat"], r_curv["w0"], mirror_cap=mc_L),
            ya_td + _eval_uniswiglu_chunks(x_td, pr_td, r_curv["G"], r_curv["U"], r_curv["R"], r_curv["D_mat"], r_curv["w0"], mirror_cap=mc_L),
        )
        del f_lin, r_curv, ya_tr, ya_va, ya_od, ya_rb, ya_rd, ya_td, M_ek32, q_tr_32, q_va_32, atlas32_meta

        # C4a: Causal `J_mlp^{1/2}` Weighted UniSwiGLU (33.0M — 0 extra params!)
        tc = time.time()
        w_sqrt = torch.sqrt(0.05 + lam_J / lam_J.mean().clamp_min(1e-12))
        Mh_a = (U_J * w_sqrt.unsqueeze(0)) @ U_J.T
        Mi_a = (U_J * (1.0 / w_sqrt).unsqueeze(0)) @ U_J.T
        r4a = fit_causal_weighted_uniswiglu(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, Mh_a, Mi_a, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_pr, chunk_n=8192)
        _record(
            "C4a_CausalJ_Sqrt_UniSwiGLU", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r4a["G"], r4a["U"], r4a["R"], r4a["D_mat"], r4a["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r4a["G"], r4a["U"], r4a["R"], r4a["D_mat"], r4a["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r4a["G"], r4a["U"], r4a["R"], r4a["D_mat"], r4a["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r4a["G"], r4a["U"], r4a["R"], r4a["D_mat"], r4a["w0"], mirror_cap=mc_L),
        )
        del r4a, Mh_a, Mi_a

        # C4b: Aggressive Top-256 Causal `J_mlp` Focus (`3.0x` on top-256, `1.0x` on 256..512, `0.25x` on 512..2048!)
        tc = time.time()
        w_foc = torch.full((D,), 0.25, dtype=torch.float32, device=dev)
        w_foc[:256] = 3.0
        w_foc[256:512] = 1.0
        Mh_b = (U_J * w_foc.unsqueeze(0)) @ U_J.T
        Mi_b = (U_J * (1.0 / w_foc).unsqueeze(0)) @ U_J.T
        r4b = fit_causal_weighted_uniswiglu(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, Mh_b, Mi_b, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st_pr, chunk_n=8192)
        _record(
            "C4b_CausalJ_Top256Focus_UniSwiGLU", 33.0, time.time() - tc,
            _eval_uniswiglu_chunks(x_od, pr_od, r4b["G"], r4b["U"], r4b["R"], r4b["D_mat"], r4b["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rb, pr_rb, r4b["G"], r4b["U"], r4b["R"], r4b["D_mat"], r4b["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_rd, pr_rd, r4b["G"], r4b["U"], r4b["R"], r4b["D_mat"], r4b["w0"], mirror_cap=mc_L),
            _eval_uniswiglu_chunks(x_td, pr_td, r4b["G"], r4b["U"], r4b["R"], r4b["D_mat"], r4b["w0"], mirror_cap=mc_L),
        )
        del r4b, Mh_b, Mi_b, chunks_L, G0, U0, R0, x_tr, x_va, x_od, y_tr, y_va, y_od, U_J, lam_J
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter32_smooth_chart_atlas_and_causal_j",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    out_p = out_dir / "iter32_smooth_chart_atlas_and_causal_j.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter32] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
