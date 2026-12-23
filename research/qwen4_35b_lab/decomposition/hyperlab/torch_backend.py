#!/usr/bin/env python3
"""PyTorch/CUDA Backend for HyperLab (`torch_backend.py`).

Cross-platform NVIDIA CUDA (tested on RTX 5070 Ti / Blackwell `sm_120`) equivalents
of HyperLab's core zero-SGD mathematical primitives, strictly `TF32=False`:

  1. `compute_pullback_energy_torch`: Exact FP64 consumer-pullback-weighted L2 neuron
     energy matching `compute_pullback_energy_cpu` (same keyword signature & clipped sigmoid).
  2. `solve_sparse_moe_pcg_torch`: Matrix-Free Sparse-MoE Block-Jacobi PCG with
     exact FP64 GPU Cholesky preconditioning & split-half ridge CV matching
     `solve_sparse_moe_pcg_cpu` (`rel_val`, `rel_raw`, `rel_chol`, `val_gain`, `best_mult`;
     early-exit `val_gain <= 0` also preserves `rel_raw` and `rel_chol` for builder callers).
  3. `solve_dense_mlp_ridge_torch`: Closed-form FP64 GPU Cholesky split-half ridge
     repair for dense SwiGLU MLPs (linear-interpolated median matching `np.median`).
  4. `PackedBucketed1ShotTorch`: Standalone PyTorch/CUDA 3-bucket ragged-width MoE
     forward module matching `bucketed_moe_forward_np` (FP64 intermediate accumulation with
     autocast disabled to prevent FP16/BF16 overflow and FP32 cancellation; includes `.stats`
     and `.to_state_dict()`). Note: MLX-specific quantization metadata (`gu_fmt`/`dn_fmt`) in
     `hyper_builder.py` is intentionally omitted here; full `hyper_builder` PyTorch integration
     is scoped for a follow-up PR.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hyper_moe import BucketPlan
from .hyper_solver import SparseMoEProblemCPU, _build_diag_reg_vec

_TF32_LOCK = threading.RLock()
_TF32_DEPTH = 0
_TF32_SAVED: Optional[str] = None


def resolve_torch_device(device: Optional[Any] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(arr: np.ndarray | torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Convert NumPy array (including negative-stride singleton views) or Tensor to `device`/`dtype`."""
    if isinstance(arr, np.ndarray):
        if any(s < 0 for s in arr.strides):
            arr = arr.copy(order="C")
        return torch.as_tensor(arr, device=device, dtype=dtype)
    return torch.as_tensor(arr, device=device, dtype=dtype)


@contextmanager
def _no_tf32() -> Iterator[None]:
    """Thread-safe, nesting-safe FP32 precision guard using PyTorch's unified matmul precision API."""
    global _TF32_DEPTH, _TF32_SAVED
    if not torch.cuda.is_available():
        yield
        return
    with _TF32_LOCK:
        if _TF32_DEPTH == 0:
            _TF32_SAVED = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
        _TF32_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_DEPTH -= 1
            if _TF32_DEPTH == 0 and _TF32_SAVED is not None:
                prev_prec = _TF32_SAVED
                _TF32_SAVED = None
                torch.set_float32_matmul_precision(prev_prec)


def _safe_cholesky_fp64(G: torch.Tensor) -> torch.Tensor:
    """Factor a symmetric PSD FP64 matrix with adaptive diagonal jitter fallback."""
    L, info = torch.linalg.cholesky_ex(G)
    if int(info.item()) == 0:
        return L
    n = G.shape[0]
    scale = max(float(torch.diagonal(G).abs().max().item()), 1.0)
    eye = torch.eye(n, device=G.device, dtype=G.dtype)
    for exp in (-12, -10, -8, -6, -4):
        jitter = (10.0**exp) * scale
        L, info = torch.linalg.cholesky_ex(G + jitter * eye)
        if int(info.item()) == 0:
            return L
    raise torch.linalg.LinAlgError(f"Cholesky factorization failed even after adaptive jitter (scale={scale:.3e})")


def _validate_unique_tok_ids(ti: torch.Tensor) -> None:
    """Reject duplicate token indices per expert to prevent silent overwrite corruption."""
    if ti.numel() <= 1:
        return
    if bool((ti[1:] > ti[:-1]).all().item()):
        return
    if int(torch.unique(ti).numel()) != int(ti.numel()):
        raise ValueError("Duplicate token IDs found in expert route list; each expert may appear at most once per token")


# =============================================================================
# 1. Consumer-Pullback Energy Selector (CUDA / CPU)
# =============================================================================

@torch.no_grad()
def compute_pullback_energy_torch(
    x_flat: np.ndarray | torch.Tensor,      # (N, D)
    idx_top8: np.ndarray | torch.Tensor,    # (N, K) int
    pw_top8: np.ndarray | torch.Tensor,     # (N, K) float (prob * inv_rms * ctrl_w)
    g_all: np.ndarray | torch.Tensor,       # (E, C, D)
    u_all: np.ndarray | torch.Tensor,       # (E, C, D)
    d_all: np.ndarray | torch.Tensor,       # (E, C, D)
    G_pull: Optional[np.ndarray | torch.Tensor] = None,
    *,
    device: Optional[Any] = None,
    chunk_routes: int = 16384,
) -> np.ndarray:
    """Exact FP64 pullback-weighted L2 neuron energy matching `compute_pullback_energy_cpu`."""
    if chunk_routes <= 0:
        raise ValueError(f"chunk_routes must be positive, got {chunk_routes}")
    dev = resolve_torch_device(device)
    with _no_tf32():
        x_t = _to_tensor(x_flat, device=dev, dtype=torch.float64)
        idx_t = _to_tensor(idx_top8, device=dev, dtype=torch.long)
        pw_t = _to_tensor(pw_top8, device=dev, dtype=torch.float64)
        g_t = _to_tensor(g_all, device=dev, dtype=torch.float64)
        u_t = _to_tensor(u_all, device=dev, dtype=torch.float64)
        d_t = _to_tensor(d_all, device=dev, dtype=torch.float64)

        E, C, _ = g_t.shape
        N, K = idx_t.shape
        if N == 0 or K == 0:
            return np.zeros((E, C), dtype=np.float32)

        if G_pull is not None:
            G_t = _to_tensor(G_pull, device=dev, dtype=torch.float64)
            dn_sq = torch.einsum("ecd,df,ecf->ec", d_t, G_t, d_t).clamp_min(0.0)
        else:
            dn_sq = (d_t * d_t).sum(dim=-1)

        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float64)
        routes = idx_t.reshape(-1)
        pw_f = pw_t.reshape(-1, 1)
        tok_id = torch.arange(N * K, device=dev, dtype=torch.long) // K

        order = torch.argsort(routes)
        s_routes = routes[order]
        s_toks = tok_id[order]
        s_pw = pw_f[order]

        counts = torch.bincount(s_routes, minlength=E).cpu().tolist()
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            ed = offset + cnt
            ge = g_t[e]  # (C, D) float64
            ue = u_t[e]  # (C, D) float64
            for st in range(offset, ed, chunk_routes):
                ce = min(ed, st + chunk_routes)
                xs = x_t[s_toks[st:ce]]
                ws = s_pw[st:ce]
                gv = F.linear(xs, ge)
                uv = F.linear(xs, ue)
                # Match CPU reference's clipped sigmoid in FP64 (avoids FP32 cancellation)
                sig = 1.0 / (1.0 + torch.exp(-gv.clamp(-40.0, 40.0)))
                a = (gv * sig * uv) * ws
                act_sq[e] += (a * a).sum(dim=0)
            offset = ed

        scores = torch.sqrt((act_sq * dn_sq).clamp_min(0.0)).to(torch.float32)
        return scores.cpu().numpy()


# =============================================================================
# 2. Matrix-Free Sparse-MoE Block-Jacobi PCG Solver (FP64 CUDA)
# =============================================================================

def _sparse_forward_torch(
    W: torch.Tensor,                  # (P, D) float64
    N: int,
    offsets: Sequence[int],
    tok_list: Sequence[torch.Tensor],
    act_list: Sequence[torch.Tensor],
    S: Optional[torch.Tensor],
    M_L: int,
    *,
    check_unique: bool = False,
) -> torch.Tensor:
    D = W.shape[1]
    if S is not None and S.shape[1] > 0:
        Y = S @ W[M_L:]
    else:
        Y = torch.zeros((N, D), device=W.device, dtype=torch.float64)
    for e, (ti, ae) in enumerate(zip(tok_list, act_list)):
        if ti.numel() == 0:
            continue
        if check_unique:
            _validate_unique_tok_ids(ti)
        s, ed = int(offsets[e]), int(offsets[e + 1])
        # Unique token IDs per expert (MoE top-k contract): deterministic without CUDA atomics
        Y[ti] = Y[ti] + (ae @ W[s:ed])
    return Y


def _sparse_adjoint_torch(
    Y: torch.Tensor,                  # (N, D) float64
    offsets: Sequence[int],
    tok_list: Sequence[torch.Tensor],
    act_list: Sequence[torch.Tensor],
    S: Optional[torch.Tensor],
    M_L: int,
    P: int,
) -> torch.Tensor:
    D = Y.shape[1]
    Z = torch.zeros((P, D), device=Y.device, dtype=torch.float64)
    for e, (ti, ae) in enumerate(zip(tok_list, act_list)):
        if ti.numel() == 0:
            continue
        s, ed = int(offsets[e]), int(offsets[e + 1])
        Z[s:ed] = ae.T @ Y.index_select(0, ti)
    if S is not None and S.shape[1] > 0:
        Z[M_L:] = S.T @ Y
    return Z


def _factor_block_precond_torch(
    G_blocks: Sequence[torch.Tensor],
    G_sh: Optional[torch.Tensor],
    offsets: Sequence[int],
    reg: torch.Tensor,
    M_L: int,
) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
    fac_e: List[torch.Tensor] = []
    for e, Ge in enumerate(G_blocks):
        s, ed = int(offsets[e]), int(offsets[e + 1])
        G_reg = Ge.clone()
        G_reg.diagonal().add_(reg[s:ed])
        fac_e.append(_safe_cholesky_fp64(G_reg))
    fac_sh = None
    if G_sh is not None and G_sh.shape[0] > 0:
        Gs_reg = G_sh.clone()
        Gs_reg.diagonal().add_(reg[M_L:])
        fac_sh = _safe_cholesky_fp64(Gs_reg)
    return fac_e, fac_sh


def _apply_block_precond_torch(
    R: torch.Tensor,
    fac_e: Sequence[torch.Tensor],
    fac_sh: Optional[torch.Tensor],
    offsets: Sequence[int],
    M_L: int,
) -> torch.Tensor:
    Z = torch.zeros_like(R)
    for e, L_e in enumerate(fac_e):
        s, ed = int(offsets[e]), int(offsets[e + 1])
        Z[s:ed] = torch.cholesky_solve(R[s:ed], L_e)
    if fac_sh is not None:
        Z[M_L:] = torch.cholesky_solve(R[M_L:], fac_sh)
    return Z


def _run_pcg_torch(
    B_rhs: torch.Tensor,
    reg: torch.Tensor,
    N: int,
    offsets: Sequence[int],
    tok_list: Sequence[torch.Tensor],
    act_list: Sequence[torch.Tensor],
    S: Optional[torch.Tensor],
    M_L: int,
    fac_e: Sequence[torch.Tensor],
    fac_sh: Optional[torch.Tensor],
    *,
    W_init: Optional[torch.Tensor] = None,
    max_iters: int = 24,
    tol: float = 1e-4,
) -> Tuple[torch.Tensor, int, float]:
    P, _ = B_rhs.shape
    reg_col = reg.unsqueeze(1)

    def matvec(V: torch.Tensor) -> torch.Tensor:
        Y = _sparse_forward_torch(V, N, offsets, tok_list, act_list, S, M_L)
        return _sparse_adjoint_torch(Y, offsets, tok_list, act_list, S, M_L, P) + reg_col * V

    if W_init is not None:
        W = W_init.clone()
        R = B_rhs - matvec(W)
    else:
        W = torch.zeros_like(B_rhs)
        R = B_rhs.clone()

    b_norm = float(torch.linalg.norm(B_rhs).item())
    if b_norm < 1e-20:
        return W, 0, 0.0

    Z = _apply_block_precond_torch(R, fac_e, fac_sh, offsets, M_L)
    P_dir = Z.clone()
    rz = (R * Z).sum(dim=0)

    rel_res = float(torch.linalg.norm(R).item()) / b_norm
    iters = 0
    for it in range(1, max_iters + 1):
        if rel_res <= tol:
            break
        iters = it
        AP = matvec(P_dir)
        pAp = (P_dir * AP).sum(dim=0)
        active = pAp > 1e-30
        alpha = torch.where(active, rz / torch.where(active, pAp, torch.ones_like(pAp)), torch.zeros_like(pAp))
        W.add_(P_dir * alpha.unsqueeze(0))
        R.sub_(AP * alpha.unsqueeze(0))
        rel_res = float(torch.linalg.norm(R).item()) / b_norm
        if rel_res <= tol:
            break
        Z = _apply_block_precond_torch(R, fac_e, fac_sh, offsets, M_L)
        rz_new = (R * Z).sum(dim=0)
        active_rz = rz > 1e-30
        beta = torch.where(active_rz, rz_new / torch.where(active_rz, rz, torch.ones_like(rz)), torch.zeros_like(rz))
        P_dir = Z + P_dir * beta.unsqueeze(0)
        rz = rz_new

    return W, iters, rel_res


@torch.no_grad()
def solve_sparse_moe_pcg_torch(
    prob: SparseMoEProblemCPU,
    block_slices: Sequence[Tuple[int, int, float]],
    *,
    mult_grid: Sequence[float] = (0.5, 2.5, 10.0, 50.0),
    mode: str = "exact_pcg",
    cv_iters: int = 16,
    final_iters: int = 28,
    tol: float = 1e-4,
    device: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """GPU-accelerated Matrix-Free Sparse-MoE Block-Jacobi PCG (parity with `solve_sparse_moe_pcg_cpu`)."""
    dev = resolve_torch_device(device)
    M_L, F_sh, D = prob.M_L, prob.F_sh, prob.D
    P = M_L + F_sh
    E_live = len(prob.tok_A)
    offsets = [int(x) for x in prob.offsets]

    has_sh = F_sh > 0 and prob.S_A is not None and prob.S_B is not None
    if F_sh > 0 and not has_sh:
        raise ValueError("F_sh > 0 requires both prob.S_A and prob.S_B to be non-None")

    tok_A = [_to_tensor(t, device=dev, dtype=torch.long) for t in prob.tok_A]
    act_A = [_to_tensor(a, device=dev, dtype=torch.float64) for a in prob.act_A]
    tok_B = [_to_tensor(t, device=dev, dtype=torch.long) for t in prob.tok_B]
    act_B = [_to_tensor(a, device=dev, dtype=torch.float64) for a in prob.act_B]
    for ti in tok_A:
        _validate_unique_tok_ids(ti)
    for ti in tok_B:
        _validate_unique_tok_ids(ti)

    S_A = _to_tensor(prob.S_A, device=dev, dtype=torch.float64) if has_sh else None
    S_B = _to_tensor(prob.S_B, device=dev, dtype=torch.float64) if has_sh else None
    R_A = _to_tensor(prob.R_A, device=dev, dtype=torch.float64)
    R_B = _to_tensor(prob.R_B, device=dev, dtype=torch.float64)

    G_e_A: List[torch.Tensor] = []
    G_e_all: List[torch.Tensor] = []
    diag_A = np.zeros(P, dtype=np.float64)
    diag_B = np.zeros(P, dtype=np.float64)

    for e in range(E_live):
        s, ed = offsets[e], offsets[e + 1]
        c_e = ed - s
        ae_A = act_A[e]
        ae_B = act_B[e]
        ga = (ae_A.T @ ae_A) if ae_A.shape[0] > 0 else torch.zeros((c_e, c_e), device=dev, dtype=torch.float64)
        gb = (ae_B.T @ ae_B) if ae_B.shape[0] > 0 else torch.zeros((c_e, c_e), device=dev, dtype=torch.float64)
        ga = 0.5 * (ga + ga.T)
        gb = 0.5 * (gb + gb.T)
        G_e_A.append(ga)
        G_e_all.append(ga + gb)
        diag_A[s:ed] = torch.diagonal(ga).clamp_min(0.0).cpu().numpy()
        diag_B[s:ed] = torch.diagonal(gb).clamp_min(0.0).cpu().numpy()

    G_sh_A = None
    G_sh_all = None
    if S_A is not None and S_B is not None:
        gs_a = S_A.T @ S_A
        gs_a = 0.5 * (gs_a + gs_a.T)
        gs_b = S_B.T @ S_B
        gs_b = 0.5 * (gs_b + gs_b.T)
        G_sh_A = gs_a
        G_sh_all = gs_a + gs_b
        diag_A[M_L:] = torch.diagonal(gs_a).clamp_min(0.0).cpu().numpy()
        diag_B[M_L:] = torch.diagonal(gs_b).clamp_min(0.0).cpu().numpy()

    B_A = _sparse_adjoint_torch(R_A, offsets, tok_A, act_A, S_A, M_L, P)
    B_B = _sparse_adjoint_torch(R_B, offsets, tok_B, act_B, S_B, M_L, P)

    if not mult_grid:
        raise ValueError("mult_grid must be non-empty")
    sorted_mults = sorted([float(m) for m in mult_grid], reverse=True)
    best_mult = sorted_mults[0]
    best_eB = float(prob.yB_sq)
    W_prev: Optional[torch.Tensor] = None
    cv_it_tot = 0

    for mult in sorted_mults:
        reg_A = torch.as_tensor(_build_diag_reg_vec(diag_A, block_slices, mult), device=dev, dtype=torch.float64)
        fac_e, fac_sh = _factor_block_precond_torch(G_e_A, G_sh_A, offsets, reg_A, M_L)
        if mode == "local_schur":
            W_try = torch.zeros((P, D), device=dev, dtype=torch.float64)
            R_rem = R_A
            if fac_sh is not None and S_A is not None:
                W_try[M_L:] = torch.cholesky_solve(B_A[M_L:], fac_sh)
                R_rem = R_rem - S_A @ W_try[M_L:]
            B_r = _sparse_adjoint_torch(R_rem, offsets, tok_A, act_A, None, M_L, P)
            for e_i, L_e in enumerate(fac_e):
                s_i, ed_i = offsets[e_i], offsets[e_i + 1]
                W_try[s_i:ed_i] = torch.cholesky_solve(B_r[s_i:ed_i], L_e)
            if fac_sh is not None and S_A is not None:
                Y_r = _sparse_forward_torch(W_try, prob.N_A, offsets, tok_A, act_A, None, M_L)
                W_try[M_L:] = torch.cholesky_solve(S_A.T @ (R_A - Y_r), fac_sh)
            its = 1
        else:
            W_try, its, _ = _run_pcg_torch(
                B_A,
                reg_A,
                prob.N_A,
                offsets,
                tok_A,
                act_A,
                S_A,
                M_L,
                fac_e,
                fac_sh,
                W_init=W_prev,
                max_iters=cv_iters,
                tol=max(tol, 3e-4),
            )
            W_prev = W_try
        cv_it_tot += its
        Y_B = _sparse_forward_torch(W_try, prob.N_B, offsets, tok_B, act_B, S_B, M_L)
        diff_B = R_B - Y_B
        eB = float((diff_B * diff_B).sum().item())
        if eB < best_eB:
            best_eB = eB
            best_mult = mult

    rel_raw = float(np.sqrt(max(float(prob.yB_sq), 0.0) / max(float(prob.yB_tot_sq), 1e-24)))
    val_gain = (float(prob.yB_sq) - best_eB) / max(float(prob.yB_sq), 1e-24)
    if val_gain <= 0.0:
        return np.zeros((P, D), dtype=np.float32), dict(
            val_gain=0.0,
            best_mult=float(best_mult),
            rel_val=1.0,
            rel_raw=round(rel_raw, 4),
            rel_chol=round(rel_raw, 4),
            cv_iters=int(cv_it_tot),
            final_iters=0,
            rel_res=0.0,
        )

    # Final refit on A + B
    diag_all = diag_A + diag_B
    reg_all = torch.as_tensor(_build_diag_reg_vec(diag_all, block_slices, best_mult), device=dev, dtype=torch.float64)
    fac_e_all, fac_sh_all = _factor_block_precond_torch(G_e_all, G_sh_all, offsets, reg_all, M_L)
    B_all = B_A + B_B

    tok_all = [torch.cat([ta, tb + prob.N_A]) for ta, tb in zip(tok_A, tok_B)]
    act_all = [
        torch.cat([aa, ab], dim=0) if (aa.shape[0] > 0 and ab.shape[0] > 0) else (aa if aa.shape[0] > 0 else ab)
        for aa, ab in zip(act_A, act_B)
    ]
    S_all = torch.cat([S_A, S_B], dim=0) if (S_A is not None and S_B is not None) else None
    N_all = prob.N_A + prob.N_B

    if mode == "local_schur":
        W_sol = torch.zeros((P, D), device=dev, dtype=torch.float64)
        R_all = torch.cat([R_A, R_B], dim=0)
        R_rem = R_all
        if fac_sh_all is not None and S_all is not None:
            W_sol[M_L:] = torch.cholesky_solve(B_all[M_L:], fac_sh_all)
            R_rem = R_all - S_all @ W_sol[M_L:]
        B_r = _sparse_adjoint_torch(R_rem, offsets, tok_all, act_all, None, M_L, P)
        for e_i, L_e in enumerate(fac_e_all):
            s_i, ed_i = offsets[e_i], offsets[e_i + 1]
            W_sol[s_i:ed_i] = torch.cholesky_solve(B_r[s_i:ed_i], L_e)
        if fac_sh_all is not None and S_all is not None:
            Y_r = _sparse_forward_torch(W_sol, N_all, offsets, tok_all, act_all, None, M_L)
            W_sol[M_L:] = torch.cholesky_solve(S_all.T @ (R_all - Y_r), fac_sh_all)
        fin_its, fin_res = 1, 0.0
    else:
        W_sol, fin_its, fin_res = _run_pcg_torch(
            B_all,
            reg_all,
            N_all,
            offsets,
            tok_all,
            act_all,
            S_all,
            M_L,
            fac_e_all,
            fac_sh_all,
            W_init=W_prev,
            max_iters=final_iters,
            tol=tol,
        )

    rel_val = float(np.sqrt(max(best_eB, 0.0) / max(float(prob.yB_sq), 1e-24)))
    rel_chol = float(np.sqrt(max(best_eB, 0.0) / max(float(prob.yB_tot_sq), 1e-24)))
    return W_sol.to(torch.float32).cpu().numpy(), dict(
        val_gain=round(float(val_gain), 5),
        best_mult=float(best_mult),
        rel_val=round(rel_val, 4),
        rel_raw=round(rel_raw, 4),
        rel_chol=round(rel_chol, 4),
        cv_iters=int(cv_it_tot),
        final_iters=int(fin_its),
        rel_res=round(float(fin_res), 6),
    )


# =============================================================================
# 3. Closed-Form FP64 Cholesky Split-Half Ridge for Dense SwiGLU MLPs
# =============================================================================

@torch.no_grad()
def solve_dense_mlp_ridge_torch(
    H_A: np.ndarray | torch.Tensor,          # (N_A, K) activations of surviving neurons on Half-A
    R_A: np.ndarray | torch.Tensor,          # (N_A, D) deleted-neuron residual target on Half-A
    H_B: np.ndarray | torch.Tensor,          # (N_B, K) activations on Half-B
    R_B: np.ndarray | torch.Tensor,          # (N_B, D) deleted-neuron residual target on Half-B
    yB_tot_sq: float,                        # ||Y*_B||_F^2 total layer output energy on Half-B
    *,
    mult_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 0.05, 0.25, 1.0, 5.0, 25.0),
    device: Optional[Any] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact closed-form FP64 Cholesky split-half ridge for `dW_down` of a pruned dense MLP.

    Solves `min_{dW} || H_A dW - R_A ||_F^2 + diag(reg) ||dW||_F^2`, selects the best
    ridge multiplier on held-out Half-B, and refits on `A + B`. Zero SGD.
    Uses linear-interpolated median (`torch.quantile(..., 0.5, interpolation="linear")`)
    to match `np.median` on both odd and even channel counts.
    """
    if device is None and isinstance(H_A, torch.Tensor):
        dev = H_A.device
    else:
        dev = resolve_torch_device(device)

    Ha = _to_tensor(H_A, device=dev, dtype=torch.float64)
    Ra = _to_tensor(R_A, device=dev, dtype=torch.float64)
    Hb = _to_tensor(H_B, device=dev, dtype=torch.float64)
    Rb = _to_tensor(R_B, device=dev, dtype=torch.float64)

    G_A = Ha.T @ Ha
    G_A = 0.5 * (G_A + G_A.T)
    B_A = Ha.T @ Ra

    G_B = Hb.T @ Hb
    G_B = 0.5 * (G_B + G_B.T)
    B_B = Hb.T @ Rb

    diag_A = torch.diagonal(G_A).clamp_min(0.0)
    pos_A = diag_A[diag_A > 1e-12]
    med_A = float(torch.quantile(pos_A, 0.5, interpolation="linear").item()) if pos_A.numel() > 0 else 1.0
    tau_A = max(1e-6, 0.20 * med_A)

    if not mult_grid:
        raise ValueError("mult_grid must be non-empty")
    raw_eB = float((Rb * Rb).sum().item())
    best_eB = raw_eB
    best_mult = float(sorted([float(m) for m in mult_grid], reverse=True)[0])

    for mult in sorted([float(m) for m in mult_grid], reverse=True):
        reg = mult * torch.clamp(diag_A, min=tau_A) + 1e-6
        G_reg = G_A.clone()
        G_reg.diagonal().add_(reg)
        L = _safe_cholesky_fp64(G_reg)
        dW_try = torch.cholesky_solve(B_A, L)
        diff_B = Rb - Hb @ dW_try
        eB = float((diff_B * diff_B).sum().item())
        if eB < best_eB:
            best_eB = eB
            best_mult = mult

    raw_rel = float(np.sqrt(max(raw_eB, 0.0) / max(yB_tot_sq, 1e-24)))
    repaired_rel = float(np.sqrt(max(best_eB, 0.0) / max(yB_tot_sq, 1e-24)))
    val_gain = (raw_eB - best_eB) / max(raw_eB, 1e-24)

    if val_gain <= 0.0:
        return torch.zeros((Ha.shape[1], Ra.shape[1]), device=dev, dtype=torch.float32), dict(
            raw_rel=raw_rel, repaired_rel=raw_rel, val_gain=0.0, best_mult=best_mult
        )

    G_all = G_A + G_B
    B_all = B_A + B_B
    diag_all = torch.diagonal(G_all).clamp_min(0.0)
    pos_all = diag_all[diag_all > 1e-12]
    med_all = float(torch.quantile(pos_all, 0.5, interpolation="linear").item()) if pos_all.numel() > 0 else 1.0
    tau_all = max(1e-6, 0.20 * med_all)
    reg_all = best_mult * torch.clamp(diag_all, min=tau_all) + 1e-6
    G_all.diagonal().add_(reg_all)
    L_all = _safe_cholesky_fp64(G_all)
    dW_sol = torch.cholesky_solve(B_all, L_all)

    return dW_sol.to(torch.float32), dict(
        raw_rel=raw_rel,
        repaired_rel=repaired_rel,
        val_gain=val_gain,
        best_mult=best_mult,
    )


# =============================================================================
# 4. PackedBucketed1ShotTorch (3-Bucket Ragged MoE Forward on CUDA)
# =============================================================================

class PackedBucketed1ShotTorch(nn.Module):
    """PyTorch/CUDA 3-bucket ragged-width MoE forward matching `bucketed_moe_forward_np`.

    Promotes intermediate SwiGLU and down-projection arithmetic to FP64 (with autocast
    disabled) so FP16/BF16 weights do not overflow on large intermediate products, and
    derives weight dtype dynamically from registered buffers so `.half()`/`.bfloat16()`/
    `.float()` work cleanly.
    """

    def __init__(
        self,
        plans: Sequence[BucketPlan],
        g_all: np.ndarray | torch.Tensor,      # (E, C, D)
        u_all: np.ndarray | torch.Tensor,      # (E, C, D)
        down_flat: np.ndarray | torch.Tensor,  # (total_keep, D)
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[Any] = None,
        stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        dev = resolve_torch_device(device)
        g_t = _to_tensor(g_all, device=dev, dtype=dtype)
        u_t = _to_tensor(u_all, device=dev, dtype=dtype)
        d_t = _to_tensor(down_flat, device=dev, dtype=dtype)
        E, C, D = g_t.shape
        g_flat = g_t.reshape(E * C, D)
        u_flat = u_t.reshape(E * C, D)

        self.n_buckets = len(plans)
        total_keep = int(sum(int(p.counts.sum()) for p in plans))
        total_padded = int(sum(len(p.live_experts) * int(p.w_pad) for p in plans))
        self.stats: Dict[str, Any] = dict(stats) if stats is not None else dict(
            n_buckets=len(plans),
            bucket_widths=[int(p.w_pad) for p in plans],
            bucket_experts=[int(len(p.live_experts)) for p in plans],
            total_keep=total_keep,
            total_padded_slots=total_padded,
            pad_ratio=round(total_padded / max(total_keep, 1), 3),
        )

        for bi, p in enumerate(plans):
            e_alloc = len(p.live_experts) + 1
            gather = _to_tensor(p.gather_idx, device=dev, dtype=torch.long)
            G_b = g_flat.index_select(0, gather).reshape(e_alloc, p.w_pad, D)
            U_b = u_flat.index_select(0, gather).reshape(e_alloc, p.w_pad, D)
            G_b[-1].zero_()
            U_b[-1].zero_()
            GU_b = torch.cat([G_b, U_b], dim=1).contiguous()  # (e_alloc, 2*w_pad, D)

            D_b = torch.zeros((e_alloc * p.w_pad, D), device=dev, dtype=dtype)
            if len(p.dst_slots) > 0:
                src = _to_tensor(p.src_rows, device=dev, dtype=torch.long)
                dst = _to_tensor(p.dst_slots, device=dev, dtype=torch.long)
                D_b.index_copy_(0, dst, d_t.index_select(0, src))
            D_b = D_b.reshape(e_alloc, p.w_pad, D).contiguous()

            self.register_buffer(f"b{bi}_gu", GU_b)
            self.register_buffer(f"b{bi}_dn", D_b)
            self.register_buffer(f"b{bi}_remap", _to_tensor(p.remap, device=dev, dtype=torch.long))
            self.register_buffer(f"b{bi}_active", _to_tensor(p.active, device=dev, dtype=torch.bool))

    def to_state_dict(self, prefix: str = "") -> Dict[str, torch.Tensor]:
        """Serialize all packed bucket buffers under an optional key prefix."""
        return {f"{prefix}{k}": v.detach().cpu() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Compute per-route outputs `(..., K, D)` for inputs `x (..., D)` and routes `idx (..., K)`."""
        if x.device != idx.device:
            raise ValueError(f"Input device mismatch: got x={x.device}, idx={idx.device}")
        if self.n_buckets > 0:
            buf_dev = getattr(self, "b0_gu").device
            if x.device != buf_dev:
                raise ValueError(
                    f"Device mismatch: module buffers are on {buf_dev}, got x={x.device}, idx={idx.device}"
                )

        orig_idx_shape = idx.shape
        D = x.shape[-1]
        K = orig_idx_shape[-1]
        if K == 0 or x.numel() == 0:
            return torch.zeros((*orig_idx_shape, D), device=x.device, dtype=x.dtype)

        with _no_tf32(), torch.autocast(device_type=x.device.type, enabled=False):
            flat_x = x.reshape(-1, D)
            N_tok = flat_x.shape[0]
            flat_i = idx.reshape(N_tok, K).to(torch.long)
            y_out = torch.zeros((N_tok, K, D), device=x.device, dtype=torch.float64)

            for bi in range(self.n_buckets):
                gu_b: torch.Tensor = getattr(self, f"b{bi}_gu")
                dn_b: torch.Tensor = getattr(self, f"b{bi}_dn")
                remap: torch.Tensor = getattr(self, f"b{bi}_remap")
                active: torch.Tensor = getattr(self, f"b{bi}_active")
                dummy_id = gu_b.shape[0] - 1

                c_idx = remap[flat_i]  # (N_tok, K)
                mask = c_idx < dummy_id
                if not bool(mask.any().item()):
                    continue

                tok_pos, k_pos = torch.nonzero(mask, as_tuple=True)
                e_ids = c_idx[tok_pos, k_pos]
                # Promote input + weights to FP64 for exact parity with bucketed_moe_forward_np
                # and overflow-safe FP16/BF16 intermediate SwiGLU + down projection.
                xs = flat_x[tok_pos].to(torch.float64)

                order = torch.argsort(e_ids)
                se = e_ids[order]
                st_tok = tok_pos[order]
                st_k = k_pos[order]
                s_x = xs[order]

                counts = torch.bincount(se, minlength=dummy_id).cpu().tolist()
                w_pad = dn_b.shape[1]
                off = 0
                for e_local, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    ed = off + cnt
                    gu_out = F.linear(s_x[off:ed], gu_b[e_local].to(torch.float64))
                    g_v, u_v = gu_out.split(w_pad, dim=-1)
                    sig = 1.0 / (1.0 + torch.exp(-g_v.clamp(-40.0, 40.0)))
                    h_v = torch.where(active[e_local].unsqueeze(0), g_v * sig * u_v, torch.zeros_like(g_v))
                    y_e = h_v @ dn_b[e_local].to(torch.float64)
                    y_out[st_tok[off:ed], st_k[off:ed]] = y_out[st_tok[off:ed], st_k[off:ed]] + y_e
                    off = ed

            return y_out.reshape(*orig_idx_shape, D).to(x.dtype)
