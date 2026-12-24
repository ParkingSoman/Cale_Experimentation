#!/usr/bin/env python3
"""Backward Translation Microscope for the Standalone Two-Lane 3D Micro-Model.

When the standalone `T x 3` micro-model misses a reasoning case — especially a deliberately
held-out 4th concept like Epistemic Sufficiency — this Microscope compares our 3D trajectory
layer-by-layer against full `Qwen4-35B-A3B`, isolates the exact off-axis escape vector
(`actual_update - 3D_update`), pulls failure sensitivity backward via the Jacobian, and
identifies the exact missing reasoning dimension `u_4 perp Q_3` to test `3D -> 4D` unlock!
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return np.zeros_like(v) if n < eps else (v / n)


def orthonormalize_cols(cols: Sequence[np.ndarray], tol: float = 1e-9, target_k: Optional[int] = None) -> np.ndarray:
    """Deterministic QR orthonormalization of `[D]` columns -> `[D, k]`.

    If `target_k` is given and some input columns are zero (e.g. L00 pre-attention
    identical chat-template token), deterministically completes to exact rank `target_k`.
    """
    M = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)
    D = M.shape[0]
    Q, R = np.linalg.qr(M, mode="reduced")
    keep = np.abs(np.diag(R)) > tol
    Q = Q[:, keep].astype(np.float64)
    want = int(target_k) if target_k is not None else len(cols)
    if Q.shape[1] < want:
        rng = np.random.default_rng(10007 + want)
        extra = []
        while Q.shape[1] + len(extra) < want:
            v = rng.standard_normal(D)
            if Q.shape[1] > 0:
                v = v - Q @ (Q.T @ v)
            for e in extra:
                v = v - float(np.dot(e, v)) * e
            n = float(np.linalg.norm(v))
            if n > tol:
                extra.append(v / n)
        if extra:
            Q = np.concatenate([Q, np.stack(extra, axis=1)], axis=1) if Q.shape[1] > 0 else np.stack(extra, axis=1)
    return Q[:, :want].astype(np.float64)


def orthogonal_complement_project(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Removes any component of `v` already inside span(Q)."""
    v = np.asarray(v, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    return v - Q @ (Q.T @ v)


def diagnose_off_axis_escape(
    qwen_updates: np.ndarray,               # [N, L, D] actual full-model updates (e.g. m_out - mu_out or h - mu_h)
    Q_3d: Dict[int, np.ndarray],            # L -> [D, k] current 3D orthonormal frame
    item_labels: Sequence[int],             # [N] concept sign (+1 / -1) for heldout / failure prompts
    item_correct_3d: Sequence[bool],        # [N] whether standalone 3D model got item right
    candidate_reference_axes: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    # optional reference axes (e.g. {"epistemic": {L: v_epi[L]}, "question_polarity": {L: v_qpol[L]}})
    # ONLY for post-hoc interpretability reporting — discovery itself is 100% blind!
    jacobian_weights: Optional[np.ndarray] = None,  # optional [N, L, D] VJP sensitivity wrt final logit margin
) -> Dict[str, Any]:
    """Pinpoints WHERE and IN WHICH DIRECTION reasoning escaped outside `Q_3d`.

    For every layer L:
      1. Computes exact off-axis residual `e_i[L] = (I - Q_3[L] Q_3[L]^T) u_i[L]`
         (literally `actual_update - 3D_update`).
      2. Measures off-axis escape energy fraction on failed vs passed prompts.
      3. Extracts the dominant orthogonal escape direction `u_new[L] perp Q_3[L]`:
         - Primary blind SVD1 of failure residuals `{e_i[L] : failed}` (100% label-free!).
         - Optional Jacobian-weighted escape direction `sum_i (g_i[L] · e_i[L]) * e_i[L]`
           highlighting the orthogonal direction that ACTUALLY moved the final decision!
      4. Checks post-hoc cosine alignment of the blindly discovered `u_new[L]` against
         known held-out concepts (e.g. `epistemic`) to test if the Microscope automatically
         rediscovered the missing 4th dimension!
    """
    N, L, D = qwen_updates.shape
    failed_idx = [i for i, ok in enumerate(item_correct_3d) if not ok]
    passed_idx = [i for i, ok in enumerate(item_correct_3d) if ok]
    use_idx = failed_idx if len(failed_idx) >= 2 else list(range(N))

    per_layer_stats: List[Dict[str, Any]] = []
    discovered_u4_svd: Dict[int, np.ndarray] = {}
    discovered_u4_jac: Dict[int, np.ndarray] = {}

    for l in range(L):
        Q = np.asarray(Q_3d[l], dtype=np.float64)  # [D, k]
        U = np.asarray(qwen_updates[:, l, :], dtype=np.float64)  # [N, D]
        U_in = (U @ Q) @ Q.T
        E_perp = U - U_in  # [N, D] exact `actual_update - 3D_update`!

        tot_e = np.sum(U * U, axis=-1) + 1e-12
        perp_frac = np.sum(E_perp * E_perp, axis=-1) / tot_e
        in_frac = 1.0 - perp_frac

        # 1. Label-free blind SVD1 of centered orthogonal residuals on failure cases
        Ef = E_perp[use_idx]
        Ef_c = Ef - Ef.mean(axis=0, keepdims=True)
        _, svals, Vt = np.linalg.svd(Ef_c, full_matrices=False)
        u_svd = unit_vec(orthogonal_complement_project(Vt[0], Q))
        sv1_share = float((svals[0] ** 2) / max(1e-12, float(np.sum(svals ** 2)))) if len(svals) > 0 else 0.0
        discovered_u4_svd[l] = u_svd

        # 2. Jacobian-weighted escape direction (if VJP cotangents supplied!)
        if jacobian_weights is not None:
            G = np.asarray(jacobian_weights[use_idx, l, :], dtype=np.float64)  # [Nf, D]
            G_perp = G - (G @ Q) @ Q.T
            # Score each orthogonal direction by both residual variance AND Jacobian pull!
            # Signed causal impact on each prompt: w_i = <G_perp_i, E_perp_i>
            impacts = np.sum(G_perp * Ef, axis=-1)  # [Nf]
            # Top-1 left/right direction of (G_perp weighted residuals)
            M_j = Ef * np.sign(impacts)[:, None] + G_perp * (np.linalg.norm(Ef, axis=-1, keepdims=True) / (np.linalg.norm(G_perp, axis=-1, keepdims=True) + 1e-12))
            _, _, Vt_j = np.linalg.svd(M_j, full_matrices=False)
            u_jac = unit_vec(orthogonal_complement_project(Vt_j[0], Q))
        else:
            u_jac = u_svd.copy()
        discovered_u4_jac[l] = u_jac

        # Post-hoc interpretability alignment against reference axes (strictly diagnostic!)
        ref_align: Dict[str, float] = {}
        ref_align_jac: Dict[str, float] = {}
        if candidate_reference_axes:
            for rname, rmap in candidate_reference_axes.items():
                if l in rmap:
                    r_perp = unit_vec(orthogonal_complement_project(rmap[l], Q))
                    ref_align[rname] = round(abs(float(np.dot(u_svd, r_perp))), 4)
                    ref_align_jac[rname] = round(abs(float(np.dot(u_jac, r_perp))), 4)

        per_layer_stats.append({
            "layer": l,
            "mean_in_3d_frac_all": round(float(np.mean(in_frac)), 4),
            "mean_escape_frac_failed": round(float(np.mean(perp_frac[use_idx])), 4),
            "mean_escape_frac_passed": round(float(np.mean(perp_frac[passed_idx])), 4) if passed_idx else 0.0,
            "escape_sv1_explained": round(sv1_share, 4),
            "ref_abs_cos_svd": ref_align,
            "ref_abs_cos_jac": ref_align_jac,
        })

    # Find peak escape layer (highest single-axis concentration `sv1_explained` among mid/late layers)
    peak_layer = max(per_layer_stats, key=lambda r: r["escape_sv1_explained"])["layer"]
    return {
        "n_items": N,
        "n_failed_3d": len(failed_idx),
        "n_passed_3d": len(passed_idx),
        "peak_escape_layer": int(peak_layer),
        "per_layer": per_layer_stats,
        "discovered_u4_svd": discovered_u4_svd,
        "discovered_u4_jac": discovered_u4_jac,
    }


def augment_basis_3d_to_4d(
    Q_3d: Dict[int, np.ndarray],
    u4_map: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """Cleanly augments orthonormal `Q_3d[L]` (`[D, 3]`) with discovered `u4[L]` -> `Q_4d[L]` (`[D, 4]`)."""
    Q_4d: Dict[int, np.ndarray] = {}
    for L, Q in Q_3d.items():
        u4_orth = unit_vec(orthogonal_complement_project(u4_map[L], Q))
        if np.linalg.norm(u4_orth) < 1e-8:
            # Fallback to arbitrary deterministic orthogonal vector if degenerate
            rng = np.random.default_rng(4000 + int(L))
            u4_orth = unit_vec(orthogonal_complement_project(rng.standard_normal(Q.shape[0]), Q))
        Q_4d[L] = np.concatenate([Q, u4_orth[:, None]], axis=1).astype(np.float64)
    return Q_4d


def compare_trajectories(
    Z_micro: np.ndarray,    # [L+1, T, k] from standalone TwoLaneMicroModel
    Z_qwen_proj: np.ndarray,  # [L+1, T, k] projected from full Qwen4-35B `(H_l - mu_l) @ Q_l`
) -> Dict[str, Any]:
    """Layer-by-layer trajectory fidelity between our standalone 3D model and full Qwen4-35B."""
    Lp1 = min(Z_micro.shape[0], Z_qwen_proj.shape[0])
    per_layer = []
    for l in range(Lp1):
        zm = Z_micro[l, -1]
        zq = Z_qwen_proj[l, -1]
        diff = float(np.linalg.norm(zm - zq))
        ref = max(1e-9, float(np.linalg.norm(zq)))
        cos = float(np.dot(zm, zq) / (max(1e-9, float(np.linalg.norm(zm))) * ref))
        per_layer.append({
            "layer": l,
            "rel_err_last_tok": round(diff / ref, 4),
            "cos_last_tok": round(cos, 4),
            "z_micro": [round(float(x), 4) for x in zm],
            "z_qwen": [round(float(x), 4) for x in zq],
        })
    return {"per_layer": per_layer}
