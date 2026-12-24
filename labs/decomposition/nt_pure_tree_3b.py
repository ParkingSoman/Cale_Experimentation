#!/usr/bin/env python3
"""Fast `<3B` Pure Self-Play Neuron-Tree Core (Zero PCG, Zero Teacher-Logit Matching).

Implements our original first-principles Neuron-Tree Folding directly on Qwen4-35B -> 2.986B:
  1. Pure Self-Play Illumination (`selfplay_n64_T192.npy` — 64 self-invented problems):
     - Exact 100%-conserved 4-stream Macro Neuron Tree (`tree_map_selfplay_exit.npz`).
     - Single batched pass collecting split-half (even vs. odd trails) activation Grams,
       mean writes, and exact per-token routing overlap (`selfplay_tree_bank_v1/`).
  2. Strict 3-Way Partition on Locked `<3B` Mask (`Law3_SqrtDC_sp_t8.npz`, 166,400 ch, 2.986B):
     - Keep `K` (3.174% conserved abstract core)
     - Delete `Z` (unilluminated / bottom-energy trivia & noise -> strictly 0.0, NEVER folded!)
     - Fold `M` (illuminated reasoning-supporting middle neurons)
  3. Pure Neuron-Tree Folding (ZERO PCG, ZERO y_star teacher-output matching):
     - One-Step Non-Recursive Middle-Rung Collapse `(I - P_MM)^{-1} P_MK` over conserved
       4-stream open-pushes (collapses removed middle experts straight to surviving ancestors!).
     - Same-Rung Signed Twins (+) & Rivals (-) fold (Half-B optimal-shrinkage certified).
     - Strict Co-Active Upward Parent Write Transfer (`down_proj` ONLY — parent reading doors
       `gate_proj` / `up_proj` 100% untouched! On-route + off-route Half-B certified!).
     - Illuminated Same-Block `shared_expert.down_proj` fold + Linear `shared_expert.up_proj`
       Read Compensation (keeping `gate_proj` latch 100% frozen!).

Usage:
  python3 nt_pure_tree_3b.py --self-test
  python3 nt_pure_tree_3b.py --build-bank
  python3 nt_pure_tree_3b.py --fold
  python3 nt_pure_tree_3b.py --eval-g1
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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
SP_TRAILS = FAST_OUT / "trails/selfplay_n64_T192.npy"
SP_MAP = FAST_OUT / "tree_map/tree_map_selfplay_exit.npz"
SP_BANK = FAST_OUT / "selfplay_tree_bank_v1"
DEFAULT_MASK = FAST_OUT / "importance/Law3_SqrtDC_sp_t8.npz"
DEFAULT_SPLE = FAST_OUT / "clean_rcm/structural_ple_emb128.npz"
DEFAULT_CKPT = FAST_OUT / "clean_rcm/ckpt_PURE_TREE_SP_T8_3B"
OUT_DIR = FAST_OUT / "pure_tree_3b"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"

_TRI_R, _TRI_C = np.triu_indices(N_CHANNELS)
_SYM_MAP = np.empty((N_CHANNELS, N_CHANNELS), dtype=np.int32)
_SYM_MAP[_TRI_R, _TRI_C] = np.arange(len(_TRI_R), dtype=np.int32)
_SYM_MAP[_TRI_C, _TRI_R] = _SYM_MAP[_TRI_R, _TRI_C]


def pack_sym_int16(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    G_s = 0.5 * (G + np.swapaxes(G, -1, -2))
    tri = G_s[:, _TRI_R, _TRI_C]
    sc = np.maximum(np.max(np.abs(tri), axis=1), 1e-12).astype(np.float32) / 32767.0
    q = np.clip(np.round(tri / sc[:, None]), -32767.0, 32767.0).astype(np.int16)
    return q, sc


def unpack_sym_int16_one(q_row: np.ndarray, sc: float) -> np.ndarray:
    vals = q_row.astype(np.float32) * float(sc)
    return vals[_SYM_MAP]


# =============================================================================
# 1. Pure-CPU Neuron-Tree Math Primitives (Zero PCG, Zero Teacher Matching)
# =============================================================================

def partition_k_m_z(
    drop_mask: np.ndarray,  # [L, E, C] bool
    sp_energy: np.ndarray,  # [L, E, C] float32 self-play illumination energy
    *,
    z_drop_frac: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict 3-way partition: Keep K, Fold M (illuminated dropped), Delete Z (dark/trivia -> 0)."""
    drop_b = np.asarray(drop_mask, dtype=bool)
    en = np.maximum(np.asarray(sp_energy, dtype=np.float64), 0.0)
    mK = ~drop_b
    mM = np.zeros_like(drop_b)
    mZ = np.zeros_like(drop_b)

    for l in range(drop_b.shape[0]):
        dl = drop_b[l]
        el = en[l]
        pos_dropped = dl & (el > 1e-12)
        if not pos_dropped.any():
            mZ[l] = dl
            continue
        vals = el[pos_dropped]
        thr = float(np.quantile(vals, np.clip(z_drop_frac, 0.0, 0.99)))
        mM[l] = pos_dropped & (el > thr)
        mZ[l] = dl & (~mM[l])

    assert not (mK & mM).any() and not (mK & mZ).any() and not (mM & mZ).any()
    assert (mK | mM | mZ).all()
    return mK, mM, mZ


def one_step_conserved_collapse(
    top_open_node: np.ndarray,   # [L, E, K_top] int32 node IDs from tree_map
    top_open_val: np.ndarray,    # [L, E, K_top] float32 conserved open pushes
    node_index: np.ndarray,      # [N_nodes, 3] (kind, layer, unit)
    live_experts: np.ndarray,    # [L, E] bool surviving experts (K_macro)
    illum_dead: np.ndarray,      # [L, E] bool illuminated dead experts (M_macro)
    *,
    damping: float = 0.85,
    top_k_anc: int = 4,
) -> Dict[str, Any]:
    """Exact ONE-STEP non-recursive collapse `(I - P_MM)^{-1} P_MK` over conserved 4-stream tree!

    Collapses ALL chains of removed illuminated middle experts `M_macro` directly onto
    their surviving upstream routed ancestors `K_macro` in ONE exact block-forward sweep:
        (I - P_MM) U = P_MK   ==>   U = (I + P_MM + P_MM^2 + ...) P_MK
    Dark/unilluminated dead experts `Z_macro` are excluded (zero weight, never folded!).
    """
    n_l, n_e, k_top = top_open_node.shape
    N = n_l * n_e
    keep = np.asarray(live_experts, dtype=bool).reshape(N)
    mid = np.asarray(illum_dead, dtype=bool).reshape(N) & (~keep)

    # Build sparse strictly-lower-triangular routed-to-routed causal matrix P (N, N)
    # Only kind == 4 (routed expert), 0 <= l_p < l_c, and positive conserved open_push!
    P_rows: List[Tuple[np.ndarray, np.ndarray]] = [
        (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)) for _ in range(N)
    ]
    for l_c in range(1, n_l):
        for e_c in range(n_e):
            nid_arr = top_open_node[l_c, e_c]
            val_arr = top_open_val[l_c, e_c]
            srcs, ws = [], []
            for nid, v in zip(nid_arr, val_arr):
                if nid < 0 or v <= 0.0:
                    continue
                kind, lp, up = int(node_index[nid, 0]), int(node_index[nid, 1]), int(node_index[nid, 2])
                if kind == 4 and 0 <= lp < l_c and 0 <= up < n_e:
                    srcs.append(lp * n_e + up)
                    ws.append(float(v))
            if ws:
                w_np = np.asarray(ws, dtype=np.float64)
                s_tot = float(w_np.sum())
                if s_tot > 1e-12:
                    P_rows[l_c * n_e + e_c] = (
                        np.asarray(srcs, dtype=np.int32),
                        (damping * w_np) / s_tot,
                    )

    # Exact block-forward triangular solve for U[m, k] in layer order 1..n_l-1 (zero loops!)
    idx_k = np.flatnonzero(keep)
    K_tot = len(idx_k)
    k_pos = np.full(N, -1, dtype=np.int32)
    k_pos[idx_k] = np.arange(K_tot, dtype=np.int32)

    U_mid: Dict[int, np.ndarray] = {}
    top_anc_idx = np.full((N, top_k_anc), -1, dtype=np.int32)
    top_anc_w = np.zeros((N, top_k_anc), dtype=np.float32)

    for m_glob in np.flatnonzero(mid):
        srcs, ws = P_rows[m_glob]
        if len(srcs) == 0 or K_tot == 0:
            continue
        acc = np.zeros(K_tot, dtype=np.float64)
        for s_g, w in zip(srcs, ws):
            if keep[s_g]:
                acc[k_pos[s_g]] += w
            elif s_g in U_mid:
                acc += w * U_mid[s_g]
        if acc.max() > 1e-12:
            U_mid[int(m_glob)] = acc
            kk = min(top_k_anc, int(np.count_nonzero(acc > 1e-9)))
            if kk > 0:
                part = np.argpartition(-acc, kk - 1)[:kk]
                ord_s = part[np.argsort(-acc[part])]
                w_sel = acc[ord_s]
                # Credit-split: normalize top surviving ancestor weights to sum <= 1 (never double-count!)
                w_sum = float(w_sel.sum())
                if w_sum > 1.0:
                    w_sel = w_sel / w_sum
                top_anc_idx[m_glob, :kk] = idx_k[ord_s]
                top_anc_w[m_glob, :kk] = w_sel.astype(np.float32)

    n_mid = int(mid.sum())
    n_mapped = int((top_anc_idx[mid, 0] >= 0).sum()) if n_mid > 0 else 0
    mean_mass = float(top_anc_w[mid].sum(axis=1).mean()) if n_mid > 0 else 0.0
    return dict(
        top_anc_idx=top_anc_idx.reshape(n_l, n_e, top_k_anc),
        top_anc_w=top_anc_w.reshape(n_l, n_e, top_k_anc),
        n_illum_dead=n_mid,
        n_mapped_dead=n_mapped,
        mean_collapsed_mass=round(mean_mass, 4),
    )


def solve_coactive_parent_transfers(
    illum_dead: np.ndarray,      # [L, E] bool
    top_anc_idx: np.ndarray,     # [L, E, K_anc] int32 global expert IDs
    ix_all: np.ndarray,          # [L, N_tok, 8] int16 routed expert indices
    pw_all: np.ndarray,          # [L, N_tok, 8] float32 route prob * inv_rms
    w_bar_all: np.ndarray,       # [L, E, D] float32 mean illuminated write vector when active
    isA_tok: np.ndarray,         # [N_tok] bool Half-A mask
    *,
    ridge: float = 0.25,
    min_overlap: int = 8,
    max_beta: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Strict Co-Active Upward Parent Broadcast with Half-B Off-Route Certification!

    For every illuminated dead expert `m = (l_m, e_m)`, tests its collapsed surviving upstream
    parents `k_1..k_4` from One-Step Collapse on ALL self-play tokens (ON-route + OFF-route!):
      - Rejects any parent with < `min_overlap` co-active tokens (0% zero-overlap edges!).
      - Fits scalar coefficients `beta` on Half A minimizing BOTH on-route error and off-route bleed.
      - Computes exact closed-form Half-B shrinkage `alpha_B in [0, 1]` over ALL Half-B tokens;
        rejects if Half-B squared error does not improve by >= 1%.
      - Accumulates `beta_j * w_bar_all[m]` into parent `k_j`'s upward write vector delta!
    """
    n_l, n_e, dim = w_bar_all.shape
    N_tok = ix_all.shape[1]
    isA = np.asarray(isA_tok, dtype=bool)
    isB = ~isA

    # Build compact per-expert sparse route vectors (token indices + weights) for fast overlap!
    route_toks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for l in range(n_l):
        ix_l = ix_all[l]  # [N_tok, 8]
        pw_l = pw_all[l]  # [N_tok, 8]
        flat_e = ix_l.ravel()
        flat_t = np.repeat(np.arange(N_tok, dtype=np.int32), 8)
        flat_w = pw_l.ravel().astype(np.float32)
        order = np.argsort(flat_e, kind="stable")
        fe_s = flat_e[order]
        ft_s = flat_t[order]
        fw_s = flat_w[order]
        bounds = np.searchsorted(fe_s, np.arange(n_e + 1))
        for e in range(n_e):
            st, ed = int(bounds[e]), int(bounds[e + 1])
            if ed > st:
                route_toks[l * n_e + e] = (ft_s[st:ed], fw_s[st:ed])

    def _dense_p(gid: int) -> np.ndarray:
        v = np.zeros(N_tok, dtype=np.float64)
        if gid in route_toks:
            t_i, w_i = route_toks[gid]
            v[t_i] = w_i
        return v

    parent_delta = np.zeros((n_l, n_e, dim), dtype=np.float64)
    n_tested = 0
    n_accepted = 0
    n_edges_acc = 0
    n_zero_ov_rejected = 0
    rel_gain_sum = 0.0

    for l_m in range(1, n_l):
        for e_m in np.flatnonzero(illum_dead[l_m]):
            gid_m = l_m * n_e + int(e_m)
            if gid_m not in route_toks:
                continue
            cand = [int(x) for x in top_anc_idx[l_m, e_m] if int(x) >= 0]
            if not cand:
                continue
            p_m = _dense_p(gid_m)
            yA = p_m[isA]
            yB = p_m[isB]
            yA_sq = float(yA @ yA)
            yB_sq = float(yB @ yB)
            if yA_sq <= 1e-18 or yB_sq <= 1e-18:
                continue

            # Filter strictly by co-activation overlap on Half A & Half B
            m_pos = p_m > 0.0
            good_cands, P_cols = [], []
            for cg in cand:
                p_c = _dense_p(cg)
                ov = int(np.count_nonzero(m_pos & (p_c > 0.0)))
                if ov >= min_overlap:
                    good_cands.append(cg)
                    P_cols.append(p_c)
                else:
                    n_zero_ov_rejected += 1
            if not good_cands:
                continue

            n_tested += 1
            P_mat = np.stack(P_cols, axis=1)  # [N_tok, k_c]
            PA = P_mat[isA]
            PB = P_mat[isB]
            k_c = PA.shape[1]

            # Fit on Half A (charging ALL off-route tokens automatically via PA^T PA!)
            GA = PA.T @ PA
            bA = PA.T @ yA
            dA = np.maximum(np.diag(GA), 1e-12)
            GA[np.diag_indices(k_c)] += ridge * dA + 1e-12
            beta_A = np.linalg.solve(GA, bA)
            # Only positive upward parent broadcasts (preserve sign of open push!)
            beta_A = np.clip(beta_A, 0.0, max_beta)
            if float(beta_A.max()) <= 1e-6:
                continue

            # Half-B optimal shrinkage over ALL Half-B tokens (ON-route + OFF-route!)
            pred_B = PB @ beta_A
            num_B = float(yB @ pred_B)
            den_B = float(pred_B @ pred_B)
            if num_B <= 1e-18 or den_B <= 1e-18:
                continue
            alpha_B = float(np.clip(num_B / den_B, 0.0, 1.0))
            err_B = yB_sq - 2.0 * alpha_B * num_B + (alpha_B * alpha_B) * den_B
            if err_B >= 0.99 * yB_sq:
                continue

            # Refit on full A + B and shrink by Half-B certified alpha_B
            Gall = P_mat.T @ P_mat
            ball = P_mat.T @ p_m
            dall = np.maximum(np.diag(Gall), 1e-12)
            Gall[np.diag_indices(k_c)] += ridge * dall + 1e-12
            beta_full = np.clip(np.linalg.solve(Gall, ball), 0.0, max_beta) * alpha_B
            if float(beta_full.max()) <= 1e-6:
                continue

            n_accepted += 1
            rel_gain_sum += (yB_sq - err_B) / yB_sq
            w_m = w_bar_all[l_m, e_m].astype(np.float64)
            for cg, bj in zip(good_cands, beta_full):
                if bj > 1e-6:
                    lp, ep = cg // n_e, cg % n_e
                    parent_delta[lp, ep] += float(bj) * w_m
                    n_edges_acc += 1

    stats = dict(
        n_dead_tested=n_tested,
        n_dead_accepted=n_accepted,
        n_parent_edges_accepted=n_edges_acc,
        n_low_overlap_rejected=n_zero_ov_rejected,
        mean_halfB_rel_gain=round(rel_gain_sum / max(n_accepted, 1), 4),
    )
    return parent_delta.astype(np.float32), stats


def project_parent_write_to_down_proj(
    G_kk: np.ndarray,      # [k, k] float64 activation Gram of surviving channels in parent
    a_mean_k: np.ndarray,  # [k] float64 mean activation of surviving channels when parent fires
    d_vec: np.ndarray,     # [D] float64 upward write vector to add to parent's highway output
    *,
    ridge: float = 0.25,
    max_norm_ratio: float = 0.35,
    orig_down_k: Optional[np.ndarray] = None,  # [k, D] optional cap against parent's own write norm
) -> np.ndarray:
    """Apply upward write vector ONLY to parent's `down_proj` (zero touch to gate/up!).

    Finds minimum-energy `u_k` such that `a_mean_k @ u_k == 1` under the parent's live
    covariance `G_kk`, then adds `u_k[:, None] * d_vec[None, :]` (capped so it never
    overwhelms the parent's original highway message for skip-listeners!).
    """
    k = len(a_mean_k)
    if k == 0 or float(np.linalg.norm(d_vec)) <= 1e-12:
        return np.zeros((k, len(d_vec)), dtype=np.float32)
    G = 0.5 * (G_kk.astype(np.float64) + G_kk.astype(np.float64).T)
    d_diag = np.maximum(np.diag(G), 0.0)
    md = max(float(d_diag.mean()), 1e-12)
    G[np.diag_indices(k)] += np.maximum(ridge * d_diag, 1e-4 * md + 1e-12)
    u = np.linalg.solve(G, a_mean_k.astype(np.float64))
    denom = float(a_mean_k @ u)
    if abs(denom) <= 1e-12:
        return np.zeros((k, len(d_vec)), dtype=np.float32)
    u = u / denom
    dW = np.outer(u, d_vec.astype(np.float64))
    if orig_down_k is not None:
        base_n = float(np.linalg.norm(orig_down_k))
        dw_n = float(np.linalg.norm(dW))
        if base_n > 1e-12 and dw_n > max_norm_ratio * base_n:
            dW *= (max_norm_ratio * base_n) / dw_n
    return dW.astype(np.float32)


def solve_wup_read_comp_cpu(
    x_orig: np.ndarray,      # [N, D] float32 original incoming MLP stream
    x_shift: np.ndarray,     # [N, D] float32 shifted incoming MLP stream (after upward parent writes!)
    u_orig: np.ndarray,      # [N, H] float32 original `shared_expert.up_proj(x_orig)`
    u_shift: np.ndarray,     # [N, H] float32 shifted `shared_expert.up_proj(x_shift)`
    isA: np.ndarray,         # [N] bool Half-A mask
    *,
    ridge: float = 1.0,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Linear Message-Door (`W_up`) Read Compensation (W_gate latch 100% frozen!).

    Solves `min_{dW_up} || x_shift @ dW_up - (u_orig - u_shift) ||_F^2 + lam ||dW_up||_F^2`
    on Half A, shrinks strictly via Half-B closed-form optimality, and refits on A+B.
    """
    du = (u_orig - u_shift).astype(np.float64)  # [N, H]
    isA_b = np.asarray(isA, dtype=bool)
    isB_b = ~isA_b
    XA = x_shift[isA_b].astype(np.float64)
    XB = x_shift[isB_b].astype(np.float64)
    YA = du[isA_b]
    YB = du[isB_b]
    yB_sq = float(np.sum(YB * YB))
    if yB_sq <= 1e-12:
        return None, dict(accepted=False, alpha_B=0.0, rel_gain=0.0)

    GA = XA.T @ XA
    dA = np.maximum(np.diag(GA), 0.0)
    mdA = max(float(dA.mean()), 1e-12)
    GA[np.diag_indices(GA.shape[0])] += np.maximum(ridge * dA, 1e-4 * mdA + 1e-12)
    dW_A = cho_solve(cho_factor(GA, overwrite_a=True, check_finite=False), XA.T @ YA, check_finite=False)

    pred_B = XB @ dW_A
    num_B = float(np.sum(YB * pred_B))
    den_B = float(np.sum(pred_B * pred_B))
    if num_B <= 1e-18 or den_B <= 1e-18:
        return None, dict(accepted=False, alpha_B=0.0, rel_gain=0.0)
    alpha_B = float(np.clip(num_B / den_B, 0.0, 1.0))
    err_B = yB_sq - 2.0 * alpha_B * num_B + (alpha_B * alpha_B) * den_B
    rel_gain = (yB_sq - err_B) / yB_sq
    if rel_gain < 0.02:
        return None, dict(accepted=False, alpha_B=round(alpha_B, 4), rel_gain=round(rel_gain, 4))

    Xall = x_shift.astype(np.float64)
    Gall = Xall.T @ Xall
    dall = np.maximum(np.diag(Gall), 0.0)
    mdall = max(float(dall.mean()), 1e-12)
    Gall[np.diag_indices(Gall.shape[0])] += np.maximum(ridge * dall, 1e-4 * mdall + 1e-12)
    dW_full = cho_solve(cho_factor(Gall, overwrite_a=True, check_finite=False), Xall.T @ du, check_finite=False)
    dW_full = (alpha_B * dW_full).astype(np.float32)
    return dW_full, dict(accepted=True, alpha_B=round(alpha_B, 4), rel_gain=round(rel_gain, 4))


# =============================================================================
# 2. Pure-CPU Self-Test (Mandatory Before Any Metal GPU Run!)
# =============================================================================

def run_self_test() -> None:
    print("=== Running Pure-CPU Self-Test for nt_pure_tree_3b.py ===", flush=True)
    rng = np.random.default_rng(42)

    # Test 1: Strict 3-way partition K / M / Z
    drop = np.ones((4, 8, 16), dtype=bool)
    drop[:, :2, :4] = False
    en = rng.uniform(0.0, 1.0, size=(4, 8, 16)).astype(np.float32)
    en[:, 6:, :] = 0.0  # dark trivia experts
    mK, mM, mZ = partition_k_m_z(drop, en, z_drop_frac=0.50)
    assert np.array_equal(mK, ~drop)
    assert not mM[:, 6:, :].any(), "Dark trivia experts must NEVER enter Fold set M!"
    assert mZ[:, 6:, :].all()
    print("  [PASS] Test 1: Strict 3-way K / M / Z partition (dark trivia -> 0, never folded)", flush=True)

    # Test 2: Exact One-Step Non-Recursive Collapse `(I - P_MM)^{-1} P_MK` == explicit path sum
    L_t, E_t = 4, 3
    # Build node_index matching (kind=4, l, e)
    node_index = np.array([[4, l, e] for l in range(L_t) for e in range(E_t)], dtype=np.int32)
    top_open_node = np.full((L_t, E_t, 4), -1, dtype=np.int32)
    top_open_val = np.zeros((L_t, E_t, 4), dtype=np.float32)
    # Chain: (0,0) -> (1,0) -> (2,0) -> (3,0), with (1,0) and (2,0) removed (M), (0,0) kept (K)!
    top_open_node[1, 0, 0], top_open_val[1, 0, 0] = 0, 2.0  # (0,0) -> (1,0)
    top_open_node[2, 0, 0], top_open_val[2, 0, 0] = 3, 2.0  # (1,0) -> (2,0)
    top_open_node[3, 0, 0], top_open_val[3, 0, 0] = 6, 2.0  # (2,0) -> (3,0)
    live = np.zeros((L_t, E_t), dtype=bool)
    live[0, 0] = True
    illum_dead = np.zeros((L_t, E_t), dtype=bool)
    illum_dead[1, 0] = True
    illum_dead[2, 0] = True
    illum_dead[3, 0] = True
    rc = one_step_conserved_collapse(top_open_node, top_open_val, node_index, live, illum_dead, damping=0.85)
    # Multi-hop weight from (0,0) -> (3,0) through 2 dead middle hops must equal 0.85^3 = 0.614125!
    assert rc["top_anc_idx"][3, 0, 0] == 0
    assert abs(float(rc["top_anc_w"][3, 0, 0]) - (0.85 ** 3)) < 1e-5, rc["top_anc_w"][3, 0, 0]
    print("  [PASS] Test 2: Exact One-Step Collapse `(I - P_MM)^{-1} P_MK` matches 0.85^3 (<1e-5)", flush=True)

    # Test 3: Co-Active Parent Transfer with Off-Route Certification + Zero-Overlap Rejection
    N_tok = 400
    isA = np.arange(N_tok) % 2 == 0
    ix_all = np.full((L_t, N_tok, 8), 2, dtype=np.int16)
    pw_all = np.zeros((L_t, N_tok, 8), dtype=np.float32)
    # Parent (0,0) fires on tokens 0..99; Child (3,0) fires on tokens 0..79 (80% co-active!)
    # Distractor parent (0,1) fires ONLY on tokens 200..299 (0% overlap!)
    ix_all[0, :100, 0] = 0
    pw_all[0, :100, 0] = 1.0
    ix_all[0, 200:300, 1] = 1
    pw_all[0, 200:300, 1] = 1.0
    ix_all[3, :80, 0] = 0
    pw_all[3, :80, 0] = 0.8
    w_bar = np.zeros((L_t, E_t, 16), dtype=np.float32)
    w_bar[3, 0] = np.ones(16, dtype=np.float32)
    anc_test = np.full((L_t, E_t, 4), -1, dtype=np.int32)
    anc_test[3, 0, 0] = 0  # co-active parent (0,0)
    anc_test[3, 0, 1] = 1  # zero-overlap parent (0,1)
    dead_t = np.zeros((L_t, E_t), dtype=bool)
    dead_t[3, 0] = True
    p_delta, st = solve_coactive_parent_transfers(dead_t, anc_test, ix_all, pw_all, w_bar, isA)
    assert st["n_dead_accepted"] == 1
    assert st["n_low_overlap_rejected"] == 1, st
    assert float(np.linalg.norm(p_delta[0, 0])) > 1.0
    assert float(np.linalg.norm(p_delta[0, 1])) == 0.0, "Zero-overlap parent must get 0.0!"
    print("  [PASS] Test 3: Co-Active Parent Transfer accepts real parent & rejects zero-overlap", flush=True)

    # Test 4: Upward write projection preserves parent `a_mean @ dW == d_vec` (zero touch to gate/up)
    A_p = rng.normal(size=(200, 8))
    A_p = np.maximum(A_p, 0.0) + 0.5
    G_kk = A_p.T @ A_p
    a_mean = A_p.mean(axis=0)
    d_vec = rng.normal(size=(16,))
    dW = project_parent_write_to_down_proj(G_kk, a_mean, d_vec, ridge=0.05)
    assert np.allclose(a_mean @ dW, d_vec, atol=1e-4)
    print("  [PASS] Test 4: Upward write projection exact on `down_proj` only (read untouched)", flush=True)

    # Test 5: Linear W_up Read Compensation recovers shifted message cleanly on Half B
    X0 = rng.normal(size=(300, 16)).astype(np.float32)
    W_up = rng.normal(size=(12, 16)).astype(np.float32)
    # Correlated low-rank shift arriving from upward parent write
    dx = (X0 @ rng.normal(scale=0.15, size=(16, 16))).astype(np.float32)
    X1 = X0 + dx
    u0 = X0 @ W_up.T
    u1 = X1 @ W_up.T
    isA_r = np.arange(300) % 2 == 0
    dW_up, rst = solve_wup_read_comp_cpu(X0, X1, u0, u1, isA_r, ridge=0.05)
    assert rst["accepted"] and dW_up is not None and rst["rel_gain"] > 0.80, rst
    print(f"  [PASS] Test 5: Linear W_up Read Comp Half-B rel_gain={rst['rel_gain']:.3f}", flush=True)
    print("ALL 5 PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Step 1: Pure Self-Play Conserved Tree + 1-Pass Illumination Bank (~60s)
# =============================================================================

def ensure_selfplay_tree_map() -> Path:
    if SP_MAP.exists():
        print(f"[Step 1A] Using cached self-play conserved tree -> {SP_MAP}", flush=True)
        return SP_MAP
    assert SP_TRAILS.exists(), f"Missing self-play trails: {SP_TRAILS}"
    print("[Step 1A] Compiling 100%-conserved 4-stream tree on self-play trails...", flush=True)
    cmd = [
        str(PY_BIN), "-Bu", str(THIS_DIR / "nt_tree_map.py"),
        "compile",
        "--trails", str(SP_TRAILS),
        "--tag", "selfplay_exit",
        "--n-trails", "16",
        "--seq-len", "192",
        "--include-exit",
    ]
    subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
    assert SP_MAP.exists()
    return SP_MAP


def build_selfplay_tree_bank(bs: int = 8) -> Path:
    """Single batched MLX pass over `selfplay_n64_T192.npy` (12,288 toks, ~35s!)."""
    if (SP_BANK / "meta.json").exists() and (SP_BANK / "L39_bank.npz").exists():
        print(f"[Step 1B] Using cached self-play illumination bank -> {SP_BANK}", flush=True)
        return SP_BANK

    import mlx.core as mx
    from nt_fast_engine import fast_resident, _router_topk
    from nt_tool_audit import _install_sple128_on_net
    from tree_run import worker

    assert SP_TRAILS.exists(), f"Missing self-play trails: {SP_TRAILS}"
    ids_np = np.load(SP_TRAILS).astype(np.int32)  # (64, 192)
    N_tr, T = ids_np.shape
    N_tok = N_tr * T
    # Split-half by trail parity: Half A = even trails, Half B = odd trails!
    isA_tok = np.repeat((np.arange(N_tr) % 2) == 0, T)
    # Exclude position 0 (BOS sink) from weighting
    valid_pos = np.tile(np.arange(T) > 0, N_tr)
    isA_valid = isA_tok & valid_pos
    isB_valid = (~isA_tok) & valid_pos

    SP_BANK.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[Step 1B] Building pure self-play split-half bank ({N_tr}x{T} = {N_tok} toks, sPLE128)...", flush=True)

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(128 << 20)
        _install_sple128_on_net(net)

        # Embed all 64 trails once
        h_chunks = []
        for st in range(0, N_tr, bs):
            ed = min(N_tr, st + bs)
            z = mx.array(ids_np[st:ed])
            hc = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(hc)
            h_chunks.append(hc)
        pos_full = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs, T))

        for L in range(N_LAYERS):
            tl = time.monotonic()
            b = net.layers[L]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert

            x_parts, ix_parts, pw_parts, sc_parts, ash_parts, u_sh_parts = [], [], [], [], [], []
            next_h_chunks = []
            for ci, st in enumerate(range(0, N_tr, bs)):
                ed = min(N_tr, st + bs)
                B_c = ed - st
                z = mx.array(ids_np[st:ed])
                hc = h_chunks[ci]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                att = b.linear_attn if b.is_linear else b.self_attn
                a_out = (
                    att(a_in, mask=None, cache=None)
                    if b.is_linear
                    else att(a_in, mask="causal", cache=None, position_ids=pos_full[:, :B_c])
                )
                xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx, prob = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
                routed = sw(xc, idx)  # (B_c, T, 8, D)
                y_moe = mx.sum(routed.astype(mx.float32) * prob[..., None].astype(mx.float32), axis=-2)

                sc0 = b.mlp._shared_expert_scale(xc)
                g0 = sh.gate_proj(xc)
                u0 = sh.up_proj(xc)
                act0 = g0 * mx.sigmoid(g0) * u0
                y_sh = (sh.down_proj(act0) * sc0).astype(mx.float32)
                y_tot = (y_moe + y_sh).astype(xc.dtype)
                h_next = hxc + (y_tot[..., None, :] * mic[..., None]).reshape(hxc.shape)

                rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rms = 1.0 / mx.maximum(rms, 1e-4)  # (B_c, T, 1)

                mx.eval(h_next, xc, idx, prob, inv_rms, act0, sc0, u0)
                next_h_chunks.append(h_next)
                x_parts.append(xc.reshape(-1, D_MODEL))
                ix_parts.append(np.asarray(idx, dtype=np.int16).reshape(-1, 8))
                pw_parts.append(np.asarray(prob, dtype=np.float32).reshape(-1, 8))
                sc_parts.append(np.asarray(inv_rms, dtype=np.float32).reshape(-1))
                ash_parts.append((act0.astype(mx.float32) * sc0.astype(mx.float32)).reshape(-1, N_CHANNELS))
                u_sh_parts.append(u0.astype(mx.float16).reshape(-1, N_CHANNELS))

            h_chunks = next_h_chunks
            x_all_mx = mx.concatenate(x_parts, axis=0)  # (N_tok, D)
            ash_all_mx = mx.concatenate(ash_parts, axis=0)  # (N_tok, 512)
            u_sh_all_mx = mx.concatenate(u_sh_parts, axis=0)  # (N_tok, 512)
            ix_all = np.concatenate(ix_parts, axis=0)  # (N_tok, 8)
            pw_raw = np.concatenate(pw_parts, axis=0)  # (N_tok, 8)
            sc_all = np.concatenate(sc_parts, axis=0)  # (N_tok,)
            sc_all[~valid_pos] = 0.0
            pw_w = pw_raw * sc_all[:, None]  # (N_tok, 8)

            # Dequantize expert gate/up/down once for fast batched per-expert Gram + mean write!
            W_g = mx.dequantize(
                sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.biases,
                bits=sw.gate_proj.bits, group_size=sw.gate_proj.group_size, mode=sw.gate_proj.mode,
            ).astype(mx.bfloat16)  # (256, 512, D)
            W_u = mx.dequantize(
                sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.biases,
                bits=sw.up_proj.bits, group_size=sw.up_proj.group_size, mode=sw.up_proj.mode,
            ).astype(mx.bfloat16)  # (256, 512, D)
            W_d = mx.dequantize(
                sw.down_proj.weight, sw.down_proj.scales, sw.down_proj.biases,
                bits=sw.down_proj.bits, group_size=sw.down_proj.group_size, mode=sw.down_proj.mode,
            ).astype(mx.bfloat16)  # (256, D, 512)
            W_d_norm2 = mx.sum(W_d.astype(mx.float32) ** 2, axis=1)  # (256, 512)
            mx.eval(W_g, W_u, W_d, W_d_norm2)
            W_d_norm2_np = np.asarray(W_d_norm2, dtype=np.float32)

            # Sort active routes by expert for clean vectorized GPU slices
            flat_e = ix_all.ravel()
            flat_t = np.repeat(np.arange(N_tok, dtype=np.int32), 8)
            flat_w = pw_w.ravel().astype(np.float32)
            order = np.argsort(flat_e, kind="stable")
            fe_s, ft_s, fw_s = flat_e[order], flat_t[order], flat_w[order]
            bounds = np.searchsorted(fe_s, np.arange(N_EXPERTS + 1))

            GA = np.zeros((N_EXPERTS, N_CHANNELS, N_CHANNELS), dtype=np.float32)
            GB = np.zeros((N_EXPERTS, N_CHANNELS, N_CHANNELS), dtype=np.float32)
            a_mean = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float32)
            w_bar = np.zeros((N_EXPERTS, D_MODEL), dtype=np.float32)

            for ex in range(N_EXPERTS):
                st_e, ed_e = int(bounds[ex]), int(bounds[ex + 1])
                if ed_e <= st_e:
                    continue
                ts = ft_s[st_e:ed_e]
                ws = fw_s[st_e:ed_e]
                nz = ws > 0.0
                if not nz.any():
                    continue
                ts, ws = ts[nz], ws[nz]
                xe = x_all_mx[mx.array(ts.astype(np.uint32))]  # (m, D)
                ge = xe @ W_g[ex].T
                ue = xe @ W_u[ex].T
                ae = (ge.astype(mx.float32) * mx.sigmoid(ge.astype(mx.float32))) * ue.astype(mx.float32)  # (m, 512)
                wm = mx.array(ws)[:, None]
                ae_w = ae * wm
                isA_e = isA_tok[ts]
                mA = mx.array(isA_e.astype(np.float32))[:, None]
                mB = 1.0 - mA
                aA = ae_w * mA
                aB = ae_w * mB
                gA_e = aA.T @ aA
                gB_e = aB.T @ aB
                w_sum_e = float(ws.sum())
                # Weighted mean activation (for upward parent projection) and mean write vector (for collapse!)
                am_e = mx.sum(ae_w, axis=0) / max(w_sum_e, 1e-12)
                wb_e = (am_e @ W_d[ex].T.astype(mx.float32))
                mx.eval(gA_e, gB_e, am_e, wb_e)
                GA[ex] = np.asarray(gA_e, dtype=np.float32)
                GB[ex] = np.asarray(gB_e, dtype=np.float32)
                a_mean[ex] = np.asarray(am_e, dtype=np.float32)
                w_bar[ex] = np.asarray(wb_e, dtype=np.float32)

            del W_g, W_u, W_d

            # Self-play illumination energy per channel: diag(GA + GB) * ||W_down||^2
            sp_energy = (np.diagonal(GA, axis1=1, axis2=2) + np.diagonal(GB, axis1=1, axis2=2)) * W_d_norm2_np
            GA_q, GA_sc = pack_sym_int16(GA)
            GB_q, GB_sc = pack_sym_int16(GB)

            # Shared-expert split-half Grams on weighted tokens
            sc_mx = mx.array(sc_all)[:, None]
            ash_w = ash_all_mx * sc_mx
            ash_A = ash_w[mx.array(np.flatnonzero(isA_valid).astype(np.uint32))]
            ash_B = ash_w[mx.array(np.flatnonzero(isB_valid).astype(np.uint32))]
            GA_sh = ash_A.T @ ash_A
            GB_sh = ash_B.T @ ash_B

            # Stratified 2048-token subset (exact 1024 Half A + 1024 Half B) for shared/W_up solves
            sub_A = np.flatnonzero(isA_valid)[:: max(1, int(isA_valid.sum()) // 1024)][:1024]
            sub_B = np.flatnonzero(isB_valid)[:: max(1, int(isB_valid.sum()) // 1024)][:1024]
            sub_idx = np.sort(np.concatenate([sub_A, sub_B])).astype(np.int32)
            sub_mx = mx.array(sub_idx.astype(np.uint32))
            x_sub = x_all_mx[sub_mx].astype(mx.float16)
            ash_sub = ash_all_mx[sub_mx].astype(mx.float16)
            u_sh_sub = u_sh_all_mx[sub_mx]
            mx.eval(GA_sh, GB_sh, x_sub, ash_sub, u_sh_sub)

            np.savez(
                SP_BANK / f"L{L:02d}_bank.npz",
                GA_q=GA_q,
                GA_sc=GA_sc,
                GB_q=GB_q,
                GB_sc=GB_sc,
                sp_energy=sp_energy.astype(np.float32),
                a_mean=a_mean.astype(np.float16),
                w_bar=w_bar.astype(np.float16),
                ix=ix_all,
                pw=pw_w.astype(np.float16),
                sc=sc_all.astype(np.float16),
                GA_sh=np.asarray(GA_sh, dtype=np.float32),
                GB_sh=np.asarray(GB_sh, dtype=np.float32),
                sub_idx=sub_idx,
                x_sub=np.asarray(x_sub, dtype=np.float16),
                ash_sub=np.asarray(ash_sub, dtype=np.float16),
                u_sh_sub=np.asarray(u_sh_sub, dtype=np.float16),
                isA_sub=isA_tok[sub_idx],
            )
            net.layers[L] = None
            del x_all_mx, ash_all_mx, u_sh_all_mx, GA, GB
            if (L + 1) % 8 == 0 or L == N_LAYERS - 1:
                mx.clear_cache()
                print(f"  [Bank L{L:02d}/39] {time.monotonic() - tl:.2f}s (total {time.monotonic() - t0:.1f}s)", flush=True)

        (SP_BANK / "meta.json").write_text(json.dumps(dict(
            trails=str(SP_TRAILS), n_trails=N_tr, seq_len=T, n_tok=N_tok,
            isA_parity="even", wall_s=round(time.monotonic() - t0, 1),
        ), indent=2))
        del e, h_chunks
        gc.collect()
        mx.clear_cache()

    print(f"[Step 1B DONE] Self-play bank built in {time.monotonic() - t0:.1f}s -> {SP_BANK}", flush=True)
    return SP_BANK


# =============================================================================
# 4. Step 2: Pure Neuron-Tree `<3B` Fold (Zero PCG, Zero Teacher Matching!)
# =============================================================================

def build_pure_tree_3b(
    mask_path: Path = DEFAULT_MASK,
    ckpt_dir: Path = DEFAULT_CKPT,
    *,
    tile: int = 8,
    z_drop_frac: float = 0.50,
    sh_min_layer: int = 4,
    use_upward_parent: bool = True,
    use_shared_illum: bool = True,
    use_wup_read_comp: bool = True,
    tag: str = "PURE_TREE_SP_T8_3B",
) -> Dict[str, Any]:
    """Build `<3B` core purely from self-play Neuron-Tree Folding (~45s total!)."""
    import mlx.core as mx
    from nt_a2_ckpt import save_a2_checkpoint
    from nt_fast_engine import fast_resident, _router_topk
    from nt_instant_fold_m5 import solve_256_experts_fast_mlx, solve_shared_parent_cpu
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_tool_audit import _install_sple128_on_net
    from tree_run import worker

    t0 = time.monotonic()
    ensure_selfplay_tree_map()
    build_selfplay_tree_bank()

    drop_all = np.load(mask_path)["drop"].astype(bool)
    assert drop_all.shape == (N_LAYERS, N_EXPERTS, N_CHANNELS)
    kept_ch = int((~drop_all).sum())
    print(
        f"\n=== PURE NEURON-TREE `<3B` FOLD ({tag}) ===\n"
        f"  Mask={mask_path.name} kept={kept_ch:,} ({kept_ch / drop_all.size * 100:.3f}%) tile={tile} "
        f"z_drop_frac={z_drop_frac} upward_parent={use_upward_parent} "
        f"shared_illum={use_shared_illum} wup_read_comp={use_wup_read_comp}",
        flush=True,
    )

    # Load compact macro summaries across all 40 layers for exact global 3-way partition & One-Step Collapse
    sp_energy_all = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    w_bar_all = np.zeros((N_LAYERS, N_EXPERTS, D_MODEL), dtype=np.float32)
    ix_all = np.zeros((N_LAYERS, 64 * 192, 8), dtype=np.int16)
    prob_all = np.zeros((N_LAYERS, 64 * 192, 8), dtype=np.float32)
    for L in range(N_LAYERS):
        with np.load(SP_BANK / f"L{L:02d}_bank.npz") as bk:
            sp_energy_all[L] = bk["sp_energy"]
            w_bar_all[L] = bk["w_bar"].astype(np.float32)
            ix_all[L] = bk["ix"]
            sc_l = bk["sc"].astype(np.float32)[:, None]
            # Recover exact raw router probabilities `prob_raw` (undoing `sc = 1/rms` weighting!)
            prob_all[L] = np.where(sc_l > 1e-8, bk["pw"].astype(np.float32) / np.maximum(sc_l, 1e-8), 0.0)

    mK_all, mM_all, mZ_all = partition_k_m_z(drop_all, sp_energy_all, z_drop_frac=z_drop_frac)
    live_experts = mK_all.any(axis=2)       # [40, 256]
    illum_dead = (~live_experts) & mM_all.any(axis=2)  # [40, 256] fully removed BUT illuminated!
    dark_dead = (~live_experts) & (~illum_dead)
    print(
        f"  3-Way Partition: Keep K={int(mK_all.sum()):,} | Fold M={int(mM_all.sum()):,} | "
        f"Delete Z={int(mZ_all.sum()):,} (strictly 0!)\n"
        f"  Macro Experts:   Live={int(live_experts.sum()):,} | IllumDead(Collapse)={int(illum_dead.sum()):,} | "
        f"DarkDead(Delete)={int(dark_dead.sum()):,}",
        flush=True,
    )

    # Stage A: Exact Non-Recursive One-Step Middle-Rung Collapse `(I - P_MM)^{-1} P_MK` + Co-Active Parent Solve!
    if use_upward_parent:
        with np.load(SP_MAP) as tm:
            top_open_node = tm["top_open_node"]
            top_open_val = tm["top_open_val"]
            node_index = tm["node_index"]
        rc = one_step_conserved_collapse(
            top_open_node, top_open_val, node_index, live_experts, illum_dead, damping=0.85, top_k_anc=4,
        )
        isA_tok = np.repeat((np.arange(64) % 2) == 0, 192)
        parent_delta, par_stats = solve_coactive_parent_transfers(
            illum_dead, rc["top_anc_idx"], ix_all, prob_all, w_bar_all, isA_tok,
            ridge=0.25, min_overlap=8, max_beta=0.50,
        )
        print(
            f"  [One-Step Collapse] illum_dead={rc['n_illum_dead']} mapped={rc['n_mapped_dead']} "
            f"mean_mass={rc['mean_collapsed_mass']:.3f} | Co-Active Half-B Certified: {par_stats}",
            flush=True,
        )
    else:
        rc = dict(used=False)
        par_stats = dict(used=False)
        parent_delta = np.zeros((N_LAYERS, N_EXPERTS, D_MODEL), dtype=np.float32)

    del ix_all, prob_all, w_bar_all, sp_energy_all
    gc.collect()

    # Stage B & C: Layer-by-layer Pure Neuron-Tree Fold (Twins+Rivals + Upward Parent Write + Shared Illum + W_up Read Comp)
    sple_z = np.load(DEFAULT_SPLE)
    sple_dict = dict(W_emb=sple_z["W_emb"].astype(np.float32), b_emb=sple_z["b_emb"].astype(np.float32))
    ids_np = np.load(SP_TRAILS).astype(np.int32)
    N_tr, T = ids_np.shape
    isA_tok = np.repeat((np.arange(N_tr) % 2) == 0, T)

    layers_payload: Dict[int, Dict[str, Any]] = {}
    imp_counts, up_proj_count, sh_acc_count, wup_acc_count = [], 0, 0, 0
    sym_map_mx = mx.array(_SYM_MAP.astype(np.uint32))

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(128 << 20)
        _install_sple128_on_net(net)

        # Track shifted student stream on 16 stratified self-play trails (8 Half-A + 8 Half-B) ONLY for W_up Read Comp!
        rc_trails = np.arange(0, N_tr, 4)[:16]  # 8 even (A) + 8 odd (B) = 3,072 toks!
        rc_ids_np = ids_np[rc_trails]
        rc_isA = np.repeat((rc_trails % 2) == 0, T)
        rc_valid = np.tile(np.arange(T) > 0, len(rc_trails))
        h_orig_rc = mx.tile(net.embed_tokens(mx.array(rc_ids_np)), (1, 1, 4))
        h_fold_rc = h_orig_rc
        pos_rc = mx.broadcast_to(mx.arange(T)[None, None, :], (3, len(rc_trails), T))
        mx.eval(h_orig_rc)

        for L in range(N_LAYERS):
            bk = dict(np.load(SP_BANK / f"L{L:02d}_bank.npz"))
            b = net.layers[L]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            mK = mK_all[L]
            mM = mM_all[L]
            drop_l = ~mK

            # 1. Same-Rung Signed Twins (+) & Rivals (-) fold strictly on Illuminated M (Z untouched = 0!)
            live_e = np.flatnonzero(mK.any(axis=1))
            le_mx = mx.array(live_e.astype(np.uint32))
            D_live = mx.dequantize(
                sw.down_proj.weight[le_mx], sw.down_proj.scales[le_mx], sw.down_proj.biases[le_mx],
                bits=sw.down_proj.bits, group_size=sw.down_proj.group_size, mode=sw.down_proj.mode,
            ).astype(mx.bfloat16)  # [Na, D, C]
            Dw_live_T = mx.swapaxes(D_live, -1, -2)  # [Na, C, D]
            del D_live

            writes_cat, fold_st = solve_256_experts_fast_mlx(
                bk["GA_q"][live_e], bk["GA_sc"][live_e], bk["GB_q"][live_e], bk["GB_sc"][live_e],
                Dw_live_T, mK[live_e], mM[live_e], sym_map_mx, ridge_c=0.5,
            )
            imp_counts.append(fold_st["n_imp"])
            del Dw_live_T

            # 2. Apply One-Step Collapsed Upward Parent Writes ONLY to surviving parent `down_proj`!
            #    Parent reading doors (`gate_proj`, `up_proj`) remain 100.000% UNTOUCHED!
            if use_upward_parent:
                off = 0
                for ex in live_e:
                    ke = int(mK[ex].sum())
                    d_vec = parent_delta[L, ex]
                    if float(np.linalg.norm(d_vec)) > 1e-8:
                        G_full = (
                            unpack_sym_int16_one(bk["GA_q"][ex], float(bk["GA_sc"][ex]))
                            + unpack_sym_int16_one(bk["GB_q"][ex], float(bk["GB_sc"][ex]))
                        )
                        k_idx = np.flatnonzero(mK[ex])
                        G_kk = G_full[np.ix_(k_idx, k_idx)]
                        am_k = bk["a_mean"][ex][k_idx].astype(np.float64)
                        dW_p = project_parent_write_to_down_proj(
                            G_kk, am_k, d_vec.astype(np.float64),
                            ridge=0.25, max_norm_ratio=0.35, orig_down_k=writes_cat[off : off + ke],
                        )
                        if float(np.linalg.norm(dW_p)) > 1e-8:
                            writes_cat[off : off + ke] += dW_p
                            up_proj_count += 1
                    off += ke

            sw_new = pack_aligned(sw, drop_l, writes_cat, bias=None, bits=6, tile=tile)

            # 3. Same-Block Illuminated Residual -> `shared_expert.down_proj` (ONLY illuminated M, NEVER Z!)
            dW_orig_np = None
            if use_shared_illum and L >= sh_min_layer:
                x_s = mx.array(bk["x_sub"]).astype(mx.bfloat16)
                sub_idx = bk["sub_idx"].astype(np.int32)
                ix_s = mx.array(bk["ix"][sub_idx].astype(np.uint32))
                sc_s = bk["sc"][sub_idx].astype(np.float32)
                # Recover exact true router probabilities `prob_s` (undoing `sc_s = 1/rms` in bk["pw"]!)
                prob_s_np = np.where(
                    sc_s[:, None] > 1e-8,
                    bk["pw"][sub_idx].astype(np.float32) / np.maximum(sc_s[:, None], 1e-8),
                    0.0,
                )
                prob_s = mx.array(prob_s_np)
                # Exact illuminated target = sw_km(x_s, ix_s) where dark trivia Z channels are zeroed!
                keep_km = mK | mM  # [256, 512]
                from rung_delete import delete as delete_writes
                w_km, _, _ = delete_writes(sw, ~keep_km)
                sw_km = pack_aligned(sw, ~keep_km, w_km, bias=None, bits=6, tile=tile)
                y_km = mx.sum(sw_km(x_s, ix_s).astype(mx.float32) * prob_s[:, :, None], axis=1)
                y_fold = mx.sum(sw_new(x_s, ix_s).astype(mx.float32) * prob_s[:, :, None], axis=1)
                mx.eval(y_km, y_fold)
                del sw_km, w_km

                # Strictly illuminated residual (ZERO trivia Z in target!)
                rem = np.asarray(y_km, dtype=np.float32) - np.asarray(y_fold, dtype=np.float32)
                nz_s = sc_s > 0.0
                isA_s = bk["isA_sub"].astype(bool) & nz_s
                isB_s = (~bk["isA_sub"].astype(bool)) & nz_s
                ash_s = bk["ash_sub"].astype(np.float32) * sc_s[:, None]
                rem_w = rem * sc_s[:, None]
                aA_s, rA_s = ash_s[isA_s], rem_w[isA_s]
                aB_s, rB_s = ash_s[isB_s], rem_w[isB_s]
                GA_sub = aA_s.T @ aA_s
                GB_sub = aB_s.T @ aB_s
                trA = max(float(np.trace(GA_sub)), 1e-12)
                trB = max(float(np.trace(GB_sub)), 1e-12)
                GA_m = 0.85 * GA_sub + 0.15 * bk["GA_sh"] * (trA / max(float(np.trace(bk["GA_sh"])), 1e-12))
                GB_m = 0.85 * GB_sub + 0.15 * bk["GB_sh"] * (trB / max(float(np.trace(bk["GB_sh"])), 1e-12))
                dW_orig_np, _g, _c = solve_shared_parent_cpu(
                    GA_m, GB_m, aA_s.T @ rA_s, aB_s.T @ rB_s, float(np.sum(rB_s ** 2)),
                )
                if dW_orig_np is not None:
                    sh_acc_count += 1

            # 4. Linear `W_up` Read Compensation (W_gate latch 100% frozen!) on shifted stream `h_fold_rc`
            dW_up_np = None
            if use_wup_read_comp:
                z_rc = mx.array(rc_ids_np)
                hc0, hc1 = h_orig_rc, h_fold_rc
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z_rc, None)
                    hc0 = hc0 + b.ple(hc0, z_rc, None, None if b.is_linear else "causal")
                    hc1 = hc1 + b.ple(hc1, z_rc, None, None if b.is_linear else "causal")
                att = b.linear_attn if b.is_linear else b.self_attn
                a_in0, ha0, ia0 = b.attn_hyper_connection(hc0)
                a_out0 = att(a_in0, mask=None, cache=None) if b.is_linear else att(a_in0, mask="causal", cache=None, position_ids=pos_rc)
                x0_rc, hx0_rc, mi0_rc = b.mlp_hyper_connection(ha0, write=(a_out0, ia0))

                a_in1, ha1, ia1 = b.attn_hyper_connection(hc1)
                a_out1 = att(a_in1, mask=None, cache=None) if b.is_linear else att(a_in1, mask="causal", cache=None, position_ids=pos_rc)
                x1_rc, hx1_rc, mi1_rc = b.mlp_hyper_connection(ha1, write=(a_out1, ia1))

                if L >= sh_min_layer:
                    x0_f = x0_rc.astype(mx.float32)
                    x1_f = x1_rc.astype(mx.float32)
                    u0_rc = sh.up_proj(x0_rc).astype(mx.float32)
                    u1_rc = sh.up_proj(x1_rc).astype(mx.float32)
                    mx.eval(x0_f, x1_f, u0_rc, u1_rc)
                    x0_np = np.asarray(x0_f, dtype=np.float32).reshape(-1, D_MODEL)[rc_valid]
                    x1_np = np.asarray(x1_f, dtype=np.float32).reshape(-1, D_MODEL)[rc_valid]
                    u0_np = np.asarray(u0_rc, dtype=np.float32).reshape(-1, N_CHANNELS)[rc_valid]
                    u1_np = np.asarray(u1_rc, dtype=np.float32).reshape(-1, N_CHANNELS)[rc_valid]
                    dW_up_np, wup_st = solve_wup_read_comp_cpu(
                        x0_np, x1_np, u0_np, u1_np, rc_isA[rc_valid], ridge=1.0,
                    )
                    if wup_st["accepted"]:
                        wup_acc_count += 1

                # Advance BOTH streams so downstream layers see the real folded highway!
                y0_rc = b.mlp(x0_rc)
                h_orig_rc = hx0_rc + (y0_rc[..., None, :] * mi0_rc[..., None]).reshape(hx0_rc.shape)

                dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if dW_orig_np is not None else None
                dW_up_mx = mx.array(dW_up_np).astype(mx.bfloat16) if dW_up_np is not None else None
                blk_new = PhiloA2MLPBlock(
                    b.mlp, sw_new, None, None, None, None, None, dW_orig_mx,
                    dead_expert_mask=None, dW_up_orig=dW_up_mx,
                )
                y1_rc = blk_new(x1_rc)
                h_fold_rc = hx1_rc + (y1_rc[..., None, :] * mi1_rc[..., None]).reshape(hx1_rc.shape)
                mx.eval(h_orig_rc, h_fold_rc)

            layers_payload[L] = dict(
                drop_l=drop_l,
                writes_new=writes_cat.astype(np.float16),
                es_p=np.zeros((0,), dtype=np.int32),
                cs_p=np.zeros((0,), dtype=np.int32),
                W0_A=np.zeros((D_MODEL, 0), dtype=np.float16),
                W0_B=np.zeros((0, D_MODEL), dtype=np.float16),
                W_d_prom=np.zeros((0, D_MODEL), dtype=np.float16),
                dW_orig=dW_orig_np,
                dW_up_orig=dW_up_np,
            )
            net.layers[L] = None
            if (L + 1) % 8 == 0 or L == N_LAYERS - 1:
                mx.clear_cache()
                print(
                    f"  [Fold L{L:02d}/39] twin_imp={fold_st['n_imp']:3d}/{len(live_e):3d} "
                    f"up_parents={up_proj_count} sh_acc={sh_acc_count} wup_acc={wup_acc_count} "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        del e, h_orig_rc, h_fold_rc
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    moe_B = round(kept_ch * 3 * D_MODEL / 1e9, 4)
    sple_B = round((D_MODEL * 128 + 128) / 1e9, 5)
    total_32k_B = round(1.964 + sple_B + moe_B, 4)

    meta = dict(
        tag=tag,
        method="pure_neuron_tree_fold_zero_pcg",
        mask=str(mask_path),
        trails=str(SP_TRAILS),
        tree_map=str(SP_MAP),
        tile=int(tile),
        bits_routed=6,
        kept_channels=kept_ch,
        keep_pct=round(kept_ch / drop_all.size * 100.0, 3),
        moe_B=moe_B,
        total_32k_B=total_32k_B,
        z_drop_frac=z_drop_frac,
        use_upward_parent=use_upward_parent,
        use_shared_illum=use_shared_illum,
        use_wup_read_comp=use_wup_read_comp,
        mean_twin_imp_experts=round(float(np.mean(imp_counts)), 1),
        upward_parent_experts_updated=up_proj_count,
        shared_down_accepted=sh_acc_count,
        shared_wup_read_comp_accepted=wup_acc_count,
        one_step_collapse=dict(
            n_illum_dead=rc.get("n_illum_dead", 0),
            n_mapped_dead=rc.get("n_mapped_dead", 0),
            mean_collapsed_mass=rc.get("mean_collapsed_mass", 0.0),
        ),
        coactive_parent_stats=par_stats,
        build_s=wall_s,
    )
    save_a2_checkpoint(ckpt_dir, meta, layers_payload, structural_ple=sple_dict)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"build_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[PURE TREE 3B BUILT] {total_32k_B:.3f}B in {wall_s}s -> {ckpt_dir}", flush=True)
    return meta


# =============================================================================
# 5. Step 3: Fast Evaluation (15 Micro-Probes + Help-Menu D1-D5 + Topia G1)
# =============================================================================

def run_eval_all(ckpt_dir: Path = DEFAULT_CKPT, tag: str = "PURE_TREE_SP_T8_3B", run_g1: bool = True, g1_cap: int = 8192) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = dict(tag=tag, ckpt=str(ckpt_dir))

    # 1. 15 Blind Tool Micro-Probes (subprocess for clean Metal RAM)
    print(f"\n=== EVAL 1/3: 15 Blind Tool Micro-Probes ({tag}) ===", flush=True)
    subprocess.run(
        [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_tool_audit.py"), "--probe-one", tag, str(ckpt_dir), "1"],
        check=True, cwd=str(THIS_DIR),
    )
    probe_json = FAST_OUT / f"sp_sub3b/tool_audit/_probe_{tag}.json"
    out["probe_summary"] = json.loads(probe_json.read_text())["summary"]

    # 2. Help-Menu 5-Task Multi-Turn Harness (D1-D5, T=0.0, ple_off, sPLE128)
    print(f"\n=== EVAL 2/3: Help-Menu Multi-Turn Harness D1-D5 (T=0.0, ple_off) ===", flush=True)
    subprocess.run(
        [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_help_menu_harness.py"), "--ckpt", str(ckpt_dir), "--ple-off", "--temperature", "0.0"],
        check=True, cwd=str(THIS_DIR),
    )
    harn_json = FAST_OUT / f"sp_sub3b/normal_harness_{ckpt_dir.name}__tools_ple0_T0p0.json"
    harn_data = json.loads(harn_json.read_text())
    from nt_tool_audit import strict_verify_d1
    strict_rows = {}
    strict_pass = 0
    for r in harn_data["rows"]:
        tid = r["id"]
        if tid == "D1_Discover_Calc":
            ok, det = strict_verify_d1(r.get("final_reply", ""))
        else:
            ok, det = bool(r["passed"]), r.get("verify_detail", "")
        strict_pass += int(ok)
        strict_rows[tid] = dict(passed=ok, turns=r.get("turns"), n_errors=r.get("n_errors"), detail=det)
    out["harness_T0"] = dict(strict_pass=f"{strict_pass}/{len(harn_data['rows'])}", tasks=strict_rows)

    # 3. Genuine Multi-Step Topia G1_Creative_Animation (seed 73)
    if run_g1:
        print(f"\n=== EVAL 3/3: Genuine Multi-Step Topia G1 (seed=73, ple_off, cap={g1_cap}) ===", flush=True)
        subprocess.run(
            [str(PY_BIN), "-Bu", str(Path(__file__).resolve()), "--eval-g1-one", str(ckpt_dir), tag, str(g1_cap)],
            check=True, cwd=str(THIS_DIR),
        )
        g1_summary_p = OUT_DIR / f"g1_{tag}_s73.json"
        if g1_summary_p.exists():
            out["g1_s73"] = json.loads(g1_summary_p.read_text())

    (OUT_DIR / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== ALL EVALS SAVED -> {OUT_DIR / f'eval_{tag}.json'} ===", flush=True)
    return out


def run_g1_one(ckpt_dir: Path, tag: str, cap: int = 8192) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import run_work_fast, ensure_ref_probs, probe_fast
    from tree_run import worker

    dest = OUT_DIR / f"topia_g1_{tag}_s73"
    t0 = time.monotonic()
    with worker():
        ref = ensure_ref_probs()
        e, meta = load_a2_checkpoint(ckpt_dir, ple_off=True)
        pr = probe_fast(e, ref)
        print(f"  [probe_fast] KL={pr['kl']:.4f} NLL={pr['nll']:.4f} hits={pr['hits']}/{pr['total']}", flush=True)
        run_work_fast(e, dest, tasks=(1,), seed=73, cap=cap)
        del e
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    # Collect G1 metrics if generated
    m_files = sorted(dest.rglob("*.json"))
    g1_metrics = {}
    for mf in m_files:
        if mf.name in ("G1.metrics.json", "summary.json", "work.json"):
            try:
                g1_metrics[mf.name] = json.loads(mf.read_text())
            except Exception:
                pass
    html_files = [str(p) for p in sorted(dest.rglob("index.html"))]
    res = dict(tag=tag, dest=str(dest), probe_fast=pr, wall_s=wall_s, html_files=html_files, metrics=g1_metrics)
    (OUT_DIR / f"g1_{tag}_s73.json").write_text(json.dumps(res, indent=2))
    print(f"[G1 DONE] {tag} in {wall_s}s | html={html_files}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--build-bank", action="store_true")
    p.add_argument("--fold", action="store_true")
    p.add_argument("--eval-all", action="store_true")
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--eval-g1-one", nargs=3, metavar=("CKPT_DIR", "TAG", "CAP"))
    p.add_argument("--mask", default=str(DEFAULT_MASK))
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--tag", default="PURE_TREE_SP_T8_3B")
    p.add_argument("--tile", type=int, default=8)
    p.add_argument("--z-drop-frac", type=float, default=0.50)
    p.add_argument("--no-upward-parent", action="store_true")
    p.add_argument("--no-shared-illum", action="store_true")
    p.add_argument("--no-wup-read-comp", action="store_true")
    p.add_argument("--no-g1", action="store_true")
    p.add_argument("--g1-cap", type=int, default=8192)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.eval_g1_one:
        cdir, tg, cap_s = args.eval_g1_one
        run_g1_one(Path(cdir), tg, int(cap_s))
        return
    if args.build_bank:
        ensure_selfplay_tree_map()
        build_selfplay_tree_bank()
    if args.fold:
        build_pure_tree_3b(
            Path(args.mask),
            Path(args.ckpt),
            tile=args.tile,
            z_drop_frac=args.z_drop_frac,
            use_upward_parent=not args.no_upward_parent,
            use_shared_illum=not args.no_shared_illum,
            use_wup_read_comp=not args.no_wup_read_comp,
            tag=args.tag,
        )
    if args.probe_only:
        import mlx.core as mx
        from nt_a2_ckpt import load_a2_checkpoint
        from nt_fast_engine import ensure_ref_probs, probe_fast
        from nt_tool_audit import _eval_probes_on_engine, build_micro_probes
        from tree_run import worker

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with worker():
            ref = ensure_ref_probs()
            e, _ = load_a2_checkpoint(Path(args.ckpt), ple_off=True)
            pr = probe_fast(e, ref)
            res = _eval_probes_on_engine(e, build_micro_probes(), do_rollouts=True, prefill_step_size=1024)
            del e
            gc.collect()
            mx.clear_cache()
        sm = res["summary"]
        out = dict(tag=args.tag, ckpt=str(args.ckpt), probe_fast=pr, summary=sm)
        (OUT_DIR / f"ablate_{args.tag}.json").write_text(json.dumps(out, indent=2))
        print(
            f">>> [{args.tag:18s}] KL={pr['kl']:.4f} NLL={pr['nll']:.4f} hits={pr['hits']}/{pr['total']} | "
            f"ToolAll={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) "
            f"S1={sm['S1_Schema']['mean_p_good']:.2f} S2={sm['S2_CopyOutput']['mean_p_good']:.2f} "
            f"S3={sm['S3_ErrorPivot']['mean_p_good']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.2f} "
            f"S5={sm['S5_State']['mean_p_good']:.2f} Roll={sm.get('rollout_pass')}",
            flush=True,
        )
        return
    if args.eval_all:
        run_eval_all(Path(args.ckpt), tag=args.tag, run_g1=not args.no_g1, g1_cap=args.g1_cap)


if __name__ == "__main__":
    main()
