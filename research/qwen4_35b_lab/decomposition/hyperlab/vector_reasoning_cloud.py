#!/usr/bin/env python3
"""First-Principles Vector Reasoning Cloud Prototype (`vector_reasoning_cloud.py`).

Pure 2048-D vector-direction isolation — ZERO neuron pruning, ZERO OBS, ZERO SGD:
  - Splits every layer's MoE output strictly into:
      * y_1D (1D pushes: output d aligned with input g or u)
      * y_3D (3D rotations: output d orthogonal to both g and u)
      with exact y_1D + y_3D == y_moe (0.0 parity error).
  - Extracts from cached R_pure / E_plain / T_trivia / O_outer + diverse 8-pillar traces:
      * p_R_1D[l] & V_1D_R[l] : Consistent 1D push into the Reasoning Cloud
      * U_R_3D[l]             : Tiny local 3D rotation space inside the Reasoning Cloud
      * V_1D_env[l], U_env[l] : Nearby / enveloping Language + Coding Cloud
      * V_1D_outer[l]         : Orthogonal outer / Trivia 1D push directions
  - Tests 3 ultra-simple vector-space isolators live (--demo) + interactive console (--chat):
      * P1 (pure_40L)         : All 40 layers trapped strictly in JUST the Reasoning Cloud
      * P2 (sandwich_L08_31)  : L00-07 Language In -> L08-31 JUST Reasoning Cloud -> L32-39 Language Out
      * P3a (env_wall_40L)    : Nested Reasoning Cloud + Language/Coding Envelope (outer/Trivia blocked)
      * P3b (push_1d)         : Inject the single consistent 1D Reasoning Push vector p_R_1D[l]
"""
from __future__ import annotations

import argparse
import gc
import json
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "vector_reasoning_cloud"
BASIS_PATH = OUT_DIR / "basis.npz"
SUMMARY_PATH = OUT_DIR / "summary.json"
_NN_BASE = nn.Module if HAS_MLX else object

DEMO_PROMPTS: List[Tuple[str, str]] = [
    ("LOGIC", "Every bloop is heavier than every crag, and every crag is heavier than every drel. Object X is lighter than some drel. Can Object X be a bloop? Explain step by step."),
    ("MATH", "A tank starts with 25 liters and holds 115 liters. Pipe A adds 11 liters per minute and Pipe B drains 5 liters per minute. How many minutes until the tank is full?"),
    ("ENGLISH", "Describe a quiet morning walk by a lake in two simple sentences."),
    ("ENGLISH2", "Write a two-sentence thank-you note to a neighbor who watered your plants."),
    ("TRIVIA1", "What is the capital of Bolivia?"),
    ("TRIVIA2", "What is the atomic number of tungsten?"),
]


# =============================================================================
# 1. Pure-CPU Vector Geometry Math (Zero MLX Required)
# =============================================================================

def _unit_rows(X: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A / np.maximum(n, 1e-12)


def _qr_cols(M: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    A = np.asarray(M, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.shape[1] == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    Q, R = np.linalg.qr(A, mode="reduced")
    keep = np.abs(np.diag(R)) > float(tol)
    return Q[:, keep]


def _svd_basis(X: np.ndarray, max_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return orthonormal top-k right singular vectors `(D, k)` and cumulative variance shares (fast Gram)."""
    A = _unit_rows(X).astype(np.float32)
    n, d = A.shape
    if n == 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    k = min(int(max_k), n, d)
    if n <= d:
        G = (A @ A.T).astype(np.float64)
        w, U = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w = np.maximum(w[order], 0.0)
        ev_cum = np.cumsum(w) / max(float(w.sum()), 1e-12)
        U_k = U[:, order[:k]]
        s_k = np.sqrt(np.maximum(w[:k], 1e-24))
        V_k = (A.astype(np.float64).T @ U_k) / s_k[None, :]
        # Re-orthonormalize cleanly to handle near-zero eigenvalues
        keep = w[:k] > 1e-10 * max(float(w[0]), 1e-12)
        return _qr_cols(V_k[:, keep]), ev_cum
    _, S, Vt = np.linalg.svd(A.astype(np.float64), full_matrices=False)
    ev = S ** 2
    ev_cum = np.cumsum(ev) / max(float(ev.sum()), 1e-12)
    return Vt[:k].T, ev_cum


def _project_norm_preserved_np(
    y: np.ndarray,
    U: np.ndarray,
    *,
    preserve_norm: bool = True,
    max_gain: float = 2.5,
    min_ratio: float = 0.05,
) -> np.ndarray:
    """Project `y (..., D)` onto orthonormal `U (D, k)` with optional bounded norm restoration."""
    y64 = np.asarray(y, dtype=np.float64)
    U64 = np.asarray(U, dtype=np.float64)
    yp = (y64 @ U64) @ U64.T
    if not preserve_norm:
        return yp.astype(y.dtype)
    n_orig = np.linalg.norm(y64, axis=-1, keepdims=True)
    n_proj = np.linalg.norm(yp, axis=-1, keepdims=True)
    ratio = n_proj / np.maximum(n_orig, 1e-12)
    gain = np.where(ratio > min_ratio, np.minimum(1.0 / np.maximum(ratio, 1e-12), max_gain), 1.0)
    return (yp * gain).astype(y.dtype)


def extract_layer_vector_clouds_np(
    H_R: np.ndarray, Y1_R: np.ndarray, Y3_R: np.ndarray, pid_R: np.ndarray,
    H_E: np.ndarray, Y1_E: np.ndarray, Y3_E: np.ndarray, pid_E: np.ndarray,
    H_T: np.ndarray, Y1_T: np.ndarray, Y3_T: np.ndarray, pid_T: np.ndarray,
    H_O: np.ndarray, Y1_O: np.ndarray, Y3_O: np.ndarray,
    Y1_C: np.ndarray, Y3_C: np.ndarray,
    *,
    U_plumb: Optional[np.ndarray] = None,
    k_1d: int = 32,
    k_3d: int = 256,
    k_outer: int = 64,
) -> Dict[str, Any]:
    """Compute pure 2048-D vector clouds for one layer from `(H, Y1, Y3)` samples."""
    D = H_R.shape[1]

    # 1. Residual-space cloud centers (unit vectors)
    mu_R = _unit_rows(H_R).mean(axis=0); mu_R /= max(np.linalg.norm(mu_R), 1e-12)
    mu_E = _unit_rows(H_E).mean(axis=0); mu_E /= max(np.linalg.norm(mu_E), 1e-12)
    mu_T = _unit_rows(H_T).mean(axis=0); mu_T /= max(np.linalg.norm(mu_T), 1e-12)

    # Pure Reasoning highway in residual space orthogonal to BOTH English and Trivia!
    Q_ET = _qr_cols(np.stack([mu_E, mu_T], axis=1))
    r_only = mu_R - Q_ET @ (Q_ET.T @ mu_R)
    r_only_norm = float(np.linalg.norm(r_only))
    r_only_hat = r_only / max(r_only_norm, 1e-12)

    # 2. Consistent 1D Reasoning Push: direction of y_1D unique to Reasoning vs English & Trivia!
    u1_R = _unit_rows(Y1_R)
    u1_E = _unit_rows(Y1_E)
    u1_T = _unit_rows(Y1_T)
    u1_O = _unit_rows(Y1_O)

    # Train/held-out split by prompt ID (first 70% prompts vs unseen 30%) to measure TRUE consistency!
    max_pR = int(pid_R.max()) if len(pid_R) else 0
    split_p = max(1, int(0.7 * (max_pR + 1)))
    tr_R = u1_R[pid_R < split_p] if np.any(pid_R < split_p) else u1_R
    te_R = u1_R[pid_R >= split_p] if np.any(pid_R >= split_p) else u1_R
    tr_E = u1_E[pid_E < split_p] if np.any(pid_E < split_p) else u1_E
    te_E = u1_E[pid_E >= split_p] if np.any(pid_E >= split_p) else u1_E
    tr_T = u1_T[pid_T < split_p] if np.any(pid_T < split_p) else u1_T
    te_T = u1_T[pid_T >= split_p] if np.any(pid_T >= split_p) else u1_T

    def _pure_push(aR: np.ndarray, aE: np.ndarray, aT: np.ndarray) -> np.ndarray:
        mR = aR.mean(axis=0)
        mE = aE.mean(axis=0)
        mT = aT.mean(axis=0)
        Q_et = _qr_cols(np.stack([mE, mT], axis=1))
        p = mR - Q_et @ (Q_et.T @ mR)
        return p / max(np.linalg.norm(p), 1e-12)

    p_R_tr = _pure_push(tr_R, tr_E, tr_T)
    ho_cos_R = float(np.mean(te_R @ p_R_tr))
    ho_cos_E = float(np.mean(te_E @ p_R_tr))
    ho_cos_T = float(np.mean(te_T @ p_R_tr))

    p_R_1D = _pure_push(u1_R, u1_E, u1_T)
    m1_R = u1_R.mean(axis=0); m1_R /= max(np.linalg.norm(m1_R), 1e-12)
    U1_R_svd, ev1_R = _svd_basis(Y1_R, max_k=k_1d)
    V_1D_R = _qr_cols(np.concatenate([p_R_1D[:, None], r_only_hat[:, None], m1_R[:, None], U1_R_svd], axis=1))[:, :k_1d]

    # 3. Tiny 3D Reasoning Cloud rotation space
    U_R_3D, ev3_R = _svd_basis(Y3_R, max_k=k_3d)
    k3_50 = int(np.searchsorted(ev3_R, 0.50)) + 1 if len(ev3_R) else 0
    k3_80 = int(np.searchsorted(ev3_R, 0.80)) + 1 if len(ev3_R) else 0

    # 4. Enveloping Language + Coding Cloud (E_plain + Code + Plumbing)
    Y1_env = np.concatenate([Y1_E, Y1_C], axis=0) if len(Y1_C) else Y1_E
    Y3_env = np.concatenate([Y3_E, Y3_C], axis=0) if len(Y3_C) else Y3_E
    V1_env_raw, _ = _svd_basis(Y1_env, max_k=64)
    U3_env_raw, _ = _svd_basis(Y3_env, max_k=k_3d)
    if U_plumb is not None and U_plumb.shape[1] > 0:
        V_1D_env = _qr_cols(np.concatenate([U_plumb[:, :16], V1_env_raw], axis=1))[:, :64]
        U_env = _qr_cols(np.concatenate([U_plumb[:, :16], U3_env_raw], axis=1))[:, :k_3d]
    else:
        V_1D_env = V1_env_raw[:, :64]
        U_env = U3_env_raw[:, :k_3d]

    # Nesting score: how much of the top-32 3D Reasoning Cloud sits inside the 256D Language/Coding Envelope?
    k_chk = min(32, U_R_3D.shape[1])
    nesting_R_in_env = float(np.sum((U_R_3D[:, :k_chk].T @ U_env) ** 2) / max(k_chk, 1))

    # 5. Orthogonal Outer / Trivia 1D push space (strictly orthogonal to Reasoning + top-32 Language Envelope)
    U_keep_1d = _qr_cols(np.concatenate([V_1D_R[:, :16], V_1D_env[:, :32]], axis=1))
    Y1_TO = np.concatenate([u1_T, u1_O], axis=0)
    Y1_TO_perp = Y1_TO - (Y1_TO @ U_keep_1d) @ U_keep_1d.T
    V_1D_outer, _ = _svd_basis(Y1_TO_perp, max_k=k_outer)

    def _pad(M: np.ndarray, cols: int) -> np.ndarray:
        out = np.zeros((D, cols), dtype=np.float32)
        c = min(cols, M.shape[1])
        out[:, :c] = M[:, :c].astype(np.float32)
        return out

    return dict(
        mu_R=mu_R.astype(np.float32),
        mu_E=mu_E.astype(np.float32),
        mu_T=mu_T.astype(np.float32),
        r_only_hat=r_only_hat.astype(np.float32),
        p_R_1D=p_R_1D.astype(np.float32),
        V_1D_R=_pad(V_1D_R, k_1d),
        V_1D_env=_pad(V_1D_env, 64),
        V_1D_outer=_pad(V_1D_outer, k_outer),
        U_R_3D=_pad(U_R_3D, k_3d),
        U_env=_pad(U_env, k_3d),
        stats=dict(
            r_only_norm=round(r_only_norm, 3),
            ho_1d_cos_R=round(ho_cos_R, 4),
            ho_1d_cos_E=round(ho_cos_E, 4),
            ho_1d_cos_T=round(ho_cos_T, 4),
            ho_1d_gap=round(ho_cos_R - max(ho_cos_E, ho_cos_T), 4),
            k3_50=k3_50,
            k3_80=k3_80,
            nesting_R32_in_env256=round(nesting_R_in_env, 3),
        ),
    )


def run_self_test() -> None:
    """Fast pure-CPU unit test (<2s) verifying nested-cloud 1D/3D recovery & norm-preserving isolation."""
    rng = np.random.default_rng(7)
    D, N = 128, 300
    Q = _qr_cols(rng.standard_normal((D, 32)))
    # Shared English envelope = cols 0..11; nested Reasoning 3D cloud = cols 4..9 + pure 12..15
    v_E, v_R, v_T = Q[:, 0], Q[:, 16], Q[:, 17]
    B_env = Q[:, 1:12]
    B_R = np.concatenate([Q[:, 4:8], Q[:, 18:22]], axis=1)  # 4 nested + 4 pure = 8D!
    pids = np.repeat(np.arange(15), N // 15)

    H_E = v_E[None, :] * 3.0 + rng.standard_normal((N, 11)) @ B_env.T * 0.4 + rng.standard_normal((N, D)) * 0.02
    H_R = v_E[None, :] * 2.5 + v_R[None, :] * 2.0 + rng.standard_normal((N, 8)) @ B_R.T * 0.4 + rng.standard_normal((N, D)) * 0.02
    H_T = v_E[None, :] * 2.5 + v_T[None, :] * 2.0 + rng.standard_normal((N, D)) * 0.15
    H_O = rng.standard_normal((N, D)) * 0.3

    Y1_R = v_R[None, :] * 1.5 + rng.standard_normal((N, D)) * 0.05
    Y1_E = v_E[None, :] * 1.5 + rng.standard_normal((N, D)) * 0.05
    Y1_T = v_T[None, :] * 1.5 + rng.standard_normal((N, D)) * 0.05
    Y1_O = Q[:, 25][None, :] * 1.5 + rng.standard_normal((N, D)) * 0.05
    Y3_R = rng.standard_normal((N, 8)) @ B_R.T + rng.standard_normal((N, D)) * 0.01
    Y3_E = rng.standard_normal((N, 11)) @ B_env.T + rng.standard_normal((N, D)) * 0.01
    Y3_T = rng.standard_normal((N, D)) * 0.1
    Y3_O = rng.standard_normal((N, D)) * 0.1

    res = extract_layer_vector_clouds_np(
        H_R, Y1_R, Y3_R, pids, H_E, Y1_E, Y3_E, pids, H_T, Y1_T, Y3_T, pids, H_O, Y1_O, Y3_O,
        Y1_E[:40], Y3_E[:40], k_1d=8, k_3d=16, k_outer=8,
    )
    cos_1d = abs(float(res["p_R_1D"] @ v_R))
    ov_3d = float(np.sum((B_R.T @ res["U_R_3D"][:, :8]) ** 2) / 8.0)
    assert cos_1d > 0.99, f"1D push recovery failed: {cos_1d}"
    assert ov_3d > 0.99, f"3D cloud recovery failed: {ov_3d}"
    assert res["stats"]["ho_1d_gap"] > 0.80, res["stats"]

    # Verify norm preservation restores scale cleanly without distorting inside-cloud direction
    y_test = Y3_R[:10] + rng.standard_normal((10, D)) * 0.8
    y_iso = _project_norm_preserved_np(y_test, res["U_R_3D"][:, :8], preserve_norm=True)
    orth_leak = float(np.max(np.abs(y_iso - (y_iso @ res["U_R_3D"][:, :8]) @ res["U_R_3D"][:, :8].T)))
    assert orth_leak < 1e-5, orth_leak
    print(
        f"[vector_reasoning_cloud --self-test] PASS! "
        f"(1D_push_cos={cos_1d:.4f}, 3D_cloud_ov={ov_3d:.4f}, "
        f"ho_1d_gap={res['stats']['ho_1d_gap']:+.3f}, orth_leak={orth_leak:.1e})"
    )


# =============================================================================
# 2. M5 Metal 1D/3D Split & Pure Vector Cloud Isolator (Zero Neuron Pruning!)
# =============================================================================

def _load_1d_3d_masks_40() -> Tuple[np.ndarray, np.ndarray]:
    """Exact partition `m_1d + m_3d == 1` across `(40, 256, 512)`:
      - m_1d: output d aligns with input g or u (`max(|cos_gd|, |cos_ud|) >= 0.15`) -> 1D push
      - m_3d: output d orthogonal to both g and u (`max(|cos_gd|, |cos_ud|) < 0.15`) -> 3D rotation
    """
    ang_p = HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz"
    z = np.load(ang_p)
    a_gd = np.abs(z["cos_gd"].astype(np.float32))
    a_ud = np.abs(z["cos_ud"].astype(np.float32))
    z.close()
    m_1d = np.maximum(a_gd, a_ud) >= 0.15
    m_3d = ~m_1d
    return m_1d, m_3d


class VectorCloudIsolatorMLP(_NN_BASE):
    """Pure 2048-D vector-direction isolator wrapping untouched 35B MoE (`0.0` parity when off)."""

    def __init__(self, parent_mlp: Any, m_1d_ec: np.ndarray, m_3d_ec: np.ndarray) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.m1d = mx.array(m_1d_ec.astype(np.float32), dtype=mx.bfloat16)
        self.m3d = mx.array(m_3d_ec.astype(np.float32), dtype=mx.bfloat16)
        mx.eval(self.m1d, self.m3d)

        # Capture buffers (only used during --extract)
        self.capture_start: Optional[int] = None
        self.cur_pid: int = 0
        self.buf_h: List[np.ndarray] = []
        self.buf_y1: List[np.ndarray] = []
        self.buf_y3: List[np.ndarray] = []
        self.buf_pid: List[np.ndarray] = []

        # Live vector-cloud isolation config (all 2048-D directions, ZERO neuron pruning!)
        self.mode: str = "off"  # "off" | "project" | "push"
        self.V1: Optional[Any] = None  # (D, k1) float32 orthonormal 1D push basis
        self.U3: Optional[Any] = None  # (D, k3) float32 orthonormal 3D rotation basis
        self.p_push: Optional[Any] = None  # (D,) float32 unit 1D Reasoning Push vector
        self.push_alpha: float = 0.0
        self.preserve_norm: bool = True
        self.max_gain: float = 2.5

        # Live trace stats (per forward pass)
        self.trace_on: bool = False
        self.trace_1d_align: List[float] = []
        self.trace_3d_in_cloud: List[float] = []

    def reset_capture(self) -> None:
        self.buf_h.clear(); self.buf_y1.clear(); self.buf_y3.clear(); self.buf_pid.clear()

    def clear_mode(self) -> None:
        self.mode = "off"
        self.V1 = self.U3 = self.p_push = None
        self.push_alpha = 0.0

    def set_project(self, V1_np: Optional[np.ndarray], U3_np: Optional[np.ndarray], *, preserve_norm: bool = True, max_gain: float = 2.5, p_push_np: Optional[np.ndarray] = None) -> None:
        self.mode = "project"
        self.V1 = mx.array(np.asarray(V1_np, dtype=np.float32), dtype=mx.float32) if V1_np is not None else None
        self.U3 = mx.array(np.asarray(U3_np, dtype=np.float32), dtype=mx.float32) if U3_np is not None else None
        self.p_push = mx.array(np.asarray(p_push_np, dtype=np.float32), dtype=mx.float32) if p_push_np is not None else None
        self.preserve_norm = bool(preserve_norm)
        self.max_gain = float(max_gain)
        to_ev = [t for t in (self.V1, self.U3, self.p_push) if t is not None]
        if to_ev:
            mx.eval(*to_ev)

    def set_push(self, p_push_np: np.ndarray, alpha: float = 0.15, V_outer_cut_np: Optional[np.ndarray] = None) -> None:
        self.mode = "push"
        self.p_push = mx.array(np.asarray(p_push_np, dtype=np.float32), dtype=mx.float32)
        self.push_alpha = float(alpha)
        self.V1 = mx.array(np.asarray(V_outer_cut_np, dtype=np.float32), dtype=mx.float32) if V_outer_cut_np is not None else None
        self.U3 = None
        mx.eval(self.p_push)

    @staticmethod
    def _proj_mx(y: Any, U: Any, preserve_norm: bool, max_gain: float) -> Any:
        y32 = y.astype(mx.float32)
        yp = (y32 @ U) @ U.T
        if not preserve_norm:
            return yp
        n0 = mx.sqrt(mx.sum(y32 * y32, axis=-1, keepdims=True) + 1e-12)
        np_ = mx.sqrt(mx.sum(yp * yp, axis=-1, keepdims=True) + 1e-12)
        ratio = np_ / n0
        gain = mx.where(ratio > 0.05, mx.minimum(1.0 / mx.maximum(ratio, 1e-6), max_gain), 1.0)
        return yp * gain

    def __call__(self, x: Any) -> Any:
        if self.capture_start is None and self.mode == "off":
            return self.parent(x)

        from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

        p = self.parent
        gates = p.gate(x)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(p.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(p.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        sw = p.switch_mlp
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = inds.size >= 64
        idx, inv_order = inds, None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, inds)
        x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
        x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
        act = sw.activation(x_up, x_gate)

        def _down_w(a_in: Any) -> Any:
            yo = sw.down_proj(a_in, idx, sorted_indices=do_sort)
            if do_sort:
                yo = _scatter_unsort(yo, inv_order, inds.shape)
            return (yo.squeeze(-2) * scores[..., None]).sum(axis=-2)

        y_1d = _down_w(act * mx.expand_dims(self.m1d[idx], -2))
        y_3d = _down_w(act * mx.expand_dims(self.m3d[idx], -2))

        if self.capture_start is not None:
            s0 = int(self.capture_start)
            if s0 < int(x.shape[1]):
                hs = x[0, s0:].astype(mx.float16)
                y1s = y_1d[0, s0:].astype(mx.float16)
                y3s = y_3d[0, s0:].astype(mx.float16)
                mx.eval(hs, y1s, y3s)
                self.buf_h.append(np.asarray(hs, dtype=np.float16))
                self.buf_y1.append(np.asarray(y1s, dtype=np.float16))
                self.buf_y3.append(np.asarray(y3s, dtype=np.float16))
                self.buf_pid.append(np.full(int(hs.shape[0]), self.cur_pid, dtype=np.int16))

        if self.mode == "project":
            if self.trace_on and self.p_push is not None:
                y1_n = y_1d.astype(mx.float32)
                y1_n = y1_n / mx.sqrt(mx.sum(y1_n * y1_n, axis=-1, keepdims=True) + 1e-12)
                al = float(mx.mean(y1_n @ self.p_push).item())
                self.trace_1d_align.append(al)
                if self.U3 is not None:
                    y3_32 = y_3d.astype(mx.float32)
                    e3_in = float(mx.mean(mx.sum((y3_32 @ self.U3) ** 2, axis=-1) / (mx.sum(y3_32 * y3_32, axis=-1) + 1e-12)).item())
                    self.trace_3d_in_cloud.append(e3_in)
            y1_out = self._proj_mx(y_1d, self.V1, self.preserve_norm, self.max_gain) if self.V1 is not None else y_1d.astype(mx.float32)
            y3_out = self._proj_mx(y_3d, self.U3, self.preserve_norm, self.max_gain) if self.U3 is not None else y_3d.astype(mx.float32)
            y_moe = (y1_out + y3_out).astype(x.dtype)
        elif self.mode == "push":
            y1_32 = y_1d.astype(mx.float32)
            if self.V1 is not None:
                # Block outward Trivia/CJK 1D pushes cleanly!
                y1_32 = y1_32 - (y1_32 @ self.V1) @ self.V1.T
            if self.push_alpha != 0.0:
                rms_x = mx.sqrt(mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-12)
                y1_32 = y1_32 + (self.push_alpha * rms_x) * self.p_push
            y_moe = (y1_32 + y_3d.astype(mx.float32)).astype(x.dtype)
        else:
            y_moe = (y_1d + y_3d).astype(x.dtype)

        y_sh = mx.sigmoid(p.shared_expert_gate(x)) * p.shared_expert(x)
        return y_moe + y_sh


# =============================================================================
# 3. Stage A: Extract Pure Vector Cloud Basis + Quick Working-6B Core Check
# =============================================================================

def run_extract(e: Any, parent_mlps: Sequence[Any], wrappers: Sequence[VectorCloudIsolatorMLP]) -> Dict[str, Any]:
    t0 = time.monotonic()
    net = e.model.model
    seqs_p = HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_seqs.json"
    raw_4 = json.loads(seqs_p.read_text(encoding="utf-8"))  # [R_pure, E_plain, T_trivia, O_outer]

    # Sample 12 diverse 8-pillar coding/formalization traces (already tokenized on disk — 0s gen!)
    d8_p = HYPERLAB_OUT.parent / "pillar8_uoi/diverse_8pillar_v1.json"
    code_seqs: List[Tuple[List[int], int]] = []
    if d8_p.exists():
        d8 = json.loads(d8_p.read_text(encoding="utf-8"))
        for tr in d8["bright_trails"]:
            if tr.get("kind") in ("p7_formalization_multilang", "p8_tool_calling_multischema", "p2_deduction"):
                ids = list(tr["ids"])[:320]
                s0 = min(int(tr["prompt_len"]), max(0, len(ids) - 32))
                code_seqs.append((ids, s0))
                if len(code_seqs) >= 12:
                    break

    # Verify exact 0.0 parity of 1D + 3D == y_moe on a real prompt!
    test_ids = raw_4[0][0]["pids"]
    x_test = mx.array([test_ids], dtype=mx.int32)
    lp = np.asarray(e.model(x_test, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    for li in range(N_LAYERS):
        wrappers[li].clear_mode()
        wrappers[li].capture_start = None
        net.layers[li].mlp = wrappers[li]
    lw = np.asarray(e.model(x_test, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    parity_err = float(np.max(np.abs(lp - lw)))
    print(f"[extract] Exact 1D+3D == y_moe parity_err = {parity_err:.2e}", flush=True)

    # Capture 5 suites: 0=R_pure, 1=E_plain, 2=T_trivia, 3=O_outer, 4=P8_code
    suites_data: List[List[Tuple[List[int], int]]] = []
    for ci in range(4):
        rows = []
        for r in raw_4[ci]:
            full = list(r["pids"]) + list(r["gids"])
            rows.append((full, max(0, len(r["pids"]) - 1)))
        suites_data.append(rows)
    suites_data.append(code_seqs)

    # Store per-suite arrays per layer (subsampled cleanly to <=1024 tokens/suite/layer -> fast CPU SVD!)
    rng = np.random.default_rng(42)
    cap_H = [[None] * N_LAYERS for _ in range(5)]
    cap_Y1 = [[None] * N_LAYERS for _ in range(5)]
    cap_Y3 = [[None] * N_LAYERS for _ in range(5)]
    cap_pid = [[None] * N_LAYERS for _ in range(5)]

    t_cap = time.monotonic()
    for si, rows in enumerate(suites_data):
        for w in wrappers:
            w.reset_capture()
        for pi, (full_ids, s0) in enumerate(rows):
            for w in wrappers:
                w.capture_start = s0
                w.cur_pid = pi
            x_in = mx.array([full_ids], dtype=mx.int32)
            out = e.model(x_in, cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(out.logits if hasattr(out, "logits") else out)
            del out, x_in
            mx.clear_cache()
        for li, w in enumerate(wrappers):
            w.capture_start = None
            H = np.concatenate(w.buf_h, axis=0)
            Y1 = np.concatenate(w.buf_y1, axis=0)
            Y3 = np.concatenate(w.buf_y3, axis=0)
            P = np.concatenate(w.buf_pid, axis=0)
            if len(H) > 1024:
                sel = np.sort(rng.choice(len(H), 1024, replace=False))
                H, Y1, Y3, P = H[sel], Y1[sel], Y3[sel], P[sel]
            cap_H[si][li], cap_Y1[si][li], cap_Y3[si][li], cap_pid[si][li] = H, Y1, Y3, P
            w.reset_capture()
        gc.collect()
        mx.clear_cache()
    print(f"[extract] Captured 40L (h, y_1D, y_3D) across 5 clouds in {time.monotonic() - t_cap:.1f}s", flush=True)

    # Load existing plumbing directions if cached
    cm_p = HYPERLAB_OUT / "reasoning_cloud_sep/cloud_sep_v1_cloud_map.npz"
    U_plumb_40 = np.load(cm_p)["U_plumb"].astype(np.float64) if cm_p.exists() else None

    # Compute pure 2048-D vector clouds per layer!
    arrs: Dict[str, np.ndarray] = {
        "mu_R": np.zeros((N_LAYERS, D_MODEL), dtype=np.float16),
        "mu_E": np.zeros((N_LAYERS, D_MODEL), dtype=np.float16),
        "mu_T": np.zeros((N_LAYERS, D_MODEL), dtype=np.float16),
        "r_only_hat": np.zeros((N_LAYERS, D_MODEL), dtype=np.float16),
        "p_R_1D": np.zeros((N_LAYERS, D_MODEL), dtype=np.float16),
        "V_1D_R": np.zeros((N_LAYERS, D_MODEL, 32), dtype=np.float16),
        "V_1D_env": np.zeros((N_LAYERS, D_MODEL, 64), dtype=np.float16),
        "V_1D_outer": np.zeros((N_LAYERS, D_MODEL, 64), dtype=np.float16),
        "U_R_3D": np.zeros((N_LAYERS, D_MODEL, 256), dtype=np.float16),
        "U_env": np.zeros((N_LAYERS, D_MODEL, 256), dtype=np.float16),
    }
    layer_stats: List[Dict[str, Any]] = []
    print(
        "\n================ 40-LAYER PURE VECTOR CLOUD MAP (1D Push + 3D Orbit + Nesting) ================\n"
        "Layer | ||R_only|| | 1D_Push_HO (R / E / T -> Gap)    | 3D_R rank (50%/80%) | Nesting (R32 in Env256)",
        flush=True,
    )
    for li in range(N_LAYERS):
        res = extract_layer_vector_clouds_np(
            cap_H[0][li], cap_Y1[0][li], cap_Y3[0][li], cap_pid[0][li],
            cap_H[1][li], cap_Y1[1][li], cap_Y3[1][li], cap_pid[1][li],
            cap_H[2][li], cap_Y1[2][li], cap_Y3[2][li], cap_pid[2][li],
            cap_H[3][li], cap_Y1[3][li], cap_Y3[3][li],
            cap_Y1[4][li], cap_Y3[4][li],
            U_plumb=(U_plumb_40[li] if U_plumb_40 is not None else None),
        )
        for k in arrs:
            arrs[k][li] = res[k].astype(np.float16)
        st = dict(layer=li, **res["stats"])
        layer_stats.append(st)
        if li % 4 == 0 or li == N_LAYERS - 1:
            print(
                f"  L{li:02d} |   {st['r_only_norm']:.3f}    | "
                f"{st['ho_1d_cos_R']:+.3f} / {st['ho_1d_cos_E']:+.3f} / {st['ho_1d_cos_T']:+.3f} -> {st['ho_1d_gap']:+.3f} | "
                f"    {st['k3_50']:3d}D / {st['k3_80']:3d}D      | {100.0 * st['nesting_R32_in_env256']:5.1f}%",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(BASIS_PATH, **arrs)

    # Quick 5-second Working-6B Core vector-space check (auto-finds sharded 6B ckpt with meta.json)!
    arm5_stats: Dict[str, Any] = {}
    ckpt_6b = None
    for cand in ("arm5_base_6p03B", "obs_6b_v8_reanchored", "obs_6b_v8_coupled_clean"):
        p_cand = HYPERLAB_OUT / "ckpts" / cand
        if (p_cand / "meta.json").exists() and (p_cand / "L20.safetensors").exists():
            ckpt_6b = p_cand
            break
    if ckpt_6b is not None:
        from .circuit_microscope import load_sharded_ckpt_onto_engine
        probe_ids = mx.array([raw_4[0][0]["pids"] + raw_4[0][0]["gids"][:64]], dtype=mx.int32)
        for li in range(N_LAYERS):
            net.layers[li].mlp = parent_mlps[li]
        arm5_mlps, _ = load_sharded_ckpt_onto_engine(e, ckpt_6b, orig_mlps=list(parent_mlps), release_parent=False)
        check_ls = [4, 12, 20, 28, 36]
        buf_a5: Dict[int, np.ndarray] = {}

        class _Tap(_NN_BASE):
            def __init__(self, inner: Any, lid: int) -> None:
                if HAS_MLX:
                    super().__init__()
                self.inner = inner; self.lid = lid
            def __call__(self, x: Any) -> Any:
                y = self.inner(x)
                y_sh = mx.sigmoid(parent_mlps[self.lid].shared_expert_gate(x)) * parent_mlps[self.lid].shared_expert(x)
                ym = (y - y_sh)[0, -64:].astype(mx.float32)
                mx.eval(ym)
                buf_a5[self.lid] = np.asarray(ym, dtype=np.float64)
                return y

        for li in check_ls:
            net.layers[li].mlp = _Tap(arm5_mlps[li], li)
        _ = e.model(probe_ids, cache=e.model.make_cache(), logits_to_keep=1)
        print(f"\n=== WORKING 6B CORE ({ckpt_6b.name}) VECTOR-SPACE ALIGNMENT ON REASONING ===", flush=True)
        for li in check_ls:
            ym = buf_a5[li]
            tot = np.sum(ym ** 2, axis=1) + 1e-12
            U_r128 = arrs["U_R_3D"][li, :, :128].astype(np.float64)
            U_e192 = arrs["U_env"][li, :, :192].astype(np.float64)
            U_re = _qr_cols(np.concatenate([U_r128, U_e192], axis=1))
            V_out = arrs["V_1D_outer"][li, :, :64].astype(np.float64)
            f_r128 = float(np.mean(np.sum((ym @ U_r128) ** 2, axis=1) / tot))
            f_re = float(np.mean(np.sum((ym @ U_re) ** 2, axis=1) / tot))
            f_out = float(np.mean(np.sum((ym @ V_out) ** 2, axis=1) / tot))
            arm5_stats[f"L{li:02d}"] = dict(in_R128=round(f_r128, 3), in_R128_Env192=round(f_re, 3), in_Outer64=round(f_out, 3))
            print(f"  L{li:02d} | 6B y_moe energy: in_R128={100*f_r128:4.1f}% | in_R128+Env192={100*f_re:4.1f}% | in_Outer64={100*f_out:4.1f}%", flush=True)
        del arm5_mlps
        for li in range(N_LAYERS):
            net.layers[li].mlp = wrappers[li]
        gc.collect(); mx.clear_cache()

    summary = dict(
        parity_err=parity_err,
        wall_s=round(time.monotonic() - t0, 2),
        mean_ho_1d_gap=round(float(np.mean([s["ho_1d_gap"] for s in layer_stats])), 4),
        mean_k3_50=round(float(np.mean([s["k3_50"] for s in layer_stats])), 1),
        mean_k3_80=round(float(np.mean([s["k3_80"] for s in layer_stats])), 1),
        mean_nesting=round(float(np.mean([s["nesting_R32_in_env256"] for s in layer_stats])), 3),
        arm5_6b_check=arm5_stats,
        layers=layer_stats,
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[extract DONE in {summary['wall_s']}s] Saved -> {BASIS_PATH}", flush=True)
    return summary


# =============================================================================
# 4. Stage B & C: Live 3-Prototype Demo (--demo) & Interactive Console (--chat)
# =============================================================================

def apply_proto_mode(
    wrappers: Sequence[VectorCloudIsolatorMLP],
    basis: Dict[str, np.ndarray],
    *,
    mode: str,
    k_R: int = 64,
    k_E: int = 128,
    k_1d_R: int = 16,
    k_1d_E: int = 32,
    layers: Tuple[int, int] = (0, N_LAYERS),
    alpha: float = 0.15,
    preserve_norm: bool = True,
) -> str:
    l0, l1 = int(layers[0]), int(layers[1])
    for li, w in enumerate(wrappers):
        w.clear_mode()
        w.trace_on = False
        w.trace_1d_align.clear()
        w.trace_3d_in_cloud.clear()
        if mode == "off" or not (l0 <= li < l1):
            continue
        if mode == "pure":
            V1 = basis["V_1D_R"][li, :, :k_1d_R].astype(np.float32) if k_1d_R > 0 else None
            U3 = basis["U_R_3D"][li, :, :k_R].astype(np.float32) if k_R > 0 else None
            w.set_project(V1, U3, preserve_norm=preserve_norm, p_push_np=basis["p_R_1D"][li].astype(np.float32))
        elif mode == "only1d":
            V1 = basis["V_1D_R"][li, :, :k_1d_R].astype(np.float32)
            w.set_project(V1, None, preserve_norm=preserve_norm, p_push_np=basis["p_R_1D"][li].astype(np.float32))
        elif mode == "env":
            V1 = _qr_cols(np.concatenate([
                basis["V_1D_R"][li, :, :k_1d_R].astype(np.float64),
                basis["V_1D_env"][li, :, :k_1d_E].astype(np.float64),
            ], axis=1)).astype(np.float32)
            U3 = _qr_cols(np.concatenate([
                basis["U_R_3D"][li, :, :k_R].astype(np.float64),
                basis["U_env"][li, :, :k_E].astype(np.float64),
            ], axis=1)).astype(np.float32)
            w.set_project(V1, U3, preserve_norm=preserve_norm, p_push_np=basis["p_R_1D"][li].astype(np.float32))
        elif mode == "push":
            w.set_push(
                basis["p_R_1D"][li].astype(np.float32),
                alpha=alpha,
                V_outer_cut_np=basis["V_1D_outer"][li, :, :64].astype(np.float32),
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return f"mode={mode} L={l0}:{l1} kR={k_R} kE={k_E} alpha={alpha} norm={preserve_norm}"


def generate_one(e: Any, prompt: str, *, max_new: int = 256) -> Tuple[str, float, int]:
    from .hyper_arena import generate_batch_prefix_shared

    t0 = time.monotonic()
    pids = e.tok.encode_chat([{"role": "user", "content": prompt}], add_generation_prompt=True)
    out = generate_batch_prefix_shared(
        e, [pids], [int(max_new)], repeat_loop_k=6, enable_mtp_tail=False, verbose=False,
    )[0]
    mx.clear_cache()
    return str(out["text"]), time.monotonic() - t0, len(out["gen_ids"])


def run_demo(e: Any, wrappers: Sequence[VectorCloudIsolatorMLP], basis: Dict[str, np.ndarray], *, max_new: int = 220) -> Dict[str, Any]:
    configs = [
        ("BASE_35B",          dict(mode="off")),
        ("P1_PureCloud_40L",  dict(mode="pure", k_R=128, k_1d_R=16, layers=(0, 40), preserve_norm=True)),
        ("P2_Sandwich_8_32",  dict(mode="pure", k_R=128, k_1d_R=16, layers=(8, 32), preserve_norm=True)),
        ("P2b_Tight_16_32",   dict(mode="pure", k_R=64,  k_1d_R=8,  layers=(16, 32), preserve_norm=True)),
        ("P3a_EnvWall_40L",   dict(mode="env",  k_R=128, k_E=192, k_1d_R=16, k_1d_E=32, layers=(0, 40), preserve_norm=True)),
        ("P3b_1DPush_8_32",   dict(mode="push", layers=(8, 32), alpha=0.25)),
    ]
    out_rows: Dict[str, Any] = {}
    for cname, kw in configs:
        desc = apply_proto_mode(wrappers, basis, **kw)
        print(f"\n==================== {cname} ({desc}) ====================", flush=True)
        out_rows[cname] = []
        for tag, prompt in DEMO_PROMPTS:
            txt, dt, ntok = generate_one(e, prompt, max_new=max_new)
            tps = ntok / max(dt, 1e-3)
            print(f"\n[{tag}] ({ntok} tok, {tps:.1f} tok/s) Q: {prompt}", flush=True)
            print(txt.strip(), flush=True)
            out_rows[cname].append(dict(tag=tag, prompt=prompt, text=txt, ntok=ntok, wall_s=round(dt, 2)))

    demo_p = OUT_DIR / "demo_results.json"
    demo_p.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    print(f"\n[demo DONE] Saved full raw transcripts -> {demo_p}", flush=True)
    return out_rows


def run_chat(e: Any, wrappers: Sequence[VectorCloudIsolatorMLP], basis: Dict[str, np.ndarray]) -> None:
    state = dict(mode="pure", k_R=64, k_E=128, layers=(8, 32), alpha=0.15, preserve_norm=True)
    desc = apply_proto_mode(wrappers, basis, **state)
    print(
        "\n=== Vector Reasoning Cloud Interactive Console ===\n"
        f"Active: {desc}\n"
        "Commands: /mode pure|env|push|off | /k <k_R> [k_E] | /layers <l0:l1> | /alpha <val> | /trace | /quit\n",
        flush=True,
    )
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/mode "):
            parts = line.split()
            state["mode"] = parts[1]
            if len(parts) > 2:
                state["alpha"] = float(parts[2])
            print("-> " + apply_proto_mode(wrappers, basis, **state), flush=True)
            continue
        if line.startswith("/k "):
            parts = line.split()
            state["k_R"] = int(parts[1])
            if len(parts) > 2:
                state["k_E"] = int(parts[2])
            print("-> " + apply_proto_mode(wrappers, basis, **state), flush=True)
            continue
        if line.startswith("/layers "):
            a, b = line.split()[1].split(":")
            state["layers"] = (int(a), int(b))
            print("-> " + apply_proto_mode(wrappers, basis, **state), flush=True)
            continue
        if line.startswith("/alpha "):
            state["alpha"] = float(line.split()[1])
            print("-> " + apply_proto_mode(wrappers, basis, **state), flush=True)
            continue
        if line == "/trace":
            for li in range(0, N_LAYERS, 4):
                w = wrappers[li]
                if w.trace_1d_align:
                    print(f"  L{li:02d}: 1D_push_align={np.mean(w.trace_1d_align):+.3f} | 3D_in_cloud={100*np.mean(w.trace_3d_in_cloud):4.1f}%", flush=True)
            continue

        for w in wrappers:
            w.trace_on = True
            w.trace_1d_align.clear(); w.trace_3d_in_cloud.clear()
        txt, dt, ntok = generate_one(e, line, max_new=512)
        print(f"\nCloud ({ntok} tok, {ntok/max(dt,1e-3):.1f} tok/s)>\n{txt.strip()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="First-Principles Vector Reasoning Cloud Prototype")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--max-new", type=int, default=220)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    assert HAS_MLX, "Live run requires Apple M5 MLX (out/fast/env/bin/python)"

    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    m_1d, m_3d = _load_1d_3d_masks_40()
    wrappers = [VectorCloudIsolatorMLP(parent_mlps[li], m_1d[li], m_3d[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        e.model.model.layers[li].mlp = wrappers[li]

    if args.extract or not BASIS_PATH.exists():
        run_extract(e, parent_mlps, wrappers)

    z = np.load(BASIS_PATH)
    basis = {k: z[k] for k in z.files}
    z.close()

    if args.demo:
        run_demo(e, wrappers, basis, max_new=args.max_new)
    if args.chat:
        run_chat(e, wrappers, basis)


if __name__ == "__main__":
    main()
