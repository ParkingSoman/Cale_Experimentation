#!/usr/bin/env python3
"""Goal 1 Super-Parity (Angular Displacement & Late-P1 Control) + Goal 2 Compression X-Rays (`angular_parity_and_bridge_lab.py`).

Implements the exact 3-step first-principles roadmap (zero SGD, zero OBS, zero edits to core solvers, PLE=ON):

  Part 1 — Exact Per-Expert Angular Residual Displacement (`S_ang`, all 40 layers, Half-A Vault ONLY):
      S_ang(l, e) = sum_t (w_e(t) * inv_rms(t))^2 * || P_{h_t}^perp y_e(t) ||^2
    Removes the 18x raw layer-scale distortion AND discounts radial updates suppressed by RMSNorm!

  Part 2 — Goal 2 "OH SHIT!" Zero-Loss Compression X-Rays on `L03, L11, L19, L25` (Strict Document Split: Fit Half-A -> Eval Held-Out Half-B):
    2A. Collective Deleted-Output Bridge (`m_l(x) = sum_{e in deleted} w_e(x) y_e(x)`):
        Closed-form reduced-rank ridge regression predicting `m_l(x)` at early budgets `K in {136, 76, 32}`
        (`14.95B`, `9.85B`, `6.1B`!) from:
          (i)   Current residual stream `x` (`B_l A_l x`, ranks 64, 128, 256, full)
          (ii)  Existing `shared_expert` activation `act0` (ZERO extra params — folds into `shared_expert.down_proj`!)
          (iii) Previous layer MoE output `y_moe_{l-1}` (cross-layer depth redundancy!)
          (iv)  Combined `[x, act0]` and `[x, act0, y_moe_{l-1}]`!
    2B. Weight-Weighted Per-Expert Conditional Functional Rank (Astra Experiment #2):
        Optimal input-weighted SVD of `[W_gate; W_up] @ X_A^T` and `W_down @ Z_A^T` per expert,
        measuring exact held-out nonlinear SwiGLU output error `rel_B` at `r in {64, 128, 224, 256}`
        (`4.9B`, `7.11B`, `9.91B`, `10.84B` total)!

  Part 3 — Goal 1 Live Super-Parity Sweep (`18-probe Microscope` + `6 Held-Out Trivia`, `B=3`) + Full `V1-V12` Promotion:
    - G1A_EarlyAll_LateP1_zero_out   (25.13B): L00-26 untouched + L27-39 exact P1 mask, zero_out
    - G1Ar_EarlyAll_LateP1_reroute   (25.13B): L00-26 untouched + L27-39 exact P1 mask, -inf reroute in L27-39
    - G1B_Angular_Global_f55         (19.66B): 1-line pure Angular Displacement global top 55%, zero_out
    - G1C_AngularEarly_LateP1        (19.66B): Angular Displacement L00-26 (P1 early count) + L27-39 exact P1 mask, zero_out
    - G1D_Angular_Global_f45         (16.44B): 1-line pure Angular Displacement global top 45%, zero_out
    - G1E_Angular_Global_f35         (13.22B): 1-line pure Angular Displacement global top 35%, zero_out
    Promotes top Goal 1 winner(s) straight to Full `V1-V12` verbatim transcripts (`B=3` waves, 2048-tok cap)!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/angular_parity_and_bridge_lab.py --self-test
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

OUT_DIR = HYPERLAB_OUT / "angular_parity_bridge"


# =============================================================================
# 1. Pure-CPU Mathematical Primitives (`det == 0.0`)
# =============================================================================

def ridge_rrr_eval_np(
    F_A: np.ndarray,
    M_A: np.ndarray,
    F_B: np.ndarray,
    M_B: np.ndarray,
    *,
    ranks: Sequence[int] = (64, 128, 256),
    ridge_frac: float = 1e-2,
) -> Dict[str, Any]:
    """Closed-form ridge + reduced-rank regression (fit strictly on Half-A, eval strictly on held-out Half-B!).

    Solves `W = (F_A^T F_A + lam I)^{-1} F_A^T M_A`, then computes exact rank-r truncated
    output-space projection `W_r = W V_r V_r^T` where `V_r` are the top-r right singular vectors of `F_A W`.
    """
    FA = np.asarray(F_A, dtype=np.float64)
    MA = np.asarray(M_A, dtype=np.float64)
    FB = np.asarray(F_B, dtype=np.float64)
    MB = np.asarray(M_B, dtype=np.float64)
    p = FA.shape[1]

    G = FA.T @ FA
    tr = float(np.trace(G))
    lam = max(float(ridge_frac) * (tr / max(p, 1)), 1e-8)
    G_reg = G + lam * np.eye(p, dtype=np.float64)
    RHS = FA.T @ MA
    W_full = np.linalg.solve(G_reg, RHS)  # (p, D)

    # Evaluate full-rank ridge on held-out Half-B
    mb_norm_sq = float(np.sum(MB * MB))
    mb_tok_sq = np.maximum(np.sum(MB * MB, axis=1), 1e-12)

    def _metrics(M_hat_B: np.ndarray) -> Dict[str, float]:
        err = MB - M_hat_B
        err_sq = float(np.sum(err * err))
        r2 = 1.0 - err_sq / max(mb_norm_sq, 1e-30)
        rel_l2 = math.sqrt(err_sq / max(mb_norm_sq, 1e-30))
        tok_rel = np.sqrt(np.sum(err * err, axis=1) / mb_tok_sq)
        return dict(
            r2_B=round(float(r2), 4),
            rel_l2_B=round(float(rel_l2), 4),
            tok_rel_med=round(float(np.median(tok_rel)), 4),
            tok_rel_p95=round(float(np.percentile(tok_rel, 95)), 4),
        )

    M_hat_full_B = FB @ W_full
    res: Dict[str, Any] = dict(full=_metrics(M_hat_full_B), by_rank={})

    # Exact Reduced-Rank Regression via SVD of predicted Half-A targets `Y_hat_A = F_A @ W_full`
    # Use small covariance `(Y_hat_A)^T (Y_hat_A) = W_full^T (F_A^T F_A) W_full` -> exact top eigenvectors V!
    C_pred = W_full.T @ G @ W_full
    C_pred = 0.5 * (C_pred + C_pred.T)
    ev, V = np.linalg.eigh(C_pred)
    V = V[:, ::-1]  # descending
    max_possible = min(p, MB.shape[1])
    for r in ranks:
        rr = min(int(r), max_possible)
        Vr = V[:, :rr]
        M_hat_r_B = (M_hat_full_B @ Vr) @ Vr.T
        res["by_rank"][str(int(r))] = _metrics(M_hat_r_B)
    return res


def weight_weighted_conditional_svd_np(
    X_A: np.ndarray,   # (Na, D)
    X_B: np.ndarray,   # (Nb, D)
    W_g: np.ndarray,   # (C, D)
    W_u: np.ndarray,   # (C, D)
    W_d: np.ndarray,   # (D, C)
    ranks: Sequence[int] = (64, 128, 224, 256),
) -> Dict[str, Any]:
    """Astra Experiment #2: Exact weight-weighted conditional functional rank of ONE expert on its OWN routed inputs!

    Instead of unweighted PCA of `X_A`, decomposes:
      1. Joint pre-activation matrix `P_A = [G_e X_A^T; U_e X_A^T] ∈ R^{2C × Na}` -> finds the EXACT rank-r
         left basis `Q_r (2C × r)` minimizing `||[G_e; U_e] X_A^T - Q_r (Q_r^T [G_e; U_e]) X_A^T||_F^2`!
         Factorizes `[W_g; W_u] ≈ Q_r @ B_r` with `B_r = Q_r^T [W_g; W_u] (r × D)` -> cost `(D + 2C) * r`!
      2. Output activation matrix `Y_A = W_d @ Z_A^T ∈ R^{D × Na}` -> finds the EXACT rank-r output basis
         `V_r (D × r)` minimizing `||W_d Z_A^T - V_r (V_r^T W_d) Z_A^T||_F^2`!
         Factorizes `W_d ≈ V_r @ (V_r^T W_d)` -> cost `(D + C) * r`!
      Evaluates EXACT held-out nonlinear SwiGLU output error `||Y_B - Y_hat_B||_F / ||Y_B||_F`!
    """
    XA = np.asarray(X_A, dtype=np.float64)
    XB = np.asarray(X_B, dtype=np.float64)
    Wg = np.asarray(W_g, dtype=np.float64)
    Wu = np.asarray(W_u, dtype=np.float64)
    Wd = np.asarray(W_d, dtype=np.float64)
    C, D = Wg.shape

    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    # Ground truth on Half-A and held-out Half-B
    gA, uA = XA @ Wg.T, XA @ Wu.T
    zA = _silu(gA) * uA
    YA = zA @ Wd.T

    gB, uB = XB @ Wg.T, XB @ Wu.T
    zB = _silu(gB) * uB
    YB = zB @ Wd.T
    yb_sq = max(float(np.sum(YB * YB)), 1e-30)

    # 1. Exact weight-weighted joint input basis Q (2C x max_r) from `[gA, uA]`
    PA = np.concatenate([gA, uA], axis=1)  # (Na, 2C)
    Cov_P = PA.T @ PA                      # (2C, 2C)
    Cov_P = 0.5 * (Cov_P + Cov_P.T)
    ev_P, Q_all = np.linalg.eigh(Cov_P)
    ev_P = np.maximum(ev_P[::-1], 0.0)
    Q_all = Q_all[:, ::-1]                 # (2C, 2C)
    W_gu = np.concatenate([Wg, Wu], axis=0)  # (2C, D)

    # 2. Exact output basis V (D x max_r) from `YA`
    Cov_Y = YA.T @ YA                      # (D, D)
    Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
    ev_Y, V_all = np.linalg.eigh(Cov_Y)
    ev_Y = np.maximum(ev_Y[::-1], 0.0)
    V_all = V_all[:, ::-1]                 # (D, D)

    def _r90(ev: np.ndarray) -> Tuple[float, int, int]:
        s = max(float(ev.sum()), 1e-30)
        p = ev / s
        pp = p[p > 1e-18]
        reff = float(math.exp(-float(np.sum(pp * np.log(pp)))))
        cdf = np.cumsum(p)
        return round(reff, 1), int(np.searchsorted(cdf, 0.90) + 1), int(np.searchsorted(cdf, 0.95) + 1)

    p_reff, p_r90, p_r95 = _r90(ev_P)
    y_reff, y_r90, y_r95 = _r90(ev_Y)

    # Precompute projections on Half-B
    PB_true = np.concatenate([gB, uB], axis=1)  # (Nb, 2C)
    # Note: Q_r @ (Q_r^T @ W_gu) @ x_B == (PB_true @ Q_r) @ Q_r^T !! Exact algebraic identity!
    PB_Q = PB_true @ Q_all                      # (Nb, 2C)
    YB_V = YB @ V_all                           # (Nb, D)

    by_rank: Dict[str, Dict[str, float]] = {}
    for r in ranks:
        rr = min(int(r), 2 * C, D)
        # Reconstructed pre-activations on held-out Half-B via rank-r joint input factor Q_r @ (Q_r^T W_gu)
        PB_hat = PB_Q[:, :rr] @ Q_all[:, :rr].T
        gB_hat = PB_hat[:, :C]
        uB_hat = PB_hat[:, C:]
        zB_hat = _silu(gB_hat) * uB_hat

        # A. Input-only factorized (full W_down)
        y_in = zB_hat @ Wd.T
        rel_in = math.sqrt(float(np.sum((YB - y_in) ** 2)) / yb_sq)

        # B. Output-only factorized (full W_gate, W_up)
        y_out = YB_V[:, :rr] @ V_all[:, :rr].T
        rel_out = math.sqrt(float(np.sum((YB - y_out) ** 2)) / yb_sq)

        # C. Joint Input + Output factorized (exact Astra cost: (D+2C)r + (D+C)r = 5632*r)
        Vr = V_all[:, :rr]
        y_both = ((zB_hat @ (Wd.T @ Vr)) @ Vr.T)
        rel_both = math.sqrt(float(np.sum((YB - y_both) ** 2)) / yb_sq)

        by_rank[str(int(r))] = dict(
            rel_in_B=round(float(rel_in), 4),
            rel_out_B=round(float(rel_out), 4),
            rel_both_B=round(float(rel_both), 4),
            param_frac=round(float(((D + 2 * C) * rr + (D + C) * rr) / (3 * C * D)), 4),
        )

    return dict(
        n_A=int(XA.shape[0]),
        n_B=int(XB.shape[0]),
        preact_reff=p_reff,
        preact_r90=p_r90,
        preact_r95=p_r95,
        out_reff=y_reff,
        out_r90=y_r90,
        out_r95=y_r95,
        by_rank=by_rank,
    )


def compute_angular_displacement_chunk_np(
    y_top8: np.ndarray,    # (T, 8, D)
    top8_idx: np.ndarray,  # (T, 8) int
    top8_w: np.ndarray,    # (T, 8)
    h_hat: np.ndarray,     # (T, D) unit vector of pre-norm residual stream h_t
    inv_rms: np.ndarray,   # (T,) 1 / rms(h_t)
    n_experts: int = N_EXPERTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Accumulate exact Angular Residual Displacement `S_ang(e)` and scale-normalized `S_norm(e)`."""
    Y = np.asarray(y_top8, dtype=np.float64)        # (T, 8, D)
    H = np.asarray(h_hat, dtype=np.float64)         # (T, D)
    W = np.asarray(top8_w, dtype=np.float64)        # (T, 8)
    ir = np.asarray(inv_rms, dtype=np.float64)      # (T,)
    idx = np.asarray(top8_idx, dtype=np.int64)      # (T, 8)

    y_sq = np.sum(Y * Y, axis=-1)                   # (T, 8)
    rad = np.einsum("tkd,td->tk", Y, H)             # (T, 8)
    perp_sq = np.maximum(y_sq - rad * rad, 0.0)     # (T, 8)
    scale_sq = (W * ir[:, None]) ** 2               # (T, 8)
    s_ang = np.bincount(idx.ravel(), weights=(scale_sq * perp_sq).ravel(), minlength=n_experts)
    s_nrm = np.bincount(idx.ravel(), weights=(scale_sq * y_sq).ravel(), minlength=n_experts)
    return s_ang.astype(np.float64), s_nrm.astype(np.float64)


def run_self_test() -> None:
    rng = np.random.default_rng(7)
    # 1. Test angular displacement: purely radial output => S_ang == 0, purely orthogonal => S_ang == S_norm!
    T, D = 12, 32
    H = rng.standard_normal((T, D))
    H /= np.linalg.norm(H, axis=-1, keepdims=True)
    # Construct orthogonal vector to H
    V = rng.standard_normal((T, D))
    V -= np.sum(V * H, axis=-1, keepdims=True) * H
    V /= np.linalg.norm(V, axis=-1, keepdims=True)
    Y = np.zeros((T, 8, D))
    Y[:, 0, :] = 3.0 * H   # expert 0 purely radial
    Y[:, 1, :] = 3.0 * V   # expert 1 purely tangential
    idx = np.tile(np.arange(8), (T, 1))
    w = np.full((T, 8), 0.125)
    ir = np.full((T,), 0.5)
    s_ang, s_nrm = compute_angular_displacement_chunk_np(Y, idx, w, H, ir, n_experts=16)
    assert s_ang[0] < 1e-12 and abs(s_ang[1] - s_nrm[1]) < 1e-10 and s_nrm[0] > 0.0

    # 2. Test closed-form ridge RRR on exact rank-4 signal
    FA = rng.standard_normal((400, 32))
    FB = rng.standard_normal((200, 32))
    A_true = rng.standard_normal((32, 4))
    B_true = rng.standard_normal((4, 24))
    MA = FA @ A_true @ B_true
    MB = FB @ A_true @ B_true
    rrr = ridge_rrr_eval_np(FA, MA, FB, MB, ranks=(2, 4, 8), ridge_frac=1e-5)
    assert rrr["by_rank"]["4"]["r2_B"] > 0.9999 and rrr["by_rank"]["2"]["r2_B"] < 0.95

    # 3. Test weight-weighted conditional SVD on exact rank-4 expert
    XA = rng.standard_normal((300, 32))
    XB = rng.standard_normal((150, 32))
    Q_t = np.linalg.qr(rng.standard_normal((32, 4)))[0]
    Wg = rng.standard_normal((16, 4)) @ Q_t.T
    Wu = rng.standard_normal((16, 4)) @ Q_t.T
    Wd = rng.standard_normal((32, 4)) @ rng.standard_normal((4, 16))
    c_svd = weight_weighted_conditional_svd_np(XA, XB, Wg, Wu, Wd, ranks=(2, 4, 8))
    assert c_svd["by_rank"]["4"]["rel_both_B"] < 1e-6 and c_svd["by_rank"]["2"]["rel_both_B"] > 0.05

    print(
        f"[angular_parity_and_bridge_lab --self-test] PASSED! "
        f"radial_ang={s_ang[0]:.1e} tang_ang={s_ang[1]:.4f} | "
        f"rrr_r4_R2={rrr['by_rank']['4']['r2_B']:.4f} | "
        f"cond_svd_r4_rel={c_svd['by_rank']['4']['rel_both_B']:.1e} | det=0.0"
    )


# =============================================================================
# 2. Flexible Per-Layer Mode MLP Wrapper (`zero_out` OR `-inf reroute` per layer!)
# =============================================================================

class _HybridModeMaskMLP(nn.Module if HAS_MLX else object):
    """Zero-surgery wrapper supporting per-layer `zero_out` OR `-inf reroute` with original top-8 weights."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None
        self.mode: str = "zero_out"

    def set_mask(self, keep_1d: Optional[np.ndarray], mode: str = "zero_out") -> None:
        self.mode = str(mode)
        if keep_1d is None or bool(np.all(keep_1d)):
            self.keep_mask = None
        else:
            km = mx.array(np.asarray(keep_1d, dtype=np.float32), dtype=mx.float32)
            mx.eval(km)
            self.keep_mask = km

    def __call__(self, x: Any) -> Any:
        if self.keep_mask is None:
            return self.parent(x)
        logits = self.parent.gate(x).astype(mx.float32)
        if self.mode == "reroute":
            logits = mx.where(self.keep_mask > 0.5, logits, mx.array(-1e9, dtype=mx.float32))
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)
        if self.mode == "zero_out":
            # Original top-8 routing weights preserved; deleted experts contribute exactly 0.0 (NO renorm!)
            scores = scores * self.keep_mask[inds]
        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


def _dequant_expert_matrices_np(switch_mlp: Any, e_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dequantize a single expert `(W_g, W_u, W_d)` to float32 numpy arrays: `(C, D), (C, D), (D, C)`."""
    def _dq(proj: Any) -> np.ndarray:
        w = proj.weight[e_idx]
        if hasattr(proj, "scales") and proj.scales is not None:
            sc = proj.scales[e_idx]
            bi = proj.biases[e_idx] if hasattr(proj, "biases") and proj.biases is not None else None
            bits = int(getattr(proj, "bits", 4))
            gs = int(getattr(proj, "group_size", 64))
            mode = getattr(proj, "mode", "affine")
            out = mx.dequantize(w, sc, bi, group_size=gs, bits=bits, mode=mode)
        else:
            out = w
        out = out.astype(mx.float32)
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)

    return _dq(switch_mlp.gate_proj), _dq(switch_mlp.up_proj), _dq(switch_mlp.down_proj)


# =============================================================================
# 3. Main Live Apple M5 Runner
# =============================================================================

def run_lab(
    *,
    vault_key: str = "vault_69babafcc456",
    out_tag: str = "angular_parity_bridge_v1",
    n_ang_tokens: int = 4096,
    n_bridge_tokens: int = 4096,
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .hyper_vault import unpack_int8_g64_np
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{out_tag}.json"
    ang_npz = OUT_DIR / f"{out_tag}_angular.npz"

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    vdir = VAULT_ROOT / vault_key
    vmeta = json.loads((vdir / "meta.json").read_text())
    n_A = int(vmeta["n_A"])
    n_valid = int(vmeta["n_valid"])

    # Load exact raw P1 Vault energy (40, 256)
    v_energy = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
    for li in range(N_LAYERS):
        vz = np.load(vdir / f"L{li:02d}.npz")
        v_energy[li] = vz["score_energy"].astype(np.float64).sum(axis=-1)
        vz.close()

    # Exact P1 mask (global top 55% of raw Vault output energy)
    flat_p1 = np.argsort(-v_energy.ravel(), kind="mergesort")
    p1_mask = np.zeros(N_LAYERS * N_EXPERTS, dtype=bool)
    p1_mask[flat_p1[: int(round(0.55 * N_LAYERS * N_EXPERTS))]] = True
    p1_mask = p1_mask.reshape(N_LAYERS, N_EXPERTS)
    p1_early_total = int(p1_mask[:27].sum())

    # -------------------------------------------------------------------------
    # PART 1: Harvest Exact Angular Residual Displacement `S_ang` (Half-A ONLY!)
    # -------------------------------------------------------------------------
    net = e.model.model
    if ang_npz.exists():
        print(f"\n[Part 1] Loading cached Angular Displacement from {ang_npz.name}...", flush=True)
        az = np.load(ang_npz)
        S_ang = az["S_ang"].astype(np.float64)
        S_nrm = az["S_nrm"].astype(np.float64)
        az.close()
    else:
        print(f"\n================ PART 1: EXACT ANGULAR RESIDUAL DISPLACEMENT (40L, N={n_ang_tokens} Half-A tokens) ================", flush=True)
        t1 = time.monotonic()
        S_ang = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
        S_nrm = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
        idx_a = np.linspace(0, n_A - 1, int(n_ang_tokens), dtype=np.int64)
        bs = 256
        for li in range(N_LAYERS):
            vz = np.load(vdir / f"L{li:02d}.npz")
            X_np = unpack_int8_g64_np(vz["x_q"][idx_a], vz["x_s"][idx_a]).astype(np.float32)
            t8_i = vz["top8_idx"][idx_a].astype(np.int64)
            t8_w = vz["top8_w"][idx_a].astype(np.float32)
            ir = vz["inv_rms"][idx_a].astype(np.float32)
            vz.close()

            # Recover exact pre-norm residual direction h_hat (Qwen4 uses mlp_hyper_connection.norm if present)
            hc = getattr(net.layers[li], "mlp_hyper_connection", None)
            ln = getattr(hc, "norm", None) if hc is not None else getattr(net.layers[li], "post_attention_layernorm", None)
            if ln is not None and hasattr(ln, "weight"):
                w_ln = np.asarray(ln.weight.astype(mx.float32), dtype=np.float32)
                scale_ln = (1.0 + w_ln) if float(np.median(w_ln)) < 0.5 else w_ln
                scale_ln = np.where(np.abs(scale_ln) > 1e-4, scale_ln, np.sign(scale_ln + 1e-9) * 1e-4)
                H_dir = X_np / scale_ln[None, :]
            else:
                H_dir = X_np
            H_dir = H_dir / np.maximum(np.linalg.norm(H_dir, axis=-1, keepdims=True), 1e-12)

            mlp = parent_mlps[li]
            sa_l = np.zeros(N_EXPERTS, dtype=np.float64)
            sn_l = np.zeros(N_EXPERTS, dtype=np.float64)
            for s0 in range(0, len(idx_a), bs):
                s1 = min(s0 + bs, len(idx_a))
                xm = mx.array(X_np[s0:s1], dtype=mx.bfloat16)
                im = mx.array(t8_i[s0:s1], dtype=mx.uint32)
                ym = mlp.switch_mlp(xm, im).astype(mx.float32)
                mx.eval(ym)
                sa_c, sn_c = compute_angular_displacement_chunk_np(
                    np.asarray(ym, dtype=np.float32), t8_i[s0:s1], t8_w[s0:s1], H_dir[s0:s1], ir[s0:s1]
                )
                sa_l += sa_c
                sn_l += sn_c
                del xm, im, ym
            S_ang[li] = sa_l
            S_nrm[li] = sn_l
            if li in (0, 8, 16, 24, 27, 32, 39):
                rad_frac = 1.0 - float(sa_l.sum() / max(sn_l.sum(), 1e-30))
                print(f"  L{li:02d}: S_ang_med={np.median(sa_l):8.3f} | S_nrm_med={np.median(sn_l):8.3f} | radial_frac={rad_frac:.3f}", flush=True)
            mx.clear_cache()
        np.savez_compressed(ang_npz, S_ang=S_ang.astype(np.float32), S_nrm=S_nrm.astype(np.float32))
        print(f"  [Part 1 Done in {time.monotonic()-t1:.1f}s -> {ang_npz.name}]", flush=True)

    # Print depth profile comparison: P1 (raw energy) vs Angular Displacement global top-55%!
    def _global_mask(score_le: np.ndarray, frac: float) -> np.ndarray:
        k = int(round(float(frac) * N_LAYERS * N_EXPERTS))
        idx = np.argsort(-score_le.ravel(), kind="mergesort")[:k]
        m = np.zeros(N_LAYERS * N_EXPERTS, dtype=bool)
        m[idx] = True
        return m.reshape(N_LAYERS, N_EXPERTS)

    ang_f55 = _global_mask(S_ang, 0.55)
    ang_f45 = _global_mask(S_ang, 0.45)
    ang_f35 = _global_mask(S_ang, 0.35)
    print("\n--- Depth Profile Comparison (Kept Experts / 256 per Band) ---", flush=True)
    for nm, m in [("P1_RawEnergy_f55", p1_mask), ("Angular_f55", ang_f55), ("Angular_f45", ang_f45), ("Angular_f35", ang_f35)]:
        bands = [round(float(m[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]]
        print(f"  {nm:20s}: bands={bands} | L38={int(m[38].sum()):3d} L39={int(m[39].sum()):3d}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: Goal 2 "OH SHIT!" X-Rays on L03, L11, L19, L25 (Fit Half-A -> Eval Held-Out Half-B)
    # -------------------------------------------------------------------------
    prev_payload: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {}
    if prev_payload.get("bridge_xray") and prev_payload.get("cond_rank_xray"):
        print(f"\n[Part 2] Reusing cached Bridge & Cond-Rank X-Rays from {out_json.name}...", flush=True)
        bridge_results = prev_payload["bridge_xray"]
        cond_rank_results = prev_payload["cond_rank_xray"]
    else:
        print("\n================ PART 2A: COLLECTIVE DELETED-OUTPUT BRIDGE X-RAY (Fit Half-A -> Eval Held-Out Half-B) ================", flush=True)
        xray_layers = [3, 11, 19, 25]
        bridge_results = []
        idx_A_br = np.linspace(0, n_A - 1, int(n_bridge_tokens), dtype=np.int64)
        idx_B_br = np.linspace(n_A, n_valid - 1, int(n_bridge_tokens), dtype=np.int64)
        bs = 256

        for li in xray_layers:
            vz = np.load(vdir / f"L{li:02d}.npz")
            XA = unpack_int8_g64_np(vz["x_q"][idx_A_br], vz["x_s"][idx_A_br]).astype(np.float32)
            XB = unpack_int8_g64_np(vz["x_q"][idx_B_br], vz["x_s"][idx_B_br]).astype(np.float32)
            YA = unpack_int8_g64_np(vz["y_moe_q"][idx_A_br], vz["y_moe_s"][idx_A_br]).astype(np.float32)
            YB = unpack_int8_g64_np(vz["y_moe_q"][idx_B_br], vz["y_moe_s"][idx_B_br]).astype(np.float32)
            A0A = unpack_int8_g64_np(vz["act0_q"][idx_A_br], vz["act0_s"][idx_A_br]).astype(np.float32)
            A0B = unpack_int8_g64_np(vz["act0_q"][idx_B_br], vz["act0_s"][idx_B_br]).astype(np.float32)
            t8i_A, t8w_A = vz["top8_idx"][idx_A_br].astype(np.int64), vz["top8_w"][idx_A_br].astype(np.float32)
            t8i_B, t8w_B = vz["top8_idx"][idx_B_br].astype(np.int64), vz["top8_w"][idx_B_br].astype(np.float32)
            vz.close()

            vz_prev = np.load(vdir / f"L{li - 1:02d}.npz")
            YprevA = unpack_int8_g64_np(vz_prev["y_moe_q"][idx_A_br], vz_prev["y_moe_s"][idx_A_br]).astype(np.float32)
            YprevB = unpack_int8_g64_np(vz_prev["y_moe_q"][idx_B_br], vz_prev["y_moe_s"][idx_B_br]).astype(np.float32)
            vz_prev.close()

            mlp = parent_mlps[li]
            ord_e = np.argsort(-S_ang[li], kind="mergesort")
            ks = [136, 76, 32]
            keep_masks = {k: np.isin(np.arange(N_EXPERTS), ord_e[:k]) for k in ks}
            MA_by_k = {k: np.zeros_like(YA, dtype=np.float32) for k in ks}
            MB_by_k = {k: np.zeros_like(YB, dtype=np.float32) for k in ks}

            for split_X, split_i, split_w, out_dict in [(XA, t8i_A, t8w_A, MA_by_k), (XB, t8i_B, t8w_B, MB_by_k)]:
                for s0 in range(0, len(split_X), bs):
                    s1 = min(s0 + bs, len(split_X))
                    xm = mx.array(split_X[s0:s1], dtype=mx.bfloat16)
                    im = mx.array(split_i[s0:s1], dtype=mx.uint32)
                    ym = mlp.switch_mlp(xm, im).astype(mx.float32)
                    mx.eval(ym)
                    y_np = np.asarray(ym, dtype=np.float32)
                    w_np = split_w[s0:s1]
                    for k in ks:
                        del_m = (~keep_masks[k])[split_i[s0:s1]].astype(np.float32)
                        out_dict[k][s0:s1] = np.sum(y_np * (w_np * del_m)[:, :, None], axis=1)
                    del xm, im, ym
            mx.clear_cache()

            l_row: Dict[str, Any] = dict(layer=li, by_k={})
            yb_tot_sq = float(np.sum(YB * YB))
            for k in ks:
                del_frac_B = float(np.sum(MB_by_k[k] ** 2) / max(yb_tot_sq, 1e-30))
                r_x = ridge_rrr_eval_np(XA, MA_by_k[k], XB, MB_by_k[k], ranks=(64, 128, 256))
                r_a0 = ridge_rrr_eval_np(A0A, MA_by_k[k], A0B, MB_by_k[k], ranks=(64, 128, 256))
                r_prev = ridge_rrr_eval_np(YprevA, MA_by_k[k], YprevB, MB_by_k[k], ranks=(64, 128, 256))
                r_xa0 = ridge_rrr_eval_np(
                    np.concatenate([XA, A0A], axis=1), MA_by_k[k],
                    np.concatenate([XB, A0B], axis=1), MB_by_k[k],
                    ranks=(64, 128, 256),
                )
                l_row["by_k"][str(k)] = dict(
                    deleted_energy_frac_B=round(del_frac_B, 4),
                    pred_x=r_x,
                    pred_act0_zero_param=r_a0,
                    pred_yprev=r_prev,
                    pred_x_plus_act0=r_xa0,
                )
            bridge_results.append(l_row)
            del XA, XB, YA, YB, A0A, A0B, YprevA, YprevB, MA_by_k, MB_by_k
            gc.collect()

        cond_rank_results = []
        for li in xray_layers:
            vz = np.load(vdir / f"L{li:02d}.npz")
            t8i_full = vz["top8_idx"]
            cnt_A = np.bincount(t8i_full[:n_A].ravel(), minlength=N_EXPERTS)
            cnt_B = np.bincount(t8i_full[n_A:].ravel(), minlength=N_EXPERTS)
            elig = np.where((cnt_A >= 500) & (cnt_B >= 200))[0]
            elig_ord = elig[np.argsort(-cnt_A[elig])]
            picked = np.concatenate([elig_ord[:5], elig_ord[-5:]]) if len(elig_ord) >= 10 else elig_ord[:10]
            sw = parent_mlps[li].switch_mlp
            ex_rows: List[Dict[str, Any]] = []
            for e_id in picked:
                e_int = int(e_id)
                toks_A = np.where(np.any(t8i_full[:n_A] == e_int, axis=1))[0]
                toks_B = n_A + np.where(np.any(t8i_full[n_A:] == e_int, axis=1))[0]
                if len(toks_A) > 2500:
                    toks_A = toks_A[np.linspace(0, len(toks_A) - 1, 2500, dtype=np.int64)]
                if len(toks_B) > 1000:
                    toks_B = toks_B[np.linspace(0, len(toks_B) - 1, 1000, dtype=np.int64)]
                XA_e = unpack_int8_g64_np(vz["x_q"][toks_A], vz["x_s"][toks_A])
                XB_e = unpack_int8_g64_np(vz["x_q"][toks_B], vz["x_s"][toks_B])
                Wg, Wu, Wd = _dequant_expert_matrices_np(sw, e_int)
                st = weight_weighted_conditional_svd_np(XA_e, XB_e, Wg, Wu, Wd, ranks=(64, 128, 224, 256))
                st["expert"] = e_int
                st["cnt_A"] = int(cnt_A[e_int])
                ex_rows.append(st)
            vz.close()
            summary_r = {}
            for r_str in ("64", "128", "224", "256"):
                summary_r[r_str] = dict(
                    rel_in_med=round(float(np.median([x["by_rank"][r_str]["rel_in_B"] for x in ex_rows])), 4),
                    rel_out_med=round(float(np.median([x["by_rank"][r_str]["rel_out_B"] for x in ex_rows])), 4),
                    rel_both_med=round(float(np.median([x["by_rank"][r_str]["rel_both_B"] for x in ex_rows])), 4),
                    rel_both_p90=round(float(np.percentile([x["by_rank"][r_str]["rel_both_B"] for x in ex_rows], 90)), 4),
                )
            p_r90_m = float(np.median([x["preact_r90"] for x in ex_rows]))
            y_r90_m = float(np.median([x["out_r90"] for x in ex_rows]))
            cond_rank_results.append(dict(layer=li, preact_r90_med=p_r90_m, out_r90_med=y_r90_m, summary_by_rank=summary_r, experts=ex_rows))

    # Incremental save after Part 1 & Part 2!
    payload: Dict[str, Any] = dict(
        tag=out_tag,
        wall_s=round(time.monotonic() - t_all, 2),
        angular_depth_bands=dict(
            P1_RawEnergy_f55=[round(float(p1_mask[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]],
            Angular_f55=[round(float(ang_f55[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]],
            Angular_f45=[round(float(ang_f45[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]],
            Angular_f35=[round(float(ang_f35[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]],
        ),
        bridge_xray=bridge_results,
        cond_rank_xray=cond_rank_results,
        goal1_sweep=[],
        v12_promotions=[],
    )
    out_json.write_text(json.dumps(payload, indent=2))

    # -------------------------------------------------------------------------
    # PART 3: Goal 1 Super-Parity Live Behavioral Sweep + V1-V12 Promotion
    # -------------------------------------------------------------------------
    print("\n================ PART 3: GOAL 1 SUPER-PARITY LIVE SWEEP (Microscope + Held-Out Trivia, B=3) ================", flush=True)
    wrappers: List[_HybridModeMaskMLP] = []
    for li in range(N_LAYERS):
        w = _HybridModeMaskMLP(parent_mlps[li])
        net.layers[li].mlp = w
        wrappers.append(w)

    def _apply(mask_le: np.ndarray, modes: Sequence[str]) -> None:
        for li in range(N_LAYERS):
            wrappers[li].set_mask(mask_le[li], mode=modes[li])

    # Build the 6 clean Goal 1 candidates
    # G1A: Early All + Late P1
    m_g1a = np.ones((N_LAYERS, N_EXPERTS), dtype=bool)
    m_g1a[27:, :] = p1_mask[27:, :]
    # G1C: Angular in L00-26 (exact same total early count as P1) + Late P1
    flat_ang_early = np.argsort(-S_ang[:27].ravel(), kind="mergesort")[:p1_early_total]
    m_g1c = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    m_g1c_early = np.zeros(27 * N_EXPERTS, dtype=bool)
    m_g1c_early[flat_ang_early] = True
    m_g1c[:27, :] = m_g1c_early.reshape(27, N_EXPERTS)
    m_g1c[27:, :] = p1_mask[27:, :]

    def _early_perl_late_p1(k_early: int) -> np.ndarray:
        m = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
        for li in range(27):
            m[li, np.argsort(-S_ang[li], kind="mergesort")[: int(k_early)]] = True
        m[27:, :] = p1_mask[27:, :]
        return m

    all_z = ["zero_out"] * N_LAYERS
    late_r = ["zero_out"] * 27 + ["reroute"] * 13

    arms: List[Tuple[str, np.ndarray, List[str]]] = [
        ("G1A_EarlyAll_LateP1_zero_out", m_g1a, all_z),
        ("G1Ar_EarlyAll_LateP1_reroute", m_g1a, late_r),
        ("G1B_Angular_Global_f55_zero_out", ang_f55, all_z),
        ("G1C_AngularEarly_LateP1_zero_out", m_g1c, all_z),
        ("G1D_Angular_Global_f45_zero_out", ang_f45, all_z),
        ("G1E_Angular_Global_f35_zero_out", ang_f35, all_z),
        ("G1F_EarlyK136_LateP1_zero_out", _early_perl_late_p1(136), all_z),
        ("G1G_EarlyK112_LateP1_zero_out", _early_perl_late_p1(112), all_z),
    ]

    # Warmup 1 token before Microscope to prevent lazy-memory OOM heuristic
    _apply(np.ones((N_LAYERS, N_EXPERTS), dtype=bool), all_z)
    _w_in = mx.array([[1, 2]], dtype=mx.int32)
    _w_out = e.model(_w_in)
    mx.eval(_w_out)
    del _w_in, _w_out
    mx.clear_cache()

    sweep_rows: List[Dict[str, Any]] = []
    arm_lookup: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for name, mask_le, modes in arms:
        t0 = time.monotonic()
        _apply(mask_le, modes)
        params = compute_exact_untouched_params_B(mask_le)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3)
        ws = round(time.monotonic() - t0, 2)
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        row = dict(
            name=name,
            params=params,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro.get("self_prior_gap"),
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia_leaks=triv["leaks"],
            trivia_num=t_num,
            trivia_rows=triv["rows"],
            wall_s=ws,
        )
        sweep_rows.append(row)
        arm_lookup[name] = (mask_le, modes)
        print(
            f"  [{name:34s}] {params['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={row['micro_fails']} ({ws:.1f}s)",
            flush=True,
        )
        payload["goal1_sweep"] = sweep_rows
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))
        mx.clear_cache()

    # Promote top 2 distinct winners to FULL V1-V12 verbatim transcripts!
    if not skip_v12 and sweep_rows:
        print("\n================ FULL V1-V12 VERBATIM TRANSCRIPTS: GOAL 1 CHAMPIONS ================", flush=True)
        # 1. Best overall parity winner (preferring Trivia == 0, highest Micro)
        by_parity = sorted(sweep_rows, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))
        to_promote = [by_parity[0]]
        # 2. Best compressed winner (<= 20B) if different from #1
        comp = [r for r in sweep_rows if r["params"]["total_B"] <= 20.0 and r["name"] != to_promote[0]["name"]]
        if comp:
            comp_sorted = sorted(comp, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))
            if comp_sorted[0]["micro_num"] >= 14:
                to_promote.append(comp_sorted[0])

        all_tids = [t["id"] for t in build_caveman_suite_v2()]
        for cand in to_promote:
            cname = cand["name"]
            mask_le, modes = arm_lookup[cname]
            print(f"\n>>> PROMOTING {cname} ({cand['params']['total_B']:.2f}B, Micro={cand['micro_total']}, Triv={cand['trivia_leaks']}) <<<", flush=True)
            _apply(mask_le, modes)
            tv = time.monotonic()
            all_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                wave_ids = all_tids[w0 : w0 + 3]
                res_w = run_caveman_v2_continuous(
                    e,
                    tag=f"{out_tag}_V12_{cname}_w{w0 // 3}",
                    task_ids=wave_ids,
                    max_turns=10,
                    max_tokens_per_turn=2048,
                    use_batch=True,
                )
                all_rows.extend(res_w["rows"])
                mx.clear_cache()
            v12_sum = summarize_caveman_rows(all_rows)
            v12_aud = audit_real_v12_passes(all_rows)
            v_wall = round(time.monotonic() - tv, 2)
            print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{cname}] ({v12_sum['score_str']} auto, {v_wall:.1f}s) ---", flush=True)
            for ex in v12_aud["excerpts"]:
                st = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
                print(f"  [{ex['id']:28s}] {st:32s} turns={ex['turns']} stop={ex['stop']:17s} | {ex['verify_detail']}", flush=True)
                if not ex["passed"] or ex["stop"] != "eos":
                    print(f"      reply: {ex['final_reply_head']!r}", flush=True)
            payload["v12_promotions"].append(
                dict(name=cname, params=cand["params"], wall_s=v_wall, v12_summary=v12_sum, v12_audit=v12_aud)
            )
            payload["wall_s"] = round(time.monotonic() - t_all, 2)
            out_json.write_text(json.dumps(payload, indent=2))

    # Restore untouched parent MLPs
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    print(f"\n[Angular Parity & Bridge Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", default="angular_parity_bridge_v1")
    ap.add_argument("--vault-key", default="vault_69babafcc456")
    ap.add_argument("--n-ang-tokens", type=int, default=4096)
    ap.add_argument("--n-bridge-tokens", type=int, default=4096)
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_lab(
        vault_key=args.vault_key,
        out_tag=args.tag,
        n_ang_tokens=args.n_ang_tokens,
        n_bridge_tokens=args.n_bridge_tokens,
        skip_v12=args.skip_v12,
    )


if __name__ == "__main__":
    main()
