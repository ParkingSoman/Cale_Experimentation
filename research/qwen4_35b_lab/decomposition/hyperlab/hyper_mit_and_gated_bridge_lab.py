#!/usr/bin/env python3
"""Hyper-Connection Write-Gain (`mit`) Law & Router-Gated Low-Rank Bridge Lab (`hyper_mit_and_gated_bridge_lab.py`).

Tests the two breakthroughs discovered by the Blank-Context L00-L26 Explorer (zero SGD, zero OBS, PLE=ON):

  Law 1 — Exact 4-Stream Hyper-Connection Write-Gain (`mit`) Angular Displacement:
      S_mit_frob(l, e)  = S_ang(l, e) * mean_s(mit_{l,s}^2)
      S_mit_snorm(l, e) = S_ang(l, e) * mean_s((mit_{l,s} / rms(h_{l,s}))^2) * rms(h_l)^2
    Corrects the 15x-335x blind spot where `L01-L10` (`mit_rms=0.098-0.25`) was massively over-protected
    while the true reasoning spine (`L14-L26`, `mit_rms=1.0-1.2`) and `L38` (`mit_rms=1.795`!) were starved!

  Law 2 — Free Router-Gated Low-Rank + Per-Expert Mean Bridge (`+0.042B` across all 40 layers!):
      y_hat_del(x) = w_D(x) * (x @ A_r @ B_r) + sum_{e in D cap top8(x)} w_e(x) * mu_e
    where `w_D(x) = sum_{e in D cap top8(x)} w_e(x)` comes FREE from the router (zero noise when `w_D(x)==0`!).
    Closed-form ridge fit strictly on Half-A Vault tokens; verified on strictly held-out Half-B `R^2_B`,
    then evaluated LIVE on 18-probe Microscope + 6 Held-Out Trivia + Full `V1-V12` verbatim transcripts!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/hyper_mit_and_gated_bridge_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "hyper_mit_bridge"


# =============================================================================
# 1. Pure-CPU Router-Gated Bridge Closed-Form Solver (`det == 0.0`)
# =============================================================================

def fit_router_gated_bridge_np(
    X_A: np.ndarray,       # (Na, D)
    M_A: np.ndarray,       # (Na, D) exact deleted expert weighted sum sum_{e in D cap top8} w_e y_e
    t8i_A: np.ndarray,     # (Na, 8) int
    t8w_A: np.ndarray,     # (Na, 8) float
    keep_1d: np.ndarray,   # (E,) bool (True=kept, False=deleted)
    *,
    rank: int = 128,
    ridge_frac: float = 2e-2,
    mean_ridge: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Half-A fit for Router-Gated Low-Rank + Per-Expert Mean Bridge (ZERO SGD!).

    Model:
      y_hat_del(x) = sum_{e in D cap top8(x)} w_e(x) * mu_e  +  w_D(x) * (x @ A_r @ B_r)
    Step 1: Estimate ridge-shrunk per-expert mean `mu_e (E, D)` ONLY on deleted experts via closed-form
            ridge regression of `M_A` onto the sparse deleted-weight matrix `W_del_A (Na, E)`:
            `mu_e` initialized via exact weighted ridge `(W_del^T W_del + lam I)^{-1} W_del^T M_A`!
    Step 2: On the residual `R_A = M_A - W_del_A @ mu`, solve closed-form reduced-rank ridge regression
            of `R_A` onto the **gated input** `F_A = w_D(x)[:, None] * X_A`!
            Factorizes `W_rrr = A_r (D, r) @ B_r (r, D)`!
    Zero noise whenever `w_D(x) == 0`!
    """
    XA = np.asarray(X_A, dtype=np.float64)
    MA = np.asarray(M_A, dtype=np.float64)
    Na, D = XA.shape
    E = int(keep_1d.shape[0])
    del_mask = ~np.asarray(keep_1d, dtype=bool)

    # Sparse deleted weight matrix W_del_A (Na, E) — only non-zero on deleted experts!
    del_slot = del_mask[t8i_A].astype(np.float64)    # (Na, 8)
    w_slot = np.asarray(t8w_A, dtype=np.float64) * del_slot  # (Na, 8)
    w_D = np.sum(w_slot, axis=1)                     # (Na,) total deleted routing mass per token!

    # Joint closed-form ridge solve for `[mu_del (E_del, D); W_full (D, D)]` on active tokens (`w_D > 0`)!
    del_ids = np.where(del_mask)[0]
    mu = np.zeros((E, D), dtype=np.float64)
    active = w_D > 1e-6
    n_del = int(len(del_ids))
    if int(active.sum()) < max(rank, 16) or n_del == 0:
        return (
            np.zeros((D, rank), dtype=np.float32),
            np.zeros((rank, D), dtype=np.float32),
            mu.astype(np.float32),
        )

    act_idx = np.where(active)[0]
    N_act = int(len(act_idx))
    W_del = np.zeros((N_act, E), dtype=np.float64)
    rows_idx = np.repeat(np.arange(N_act), 8)
    np.add.at(W_del, (rows_idx, t8i_A[act_idx].ravel()), w_slot[act_idx].ravel())
    Wd_sub = W_del[:, del_ids]                       # (N_act, n_del)
    FA = XA[act_idx] * w_D[act_idx, None]            # (N_act, D)
    MA_act = MA[act_idx]                             # (N_act, D)

    Z = np.concatenate([Wd_sub, FA], axis=1)         # (N_act, n_del + D)
    G_all = Z.T @ Z
    tr_f = float(np.trace(G_all[n_del:, n_del:]))
    lam_f = max(float(ridge_frac) * (tr_f / max(D, 1)), 1e-8)
    reg_diag = np.concatenate([
        np.full(n_del, float(mean_ridge), dtype=np.float64),
        np.full(D, lam_f, dtype=np.float64),
    ])
    G_reg = G_all + np.diag(reg_diag)
    theta = np.linalg.solve(G_reg, Z.T @ MA_act)     # (n_del + D, D)
    mu_sub = theta[:n_del, :]                        # (n_del, D)
    W_full = theta[n_del:, :]                        # (D, D)
    mu[del_ids] = mu_sub

    # Exact rank-r output-space truncation of linear residual `FA @ W_full` via predicted covariance!
    G_f = G_all[n_del:, n_del:]
    C_pred = W_full.T @ G_f @ W_full
    C_pred = 0.5 * (C_pred + C_pred.T)
    _, V = np.linalg.eigh(C_pred)
    rr = min(int(rank), D)
    Vr = V[:, ::-1][:, :rr]                          # (D, r)
    A_r = (W_full @ Vr).astype(np.float32)           # (D, r)
    B_r = Vr.T.astype(np.float32)                    # (r, D)
    return A_r, B_r, mu.astype(np.float32)


def eval_router_gated_bridge_np(
    X_B: np.ndarray,
    M_B: np.ndarray,
    t8i_B: np.ndarray,
    t8w_B: np.ndarray,
    keep_1d: np.ndarray,
    A_r: np.ndarray,
    B_r: np.ndarray,
    mu: np.ndarray,
) -> Dict[str, float]:
    """Evaluate exact held-out Half-B variance explained `R^2_B` and p95 error of Router-Gated Bridge!"""
    XB = np.asarray(X_B, dtype=np.float64)
    MB = np.asarray(M_B, dtype=np.float64)
    del_mask = ~np.asarray(keep_1d, dtype=bool)
    w_slot = np.asarray(t8w_B, dtype=np.float64) * del_mask[t8i_B].astype(np.float64)  # (Nb, 8)
    w_D = np.sum(w_slot, axis=1)                     # (Nb,)

    # Per-expert mean term
    mu_term = np.sum(mu[t8i_B].astype(np.float64) * w_slot[:, :, None], axis=1)
    # Router-gated low-rank linear term
    lin_term = ((XB @ A_r.astype(np.float64)) @ B_r.astype(np.float64)) * w_D[:, None]
    pred_mu = mu_term
    pred_all = mu_term + lin_term

    mb_sq = max(float(np.sum(MB * MB)), 1e-30)
    r2_mu = 1.0 - float(np.sum((MB - pred_mu) ** 2)) / mb_sq
    r2_all = 1.0 - float(np.sum((MB - pred_all) ** 2)) / mb_sq
    # Also check exact zero noise on tokens with w_D == 0!
    zero_tok = w_D <= 1e-12
    zero_leak = float(np.max(np.abs(pred_all[zero_tok]))) if np.any(zero_tok) else 0.0
    return dict(
        r2_B_mu_only=round(float(r2_mu), 4),
        r2_B_gated_all=round(float(r2_all), 4),
        zero_tok_leak=float(zero_leak),
        active_del_tok_frac=round(float(np.mean(~zero_tok)), 4),
    )


def run_self_test() -> None:
    rng = np.random.default_rng(19)
    Na, Nb, D, E = 600, 300, 32, 16
    XA = rng.standard_normal((Na, D))
    XB = rng.standard_normal((Nb, D))
    keep = np.zeros(E, dtype=bool)
    keep[:8] = True  # 0..7 kept, 8..15 deleted
    # Random top-8 routing where 30% of tokens hit ONLY kept experts (w_D == 0!)
    t8i_A = np.zeros((Na, 8), dtype=np.int64)
    t8i_B = np.zeros((Nb, 8), dtype=np.int64)
    for t in range(Na):
        t8i_A[t] = np.arange(8) if t < 180 else rng.choice(E, size=8, replace=False)
    for t in range(Nb):
        t8i_B[t] = np.arange(8) if t < 90 else rng.choice(E, size=8, replace=False)
    t8w_A = np.full((Na, 8), 0.125)
    t8w_B = np.full((Nb, 8), 0.125)

    # Plant exact per-expert mean + rank-4 linear response on deleted experts 8..15
    mu_true = np.zeros((E, D))
    mu_true[8:] = rng.standard_normal((8, D))
    U_t = rng.standard_normal((D, 4))
    V_t = rng.standard_normal((4, D))
    def _gen_M(X, idx, w):
        dm = (~keep)[idx].astype(np.float64) * w
        wD = dm.sum(axis=1)
        return np.sum(mu_true[idx] * dm[:, :, None], axis=1) + ((X @ U_t) @ V_t) * wD[:, None]
    MA = _gen_M(XA, t8i_A, t8w_A)
    MB = _gen_M(XB, t8i_B, t8w_B)

    A_r, B_r, mu_hat = fit_router_gated_bridge_np(XA, MA, t8i_A, t8w_A, keep, rank=4, ridge_frac=1e-6, mean_ridge=1e-6)
    ev = eval_router_gated_bridge_np(XB, MB, t8i_B, t8w_B, keep, A_r, B_r, mu_hat)
    assert ev["r2_B_gated_all"] > 0.9999 and ev["zero_tok_leak"] == 0.0
    print(
        f"[hyper_mit_and_gated_bridge_lab --self-test] PASSED! "
        f"R2_B_mu={ev['r2_B_mu_only']:.4f} R2_B_all={ev['r2_B_gated_all']:.4f} | "
        f"zero_tok_leak={ev['zero_tok_leak']:.1e} | det=0.0"
    )


# =============================================================================
# 2. Live Zero-Noise Router-Gated Bridge + `zero_out` MLP Wrapper
# =============================================================================

class _GatedBridgeMaskMLP(nn.Module if HAS_MLX else object):
    """Exact `zero_out` whole-expert pruning with OPTIONAL Router-Gated Low-Rank + Per-Expert Mean Bridge!

    When bridge is `None`: pure untouched `zero_out` (0 extra params, 0 surgery).
    When bridge `(A_r, B_r, mu)` is set: adds `w_D(x) * (x @ A_r @ B_r) + sum_{e in D cap top8} w_e * mu_e`.
    """

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None
        self.A_r: Optional[Any] = None
        self.B_r: Optional[Any] = None
        self.mu: Optional[Any] = None

    def set_state(
        self,
        keep_1d: Optional[np.ndarray],
        bridge: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> None:
        if keep_1d is None or bool(np.all(keep_1d)):
            self.keep_mask = None
            self.A_r = self.B_r = self.mu = None
            return
        km = mx.array(np.asarray(keep_1d, dtype=np.float32), dtype=mx.float32)
        if bridge is not None:
            A_np, B_np, mu_np = bridge
            a_mx = mx.array(A_np, dtype=mx.bfloat16)
            b_mx = mx.array(B_np, dtype=mx.bfloat16)
            m_mx = mx.array(mu_np, dtype=mx.bfloat16)
            mx.eval(km, a_mx, b_mx, m_mx)
            self.A_r, self.B_r, self.mu = a_mx, b_mx, m_mx
        else:
            mx.eval(km)
            self.A_r = self.B_r = self.mu = None
        self.keep_mask = km

    def __call__(self, x: Any) -> Any:
        if self.keep_mask is None:
            return self.parent(x)
        logits = self.parent.gate(x).astype(mx.float32)
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

        keep_s = self.keep_mask[inds]               # (..., 8) 1.0 if kept, 0.0 if deleted
        kept_scores = scores * keep_s
        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * kept_scores[..., None]).sum(axis=-2)

        if self.A_r is not None:
            del_scores = scores * (1.0 - keep_s)    # (..., 8) 0.0 on kept slots!
            w_D = del_scores.sum(axis=-1, keepdims=True)  # (..., 1)
            # Per-expert mean term + router-gated low-rank linear bridge
            mu_y = (self.mu[inds].astype(mx.float32) * del_scores[..., None]).sum(axis=-2)
            lin_y = ((x @ self.A_r) @ self.B_r).astype(mx.float32) * w_D
            y = y + mu_y + lin_y

        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


# =============================================================================
# 3. Main Live M5 Runner
# =============================================================================

def harvest_mit_gains_np(vdir: Path, cache_npz: Path, n_tokens: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 4-stream Hyper-Connection write gains `(mit_4, mit_rms, mit_snorm)` from Half-A Vault."""
    from .hyper_vault import unpack_int8_g64_np

    if cache_npz.exists():
        z = np.load(cache_npz)
        out = (z["mit_4"].astype(np.float64), z["mit_rms"].astype(np.float64), z["mit_snorm"].astype(np.float64))
        z.close()
        return out

    meta = json.loads((vdir / "meta.json").read_text())
    n_A = int(meta["n_A"])
    idx = np.linspace(0, n_A - 1, int(n_tokens), dtype=np.int64)
    mit_4 = np.zeros((N_LAYERS, 4), dtype=np.float64)
    h_rms_4 = np.zeros((N_LAYERS, 4), dtype=np.float64)
    h_prev = None
    for li in range(N_LAYERS):
        d = np.load(vdir / f"L{li:02d}.npz")
        hn = unpack_int8_g64_np(d["h_next_q"][idx], d["h_next_s"][idx]).reshape(len(idx), 4, D_MODEL).astype(np.float64)
        ym = unpack_int8_g64_np(d["y_moe_q"][idx], d["y_moe_s"][idx]).astype(np.float64)
        d.close()
        h_rms_4[li] = np.sqrt(np.mean(hn * hn, axis=(0, 2)))
        if li == 0:
            ym_sq = max(float(np.sum(ym * ym)), 1e-12)
            for s in range(4):
                mit_4[0, s] = float(np.sum(hn[:, s, :] * ym) / ym_sq)
        else:
            X = np.stack([h_prev[:, 0, :], h_prev[:, 1, :], h_prev[:, 2, :], h_prev[:, 3, :], ym], axis=-1).reshape(-1, 5)
            G = X.T @ X + 1e-6 * np.eye(5)
            for s in range(4):
                mit_4[li, s] = float(np.linalg.solve(G, X.T @ hn[:, s, :].reshape(-1))[4])
        h_prev = hn

    mit_rms = np.sqrt(np.mean(mit_4 ** 2, axis=1))
    h_all_rms = np.sqrt(np.mean(h_rms_4 ** 2, axis=1))
    mit_snorm = np.sqrt(np.mean((mit_4 / np.maximum(h_rms_4, 1e-6)) ** 2, axis=1)) * h_all_rms
    np.savez_compressed(cache_npz, mit_4=mit_4.astype(np.float32), mit_rms=mit_rms.astype(np.float32), mit_snorm=mit_snorm.astype(np.float32))
    return mit_4, mit_rms, mit_snorm


def run_lab(
    *,
    out_tag: str = "hyper_mit_bridge_v1",
    ang_tag: str = "angular_parity_bridge_v1",
    vault_key: str = "vault_69babafcc456",
    bridge_rank: int = 128,
    n_fit_tokens: int = 4096,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .angular_parity_and_bridge_lab import OUT_DIR as ANG_OUT_DIR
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
    mit_npz = OUT_DIR / f"{out_tag}_mit.npz"
    vdir = VAULT_ROOT / vault_key
    vmeta = json.loads((vdir / "meta.json").read_text())
    n_A, n_valid = int(vmeta["n_A"]), int(vmeta["n_valid"])

    # 1. Exact 4-stream Hyper-Connection write gains + Angular Displacement
    print("\n================ PART 1: EXACT HYPER-CONNECTION `mit` WRITE GAINS (40L) ================", flush=True)
    mit_4, mit_rms, mit_snorm = harvest_mit_gains_np(vdir, mit_npz)
    az = np.load(ANG_OUT_DIR / f"{ang_tag}_angular.npz")
    S_ang = az["S_ang"].astype(np.float64)
    az.close()

    S_mit_frob = S_ang * (mit_rms[:, None] ** 2)
    S_mit_snorm = S_ang * (mit_snorm[:, None] ** 2)

    def _gmask(score_le: np.ndarray, frac: float) -> np.ndarray:
        k = int(round(float(frac) * N_LAYERS * N_EXPERTS))
        m = np.zeros(N_LAYERS * N_EXPERTS, dtype=bool)
        m[np.argsort(-score_le.ravel(), kind="mergesort")[:k]] = True
        return m.reshape(N_LAYERS, N_EXPERTS)

    for nm, sc, fr in [
        ("MitFrob_f55", S_mit_frob, 0.55),
        ("MitFrob_f35", S_mit_frob, 0.35),
        ("MitFrob_f25", S_mit_frob, 0.25),
        ("MitSNorm_f55", S_mit_snorm, 0.55),
        ("MitSNorm_f35", S_mit_snorm, 0.35),
    ]:
        mm = _gmask(sc, fr)
        bands = [round(float(mm[a:b].mean() * 256), 1) for a, b in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]]
        print(f"  {nm:14s}: bands={bands} | L06={int(mm[6].sum()):3d} L14={int(mm[14].sum()):3d} L38={int(mm[38].sum()):3d} L39={int(mm[39].sum()):3d}", flush=True)

    # 2. Load 35B parent on Metal & install _GatedBridgeMaskMLP
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model
    wrappers: List[_GatedBridgeMaskMLP] = []
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
        w = _GatedBridgeMaskMLP(parent_mlps[li])
        net.layers[li].mlp = w
        wrappers.append(w)

    def _apply(mask_le: np.ndarray, bridges: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None) -> None:
        for li in range(N_LAYERS):
            wrappers[li].set_state(mask_le[li], bridge=(bridges[li] if bridges is not None else None))

    # 1-token warmup to prevent lazy-memory OOM heuristic
    _apply(np.ones((N_LAYERS, N_EXPERTS), dtype=bool), None)
    _w = e.model(mx.array([[1, 2]], dtype=mx.int32))
    mx.eval(_w)
    del _w
    mx.clear_cache()

    payload: Dict[str, Any] = dict(
        tag=out_tag,
        wall_s=0.0,
        track_a_pure_mit=[],
        bridge_r2_B={},
        track_b_gated_bridge=[],
        v12_promotions=[],
    )

    # -------------------------------------------------------------------------
    # PART 2: Track A — Pure 1-Line `S_ang * mit^2` (`zero_out`, ZERO Bridges!)
    # -------------------------------------------------------------------------
    print("\n================ PART 2: TRACK A — PURE 1-LINE `S_ang * mit^2` (`zero_out`, 0 BRIDGES) ================", flush=True)
    track_a_specs: List[Tuple[str, np.ndarray]] = [
        ("M1_MitFrob_f55_19p7B",  _gmask(S_mit_frob, 0.55)),
        ("M2_MitFrob_f45_16p4B",  _gmask(S_mit_frob, 0.45)),
        ("M3_MitFrob_f35_13p2B",  _gmask(S_mit_frob, 0.35)),
        ("M4_MitFrob_f25_10p0B",  _gmask(S_mit_frob, 0.25)),
        ("M5_MitFrob_f18_7p7B",   _gmask(S_mit_frob, 0.18)),
        ("M6_MitSNorm_f55_19p7B", _gmask(S_mit_snorm, 0.55)),
        ("M7_MitSNorm_f35_13p2B", _gmask(S_mit_snorm, 0.35)),
    ]
    arm_store: Dict[str, Tuple[np.ndarray, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]], Dict[str, Any]]] = {}

    for name, mask_le in track_a_specs:
        t0 = time.monotonic()
        _apply(mask_le, None)
        params = compute_exact_untouched_params_B(mask_le)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        ws = round(time.monotonic() - t0, 2)
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        fails = [pid for pid, r in micro["rows"].items() if not r["ok"]]
        row = dict(
            name=name, params=params, micro_total=micro["total"], micro_num=m_num,
            micro_by_axis=micro["by_axis"], self_prior_gap=micro.get("self_prior_gap"),
            micro_fails=fails, trivia_leaks=triv["leaks"], trivia_num=t_num,
            trivia_rows=triv["rows"], wall_s=ws,
        )
        payload["track_a_pure_mit"].append(row)
        arm_store[name] = (mask_le, None, params)
        print(
            f"  [{name:28s}] {params['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={fails} ({ws:.1f}s)",
            flush=True,
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))
        mx.clear_cache()

    # Pick winning mit law (`MitFrob` vs `MitSNorm`) based on f=0.55 & f=0.35!
    frob_score = payload["track_a_pure_mit"][0]["micro_num"] + payload["track_a_pure_mit"][2]["micro_num"]
    snorm_score = payload["track_a_pure_mit"][5]["micro_num"] + payload["track_a_pure_mit"][6]["micro_num"]
    win_tag, S_win = ("MitSNorm", S_mit_snorm) if snorm_score > frob_score else ("MitFrob", S_mit_frob)
    print(f"\n>>> Winning Hyper-Connection Law for Track B Bridges: {win_tag} (frob={frob_score} vs snorm={snorm_score}) <<<", flush=True)

    # -------------------------------------------------------------------------
    # PART 3: Track B — Closed-Form Router-Gated Low-Rank + Mean Bridge (`+0.042B`!)
    # -------------------------------------------------------------------------
    print(f"\n================ PART 3: TRACK B — ROUTER-GATED BRIDGE (r={bridge_rank}, +0.042B, Fit Half-A -> Eval Half-B) ================", flush=True)
    bridge_fracs = [(0.35, "13p3B"), (0.25, "10p0B"), (0.18, "7p8B")]
    bridge_masks = {fr: _gmask(S_win, fr) for fr, _ in bridge_fracs}
    bridges_by_fr: Dict[float, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {fr: [] for fr, _ in bridge_fracs}
    r2_diag_layers = {0, 6, 14, 18, 22, 26, 38, 39}
    payload["bridge_r2_B"] = {str(fr): {} for fr, _ in bridge_fracs}

    idx_A = np.linspace(0, n_A - 1, int(n_fit_tokens), dtype=np.int64)
    idx_B = np.linspace(n_A, n_valid - 1, 2048, dtype=np.int64)
    bs = 256
    tb_fit = time.monotonic()

    for li in range(N_LAYERS):
        vz = np.load(vdir / f"L{li:02d}.npz")
        XA = unpack_int8_g64_np(vz["x_q"][idx_A], vz["x_s"][idx_A]).astype(np.float32)
        t8i_A, t8w_A = vz["top8_idx"][idx_A].astype(np.int64), vz["top8_w"][idx_A].astype(np.float32)
        do_diag = li in r2_diag_layers
        if do_diag:
            XB = unpack_int8_g64_np(vz["x_q"][idx_B], vz["x_s"][idx_B]).astype(np.float32)
            t8i_B, t8w_B = vz["top8_idx"][idx_B].astype(np.int64), vz["top8_w"][idx_B].astype(np.float32)
        vz.close()

        # Compute per-slot expert outputs ONCE on Half-A (and Half-B on diag layers) for all 3 fracs!
        mlp = parent_mlps[li]
        MA_by_fr = {fr: np.zeros_like(XA, dtype=np.float32) for fr, _ in bridge_fracs}
        for s0 in range(0, len(XA), bs):
            s1 = min(s0 + bs, len(XA))
            xm = mx.array(XA[s0:s1], dtype=mx.bfloat16)
            im = mx.array(t8i_A[s0:s1], dtype=mx.uint32)
            ym = mlp.switch_mlp(xm, im).astype(mx.float32)
            mx.eval(ym)
            y_np = np.asarray(ym, dtype=np.float32)
            w_np = t8w_A[s0:s1]
            for fr, _ in bridge_fracs:
                dm = (~bridge_masks[fr][li])[t8i_A[s0:s1]].astype(np.float32)
                MA_by_fr[fr][s0:s1] = np.sum(y_np * (w_np * dm)[:, :, None], axis=1)
            del xm, im, ym

        MB_by_fr = {}
        if do_diag:
            MB_by_fr = {fr: np.zeros_like(XB, dtype=np.float32) for fr, _ in bridge_fracs}
            for s0 in range(0, len(XB), bs):
                s1 = min(s0 + bs, len(XB))
                xm = mx.array(XB[s0:s1], dtype=mx.bfloat16)
                im = mx.array(t8i_B[s0:s1], dtype=mx.uint32)
                ym = mlp.switch_mlp(xm, im).astype(mx.float32)
                mx.eval(ym)
                y_np = np.asarray(ym, dtype=np.float32)
                w_np = t8w_B[s0:s1]
                for fr, _ in bridge_fracs:
                    dm = (~bridge_masks[fr][li])[t8i_B[s0:s1]].astype(np.float32)
                    MB_by_fr[fr][s0:s1] = np.sum(y_np * (w_np * dm)[:, :, None], axis=1)
                del xm, im, ym
        mx.clear_cache()

        for fr, _ in bridge_fracs:
            A_r, B_r, mu = fit_router_gated_bridge_np(
                XA, MA_by_fr[fr], t8i_A, t8w_A, bridge_masks[fr][li], rank=bridge_rank
            )
            bridges_by_fr[fr].append((A_r, B_r, mu))
            if do_diag:
                ev = eval_router_gated_bridge_np(XB, MB_by_fr[fr], t8i_B, t8w_B, bridge_masks[fr][li], A_r, B_r, mu)
                payload["bridge_r2_B"][str(fr)][f"L{li:02d}"] = ev
        if do_diag:
            s_diag = " | ".join(
                f"f={fr:.2f}: R2_mu={payload['bridge_r2_B'][str(fr)][f'L{li:02d}']['r2_B_mu_only']:+.3f} "
                f"R2_all={payload['bridge_r2_B'][str(fr)][f'L{li:02d}']['r2_B_gated_all']:+.3f}"
                for fr, _ in bridge_fracs
            )
            print(f"  L{li:02d} held-out Half-B: {s_diag}", flush=True)
        del XA, MA_by_fr
        if do_diag:
            del XB, MB_by_fr
        gc.collect()
    print(f"  [All 40L x 3 Router-Gated Bridges fitted in {time.monotonic() - tb_fit:.1f}s!]", flush=True)

    # Evaluate Track B LIVE on 18-probe Microscope + 6 Trivia!
    bridge_extra_B = round((N_LAYERS * (2 * D_MODEL * bridge_rank + N_EXPERTS * D_MODEL)) / 1e9, 4)
    for bi, (fr, sz_tag) in enumerate(bridge_fracs, 1):
        name = f"B{bi}_{win_tag}_f{int(round(fr*100))}_GatedBridge_{sz_tag}"
        mask_le = bridge_masks[fr]
        br_list = bridges_by_fr[fr]
        t0 = time.monotonic()
        _apply(mask_le, br_list)
        params = dict(compute_exact_untouched_params_B(mask_le))
        params["bridge_B"] = bridge_extra_B
        params["total_B"] = round(float(params["total_B"]) + bridge_extra_B, 4)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        ws = round(time.monotonic() - t0, 2)
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        fails = [pid for pid, r in micro["rows"].items() if not r["ok"]]
        row = dict(
            name=name, params=params, micro_total=micro["total"], micro_num=m_num,
            micro_by_axis=micro["by_axis"], self_prior_gap=micro.get("self_prior_gap"),
            micro_fails=fails, trivia_leaks=triv["leaks"], trivia_num=t_num,
            trivia_rows=triv["rows"], wall_s=ws,
        )
        payload["track_b_gated_bridge"].append(row)
        arm_store[name] = (mask_le, br_list, params)
        print(
            f"  [{name:38s}] {params['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={fails} ({ws:.1f}s)",
            flush=True,
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))
        mx.clear_cache()

    # -------------------------------------------------------------------------
    # PART 4: Automatic Full `V1-V12` Verbatim Transcript Promotion (`B=3` waves, 2048-tok cap!)
    # -------------------------------------------------------------------------
    print("\n================ PART 4: FULL V1-V12 VERBATIM TRANSCRIPTS (TOP PARITY + SMALLEST WINNER) ================", flush=True)
    all_rows_eval = payload["track_a_pure_mit"] + payload["track_b_gated_bridge"]
    ranked = sorted(all_rows_eval, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))
    promo_names = [ranked[0]["name"]]
    # Also promote best <= 14B candidate if >= 14/18 and distinct from #1!
    comp_cands = [r for r in all_rows_eval if r["params"]["total_B"] <= 14.0 and r["micro_num"] >= 14 and r["name"] != promo_names[0]]
    if comp_cands:
        best_c = sorted(comp_cands, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))[0]
        promo_names.append(best_c["name"])
    elif len(ranked) > 1 and ranked[1]["micro_num"] >= 15:
        promo_names.append(ranked[1]["name"])

    all_tids = [t["id"] for t in build_caveman_suite_v2()]
    for cname in promo_names:
        mask_le, br_list, pinfo = arm_store[cname]
        print(f"\n>>> PROMOTING {cname} ({pinfo['total_B']:.2f}B) <<<", flush=True)
        _apply(mask_le, br_list)
        tv = time.monotonic()
        v_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            wave_ids = all_tids[w0 : w0 + 3]
            res_w = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_V12_{cname}_w{w0 // 3}",
                model_label=cname,
                task_ids=wave_ids,
                max_turns=10,
                max_step_tokens=2048,
                enable_mtp_tail=False,
            )
            v_rows.extend(res_w["rows"])
            mx.clear_cache()
        v12_sum = summarize_caveman_rows(v_rows)
        v12_aud = audit_real_v12_passes({"rows": v_rows})
        v_wall = round(time.monotonic() - tv, 2)
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{cname}] ({v12_sum['score_str']} auto, {v_wall:.1f}s) ---", flush=True)
        for ex in v12_aud["excerpts"]:
            st = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(f"  [{ex['id']:28s}] {st:32s} turns={ex['turns']} stop={ex['stop']:17s} | {ex['verify_detail']}", flush=True)
            if not ex["passed"] or ex["stop"] != "eos":
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)
        payload["v12_promotions"].append(
            dict(name=cname, params=pinfo, wall_s=v_wall, v12_summary=v12_sum, v12_audit=v12_aud)
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    print(f"\n[Hyper-Connection Mit & Gated Bridge Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", default="hyper_mit_bridge_v1")
    ap.add_argument("--bridge-rank", type=int, default=128)
    ap.add_argument("--n-fit-tokens", type=int, default=4096)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_lab(out_tag=args.tag, bridge_rank=args.bridge_rank, n_fit_tokens=args.n_fit_tokens)


if __name__ == "__main__":
    main()
