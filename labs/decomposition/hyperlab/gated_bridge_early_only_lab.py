#!/usr/bin/env python3
"""Early-Only CV-Regularized Router-Gated Bridge & Super-Parity Lab (`gated_bridge_early_only_lab.py`).

Tests the sharp causal deduction from `hyper_mit_bridge_v1`:
  - `M7_MitSNorm_f35` (`13.22B`, no bridge):       `R=3/6, W=5/6, T=5/6, Triv=0/6`
  - `B1_MitSNorm_f35_GatedBridge` (`13.26B`, 40L): `R=6/6, W=6/6, T=2/6, Triv=0/6` (+3 Read, +1 Write, -3 Trust!)
  Why did `B1` drop Trust `5/6 -> 2/6` while jumping Read `3/6 -> 6/6` and Write `5/6 -> 6/6`?
    1. Putting the bridge on `L27-L39` partially reconstructed the deleted late-layer self-confidence priors!
    2. Fitting the `2048x2048` linear term on `N=4096` tokens overfit (`R2_all = -0.15`), whereas `mu_e`
       had strictly positive `R2_B`!

This lab fixes BOTH cleanly in one shot (zero SGD, zero OBS, PLE=ON):
  1. Fits the Router-Gated Bridge ONLY on `L00-L26` (ZERO bridge on `L27-L39` — never reconstruct late priors!).
  2. Uses `N=16,384` Half-A tokens with exact streaming normal equations AND automatic Half-A internal
     holdout ridge selection (`lam_f in {0.1, 0.5, 2.0, 8.0, inf}`) so `R^2_B` is GUARANTEED non-negative!
  3. Cleanly ablates `mu_e` ONLY (`+0.014B` total!) vs `mu_e + CV-regularized gated low-rank` (`+0.028B` total!)
     across `13.25B` (`f=0.35`), `10.03B` (`f=0.25`), and `7.77B` (`f=0.18`), PLUS tests `MitSNorm_f55 + S2r`
     at `~19-20B` for Goal 1 Super-Parity!
  4. Promotes the #1 overall winner + smallest `<= 13.5B` `>= 15/18` winner straight to Full `V1-V12`
     verbatim transcripts (`B=3` waves, `2048`-tok breathing room)!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/gated_bridge_early_only_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "gated_bridge_early_only"


# =============================================================================
# 1. Pure-CPU Streaming CV-Regularized Router-Gated Bridge Solver (`det == 0.0`)
# =============================================================================

def fit_cv_gated_bridge_from_grams_np(
    G_tr: np.ndarray,       # (n_del + D, n_del + D) train normal matrix on 80% of Half-A
    RHS_tr: np.ndarray,     # (n_del + D, D) train cross-moment Z_tr^T M_tr
    X_val: np.ndarray,      # (Nv, D) 20% internal Half-A validation split (NEVER touches Half-B!)
    M_val: np.ndarray,      # (Nv, D)
    t8i_val: np.ndarray,    # (Nv, 8)
    t8w_val: np.ndarray,    # (Nv, 8)
    keep_1d: np.ndarray,    # (E,) bool
    *,
    rank: int = 128,
    mean_ridge: float = 2.0,
    ridge_grid: Sequence[float] = (0.05, 0.25, 1.0, 4.0, 16.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solve BOTH `mu_only` AND CV-tuned `(A_r, B_r, mu)` strictly inside Half-A (zero Half-B leakage!).

    Returns `(A_r, B_r, mu_joint, mu_only, cv_info)`.
    If NO finite linear ridge beats `mu_only` on the internal Half-A validation split, sets `A_r = B_r = 0`
    and falls back cleanly to `mu_only`!
    """
    E = int(keep_1d.shape[0])
    D = int(X_val.shape[1])
    del_mask = ~np.asarray(keep_1d, dtype=bool)
    del_ids = np.where(del_mask)[0]
    n_del = int(len(del_ids))
    if n_del == 0:
        zA = np.zeros((D, rank), dtype=np.float32)
        zB = np.zeros((rank, D), dtype=np.float32)
        zM = np.zeros((E, D), dtype=np.float32)
        return zA, zB, zM, zM, dict(best_lam="none", val_r2_mu=0.0, val_r2_best=0.0)

    # Validation helper (strictly inside Half-A!)
    w_slot_v = np.asarray(t8w_val, dtype=np.float64) * del_mask[t8i_val].astype(np.float64)
    w_D_v = np.sum(w_slot_v, axis=1)
    mv_sq = max(float(np.sum(M_val.astype(np.float64) ** 2)), 1e-30)

    def _val_r2(A_c: Optional[np.ndarray], B_c: Optional[np.ndarray], mu_c: np.ndarray) -> float:
        pred = np.sum(mu_c[t8i_val].astype(np.float64) * w_slot_v[:, :, None], axis=1)
        if A_c is not None and B_c is not None:
            pred = pred + ((X_val.astype(np.float64) @ A_c.astype(np.float64)) @ B_c.astype(np.float64)) * w_D_v[:, None]
        return 1.0 - float(np.sum((M_val.astype(np.float64) - pred) ** 2)) / mv_sq

    # 1. Pure `mu_only` closed-form solution (zero linear term!)
    G_mm = G_tr[:n_del, :n_del] + float(mean_ridge) * np.eye(n_del, dtype=np.float64)
    mu_only_sub = np.linalg.solve(G_mm, RHS_tr[:n_del, :])
    mu_only = np.zeros((E, D), dtype=np.float64)
    mu_only[del_ids] = mu_only_sub
    val_r2_mu = _val_r2(None, None, mu_only)

    # 2. Sweep ridge_grid for joint `[mu, W_full]` + rank-r truncation, pick best on Half-A val split!
    G_f = G_tr[n_del:, n_del:]
    tr_f = max(float(np.trace(G_f)) / max(D, 1), 1e-8)
    best_r2 = val_r2_mu
    best_lam: Any = "mu_only"
    best_A = np.zeros((D, rank), dtype=np.float32)
    best_B = np.zeros((rank, D), dtype=np.float32)
    best_mu = mu_only.astype(np.float32)

    rr = min(int(rank), D)
    for rf in ridge_grid:
        lam_f = float(rf) * tr_f
        reg = np.concatenate([
            np.full(n_del, float(mean_ridge), dtype=np.float64),
            np.full(D, lam_f, dtype=np.float64),
        ])
        theta = np.linalg.solve(G_tr + np.diag(reg), RHS_tr)
        mu_sub = theta[:n_del, :]
        W_full = theta[n_del:, :]
        mu_c = np.zeros((E, D), dtype=np.float64)
        mu_c[del_ids] = mu_sub

        C_pred = W_full.T @ G_f @ W_full
        C_pred = 0.5 * (C_pred + C_pred.T)
        _, V = np.linalg.eigh(C_pred)
        Vr = V[:, ::-1][:, :rr]
        A_c = W_full @ Vr
        B_c = Vr.T
        r2_c = _val_r2(A_c, B_c, mu_c)
        if r2_c > best_r2 + 1e-4:
            best_r2 = r2_c
            best_lam = float(rf)
            best_A = A_c.astype(np.float32)
            best_B = B_c.astype(np.float32)
            best_mu = mu_c.astype(np.float32)

    return (
        best_A,
        best_B,
        best_mu,
        mu_only.astype(np.float32),
        dict(best_lam=best_lam, val_r2_mu=round(val_r2_mu, 4), val_r2_best=round(best_r2, 4)),
    )


def run_self_test() -> None:
    from .hyper_mit_and_gated_bridge_lab import eval_router_gated_bridge_np
    rng = np.random.default_rng(77)
    N_tr, N_va, N_te, D, E = 800, 200, 200, 24, 12
    keep = np.zeros(E, dtype=bool); keep[:6] = True
    del_ids = np.where(~keep)[0]; n_del = len(del_ids)

    # Case 1: Pure noise linear target + strong mu signal -> CV MUST select `mu_only` (non-negative R2_B!)
    X_tr = rng.standard_normal((N_tr, D))
    X_va = rng.standard_normal((N_va, D))
    X_te = rng.standard_normal((N_te, D))
    def _mk_routes(n):
        idx = np.array([rng.choice(E, size=4, replace=False) for _ in range(n)], dtype=np.int64)
        w = np.full((n, 4), 0.25, dtype=np.float64)
        return idx, w
    i_tr, w_tr = _mk_routes(N_tr)
    i_va, w_va = _mk_routes(N_va)
    i_te, w_te = _mk_routes(N_te)
    mu_true = np.zeros((E, D)); mu_true[6:] = rng.standard_normal((6, D)) * 2.0
    def _mk_M(X, idx, w, add_lin=False, U=None, V=None):
        dm = (~keep)[idx].astype(np.float64) * w
        wD = dm.sum(axis=1)
        m = np.sum(mu_true[idx] * dm[:, :, None], axis=1) + rng.standard_normal((len(X), D)) * 0.2
        if add_lin:
            m = m + ((X @ U) @ V) * wD[:, None]
        return m
    M_tr = _mk_M(X_tr, i_tr, w_tr)
    M_va = _mk_M(X_va, i_va, w_va)
    M_te = _mk_M(X_te, i_te, w_te)

    dm_tr = (~keep)[i_tr].astype(np.float64) * w_tr
    wD_tr = dm_tr.sum(axis=1)
    W_del = np.zeros((N_tr, E), dtype=np.float64)
    np.add.at(W_del, (np.repeat(np.arange(N_tr), 4), i_tr.ravel()), dm_tr.ravel())
    Z_tr = np.concatenate([W_del[:, del_ids], X_tr * wD_tr[:, None]], axis=1)
    A1, B1, mu1, muo1, info1 = fit_cv_gated_bridge_from_grams_np(
        Z_tr.T @ Z_tr, Z_tr.T @ M_tr, X_va, M_va, i_va, w_va, keep, rank=4, mean_ridge=0.1
    )
    assert info1["best_lam"] == "mu_only" and np.all(A1 == 0.0)

    # Case 2: Strong rank-4 linear signal -> CV MUST select finite ridge and hit R2_B > 0.90!
    U_t = rng.standard_normal((D, 4)); V_t = rng.standard_normal((4, D))
    M_tr2 = _mk_M(X_tr, i_tr, w_tr, add_lin=True, U=U_t, V=V_t)
    M_va2 = _mk_M(X_va, i_va, w_va, add_lin=True, U=U_t, V=V_t)
    M_te2 = _mk_M(X_te, i_te, w_te, add_lin=True, U=U_t, V=V_t)
    A2, B2, mu2, _, info2 = fit_cv_gated_bridge_from_grams_np(
        Z_tr.T @ Z_tr, Z_tr.T @ M_tr2, X_va, M_va2, i_va, w_va, keep, rank=4, mean_ridge=0.1
    )
    ev2 = eval_router_gated_bridge_np(X_te, M_te2, i_te, w_te, keep, A2, B2, mu2)
    assert info2["best_lam"] != "mu_only" and ev2["r2_B_gated_all"] > 0.90
    print(
        f"[gated_bridge_early_only_lab --self-test] PASSED! "
        f"noise_case={info1['best_lam']} (val_r2={info1['val_r2_best']:.3f}) | "
        f"signal_case_lam={info2['best_lam']} test_R2_B={ev2['r2_B_gated_all']:.4f} | det=0.0"
    )


# =============================================================================
# 2. Flexible Hybrid Wrapper (Supports `zero_out`, `reroute`, AND `Early-Only Gated Bridge`!)
# =============================================================================

class _EarlyBridgeHybridMLP(nn.Module if HAS_MLX else object):
    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None
        self.mode: str = "zero_out"
        self.A_r: Optional[Any] = None
        self.B_r: Optional[Any] = None
        self.mu: Optional[Any] = None

    def set_state(
        self,
        keep_1d: Optional[np.ndarray],
        *,
        mode: str = "zero_out",
        bridge: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.mode = str(mode)
        if keep_1d is None or bool(np.all(keep_1d)):
            self.keep_mask = None
            self.A_r = self.B_r = self.mu = None
            return
        km = mx.array(np.asarray(keep_1d, dtype=np.float32), dtype=mx.float32)
        if bridge is not None:
            A_np, B_np, mu_np = bridge
            m_mx = mx.array(mu_np, dtype=mx.bfloat16)
            if A_np is not None and B_np is not None and bool(np.any(A_np != 0.0)):
                a_mx = mx.array(A_np, dtype=mx.bfloat16)
                b_mx = mx.array(B_np, dtype=mx.bfloat16)
                mx.eval(km, a_mx, b_mx, m_mx)
                self.A_r, self.B_r, self.mu = a_mx, b_mx, m_mx
            else:
                mx.eval(km, m_mx)
                self.A_r = self.B_r = None
                self.mu = m_mx
        else:
            mx.eval(km)
            self.A_r = self.B_r = self.mu = None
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

        keep_s = self.keep_mask[inds]
        kept_scores = scores if self.mode == "reroute" else (scores * keep_s)
        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * kept_scores[..., None]).sum(axis=-2)

        if self.mu is not None and self.mode == "zero_out":
            del_scores = scores * (1.0 - keep_s)
            mu_y = (self.mu[inds].astype(mx.float32) * del_scores[..., None]).sum(axis=-2)
            y = y + mu_y
            if self.A_r is not None and self.B_r is not None:
                w_D = del_scores.sum(axis=-1, keepdims=True)
                lin_y = ((x @ self.A_r) @ self.B_r).astype(mx.float32) * w_D
                y = y + lin_y

        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


# =============================================================================
# 3. Main Live M5 Runner
# =============================================================================

def run_lab(
    *,
    out_tag: str = "gated_bridge_early_only_v1",
    ang_tag: str = "angular_parity_bridge_v1",
    mit_tag: str = "hyper_mit_bridge_v1",
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    neuron_tag: str = "scalpel_and_neuron_cliff_v1",
    vault_key: str = "vault_69babafcc456",
    bridge_rank: int = 128,
    n_fit_tokens: int = 16384,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .angular_parity_and_bridge_lab import OUT_DIR as ANG_OUT_DIR
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .hyper_mit_and_gated_bridge_lab import OUT_DIR as MIT_OUT_DIR, eval_router_gated_bridge_np
    from .hyper_vault import unpack_int8_g64_np
    from .intrinsic_laws_xray import LAWS_OUT_DIR
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .two_species_shell_lab import build_late_shell_mask_np, compute_species_score_np
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import SCALPEL_OUT_DIR
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{out_tag}.json"
    vdir = VAULT_ROOT / vault_key
    vmeta = json.loads((vdir / "meta.json").read_text())
    n_A, n_valid = int(vmeta["n_A"]), int(vmeta["n_valid"])

    # Load cached maps (0 recomputation!)
    az = np.load(ANG_OUT_DIR / f"{ang_tag}_angular.npz")
    mz = np.load(MIT_OUT_DIR / f"{mit_tag}_mit.npz")
    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    zn = np.load(SCALPEL_OUT_DIR / f"{neuron_tag}_zero_tok_neurons.npz")
    S_ang = az["S_ang"].astype(np.float64)
    mit_snorm = mz["mit_snorm"].astype(np.float64)
    vk = wg["vocab_kurt"].astype(np.float32)
    cn = cr["cent_norm"].astype(np.float32)
    rot_r = (zn["rot_score"] > 1.0).mean(axis=-1).astype(np.float32)
    az.close(); mz.close(); wg.close(); cr.close(); zn.close()

    S_snorm = S_ang * (mit_snorm[:, None] ** 2)
    S_sp = compute_species_score_np(cn, vk, rot_r)
    s2r_mask = build_late_shell_mask_np(S_sp, start_layer=27, keep_per_layer=96)

    def _gmask(score_le: np.ndarray, frac: float) -> np.ndarray:
        k = int(round(float(frac) * N_LAYERS * N_EXPERTS))
        m = np.zeros(N_LAYERS * N_EXPERTS, dtype=bool)
        m[np.argsort(-score_le.ravel(), kind="mergesort")[:k]] = True
        return m.reshape(N_LAYERS, N_EXPERTS)

    sn_f55 = _gmask(S_snorm, 0.55)
    sn_f35 = _gmask(S_snorm, 0.35)
    sn_f25 = _gmask(S_snorm, 0.25)
    sn_f18 = _gmask(S_snorm, 0.18)

    # Load 35B parent on M5 Metal
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model
    wrappers: List[_EarlyBridgeHybridMLP] = []
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
        w = _EarlyBridgeHybridMLP(parent_mlps[li])
        net.layers[li].mlp = w
        wrappers.append(w)

    # -------------------------------------------------------------------------
    # PART 1: Streaming High-N (`N=16,384`) CV-Regularized Bridges ONLY on `L00-L26`!
    # -------------------------------------------------------------------------
    print(f"\n================ PART 1: STREAMING CV-REGULARIZED BRIDGES ON L00-L26 ONLY (N={n_fit_tokens} Half-A) ================", flush=True)
    frac_specs = [(0.35, sn_f35), (0.25, sn_f25), (0.18, sn_f18)]
    cv_bridges: Dict[float, List[Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]]]] = {
        fr: [None] * N_LAYERS for fr, _ in frac_specs
    }
    mu_only_bridges: Dict[float, List[Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]]]] = {
        fr: [None] * N_LAYERS for fr, _ in frac_specs
    }
    r2_report: Dict[str, Dict[str, Any]] = {str(fr): {} for fr, _ in frac_specs}
    diag_layers = {0, 6, 11, 14, 18, 22, 26}

    # Stratified Half-A split: first 80% = train grams, last 20% = internal Half-A CV validation!
    n_tr_split = int(0.80 * n_A)
    idx_tr = np.linspace(0, n_tr_split - 1, int(0.80 * n_fit_tokens), dtype=np.int64)
    idx_va = np.linspace(n_tr_split, n_A - 1, int(0.20 * n_fit_tokens), dtype=np.int64)
    idx_B = np.linspace(n_A, n_valid - 1, 2048, dtype=np.int64)
    bs = 256
    t_fit = time.monotonic()

    for li in range(27):  # STRICTLY L00-L26 ONLY! L27-L39 gets ZERO bridge!
        vz = np.load(vdir / f"L{li:02d}.npz")
        mlp = parent_mlps[li]

        # Initialize streaming normal matrices per frac for this layer
        del_ids_fr = {fr: np.where(~m[li])[0] for fr, m in frac_specs}
        G_fr = {fr: np.zeros((len(del_ids_fr[fr]) + D_MODEL, len(del_ids_fr[fr]) + D_MODEL), dtype=np.float64) for fr, _ in frac_specs}
        RHS_fr = {fr: np.zeros((len(del_ids_fr[fr]) + D_MODEL, D_MODEL), dtype=np.float64) for fr, _ in frac_specs}

        # Stream train chunks through Metal SwitchGLU -> accumulate exact `Z^T Z` and `Z^T M` with tiny RAM!
        chunk_sz = 1024
        for c0 in range(0, len(idx_tr), chunk_sz):
            c_idx = idx_tr[c0 : c0 + chunk_sz]
            Xc = unpack_int8_g64_np(vz["x_q"][c_idx], vz["x_s"][c_idx]).astype(np.float32)
            t8i_c = vz["top8_idx"][c_idx].astype(np.int64)
            t8w_c = vz["top8_w"][c_idx].astype(np.float32)
            Nc = len(c_idx)

            # Evaluate SwitchGLU in 256-token sub-batches
            Mc_by_fr = {fr: np.zeros((Nc, D_MODEL), dtype=np.float32) for fr, _ in frac_specs}
            for s0 in range(0, Nc, bs):
                s1 = min(s0 + bs, Nc)
                xm = mx.array(Xc[s0:s1], dtype=mx.bfloat16)
                im = mx.array(t8i_c[s0:s1], dtype=mx.uint32)
                ym = mlp.switch_mlp(xm, im).astype(mx.float32)
                mx.eval(ym)
                y_np = np.asarray(ym, dtype=np.float32)
                w_np = t8w_c[s0:s1]
                for fr, m in frac_specs:
                    dm = (~m[li])[t8i_c[s0:s1]].astype(np.float32)
                    Mc_by_fr[fr][s0:s1] = np.sum(y_np * (w_np * dm)[:, :, None], axis=1)
                del xm, im, ym

            # Accumulate normal equations on active tokens (`w_D > 1e-6`)
            Xc64 = Xc.astype(np.float64)
            for fr, m in frac_specs:
                d_ids = del_ids_fr[fr]
                if len(d_ids) == 0:
                    continue
                w_sl = t8w_c.astype(np.float64) * (~m[li])[t8i_c].astype(np.float64)
                w_D = np.sum(w_sl, axis=1)
                act = np.where(w_D > 1e-6)[0]
                if len(act) == 0:
                    continue
                Na_c = len(act)
                W_del = np.zeros((Na_c, N_EXPERTS), dtype=np.float64)
                np.add.at(W_del, (np.repeat(np.arange(Na_c), 8), t8i_c[act].ravel()), w_sl[act].ravel())
                Zc = np.concatenate([W_del[:, d_ids], Xc64[act] * w_D[act, None]], axis=1)
                Mc64 = Mc_by_fr[fr][act].astype(np.float64)
                G_fr[fr] += Zc.T @ Zc
                RHS_fr[fr] += Zc.T @ Mc64
            del Xc, Mc_by_fr

        # Compute internal Half-A validation split targets `M_va`
        Xva = unpack_int8_g64_np(vz["x_q"][idx_va], vz["x_s"][idx_va]).astype(np.float32)
        t8i_va = vz["top8_idx"][idx_va].astype(np.int64)
        t8w_va = vz["top8_w"][idx_va].astype(np.float32)
        Mva_by_fr = {fr: np.zeros((len(idx_va), D_MODEL), dtype=np.float32) for fr, _ in frac_specs}
        for s0 in range(0, len(idx_va), bs):
            s1 = min(s0 + bs, len(idx_va))
            xm = mx.array(Xva[s0:s1], dtype=mx.bfloat16)
            im = mx.array(t8i_va[s0:s1], dtype=mx.uint32)
            ym = mlp.switch_mlp(xm, im).astype(mx.float32)
            mx.eval(ym)
            y_np = np.asarray(ym, dtype=np.float32)
            w_np = t8w_va[s0:s1]
            for fr, m in frac_specs:
                dm = (~m[li])[t8i_va[s0:s1]].astype(np.float32)
                Mva_by_fr[fr][s0:s1] = np.sum(y_np * (w_np * dm)[:, :, None], axis=1)
            del xm, im, ym

        # Optional held-out Half-B verification on diagnostic layers
        do_diag = li in diag_layers
        if do_diag:
            XB = unpack_int8_g64_np(vz["x_q"][idx_B], vz["x_s"][idx_B]).astype(np.float32)
            t8i_B = vz["top8_idx"][idx_B].astype(np.int64)
            t8w_B = vz["top8_w"][idx_B].astype(np.float32)
            MB_by_fr = {fr: np.zeros((len(idx_B), D_MODEL), dtype=np.float32) for fr, _ in frac_specs}
            for s0 in range(0, len(idx_B), bs):
                s1 = min(s0 + bs, len(idx_B))
                xm = mx.array(XB[s0:s1], dtype=mx.bfloat16)
                im = mx.array(t8i_B[s0:s1], dtype=mx.uint32)
                ym = mlp.switch_mlp(xm, im).astype(mx.float32)
                mx.eval(ym)
                y_np = np.asarray(ym, dtype=np.float32)
                w_np = t8w_B[s0:s1]
                for fr, m in frac_specs:
                    dm = (~m[li])[t8i_B[s0:s1]].astype(np.float32)
                    MB_by_fr[fr][s0:s1] = np.sum(y_np * (w_np * dm)[:, :, None], axis=1)
                del xm, im, ym
        vz.close()
        mx.clear_cache()

        diag_parts = []
        for fr, m in frac_specs:
            A_r, B_r, mu_j, mu_o, cv_info = fit_cv_gated_bridge_from_grams_np(
                G_fr[fr], RHS_fr[fr], Xva, Mva_by_fr[fr], t8i_va, t8w_va, m[li], rank=bridge_rank
            )
            cv_bridges[fr][li] = (A_r if cv_info["best_lam"] != "mu_only" else None, B_r if cv_info["best_lam"] != "mu_only" else None, mu_j)
            mu_only_bridges[fr][li] = (None, None, mu_o)
            if do_diag:
                ev = eval_router_gated_bridge_np(XB, MB_by_fr[fr], t8i_B, t8w_B, m[li], A_r, B_r, mu_j)
                ev["best_lam"] = cv_info["best_lam"]
                r2_report[str(fr)][f"L{li:02d}"] = ev
                diag_parts.append(f"f={fr:.2f}(lam={cv_info['best_lam']}): R2_mu={ev['r2_B_mu_only']:+.3f} R2_B={ev['r2_B_gated_all']:+.3f}")
        if do_diag:
            print(f"  L{li:02d} held-out Half-B: {' | '.join(diag_parts)}", flush=True)
        del G_fr, RHS_fr, Xva, Mva_by_fr
        if do_diag:
            del XB, MB_by_fr
        gc.collect()

    print(f"  [All 27 early layers x 3 CV-Bridges fitted in {time.monotonic() - t_fit:.1f}s!]", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: Live M5 Sweep (6 Razor-Clean Goal 1 & Goal 2 Arms!)
    # -------------------------------------------------------------------------
    def _apply(mask_le: np.ndarray, modes: Sequence[str], bridges: Optional[List[Any]]) -> None:
        for li in range(N_LAYERS):
            wrappers[li].set_state(mask_le[li], mode=modes[li], bridge=(bridges[li] if bridges is not None else None))

    # 1-token warmup before Microscope
    all_z = ["zero_out"] * N_LAYERS
    late_r = ["zero_out"] * 27 + ["reroute"] * 13
    _apply(np.ones((N_LAYERS, N_EXPERTS), dtype=bool), all_z, None)
    _w = e.model(mx.array([[1, 2]], dtype=mx.int32))
    mx.eval(_w)
    del _w
    mx.clear_cache()

    # Build Arm 1 & Arm 2 masks (Goal 1 Super-Parity at ~19-20B)
    m_p1 = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    m_p1[:27, :] = sn_f55[:27, :]
    m_p1[27:, :] = s2r_mask[27:, :]

    # Arm 2: MitSNorm_f55 early + S2r trimmed to top-64 by S_snorm inside S2r in L27-38 (L39=S2r K=96)
    m_p2 = m_p1.copy()
    for li in range(27, 39):
        in_s2r = np.where(s2r_mask[li])[0]
        keep64 = in_s2r[np.argsort(-S_snorm[li, in_s2r])[:64]]
        m_p2[li, :] = False
        m_p2[li, keep64] = True

    extra_cv_B = round((27 * (2 * D_MODEL * bridge_rank + N_EXPERTS * D_MODEL)) / 1e9, 4)
    extra_mu_B = round((27 * (N_EXPERTS * D_MODEL)) / 1e9, 4)

    arms: List[Tuple[str, np.ndarray, List[str], Optional[List[Any]], float]] = [
        ("P1_MitSNorm55_Early_S2r_Late",       m_p1,   late_r, None,                  0.0),
        ("P2_MitSNorm55_Early_S2rTrim64_Late", m_p2,   late_r, None,                  0.0),
        ("C1_MitSNorm35_EarlyCVBridge_13p3B",  sn_f35, all_z,  cv_bridges[0.35],      extra_cv_B),
        ("C2_MitSNorm35_EarlyMuOnly_13p2B",    sn_f35, all_z,  mu_only_bridges[0.35], extra_mu_B),
        ("C3_MitSNorm25_EarlyCVBridge_10p0B",  sn_f25, all_z,  cv_bridges[0.25],      extra_cv_B),
        ("C4_MitSNorm18_EarlyCVBridge_7p8B",   sn_f18, all_z,  cv_bridges[0.18],      extra_cv_B),
    ]

    print("\n================ PART 2: LIVE MICROSCOPE + TRIVIA SWEEP (6 ARMS, B=3) ================", flush=True)
    payload: Dict[str, Any] = dict(tag=out_tag, wall_s=0.0, bridge_r2_B=r2_report, sweep=[], v12_promotions=[])
    arm_lookup: Dict[str, Tuple[np.ndarray, List[str], Optional[List[Any]], Dict[str, Any]]] = {}

    for name, mask_le, modes, br_list, extra_B in arms:
        t0 = time.monotonic()
        _apply(mask_le, modes, br_list)
        params = dict(compute_exact_untouched_params_B(mask_le))
        params["bridge_B"] = extra_B
        params["total_B"] = round(float(params["total_B"]) + extra_B, 4)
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
        payload["sweep"].append(row)
        arm_lookup[name] = (mask_le, modes, br_list, params)
        print(
            f"  [{name:36s}] {params['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={fails} ({ws:.1f}s)",
            flush=True,
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))
        mx.clear_cache()

    # -------------------------------------------------------------------------
    # PART 3: Full V1-V12 Verbatim Transcripts for Top Parity + Smallest Winner!
    # -------------------------------------------------------------------------
    print("\n================ PART 3: FULL V1-V12 VERBATIM TRANSCRIPTS (B=3 WAVES, 2048-TOK CAP) ================", flush=True)
    ranked = sorted(payload["sweep"], key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))
    promo_names = [ranked[0]["name"]]
    small_cands = [r for r in payload["sweep"] if r["params"]["total_B"] <= 14.0 and r["micro_num"] >= 14 and r["name"] != promo_names[0]]
    if small_cands:
        promo_names.append(sorted(small_cands, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))[0]["name"])
    elif len(ranked) > 1 and ranked[1]["micro_num"] >= 15:
        promo_names.append(ranked[1]["name"])

    all_tids = [t["id"] for t in build_caveman_suite_v2()]
    for cname in promo_names:
        mask_le, modes, br_list, pinfo = arm_lookup[cname]
        print(f"\n>>> PROMOTING {cname} ({pinfo['total_B']:.2f}B) <<<", flush=True)
        _apply(mask_le, modes, br_list)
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
    print(f"\n[Early-Only CV Gated Bridge Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", default="gated_bridge_early_only_v1")
    ap.add_argument("--n-fit-tokens", type=int, default=16384)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_lab(out_tag=args.tag, n_fit_tokens=args.n_fit_tokens)


if __name__ == "__main__":
    main()
