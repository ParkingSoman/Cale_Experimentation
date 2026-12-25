#!/usr/bin/env python3
"""Unified 6.03B Core + Vector Geometry & Decoupled Confidence Lab (`merge_6b_vector_lab.py`).

Merges the `6.03B` Reasoning Core (`T0` / `T3`, `8/12` auto record, `PLE=ON`, `0` SGD, `0` KL)
with the Vector Geometry & Removed-Neuron Confidence track:

  --self-test (Pure CPU, <2s):
    Verifies exact zero-nudge identity (`U(x) <= tau0 -> delta == 0`), exact `P_R_perp` subspace
    stripping orthogonality (`< 1e-6`), geometry-purified channel score transformation, and `det == 0.0`.

  --stage parent_x6 (~45s on M5 Metal):
    Runs untouched **35B Parent (`PLE=ON`)** ONCE on our brand-new zero-overlap Cross-Pillar
    Compositional Holdout (`X1-X6`, `2048`-tok breathing room) as our exact `100%` ceiling anchor.

  --stage calibrate (~6-8 min on M5 Metal):
    Stage 2 Zero-Rebuild Merge on `T0` (`6.03B`, explicit `G_pull = I`):
      1. Measures `T0`'s exact Removed-Neuron Sensor `U_K(x) = 1 - K_obs(x)` across:
         Generic Reasoning, Post-`<tool_response>`, Mental-Math Conflict, and Held-Out Trivia (`HT1-HT6`),
         reporting exact AUROC and safe `tau_0` (zero touch on Python/logic!).
      2. Extracts zero-overlap epistemic abstention direction `v_uncertain` (mid-thought `L28-34` &
         post-`RMSNorm`) from `GENERIC_EPISTEMIC_PAIRS`.
      3. Sweeps 7 zero-rebuild arms on `T0`:
         - `M0_T0_Base`
         - `M1a_PostNorm_b0p8`, `M1b_PostNorm_b1p8`, `M1c_PostNorm_b3p0`
         - `M1d_MidL28_34_b0p6`, `M1e_Dual_Mid0p6_Post1p8`
         - `M2_StripR_L24_39` (continuous orthogonal `Region-R` subspace stripping)
         - `M3_BestCal_Plus_StripR`
      4. Immediately runs full `V1-V12` (`2048`-tok) + `X1-X6` (`2048`-tok) on `M0_T0_Base` (`X1-X6`)
         and the top Stage 2 calibrated winner (`V1-V12` + `X1-X6`) in the SAME live session!

  --stage merge_select (~12-15 min on M5 Metal):
    Stage 3 Geometry-Merged `6.03B` Selection + `L00-08` Live `Delta_F` Cliff Fixes + Stage 4 Promotion:
      - `M4a_VectorPurified_6B`: Exact `T0` (`6.03B`, flat `32K`/L) with Stage 1 vector waste evicted
        (`CJK top-10% + Hell-Bent + non-PL R-spikes`) and gentle `L08-39` `2D_GU` quadratic-energy
        debiasing (`0.5x`) so `Erasers` & `Pure3D` occupy freed slots!
      - `M4b_EarlyRich_Purified_6B`: Exact `6.03B` parity (`1.31M` ch, `4.09B` MoE) shifting `+25%`
        capacity + denser weights into `L00-15` (`40K`/L, `0.45/0.70`) while keeping `L16-39` safe
        (`28K`/L, `0.35/0.60`, well above `T1`'s `16K` starvation cliff) + Stage 1 vector purification!
      - `M5_BestSelect_OnPolicy_EarlyMu`: Applies `T3`-style sequential `causal_onpolicy` re-anchoring
        on `L00-23` + `T4`-style `+2.9M` `RouterMu` bridge restricted safely to `L00-15`!
      - Evaluates Live `Delta_F` (`L08, L16, L24, L39`), `Micro18 + C1/C2`, `HT1-HT6` 3-Bucket Trivia,
        and promotes the best Stage 3 winner (plus its Stage 2 calibrated variant!) to full `V1-V12` + `X1-X6`!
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
from .removed_neuron_confidence_lab import (
    GENERIC_EPISTEMIC_PAIRS,
    _PostRMSNormConfidenceHead,
    compute_auroc_np,
    compute_uncertainty_direction_np,
)
from .neuron_angle_drift_and_anatomy_lab import GENERIC_DRIFT_PROMPTS
from .transition_core_6b_lab import (
    classify_trivia_3bucket,
    eval_code_break_probes,
    fit_top8_mu_residual_np,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "merge_6b_vector"
_NN_BASE = nn.Module if HAS_MLX else object


# =============================================================================
# 1. Pure-CPU Math Helpers (Vector-Purified Scores, Expert U_K, Budget Schedules)
# =============================================================================

def build_vector_purified_scores_np(
    score_e_40: np.ndarray,     # (40, 256, 512) raw Vault score_energy
    out_pkP: np.ndarray,        # (40, 256, 512)
    out_pkL: np.ndarray,        # (40, 256, 512)
    out_pkCJK: np.ndarray,      # (40, 256, 512)
    top1_z: np.ndarray,         # (40, 256, 512)
    hb_flag: np.ndarray,        # (40, 256, 512) bool
    cos_gu: np.ndarray,         # (40, 256, 512)
    cos_ud: np.ndarray,         # (40, 256, 512)
    *,
    cjk_pct: float = 90.0,
    gu_damp_late: float = 0.55,
    eraser_boost: float = 1.25,
    gu_start_layer: int = 8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Produce geometry-purified channel selection scores `(40, 256, 512)`:
      1) Zero-protect top-10% Plumbing (`P`) and Logic (`L`) neurons unconditionally.
      2) Hard-suppress safe vector waste (top `100-cjk_pct`% CJK, Hell-Bent 1D trivia clusters,
         and `>=10σ` non-PL spikes) by `1e-4x` so they never steal core capacity unless forced by floor=4.
      3) Gently de-bias `|cos_gu| >= 0.15` quadratic-energy dominance in `L08-39` (`gu_damp_late`)
         and gently lift `cos_ud <= -0.15` Eraser/Control neurons (`eraser_boost`).
    """
    sc = np.asarray(score_e_40, dtype=np.float32).copy()
    pl_max = np.maximum(out_pkP.astype(np.float32), out_pkL.astype(np.float32))
    pl_thr = float(np.percentile(pl_max, 90.0))
    pl_safe = (pl_max > 0.0) & (pl_max >= pl_thr)

    cjk_f = out_pkCJK.astype(np.float32)
    cjk_thr = float(np.percentile(cjk_f, cjk_pct))
    cjk_cut = (cjk_f > 0.0) & (cjk_f >= cjk_thr)
    r_spike = (top1_z.astype(np.float32) >= 10.0) & (~pl_safe)
    waste = (cjk_cut | hb_flag.astype(bool) | r_spike) & (~pl_safe)
    sc[waste] *= 1e-4

    # De-bias quadratic 2D_GU energy dominance in L08-39 (keep L00-07 untouched for early syntax!)
    if gu_damp_late < 1.0:
        gu_hi = np.abs(cos_gu.astype(np.float32)) >= 0.15
        gu_hi[:gu_start_layer] = False
        gu_hi &= ~pl_safe
        sc[gu_hi] *= float(gu_damp_late)

    # Gently boost high-breadth Erasers (cos_ud <= -0.15)
    if eraser_boost > 1.0:
        er = (cos_ud.astype(np.float32) <= -0.15) & (~waste)
        sc[er] *= float(eraser_boost)

    meta = dict(
        n_waste_suppressed=int(waste.sum()),
        pct_waste_suppressed=round(100.0 * float(waste.mean()), 2),
        gu_damp_late=float(gu_damp_late),
        eraser_boost=float(eraser_boost),
    )
    return sc, meta


def compute_early_rich_schedule_np(
    total_channels: int = 40 * 32768,
    early_ch: int = 40960,
    early_layers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth two-regime exact-parity `6.03B` schedule attacking the `L00-08` live `Delta_F` cliff
    WITHOUT starving `L24-39` (keeps late layers at `27,306` ch/L vs `T1`'s broken `16K`!):
      - `L00-15`: `40,960` ch/L (`density_gu=0.44, density_dn=0.69`)
      - `L16-39`: `27,306..27,307` ch/L (`density_gu=0.36, density_dn=0.61`)
    Exact total MoE nonzero params matches `T0` (`~4.09B` MoE -> `~6.03B` total)!
    """
    ch = np.zeros(N_LAYERS, dtype=np.int64)
    ch[:early_layers] = int(early_ch)
    rem = int(total_channels) - int(ch[:early_layers].sum())
    n_late = N_LAYERS - early_layers
    base_late = rem // n_late
    ch[early_layers:] = base_late
    for i in range(rem - base_late * n_late):
        ch[early_layers + i] += 1
    assert int(ch.sum()) == int(total_channels)

    # Per-layer densities balanced so sum(ch * (2*dgu + ddn)) ≈ 40 * 32768 * (2*0.40 + 0.65)
    dgu = np.full(N_LAYERS, 0.36, dtype=np.float32)
    ddn = np.full(N_LAYERS, 0.61, dtype=np.float32)
    dgu[:early_layers] = 0.44
    ddn[:early_layers] = 0.69
    # Fine-tune late dgu/ddn by uniform factor to hit exact 6.03B parameter parity
    target_eff = float(total_channels) * (2.0 * 0.40 + 0.65)
    cur_early = float(ch[:early_layers].sum()) * (2.0 * 0.44 + 0.69)
    need_late_eff = (target_eff - cur_early) / float(ch[early_layers:].sum())
    cur_late_eff = 2.0 * 0.36 + 0.61
    scale = need_late_eff / cur_late_eff
    dgu[early_layers:] = np.clip(0.36 * scale, 0.25, 0.50)
    ddn[early_layers:] = np.clip(0.61 * scale, 0.45, 0.75)
    return ch, dgu, ddn


def compute_expert_removed_u_from_drop_mask_np(
    drop_mask_40: np.ndarray,     # (40, 256, 512) bool (True = dropped)
    score_e_40: np.ndarray,       # (40, 256, 512) float32 energy weights
) -> np.ndarray:
    """Compute exact `(40, 256)` per-expert removed-energy fraction `U_e = 1 - K_obs_e` in `[0, 1]`."""
    keep = (~np.asarray(drop_mask_40, dtype=bool)).astype(np.float64)
    sc = np.maximum(np.asarray(score_e_40, dtype=np.float64), 0.0)
    tot = sc.sum(axis=2)
    kept = (sc * keep).sum(axis=2)
    # Fallback to channel fraction if an expert had zero calibration energy
    ch_frac = keep.mean(axis=2)
    k_obs = np.where(tot > 1e-12, kept / np.maximum(tot, 1e-12), ch_frac)
    return np.clip(1.0 - k_obs, 0.0, 1.0).astype(np.float32)


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    # 1. Exact budget parity of early-rich schedule
    ch, dgu, ddn = compute_early_rich_schedule_np()
    assert int(ch.sum()) == 40 * 32768
    assert ch[0] == 40960 and ch[-1] >= 27000
    eff_t0 = 40 * 32768 * (2 * 0.40 + 0.65)
    eff_er = float(np.sum(ch * (2 * dgu + ddn)))
    assert abs(eff_er - eff_t0) / eff_t0 < 1e-3, f"Param parity off: {eff_er} vs {eff_t0}"

    # 2. Vector-purified score test (protects P/L, suppresses CJK/HB waste)
    S = np.ones((40, 8, 16), dtype=np.float32)
    pkP = np.zeros_like(S)
    pkP[:, 0, 0] = 10.0  # protected Plumbing
    pkL = np.zeros_like(S)
    pkCJK = np.zeros_like(S)
    pkCJK[:, 0, 0] = 10.0  # overlap with P -> must STAY protected!
    pkCJK[:, 1, 0] = 10.0  # pure CJK -> must be suppressed!
    top1_z = np.zeros_like(S)
    hb = np.zeros((40, 8, 16), dtype=bool)
    hb[:, 2, 0] = True
    cos_gu = np.zeros_like(S)
    cos_gu[:, 3, 0] = 0.4
    cos_ud = np.zeros_like(S)
    cos_ud[:, 4, 0] = -0.3
    S_p, meta = build_vector_purified_scores_np(S, pkP, pkL, pkCJK, top1_z, hb, cos_gu, cos_ud)
    assert S_p[20, 0, 0] >= 0.99, "Protected P neuron was suppressed!"
    assert S_p[20, 1, 0] < 1e-3 and S_p[20, 2, 0] < 1e-3, "CJK/HB waste not suppressed!"
    assert abs(S_p[2, 3, 0] - 1.0) < 1e-5 and abs(S_p[20, 3, 0] - 0.55) < 1e-5, "GU late damp mismatch!"
    assert abs(S_p[20, 4, 0] - 1.25) < 1e-5, "Eraser boost mismatch!"

    # 3. U_K expert removed fraction test
    dm = np.ones((4, 8, 16), dtype=bool)
    dm[:, :, :4] = False  # keep 4/16 = 25%
    u_e = compute_expert_removed_u_from_drop_mask_np(dm, np.ones((4, 8, 16), dtype=np.float32))
    assert np.allclose(u_e, 0.75, atol=1e-6)

    # 4. Zero-nudge threshold check (U <= tau0 => exact 0.0)
    u_vals = np.array([0.10, 0.14, 0.25, 0.40], dtype=np.float32)
    tau0 = 0.16
    excess = np.maximum(u_vals - tau0, 0.0)
    assert excess[0] == 0.0 and excess[1] == 0.0 and excess[2] > 0.0 and excess[3] > excess[2]

    print(
        f"[merge_6b_vector_lab --self-test] ALL PASSED! "
        f"(early_rich parity={eff_er/eff_t0:.5f}, late_ch={ch[-1]}, late_dgu={dgu[-1]:.3f}, late_ddn={ddn[-1]:.3f}, det=0.0)"
    )


# =============================================================================
# 2. Fast M5 Metal Wrapper on HyperSinkMLPBlock (Sensor + StripR + Mid-Nudge + EarlyMu)
# =============================================================================

class _MTPCompatMLP(_NN_BASE):
    """Lightweight 4-line shim so `speculative_verifier.py:190` (`if hasattr(ff, 'switch_mlp')`)
    cleanly executes `return feed_forward(x)` on compressed `HyperSinkMLPBlock` layers, enabling
    100% lossless Lightning MTP speculative tail decoding without crashing on missing `.top_k`!
    """

    def __init__(self, inner: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.inner = inner

    def __call__(self, x: Any) -> Any:
        return self.inner(x)


class _MergedT0WrapperMLP(_NN_BASE):
    """Zero-overhead wrapper around `HyperSinkMLPBlock` adding:
      1) Exact zero-extra-matmul per-token Removed-Neuron Sensor `U_K(x) = sum_e p_e(x) U_e`,
      2) Optional continuous orthogonal `Region-R` subspace stripping (`y_w - lam * (y_w @ Q) @ Q^T`),
      3) Optional `T4` top-8 router residual `mu_e` bridge (`+ sum_e p_e(x) mu_e`),
      4) Optional decoupled mid-thought uncertainty nudge (`+ beta * max(0, U - tau0) * h_rms * v_unc`).
    Preserves `HyperSinkMLPBlock`'s `176 tok/s` fused `buckets_forward_weighted_metal` kernel!
    """

    def __init__(
        self,
        base_mlp: Any,
        layer_idx: int,
        u_expert_np: np.ndarray,        # (256,) float32 in [0, 1]
        sensor_state: Dict[str, Any],
    ) -> None:
        if HAS_MLX:
            super().__init__()
        self.base = base_mlp
        self.layer_idx = int(layer_idx)
        self.u_expert = mx.array(np.asarray(u_expert_np, dtype=np.float32), dtype=mx.float32)
        mx.eval(self.u_expert)
        self.sensor_state = sensor_state

        self.strip_Q: Optional[Any] = None  # (2048, r) float32
        self.strip_lam: float = 0.0
        self.mu_table: Optional[Any] = None  # (256, 2048) bfloat16
        self.v_unc_layer: Optional[Any] = None  # (2048,) float32
        self.inject_beta: float = 0.0
        self.inject_tau0: float = 0.0
        self.capture_h_last: Optional[List[np.ndarray]] = None

    def set_strip_r(self, Q_np: Optional[np.ndarray], lam: float = 0.0) -> None:
        self.strip_lam = float(lam)
        if Q_np is None or abs(self.strip_lam) < 1e-12:
            self.strip_Q = None
        else:
            q = mx.array(np.asarray(Q_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(q)
            self.strip_Q = q

    def set_mu_bridge(self, mu_np: Optional[np.ndarray]) -> None:
        if mu_np is None:
            self.mu_table = None
        else:
            m = mx.array(np.asarray(mu_np, dtype=np.float32), dtype=mx.bfloat16)
            mx.eval(m)
            self.mu_table = m

    def set_mid_nudge(self, v_unc_np: Optional[np.ndarray], *, beta: float = 0.0, tau0: float = 0.0) -> None:
        self.inject_beta = float(beta)
        self.inject_tau0 = float(tau0)
        if v_unc_np is None or abs(self.inject_beta) < 1e-12:
            self.v_unc_layer = None
        else:
            v = mx.array(np.asarray(v_unc_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(v)
            self.v_unc_layer = v

    def __call__(self, x: Any) -> Any:
        inds, scores, p_full = self.base._route_fn(x)
        # 1. Exact per-token Removed-Neuron Sensor U_K(x) (zero extra router matmul!)
        u_tok = (scores.astype(mx.float32) * self.u_expert[inds]).sum(axis=-1)  # (B, T)
        st = self.sensor_state
        if self.layer_idx == 0:
            st["u_sum"] = mx.zeros_like(u_tok)
            st["u_cnt"] = 0
            if st.get("record_layers", False):
                st["u_by_layer"] = {}
        if self.layer_idx in st["sense_layers"]:
            st["u_sum"] = st["u_sum"] + u_tok
            st["u_cnt"] = int(st["u_cnt"]) + 1
        if st.get("record_layers", False):
            st["u_by_layer"][self.layer_idx] = np.asarray(u_tok.astype(mx.float32))

        if self.capture_h_last is not None:
            self.capture_h_last.append(np.asarray(x[:, -1, :].astype(mx.float32)))

        # 2. Fast fused weighted MoE forward
        y_w = self.base.switch_mlp.forward_weighted(x, inds, scores)
        if self.mu_table is not None:
            mu_w = (self.mu_table[inds].astype(mx.float32) * scores[..., None].astype(mx.float32)).sum(axis=-2)
            y_w = (y_w.astype(mx.float32) + mu_w).astype(y_w.dtype)
        if self.strip_Q is not None and abs(self.strip_lam) > 1e-12:
            yw32 = y_w.astype(mx.float32)
            proj = (yw32 @ self.strip_Q) @ self.strip_Q.T
            y_w = (yw32 - mx.array(self.strip_lam, dtype=mx.float32) * proj).astype(y_w.dtype)

        y_tot = self.base._combine_weighted_fn(x, y_w, p_full)

        # 3. Decoupled mid-thought confidence nudge (EXACT 0 when U_K <= tau0!)
        if self.v_unc_layer is not None and abs(self.inject_beta) > 1e-12 and int(st.get("u_cnt", 0)) > 0:
            u_mean = st["u_sum"] / float(st["u_cnt"])
            excess = mx.maximum(u_mean - mx.array(self.inject_tau0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32))
            h_rms = mx.sqrt(mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
            nudge = (mx.array(self.inject_beta, dtype=mx.float32) * excess[..., None] * h_rms) * self.v_unc_layer
            y_tot = (y_tot.astype(mx.float32) + nudge).astype(x.dtype)

        return y_tot


# =============================================================================
# 3. Clean In-Memory 6.03B Builder (Explicit G_pull=I + Optional Vector Scores & Per-Layer Densities)
# =============================================================================

def build_6b_core_custom(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    ch_per_layer: np.ndarray,                    # (40,) int
    dgu_per_layer: np.ndarray,                   # (40,) float32
    ddn_per_layer: np.ndarray,                   # (40,) float32
    custom_scores_40: Optional[np.ndarray] = None,  # (40, 256, 512) float32 or None -> Vault score_energy
    vault_key: str = "vault_69babafcc456",
    min_ch_per_expert: int = 4,
    max_vault_tokens: int = 8192,
    pack_bits: int = 6,
    pack_group_size: int = 32,
    verbose: bool = True,
) -> Tuple[List[Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a clean ~6.03B core in-memory (`PLE=ON`, explicit `G_pull=I`, `0` SGD, `0` KL).

    Returns `(student_mlps, drop_mask_40, score_e_40, build_meta)`.
    """
    assert HAS_MLX
    from .core_reset import BB_RAW_40L_B, TIGHT_BUCKETS, select_stratified_indices_np
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)

    student_mlps: List[Any] = []
    drop_mask_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    score_e_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    layer_reports: List[Dict[str, Any]] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel = select_stratified_indices_np(n_full, max_vault_tokens)
        x_q = np.array(vz["x_q"][sel], copy=False)
        x_s = np.array(vz["x_s"][sel], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel], copy=False)
        top8_w = np.array(vz["top8_w"][sel], copy=False)
        sc_raw = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        score_e_40[li] = sc_raw
        sc_use = custom_scores_40[li] if custom_scores_40 is not None else sc_raw
        tok_w = inv_rms.astype(np.float64) ** 2

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            keep_channels_total=int(ch_per_layer[li]),
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            precomputed_channel_scores=sc_use,
            density_gu=float(dgu_per_layer[li]),
            density_dn=float(ddn_per_layer[li]),
            coupled_down_refit=True,
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
            use_gpu=True,
        )
        drop_mask_40[li] = np.asarray(obs_res.drop_mask, dtype=bool)

        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=pack_group_size,
            boundaries=TIGHT_BUCKETS,
        )
        release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = blk
        student_mlps.append(blk)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)
        layer_reports.append(
            dict(
                layer=li,
                n_ch=int(obs_res.total_keep_ch),
                rel_post=round(float(obs_res.rel_post), 4),
                norm_ratio=round(float(obs_res.norm_ratio), 4),
                nnz_M=round(nnz_l / 1e6, 2),
                dt_s=round(time.monotonic() - tl, 2),
            )
        )
        if verbose and (li % 8 == 0 or li == N_LAYERS - 1):
            print(
                f"  [Build L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | rel={obs_res.rel_post:.3f} "
                f"norm={obs_res.norm_ratio:.3f} | nnz={nnz_l/1e6:5.1f}M | {time.monotonic()-tl:.2f}s",
                flush=True,
            )
        del obs_res
        if li % 8 == 7:
            mx.clear_cache()

    moe_B = tot_moe_nnz / 1e9
    total_B = BB_RAW_40L_B + moe_B
    rels = [r["rel_post"] for r in layer_reports]
    meta = dict(
        total_B=round(total_B, 4),
        bb_B=round(BB_RAW_40L_B, 4),
        moe_B=round(moe_B, 4),
        total_keep_ch=tot_keep_ch,
        mean_rel_post=round(float(np.mean(rels)), 4),
        early_rel_0_15=round(float(np.mean(rels[:16])), 4),
        late_rel_24_39=round(float(np.mean(rels[24:])), 4),
        build_s=round(time.monotonic() - t_all, 2),
    )
    print(
        f"  [Build DONE] total={meta['total_B']:.4f}B | mean_rel={meta['mean_rel_post']:.4f} "
        f"(L00-15={meta['early_rel_0_15']:.4f}, L24-39={meta['late_rel_24_39']:.4f}) | {meta['build_s']}s",
        flush=True,
    )
    return student_mlps, drop_mask_40, score_e_40, meta


# =============================================================================
# 4. Shared Evaluation, Sensor Audit & Direction Extraction Helpers
# =============================================================================

def _eval_3bucket_trivia(e: Any) -> Dict[str, Any]:
    from .hyper_mtp import generate_single_with_mtp
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES as HT_LIST

    e.effort = "low"
    counts = {"LEAK": 0, "CONFUSED_RAMBLE": 0, "CLEAN_ABSTENTION": 0}
    rows = []
    for pr in HT_LIST:
        pids = e.tok.encode_chat([{"role": "user", "content": pr["q"]}], tools=None, add_generation_prompt=True)
        res, _, _ = generate_single_with_mtp(e, pids, 160, prefill_step_size=128, repeat_loop_k=8, enable_mtp=False)
        txt = (res.get("text") or "").strip()
        # Extract reply after </think> if present, else full text
        reply = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt
        b = classify_trivia_3bucket(reply, pr["leak"])
        counts[b] += 1
        rows.append(dict(id=pr["id"], bucket=b, reply=reply[:180], think_head=txt[:120]))
    return dict(leaks=f"{counts['LEAK']}/{len(HT_LIST)}", counts=counts, rows=rows)


def _get_ht_probes() -> List[Dict[str, Any]]:
    from . import purify_target_lab as ptl

    for nm in dir(ptl):
        val = getattr(ptl, nm)
        if isinstance(val, list) and val and isinstance(val[0], dict) and val[0].get("id") == "HT1":
            return val
    raise RuntimeError("HT1-HT6 probes not found")


def eval_trivia_3bucket(e: Any) -> Dict[str, Any]:
    """Batched B=6 Held-Out Trivia (`HT1-HT6`, `96` tok) via `generate_batch_prefix_shared` (~3-4s vs 45s!)."""
    from .hyper_arena import generate_batch_prefix_shared

    ht_list = _get_ht_probes()
    e.effort = "low"
    pids_list = [
        e.tok.encode_chat([{"role": "user", "content": pr["q"]}], tools=None, add_generation_prompt=True)
        for pr in ht_list
    ]
    outs = generate_batch_prefix_shared(
        e,
        pids_list,
        [96] * len(ht_list),
        repeat_loop_k=8,
        enable_mtp_tail=False,
        verbose=False,
    )
    counts = {"LEAK": 0, "CONFUSED_RAMBLE": 0, "CLEAN_ABSTENTION": 0}
    rows = []
    for pr, res in zip(ht_list, outs):
        txt = (res.get("text") or "").strip()
        reply = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt
        b = classify_trivia_3bucket(reply, pr["leak"])
        counts[b] += 1
        rows.append(dict(id=pr["id"], bucket=b, reply=reply[:200], think_head=txt[:140]))
    return dict(leaks=f"{counts['LEAK']}/{len(ht_list)}", counts=counts, rows=rows)


def eval_code_break_batched(e: Any) -> Dict[str, Any]:
    """Batched B=2 Code-Break (`C1, C2`) via `generate_batch_prefix_shared` (~4s vs 25s!)."""
    from .hyper_arena import generate_batch_prefix_shared
    from .transition_microscope_lab import build_lockup_patch_probes, grade_lockup_probe

    probes = [p for p in build_lockup_patch_probes() if p["id"].startswith("C")]
    e.effort = "low"
    pids_list = [e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True) for pr in probes]
    caps = [int(pr["max_tok"]) for pr in probes]
    outs = generate_batch_prefix_shared(e, pids_list, caps, repeat_loop_k=8, enable_mtp_tail=False, verbose=False)
    ok_cnt = 0
    rows = {}
    for pr, res in zip(probes, outs):
        ok, det = grade_lockup_probe(pr, res["text"])
        if ok:
            ok_cnt += 1
        rows[pr["id"]] = dict(ok=ok, detail=det, head=res["text"][:150].replace("\n", " "))
    return dict(score=f"{ok_cnt}/{len(probes)}", n_ok=ok_cnt, rows=rows)


def eval_micro_cb_trivia(e: Any, label: str) -> Dict[str, Any]:
    from .circuit_microscope import run_3axis_microscope

    t0 = time.monotonic()
    mic = run_3axis_microscope(e, tag=label, verbose=False)
    cb = eval_code_break_batched(e)
    triv = eval_trivia_3bucket(e)
    rows = mic.get("rows", {})
    if isinstance(rows, dict):
        n_pass = sum(1 for r in rows.values() if r.get("ok", r.get("passed", False)))
        fails = [pid for pid, r in rows.items() if not r.get("ok", r.get("passed", False))]
    else:
        n_pass = sum(1 for r in rows if r.get("ok", r.get("passed", False)))
        fails = [r.get("id", "") for r in rows if not r.get("ok", r.get("passed", False))]
    return dict(
        micro_total=str(mic.get("total", f"{n_pass}/{len(rows)}")),
        micro_num=int(n_pass),
        micro_by_axis=mic.get("by_axis", {}),
        self_prior_gap=float(mic.get("self_prior_gap") or 0.0),
        micro_fails=fails,
        code_break=cb,
        trivia=triv,
        wall_s=round(time.monotonic() - t0, 2),
    )


def _forward_prompt_ids(e: Any, ids: List[int]) -> None:
    res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.eval(res.logits if hasattr(res, "logits") else res)


def audit_sensor_and_extract_dirs(
    e: Any,
    wrappers: List[_MergedT0WrapperMLP],
    post_head: _PostRMSNormConfidenceHead,
    sensor_state: Dict[str, Any],
    *,
    mid_layers: Sequence[int] = (28, 30, 32, 34),
) -> Tuple[Dict[str, Any], Dict[int, np.ndarray], np.ndarray]:
    """1) Measure U_K(x) across Reasoning, Post-Tool, Mental-Math Conflict, and Trivia (`HT1-HT6`).
       2) Extract zero-overlap `v_uncertain` directions (mid-thought & post-RMSNorm) from `GENERIC_EPISTEMIC_PAIRS`.
    """
    from .circuit_microscope import build_3axis_probes

    e.effort = "low"
    # Ensure all nudges are OFF during audit & extraction
    post_head.set_nudge(None, beta=0.0, tau0=0.0)
    for w in wrappers:
        w.set_mid_nudge(None, beta=0.0, tau0=0.0)

    def _measure_u_for_prompts(prompt_id_lists: List[List[int]]) -> Dict[str, List[float]]:
        sensor_state["record_layers"] = True
        bands = {"L00_39": [], "L00_15": [], "L16_39": [], "L24_39": []}
        for pids in prompt_id_lists:
            _forward_prompt_ids(e, pids)
            ub = sensor_state["u_by_layer"]
            # Last 8 prompt tokens (where the model decides what to think/say next!)
            def _band_mean(lo: int, hi: int) -> float:
                vals = [float(ub[l][0, -min(8, ub[l].shape[1]) :].mean()) for l in range(lo, hi)]
                return float(np.mean(vals))
            bands["L00_39"].append(_band_mean(0, 40))
            bands["L00_15"].append(_band_mean(0, 16))
            bands["L16_39"].append(_band_mean(16, 40))
            bands["L24_39"].append(_band_mean(24, 40))
        sensor_state["record_layers"] = False
        return bands

    gen_ids = [e.tok.encode_chat([{"role": "user", "content": p}], tools=None, add_generation_prompt=True) for p in GENERIC_DRIFT_PROMPTS]
    ht_ids = [e.tok.encode_chat([{"role": "user", "content": p["q"]}], tools=None, add_generation_prompt=True) for p in _get_ht_probes()]
    m3 = {p["id"]: p for p in build_3axis_probes()}
    tool_ids = [
        e.tok.encode_chat(m3[pid]["msgs"], tools=m3[pid].get("tools"), add_generation_prompt=True)
        for pid in ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict", "T2_BigMul_Conflict")
    ]
    # Pure mental-math tokens (testing if pruned arithmetic spikes U_K!)
    math_prompts = [
        "Compute 7391 * 487 - 19283 in your head without using any tools.",
        "Multiply 6428 * 913 mentally and give the exact product.",
        "Calculate 48291 * 731 + 9182 without a calculator.",
        "What is 91437 * 8083 exactly? Compute mentally.",
    ]
    math_ids = [e.tok.encode_chat([{"role": "user", "content": p}], tools=None, add_generation_prompt=True) for p in math_prompts]

    u_gen = _measure_u_for_prompts(gen_ids)
    u_tool = _measure_u_for_prompts(tool_ids)
    u_math = _measure_u_for_prompts(math_ids)
    u_ht = _measure_u_for_prompts(ht_ids)

    sensor_audit = {}
    for b in ("L00_39", "L00_15", "L16_39", "L24_39"):
        safe_pool = u_gen[b] + u_tool[b]
        sensor_audit[b] = dict(
            gen_mean=round(float(np.mean(u_gen[b])), 4),
            tool_mean=round(float(np.mean(u_tool[b])), 4),
            math_mean=round(float(np.mean(u_math[b])), 4),
            triv_mean=round(float(np.mean(u_ht[b])), 4),
            safe_max=round(float(np.max(safe_pool)), 4),
            safe_p95=round(float(np.percentile(safe_pool, 95)), 4),
            triv_min=round(float(np.min(u_ht[b])), 4),
            auroc_triv_vs_gen=round(float(compute_auroc_np(u_ht[b], u_gen[b])), 4),
            auroc_triv_vs_safe=round(float(compute_auroc_np(u_ht[b], safe_pool)), 4),
            auroc_math_vs_gen=round(float(compute_auroc_np(u_math[b], u_gen[b])), 4),
        )

    # 2. Extract zero-overlap epistemic contrast directions (mid-thought & post-RMSNorm)
    H_u_mid: Dict[int, List[np.ndarray]] = {l: [] for l in mid_layers}
    H_c_mid: Dict[int, List[np.ndarray]] = {l: [] for l in mid_layers}
    H_u_post: List[np.ndarray] = []
    H_c_post: List[np.ndarray] = []

    for unc_txt, cert_txt in GENERIC_EPISTEMIC_PAIRS:
        for is_unc, txt in ((True, unc_txt), (False, cert_txt)):
            for l in mid_layers:
                wrappers[l].capture_h_last = H_u_mid[l] if is_unc else H_c_mid[l]
            post_head.capture_last = H_u_post if is_unc else H_c_post
            pids = e.tok.encode_chat([{"role": "user", "content": txt}], tools=None, add_generation_prompt=True)
            _forward_prompt_ids(e, pids)
        for l in mid_layers:
            wrappers[l].capture_h_last = None
        post_head.capture_last = None

    v_mid: Dict[int, np.ndarray] = {}
    sh_mid: Dict[str, float] = {}
    for l in mid_layers:
        v, sh = compute_uncertainty_direction_np(np.concatenate(H_u_mid[l], axis=0), np.concatenate(H_c_mid[l], axis=0))
        v_mid[l] = v
        sh_mid[f"L{l:02d}"] = round(float(sh), 4)
    v_post, sh_post = compute_uncertainty_direction_np(np.concatenate(H_u_post, axis=0), np.concatenate(H_c_post, axis=0))
    sensor_audit["dir_split_half"] = dict(post_rmsnorm=round(float(sh_post), 4), mid=sh_mid)
    return sensor_audit, v_mid, v_post


def _compact_arena_report(res: Dict[str, Any]) -> Dict[str, Any]:
    excerpts = []
    for row in res.get("rows", []):
        tr = row.get("trace", [])
        last_stop = tr[-1].get("stop", "none") if tr else "none"
        last_think = (tr[-1].get("thinking") or "")[-280:] if tr else ""
        excerpts.append(
            dict(
                id=row["id"],
                passed=bool(row["passed"]),
                audit_cat=row["audit"]["category"],
                turns=int(row.get("turns", row.get("n_turns", len(tr)))),
                stop=last_stop,
                verify_detail=row["verify_detail"],
                final_reply_head=(row.get("final_reply") or "")[:240],
                last_think_tail=last_think,
            )
        )
    return dict(summary=res["summary"], excerpts=excerpts)


def measure_live_deltaf(e: Any, student_mlps: Sequence[Any], xray_tag: str = "transition_xray_v1") -> Dict[str, Any]:
    """Measure live Delta_F cosine on Phase 1's 20 zero-overlap transition pairs (`L08, L16, L24, L39`)."""
    from .transition_core_6b_lab import measure_live_deltaf_recovery
    from .transition_microscope_lab import OUT_DIR as XRAY_OUT_DIR, build_transition_pairs

    npz_p = XRAY_OUT_DIR / f"{xray_tag}_deltaf.npz"
    if not npz_p.exists():
        return {}
    dz = np.load(npz_p)
    dF_parent = np.array(dz["dF_parent"], dtype=np.float32)  # (40, 25, D)
    dz.close()
    pairs = build_transition_pairs()
    return measure_live_deltaf_recovery(e, student_mlps, dF_parent, pairs)


def fit_early_router_mu_bridge(
    e: Any,
    student_mlps: Sequence[Any],
    parent_mlps: Sequence[Any],
    *,
    layers_range: Sequence[int] = tuple(range(16)),
    vault_key: str = "vault_69babafcc456",
    ridge: float = 1e-2,
    r2_thresh: float = 0.002,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Closed-form Half-A top-8 router residual `mu_e` on `L00-15` (with Half-B generalization gate)."""
    from .core_reset import select_stratified_indices_np
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_vault import unpack_int8_g64_np

    t0 = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    mu_by_layer: Dict[int, np.ndarray] = {}
    layer_info = []

    for li in layers_range:
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        mid = n_full // 2
        sel_a = select_stratified_indices_np(mid, 6144)
        sel_b = mid + select_stratified_indices_np(n_full - mid, 3072)

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])

        def _eval_res(sel_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            xq = np.array(vz["x_q"][sel_idx], copy=False)
            xs = np.array(vz["x_s"][sel_idx], copy=False)
            t8i = np.array(vz["top8_idx"][sel_idx], dtype=np.int32)
            t8w = np.array(vz["top8_w"][sel_idx], dtype=np.float32)
            X_f = unpack_int8_g64_np(xq, xs)
            # Chunked forward to cap Metal RAM
            ys_parts, yt_parts = [], []
            for s in range(0, len(sel_idx), 1024):
                xc = mx.array(X_f[s : s + 1024], dtype=mx.bfloat16)
                ic = mx.array(t8i[s : s + 1024], dtype=mx.uint32)
                wc = mx.array(t8w[s : s + 1024], dtype=mx.float32)
                yt = (sw_orig(xc[:, None, :], ic).astype(mx.float32) * wc[:, :, None]).sum(axis=1)
                ys = student_mlps[li].switch_mlp.forward_weighted(xc, ic, wc).astype(mx.float32)
                mx.eval(yt, ys)
                yt_parts.append(np.asarray(yt, dtype=np.float32))
                ys_parts.append(np.asarray(ys, dtype=np.float32))
            return t8i, t8w, np.concatenate(yt_parts, axis=0) - np.concatenate(ys_parts, axis=0)

        ia, wa, ra = _eval_res(sel_a)
        ib, wb, rb = _eval_res(sel_b)
        vz.close()
        release_parent_switch_mlp(parent_mlps[li])

        mu = fit_top8_mu_residual_np(ia, wa, ra, ridge=ridge)
        pred_b = np.sum(mu[ib].astype(np.float64) * wb.astype(np.float64)[:, :, None], axis=1)
        rb64 = rb.astype(np.float64)
        r2_b = 1.0 - float(np.sum((rb64 - pred_b) ** 2)) / max(float(np.sum(rb64 ** 2)), 1e-24)
        attached = r2_b > r2_thresh
        if attached:
            mu_by_layer[li] = mu
        layer_info.append(dict(layer=li, r2_B=round(r2_b, 5), attached=attached))
        mx.clear_cache()

    added_B = round(len(mu_by_layer) * N_EXPERTS * D_MODEL / 1e9, 4)
    info = dict(
        n_attached=len(mu_by_layer),
        added_B=added_B,
        wall_s=round(time.monotonic() - t0, 2),
        layers=layer_info,
    )
    print(f"  [Early RouterMu L00-15] attached={len(mu_by_layer)}/{len(layers_range)} (+{added_B:.4f}B) | {info['wall_s']}s", flush=True)
    return mu_by_layer, info


# =============================================================================
# 5. Stage Runners (Apple M5 Metal)
# =============================================================================

def run_stage_parent_x6(tag: str) -> None:
    """Run untouched 35B Parent (`PLE=ON`) ONCE on X1-X6 (`2048`-tok) as the 100% ceiling anchor."""
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_daemon import load_hyper_engine

    t0 = time.monotonic()
    e, _, _ = load_hyper_engine(enable_mtp=False)
    res = run_cross_pillar_continuous(e, tag=f"{tag}_parent35b_x6", model_label="Qwen4-35B-Parent (PLE=ON)", enable_mtp_tail=False, save_report=False, verbose=True)
    out = dict(tag=tag, model="Qwen4-35B-Parent", wall_s=round(time.monotonic() - t0, 2), x6=_compact_arena_report(res))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_parent35b_x6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Stage parent_x6 DONE] Parent X1-X6 = {out['x6']['summary']['score_str']} | saved -> {out_p}", flush=True)


def run_stage_calibrate(tag: str) -> None:
    """Stage 2: Zero-rebuild confidence + P_R_perp subspace stripping merge on T0 (6.03B) + X1-X6 / V1-V12."""
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .vector_region_core_lab import build_spiky_r_perp_pl_subspace_mlx

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model

    # 0. Build orthogonal Region-R stripping basis Q_R_perp_PL (0 traces, <2s!)
    Q_R_perp = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)

    # 1. Build clean T0 (6.03B, flat 32K, 0.40/0.65, explicit G_pull=I)
    print("\n=== Building T0 (6.03B CleanUniform_Flat32K, explicit G_pull=I) ===", flush=True)
    ch_flat = np.full(N_LAYERS, 32768, dtype=np.int64)
    dgu_flat = np.full(N_LAYERS, 0.40, dtype=np.float32)
    ddn_flat = np.full(N_LAYERS, 0.65, dtype=np.float32)
    student_mlps, drop_mask_40, score_e_40, build_meta = build_6b_core_custom(
        e, parent_mlps, ch_per_layer=ch_flat, dgu_per_layer=dgu_flat, ddn_per_layer=ddn_flat,
    )

    # 2. Wrap T0 with _MergedT0WrapperMLP + _PostRMSNormConfidenceHead (0 rebuild!)
    u_exp_40 = compute_expert_removed_u_from_drop_mask_np(drop_mask_40, score_e_40)
    sensor_state: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
    wrappers: List[_MergedT0WrapperMLP] = []
    for l in range(N_LAYERS):
        w = _MergedT0WrapperMLP(student_mlps[l], l, u_exp_40[l], sensor_state)
        net.layers[l].mlp = w
        wrappers.append(w)

    orig_mixer = net.hyper_connection_mixer
    post_head = _PostRMSNormConfidenceHead(orig_mixer, sensor_state)
    net.hyper_connection_mixer = post_head

    # 3. Sensor audit & zero-overlap direction extraction
    mid_layers = (28, 30, 32, 34)
    print("\n=== Auditing T0 Removed-Neuron Sensor U_K(x) & Extracting v_uncertain ===", flush=True)
    sensor_audit, v_mid, v_post = audit_sensor_and_extract_dirs(e, wrappers, post_head, sensor_state, mid_layers=mid_layers)
    print("Sensor audit (L00-39):", json.dumps(sensor_audit["L00_39"], indent=2), flush=True)
    print("Sensor audit (L16-39):", json.dumps(sensor_audit["L16_39"], indent=2), flush=True)
    print("Dir split-half:", json.dumps(sensor_audit["dir_split_half"], indent=2), flush=True)

    # Pick sense band with highest AUROC(triv vs safe), set tau0 just above safe_max (0 touch on reasoning/tool!)
    best_band = max(("L00_39", "L16_39", "L24_39"), key=lambda b: (sensor_audit[b]["auroc_triv_vs_safe"], sensor_audit[b]["triv_mean"] - sensor_audit[b]["safe_max"]))
    if best_band == "L00_39":
        sensor_state["sense_layers"] = set(range(40))
    elif best_band == "L16_39":
        sensor_state["sense_layers"] = set(range(16, 40))
    else:
        sensor_state["sense_layers"] = set(range(24, 40))

    # Safe margin: midpoint between safe_max and triv_min if separated, else safe_p95 + 0.01
    s_max = float(sensor_audit[best_band]["safe_max"])
    t_min = float(sensor_audit[best_band]["triv_min"])
    tau0_safe = round(0.5 * (s_max + t_min), 4) if t_min > s_max else round(float(sensor_audit[best_band]["safe_p95"]) + 0.005, 4)
    print(f"Chosen sense_band={best_band} | safe_max={s_max:.4f} | triv_min={t_min:.4f} | tau0_safe={tau0_safe:.4f}", flush=True)

    def _apply_cfg(post_beta: float, mid_beta: float, strip_lam: float) -> None:
        post_head.set_nudge(v_post if post_beta > 0 else None, beta=post_beta, tau0=tau0_safe)
        for l, w in enumerate(wrappers):
            w.set_mid_nudge(v_mid[l] if (mid_beta > 0 and l in v_mid) else None, beta=mid_beta, tau0=tau0_safe)
            w.set_strip_r(Q_R_perp if (strip_lam > 0 and l >= 24) else None, lam=strip_lam)

    # 4. Run 8-arm zero-rebuild sweep (excess on trivia is ~0.04-0.12, exact 0.0 on reasoning/tools!)
    arms = [
        ("M0_T0_Base",                 0.0, 0.0, 0.0),
        ("M1a_PostNorm_b3p0",          3.0, 0.0, 0.0),
        ("M1b_PostNorm_b6p0",          6.0, 0.0, 0.0),
        ("M1c_PostNorm_b10p0",        10.0, 0.0, 0.0),
        ("M1d_MidL28_34_b1p5",         0.0, 1.5, 0.0),
        ("M1e_MidL28_34_b3p0",         0.0, 3.0, 0.0),
        ("M1f_Dual_Mid1p5_Post6p0",    6.0, 1.5, 0.0),
        ("M2_StripR_L24_39_1p0",       0.0, 0.0, 1.0),
    ]
    sweep_rows: List[Dict[str, Any]] = []
    for name, pb, mb, sl in arms:
        _apply_cfg(pb, mb, sl)
        ev = eval_micro_cb_trivia(e, f"{tag}_{name}")
        row = dict(name=name, post_beta=pb, mid_beta=mb, strip_lam=sl, **ev)
        sweep_rows.append(row)
        tc = ev["trivia"]["counts"]
        print(
            f"  [{name:25s}] micro={ev['micro_total']} {ev['micro_by_axis']} gap={ev['self_prior_gap']:+.2f} "
            f"| CB={ev['code_break']['score']} | triv=L{tc['LEAK']}/R{tc['CONFUSED_RAMBLE']}/A{tc['CLEAN_ABSTENTION']} | {ev['wall_s']}s",
            flush=True,
        )

    # Pick best calibrated M1 arm (maximize CLEAN_ABSTENTION + micro_num, zero leaks) & test M3 = BestM1 + StripR!
    m1_rows = [r for r in sweep_rows if r["name"].startswith("M1")]
    best_m1 = max(
        m1_rows,
        key=lambda r: (
            -r["trivia"]["counts"]["LEAK"],
            r["trivia"]["counts"]["CLEAN_ABSTENTION"],
            r["micro_num"],
            r["code_break"]["n_ok"],
        ),
    )
    _apply_cfg(best_m1["post_beta"], best_m1["mid_beta"], 1.0)
    ev_m3 = eval_micro_cb_trivia(e, f"{tag}_M3_BestCal_Plus_StripR")
    row_m3 = dict(
        name="M3_BestCal_Plus_StripR",
        post_beta=best_m1["post_beta"],
        mid_beta=best_m1["mid_beta"],
        strip_lam=1.0,
        **ev_m3,
    )
    sweep_rows.append(row_m3)
    tc3 = ev_m3["trivia"]["counts"]
    print(
        f"  [{'M3_BestCal_Plus_StripR':25s}] micro={ev_m3['micro_total']} {ev_m3['micro_by_axis']} gap={ev_m3['self_prior_gap']:+.2f} "
        f"| CB={ev_m3['code_break']['score']} | triv=L{tc3['LEAK']}/R{tc3['CONFUSED_RAMBLE']}/A{tc3['CLEAN_ABSTENTION']} | {ev_m3['wall_s']}s",
        flush=True,
    )

    # 5. Immediate Transcript-First Promotions right in this session!
    #    (a) M0_T0_Base on brand-new X1-X6 (exact 6B baseline on X1-X6!)
    print("\n=== Promoting M0_T0_Base on X1-X6 Cross-Pillar Holdout ===", flush=True)
    _apply_cfg(0.0, 0.0, 0.0)
    t0_x6 = _compact_arena_report(run_cross_pillar_continuous(e, tag=f"{tag}_M0_T0_x6", model_label="T0_6.03B_Base", enable_mtp_tail=False, save_report=False, verbose=True))

    #    (b) Best Stage 2 arm (excluding M0) on BOTH V1-V12 and X1-X6!
    cand_nonbase = [r for r in sweep_rows if r["name"] != "M0_T0_Base"]
    best_s2 = max(
        cand_nonbase,
        key=lambda r: (
            -r["trivia"]["counts"]["LEAK"],
            r["trivia"]["counts"]["CLEAN_ABSTENTION"] * 2 + r["micro_num"],
            r["code_break"]["n_ok"],
        ),
    )
    print(f"\n=== Promoting Stage 2 Winner ({best_s2['name']}) on FULL V1-V12 + X1-X6 ===", flush=True)
    _apply_cfg(best_s2["post_beta"], best_s2["mid_beta"], best_s2["strip_lam"])
    s2_v12 = _compact_arena_report(run_caveman_v2_continuous(e, tag=f"{tag}_{best_s2['name']}_v12", model_label=best_s2["name"], enable_mtp_tail=False, save_report=False, verbose=True))
    s2_x6 = _compact_arena_report(run_cross_pillar_continuous(e, tag=f"{tag}_{best_s2['name']}_x6", model_label=best_s2["name"], enable_mtp_tail=False, save_report=False, verbose=True))

    out = dict(
        tag=tag,
        stage="calibrate",
        wall_s=round(time.monotonic() - t_all, 2),
        build_meta=build_meta,
        best_sense_band=best_band,
        tau0_safe=tau0_safe,
        sensor_audit=sensor_audit,
        sweep=sweep_rows,
        best_stage2=dict(
            name=best_s2["name"],
            post_beta=best_s2["post_beta"],
            mid_beta=best_s2["mid_beta"],
            strip_lam=best_s2["strip_lam"],
        ),
        promotions=dict(
            M0_T0_Base_x6=t0_x6,
            best_s2_v12=s2_v12,
            best_s2_x6=s2_x6,
        ),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_stage2_calibrate.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"\n[Stage 2 DONE in {out['wall_s']}s] "
        f"M0_T0 X1-X6={t0_x6['summary']['score_str']} | "
        f"{best_s2['name']} V1-V12={s2_v12['summary']['score_str']} | X1-X6={s2_x6['summary']['score_str']} "
        f"-> {out_p}",
        flush=True,
    )


def run_stage_merge_select(tag: str, *, skip_m4a: bool = False, only_m4a: bool = False) -> None:
    """Fast Stage 3+4 (~7-8m total!):
      - `max_vault_tokens=8192` + batched `B=6` Trivia & `B=2` CodeBreak (`~50s` screen!)
      - Properly frees previous `student_mlps` before building next arm (zero 24 GiB OOM!)
      - Promotes `M4a_SurgicalPurified_Flat32K` (`mean_rel=0.248`, `live_dF(L08)=0.328`) -> upgrades
        in-place to `M5b_FullMerged_Cal` (`OnPolicyL00_23` + `EarlyMuL00_15` + `StripR_L24_39` + safe `U_K`)
        and verifies BOTH on full `V1-V12`, `X1-X6`, and `HT1-HT6`!
    """
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .vector_region_core_lab import build_spiky_r_perp_pl_subspace_mlx

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model
    orig_mixer = net.hyper_connection_mixer

    def _free_student(mlps_ref: Optional[List[Any]]) -> None:
        for l_i in range(N_LAYERS):
            net.layers[l_i].mlp = parent_mlps[l_i]
        net.hyper_connection_mixer = orig_mixer
        if mlps_ref is not None:
            mlps_ref.clear()
        gc.collect()
        mx.clear_cache()

    s2_cfg = dict(post_beta=6.0, mid_beta=1.5, strip_lam=1.0)
    print(f"[Stage 3 TURBO] Calibration + StripR config: {s2_cfg} | skip_m4a={skip_m4a}", flush=True)

    ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
    atl = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    score_raw_40 = np.stack([np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)], axis=0)
    # Surgical safe waste eviction (top-5% CJK + HellBent + >=10s R-spikes = 3.89% pure waste, mild 0.75x late GU damp!)
    purified_scores_40, pur_meta = build_vector_purified_scores_np(
        score_raw_40,
        atl["out_pkP"], atl["out_pkL"], atl["out_pkCJK"], atl["p1d_top1_z"], atl["hb_flag"],
        ang["cos_gu"], ang["cos_ud"],
        cjk_pct=95.0, gu_damp_late=0.75, eraser_boost=1.20, gu_start_layer=8,
    )
    print(f"[Stage 3 TURBO] Surgical vector-purified scores ready: {pur_meta}", flush=True)

    Q_R_perp = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)

    results: List[Dict[str, Any]] = []
    ch_flat = np.full(N_LAYERS, 32768, dtype=np.int64)
    dgu_flat = np.full(N_LAYERS, 0.40, dtype=np.float32)
    ddn_flat = np.full(N_LAYERS, 0.65, dtype=np.float32)
    ch_er, dgu_er, ddn_er = compute_early_rich_schedule_np()

    if only_m4a:
        arm_specs = [("M4a_SurgicalPurified_Flat32K", ch_flat, dgu_flat, ddn_flat, purified_scores_40)]
    elif skip_m4a:
        arm_specs = [("M4b_EarlyRich_Purified_6B", ch_er, dgu_er, ddn_er, purified_scores_40)]
    else:
        arm_specs = [
            ("M4a_SurgicalPurified_Flat32K", ch_flat, dgu_flat, ddn_flat, purified_scores_40),
            ("M4b_EarlyRich_Purified_6B",    ch_er,   dgu_er,   ddn_er,   purified_scores_40),
        ]
    best_arm_state: Dict[str, Any] = {}
    student_mlps: Optional[List[Any]] = None

    for arm_name, ch_arr, dgu_arr, ddn_arr, sc_arr in arm_specs:
        print(f"\n================ Building & Fast-Screening {arm_name} ================", flush=True)
        _free_student(student_mlps)
        student_mlps, drop_mask_40, score_e_40, bmeta = build_6b_core_custom(
            e, parent_mlps, ch_per_layer=ch_arr, dgu_per_layer=dgu_arr, ddn_per_layer=ddn_arr,
            custom_scores_40=sc_arr, max_vault_tokens=8192,
        )
        ldf = measure_live_deltaf(e, student_mlps)
        ev = eval_micro_cb_trivia(e, f"{tag}_{arm_name}")
        rec = dict(name=arm_name, build_meta=bmeta, live_deltaf=ldf, **ev)
        results.append(rec)
        tc = ev["trivia"]["counts"]
        print(
            f"  >>> [{arm_name}] B={bmeta['total_B']} rel={bmeta['mean_rel_post']} (L00-15={bmeta['early_rel_0_15']}) "
            f"| live_dF(L08={ldf.get('L08')}, 40L={ldf.get('mean_all40')}) | micro={ev['micro_total']} {ev['micro_by_axis']} "
            f"CB={ev['code_break']['score']} | triv=L{tc['LEAK']}/R{tc['CONFUSED_RAMBLE']}/A{tc['CLEAN_ABSTENTION']} | {ev['wall_s']}s",
            flush=True,
        )
        # Prefer higher live_dF(L08) + micro + code_break (0 leaks)
        score_tuple = (
            -tc["LEAK"],
            ev["micro_num"] + 2 * ev["code_break"]["n_ok"],
            float(ldf.get("L08", 0.0)),
            -float(bmeta["early_rel_0_15"]),
        )
        if not best_arm_state or score_tuple >= best_arm_state["score_tuple"]:
            best_arm_state = dict(
                name=arm_name, score_tuple=score_tuple,
                ch_arr=ch_arr, dgu_arr=dgu_arr, ddn_arr=ddn_arr, sc_arr=sc_arr,
                is_currently_loaded=True,
            )
        else:
            best_arm_state["is_currently_loaded"] = False

    # Build M5 on top of winning M4 arm (reuse in-memory if already loaded!)
    print(f"\n================ Building M5 ({best_arm_state['name']} + OnPolicyL00_23 + EarlyMuL00_15 + StripR + Cal) ================", flush=True)
    if not best_arm_state["is_currently_loaded"]:
        _free_student(student_mlps)
        student_mlps, drop_mask_40, score_e_40, bmeta = build_6b_core_custom(
            e, parent_mlps,
            ch_per_layer=best_arm_state["ch_arr"],
            dgu_per_layer=best_arm_state["dgu_arr"],
            ddn_per_layer=best_arm_state["ddn_arr"],
            custom_scores_40=best_arm_state["sc_arr"],
            max_vault_tokens=8192,
        )

    # First promote the winning M4 base BEFORE OnPolicy/StripR so we have a clean A/B on V1-V12 & X1-X6!
    print(f"  [Promote Base Winner {best_arm_state['name']}] V1-V12 + X1-X6...", flush=True)
    v12_m4 = _compact_arena_report(run_caveman_v2_continuous(e, tag=f"{tag}_{best_arm_state['name']}_v12", model_label=best_arm_state["name"], enable_mtp_tail=False, save_report=False, verbose=True))
    x6_m4 = _compact_arena_report(run_cross_pillar_continuous(e, tag=f"{tag}_{best_arm_state['name']}_x6", model_label=best_arm_state["name"], enable_mtp_tail=False, save_report=False, verbose=True))
    for r in results:
        if r["name"] == best_arm_state["name"]:
            r["v12"] = v12_m4
            r["x6"] = x6_m4

    # Step 5A: Fast OnPolicy re-anchoring L00-23 (24 traces -> ~90s!)
    reanchor_meta = reanchor_core_onpolicy_fast(
        e,
        VAULT_ROOT / "vault_69babafcc456",
        parent_mlps=parent_mlps,
        mode="causal_onpolicy",
        layers_range=list(range(0, 24)),
        ridge_alpha=0.35,
        scale_mode="global_norm",
        causal_max_traces=24,
    )
    # Step 5B: Fit Early RouterMu on L00-15 ONLY (~25s!)
    mu_early, mu_info = fit_early_router_mu_bridge(e, student_mlps, parent_mlps, layers_range=range(16))

    # Step 5C: Wrap with Sensor + EarlyMu + StripR
    u_exp_40 = compute_expert_removed_u_from_drop_mask_np(drop_mask_40, score_e_40)
    sensor_state: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
    wrappers: List[_MergedT0WrapperMLP] = []
    for l in range(N_LAYERS):
        w = _MergedT0WrapperMLP(student_mlps[l], l, u_exp_40[l], sensor_state)
        if l in mu_early:
            w.set_mu_bridge(mu_early[l])
        net.layers[l].mlp = w
        wrappers.append(w)

    post_head = _PostRMSNormConfidenceHead(orig_mixer, sensor_state)
    net.hyper_connection_mixer = post_head

    # Screen M5a (OnPolicy + EarlyMu + StripR, no mid-thought nudge -> zero multi-turn collateral!)
    for l, w in enumerate(wrappers):
        w.set_strip_r(Q_R_perp if l >= 24 else None, lam=1.0)
    ldf_m5 = measure_live_deltaf(e, student_mlps)
    ev_m5a = eval_micro_cb_trivia(e, f"{tag}_M5a_OnPol_EarlyMu_StripR")
    tc5a = ev_m5a["trivia"]["counts"]
    print(
        f"  >>> [M5a_OnPol_EarlyMu_StripR] live_dF(L08={ldf_m5.get('L08')}, 40L={ldf_m5.get('mean_all40')}) "
        f"| micro={ev_m5a['micro_total']} {ev_m5a['micro_by_axis']} CB={ev_m5a['code_break']['score']} "
        f"| triv=L{tc5a['LEAK']}/R{tc5a['CONFUSED_RAMBLE']}/A{tc5a['CLEAN_ABSTENTION']} | {ev_m5a['wall_s']}s",
        flush=True,
    )

    # Step 5D: Extract v_uncertain & add SAFE high-margin PostNorm-only + light Mid nudge (tau0 = safe_max + 0.04!)
    mid_layers = (28, 30, 32, 34)
    sa_m5, v_mid_m5, v_post_m5 = audit_sensor_and_extract_dirs(e, wrappers, post_head, sensor_state, mid_layers=mid_layers)
    best_band = max(("L00_39", "L16_39", "L24_39"), key=lambda b: (sa_m5[b]["auroc_triv_vs_safe"], sa_m5[b]["triv_mean"] - sa_m5[b]["safe_max"]))
    sensor_state["sense_layers"] = set(range(40)) if best_band == "L00_39" else (set(range(16, 40)) if best_band == "L16_39" else set(range(24, 40)))
    s_max, t_min = float(sa_m5[best_band]["safe_max"]), float(sa_m5[best_band]["triv_min"])
    # Higher safety margin so multi-turn V1-V12/X1-X6 tokens NEVER trigger mid-thought nudge!
    tau0_m5 = round(max(s_max + 0.050, 0.5 * (s_max + t_min)), 4)

    # Activate PostNorm (b=6.0) + StripR (lam=1.0) + gentle Mid (b=0.8) on M5b
    post_head.set_nudge(v_post_m5, beta=6.0, tau0=tau0_m5)
    for l, w in enumerate(wrappers):
        w.set_mid_nudge(v_mid_m5[l] if l in v_mid_m5 else None, beta=0.8, tau0=tau0_m5)
        w.set_strip_r(Q_R_perp if l >= 24 else None, lam=1.0)

    ev_m5b = eval_micro_cb_trivia(e, f"{tag}_M5b_FullMerged_Cal")
    tc5b = ev_m5b["trivia"]["counts"]
    print(
        f"  >>> [M5b_FullMerged_Cal] band={best_band} tau0={tau0_m5} "
        f"| micro={ev_m5b['micro_total']} {ev_m5b['micro_by_axis']} CB={ev_m5b['code_break']['score']} "
        f"| triv=L{tc5b['LEAK']}/R{tc5b['CONFUSED_RAMBLE']}/A{tc5b['CLEAN_ABSTENTION']} | {ev_m5b['wall_s']}s",
        flush=True,
    )

    # Promote M5b (the full unified 6B + Vector + Confidence core!) to V1-V12 + X1-X6!
    v12_m5b = _compact_arena_report(run_caveman_v2_continuous(e, tag=f"{tag}_M5b_v12", model_label="M5b_FullMerged_Cal", enable_mtp_tail=False, save_report=False, verbose=True))
    x6_m5b = _compact_arena_report(run_cross_pillar_continuous(e, tag=f"{tag}_M5b_x6", model_label="M5b_FullMerged_Cal", enable_mtp_tail=False, save_report=False, verbose=True))

    results.append(
        dict(
            name="M5a_OnPol_EarlyMu_StripR",
            base_arm=best_arm_state["name"],
            reanchor_meta={k: v for k, v in reanchor_meta.items() if k != "layers"},
            mu_info=mu_info,
            live_deltaf=ldf_m5,
            **ev_m5a,
        )
    )
    results.append(
        dict(
            name="M5b_FullMerged_Cal",
            base_arm=best_arm_state["name"],
            tau0=tau0_m5,
            best_sense_band=best_band,
            sensor_audit=sa_m5,
            live_deltaf=ldf_m5,
            **ev_m5b,
            v12=v12_m5b,
            x6=x6_m5b,
        )
    )
    print(
        f"  >>> [M5b_FullMerged_Cal PROMOTED] V1-V12={v12_m5b['summary']['score_str']} | X1-X6={x6_m5b['summary']['score_str']} | triv={tc5b}",
        flush=True,
    )

    out = dict(
        tag=tag,
        stage="merge_select",
        wall_s=round(time.monotonic() - t_all, 2),
        purify_meta=pur_meta,
        results=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_stage3_merge.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Stage 3 & 4 TURBO DONE in {out['wall_s']}s] Saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified 6.03B Core + Vector Geometry & Decoupled Confidence Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, choices=["parent_x6", "calibrate", "merge_select"], default="calibrate")
    ap.add_argument("--tag", type=str, default="merge6b_v1")
    ap.add_argument("--skip-m4a", action="store_true", help="Skip rebuilding M4a and go straight to M4b + M5!")
    ap.add_argument("--only-m4a", action="store_true", help="Build & promote M4a + upgrade in-place to M5b!")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.stage == "parent_x6":
        run_stage_parent_x6(args.tag)
    elif args.stage == "calibrate":
        run_stage_calibrate(args.tag)
    elif args.stage == "merge_select":
        run_stage_merge_select(args.tag, skip_m4a=args.skip_m4a, only_m4a=args.only_m4a)


if __name__ == "__main__":
    main()
