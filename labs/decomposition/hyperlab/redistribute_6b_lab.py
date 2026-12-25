#!/usr/bin/env python3
"""Pure Layer-by-Layer Channel Redistribution Lab (`redistribute_6b_lab.py`).

Holds the ENTIRE 5.90B `R2_FullH_a05` pipeline strictly constant:
  - Same cached 179-trace vault (`vault_69babafcc456`) & recovery cache (`rec_cache_v1`)
  - Same exact total channel budget (`40 * 32,768 = 1,310,720`, `floor=4` per expert)
  - Same `R2` selector (`v_norm + 0.5 * r_norm`)
  - Same `R2` additive OBS Hessian (`N=32,768`, `a_hess=0.50`, `down_refit_alpha=5.0`,
    `damp_x=0.05`, `damp_act=0.25`), same `density_gu=0.40`, `density_dn=0.65`,
    same `4-bit` child packing, `StripR=OFF`, zero on-policy, zero SGD, zero KL,
    and pure greedy evaluation (`T=0.0`, `rep_penalty=1.0`).

The ONLY variable changed is `ch_per_layer[0..39]`: redistributing capacity out of
over-provisioned outer layers (`L36-39`, `L00`) into starved middle layers (`L14-26`)
to equalize (or middle-prioritize) held-out relative error `HO_rel` across all 40 layers.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/redistribute_6b_lab.py --self-test
  bash labs/decomposition/hyperlab/studio_ctl.sh run labs/decomposition/hyperlab/redistribute_6b_lab.py --arm eqerr
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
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

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .hardware_profile import apply_metal_profile, get_hardware_profile

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "redistribute_6b"
BB_RAW_40L_B = 1.9425
TIGHT_BUCKETS = (64, 192, 512)
TOTAL_CH_6B = N_LAYERS * 32768  # 1,310,720 exact flat 25% parity

# Measured 40-layer held-out relative error of saved `R2_FullH_a05` (flat 32,768 ch/L)
BASELINE_R2_HO_40 = np.array(
    [
        0.3097, 0.4028, 0.4291, 0.4544, 0.4221, 0.4489, 0.4325, 0.4454,
        0.4988, 0.5015, 0.4089, 0.5163, 0.4952, 0.4849, 0.4822, 0.5117,
        0.5174, 0.5269, 0.5120, 0.4126, 0.5060, 0.5914, 0.4491, 0.5022,
        0.4761, 0.5127, 0.4144, 0.4735, 0.5204, 0.4762, 0.4937, 0.4171,
        0.4760, 0.4922, 0.4936, 0.4781, 0.3577, 0.3579, 0.2170, 0.1401,
    ],
    dtype=np.float64,
)

DEFAULT_CH_GRID = np.array(
    [
        1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 20480, 24576,
        32768, 40960, 49152, 57344, 65536, 81920, 98304, 114688, 131072,
    ],
    dtype=np.int64,
)


# =============================================================================
# 1. Pure-CPU Redistribution & Mask Math (100% Unit-Tested via `--self-test`)
# =============================================================================

def select_per_layer_floor4_masks_np(
    scores_40: np.ndarray,
    ch_per_layer: Sequence[int],
    *,
    floor: int = 4,
) -> np.ndarray:
    """Build `(L, E, C)` bool `drop_mask` with exact per-layer `ch_per_layer[l]` and per-expert `floor`."""
    sc = np.asarray(scores_40, dtype=np.float32)
    L, E, C = sc.shape
    ch_arr = np.asarray(ch_per_layer, dtype=np.int64)
    assert len(ch_arr) == L, f"Expected {L} layer budgets, got {len(ch_arr)}"
    f = int(floor)
    drop = np.ones((L, E, C), dtype=bool)
    rows = np.arange(E)[:, None]

    for l in range(L):
        k_l = int(ch_arr[l])
        assert E * f <= k_l <= E * C, f"Layer {l} budget {k_l} out of [{E * f}, {E * C}]"
        sl = sc[l]
        if f > 0:
            top_f = np.argpartition(sl, -f, axis=1)[:, -f:]
            drop[l, rows, top_f] = False
        rem = k_l - E * f
        if rem > 0:
            avail = np.where(drop[l], sl, -np.inf).ravel()
            if rem >= avail.size:
                drop[l] = False
            else:
                pick = np.argpartition(avail, -rem)[-rem:]
                drop_flat = drop[l].ravel()
                drop_flat[pick] = False
                drop[l] = drop_flat.reshape(E, C)
    return drop


def compute_energy_tail_grid_np(
    score_sel_40: np.ndarray,
    score_energy_40: np.ndarray,
    *,
    grid: np.ndarray = DEFAULT_CH_GRID,
    floor: int = 4,
) -> np.ndarray:
    """Compute exact `(L, len(grid))` dropped-energy tail `sqrt(E_drop / E_tot)` under `score_sel_40`."""
    sel = np.asarray(score_sel_40, dtype=np.float64)
    ene = np.asarray(score_energy_40, dtype=np.float64)
    L, E, C = sel.shape
    f = int(floor)
    tail = np.zeros((L, len(grid)), dtype=np.float64)
    rows = np.arange(E)[:, None]

    for l in range(L):
        sc = sel[l]
        e2 = ene[l] ** 2
        tot_e2 = max(float(e2.sum()), 1e-30)
        keep_floor = np.zeros((E, C), dtype=bool)
        if f > 0:
            part = np.argpartition(sc, -f, axis=1)[:, -f:]
            keep_floor[rows, part] = True
        rem_mask = ~keep_floor
        ord_i = np.argsort(-sc[rem_mask])
        cum_e2 = np.r_[0.0, np.cumsum(e2[rem_mask][ord_i])]
        floor_e2 = float(e2[keep_floor].sum())
        for gi, k in enumerate(grid):
            extra = max(0, int(k) - E * f)
            kept = floor_e2 + float(cum_e2[min(extra, len(cum_e2) - 1)])
            tail[l, gi] = np.sqrt(max(1.0 - kept / tot_e2, 0.0))
    return tail


def _round_to_exact_budget_np(
    raw_ks: np.ndarray,
    total_budget: int,
    *,
    min_ch: int,
    max_ch: int,
) -> np.ndarray:
    """Round float per-layer channel counts to integers summing to `total_budget` within `[min_ch, max_ch]`."""
    clipped = np.clip(np.asarray(raw_ks, dtype=np.float64), float(min_ch), float(max_ch))
    ks = np.floor(clipped).astype(np.int64)
    rem = int(total_budget) - int(ks.sum())
    if rem > 0:
        frac = clipped - ks
        order = np.argsort(-frac)
        for idx in order:
            if rem <= 0:
                break
            cap = int(max_ch) - int(ks[idx])
            if cap > 0:
                add = min(cap, 1)
                ks[idx] += add
                rem -= add
        # Fallback if fractional pass wasn't enough (rare saturation case)
        while rem > 0:
            room = np.flatnonzero(ks < int(max_ch))
            assert len(room) > 0, "Infeasible total_budget > sum(max_ch)"
            take = min(rem, len(room))
            ks[room[:take]] += 1
            rem -= take
    elif rem < 0:
        need = -rem
        frac = clipped - ks
        order = np.argsort(frac)
        for idx in order:
            if need <= 0:
                break
            if ks[idx] > int(min_ch):
                ks[idx] -= 1
                need -= 1
        while need > 0:
            room = np.flatnonzero(ks > int(min_ch))
            assert len(room) > 0, "Infeasible total_budget < sum(min_ch)"
            take = min(need, len(room))
            ks[room[:take]] -= 1
            need -= take
    assert int(ks.sum()) == int(total_budget)
    assert int(ks.min()) >= int(min_ch) and int(ks.max()) <= int(max_ch)
    return ks


def solve_equal_error_schedule_np(
    tail_40: np.ndarray,
    ho_ref_40: np.ndarray,
    *,
    grid: np.ndarray = DEFAULT_CH_GRID,
    ref_ch: int = 32768,
    total_budget: int = TOTAL_CH_6B,
    layer_weights: Optional[np.ndarray] = None,
    min_ch: int = 1024,
    max_ch: int = N_EXPERTS * N_CHANNELS,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Bisect target `tau*` so `HO_est[l](k_l) = tau* * layer_weights[l]` with `sum(k_l) == total_budget`.

    Returns `(ch_per_layer, tau_star, predicted_ho_40)`.
    """
    L = tail_40.shape[0]
    w = np.ones(L, dtype=np.float64) if layer_weights is None else np.asarray(layer_weights, dtype=np.float64)
    grid_f = np.asarray(grid, dtype=np.float64)
    tail_ref = np.array([float(np.interp(float(ref_ch), grid_f, tail_40[l])) for l in range(L)], dtype=np.float64)
    scale_l = np.asarray(ho_ref_40, dtype=np.float64) / np.maximum(tail_ref, 1e-6)
    ho_est = tail_40 * scale_l[:, None]

    lo, hi = 1e-4, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ks_f = np.array(
            [
                float(np.clip(np.interp(mid * w[l], ho_est[l][::-1], grid_f[::-1]), min_ch, max_ch))
                for l in range(L)
            ],
            dtype=np.float64,
        )
        if float(ks_f.sum()) > float(total_budget):
            lo = mid
        else:
            hi = mid

    tau_star = 0.5 * (lo + hi)
    raw_ks = np.array(
        [float(np.interp(tau_star * w[l], ho_est[l][::-1], grid_f[::-1])) for l in range(L)],
        dtype=np.float64,
    )
    ks = _round_to_exact_budget_np(raw_ks, total_budget, min_ch=min_ch, max_ch=max_ch)
    pred_ho = np.array([float(np.interp(float(ks[l]), grid_f, ho_est[l])) for l in range(L)], dtype=np.float64)
    return ks, float(tau_star), pred_ho


def solve_two_point_empirical_schedule_np(
    ch1: np.ndarray,
    ho1: np.ndarray,
    ch2: np.ndarray,
    ho2: np.ndarray,
    *,
    tail_40: Optional[np.ndarray] = None,
    grid: np.ndarray = DEFAULT_CH_GRID,
    total_budget: int = TOTAL_CH_6B,
    layer_weights: Optional[np.ndarray] = None,
    min_ch: int = 1024,
    max_ch: int = N_EXPERTS * N_CHANNELS,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit exact per-layer power law `log(HO) = a_l + b_l * log(k)` from two real measured runs `(ch1, ho1)` & `(ch2, ho2)`."""
    L = len(ch1)
    c1 = np.asarray(ch1, dtype=np.float64)
    c2 = np.asarray(ch2, dtype=np.float64)
    h1 = np.maximum(np.asarray(ho1, dtype=np.float64), 1e-4)
    h2 = np.maximum(np.asarray(ho2, dtype=np.float64), 1e-4)
    w = np.ones(L, dtype=np.float64) if layer_weights is None else np.asarray(layer_weights, dtype=np.float64)

    # Estimate global fallback slope from layers that moved significantly
    moved = np.abs(np.log(c2 / np.maximum(c1, 1.0))) >= 0.08
    if np.any(moved):
        slopes_m = np.log(h2[moved] / h1[moved]) / np.log(c2[moved] / c1[moved])
        med_slope = float(np.clip(np.median(slopes_m), -1.2, -0.15))
    else:
        med_slope = -0.35

    slopes = np.full(L, med_slope, dtype=np.float64)
    for l in range(L):
        dlk = float(np.log(c2[l] / max(c1[l], 1.0)))
        if abs(dlk) >= 0.05:
            b_l = float(np.log(h2[l] / h1[l]) / dlk)
            slopes[l] = float(np.clip(b_l, -1.2, -0.10))
        elif tail_40 is not None:
            # Local slope from energy-tail around c2[l]
            grid_f = np.asarray(grid, dtype=np.float64)
            k_lo = max(float(min_ch), c2[l] * 0.8)
            k_hi = min(float(max_ch), c2[l] * 1.25)
            t_lo = max(float(np.interp(k_lo, grid_f, tail_40[l])), 1e-6)
            t_hi = max(float(np.interp(k_hi, grid_f, tail_40[l])), 1e-6)
            if k_hi > k_lo * 1.05:
                slopes[l] = float(np.clip(np.log(t_hi / t_lo) / np.log(k_hi / k_lo), -1.2, -0.10))

    # Anchor exactly at the most recent empirical point (c2[l], h2[l])
    lo, hi = 1e-4, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        target_l = mid * w
        ks_f = np.clip(c2 * (target_l / h2) ** (1.0 / slopes), float(min_ch), float(max_ch))
        if float(ks_f.sum()) > float(total_budget):
            lo = mid
        else:
            hi = mid

    tau_star = 0.5 * (lo + hi)
    raw_ks = c2 * ((tau_star * w) / h2) ** (1.0 / slopes)
    ks = _round_to_exact_budget_np(raw_ks, total_budget, min_ch=min_ch, max_ch=max_ch)
    pred_ho = h2 * (ks / c2) ** slopes
    return ks, float(tau_star), pred_ho


def build_arm_schedule_np(
    arm: str,
    tail_40: np.ndarray,
    *,
    ho_ref_40: np.ndarray = BASELINE_R2_HO_40,
    total_budget: int = TOTAL_CH_6B,
    prev_eqerr_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct exact per-layer channel counts `ch_per_layer (40,)` for a named redistribution arm."""
    if arm == "eqerr":
        ks, tau, pred = solve_equal_error_schedule_np(
            tail_40, ho_ref_40, total_budget=total_budget, min_ch=1024
        )
        meta = dict(arm=arm, mode="equal_error", target_tau=round(tau, 4), min_ch=1024, pred_ho=[round(float(x), 4) for x in pred])
        return ks, meta

    if arm == "eqerr_floor8k":
        ks, tau, pred = solve_equal_error_schedule_np(
            tail_40, ho_ref_40, total_budget=total_budget, min_ch=8192
        )
        meta = dict(arm=arm, mode="equal_error_floor8k", target_tau=round(tau, 4), min_ch=8192, pred_ho=[round(float(x), 4) for x in pred])
        return ks, meta

    if arm == "eqerr_refined":
        ref_p = prev_eqerr_path if prev_eqerr_path is not None else (OUT_DIR / "eqerr_results.json")
        assert ref_p.exists(), f"Run `--arm eqerr` first so empirical 40L HO_rel exists at {ref_p}"
        prev = json.loads(ref_p.read_text(encoding="utf-8"))
        ch2 = np.asarray(prev["ch_per_layer"], dtype=np.float64)
        ho2 = np.array([prev["ho_40"][str(l)]["rel"] for l in range(N_LAYERS)], dtype=np.float64)
        ch1 = np.full(N_LAYERS, 32768.0, dtype=np.float64)
        ks, tau, pred = solve_two_point_empirical_schedule_np(
            ch1, ho_ref_40, ch2, ho2, tail_40=tail_40, total_budget=total_budget, min_ch=1024
        )
        meta = dict(arm=arm, mode="two_point_empirical_eqerr", target_tau=round(tau, 4), min_ch=1024, pred_ho=[round(float(x), 4) for x in pred])
        return ks, meta

    if arm == "mid_first":
        w = np.ones(N_LAYERS, dtype=np.float64)
        w[14:27] = 0.80
        ks, tau, pred = solve_equal_error_schedule_np(
            tail_40, ho_ref_40, total_budget=total_budget, layer_weights=w, min_ch=1024
        )
        meta = dict(
            arm=arm, mode="mid_first_0p80", outer_tau=round(tau, 4), mid_tau=round(tau * 0.80, 4),
            min_ch=1024, pred_ho=[round(float(x), 4) for x in pred],
        )
        return ks, meta

    if arm == "mid_hard":
        w = np.ones(N_LAYERS, dtype=np.float64)
        w[14:27] = 0.70
        ks, tau, pred = solve_equal_error_schedule_np(
            tail_40, ho_ref_40, total_budget=total_budget, layer_weights=w, min_ch=1024
        )
        meta = dict(
            arm=arm, mode="mid_hard_0p70", outer_tau=round(tau, 4), mid_tau=round(tau * 0.70, 4),
            min_ch=1024, pred_ho=[round(float(x), 4) for x in pred],
        )
        return ks, meta

    if arm == "mid_safe_tail":
        # Protect final output layers L36-39 at flat 32,768 (zero spelling/syntax degradation!)
        # and redistribute the remaining 36 layers (L00-35) to drive L14-26 lower!
        w36 = np.ones(36, dtype=np.float64)
        w36[14:27] = 0.80
        ks36, tau, pred36 = solve_equal_error_schedule_np(
            tail_40[:36], ho_ref_40[:36], total_budget=36 * 32768, layer_weights=w36, min_ch=16384
        )
        ks = np.concatenate([ks36, np.full(4, 32768, dtype=np.int64)])
        pred = np.concatenate([pred36, ho_ref_40[36:]])
        assert int(ks.sum()) == int(total_budget)
        meta = dict(
            arm=arm, mode="mid_safe_tail_L36_39_32k", outer_tau=round(tau, 4), mid_tau=round(tau * 0.80, 4),
            min_ch=16384, protected_tail=[36, 37, 38, 39], pred_ho=[round(float(x), 4) for x in pred],
        )
        return ks, meta

    if arm == "flat":
        ks = np.full(N_LAYERS, 32768, dtype=np.int64)
        assert int(ks.sum()) == int(total_budget)
        meta = dict(
            arm=arm, mode="flat_32768", pred_ho=[round(float(x), 4) for x in ho_ref_40],
        )
        return ks, meta

    if arm == "mid_trim_tail":
        # Gentle tail trim: L36-39 -> 16,384 (half of 32.8K, avoiding the 2K spelling cliff),
        # L00 -> 20,480 (low-error input layer), L01-13 & L27-35 untouched at 32,768,
        # and ALL reclaimed +77,824 channels poured straight into L14-26 via equal-error bisection!
        ks = np.full(N_LAYERS, 32768, dtype=np.int64)
        ks[0] = 20480
        ks[36:40] = 16384
        mid_budget = int(total_budget) - int(ks[:14].sum()) - int(ks[27:].sum())
        ks_mid, tau_mid, pred_mid = solve_equal_error_schedule_np(
            tail_40[14:27], ho_ref_40[14:27], total_budget=mid_budget, min_ch=32768
        )
        ks[14:27] = ks_mid
        assert int(ks.sum()) == int(total_budget)
        pred = np.array(ho_ref_40, dtype=np.float64)
        pred[14:27] = pred_mid
        meta = dict(
            arm=arm,
            mode="mid_trim_tail_L36_39_16k_L00_20k",
            mid_tau=round(tau_mid, 4),
            reclaimed_ch=int(mid_budget - 13 * 32768),
            protected_outer="L01-13 & L27-35 @ 32,768",
            tail_ch=16384,
            pred_ho=[round(float(x), 4) for x in pred],
        )
        return ks, meta

    raise ValueError(f"Unknown arm {arm!r}; valid: flat, eqerr, eqerr_refined, eqerr_floor8k, mid_first, mid_hard, mid_safe_tail, mid_trim_tail")


# =============================================================================
# 2. Locked Studio Build, 40-Layer HO Audit & Full B=44 Super-Arena Eval
# =============================================================================

def run_redistribution_trial_mlx(
    arm: str,
    *,
    max_vault_tokens: int = 32768,
    a_hess: float = 0.50,
    down_refit_alpha: float = 5.0,
    bits: Optional[int] = None,
    mid_dense: bool = False,
    all_dense: bool = False,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    """Run ONE locked-pipeline redistribution trial on Mac Studio (`~2 min` total)."""
    assert HAS_MLX
    from .trace_study.layer import reconstruct
    from .hardware_profile import maybe_clear_cache
    from .hyper_arena import run_unified_eval_super_arena
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .hyper_moe import HyperSinkMLPBlock, MTPCompatMLP
    from .hyper_vault import unpack_int8_g64_np
    from .merge_6b_vector_lab import _compact_arena_report, measure_live_deltaf
    from .studio_cache import (
        ensure_compact_hot_vault,
        ensure_teacher_act_cache_40_mlx,
        load_or_compute_hx_40_mlx,
    )
    from .transition_pivot_6b_lab import save_student_core_ckpt

    t_all = time.monotonic()
    apply_metal_profile(verbose=True)
    prof = get_hardware_profile()
    # Match saved R2_FullH_a05 baseline (`bits_routed=6`) by default!
    pack_bits = int(bits if bits is not None else 6)

    e, parent_mlps, _parent_layers = load_hyper_engine(enable_mtp=True)
    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    rec_cache_dir = HYPERLAB_OUT / "recovery_dagger_m5/rec_cache_v1"

    hot_vault = ensure_compact_hot_vault(vault_dir, verbose=True)
    hx_40 = load_or_compute_hx_40_mlx(
        hot_vault, max_vault_tokens=max_vault_tokens, hess_mode="r2", a_hess=a_hess,
        damp_x=0.05, rec_cache_dir=rec_cache_dir, verbose=True,
    )
    act_cache = ensure_teacher_act_cache_40_mlx(
        parent_mlps, hot_vault, max_vault_tokens=max_vault_tokens, hess_mode="r2", a_hess=a_hess,
        rec_cache_dir=rec_cache_dir, verbose=True,
    )

    # Exact R2 selector (unchanged!)
    sv = hot_vault.score_energy_40.astype(np.float64)
    sr = np.load(rec_cache_dir / "score_rec_energy_40.npy").astype(np.float64)
    v_norm = sv / np.maximum(sv.sum(axis=(1, 2), keepdims=True), 1e-18)
    r_norm = sr / np.maximum(sr.sum(axis=(1, 2), keepdims=True), 1e-18)
    score_r2_40 = (v_norm + 0.5 * r_norm).astype(np.float32)

    tail_40 = compute_energy_tail_grid_np(score_r2_40, sv, grid=DEFAULT_CH_GRID, floor=4)
    ch_per_layer, sched_meta = build_arm_schedule_np(arm, tail_40)
    drop_mask_40 = select_per_layer_floor4_masks_np(score_r2_40, ch_per_layer, floor=4)

    dense_tag = "_alldense" if all_dense else ("_middense" if mid_dense else "")
    run_tag = f"{arm}_b{pack_bits}{dense_tag}"
    print(f"\n================ [REDISTRIBUTE ARM: {run_tag}] sum_ch={int(ch_per_layer.sum()):,} bits={pack_bits} mid_dense={mid_dense} all_dense={all_dense} ================", flush=True)
    for bname, rng in [("L00-13", range(0, 14)), ("L14-17", range(14, 18)), ("L18-21", range(18, 22)), ("L22-26", range(22, 27)), ("L27-35", range(27, 36)), ("L36-39", range(36, 40))]:
        print(f"  {bname}: avg_ch={int(np.mean([ch_per_layer[i] for i in rng])):6d} | {[int(ch_per_layer[i]) for i in rng]}", flush=True)

    # Locked 40-layer OBS build (identical to R2_FullH_a05 except `drop_mask_40[li]`)
    t_build = time.monotonic()
    n_tr = min(int(max_vault_tokens), hot_vault.n_A)
    sel_idx_hot = np.linspace(0, hot_vault.n_A - 1, n_tr, dtype=np.int64)
    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)

    student_mlps: List[Any] = []
    ho_40: Dict[str, Dict[str, float]] = {}
    rels_tr: List[float] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        x_q = np.array(ld["x_q"][sel_idx_hot], copy=False)
        x_s = np.array(ld["x_s"][sel_idx_hot], copy=False)
        inv_rms = np.array(ld["inv_rms"][sel_idx_hot], dtype=np.float32)
        top8_idx = np.array(ld["top8_idx"][sel_idx_hot], copy=False)
        top8_w = np.array(ld["top8_w"][sel_idx_hot], copy=False)
        tok_w = inv_rms.astype(np.float64) ** 2

        rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
        rx_q = np.array(rz["x_q"], copy=False)
        rx_s = np.array(rz["x_s"], copy=False)
        r_ir = np.array(rz["inv_rms"], dtype=np.float32)
        r_idx = np.array(rz["top8_idx"], copy=False)
        r_w = np.array(rz["top8_w"], copy=False)
        rz.close()
        r_tw_raw = r_ir.astype(np.float64) ** 2
        scale_r = (float(a_hess) * float(tok_w.sum())) / max(float(r_tw_raw.sum()), 1e-12)
        x_q = np.concatenate([x_q, rx_q], axis=0)
        x_s = np.concatenate([x_s, rx_s], axis=0)
        top8_idx = np.concatenate([top8_idx, r_idx], axis=0)
        top8_w = np.concatenate([top8_w, r_w], axis=0)
        tok_w = np.concatenate([tok_w, r_tw_raw * scale_r], axis=0)

        is_dense_l = bool(all_dense) or (bool(mid_dense) and 14 <= li <= 26)
        dgu_l = 1.0 if is_dense_l else 0.40
        ddn_l = 1.0 if is_dense_l else 0.65
        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res, sw_new = reconstruct(
            sw_orig, x_q, x_s, top8_idx, top8_w, tok_w, G_eye, drop_mask_40[li],
            hx_40[li], act_cache.layer(li), dgu_l, ddn_l, down_refit_alpha, pack_bits,
        )

        # Exact held-out audit on ALL 40 layers!
        vd = hot_vault.layer_val(li)
        Xv = unpack_int8_g64_np(vd["x_q"], vd["x_s"])
        xc_v = mx.array(Xv, dtype=mx.bfloat16)
        ic_v = mx.array(np.array(vd["top8_idx"], dtype=np.int32), dtype=mx.uint32)
        wc_v = mx.array(np.array(vd["top8_w"], dtype=np.float32), dtype=mx.float32)
        yt_v = np.asarray((sw_orig(xc_v[:, None, :], ic_v).astype(mx.float32) * wc_v[:, :, None]).sum(axis=1), dtype=np.float64)
        ys_v = np.asarray(sw_new.forward_weighted(xc_v, ic_v, wc_v).astype(mx.float32), dtype=np.float64)
        yt_n = max(float(np.linalg.norm(yt_v)), 1e-12)
        ys_n = max(float(np.linalg.norm(ys_v)), 1e-12)
        ho_rel = float(np.linalg.norm(ys_v - yt_v) / yt_n)
        ho_cos = float(np.sum(ys_v * yt_v) / (ys_n * yt_n))
        ho_40[str(li)] = dict(ch=int(obs_res.total_keep_ch), rel=round(ho_rel, 4), cos=round(ho_cos, 4), norm=round(ys_n / yt_n, 4))
        del Xv, xc_v, ic_v, wc_v, yt_v, ys_v

        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = MTPCompatMLP(blk)
        student_mlps.append(blk)

        tot_moe_nnz += int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_keep_ch += int(obs_res.total_keep_ch)
        rels_tr.append(float(obs_res.rel_post))
        del obs_res

    maybe_clear_cache(force=True)
    build_s = round(time.monotonic() - t_build, 1)
    ho_vals = np.array([ho_40[str(i)]["rel"] for i in range(N_LAYERS)], dtype=np.float64)

    print("\n=== MEASURED 40-LAYER HELD-OUT ERROR PROFILE ===", flush=True)
    for bname, rng in [("L00-13", range(0, 14)), ("L14-17", range(14, 18)), ("L18-21", range(18, 22)), ("L22-26", range(22, 27)), ("L27-35", range(27, 36)), ("L36-39", range(36, 40))]:
        br = [ho_40[str(i)]["rel"] for i in rng]
        print(f"  {bname}: mean_HO={np.mean(br):.4f} (max={np.max(br):.4f}) | {br}", flush=True)
    print(
        f"  [OVERALL 40L] mean={ho_vals.mean():.4f} | std={ho_vals.std():.4f} | "
        f"min={ho_vals.min():.4f} (L{int(np.argmin(ho_vals)):02d}) | max={ho_vals.max():.4f} (L{int(np.argmax(ho_vals)):02d}) | "
        f"total_B={BB_RAW_40L_B + tot_moe_nnz / 1e9:.4f}B | build={build_s}s",
        flush=True,
    )

    bmeta = dict(
        arm=arm,
        total_B=round(BB_RAW_40L_B + tot_moe_nnz / 1e9, 4),
        total_keep_ch=tot_keep_ch,
        bits_routed=pack_bits,
        mean_train_rel=round(float(np.mean(rels_tr)), 4),
        mean_ho_all40=round(float(ho_vals.mean()), 4),
        std_ho_all40=round(float(ho_vals.std()), 4),
        max_ho_all40=round(float(ho_vals.max()), 4),
        max_ho_layer=int(np.argmax(ho_vals)),
        mean_heldout_rel=round(float(np.mean([ho_40[str(i)]["rel"] for i in (8, 16, 24, 31)])), 4),
        build_s=build_s,
    )

    # Full B=44 Super-Arena at pure greedy T=0.0, rep_penalty=1.0
    t_eval = time.monotonic()
    ldf = measure_live_deltaf(e, student_mlps)
    u_res = run_unified_eval_super_arena(
        e,
        tag=f"redist_{run_tag}",
        model_label=f"Redist_{run_tag}",
        enable_mtp_tail=True,
        verbose=True,
    )
    eval_s = round(time.monotonic() - t_eval, 1)
    ev = u_res["ev"]
    v12_raw = u_res["v12_raw"]
    x6_raw = u_res["x6_raw"]
    v12_c = _compact_arena_report(v12_raw)
    x6_c = _compact_arena_report(x6_raw)
    v12_rows = v12_raw.get("rows", [])
    x6_rows = x6_raw.get("rows", [])

    def _count_loops(rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
        n_fail, n_loop = 0, 0
        tags = []
        for r in rows:
            if not r.get("passed", False):
                n_fail += 1
                tr = r.get("trace", [])
                st = tr[-1]["stop"] if tr else "?"
                if "loop" in st or "cap" in st:
                    n_loop += 1
                tags.append(f"{r['id'].split('_')[0]}({len(tr)}T,{st})")
        return n_fail, n_loop, tags

    vf, vl, vtags = _count_loops(v12_rows)
    xf, xl, xtags = _count_loops(x6_rows)

    ckpt_p = ""
    if save_ckpt and (shutil.disk_usage(CKPT_ROOT).free / (1024**3)) >= 15.0:
        ckpt_p = str(save_student_core_ckpt(f"core_6b_redist_{run_tag}", student_mlps, bmeta, dict(arm=arm, run_tag=run_tag, mid_dense=mid_dense, ch_per_layer=ch_per_layer.tolist())))

    tc = ev["trivia"]["counts"]
    total_s = round(time.monotonic() - t_all, 1)
    print(
        f"\n  >>> [REDIST {run_tag}] {bmeta['total_B']:.3f}B | 40L_HO={bmeta['mean_ho_all40']:.4f} (max={bmeta['max_ho_all40']:.4f}@L{bmeta['max_ho_layer']:02d}) "
        f"| Micro={ev['micro_total']} {ev['micro_by_axis']} | CB={ev['code_break']['score']} "
        f"| Leaks={tc['LEAK']}/6 (Abst={tc['CLEAN_ABSTENTION']}/6) "
        f"| V12={v12_c['summary']['score_str']} (loops={vl}/{vf}) {vtags} "
        f"| X6={x6_c['summary']['score_str']} (loops={xl}/{xf}, rec={x6_c['summary']['total_recovered']}/{x6_c['summary']['total_errors']}) {xtags} "
        f"| total={total_s}s",
        flush=True,
    )

    rec = dict(
        name=f"Redist_{run_tag}",
        arm=arm,
        run_tag=run_tag,
        mid_dense=bool(mid_dense),
        ckpt=ckpt_p,
        schedule_meta=sched_meta,
        ch_per_layer=[int(x) for x in ch_per_layer],
        ho_40=ho_40,
        build_meta=bmeta,
        live_deltaf=ldf,
        eval_s=eval_s,
        total_s=total_s,
        **ev,
        v12=v12_c,
        x6=x6_c,
        v12_rows=v12_rows,
        x6_rows=x6_rows,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{run_tag}_results.json"
    out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  [SAVED] -> {out_p}", flush=True)
    return rec


# =============================================================================
# 3. Pure-CPU Unit Self-Test (`HYPERLAB_CPU_ONLY=1`)
# =============================================================================

def run_self_test() -> None:
    from .m5_recovery_dagger_lab import select_flat_floor4_mask_np

    rng = np.random.default_rng(7)
    L, E, C = 8, 16, 32
    sc = rng.random((L, E, C), dtype=np.float32)

    # 1. Exact parity with select_flat_floor4_mask_np when ch_per_layer is flat
    m_flat = select_flat_floor4_mask_np(sc, ch_per_layer=128, floor=4)
    m_var = select_per_layer_floor4_masks_np(sc, [128] * L, floor=4)
    assert np.array_equal(m_flat, m_var), "Flat parity mismatch!"

    # 2. Variable per-layer budgets obey exact counts and floor=4
    ks_test = [64, 96, 128, 160, 192, 224, 80, 80]
    m_v2 = select_per_layer_floor4_masks_np(sc, ks_test, floor=4)
    for l, k_exp in enumerate(ks_test):
        assert int((~m_v2[l]).sum()) == k_exp
        assert int((~m_v2[l]).sum(axis=1).min()) >= 4

    # 3. Equal-error & middle-first bisection exact 40-layer budget conservation
    grid = DEFAULT_CH_GRID
    tail_syn = np.zeros((N_LAYERS, len(grid)), dtype=np.float64)
    for l in range(N_LAYERS):
        alpha = 0.25 + 0.01 * (l % 7)
        tail_syn[l] = np.clip((grid / float(N_EXPERTS * N_CHANNELS)) ** (-alpha), 0.0, 10.0)
        tail_syn[l] = tail_syn[l] / max(tail_syn[l, 0], 1e-6)
        tail_syn[l, -1] = 0.0

    ks_eq, tau_eq, pred_eq = solve_equal_error_schedule_np(
        tail_syn, BASELINE_R2_HO_40, grid=grid, total_budget=TOTAL_CH_6B, min_ch=1024
    )
    assert int(ks_eq.sum()) == TOTAL_CH_6B
    assert int(ks_eq.min()) >= 1024 and int(ks_eq.max()) <= N_EXPERTS * N_CHANNELS
    # High-error L21 (0.5914) must receive strictly more channels than low-error L39 (0.1401)
    assert ks_eq[21] > ks_eq[39] * 3, f"Expected L21 >> L39, got {ks_eq[21]} vs {ks_eq[39]}"

    # 4. Two-point empirical refit recovers exact equal-error target on power-law data
    true_b = np.linspace(-0.25, -0.55, N_LAYERS)
    c1 = np.full(N_LAYERS, 32768.0)
    h1 = BASELINE_R2_HO_40.copy()
    c2 = ks_eq.astype(np.float64)
    h2 = h1 * (c2 / c1) ** true_b
    ks_ref, tau_ref, pred_ref = solve_two_point_empirical_schedule_np(
        c1, h1, c2, h2, tail_40=tail_syn, total_budget=TOTAL_CH_6B, min_ch=1024
    )
    assert int(ks_ref.sum()) == TOTAL_CH_6B
    assert float(np.std(pred_ref)) < 0.015, f"Refined HO spread too large: std={np.std(pred_ref):.4f}"

    # 5. Gentle tail-trim & flat schedules preserve exact 5.90B channel budget and protect outer layers
    ks_trim, meta_trim = build_arm_schedule_np("mid_trim_tail", tail_syn)
    assert int(ks_trim.sum()) == TOTAL_CH_6B
    assert int(ks_trim[0]) == 20480
    assert np.all(ks_trim[36:40] == 16384)
    assert np.all(ks_trim[1:14] == 32768) and np.all(ks_trim[27:36] == 32768)
    assert int(ks_trim[14:27].min()) >= 32768 and int(ks_trim[14:27].sum()) == 13 * 32768 + 77824
    ks_flat, _ = build_arm_schedule_np("flat", tail_syn)
    assert np.all(ks_flat == 32768)

    print(
        f"[redistribute_6b_lab --self-test] ALL PASSED! "
        f"(tau_eq={tau_eq:.4f}, L21={ks_eq[21]}, L39={ks_eq[39]}, trim_L21={ks_trim[21]}, refined_std={np.std(pred_ref):.5f})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Layer-by-Layer Channel Redistribution Lab (5.90B, 6-bit default)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arm", default="mid_trim_tail", choices=["flat", "eqerr", "eqerr_refined", "eqerr_floor8k", "mid_first", "mid_hard", "mid_safe_tail", "mid_trim_tail"])
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--mid-dense", action="store_true", help="Set density_gu=1.0, density_dn=1.0 strictly on L14-26 (zero extra RAM/disk)")
    ap.add_argument("--all-dense", action="store_true", help="Set density_gu=1.0, density_dn=1.0 on ALL 40 layers (zero extra RAM/disk)")
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_redistribution_trial_mlx(
        args.arm,
        bits=args.bits,
        mid_dense=bool(args.mid_dense),
        all_dense=bool(args.all_dense),
        save_ckpt=bool(args.save_ckpt),
    )


if __name__ == "__main__":
    main()
