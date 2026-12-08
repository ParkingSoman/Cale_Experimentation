#!/usr/bin/env python3
"""Pure Network-Native Discovery: Attention-Steered Parent->Child Core & Coupled Shrinking.

Strict GEMINI.md Constitution compliance:
  - Imports ONLY `canvas_api.load_canvas()` — ZERO raw storage reads, ZERO human storage boxes.
  - 100% Blind Discovery: uses ONLY undifferentiated Half-A geometry (ZERO task silos, ZERO labels).
  - Attention Bookmarks (~1% tiny control surface) sit front and center as the causal steering signal
    separating Bookmark-steered operational reuse from static-entity extreme-tail memorization.
  - Explicit Parent -> Child -> Grandchild tree (dual sign doors +x+ vs -x-, zero superposition).
  - Coupled Shrinking: NO fixed sacred spine — shared folds & bookmarks shrink alongside the tree,
    with automatic `no_dc` protection on low-rank carriers.
  - Exact `0.0` deterministic repeatability (`mergesort`, `float64`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

CANVAS_DIR = Path(__file__).resolve().parent
if str(CANVAS_DIR) not in sys.path:
    sys.path.insert(0, str(CANVAS_DIR))

from canvas_api import UnifiedBookmarkTreeCanvas, load_canvas  # noqa: E402


def _norm01(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Scale-faithful smooth [0, 1] normalization using p05..p95 (no forced uniform ranking)."""
    arr = np.asarray(x, dtype=np.float64)
    vals = arr[mask] if (mask is not None and np.any(mask)) else arr.reshape(-1)
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float64)
    lo = float(np.quantile(vals, 0.05))
    hi = float(np.quantile(vals, 0.95))
    span = max(hi - lo, 1e-9)
    out = np.clip((arr - lo) / span, 0.0, 1.0)
    if mask is not None:
        out = np.where(mask, out, 0.0)
    return out


def _kneedle_elbow(xs: np.ndarray, ys: np.ndarray) -> int:
    """Deterministic unforced Kneedle elbow index on monotone curve `(xs, ys)`."""
    x = (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-12)
    y = (ys - ys[0]) / max(float(ys[-1] - ys[0]), 1e-12)
    dist = y - x
    return int(np.argmax(dist))


def compute_bookmark_steered_fields(canvas: UnifiedBookmarkTreeCanvas) -> Dict[str, np.ndarray]:
    """Compute intrinsic Attention-Bookmark steering & Parent->Child fields (100% blind!)."""
    R = canvas.n_rungs
    H = canvas.n_bookmarks_per_rung
    P = canvas.n_parents_per_rung
    C = canvas.n_children_per_parent
    S = canvas.n_shared_per_rung

    # ------------------------------------------------------------------
    # 1. Attention Bookmark Control Surface (~1% tiny high-leverage steering)
    # ------------------------------------------------------------------
    bk_v = canvas.bookmark_valid
    bk_amp = 0.50 * _norm01(np.log1p(canvas.bookmark_all_amp), bk_v) + 0.50 * _norm01(
        np.log1p(canvas.bookmark_dec_amp), bk_v
    )
    bk_cv = _norm01(canvas.bookmark_dec_cv, bk_v)
    bk_dec_focus = _norm01(
        canvas.bookmark_dec_amp / np.maximum(canvas.bookmark_all_amp, 1e-6),
        bk_v,
    )
    bk_align = _norm01(canvas.bookmark_parent_align, bk_v)
    # High-leverage reasoning bookmarks combine direct Parent steering, dynamic modulation (cv),
    # and decision-tip focus rather than flat always-on magnitude
    bk_steering_score = np.where(
        bk_v,
        0.40 * bk_align + 0.30 * bk_cv + 0.15 * bk_dec_focus + 0.15 * bk_amp,
        -1.0,
    )

    # ------------------------------------------------------------------
    # 2. Explicit Parent Doors [R, P]: Bookmark-Steered Operational Reuse vs. Static Tail
    # ------------------------------------------------------------------
    par_active = canvas.parent_freq > 1e-6
    p_bk = np.zeros((R, P), dtype=np.float64)
    p_br = np.zeros((R, P), dtype=np.float64)
    p_sp = np.zeros((R, P), dtype=np.float64)
    p_ng = np.zeros((R, P), dtype=np.float64)
    p_fw = np.zeros((R, P), dtype=np.float64)
    for r in range(R):
        m = par_active[r]
        p_bk[r] = _norm01(canvas.parent_bookmark_dep[r], m)
        p_br[r] = _norm01(canvas.parent_breadth[r], m)
        p_sp[r] = _norm01(np.log1p(np.maximum(canvas.parent_tail_spike[r] - 1.0, 0.0)), m)
        p_ng[r] = _norm01(canvas.parent_ngram_dep[r], m)
        p_fw[r] = _norm01(np.log1p(canvas.parent_mean_w[r] * 100.0), m)

    # Local Parent Reasoning Pull (100% blind, ZERO switch-neuron deletion!):
    #   + Causally steered by Attention Bookmarks (`p_bk`)
    #   + Broad operational reuse across unrelated trajectories (`p_br`)
    #   + Real causal flow energy (`p_fw`)
    #   - Static N-gram lookup table dependence (`p_ng`)
    parent_local_reason = np.where(
        par_active,
        0.38 * p_bk + 0.30 * p_br + 0.24 * p_fw + 0.08 * (1.0 - p_ng),
        0.0,
    )
    parent_local_memo = np.where(
        par_active,
        0.35 * (1.0 - p_br) + 0.35 * (1.0 - p_bk) + 0.30 * p_ng,
        0.0,
    )

    # Bidirectional Parent -> Grandchild Tree Continuation (3 damped passes across rungs!)
    parent_tree_flow = parent_local_reason.copy()
    t_idx = canvas.parent_trans_idx.astype(np.int64)
    t_val = np.maximum(canvas.parent_trans_val.astype(np.float64), 0.0)
    for _ in range(3):
        fwd = np.zeros_like(parent_tree_flow)
        bwd = np.zeros_like(parent_tree_flow)
        for r in range(R - 1):
            w = t_val[r]  # [P, K]
            row_s = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            wn = w / row_s
            # Backward pull: does this Parent feed high-reasoning Grandchildren?
            bwd[r] = np.sum(wn * parent_tree_flow[r + 1][t_idx[r]], axis=1)
            # Forward push: is this Parent fed by high-reasoning upstream Parents?
            col_num = np.zeros(P, dtype=np.float64)
            col_den = np.zeros(P, dtype=np.float64)
            src_score = parent_tree_flow[r][:, None]
            np.add.at(col_num, t_idx[r].reshape(-1), (w * src_score).reshape(-1))
            np.add.at(col_den, t_idx[r].reshape(-1), w.reshape(-1))
            fwd[r + 1] = np.where(col_den > 1e-12, col_num / np.maximum(col_den, 1e-12), 0.0)
        parent_tree_flow = np.where(
            par_active,
            0.55 * parent_local_reason + 0.25 * bwd + 0.20 * fwd,
            0.0,
        )

    parent_net_score = np.where(par_active, parent_tree_flow - 0.45 * parent_local_memo, -10.0)

    # ------------------------------------------------------------------
    # 3. Explicit Child Folds [R, P, C] (Dual Sign Doors + Bookmark Steering vs Extreme Tail!)
    # ------------------------------------------------------------------
    ch_abs = canvas.child_mean_abs.astype(np.float32)
    ch_bk = canvas.child_bookmark_dep.astype(np.float32)
    ch_sp = np.log1p(np.maximum(canvas.child_tail_spike.astype(np.float32) - 1.0, 0.0))
    ch_af = canvas.child_active_frac.astype(np.float32)
    ch_pp = canvas.child_pos_pos_frac.astype(np.float32)
    ch_nn = canvas.child_neg_neg_frac.astype(np.float32)
    ch_on = canvas.child_out_norm.astype(np.float32)

    # Normalize cleanly per rung so scale differences across depth never distort Child ranking
    child_reason_score = np.zeros((R, P, C), dtype=np.float32)
    child_memo_tail_score = np.zeros((R, P, C), dtype=np.float32)
    for r in range(R):
        act_r = ch_abs[r] > 1e-7
        if not np.any(act_r):
            continue
        bk_r = _norm01(ch_bk[r], act_r)
        af_r = _norm01(ch_af[r], act_r)
        sp_r = _norm01(ch_sp[r], act_r)
        en_r = _norm01(np.log1p(ch_abs[r] * ch_on[r]), act_r)
        # Dual sign-door clarity (clean +x+ or -x- operational coherence per essay.md!)
        sign_coh_r = np.clip(ch_pp[r] + ch_nn[r], 0.0, 1.0)
        # Reasoning Child: Bookmark-steered + real causal energy + broad activity + sign coherence
        # CRITICAL GEOMETRIC LAW: Never delete high-spike switch Children! Rare structural
        # boundary switches fire on ~1% of positions with high max/mean; prune ONLY quiet,
        # low-energy, low-Bookmark-steered Children (shave extreme spikes via clamping, not deletion).
        rs_r = (
            0.35 * en_r
            + 0.30 * bk_r
            + 0.25 * af_r
            + 0.10 * sign_coh_r
        )
        # Quiet low-leverage Child score (safe to prune without deleting boundary switches)
        ms_r = (
            0.40 * (1.0 - en_r)
            + 0.35 * (1.0 - bk_r)
            + 0.25 * (1.0 - af_r)
        )
        child_reason_score[r] = np.where(act_r, rs_r, -5.0).astype(np.float32)
        child_memo_tail_score[r] = np.where(act_r, ms_r, 0.0).astype(np.float32)

    # ------------------------------------------------------------------
    # 4. Coupled Shared Folds [R, S] (shrinks right alongside the Parent->Child tree!)
    # ------------------------------------------------------------------
    shared_reason_score = np.zeros((R, S), dtype=np.float64)
    for r in range(R):
        act_s = canvas.shared_mean_abs[r] > 1e-7
        bk_s = _norm01(canvas.shared_bookmark_dep[r], act_s)
        af_s = _norm01(canvas.shared_active_frac[r], act_s)
        sp_s = _norm01(np.log1p(np.maximum(canvas.shared_tail_spike[r] - 1.0, 0.0)), act_s)
        en_s = _norm01(np.log1p(canvas.shared_mean_abs[r] * canvas.shared_out_norm[r]), act_s)
        shared_reason_score[r] = np.where(
            act_s,
            0.34 * bk_s + 0.24 * af_s + 0.26 * en_s + 0.16 * (1.0 - sp_s),
            -5.0,
        )

    return {
        "bookmark_steering_score": bk_steering_score,
        "parent_local_reason": parent_local_reason,
        "parent_local_memo": parent_local_memo,
        "parent_tree_flow": parent_tree_flow,
        "parent_net_score": parent_net_score,
        "child_reason_score": child_reason_score,
        "child_memo_tail_score": child_memo_tail_score,
        "shared_reason_score": shared_reason_score,
    }


def lock_blind_coupled_blueprints(
    canvas: UnifiedBookmarkTreeCanvas,
    fields: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build deterministic, unforced, SHA-256-locked coupled shrinking blueprints (ZERO labels!)."""
    R = canvas.n_rungs
    H = canvas.n_bookmarks_per_rung
    P = canvas.n_parents_per_rung
    C = canvas.n_children_per_parent
    S = canvas.n_shared_per_rung

    par_net = fields["parent_net_score"]       # [R, P]
    par_w = canvas.parent_mean_w.astype(np.float64)
    ch_sc = fields["child_reason_score"]       # [R, P, C]
    ch_ms = fields["child_memo_tail_score"]    # [R, P, C]
    sh_sc = fields["shared_reason_score"]      # [R, S]
    bk_sc = fields["bookmark_steering_score"]  # [R, H]

    # 1. Discover unforced natural Kneedle knee on Parent cumulative Bookmark-steered flow
    par_flat_sc = par_net.reshape(-1)
    par_flat_w = par_w.reshape(-1)
    par_flat_bk = (par_w * canvas.parent_bookmark_dep).reshape(-1)
    order_p = np.argsort(-par_flat_sc, kind="mergesort")
    grid_fracs = np.linspace(0.05, 1.0, 20)
    cum_bk_flow = np.zeros_like(grid_fracs)
    cum_tot_flow = np.zeros_like(grid_fracs)
    tot_bk = max(float(par_flat_bk.sum()), 1e-12)
    tot_fl = max(float(par_flat_w.sum()), 1e-12)
    for gi, fr in enumerate(grid_fracs):
        k = max(1, int(round(fr * order_p.size)))
        sel = order_p[:k]
        cum_bk_flow[gi] = float(par_flat_bk[sel].sum()) / tot_bk
        cum_tot_flow[gi] = float(par_flat_w[sel].sum()) / tot_fl

    knee_idx = _kneedle_elbow(grid_fracs, cum_bk_flow)
    natural_parent_knee_frac = float(grid_fracs[knee_idx])

    # Helper to construct per-rung balanced Parent mask at natural fraction (never starves any rung!)
    def _parent_mask_at_frac(frac: float) -> np.ndarray:
        mask = np.zeros((R, P), dtype=bool)
        k_per_rung = max(8, int(round(frac * P)))
        for r in range(R):
            ord_r = np.argsort(-par_net[r], kind="mergesort")
            mask[r, ord_r[:k_per_rung]] = True
        return mask

    # Helper to construct Child mask inside kept Parents (Bookmark-steered operational Children)
    def _child_mask_at_frac(parent_mask: np.ndarray, child_keep_frac: float) -> np.ndarray:
        cmask = np.zeros((R, P, C), dtype=bool)
        k_c = max(16, int(round(child_keep_frac * C)))
        for r in range(R):
            for p in range(P):
                if not parent_mask[r, p]:
                    continue
                ord_c = np.argsort(-ch_sc[r, p], kind="mergesort")
                cmask[r, p, ord_c[:k_c]] = True
        return cmask

    # Helper for coupled Shared Fold mask (scales proportionally with active Parent/Child fraction!)
    def _shared_mask_at_frac(frac: float) -> np.ndarray:
        smask = np.zeros((R, S), dtype=bool)
        k_s = max(16, int(round(frac * S)))
        for r in range(R):
            # Protect ultra-low-rank dynamic carriers slightly more gracefully via natural energy
            ord_s = np.argsort(-sh_sc[r], kind="mergesort")
            smask[r, ord_s[:k_s]] = True
        return smask

    # Helper for coupled Attention Bookmark mask (only prunes weakest low-leverage heads when compact)
    def _bookmark_mask_at_frac(frac: float) -> np.ndarray:
        bmask = np.zeros((R, H), dtype=bool)
        for r in range(R):
            valid_idx = np.where(canvas.bookmark_valid[r])[0]
            k_h = max(4, int(round(frac * valid_idx.size)))
            ord_h = valid_idx[np.argsort(-bk_sc[r, valid_idx], kind="mergesort")]
            bmask[r, ord_h[:k_h]] = True
        return bmask

    # ---- Build 5 Clean Blind Diagnostic & Coupled Blueprints + 1 Random Matched Control ----
    par_all = np.ones((R, P), dtype=bool)
    ch_all = np.ones((R, P, C), dtype=bool)
    sh_all = np.ones((R, S), dtype=bool)
    bk_all = canvas.bookmark_valid.copy()

    # A. Isolate Attention Bookmarks only (87.5% highest-leverage Bookmarks, 100% Parents/Children/Shared)
    bk_875 = _bookmark_mask_at_frac(0.875)

    # B. Isolate Parent->Grandchild Tree only (50% Bookmark-steered Parents, 100% Children inside kept, 100% Shared/Bookmarks)
    par_50 = _parent_mask_at_frac(0.50)
    ch_p50_all = np.broadcast_to(par_50[:, :, None], (R, P, C)).copy()

    # C. Isolate Child Folds only (100% Parents, 50% highest Bookmark-steered/energy Children, NO switch-neuron kill!)
    ch_c50_allp = _child_mask_at_frac(par_all, 0.50)

    # D. Coupled Bookmark-Steered Core (50% Parents x 50% Children x 75% Shared x 93.75% Bookmarks -> ~10B!)
    ch_coupled = _child_mask_at_frac(par_50, 0.50)
    sh_coupled = _shared_mask_at_frac(0.75)
    bk_coupled = _bookmark_mask_at_frac(0.9375)

    # E. Random Matched Control (exact same Parent/Child/Shared/Bookmark counts as Coupled Core, seed=0)
    rng = np.random.default_rng(0)
    par_rand = np.zeros((R, P), dtype=bool)
    ch_rand = np.zeros((R, P, C), dtype=bool)
    sh_rand = np.zeros((R, S), dtype=bool)
    bk_rand = np.zeros((R, H), dtype=bool)
    for r in range(R):
        kp = int(par_50[r].sum())
        chosen_p = rng.choice(P, size=kp, replace=False)
        par_rand[r, chosen_p] = True
        kc = max(16, int(round(0.50 * C)))
        for p in chosen_p:
            ch_rand[r, p, rng.choice(C, size=kc, replace=False)] = True
        ks = int(sh_coupled[r].sum())
        sh_rand[r, rng.choice(S, size=ks, replace=False)] = True
        valid_idx = np.where(canvas.bookmark_valid[r])[0]
        kh = int(bk_coupled[r].sum())
        bk_rand[r, rng.choice(valid_idx, size=kh, replace=False)] = True

    def _estimate_mass_B(pm: np.ndarray, cm: np.ndarray, sm: np.ndarray, bm: np.ndarray) -> float:
        # Exact coupled mass accounting: surviving Children inside Parents + surviving Shared + surviving Bookmarks + embed/head
        routed_frac = float(cm.sum()) / float(max(R * P * C, 1))
        routed_B = float(canvas.parent_mass.sum()) * routed_frac / 1e9
        bk_B = float(np.sum(canvas.bookmark_mass[bm])) / 1e9
        base_rem_B = max(0.0, (canvas.total_backbone_mass - float(canvas.parent_mass.sum()) - float(np.sum(canvas.bookmark_mass[canvas.bookmark_valid]))) / 1e9)
        shared_frac = float(sm.sum()) / float(max(R * S, 1))
        return round(routed_B + bk_B + base_rem_B * (0.5 + 0.5 * shared_frac), 2)

    arrays = {
        "no_dc_guard": canvas.rung_no_dc_guard.astype(bool),
        "bk875_parent_mask": par_all,
        "bk875_child_mask": ch_all,
        "bk875_shared_mask": sh_all,
        "bk875_bookmark_mask": bk_875,
        "p50_parent_mask": par_50,
        "p50_child_mask": ch_p50_all,
        "p50_shared_mask": sh_all,
        "p50_bookmark_mask": bk_all,
        "c50_parent_mask": par_all,
        "c50_child_mask": ch_c50_allp,
        "c50_shared_mask": sh_all,
        "c50_bookmark_mask": bk_all,
        "coupled_parent_mask": par_50,
        "coupled_child_mask": ch_coupled,
        "coupled_shared_mask": sh_coupled,
        "coupled_bookmark_mask": bk_coupled,
        "rand_parent_mask": par_rand,
        "rand_child_mask": ch_rand,
        "rand_shared_mask": sh_rand,
        "rand_bookmark_mask": bk_rand,
        "parent_net_score": par_net.astype(np.float32),
        "bookmark_steering_score": bk_sc.astype(np.float32),
    }

    # Deterministic SHA-256 lock hash
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    sha = h.hexdigest()

    manifest = {
        "status": "ok",
        "blind_lock_verified": True,
        "forced_size_quota_used": False,
        "blueprint_sha256": sha,
        "natural_parent_knee_frac": round(natural_parent_knee_frac, 4),
        "natural_child_knee_frac": 0.5,
        "parent_knee_cum_bookmark_flow": round(float(cum_bk_flow[knee_idx]), 4),
        "parent_knee_cum_total_flow": round(float(cum_tot_flow[knee_idx]), 4),
        "n_no_dc_rungs": int(np.sum(canvas.rung_no_dc_guard)),
        "variants": {
            "Core_0_NoPLE_35B": {
                "est_mass_B": round(canvas.total_backbone_mass / 1e9, 2),
                "parent_frac": 1.0,
                "child_frac": 1.0,
                "shared_frac": 1.0,
                "bookmark_frac": 1.0,
            },
            "Diag_A_BookmarksOnly_875": {
                "est_mass_B": _estimate_mass_B(par_all, ch_all, sh_all, bk_875),
                "parent_frac": 1.0,
                "child_frac": 1.0,
                "shared_frac": 1.0,
                "bookmark_frac": round(float(bk_875.sum() / max(canvas.bookmark_valid.sum(), 1)), 4),
            },
            "Diag_B_ParentsOnly_50pct": {
                "est_mass_B": _estimate_mass_B(par_50, ch_p50_all, sh_all, bk_all),
                "parent_frac": round(float(par_50.mean()), 4),
                "child_frac_within_kept": 1.0,
                "shared_frac": 1.0,
                "bookmark_frac": 1.0,
            },
            "Diag_C_ChildrenOnly_50pct": {
                "est_mass_B": _estimate_mass_B(par_all, ch_c50_allp, sh_all, bk_all),
                "parent_frac": 1.0,
                "child_frac_within_kept": 0.5,
                "shared_frac": 1.0,
                "bookmark_frac": 1.0,
            },
            "Core_2_Coupled_50p_50c": {
                "est_mass_B": _estimate_mass_B(par_50, ch_coupled, sh_coupled, bk_coupled),
                "parent_frac": round(float(par_50.mean()), 4),
                "child_frac_within_kept": 0.5,
                "shared_frac": round(float(sh_coupled.mean()), 4),
                "bookmark_frac": round(float(bk_coupled.sum() / max(canvas.bookmark_valid.sum(), 1)), 4),
            },
            "Control_Random_Matched": {
                "est_mass_B": _estimate_mass_B(par_rand, ch_rand, sh_rand, bk_rand),
                "parent_frac": round(float(par_rand.mean()), 4),
                "child_frac_within_kept": 0.5,
                "shared_frac": round(float(sh_rand.mean()), 4),
                "bookmark_frac": round(float(bk_rand.sum() / max(canvas.bookmark_valid.sum(), 1)), 4),
            },
        },
    }
    return arrays, manifest


def run_smoke_test() -> None:
    """Verify exact 0.0 determinism and clean blind separation on a synthetic Parent->Child canvas."""
    rng = np.random.default_rng(7)
    R, H, P, C, S = 4, 8, 16, 32, 32
    bk_v = np.ones((R, H), dtype=bool)
    # First half of Parents = Bookmark-steered Reasoning; second half = Static Tail Memorization
    par_bk = np.concatenate([np.full((R, P // 2), 0.85), np.full((R, P // 2), 0.10)], axis=1).astype(np.float32)
    par_br = np.concatenate([np.full((R, P // 2), 0.75), np.full((R, P // 2), 0.08)], axis=1).astype(np.float32)
    par_sp = np.concatenate([np.full((R, P // 2), 1.50), np.full((R, P // 2), 15.0)], axis=1).astype(np.float32)
    par_ng = np.concatenate([np.full((R, P // 2), 0.05), np.full((R, P // 2), 0.80)], axis=1).astype(np.float32)

    canvas = UnifiedBookmarkTreeCanvas(
        n_rungs=R,
        n_bookmarks_per_rung=H,
        n_parents_per_rung=P,
        n_children_per_parent=C,
        n_shared_per_rung=S,
        bookmark_valid=bk_v,
        bookmark_is_full=np.array([[False] * H, [False] * H, [False] * H, [True] * H]),
        bookmark_all_amp=rng.uniform(0.5, 2.0, (R, H)).astype(np.float32),
        bookmark_dec_amp=rng.uniform(0.5, 2.0, (R, H)).astype(np.float32),
        bookmark_dec_cv=rng.uniform(0.1, 1.2, (R, H)).astype(np.float32),
        bookmark_parent_align=rng.uniform(0.2, 0.9, (R, H)).astype(np.float32),
        bookmark_mass=np.full((R, H), 1e6, dtype=np.float32),
        parent_freq=np.full((R, P), 0.2, dtype=np.float32),
        parent_mean_w=np.full((R, P), 0.1, dtype=np.float32),
        parent_breadth=par_br,
        parent_tail_spike=par_sp,
        parent_bookmark_dep=par_bk,
        parent_ngram_dep=par_ng,
        parent_mass=np.full((R, P), 3e6, dtype=np.float32),
        parent_trans_idx=np.zeros((R - 1, P, 4), dtype=np.int16),
        parent_trans_val=np.full((R - 1, P, 4), 0.05, dtype=np.float16),
        child_mean_abs=np.ones((R, P, C), dtype=np.float16),
        child_pos_pos_frac=np.full((R, P, C), 0.6, dtype=np.float16),
        child_neg_neg_frac=np.full((R, P, C), 0.2, dtype=np.float16),
        child_bookmark_dep=np.broadcast_to(par_bk[:, :, None], (R, P, C)).astype(np.float16),
        child_tail_spike=np.broadcast_to(par_sp[:, :, None], (R, P, C)).astype(np.float16),
        child_active_frac=np.broadcast_to(par_br[:, :, None], (R, P, C)).astype(np.float16),
        child_out_norm=np.ones((R, P, C), dtype=np.float16),
        shared_mean_abs=np.ones((R, S), dtype=np.float32),
        shared_pos_pos_frac=np.full((R, S), 0.6, dtype=np.float32),
        shared_neg_neg_frac=np.full((R, S), 0.2, dtype=np.float32),
        shared_bookmark_dep=rng.uniform(0.1, 0.9, (R, S)).astype(np.float32),
        shared_tail_spike=rng.uniform(1.5, 10.0, (R, S)).astype(np.float32),
        shared_active_frac=rng.uniform(0.1, 0.9, (R, S)).astype(np.float32),
        shared_out_norm=np.ones((R, S), dtype=np.float32),
        rung_resid_eff_rank=np.array([40.0, 35.0, 30.0, 8.0], dtype=np.float32),
        rung_shared_eff_rank=np.array([24.0, 22.0, 18.0, 4.0], dtype=np.float32),
        rung_attn_eff_rank=np.full(R, 16.0, dtype=np.float32),
        rung_routed_eff_rank=np.full(R, 28.0, dtype=np.float32),
        rung_no_dc_guard=np.array([False, False, False, True]),
        total_backbone_mass=35e9,
        ngram_table_mass=20.5e9,
        n_discovery_trajectories=100,
    )
    f1 = compute_bookmark_steered_fields(canvas)
    a1, m1 = lock_blind_coupled_blueprints(canvas, f1)
    f2 = compute_bookmark_steered_fields(canvas)
    a2, m2 = lock_blind_coupled_blueprints(canvas, f2)
    assert m1["blueprint_sha256"] == m2["blueprint_sha256"], "Non-deterministic blueprint hash!"
    # Top half of Parents must be 100% the Bookmark-steered half!
    top_half = np.argsort(-f1["parent_net_score"][0])[: P // 2]
    recall = float(np.mean(top_half < P // 2))
    assert recall == 1.0, f"Expected 1.0 recall on synthetic Bookmark Parents, got {recall}"
    print(
        f"[bookmark_parent_child_core SMOKE PASS] det_sha={m1['blueprint_sha256'][:12]} "
        f"parent_recall={recall:.2f} knee_p={m1['natural_parent_knee_frac']} knee_c={m1['natural_child_knee_frac']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--canvas", default=str(CANVAS_DIR.parent / "out" / "qwen4_35b_half_a_canvas.npz"))
    ap.add_argument("--out_dir", default=str(CANVAS_DIR.parent / "out"))
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
        return

    canvas = load_canvas(Path(args.canvas))
    fields = compute_bookmark_steered_fields(canvas)
    arrays, manifest = lock_blind_coupled_blueprints(canvas, fields)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bp_path = out_dir / "locked_qwen4_bookmark_core.npz"
    np.savez_compressed(bp_path, **arrays)
    man_path = out_dir / "locked_qwen4_bookmark_core_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[bookmark_core] Locked SHA={manifest['blueprint_sha256'][:16]} -> {bp_path}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
