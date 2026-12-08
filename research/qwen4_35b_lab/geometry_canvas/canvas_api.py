#!/usr/bin/env python3
"""Network-Native Unified Canvas API for the Attention-Steered Parent->Child Lab (`canvas_api.py`).

Strict GEMINI.md Constitution compliance:
  - Pure Network-Native geometric objects ONLY:
      * Attention Bookmarks (tiny ~1% high-leverage cross-position control surface)
      * Explicit Parent -> Child -> Grandchild Trees (dual sign doors +x+ vs -x-, zero superposition)
      * Bookmark-Steered Operational Reuse vs. Static-Entity Extreme-Tail Memorization
      * Coupled Transport Subspace (one shrinkable object, NO fixed sacred spine)
  - ZERO human storage boxes, ZERO task silos, ZERO Half-B/Holdout labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_CANVAS_PATH = (
    Path(__file__).resolve().parents[1]
    / "out"
    / "qwen4_35b_half_a_canvas.npz"
)


@dataclass(frozen=True)
class UnifiedBookmarkTreeCanvas:
    """Model-agnostic Network-Native canvas centered on Attention Bookmarks and Parent->Child trees.

    All arrays are built strictly from undifferentiated discovery trajectories (ZERO labels).
    """

    # Continuous logical depth coordinate for every Bookmark [N_bk], Parent [N_par], Shared Child [N_sh]
    n_rungs: int
    n_bookmarks_per_rung: int
    n_parents_per_rung: int
    n_children_per_parent: int
    n_shared_per_rung: int

    # 1. Attention Bookmark Control Surface [R, H_max] (masked by bookmark_valid)
    bookmark_valid: np.ndarray            # [R, H_max] bool
    bookmark_is_full: np.ndarray          # [R, H_max] bool (jump-to-exact-word vs running-notepad)
    bookmark_all_amp: np.ndarray          # [R, H_max] float32 non-sink activity
    bookmark_dec_amp: np.ndarray          # [R, H_max] float32 decision-tip activity
    bookmark_dec_cv: np.ndarray           # [R, H_max] float32 dynamic modulation std/mean across trajectories
    bookmark_parent_align: np.ndarray     # [R, H_max] float32 direct steering alignment into Parent gates
    bookmark_mass: np.ndarray             # [R, H_max] float32 parameter mass per bookmark unit

    # 2. Explicit Parent Doors [R, P]
    parent_freq: np.ndarray               # [R, P] float32 token activation rate
    parent_mean_w: np.ndarray             # [R, P] float32 mean routing weight
    parent_breadth: np.ndarray            # [R, P] float32 trajectory participation ratio in [0, 1]
    parent_tail_spike: np.ndarray         # [R, P] float32 p99 / (mean + eps) tail spikiness
    parent_bookmark_dep: np.ndarray       # [R, P] float32 causal sensitivity to Attention Bookmark ablation
    parent_ngram_dep: np.ndarray          # [R, P] float32 causal sensitivity to static N-gram table ablation
    parent_mass: np.ndarray               # [R, P] float32 parameter mass per Parent sub-tree
    parent_trans_idx: np.ndarray          # [R-1, P, K_tr] int16 Parent -> Grandchild continuation targets
    parent_trans_val: np.ndarray          # [R-1, P, K_tr] float16 Parent -> Grandchild transition flow

    # 3. Explicit Child Folds inside every Parent [R, P, C] (dual sign doors, zero superposition!)
    child_mean_abs: np.ndarray            # [R, P, C] float16 overall non-sink activity
    child_pos_pos_frac: np.ndarray        # [R, P, C] float16 fraction of energy in (+ x +) sign door
    child_neg_neg_frac: np.ndarray        # [R, P, C] float16 fraction of energy in (- x -) sign door
    child_bookmark_dep: np.ndarray        # [R, P, C] float16 causal sensitivity to Attention Bookmark ablation
    child_tail_spike: np.ndarray          # [R, P, C] float16 max / (mean + eps) extreme-tail ratio
    child_active_frac: np.ndarray         # [R, P, C] float16 breadth of firing across visited tokens
    child_out_norm: np.ndarray            # [R, P, C] float16 outgoing weight norm

    # 4. Coupled Shared Folds [R, S] (shrinks right alongside the Parent->Child tree!)
    shared_mean_abs: np.ndarray           # [R, S] float32
    shared_pos_pos_frac: np.ndarray       # [R, S] float32
    shared_neg_neg_frac: np.ndarray       # [R, S] float32
    shared_bookmark_dep: np.ndarray       # [R, S] float32
    shared_tail_spike: np.ndarray         # [R, S] float32
    shared_active_frac: np.ndarray        # [R, S] float32
    shared_out_norm: np.ndarray           # [R, S] float32

    # 5. Coupled Transport Subspace & Low-Rank Carrier Guards [R]
    rung_resid_eff_rank: np.ndarray       # [R] float32 residual transport effective rank
    rung_shared_eff_rank: np.ndarray      # [R] float32 shared fold output effective rank
    rung_attn_eff_rank: np.ndarray        # [R] float32 bookmark output effective rank
    rung_routed_eff_rank: np.ndarray      # [R] float32 routed parent-child output effective rank
    rung_no_dc_guard: np.ndarray          # [R] bool True when low-rank sign cancellation requires no_dc

    # Metadata scalars
    total_backbone_mass: float
    ngram_table_mass: float
    n_discovery_trajectories: int

    def summary_stats(self) -> Dict[str, float]:
        """Return compact intrinsic geometric summary (zero labels)."""
        return {
            "n_rungs": float(self.n_rungs),
            "n_bookmarks": float(self.bookmark_valid.sum()),
            "n_parents": float(self.n_rungs * self.n_parents_per_rung),
            "n_children": float(self.n_rungs * self.n_parents_per_rung * self.n_children_per_parent),
            "n_shared": float(self.n_rungs * self.n_shared_per_rung),
            "mean_parent_bookmark_dep": float(np.mean(self.parent_bookmark_dep)),
            "mean_child_bookmark_dep": float(np.mean(self.child_bookmark_dep.astype(np.float32))),
            "mean_resid_eff_rank": float(np.mean(self.rung_resid_eff_rank)),
            "n_no_dc_rungs": float(np.sum(self.rung_no_dc_guard)),
            "total_backbone_mass_B": float(self.total_backbone_mass / 1e9),
            "ngram_table_mass_B": float(self.ngram_table_mass / 1e9),
        }


def save_canvas(canvas: UnifiedBookmarkTreeCanvas, path: Path = DEFAULT_CANVAS_PATH) -> Path:
    """Save canvas deterministically as a compressed `.npz` archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        n_rungs=np.int32(canvas.n_rungs),
        n_bookmarks_per_rung=np.int32(canvas.n_bookmarks_per_rung),
        n_parents_per_rung=np.int32(canvas.n_parents_per_rung),
        n_children_per_parent=np.int32(canvas.n_children_per_parent),
        n_shared_per_rung=np.int32(canvas.n_shared_per_rung),
        bookmark_valid=canvas.bookmark_valid.astype(bool),
        bookmark_is_full=canvas.bookmark_is_full.astype(bool),
        bookmark_all_amp=canvas.bookmark_all_amp.astype(np.float32),
        bookmark_dec_amp=canvas.bookmark_dec_amp.astype(np.float32),
        bookmark_dec_cv=canvas.bookmark_dec_cv.astype(np.float32),
        bookmark_parent_align=canvas.bookmark_parent_align.astype(np.float32),
        bookmark_mass=canvas.bookmark_mass.astype(np.float32),
        parent_freq=canvas.parent_freq.astype(np.float32),
        parent_mean_w=canvas.parent_mean_w.astype(np.float32),
        parent_breadth=canvas.parent_breadth.astype(np.float32),
        parent_tail_spike=canvas.parent_tail_spike.astype(np.float32),
        parent_bookmark_dep=canvas.parent_bookmark_dep.astype(np.float32),
        parent_ngram_dep=canvas.parent_ngram_dep.astype(np.float32),
        parent_mass=canvas.parent_mass.astype(np.float32),
        parent_trans_idx=canvas.parent_trans_idx.astype(np.int16),
        parent_trans_val=canvas.parent_trans_val.astype(np.float16),
        child_mean_abs=canvas.child_mean_abs.astype(np.float16),
        child_pos_pos_frac=canvas.child_pos_pos_frac.astype(np.float16),
        child_neg_neg_frac=canvas.child_neg_neg_frac.astype(np.float16),
        child_bookmark_dep=canvas.child_bookmark_dep.astype(np.float16),
        child_tail_spike=canvas.child_tail_spike.astype(np.float16),
        child_active_frac=canvas.child_active_frac.astype(np.float16),
        child_out_norm=canvas.child_out_norm.astype(np.float16),
        shared_mean_abs=canvas.shared_mean_abs.astype(np.float32),
        shared_pos_pos_frac=canvas.shared_pos_pos_frac.astype(np.float32),
        shared_neg_neg_frac=canvas.shared_neg_neg_frac.astype(np.float32),
        shared_bookmark_dep=canvas.shared_bookmark_dep.astype(np.float32),
        shared_tail_spike=canvas.shared_tail_spike.astype(np.float32),
        shared_active_frac=canvas.shared_active_frac.astype(np.float32),
        shared_out_norm=canvas.shared_out_norm.astype(np.float32),
        rung_resid_eff_rank=canvas.rung_resid_eff_rank.astype(np.float32),
        rung_shared_eff_rank=canvas.rung_shared_eff_rank.astype(np.float32),
        rung_attn_eff_rank=canvas.rung_attn_eff_rank.astype(np.float32),
        rung_routed_eff_rank=canvas.rung_routed_eff_rank.astype(np.float32),
        rung_no_dc_guard=canvas.rung_no_dc_guard.astype(bool),
        total_backbone_mass=np.float64(canvas.total_backbone_mass),
        ngram_table_mass=np.float64(canvas.ngram_table_mass),
        n_discovery_trajectories=np.int32(canvas.n_discovery_trajectories),
    )
    return path


def load_canvas(path: Optional[Path] = None) -> UnifiedBookmarkTreeCanvas:
    """Load the undifferentiated Network-Native Bookmark->Parent->Child canvas."""
    target = Path(path) if path is not None else DEFAULT_CANVAS_PATH
    z = np.load(target, allow_pickle=False)
    return UnifiedBookmarkTreeCanvas(
        n_rungs=int(z["n_rungs"]),
        n_bookmarks_per_rung=int(z["n_bookmarks_per_rung"]),
        n_parents_per_rung=int(z["n_parents_per_rung"]),
        n_children_per_parent=int(z["n_children_per_parent"]),
        n_shared_per_rung=int(z["n_shared_per_rung"]),
        bookmark_valid=z["bookmark_valid"].astype(bool),
        bookmark_is_full=z["bookmark_is_full"].astype(bool),
        bookmark_all_amp=z["bookmark_all_amp"].astype(np.float32),
        bookmark_dec_amp=z["bookmark_dec_amp"].astype(np.float32),
        bookmark_dec_cv=(
            z["bookmark_dec_cv"].astype(np.float32)
            if "bookmark_dec_cv" in z.files
            else np.zeros_like(z["bookmark_dec_amp"], dtype=np.float32)
        ),
        bookmark_parent_align=z["bookmark_parent_align"].astype(np.float32),
        bookmark_mass=z["bookmark_mass"].astype(np.float32),
        parent_freq=z["parent_freq"].astype(np.float32),
        parent_mean_w=z["parent_mean_w"].astype(np.float32),
        parent_breadth=z["parent_breadth"].astype(np.float32),
        parent_tail_spike=z["parent_tail_spike"].astype(np.float32),
        parent_bookmark_dep=z["parent_bookmark_dep"].astype(np.float32),
        parent_ngram_dep=z["parent_ngram_dep"].astype(np.float32),
        parent_mass=z["parent_mass"].astype(np.float32),
        parent_trans_idx=z["parent_trans_idx"].astype(np.int16),
        parent_trans_val=z["parent_trans_val"].astype(np.float16),
        child_mean_abs=z["child_mean_abs"].astype(np.float16),
        child_pos_pos_frac=z["child_pos_pos_frac"].astype(np.float16),
        child_neg_neg_frac=z["child_neg_neg_frac"].astype(np.float16),
        child_bookmark_dep=z["child_bookmark_dep"].astype(np.float16),
        child_tail_spike=z["child_tail_spike"].astype(np.float16),
        child_active_frac=z["child_active_frac"].astype(np.float16),
        child_out_norm=z["child_out_norm"].astype(np.float16),
        shared_mean_abs=z["shared_mean_abs"].astype(np.float32),
        shared_pos_pos_frac=z["shared_pos_pos_frac"].astype(np.float32),
        shared_neg_neg_frac=z["shared_neg_neg_frac"].astype(np.float32),
        shared_bookmark_dep=z["shared_bookmark_dep"].astype(np.float32),
        shared_tail_spike=z["shared_tail_spike"].astype(np.float32),
        shared_active_frac=z["shared_active_frac"].astype(np.float32),
        shared_out_norm=z["shared_out_norm"].astype(np.float32),
        rung_resid_eff_rank=z["rung_resid_eff_rank"].astype(np.float32),
        rung_shared_eff_rank=z["rung_shared_eff_rank"].astype(np.float32),
        rung_attn_eff_rank=z["rung_attn_eff_rank"].astype(np.float32),
        rung_routed_eff_rank=z["rung_routed_eff_rank"].astype(np.float32),
        rung_no_dc_guard=z["rung_no_dc_guard"].astype(bool),
        total_backbone_mass=float(z["total_backbone_mass"]),
        ngram_table_mass=float(z["ngram_table_mass"]),
        n_discovery_trajectories=int(z["n_discovery_trajectories"]),
    )


DEFAULT_BREAKTHROUGH_CANVAS_PATH = (
    Path(__file__).resolve().parents[1]
    / "out"
    / "qwen4_breakthrough_half_a_ops.npz"
)


@dataclass(frozen=True)
class BreakthroughGeometryCanvas:
    """Blind undifferentiated Half-A functional-manifold & 4-quadrant canvas (ZERO labels).

    Stores full-spectrum transport bases (no 256-dim truncation), pairwise Parent functional
    similarity, all 4 dual-sign-door quadrants, blind positive-gate ceilings, and closed-form
    universal linear operators.
    """

    n_rungs: int
    n_bookmarks_per_rung: int
    n_parents_per_rung: int
    n_children_per_parent: int
    n_shared_per_rung: int
    transport_dim: int
    n_discovery_trajectories: int

    # Bookmark control surface (blind Half-A)
    bookmark_valid: np.ndarray          # [R, H] bool
    bookmark_long_frac: np.ndarray      # [R, H] float32

    # Pairwise Parent functional redundancy & routing mass (blind Half-A)
    parent_func_cos: np.ndarray         # [R, P, P] float16
    parent_func_norm: np.ndarray        # [R, P] float32
    parent_mean_w: np.ndarray           # [R, P] float32

    # Full-spectrum (all D=2048 dims) singular values & saved bases (fixes 256-truncation bug)
    svd_routed_basis: np.ndarray        # [R, K_rt, D] float16
    svd_shared_basis: np.ndarray        # [R, K_sh, D] float16
    svd_attn_basis: np.ndarray          # [R, K_at, D] float16
    svd_long_bk_basis: np.ndarray       # [R, K_sp, D] float16
    svd_static_delta_basis: np.ndarray  # [R, K_sp, D] float16
    svd_routed_s_full: np.ndarray       # [R, D] float32
    svd_shared_s_full: np.ndarray       # [R, D] float32
    svd_attn_s_full: np.ndarray         # [R, D] float32
    svd_static_delta_s_full: np.ndarray # [R, D] float32

    # All 4 dual-sign-door quadrants: (+x+), (+x-), (-x-), (-x+)
    quad_energy: np.ndarray             # [R, 4] float32
    quad_breadth: np.ndarray            # [R, 4] float32
    ch_gate_pos_q95: np.ndarray         # [R, P, C] float16

    # Closed-form blind universal linear operator & variance explained
    univ_linear_w: np.ndarray           # [R, D, D] float16
    univ_linear_r2: np.ndarray          # [R] float32


def load_breakthrough_canvas(
    path: Optional[Path] = None,
) -> BreakthroughGeometryCanvas:
    """Load the blind Half-A breakthrough manifold canvas (zero labels)."""
    target = Path(path) if path is not None else DEFAULT_BREAKTHROUGH_CANVAS_PATH
    z = np.load(target, allow_pickle=False)
    return BreakthroughGeometryCanvas(
        n_rungs=int(z["n_rungs"]),
        n_bookmarks_per_rung=int(z["n_bookmarks_per_rung"]),
        n_parents_per_rung=int(z["n_parents_per_rung"]),
        n_children_per_parent=int(z["n_children_per_parent"]),
        n_shared_per_rung=int(z["n_shared_per_rung"]),
        transport_dim=int(z["transport_dim"]),
        n_discovery_trajectories=int(z["n_discovery_trajectories"]),
        bookmark_valid=z["bookmark_valid"].astype(bool),
        bookmark_long_frac=z["bookmark_long_frac"].astype(np.float32),
        parent_func_cos=z["parent_func_cos"].astype(np.float16),
        parent_func_norm=z["parent_func_norm"].astype(np.float32),
        parent_mean_w=z["parent_mean_w"].astype(np.float32),
        svd_routed_basis=z["svd_routed_basis"].astype(np.float16),
        svd_shared_basis=z["svd_shared_basis"].astype(np.float16),
        svd_attn_basis=z["svd_attn_basis"].astype(np.float16),
        svd_long_bk_basis=z["svd_long_bk_basis"].astype(np.float16),
        svd_static_delta_basis=z["svd_static_delta_basis"].astype(np.float16),
        svd_routed_s_full=z["svd_routed_s_full"].astype(np.float32),
        svd_shared_s_full=z["svd_shared_s_full"].astype(np.float32),
        svd_attn_s_full=z["svd_attn_s_full"].astype(np.float32),
        svd_static_delta_s_full=z["svd_static_delta_s_full"].astype(np.float32),
        quad_energy=z["quad_energy"].astype(np.float32),
        quad_breadth=z["quad_breadth"].astype(np.float32),
        ch_gate_pos_q95=z["ch_gate_pos_q95"].astype(np.float16),
        univ_linear_w=z["univ_linear_w"].astype(np.float16),
        univ_linear_r2=z["univ_linear_r2"].astype(np.float32),
    )
