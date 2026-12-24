#!/usr/bin/env python3
"""Round-2 4-Track Pure-Weight Mesh Geometry Discovery Engine (`discover_mesh_geometry.py`).

100% PURE WEIGHTS ONLY in ALL discovery & unsupervised stages:
  - Tier A: Pure Static Frozen Weights Only (zero forward passes)
  - Tier B: Pure Frozen Weights + Certified Zero-Text Whole-Network Tree + Weight-Own Natural Trails
            (`natural_trail_ids.pt`, zero external text)
  - ZERO external text, ZERO task labels, ZERO prompt twins, ZERO arbitrary tuning constants,
    ZERO random seeds (`0.0` determinism, `TF32=False`), ZERO scipy, ZERO hardcoded 2B dimensions.
  - Every saved `.pt` shard is verified strictly `< 80 MiB` (`.clone()` safe) and peak CPU RAM
    stays `< 14 GB` via single-rung streaming.

Round-2 Multi-Coordinate Pure-Weight Mesh Axes (ZERO ruler access, ZERO fitted weights):
  - 5 Orthogonal 336-Head Mesh Coordinates:
      `head_placeholder_axis`, `head_open_copy_axis`, `head_enc_memory_axis`,
      `head_entity_bookmark_axis`, `head_control_bus_axis` + natural differences.
  - Continuous Multi-Hop Head-Role Flow per Switch (ZERO cluster-ID guessing, 100% continuous!).
  - Depth-Smooth Two-Act + Unified Switch Mesh Coordinates (ZERO hardcoded layer split!):
      `act1_entity_cloud_axis`, `act2_assoc_exit_cloud_axis`, `unified_cloud_lse`,
      `strong_reas_path_axis`, `open_book_path_axis`, and natural contrasts.
  - Upgraded Split-Route Cloud Mesh Coordinate (`route1 - route2`):
      `tok_r2 + tok_pinning_rarity + ooc_assoc_share + direct_assoc_minus_copy - delta_ug_proj`.

Optional Strictly Read-Only Grading (`--ruler_pt`):
  - Loaded ONLY AFTER all pure-weight features and parameter-free unsupervised axes are locked
    and written to disk. NEVER fits any weights or selectors on `ruler_targets.pt`.
  - 100% apples-to-apples schema parity with Phase 0 `mesh_grading_ruler.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
WHOLE_TREE_DIR = os.path.join(PARENT_DIR, "whole_tree")
for _p in (SCRIPT_DIR, PARENT_DIR, WHOLE_TREE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mesh_core as mc
import qwen_loader as ql
import tree_mesh_api as tma


# =============================================================================
# 1. Pre-Locked Physical Signs for Equal-Weight Parameter-Free Mesh Coordinates
#    (ZERO Ruler Access, ZERO Arbitrary Constants, Equal Unit Weight = 1.0!)
# =============================================================================
# --- Legacy single-axis Tier A / Tier B duals (kept for direct Round-1 comparison) ---
HEAD_TIERA_CANONICAL_SIGNS: Dict[str, float] = {
    "copy_id": +1.0,
    "vo_exit_align": -1.0,
    "o_vs_gate_up_asym": -1.0,
    "write_erank": -1.0,
    "h2h_control_bus_out": +1.0,
    "h2h_out_minus_in": +1.0,
    "v_embed_align": -1.0,
}

HEAD_TIERB_CANONICAL_SIGNS: Dict[str, float] = {
    "trail_copy_slide_cos": +1.0,
    "trail_copy_slide_cos_cross": +1.0,
    "trail_tok_entropy_norm": +1.0,
    "trail_src_tok_entropy_norm": +1.0,
    "trail_gate_vs_msg_write": +1.0,
    "cross_word_frac": +1.0,
    "mean_bookmark_dist_norm": +1.0,
    "trail_exit_top1_push": -1.0,
    "trail_exit_gram_align": -1.0,
}

# --- Round-2 5 Orthogonal 336-Head Mesh Coordinates (ZERO binary is_full_attn hack!) ---
HEAD_MESH_COORDS_SIGNS: Dict[str, Dict[str, float]] = {
    "head_placeholder_axis": {
        "mean_bookmark_dist_norm": -1.0,
        "cross_word_frac": -1.0,
        "alpha_0": -1.0,
    },
    "head_open_copy_axis": {
        "trail_literal_copy_push": +1.0,
        "trail_src_copy_direct_push": +1.0,
        "trail_src_tok_entropy_norm": +1.0,
        "mean_bookmark_dist_norm": +1.0,
    },
    "head_enc_memory_axis": {
        "trail_assoc_minus_copy_push": +1.0,
        "trail_assoc_lookup_push": +1.0,
        "trail_exit_hfinal_cos": +1.0,
        "trail_veto_share": -1.0,
        "head_dag_rung": +1.0,
        "conv_lag0_frac": -1.0,
        "o_gate_dn_align": +1.0,
    },
    "head_entity_bookmark_axis": {
        "trail_src_tok_rarity": +1.0,
        "mean_bookmark_dist_norm": +1.0,
        "h2h_control_bus_out": -1.0,
    },
    "head_control_bus_axis": {
        "h2h_control_bus_out": +1.0,
        "write_erank": -1.0,
        "trail_exit_hfinal_cos": -1.0,
    },
}

# --- Switch Tier A / Tier B / Track 4 Legacy Duals ---
SWITCH_TIERA_CANONICAL_SIGNS: Dict[str, float] = {
    "door_ug_asym_static": -1.0,
    "door_self_gram_ratio_static": -1.0,
    "wd_exit_align_static": -1.0,
    "exit_spikiness_max_rms": -1.0,
    "exit_kurtosis_static": -1.0,
    "wd_downstream_ug_asym_static": -1.0,
    "static_head_out_ctrl_all": +1.0,
    "wg_embed_align_static": -1.0,
    "wu_embed_align_static": -1.0,
}

SWITCH_TIERB_TREE_CANONICAL_SIGNS: Dict[str, float] = {
    "within_block_downstream_cascade_z": +1.0,
    "live_gate_vs_msg_in_ratio": +1.0,
    "within_block_dag_rung_z": -1.0,
    "root_share": -1.0,
    "head_share": +1.0,
    "veto_out_strength": +1.0,
}

SWITCH_TRACK4_TRAILS_CANONICAL_SIGNS: Dict[str, float] = {
    "tok_eff_count": +1.0,
    "prev_tok_eff_count": +1.0,
    "tok_r2_variance": -1.0,
    "tok_r2_unbiased": -1.0,
    "step_rail_parallelism_in": +1.0,
}

# --- Round-2 Depth-Smooth Two-Act + Unified Switch Mesh Coordinates (ZERO hardcoded layer split!) ---
SWITCH_MESH_COORDS_SIGNS: Dict[str, Dict[str, float]] = {
    "act1_entity_cloud_axis": {
        "tok_pinning_rarity": +1.0,
        "route_max_pinning_rarity": +1.0,
        "tok_r2_variance": +1.0,
        "within_block_dag_rung_z": -1.0,
        "multihop_root_reach_2hop": +1.0,
        "dn_enc_memory_head_flow": +1.0,
        "dn_entity_bm_head_flow": +1.0,
    },
    "act2_assoc_exit_cloud_axis": {
        "direct_assoc_minus_copy": +1.0,
        "direct_assoc_rare_push": +1.0,
        "ooc_assoc_energy_share": +1.0,
        "up_enc_memory_head_flow": +1.0,
        "within_block_downstream_cascade_z": -1.0,
        "door_ug_asym_static": +1.0,
        "w_gate_up_abs_cos": -1.0,
        "wd_exit_align_static": +1.0,
    },
    "strong_reas_path_axis": {
        "tok_pinning_rarity": -1.0,
        "within_block_downstream_cascade_z": +1.0,
        "switch_share": +1.0,
        "veto_in_strength": +1.0,
        "step_rail_parallelism_in": +1.0,
        "ooc_assoc_energy_share": -1.0,
        "dn_control_bus_head_flow": +1.0,
    },
    "open_book_path_axis": {
        "direct_copy_logit_push": +1.0,
        "up_open_copy_head_flow": +1.0,
        "dn_open_copy_head_flow": +1.0,
        "ooc_assoc_energy_share": -1.0,
        "tok_pinning_rarity": -1.0,
    },
}

# Strictly signed-D_c-invariant (`w_gate_up_abs_cos`, `0.0` diff under c_m < 0! [MAUD-04])
DOOR_TIERA_CANONICAL_SIGNS: Dict[str, float] = {
    "door_ug_asym_static": -1.0,
    "door_self_gram_ratio_static": -1.0,
    "w_gate_up_abs_cos": +1.0,
    "wd_downstream_ug_asym_static": -1.0,
}

DOOR_TIERB_CANONICAL_SIGNS: Dict[str, float] = {
    "live_gate_vs_msg_in_ratio": +1.0,
    "veto_in_strength": +1.0,
    "veto_out_strength": +1.0,
}

# --- Route-Level Coordinates (`route1` vs `route2`) ---
ROUTE_TIERA_CANONICAL_SIGNS: Dict[str, float] = {
    "route_gate_vs_up_align": +1.0,
    "route_gate_vs_up_ratio": +1.0,
    "route_delta_ug_proj": -1.0,
    "route_embed_root_align": -1.0,
    "route_exit_align": -1.0,
}

ROUTE_TRACK4_CANONICAL_SIGNS: Dict[str, float] = {
    "route_tok_eff_count": +1.0,
    "route_tok_r2": -1.0,
}

# Round-2 Split-Route Cloud Coordinate (+1 = Cloud/Enc on Route k!)
ROUTE_CLOUD_MESH_SIGNS: Dict[str, float] = {
    "route_tok_r2": +1.0,
    "route_tok_pinning_rarity": +1.0,
    "route_ooc_assoc_share": +1.0,
    "route_direct_assoc_minus_copy": +1.0,
    "route_delta_ug_proj": -1.0,
}

# Pre-locked physical polarity for legacy single-axis `canonical_dual_axis` (`+Path / -Cloud`)
PHASE0_HEAD_POLARITY: Dict[str, float] = {
    "enc_vs_open": -1.0,
    "enc_vs_reas": -1.0,
    "enc_vs_placeholder": -1.0,
    "enc_vs_all": -1.0,
    "open_vs_all": +1.0,
    "placeholder_vs_all": +1.0,
    "bm_punct_vs_all": +1.0,
    "bm_entity_vs_all": -1.0,
    "bm_self_vs_all": +1.0,
}

# Pre-locked 1-to-1 mapping from Phase 0 Head Tasks -> Round-2 Orthogonal Head Mesh Coordinates (ALL +1.0!)
PHASE0_HEAD_MESH_AXIS_MAP: Dict[str, str] = {
    "enc_vs_open": "head_enc_minus_open_axis",
    "enc_vs_reas": "head_enc_minus_reas_axis",
    "enc_vs_placeholder": "head_enc_minus_placeholder_axis",
    "enc_vs_all": "head_enc_memory_axis",
    "open_vs_all": "head_open_copy_axis",
    "placeholder_vs_all": "head_placeholder_axis",
    "bm_punct_vs_all": "head_placeholder_axis",
    "bm_entity_vs_all": "head_entity_bookmark_axis",
    "bm_self_vs_all": "head_placeholder_axis",
}

# Pre-locked 1-to-1 mapping from Phase 0 Switch Contrasts -> Round-2 Switch Mesh Coordinates (ALL +1.0!)
PHASE0_SWITCH_MESH_AXIS_MAP: Dict[str, str] = {
    "early_enc_ent_vs_reas": "act1_vs_reas_axis",
    "late_enc_fin_vs_reas": "act2_vs_reas_axis",
    "all_enc_vs_reas": "cloud_vs_reas_axis",
    "all_enc_vs_open": "cloud_vs_open_axis",
    "all_enc_vs_everyday": "cloud_vs_reas_axis",
    "pub_trivia_vs_pub_reas": "cloud_vs_reas_axis",
}


# =============================================================================
# 2. Pure-Weight Feature Compilation & Unsupervised Axis Locking
# =============================================================================
def _flatten_2d(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy().reshape(-1)


def _within_block_2d_np(t: torch.Tensor) -> np.ndarray:
    return mc.within_block_zscore(t.detach().cpu().float()).numpy().reshape(-1)


def _equal_rank_sum(feat_np: Dict[str, np.ndarray], signs: Dict[str, float], N: int) -> np.ndarray:
    """Parameter-free equal-weight (1.0) rank-standardized sum with pre-locked physical signs."""
    acc = np.zeros(N, dtype=np.float64)
    n_used = 0
    for k, sgn in signs.items():
        if k in feat_np and feat_np[k] is not None:
            z = mc.rank_standardize(feat_np[k])
            if float(np.std(z)) > 1e-8:
                acc += float(sgn) * z
                n_used += 1
    if n_used > 0:
        acc /= float(n_used)
    return acc.astype(np.float32)


def build_head_mesh_coordinates(
    heads_tierA: Dict[str, torch.Tensor],
    heads_tierB_tree: Dict[str, torch.Tensor],
    heads_tierB_trails: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Build the 5 orthogonal Round-2 pure-weight 336-head Mesh Coordinates + natural differences."""
    h_all: Dict[str, np.ndarray] = {}
    for src in (heads_tierA, heads_tierB_tree, heads_tierB_trails or {}):
        for k, v in src.items():
            if isinstance(v, torch.Tensor) and v.dtype != torch.int64:
                h_all[k] = v.detach().cpu().float().numpy().reshape(-1)
    N = int(next(iter(h_all.values())).size)

    coords: Dict[str, np.ndarray] = {}
    for cname, sdict in HEAD_MESH_COORDS_SIGNS.items():
        coords[cname] = _equal_rank_sum(h_all, sdict, N)

    # Exact parameter-free natural contrast coordinates (equal unit difference of rank-standardized coords!)
    z_enc = mc.rank_standardize(coords["head_enc_memory_axis"])
    z_open = mc.rank_standardize(coords["head_open_copy_axis"])
    z_ph = mc.rank_standardize(coords["head_placeholder_axis"])
    z_ctrl = mc.rank_standardize(coords["head_control_bus_axis"])
    coords["head_enc_minus_open_axis"] = (z_enc - z_open).astype(np.float32)
    coords["head_enc_minus_placeholder_axis"] = (z_enc - z_ph).astype(np.float32)
    coords["head_enc_minus_reas_axis"] = (z_enc - z_ctrl).astype(np.float32)
    return {k: torch.from_numpy(v.copy()) for k, v in coords.items()}


def build_locked_unsupervised_geometry(
    heads_tierA: Dict[str, torch.Tensor],
    heads_tierB_tree: Dict[str, torch.Tensor],
    heads_tierB_trails: Optional[Dict[str, torch.Tensor]],
    sw_tierA: Dict[str, torch.Tensor],
    sw_tierB_tree: Dict[str, torch.Tensor],
    sw_track4: Optional[Dict[str, torch.Tensor]],
    routes_tierAB: Optional[Dict[str, torch.Tensor]],
    n_rungs: int,
    M: int,
    head_mesh_coords: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Build ALL strictly parameter-free, zero-label unsupervised mesh axes BEFORE touching any ruler!"""
    axes: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # A. HEAD-LEVEL (all heads) — Tier A, Tier B, Combined A+B + Round-2 Mesh Coords!
    # -------------------------------------------------------------------------
    h_A_np = {
        k: v.detach().cpu().float().numpy().reshape(-1)
        for k, v in heads_tierA.items()
        if v.dtype != torch.int64
    }
    h_B_np = {k: v.detach().cpu().float().numpy().reshape(-1) for k, v in heads_tierB_tree.items()}
    if heads_tierB_trails is not None:
        for k, v in heads_tierB_trails.items():
            h_B_np[k] = v.detach().cpu().float().numpy().reshape(-1)
    h_AB_np = {**h_A_np, **h_B_np}

    hmc = head_mesh_coords if head_mesh_coords is not None else build_head_mesh_coordinates(heads_tierA, heads_tierB_tree, heads_tierB_trails)

    axes["heads"] = {
        "tierA_only": {
            k: torch.from_numpy(v)
            for k, v in mc.build_unsupervised_axes(h_A_np, HEAD_TIERA_CANONICAL_SIGNS, n_pcs=3, compute_fiedler=True).items()
        },
        "tierB_only": {
            k: torch.from_numpy(v)
            for k, v in mc.build_unsupervised_axes(h_B_np, HEAD_TIERB_CANONICAL_SIGNS, n_pcs=3, compute_fiedler=True).items()
        },
        "combined_AB": {
            k: torch.from_numpy(v)
            for k, v in mc.build_unsupervised_axes(
                h_AB_np, {**HEAD_TIERA_CANONICAL_SIGNS, **HEAD_TIERB_CANONICAL_SIGNS}, n_pcs=3, compute_fiedler=True
            ).items()
        },
        "mesh_coords": {k: v.clone() for k, v in hmc.items()},
    }

    # -------------------------------------------------------------------------
    # B. WHOLE-SWITCH LEVEL (`n_rungs x M`) — Global AND Within-Block + Round-2 Two-Act Mesh!
    # -------------------------------------------------------------------------
    def _collect_scalar_2d(d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in d.items():
            if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape == (n_rungs, M):
                out[k] = v
            elif isinstance(v, torch.Tensor) and v.ndim == 3 and v.shape[1:] == (n_rungs, M):
                for c in range(int(v.shape[0])):
                    out[f"{k}_fam{c}"] = v[c]
        return out

    swA_2d = _collect_scalar_2d(sw_tierA)
    swB_tree_2d = _collect_scalar_2d(sw_tierB_tree)
    swT4_2d = _collect_scalar_2d(sw_track4) if sw_track4 is not None else {}

    def _to_flat_dict(d2d: Dict[str, torch.Tensor], wb: bool = False) -> Dict[str, np.ndarray]:
        return {k: (_within_block_2d_np(v) if wb else _flatten_2d(v)) for k, v in d2d.items()}

    N_sw = n_rungs * M
    axes["switches"] = {}
    axes["switches_wb"] = {}
    axes["switches_mesh"] = {}
    axes["switches_mesh_wb"] = {}

    for wb_flag, bucket_key, mesh_key in (
        (False, "switches", "switches_mesh"),
        (True, "switches_wb", "switches_mesh_wb"),
    ):
        fA = _to_flat_dict(swA_2d, wb=wb_flag)
        fBt = _to_flat_dict(swB_tree_2d, wb=wb_flag)
        fT4 = _to_flat_dict(swT4_2d, wb=wb_flag)
        fB_all = {**fBt, **fT4}
        fAB = {**fA, **fB_all}

        axes[bucket_key]["tierA_only"] = {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(fA, SWITCH_TIERA_CANONICAL_SIGNS, n_pcs=3).items()
        }
        axes[bucket_key]["tierB_tree_only"] = {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(fBt, SWITCH_TIERB_TREE_CANONICAL_SIGNS, n_pcs=3).items()
        }
        if fT4:
            axes[bucket_key]["track4_trails_only"] = {
                k: torch.from_numpy(v.reshape(n_rungs, M))
                for k, v in mc.build_unsupervised_axes(fT4, SWITCH_TRACK4_TRAILS_CANONICAL_SIGNS, n_pcs=3).items()
            }
        axes[bucket_key]["tierB_all"] = {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(
                fB_all, {**SWITCH_TIERB_TREE_CANONICAL_SIGNS, **SWITCH_TRACK4_TRAILS_CANONICAL_SIGNS}, n_pcs=3
            ).items()
        }
        axes[bucket_key]["combined_AB"] = {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(
                fAB,
                {**SWITCH_TIERA_CANONICAL_SIGNS, **SWITCH_TIERB_TREE_CANONICAL_SIGNS, **SWITCH_TRACK4_TRAILS_CANONICAL_SIGNS},
                n_pcs=3,
            ).items()
        }

        # Round-2 Depth-Smooth Two-Act + Unified Switch Mesh Coordinates (ZERO layer cutoffs!)
        m_coords: Dict[str, np.ndarray] = {}
        for cname, sdict in SWITCH_MESH_COORDS_SIGNS.items():
            m_coords[cname] = _equal_rank_sum(fAB, sdict, N_sw)

        z_a1 = mc.rank_standardize(m_coords["act1_entity_cloud_axis"])
        z_a2 = mc.rank_standardize(m_coords["act2_assoc_exit_cloud_axis"])
        z_reas = mc.rank_standardize(m_coords["strong_reas_path_axis"])
        z_open = mc.rank_standardize(m_coords["open_book_path_axis"])

        # Smooth T=1 parameter-free log-sum-exp unification of Act-1 & Act-2 Clouds (zero layer cutoffs!)
        u_cloud_lse = np.logaddexp(z_a1, z_a2).astype(np.float32)
        u_cloud_sum = (0.5 * (z_a1 + z_a2)).astype(np.float32)
        z_uc = mc.rank_standardize(u_cloud_lse)

        m_coords["unified_cloud_lse"] = u_cloud_lse
        m_coords["unified_cloud_sum"] = u_cloud_sum
        m_coords["cloud_vs_reas_axis"] = (z_uc - z_reas).astype(np.float32)
        m_coords["act1_vs_reas_axis"] = (z_a1 - z_reas).astype(np.float32)
        m_coords["act2_vs_reas_axis"] = (z_a2 - z_reas).astype(np.float32)
        m_coords["cloud_vs_open_axis"] = (z_uc - z_open).astype(np.float32)

        axes[mesh_key] = {k: torch.from_numpy(v.reshape(n_rungs, M).copy()) for k, v in m_coords.items()}

    # -------------------------------------------------------------------------
    # C. DOOR-LEVEL (`W_gate` vs `W_up` differential, `n_rungs x M`)
    # -------------------------------------------------------------------------
    door_A_np = {k: _flatten_2d(swA_2d[k]) for k in DOOR_TIERA_CANONICAL_SIGNS if k in swA_2d}
    for k in sorted(swA_2d.keys()):
        if "ug_diff" in k:
            door_A_np[k] = _flatten_2d(swA_2d[k])
    door_B_np = {k: _flatten_2d(swB_tree_2d[k]) for k in DOOR_TIERB_CANONICAL_SIGNS if k in swB_tree_2d}
    door_AB_np = {**door_A_np, **door_B_np}

    axes["doors"] = {
        "tierA_only": {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(door_A_np, DOOR_TIERA_CANONICAL_SIGNS, n_pcs=2).items()
        },
        "tierB_only": {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(door_B_np, DOOR_TIERB_CANONICAL_SIGNS, n_pcs=2).items()
        },
        "combined_AB": {
            k: torch.from_numpy(v.reshape(n_rungs, M))
            for k, v in mc.build_unsupervised_axes(
                door_AB_np, {**DOOR_TIERA_CANONICAL_SIGNS, **DOOR_TIERB_CANONICAL_SIGNS}, n_pcs=2
            ).items()
        },
    }

    # -------------------------------------------------------------------------
    # D. SPLIT-ROUTE LEVEL (`(n_rungs, M, 2)` + intra-switch `route1 - route2`)
    # -------------------------------------------------------------------------
    if routes_tierAB is not None:
        r_A_flat: Dict[str, np.ndarray] = {}
        r_T4_flat: Dict[str, np.ndarray] = {}

        def _stack_r12(t1: torch.Tensor, t2: torch.Tensor) -> np.ndarray:
            return torch.stack([t1.float(), t2.float()], dim=-1).numpy().reshape(-1)

        for base_name in (
            "gate_align", "up_align", "gate_vs_up_align", "gate_vs_up_ratio",
            "delta_ug_proj", "embed_root_align", "exit_align",
        ):
            k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
            if k1 in routes_tierAB and k2 in routes_tierAB:
                r_A_flat[f"route_{base_name}"] = _stack_r12(routes_tierAB[k1], routes_tierAB[k2])

        if "route1_head_family_in" in routes_tierAB and "route2_head_family_in" in routes_tierAB:
            K_f = int(routes_tierAB["route1_head_family_in"].shape[0])
            for c in range(K_f):
                r_A_flat[f"route_head_family_in_fam{c}"] = _stack_r12(
                    routes_tierAB["route1_head_family_in"][c],
                    routes_tierAB["route2_head_family_in"][c],
                )

        if sw_track4 is not None:
            for base_name in (
                "tok_eff_count", "tok_r2", "tok_rarity", "tok_pinning_rarity",
                "ooc_assoc_share", "direct_assoc_push", "direct_copy_push", "direct_assoc_minus_copy",
            ):
                k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
                if k1 in sw_track4 and k2 in sw_track4:
                    r_T4_flat[f"route_{base_name}"] = _stack_r12(sw_track4[k1], sw_track4[k2])

        r_AB_flat = {**r_A_flat, **r_T4_flat}
        N_rt = n_rungs * M * 2
        route_cloud_mesh = _equal_rank_sum(r_AB_flat, ROUTE_CLOUD_MESH_SIGNS, N_rt).reshape(n_rungs, M, 2)

        axes["routes"] = {
            "tierA_static_facets": {
                k: torch.from_numpy(v.reshape(n_rungs, M, 2))
                for k, v in mc.build_unsupervised_axes(r_A_flat, ROUTE_TIERA_CANONICAL_SIGNS, n_pcs=3).items()
            },
            "track4_trails_only": (
                {
                    k: torch.from_numpy(v.reshape(n_rungs, M, 2))
                    for k, v in mc.build_unsupervised_axes(r_T4_flat, ROUTE_TRACK4_CANONICAL_SIGNS, n_pcs=2).items()
                }
                if r_T4_flat else {}
            ),
            "combined_AB": {
                k: torch.from_numpy(v.reshape(n_rungs, M, 2))
                for k, v in mc.build_unsupervised_axes(
                    r_AB_flat, {**ROUTE_TIERA_CANONICAL_SIGNS, **ROUTE_TRACK4_CANONICAL_SIGNS}, n_pcs=3
                ).items()
            },
            "round2_cloud_mesh": {
                "cloud_mesh_axis": torch.from_numpy(route_cloud_mesh.copy()),
            },
        }
        for grp_r in ("tierA_static_facets", "track4_trails_only", "combined_AB"):
            ad = axes["routes"].get(grp_r, {})
            if "canonical_dual_axis" in ad:
                rc = ad["canonical_dual_axis"]
                axes["routes"][f"route1_minus_route2_{grp_r}"] = (rc[..., 0] - rc[..., 1]).clone()
        axes["routes"]["route1_minus_route2_cloud_mesh"] = torch.from_numpy(
            (route_cloud_mesh[..., 0] - route_cloud_mesh[..., 1]).copy()
        )
        if "route1_minus_route2_combined_AB" in axes["routes"]:
            axes["routes"]["route1_minus_route2_combined"] = axes["routes"]["route1_minus_route2_combined_AB"].clone()

    return axes


def run_pure_weight_discovery(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute Tracks 1-4 strictly from frozen weights + certified zero-text tree/trails, and save shards."""
    mc.set_exact_determinism()
    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
    os.makedirs(args.out_feat_dir, exist_ok=True)

    manifest_feat_path = os.path.join(args.out_feat_dir, "feature_manifest.json")
    if args.reuse_features and os.path.isfile(manifest_feat_path):
        print(f"[discover] Reusing locked pure-weight feature shards from {args.out_feat_dir}...", flush=True)
        with open(manifest_feat_path, "r", encoding="utf-8") as f:
            fman = json.load(f)
        heads_pt = mc.safe_torch_load(os.path.join(args.out_feat_dir, "heads_pure_weight.pt"))
        sw_A_pt = mc.safe_torch_load(os.path.join(args.out_feat_dir, "switches_tierA_pure_weight.pt"))
        sw_Bt_pt = mc.safe_torch_load(os.path.join(args.out_feat_dir, "switches_tierB_tree_pure_weight.pt"))
        t4_p = os.path.join(args.out_feat_dir, "switches_track4_trails_pure_weight.pt")
        sw_T4_pt = mc.safe_torch_load(t4_p) if os.path.isfile(t4_p) else None
        rt_p = os.path.join(args.out_feat_dir, "routes_pure_weight.pt")
        rt_pt = mc.safe_torch_load(rt_p) if os.path.isfile(rt_p) else None
        axes_pt = mc.safe_torch_load(os.path.join(args.out_feat_dir, "unsupervised_mesh_axes.pt"))

        # Ensure Round-2 continuous head-role flows & mesh coords exist even on cached shards
        if "switches_mesh" not in axes_pt or "up_enc_memory_head_flow" not in sw_Bt_pt:
            hmc = build_head_mesh_coordinates(heads_pt["tierA"], heads_pt["tierB_tree"], heads_pt.get("tierB_trails"))
            if "up_enc_memory_head_flow" not in sw_Bt_pt and os.path.isdir(args.tree_dir):
                role_scores = {
                    "open_copy": hmc["head_open_copy_axis"].numpy(),
                    "enc_memory": hmc["head_enc_memory_axis"].numpy(),
                    "entity_bm": hmc["head_entity_bookmark_axis"].numpy(),
                    "placeholder": hmc["head_placeholder_axis"].numpy(),
                    "control_bus": hmc["head_control_bus_axis"].numpy(),
                }
                hr_flow = mc.compute_continuous_head_role_flow(args.tree_dir, role_scores)
                for k, v in hr_flow.items():
                    if not k.startswith("_"):
                        sw_Bt_pt[k] = v
            axes_pt = build_locked_unsupervised_geometry(
                heads_tierA=heads_pt["tierA"],
                heads_tierB_tree=heads_pt["tierB_tree"],
                heads_tierB_trails=heads_pt.get("tierB_trails"),
                sw_tierA=sw_A_pt,
                sw_tierB_tree=sw_Bt_pt,
                sw_track4=sw_T4_pt,
                routes_tierAB=rt_pt,
                n_rungs=int(fman["n_rungs"]),
                M=int(fman["intermediate_size"]),
                head_mesh_coords=hmc,
            )
            mc.atomic_torch_save(axes_pt, os.path.join(args.out_feat_dir, "unsupervised_mesh_axes.pt"), max_mb=80.0)

        return dict(
            meta=fman,
            heads_tierA=heads_pt["tierA"],
            heads_tierB_tree=heads_pt["tierB_tree"],
            heads_tierB_trails=heads_pt.get("tierB_trails"),
            head_meta=heads_pt["head_meta"],
            sw_tierA=sw_A_pt,
            sw_tierB_tree=sw_Bt_pt,
            sw_track4=sw_T4_pt,
            routes_tierAB=rt_pt,
            axes=axes_pt,
        )

    print(f"[discover] Starting Round-2 100% Pure-Weight 4-Track Mesh Geometry on dev={dev} ({gpu_name})", flush=True)

    # 1) Load Pure Static Unsupervised Head Skeleton (ZERO labels!; --skeleton_k=6 default per [AUD-14], 0=auto k*)
    k_override = int(args.skeleton_k) if int(args.skeleton_k) > 0 else None
    skel = tma.load_head_skeleton(args.skeleton_json, map_location="cpu", k=k_override)
    head_family_ids = skel["cluster_ids"]
    S_unified = skel.get("similarity_matrix")
    upgma_order = skel.get("upgma_dendrogram_order")
    h2h_mats: Optional[Dict[str, np.ndarray]] = None
    if isinstance(skel.get("doors_pt"), dict) and "H2H_total" in skel["doors_pt"]:
        dp = skel["doors_pt"]
        h2h_mats = {
            k: dp[k].float().numpy()
            for k in ("H2H_total", "H2H_to_K", "H2H_to_V", "H2H_to_Q", "H2H_to_gate", "H2H_to_beta", "H2H_to_alpha")
            if k in dp
        }
    print(
        f"  [0/5] Loaded pure static head skeleton: {skel['n_heads']} heads, "
        f"k={skel['selected_k']} unsupervised families (requested_k={k_override}, H2H cached={h2h_mats is not None})",
        flush=True,
    )

    # 2) Load Frozen Backbone (strictly precision-gated bf16/fp16, TF32=False)
    t_load = time.perf_counter()
    text_model, lm_head, tok, cfg, mdtype = ql.load_qwen35_backbone(args.model_path, dev=dev)
    print(f"  [1/5] Loaded frozen model {args.model_path} ({len(text_model.layers)} rungs, dtype={mdtype}) in {time.perf_counter()-t_load:.1f}s", flush=True)

    # 3) Track 1 Tier A + Track 2 Tier A + Track 3 Split-Routes (Pure Static Weights + routes_XX.pt)
    w_pack = mc.extract_model_geometry_weights(text_model, lm_head, dev=dev)
    n_rungs = w_pack["n_rungs"]
    M = w_pack["intermediate_size"]
    D = w_pack["hidden_size"]
    H_tot = w_pack["n_heads"]
    if head_family_ids is None or len(head_family_ids) != H_tot:
        head_family_ids = [0] * H_tot

    t1A = mc.compute_track1_heads_static(
        head_doors=w_pack["head_doors"],
        mlp_blocks=w_pack["mlp_blocks"],
        G_exit=w_pack["G_exit"],
        G_embed=w_pack["G_embed"],
        dev=dev,
        h2h_mats=h2h_mats,
        S_unified=S_unified,
        upgma_order=upgma_order,
        skel_cluster_ids=head_family_ids,
    )
    print(f"  [Track 1A] Pure static {H_tot}-head geometry done in {t1A['elapsed_sec']}s", flush=True)

    t23 = mc.compute_track2A_and_track3_streaming(
        head_doors=w_pack["head_doors"],
        mlp_blocks=w_pack["mlp_blocks"],
        W_lm_cpu=w_pack["W_lm_cpu"],
        final_gamma=w_pack["final_gamma"],
        G_exit=w_pack["G_exit"],
        G_embed=w_pack["G_embed"],
        head_family_ids=head_family_ids,
        dev=dev,
        tree_dir=args.tree_dir,
    )
    print(f"  [Track 2A + 3] Pure static {n_rungs}x{M} switches + {2*n_rungs*M} split-routes done in {t23['elapsed_sec']}s", flush=True)

    G_exit_cpu = w_pack["G_exit"].clone()
    head_meta = [
        dict(
            global_idx=i,
            id=hd["id"],
            rung=int(hd["rung"]),
            kind=str(hd["kind"]),
            head=int(hd["head"]),
            skel_cluster_id=int(head_family_ids[i]),
        )
        for i, hd in enumerate(w_pack["head_doors"])
    ]
    del w_pack
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4) Track 1 Tier B + Track 4 — Streaming Weight-Own Natural Trails (ZERO external text!)
    heads_trails = None
    sw_track4 = None
    trails_path = args.trails_pt if args.trails_pt else os.path.join(args.tree_dir, "natural_trail_ids.pt")
    if (not args.skip_trails) and os.path.isfile(trails_path):
        trail_ids_cpu = mc.safe_torch_load(trails_path, map_location="cpu").long()
        print(f"  [Track 1B + 4] Streaming certified weight-own trails {tuple(trail_ids_cpu.shape)} from {trails_path}...", flush=True)
        t14 = mc.compute_tracks1B_and_4_natural_trails(
            text_model=text_model,
            lm_head=lm_head,
            trail_ids_cpu=trail_ids_cpu,
            tree_dir=args.tree_dir,
            G_exit=G_exit_cpu,
            dev=dev,
            bs_seq=args.bs_seq,
            bs_mlp=args.bs_mlp,
            m_chunk=args.m_chunk,
        )
        heads_trails = t14["heads_trails"]
        sw_track4 = t14["switches_track4"]
        print(f"  [Track 1B + 4] Completed in {t14['elapsed_sec']}s", flush=True)
    else:
        print(f"  [Track 1B + 4] Skipped (skip_trails={args.skip_trails}, path_exists={os.path.isfile(trails_path)})", flush=True)

    del text_model, lm_head, tok, G_exit_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5) Track 2 Tier B — Exact Multi-Hop Tree Flow (streaming 1 rung_XX.pt shard at a time!)
    t2B = mc.compute_track2_tree_multihop(args.tree_dir, head_family_ids=head_family_ids)
    print(f"  [Track 2B] Exact multi-hop forward+backward tree flow done in {t2B['elapsed_sec']}s", flush=True)

    # 6) Build 5 Orthogonal Pure-Weight Head Mesh Coordinates -> Continuous Multi-Hop Head-Role Flow!
    head_mesh_coords = build_head_mesh_coordinates(t1A["features"], t2B["heads_tree"], heads_trails)
    role_scores = {
        "open_copy": head_mesh_coords["head_open_copy_axis"].numpy(),
        "enc_memory": head_mesh_coords["head_enc_memory_axis"].numpy(),
        "entity_bm": head_mesh_coords["head_entity_bookmark_axis"].numpy(),
        "placeholder": head_mesh_coords["head_placeholder_axis"].numpy(),
        "control_bus": head_mesh_coords["head_control_bus_axis"].numpy(),
    }
    hr_flow = mc.compute_continuous_head_role_flow(args.tree_dir, role_scores)
    hr_sec = float(hr_flow.pop("_elapsed_sec").item()) if "_elapsed_sec" in hr_flow else 0.0
    t2B["switches_tierB_tree"].update(hr_flow)
    print(f"  [Track 2B+] Continuous multi-hop head-role flow ({len(hr_flow)} tensors) done in {hr_sec}s", flush=True)

    # 7) Build Locked Parameter-Free Unsupervised Geometry (STRICTLY ZERO-LABEL!)
    t_ax = time.perf_counter()
    axes = build_locked_unsupervised_geometry(
        heads_tierA=t1A["features"],
        heads_tierB_tree=t2B["heads_tree"],
        heads_tierB_trails=heads_trails,
        sw_tierA=t23["switches_tierA"],
        sw_tierB_tree=t2B["switches_tierB_tree"],
        sw_track4=sw_track4,
        routes_tierAB=t23["routes_tierAB"],
        n_rungs=n_rungs,
        M=M,
        head_mesh_coords=head_mesh_coords,
    )
    print(f"  [Unsupervised] Locked all Round-2 Tier A / Tier B / Multi-Coordinate Mesh axes in {time.perf_counter()-t_ax:.1f}s", flush=True)

    # 8) Save Compact Pure-Weight Feature Shards (EVERY `.pt` strictly < 80 MiB!)
    shard_sizes_mb: Dict[str, float] = {}
    shard_sizes_mb["heads_pure_weight.pt"] = round(
        mc.atomic_torch_save(
            dict(
                head_meta=head_meta,
                tierA=t1A["features"],
                tierB_tree=t2B["heads_tree"],
                tierB_trails=heads_trails,
            ),
            os.path.join(args.out_feat_dir, "heads_pure_weight.pt"),
            max_mb=80.0,
        ),
        2,
    )
    shard_sizes_mb["switches_tierA_pure_weight.pt"] = round(
        mc.atomic_torch_save(t23["switches_tierA"], os.path.join(args.out_feat_dir, "switches_tierA_pure_weight.pt"), max_mb=80.0),
        2,
    )
    shard_sizes_mb["switches_tierB_tree_pure_weight.pt"] = round(
        mc.atomic_torch_save(t2B["switches_tierB_tree"], os.path.join(args.out_feat_dir, "switches_tierB_tree_pure_weight.pt"), max_mb=80.0),
        2,
    )
    if sw_track4 is not None:
        shard_sizes_mb["switches_track4_trails_pure_weight.pt"] = round(
            mc.atomic_torch_save(sw_track4, os.path.join(args.out_feat_dir, "switches_track4_trails_pure_weight.pt"), max_mb=80.0),
            2,
        )
    if t23["routes_tierAB"] is not None:
        shard_sizes_mb["routes_pure_weight.pt"] = round(
            mc.atomic_torch_save(t23["routes_tierAB"], os.path.join(args.out_feat_dir, "routes_pure_weight.pt"), max_mb=80.0),
            2,
        )
    shard_sizes_mb["unsupervised_mesh_axes.pt"] = round(
        mc.atomic_torch_save(axes, os.path.join(args.out_feat_dir, "unsupervised_mesh_axes.pt"), max_mb=80.0),
        2,
    )

    fman = dict(
        round="round2",
        model_path=args.model_path,
        tree_dir=args.tree_dir,
        skeleton_json=args.skeleton_json,
        skeleton_k=int(skel["selected_k"] or 1),
        gpu=gpu_name,
        dtype=str(mdtype),
        tf32_disabled=True,
        zero_external_text=True,
        zero_task_labels=True,
        zero_random_seeds=True,
        zero_arbitrary_constants=True,
        n_rungs=n_rungs,
        intermediate_size=M,
        hidden_size=D,
        n_heads=H_tot,
        n_unsupervised_head_families=int(skel["selected_k"] or 1),
        shard_sizes_mb=shard_sizes_mb,
        elapsed_discovery_sec=round(time.perf_counter() - t_all, 2),
    )
    mc.atomic_json_save(fman, manifest_feat_path)
    print(f"  [SAVED] All Round-2 pure-weight shards -> {args.out_feat_dir} | sizes(MiB)={shard_sizes_mb}", flush=True)

    return dict(
        meta=fman,
        heads_tierA=t1A["features"],
        heads_tierB_tree=t2B["heads_tree"],
        heads_tierB_trails=heads_trails,
        head_meta=head_meta,
        sw_tierA=t23["switches_tierA"],
        sw_tierB_tree=t2B["switches_tierB_tree"],
        sw_track4=sw_track4,
        routes_tierAB=t23["routes_tierAB"],
        axes=axes,
    )


# =============================================================================
# 3. Exact Phase 0 Schema-Aligned Read-Only Ruler Grading + Worst-Failure Autopsy
#    (100% Apples-to-Apples Parity with `mesh_grading_ruler.py`, ZERO Fitting!)
# =============================================================================
def _r4(v: Optional[float]) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), 4)


def _grade_against_phase0_mask(
    score: np.ndarray,
    target_cont: np.ndarray,
    valid_mask: np.ndarray,
    pos_mask: np.ndarray,
    tier: str,
    oracle_rho: Optional[float] = None,
    oracle_auc: Optional[float] = None,
    locked_polarity: Optional[float] = None,
    active_mask_for_rho: Optional[np.ndarray] = None,
    oracle_rho_active: Optional[float] = None,
) -> Dict[str, Any]:
    """Grade one pure-weight score vector apples-to-apples against a Phase 0 Half-B contrast mask."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(target_cont, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
    pm = np.asarray(pos_mask, dtype=bool).reshape(-1)

    s_eval = (locked_polarity * s) if (locked_polarity is not None) else s

    rho = mc.spearman_rho(s_eval, y)
    auc = mc.binary_auroc(s_eval[vm], pm[vm]) if int(vm.sum()) >= 2 else float("nan")
    auc_oriented = max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")
    rho_abs = abs(rho) if math.isfinite(rho) else float("nan")

    rec: Dict[str, Any] = dict(
        tier=tier,
        polarity_locked=locked_polarity,
        spearman_signed=_r4(rho),
        spearman_abs=_r4(rho_abs),
        auroc_signed=_r4(auc),
        auroc_oriented=_r4(auc_oriented),
    )

    if active_mask_for_rho is not None:
        am = np.asarray(active_mask_for_rho, dtype=bool).reshape(-1)
        rho_act = mc.spearman_rho(s_eval[am], y[am]) if int(am.sum()) >= 3 else float("nan")
        rec["spearman_active_signed"] = _r4(rho_act)
        if oracle_rho_active is not None and math.isfinite(oracle_rho_active) and abs(oracle_rho_active) > 1e-6 and math.isfinite(rho_act):
            val_ra = rho_act if (locked_polarity is not None) else abs(rho_act)
            rec["pct_of_oracle_spearman_active"] = round(100.0 * val_ra / abs(oracle_rho_active), 1)

    if oracle_rho is not None and math.isfinite(oracle_rho) and abs(oracle_rho) > 1e-6 and math.isfinite(rho):
        val_r = rho if (locked_polarity is not None) else rho_abs
        rec["pct_of_oracle_spearman"] = round(100.0 * val_r / abs(oracle_rho), 1)
    if oracle_auc is not None and math.isfinite(oracle_auc) and abs(oracle_auc - 0.5) > 1e-6 and math.isfinite(auc):
        val_a = auc if (locked_polarity is not None) else auc_oriented
        rec["pct_of_oracle_auroc_excess"] = round(100.0 * (val_a - 0.5) / max(1e-6, oracle_auc - 0.5), 1)
    return rec


def _build_phase0_switch_contrast_half_b(
    pos_b_t: torch.Tensor,
    neg_b_t: torch.Tensor,
    r_slice: slice,
    top_frac: float = 0.20,
) -> Dict[str, Any]:
    """Exact mirror of `mesh_grading_ruler._eval_switch_contrast_ceiling` on Half B."""
    pb = pos_b_t[r_slice].float().reshape(-1).numpy()
    nb = neg_b_t[r_slice].float().reshape(-1).numpy()
    if pb.size == 0 or float(pb.mean()) <= 1e-18 or float(nb.mean()) <= 1e-18:
        return dict(available=False)
    pb_n = pb / (float(pb.mean()) + 1e-18)
    nb_n = nb / (float(nb.mean()) + 1e-18)
    pref_b = pb_n / (pb_n + nb_n + 1e-12)
    tot_b = pb_n + nb_n
    act_b = tot_b > float(np.median(tot_b))
    idx_act = np.flatnonzero(act_b)
    if idx_act.size < 4:
        return dict(available=False)
    q_hi = float(np.quantile(pref_b[idx_act], 1.0 - top_frac))
    q_lo = float(np.quantile(pref_b[idx_act], top_frac))
    pos_m = act_b & (pref_b >= q_hi) & (pref_b > q_lo)
    neg_m = act_b & (pref_b <= q_lo) & (pref_b < q_hi)
    valid_m = pos_m | neg_m
    if int(pos_m.sum()) == 0 or int(neg_m.sum()) == 0:
        return dict(available=False)
    return dict(
        available=True,
        pref_b=pref_b,
        act_b=act_b,
        valid_m=valid_m,
        pos_m=pos_m,
        n_pos=int(pos_m.sum()),
        n_neg=int(neg_m.sum()),
    )


def _door_pref_np(e_pos: torch.Tensor, e_neg: torch.Tensor) -> np.ndarray:
    p = e_pos.float().reshape(-1).numpy()
    n = e_neg.float().reshape(-1).numpy()
    pn = p / (float(p.mean()) + 1e-18)
    nn = n / (float(n.mean()) + 1e-18)
    return pn / (pn + nn + 1e-12)


def run_readonly_ruler_grading(
    disc: Dict[str, Any],
    ruler_pt_path: str,
) -> Dict[str, Any]:
    """Strictly read-only Phase 0 schema-aligned grading of LOCKED pure-weight features & unsupervised axes."""
    print(f"\n[READ-ONLY GRADING] Loading Phase 0 ruler targets from {ruler_pt_path} (ZERO fitting!)...", flush=True)
    ruler_raw = mc.safe_torch_load(ruler_pt_path, map_location="cpu")
    assert isinstance(ruler_raw, dict) and "ceilings" in ruler_raw, (
        f"Expected Phase 0 ruler_targets.pt dict with 'ceilings' key, got keys={list(ruler_raw.keys()) if isinstance(ruler_raw, dict) else type(ruler_raw)}"
    )

    n_rungs = int(disc["meta"]["n_rungs"])
    M = int(disc["meta"]["intermediate_size"])
    H_tot = int(disc["meta"]["n_heads"])

    meta_r = ruler_raw.get("meta", {}) if isinstance(ruler_raw.get("meta"), dict) else {}
    early_end = int(meta_r.get("early_end", meta_r.get("late_start_rung", int(round(0.625 * n_rungs)))))
    s_early = slice(0, early_end)
    s_late = slice(early_end, n_rungs)
    s_all = slice(0, n_rungs)

    ceilings = ruler_raw["ceilings"]
    heads_b = ruler_raw["heads"]["half_b"]
    head_masks_b = ruler_raw["head_masks"]["half_b"]
    switches_b = ruler_raw["switches"]["half_b"]
    doors_b = ruler_raw["doors"]["half_b"]
    routes_raw = ruler_raw.get("routes", {}) or {}

    # -------------------------------------------------------------------------
    # Build labeled Tier A vs Tier B pure-weight feature registries
    # -------------------------------------------------------------------------
    head_feat_reg: List[Tuple[str, str, np.ndarray]] = []
    for k, v in sorted(disc["heads_tierA"].items()):
        if v.dtype != torch.int64:
            head_feat_reg.append((k, "Tier_A_Static", v.float().numpy().reshape(H_tot)))
    for k, v in sorted(disc["heads_tierB_tree"].items()):
        head_feat_reg.append((k, "Tier_B_Tree", v.float().numpy().reshape(H_tot)))
    if disc["heads_tierB_trails"] is not None:
        for k, v in sorted(disc["heads_tierB_trails"].items()):
            head_feat_reg.append((k, "Tier_B_Trails", v.float().numpy().reshape(H_tot)))

    sw_feat_reg: List[Tuple[str, str, np.ndarray]] = []
    def _reg_sw(d: Optional[Dict[str, torch.Tensor]], tier_lbl: str):
        if not d:
            return
        for k, v in sorted(d.items()):
            if not isinstance(v, torch.Tensor):
                continue
            if v.ndim == 2 and v.shape == (n_rungs, M):
                sw_feat_reg.append((k, tier_lbl, v.float().numpy()))
            elif v.ndim == 3 and v.shape[1:] == (n_rungs, M):
                for c in range(int(v.shape[0])):
                    sw_feat_reg.append((f"{k}_fam{c}", tier_lbl, v[c].float().numpy()))

    _reg_sw(disc["sw_tierA"], "Tier_A_Static")
    _reg_sw(disc["sw_tierB_tree"], "Tier_B_Tree")
    _reg_sw(disc["sw_track4"], "Tier_B_Trails")

    # Individual route difference features (`route1_feat - route2_feat`, shape `(n_rungs, M)`)
    rt_diff_feat_reg: List[Tuple[str, str, np.ndarray]] = []
    if disc["routes_tierAB"] is not None:
        rt = disc["routes_tierAB"]
        for base_name in (
            "gate_align", "up_align", "gate_vs_up_align", "gate_vs_up_ratio",
            "delta_ug_proj", "embed_root_align", "exit_align",
        ):
            k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
            if k1 in rt and k2 in rt:
                rt_diff_feat_reg.append((
                    f"r1_minus_r2_{base_name}",
                    "Tier_A_Static_On_RouteFacets",
                    (rt[k1].float() - rt[k2].float()).numpy(),
                ))
        if "route1_head_family_in" in rt and "route2_head_family_in" in rt:
            for c in range(int(rt["route1_head_family_in"].shape[0])):
                rt_diff_feat_reg.append((
                    f"r1_minus_r2_head_family_in_fam{c}",
                    "Tier_A_Static_On_RouteFacets",
                    (rt["route1_head_family_in"][c].float() - rt["route2_head_family_in"][c].float()).numpy(),
                ))
    if disc["sw_track4"] is not None:
        t4 = disc["sw_track4"]
        for base_name in (
            "tok_eff_count", "tok_r2", "tok_rarity", "tok_pinning_rarity",
            "ooc_assoc_share", "direct_assoc_push", "direct_copy_push", "direct_assoc_minus_copy",
        ):
            k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
            if k1 in t4 and k2 in t4:
                rt_diff_feat_reg.append((
                    f"r1_minus_r2_{base_name}",
                    "Tier_B_Trails",
                    (t4[k1].float() - t4[k2].float()).numpy(),
                ))

    # =========================================================================
    # 1. HEADS (ALL 9 Phase 0 Canonical Tasks on `head_masks["half_b"]`)
    # =========================================================================
    head_task_targets_b: Dict[str, torch.Tensor] = {
        "enc_vs_open": heads_b["push_closed_enc"] - heads_b["push_open_copy"],
        "enc_vs_reas": heads_b["push_closed_enc"] - heads_b["push_strong_reas"],
        "enc_vs_placeholder": heads_b["enc_specific"] - (heads_b["bm_punct"] + heads_b["bm_self"]),
        "enc_vs_all": heads_b["enc_specific"],
        "open_vs_all": heads_b["open_specific"],
        "placeholder_vs_all": heads_b["bm_punct"] + heads_b["bm_self"],
        "bm_punct_vs_all": heads_b["bm_punct"],
        "bm_entity_vs_all": heads_b["bm_entity"],
        "bm_self_vs_all": heads_b["bm_self"],
    }

    heads_report: Dict[str, Any] = {}
    head_autopsy: Dict[str, Any] = {}
    print("  === [1/4] HEADS (9 Canonical Phase 0 Tasks vs Half-B Masks) ===", flush=True)
    for tname, y_b_t in head_task_targets_b.items():
        if tname not in head_masks_b or tname not in ceilings.get("heads", {}):
            continue
        ceil_h = ceilings["heads"][tname]
        or_rho = ceil_h.get("spearman_ab")
        or_auc = ceil_h.get("auroc_a_to_b")
        vm = head_masks_b[tname]["valid"].bool().numpy()
        ym = head_masks_b[tname]["y"].bool().numpy()
        y_b = y_b_t.float().numpy()
        pol = PHASE0_HEAD_POLARITY.get(tname, -1.0)
        matched_mesh_name = PHASE0_HEAD_MESH_AXIS_MAP.get(tname)

        ind_A, ind_B = {}, {}
        for fname, ftier, fval in head_feat_reg:
            g = _grade_against_phase0_mask(fval, y_b, vm, ym, ftier, or_rho, or_auc, locked_polarity=None)
            if ftier == "Tier_A_Static":
                ind_A[fname] = g
            else:
                ind_B[fname] = g

        unsupervised_res: Dict[str, Any] = {}
        for grp_name, ax_dict in disc["axes"]["heads"].items():
            unsupervised_res[grp_name] = {}
            for ax_name, ax_t in ax_dict.items():
                if grp_name == "mesh_coords":
                    lp = +1.0 if (ax_name == matched_mesh_name) else None
                else:
                    lp = pol if (ax_name == "canonical_dual_axis") else None
                unsupervised_res[grp_name][ax_name] = _grade_against_phase0_mask(
                    ax_t.numpy(), y_b, vm, ym, f"Unsupervised_{grp_name}", or_rho, or_auc, locked_polarity=lp,
                )

        mesh_primary = unsupervised_res.get("mesh_coords", {}).get(matched_mesh_name, {}) if matched_mesh_name else {}
        heads_report[tname] = dict(
            phase0_ceiling=ceil_h,
            oracle_spearman=or_rho,
            oracle_auroc=or_auc,
            prelocked_mesh_coord_name=matched_mesh_name,
            prelocked_mesh_coord=mesh_primary,
            prelocked_canonical_polarity=pol,
            unsupervised_axes=unsupervised_res,
            top_tierA_individual=dict(sorted(ind_A.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))),
            top_tierB_individual=dict(sorted(ind_B.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))),
        )

        best_ind_name, best_ind_g = max(list(ind_A.items()) + list(ind_B.items()), key=lambda kv: kv[1]["auroc_oriented"] or 0.0)
        print(
            f"    [HEAD:{tname:18s}] Oracle=(auc={or_auc}, rho={or_rho}) | "
            f"MeshCoord({matched_mesh_name})=(auc={mesh_primary.get('auroc_signed')}, rho={mesh_primary.get('spearman_signed')}, %or={mesh_primary.get('pct_of_oracle_auroc_excess')}%) | "
            f"BestSingle={best_ind_name}({best_ind_g.get('auroc_oriented')})",
            flush=True,
        )

        # Worst-Failure Autopsy (Top-15 heads on primary head tasks using matched Round-2 MeshCoord!)
        if tname in ("enc_vs_open", "enc_vs_reas", "enc_vs_placeholder", "enc_vs_all", "open_vs_all", "bm_entity_vs_all"):
            mesh_dict = disc["axes"]["heads"].get("mesh_coords", {})
            if matched_mesh_name and matched_mesh_name in mesh_dict:
                sc_ab = mesh_dict[matched_mesh_name].numpy()
            else:
                sc_ab = pol * disc["axes"]["heads"]["combined_AB"]["canonical_dual_axis"].numpy()
            r_pw = mc.average_ranks(sc_ab) / float(H_tot)
            r_gt = mc.average_ranks(y_b) / float(H_tot)
            err = np.abs(r_pw - r_gt)
            valid_idx = np.flatnonzero(vm)
            order_w = valid_idx[np.argsort(-err[valid_idx])][:15]
            rows = []
            for wi in order_w:
                i = int(wi)
                hm = disc["head_meta"][i]
                row = dict(
                    head_global_idx=i,
                    id=hm["id"],
                    rung=hm["rung"],
                    kind=hm["kind"],
                    skel_cluster_id=hm["skel_cluster_id"],
                    half_b_label_pos=bool(ym[i]),
                    ruler_val=round(float(y_b[i]), 4),
                    ruler_pct_rank=round(float(r_gt[i]), 3),
                    pw_mesh_coord=round(float(sc_ab[i]), 4),
                    pw_pct_rank=round(float(r_pw[i]), 3),
                    rank_gap=round(float(err[i]), 3),
                )
                for fn in ("copy_id", "qk_self_align", "write_erank", "vo_exit_align", "o_vs_gate_up_asym", "h2h_control_bus_out", "alpha_0", "conv_lag0_frac"):
                    if fn in disc["heads_tierA"]:
                        row[fn] = round(float(disc["heads_tierA"][fn][i].item()), 4)
                for fn in ("head_dag_rung", "trail_gate_vs_msg_write", "trail_veto_share"):
                    if fn in disc["heads_tierB_tree"]:
                        row[fn] = round(float(disc["heads_tierB_tree"][fn][i].item()), 4)
                if disc["heads_tierB_trails"] is not None:
                    for fn in (
                        "cross_word_frac", "mean_bookmark_dist_norm", "trail_literal_copy_push",
                        "trail_assoc_lookup_push", "trail_assoc_minus_copy_push", "trail_src_copy_direct_push",
                        "trail_src_tok_rarity", "trail_cur_tok_rarity", "trail_exit_hfinal_cos",
                        "trail_tok_entropy_norm", "trail_src_tok_entropy_norm",
                    ):
                        if fn in disc["heads_tierB_trails"]:
                            row[fn] = round(float(disc["heads_tierB_trails"][fn][i].item()), 4)
                rows.append(row)
            head_autopsy[tname] = rows

    # =========================================================================
    # 2. WHOLE SWITCHES (ALL 6 Canonical Phase 0 Contrasts on `switches["half_b"]`)
    # =========================================================================
    switch_contrast_specs: List[Tuple[str, str, str, slice, float]] = [
        ("early_enc_ent_vs_reas", "e_enc_ent_diff", "e_strong_reas", s_early, -1.0),
        ("late_enc_fin_vs_reas", "e_enc_fin_diff", "e_strong_reas", s_late, -1.0),
        ("all_enc_vs_reas", "e_enc_total_diff", "e_strong_reas", s_all, -1.0),
        ("all_enc_vs_open", "e_enc_total_diff", "e_open_flex", s_all, -1.0),
        ("all_enc_vs_everyday", "e_enc_total_diff", "e_everyday", s_all, -1.0),
        ("pub_trivia_vs_pub_reas", "e_trivia_pub", "e_pub_reas", s_all, -1.0),
    ]

    switches_report: Dict[str, Any] = {}
    switch_autopsy: Dict[str, Any] = {}
    print("  === [2/4] WHOLE SWITCHES (6 Canonical Phase 0 Contrasts vs Half-B) ===", flush=True)
    for tname, k_pos, k_neg, sl_obj, pol in switch_contrast_specs:
        ceil_s = ceilings.get("switches", {}).get(tname, {})
        c_b = _build_phase0_switch_contrast_half_b(switches_b[k_pos], switches_b[k_neg], sl_obj)
        if not c_b.get("available", False) or not ceil_s.get("available", False):
            switches_report[tname] = dict(available=False, phase0_ceiling=ceil_s)
            continue

        or_rho = ceil_s.get("spearman_ab")
        or_rho_act = ceil_s.get("spearman_active_ab")
        or_auc = ceil_s.get("auroc_a_to_b")
        pref_b, act_b, vm, pm = c_b["pref_b"], c_b["act_b"], c_b["valid_m"], c_b["pos_m"]
        matched_sw_mesh = PHASE0_SWITCH_MESH_AXIS_MAP.get(tname, "cloud_vs_reas_axis")

        ind_A, ind_B = {}, {}
        for fname, ftier, fmat in sw_feat_reg:
            g = _grade_against_phase0_mask(
                fmat[sl_obj].reshape(-1), pref_b, vm, pm, ftier, or_rho, or_auc,
                locked_polarity=None, active_mask_for_rho=act_b, oracle_rho_active=or_rho_act,
            )
            if ftier == "Tier_A_Static":
                ind_A[fname] = g
            else:
                ind_B[fname] = g

        unsupervised_res: Dict[str, Any] = {}
        for ax_mode in ("switches", "switches_wb"):
            unsupervised_res[ax_mode] = {}
            for grp_name, ax_dict in disc["axes"][ax_mode].items():
                unsupervised_res[ax_mode][grp_name] = {}
                for ax_name, ax_t in ax_dict.items():
                    lp = pol if (ax_name == "canonical_dual_axis") else None
                    unsupervised_res[ax_mode][grp_name][ax_name] = _grade_against_phase0_mask(
                        ax_t[sl_obj].numpy().reshape(-1), pref_b, vm, pm,
                        f"Unsupervised_{ax_mode}_{grp_name}", or_rho, or_auc,
                        locked_polarity=lp, active_mask_for_rho=act_b, oracle_rho_active=or_rho_act,
                    )

        # Round-2 Two-Act + Unified Mesh Coordinates (both global & within-block!)
        for m_mode in ("switches_mesh", "switches_mesh_wb"):
            unsupervised_res[m_mode] = {}
            for ax_name, ax_t in disc["axes"].get(m_mode, {}).items():
                lp = +1.0 if ax_name in (matched_sw_mesh, "cloud_vs_reas_axis", "unified_cloud_lse", "unified_cloud_sum", "act1_vs_reas_axis", "act2_vs_reas_axis", "cloud_vs_open_axis") else None
                unsupervised_res[m_mode][ax_name] = _grade_against_phase0_mask(
                    ax_t[sl_obj].numpy().reshape(-1), pref_b, vm, pm,
                    f"Unsupervised_{m_mode}", or_rho, or_auc,
                    locked_polarity=lp, active_mask_for_rho=act_b, oracle_rho_active=or_rho_act,
                )

        mesh_primary = unsupervised_res.get("switches_mesh_wb", {}).get(matched_sw_mesh, {})
        mesh_unified = unsupervised_res.get("switches_mesh_wb", {}).get("cloud_vs_reas_axis", {})
        switches_report[tname] = dict(
            available=True,
            phase0_ceiling=ceil_s,
            oracle_spearman=or_rho,
            oracle_spearman_active=or_rho_act,
            oracle_auroc=or_auc,
            prelocked_mesh_coord_name=matched_sw_mesh,
            prelocked_mesh_coord=mesh_primary,
            prelocked_unified_cloud_vs_reas=mesh_unified,
            prelocked_canonical_polarity=pol,
            n_pos_half_b=c_b["n_pos"],
            n_neg_half_b=c_b["n_neg"],
            unsupervised_axes=unsupervised_res,
            top15_tierA_individual=dict(sorted(ind_A.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:15]),
            top15_tierB_individual=dict(sorted(ind_B.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:15]),
        )

        best_ind_name, best_ind_g = max(list(ind_A.items()) + list(ind_B.items()), key=lambda kv: kv[1]["auroc_oriented"] or 0.0)
        print(
            f"    [SW:{tname:22s}] Oracle=(auc={or_auc}, rho={or_rho}) | "
            f"Mesh({matched_sw_mesh})=(auc={mesh_primary.get('auroc_signed')}, rho={mesh_primary.get('spearman_signed')}, %or={mesh_primary.get('pct_of_oracle_auroc_excess')}%) | "
            f"BestSingle={best_ind_name}({best_ind_g.get('auroc_oriented')})",
            flush=True,
        )

        # Worst-Failure Autopsy (Top-20 worst-misclassified active switches on primary tasks)
        if tname in ("all_enc_vs_reas", "late_enc_fin_vs_reas", "early_enc_ent_vs_reas"):
            r_off = sl_obj.start or 0
            sw_m_dict = disc["axes"].get("switches_mesh_wb", {})
            if matched_sw_mesh in sw_m_dict:
                s_f = sw_m_dict[matched_sw_mesh][sl_obj].numpy().reshape(-1)
            else:
                s_f = pol * disc["axes"]["switches_wb"]["combined_AB"]["canonical_dual_axis"][sl_obj].numpy().reshape(-1)
            r_pw = mc.average_ranks(s_f) / float(pref_b.size)
            r_gt = mc.average_ranks(pref_b) / float(pref_b.size)
            err = np.abs(r_pw - r_gt)
            v_idx = np.flatnonzero(vm)
            worst = v_idx[np.argsort(-err[v_idx])][:20]
            rows = []
            for wi in worst:
                idx_f = int(wi)
                dr, m = divmod(idx_f, M)
                r_abs = r_off + dr
                row = dict(
                    rung=r_abs,
                    neuron_idx=m,
                    half_b_label_enc=bool(pm[idx_f]),
                    ruler_pref_b=round(float(pref_b[idx_f]), 4),
                    ruler_pct_rank=round(float(r_gt[idx_f]), 3),
                    pw_mesh_score=round(float(s_f[idx_f]), 4),
                    pw_pct_rank=round(float(r_pw[idx_f]), 3),
                    rank_gap=round(float(err[idx_f]), 3),
                )
                for fn in ("w_gate_up_abs_cos", "door_ug_asym_static", "wd_exit_align_static", "exit_spikiness_max_rms"):
                    if fn in disc["sw_tierA"]:
                        row[fn] = round(float(disc["sw_tierA"][fn][r_abs, m].item()), 4)
                for fn in (
                    "within_block_dag_rung_z", "within_block_downstream_cascade_z",
                    "root_share", "head_share", "live_gate_vs_msg_in_ratio",
                    "up_enc_memory_head_flow", "dn_enc_memory_head_flow", "up_open_copy_head_flow",
                ):
                    if fn in disc["sw_tierB_tree"]:
                        row[fn] = round(float(disc["sw_tierB_tree"][fn][r_abs, m].item()), 4)
                if disc["sw_track4"] is not None:
                    for fn in (
                        "tok_eff_count", "tok_r2_variance", "tok_rarity_weighted", "tok_pinning_rarity",
                        "ooc_assoc_energy_share", "direct_assoc_rare_push", "direct_copy_logit_push",
                        "direct_assoc_minus_copy", "step_rail_parallelism_in", "route_max_pinning_rarity",
                    ):
                        if fn in disc["sw_track4"]:
                            row[fn] = round(float(disc["sw_track4"][fn][r_abs, m].item()), 4)
                rows.append(row)
            switch_autopsy[tname] = rows

    # =========================================================================
    # 3. DOORS (ALL 9 Phase 0 Canonical Contrasts on `doors["half_b"]`)
    # =========================================================================
    door_contrast_specs: List[Tuple[str, str, str, slice, float]] = [
        ("gate_all_enc_vs_reas", "gate_enc_diff", "gate_reas", s_all, -1.0),
        ("up_all_enc_vs_reas", "up_enc_diff", "up_reas", s_all, -1.0),
        ("gate_all_enc_vs_open", "gate_enc_diff", "gate_open_flex", s_all, -1.0),
        ("up_all_enc_vs_open", "up_enc_diff", "up_open_flex", s_all, -1.0),
        ("gate_early_enc_vs_reas", "gate_enc_diff", "gate_reas", s_early, -1.0),
        ("up_early_enc_vs_reas", "up_enc_diff", "up_reas", s_early, -1.0),
        ("gate_late_enc_vs_reas", "gate_enc_diff", "gate_reas", s_late, -1.0),
        ("up_late_enc_vs_reas", "up_enc_diff", "up_reas", s_late, -1.0),
    ]

    doors_report: Dict[str, Any] = {}
    print("  === [3/4] DOORS (9 Canonical Phase 0 Contrasts incl. Gate-vs-Up Divergence) ===", flush=True)
    for tname, k_pos, k_neg, sl_obj, pol in door_contrast_specs:
        ceil_d = ceilings.get("doors", {}).get(tname, {})
        c_b = _build_phase0_switch_contrast_half_b(doors_b[k_pos], doors_b[k_neg], sl_obj)
        if not c_b.get("available", False) or not ceil_d.get("available", False):
            doors_report[tname] = dict(available=False, phase0_ceiling=ceil_d)
            continue

        or_rho = ceil_d.get("spearman_ab")
        or_auc = ceil_d.get("auroc_a_to_b")
        pref_b, act_b, vm, pm = c_b["pref_b"], c_b["act_b"], c_b["valid_m"], c_b["pos_m"]

        unsupervised_res = {}
        for ax_bucket in ("doors", "switches_wb"):
            unsupervised_res[ax_bucket] = {}
            for grp_name, ax_dict in disc["axes"][ax_bucket].items():
                unsupervised_res[ax_bucket][grp_name] = {
                    ax_name: _grade_against_phase0_mask(
                        ax_t[sl_obj].numpy().reshape(-1), pref_b, vm, pm,
                        f"Unsupervised_{ax_bucket}_{grp_name}", or_rho, or_auc,
                        locked_polarity=(pol if ax_name == "canonical_dual_axis" else None),
                        active_mask_for_rho=act_b,
                    )
                    for ax_name, ax_t in ax_dict.items()
                }
        unsupervised_res["switches_mesh_wb"] = {
            ax_name: _grade_against_phase0_mask(
                ax_t[sl_obj].numpy().reshape(-1), pref_b, vm, pm,
                "Unsupervised_switches_mesh_wb", or_rho, or_auc,
                locked_polarity=(+1.0 if ax_name in ("cloud_vs_reas_axis", "act1_vs_reas_axis", "act2_vs_reas_axis", "cloud_vs_open_axis") else None),
                active_mask_for_rho=act_b,
            )
            for ax_name, ax_t in disc["axes"].get("switches_mesh_wb", {}).items()
        }

        ind_A, ind_B = {}, {}
        for fname, ftier, fmat in sw_feat_reg:
            g = _grade_against_phase0_mask(fmat[sl_obj].reshape(-1), pref_b, vm, pm, ftier, or_rho, or_auc)
            if ftier == "Tier_A_Static":
                ind_A[fname] = g
            else:
                ind_B[fname] = g

        doors_report[tname] = dict(
            available=True,
            phase0_ceiling=ceil_d,
            oracle_spearman=or_rho,
            oracle_auroc=or_auc,
            prelocked_canonical_polarity=pol,
            unsupervised_axes=unsupervised_res,
            top10_tierA_individual=dict(sorted(ind_A.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10]),
            top10_tierB_individual=dict(sorted(ind_B.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10]),
        )
        cM = unsupervised_res["switches_mesh_wb"].get("cloud_vs_reas_axis", {})
        print(
            f"    [DOOR:{tname:24s}] Oracle=(auc={or_auc}, rho={or_rho}) | "
            f"MeshCloudVsReas=(auc={cM.get('auroc_signed')}, rho={cM.get('spearman_signed')})",
            flush=True,
        )

    # 9th Door contrast: `gate_minus_up_divergence`
    if "gate_minus_up_divergence" in ceilings.get("doors", {}):
        ceil_div = ceilings["doors"]["gate_minus_up_divergence"]
        or_rho = ceil_div.get("spearman_ab")
        or_auc = ceil_div.get("auroc_a_to_b")
        g_div_b = _door_pref_np(doors_b["gate_enc_diff"], doors_b["gate_reas"]) - _door_pref_np(doors_b["up_enc_diff"], doors_b["up_reas"])
        q_hi_d = float(np.quantile(g_div_b, 0.80))
        q_lo_d = float(np.quantile(g_div_b, 0.20))
        pos_d = g_div_b >= q_hi_d
        neg_d = g_div_b <= q_lo_d
        val_d = (pos_d | neg_d) & (q_hi_d > q_lo_d)
        pol_div = -1.0

        unsupervised_div = {}
        for grp_name, ax_dict in disc["axes"]["doors"].items():
            unsupervised_div[grp_name] = {
                ax_name: _grade_against_phase0_mask(
                    ax_t.numpy().reshape(-1), g_div_b, val_d, pos_d,
                    f"Unsupervised_door_{grp_name}", or_rho, or_auc,
                    locked_polarity=(pol_div if ax_name == "canonical_dual_axis" else None),
                )
                for ax_name, ax_t in ax_dict.items()
            }
        ind_A, ind_B = {}, {}
        for fname, ftier, fmat in sw_feat_reg:
            g = _grade_against_phase0_mask(fmat.reshape(-1), g_div_b, val_d, pos_d, ftier, or_rho, or_auc)
            if ftier == "Tier_A_Static":
                ind_A[fname] = g
            else:
                ind_B[fname] = g

        doors_report["gate_minus_up_divergence"] = dict(
            available=True,
            phase0_ceiling=ceil_div,
            oracle_spearman=or_rho,
            oracle_auroc=or_auc,
            prelocked_canonical_polarity=pol_div,
            unsupervised_axes=unsupervised_div,
            top10_tierA_individual=dict(sorted(ind_A.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10]),
            top10_tierB_individual=dict(sorted(ind_B.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10]),
        )
        cD = unsupervised_div["combined_AB"].get("canonical_dual_axis", {})
        print(
            f"    [DOOR:gate_minus_up_divergence] Oracle=(auc={or_auc}, rho={or_rho}) | "
            f"DoorAB_Canon=(auc={cD.get('auroc_signed')}, rho={cD.get('spearman_signed')})",
            flush=True,
        )

    # =========================================================================
    # 4. ROUTES (Shared Dual-Route Switches: `all`, `early`, `late`, Voronoi & Axis!)
    # =========================================================================
    routes_report: Dict[str, Any] = {}
    route_autopsy: Dict[str, Any] = {}
    ceil_routes = ceilings.get("routes", {})
    if ceil_routes.get("available") and routes_raw.get("half_b") and "routes" in disc["axes"]:
        print("  === [4/4] ROUTES (Shared Dual-Purpose Switches: Voronoi & Axis vs Half-B) ===", flush=True)
        rb = routes_raw["half_b"]
        ra = routes_raw.get("half_a") or rb
        rcos_t = routes_raw.get("route_cos")
        pol_rt_legacy = -1.0  # legacy canonical_dual_axis is +Path/-Cloud; gap_b is +Enc on R1
        pol_rt_mesh = +1.0    # round2_cloud_mesh is +Cloud/-Path; matches gap_b directly!

        for bname, r_sl in (("all", s_all), ("early", s_early), ("late", s_late)):
            rkey = f"shared_route_pref_{bname}"
            ceil_rb = ceil_routes.get(rkey, {})

            r1ea = ra["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
            r2ea = ra["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
            r1ra = ra["r1_reas"][r_sl].float().reshape(-1).numpy()
            r2ra = ra["r2_reas"][r_sl].float().reshape(-1).numpy()
            r1eb = rb["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
            r2eb = rb["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
            r1rb = rb["r1_reas"][r_sl].float().reshape(-1).numpy()
            r2rb = rb["r2_reas"][r_sl].float().reshape(-1).numpy()

            enc_scale_a = float((r1ea + r2ea).mean()) + 1e-18
            reas_scale_a = float((r1ra + r2ra).mean()) + 1e-18
            enc_scale_b = float((r1eb + r2eb).mean()) + 1e-18
            reas_scale_b = float((r1rb + r2rb).mean()) + 1e-18

            r1ea_n, r2ea_n = r1ea / enc_scale_a, r2ea / enc_scale_a
            r1ra_n, r2ra_n = r1ra / reas_scale_a, r2ra / reas_scale_a
            r1eb_n, r2eb_n = r1eb / enc_scale_b, r2eb / enc_scale_b
            r1rb_n, r2rb_n = r1rb / reas_scale_b, r2rb / reas_scale_b

            enc_tot_avg = 0.5 * ((r1ea_n + r2ea_n) + (r1eb_n + r2eb_n))
            reas_tot_avg = 0.5 * ((r1ra_n + r2ra_n) + (r1rb_n + r2rb_n))
            pref_tot = enc_tot_avg / (enc_tot_avg + reas_tot_avg + 1e-12)
            shared_m = (enc_tot_avg > 0.25) & (reas_tot_avg > 0.25) & (pref_tot > 0.25) & (pref_tot < 0.75)

            both_routes_a = ((r1ea_n + r1ra_n) > 1e-9) & ((r2ea_n + r2ra_n) > 1e-9)
            both_routes_b = ((r1eb_n + r1rb_n) > 1e-9) & ((r2eb_n + r2rb_n) > 1e-9)
            if rcos_t is not None:
                non_deg = rcos_t[r_sl].float().reshape(-1).numpy() < 0.99
            else:
                non_deg = np.ones_like(shared_m, dtype=bool)

            eval_m = shared_m & both_routes_a & both_routes_b & non_deg
            ax_m = shared_m & non_deg

            gap_b = (r1eb_n / (r1eb_n + r1rb_n + 1e-12)) - (r2eb_n / (r2eb_n + r2rb_n + 1e-12))
            ax_gap_b = (rb["route_axis_enc"][r_sl] - rb["route_axis_reas"][r_sl]).float().reshape(-1).numpy()

            def _grade_route_mode(mode_mask: np.ndarray, target_gap: np.ndarray, or_rho: Optional[float], or_auc: Optional[float]) -> Dict[str, Any]:
                if int(mode_mask.sum()) < 10:
                    return dict(available=False, n_eval=int(mode_mask.sum()))
                yb_s = target_gap[mode_mask]
                q_hi = float(np.quantile(yb_s, 0.80))
                q_lo = float(np.quantile(yb_s, 0.20))
                pm_s = (yb_s >= q_hi) & (yb_s > q_lo)
                nm_s = (yb_s <= q_lo) & (yb_s < q_hi)
                vm_s = pm_s | nm_s

                unsupervised_r: Dict[str, Any] = {}
                for grp_r in ("tierA_static_facets", "track4_trails_only", "combined_AB", "round2_cloud_mesh"):
                    ad = disc["axes"]["routes"].get(grp_r, {})
                    unsupervised_r[grp_r] = {}
                    for ax_name, ax_3d in ad.items():
                        diff_2d = (ax_3d[..., 0] - ax_3d[..., 1])[r_sl].numpy().reshape(-1)[mode_mask]
                        if grp_r == "round2_cloud_mesh":
                            lp = pol_rt_mesh
                        elif ax_name == "canonical_dual_axis":
                            lp = pol_rt_legacy
                        else:
                            lp = None
                        unsupervised_r[grp_r][ax_name] = _grade_against_phase0_mask(
                            diff_2d, yb_s, vm_s, pm_s, f"Unsupervised_route_{grp_r}",
                            or_rho, or_auc, locked_polarity=lp,
                        )
                ind_r = {}
                for fname, ftier, f2d in rt_diff_feat_reg:
                    vals_s = f2d[r_sl].reshape(-1)[mode_mask]
                    ind_r[fname] = _grade_against_phase0_mask(vals_s, yb_s, vm_s, pm_s, ftier, or_rho, or_auc)
                return dict(
                    available=True,
                    n_eval=int(mode_mask.sum()),
                    oracle_spearman=or_rho,
                    oracle_auroc=or_auc,
                    unsupervised_axes=unsupervised_r,
                    individual_route_diffs=dict(sorted(ind_r.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))),
                )

            vor_res = _grade_route_mode(
                eval_m, gap_b,
                ceil_rb.get("voronoi_pref_gap_spearman_ab"),
                ceil_rb.get("voronoi_pref_gap_auroc_a_to_b"),
            )
            ax_res = _grade_route_mode(
                ax_m, ax_gap_b,
                ceil_rb.get("axis_proj_gap_spearman_ab"),
                ceil_rb.get("axis_proj_gap_auroc_a_to_b"),
            )
            routes_report[rkey] = dict(
                phase0_ceiling=ceil_rb,
                voronoi_pref_gap=vor_res,
                axis_proj_gap=ax_res,
            )

            cv = vor_res.get("unsupervised_axes", {}).get("round2_cloud_mesh", {}).get("cloud_mesh_axis", {})
            ca = ax_res.get("unsupervised_axes", {}).get("round2_cloud_mesh", {}).get("cloud_mesh_axis", {})
            print(
                f"    [ROUTE:{bname:5s}] Voronoi Oracle=(auc={ceil_rb.get('voronoi_pref_gap_auroc_a_to_b')}, rho={ceil_rb.get('voronoi_pref_gap_spearman_ab')}) "
                f"R2Mesh=(auc={cv.get('auroc_signed')}, rho={cv.get('spearman_signed')}) | "
                f"Axis Oracle=(auc={ceil_rb.get('axis_proj_gap_auroc_a_to_b')}, rho={ceil_rb.get('axis_proj_gap_spearman_ab')}) "
                f"R2Mesh=(auc={ca.get('auroc_signed')}, rho={ca.get('spearman_signed')})",
                flush=True,
            )

            # Worst-20 shared dual-route switch autopsy (on `all` and `late`)
            if bname in ("all", "late") and int(eval_m.sum()) >= 10 and "route1_minus_route2_cloud_mesh" in disc["axes"]["routes"]:
                r_off = r_sl.start or 0
                eval_idx = np.flatnonzero(eval_m)
                yb_s = gap_b[eval_idx]
                pw_s = disc["axes"]["routes"]["route1_minus_route2_cloud_mesh"][r_sl].numpy().reshape(-1)[eval_idx]
                r_pw = mc.average_ranks(pw_s) / float(eval_idx.size)
                r_gt = mc.average_ranks(yb_s) / float(eval_idx.size)
                err = np.abs(r_pw - r_gt)
                worst = np.argsort(-err)[:20]
                rows = []
                for wi in worst:
                    loc = int(wi)
                    flat_i = int(eval_idx[loc])
                    dr, m = divmod(flat_i, M)
                    r_abs = r_off + dr
                    row = dict(
                        rung=r_abs,
                        neuron_idx=m,
                        ruler_voronoi_gap_b=round(float(yb_s[loc]), 4),
                        ruler_axis_gap_b=round(float(ax_gap_b[flat_i]), 4),
                        pw_r1_minus_r2_cloud_mesh=round(float(pw_s[loc]), 4),
                        rank_gap=round(float(err[loc]), 3),
                    )
                    if disc["routes_tierAB"] is not None:
                        for base_name in ("gate_vs_up_align", "delta_ug_proj", "embed_root_align", "exit_align"):
                            k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
                            if k1 in disc["routes_tierAB"] and k2 in disc["routes_tierAB"]:
                                row[f"r1_minus_r2_{base_name}"] = round(
                                    float(disc["routes_tierAB"][k1][r_abs, m].item() - disc["routes_tierAB"][k2][r_abs, m].item()),
                                    4,
                                )
                    if disc["sw_track4"] is not None:
                        for base_name in ("tok_eff_count", "tok_r2", "tok_pinning_rarity", "ooc_assoc_share", "direct_assoc_minus_copy"):
                            k1, k2 = f"route1_{base_name}", f"route2_{base_name}"
                            if k1 in disc["sw_track4"] and k2 in disc["sw_track4"]:
                                row[f"r1_minus_r2_{base_name}"] = round(
                                    float(disc["sw_track4"][k1][r_abs, m].item() - disc["sw_track4"][k2][r_abs, m].item()),
                                    4,
                                )
                    rows.append(row)
                route_autopsy[rkey] = rows

    return dict(
        ruler_pt_path=ruler_pt_path,
        strictly_readonly_zero_fitting=True,
        early_end=early_end,
        phase0_ceilings=ceilings,
        heads=heads_report,
        switches=switches_report,
        doors=doors_report,
        routes=routes_report,
        worst_failure_autopsy=dict(
            heads_top15=head_autopsy,
            switches_top20=switch_autopsy,
            routes_top20=route_autopsy,
        ),
    )


# =============================================================================
# 4. Fast CPU Phase 0 -> Phase 1 Schema Integration Test (`--test_ruler_schema`)
# =============================================================================
def run_ruler_schema_integration_test() -> Dict[str, Any]:
    """Build a synthetic `ruler_targets.pt` using `mesh_grading_ruler.py`'s EXACT builders
    and assert 100% parity: `>= 9` heads, `>= 6` switches, `>= 9` doors, `>= 3` routes, ZERO `None` ceilings!
    """
    import mesh_grading_ruler as mgr

    t0 = time.perf_counter()
    n_rungs, M, d, n_heads = 8, 128, 32, 32
    early_end = int(round(0.625 * n_rungs))

    gen_s = torch.Generator().manual_seed(7)
    H_pa = torch.randn((48, d), generator=gen_s)
    Wg = 0.25 * torch.randn((M, d), generator=gen_s)
    Wu = 0.25 * torch.randn((M, d), generator=gen_s)
    Wd = 0.25 * torch.randn((d, M), generator=gen_s)
    post_nw = 0.05 * torch.randn(d, generator=gen_s)
    r1 = torch.randn((M, d), generator=gen_s)
    r2 = torch.randn((M, d), generator=gen_s)

    index_groups = {
        "half_a": dict(
            real_ent=[0, 2, 4, 6], non_ent=[1, 3, 5, 7],
            real_fin=[8, 10, 12, 14], non_fin=[9, 11, 13, 15],
            builtin_reas=dict(logic=[16, 18], math=[20, 22], code=[24, 26]),
            pub_reas=dict(gsm8k=[28, 30]),
            open_twins=dict(open_novel=[32, 34]),
            pub_open=dict(squad_v2=[36, 40]),
            everyday=[38, 42],
            trivia_pub=[16, 20, 44],
        ),
        "half_b": dict(
            real_ent=[0, 2, 4, 6], non_ent=[1, 3, 5, 7],
            real_fin=[8, 10, 12, 14], non_fin=[9, 11, 13, 15],
            builtin_reas=dict(logic=[17, 19], math=[21, 23], code=[25, 27]),
            pub_reas=dict(gsm8k=[29, 31]),
            open_twins=dict(open_novel=[33, 35]),
            pub_open=dict(squad_v2=[37, 41]),
            everyday=[39, 43],
            trivia_pub=[17, 21, 45],
        ),
        "holdout_only": dict(
            real_ent=[0, 2], non_ent=[1, 3],
            real_fin=[8, 10], non_fin=[9, 11],
            open_twins=dict(open_novel=[32, 34]),
        ),
    }

    res1 = mgr.compute_rung_switch_door_route_targets(
        H_pa, index_groups, post_nw, 1e-6, Wg, Wu, Wd, torch.device("cpu"), routes_dict=dict(r1=r1, r2=r2)
    )
    switches_all = {
        sp: {k: torch.stack([res1["switches"][sp][k]] * n_rungs, dim=0) for k in res1["switches"][sp]}
        for sp in res1["switches"]
    }
    doors_all = {
        sp: {k: torch.stack([res1["doors"][sp][k]] * n_rungs, dim=0) for k in res1["doors"][sp]}
        for sp in res1["doors"]
    }
    routes_all: Dict[str, Any] = {
        sp: {k: torch.stack([res1["routes"][sp][k]] * n_rungs, dim=0) for k in res1["routes"][sp]}
        for sp in res1["routes"]
    }
    routes_all["route_cos"] = torch.stack([res1["route_cos"]] * n_rungs, dim=0)

    h_idx = torch.arange(n_heads, dtype=torch.float32)
    syn_head_base = dict(
        push_closed_enc=torch.sin(0.7 * h_idx),
        push_open_copy=torch.cos(0.7 * h_idx),
        push_cf_override=torch.cos(0.7 * h_idx) * 0.9,
        push_cf_mem_leak=torch.sin(0.7 * h_idx) * 0.8,
        push_strong_reas=torch.sin(1.3 * h_idx),
        push_everyday=torch.cos(1.1 * h_idx) * 0.3,
        enc_specific=torch.sin(0.7 * h_idx) - torch.clamp(torch.cos(0.7 * h_idx), min=0.0),
        open_specific=torch.cos(0.7 * h_idx) - torch.clamp(torch.sin(0.7 * h_idx), min=0.0),
        reas_specific=torch.sin(1.3 * h_idx) - torch.clamp(torch.sin(0.7 * h_idx), min=0.0),
        bm_entity=torch.sigmoid(torch.sin(0.5 * h_idx)),
        bm_relation=torch.sigmoid(torch.cos(0.5 * h_idx)),
        bm_ctx_ans=torch.sigmoid(torch.cos(0.7 * h_idx)),
        bm_punct=torch.sigmoid(-torch.sin(0.7 * h_idx)),
        bm_self=torch.sigmoid(-torch.cos(0.9 * h_idx)),
        copy_slide_cos_open=torch.cos(0.7 * h_idx) * 0.5,
        copy_slide_cos_closed=torch.sin(0.7 * h_idx) * 0.5,
        out_parallelism_closed=torch.full((n_heads,), 0.2),
        out_parallelism_reas=torch.full((n_heads,), 0.1),
        live_norm_closed=torch.ones(n_heads),
        live_norm_reas=torch.ones(n_heads),
        live_norm_open=torch.ones(n_heads),
    )
    heads_all = {sp: {k: v.clone() for k, v in syn_head_base.items()} for sp in ("half_a", "half_b", "full", "discovery_only", "holdout_only")}

    ceilings, head_masks = mgr.compute_all_ceilings_and_census(
        heads_all, switches_all, doors_all, routes_all, n_rungs=n_rungs, early_end=early_end
    )

    # Synthetic Round-2 pure-weight features bundle (including all new Round-2 head, switch & route invariants!)
    gen = torch.Generator().manual_seed(0)
    hA = {k: torch.randn(n_heads, generator=gen) for k in list(HEAD_TIERA_CANONICAL_SIGNS) + ["alpha_0", "conv_lag0_frac", "o_gate_dn_align"]}
    hBt = {k: torch.randn(n_heads, generator=gen) for k in ("head_dag_rung", "trail_gate_vs_msg_write", "trail_veto_share")}
    hBtr = {
        k: torch.randn(n_heads, generator=gen)
        for k in list(HEAD_TIERB_CANONICAL_SIGNS) + [
            "trail_literal_copy_push", "trail_assoc_lookup_push", "trail_assoc_minus_copy_push",
            "trail_src_copy_direct_push", "trail_src_tok_rarity", "trail_cur_tok_rarity", "trail_exit_hfinal_cos",
        ]
        if k != "trail_gate_vs_msg_write"
    }
    swA = {k: torch.randn((n_rungs, M), generator=gen) for k in SWITCH_TIERA_CANONICAL_SIGNS}
    swA["w_gate_up_abs_cos"] = torch.rand((n_rungs, M), generator=gen)
    swBt = {
        k: torch.randn((n_rungs, M), generator=gen)
        for k in list(SWITCH_TIERB_TREE_CANONICAL_SIGNS) + [
            "veto_in_strength", "cone_cohesion", "route_cos", "multihop_root_reach_2hop", "switch_share",
            "up_enc_memory_head_flow", "dn_enc_memory_head_flow", "dn_entity_bm_head_flow",
            "up_open_copy_head_flow", "dn_open_copy_head_flow", "dn_control_bus_head_flow",
        ]
    }
    swT4 = {
        k: torch.rand((n_rungs, M), generator=gen)
        for k in list(SWITCH_TRACK4_TRAILS_CANONICAL_SIGNS) + [
            "tok_rarity_weighted", "tok_pinning_rarity", "next_tok_rarity_weighted",
            "ooc_assoc_energy_share", "direct_assoc_logit_push", "direct_assoc_rare_push",
            "direct_copy_logit_push", "direct_assoc_minus_copy",
            "route_max_tok_r2", "route_min_tok_r2", "route_gap_tok_r2",
            "route_min_tok_eff", "route_eff_ratio", "route_max_pinning_rarity",
        ]
    }
    for base_n in ("tok_eff_count", "tok_r2", "tok_rarity", "tok_pinning_rarity", "ooc_assoc_share", "direct_assoc_push", "direct_copy_push", "direct_assoc_minus_copy"):
        swT4[f"route1_{base_n}"] = torch.randn((n_rungs, M), generator=gen)
        swT4[f"route2_{base_n}"] = torch.randn((n_rungs, M), generator=gen)
    rtAB = {}
    for base_n in ("gate_align", "up_align", "gate_vs_up_align", "gate_vs_up_ratio", "delta_ug_proj", "embed_root_align", "exit_align"):
        rtAB[f"route1_{base_n}"] = torch.randn((n_rungs, M), generator=gen)
        rtAB[f"route2_{base_n}"] = torch.randn((n_rungs, M), generator=gen)
    rtAB["route1_head_family_in"] = torch.rand((2, n_rungs, M), generator=gen)
    rtAB["route2_head_family_in"] = torch.rand((2, n_rungs, M), generator=gen)

    axes = build_locked_unsupervised_geometry(hA, hBt, hBtr, swA, swBt, swT4, rtAB, n_rungs, M)
    disc = dict(
        meta=dict(n_rungs=n_rungs, intermediate_size=M, n_heads=n_heads),
        heads_tierA=hA, heads_tierB_tree=hBt, heads_tierB_trails=hBtr,
        head_meta=[dict(global_idx=i, id=f"L{i//4:02d}_DNh{i%4:02d}", rung=i // 4, kind="deltanet", head=i % 4, skel_cluster_id=0) for i in range(n_heads)],
        sw_tierA=swA, sw_tierB_tree=swBt, sw_track4=swT4, routes_tierAB=rtAB, axes=axes,
    )

    with tempfile.TemporaryDirectory(prefix="mesh_schema_test_") as td:
        rp = os.path.join(td, "ruler_targets.pt")
        mgr.atomic_torch_save(
            dict(
                meta=dict(n_rungs=n_rungs, early_end=early_end, M=M, n_heads=n_heads, routes_available=True),
                heads=heads_all,
                head_masks=head_masks,
                switches=switches_all,
                doors=doors_all,
                routes=routes_all,
                ceilings=ceilings,
            ),
            rp,
            max_mb=80.0,
        )
        rep = run_readonly_ruler_grading(disc, rp)

    n_heads_g = len(rep["heads"])
    n_sw_g = sum(1 for v in rep["switches"].values() if v.get("available"))
    n_doors_g = sum(1 for v in rep["doors"].values() if v.get("available"))
    n_routes_g = len(rep["routes"])

    assert rep["early_end"] == early_end
    assert n_heads_g >= 9
    assert n_sw_g >= 6
    assert n_doors_g >= 9
    assert n_routes_g >= 3

    none_ceilings: List[str] = []
    for tk, v in rep["heads"].items():
        if v.get("oracle_auroc") is None or v.get("oracle_spearman") is None:
            none_ceilings.append(f"heads/{tk}")
    for tk, v in rep["switches"].items():
        if v.get("available") and (v.get("oracle_auroc") is None or v.get("oracle_spearman") is None):
            none_ceilings.append(f"switches/{tk}")
    for tk, v in rep["doors"].items():
        if v.get("available") and (v.get("oracle_auroc") is None or v.get("oracle_spearman") is None):
            none_ceilings.append(f"doors/{tk}")
    for tk, v in rep["routes"].items():
        for mkey in ("voronoi_pref_gap", "axis_proj_gap"):
            mv = v.get(mkey, {})
            assert mv.get("available") is True, f"Route mode {tk}/{mkey} unavailable!"
            if mv.get("oracle_auroc") is None or mv.get("oracle_spearman") is None:
                none_ceilings.append(f"routes/{tk}/{mkey}")

    assert len(none_ceilings) == 0, f"Found None ceilings: {none_ceilings}"
    assert len(rep["worst_failure_autopsy"]["heads_top15"]) >= 6
    assert len(rep["worst_failure_autopsy"]["switches_top20"]) >= 3
    assert len(rep["worst_failure_autopsy"]["routes_top20"]) >= 2

    summary = dict(
        status="PASS",
        elapsed_sec=round(time.perf_counter() - t0, 2),
        early_end=rep["early_end"],
        heads_graded=n_heads_g,
        switches_graded=n_sw_g,
        doors_graded=n_doors_g,
        routes_graded=n_routes_g,
        none_ceilings=len(none_ceilings),
        head_mesh_coords=sorted(axes["heads"]["mesh_coords"].keys()),
        switch_mesh_coords=sorted(axes["switches_mesh_wb"].keys()),
        autopsy_head_tasks=sorted(rep["worst_failure_autopsy"]["heads_top15"].keys()),
        autopsy_switch_tasks=sorted(rep["worst_failure_autopsy"]["switches_top20"].keys()),
        autopsy_route_tasks=sorted(rep["worst_failure_autopsy"]["routes_top20"].keys()),
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# =============================================================================
# 5. Main CLI Entrypoint
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Round-2 100% Pure-Weight 4-Track Mesh Geometry Discovery Engine")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--tree_dir", type=str, default="/tmp/gpu_scratch/whole_tree_qwen35_2b/natural_trails_union")
    ap.add_argument("--skeleton_json", type=str, default="research/reasoning_geometry/whole_tree/out/head_static_skeleton.json")
    ap.add_argument("--skeleton_k", type=int, default=6, help="Unsupervised head skeleton resolution k (6=branch resolution per [AUD-14], 0=auto k*)")
    ap.add_argument("--trails_pt", type=str, default="", help="Optional explicit path to natural_trail_ids.pt")
    ap.add_argument("--out_feat_dir", type=str, default="/tmp/gpu_scratch/mesh_map_qwen35_2b/pure_weight_features_r2")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/mesh_map/out/discover_mesh_round2.json")
    ap.add_argument("--ruler_pt", type=str, default="", help="Optional strictly read-only Phase 0 ruler_targets.pt")
    ap.add_argument("--bs_seq", type=int, default=16)
    ap.add_argument("--bs_mlp", type=int, default=4096)
    ap.add_argument("--m_chunk", type=int, default=2048)
    ap.add_argument("--skip_trails", action="store_true", help="Skip Track 1B/4 streaming trails pass")
    ap.add_argument("--reuse_features", action="store_true", help="Reload saved pure-weight feature shards from --out_feat_dir")
    ap.add_argument("--test_ruler_schema", action="store_true", help="Run fast CPU Phase 0 -> Phase 1 ruler_targets.pt schema integration test")
    args = ap.parse_args()

    if args.test_ruler_schema:
        run_ruler_schema_integration_test()
        return

    t0 = time.perf_counter()
    disc = run_pure_weight_discovery(args)

    report: Dict[str, Any] = dict(
        meta=disc["meta"],
        feature_inventory=dict(
            heads_tierA=sorted(disc["heads_tierA"].keys()),
            heads_tierB_tree=sorted(disc["heads_tierB_tree"].keys()),
            heads_tierB_trails=sorted(disc["heads_tierB_trails"].keys()) if disc["heads_tierB_trails"] else [],
            switches_tierA=sorted(disc["sw_tierA"].keys()),
            switches_tierB_tree=sorted(disc["sw_tierB_tree"].keys()),
            switches_track4_trails=sorted(disc["sw_track4"].keys()) if disc["sw_track4"] else [],
            routes_tierAB=sorted(disc["routes_tierAB"].keys()) if disc["routes_tierAB"] else [],
        ),
        readonly_ruler_grading=None,
    )

    if args.ruler_pt and os.path.isfile(args.ruler_pt):
        report["readonly_ruler_grading"] = run_readonly_ruler_grading(disc, args.ruler_pt)
    elif args.ruler_pt:
        print(f"[WARN] --ruler_pt not found ({args.ruler_pt}); saved pure-weight features without grading.", flush=True)

    report["elapsed_total_sec"] = round(time.perf_counter() - t0, 2)
    json_mb = mc.atomic_json_save(report, args.out_json)
    print(f"[DONE] Saved Round-2 Mesh Geometry Discovery report -> {args.out_json} ({json_mb:.2f} MiB) in {report['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
