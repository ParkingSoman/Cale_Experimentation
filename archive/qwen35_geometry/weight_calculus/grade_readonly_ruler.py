#!/usr/bin/env python3
"""Strictly READ-ONLY Out-of-Sample Grading Ruler for Pure-Weight Geometry Calculus.

EXEMPT FROM `cage_guard.py` BECAUSE THIS SCRIPT IS STRICTLY READ-ONLY REPORTING:
  - NEVER writes or updates any model weight, geometry formula, sign, or threshold.
  - Evaluates LOCKED pure-weight artifacts against the frozen Phase-0 real-text
    Half-B grading ruler (`ruler_targets.pt`) and historical Tree Map baselines
    (`verify_5gate_comparison.json`, `verify_mesh_5gate.json`).
  - 100% verbatim schema & math parity with:
      * `research/reasoning_geometry/mesh_map/mesh_grading_ruler.py`
      * `research/reasoning_geometry/mesh_map/discover_mesh_geometry.py` (`run_readonly_ruler_grading`)
      * `research/reasoning_geometry/mesh_map/verify_mesh_map.py` (Gates M2 & M3)
      * `research/reasoning_geometry/whole_tree/verify_whole_tree.py` (Gate 4 pairs & Gate 5 L22 repair)
  - ZERO `scipy`/`sklearn` dependencies (pure PyTorch + NumPy + stdlib).
  - Supports partial/staged grading (`--heads_pt`, `--switches_pt`, `--routes_dir`,
    `--tree_dir`) so Stages 1, 2, 3, and 4 can each be graded immediately.

Usage examples:
  # Stage 2 (Heads only):
  python grade_readonly_ruler.py --heads_pt out/bookmark_heads_v1.pt --out_json out/grade_heads_v1.json

  # Stage 3-4 (All tracks):
  python grade_readonly_ruler.py \\
    --heads_pt out/bookmark_heads_v1.pt \\
    --switches_pt out/weight_switches_v1.pt \\
    --routes_dir out/weight_routes_v1.pt \\
    --tree_dir /tmp/gpu_scratch/weight_calculus_qwen35_2b/tree_v1 \\
    --out_json out/grade_full_v1.json

  # Built-in CPU integration test:
  python grade_readonly_ruler.py --self_test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
RG_DIR = SCRIPT_DIR.parent
DEFAULT_LOCAL_RULER = SCRIPT_DIR / "out" / "readonly_ruler" / "ruler_targets.pt"
DEFAULT_CLUSTER_RULER = Path("/tmp/gpu_scratch/mesh_map_qwen35_2b/ruler_targets.pt")
DEFAULT_VERIFY_MESH_JSON = RG_DIR / "mesh_map" / "out" / "verify_mesh_5gate.json"
DEFAULT_VERIFY_TREE_JSON = RG_DIR / "whole_tree" / "out" / "verify_5gate_comparison.json"


# =============================================================================
# 1. Verified Reference Baselines (Direct from Raw Local JSONs; Cluster-Safe)
#    Sources:
#      - research/reasoning_geometry/mesh_map/out/verify_mesh_5gate.json
#      - research/reasoning_geometry/whole_tree/out/verify_5gate_comparison.json
# =============================================================================
VERIFIED_HEAD_BASELINES: Dict[str, Dict[str, Optional[float]]] = {
    "enc_vs_open": {"oracle": 0.9877, "flat_static": 0.7133, "natural_trails_65k": 0.9122},
    "enc_vs_reas": {"oracle": 0.8368, "flat_static": 0.8916, "natural_trails_65k": 0.8669},
    "enc_vs_placeholder": {"oracle": 1.0000, "flat_static": 0.9423, "natural_trails_65k": 0.9735},
    "enc_vs_all": {"oracle": 0.7054, "flat_static": 0.7290, "natural_trails_65k": 0.8738},
    "open_vs_all": {"oracle": 0.9802, "flat_static": 0.8513, "natural_trails_65k": 0.8498},
    "placeholder_vs_all": {"oracle": 0.9999, "flat_static": 0.8701, "natural_trails_65k": 0.9593},
    "bm_punct_vs_all": {"oracle": 0.9995, "flat_static": 0.8752, "natural_trails_65k": 0.9619},
    "bm_entity_vs_all": {"oracle": 0.9980, "flat_static": 0.7193, "natural_trails_65k": 0.7233},
    "bm_self_vs_all": {"oracle": 0.9997, "flat_static": 0.8722, "natural_trails_65k": 0.9612},
}

VERIFIED_SWITCH_BASELINES: Dict[str, Dict[str, Optional[float]]] = {
    "early_enc_ent_vs_reas": {"oracle": 0.9998, "flat_static": 0.4913, "natural_trails_65k": 0.8385},
    "late_enc_fin_vs_reas": {"oracle": 0.9988, "flat_static": 0.6601, "natural_trails_65k": 0.8448},
    "all_enc_vs_reas": {"oracle": 0.9992, "flat_static": 0.6553, "natural_trails_65k": 0.8256},
    "all_enc_vs_open": {"oracle": 0.9996, "flat_static": 0.6543, "natural_trails_65k": 0.7955},
    "all_enc_vs_everyday": {"oracle": 0.9967, "flat_static": 0.6506, "natural_trails_65k": 0.7789},
    "pub_trivia_vs_pub_reas": {"oracle": 0.9978, "flat_static": 0.4614, "natural_trails_65k": 0.4552},
}

VERIFIED_DOOR_BASELINES: Dict[str, Dict[str, Optional[float]]] = {
    "gate_all_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.4920, "natural_trails_65k": 0.5868},
    "up_all_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.7044, "natural_trails_65k": 0.8227},
    "gate_all_enc_vs_open": {"oracle": 1.0000, "flat_static": 0.5612, "natural_trails_65k": 0.6967},
    "up_all_enc_vs_open": {"oracle": 1.0000, "flat_static": 0.7083, "natural_trails_65k": 0.8146},
    "gate_early_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.5480, "natural_trails_65k": 0.7837},
    "up_early_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.5663, "natural_trails_65k": 0.7297},
    "gate_late_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.5001, "natural_trails_65k": 0.4951},
    "up_late_enc_vs_reas": {"oracle": 1.0000, "flat_static": 0.6941, "natural_trails_65k": 0.7870},
    "gate_minus_up_divergence": {"oracle": 1.0000, "flat_static": 0.7204, "natural_trails_65k": 0.5971},
}

VERIFIED_ROUTE_BASELINES: Dict[str, Dict[str, Optional[float]]] = {
    "shared_route_pref_all/voronoi": {"oracle": 1.0000, "flat_static": 0.5158, "natural_trails_65k": 0.9810},
    "shared_route_pref_all/axis": {"oracle": 1.0000, "flat_static": 0.5349, "natural_trails_65k": 0.9802},
    "shared_route_pref_early/voronoi": {"oracle": 1.0000, "flat_static": 0.3488, "natural_trails_65k": 0.9984},
    "shared_route_pref_early/axis": {"oracle": 1.0000, "flat_static": 0.3661, "natural_trails_65k": 0.9983},
    "shared_route_pref_late/voronoi": {"oracle": 0.9999, "flat_static": 0.5112, "natural_trails_65k": 0.9662},
    "shared_route_pref_late/axis": {"oracle": 1.0000, "flat_static": 0.5539, "natural_trails_65k": 0.9689},
}

VERIFIED_TREE_BASELINES: Dict[str, Dict[str, Any]] = {
    "real_ceiling_halfA_vs_halfB": {
        "pair_corr": {"rung_02": 0.82733, "rung_08": 0.87985, "rung_15": 0.93798, "rung_19": 0.94364, "rung_22": 0.96968},
        "l22_zero_cut_r2": 0.32513,
        "l22_repaired_r2_1e4": 0.62383,
        "l22_best_ridge_r2": 0.74698,
        "l22_best_ridge_dmg_repaired": 0.62508,
        "l22_pct_of_best_ridge_oracle_r2": 100.0,
    },
    "old_pw_tree": {
        "pair_corr": {"rung_02": 0.13585, "rung_08": 0.17395, "rung_15": 0.28261, "rung_19": 0.34304, "rung_22": 0.38100},
        "l22_repaired_r2_1e4": 0.36150,
        "l22_best_ridge_r2": 0.38733,
        "l22_best_ridge_dmg_repaired": 0.09217,
        "l22_pct_of_best_ridge_oracle_r2": 51.85,
    },
    "old_buggy_zero_rollout_32k": {
        "pair_corr": {"rung_02": 0.06200, "rung_08": 0.04965, "rung_15": 0.14083, "rung_19": 0.21348, "rung_22": 0.28310},
        "l22_repaired_r2_1e4": 0.07949,
        "l22_best_ridge_r2": 0.20298,
        "l22_best_ridge_dmg_repaired": -0.18100,
        "l22_pct_of_best_ridge_oracle_r2": 27.17,
    },
    "natural_trails_65k": {
        "pair_corr": {"rung_02": 0.41436, "rung_08": 0.51867, "rung_15": 0.64632, "rung_19": 0.60492, "rung_22": 0.71923},
        "l22_repaired_r2_1e4": 0.68797,
        "l22_best_ridge_r2": 0.69369,
        "l22_best_ridge_dmg_repaired": 0.54612,
        "l22_pct_of_best_ridge_oracle_r2": 92.87,
    },
}


# =============================================================================
# 2. Pre-Locked Coordinate Lookup Contract (ZERO Fitting, ZERO Sign-Flipping!)
# =============================================================================
HEAD_TASK_COORD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "enc_vs_open": ("enc_vs_open_score", "head_enc_minus_open_axis", "enc_minus_open"),
    "enc_vs_reas": ("enc_vs_reas_score", "head_enc_minus_reas_axis", "enc_minus_reas"),
    "enc_vs_placeholder": ("enc_vs_placeholder_score", "head_enc_minus_placeholder_axis", "enc_minus_placeholder"),
    "enc_vs_all": ("cloud_memory_score", "head_enc_memory_axis", "cloud_memory"),
    "open_vs_all": ("open_copy_score", "head_open_copy_axis", "open_copy"),
    "placeholder_vs_all": ("placeholder_score", "head_placeholder_axis", "placeholder"),
    "bm_punct_vs_all": ("punct_bookmark_score", "head_punct_bookmark_axis", "punct_bookmark", "placeholder_score", "head_placeholder_axis"),
    "bm_entity_vs_all": ("entity_bookmark_score", "head_entity_bookmark_axis", "entity_bookmark"),
    "bm_self_vs_all": ("self_anchor_score", "head_self_anchor_axis", "self_anchor", "placeholder_score", "head_placeholder_axis"),
}

SWITCH_TASK_COORD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "early_enc_ent_vs_reas": ("act1_entity_cloud_score", "act1_vs_reas_axis", "act1_entity_cloud_axis", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "late_enc_fin_vs_reas": ("act2_assoc_exit_cloud_score", "act2_vs_reas_axis", "act2_assoc_exit_cloud_axis", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "all_enc_vs_reas": ("cloud_vs_reas_score", "cloud_vs_reas_axis", "-path_vs_cloud_score", "cloud_unified_score", "unified_cloud_lse"),
    "all_enc_vs_open": ("cloud_vs_open_score", "cloud_vs_open_axis", "cloud_unified_score", "cloud_vs_reas_score", "-path_vs_cloud_score"),
    "all_enc_vs_everyday": ("cloud_vs_reas_score", "cloud_vs_reas_axis", "cloud_unified_score", "-path_vs_cloud_score"),
    "pub_trivia_vs_pub_reas": ("cloud_vs_reas_score", "cloud_vs_reas_axis", "-path_vs_cloud_score", "cloud_unified_score"),
}

DOOR_TASK_COORD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "gate_all_enc_vs_reas": ("gate_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "up_all_enc_vs_reas": ("up_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "gate_all_enc_vs_open": ("gate_cloud_score", "cloud_vs_open_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "up_all_enc_vs_open": ("up_cloud_score", "cloud_vs_open_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "gate_early_enc_vs_reas": ("gate_cloud_score", "act1_entity_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "up_early_enc_vs_reas": ("up_cloud_score", "act1_entity_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "gate_late_enc_vs_reas": ("gate_cloud_score", "act2_assoc_exit_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "up_late_enc_vs_reas": ("up_cloud_score", "act2_assoc_exit_cloud_score", "cloud_vs_reas_score", "-path_vs_cloud_score", "cloud_unified_score"),
    "gate_minus_up_divergence": ("door_cloud_vs_path_score", "door_ug_divergence_score", "gate_minus_up_score"),
}

ROUTE_DIFF_COORD_CANDIDATES: Tuple[str, ...] = (
    "r1_minus_r2_cloud_score",
    "route1_minus_route2_cloud_mesh",
    "route1_minus_route2_cloud_score",
    "r1_minus_r2_score",
)


# =============================================================================
# 3. Pure-NumPy Exact Rank & Metric Math (ZERO scipy, 100% Phase-0 Verbatim)
# =============================================================================
def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def average_ranks_np(x: np.ndarray) -> np.ndarray:
    """Exact 1-based average ranks with full tie handling in O(N log N)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_r = 0.5 * (starts + 1 + ends)
    ranks_sorted = np.repeat(avg_r, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with exact average-rank tie handling."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    finite = np.isfinite(s)
    s = s[finite]
    y = y[finite]
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = average_ranks_np(s)
    u = float(ranks[pos].sum()) - 0.5 * n_pos * (n_pos + 1.0)
    return float(u / (float(n_pos) * float(n_neg)))


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation with exact average-rank tie handling."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    finite = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[finite]
    ya = ya[finite]
    if xa.size < 3:
        return float("nan")
    rx = average_ranks_np(xa)
    ry = average_ranks_np(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def _r4(v: Optional[float]) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), 4)


def _pct_excess(val: float, oracle: Optional[float]) -> Optional[float]:
    if oracle is None or not math.isfinite(val) or not math.isfinite(float(oracle)):
        return None
    denom = float(oracle) - 0.5
    if abs(denom) <= 1e-6:
        return None
    return round(100.0 * (val - 0.5) / denom, 1)


def _pct_ratio(val: float, oracle: Optional[float]) -> Optional[float]:
    if oracle is None or not math.isfinite(val) or not math.isfinite(float(oracle)):
        return None
    if abs(float(oracle)) <= 1e-6:
        return None
    return round(100.0 * val / abs(float(oracle)), 1)


def grade_against_phase0_mask(
    score: np.ndarray,
    target_cont: np.ndarray,
    valid_mask: np.ndarray,
    pos_mask: np.ndarray,
    oracle_rho: Optional[float] = None,
    oracle_auc: Optional[float] = None,
    locked_polarity: Optional[float] = +1.0,
    active_mask_for_rho: Optional[np.ndarray] = None,
    oracle_rho_active: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact mirror of `discover_mesh_geometry._grade_against_phase0_mask`."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(target_cont, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
    pm = np.asarray(pos_mask, dtype=bool).reshape(-1)
    s_eval = (float(locked_polarity) * s) if (locked_polarity is not None) else s

    rho = compute_spearman(s_eval, y)
    auc = compute_auroc(s_eval[vm], pm[vm].astype(np.int64)) if int(vm.sum()) >= 2 else float("nan")
    auc_oriented = max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")
    rho_abs = abs(rho) if math.isfinite(rho) else float("nan")

    rec: Dict[str, Any] = {
        "polarity_locked": locked_polarity,
        "auroc_signed": _r4(auc),
        "auroc_oriented": _r4(auc_oriented),
        "spearman_signed": _r4(rho),
        "spearman_abs": _r4(rho_abs),
        "oracle_auroc": _r4(oracle_auc),
        "oracle_spearman": _r4(oracle_rho),
        "n_pos": int(pm[vm].sum()),
        "n_neg": int((~pm[vm]).sum()),
    }
    val_a = auc if (locked_polarity is not None) else auc_oriented
    val_r = rho if (locked_polarity is not None) else rho_abs
    rec["pct_of_oracle_auroc_excess"] = _pct_excess(val_a, oracle_auc)
    rec["pct_of_oracle_spearman"] = _pct_ratio(val_r, oracle_rho)

    if active_mask_for_rho is not None:
        am = np.asarray(active_mask_for_rho, dtype=bool).reshape(-1)
        rho_act = compute_spearman(s_eval[am], y[am]) if int(am.sum()) >= 3 else float("nan")
        rec["spearman_active_signed"] = _r4(rho_act)
        rec["oracle_spearman_active"] = _r4(oracle_rho_active)
        val_ra = rho_act if (locked_polarity is not None) else (abs(rho_act) if math.isfinite(rho_act) else float("nan"))
        rec["pct_of_oracle_spearman_active"] = _pct_ratio(val_ra, oracle_rho_active)
    return rec


def build_phase0_switch_contrast_half_b(
    pos_b_t: torch.Tensor,
    neg_b_t: torch.Tensor,
    r_slice: slice,
    top_frac: float = 0.20,
) -> Dict[str, Any]:
    """Verbatim mirror of `mesh_grading_ruler._eval_switch_contrast_ceiling` on Half B."""
    pb = pos_b_t[r_slice].float().reshape(-1).numpy()
    nb = neg_b_t[r_slice].float().reshape(-1).numpy()
    if pb.size == 0 or float(pb.mean()) <= 1e-18 or float(nb.mean()) <= 1e-18:
        return {"available": False}
    pb_n = pb / (float(pb.mean()) + 1e-18)
    nb_n = nb / (float(nb.mean()) + 1e-18)
    pref_b = pb_n / (pb_n + nb_n + 1e-12)
    tot_b = pb_n + nb_n
    act_b = tot_b > float(np.median(tot_b))
    idx_act = np.flatnonzero(act_b)
    if idx_act.size < 4:
        return {"available": False}
    q_hi = float(np.quantile(pref_b[idx_act], 1.0 - top_frac))
    q_lo = float(np.quantile(pref_b[idx_act], top_frac))
    pos_m = act_b & (pref_b >= q_hi) & (pref_b > q_lo)
    neg_m = act_b & (pref_b <= q_lo) & (pref_b < q_hi)
    valid_m = pos_m | neg_m
    if int(pos_m.sum()) == 0 or int(neg_m.sum()) == 0:
        return {"available": False}
    return {
        "available": True,
        "pref_b": pref_b,
        "act_b": act_b,
        "valid_m": valid_m,
        "pos_m": pos_m,
        "n_pos": int(pos_m.sum()),
        "n_neg": int(neg_m.sum()),
    }


def _door_pref_np(e_pos: torch.Tensor, e_neg: torch.Tensor) -> np.ndarray:
    p = e_pos.float().reshape(-1).numpy()
    n = e_neg.float().reshape(-1).numpy()
    pn = p / (float(p.mean()) + 1e-18)
    nn = n / (float(n.mean()) + 1e-18)
    return pn / (pn + nn + 1e-12)


def _lookup_expr(tensors: Dict[str, torch.Tensor], candidates: Sequence[str]) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    for expr in candidates:
        neg = expr.startswith("-")
        key = expr[1:] if neg else expr
        if key in tensors and isinstance(tensors[key], torch.Tensor):
            t = tensors[key].detach().cpu().float()
            return expr, (-t if neg else t)
    return None, None


def _flatten_tensor_dict(obj: Any, expected_shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
    """Extract all tensors matching `expected_shape` from a flat or 1-level nested dict."""
    out: Dict[str, torch.Tensor] = {}
    if not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        if isinstance(v, torch.Tensor) and tuple(v.shape) == expected_shape and v.dtype != torch.int64:
            out[k] = v.detach().cpu().float()
        elif isinstance(v, dict):
            for sk, sv in v.items():
                if isinstance(sv, torch.Tensor) and tuple(sv.shape) == expected_shape and sv.dtype != torch.int64:
                    if sk not in out:
                        out[sk] = sv.detach().cpu().float()
    return out


# =============================================================================
# 4. Section Graders (Heads, Switches, Doors, Split Routes, Tree Map)
# =============================================================================
def grade_heads(
    heads_pt_path: str,
    ruler: Dict[str, Any],
) -> Dict[str, Any]:
    """Grade all 9 Phase-0 canonical head tasks strictly read-only against Half B."""
    payload = safe_torch_load(heads_pt_path, map_location="cpu")
    meta_r = ruler.get("meta", {})
    H_tot = int(meta_r.get("n_heads", ruler["heads"]["half_b"]["enc_specific"].numel()))
    heads_b = ruler["heads"]["half_b"]
    head_masks_b = ruler["head_masks"]["half_b"]
    ceil_h = ruler["ceilings"]["heads"]

    # Collect pre-locked coordinates + individual features (zero fitting!)
    coord_bucket: Dict[str, torch.Tensor] = {}
    for bkey in ("coords", "head_coords", "mesh_coords", "axes"):
        if isinstance(payload, dict) and isinstance(payload.get(bkey), dict):
            coord_bucket.update(_flatten_tensor_dict(payload[bkey], (H_tot,)))
    for k, v in (payload.items() if isinstance(payload, dict) else []):
        if isinstance(v, torch.Tensor) and tuple(v.shape) == (H_tot,) and v.dtype != torch.int64 and k not in coord_bucket:
            coord_bucket[k] = v.detach().cpu().float()

    feat_bucket: Dict[str, torch.Tensor] = {}
    if isinstance(payload, dict) and isinstance(payload.get("features"), dict):
        feat_bucket.update(_flatten_tensor_dict(payload["features"], (H_tot,)))
    for k, v in _flatten_tensor_dict(payload, (H_tot,)).items():
        if k not in feat_bucket:
            feat_bucket[k] = v

    head_meta = None
    if isinstance(payload, dict) and isinstance(payload.get("head_meta"), list) and len(payload["head_meta"]) == H_tot:
        head_meta = payload["head_meta"]
    elif isinstance(meta_r.get("head_meta"), list) and len(meta_r["head_meta"]) == H_tot:
        head_meta = meta_r["head_meta"]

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

    tasks_out: Dict[str, Any] = {}
    autopsy_out: Dict[str, List[Dict[str, Any]]] = {}

    for tname, y_b_t in head_task_targets_b.items():
        if tname not in head_masks_b or tname not in ceil_h:
            continue
        ch = ceil_h[tname]
        or_auc = ch.get("auroc_a_to_b")
        or_rho = ch.get("spearman_ab")
        vm = head_masks_b[tname]["valid"].bool().numpy()
        ym = head_masks_b[tname]["y"].bool().numpy()
        y_b = y_b_t.float().numpy()

        cname, sc_t = _lookup_expr(coord_bucket, HEAD_TASK_COORD_CANDIDATES[tname])
        primary = (
            grade_against_phase0_mask(sc_t.numpy(), y_b, vm, ym, oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=+1.0)
            if sc_t is not None
            else {"available": False, "missing_candidates": list(HEAD_TASK_COORD_CANDIDATES[tname])}
        )
        if sc_t is not None:
            primary["available"] = True
            primary["coord_used"] = cname

        ind_scores: Dict[str, Dict[str, Any]] = {}
        for fname, fval in sorted(feat_bucket.items()):
            ind_scores[fname] = grade_against_phase0_mask(
                fval.numpy(), y_b, vm, ym, oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=None
            )
        top10_ind = dict(sorted(ind_scores.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10])

        base_ref = VERIFIED_HEAD_BASELINES.get(tname, {})
        tasks_out[tname] = {
            "phase0_ceiling": ch,
            "baselines": base_ref,
            "primary": primary,
            "top10_individual_features": top10_ind,
        }

        # Worst-Failure Autopsy (Top-15 misranked valid heads)
        if sc_t is not None and tname in ("enc_vs_open", "enc_vs_reas", "enc_vs_placeholder", "enc_vs_all", "open_vs_all", "bm_entity_vs_all"):
            sc_np = sc_t.numpy()
            r_pw = average_ranks_np(sc_np) / float(H_tot)
            r_gt = average_ranks_np(y_b) / float(H_tot)
            err = np.abs(r_pw - r_gt)
            valid_idx = np.flatnonzero(vm)
            worst = valid_idx[np.argsort(-err[valid_idx])][:15]
            rows: List[Dict[str, Any]] = []
            for wi in worst:
                i = int(wi)
                hm = head_meta[i] if head_meta is not None else {"global_idx": i, "id": f"h{i}", "rung": -1, "kind": "unknown"}
                row: Dict[str, Any] = {
                    "head_global_idx": i,
                    "id": hm.get("id", f"L{hm.get('rung', -1):02d}_{hm.get('kind', '?')}h{hm.get('local_head', hm.get('head', i))}"),
                    "rung": int(hm.get("rung", -1)),
                    "kind": str(hm.get("kind", "unknown")),
                    "half_b_label_pos": bool(ym[i]),
                    "ruler_val": round(float(y_b[i]), 4),
                    "ruler_pct_rank": round(float(r_gt[i]), 3),
                    "pw_coord": round(float(sc_np[i]), 4),
                    "pw_pct_rank": round(float(r_pw[i]), 3),
                    "rank_gap": round(float(err[i]), 3),
                }
                for fn in list(top10_ind.keys())[:8]:
                    if fn in feat_bucket:
                        row[fn] = round(float(feat_bucket[fn][i].item()), 4)
                rows.append(row)
            autopsy_out[tname] = rows

    return {
        "source_path": str(heads_pt_path),
        "n_heads": H_tot,
        "n_tasks_graded": sum(1 for v in tasks_out.values() if v["primary"].get("available")),
        "tasks": tasks_out,
        "worst_failure_autopsy_top15": autopsy_out,
    }


def grade_switches_and_doors(
    switches_pt_path: str,
    ruler: Dict[str, Any],
) -> Dict[str, Any]:
    """Grade all 6 Whole-Switch tasks + all 9 Door tasks strictly read-only against Half B."""
    payload = safe_torch_load(switches_pt_path, map_location="cpu")
    meta_r = ruler.get("meta", {})
    switches_b = ruler["switches"]["half_b"]
    doors_b = ruler["doors"]["half_b"]
    n_rungs, M = int(switches_b["e_enc_total_diff"].shape[0]), int(switches_b["e_enc_total_diff"].shape[1])
    early_end = int(meta_r.get("early_end", int(round(0.625 * n_rungs))))
    s_early, s_late, s_all = slice(0, early_end), slice(early_end, n_rungs), slice(0, n_rungs)

    coord_bucket: Dict[str, torch.Tensor] = {}
    for bkey in ("coords", "switch_coords", "switches_mesh_wb", "switches_mesh", "doors", "axes"):
        if isinstance(payload, dict) and isinstance(payload.get(bkey), dict):
            coord_bucket.update(_flatten_tensor_dict(payload[bkey], (n_rungs, M)))
    for k, v in (payload.items() if isinstance(payload, dict) else []):
        if isinstance(v, torch.Tensor) and tuple(v.shape) == (n_rungs, M) and v.dtype != torch.int64 and k not in coord_bucket:
            coord_bucket[k] = v.detach().cpu().float()

    feat_bucket: Dict[str, torch.Tensor] = {}
    if isinstance(payload, dict) and isinstance(payload.get("features"), dict):
        feat_bucket.update(_flatten_tensor_dict(payload["features"], (n_rungs, M)))
    for k, v in _flatten_tensor_dict(payload, (n_rungs, M)).items():
        if k not in feat_bucket:
            feat_bucket[k] = v

    # --- 6 Whole-Switch Contrasts ---
    switch_specs: List[Tuple[str, str, str, slice]] = [
        ("early_enc_ent_vs_reas", "e_enc_ent_diff", "e_strong_reas", s_early),
        ("late_enc_fin_vs_reas", "e_enc_fin_diff", "e_strong_reas", s_late),
        ("all_enc_vs_reas", "e_enc_total_diff", "e_strong_reas", s_all),
        ("all_enc_vs_open", "e_enc_total_diff", "e_open_flex", s_all),
        ("all_enc_vs_everyday", "e_enc_total_diff", "e_everyday", s_all),
        ("pub_trivia_vs_pub_reas", "e_trivia_pub", "e_pub_reas", s_all),
    ]
    ceil_sw = ruler["ceilings"].get("switches", {})
    sw_tasks: Dict[str, Any] = {}
    sw_autopsy: Dict[str, List[Dict[str, Any]]] = {}

    for tname, kp, kn, sl in switch_specs:
        cs = ceil_sw.get(tname, {})
        cb = build_phase0_switch_contrast_half_b(switches_b[kp], switches_b[kn], sl)
        if not cb.get("available") or not cs.get("available"):
            sw_tasks[tname] = {"available": False, "phase0_ceiling": cs}
            continue
        or_auc, or_rho, or_rho_act = cs.get("auroc_a_to_b"), cs.get("spearman_ab"), cs.get("spearman_active_ab")
        cname, sc_t = _lookup_expr(coord_bucket, SWITCH_TASK_COORD_CANDIDATES[tname])
        if sc_t is not None:
            primary = grade_against_phase0_mask(
                sc_t[sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=+1.0,
                active_mask_for_rho=cb["act_b"], oracle_rho_active=or_rho_act,
            )
            primary["available"] = True
            primary["coord_used"] = cname
        else:
            primary = {"available": False, "missing_candidates": list(SWITCH_TASK_COORD_CANDIDATES[tname])}

        ind_scores: Dict[str, Dict[str, Any]] = {}
        for fname, fmat in sorted(feat_bucket.items()):
            ind_scores[fname] = grade_against_phase0_mask(
                fmat[sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=None,
                active_mask_for_rho=cb["act_b"], oracle_rho_active=or_rho_act,
            )
        top10_ind = dict(sorted(ind_scores.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10])

        sw_tasks[tname] = {
            "available": True,
            "phase0_ceiling": cs,
            "baselines": VERIFIED_SWITCH_BASELINES.get(tname, {}),
            "primary": primary,
            "top10_individual_features": top10_ind,
        }

        if sc_t is not None and tname in ("early_enc_ent_vs_reas", "late_enc_fin_vs_reas", "all_enc_vs_reas"):
            r_off = sl.start or 0
            s_f = sc_t[sl].numpy().reshape(-1)
            pref_b = cb["pref_b"]
            r_pw = average_ranks_np(s_f) / float(pref_b.size)
            r_gt = average_ranks_np(pref_b) / float(pref_b.size)
            err = np.abs(r_pw - r_gt)
            v_idx = np.flatnonzero(cb["valid_m"])
            worst = v_idx[np.argsort(-err[v_idx])][:20]
            rows = []
            for wi in worst:
                idx_f = int(wi)
                dr, m_idx = divmod(idx_f, M)
                r_abs = r_off + dr
                row: Dict[str, Any] = {
                    "rung": r_abs,
                    "neuron_idx": m_idx,
                    "half_b_label_enc": bool(cb["pos_m"][idx_f]),
                    "ruler_pref_b": round(float(pref_b[idx_f]), 4),
                    "ruler_pct_rank": round(float(r_gt[idx_f]), 3),
                    "pw_coord": round(float(s_f[idx_f]), 4),
                    "pw_pct_rank": round(float(r_pw[idx_f]), 3),
                    "rank_gap": round(float(err[idx_f]), 3),
                }
                for fn in list(top10_ind.keys())[:8]:
                    if fn in feat_bucket:
                        row[fn] = round(float(feat_bucket[fn][r_abs, m_idx].item()), 4)
                rows.append(row)
            sw_autopsy[tname] = rows

    # --- 9 Door Contrasts ---
    door_specs: List[Tuple[str, str, str, slice]] = [
        ("gate_all_enc_vs_reas", "gate_enc_diff", "gate_reas", s_all),
        ("up_all_enc_vs_reas", "up_enc_diff", "up_reas", s_all),
        ("gate_all_enc_vs_open", "gate_enc_diff", "gate_open_flex", s_all),
        ("up_all_enc_vs_open", "up_enc_diff", "up_open_flex", s_all),
        ("gate_early_enc_vs_reas", "gate_enc_diff", "gate_reas", s_early),
        ("up_early_enc_vs_reas", "up_enc_diff", "up_reas", s_early),
        ("gate_late_enc_vs_reas", "gate_enc_diff", "gate_reas", s_late),
        ("up_late_enc_vs_reas", "up_enc_diff", "up_reas", s_late),
    ]
    ceil_dr = ruler["ceilings"].get("doors", {})
    door_tasks: Dict[str, Any] = {}

    for tname, kp, kn, sl in door_specs:
        cd = ceil_dr.get(tname, {})
        cb = build_phase0_switch_contrast_half_b(doors_b[kp], doors_b[kn], sl)
        if not cb.get("available") or not cd.get("available"):
            door_tasks[tname] = {"available": False, "phase0_ceiling": cd}
            continue
        cname, sc_t = _lookup_expr(coord_bucket, DOOR_TASK_COORD_CANDIDATES[tname])
        if sc_t is not None:
            primary = grade_against_phase0_mask(
                sc_t[sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                oracle_rho=cd.get("spearman_ab"), oracle_auc=cd.get("auroc_a_to_b"), locked_polarity=+1.0,
                active_mask_for_rho=cb["act_b"], oracle_rho_active=cd.get("spearman_active_ab"),
            )
            primary["available"] = True
            primary["coord_used"] = cname
        else:
            primary = {"available": False, "missing_candidates": list(DOOR_TASK_COORD_CANDIDATES[tname])}

        door_tasks[tname] = {
            "available": True,
            "phase0_ceiling": cd,
            "baselines": VERIFIED_DOOR_BASELINES.get(tname, {}),
            "primary": primary,
        }

    # 9th Door contrast: gate_minus_up_divergence
    if "gate_minus_up_divergence" in ceil_dr:
        cdiv = ceil_dr["gate_minus_up_divergence"]
        g_div_b = _door_pref_np(doors_b["gate_enc_diff"], doors_b["gate_reas"]) - _door_pref_np(doors_b["up_enc_diff"], doors_b["up_reas"])
        q_hi_d = float(np.quantile(g_div_b, 0.80))
        q_lo_d = float(np.quantile(g_div_b, 0.20))
        pos_d = g_div_b >= q_hi_d
        neg_d = g_div_b <= q_lo_d
        val_d = (pos_d | neg_d) & (q_hi_d > q_lo_d)
        cname, sc_t = _lookup_expr(coord_bucket, DOOR_TASK_COORD_CANDIDATES["gate_minus_up_divergence"])
        if sc_t is not None:
            primary = grade_against_phase0_mask(
                sc_t.numpy().reshape(-1), g_div_b, val_d, pos_d,
                oracle_rho=cdiv.get("spearman_ab"), oracle_auc=cdiv.get("auroc_a_to_b"), locked_polarity=+1.0,
            )
            primary["available"] = True
            primary["coord_used"] = cname
        else:
            primary = {"available": False, "missing_candidates": list(DOOR_TASK_COORD_CANDIDATES["gate_minus_up_divergence"])}

        ind_div = {
            fn: grade_against_phase0_mask(fm.numpy().reshape(-1), g_div_b, val_d, pos_d, oracle_rho=cdiv.get("spearman_ab"), oracle_auc=cdiv.get("auroc_a_to_b"), locked_polarity=None)
            for fn, fm in sorted(feat_bucket.items())
        }
        door_tasks["gate_minus_up_divergence"] = {
            "available": True,
            "phase0_ceiling": cdiv,
            "baselines": VERIFIED_DOOR_BASELINES.get("gate_minus_up_divergence", {}),
            "primary": primary,
            "top10_individual_features": dict(sorted(ind_div.items(), key=lambda kv: -(kv[1]["auroc_oriented"] or 0.0))[:10]),
        }

    return {
        "source_path": str(switches_pt_path),
        "n_rungs": n_rungs,
        "M": M,
        "early_end": early_end,
        "switches": {
            "n_tasks_graded": sum(1 for v in sw_tasks.values() if v.get("primary", {}).get("available")),
            "tasks": sw_tasks,
            "worst_failure_autopsy_top20": sw_autopsy,
        },
        "doors": {
            "n_tasks_graded": sum(1 for v in door_tasks.values() if v.get("primary", {}).get("available")),
            "tasks": door_tasks,
        },
    }


def _load_routes_bundle(routes_path: str, n_rungs: int, M: int) -> Dict[str, Any]:
    """Load route scores `(n_rungs, M)` and optional pure-weight facets `(n_rungs, M, d)` from file or dir."""
    rp = Path(routes_path)
    out_2d: Dict[str, torch.Tensor] = {}
    facets_r1: Optional[torch.Tensor] = None
    facets_r2: Optional[torch.Tensor] = None

    if rp.is_file():
        payload = safe_torch_load(str(rp), map_location="cpu")
        if isinstance(payload, dict):
            out_2d.update(_flatten_tensor_dict(payload, (n_rungs, M)))
            if "r1_cloud_score" in out_2d and "r2_cloud_score" in out_2d and "r1_minus_r2_cloud_score" not in out_2d:
                out_2d["r1_minus_r2_cloud_score"] = out_2d["r1_cloud_score"] - out_2d["r2_cloud_score"]
            for k1, k2 in (("h_route1", "h_route2"), ("route1_facets", "route2_facets"), ("r1", "r2")):
                if k1 in payload and k2 in payload and isinstance(payload[k1], torch.Tensor) and payload[k1].ndim == 3:
                    facets_r1 = payload[k1].detach().cpu().float()
                    facets_r2 = payload[k2].detach().cpu().float()
                    break
    elif rp.is_dir():
        # Check single combined file first, else stack per-rung shards `routes_00.pt`..`routes_{R-1}.pt`
        for cand in ("routes_pure_weight.pt", "weight_routes.pt", "mesh_routes.pt"):
            if (rp / cand).is_file():
                return _load_routes_bundle(str(rp / cand), n_rungs, M)
        per_rung_keys: Dict[str, List[torch.Tensor]] = {}
        r1_list: List[torch.Tensor] = []
        r2_list: List[torch.Tensor] = []
        for r in range(n_rungs):
            shard = None
            for pat in (f"routes_{r:02d}.pt", f"mesh_rung_{r:02d}.pt", f"rung_{r:02d}.pt"):
                if (rp / pat).is_file():
                    shard = safe_torch_load(str(rp / pat), map_location="cpu")
                    break
            if not isinstance(shard, dict):
                continue
            flat_1d = _flatten_tensor_dict(shard, (M,))
            for k, v in flat_1d.items():
                per_rung_keys.setdefault(k, []).append(v)
            for k1, k2 in (("h_route1", "h_route2"), ("route1_facets", "route2_facets"), ("r1", "r2")):
                if k1 in shard and k2 in shard and isinstance(shard[k1], torch.Tensor) and shard[k1].ndim == 2:
                    r1_list.append(shard[k1].detach().cpu().float())
                    r2_list.append(shard[k2].detach().cpu().float())
                    break
        for k, lst in per_rung_keys.items():
            if len(lst) == n_rungs:
                out_2d[k] = torch.stack(lst, dim=0)
        if "r1_cloud_score" in out_2d and "r2_cloud_score" in out_2d and "r1_minus_r2_cloud_score" not in out_2d:
            out_2d["r1_minus_r2_cloud_score"] = out_2d["r1_cloud_score"] - out_2d["r2_cloud_score"]
        if len(r1_list) == n_rungs and len(r2_list) == n_rungs:
            facets_r1 = torch.stack(r1_list, dim=0)
            facets_r2 = torch.stack(r2_list, dim=0)

    return {"scores_2d": out_2d, "facets_r1": facets_r1, "facets_r2": facets_r2}


def _extract_route_facet_pair(rd: Dict[str, Any]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Read `(r1, r2)` route facet vectors across Phase-0 `routes_XX.pt` and pure-weight route shards."""
    for k1, k2 in (
        ("r1", "r2"),
        ("h_facet_route1_fp16", "h_facet_route2_fp16"),
        ("h_facet_route1", "h_facet_route2"),
        ("h_route1", "h_route2"),
        ("route1_facets", "route2_facets"),
    ):
        if k1 in rd and k2 in rd and isinstance(rd[k1], torch.Tensor) and isinstance(rd[k2], torch.Tensor):
            return rd[k1].detach().cpu().float(), rd[k2].detach().cpu().float()
    return None, None


def _compute_readonly_facet_sign_alignment(
    facets_r1: torch.Tensor,
    facets_r2: torch.Tensor,
    ref_routes_dir: str,
) -> Optional[Dict[str, Any]]:
    """Strictly read-only sign alignment between pure-weight `(h_route1, h_route2)` and
    Phase-0 reference route vectors `routes_XX.pt` (`h_facet_route1_fp16`/`r1`, `h_facet_route2_fp16`/`r2`)
    to resolve arbitrary per-switch route-swap label parity `(1 <-> 2)` without touching any discovery weights."""
    ref_p = Path(ref_routes_dir)
    if not ref_p.is_dir():
        return None
    n_rungs, M, _ = facets_r1.shape
    signs = torch.ones((n_rungs, M), dtype=torch.float32)
    abs_cos_vals: List[float] = []
    n_loaded = 0
    for r in range(n_rungs):
        fp = ref_p / f"routes_{r:02d}.pt"
        if not fp.is_file():
            fp = ref_p / f"routes_{r:03d}.pt"
        if not fp.is_file():
            continue
        rd = safe_torch_load(str(fp), map_location="cpu")
        if not isinstance(rd, dict):
            continue
        ref_r1, ref_r2 = _extract_route_facet_pair(rd)
        if ref_r1 is None or ref_r2 is None:
            continue
        pw_axis = facets_r1[r].float() - facets_r2[r].float()
        ref_axis = ref_r1 - ref_r2
        pw_n = pw_axis.norm(dim=-1).clamp_min(1e-8)
        ref_n = ref_axis.norm(dim=-1).clamp_min(1e-8)
        cos = (pw_axis * ref_axis).sum(dim=-1) / (pw_n * ref_n)
        signs[r] = torch.where(cos >= 0.0, torch.ones_like(cos), -torch.ones_like(cos))
        abs_cos_vals.append(float(cos.abs().mean().item()))
        n_loaded += 1
    if n_loaded != n_rungs:
        return None
    return {
        "signs": signs,
        "mean_abs_axis_cos": round(float(np.mean(abs_cos_vals)), 4),
        "per_rung_mean_abs_axis_cos": [round(x, 4) for x in abs_cos_vals],
    }


def grade_routes(
    routes_path: str,
    ruler: Dict[str, Any],
    ref_routes_dir: str = "",
) -> Dict[str, Any]:
    """Grade all 6 Phase-0 Split-Route tasks (3 bands x 2 modes: Voronoi & Axis) read-only."""
    ceil_routes = ruler["ceilings"].get("routes", {})
    routes_raw = ruler.get("routes", {}) or {}
    if not ceil_routes.get("available") or not routes_raw.get("half_b"):
        return {"available": False, "reason": "ruler_targets.pt has no routes section"}

    rb = routes_raw["half_b"]
    ra = routes_raw.get("half_a") or rb
    rcos_t = routes_raw.get("route_cos")
    n_rungs, M = int(rb["r1_enc_diff"].shape[0]), int(rb["r1_enc_diff"].shape[1])
    early_end = int(ruler.get("meta", {}).get("early_end", int(round(0.625 * n_rungs))))
    s_early, s_late, s_all = slice(0, early_end), slice(early_end, n_rungs), slice(0, n_rungs)

    bundle = _load_routes_bundle(routes_path, n_rungs, M)
    scores_2d = bundle["scores_2d"]
    cname, sc_raw = _lookup_expr(scores_2d, ROUTE_DIFF_COORD_CANDIDATES)
    if sc_raw is None:
        return {
            "available": False,
            "source_path": str(routes_path),
            "missing_candidates": list(ROUTE_DIFF_COORD_CANDIDATES),
            "available_keys": sorted(scores_2d.keys()),
        }

    # Optional read-only facet-axis sign alignment if pure-weight extracted its own (h_route1, h_route2)
    align_info = None
    sc_aligned = None
    if ref_routes_dir and bundle["facets_r1"] is not None and bundle["facets_r2"] is not None:
        align_info = _compute_readonly_facet_sign_alignment(bundle["facets_r1"], bundle["facets_r2"], ref_routes_dir)
        if align_info is not None:
            sc_aligned = sc_raw * align_info["signs"]

    bands_out: Dict[str, Any] = {}
    autopsy_out: Dict[str, List[Dict[str, Any]]] = {}

    for bname, r_sl in (("all", s_all), ("early", s_early), ("late", s_late)):
        rkey = f"shared_route_pref_{bname}"
        crb = ceil_routes.get(rkey, {})

        r1ea = ra["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
        r2ea = ra["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
        r1ra = ra["r1_reas"][r_sl].float().reshape(-1).numpy()
        r2ra = ra["r2_reas"][r_sl].float().reshape(-1).numpy()
        r1eb = rb["r1_enc_diff"][r_sl].float().reshape(-1).numpy()
        r2eb = rb["r2_enc_diff"][r_sl].float().reshape(-1).numpy()
        r1rb = rb["r1_reas"][r_sl].float().reshape(-1).numpy()
        r2rb = rb["r2_reas"][r_sl].float().reshape(-1).numpy()

        enc_sa = float((r1ea + r2ea).mean()) + 1e-18
        reas_sa = float((r1ra + r2ra).mean()) + 1e-18
        enc_sb = float((r1eb + r2eb).mean()) + 1e-18
        reas_sb = float((r1rb + r2rb).mean()) + 1e-18

        r1ea_n, r2ea_n = r1ea / enc_sa, r2ea / enc_sa
        r1ra_n, r2ra_n = r1ra / reas_sa, r2ra / reas_sa
        r1eb_n, r2eb_n = r1eb / enc_sb, r2eb / enc_sb
        r1rb_n, r2rb_n = r1rb / reas_sb, r2rb / reas_sb

        enc_avg = 0.5 * ((r1ea_n + r2ea_n) + (r1eb_n + r2eb_n))
        reas_avg = 0.5 * ((r1ra_n + r2ra_n) + (r1rb_n + r2rb_n))
        pref_tot = enc_avg / (enc_avg + reas_avg + 1e-12)
        shared_m = (enc_avg > 0.25) & (reas_avg > 0.25) & (pref_tot > 0.25) & (pref_tot < 0.75)

        both_a = ((r1ea_n + r1ra_n) > 1e-9) & ((r2ea_n + r2ra_n) > 1e-9)
        both_b = ((r1eb_n + r1rb_n) > 1e-9) & ((r2eb_n + r2rb_n) > 1e-9)
        non_deg = (rcos_t[r_sl].float().reshape(-1).numpy() < 0.99) if rcos_t is not None else np.ones_like(shared_m, dtype=bool)
        eval_m = shared_m & both_a & both_b & non_deg
        ax_m = shared_m & non_deg

        gap_b = (r1eb_n / (r1eb_n + r1rb_n + 1e-12)) - (r2eb_n / (r2eb_n + r2rb_n + 1e-12))
        ax_gap_b = (rb["route_axis_enc"][r_sl] - rb["route_axis_reas"][r_sl]).float().reshape(-1).numpy()

        def _grade_mode(mode_mask: np.ndarray, target_gap: np.ndarray, or_rho: Optional[float], or_auc: Optional[float], m_short: str) -> Dict[str, Any]:
            if int(mode_mask.sum()) < 10:
                return {"available": False, "n_eval": int(mode_mask.sum())}
            ys = target_gap[mode_mask]
            q_hi = float(np.quantile(ys, 0.80))
            q_lo = float(np.quantile(ys, 0.20))
            pm = (ys >= q_hi) & (ys > q_lo)
            nm = (ys <= q_lo) & (ys < q_hi)
            vm = pm | nm

            sc_eval_tensor = sc_aligned if sc_aligned is not None else sc_raw
            ss = sc_eval_tensor[r_sl].numpy().reshape(-1)[mode_mask]
            primary = grade_against_phase0_mask(ss, ys, vm, pm, oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=+1.0)
            primary["available"] = True
            primary["coord_used"] = cname
            primary["facet_sign_aligned_readonly"] = sc_aligned is not None
            if sc_aligned is not None:
                ss_unaligned = sc_raw[r_sl].numpy().reshape(-1)[mode_mask]
                primary["unaligned_raw_auroc_signed"] = grade_against_phase0_mask(
                    ss_unaligned, ys, vm, pm, oracle_rho=or_rho, oracle_auc=or_auc, locked_polarity=+1.0
                )["auroc_signed"]
            return {
                "available": True,
                "n_eval": int(mode_mask.sum()),
                "baselines": VERIFIED_ROUTE_BASELINES.get(f"{rkey}/{m_short}", {}),
                "primary": primary,
            }

        vor = _grade_mode(eval_m, gap_b, crb.get("voronoi_pref_gap_spearman_ab"), crb.get("voronoi_pref_gap_auroc_a_to_b"), "voronoi")
        ax = _grade_mode(ax_m, ax_gap_b, crb.get("axis_proj_gap_spearman_ab"), crb.get("axis_proj_gap_auroc_a_to_b"), "axis")
        bands_out[rkey] = {
            "phase0_ceiling": crb,
            "voronoi_pref_gap": vor,
            "axis_proj_gap": ax,
        }

        if bname in ("all", "late") and int(eval_m.sum()) >= 10:
            r_off = r_sl.start or 0
            eval_idx = np.flatnonzero(eval_m)
            yb_s = gap_b[eval_idx]
            sc_use = sc_aligned if sc_aligned is not None else sc_raw
            pw_s = sc_use[r_sl].numpy().reshape(-1)[eval_idx]
            r_pw = average_ranks_np(pw_s) / float(eval_idx.size)
            r_gt = average_ranks_np(yb_s) / float(eval_idx.size)
            err = np.abs(r_pw - r_gt)
            worst = np.argsort(-err)[:20]
            rows = []
            for wi in worst:
                loc = int(wi)
                flat_i = int(eval_idx[loc])
                dr, m_idx = divmod(flat_i, M)
                rows.append({
                    "rung": r_off + dr,
                    "neuron_idx": m_idx,
                    "ruler_voronoi_gap_b": round(float(yb_s[loc]), 4),
                    "ruler_axis_gap_b": round(float(ax_gap_b[flat_i]), 4),
                    "pw_r1_minus_r2": round(float(pw_s[loc]), 4),
                    "rank_gap": round(float(err[loc]), 3),
                })
            autopsy_out[rkey] = rows

    return {
        "available": True,
        "source_path": str(routes_path),
        "coord_used": cname,
        "n_tasks_graded": sum(
            int(v["voronoi_pref_gap"].get("available", False)) + int(v["axis_proj_gap"].get("available", False))
            for v in bands_out.values()
        ),
        "readonly_facet_alignment": (
            {k: v for k, v in align_info.items() if k != "signs"} if align_info is not None else None
        ),
        "bands": bands_out,
        "worst_failure_autopsy_top20": autopsy_out,
    }


def _pair_metrics_exact(C_pred: torch.Tensor, C_ref: torch.Tensor) -> Dict[str, Any]:
    """Exact mirror of `verify_whole_tree._pair_metrics` (all M*(M-1)/2 off-diagonal pairs)."""
    M = int(C_pred.shape[0])
    iu = torch.triu_indices(M, M, offset=1, device=C_pred.device)
    va = C_pred[iu[0], iu[1]].double()
    vb = C_ref[iu[0], iu[1]].double()
    vac = va - va.mean()
    vbc = vb - vb.mean()
    corr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
    mae = float((va - vb).abs().mean().item())
    m15 = vb.abs() > 0.15
    m05 = vb.abs() > 0.05
    sign15 = float(((va[m15] * vb[m15]) > 0).float().mean().item()) if bool(m15.any().item()) else 1.0
    sign05 = float(((va[m05] * vb[m05]) > 0).float().mean().item()) if bool(m05.any().item()) else 1.0
    return {
        "offdiag_corr": round(corr, 5),
        "offdiag_mae": round(mae, 5),
        "sign_acc_gt15": round(sign15, 5),
        "sign_acc_gt05": round(sign05, 5),
        "n_pairs_gt15": int(m15.sum().item()),
        "n_pairs_gt05": int(m05.sum().item()),
    }


def _l22_coarsen_cholesky_check(
    G_map: torch.Tensor,
    A_real_test: torch.Tensor,
    Wd_l22: torch.Tensor,
    D_idx: List[int],
    K_idx: List[int],
    ridge: float = 1e-4,
    ridges_sweep: Sequence[float] = (1e-4, 1e-3, 1e-2),
) -> Dict[str, Any]:
    """Exact mirror of `verify_whole_tree._l22_coarsen_cholesky_check`."""
    K_t = torch.tensor(K_idx, dtype=torch.long, device=G_map.device)
    D_t = torch.tensor(D_idx, dtype=torch.long, device=G_map.device)
    G_kk_base = G_map.index_select(0, K_t).index_select(1, K_t).double()
    G_kd = G_map.index_select(0, K_t).index_select(1, D_t).double()
    diag_scale = float(G_kk_base.diagonal().mean().clamp_min(1e-12).item())

    Wd_f = Wd_l22.float()
    A_K = A_real_test[:, K_t].float()
    Y_true = A_real_test.float() @ Wd_f.T
    Y_zero = A_K @ Wd_f[:, K_t].T
    var_tot = float((Y_true - Y_true.mean(dim=0, keepdim=True)).pow(2).sum().item())
    mse_zero = float((Y_true - Y_zero).pow(2).sum().item())
    r2_zero = 1.0 - mse_zero / max(var_tot, 1e-12)

    ridge_sweep_r2: Dict[str, float] = {}
    r2_default, dmg_default = r2_zero, 0.0
    for rg in ridges_sweep:
        G_kk = G_kk_base.clone()
        G_kk.diagonal().add_(float(rg) * diag_scale)
        L = torch.linalg.cholesky(G_kk)
        T_kd = torch.cholesky_solve(G_kd, L).float()
        Wd_K_rep = Wd_f[:, K_t] + Wd_f[:, D_t] @ T_kd.T
        Y_rep = A_K @ Wd_K_rep.T
        mse_rep = float((Y_true - Y_rep).pow(2).sum().item())
        r2_rep = 1.0 - mse_rep / max(var_tot, 1e-12)
        ridge_sweep_r2[f"{rg:.0e}"] = round(r2_rep, 5)
        if abs(rg - ridge) < 1e-12:
            r2_default = r2_rep
            dmg_default = (mse_zero - mse_rep) / max(mse_zero, 1e-12)

    best_r2 = max(ridge_sweep_r2.values()) if ridge_sweep_r2 else r2_default
    best_dmg = (best_r2 - r2_zero) / max(1.0 - r2_zero, 1e-12)
    oracle_best_r2 = VERIFIED_TREE_BASELINES["real_ceiling_halfA_vs_halfB"]["l22_best_ridge_r2"]
    return {
        "cut_frac": round(len(D_idx) / float(len(D_idx) + len(K_idx)), 4),
        "zero_cut_r2": round(r2_zero, 5),
        "repaired_r2": round(r2_default, 5),
        "damage_repaired_frac": round(dmg_default, 5),
        "ridge_sweep_r2": ridge_sweep_r2,
        "best_ridge_r2": round(best_r2, 5),
        "best_ridge_damage_repaired_frac": round(best_dmg, 5),
        "pct_of_best_ridge_oracle_r2": round(100.0 * best_r2 / oracle_best_r2, 2),
    }


def _gram_to_corr(G: torch.Tensor) -> torch.Tensor:
    Gf = G.float()
    d = Gf.diagonal().clamp_min(1e-12).sqrt()
    C = Gf / (d[:, None] * d[None, :])
    C.fill_diagonal_(1.0)
    return C


def _unpack_sym_triu(triu_vec: torch.Tensor, M: Optional[int] = None) -> torch.Tensor:
    """Exact mirror of `tree_core.unpack_sym_triu` (1D upper-triangle vector with offset=0 -> M x M float32)."""
    v = triu_vec.detach().cpu().float().reshape(-1)
    if M is None:
        M = int(round((math.sqrt(1.0 + 8.0 * float(v.numel())) - 1.0) * 0.5))
    assert M * (M + 1) // 2 == v.numel(), f"Bad triu length {v.numel()} for M={M}"
    mat = torch.zeros((M, M), dtype=torch.float32)
    iu = torch.triu_indices(M, M, offset=0)
    mat[iu[0], iu[1]] = v
    mat[iu[1], iu[0]] = v
    return mat


def _extract_corr_from_rung_shard(shard: Any) -> Optional[torch.Tensor]:
    """Extract an `(M, M)` float32 correlation matrix from either a Gram shard or `rung_XX.pt`."""
    if isinstance(shard, torch.Tensor) and shard.ndim == 2:
        return _gram_to_corr(shard)
    if not isinstance(shard, dict):
        return None
    if "C" in shard and isinstance(shard["C"], torch.Tensor):
        return shard["C"].detach().cpu().float()
    for tk in ("sibling_corr_triu_fp16", "sibling_corr_triu_f32", "C_triu_fp16", "C_triu_f32", "pair_corr_triu_fp16"):
        if tk in shard and isinstance(shard[tk], torch.Tensor):
            M_hint = int(shard["n_neurons"]) if "n_neurons" in shard else None
            return _unpack_sym_triu(shard[tk], M=M_hint)
    for gk in ("G", "G_flat", "G_mat"):
        if gk in shard and isinstance(shard[gk], torch.Tensor):
            return _gram_to_corr(shard[gk])
    return None


def _extract_gram_from_rung_shard(shard: Any) -> Optional[torch.Tensor]:
    """Extract an `(M, M)` float32 Gram matrix from either `gram_rung_XX.pt` or `rung_XX.pt` (`triu` + `rms`)."""
    if isinstance(shard, torch.Tensor) and shard.ndim == 2:
        return shard.detach().cpu().float()
    if not isinstance(shard, dict):
        return None
    for gk in ("G", "G_flat", "G_mat"):
        if gk in shard and isinstance(shard[gk], torch.Tensor):
            return shard[gk].detach().cpu().float()
    C = _extract_corr_from_rung_shard(shard)
    if C is not None and "neuron_rms_f32" in shard and isinstance(shard["neuron_rms_f32"], torch.Tensor):
        rms = shard["neuron_rms_f32"].detach().cpu().float().reshape(-1)
        return C * (rms[:, None] * rms[None, :])
    return None


def _l22_coarsen_cholesky_check_from_moments(
    G_map: torch.Tensor,
    G_test: torch.Tensor,
    mu_test: torch.Tensor,
    Wd_l22: torch.Tensor,
    D_idx: List[int],
    K_idx: List[int],
    ridge: float = 1e-4,
    ridges_sweep: Sequence[float] = (1e-4, 1e-3, 1e-2),
) -> Dict[str, Any]:
    """Exact algebraic equivalent of `_l22_coarsen_cholesky_check` using `(G_test = A^T A / N, mu_test = mean(A))`
    so arbitrarily large held-out streams (e.g. 131k tokens) evaluate with 0 approximation and <300 MiB VRAM."""
    dev = G_map.device
    K_t = torch.tensor(K_idx, dtype=torch.long, device=dev)
    D_t = torch.tensor(D_idx, dtype=torch.long, device=dev)
    G_kk_base = G_map.index_select(0, K_t).index_select(1, K_t).double()
    G_kd = G_map.index_select(0, K_t).index_select(1, D_t).double()
    diag_scale = float(G_kk_base.diagonal().mean().clamp_min(1e-12).item())

    Gt = G_test.to(device=dev, dtype=torch.float64)
    mt = mu_test.to(device=dev, dtype=torch.float64).reshape(-1)
    Wd_d = Wd_l22.to(device=dev, dtype=torch.float64)
    Wd_D = Wd_d[:, D_t]
    W_DD = Wd_D.T @ Wd_D  # (|D|, |D|)

    # var_tot / N = tr(Wd (G_test - mu mu^T) Wd^T) = tr((Wd G_test) Wd^T) - ||Wd mu||^2
    var_tot = float(((Wd_d @ Gt) * Wd_d).sum().item() - (Wd_d @ mt).pow(2).sum().item())
    Gt_DD = Gt.index_select(0, D_t).index_select(1, D_t)
    Gt_KD = Gt.index_select(0, K_t).index_select(1, D_t)
    Gt_KK = Gt.index_select(0, K_t).index_select(1, K_t)

    mse_zero = float((W_DD * Gt_DD).sum().item())
    r2_zero = 1.0 - mse_zero / max(var_tot, 1e-12)

    ridge_sweep_r2: Dict[str, float] = {}
    r2_default, dmg_default = r2_zero, 0.0
    for rg in ridges_sweep:
        G_kk = G_kk_base.clone()
        G_kk.diagonal().add_(float(rg) * diag_scale)
        L = torch.linalg.cholesky(G_kk)
        T_kd = torch.cholesky_solve(G_kd, L)  # (|K|, |D|) fp64
        # Delta_G = Gt_DD - Gt_KD^T T - T^T Gt_KD + T^T Gt_KK T
        T_Gt_KD = T_kd.T @ Gt_KD
        Delta_G = Gt_DD - T_Gt_KD - T_Gt_KD.T + T_kd.T @ (Gt_KK @ T_kd)
        mse_rep = float((W_DD * Delta_G).sum().item())
        r2_rep = 1.0 - mse_rep / max(var_tot, 1e-12)
        ridge_sweep_r2[f"{rg:.0e}"] = round(r2_rep, 5)
        if abs(rg - ridge) < 1e-12:
            r2_default = r2_rep
            dmg_default = (mse_zero - mse_rep) / max(mse_zero, 1e-12)

    best_r2 = max(ridge_sweep_r2.values()) if ridge_sweep_r2 else r2_default
    best_dmg = (best_r2 - r2_zero) / max(1.0 - r2_zero, 1e-12)
    oracle_best_r2 = VERIFIED_TREE_BASELINES["real_ceiling_halfA_vs_halfB"]["l22_best_ridge_r2"]
    return {
        "cut_frac": round(len(D_idx) / float(len(D_idx) + len(K_idx)), 4),
        "zero_cut_r2": round(r2_zero, 5),
        "repaired_r2": round(r2_default, 5),
        "damage_repaired_frac": round(dmg_default, 5),
        "ridge_sweep_r2": ridge_sweep_r2,
        "best_ridge_r2": round(best_r2, 5),
        "best_ridge_damage_repaired_frac": round(best_dmg, 5),
        "pct_of_best_ridge_oracle_r2": round(100.0 * best_r2 / oracle_best_r2, 2),
    }


def _stream_l22_moments_from_hpa(
    h_chunks: Sequence[torch.Tensor],
    ln_w: torch.Tensor,
    eps: float,
    Wg: torch.Tensor,
    Wu: torch.Tensor,
    dev: torch.device,
    tok_chunk: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Stream `(G = A^T A / N, mu = mean(A), N)` in fp64 without materializing full `(N, M)` activations."""
    M, d = int(Wg.shape[0]), int(Wg.shape[1])
    G_sum = torch.zeros((M, M), dtype=torch.float64, device=dev)
    mu_sum = torch.zeros((M,), dtype=torch.float64, device=dev)
    n_tok = 0
    with torch.no_grad():
        for hc in h_chunks:
            flat = hc.reshape(-1, d)
            for st in range(0, int(flat.shape[0]), tok_chunk):
                ed = min(int(flat.shape[0]), st + tok_chunk)
                x = flat[st:ed].to(device=dev, dtype=torch.float32)
                inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
                u = x * inv_rms * (1.0 + ln_w)
                a = F.silu(u @ Wg.T) * (u @ Wu.T)
                G_sum.add_((a.T @ a).double())
                mu_sum.add_(a.double().sum(dim=0))
                n_tok += int(a.shape[0])
    assert n_tok > 0, "Empty L22 hidden-state stream"
    return G_sum / float(n_tok), mu_sum / float(n_tok), n_tok


def _load_l22_half_b_eval_bundle(
    l22_eval_pt: str,
    l22_tail_pt: str = "",
    dev: Optional[torch.device] = None,
) -> Optional[Dict[str, Any]]:
    """Load held-out Half-B L22 moments `(G_test, mu_test)` + exact 25%-cut `(D_idx, K_idx)` from ANY of:
      1. A pre-packed bundle `{A_real_test, Wd_l22, D_idx, K_idx}`, OR
      2. `fast_l22_cache.pt` (5-suite real-text cache: `prose, code, math, foreign_struct, weird_stress`,
         Half-B odd sequences `1::2` interior tokens `[:, 1:, :]`, Half-A even sequences `0::2` for matched oracle), OR
      3. `draconian_treemap_l22_hpa.pt` (`h_post_attn` `(N_seq, T, d)` + `is_half_A` `(N_seq,)` bool,
         indexed along dim 0 BEFORE flattening!) paired with `l22_tail_only.pt`.
    """
    if not l22_eval_pt or not os.path.isfile(l22_eval_pt):
        return None
    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ev = safe_torch_load(l22_eval_pt, map_location="cpu")
    if not isinstance(ev, dict):
        return None
    if all(k in ev for k in ("A_real_test", "Wd_l22", "D_idx", "K_idx")):
        A_t = ev["A_real_test"].float().to(dev)
        N_b = int(A_t.shape[0])
        G_test = (A_t.T @ A_t).double() / float(N_b)
        mu_test = A_t.double().mean(dim=0)
        return {
            "G_test": G_test,
            "mu_test": mu_test,
            "Wd_l22": ev["Wd_l22"].float().to(dev),
            "D_idx": list(ev["D_idx"]),
            "K_idx": list(ev["K_idx"]),
            "G_oracle_A": ev.get("G_flat_A"),
            "n_states_half_b": N_b,
            "eval_source_kind": "prepacked_bundle",
        }

    if not l22_tail_pt or not os.path.isfile(l22_tail_pt):
        return None

    tail = safe_torch_load(l22_tail_pt, map_location="cpu")
    eps = float(tail.get("config", {}).get("rms_norm_eps", 1e-6))
    ln_w = tail["l22_post_attn_ln"]["weight"].detach().float().to(dev)
    Wg = tail["l22_mlp"]["gate_proj.weight"].detach().float().to(dev)
    Wu = tail["l22_mlp"]["up_proj.weight"].detach().float().to(dev)
    Wd = tail["l22_mlp"]["down_proj.weight"].detach().float().to(dev)
    M, d = int(Wg.shape[0]), int(Wg.shape[1])

    # Verbatim `verify_whole_tree.py:2131-2139` 25% weight-norm cut
    wn_score = (Wg.norm(dim=1) * Wu.norm(dim=1) * Wd.norm(dim=0)).cpu().numpy()
    wn_ord = np.argsort(wn_score, kind="mergesort")
    nD_25 = int(round(M * 0.25))
    D_idx = sorted(int(x) for x in wn_ord[:nD_25])
    K_idx = sorted(int(x) for x in wn_ord[nD_25:])

    # Case 2: 5-suite real-text `fast_l22_cache.pt`
    suite_keys = [sn for sn in ("prose", "code", "math", "foreign_struct", "weird_stress") if sn in ev]
    if len(suite_keys) >= 3 and "h_post_attn" not in ev:
        chunks_a: List[torch.Tensor] = []
        chunks_b: List[torch.Tensor] = []
        for sn in suite_keys:
            item = ev[sn]
            h_sn = item[0] if isinstance(item, (tuple, list)) else item
            # Verbatim Half-A (`0::2`) vs Half-B (`1::2`) on interior tokens `[:, 1:, :]` (if 3D)
            if h_sn.ndim == 3:
                chunks_a.append(h_sn[0::2, 1:, :])
                chunks_b.append(h_sn[1::2, 1:, :])
            else:
                chunks_a.append(h_sn[0::2])
                chunks_b.append(h_sn[1::2])
        G_test, mu_test, N_b = _stream_l22_moments_from_hpa(chunks_b, ln_w, eps, Wg, Wu, dev)
        G_oracle_A, _, _ = _stream_l22_moments_from_hpa(chunks_a, ln_w, eps, Wg, Wu, dev)
        return {
            "G_test": G_test,
            "mu_test": mu_test,
            "Wd_l22": Wd,
            "D_idx": D_idx,
            "K_idx": K_idx,
            "G_oracle_A": G_oracle_A,
            "n_states_half_b": N_b,
            "eval_source_kind": f"fast_l22_cache_5suite_halfB({','.join(suite_keys)})",
        }

    # Case 3: `draconian_treemap_l22_hpa.pt` (`h_post_attn` `(N_seq, T, d)` + `is_half_A` `(N_seq,)`)
    if "h_post_attn" not in ev:
        return None
    h_all = ev["h_post_attn"]
    is_half_A = ev.get("is_half_A")
    if is_half_A is not None:
        mask_b = (~is_half_A.bool()).reshape(-1)
        if h_all.ndim >= 2 and int(mask_b.shape[0]) == int(h_all.shape[0]):
            h_b = h_all[mask_b]
        else:
            h_b = h_all.reshape(-1, d)[mask_b]
    else:
        h_b = h_all
    G_test, mu_test, N_b = _stream_l22_moments_from_hpa([h_b], ln_w, eps, Wg, Wu, dev)
    return {
        "G_test": G_test,
        "mu_test": mu_test,
        "Wd_l22": Wd,
        "D_idx": D_idx,
        "K_idx": K_idx,
        "G_oracle_A": ev.get("G_flat_A"),
        "n_states_half_b": N_b,
        "eval_source_kind": "draconian_treemap_l22_hpa_halfB",
    }


def grade_tree(
    tree_path: str,
    real_tree_dir: str = "",
    l22_eval_pt: str = "",
    l22_tail_pt: str = "",
) -> Dict[str, Any]:
    """Grade Stage 1/3 analytical Tree Map artifacts against `verify_5gate_comparison.json` baselines."""
    tp = Path(tree_path)
    out: Dict[str, Any] = {
        "source_path": str(tp),
        "baselines": VERIFIED_TREE_BASELINES,
        "conservation_check": None,
        "dag_rung_check": None,
        "pair_corr_by_rung": {},
        "l22_coarsen_25pct_repair": None,
    }

    summary_dict: Dict[str, Any] = {}
    if tp.is_file() and tp.suffix == ".json":
        with open(tp, "r", encoding="utf-8") as f:
            summary_dict = json.load(f)
    elif tp.is_file() and tp.suffix == ".pt":
        loaded = safe_torch_load(str(tp), map_location="cpu")
        if isinstance(loaded, dict):
            summary_dict = loaded
    elif tp.is_dir():
        for jname in ("tree_summary.json", "manifest.json", "weight_tree_mesh_v1.json"):
            if (tp / jname).is_file():
                with open(tp / jname, "r", encoding="utf-8") as f:
                    summary_dict.update(json.load(f))
        for ptname in ("tree_summary.pt", "l22_gram.pt"):
            if (tp / ptname).is_file():
                loaded = safe_torch_load(str(tp / ptname), map_location="cpu")
                if isinstance(loaded, dict):
                    summary_dict.update(loaded)

    # 1) Conservation & dag_rung summary
    if "max_conservation_err" in summary_dict:
        err = float(summary_dict["max_conservation_err"])
        out["conservation_check"] = {"max_conservation_err": err, "passed_1e5": err < 1e-5}
    if "dag_rung" in summary_dict and isinstance(summary_dict["dag_rung"], torch.Tensor):
        dr = summary_dict["dag_rung"].detach().cpu().float()
        n_ties = 0
        if dr.ndim == 2:
            for r in range(dr.shape[0]):
                if int(torch.unique(dr[r]).numel()) < int(dr.shape[1]):
                    n_ties += 1
        out["dag_rung_check"] = {
            "shape": list(dr.shape),
            "min": round(float(dr.min().item()), 4),
            "max": round(float(dr.max().item()), 4),
            "n_rungs_with_ties": n_ties,
            "zero_tie_pass": n_ties == 0,
        }
    elif "zero_tie_pass" in summary_dict:
        out["dag_rung_check"] = {"zero_tie_pass": bool(summary_dict["zero_tie_pass"])}

    # 2) Pre-computed or live pair-correlation against read-only real yardstick (`rung_XX.pt`)
    if isinstance(summary_dict.get("pair_corr_by_rung"), dict):
        out["pair_corr_by_rung"] = summary_dict["pair_corr_by_rung"]
    elif real_tree_dir and Path(real_tree_dir).is_dir() and tp.is_dir():
        ceil_pairs = VERIFIED_TREE_BASELINES["real_ceiling_halfA_vs_halfB"]["pair_corr"]
        for r in (2, 8, 15, 19, 22):
            p_pred = tp / f"gram_rung_{r:02d}.pt"
            if not p_pred.is_file():
                p_pred = tp / f"rung_{r:02d}.pt"
            p_ref = Path(real_tree_dir) / f"rung_{r:02d}.pt"
            if p_pred.is_file() and p_ref.is_file():
                gp = safe_torch_load(str(p_pred), map_location="cpu")
                gr = safe_torch_load(str(p_ref), map_location="cpu")
                C_pred = _extract_corr_from_rung_shard(gp)
                C_ref = _extract_corr_from_rung_shard(gr)
                if C_pred is not None and C_ref is not None and C_pred.shape == C_ref.shape:
                    pm = _pair_metrics_exact(C_pred, C_ref)
                    ceil_r = ceil_pairs.get(f"rung_{r:02d}")
                    if ceil_r:
                        pm["pct_of_halfA_halfB_ceiling"] = round(100.0 * pm["offdiag_corr"] / ceil_r, 2)
                    out["pair_corr_by_rung"][f"rung_{r:02d}"] = pm

    # 3) L22 25%-cut Cholesky repair (live if G_l22 + read-only eval bundle supplied, else read summary)
    if isinstance(summary_dict.get("l22_coarsen_25pct_repair"), dict):
        out["l22_coarsen_25pct_repair"] = summary_dict["l22_coarsen_25pct_repair"]
    elif l22_eval_pt and Path(l22_eval_pt).is_file():
        G_l22 = summary_dict.get("G_l22")
        if G_l22 is None and tp.is_dir():
            for fname in ("gram_rung_22.pt", "rung_22.pt"):
                if (tp / fname).is_file():
                    G_l22 = _extract_gram_from_rung_shard(safe_torch_load(str(tp / fname), map_location="cpu"))
                    if G_l22 is not None:
                        break
        if isinstance(G_l22, torch.Tensor):
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ev_bundle = _load_l22_half_b_eval_bundle(l22_eval_pt, l22_tail_pt=l22_tail_pt, dev=dev)
            if ev_bundle is not None:
                res_l22 = _l22_coarsen_cholesky_check_from_moments(
                    G_l22.to(dev),
                    ev_bundle["G_test"],
                    ev_bundle["mu_test"],
                    ev_bundle["Wd_l22"],
                    ev_bundle["D_idx"],
                    ev_bundle["K_idx"],
                )
                res_l22["n_states_half_b"] = ev_bundle["n_states_half_b"]
                res_l22["eval_source_kind"] = ev_bundle.get("eval_source_kind")
                if isinstance(ev_bundle.get("G_oracle_A"), torch.Tensor):
                    or_res = _l22_coarsen_cholesky_check_from_moments(
                        ev_bundle["G_oracle_A"].float().to(dev),
                        ev_bundle["G_test"],
                        ev_bundle["mu_test"],
                        ev_bundle["Wd_l22"],
                        ev_bundle["D_idx"],
                        ev_bundle["K_idx"],
                    )
                    res_l22["matched_halfA_oracle_best_ridge_r2"] = or_res["best_ridge_r2"]
                    res_l22["pct_of_matched_halfA_oracle_r2"] = round(
                        100.0 * res_l22["best_ridge_r2"] / max(or_res["best_ridge_r2"], 1e-6), 2
                    )
                out["l22_coarsen_25pct_repair"] = res_l22

    return out


# =============================================================================
# 5. Clean Comparison Table Printer
# =============================================================================
def _fmt_pct(v: Optional[float], width: int = 7) -> str:
    if v is None or not math.isfinite(float(v)):
        return "   --  ".rjust(width)
    return f"{100.0 * float(v):5.1f}%".rjust(width)


def _fmt_delta(ours: Optional[float], static: Optional[float], width: int = 8) -> str:
    if ours is None or static is None or not (math.isfinite(float(ours)) and math.isfinite(float(static))):
        return "   --   ".rjust(width)
    d = 100.0 * (float(ours) - float(static))
    return f"{d:+6.1f}pp".rjust(width)


def print_comparison_tables(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 108)
    print("READ-ONLY OUT-OF-SAMPLE REPORT CARD — PURE-WEIGHT GEOMETRY CALCULUS (ZERO SAMPLING / ZERO FITTING)")
    print("=" * 108)

    if report.get("heads"):
        print("\n[1] HEADS (9 Canonical Phase-0 Half-B Tasks — AUROC, Locked +1.0 Polarity)")
        hdr = f"{'Task':22s} | {'Oracle':>7s} | {'Static':>7s} | {'Trails':>7s} | {'Ours':>7s} | {'%OrExc':>7s} | {'dStatic':>8s} | Coord"
        print(hdr)
        print("-" * len(hdr))
        for tname, td in report["heads"]["tasks"].items():
            b = td.get("baselines", {})
            p = td.get("primary", {})
            or_a = p.get("oracle_auroc") if p.get("oracle_auroc") is not None else b.get("oracle")
            ours = p.get("auroc_signed")
            pct = f"{p['pct_of_oracle_auroc_excess']:5.1f}%" if p.get("pct_of_oracle_auroc_excess") is not None else "   --  "
            print(
                f"{tname:22s} | {_fmt_pct(or_a)} | {_fmt_pct(b.get('flat_static'))} | "
                f"{_fmt_pct(b.get('natural_trails_65k'))} | {_fmt_pct(ours)} | {pct:>7s} | "
                f"{_fmt_delta(ours, b.get('flat_static'))} | {p.get('coord_used', 'MISSING')}"
            )

    if report.get("switches"):
        print("\n[2] WHOLE SWITCHES (6 Canonical Phase-0 Half-B Contrasts — AUROC, Locked +1.0 Polarity)")
        hdr = f"{'Task':24s} | {'Oracle':>7s} | {'Static':>7s} | {'Trails':>7s} | {'Ours':>7s} | {'%OrExc':>7s} | {'dStatic':>8s} | Coord"
        print(hdr)
        print("-" * len(hdr))
        for tname, td in report["switches"]["tasks"].items():
            if not td.get("available"):
                continue
            b = td.get("baselines", {})
            p = td.get("primary", {})
            or_a = p.get("oracle_auroc") if p.get("oracle_auroc") is not None else b.get("oracle")
            ours = p.get("auroc_signed")
            pct = f"{p['pct_of_oracle_auroc_excess']:5.1f}%" if p.get("pct_of_oracle_auroc_excess") is not None else "   --  "
            print(
                f"{tname:24s} | {_fmt_pct(or_a)} | {_fmt_pct(b.get('flat_static'))} | "
                f"{_fmt_pct(b.get('natural_trails_65k'))} | {_fmt_pct(ours)} | {pct:>7s} | "
                f"{_fmt_delta(ours, b.get('flat_static'))} | {p.get('coord_used', 'MISSING')}"
            )

    if report.get("doors"):
        print("\n[3] DOORS (9 Canonical Phase-0 Gate/Up Contrasts — AUROC, Locked +1.0 Polarity)")
        hdr = f"{'Task':26s} | {'Oracle':>7s} | {'Static':>7s} | {'Trails':>7s} | {'Ours':>7s} | {'%OrExc':>7s} | {'dStatic':>8s} | Coord"
        print(hdr)
        print("-" * len(hdr))
        for tname, td in report["doors"]["tasks"].items():
            if not td.get("available"):
                continue
            b = td.get("baselines", {})
            p = td.get("primary", {})
            or_a = p.get("oracle_auroc") if p.get("oracle_auroc") is not None else b.get("oracle")
            ours = p.get("auroc_signed")
            pct = f"{p['pct_of_oracle_auroc_excess']:5.1f}%" if p.get("pct_of_oracle_auroc_excess") is not None else "   --  "
            print(
                f"{tname:26s} | {_fmt_pct(or_a)} | {_fmt_pct(b.get('flat_static'))} | "
                f"{_fmt_pct(b.get('natural_trails_65k'))} | {_fmt_pct(ours)} | {pct:>7s} | "
                f"{_fmt_delta(ours, b.get('flat_static'))} | {p.get('coord_used', 'MISSING')}"
            )

    if report.get("routes") and report["routes"].get("available"):
        print("\n[4] SPLIT ROUTES (6 Canonical Phase-0 Shared Dual-Route Tasks: 3 Bands x Voronoi/Axis)")
        hdr = f"{'Band / Mode':32s} | {'Oracle':>7s} | {'Static':>7s} | {'Trails':>7s} | {'Ours':>7s} | {'%OrExc':>7s} | {'dStatic':>8s}"
        print(hdr)
        print("-" * len(hdr))
        for rkey, bd in report["routes"]["bands"].items():
            for mkey, mlbl in (("voronoi_pref_gap", "voronoi"), ("axis_proj_gap", "axis")):
                md = bd.get(mkey, {})
                if not md.get("available"):
                    continue
                b = md.get("baselines", {})
                p = md.get("primary", {})
                or_a = p.get("oracle_auroc") if p.get("oracle_auroc") is not None else b.get("oracle")
                ours = p.get("auroc_signed")
                pct = f"{p['pct_of_oracle_auroc_excess']:5.1f}%" if p.get("pct_of_oracle_auroc_excess") is not None else "   --  "
                print(
                    f"{(rkey + '/' + mlbl):32s} | {_fmt_pct(or_a)} | {_fmt_pct(b.get('flat_static'))} | "
                    f"{_fmt_pct(b.get('natural_trails_65k'))} | {_fmt_pct(ours)} | {pct:>7s} | "
                    f"{_fmt_delta(ours, b.get('flat_static'))}"
                )

    if report.get("tree"):
        tr = report["tree"]
        print("\n[5] TREE MAP (L22 25%-Cut Cholesky Repair & Off-Diagonal Pair Correlation vs Verified Baselines)")
        print("  Reference baselines (verify_5gate_comparison.json):")
        print("    Real Half-A Oracle       | L22 best-ridge R2=0.7470 (100.0% oracle) | L22 pair_corr=0.9697")
        print("    65.5k Natural Trails     | L22 best-ridge R2=0.6937 ( 92.9% oracle) | L22 pair_corr=0.7192")
        print("    Old Static PW Tree       | L22 best-ridge R2=0.3873 ( 51.9% oracle) | L22 pair_corr=0.3810")
        print("    Old Buggy Zero-Rollout   | L22 best-ridge R2=0.2030 ( 27.2% oracle) | L22 pair_corr=0.2831")
        if tr.get("conservation_check"):
            print(f"  Ours Conservation Check    | {tr['conservation_check']}")
        if tr.get("dag_rung_check"):
            print(f"  Ours Continuous dag_rung   | {tr['dag_rung_check']}")
        if tr.get("l22_coarsen_25pct_repair"):
            l22 = tr["l22_coarsen_25pct_repair"]
            print(
                f"  Ours L22 25%-Cut Repair    | best-ridge R2={l22.get('best_ridge_r2')} "
                f"({l22.get('pct_of_best_ridge_oracle_r2')}% oracle), dmg_repaired={l22.get('best_ridge_damage_repaired_frac')}"
            )
        if tr.get("pair_corr_by_rung"):
            print(f"  Ours Pair Correlations     | {tr['pair_corr_by_rung']}")
    print("=" * 108 + "\n")


# =============================================================================
# 6. Built-In End-to-End CPU Integration Self-Test (`--self_test`)
# =============================================================================
def run_self_test() -> Dict[str, Any]:
    """Verify 100% Phase-0 schema parity across all 9 head, 6 switch, 9 door, 6 route, and Tree Map gates."""
    mesh_map_dir = str(RG_DIR / "mesh_map")
    if mesh_map_dir not in sys.path:
        sys.path.insert(0, mesh_map_dir)
    import mesh_grading_ruler as mgr

    t0 = time.perf_counter()
    n_rungs, M, d, n_heads = 8, 128, 32, 32
    early_end = int(round(0.625 * n_rungs))

    # Deterministic synthetic tensors using sin/cos (zero RNG needed)
    def _det_mat(rows: int, cols: int, freq: float, offset: float = 0.0) -> torch.Tensor:
        i = torch.arange(rows, dtype=torch.float32)[:, None]
        j = torch.arange(cols, dtype=torch.float32)[None, :]
        return torch.sin(freq * (i + 1.0) * (j + 1.3) + offset) + 0.35 * torch.cos((freq * 1.7) * (i + 0.5) - 0.9 * j)

    H_pa = _det_mat(48, d, 0.27, 0.1)
    Wg = 0.25 * _det_mat(M, d, 0.19, 0.3)
    Wu = 0.25 * _det_mat(M, d, 0.23, 0.7)
    Wd = 0.25 * _det_mat(d, M, 0.31, 1.1)
    post_nw = 0.05 * torch.sin(torch.arange(d, dtype=torch.float32) * 0.41)
    r1 = _det_mat(M, d, 0.37, 0.2)
    r2 = _det_mat(M, d, 0.43, 1.4)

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
        H_pa, index_groups, post_nw, 1e-6, Wg, Wu, Wd, torch.device("cpu"), routes_dict={"r1": r1, "r2": r2}
    )
    switches_all = {sp: {k: torch.stack([res1["switches"][sp][k]] * n_rungs, dim=0) for k in res1["switches"][sp]} for sp in res1["switches"]}
    doors_all = {sp: {k: torch.stack([res1["doors"][sp][k]] * n_rungs, dim=0) for k in res1["doors"][sp]} for sp in res1["doors"]}
    routes_all: Dict[str, Any] = {sp: {k: torch.stack([res1["routes"][sp][k]] * n_rungs, dim=0) for k in res1["routes"][sp]} for sp in res1["routes"]}
    routes_all["route_cos"] = torch.stack([res1["route_cos"]] * n_rungs, dim=0)

    h_idx = torch.arange(n_heads, dtype=torch.float32)
    syn_head = dict(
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
    heads_all = {sp: {k: v.clone() for k, v in syn_head.items()} for sp in ("half_a", "half_b", "full", "discovery_only", "holdout_only")}
    ceilings, head_masks = mgr.compute_all_ceilings_and_census(heads_all, switches_all, doors_all, routes_all, n_rungs=n_rungs, early_end=early_end)

    with tempfile.TemporaryDirectory(prefix="wc_grade_selftest_") as td:
        td_p = Path(td)
        ruler_p = td_p / "ruler_targets.pt"
        torch.save(
            {
                "meta": {
                    "n_rungs": n_rungs,
                    "early_end": early_end,
                    "M": M,
                    "n_heads": n_heads,
                    "routes_available": True,
                    "head_meta": [
                        {"global_idx": i, "id": f"L{i//4:02d}_DNh{i%4:02d}", "rung": i // 4, "kind": "deltanet", "local_head": i % 4}
                        for i in range(n_heads)
                    ],
                },
                "heads": heads_all,
                "head_masks": head_masks,
                "switches": switches_all,
                "doors": doors_all,
                "routes": routes_all,
                "ceilings": ceilings,
            },
            str(ruler_p),
        )

        # Synthetic partial outputs for Stages 1, 2, 3, 4
        heads_out_p = td_p / "bookmark_heads_v1.pt"
        torch.save(
            {
                "coords": {
                    "enc_vs_open_score": torch.sin(0.7 * h_idx) - torch.cos(0.7 * h_idx),
                    "enc_vs_reas_score": torch.sin(0.7 * h_idx) - torch.sin(1.3 * h_idx),
                    "enc_vs_placeholder_score": torch.sin(0.7 * h_idx),
                    "cloud_memory_score": torch.sin(0.7 * h_idx),
                    "open_copy_score": torch.cos(0.7 * h_idx),
                    "placeholder_score": -torch.sin(0.7 * h_idx),
                    "punct_bookmark_score": -torch.sin(0.7 * h_idx),
                    "entity_bookmark_score": torch.sin(0.5 * h_idx),
                    "self_anchor_score": -torch.cos(0.9 * h_idx),
                    "control_bus_score": torch.cos(0.3 * h_idx),
                },
                "features": {"key_dict_kurtosis": torch.sin(0.5 * h_idx), "rope_self_ratio": -torch.cos(0.9 * h_idx)},
            },
            str(heads_out_p),
        )

        sw_out_p = td_p / "weight_switches_v1.pt"
        sw_base = _det_mat(n_rungs, M, 0.13, 0.2)
        torch.save(
            {
                "coords": {
                    "act1_entity_cloud_score": sw_base,
                    "act2_assoc_exit_cloud_score": sw_base * 0.9,
                    "cloud_vs_reas_score": sw_base,
                    "cloud_vs_open_score": sw_base,
                    "cloud_unified_score": sw_base,
                    "door_cloud_vs_path_score": _det_mat(n_rungs, M, 0.17, 0.5),
                },
                "features": {"input_dict_kurtosis": sw_base, "door_ug_asym_metric": _det_mat(n_rungs, M, 0.17, 0.5)},
            },
            str(sw_out_p),
        )

        rt_out_p = td_p / "weight_routes_v1.pt"
        torch.save({"r1_minus_r2_cloud_score": _det_mat(n_rungs, M, 0.21, 0.4)}, str(rt_out_p))

        tree_out_p = td_p / "tree_summary.pt"
        dag = torch.arange(n_rungs * M, dtype=torch.float32).reshape(n_rungs, M) / float(M)
        torch.save({"max_conservation_err": 1.2e-7, "dag_rung": dag}, str(tree_out_p))

        # Verify ref_routes (`h_facet_route1_fp16` / `h_facet_route2_fp16`) & triu Gram/corr (`C_triu_fp16` / `sibling_corr_triu_fp16` + `neuron_rms_f32`)
        ref_rt_dir = td_p / "ref_routes"
        ref_rt_dir.mkdir()
        for rr in range(n_rungs):
            torch.save({"h_facet_route1_fp16": r1.half(), "h_facet_route2_fp16": r2.half()}, str(ref_rt_dir / f"routes_{rr:02d}.pt"))
        pw_r1_stack = torch.stack([r1 if (rr % 2 == 0) else r2 for rr in range(n_rungs)], dim=0)
        pw_r2_stack = torch.stack([r2 if (rr % 2 == 0) else r1 for rr in range(n_rungs)], dim=0)
        al_check = _compute_readonly_facet_sign_alignment(pw_r1_stack, pw_r2_stack, str(ref_rt_dir))
        assert al_check is not None and al_check["mean_abs_axis_cos"] > 0.999
        assert float(al_check["signs"][0].mean()) == 1.0 and float(al_check["signs"][1].mean()) == -1.0

        pred_tdir = td_p / "pred_tree_dir"
        real_tdir = td_p / "real_tree_dir"
        pred_tdir.mkdir()
        real_tdir.mkdir()
        A_syn = _det_mat(32, 16, 0.29, 0.3)
        G_syn = A_syn @ A_syn.T + 0.2 * torch.eye(32)
        C_syn = _gram_to_corr(G_syn)
        rms_syn = G_syn.diagonal().sqrt()
        iu_syn = torch.triu_indices(32, 32, offset=0)
        triu_syn = C_syn[iu_syn[0], iu_syn[1]].half()
        torch.save({"C_triu_fp16": triu_syn, "neuron_rms_f32": rms_syn}, str(pred_tdir / "gram_rung_22.pt"))
        torch.save({"n_neurons": 32, "sibling_corr_triu_fp16": triu_syn, "neuron_rms_f32": rms_syn}, str(real_tdir / "rung_22.pt"))
        G_recon = _extract_gram_from_rung_shard(safe_torch_load(str(pred_tdir / "gram_rung_22.pt")))
        assert G_recon is not None and float((G_recon - G_syn).abs().max().item()) < 5e-2
        # Verify 3D `(N_seq, T, d)` draconian_treemap_l22_hpa.pt + l22_tail_only.pt Half-B 25%-cut adapter
        # AND exact `< 1e-5` parity between direct `A_real_test` and streaming `(G_test, mu_test)` moments!
        l22_hpa_p = td_p / "draconian_treemap_l22_hpa.pt"
        l22_tail_p = td_p / "l22_tail_only.pt"
        d_s, m_s = 16, 32
        Wg_s = 0.25 * _det_mat(m_s, d_s, 0.19, 0.2)
        Wu_s = 0.25 * _det_mat(m_s, d_s, 0.23, 0.5)
        Wd_s = 0.25 * _det_mat(d_s, m_s, 0.31, 0.9)
        ln_s = 0.05 * torch.sin(torch.arange(d_s, dtype=torch.float32) * 0.41)
        h_s_3d = _det_mat(16 * 4, d_s, 0.17, 0.1).reshape(16, 4, d_s)  # 3D (N_seq=16, T=4, d)
        is_ha_s = torch.arange(16) % 2 == 0                             # (N_seq=16,) bool
        h_a_flat = h_s_3d[is_ha_s].reshape(-1, d_s)
        h_b_flat = h_s_3d[~is_ha_s].reshape(-1, d_s)
        u_a_s = h_a_flat * torch.rsqrt(h_a_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + ln_s)
        A_a_s = F.silu(u_a_s @ Wg_s.T) * (u_a_s @ Wu_s.T)
        G_a_s = (A_a_s.T @ A_a_s) / float(A_a_s.shape[0])
        u_b_s = h_b_flat * torch.rsqrt(h_b_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + ln_s)
        A_b_s = F.silu(u_b_s @ Wg_s.T) * (u_b_s @ Wu_s.T)
        torch.save({"h_post_attn": h_s_3d, "is_half_A": is_ha_s, "G_flat_A": G_a_s}, str(l22_hpa_p))
        torch.save(
            {
                "config": {"rms_norm_eps": 1e-6},
                "l22_post_attn_ln": {"weight": ln_s},
                "l22_mlp": {"gate_proj.weight": Wg_s, "up_proj.weight": Wu_s, "down_proj.weight": Wd_s},
            },
            str(l22_tail_p),
        )
        C_a_s = _gram_to_corr(G_a_s)
        rms_a_s = G_a_s.diagonal().sqrt()
        torch.save({"C_triu_fp16": C_a_s[iu_syn[0], iu_syn[1]].half(), "neuron_rms_f32": rms_a_s}, str(pred_tdir / "gram_rung_22.pt"))
        torch.save({"n_neurons": m_s, "sibling_corr_triu_fp16": C_a_s[iu_syn[0], iu_syn[1]].half(), "neuron_rms_f32": rms_a_s}, str(real_tdir / "rung_22.pt"))
        tr_pair_check = grade_tree(
            str(pred_tdir), real_tree_dir=str(real_tdir), l22_eval_pt=str(l22_hpa_p), l22_tail_pt=str(l22_tail_p)
        )
        assert "rung_22" in tr_pair_check["pair_corr_by_rung"] and tr_pair_check["pair_corr_by_rung"]["rung_22"]["offdiag_corr"] > 0.9999
        l22_chk = tr_pair_check["l22_coarsen_25pct_repair"]
        assert l22_chk is not None and l22_chk["n_states_half_b"] == 32 and l22_chk["matched_halfA_oracle_best_ridge_r2"] is not None
        assert abs(l22_chk["best_ridge_r2"] - l22_chk["matched_halfA_oracle_best_ridge_r2"]) < 2e-2
        # Exact parity check vs direct A_real_test solver
        wn_s = (Wg_s.norm(dim=1) * Wu_s.norm(dim=1) * Wd_s.norm(dim=0)).numpy()
        ord_s = np.argsort(wn_s, kind="mergesort")
        D_s, K_s = sorted(int(x) for x in ord_s[:8]), sorted(int(x) for x in ord_s[8:])
        dir_chk = _l22_coarsen_cholesky_check(G_a_s, A_b_s, Wd_s, D_s, K_s)
        mom_chk = _l22_coarsen_cholesky_check_from_moments(G_a_s, (A_b_s.T @ A_b_s).double() / float(A_b_s.shape[0]), A_b_s.double().mean(dim=0), Wd_s, D_s, K_s)
        assert abs(dir_chk["best_ridge_r2"] - mom_chk["best_ridge_r2"]) < 2e-5 and abs(dir_chk["zero_cut_r2"] - mom_chk["zero_cut_r2"]) < 2e-5
        # Also verify 5-suite `fast_l22_cache.pt` format (odd seqs `1::2`, interior tokens `[:, 1:, :]`)
        fast_cache_p = td_p / "fast_l22_cache.pt"
        torch.save({sn: (h_s_3d.clone(), None, None) for sn in ("prose", "code", "math", "foreign_struct", "weird_stress")}, str(fast_cache_p))
        tr_fast_chk = grade_tree(str(pred_tdir), l22_eval_pt=str(fast_cache_p), l22_tail_pt=str(l22_tail_p))
        assert tr_fast_chk["l22_coarsen_25pct_repair"]["n_states_half_b"] == 5 * 8 * 3

        ruler = safe_torch_load(str(ruler_p), map_location="cpu")

        # Partial grading test 1: Heads only (Stage 2)
        rep_heads_only = grade_heads(str(heads_out_p), ruler)
        assert rep_heads_only["n_tasks_graded"] == 9, f"Expected 9 head tasks, got {rep_heads_only['n_tasks_graded']}"
        assert len(rep_heads_only["worst_failure_autopsy_top15"]) >= 6

        # Full grading test 2: All 4 tracks together
        rep_sw_dr = grade_switches_and_doors(str(sw_out_p), ruler)
        rep_rt = grade_routes(str(rt_out_p), ruler)
        rep_tr = grade_tree(str(tree_out_p))

        assert rep_sw_dr["switches"]["n_tasks_graded"] == 6, f"Expected 6 switch tasks, got {rep_sw_dr['switches']['n_tasks_graded']}"
        assert rep_sw_dr["doors"]["n_tasks_graded"] == 9, f"Expected 9 door tasks, got {rep_sw_dr['doors']['n_tasks_graded']}"
        assert rep_rt["available"] is True and rep_rt["n_tasks_graded"] == 6, f"Expected 6 route tasks, got {rep_rt.get('n_tasks_graded')}"
        assert rep_tr["conservation_check"]["passed_1e5"] is True
        assert rep_tr["dag_rung_check"]["zero_tie_pass"] is True

        full_report = {
            "strictly_readonly_zero_fitting": True,
            "heads": rep_heads_only,
            "switches": rep_sw_dr["switches"],
            "doors": rep_sw_dr["doors"],
            "routes": rep_rt,
            "tree": rep_tr,
        }
        print_comparison_tables(full_report)

    summary = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "heads_graded": rep_heads_only["n_tasks_graded"],
        "switches_graded": rep_sw_dr["switches"]["n_tasks_graded"],
        "doors_graded": rep_sw_dr["doors"]["n_tasks_graded"],
        "routes_graded": rep_rt["n_tasks_graded"],
        "tree_conservation_pass": rep_tr["conservation_check"]["passed_1e5"],
        "tree_dag_zero_tie_pass": rep_tr["dag_rung_check"]["zero_tie_pass"],
        "head_autopsy_tasks": sorted(rep_heads_only["worst_failure_autopsy_top15"].keys()),
        "switch_autopsy_tasks": sorted(rep_sw_dr["switches"]["worst_failure_autopsy_top20"].keys()),
        "route_autopsy_tasks": sorted(rep_rt["worst_failure_autopsy_top20"].keys()),
    }
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================
def _resolve_ruler_path(explicit: str) -> Optional[str]:
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for cand in (DEFAULT_LOCAL_RULER, DEFAULT_CLUSTER_RULER):
        if cand.is_file():
            return str(cand)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly Read-Only Out-of-Sample Phase-0 Grading Ruler for Pure-Weight Calculus")
    ap.add_argument("--ruler_pt", type=str, default="", help="Path to read-only Phase-0 ruler_targets.pt")
    ap.add_argument("--heads_pt", type=str, default="", help="Stage 2 pure-weight heads output (.pt)")
    ap.add_argument("--switches_pt", type=str, default="", help="Stage 3-4 pure-weight switches/doors output (.pt)")
    ap.add_argument("--routes_dir", type=str, default="", help="Stage 4 pure-weight split-routes output (.pt file or dir)")
    ap.add_argument("--ref_routes_dir", type=str, default="", help="Optional read-only Phase-0 routes_XX.pt dir for pure-weight facet sign alignment")
    ap.add_argument("--tree_dir", type=str, default="", help="Stage 1/3 analytical Tree Map output (dir, .pt, or .json)")
    ap.add_argument("--real_tree_dir", type=str, default="", help="Optional read-only real yardstick tree dir for live pair-corr grading")
    ap.add_argument("--l22_eval_pt", type=str, default="", help="Optional read-only held-out L22 eval bundle or draconian_treemap_l22_hpa.pt")
    ap.add_argument("--l22_tail_pt", type=str, default="", help="Optional read-only l22_tail_only.pt (paired with draconian_treemap_l22_hpa.pt)")
    ap.add_argument("--out_json", type=str, default="", help="Optional path to save full JSON report card")
    ap.add_argument("--self_test", action="store_true", help="Run built-in CPU integration test proving 100% Phase-0 schema parity")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    need_ruler = bool(args.heads_pt or args.switches_pt or args.routes_dir)
    ruler = None
    ruler_path = _resolve_ruler_path(args.ruler_pt)
    if need_ruler:
        if ruler_path is None:
            raise FileNotFoundError(
                f"Read-only ruler_targets.pt not found (checked --ruler_pt={args.ruler_pt!r}, "
                f"{DEFAULT_LOCAL_RULER}, {DEFAULT_CLUSTER_RULER})."
            )
        ruler = safe_torch_load(ruler_path, map_location="cpu")
        assert isinstance(ruler, dict) and "ceilings" in ruler, "Invalid ruler_targets.pt: missing 'ceilings'"

    if not (args.heads_pt or args.switches_pt or args.routes_dir or args.tree_dir):
        ap.error("Provide at least one of --heads_pt, --switches_pt, --routes_dir, --tree_dir (or --self_test).")

    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "strictly_readonly_zero_fitting": True,
        "ruler_pt": ruler_path,
        "heads": None,
        "switches": None,
        "doors": None,
        "routes": None,
        "tree": None,
    }

    if args.heads_pt:
        report["heads"] = grade_heads(args.heads_pt, ruler)
    if args.switches_pt:
        sw_dr = grade_switches_and_doors(args.switches_pt, ruler)
        report["switches"] = sw_dr["switches"]
        report["doors"] = sw_dr["doors"]
    if args.routes_dir:
        report["routes"] = grade_routes(args.routes_dir, ruler, ref_routes_dir=args.ref_routes_dir)
    if args.tree_dir:
        report["tree"] = grade_tree(
            args.tree_dir,
            real_tree_dir=args.real_tree_dir,
            l22_eval_pt=args.l22_eval_pt,
            l22_tail_pt=args.l22_tail_pt,
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print_comparison_tables(report)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_grade_", suffix=".json", dir=str(out_p.parent))
        os.close(fd)
        try:
            with open(tmp_name, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            os.replace(tmp_name, str(out_p))
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise
        print(f"[READ-ONLY GRADER] Saved JSON report card -> {args.out_json}")


if __name__ == "__main__":
    main()
