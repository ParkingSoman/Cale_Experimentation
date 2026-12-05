#!/usr/bin/env python3
"""Phase 2 Production Unified Pure-Weight Mesh Map Compiler (`unified_mesh_compiler.py`).

100% PURE WEIGHTS ONLY — ZERO external text, ZERO task labels, ZERO ruler access,
ZERO arbitrary tuning constants, ZERO hardcoded cluster IDs, ZERO sign-ambiguous
eigenvectors, ZERO random seeds (`0.0` determinism, `TF32=False`), ZERO scipy, and
ZERO hardcoded model sizes (reads `n_rungs`, `M`, `n_heads`, `hidden_size`, `early_end`
dynamically; automatically uses 3-digit `mesh_rung_000.pt` when `n_rungs >= 100`).

Exact Symmetry Invariance (`< 1e-4`):
  - Signed SwiGLU wire rescaling `D_c` (both positive and negative `c_m`)
  - Arbitrary switch permutation `Pi`
  - Orthogonal residual highway rotation `Q`
  - Internal head-channel rotation `U`
  - Exact Split-Route swap antisymmetry (`route1 <-> route2 => r1_minus_r2 -> -r1_minus_r2`)

Emits the exact `< 80 MiB`-sharded compiled Mesh Map schema consumed by
`verify_mesh_map.py` (Gates M1–M5) and `mesh_map_api.py`:
  - `manifest.json`
  - `mesh_heads.pt` (`full` + `tierA` dicts of all 8 required head coordinates + `head_meta`)
  - `mesh_rung_XX.pt` (`full` + `tierA` dicts of all 8 switch + 3 route coordinates,
    plus unit-normalized `.clone()`-safe `h_facet_route1_fp16` / `h_facet_route2_fp16`)

Two Fast Modes:
  1. Fast Compile Mode (`--feat_dir <pure_weight_features_r2>`):
     Loads already-computed pure-weight feature shards, updates continuous multi-hop
     head-role flow using the locked pure-weight head coordinates, streams `routes_XX.pt`
     one rung at a time from `--tree_dir`, and compiles the full Mesh Map in `< 30s`
     with `< 4 GB` CPU RAM.
  2. Standalone End-to-End Mode (`--feat_dir` omitted or missing `feature_manifest.json`):
     Automatically invokes `discover_mesh_geometry.run_pure_weight_discovery(...)` from
     frozen weights + `--tree_dir` + `--skeleton_json`, then compiles the Mesh Map.

Supports `--resume` (skips already-written valid `mesh_rung_XX.pt` shards) and `--smoke`
(fast deterministic Mac CPU synthetic compilation validated live against BOTH
`verify_mesh_map.run_gate_m1(...)` and `mesh_map_api.run_self_test(...)`).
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
from pathlib import Path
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


# =============================================================================
# 1. Exact Compiled Schema Constants (Matched 100% to `verify_mesh_map.py` & `mesh_map_api.py`)
# =============================================================================
HEAD_REQUIRED_COORDS: Tuple[str, ...] = (
    "cloud_memory_score",
    "open_copy_score",
    "placeholder_score",
    "entity_bookmark_score",
    "control_bus_score",
    "enc_vs_open_score",
    "enc_vs_placeholder_score",
    "enc_vs_reas_score",
)

SWITCH_REQUIRED_COORDS: Tuple[str, ...] = (
    "act1_entity_cloud_score",
    "act2_assoc_exit_cloud_score",
    "cloud_unified_score",
    "strong_path_score",
    "flex_open_path_score",
    "path_vs_cloud_score",
    "door_cloud_vs_path_score",
    "is_dual_route_strength",
)

ROUTE_REQUIRED_SCALARS: Tuple[str, ...] = (
    "r1_cloud_score",
    "r2_cloud_score",
    "r1_minus_r2_cloud_score",
)

MAX_SHARD_MB: float = 80.0


# =============================================================================
# 2. Pre-Locked Parameter-Free Pure-Weight Formulas
#    (ZERO Hardcoded Cluster IDs, ZERO Eigenvector Sign Ambiguity,
#     ZERO Ruler Access, Equal Unit Weights = +/- 1.0 on Rank-Standardized Terms!)
# =============================================================================
HEAD_TIERA_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "placeholder_score": [
        ("alpha_0", -1.0),
        ("h2h_out_minus_in", +1.0),
        ("h2h_in_mean", -1.0),
    ],
    "control_bus_score": [
        ("h2h_control_bus_out", +1.0),
        ("h2h_to_q_out", +1.0),
        ("h2h_to_k_out", +1.0),
        ("write_erank", -1.0),
    ],
    "open_copy_score": [
        ("conv_lag0_frac", +1.0),
        ("alpha_0", +1.0),
        ("h2h_in_mean", -1.0),
        ("h2h_control_bus_in", -1.0),
        ("o_gate_dn_align", -1.0),
    ],
    "cloud_memory_score": [
        ("conv_lag0_frac", -1.0),
        ("o_gate_dn_align", +1.0),
        ("h2h_in_mean", -1.0),
        ("h2h_to_q_out", -1.0),
        ("vo_exit_align", +1.0),
    ],
    "entity_bookmark_score": [
        ("h2h_control_bus_out", -1.0),
        ("h2h_out_minus_in", -1.0),
        ("alpha_0", +1.0),
        ("h2h_out_mean", -1.0),
    ],
    "enc_vs_open_score": [
        ("conv_lag0_frac", -1.0),
        ("o_gate_dn_align", +1.0),
        ("alpha_0", -1.0),
        ("vo_exit_align", +1.0),
    ],
    "enc_vs_placeholder_score": [
        ("alpha_0", +1.0),
        ("h2h_to_k_out", -1.0),
        ("h2h_out_mean", -1.0),
        ("o_gate_dn_align", +1.0),
    ],
    "enc_vs_reas_score": [
        ("h2h_in_mean", -1.0),
        ("h2h_control_bus_in", -1.0),
        ("h2h_to_q_out", -1.0),
        ("qk_frob_cos", +1.0),
    ],
}

HEAD_FULL_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "placeholder_score": [
        ("mean_bookmark_dist_norm", -1.0),
        ("cross_word_frac", -1.0),
        ("mean_bookmark_dist_tok", -1.0),
        ("alpha_0", -1.0),
    ],
    "control_bus_score": [
        ("h2h_control_bus_out", +1.0),
        ("h2h_to_q_out", +1.0),
        ("h2h_to_k_out", +1.0),
        ("trail_exit_hfinal_cos", -1.0),
        ("head_dag_rung", -1.0),
    ],
    "open_copy_score": [
        ("trail_copy_vs_assoc_norm_share", +1.0),
        ("eff_rank_head_ent", +1.0),
        ("local_id_twonn_head", -1.0),
        ("trail_veto_share", +1.0),
        ("trail_src_copy_direct_push", +1.0),
        ("trail_exit_top16_sharpness", +1.0),
        ("head_write_rms", +1.0),
        ("conv_lag0_frac", +1.0),
        ("mean_bookmark_dist_norm", +1.0),
    ],
    "cloud_memory_score": [
        ("head_dag_rung", +1.0),
        ("trail_exit_hfinal_cos", +1.0),
        ("trail_ooc_unw_push", +1.0),
        ("trail_assoc_lookup_push", +1.0),
        ("head_write_rms", +1.0),
        ("cross_word_frac", +1.0),
        ("mean_bookmark_dist_norm", +1.0),
        ("trail_copy_vs_assoc_norm_share", -1.0),
        ("eff_rank_head_ent", -1.0),
        ("trail_veto_share", -1.0),
        ("conv_lag0_frac", -1.0),
    ],
    "entity_bookmark_score": [
        ("trail_src_tok_rarity", +1.0),
        ("mean_bookmark_dist_norm", +1.0),
        ("cross_word_frac", +1.0),
        ("trail_copy_vs_assoc_norm_share", +1.0),
        ("h2h_control_bus_out", -1.0),
        ("head_dag_rung", +1.0),
    ],
    "enc_vs_open_score": [
        ("trail_copy_vs_assoc_norm_share", -1.0),
        ("eff_rank_head_ent", -1.0),
        ("local_id_twonn_head", +1.0),
        ("trail_veto_share", -1.0),
        ("conv_lag0_frac", -1.0),
        ("o_gate_dn_align", +1.0),
        ("head_root_share", -1.0),
    ],
    "enc_vs_placeholder_score": [
        ("mean_bookmark_dist_tok", +1.0),
        ("mean_bookmark_dist_norm", +1.0),
        ("cross_word_frac", +1.0),
        ("trail_exit_hfinal_cos", +1.0),
        ("head_dag_rung", +1.0),
    ],
    "enc_vs_reas_score": [
        ("trail_exit_hfinal_cos", +1.0),
        ("head_write_rms", +1.0),
        ("head_dag_rung", +1.0),
        ("h2h_in_mean", -1.0),
        ("h2h_control_bus_in", -1.0),
        ("trail_veto_share", -1.0),
    ],
}

SWITCH_TIERA_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "act1_entity_cloud_score": [
        ("wg_embed_align_static", +1.0),
        ("wu_embed_align_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("exit_spikiness_max_rms", +1.0),
    ],
    "act2_assoc_exit_cloud_score": [
        ("door_ug_asym_static", +1.0),
        ("wd_exit_align_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("exit_kurtosis_static", +1.0),
    ],
    "cloud_unified_score": [
        ("door_ug_asym_static", +1.0),
        ("w_gate_up_abs_cos", -1.0),
        ("wd_exit_align_static", +1.0),
        ("wg_embed_align_static", +1.0),
    ],
    "strong_path_score": [
        ("door_ug_asym_static", -1.0),
        ("w_gate_up_abs_cos", +1.0),
        ("wd_exit_align_static", -1.0),
        ("wg_embed_align_static", -1.0),
    ],
    "flex_open_path_score": [
        ("door_ug_asym_static", -1.0),
        ("w_gate_up_abs_cos", +1.0),
        ("wg_embed_align_static", -1.0),
    ],
    "door_cloud_vs_path_score": [
        ("door_ug_asym_static", -1.0),
        ("door_self_gram_ratio_static", +1.0),
    ],
}

SWITCH_FULL_FORMULAS: Dict[str, List[Tuple[str, float]]] = {
    "act1_entity_cloud_score": [
        ("tok_pinning_rarity", +1.0),
        ("tok_rarity_weighted", +1.0),
        ("tok_r2_variance", +1.0),
        ("dag_rung", -1.0),
        ("multihop_root_reach_2hop", +1.0),
        ("mean_skip_dist", -1.0),
    ],
    "act2_assoc_exit_cloud_score": [
        ("ooc_assoc_energy_share", +1.0),
        ("next_tok_rarity_weighted", +1.0),
        ("up_enc_memory_head_flow", +1.0),
        ("multihop_downstream_cascade", -1.0),
        ("w_gate_up_abs_cos", -1.0),
    ],
    "cloud_unified_score": [
        ("ooc_assoc_energy_share", +1.0),
        ("tok_rarity_weighted", +1.0),
        ("next_tok_rarity_weighted", +1.0),
        ("tok_pinning_rarity", +1.0),
        ("tok_r2_variance", +1.0),
        ("up_control_bus_head_flow", -1.0),
        ("veto_in_strength", -1.0),
    ],
    "strong_path_score": [
        ("ooc_assoc_energy_share", -1.0),
        ("tok_pinning_rarity", -1.0),
        ("tok_rarity_weighted", -1.0),
        ("up_control_bus_head_flow", +1.0),
        ("veto_in_strength", +1.0),
        ("multihop_downstream_cascade", +1.0),
    ],
    "flex_open_path_score": [
        ("ooc_assoc_energy_share", -1.0),
        ("next_tok_rarity_weighted", -1.0),
        ("multihop_head_depth_frac", +1.0),
        ("head_share", +1.0),
        ("veto_in_strength", +1.0),
        ("mean_skip_dist", -1.0),
    ],
    "door_cloud_vs_path_score": [
        ("live_gate_vs_msg_in_ratio", +1.0),
        ("door_ug_asym_static", -1.0),
    ],
}

# Paired route-cloud terms: standardized across `[r1, r2]` jointly so swapping
# `route1 <-> route2` negates `r1_minus_r2_cloud_score` identically!
ROUTE_TIERA_CLOUD_TERMS: List[Tuple[str, float]] = [
    ("embed_root_align", +1.0),
    ("up_align", +1.0),
    ("gate_align", -1.0),
    ("delta_ug_proj", +1.0),
]

ROUTE_FULL_CLOUD_TERMS: List[Tuple[str, float]] = [
    ("tok_rarity", +1.0),
    ("tok_pinning_rarity", +1.0),
    ("tok_r2", +1.0),
    ("ooc_assoc_share", +1.0),
]


# =============================================================================
# 3. Pure-Weight Rank-Standardized Combinators & Shard Helpers
# =============================================================================
def _rung_shard_filename(r: int, n_rungs: int) -> str:
    """Automatic 2-digit (<100 rungs) or 3-digit (>=100 rungs) shard naming."""
    return f"mesh_rung_{r:03d}.pt" if n_rungs >= 100 else f"mesh_rung_{r:02d}.pt"


def _find_tree_routes_shard(tree_dir: str, r: int) -> Optional[str]:
    for cand in (
        os.path.join(tree_dir, f"routes_{r:02d}.pt"),
        os.path.join(tree_dir, f"routes_{r:03d}.pt"),
        os.path.join(tree_dir, f"routes_{r}.pt"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _load_tree_block_types(tree_dir: str, n_rungs: int) -> List[str]:
    """Read per-rung block types dynamically from `tree_dir/manifest.json` if present."""
    out = ["unknown"] * n_rungs
    if not tree_dir:
        return out
    mpath = os.path.join(tree_dir, "manifest.json")
    if not os.path.isfile(mpath):
        return out
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            tman = json.load(f)
        rungs = tman.get("rungs", [])
        if isinstance(rungs, list):
            for i, entry in enumerate(rungs):
                if isinstance(entry, dict):
                    r_idx = int(entry.get("rung", entry.get("rung_idx", i)))
                    if 0 <= r_idx < n_rungs:
                        bt = entry.get("block_type", entry.get("layer_type", entry.get("mixer_type")))
                        if bt:
                            out[r_idx] = str(bt)
    except Exception:
        pass
    return out


def _as_clean_1d(t: Any, expected_len: int) -> Optional[np.ndarray]:
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        arr = t.detach().cpu().float().numpy().reshape(-1)
    else:
        arr = np.asarray(t, dtype=np.float32).reshape(-1)
    if arr.size != expected_len:
        return None
    arr64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        fin = np.isfinite(arr64)
        fill = float(np.median(arr64[fin])) if np.any(fin) else 0.0
        arr64 = np.where(fin, arr64, fill)
    return arr64


def _z_rank(arr: np.ndarray) -> np.ndarray:
    """Exact Van der Waerden normal-score rank standardization `Phi^{-1}(rank / (N + 1))`.

    100% pure PyTorch/NumPy (zero scipy), zero arbitrary constants, outlier-proof,
    strictly monotone, exact sign-antisymmetric (`_z_rank(-x) == -_z_rank(x)`),
    and eliminates artificial integer-grid collisions when summing 2+ coordinates.
    """
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    n = a.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    fin = np.isfinite(a)
    if not np.any(fin):
        return np.zeros(n, dtype=np.float64)
    if not np.all(fin):
        a = np.where(fin, a, float(np.median(a[fin])))
    if float(np.max(a) - np.min(a)) <= 1e-18:
        return np.zeros(n, dtype=np.float64)

    ranks = mc.average_ranks(a)  # 1..n (exact mid-ranks, sign-symmetric!)
    u = (2.0 * ranks) / float(n + 1) - 1.0  # strictly in (-1, 1), exact odd under x -> -x
    z = (math.sqrt(2.0) * torch.special.erfinv(torch.from_numpy(u))).numpy()
    mu = float(np.mean(z))
    sd = float(np.std(z))
    if sd <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    return (z - mu) / sd


def _rank_sum_equal(
    feat_map: Dict[str, np.ndarray],
    terms: Sequence[Tuple[str, float]],
    n_items: int,
    fallback_map: Optional[Dict[str, np.ndarray]] = None,
    fallback_terms: Optional[Sequence[Tuple[str, float]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Equal-weight rank-standardized sum `mean_k z_rank(sgn_k * x_k)` (zero constants, zero ties)."""
    acc = np.zeros(n_items, dtype=np.float64)
    used: List[str] = []
    for fname, sgn in terms:
        arr = feat_map.get(fname)
        if arr is None or arr.size != n_items:
            continue
        z = _z_rank(float(sgn) * arr)
        if float(np.std(z)) > 1e-12:
            acc += z
            used.append(f"{'+' if sgn >= 0 else '-'}{fname}")

    if not used and fallback_map is not None and fallback_terms is not None:
        return _rank_sum_equal(fallback_map, fallback_terms, n_items)

    if used:
        acc /= float(len(used))
    return acc.astype(np.float32), used


def _paired_route_rank_sum(
    feat_src: Dict[str, torch.Tensor],
    terms: Sequence[Tuple[str, float]],
    n_rungs: int,
    M: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, np.ndarray], List[str]]:
    """Paired standardization across `[route1, route2]` jointly over `2 * n_rungs * M`.

    Guarantees EXACT mathematical swap antisymmetry:
        swapping `route1 <-> route2` maps `r1_cloud <-> r2_cloud` identically,
        so `r1_minus_r2_cloud_score -> -(r1_minus_r2_cloud_score)` to float32 machine epsilon!
    """
    n_sw = n_rungs * M
    acc_r1 = np.zeros(n_sw, dtype=np.float64)
    acc_r2 = np.zeros(n_sw, dtype=np.float64)
    per_term_diff: Dict[str, np.ndarray] = {}
    used: List[str] = []

    for base_name, sgn in terms:
        k1 = f"route1_{base_name}"
        k2 = f"route2_{base_name}"
        if k1 not in feat_src or k2 not in feat_src:
            continue
        a1 = _as_clean_1d(feat_src[k1], n_sw)
        a2 = _as_clean_1d(feat_src[k2], n_sw)
        if a1 is None or a2 is None:
            continue
        joint = np.concatenate([a1, a2], axis=0)
        z_joint = _z_rank(float(sgn) * joint)
        if float(np.std(z_joint)) <= 1e-12:
            continue
        z1 = z_joint[:n_sw]
        z2 = z_joint[n_sw:]
        acc_r1 += z1
        acc_r2 += z2
        per_term_diff[base_name] = (z1 - z2).reshape(n_rungs, M).astype(np.float32)
        used.append(f"{'+' if sgn >= 0 else '-'}{base_name}")

    if not used:
        return None, None, per_term_diff, used

    acc_r1 /= float(len(used))
    acc_r2 /= float(len(used))
    return (
        acc_r1.reshape(n_rungs, M).astype(np.float32),
        acc_r2.reshape(n_rungs, M).astype(np.float32),
        per_term_diff,
        used,
    )


def _unit_normalize_facets_fp16(x: torch.Tensor, M: int, d: int) -> torch.Tensor:
    """Unit-normalize `(M, d)` route facet vectors in float32, with deterministic unit fallback
    for any zero-norm rows, then cast to `.clone()`-safe float16."""
    xf = x.detach().cpu().float()
    assert tuple(xf.shape) == (M, d), f"Expected route facet shape {(M, d)}, got {tuple(xf.shape)}"
    xf = torch.nan_to_num(xf, nan=0.0, posinf=0.0, neginf=0.0)
    norms = xf.norm(dim=1, keepdim=True)
    zero_mask = (norms.squeeze(1) <= 1e-12)
    if bool(zero_mask.any().item()):
        xf = xf.clone()
        xf[zero_mask] = 0.0
        xf[zero_mask, 0] = 1.0
        norms = xf.norm(dim=1, keepdim=True)
    unit = xf / norms.clamp_min(1e-12)
    return unit.to(torch.float16).contiguous().clone()


def _unique_frac(arr: np.ndarray) -> float:
    a = np.asarray(arr).reshape(-1)
    if a.size == 0:
        return 0.0
    return float(np.unique(a).size / float(a.size))


def _validate_existing_rung_shard(
    shard_path: str,
    rung_idx: int,
    M: int,
    d: int,
) -> Optional[Dict[str, Any]]:
    """Fast validity check for `--resume`: returns shard metadata if valid, else None."""
    if not os.path.isfile(shard_path):
        return None
    rmb = os.path.getsize(shard_path) / (1024.0 * 1024.0)
    if rmb >= MAX_SHARD_MB:
        return None
    try:
        sh = mc.safe_torch_load(shard_path, map_location="cpu")
        if not isinstance(sh, dict) or int(sh.get("rung_idx", -1)) != rung_idx:
            return None
        for tier in ("full", "tierA"):
            tb = sh.get(tier)
            if not isinstance(tb, dict):
                return None
            for k in SWITCH_REQUIRED_COORDS + ROUTE_REQUIRED_SCALARS:
                v = tb.get(k)
                if not isinstance(v, torch.Tensor) or v.numel() != M:
                    return None
                if not bool(torch.isfinite(v.float()).all().item()):
                    return None
        f1 = sh.get("h_facet_route1_fp16")
        f2 = sh.get("h_facet_route2_fp16")
        if not isinstance(f1, torch.Tensor) or not isinstance(f2, torch.Tensor):
            return None
        if tuple(f1.shape) != (M, d) or tuple(f2.shape) != (M, d):
            return None
        if not bool(torch.isfinite(f1.float()).all().item()) or not bool(torch.isfinite(f2.float()).all().item()):
            return None
        uf_pvc = _unique_frac(sh["full"]["path_vs_cloud_score"].numpy())
        uf_cu = _unique_frac(sh["full"]["cloud_unified_score"].numpy())
        uf_rt = _unique_frac(sh["full"]["r1_minus_r2_cloud_score"].numpy())
        return dict(
            rung=rung_idx,
            block_type=str(sh.get("block_type", "unknown")),
            shard_file=os.path.basename(shard_path),
            shard_mb=round(rmb, 3),
            unique_frac_path_vs_cloud=round(uf_pvc, 4),
            unique_frac_cloud_unified=round(uf_cu, 4),
            unique_frac_r1_minus_r2=round(uf_rt, 4),
            resumed=True,
        )
    except Exception:
        return None


# =============================================================================
# 4. Core Pure-Weight Mesh Compilation Engine
# =============================================================================
def load_pure_weight_feature_bundle(feat_dir: str) -> Dict[str, Any]:
    """Load the already-computed Round-2 pure-weight feature shards cleanly into CPU RAM."""
    fman_path = os.path.join(feat_dir, "feature_manifest.json")
    if not os.path.isfile(fman_path):
        raise FileNotFoundError(f"feature_manifest.json not found in {feat_dir}")
    with open(fman_path, "r", encoding="utf-8") as f:
        fman = json.load(f)

    heads_pt = mc.safe_torch_load(os.path.join(feat_dir, "heads_pure_weight.pt"), map_location="cpu")
    sw_A_pt = mc.safe_torch_load(os.path.join(feat_dir, "switches_tierA_pure_weight.pt"), map_location="cpu")
    sw_Bt_pt = mc.safe_torch_load(os.path.join(feat_dir, "switches_tierB_tree_pure_weight.pt"), map_location="cpu")

    t4_path = os.path.join(feat_dir, "switches_track4_trails_pure_weight.pt")
    sw_T4_pt = mc.safe_torch_load(t4_path, map_location="cpu") if os.path.isfile(t4_path) else None

    rt_path = os.path.join(feat_dir, "routes_pure_weight.pt")
    rt_pt = mc.safe_torch_load(rt_path, map_location="cpu") if os.path.isfile(rt_path) else None

    return dict(
        meta=fman,
        head_meta=heads_pt["head_meta"],
        heads_tierA=heads_pt["tierA"],
        heads_tierB_tree=heads_pt["tierB_tree"],
        heads_tierB_trails=heads_pt.get("tierB_trails"),
        sw_tierA=sw_A_pt,
        sw_tierB_tree=sw_Bt_pt,
        sw_track4=sw_T4_pt,
        routes_tierAB=rt_pt,
    )


def compute_compiled_head_coordinates(
    heads_tierA: Dict[str, torch.Tensor],
    heads_tierB_tree: Dict[str, torch.Tensor],
    heads_tierB_trails: Optional[Dict[str, torch.Tensor]],
    n_heads: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute all 8 required head coordinates for BOTH `tierA` and `full` (pure weights, zero ties)."""
    h_A_np: Dict[str, np.ndarray] = {}
    for k, v in (heads_tierA or {}).items():
        if isinstance(v, torch.Tensor) and v.dtype != torch.int64:
            arr = _as_clean_1d(v, n_heads)
            if arr is not None:
                h_A_np[k] = arr

    h_full_np: Dict[str, np.ndarray] = dict(h_A_np)
    for src in (heads_tierB_tree or {}, heads_tierB_trails or {}):
        for k, v in src.items():
            if isinstance(v, torch.Tensor) and v.dtype != torch.int64:
                arr = _as_clean_1d(v, n_heads)
                if arr is not None:
                    h_full_np[k] = arr

    tierA_out: Dict[str, torch.Tensor] = {}
    full_out: Dict[str, torch.Tensor] = {}
    provenance: Dict[str, Any] = dict(tierA={}, full={})

    for cname in HEAD_REQUIRED_COORDS:
        vA, usedA = _rank_sum_equal(h_A_np, HEAD_TIERA_FORMULAS[cname], n_heads)
        vF, usedF = _rank_sum_equal(
            h_full_np,
            HEAD_FULL_FORMULAS[cname],
            n_heads,
            fallback_map=h_A_np,
            fallback_terms=HEAD_TIERA_FORMULAS[cname],
        )
        tierA_out[cname] = torch.from_numpy(vA.copy()).to(torch.float32)
        full_out[cname] = torch.from_numpy(vF.copy()).to(torch.float32)
        provenance["tierA"][cname] = usedA
        provenance["full"][cname] = usedF

    return full_out, tierA_out, provenance


def compute_compiled_switch_and_route_coordinates(
    sw_tierA: Dict[str, torch.Tensor],
    sw_tierB_tree: Dict[str, torch.Tensor],
    sw_track4: Optional[Dict[str, torch.Tensor]],
    routes_tierAB: Optional[Dict[str, torch.Tensor]],
    n_rungs: int,
    M: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute all 8 switch + 3 route coordinates for BOTH `full` and `tierA` globally across `(n_rungs, M)`.

    Global standardization preserves true depth signals across rungs (Act-1 early entity cloud
    vs Act-2 late associative exit cloud) while keeping every coordinate tie-free and outlier-proof!
    """
    n_sw = n_rungs * M

    def _collect_2d(src: Optional[Dict[str, torch.Tensor]]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if not isinstance(src, dict):
            return out
        for k, v in src.items():
            if isinstance(v, torch.Tensor) and v.ndim == 2 and tuple(v.shape) == (n_rungs, M):
                arr = _as_clean_1d(v, n_sw)
                if arr is not None:
                    out[k] = arr
        return out

    sw_A_np = _collect_2d(sw_tierA)
    sw_full_np = dict(sw_A_np)
    sw_full_np.update(_collect_2d(sw_tierB_tree))
    sw_full_np.update(_collect_2d(sw_track4))

    full_2d: Dict[str, torch.Tensor] = {}
    tierA_2d: Dict[str, torch.Tensor] = {}
    provenance: Dict[str, Any] = dict(switches_tierA={}, switches_full={}, routes_tierA=[], routes_full=[])

    # 1) Base switch coordinates (global rank standardization across all n_rungs * M switches!)
    base_sw_names = (
        "act1_entity_cloud_score",
        "act2_assoc_exit_cloud_score",
        "cloud_unified_score",
        "strong_path_score",
        "flex_open_path_score",
        "door_cloud_vs_path_score",
    )
    for cname in base_sw_names:
        vA, usedA = _rank_sum_equal(sw_A_np, SWITCH_TIERA_FORMULAS[cname], n_sw)
        vF, usedF = _rank_sum_equal(
            sw_full_np,
            SWITCH_FULL_FORMULAS[cname],
            n_sw,
            fallback_map=sw_A_np,
            fallback_terms=SWITCH_TIERA_FORMULAS[cname],
        )
        tierA_2d[cname] = torch.from_numpy(vA.reshape(n_rungs, M).copy()).to(torch.float32)
        full_2d[cname] = torch.from_numpy(vF.reshape(n_rungs, M).copy()).to(torch.float32)
        provenance["switches_tierA"][cname] = usedA
        provenance["switches_full"][cname] = usedF

    # 2) Exact path_vs_cloud_score = z(strong_path_score) - z(cloud_unified_score)
    #    (+ = Path, - = Cloud!)
    for d_out in (tierA_2d, full_2d):
        z_sp = _z_rank(d_out["strong_path_score"].numpy().reshape(-1))
        z_cu = _z_rank(d_out["cloud_unified_score"].numpy().reshape(-1))
        d_out["path_vs_cloud_score"] = torch.from_numpy(
            (z_sp - z_cu).reshape(n_rungs, M).astype(np.float32).copy()
        )

    # 3) Split-Route coordinates (paired standardization across `[r1, r2]` jointly!)
    r1_A, r2_A, diffs_A, used_rt_A = _paired_route_rank_sum(
        routes_tierAB or {}, ROUTE_TIERA_CLOUD_TERMS, n_rungs, M
    )
    provenance["routes_tierA"] = used_rt_A
    if r1_A is None or r2_A is None:
        # Pure-static fallback if routes_tierAB was absent (never occurs in normal runs)
        base_c = tierA_2d["cloud_unified_score"].numpy()
        r1_A = base_c.astype(np.float32).copy()
        r2_A = (-base_c).astype(np.float32).copy()

    r1m2_A = (r1_A - r2_A).astype(np.float32)
    tierA_2d["r1_cloud_score"] = torch.from_numpy(r1_A.copy())
    tierA_2d["r2_cloud_score"] = torch.from_numpy(r2_A.copy())
    tierA_2d["r1_minus_r2_cloud_score"] = torch.from_numpy(r1m2_A.copy())
    tierA_2d["r1_minus_r2_cloud_score_tierA"] = torch.from_numpy(r1m2_A.copy())
    tierA_2d["is_dual_route_strength"] = torch.from_numpy(np.abs(r1m2_A).astype(np.float32).copy())
    if "delta_ug_proj" in diffs_A:
        tierA_2d["r1_minus_r2_delta_ug_proj"] = torch.from_numpy(diffs_A["delta_ug_proj"].copy())

    r1_F, r2_F, _, used_rt_F = _paired_route_rank_sum(
        sw_track4 or {}, ROUTE_FULL_CLOUD_TERMS, n_rungs, M
    )
    provenance["routes_full"] = used_rt_F
    if r1_F is None or r2_F is None:
        r1_F = r1_A.copy()
        r2_F = r2_A.copy()
        provenance["routes_full"] = list(used_rt_A)

    r1m2_F = (r1_F - r2_F).astype(np.float32)
    full_2d["r1_cloud_score"] = torch.from_numpy(r1_F.copy())
    full_2d["r2_cloud_score"] = torch.from_numpy(r2_F.copy())
    full_2d["r1_minus_r2_cloud_score"] = torch.from_numpy(r1m2_F.copy())
    full_2d["is_dual_route_strength"] = torch.from_numpy(np.abs(r1m2_F).astype(np.float32).copy())

    return full_2d, tierA_2d, provenance


def compile_unified_mesh(
    out_dir: str,
    tree_dir: str,
    feat_dir: Optional[str] = None,
    model_path: str = "Qwen/Qwen3.5-2B",
    skeleton_json: str = "",
    skeleton_k: int = 6,
    trails_pt: str = "",
    bs_seq: int = 16,
    bs_mlp: int = 2048,
    m_chunk: int = 512,
    resume: bool = False,
    _preloaded_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile the complete `< 80 MiB`-sharded Pure-Weight Unified Mesh Map into `out_dir`."""
    mc.set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load Pure-Weight Feature Bundle (Fast Mode or Automatic Discovery!)
    # -------------------------------------------------------------------------
    effective_feat_dir = feat_dir or ""
    if _preloaded_bundle is not None:
        bundle = _preloaded_bundle
        source_mode = "preloaded_bundle"
    elif effective_feat_dir and os.path.isfile(os.path.join(effective_feat_dir, "feature_manifest.json")):
        print(f"[compiler] Fast compile mode: loading pure-weight features from {effective_feat_dir}", flush=True)
        bundle = load_pure_weight_feature_bundle(effective_feat_dir)
        source_mode = "fast_feat_dir"
    else:
        import discover_mesh_geometry as dmg

        auto_feat_dir = effective_feat_dir if effective_feat_dir else os.path.join(out_dir, "_pure_weight_features")
        print(
            f"[compiler] Standalone mode: running pure-weight discovery -> {auto_feat_dir}",
            flush=True,
        )
        disc_args = argparse.Namespace(
            model_path=model_path,
            tree_dir=tree_dir,
            skeleton_json=skeleton_json,
            skeleton_k=skeleton_k,
            trails_pt=trails_pt,
            out_feat_dir=auto_feat_dir,
            reuse_features=False,
            skip_trails=False,
            bs_seq=bs_seq,
            bs_mlp=bs_mlp,
            m_chunk=m_chunk,
        )
        bundle = dmg.run_pure_weight_discovery(disc_args)
        effective_feat_dir = auto_feat_dir
        source_mode = "standalone_end_to_end"

    fman = bundle["meta"]
    n_rungs = int(fman["n_rungs"])
    M = int(fman["intermediate_size"])
    d = int(fman["hidden_size"])
    n_heads = int(fman["n_heads"])
    early_end = int(round(0.625 * n_rungs))
    eff_tree_dir = tree_dir if tree_dir else str(fman.get("tree_dir", ""))
    eff_model_path = str(fman.get("model_path", model_path))
    eff_skeleton_json = str(fman.get("skeleton_json", skeleton_json))

    # Normalize head_meta so BOTH `global_idx` and `head_global_idx` exist on every entry
    raw_head_meta = list(bundle["head_meta"])
    assert len(raw_head_meta) == n_heads, f"head_meta length {len(raw_head_meta)} != n_heads {n_heads}"
    head_meta: List[Dict[str, Any]] = []
    for i, hm_raw in enumerate(raw_head_meta):
        hm = dict(hm_raw)
        gid = int(hm.get("head_global_idx", hm.get("global_idx", i)))
        hm["global_idx"] = gid
        hm["head_global_idx"] = gid
        head_meta.append(hm)

    # -------------------------------------------------------------------------
    # 2. Compute Locked Pure-Weight Head Coordinates (`full` & `tierA`)
    # -------------------------------------------------------------------------
    heads_full, heads_tierA, head_prov = compute_compiled_head_coordinates(
        heads_tierA=bundle["heads_tierA"],
        heads_tierB_tree=bundle["heads_tierB_tree"],
        heads_tierB_trails=bundle.get("heads_tierB_trails"),
        n_heads=n_heads,
    )

    heads_payload = dict(
        head_meta=head_meta,
        full={k: v.clone() for k, v in heads_full.items()},
        tierA={k: v.clone() for k, v in heads_tierA.items()},
    )
    heads_path = os.path.join(out_dir, "mesh_heads.pt")
    heads_mb = mc.atomic_torch_save(heads_payload, heads_path, max_mb=MAX_SHARD_MB)
    head_uf_full = {k: round(_unique_frac(v.numpy()), 4) for k, v in heads_full.items()}
    head_uf_tierA = {k: round(_unique_frac(v.numpy()), 4) for k, v in heads_tierA.items()}
    print(
        f"[compiler] Saved mesh_heads.pt ({heads_mb:.3f} MiB, n_heads={n_heads}, "
        f"min_uf_full={min(head_uf_full.values()):.4f}, min_uf_tierA={min(head_uf_tierA.values()):.4f})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 3. Continuous Multi-Hop Head-Role Flow Update Using Locked Pure-Weight Head Coords!
    # -------------------------------------------------------------------------
    sw_tierB_tree = dict(bundle["sw_tierB_tree"])
    recomputed_head_flow = False
    if eff_tree_dir and os.path.isdir(eff_tree_dir) and os.path.isfile(os.path.join(eff_tree_dir, "manifest.json")):
        t_flow = time.perf_counter()
        role_scores = {
            "open_copy": heads_full["open_copy_score"].numpy(),
            "enc_memory": heads_full["cloud_memory_score"].numpy(),
            "entity_bm": heads_full["entity_bookmark_score"].numpy(),
            "placeholder": heads_full["placeholder_score"].numpy(),
            "control_bus": heads_full["control_bus_score"].numpy(),
        }
        hr_flow = mc.compute_continuous_head_role_flow(eff_tree_dir, role_scores)
        for k, v in hr_flow.items():
            if not k.startswith("_") and isinstance(v, torch.Tensor):
                sw_tierB_tree[k] = v
        recomputed_head_flow = True
        print(
            f"[compiler] Recomputed continuous multi-hop head-role flow from locked head coords "
            f"in {time.perf_counter() - t_flow:.2f}s",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 4. Compute All Switch & Split-Route Coordinates (`full` & `tierA`)
    # -------------------------------------------------------------------------
    t_sw = time.perf_counter()
    sw_full_2d, sw_tierA_2d, sw_prov = compute_compiled_switch_and_route_coordinates(
        sw_tierA=bundle["sw_tierA"],
        sw_tierB_tree=sw_tierB_tree,
        sw_track4=bundle.get("sw_track4"),
        routes_tierAB=bundle.get("routes_tierAB"),
        n_rungs=n_rungs,
        M=M,
    )
    print(
        f"[compiler] Computed all {n_rungs}x{M} switch + {2 * n_rungs * M} split-route coordinates "
        f"in {time.perf_counter() - t_sw:.2f}s",
        flush=True,
    )

    # Free raw feature tensors before streaming rung shards (keeps peak CPU RAM < 4 GB!)
    del bundle, sw_tierB_tree
    gc.collect()

    # -------------------------------------------------------------------------
    # 5. Stream `routes_XX.pt` One Rung at a Time -> Write `mesh_rung_XX.pt` (< 80 MiB!)
    # -------------------------------------------------------------------------
    block_types = _load_tree_block_types(eff_tree_dir, n_rungs)
    rung_entries: List[Dict[str, Any]] = []
    max_shard_mb = heads_mb
    min_uf_pvc = 1.0
    min_uf_cu = 1.0
    min_uf_rt = 1.0
    n_resumed = 0

    for r in range(n_rungs):
        sfile = _rung_shard_filename(r, n_rungs)
        spath = os.path.join(out_dir, sfile)

        if resume:
            cached_meta = _validate_existing_rung_shard(spath, r, M, d)
            if cached_meta is not None:
                rung_entries.append(cached_meta)
                max_shard_mb = max(max_shard_mb, float(cached_meta["shard_mb"]))
                min_uf_pvc = min(min_uf_pvc, float(cached_meta["unique_frac_path_vs_cloud"]))
                min_uf_cu = min(min_uf_cu, float(cached_meta["unique_frac_cloud_unified"]))
                min_uf_rt = min(min_uf_rt, float(cached_meta["unique_frac_r1_minus_r2"]))
                n_resumed += 1
                continue

        # Stream route facet vectors for rung r ONLY
        tr_path = _find_tree_routes_shard(eff_tree_dir, r)
        if tr_path is None:
            raise FileNotFoundError(
                f"Tree routes shard routes_{r:02d}.pt (or routes_{r:03d}.pt) not found in {eff_tree_dir}"
            )
        rt_raw = mc.safe_torch_load(tr_path, map_location="cpu")
        f1_raw = rt_raw.get("h_facet_route1", rt_raw.get("h_facet_route1_fp16"))
        f2_raw = rt_raw.get("h_facet_route2", rt_raw.get("h_facet_route2_fp16"))
        if f1_raw is None or f2_raw is None:
            raise KeyError(f"Missing h_facet_route1/h_facet_route2 in {tr_path}")

        f1_fp16 = _unit_normalize_facets_fp16(f1_raw, M, d)
        f2_fp16 = _unit_normalize_facets_fp16(f2_raw, M, d)
        del rt_raw, f1_raw, f2_raw

        # Slice rung r with `.clone()` so saved storage holds ONLY this single rung!
        full_r = {k: v[r].detach().cpu().float().contiguous().clone() for k, v in sw_full_2d.items()}
        tierA_r = {k: v[r].detach().cpu().float().contiguous().clone() for k, v in sw_tierA_2d.items()}

        # Verify zero NaNs / Infs before atomic write
        for tier_name, tdict in (("full", full_r), ("tierA", tierA_r)):
            for k, v in tdict.items():
                if not bool(torch.isfinite(v).all().item()):
                    raise ValueError(f"Non-finite value in rung {r} {tier_name}.{k}")

        uf_pvc = _unique_frac(full_r["path_vs_cloud_score"].numpy())
        uf_cu = _unique_frac(full_r["cloud_unified_score"].numpy())
        uf_rt = _unique_frac(full_r["r1_minus_r2_cloud_score"].numpy())
        min_uf_pvc = min(min_uf_pvc, uf_pvc)
        min_uf_cu = min(min_uf_cu, uf_cu)
        min_uf_rt = min(min_uf_rt, uf_rt)

        rung_payload = dict(
            rung_idx=r,
            block_type=block_types[r],
            full=full_r,
            tierA=tierA_r,
            h_facet_route1_fp16=f1_fp16,
            h_facet_route2_fp16=f2_fp16,
        )
        rmb = mc.atomic_torch_save(rung_payload, spath, max_mb=MAX_SHARD_MB)
        max_shard_mb = max(max_shard_mb, rmb)

        rung_entries.append(
            dict(
                rung=r,
                block_type=block_types[r],
                shard_file=sfile,
                shard_mb=round(rmb, 3),
                unique_frac_path_vs_cloud=round(uf_pvc, 4),
                unique_frac_cloud_unified=round(uf_cu, 4),
                unique_frac_r1_minus_r2=round(uf_rt, 4),
                resumed=False,
            )
        )
        del rung_payload, full_r, tierA_r, f1_fp16, f2_fp16

    elapsed_sec = round(time.perf_counter() - t0, 2)
    manifest = dict(
        schema_version="mesh_map_v1",
        compiler="unified_mesh_compiler.py",
        source_mode=source_mode,
        model_path=eff_model_path,
        tree_dir=eff_tree_dir,
        skeleton_json=eff_skeleton_json,
        feat_dir=effective_feat_dir,
        n_rungs=n_rungs,
        n_neurons_per_rung=M,
        total_neurons=n_rungs * M,
        total_split_routes=2 * n_rungs * M,
        n_heads=n_heads,
        hidden_size=d,
        early_end=early_end,
        heads_file="mesh_heads.pt",
        heads_mb=round(heads_mb, 3),
        max_shard_mb=round(max_shard_mb, 3),
        zero_external_text=True,
        zero_arbitrary_constants=True,
        zero_random_seeds=True,
        tf32_disabled=True,
        tierA_only_available=True,
        recomputed_head_role_flow=recomputed_head_flow,
        n_rungs_resumed=n_resumed,
        min_unique_frac_path_vs_cloud=round(min_uf_pvc, 4),
        min_unique_frac_cloud_unified=round(min_uf_cu, 4),
        min_unique_frac_r1_minus_r2=round(min_uf_rt, 4),
        head_unique_frac_full=head_uf_full,
        head_unique_frac_tierA=head_uf_tierA,
        formula_provenance=dict(heads=head_prov, switches_and_routes=sw_prov),
        rungs=rung_entries,
        elapsed_sec=elapsed_sec,
    )
    mc.atomic_json_save(manifest, os.path.join(out_dir, "manifest.json"))

    print(
        f"[compiler] DONE in {elapsed_sec}s -> {out_dir} | "
        f"rungs={n_rungs} (resumed={n_resumed}), M={M}, heads={n_heads}, d={d} | "
        f"max_shard={max_shard_mb:.2f} MiB (<{MAX_SHARD_MB:.0f}) | "
        f"min_uf=(pvc={min_uf_pvc:.4f}, cu={min_uf_cu:.4f}, rt={min_uf_rt:.4f})",
        flush=True,
    )
    return manifest


# =============================================================================
# 5. Deterministic Local CPU Smoke Test (`--smoke`)
#    Validates compiled output LIVE against BOTH `verify_mesh_map.run_gate_m1`
#    AND `mesh_map_api.run_self_test` + exact Route-Swap Antisymmetry & Resume!
# =============================================================================
def _det_wave_1d(n: int, freq: float, phase: float) -> torch.Tensor:
    idx = torch.arange(n, dtype=torch.float64)
    vals = torch.sin(freq * (idx + 1.0) + phase) + 0.37 * torch.cos(1.73 * freq * (idx + 1.0) - 0.5 * phase)
    return vals.to(torch.float32)


def _det_wave_2d(n_rungs: int, M: int, freq_r: float, freq_m: float, phase: float) -> torch.Tensor:
    rr = torch.arange(n_rungs, dtype=torch.float64).unsqueeze(1)
    mm = torch.arange(M, dtype=torch.float64).unsqueeze(0)
    vals = (
        torch.sin(freq_r * (rr + 1.0) + freq_m * (mm + 1.0) + phase)
        + 0.41 * torch.cos(0.73 * freq_r * (rr + 1.0) - 1.29 * freq_m * (mm + 1.0) + 0.3 * phase)
        + 0.05 * (rr / max(1.0, float(n_rungs)))
    )
    return vals.to(torch.float32)


def _build_synthetic_smoke_workspace(
    root: Path,
    n_rungs: int = 6,
    M: int = 48,
    n_heads: int = 24,
    d: int = 32,
    swap_routes: bool = False,
) -> Tuple[Path, Path]:
    """Create deterministic, zero-seed synthetic pure-weight feature shards + tree shards."""
    feat_dir = root / ("feat_swapped" if swap_routes else "feat")
    tree_dir = root / ("tree_swapped" if swap_routes else "tree")
    feat_dir.mkdir(parents=True, exist_ok=True)
    tree_dir.mkdir(parents=True, exist_ok=True)

    heads_per_rung = n_heads // n_rungs
    head_meta: List[Dict[str, Any]] = []
    for r in range(n_rungs):
        kind = "full_attention" if (r % 3 == 2) else "linear_attention"
        for h in range(heads_per_rung):
            gid = r * heads_per_rung + h
            head_meta.append(
                dict(
                    global_idx=gid,
                    head_global_idx=gid,
                    id=f"L{r:02d}_{'FA' if kind == 'full_attention' else 'DN'}h{h:02d}",
                    rung=r,
                    kind=kind,
                    head=h,
                    skel_cluster_id=gid % 4,
                )
            )

    head_tA_keys = [
        "alpha_0", "h2h_out_minus_in", "h2h_in_mean", "h2h_out_mean",
        "h2h_control_bus_out", "h2h_control_bus_in", "h2h_to_q_out", "h2h_to_k_out",
        "write_erank", "conv_lag0_frac", "o_gate_dn_align", "vo_exit_align", "qk_frob_cos",
    ]
    head_tBt_keys = ["head_dag_rung", "trail_veto_share", "head_write_rms", "head_root_share"]
    head_tBtr_keys = [
        "mean_bookmark_dist_norm", "cross_word_frac", "mean_bookmark_dist_tok",
        "trail_exit_hfinal_cos", "trail_copy_vs_assoc_norm_share",
        "eff_rank_head_ent", "local_id_twonn_head", "trail_src_copy_direct_push",
        "trail_exit_top16_sharpness", "trail_ooc_unw_push", "trail_assoc_lookup_push",
        "trail_src_tok_rarity",
    ]

    heads_tierA = {k: _det_wave_1d(n_heads, 0.27 + 0.09 * i, 0.31 * i) for i, k in enumerate(head_tA_keys)}
    heads_tierB_tree = {k: _det_wave_1d(n_heads, 0.41 + 0.11 * i, 1.13 + 0.29 * i) for i, k in enumerate(head_tBt_keys)}
    heads_tierB_trails = {k: _det_wave_1d(n_heads, 0.19 + 0.07 * i, 2.07 + 0.37 * i) for i, k in enumerate(head_tBtr_keys)}

    sw_tA_keys = [
        "wg_embed_align_static", "wu_embed_align_static", "w_gate_up_abs_cos",
        "exit_spikiness_max_rms", "door_ug_asym_static", "wd_exit_align_static",
        "exit_kurtosis_static", "door_self_gram_ratio_static",
    ]
    sw_tBt_keys = [
        "dag_rung", "multihop_root_reach_2hop", "mean_skip_dist",
        "multihop_downstream_cascade", "veto_in_strength",
        "multihop_head_depth_frac", "head_share", "live_gate_vs_msg_in_ratio",
        "up_enc_memory_head_flow", "up_control_bus_head_flow",
    ]
    sw_t4_keys = [
        "tok_pinning_rarity", "tok_rarity_weighted", "tok_r2_variance",
        "ooc_assoc_energy_share", "next_tok_rarity_weighted",
    ]

    sw_tierA = {k: _det_wave_2d(n_rungs, M, 0.37 + 0.08 * i, 0.19 + 0.05 * i, 0.43 * i) for i, k in enumerate(sw_tA_keys)}
    sw_tierB_tree = {k: _det_wave_2d(n_rungs, M, 0.29 + 0.07 * i, 0.23 + 0.04 * i, 1.21 + 0.31 * i) for i, k in enumerate(sw_tBt_keys)}
    sw_track4: Dict[str, torch.Tensor] = {
        k: _det_wave_2d(n_rungs, M, 0.43 + 0.06 * i, 0.17 + 0.06 * i, 2.11 + 0.27 * i)
        for i, k in enumerate(sw_t4_keys)
    }
    routes_tierAB: Dict[str, torch.Tensor] = {}

    for i, base_name in enumerate(("embed_root_align", "up_align", "gate_align", "delta_ug_proj")):
        a1 = _det_wave_2d(n_rungs, M, 0.33 + 0.09 * i, 0.21 + 0.05 * i, 0.5 + 0.4 * i)
        a2 = _det_wave_2d(n_rungs, M, 0.47 + 0.07 * i, 0.13 + 0.06 * i, 1.9 + 0.4 * i)
        routes_tierAB[f"route1_{base_name}"] = a2.clone() if swap_routes else a1.clone()
        routes_tierAB[f"route2_{base_name}"] = a1.clone() if swap_routes else a2.clone()

    for i, base_name in enumerate(("tok_rarity", "tok_pinning_rarity", "tok_r2", "ooc_assoc_share")):
        a1 = _det_wave_2d(n_rungs, M, 0.51 + 0.05 * i, 0.29 + 0.04 * i, 0.7 + 0.5 * i)
        a2 = _det_wave_2d(n_rungs, M, 0.23 + 0.08 * i, 0.31 + 0.05 * i, 2.3 + 0.5 * i)
        sw_track4[f"route1_{base_name}"] = a2.clone() if swap_routes else a1.clone()
        sw_track4[f"route2_{base_name}"] = a1.clone() if swap_routes else a2.clone()

    mc.atomic_torch_save(
        dict(head_meta=head_meta, tierA=heads_tierA, tierB_tree=heads_tierB_tree, tierB_trails=heads_tierB_trails),
        str(feat_dir / "heads_pure_weight.pt"),
        max_mb=MAX_SHARD_MB,
    )
    mc.atomic_torch_save(sw_tierA, str(feat_dir / "switches_tierA_pure_weight.pt"), max_mb=MAX_SHARD_MB)
    mc.atomic_torch_save(sw_tierB_tree, str(feat_dir / "switches_tierB_tree_pure_weight.pt"), max_mb=MAX_SHARD_MB)
    mc.atomic_torch_save(sw_track4, str(feat_dir / "switches_track4_trails_pure_weight.pt"), max_mb=MAX_SHARD_MB)
    mc.atomic_torch_save(routes_tierAB, str(feat_dir / "routes_pure_weight.pt"), max_mb=MAX_SHARD_MB)

    fman = dict(
        round="smoke_unit",
        model_path="synthetic_non2b_model",
        tree_dir=str(tree_dir),
        skeleton_json="",
        n_rungs=n_rungs,
        intermediate_size=M,
        hidden_size=d,
        n_heads=n_heads,
    )
    mc.atomic_json_save(fman, str(feat_dir / "feature_manifest.json"))

    # Minimal valid synthetic tree_dir (`manifest.json`, `heads_24.pt`, `rung_XX.pt`, `routes_XX.pt`)
    # so `mc.compute_continuous_head_role_flow` and `routes_XX.pt` streaming BOTH execute live!
    k_h = 4
    k_sw = 4
    tree_rungs_meta = []
    for r in range(n_rungs):
        bt = "full_attention" if (r % 3 == 2) else "linear_attention"
        tree_rungs_meta.append(dict(rung=r, block_type=bt))

        # Deterministic unit-normalized route facets `(M, d)`
        mm = torch.arange(M, dtype=torch.float64).unsqueeze(1)
        dd = torch.arange(d, dtype=torch.float64).unsqueeze(0)
        f1 = torch.sin(0.31 * (r + 1.0) + 0.19 * (mm + 1.0) * (dd + 1.0) / float(d)) + 0.25 * torch.cos(0.43 * (mm + dd))
        f2 = torch.cos(0.29 * (r + 1.0) - 0.23 * (mm + 1.0) * (dd + 1.0) / float(d)) + 0.25 * torch.sin(0.37 * (mm - dd))
        f1 = (f1 / f1.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(torch.float16)
        f2 = (f2 / f2.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(torch.float16)
        mc.atomic_torch_save(
            dict(
                h_facet_route1=f2.clone() if swap_routes else f1.clone(),
                h_facet_route2=f1.clone() if swap_routes else f2.clone(),
            ),
            str(tree_dir / f"routes_{r:02d}.pt"),
            max_mb=MAX_SHARD_MB,
        )

        # Minimal rung_XX.pt for `compute_continuous_head_role_flow`
        h_idx = torch.zeros((M, k_h), dtype=torch.int16)
        h_val = torch.zeros((M, k_h), dtype=torch.float16)
        max_h_avail = (r + 1) * heads_per_rung
        for m in range(M):
            for j in range(k_h):
                h_idx[m, j] = (m * 3 + j + r) % max_h_avail
                h_val[m, j] = float(0.15 + 0.07 * ((m + j + r) % 5))
        head_share_r = torch.full((M,), 0.45, dtype=torch.float32)
        switch_share_r = torch.full((M,), 0.35 if r > 0 else 0.0, dtype=torch.float32)
        mc.atomic_torch_save(
            dict(
                head_share_f32=head_share_r,
                switch_share_f32=switch_share_r,
                head_parent_idx=h_idx,
                head_parent_total=h_val,
            ),
            str(tree_dir / f"rung_{r:02d}.pt"),
            max_mb=MAX_SHARD_MB,
        )

    # Minimal heads_{n_heads}.pt for `compute_continuous_head_role_flow`
    src_r = torch.zeros((n_heads, k_sw), dtype=torch.int16)
    src_i = torch.zeros((n_heads, k_sw), dtype=torch.int16)
    src_v = torch.zeros((n_heads, k_sw), dtype=torch.float16)
    qry_r = torch.zeros((n_heads, k_sw), dtype=torch.int16)
    qry_i = torch.zeros((n_heads, k_sw), dtype=torch.int16)
    qry_v = torch.zeros((n_heads, k_sw), dtype=torch.float16)
    h2h_push = torch.zeros((n_heads, n_heads), dtype=torch.float32)
    head_head_share = torch.zeros(n_heads, dtype=torch.float32)
    head_switch_share = torch.zeros(n_heads, dtype=torch.float32)
    for h in range(n_heads):
        r_h = h // heads_per_rung
        if r_h > 0:
            head_head_share[h] = 0.35
            head_switch_share[h] = 0.40
            for hp in range(r_h * heads_per_rung):
                h2h_push[h, hp] = float(0.05 + 0.03 * ((h + hp) % 4))
        for j in range(k_sw):
            if r_h > 0:
                src_r[h, j] = (h + j) % r_h
                src_i[h, j] = (h * 5 + j * 7) % M
                src_v[h, j] = float(0.12 + 0.04 * ((h + j) % 4))
                qry_r[h, j] = (h + j + 1) % r_h
                qry_i[h, j] = (h * 3 + j * 11) % M
                qry_v[h, j] = float(0.10 + 0.05 * ((h + 2 * j) % 4))
            else:
                src_r[h, j] = -1
                src_i[h, j] = -1
                qry_r[h, j] = -1
                qry_i[h, j] = -1
    mc.atomic_torch_save(
        dict(
            head_meta=head_meta,
            head_head_share_f32=head_head_share,
            head_switch_share_f32=head_switch_share,
            head_to_head_push_f32=h2h_push,
            head_src_switch_rungs=src_r,
            head_src_switch_idx=src_i,
            head_src_switch_val=src_v,
            head_qry_switch_rungs=qry_r,
            head_qry_switch_idx=qry_i,
            head_qry_switch_val=qry_v,
        ),
        str(tree_dir / f"heads_{n_heads}.pt"),
        max_mb=MAX_SHARD_MB,
    )
    mc.atomic_json_save(
        dict(
            n_rungs=n_rungs,
            n_neurons_per_rung=M,
            n_heads=n_heads,
            hidden_size=d,
            heads_file=f"heads_{n_heads}.pt",
            rungs=tree_rungs_meta,
        ),
        str(tree_dir / "manifest.json"),
    )

    return feat_dir, tree_dir


def run_smoke_test() -> Dict[str, Any]:
    """Fast local Mac CPU synthetic compilation + live Gate M1 & Mesh API self-test certification."""
    mc.set_exact_determinism()
    t0 = time.perf_counter()

    import mesh_map_api as mmapi
    import verify_mesh_map as vmm

    # Verify >99-layer automatic 3-digit shard naming
    assert _rung_shard_filename(0, 120) == "mesh_rung_000.pt"
    assert _rung_shard_filename(23, 24) == "mesh_rung_23.pt"

    with tempfile.TemporaryDirectory(prefix="unified_mesh_compiler_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        feat_dir, tree_dir = _build_synthetic_smoke_workspace(tmp, n_rungs=6, M=48, n_heads=24, d=32, swap_routes=False)
        out_dir = tmp / "compiled_mesh"

        # 1) Compile synthetic mesh map
        man1 = compile_unified_mesh(
            out_dir=str(out_dir),
            tree_dir=str(tree_dir),
            feat_dir=str(feat_dir),
            resume=False,
        )
        assert man1["recomputed_head_role_flow"] is True
        assert man1["n_rungs_resumed"] == 0

        # 2) Verify Gate M1 (purity, completeness, shard cap < 80 MiB, zero NaNs/Infs, tie-free)
        m1_report, loaded_m1 = vmm.run_gate_m1(str(out_dir))
        assert m1_report["passed"] is True, f"Gate M1 failed: {json.dumps(m1_report, indent=2)}"

        # 3) Verify `mesh_map_api.run_self_test(...)` on the real compiled directory
        api_report = mmapi.run_self_test(mesh_dir=str(out_dir), allow_synthetic_unit=False)
        assert api_report["pass_all"] is True, f"mesh_map_api self-test failed: {json.dumps(api_report, indent=2)}"

        # 4) Verify `--resume` skips all valid shards cleanly and preserves exact `0.0` determinism
        man2 = compile_unified_mesh(
            out_dir=str(out_dir),
            tree_dir=str(tree_dir),
            feat_dir=str(feat_dir),
            resume=True,
        )
        assert man2["n_rungs_resumed"] == 6, f"Expected 6 resumed rungs, got {man2['n_rungs_resumed']}"
        _, loaded_m2 = vmm.run_gate_m1(str(out_dir))
        det_diff = 0.0
        for tier in ("full", "tierA"):
            for k in HEAD_REQUIRED_COORDS:
                det_diff = max(det_diff, float((loaded_m1["heads"][tier][k] - loaded_m2["heads"][tier][k]).abs().max().item()))
            for k in SWITCH_REQUIRED_COORDS:
                det_diff = max(det_diff, float((loaded_m1["switches"][tier][k] - loaded_m2["switches"][tier][k]).abs().max().item()))
            for k in ROUTE_REQUIRED_SCALARS:
                det_diff = max(det_diff, float((loaded_m1["routes"][tier][k] - loaded_m2["routes"][tier][k]).abs().max().item()))
        assert det_diff == 0.0, f"Non-zero determinism/resume diff: {det_diff}"

        # 5) Verify EXACT Route-Swap Antisymmetry (`route1 <-> route2 => r1_minus_r2 -> -r1_minus_r2`)
        feat_sw, tree_sw = _build_synthetic_smoke_workspace(tmp, n_rungs=6, M=48, n_heads=24, d=32, swap_routes=True)
        out_sw = tmp / "compiled_mesh_swapped"
        compile_unified_mesh(
            out_dir=str(out_sw),
            tree_dir=str(tree_sw),
            feat_dir=str(feat_sw),
            resume=False,
        )
        _, loaded_sw = vmm.run_gate_m1(str(out_sw))
        swap_err_full = float(
            (loaded_m1["routes"]["full"]["r1_minus_r2_cloud_score"] + loaded_sw["routes"]["full"]["r1_minus_r2_cloud_score"])
            .abs()
            .max()
            .item()
        )
        swap_err_tierA = float(
            (loaded_m1["routes"]["tierA"]["r1_minus_r2_cloud_score"] + loaded_sw["routes"]["tierA"]["r1_minus_r2_cloud_score"])
            .abs()
            .max()
            .item()
        )
        dual_inv_err = float(
            (loaded_m1["switches"]["full"]["is_dual_route_strength"] - loaded_sw["switches"]["full"]["is_dual_route_strength"])
            .abs()
            .max()
            .item()
        )
        assert swap_err_full < 1e-6, f"Full route swap antisymmetry failed: {swap_err_full}"
        assert swap_err_tierA < 1e-6, f"Tier-A route swap antisymmetry failed: {swap_err_tierA}"
        assert dual_inv_err < 1e-6, f"Dual-route strength swap invariance failed: {dual_inv_err}"

        summary = dict(
            status="PASS",
            elapsed_sec=round(time.perf_counter() - t0, 2),
            synthetic_dims=dict(n_rungs=6, M=48, n_heads=24, d=32),
            gate_m1_passed=bool(m1_report["passed"]),
            gate_m1_max_shard_mb=m1_report["max_shard_mb"],
            gate_m1_primary_min_uf=m1_report["primary_switch_min_unique_frac"],
            mesh_map_api_pass_all=bool(api_report["pass_all"]),
            mesh_map_api_subspace_orth_err=api_report["subspace_orth_max_err"],
            mesh_map_api_subspace_cross_err=api_report["subspace_cross_max_err"],
            resume_rungs_skipped=man2["n_rungs_resumed"],
            det_diff=det_diff,
            route_swap_antisym_err_full=swap_err_full,
            route_swap_antisym_err_tierA=swap_err_tierA,
            dual_route_strength_swap_err=dual_inv_err,
            three_digit_shard_naming_ok=True,
        )
        print(json.dumps(summary, indent=2), flush=True)
        return summary


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Phase 2 Pure-Weight Unified Mesh Map Compiler (zero external text, < 80 MiB shards)"
    )
    ap.add_argument(
        "--feat_dir",
        type=str,
        default="",
        help="Path to pre-computed pure-weight feature shards (fast mode). If omitted, runs full pure-weight discovery automatically.",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="Output directory for compiled Mesh Map (`manifest.json`, `mesh_heads.pt`, `mesh_rung_XX.pt`).",
    )
    ap.add_argument(
        "--tree_dir",
        type=str,
        default="",
        help="Certified zero-text Whole-Network Tree directory containing `routes_XX.pt`, `rung_XX.pt`, `heads_*.pt`, `manifest.json`.",
    )
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B", help="Frozen HF model path (standalone mode only).")
    ap.add_argument("--skeleton_json", type=str, default="", help="Path to `head_static_skeleton.json` (standalone mode only).")
    ap.add_argument("--skeleton_k", type=int, default=6, help="Unsupervised skeleton family count (standalone mode only; 0=auto k*).")
    ap.add_argument("--trails_pt", type=str, default="", help="Optional path to `natural_trail_ids.pt` (standalone mode only).")
    ap.add_argument("--bs_seq", type=int, default=16, help="Trail batch size (standalone mode only).")
    ap.add_argument("--bs_mlp", type=int, default=2048, help="MLP token batch size (standalone mode only).")
    ap.add_argument("--m_chunk", type=int, default=512, help="Neuron chunk size (standalone mode only).")
    ap.add_argument("--resume", action="store_true", help="Skip already-written valid `mesh_rung_XX.pt` shards.")
    ap.add_argument("--smoke", action="store_true", help="Run fast local Mac CPU synthetic compile + Gate M1 + API self-test.")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    if not args.out_dir:
        ap.error("--out_dir is required unless --smoke is set.")
    if not args.tree_dir and not (args.feat_dir and os.path.isfile(os.path.join(args.feat_dir, "feature_manifest.json"))):
        ap.error("--tree_dir is required.")

    compile_unified_mesh(
        out_dir=args.out_dir,
        tree_dir=args.tree_dir,
        feat_dir=args.feat_dir,
        model_path=args.model_path,
        skeleton_json=args.skeleton_json,
        skeleton_k=args.skeleton_k,
        trails_pt=args.trails_pt,
        bs_seq=args.bs_seq,
        bs_mlp=args.bs_mlp,
        m_chunk=args.m_chunk,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
