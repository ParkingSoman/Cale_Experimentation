#!/usr/bin/env python3
"""Plug-and-play Pure-Weight Unified Mesh Map API for circuit querying, Cale carving, and route detachment.

Designed to be 100% architecture-agnostic (zero hardcoded layer counts, switch widths, head counts,
or hidden sizes), zero-scipy (pure PyTorch + NumPy + stdlib), deterministic (zero random seeds),
and memory-safe (streams one rung shard at a time, supporting both 2-digit `mesh_rung_00.pt` and
3-digit `mesh_rung_000.pt` shards for >99-layer giant models). Built cleanly on `whole_tree/tree_mesh_api.py`.

Quickstart (3 lines):
    from research.reasoning_geometry.mesh_map.mesh_map_api import (
        query_head_mesh, query_switch_and_routes_mesh, get_mesh_branches, get_split_route_subspace,
    )
    sw = query_switch_and_routes_mesh("/tmp/gpu_scratch/.../compiled_mesh", rung=19, neuron_idx=42)
    branches = get_mesh_branches("/tmp/gpu_scratch/.../compiled_mesh", top_k_heads=16, top_k_switches_per_rung=64)
    sub = get_split_route_subspace("/tmp/gpu_scratch/.../compiled_mesh", rung=19, k_sub=32, top_dual_frac=0.25)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

PathLike = Union[str, os.PathLike]


# =============================================================================
# Canonical Compiled Mesh Map Coordinate Contracts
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

# 5 Head populations -> (branch_key, coordinate_name)
HEAD_BRANCH_SPECS: Tuple[Tuple[str, str], ...] = (
    ("cloud_memory_heads", "cloud_memory_score"),
    ("open_copy_heads", "open_copy_score"),
    ("placeholder_heads", "placeholder_score"),
    ("control_bus_heads", "control_bus_score"),
    ("entity_bookmark_heads", "entity_bookmark_score"),
)

# 4 Mutually-comparable Switch populations (for continuous soft shares summing to 1.0)
SWITCH_SOFT_BRANCH_SPECS: Tuple[Tuple[str, str], ...] = (
    ("act1_entity_cloud_switches", "act1_entity_cloud_score"),
    ("act2_assoc_exit_cloud_switches", "act2_assoc_exit_cloud_score"),
    ("strong_reasoning_path_switches", "strong_path_score"),
    ("flex_open_path_switches", "flex_open_path_score"),
)

# 5th Switch ranking (shared dual-route hubs bridging Cloud + Path)
DUAL_ROUTE_SWITCH_SPEC: Tuple[str, str] = (
    "top_dual_route_shared_switches",
    "is_dual_route_strength",
)

_MESH_RUNG_RE = re.compile(r"^mesh_rung_(\d+)\.pt$")


# =============================================================================
# Internal Utilities & Lazy Whole-Tree API Bridge
# =============================================================================
def _import_tree_mesh_api():
    """Import `whole_tree/tree_mesh_api.py` cleanly across package or script invocation modes."""
    try:
        from research.reasoning_geometry.whole_tree import tree_mesh_api as _tma  # type: ignore

        return _tma
    except ImportError:
        wt_dir = str((Path(__file__).resolve().parent.parent / "whole_tree").resolve())
        if wt_dir not in sys.path:
            sys.path.insert(0, wt_dir)
        import tree_mesh_api as _tma  # type: ignore

        return _tma


def _first_present(d: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _safe_torch_load(path: PathLike, map_location: str = "cpu") -> Any:
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _atomic_json_save(obj: Any, path: PathLike) -> float:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_path, str(p))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return p.stat().st_size / (1024.0 * 1024.0)


def _to_float_1d(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy().reshape(-1)
    return np.asarray(x, dtype=np.float32).reshape(-1)


def _midrank_percentile(arr: np.ndarray, val: float) -> float:
    """Exact tie-safe, sign-symmetric mid-rank percentile in [0.0, 1.0]."""
    if arr.size == 0 or not math.isfinite(val):
        return float("nan")
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    n_less = float(np.sum(finite < val))
    n_eq = float(np.sum(finite == val))
    return float((n_less + 0.5 * n_eq) / float(finite.size))


def _midrank_percentiles_vec(arr: np.ndarray) -> np.ndarray:
    """Exact vectorized tie-safe mid-rank percentiles in (0, 1) for a 1D array (zero scipy)."""
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    fin_mask = np.isfinite(x)
    xf = x[fin_mask]
    nf = xf.size
    if nf == 0:
        return out
    order = np.argsort(xf, kind="mergesort")
    xs = xf[order]
    # Group equal values to assign exact mid-ranks (0-indexed average + 0.5) / nf
    change = np.empty(nf + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    if nf > 1:
        change[1:-1] = xs[1:] != xs[:-1]
    bounds = np.flatnonzero(change)
    ranks_s = np.empty(nf, dtype=np.float64)
    for b_i in range(bounds.size - 1):
        lo = int(bounds[b_i])
        hi = int(bounds[b_i + 1])
        ranks_s[lo:hi] = 0.5 * (lo + hi) / float(nf)
    ranks = np.empty(nf, dtype=np.float64)
    ranks[order] = ranks_s
    out[fin_mask] = ranks
    return out


def _continuous_soft_shares(columns: Sequence[np.ndarray]) -> np.ndarray:
    """Zero-constant continuous soft branch shares summing to 1.0 across B branches.

    Standardizes each branch coordinate via exact population z-score `(x - mean) / (std + eps)`
    at canonical temperature `T = 1.0` and applies exact max-shifted softmax across branches.
    Zero arbitrary thresholds, zero clipping, exact finite output summing to 1.0.
    """
    n_branches = len(columns)
    if n_branches == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n = int(columns[0].size)
    z_mat = np.zeros((n, n_branches), dtype=np.float64)
    for b, col in enumerate(columns):
        c = np.asarray(col, dtype=np.float64).reshape(n)
        fin = np.isfinite(c)
        if np.any(fin):
            mu = float(np.mean(c[fin]))
            sd = float(np.std(c[fin]))
            c_clean = np.where(fin, c, mu)
            z_mat[:, b] = (c_clean - mu) / (sd + 1e-12)
        else:
            z_mat[:, b] = 0.0
    z_shift = z_mat - np.max(z_mat, axis=1, keepdims=True)
    ex = np.exp(z_shift)
    denom = np.sum(ex, axis=1, keepdims=True)
    shares = ex / np.maximum(denom, 1e-30)
    return shares.astype(np.float32)


def _discover_mesh_rung_files(
    mesh_dir: Path,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[int, Path]:
    """Resolve rung index -> compiled mesh rung shard path without hardcoding n_rungs.

    Supports both 2-digit (`mesh_rung_00.pt`) and 3-digit (`mesh_rung_000.pt`) or wider
    formatting for deep >99-layer giant dense & MoE models.
    """
    mapping: Dict[int, Path] = {}
    if manifest and isinstance(manifest.get("rungs"), list):
        for i, entry in enumerate(manifest["rungs"]):
            if isinstance(entry, dict):
                r = int(entry.get("rung", entry.get("rung_idx", i)))
                sf = entry.get("shard_file", entry.get("file"))
                if sf:
                    p = Path(sf) if os.path.isabs(sf) else (mesh_dir / sf)
                    mapping[r] = p
    if not mapping and mesh_dir.is_dir():
        for p in sorted(mesh_dir.glob("mesh_rung_*.pt")):
            m = _MESH_RUNG_RE.match(p.name)
            if m:
                mapping[int(m.group(1))] = p
    return mapping


def _extract_tier_dict(shard: Dict[str, Any], tier: str) -> Optional[Dict[str, torch.Tensor]]:
    """Extract a tier coordinate dictionary (`full`/`tierAB` or `tierA`) cleanly from a shard."""
    if tier == "full":
        for k in ("full", "tierAB", "combined_AB"):
            if isinstance(shard.get(k), dict):
                return {
                    ck: cv
                    for ck, cv in shard[k].items()
                    if isinstance(cv, torch.Tensor)
                }
        top_t = {
            k: v
            for k, v in shard.items()
            if isinstance(v, torch.Tensor)
            and v.ndim == 1
            and not k.startswith("tierA_")
        }
        return top_t if top_t else None
    if tier == "tierA":
        for k in ("tierA", "tierA_only", "tier_a"):
            if isinstance(shard.get(k), dict):
                return {
                    ck: cv
                    for ck, cv in shard[k].items()
                    if isinstance(cv, torch.Tensor)
                }
        pref = {
            k[len("tierA_"):]: v
            for k, v in shard.items()
            if k.startswith("tierA_") and isinstance(v, torch.Tensor)
        }
        return pref if pref else None
    raise ValueError(f"Unsupported tier={tier!r}; expected 'full' or 'tierA'.")


def _extract_route_facets(shard: Dict[str, Any]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    f1 = _first_present(shard, ("h_facet_route1_fp16", "h_facet_route1", "route1_facet", "route1_facets_f16"))
    f2 = _first_present(shard, ("h_facet_route2_fp16", "h_facet_route2", "route2_facet", "route2_facets_f16"))
    if not isinstance(f1, torch.Tensor):
        f1 = None
    if not isinstance(f2, torch.Tensor):
        f2 = None
    return f1, f2


def _get_tier_block_from_loaded(loaded_obj: Dict[str, Any], tier: str) -> Dict[str, torch.Tensor]:
    if tier not in ("full", "tierA"):
        raise ValueError(f"Unsupported tier={tier!r}; expected 'full' or 'tierA'.")
    blk = loaded_obj.get(tier)
    if not isinstance(blk, dict) or not blk:
        avail = loaded_obj.get("tiers_present", [])
        raise KeyError(f"Tier {tier!r} not available (tiers_present={avail}).")
    return blk


# =============================================================================
# 1. Manifest, Heads & Single-Rung Shard Loaders
# =============================================================================
def load_mesh_manifest(mesh_dir: PathLike) -> Dict[str, Any]:
    """Validate and load `manifest.json` from a compiled pure-weight Mesh Map directory.

    100% architecture-agnostic: reads `n_rungs`, `n_neurons_per_rung` (`M`), `n_heads`,
    `hidden_size` (`d`), and `early_end` dynamically with zero hardcoded model constants.
    Supports both 2-digit (`mesh_rung_00.pt`) and 3-digit (`mesh_rung_000.pt`) rung shards.
    """
    mdir = Path(mesh_dir)
    mpath = mdir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Compiled mesh manifest not found: {mpath}")
    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in {mpath}, got {type(manifest).__name__}")

    rung_files = _discover_mesh_rung_files(mdir, manifest)
    n_rungs = int(
        _first_present(
            manifest,
            ("n_rungs", "n_layers", "num_hidden_layers"),
            len(manifest.get("rungs", [])) or len(rung_files),
        )
    )
    if n_rungs <= 0:
        raise ValueError(f"Invalid n_rungs={n_rungs} in {mpath}")

    M_val = _first_present(manifest, ("n_neurons_per_rung", "intermediate_size", "M", "n_switches_per_rung"))
    n_heads_val = _first_present(manifest, ("n_heads", "total_heads"))
    d_val = _first_present(manifest, ("hidden_size", "d", "d_model"))

    manifest = dict(manifest)
    manifest["n_rungs"] = n_rungs
    if M_val is not None:
        manifest["n_neurons_per_rung"] = int(M_val)
    if n_heads_val is not None:
        manifest["n_heads"] = int(n_heads_val)
    if d_val is not None:
        manifest["hidden_size"] = int(d_val)
    manifest.setdefault("early_end", int(round(0.625 * n_rungs)))
    manifest.setdefault("heads_file", "mesh_heads.pt")
    manifest["_mesh_dir"] = str(mdir.resolve())
    return manifest


def load_mesh_heads(
    mesh_dir: PathLike,
    map_location: str = "cpu",
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load `mesh_heads.pt` cleanly with both `tierA` and `full` continuous pure-weight coordinates."""
    mdir = Path(mesh_dir)
    if manifest is None and (mdir / "manifest.json").is_file():
        manifest = load_mesh_manifest(mdir)

    hf = manifest.get("heads_file", "mesh_heads.pt") if isinstance(manifest, dict) else "mesh_heads.pt"
    hpath = Path(hf) if os.path.isabs(str(hf)) else (mdir / str(hf))
    if not hpath.is_file():
        alt = mdir / "mesh_heads.pt"
        if alt.is_file():
            hpath = alt
        else:
            raise FileNotFoundError(f"Compiled mesh_heads.pt not found at {hpath}")

    raw = _safe_torch_load(hpath, map_location=map_location)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {hpath}, got {type(raw).__name__}")

    full_raw = _extract_tier_dict(raw, "full")
    tiera_raw = _extract_tier_dict(raw, "tierA")

    full_coords = {k: v.detach().cpu().float().reshape(-1) for k, v in full_raw.items()} if full_raw else None
    tiera_coords = {k: v.detach().cpu().float().reshape(-1) for k, v in tiera_raw.items()} if tiera_raw else None

    raw_meta = list(_first_present(raw, ("head_meta", "heads"), []))
    inferred_n = len(raw_meta)
    if inferred_n == 0:
        ref_blk = full_coords or tiera_coords or {}
        if ref_blk:
            inferred_n = int(next(iter(ref_blk.values())).numel())
    if inferred_n == 0 and isinstance(manifest, dict) and "n_heads" in manifest:
        inferred_n = int(manifest["n_heads"])
    if inferred_n <= 0:
        raise ValueError(f"Unable to infer n_heads from {hpath}")

    head_meta: List[Dict[str, Any]] = []
    for i in range(inferred_n):
        hm = dict(raw_meta[i]) if i < len(raw_meta) and isinstance(raw_meta[i], dict) else {}
        gid = int(hm.get("head_global_idx", hm.get("global_idx", hm.get("idx", i))))
        hm["head_global_idx"] = gid
        hm["global_idx"] = gid
        if "rung" not in hm and "layer" in hm:
            hm["rung"] = int(hm["layer"])
        if "head" not in hm:
            if "local_head" in hm:
                hm["head"] = int(hm["local_head"])
            elif "head_idx" in hm:
                hm["head"] = int(hm["head_idx"])
        head_meta.append(hm)

    tiers_present: List[str] = []
    if full_coords:
        tiers_present.append("full")
    if tiera_coords:
        tiers_present.append("tierA")

    return {
        "n_heads": inferred_n,
        "head_meta": head_meta,
        "tiers_present": tiers_present,
        "full": full_coords,
        "tierA": tiera_coords,
        "_heads_path": str(hpath.resolve()),
    }


def load_mesh_rung_shard(
    mesh_dir: PathLike,
    rung: int,
    map_location: str = "cpu",
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Memory-safe single-rung compiled Mesh shard loader (NEVER loads other rungs!)."""
    mdir = Path(mesh_dir)
    if manifest is None and (mdir / "manifest.json").is_file():
        manifest = load_mesh_manifest(mdir)

    rung_idx = int(rung)
    if isinstance(manifest, dict) and "n_rungs" in manifest:
        n_r = int(manifest["n_rungs"])
        if not (0 <= rung_idx < n_r):
            raise IndexError(f"rung={rung_idx} out of range [0, {n_r})")

    rung_files = _discover_mesh_rung_files(mdir, manifest)
    shard_path = rung_files.get(rung_idx)
    if shard_path is None or not shard_path.is_file():
        found = None
        for cand in (
            mdir / f"mesh_rung_{rung_idx:02d}.pt",
            mdir / f"mesh_rung_{rung_idx:03d}.pt",
            mdir / f"mesh_rung_{rung_idx}.pt",
        ):
            if cand.is_file():
                found = cand
                break
        if found is None:
            raise FileNotFoundError(
                f"Compiled mesh rung shard not found for rung {rung_idx} in {mdir}"
            )
        shard_path = found

    raw = _safe_torch_load(shard_path, map_location=map_location)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in rung shard {shard_path}, got {type(raw).__name__}")

    full_raw = _extract_tier_dict(raw, "full")
    tiera_raw = _extract_tier_dict(raw, "tierA")

    full_coords: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().cpu().float().reshape(-1) for k, v in full_raw.items() if v.ndim == 1}
        if full_raw
        else None
    )
    tiera_coords: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().cpu().float().reshape(-1) for k, v in tiera_raw.items() if v.ndim == 1}
        if tiera_raw
        else None
    )

    # Ensure top-level route scalars (if stored outside tier dict) are cleanly attached to `full`
    if full_coords is not None:
        for rk in ROUTE_REQUIRED_SCALARS:
            if rk not in full_coords and isinstance(raw.get(rk), torch.Tensor):
                full_coords[rk] = raw[rk].detach().cpu().float().reshape(-1)

    f1, f2 = _extract_route_facets(raw)

    # Infer M and d dynamically
    M = None
    ref_blk = full_coords or tiera_coords or {}
    for k in SWITCH_REQUIRED_COORDS + ROUTE_REQUIRED_SCALARS:
        if k in ref_blk:
            M = int(ref_blk[k].numel())
            break
    if M is None and ref_blk:
        M = int(next(iter(ref_blk.values())).numel())
    if M is None and f1 is not None:
        M = int(f1.shape[0])
    if M is None and isinstance(manifest, dict) and "n_neurons_per_rung" in manifest:
        M = int(manifest["n_neurons_per_rung"])
    if M is None or M <= 0:
        raise ValueError(f"Unable to infer switch count M from {shard_path}")

    d = int(f1.shape[1]) if (f1 is not None and f1.ndim == 2) else (
        int(manifest["hidden_size"]) if (isinstance(manifest, dict) and "hidden_size" in manifest) else None
    )

    tiers_present: List[str] = []
    if full_coords:
        tiers_present.append("full")
    if tiera_coords:
        tiers_present.append("tierA")

    out: Dict[str, Any] = {
        "rung_idx": rung_idx,
        "block_type": str(raw.get("block_type", "unknown")),
        "n_neurons_per_rung": M,
        "hidden_size": d,
        "tiers_present": tiers_present,
        "full": full_coords,
        "tierA": tiera_coords,
        "h_facet_route1_fp16": f1,
        "h_facet_route2_fp16": f2,
        "_shard_path": str(shard_path.resolve()),
    }
    return out


# =============================================================================
# 2. Single-Head Mesh Query (Pure-Weight Coords + Percentiles + Optional Tree)
# =============================================================================
def _extract_head_tree_neighborhood(
    head_global_idx: int,
    tree_dir: Optional[PathLike],
    head_skeleton: Optional[Union[PathLike, Dict[str, Any]]],
    top_k_switches: int = 16,
    top_k_peer_heads: int = 8,
    _tree_heads_shard: Optional[Dict[str, Any]] = None,
    _head_skel_loaded: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Memory-safe head neighborhood reader built on `whole_tree/tree_mesh_api.py`.

    Reads ONLY the compact `heads_*.pt` shard and/or `head_static_skeleton.json` (never scans all rungs).
    """
    tma = _import_tree_mesh_api()
    out: Dict[str, Any] = {}

    heads_shard = _tree_heads_shard
    if heads_shard is None and tree_dir is not None:
        t_manifest = tma.load_whole_tree_manifest(tree_dir)
        heads_shard = tma.load_heads_shard(tree_dir, manifest=t_manifest)

    if heads_shard is not None:
        hdag = _to_float_1d(
            _first_present(heads_shard, ("head_dag_rung_f32", "head_dag_rung", "dag_rung", "dag_rung_f32"))
        )
        if hdag is not None and head_global_idx < hdag.size:
            out["dag_rung"] = float(hdag[head_global_idx])

        def _extract_sparse_sw(r_key: str, i_key: str, v_keys: Sequence[str]) -> List[Dict[str, Any]]:
            hr = heads_shard.get(r_key)
            hi = heads_shard.get(i_key)
            hv = _first_present(heads_shard, v_keys)
            if hr is None or hi is None or hv is None:
                return []
            if head_global_idx >= len(hr):
                return []
            rs = _to_float_1d(hr[head_global_idx])
            idxs = _to_float_1d(hi[head_global_idx])
            vals = _to_float_1d(hv[head_global_idx])
            if rs is None or idxs is None or vals is None:
                return []
            items: List[Dict[str, Any]] = []
            for r_v, i_v, w_v in zip(rs.tolist(), idxs.tolist(), vals.tolist()):
                rr, ii, ww = int(round(r_v)), int(round(i_v)), float(w_v)
                if rr >= 0 and ii >= 0 and math.isfinite(ww) and ww != 0.0:
                    items.append({"rung": rr, "neuron_idx": ii, "weight": ww})
            items.sort(key=lambda x: (-abs(x["weight"]), x["rung"], x["neuron_idx"]))
            return items[:top_k_switches]

        out["upstream_source_switches"] = _extract_sparse_sw(
            "head_src_switch_rungs", "head_src_switch_idx", ("head_src_switch_val",)
        )
        out["upstream_query_switches"] = _extract_sparse_sw(
            "head_qry_switch_rungs", "head_qry_switch_idx", ("head_qry_switch_val",)
        )
        out["downstream_target_switches"] = _extract_sparse_sw(
            "head_to_switch_rungs",
            "head_to_switch_idx",
            ("head_to_switch_total", "head_to_switch_open", "head_to_switch_val"),
        )

    skel = _head_skel_loaded
    if skel is None and head_skeleton is not None:
        skel = tma.load_head_skeleton(head_skeleton)

    if skel is not None:
        skel_info: Dict[str, Any] = {
            "source_path": skel.get("source_path"),
            "selected_k": skel.get("selected_k"),
            "selected_method": skel.get("selected_method"),
        }
        heads_list = skel.get("heads", [])
        if head_global_idx < len(heads_list):
            hm = heads_list[head_global_idx]
            cid = hm.get("cluster_id")
            skel_info["cluster_id"] = int(cid) if cid is not None else None
            if cid is not None and int(cid) in skel.get("cluster_to_heads", {}):
                peers = skel["cluster_to_heads"][int(cid)]
                skel_info["cluster_size"] = len(peers)
                skel_info["cluster_peer_heads"] = [int(p) for p in peers if int(p) != head_global_idx][:top_k_peer_heads]

        sim_mat = skel.get("similarity_matrix")
        if isinstance(sim_mat, np.ndarray) and sim_mat.ndim == 2 and head_global_idx < sim_mat.shape[0]:
            row = sim_mat[head_global_idx].astype(np.float64, copy=True)
            row[head_global_idx] = -np.inf
            order = np.argsort(-row, kind="mergesort")[:top_k_peer_heads]
            skel_info["top_similar_heads"] = [
                {"head_global_idx": int(idx), "similarity": float(row[int(idx)])}
                for idx in order
                if math.isfinite(float(row[int(idx)]))
            ]
        out["head_skeleton"] = skel_info

    return out


def query_head_mesh(
    mesh_dir: PathLike,
    head_global_idx: int,
    tree_dir: Optional[PathLike] = None,
    head_skeleton: Optional[Union[PathLike, Dict[str, Any]]] = None,
    top_k_switches: int = 16,
    top_k_peer_heads: int = 8,
    _manifest: Optional[Dict[str, Any]] = None,
    _heads_data: Optional[Dict[str, Any]] = None,
    _tree_heads_shard: Optional[Dict[str, Any]] = None,
    _head_skel_loaded: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Query complete pure-weight Mesh coordinates (`tierA` + `full` + percentiles) for one head.

    Optionally enriches with connected switch & skeleton neighborhoods from `whole_tree`.
    """
    manifest = _manifest if _manifest is not None else load_mesh_manifest(mesh_dir)
    heads_data = _heads_data if _heads_data is not None else load_mesh_heads(mesh_dir, manifest=manifest)

    n_heads = int(heads_data["n_heads"])
    gid = int(head_global_idx)
    if not (0 <= gid < n_heads):
        raise IndexError(f"head_global_idx={gid} out of range [0, {n_heads})")

    meta = dict(heads_data["head_meta"][gid])
    tier_results: Dict[str, Dict[str, Any]] = {}

    for tier in heads_data["tiers_present"]:
        tblock = heads_data[tier]
        if not isinstance(tblock, dict):
            continue
        coords: Dict[str, float] = {}
        pcts: Dict[str, float] = {}
        for cname, cten in tblock.items():
            arr = _to_float_1d(cten)
            if arr is None or gid >= arr.size:
                continue
            val = float(arr[gid])
            coords[cname] = val
            pcts[cname] = _midrank_percentile(arr, val)

        # Continuous soft shares across the 5 head populations (summing to 1.0)
        soft_shares: Dict[str, float] = {}
        if all(cname in tblock for _, cname in HEAD_BRANCH_SPECS):
            cols = [_to_float_1d(tblock[cname]) for _, cname in HEAD_BRANCH_SPECS]
            s_mat = _continuous_soft_shares(cols)  # (n_heads, 5)
            for b_i, (b_name, _) in enumerate(HEAD_BRANCH_SPECS):
                soft_shares[b_name] = float(s_mat[gid, b_i])

        tier_results[tier] = {
            "coordinates": coords,
            "percentiles": pcts,
            "soft_role_shares": soft_shares,
        }

    result: Dict[str, Any] = {
        "identity": {
            "head_global_idx": gid,
            "rung": meta.get("rung"),
            "kind": meta.get("kind"),
            "head": meta.get("head"),
            "n_heads": n_heads,
            "n_rungs": int(manifest["n_rungs"]),
            "meta": meta,
        },
        "tiers_present": list(heads_data["tiers_present"]),
        "full": tier_results.get("full"),
        "tierA": tier_results.get("tierA"),
    }

    if tree_dir is not None or head_skeleton is not None or _tree_heads_shard is not None or _head_skel_loaded is not None:
        result["connected_switch_neighborhood"] = _extract_head_tree_neighborhood(
            head_global_idx=gid,
            tree_dir=tree_dir,
            head_skeleton=head_skeleton,
            top_k_switches=top_k_switches,
            top_k_peer_heads=top_k_peer_heads,
            _tree_heads_shard=_tree_heads_shard,
            _head_skel_loaded=_head_skel_loaded,
        )

    return result


# =============================================================================
# 3. Single-Switch + Split-Routes Mesh Query (+ Optional Whole-Tree Join)
# =============================================================================
def query_switch_and_routes_mesh(
    mesh_dir: PathLike,
    rung: int,
    neuron_idx: int,
    tree_dir: Optional[PathLike] = None,
    head_skeleton: Optional[Union[PathLike, Dict[str, Any]]] = None,
    include_route_vectors: bool = False,
    top_k_tree: int = 16,
    _manifest: Optional[Dict[str, Any]] = None,
    _rung_shard: Optional[Dict[str, Any]] = None,
    _tree_manifest: Optional[Dict[str, Any]] = None,
    _tree_rung_shard: Optional[Dict[str, Any]] = None,
    _tree_heads_shard: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Query complete pure-weight Mesh coordinates for a switch and its two split routes.

    Memory-safe: loads ONLY rung `rung` shard (never touches other rungs).
    Optionally joins the complete Whole-Tree neighborhood via `tree_mesh_api.query_switch_neighborhood`.
    """
    manifest = _manifest if _manifest is not None else load_mesh_manifest(mesh_dir)
    n_rungs = int(manifest["n_rungs"])
    r = int(rung)
    if not (0 <= r < n_rungs):
        raise IndexError(f"rung={r} out of range [0, {n_rungs})")

    shard = _rung_shard if _rung_shard is not None else load_mesh_rung_shard(mesh_dir, r, manifest=manifest)
    M = int(shard["n_neurons_per_rung"])
    ni = int(neuron_idx)
    if not (0 <= ni < M):
        raise IndexError(f"neuron_idx={ni} out of range [0, {M}) at rung {r}")

    tier_switch: Dict[str, Dict[str, Any]] = {}
    tier_routes: Dict[str, Dict[str, Any]] = {}

    for tier in shard["tiers_present"]:
        tblock = shard[tier]
        if not isinstance(tblock, dict):
            continue

        sw_coords: Dict[str, float] = {}
        sw_pcts: Dict[str, float] = {}
        rt_coords: Dict[str, float] = {}
        rt_pcts: Dict[str, float] = {}

        for cname, cten in tblock.items():
            arr = _to_float_1d(cten)
            if arr is None or ni >= arr.size:
                continue
            val = float(arr[ni])
            pct = _midrank_percentile(arr, val)
            if cname in ROUTE_REQUIRED_SCALARS:
                rt_coords[cname] = val
                rt_pcts[cname] = pct
            else:
                sw_coords[cname] = val
                sw_pcts[cname] = pct

        # Continuous soft branch shares across the 4 switch branches (summing to 1.0)
        soft_shares: Dict[str, float] = {}
        if all(cname in tblock for _, cname in SWITCH_SOFT_BRANCH_SPECS):
            cols = [_to_float_1d(tblock[cname]) for _, cname in SWITCH_SOFT_BRANCH_SPECS]
            s_mat = _continuous_soft_shares(cols)  # (M, 4)
            for b_i, (b_name, _) in enumerate(SWITCH_SOFT_BRANCH_SPECS):
                soft_shares[b_name] = float(s_mat[ni, b_i])

        tier_switch[tier] = {
            "coordinates": sw_coords,
            "within_rung_percentiles": sw_pcts,
            "soft_branch_shares": soft_shares,
        }

        if rt_coords:
            r1_sc = rt_coords.get("r1_cloud_score", float("nan"))
            r2_sc = rt_coords.get("r2_cloud_score", float("nan"))
            diff_sc = rt_coords.get("r1_minus_r2_cloud_score", float("nan"))
            r1_is_cloud = bool(math.isfinite(diff_sc) and diff_sc >= 0.0) if math.isfinite(diff_sc) else bool(r1_sc >= r2_sc)
            cloud_route = "route1" if r1_is_cloud else "route2"
            path_route = "route2" if r1_is_cloud else "route1"
            tier_routes[tier] = {
                "r1_cloud_score": r1_sc,
                "r2_cloud_score": r2_sc,
                "r1_minus_r2_cloud_score": diff_sc,
                "within_rung_percentiles": rt_pcts,
                "cloud_side_route": cloud_route,
                "path_side_route": path_route,
                "cloud_side_score": r1_sc if r1_is_cloud else r2_sc,
                "path_side_score": r2_sc if r1_is_cloud else r1_sc,
                "route_split_gap": abs(diff_sc) if math.isfinite(diff_sc) else float("nan"),
            }

    # Primary route summary (prefer `full`, fallback to `tierA`)
    primary_tier = "full" if "full" in tier_routes else (next(iter(tier_routes.keys()), None))
    primary_rt = dict(tier_routes[primary_tier]) if primary_tier is not None else {}

    # Route facet geometry (unit vectors optional)
    f1, f2 = shard.get("h_facet_route1_fp16"), shard.get("h_facet_route2_fp16")
    has_vecs = isinstance(f1, torch.Tensor) and isinstance(f2, torch.Tensor) and ni < f1.shape[0] and ni < f2.shape[0]
    facet_info: Dict[str, Any] = {
        "has_route_vectors": bool(has_vecs),
        "hidden_size": int(f1.shape[1]) if has_vecs else shard.get("hidden_size"),
    }
    if has_vecs:
        v1 = f1[ni].detach().cpu().float().numpy()
        v2 = f2[ni].detach().cpu().float().numpy()
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        cos12 = float(np.dot(v1, v2) / (n1 * n2 + 1e-12)) if (n1 > 0.0 and n2 > 0.0) else float("nan")
        facet_info["route1_norm"] = n1
        facet_info["route2_norm"] = n2
        facet_info["route1_route2_cos"] = cos12
        if include_route_vectors:
            u1 = (v1 / max(n1, 1e-12)).astype(np.float32)
            u2 = (v2 / max(n2, 1e-12)).astype(np.float32)
            facet_info["route1_unit_vec"] = u1.tolist()
            facet_info["route2_unit_vec"] = u2.tolist()
            if primary_rt.get("cloud_side_route") == "route1":
                facet_info["cloud_route_unit_vec"] = facet_info["route1_unit_vec"]
                facet_info["path_route_unit_vec"] = facet_info["route2_unit_vec"]
            elif primary_rt.get("cloud_side_route") == "route2":
                facet_info["cloud_route_unit_vec"] = facet_info["route2_unit_vec"]
                facet_info["path_route_unit_vec"] = facet_info["route1_unit_vec"]

    result: Dict[str, Any] = {
        "identity": {
            "rung": r,
            "neuron_idx": ni,
            "global_neuron_idx": int(r * M + ni),
            "block_type": shard.get("block_type", "unknown"),
            "n_rungs": n_rungs,
            "n_neurons_per_rung": M,
            "early_end": int(manifest["early_end"]),
            "depth_band": "early" if r < int(manifest["early_end"]) else "late",
        },
        "tiers_present": list(shard["tiers_present"]),
        "switch": {
            "full": tier_switch.get("full"),
            "tierA": tier_switch.get("tierA"),
        },
        "split_routes": {
            "primary_tier": primary_tier,
            "cloud_side_route": primary_rt.get("cloud_side_route"),
            "path_side_route": primary_rt.get("path_side_route"),
            "r1_cloud_score": primary_rt.get("r1_cloud_score"),
            "r2_cloud_score": primary_rt.get("r2_cloud_score"),
            "r1_minus_r2_cloud_score": primary_rt.get("r1_minus_r2_cloud_score"),
            "route_split_gap": primary_rt.get("route_split_gap"),
            "full": tier_routes.get("full"),
            "tierA": tier_routes.get("tierA"),
            "facets": facet_info,
        },
    }

    if tree_dir is not None:
        tma = _import_tree_mesh_api()
        result["whole_tree_neighborhood"] = tma.query_switch_neighborhood(
            tree_dir=tree_dir,
            rung=r,
            neuron_idx=ni,
            top_k=top_k_tree,
            head_skeleton=head_skeleton,
            include_facet_vectors=include_route_vectors,
            _rung_shard=_tree_rung_shard,
            _heads_shard=_tree_heads_shard,
            _manifest=_tree_manifest,
        )

    return result


# =============================================================================
# 4. Streaming Mesh Branch Rankings & Continuous Soft Shares (< 100 MiB RAM!)
# =============================================================================
def _deterministic_top_k_indices(arr: np.ndarray, k: int) -> np.ndarray:
    """Return exact deterministic top-k indices sorted descending with tie-break by index."""
    n = arr.size
    k_eff = min(max(0, int(k)), n)
    if k_eff == 0:
        return np.empty(0, dtype=np.int64)
    # Replace NaNs with -inf so they never rank above finite entries
    safe = np.where(np.isfinite(arr), arr, -np.inf)
    order = np.argsort(-safe, kind="mergesort")[:k_eff]
    return order.astype(np.int64)


def get_mesh_branches(
    mesh_dir: PathLike,
    top_k_heads: int = 16,
    top_k_switches_per_rung: int = 64,
    tier: str = "full",
    include_full_soft_shares: bool = False,
) -> Dict[str, Any]:
    """Stream 1 rung shard at a time (< 100 MiB RAM) and return pure-weight Mesh branch rankings.

    Returns continuous pure-weight rankings for all head & switch Mesh populations:
      - Heads: `cloud_memory_heads`, `open_copy_heads`, `placeholder_heads`,
               `control_bus_heads`, `entity_bookmark_heads`
      - Switches: `act1_entity_cloud_switches`, `act2_assoc_exit_cloud_switches`,
                  `strong_reasoning_path_switches`, `flex_open_path_switches`,
                  `top_dual_route_shared_switches`
      - Continuous soft branch shares summing to `1.0` (zero arbitrary hard cutoffs!).
    """
    manifest = load_mesh_manifest(mesh_dir)
    n_rungs = int(manifest["n_rungs"])
    early_end = int(manifest["early_end"])

    # --- 1) Heads (single small shard) ---
    heads_data = load_mesh_heads(mesh_dir, manifest=manifest)
    n_heads = int(heads_data["n_heads"])
    h_block = _get_tier_block_from_loaded(heads_data, tier)
    head_meta = heads_data["head_meta"]

    head_cols: List[np.ndarray] = []
    head_pcts: Dict[str, np.ndarray] = {}
    for _, cname in HEAD_BRANCH_SPECS:
        if cname not in h_block:
            raise KeyError(f"Missing head coordinate {cname!r} in tier {tier!r}")
        arr = _to_float_1d(h_block[cname])
        head_cols.append(arr)
        head_pcts[cname] = _midrank_percentiles_vec(arr)

    head_soft_mat = _continuous_soft_shares(head_cols)  # (n_heads, 5)
    head_soft_sum_err = float(np.max(np.abs(head_soft_mat.sum(axis=1) - 1.0))) if n_heads > 0 else 0.0
    head_mean_shares = {
        b_name: float(np.mean(head_soft_mat[:, b_i]))
        for b_i, (b_name, _) in enumerate(HEAD_BRANCH_SPECS)
    }

    head_rankings: Dict[str, List[Dict[str, Any]]] = {}
    for b_i, (b_name, cname) in enumerate(HEAD_BRANCH_SPECS):
        arr = head_cols[b_i]
        pcts = head_pcts[cname]
        top_idx = _deterministic_top_k_indices(arr, top_k_heads)
        entries: List[Dict[str, Any]] = []
        for rank_pos, gid in enumerate(top_idx.tolist()):
            hm = head_meta[gid]
            entries.append(
                {
                    "rank": rank_pos + 1,
                    "head_global_idx": int(gid),
                    "rung": hm.get("rung"),
                    "kind": hm.get("kind"),
                    "head": hm.get("head"),
                    "score": float(arr[gid]),
                    "percentile": float(pcts[gid]),
                    "soft_role_share": float(head_soft_mat[gid, b_i]),
                    "soft_role_shares": {
                        bn: float(head_soft_mat[gid, j])
                        for j, (bn, _) in enumerate(HEAD_BRANCH_SPECS)
                    },
                }
            )
        head_rankings[b_name] = entries

    # --- 2) Switches (strictly streamed 1 rung shard at a time!) ---
    all_sw_specs = SWITCH_SOFT_BRANCH_SPECS + (DUAL_ROUTE_SWITCH_SPEC,)
    sw_by_rung: Dict[str, Dict[int, List[Dict[str, Any]]]] = {b_name: {} for b_name, _ in all_sw_specs}
    sw_top_overall: Dict[str, List[Dict[str, Any]]] = {b_name: [] for b_name, _ in all_sw_specs}
    sw_mean_shares_by_rung: Dict[int, Dict[str, float]] = {}
    sw_soft_shares_by_rung: Optional[Dict[int, np.ndarray]] = {} if include_full_soft_shares else None

    sw_global_share_accum = np.zeros(len(SWITCH_SOFT_BRANCH_SPECS), dtype=np.float64)
    total_switches = 0
    sw_soft_sum_max_err = 0.0
    M_seen = manifest.get("n_neurons_per_rung")
    d_seen = manifest.get("hidden_size")

    for r in range(n_rungs):
        shard = load_mesh_rung_shard(mesh_dir, r, manifest=manifest)
        M = int(shard["n_neurons_per_rung"])
        M_seen = M if M_seen is None else M_seen
        if d_seen is None and shard.get("hidden_size") is not None:
            d_seen = int(shard["hidden_size"])
        s_block = _get_tier_block_from_loaded(shard, tier)

        soft_cols: List[np.ndarray] = []
        sw_arrs: Dict[str, np.ndarray] = {}
        sw_pcts: Dict[str, np.ndarray] = {}
        for _, cname in SWITCH_SOFT_BRANCH_SPECS:
            if cname not in s_block:
                raise KeyError(f"Missing switch coordinate {cname!r} at rung {r} in tier {tier!r}")
            arr = _to_float_1d(s_block[cname])
            soft_cols.append(arr)
            sw_arrs[cname] = arr
            sw_pcts[cname] = _midrank_percentiles_vec(arr)

        dual_cname = DUAL_ROUTE_SWITCH_SPEC[1]
        if dual_cname not in s_block:
            raise KeyError(f"Missing switch coordinate {dual_cname!r} at rung {r} in tier {tier!r}")
        dual_arr = _to_float_1d(s_block[dual_cname])
        sw_arrs[dual_cname] = dual_arr
        sw_pcts[dual_cname] = _midrank_percentiles_vec(dual_arr)

        r1m2_arr = _to_float_1d(s_block.get("r1_minus_r2_cloud_score"))

        sw_soft_mat = _continuous_soft_shares(soft_cols)  # (M, 4)
        if M > 0:
            sw_soft_sum_max_err = max(
                sw_soft_sum_max_err,
                float(np.max(np.abs(sw_soft_mat.sum(axis=1) - 1.0))),
            )
            sw_global_share_accum += sw_soft_mat.astype(np.float64).sum(axis=0)
            total_switches += M

        sw_mean_shares_by_rung[r] = {
            b_name: float(np.mean(sw_soft_mat[:, b_i])) if M > 0 else 0.0
            for b_i, (b_name, _) in enumerate(SWITCH_SOFT_BRANCH_SPECS)
        }
        if sw_soft_shares_by_rung is not None:
            sw_soft_shares_by_rung[r] = sw_soft_mat

        for b_name, cname in all_sw_specs:
            arr = sw_arrs[cname]
            pcts = sw_pcts[cname]
            top_idx = _deterministic_top_k_indices(arr, top_k_switches_per_rung)
            entries: List[Dict[str, Any]] = []
            for rank_pos, ni in enumerate(top_idx.tolist()):
                r1m2_v = float(r1m2_arr[ni]) if (r1m2_arr is not None and ni < r1m2_arr.size) else float("nan")
                entry: Dict[str, Any] = {
                    "rank_in_rung": rank_pos + 1,
                    "rung": r,
                    "neuron_idx": int(ni),
                    "score": float(arr[ni]),
                    "within_rung_percentile": float(pcts[ni]),
                    "soft_branch_shares": {
                        bn: float(sw_soft_mat[ni, j])
                        for j, (bn, _) in enumerate(SWITCH_SOFT_BRANCH_SPECS)
                    },
                }
                if math.isfinite(r1m2_v):
                    entry["r1_minus_r2_cloud_score"] = r1m2_v
                    entry["cloud_side_route"] = "route1" if r1m2_v >= 0.0 else "route2"
                entries.append(entry)

            sw_by_rung[b_name][r] = entries
            # Streaming top-K merge across rungs (keeps bounded RAM!)
            merged = sw_top_overall[b_name] + entries
            merged.sort(key=lambda e: (-e["score"], e["rung"], e["neuron_idx"]))
            sw_top_overall[b_name] = merged[: max(1, int(top_k_switches_per_rung))]

        del shard, s_block, soft_cols, sw_arrs, sw_pcts, sw_soft_mat
        gc.collect()

    sw_global_mean_shares = {
        b_name: float(sw_global_share_accum[b_i] / max(1, total_switches))
        for b_i, (b_name, _) in enumerate(SWITCH_SOFT_BRANCH_SPECS)
    }

    result: Dict[str, Any] = {
        "mesh_dir": str(Path(mesh_dir).resolve()),
        "tier": tier,
        "n_rungs": n_rungs,
        "n_neurons_per_rung": int(M_seen) if M_seen is not None else 0,
        "total_switches": total_switches,
        "n_heads": n_heads,
        "hidden_size": int(d_seen) if d_seen is not None else None,
        "early_end": early_end,
        # 5 Head populations
        "cloud_memory_heads": head_rankings["cloud_memory_heads"],
        "open_copy_heads": head_rankings["open_copy_heads"],
        "placeholder_heads": head_rankings["placeholder_heads"],
        "control_bus_heads": head_rankings["control_bus_heads"],
        "entity_bookmark_heads": head_rankings["entity_bookmark_heads"],
        # 5 Switch populations
        "act1_entity_cloud_switches": {
            "by_rung": sw_by_rung["act1_entity_cloud_switches"],
            "top_overall": sw_top_overall["act1_entity_cloud_switches"],
        },
        "act2_assoc_exit_cloud_switches": {
            "by_rung": sw_by_rung["act2_assoc_exit_cloud_switches"],
            "top_overall": sw_top_overall["act2_assoc_exit_cloud_switches"],
        },
        "strong_reasoning_path_switches": {
            "by_rung": sw_by_rung["strong_reasoning_path_switches"],
            "top_overall": sw_top_overall["strong_reasoning_path_switches"],
        },
        "flex_open_path_switches": {
            "by_rung": sw_by_rung["flex_open_path_switches"],
            "top_overall": sw_top_overall["flex_open_path_switches"],
        },
        "top_dual_route_shared_switches": {
            "by_rung": sw_by_rung["top_dual_route_shared_switches"],
            "top_overall": sw_top_overall["top_dual_route_shared_switches"],
        },
        # Continuous soft branch shares (exact sum == 1.0, zero arbitrary hard cutoffs)
        "soft_shares": {
            "head_role_names": [b_name for b_name, _ in HEAD_BRANCH_SPECS],
            "head_mean_shares": head_mean_shares,
            "head_soft_sum_max_err": head_soft_sum_err,
            "head_soft_shares": head_soft_mat if include_full_soft_shares else None,
            "switch_branch_names": [b_name for b_name, _ in SWITCH_SOFT_BRANCH_SPECS],
            "switch_global_mean_shares": sw_global_mean_shares,
            "switch_mean_shares_by_rung": sw_mean_shares_by_rung,
            "switch_soft_sum_max_err": sw_soft_sum_max_err,
            "switch_soft_shares_by_rung": sw_soft_shares_by_rung,
        },
    }
    return result


# =============================================================================
# 5. Deterministic Q-Equivariant Split-Route Subspace Builder (For Cale!)
# =============================================================================
def _build_split_route_subspaces_from_tensors(
    f_r1: torch.Tensor,
    f_r2: torch.Tensor,
    r1_minus_r2_cloud: torch.Tensor,
    dual_strength: torch.Tensor,
    rung_idx: int,
    k_sub: int = 32,
    top_dual_frac: float = 0.25,
) -> Dict[str, Any]:
    """Exact pure-weight, zero-random-seed, Q-equivariant covariance-difference subspace builder.

    Computes `C_diff = (Fc^T Fc - Fp^T Fp) / K` in float64 where:
      - `Fc` are the weighted unit Cloud-side route facets of the top pure-weight dual-route switches
      - `Fp` are the weighted unit Path-side route facets of the exact same dual-route switches
    Properties:
      - Exact shared-highway cancellation (any common offset cancels identically in `Fc^T Fc - Fp^T Fp`).
      - Exact `Q`-equivariance: rotating `h -> Q h` rotates `U_cloud -> Q U_cloud` and `U_path -> Q U_path`.
      - Exact swap mirror symmetry: swapping Cloud <-> Path swaps `U_cloud <-> U_path`.
      - Guaranteed orthonormality (`U_cloud^T U_cloud == I`, `U_path^T U_path == I`) and exact
        mutual orthogonality (`U_cloud^T U_path == 0`).
      - Plus deterministic zero-seed orthogonal control basis `U_ctrl` orthogonal to `[U_cloud, U_path]`.
    """
    if int(k_sub) < 1:
        raise ValueError(f"k_sub must be >= 1, got {k_sub}")
    if not (0.0 < float(top_dual_frac) <= 1.0):
        raise ValueError(f"top_dual_frac must be in (0, 1], got {top_dual_frac}")
    if f_r1.ndim != 2 or f_r2.ndim != 2 or f_r1.shape != f_r2.shape:
        raise ValueError(f"Invalid route facet shapes: f_r1={tuple(f_r1.shape)}, f_r2={tuple(f_r2.shape)}")

    M, d = int(f_r1.shape[0]), int(f_r1.shape[1])
    k_eff = min(int(k_sub), max(1, d // 4), max(1, M // 2))
    n_dual = min(M, max(k_eff * 2, int(round(float(top_dual_frac) * M))))

    ds_np = dual_strength.detach().cpu().float().numpy().reshape(-1)
    order = np.argsort(-ds_np, kind="mergesort")[:n_dual]
    dual_idx = torch.tensor(order, dtype=torch.long)

    r1_hat = F.normalize(f_r1.detach().cpu().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r2_hat = F.normalize(f_r2.detach().cpu().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r1_is_cloud = (r1_minus_r2_cloud.detach().cpu().float().index_select(0, dual_idx) >= 0.0).unsqueeze(1)

    f_cloud = torch.where(r1_is_cloud, r1_hat, r2_hat)
    f_path = torch.where(r1_is_cloud, r2_hat, r1_hat)
    w = dual_strength.detach().cpu().float().index_select(0, dual_idx).clamp_min(1e-8).sqrt().unsqueeze(1)

    Fc = (f_cloud * w).double()
    Fp = (f_path * w).double()

    inv_k = 1.0 / max(1.0, float(n_dual))
    C_diff = (Fc.T @ Fc - Fp.T @ Fp) * inv_k
    C_diff = 0.5 * (C_diff + C_diff.T)
    evals, evecs = torch.linalg.eigh(C_diff)  # ascending eigenvalues

    U_cloud_d = evecs[:, -k_eff:].flip(dims=[1])  # (d, k_eff) float64, descending positive evals
    U_path_d = evecs[:, :k_eff]                   # (d, k_eff) float64, most negative evals
    cloud_evals = evals[-k_eff:].flip(dims=[0])
    path_evals = -evals[:k_eff]

    # Deterministic zero-seed orthogonal control basis strictly orthogonal to [U_cloud, U_path]
    Q_both = torch.cat([U_cloud_d, U_path_d], dim=1)  # (d, 2*k_eff) orthonormal
    if d >= 3 * k_eff:
        i_idx = torch.arange(d, dtype=torch.float64).unsqueeze(1)
        n_cand = min(d, max(k_eff + 16, 3 * k_eff + 8))
        j_idx = torch.arange(n_cand, dtype=torch.float64).unsqueeze(0) + 1.0 + float(int(rung_idx) * 5)
        B_det = torch.cos(math.pi * (i_idx + 0.5) * j_idx / float(d))
        B_perp = B_det - Q_both @ (Q_both.T @ B_det)
        col_norms = B_perp.norm(dim=0)
        keep = torch.argsort(col_norms, descending=True)[:k_eff]
        Q_ctrl, _ = torch.linalg.qr(B_perp[:, keep], mode="reduced")
        # Re-orthogonalize once against Q_both for tight float64 precision
        Q_ctrl = Q_ctrl - Q_both @ (Q_both.T @ Q_ctrl)
        Q_ctrl, _ = torch.linalg.qr(Q_ctrl, mode="reduced")
        U_ctrl = Q_ctrl[:, :k_eff].float().contiguous()
    else:
        U_ctrl = torch.zeros((d, 0), dtype=torch.float32)

    U_cloud = U_cloud_d.float().contiguous()
    U_path = U_path_d.float().contiguous()

    eye_k = torch.eye(k_eff, dtype=torch.float32)
    orth_cloud_err = float((U_cloud.T @ U_cloud - eye_k).abs().max().item())
    orth_path_err = float((U_path.T @ U_path - eye_k).abs().max().item())
    cross_cloud_path_err = float((U_cloud.T @ U_path).abs().max().item())

    return {
        "rung": int(rung_idx),
        "hidden_size": d,
        "k_sub_requested": int(k_sub),
        "k_eff": int(k_eff),
        "n_dual": int(n_dual),
        "top_dual_frac": float(top_dual_frac),
        "U_cloud": U_cloud,
        "U_path": U_path,
        "U_ctrl": U_ctrl,
        "dual_idx": dual_idx,
        "cloud_evals": cloud_evals.float().contiguous(),
        "path_evals": path_evals.float().contiguous(),
        "cloud_pos_eval_sum": float(cloud_evals.clamp_min(0.0).sum().item()),
        "path_neg_eval_sum": float(path_evals.clamp_min(0.0).sum().item()),
        "orth_cloud_err": orth_cloud_err,
        "orth_path_err": orth_path_err,
        "cross_cloud_path_err": cross_cloud_path_err,
    }


def get_split_route_subspace(
    mesh_dir: PathLike,
    rung: int,
    k_sub: int = 32,
    top_dual_frac: float = 0.25,
    tier: str = "full",
    _manifest: Optional[Dict[str, Any]] = None,
    _rung_shard: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build deterministic, zero-random-seed, Q-equivariant `(U_cloud, U_path)` highway subspaces for `rung`.

    Memory-safe: loads ONLY rung `rung` shard. Ready for surgical route detachment in Cale:
        `h_detached = h - (h @ U_cloud) @ U_cloud.T`
    """
    manifest = _manifest if _manifest is not None else load_mesh_manifest(mesh_dir)
    r = int(rung)
    shard = _rung_shard if _rung_shard is not None else load_mesh_rung_shard(mesh_dir, r, manifest=manifest)
    f_r1 = shard.get("h_facet_route1_fp16")
    f_r2 = shard.get("h_facet_route2_fp16")
    if f_r1 is None or f_r2 is None:
        raise KeyError(f"Route facet tensors missing in rung {r} shard ({shard.get('_shard_path')}).")

    s_block = _get_tier_block_from_loaded(shard, tier)
    r1m2 = s_block.get("r1_minus_r2_cloud_score")
    dstr = s_block.get("is_dual_route_strength")
    if r1m2 is None or dstr is None:
        raise KeyError(
            f"Missing split-route coordinates ('r1_minus_r2_cloud_score' / 'is_dual_route_strength') "
            f"at rung {r} in tier {tier!r}."
        )

    out = _build_split_route_subspaces_from_tensors(
        f_r1=f_r1,
        f_r2=f_r2,
        r1_minus_r2_cloud=r1m2,
        dual_strength=dstr,
        rung_idx=r,
        k_sub=k_sub,
        top_dual_frac=top_dual_frac,
    )
    out["tier"] = tier
    return out


# =============================================================================
# 6. Built-In Self-Test (`--self_test` on Real Shards OR `--synthetic_unit`)
# =============================================================================
def _build_synthetic_mesh_and_tree_fixture(
    tmp_dir: Path,
    use_3digit_rungs: bool = False,
) -> Tuple[Path, Path, Path]:
    """Self-contained deterministic fixture for local Mac API unit smoke testing (zero random seeds!)."""
    mesh_dir = tmp_dir / ("synth_mesh_3d" if use_3digit_rungs else "synth_mesh")
    mesh_dir.mkdir(parents=True, exist_ok=True)
    n_rungs, M, n_heads, d = 4, 64, 16, 32
    early_end = int(round(0.625 * n_rungs))

    h_idx = torch.arange(n_heads, dtype=torch.float32)
    h_full = {
        "cloud_memory_score": torch.sin(0.61 * h_idx + 0.13) + 0.02 * h_idx,
        "open_copy_score": torch.cos(0.57 * h_idx + 0.21) - 0.015 * h_idx,
        "placeholder_score": -torch.sin(0.53 * h_idx + 0.37) + 0.01 * h_idx,
        "entity_bookmark_score": torch.sin(0.41 * h_idx + 0.43) + 0.012 * h_idx,
        "control_bus_score": torch.cos(0.49 * h_idx + 0.59) - 0.011 * h_idx,
        "enc_vs_open_score": torch.sin(0.61 * h_idx + 0.13) - torch.cos(0.57 * h_idx + 0.21) + 0.03 * h_idx,
        "enc_vs_placeholder_score": torch.sin(0.61 * h_idx + 0.13) + torch.sin(0.53 * h_idx + 0.37) + 0.02 * h_idx,
        "enc_vs_reas_score": torch.sin(0.61 * h_idx + 0.13) - torch.sin(1.17 * h_idx + 0.05) + 0.02 * h_idx,
    }
    h_tierA = {k: v * 0.92 + 0.01 for k, v in h_full.items()}
    head_meta = [
        {
            "global_idx": i,
            "head_global_idx": i,
            "rung": i // 4,
            "kind": "full_attention" if (i // 4) == (n_rungs - 1) else "deltanet",
            "head": i % 4,
            "skel_cluster_id": i % 3,
        }
        for i in range(n_heads)
    ]
    torch.save({"head_meta": head_meta, "full": h_full, "tierA": h_tierA}, mesh_dir / "mesh_heads.pt")

    rungs_meta: List[Dict[str, Any]] = []
    idx_m = torch.arange(M, dtype=torch.float32).unsqueeze(1)
    idx_k = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    for r in range(n_rungs):
        m_1d = torch.arange(M, dtype=torch.float32) + 0.037 * r
        c_sc = torch.linspace(-1.2, 1.2, M) + 0.07 * torch.sin(0.29 * m_1d + 0.1 * r)
        a1_sc = c_sc + 0.05 * torch.cos(0.31 * m_1d)
        a2_sc = c_sc - 0.04 * torch.sin(0.23 * m_1d)
        sp_sc = -c_sc + 0.03 * torch.cos(0.19 * m_1d)
        fp_sc = -0.85 * c_sc + 0.06 * torch.sin(0.41 * m_1d)
        rt_sc = torch.linspace(-0.9, 0.9, M) + 0.04 * torch.cos(0.17 * m_1d + 0.2 * r)
        d_str = rt_sc.abs() + 0.15 + 0.001 * torch.arange(M, dtype=torch.float32)

        r_full = {
            "act1_entity_cloud_score": a1_sc,
            "act2_assoc_exit_cloud_score": a2_sc,
            "cloud_unified_score": c_sc,
            "strong_path_score": sp_sc,
            "flex_open_path_score": fp_sc,
            "path_vs_cloud_score": -c_sc,
            "door_cloud_vs_path_score": 0.5 * c_sc + 0.02 * torch.sin(0.5 * m_1d),
            "is_dual_route_strength": d_str,
            "r1_cloud_score": 0.5 + 0.5 * rt_sc,
            "r2_cloud_score": 0.5 - 0.5 * rt_sc,
            "r1_minus_r2_cloud_score": rt_sc,
        }
        r_tierA = {k: v * 0.91 + 0.005 for k, v in r_full.items()}

        # Clean orthogonal Cloud (dims 0..7) vs Path (dims 8..15) route facets + shared offset (dim 16)
        raw_c = torch.sin(0.31 * (idx_m + 1.0 + 0.1 * r) * (idx_k + 1.0))
        raw_c = F.normalize(raw_c - raw_c.mean(dim=0, keepdim=True), p=2, dim=-1)
        raw_p = torch.cos(0.27 * (idx_m + 1.0 + 0.1 * r) * (idx_k + 1.0))
        raw_p = F.normalize(raw_p - raw_p.mean(dim=0, keepdim=True), p=2, dim=-1)
        f_c = torch.zeros((M, d), dtype=torch.float32)
        f_p = torch.zeros((M, d), dtype=torch.float32)
        f_c[:, :8] = raw_c
        f_p[:, 8:16] = raw_p
        f_c[:, 16] = 0.45
        f_p[:, 16] = 0.45
        r1_mask = (rt_sc >= 0.0).unsqueeze(1)
        f1 = torch.where(r1_mask, f_c, f_p).half()
        f2 = torch.where(r1_mask, f_p, f_c).half()

        sf = f"mesh_rung_{r:03d}.pt" if use_3digit_rungs else f"mesh_rung_{r:02d}.pt"
        torch.save(
            {
                "rung_idx": r,
                "block_type": "full_attention" if r == n_rungs - 1 else "linear_attention",
                "full": r_full,
                "tierA": r_tierA,
                "h_facet_route1_fp16": f1,
                "h_facet_route2_fp16": f2,
            },
            mesh_dir / sf,
        )
        rungs_meta.append({"rung": r, "shard_file": sf})

    manifest = {
        "model_path": "synthetic_mesh_api_unit_test",
        "n_rungs": n_rungs,
        "n_neurons_per_rung": M,
        "n_heads": n_heads,
        "hidden_size": d,
        "early_end": early_end,
        "zero_external_text": True,
        "zero_arbitrary_constants": True,
        "zero_random_seeds": True,
        "tf32_disabled": True,
        "tierA_only_available": True,
        "heads_file": "mesh_heads.pt",
        "rungs": rungs_meta,
    }
    _atomic_json_save(manifest, mesh_dir / "manifest.json")

    # Matching minimal Whole-Tree + Head Skeleton fixture (to verify cross-join with tree_mesh_api)
    tree_dir = tmp_dir / "synth_tree"
    tree_dir.mkdir(parents=True, exist_ok=True)
    tree_rungs_meta = []
    for r in range(n_rungs):
        dag = torch.linspace(r * 0.8 + 0.05, r * 0.8 + 0.75, M, dtype=torch.float32)
        t_shard: Dict[str, Any] = {
            "rung_idx": r,
            "block_type": "full_attention" if r == n_rungs - 1 else "linear_attention",
            "dag_rung_f32": dag,
            "neuron_write_energy_f32": torch.linspace(0.2, 2.0, M, dtype=torch.float32),
            "neuron_write_rms_f32": torch.linspace(0.1, 1.0, M, dtype=torch.float32),
            "neuron_open_rate_f32": torch.linspace(0.1, 0.9, M, dtype=torch.float32),
            "neuron_cone_cohesion_f32": torch.linspace(0.4, 0.95, M, dtype=torch.float32),
            "neuron_regime_energy_frac_f32": torch.tensor([[0.4, 0.3, 0.25, 0.05]] * M, dtype=torch.float32),
            "neuron_route1_mass_f32": torch.full((M,), 0.5, dtype=torch.float32),
            "neuron_route_cos_f32": torch.full((M,), 0.2, dtype=torch.float32),
        }
        if r > 0:
            t_shard["skip_total_parent_rungs"] = torch.zeros((M, 2), dtype=torch.int16)
            t_shard["skip_total_parent_idx"] = torch.stack(
                [torch.arange(M, dtype=torch.int32), (torch.arange(M, dtype=torch.int32) + 1) % M], dim=1
            )
            t_shard["skip_total_parent_val"] = torch.full((M, 2), 0.25, dtype=torch.float32)
        sf_t = f"rung_{r:02d}.pt"
        torch.save(t_shard, tree_dir / sf_t)
        tree_rungs_meta.append({"rung": r, "shard_file": sf_t})

    src_r = torch.zeros((n_heads, 4), dtype=torch.int16)
    src_i = torch.arange(4, dtype=torch.int32).unsqueeze(0).expand(n_heads, 4).clone()
    src_v = torch.full((n_heads, 4), 0.3, dtype=torch.float32)
    torch.save(
        {
            "head_meta": head_meta,
            "head_dag_rung_f32": torch.linspace(0.2, 3.2, n_heads, dtype=torch.float32),
            "head_src_switch_rungs": src_r,
            "head_src_switch_idx": src_i,
            "head_src_switch_val": src_v,
            "head_qry_switch_rungs": src_r,
            "head_qry_switch_idx": src_i,
            "head_qry_switch_val": src_v * 0.8,
            "head_to_switch_rungs": torch.full((n_heads, 4), n_rungs - 1, dtype=torch.int16),
            "head_to_switch_idx": src_i,
            "head_to_switch_total": src_v * 0.9,
        },
        tree_dir / "heads_16.pt",
    )
    _atomic_json_save(
        {
            "n_rungs": n_rungs,
            "n_neurons_per_rung": M,
            "n_heads": n_heads,
            "heads_file": "heads_16.pt",
            "rungs": tree_rungs_meta,
        },
        tree_dir / "manifest.json",
    )

    skel_path = tmp_dir / "head_static_skeleton.json"
    _atomic_json_save(
        {
            "n_heads": n_heads,
            "heads": head_meta,
            "unsupervised_clustering": {
                "selected_k": 3,
                "cluster_ids": [i % 3 for i in range(n_heads)],
            },
        },
        skel_path,
    )
    return mesh_dir, tree_dir, skel_path


def run_self_test(
    mesh_dir: Optional[PathLike] = None,
    tree_dir: Optional[PathLike] = None,
    skeleton_path: Optional[PathLike] = None,
    allow_synthetic_unit: bool = False,
    out_json: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Run comprehensive invariant self-tests on real compiled shards or `--synthetic_unit` fixture."""
    tmp_ctx = None
    is_synthetic = False
    if mesh_dir is None:
        if not allow_synthetic_unit:
            raise ValueError(
                "Pass --mesh_dir to test real compiled Mesh Map shards (or --synthetic_unit for local Mac smoke test)."
            )
        tmp_ctx = tempfile.TemporaryDirectory(prefix="mesh_map_api_test_")
        mesh_dir, tree_dir, skeleton_path = _build_synthetic_mesh_and_tree_fixture(
            Path(tmp_ctx.name), use_3digit_rungs=False
        )
        is_synthetic = True

    try:
        mdir = Path(mesh_dir)
        manifest = load_mesh_manifest(mdir)
        n_rungs = int(manifest["n_rungs"])
        M_manifest = int(manifest["n_neurons_per_rung"])
        n_heads = int(manifest["n_heads"])
        d_manifest = int(manifest["hidden_size"])
        assert n_rungs >= 1 and M_manifest >= 1 and n_heads >= 1 and d_manifest >= 1

        # 1) Verify mesh_heads.pt size (< 80 MiB), zero NaNs/Infs, and required coordinates
        heads_data = load_mesh_heads(mdir, manifest=manifest)
        hpath = Path(heads_data["_heads_path"])
        max_shard_mb = hpath.stat().st_size / (1024.0 * 1024.0)
        assert heads_data["n_heads"] == n_heads

        total_nans = 0
        total_infs = 0
        head_unique_frac: Dict[str, Dict[str, float]] = {}
        for tier in heads_data["tiers_present"]:
            tblock = heads_data[tier]
            head_unique_frac[tier] = {}
            for cname in HEAD_REQUIRED_COORDS:
                assert cname in tblock, f"Missing head coord {tier}.{cname}"
                arr = _to_float_1d(tblock[cname])
                assert arr.size == n_heads
                total_nans += int(np.isnan(arr).sum())
                total_infs += int(np.isinf(arr).sum())
                head_unique_frac[tier][cname] = round(float(np.unique(arr).size / max(1, n_heads)), 4)

        # 2) Stream ALL rung shards 1 at a time: check size < 80 MiB, zero NaNs/Infs, unique_frac > 0.95
        rung_min_unique: Dict[str, Dict[str, float]] = {}
        for r in range(n_rungs):
            shard = load_mesh_rung_shard(mdir, r, manifest=manifest)
            spath = Path(shard["_shard_path"])
            rmb = spath.stat().st_size / (1024.0 * 1024.0)
            max_shard_mb = max(max_shard_mb, rmb)
            M = int(shard["n_neurons_per_rung"])
            assert M == M_manifest, f"Rung {r} M={M} != manifest M={M_manifest}"

            for tier in shard["tiers_present"]:
                tblock = shard[tier]
                rung_min_unique.setdefault(tier, {})
                for cname in SWITCH_REQUIRED_COORDS + ROUTE_REQUIRED_SCALARS:
                    if tier == "tierA" and cname in ROUTE_REQUIRED_SCALARS and cname not in tblock:
                        continue
                    assert cname in tblock, f"Missing rung {r} coord {tier}.{cname}"
                    arr = _to_float_1d(tblock[cname])
                    assert arr.size == M
                    total_nans += int(np.isnan(arr).sum())
                    total_infs += int(np.isinf(arr).sum())
                    uf = float(np.unique(arr).size / max(1, M))
                    rung_min_unique[tier][cname] = round(min(rung_min_unique[tier].get(cname, 1.0), uf), 4)

            f1 = shard["h_facet_route1_fp16"]
            f2 = shard["h_facet_route2_fp16"]
            assert f1 is not None and f2 is not None, f"Missing route facet vectors at rung {r}"
            assert tuple(f1.shape) == (M, d_manifest) and tuple(f2.shape) == (M, d_manifest)
            f1_f, f2_f = f1.float(), f2.float()
            total_nans += int(torch.isnan(f1_f).sum().item()) + int(torch.isnan(f2_f).sum().item())
            total_infs += int(torch.isinf(f1_f).sum().item()) + int(torch.isinf(f2_f).sum().item())
            del shard, f1, f2, f1_f, f2_f
            gc.collect()

        assert max_shard_mb < 80.0, f"Shard cap violated: {max_shard_mb:.3f} MiB >= 80 MiB"
        assert total_nans == 0 and total_infs == 0, f"Found NaNs={total_nans}, Infs={total_infs}"

        primary_tier = "full" if "full" in rung_min_unique else heads_data["tiers_present"][0]
        primary_min_unique = min(
            rung_min_unique[primary_tier]["cloud_unified_score"],
            rung_min_unique[primary_tier]["path_vs_cloud_score"],
        )
        assert primary_min_unique > 0.95, f"Primary unique_frac too low: {primary_min_unique}"

        # 3) Test `query_head_mesh` on sample heads
        sample_heads = sorted(set([0, n_heads // 2, n_heads - 1]))
        head_soft_max_err = 0.0
        for gid in sample_heads:
            hq = query_head_mesh(
                mdir,
                gid,
                tree_dir=tree_dir,
                head_skeleton=skeleton_path,
                _manifest=manifest,
                _heads_data=heads_data,
            )
            tb = hq[primary_tier]
            assert tb is not None
            for k in HEAD_REQUIRED_COORDS:
                assert math.isfinite(tb["coordinates"][k])
                assert 0.0 <= tb["percentiles"][k] <= 1.0
            s_sum = sum(tb["soft_role_shares"].values())
            head_soft_max_err = max(head_soft_max_err, abs(s_sum - 1.0))
            if tree_dir is not None or skeleton_path is not None:
                assert "connected_switch_neighborhood" in hq
        assert head_soft_max_err < 1e-5, f"Head soft role shares sum err={head_soft_max_err}"

        # 4) Test `query_switch_and_routes_mesh` on sample rungs
        sample_rungs = sorted(set([0, n_rungs // 2, n_rungs - 1]))
        sw_query_checks: Dict[str, Any] = {}
        for r in sample_rungs:
            ni = min(1, M_manifest - 1)
            sq = query_switch_and_routes_mesh(
                mdir,
                r,
                ni,
                tree_dir=tree_dir,
                head_skeleton=skeleton_path,
                include_route_vectors=True,
                _manifest=manifest,
            )
            sw_tb = sq["switch"][primary_tier]
            assert sw_tb is not None
            for k in SWITCH_REQUIRED_COORDS:
                assert math.isfinite(sw_tb["coordinates"][k])
                assert 0.0 <= sw_tb["within_rung_percentiles"][k] <= 1.0
            s_sum = sum(sw_tb["soft_branch_shares"].values())
            assert abs(s_sum - 1.0) < 1e-5, f"Switch soft share sum={s_sum} at rung {r}"

            rt = sq["split_routes"]
            assert rt["cloud_side_route"] in ("route1", "route2")
            assert rt["path_side_route"] in ("route1", "route2")
            assert rt["cloud_side_route"] != rt["path_side_route"]
            u1 = np.asarray(rt["facets"]["route1_unit_vec"], dtype=np.float64)
            u2 = np.asarray(rt["facets"]["route2_unit_vec"], dtype=np.float64)
            assert abs(float(np.linalg.norm(u1)) - 1.0) < 1e-4
            assert abs(float(np.linalg.norm(u2)) - 1.0) < 1e-4
            if tree_dir is not None:
                assert "whole_tree_neighborhood" in sq
            sw_query_checks[f"rung_{r:02d}"] = {
                "neuron_idx": ni,
                "cloud_side_route": rt["cloud_side_route"],
                "route_split_gap": round(float(rt["route_split_gap"]), 5),
                "has_whole_tree_join": "whole_tree_neighborhood" in sq,
            }

        # 5) Test streaming `get_mesh_branches`
        branches = get_mesh_branches(
            mdir,
            top_k_heads=min(8, n_heads),
            top_k_switches_per_rung=min(16, M_manifest),
            tier=primary_tier,
        )
        for hkey, _ in HEAD_BRANCH_SPECS:
            assert len(branches[hkey]) == min(8, n_heads)
        for skey, _ in SWITCH_SOFT_BRANCH_SPECS + (DUAL_ROUTE_SWITCH_SPEC,):
            assert len(branches[skey]["by_rung"]) == n_rungs
            assert len(branches[skey]["top_overall"]) > 0

        ss = branches["soft_shares"]
        assert ss["head_soft_sum_max_err"] < 1e-5
        assert ss["switch_soft_sum_max_err"] < 1e-5
        assert abs(sum(ss["head_mean_shares"].values()) - 1.0) < 1e-5
        assert abs(sum(ss["switch_global_mean_shares"].values()) - 1.0) < 1e-5
        for r in range(n_rungs):
            assert abs(sum(ss["switch_mean_shares_by_rung"][r].values()) - 1.0) < 1e-5

        # 6) Test `get_split_route_subspace` on sample rungs (determinism, orthonormality, U_cloud^T U_path == 0)
        sub_k = min(8, max(1, d_manifest // 4))
        subspace_checks: Dict[str, Any] = {}
        max_orth_err = 0.0
        max_cross_err = 0.0
        max_det_diff = 0.0
        for r in sample_rungs:
            sub_a = get_split_route_subspace(mdir, r, k_sub=sub_k, top_dual_frac=0.25, tier=primary_tier, _manifest=manifest)
            sub_b = get_split_route_subspace(mdir, r, k_sub=sub_k, top_dual_frac=0.25, tier=primary_tier, _manifest=manifest)
            det_c = float((sub_a["U_cloud"] - sub_b["U_cloud"]).abs().max().item())
            det_p = float((sub_a["U_path"] - sub_b["U_path"]).abs().max().item())
            max_det_diff = max(max_det_diff, det_c, det_p)
            assert det_c == 0.0 and det_p == 0.0, f"Non-deterministic subspace at rung {r}: {det_c}, {det_p}"

            Uc, Up, Uctrl = sub_a["U_cloud"], sub_a["U_path"], sub_a["U_ctrl"]
            k_eff = int(sub_a["k_eff"])
            eye_k = torch.eye(k_eff, dtype=torch.float32)
            oc = float((Uc.T @ Uc - eye_k).abs().max().item())
            op = float((Up.T @ Up - eye_k).abs().max().item())
            cp = float((Uc.T @ Up).abs().max().item())
            max_orth_err = max(max_orth_err, oc, op)
            max_cross_err = max(max_cross_err, cp)
            if Uctrl.shape[1] == k_eff:
                octrl = float((Uctrl.T @ Uctrl - eye_k).abs().max().item())
                cc_ctrl = float((Uc.T @ Uctrl).abs().max().item())
                cp_ctrl = float((Up.T @ Uctrl).abs().max().item())
                max_orth_err = max(max_orth_err, octrl)
                max_cross_err = max(max_cross_err, cc_ctrl, cp_ctrl)
            assert max_orth_err < 1e-5, f"Orthonormality failed at rung {r}: {max_orth_err}"
            assert max_cross_err < 1e-5, f"Mutual orthogonality failed at rung {r}: {max_cross_err}"
            subspace_checks[f"rung_{r:02d}"] = {
                "k_eff": k_eff,
                "n_dual": int(sub_a["n_dual"]),
                "orth_cloud_err": round(oc, 8),
                "orth_path_err": round(op, 8),
                "cross_cloud_path_err": round(cp, 8),
                "cloud_pos_eval_sum": round(float(sub_a["cloud_pos_eval_sum"]), 6),
                "path_neg_eval_sum": round(float(sub_a["path_neg_eval_sum"]), 6),
            }

        # 7) Extra unit checks in synthetic mode: exact Q-equivariance + 3-digit >99-layer shard discovery
        q_equiv_max_err = None
        three_digit_ok = None
        if is_synthetic and tmp_ctx is not None:
            # Verify exact Q-equivariance of C_diff subspaces under a deterministic orthogonal rotation Q
            r0_shard = load_mesh_rung_shard(mdir, 0, manifest=manifest)
            f1_0 = r0_shard["h_facet_route1_fp16"].float()
            f2_0 = r0_shard["h_facet_route2_fp16"].float()
            r1m2_0 = r0_shard["full"]["r1_minus_r2_cloud_score"]
            dstr_0 = r0_shard["full"]["is_dual_route_strength"]
            idx_d = torch.arange(d_manifest, dtype=torch.float64)
            A_mat = torch.sin(0.37 * (idx_d.unsqueeze(1) + 1.0) * (idx_d.unsqueeze(0) + 1.0)) + torch.eye(d_manifest, dtype=torch.float64)
            Q_orth, _ = torch.linalg.qr(A_mat)
            Q_f = Q_orth.float()
            sub_orig = _build_split_route_subspaces_from_tensors(f1_0, f2_0, r1m2_0, dstr_0, 0, k_sub=sub_k, top_dual_frac=0.25)
            sub_rot = _build_split_route_subspaces_from_tensors(
                f1_0 @ Q_f.T, f2_0 @ Q_f.T, r1m2_0, dstr_0, 0, k_sub=sub_k, top_dual_frac=0.25
            )
            Pc_orig = sub_orig["U_cloud"] @ sub_orig["U_cloud"].T
            Pc_rot = sub_rot["U_cloud"] @ sub_rot["U_cloud"].T
            Pp_orig = sub_orig["U_path"] @ sub_orig["U_path"].T
            Pp_rot = sub_rot["U_path"] @ sub_rot["U_path"].T
            q_err_c = float((Pc_rot - Q_f @ Pc_orig @ Q_f.T).abs().max().item())
            q_err_p = float((Pp_rot - Q_f @ Pp_orig @ Q_f.T).abs().max().item())
            q_equiv_max_err = max(q_err_c, q_err_p)
            assert q_equiv_max_err < 1e-4, f"Q-equivariance failed: {q_equiv_max_err}"

            # Verify 3-digit `mesh_rung_000.pt` discovery (both with and without manifest `rungs` list)
            mdir_3d, _, _ = _build_synthetic_mesh_and_tree_fixture(Path(tmp_ctx.name), use_3digit_rungs=True)
            m3 = load_mesh_manifest(mdir_3d)
            sh3 = load_mesh_rung_shard(mdir_3d, 0, manifest=m3)
            assert sh3["_shard_path"].endswith("mesh_rung_000.pt")
            # Also verify glob fallback when manifest omits `rungs`
            m3_no_list = dict(m3)
            m3_no_list.pop("rungs", None)
            sh3_glob = load_mesh_rung_shard(mdir_3d, 3, manifest=m3_no_list)
            assert sh3_glob["_shard_path"].endswith("mesh_rung_003.pt")
            three_digit_ok = True

        report: Dict[str, Any] = {
            "pass_all": True,
            "synthetic_unit_mode": is_synthetic,
            "mesh_dir": str(mdir.resolve()),
            "n_rungs": n_rungs,
            "n_neurons_per_rung": M_manifest,
            "total_switches": n_rungs * M_manifest,
            "n_heads": n_heads,
            "hidden_size": d_manifest,
            "early_end": int(manifest["early_end"]),
            "tiers_present": list(heads_data["tiers_present"]),
            "max_shard_mb": round(max_shard_mb, 3),
            "shard_cap_ok": bool(max_shard_mb < 80.0),
            "total_nans": total_nans,
            "total_infs": total_infs,
            "primary_switch_min_unique_frac": round(primary_min_unique, 4),
            "head_soft_sum_max_err": float(ss["head_soft_sum_max_err"]),
            "switch_soft_sum_max_err": float(ss["switch_soft_sum_max_err"]),
            "head_mean_soft_shares": {k: round(v, 4) for k, v in ss["head_mean_shares"].items()},
            "switch_global_mean_soft_shares": {k: round(v, 4) for k, v in ss["switch_global_mean_shares"].items()},
            "subspace_det_diff": max_det_diff,
            "subspace_orth_max_err": round(max_orth_err, 8),
            "subspace_cross_max_err": round(max_cross_err, 8),
            "q_equiv_max_err": round(q_equiv_max_err, 8) if q_equiv_max_err is not None else None,
            "three_digit_shard_discovery_ok": three_digit_ok,
            "sample_switch_queries": sw_query_checks,
            "sample_subspace_checks": subspace_checks,
        }

        if out_json:
            _atomic_json_save(report, out_json)
        print(json.dumps(report, indent=2))
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Weight Unified Mesh Map Plug-and-Play API")
    ap.add_argument("--self_test", action="store_true", help="Run invariant verification self-test")
    ap.add_argument("--mesh_dir", default=None, help="Path to compiled Mesh Map directory (manifest.json + mesh_heads.pt + mesh_rung_XX.pt)")
    ap.add_argument("--tree_dir", default=None, help="Optional Whole-Tree directory to verify cross-join queries")
    ap.add_argument("--skeleton", default=None, help="Optional head_static_skeleton.json/.pt for head queries")
    ap.add_argument("--out_json", default=None, help="Optional path to save self-test report JSON")
    ap.add_argument(
        "--synthetic_unit",
        action="store_true",
        help="Run local Mac API smoke test on an in-memory temporary fixture",
    )
    args = ap.parse_args()
    if args.self_test:
        run_self_test(
            mesh_dir=args.mesh_dir,
            tree_dir=args.tree_dir,
            skeleton_path=args.skeleton,
            allow_synthetic_unit=args.synthetic_unit,
            out_json=args.out_json,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
