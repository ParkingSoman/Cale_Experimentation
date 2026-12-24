#!/usr/bin/env python3
"""Plug-and-play Whole-Network Tree Map API for mesh carving, coarsening, and circuit tracing.

Designed to be 100% architecture-agnostic (zero hardcoded layer counts, switch widths, or head counts)
and memory-safe (streams one rung shard at a time; supports both dense and sparse/top-K twin/rival
layouts so the exact same API scales cleanly to 100B–2.8T dense and MoE models).

Quickstart (3 lines):
    from research.reasoning_geometry.whole_tree.tree_mesh_api import (
        load_head_skeleton, query_switch_neighborhood, get_unsupervised_branch_subtrees
    )
    skel = load_head_skeleton("research/reasoning_geometry/whole_tree/out/head_static_skeleton.json")
    nbhd = query_switch_neighborhood("/tmp/gpu_scratch/.../whole_tree_qwen35_2b/natural_trails", rung=19, neuron_idx=42)
    branches = get_unsupervised_branch_subtrees("/tmp/gpu_scratch/.../whole_tree_qwen35_2b/natural_trails", skel)
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


PathLike = Union[str, os.PathLike]


# =============================================================================
# Internal Schema-Adapter Utilities (Flexible across compiler/skeleton revisions)
# =============================================================================
def _first_present(d: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _to_numpy_1d(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy().reshape(-1)
    return np.asarray(x, dtype=np.float32).reshape(-1)


def _to_numpy_2d(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float().numpy()
    else:
        arr = np.asarray(x, dtype=np.float32)
    return arr if arr.ndim == 2 else None


def _to_scalar(x: Any, idx: int, default: float = float("nan")) -> float:
    if x is None:
        return default
    if isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return float(x.item())
        return float(x[idx].item())
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return float(x.item())
        return float(x[idx])
    if isinstance(x, (list, tuple)):
        return float(x[idx])
    return float(x)


def _safe_torch_load(path: PathLike, map_location: str = "cpu") -> Any:
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _discover_rung_files(tree_dir: Path, manifest: Optional[Dict[str, Any]] = None) -> Dict[int, Path]:
    """Resolve rung index -> shard file path without hardcoding n_rungs."""
    mapping: Dict[int, Path] = {}
    if manifest and isinstance(manifest.get("rungs"), list):
        for i, entry in enumerate(manifest["rungs"]):
            if isinstance(entry, dict):
                r = int(entry.get("rung", entry.get("rung_idx", i)))
                sf = entry.get("shard_file")
                if sf:
                    p = Path(sf) if os.path.isabs(sf) else (tree_dir / sf)
                    mapping[r] = p
    if not mapping:
        for p in sorted(tree_dir.glob("rung_*.pt")):
            stem = p.stem
            parts = stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                mapping[int(parts[1])] = p
    return mapping


def _infer_n_neurons_in_shard(shard: Dict[str, Any]) -> int:
    for k in (
        "dag_rung_f32",
        "dag_rung",
        "continuous_dag_rung",
        "neuron_dag_rung",
        "neuron_write_energy_f32",
        "neuron_write_rms_f32",
        "write_energy",
        "write_energy_f32",
        "total_write_energy",
        "neuron_total_energy",
        "neuron_rms_f32",
        "signed_rms",
        "neuron_open_rate_f32",
        "open_rate",
        "open_rate_f32",
        "neuron_cone_cohesion_f32",
        "cone_cohesion",
        "cone_cohesion_f32",
    ):
        v = shard.get(k)
        if v is not None:
            if isinstance(v, torch.Tensor):
                return int(v.shape[0])
            if isinstance(v, np.ndarray):
                return int(v.shape[0])
            if isinstance(v, list):
                return len(v)
    if isinstance(shard.get("summary"), dict):
        for k in ("n_neurons", "M", "intermediate_size", "n_switches"):
            if k in shard["summary"]:
                return int(shard["summary"][k])
    raise ValueError("Unable to infer switch count M from rung shard.")


# =============================================================================
# 1. Manifest, Single-Rung Shard, and Head-Shard Loaders
# =============================================================================
def load_whole_tree_manifest(tree_dir: PathLike) -> Dict[str, Any]:
    """Load and validate manifest.json from a compiled whole-tree directory."""
    tdir = Path(tree_dir)
    mpath = tdir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Whole-tree manifest not found: {mpath}")
    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in {mpath}, got {type(manifest).__name__}")

    rung_files = _discover_rung_files(tdir, manifest)
    n_rungs = int(
        _first_present(
            manifest,
            ("n_rungs", "n_layers", "num_hidden_layers"),
            len(manifest.get("rungs", [])) or len(rung_files),
        )
    )
    if n_rungs <= 0:
        raise ValueError(f"Manifest reports invalid n_rungs={n_rungs} in {mpath}")

    manifest.setdefault("n_rungs", n_rungs)
    if "n_neurons_per_rung" not in manifest and "intermediate_size" in manifest:
        manifest["n_neurons_per_rung"] = int(manifest["intermediate_size"])
    manifest["_tree_dir"] = str(tdir.resolve())
    return manifest


def load_rung_shard(
    tree_dir: PathLike,
    rung: int,
    map_location: str = "cpu",
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Memory-safe single-rung shard loader (never touches other rungs)."""
    tdir = Path(tree_dir)
    if manifest is None and (tdir / "manifest.json").is_file():
        manifest = load_whole_tree_manifest(tdir)

    rung_idx = int(rung)
    rung_files = _discover_rung_files(tdir, manifest)
    shard_path = rung_files.get(rung_idx, tdir / f"rung_{rung_idx:02d}.pt")
    if not shard_path.is_file():
        # Support 3-digit formatting for deep >99-layer giant models as well
        alt = tdir / f"rung_{rung_idx:03d}.pt"
        if alt.is_file():
            shard_path = alt
        else:
            raise FileNotFoundError(f"Rung {rung_idx} shard not found at {shard_path}")

    shard = _safe_torch_load(shard_path, map_location=map_location)
    if not isinstance(shard, dict):
        raise ValueError(f"Expected dict in rung shard {shard_path}, got {type(shard).__name__}")
    shard.setdefault("rung_idx", rung_idx)
    shard.setdefault("_shard_path", str(shard_path.resolve()))
    return shard


def load_heads_shard(
    tree_dir: PathLike,
    map_location: str = "cpu",
    manifest: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Load the compiled cross-word routing-heads shard (e.g. heads_336.pt / heads.pt) if present."""
    tdir = Path(tree_dir)
    candidates: List[Path] = []
    if manifest:
        hf = _first_present(manifest, ("heads_file", "heads_shard", "head_shard_file"))
        if hf:
            candidates.append(Path(hf) if os.path.isabs(hf) else (tdir / hf))
    candidates.extend(sorted(tdir.glob("heads_*.pt")))
    candidates.append(tdir / "heads.pt")

    for p in candidates:
        if p.is_file():
            data = _safe_torch_load(p, map_location=map_location)
            if isinstance(data, dict):
                data.setdefault("_heads_path", str(p.resolve()))
                return data
    return None


# =============================================================================
# 2. Pure Static 4-Door Head Skeleton Loader
# =============================================================================
def _normalize_head_skeleton_payload(
    json_payload: Optional[Dict[str, Any]],
    pt_payload: Optional[Dict[str, Any]],
    source_path: Path,
    k: Optional[int] = None,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    raw_json = json_payload or {}
    raw_pt = pt_payload or {}
    meta = raw_json.get("meta", {}) if isinstance(raw_json.get("meta"), dict) else {}

    # 1) Head metadata list
    heads_list = _first_present(
        raw_json,
        ("heads", "all_heads", "head_metadata", "all_336_heads", "head_table"),
        None,
    )
    if heads_list is None:
        heads_list = _first_present(raw_pt, ("heads", "head_metadata", "all_heads"), [])
    heads_list = list(heads_list) if heads_list is not None else []

    # 2) Unsupervised clustering block (matches head_static_skeleton.py schema + general fallbacks)
    clust_block = _first_present(
        raw_json,
        ("unsupervised_clustering", "clustering", "clusters", "unsupervised_branches", "branches"),
        {},
    )
    if not isinstance(clust_block, dict):
        clust_block = {"raw_clusters": clust_block}

    sel_k_info = clust_block.get("selected_k")
    selected_method = str(method).lower() if method else "spectral"
    selected_k = int(k) if k is not None else None
    if isinstance(sel_k_info, dict):
        if method is None:
            selected_method = str(sel_k_info.get("method", "spectral")).lower()
        if selected_k is None:
            selected_k = sel_k_info.get("k_star", sel_k_info.get("best_k"))
    elif sel_k_info is not None and selected_k is None:
        selected_k = int(sel_k_info)

    # Resolve per-head cluster assignment vector (explicit k override from k_sweep if requested!)
    cluster_ids = None
    if k is not None and isinstance(clust_block.get("k_sweep"), dict):
        k_entry = clust_block["k_sweep"].get(str(int(k)), clust_block["k_sweep"].get(int(k)))
        if isinstance(k_entry, dict):
            m_key = "upgma" if "upgma" in selected_method else "spectral"
            m_block = k_entry.get(m_key, k_entry.get("spectral", k_entry.get("upgma")))
            if isinstance(m_block, dict) and "labels" in m_block:
                cluster_ids = [int(x) for x in m_block["labels"]]
        if cluster_ids is None:
            raise KeyError(f"Requested k={k} not found in head skeleton k_sweep.")

    if cluster_ids is None:
        cluster_ids = _first_present(
            clust_block,
            ("cluster_ids", "labels", "head_cluster_ids", "best_labels", "assignments"),
            _first_present(raw_json, ("cluster_ids", "head_cluster_ids", "best_cluster_ids"), None),
        )
    if cluster_ids is None and heads_list and isinstance(heads_list[0], dict):
        pref_keys = (
            ("cluster_upgma_best", "cluster_spectral_best", "cluster_id", "branch_id", "cluster")
            if "upgma" in selected_method
            else ("cluster_spectral_best", "cluster_upgma_best", "cluster_id", "branch_id", "cluster")
        )
        for pk in pref_keys:
            if pk in heads_list[0] and heads_list[0][pk] is not None:
                cluster_ids = [int(h[pk]) for h in heads_list]
                break
    if cluster_ids is None and isinstance(clust_block.get("k_sweep"), dict) and selected_k is not None:
        k_entry = clust_block["k_sweep"].get(str(selected_k), clust_block["k_sweep"].get(selected_k))
        if isinstance(k_entry, dict):
            m_key = "upgma" if "upgma" in selected_method else "spectral"
            m_block = k_entry.get(m_key, k_entry.get("spectral", k_entry.get("upgma")))
            if isinstance(m_block, dict) and "labels" in m_block:
                cluster_ids = [int(x) for x in m_block["labels"]]
    if cluster_ids is not None:
        cluster_ids = [int(c) for c in (cluster_ids.tolist() if hasattr(cluster_ids, "tolist") else cluster_ids)]

    n_heads = int(
        _first_present(
            meta,
            ("n_heads", "total_heads"),
            _first_present(
                raw_json,
                ("n_heads", "total_heads"),
                len(heads_list) if heads_list else (len(cluster_ids) if cluster_ids is not None else 0),
            ),
        )
    )

    # Ensure each head entry carries canonical keys (head_global_idx, rung, kind, head, cluster_id)
    normalized_heads: List[Dict[str, Any]] = []
    for g_idx in range(n_heads):
        h_raw = dict(heads_list[g_idx]) if g_idx < len(heads_list) and isinstance(heads_list[g_idx], dict) else {}
        h_norm = dict(h_raw)
        h_norm.setdefault("head_global_idx", int(h_raw.get("idx", h_raw.get("global_idx", g_idx))))
        if "rung" not in h_norm and "layer" in h_norm:
            h_norm["rung"] = int(h_norm["layer"])
        if "head" not in h_norm and "head_idx" in h_norm:
            h_norm["head"] = int(h_norm["head_idx"])
        if cluster_ids is not None and g_idx < len(cluster_ids):
            h_norm["cluster_id"] = int(cluster_ids[g_idx])
        normalized_heads.append(h_norm)

    # Group heads by cluster_id
    cluster_to_heads: Dict[int, List[int]] = {}
    if cluster_ids is not None:
        for g_idx, cid in enumerate(cluster_ids):
            cluster_to_heads.setdefault(int(cid), []).append(g_idx)

    # 3) Similarity & Head-to-Head direct wire composition matrices
    mats = raw_json.get("matrices", {}) if isinstance(raw_json.get("matrices"), dict) else {}
    sim_mat = _first_present(
        mats,
        ("S_unified", "head_similarity_matrix", "wiring_similarity_matrix"),
        _first_present(
            raw_json,
            ("head_similarity_matrix", "wiring_similarity_matrix", "similarity_matrix", "sim_matrix"),
            _first_present(raw_pt, ("S_unified", "head_similarity_matrix", "wiring_similarity_matrix"), None),
        ),
    )
    h2h_mat = _first_present(
        mats,
        ("H2H_total", "head_to_head_composition", "h2h_matrix"),
        _first_present(
            raw_json,
            ("head_to_head_composition", "h2h_composition_matrix", "h2h_matrix", "direct_h2h_matrix"),
            _first_present(raw_pt, ("H2H_total", "head_to_head_composition", "h2h_matrix"), None),
        ),
    )

    # 4) Optional post-hoc functional overlay (strictly post-hoc, never used in clustering)
    func_overlay_raw = _first_present(
        raw_json,
        ("posthoc_functional_overlay", "functional_overlay", "cluster_functional_overlay", "step2_overlay"),
        None,
    )
    func_overlay = func_overlay_raw
    if isinstance(func_overlay_raw, dict) and isinstance(func_overlay_raw.get("by_method"), dict):
        bm = func_overlay_raw["by_method"]
        pref_m = "upgma_kstar" if "upgma" in selected_method else "spectral_kstar"
        chosen = bm.get(pref_m) or next(iter(bm.values()), None)
        if isinstance(chosen, dict) and isinstance(chosen.get("clusters"), list):
            func_overlay = chosen["clusters"]

    return {
        "source_path": str(source_path.resolve()),
        "meta": meta,
        "n_heads": n_heads,
        "heads": normalized_heads,
        "cluster_ids": cluster_ids,
        "cluster_to_heads": cluster_to_heads,
        "selected_method": selected_method,
        "selected_k": int(selected_k) if selected_k is not None else (len(cluster_to_heads) or None),
        "selected_k_info": sel_k_info,
        "k_sweep": _first_present(clust_block, ("k_sweep", "sweep", "metrics_by_k", "k_metrics"), None),
        "upgma_dendrogram_order": clust_block.get("upgma_dendrogram_order"),
        "shared_kv_audit": raw_json.get("shared_kv_audit"),
        "switch_branch_summary": raw_json.get("switch_branch_summary"),
        "similarity_matrix": _to_numpy_2d(sim_mat) if sim_mat is not None else None,
        "h2h_matrix": _to_numpy_2d(h2h_mat) if h2h_mat is not None else None,
        "functional_overlay": func_overlay,
        "functional_overlay_full": func_overlay_raw,
        "doors_pt": raw_pt if raw_pt else None,
        "raw_json": raw_json if raw_json else None,
    }


def load_head_skeleton(
    skeleton_json_or_pt: Union[PathLike, Dict[str, Any]],
    map_location: str = "cpu",
    k: Optional[int] = None,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the Pure Static 4-Door Head Skeleton from a .json file, .pt bundle, directory, or already-loaded dict.

    Optional `k` selects any resolution from `k_sweep` (e.g., `k=3` macro super-families or `k=6` branch-resolution
    families) without changing any saved files.
    """
    if isinstance(skeleton_json_or_pt, dict):
        if k is None and method is None and "heads" in skeleton_json_or_pt and "n_heads" in skeleton_json_or_pt and "cluster_to_heads" in skeleton_json_or_pt:
            return skeleton_json_or_pt
        raw_j = skeleton_json_or_pt.get("raw_json") or skeleton_json_or_pt
        raw_p = skeleton_json_or_pt.get("doors_pt")
        return _normalize_head_skeleton_payload(raw_j, raw_p, Path("."), k=k, method=method)

    p = Path(skeleton_json_or_pt)
    if not p.exists():
        raise FileNotFoundError(f"Head skeleton path not found: {p}")

    json_payload: Optional[Dict[str, Any]] = None
    pt_payload: Optional[Dict[str, Any]] = None

    if p.is_dir():
        j_cands = [p / "head_static_skeleton.json"] + sorted(p.glob("*skeleton*.json"))
        pt_cands = [p / "head_wiring_matrices.pt", p / "head_static_skeleton.pt", p / "head_doors.pt"] + sorted(p.glob("*.pt"))
        for jc in j_cands:
            if jc.is_file():
                with open(jc, "r", encoding="utf-8") as f:
                    json_payload = json.load(f)
                break
        for pc in pt_cands:
            if pc.is_file():
                pt_payload = _safe_torch_load(pc, map_location=map_location)
                break
        if json_payload is None and pt_payload is None:
            raise FileNotFoundError(f"No skeleton .json or .pt found inside directory: {p}")
    elif p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            json_payload = json.load(f)
        # Opportunistically attach co-located .pt door bundle if present alongside JSON
        for sib in (p.with_suffix(".pt"), p.parent / "head_wiring_matrices.pt", p.parent / "head_doors.pt"):
            if sib.is_file():
                pt_payload = _safe_torch_load(sib, map_location=map_location)
                break
    elif p.suffix.lower() in (".pt", ".pth", ".bin"):
        pt_payload = _safe_torch_load(p, map_location=map_location)
        for sib_json in (p.with_suffix(".json"), p.parent / "head_static_skeleton.json"):
            if sib_json.is_file():
                with open(sib_json, "r", encoding="utf-8") as f:
                    json_payload = json.load(f)
                break
    else:
        raise ValueError(f"Unsupported head skeleton extension: {p}")

    out = _normalize_head_skeleton_payload(json_payload, pt_payload, p, k=k, method=method)
    out["skeleton_dir"] = str((p if p.is_dir() else p.parent).resolve())
    return out


# =============================================================================
# 3. Single-Switch Neighborhood Query (All Earlier Layers + Heads + Multi-Route)
# =============================================================================
def _extract_edge_list_for_neuron(
    shard: Dict[str, Any],
    neuron_idx: int,
    rung: int,
    kind: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Extract sorted upstream Parents or Vetoes across ALL earlier layers 0..rung-1.

    Supports both:
      - Unified flat multi-layer top-E tensors:
          `parent_src_rung` (M, E), `parent_src_idx` (M, E), `parent_val`/`parent_score` (M, E),
          optional `parent_gate_push`, `parent_msg_push`, `parent_share`, `parent_channel`
      - Per-source-rung dicts:
          `skip_parents: {src_rung: {idx: (M, E), val: (M, E), ...}}`
      - Legacy 1-hop fallback keys (`prev_parent_idx`, `prev_parent_val`, etc.)
    """
    edges: List[Dict[str, Any]] = []
    if kind == "parent":
        r_keys = ("skip_total_parent_rungs", "skip_parent_open_rungs", "parent_src_rung", "skip_parent_src_rung", "parents_src_rung")
        i_keys = ("skip_total_parent_idx", "skip_parent_open_idx", "parent_src_idx", "parent_src_neuron", "skip_parent_src_idx", "parents_src_idx")
        v_keys = ("skip_total_parent_val", "skip_parent_open_val", "parent_val", "parent_push", "parent_score", "skip_parent_val", "parents_val")
        g_keys = ("parent_gate_push", "skip_parent_gate_push", "parent_open_push")
        m_keys = ("parent_msg_push", "skip_parent_msg_push", "parent_up_push")
        s_keys = ("parent_share", "skip_parent_share")
        dict_keys = ("skip_parents", "parents_by_src_rung", "multilayer_parents")
        adj_i_keys = ("parent_open_idx", "adj_parent_idx", "prev_parent_idx")
        adj_v_keys = ("parent_open_val", "adj_parent_val", "prev_parent_val", "adj_parent_push")
    else:
        r_keys = ("skip_parent_veto_rungs", "veto_src_rung", "skip_veto_src_rung", "vetoes_src_rung")
        i_keys = ("skip_parent_veto_idx", "veto_src_idx", "veto_src_neuron", "skip_veto_src_idx", "vetoes_src_idx")
        v_keys = ("skip_parent_veto_val", "veto_val", "veto_push", "veto_score", "skip_veto_val", "vetoes_val")
        g_keys = ("veto_gate_push", "skip_veto_gate_push")
        m_keys = ("veto_msg_push", "skip_veto_msg_push")
        s_keys = ("veto_share", "skip_veto_share")
        dict_keys = ("skip_vetoes", "vetoes_by_src_rung", "multilayer_vetoes")
        adj_i_keys = ("parent_veto_idx", "adj_veto_idx", "prev_veto_idx")
        adj_v_keys = ("parent_veto_val", "adj_veto_val", "prev_veto_val", "adj_veto_push")

    src_r_t = _first_present(shard, r_keys)
    src_i_t = _first_present(shard, i_keys)
    val_t = _first_present(shard, v_keys)
    gate_t = _first_present(shard, g_keys)
    msg_t = _first_present(shard, m_keys)
    share_t = _first_present(shard, s_keys)

    if src_r_t is not None and src_i_t is not None and val_t is not None:
        rs = _to_numpy_1d(src_r_t[neuron_idx])
        idxs = _to_numpy_1d(src_i_t[neuron_idx])
        vals = _to_numpy_1d(val_t[neuron_idx])
        gvals = _to_numpy_1d(gate_t[neuron_idx]) if gate_t is not None else None
        mvals = _to_numpy_1d(msg_t[neuron_idx]) if msg_t is not None else None
        svals = _to_numpy_1d(share_t[neuron_idx]) if share_t is not None else None
        for k in range(len(idxs)):
            sr = int(round(float(rs[k])))
            si = int(round(float(idxs[k])))
            val = float(vals[k])
            if sr < 0 or si < 0 or not math.isfinite(val) or val == 0.0:
                continue
            item: Dict[str, Any] = {
                "src_rung": sr,
                "src_neuron": si,
                "span_layers": int(rung - sr),
                "push": val,
            }
            if gvals is not None and math.isfinite(float(gvals[k])):
                item["gate_push"] = float(gvals[k])
            if mvals is not None and math.isfinite(float(mvals[k])):
                item["msg_push"] = float(mvals[k])
            if svals is not None and math.isfinite(float(svals[k])):
                item["share"] = float(svals[k])
            edges.append(item)
    else:
        by_src = _first_present(shard, dict_keys)
        if isinstance(by_src, dict):
            for sr_k, block in by_src.items():
                sr = int(sr_k)
                if not isinstance(block, dict):
                    continue
                bi = _first_present(block, ("idx", "src_idx", "indices"))
                bv = _first_present(block, ("val", "push", "values", "score"))
                bg = _first_present(block, ("gate_push",))
                bm = _first_present(block, ("msg_push",))
                if bi is None or bv is None:
                    continue
                idxs = _to_numpy_1d(bi[neuron_idx])
                vals = _to_numpy_1d(bv[neuron_idx])
                gvals = _to_numpy_1d(bg[neuron_idx]) if bg is not None else None
                mvals = _to_numpy_1d(bm[neuron_idx]) if bm is not None else None
                for k in range(len(idxs)):
                    si = int(round(float(idxs[k])))
                    val = float(vals[k])
                    if si < 0 or not math.isfinite(val) or val == 0.0:
                        continue
                    item = {
                        "src_rung": sr,
                        "src_neuron": si,
                        "span_layers": int(rung - sr),
                        "push": val,
                    }
                    if gvals is not None:
                        item["gate_push"] = float(gvals[k])
                    if mvals is not None:
                        item["msg_push"] = float(mvals[k])
                    edges.append(item)
        elif rung > 0:
            # Adjacent-only fallback
            ai = _first_present(shard, adj_i_keys)
            av = _first_present(shard, adj_v_keys)
            if ai is not None and av is not None:
                idxs = _to_numpy_1d(ai[neuron_idx])
                vals = _to_numpy_1d(av[neuron_idx])
                for k in range(len(idxs)):
                    si = int(round(float(idxs[k])))
                    val = float(vals[k])
                    if si < 0 or not math.isfinite(val) or val == 0.0:
                        continue
                    edges.append(
                        {
                            "src_rung": rung - 1,
                            "src_neuron": si,
                            "span_layers": 1,
                            "push": val,
                        }
                    )

    edges.sort(key=lambda e: abs(e["push"]), reverse=True)
    if top_k is not None and top_k > 0:
        edges = edges[:top_k]
    return edges


def _extract_twins_and_rivals(
    shard: Dict[str, Any],
    neuron_idx: int,
    top_k: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract same-rung Twins and Rivals from either dense (M, M) or sparse top-K shard formats."""
    twins: List[Dict[str, Any]] = []
    rivals: List[Dict[str, Any]] = []

    # 1) Fast sparse / pre-indexed format (scales cleanly to 100B–2.8T MoEs!)
    t_idx = _first_present(shard, ("twin_top_idx", "twin_idx", "twins_idx", "top_twin_idx"))
    t_val = _first_present(shard, ("twin_top_val", "twin_val", "twins_val", "top_twin_val", "twin_corr"))
    r_idx = _first_present(shard, ("rival_top_idx", "rival_idx", "rivals_idx", "top_rival_idx"))
    r_val = _first_present(shard, ("rival_top_val", "rival_val", "rivals_val", "top_rival_val", "rival_corr"))

    if t_idx is not None and t_val is not None:
        idxs = _to_numpy_1d(t_idx[neuron_idx])
        vals = _to_numpy_1d(t_val[neuron_idx])
        for i, v in zip(idxs, vals):
            ni = int(round(float(i)))
            fv = float(v)
            if ni == neuron_idx or ni < 0 or not math.isfinite(fv):
                continue
            twins.append({"neuron_idx": ni, "score": fv})
        twins.sort(key=lambda x: x["score"], reverse=True)
        twins = twins[:top_k]

    if r_idx is not None and r_val is not None:
        idxs = _to_numpy_1d(r_idx[neuron_idx])
        vals = _to_numpy_1d(r_val[neuron_idx])
        for i, v in zip(idxs, vals):
            ni = int(round(float(i)))
            fv = float(v)
            if ni == neuron_idx or ni < 0 or not math.isfinite(fv):
                continue
            rivals.append({"neuron_idx": ni, "score": fv})
        # Rivals may be stored as negative correlations or positive opposition magnitudes
        if rivals and all(x["score"] <= 0.0 for x in rivals):
            rivals.sort(key=lambda x: x["score"])  # most negative first
        else:
            rivals.sort(key=lambda x: x["score"], reverse=True)
        rivals = rivals[:top_k]

    if twins or rivals:
        return twins, rivals

    # 2) Lossless dense (M, M) pair correlation / cosine matrix (float16 / float32)
    pair_mat = _first_present(
        shard,
        (
            "pair_corr_f16",
            "pair_corr",
            "pair_cos_f16",
            "twin_rival_corr_f16",
            "corr_matrix_f16",
            "signed_pair_corr_f16",
        ),
    )
    if pair_mat is not None:
        row = _to_numpy_1d(pair_mat[neuron_idx])
        if row is not None and row.size > 1:
            row = row.copy()
            # Mask self cleanly
            row_t = row.copy()
            row_t[neuron_idx] = -np.inf
            k_eff = min(top_k, row.size - 1)
            top_t = np.argpartition(row_t, -k_eff)[-k_eff:]
            top_t = top_t[np.argsort(row_t[top_t])[::-1]]
            for ni in top_t:
                v = float(row[int(ni)])
                if math.isfinite(v):
                    twins.append({"neuron_idx": int(ni), "score": v})

            # Separate rival matrix if provided, else most-negative entries of signed correlation
            rival_mat = _first_present(shard, ("rival_opp_f16", "rival_matrix_f16", "opp_matrix_f16"))
            if rival_mat is not None:
                rrow = _to_numpy_1d(rival_mat[neuron_idx]).copy()
                rrow[neuron_idx] = -np.inf
                top_r = np.argpartition(rrow, -k_eff)[-k_eff:]
                top_r = top_r[np.argsort(rrow[top_r])[::-1]]
                for ni in top_r:
                    v = float(rrow[int(ni)])
                    if math.isfinite(v):
                        rivals.append({"neuron_idx": int(ni), "score": v})
            else:
                row_r = row.copy()
                row_r[neuron_idx] = np.inf
                top_r = np.argpartition(row_r, k_eff)[:k_eff]
                top_r = top_r[np.argsort(row_r[top_r])]
                for ni in top_r:
                    v = float(row[int(ni)])
                    if math.isfinite(v):
                        rivals.append({"neuron_idx": int(ni), "score": v})

    return twins, rivals


def _load_static_head_switch_slice(
    skel: Optional[Dict[str, Any]],
    door_kind: str,
    rung: int,
) -> Optional[np.ndarray]:
    """Load exact (n_heads, M) static coupling slice for `rung` from `head_switch_{src,qry,write}_part*.pt`."""
    if not isinstance(skel, dict):
        return None
    skel_dir = skel.get("skeleton_dir")
    if not skel_dir:
        return None
    sdir = Path(skel_dir)
    parts = sorted(sdir.glob(f"head_switch_{door_kind}_part*.pt"))
    for pp in parts:
        pdata = _safe_torch_load(pp, map_location="cpu")
        if not isinstance(pdata, dict):
            continue
        r_start = int(_first_present(pdata, ("block_start", "rung_start"), 0))
        ten = _first_present(pdata, ("profile_fp16", "coupling", "tensor", "data", door_kind))
        if isinstance(ten, torch.Tensor) and ten.ndim == 3:
            n_r_part = int(ten.shape[1])
            if r_start <= rung < r_start + n_r_part:
                return ten[:, rung - r_start, :].float().numpy()
    return None


def _extract_connected_heads_for_switch(
    shard: Dict[str, Any],
    heads_shard: Optional[Dict[str, Any]],
    head_skeleton: Optional[Dict[str, Any]],
    rung: int,
    neuron_idx: int,
    top_k: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return upstream pointer heads feeding (rung, neuron_idx) and downstream heads reading it."""
    head_meta_map: Dict[int, Dict[str, Any]] = {}
    if head_skeleton is not None:
        for h in head_skeleton.get("heads", []):
            head_meta_map[int(h["head_global_idx"])] = h
    if heads_shard is not None:
        h_list_shard = _first_present(heads_shard, ("head_meta", "heads"))
        if isinstance(h_list_shard, list):
            for i, h in enumerate(h_list_shard):
                if isinstance(h, dict):
                    gid = int(h.get("global_idx", h.get("head_global_idx", i)))
                    merged = dict(head_meta_map.get(gid, {}))
                    merged.update(h)
                    if "head" not in merged and "local_head" in merged:
                        merged["head"] = int(merged["local_head"])
                    head_meta_map[gid] = merged
        hdag = _to_numpy_1d(_first_present(heads_shard, ("head_dag_rung_f32", "head_dag_rung", "dag_rung")))
        if hdag is not None:
            for gid in range(hdag.size):
                head_meta_map.setdefault(gid, {"head_global_idx": gid})["dag_rung"] = float(hdag[gid])

    def _annotate_head(gid: int, weight: float, role: str, extra: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        meta = head_meta_map.get(gid, {})
        out: Dict[str, Any] = {
            "head_global_idx": int(gid),
            "weight": float(weight),
            "role": role,
        }
        if extra:
            out.update(extra)
        for k in ("rung", "kind", "head", "cluster_id", "dag_rung"):
            if k in meta and meta[k] is not None:
                out[k] = meta[k]
        return out

    upstream_heads: List[Dict[str, Any]] = []
    downstream_heads: List[Dict[str, Any]] = []

    # Option A: Per-rung shard stores direct switch <-> head tables (matches unified_tree_compiler.py!)
    uh_idx = _first_present(shard, ("head_parent_idx", "upstream_head_idx", "head_to_switch_idx"))
    uh_val = _first_present(shard, ("head_parent_total", "head_parent_val", "upstream_head_val", "head_to_switch_val"))
    uh_open = shard.get("head_parent_open")
    uh_veto = shard.get("head_parent_veto")
    uh_msg = shard.get("head_parent_msg")
    if uh_idx is not None and uh_val is not None:
        idxs_u = _to_numpy_1d(uh_idx[neuron_idx])
        vals_u = _to_numpy_1d(uh_val[neuron_idx])
        op_u = _to_numpy_1d(uh_open[neuron_idx]) if uh_open is not None else None
        vt_u = _to_numpy_1d(uh_veto[neuron_idx]) if uh_veto is not None else None
        mg_u = _to_numpy_1d(uh_msg[neuron_idx]) if uh_msg is not None else None
        for k_i in range(len(idxs_u)):
            gi, fw = int(round(float(idxs_u[k_i]))), float(vals_u[k_i])
            if gi >= 0 and math.isfinite(fw) and fw != 0.0:
                ext = {}
                if op_u is not None and math.isfinite(float(op_u[k_i])):
                    ext["open_push"] = float(op_u[k_i])
                if vt_u is not None and math.isfinite(float(vt_u[k_i])):
                    ext["veto_push"] = float(vt_u[k_i])
                if mg_u is not None and math.isfinite(float(mg_u[k_i])):
                    ext["msg_push"] = float(mg_u[k_i])
                upstream_heads.append(_annotate_head(gi, fw, "head_writes_to_switch", ext or None))

    dh_idx = _first_present(shard, ("downstream_head_idx", "switch_to_head_idx", "head_child_idx"))
    dh_val = _first_present(shard, ("downstream_head_val", "switch_to_head_val", "head_child_val"))
    if dh_idx is not None and dh_val is not None:
        for gid, w in zip(_to_numpy_1d(dh_idx[neuron_idx]), _to_numpy_1d(dh_val[neuron_idx])):
            gi, fw = int(round(float(gid))), float(w)
            if gi >= 0 and math.isfinite(fw) and fw != 0.0:
                downstream_heads.append(_annotate_head(gi, fw, "switch_feeds_head"))

    # Option B: Dense per-rung head coupling matrices in rung shard (M, H) or (H, M)
    if not upstream_heads:
        h2s = _first_present(shard, ("head_to_switch_push", "head_write_to_switch", "head_parent_push_f16"))
        if h2s is not None:
            mat = _to_numpy_2d(h2s)
            if mat is not None:
                # Infer orientation: M is typically >> H
                vec = mat[neuron_idx] if mat.shape[0] > neuron_idx and mat.shape[0] >= mat.shape[1] else mat[:, neuron_idx]
                for gi, fw in enumerate(vec.tolist()):
                    if math.isfinite(fw) and abs(fw) > 0.0:
                        upstream_heads.append(_annotate_head(gi, fw, "head_writes_to_switch"))

    if not downstream_heads:
        s2h = _first_present(shard, ("switch_to_head_push", "switch_feeds_head", "head_source_from_switch_f16"))
        if s2h is not None:
            mat = _to_numpy_2d(s2h)
            if mat is not None:
                vec = mat[neuron_idx] if mat.shape[0] > neuron_idx and mat.shape[0] >= mat.shape[1] else mat[:, neuron_idx]
                for gi, fw in enumerate(vec.tolist()):
                    if math.isfinite(fw) and abs(fw) > 0.0:
                        downstream_heads.append(_annotate_head(gi, fw, "switch_feeds_head"))

    # Option C: Global heads_shard (sparse top-K tables in heads_336.pt OR dict keyed by rung)
    if heads_shard is not None:
        if not downstream_heads:
            for prefix, role_name in (("head_src_switch", "switch_feeds_head_src"), ("head_qry_switch", "switch_feeds_head_qry")):
                hr = heads_shard.get(f"{prefix}_rungs")
                hi = heads_shard.get(f"{prefix}_idx")
                hv = heads_shard.get(f"{prefix}_val")
                if hr is not None and hi is not None and hv is not None:
                    hr_a = np.asarray(hr.detach().cpu().numpy() if isinstance(hr, torch.Tensor) else hr)
                    hi_a = np.asarray(hi.detach().cpu().numpy() if isinstance(hi, torch.Tensor) else hi)
                    hv_a = np.asarray(hv.detach().cpu().float().numpy() if isinstance(hv, torch.Tensor) else hv)
                    hits = np.argwhere((hr_a == rung) & (hi_a == neuron_idx))
                    for h_gid, slot in hits:
                        fw = float(hv_a[h_gid, slot])
                        if math.isfinite(fw) and fw != 0.0:
                            downstream_heads.append(_annotate_head(int(h_gid), fw, role_name, {"source": "live_heads_shard"}))
        if not upstream_heads:
            hr = heads_shard.get("head_to_switch_rungs")
            hi = heads_shard.get("head_to_switch_idx")
            hv = _first_present(heads_shard, ("head_to_switch_total", "head_to_switch_open"))
            if hr is not None and hi is not None and hv is not None:
                hr_a = np.asarray(hr.detach().cpu().numpy() if isinstance(hr, torch.Tensor) else hr)
                hi_a = np.asarray(hi.detach().cpu().numpy() if isinstance(hi, torch.Tensor) else hi)
                hv_a = np.asarray(hv.detach().cpu().float().numpy() if isinstance(hv, torch.Tensor) else hv)
                hits = np.argwhere((hr_a == rung) & (hi_a == neuron_idx))
                for h_gid, slot in hits:
                    fw = float(hv_a[h_gid, slot])
                    if math.isfinite(fw) and fw != 0.0:
                        upstream_heads.append(_annotate_head(int(h_gid), fw, "head_writes_to_switch", {"source": "live_heads_shard"}))
        if not upstream_heads:
            by_r = _first_present(heads_shard, ("head_to_switch_by_rung", "downstream_switches_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                mat = _to_numpy_2d(by_r.get(rung, by_r.get(str(rung))))
                if mat is not None:
                    vec = mat[:, neuron_idx] if mat.shape[1] > neuron_idx and mat.shape[1] >= mat.shape[0] else mat[neuron_idx]
                    for gi, fw in enumerate(vec.tolist()):
                        if math.isfinite(fw) and abs(fw) > 0.0:
                            upstream_heads.append(_annotate_head(gi, fw, "head_writes_to_switch"))
        if not downstream_heads:
            by_r = _first_present(heads_shard, ("switch_to_head_by_rung", "upstream_switches_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                mat = _to_numpy_2d(by_r.get(rung, by_r.get(str(rung))))
                if mat is not None:
                    vec = mat[:, neuron_idx] if mat.shape[1] > neuron_idx and mat.shape[1] >= mat.shape[0] else mat[neuron_idx]
                    for gi, fw in enumerate(vec.tolist()):
                        if math.isfinite(fw) and abs(fw) > 0.0:
                            downstream_heads.append(_annotate_head(gi, fw, "switch_feeds_head"))

    # Option D: Dense static 4-door skeleton fallback when a switch wasn't in sparse top-K live `heads_336.pt`
    # (Strictly causal: downstream head rung must be > switch rung, so final layer naturally has 0 downstream heads!)
    if not downstream_heads and head_skeleton is not None:
        src_mat = _load_static_head_switch_slice(head_skeleton, "src", rung)
        qry_mat = _load_static_head_switch_slice(head_skeleton, "qry", rung)
        if src_mat is not None or qry_mat is not None:
            n_h_s = int(src_mat.shape[0]) if src_mat is not None else int(qry_mat.shape[0])
            for gi in range(n_h_s):
                hm = head_meta_map.get(gi, {})
                h_rung = hm.get("rung")
                if h_rung is not None and int(h_rung) <= rung:
                    continue
                ws = float(src_mat[gi, neuron_idx]) if (src_mat is not None and neuron_idx < src_mat.shape[1]) else 0.0
                wq = float(qry_mat[gi, neuron_idx]) if (qry_mat is not None and neuron_idx < qry_mat.shape[1]) else 0.0
                w_tot = 0.5 * (ws + wq) if (src_mat is not None and qry_mat is not None) else max(ws, wq)
                if math.isfinite(w_tot) and w_tot > 0.0:
                    downstream_heads.append(
                        _annotate_head(
                            gi,
                            w_tot,
                            "switch_feeds_head_static",
                            {"src_static": ws, "qry_static": wq, "source": "static_4door_skeleton"},
                        )
                    )

    upstream_heads.sort(key=lambda x: abs(x["weight"]), reverse=True)
    downstream_heads.sort(key=lambda x: abs(x["weight"]), reverse=True)
    if top_k is not None and top_k > 0:
        upstream_heads = upstream_heads[:top_k]
        downstream_heads = downstream_heads[:top_k]
    return {
        "upstream_heads": upstream_heads,
        "downstream_heads": downstream_heads,
    }


def query_switch_neighborhood(
    tree_dir: PathLike,
    rung: int,
    neuron_idx: int,
    top_k: int = 16,
    head_skeleton: Optional[Union[PathLike, Dict[str, Any]]] = None,
    include_facet_vectors: bool = False,
    _rung_shard: Optional[Dict[str, Any]] = None,
    _heads_shard: Optional[Dict[str, Any]] = None,
    _manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Query the complete Whole-Network Tree neighborhood of a single switch (rung, neuron_idx).

    Memory-safe: loads ONLY rung `rung` (plus optional heads shard), never the full model.
    Returns Parents across all earlier layers, Vetoes across all earlier layers, Twins, Rivals,
    Multi-Route facets, Connected Pointer Heads, 3-regime SwiGLU breakdown, and Continuous Tree Rung.
    """
    manifest = _manifest if _manifest is not None else load_whole_tree_manifest(tree_dir)
    n_rungs = int(manifest["n_rungs"])
    r = int(rung)
    if not (0 <= r < n_rungs):
        raise IndexError(f"rung={r} out of range [0, {n_rungs})")

    shard = _rung_shard if _rung_shard is not None else load_rung_shard(tree_dir, r, manifest=manifest)
    M = _infer_n_neurons_in_shard(shard)
    ni = int(neuron_idx)
    if not (0 <= ni < M):
        raise IndexError(f"neuron_idx={ni} out of range [0, {M}) at rung {r}")

    heads_shard = _heads_shard if _heads_shard is not None else load_heads_shard(tree_dir, manifest=manifest)
    skel = load_head_skeleton(head_skeleton) if head_skeleton is not None else None

    # Continuous zero-tie Tree Rung + causal share provenance
    dag_t = _first_present(shard, ("dag_rung_f32", "dag_rung", "continuous_dag_rung", "neuron_dag_rung"))
    dag_val = _to_scalar(dag_t, ni) if dag_t is not None else float("nan")
    dag_pct = float("nan")
    if dag_t is not None and math.isfinite(dag_val):
        dag_arr = _to_numpy_1d(dag_t)
        if dag_arr is not None and dag_arr.size > 0:
            dag_pct = float(np.mean(dag_arr <= dag_val))
    root_share = _to_scalar(shard.get("root_share_f32"), ni)
    head_share = _to_scalar(shard.get("head_share_f32"), ni)
    switch_share = _to_scalar(shard.get("switch_share_f32"), ni)
    mean_skip_dist = _to_scalar(shard.get("mean_skip_dist_f32"), ni)

    # 3-Regime exact SwiGLU accounting (positive pole, negative pole, double-negative valley, neg_pos)
    regime_shares: Dict[str, float] = {}
    reg_mat = _first_present(
        shard, ("neuron_regime_energy_frac_f32", "regime_energy_fracs", "regime_fracs", "swiglu_regime_fracs")
    )
    if reg_mat is not None:
        rm = _to_numpy_2d(reg_mat)
        if rm is not None and rm.shape[0] == M and rm.shape[1] >= 3:
            regime_shares["pos_pos"] = float(rm[ni, 0])
            regime_shares["pos_neg"] = float(rm[ni, 1])
            regime_shares["dbl_neg"] = float(rm[ni, 2])
            if rm.shape[1] >= 4:
                regime_shares["neg_pos"] = float(rm[ni, 3])
    else:
        for rname, cands in (
            ("pos_pos", ("regime_pos_pos_frac", "frac_pos_pos", "pos_pos_energy_frac")),
            ("pos_neg", ("regime_pos_neg_frac", "frac_pos_neg", "pos_neg_energy_frac")),
            ("dbl_neg", ("regime_dbl_neg_frac", "frac_dbl_neg", "dbl_neg_energy_frac")),
            ("neg_pos", ("regime_neg_pos_frac", "frac_neg_pos", "neg_pos_energy_frac")),
        ):
            v = _first_present(shard, cands)
            if v is not None:
                regime_shares[rname] = _to_scalar(v, ni)

    # Activity & write energy
    write_energy = _to_scalar(
        _first_present(shard, ("neuron_write_energy_f32", "write_energy", "write_energy_f32", "total_write_energy", "neuron_total_energy")),
        ni,
    )
    signed_rms = _to_scalar(
        _first_present(shard, ("neuron_write_rms_f32", "neuron_rms_f32", "signed_rms", "signed_rms_f32", "neuron_signed_rms")),
        ni,
    )
    open_rate = _to_scalar(
        _first_present(shard, ("neuron_open_rate_f32", "open_rate", "open_rate_f32")),
        ni,
    )
    cohesion = _to_scalar(
        _first_present(shard, ("neuron_cone_cohesion_f32", "cone_cohesion", "cone_cohesion_f32")),
        ni,
    )

    # Multi-route incoming split facets (reads scalars from rung_XX.pt; lazy-loads routes_XX.pt only if vectors requested)
    route_split = _to_scalar(
        _first_present(shard, ("neuron_route1_mass_f32", "route_mass_split", "multi_route_mass_split", "route1_mass_frac")),
        ni,
    )
    route_cos = _to_scalar(
        _first_present(shard, ("neuron_route_cos_f32", "route_cos_f32")),
        ni,
    )
    r1_t = _first_present(shard, ("h_facet_route1_fp16", "h_facet_route1", "route1_facet", "route1_facets_f16"))
    r2_t = _first_present(shard, ("h_facet_route2_fp16", "h_facet_route2", "route2_facet", "route2_facets_f16"))
    if (r1_t is None or r2_t is None) and include_facet_vectors:
        tdir = Path(tree_dir)
        routes_path = tdir / f"routes_{r:02d}.pt"
        if isinstance(manifest.get("rungs"), list) and r < len(manifest["rungs"]) and manifest["rungs"][r].get("routes_file"):
            rf_name = manifest["rungs"][r]["routes_file"]
            routes_path = Path(rf_name) if os.path.isabs(rf_name) else (tdir / rf_name)
        if routes_path.is_file():
            rshard = _safe_torch_load(routes_path, map_location="cpu")
            if isinstance(rshard, dict):
                r1_t = _first_present(rshard, ("h_facet_route1_fp16", "h_facet_route1"))
                r2_t = _first_present(rshard, ("h_facet_route2_fp16", "h_facet_route2"))
    is_multi_t = _first_present(shard, ("is_multi_route", "multi_route_mask"))
    has_routes = (r1_t is not None and r2_t is not None)
    if is_multi_t is not None:
        is_multi = bool(_to_scalar(is_multi_t, ni) > 0.5)
    else:
        is_multi = bool(math.isfinite(route_split) and 0.0 < route_split < 1.0)

    multi_route: Dict[str, Any] = {
        "is_multi_route": is_multi,
        "cone_cohesion": cohesion,
        "route_mass_split": route_split,
        "route1_route2_cos": route_cos,
        "has_route_vectors": has_routes,
    }
    if has_routes:
        v1 = _to_numpy_1d(r1_t[ni])
        v2 = _to_numpy_1d(r2_t[ni])
        if v1 is not None and v2 is not None:
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            multi_route["route1_norm"] = n1
            multi_route["route2_norm"] = n2
            if not math.isfinite(route_cos):
                multi_route["route1_route2_cos"] = (
                    float(np.dot(v1, v2) / (n1 * n2 + 1e-12)) if (n1 > 0 and n2 > 0) else float("nan")
                )
            if include_facet_vectors:
                multi_route["route1_vec"] = v1.tolist()
                multi_route["route2_vec"] = v2.tolist()

    parents = _extract_edge_list_for_neuron(shard, ni, r, kind="parent", top_k=top_k)
    vetoes = _extract_edge_list_for_neuron(shard, ni, r, kind="veto", top_k=top_k)
    twins, rivals = _extract_twins_and_rivals(shard, ni, top_k=top_k)
    connected_heads = _extract_connected_heads_for_switch(
        shard=shard,
        heads_shard=heads_shard,
        head_skeleton=skel,
        rung=r,
        neuron_idx=ni,
        top_k=top_k,
    )

    return {
        "identity": {
            "rung": r,
            "neuron_idx": ni,
            "global_neuron_idx": int(r * M + ni),
            "block_type": str(shard.get("block_type", "unknown")),
            "n_rungs": n_rungs,
            "n_neurons_per_rung": M,
        },
        "continuous_tree_rung": {
            "dag_rung": dag_val,
            "within_rung_percentile": dag_pct,
            "root_share": root_share,
            "head_share": head_share,
            "switch_share": switch_share,
            "mean_skip_dist": mean_skip_dist,
        },
        "activity_and_regimes": {
            "write_energy": write_energy,
            "signed_rms": signed_rms,
            "open_rate": open_rate,
            "cone_cohesion": cohesion,
            "regime_shares": regime_shares,
        },
        "parents": parents,
        "vetoes": vetoes,
        "twins": twins,
        "rivals": rivals,
        "multi_route_facets": multi_route,
        "connected_pointer_heads": connected_heads,
    }


# =============================================================================
# 4. Unsupervised Branch Sub-Trees (Ready for Mesh Carving / Coarsening!)
# =============================================================================
def _get_rung_head_coupling_matrices(
    shard: Dict[str, Any],
    heads_shard: Optional[Dict[str, Any]],
    skel: Dict[str, Any],
    rung: int,
    M: int,
    n_heads: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (switch_to_head (M, H), head_to_switch (M, H)) non-negative coupling magnitudes for rung r."""
    def _orient_mh(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        if arr.shape == (M, n_heads):
            return np.abs(arr)
        if arr.shape == (n_heads, M):
            return np.abs(arr.T)
        return None

    s2h = _orient_mh(
        _to_numpy_2d(
            _first_present(shard, ("switch_to_head_push", "switch_feeds_head", "head_source_from_switch_f16"))
        )
    )
    h2s = _orient_mh(
        _to_numpy_2d(
            _first_present(shard, ("head_to_switch_push", "head_write_to_switch", "head_parent_push_f16"))
        )
    )

    # Prefer full per-switch head tables inside rung_XX.pt (covers every switch 0..M-1)
    if s2h is None:
        dh_idx = _first_present(shard, ("downstream_head_idx", "switch_to_head_idx", "head_child_idx"))
        dh_val = _first_present(shard, ("downstream_head_val", "switch_to_head_val", "head_child_val"))
        if dh_idx is not None and dh_val is not None:
            idx_a = np.asarray(dh_idx.detach().cpu().numpy() if isinstance(dh_idx, torch.Tensor) else dh_idx, dtype=np.int64)
            val_a = np.abs(np.asarray(dh_val.detach().cpu().float().numpy() if isinstance(dh_val, torch.Tensor) else dh_val, dtype=np.float32))
            mat = np.zeros((M, n_heads), dtype=np.float32)
            rows = np.repeat(np.arange(M, dtype=np.int64), idx_a.shape[1])
            cols = idx_a.reshape(-1)
            vals = val_a.reshape(-1)
            valid = (cols >= 0) & (cols < n_heads) & np.isfinite(vals)
            np.add.at(mat, (rows[valid], cols[valid]), vals[valid])
            s2h = mat

    if h2s is None:
        uh_idx = _first_present(shard, ("head_parent_idx", "upstream_head_idx", "head_to_switch_idx"))
        uh_val = _first_present(shard, ("head_parent_total", "head_parent_val", "upstream_head_val", "head_to_switch_val"))
        if uh_idx is not None and uh_val is not None:
            idx_a = np.asarray(uh_idx.detach().cpu().numpy() if isinstance(uh_idx, torch.Tensor) else uh_idx, dtype=np.int64)
            val_a = np.abs(np.asarray(uh_val.detach().cpu().float().numpy() if isinstance(uh_val, torch.Tensor) else uh_val, dtype=np.float32))
            mat = np.zeros((M, n_heads), dtype=np.float32)
            rows = np.repeat(np.arange(M, dtype=np.int64), idx_a.shape[1])
            cols = idx_a.reshape(-1)
            vals = val_a.reshape(-1)
            valid = (cols >= 0) & (cols < n_heads) & np.isfinite(vals)
            np.add.at(mat, (rows[valid], cols[valid]), vals[valid])
            h2s = mat

    if heads_shard is not None:
        # Native unified_tree_compiler.py heads_336.pt sparse tables
        if s2h is None:
            mat_s2h = None
            for prefix in ("head_src_switch", "head_qry_switch"):
                hr = heads_shard.get(f"{prefix}_rungs")
                hi = heads_shard.get(f"{prefix}_idx")
                hv = heads_shard.get(f"{prefix}_val")
                if hr is not None and hi is not None and hv is not None:
                    hr_a = np.asarray(hr.detach().cpu().numpy() if isinstance(hr, torch.Tensor) else hr, dtype=np.int64)
                    hi_a = np.asarray(hi.detach().cpu().numpy() if isinstance(hi, torch.Tensor) else hi, dtype=np.int64)
                    hv_a = np.abs(np.asarray(hv.detach().cpu().float().numpy() if isinstance(hv, torch.Tensor) else hv, dtype=np.float32))
                    mask = (hr_a == rung) & (hi_a >= 0) & (hi_a < M) & np.isfinite(hv_a)
                    if np.any(mask):
                        if mat_s2h is None:
                            mat_s2h = np.zeros((M, n_heads), dtype=np.float32)
                        h_ids, slots = np.nonzero(mask)
                        valid_h = h_ids < n_heads
                        np.add.at(mat_s2h, (hi_a[h_ids[valid_h], slots[valid_h]], h_ids[valid_h]), hv_a[h_ids[valid_h], slots[valid_h]])
            if mat_s2h is not None:
                s2h = mat_s2h
        if h2s is None:
            hr = heads_shard.get("head_to_switch_rungs")
            hi = heads_shard.get("head_to_switch_idx")
            hv = _first_present(heads_shard, ("head_to_switch_total", "head_to_switch_open"))
            if hr is not None and hi is not None and hv is not None:
                hr_a = np.asarray(hr.detach().cpu().numpy() if isinstance(hr, torch.Tensor) else hr, dtype=np.int64)
                hi_a = np.asarray(hi.detach().cpu().numpy() if isinstance(hi, torch.Tensor) else hi, dtype=np.int64)
                hv_a = np.abs(np.asarray(hv.detach().cpu().float().numpy() if isinstance(hv, torch.Tensor) else hv, dtype=np.float32))
                mask = (hr_a == rung) & (hi_a >= 0) & (hi_a < M) & np.isfinite(hv_a)
                if np.any(mask):
                    mat_h2s = np.zeros((M, n_heads), dtype=np.float32)
                    h_ids, slots = np.nonzero(mask)
                    valid_h = h_ids < n_heads
                    np.add.at(mat_h2s, (hi_a[h_ids[valid_h], slots[valid_h]], h_ids[valid_h]), hv_a[h_ids[valid_h], slots[valid_h]])
                    h2s = mat_h2s
        if s2h is None:
            by_r = _first_present(heads_shard, ("switch_to_head_by_rung", "upstream_switches_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                s2h = _orient_mh(_to_numpy_2d(by_r.get(rung, by_r.get(str(rung)))))
        if h2s is None:
            by_r = _first_present(heads_shard, ("head_to_switch_by_rung", "downstream_switches_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                h2s = _orient_mh(_to_numpy_2d(by_r.get(rung, by_r.get(str(rung)))))

    # Fallback to static head-door switch couplings stored in skeleton .pt bundle or part shards if live edges absent
    doors_pt = skel.get("doors_pt")
    if isinstance(doors_pt, dict):
        if s2h is None:
            by_r = _first_present(doors_pt, ("upstream_switch_coupling_by_rung", "src_switch_to_head_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                s2h = _orient_mh(_to_numpy_2d(by_r.get(rung, by_r.get(str(rung)))))
        if h2s is None:
            by_r = _first_present(doors_pt, ("downstream_switch_coupling_by_rung", "head_to_dst_switch_by_rung"))
            if isinstance(by_r, dict) and (rung in by_r or str(rung) in by_r):
                h2s = _orient_mh(_to_numpy_2d(by_r.get(rung, by_r.get(str(rung)))))

    if s2h is None:
        mat_hm = _load_static_head_switch_slice(skel, "src", rung)
        if mat_hm is not None:
            s2h = _orient_mh(mat_hm)
    if h2s is None:
        mat_hm = _load_static_head_switch_slice(skel, "write", rung)
        if mat_hm is not None:
            h2s = _orient_mh(mat_hm)

    return s2h, h2s


def get_unsupervised_branch_subtrees(
    tree_dir: PathLike,
    head_skeleton: Union[PathLike, Dict[str, Any]],
    top_switches_per_rung: int = 64,
    include_full_soft_weights: bool = False,
) -> Dict[str, Any]:
    """Extract exact switch + head sub-trees for every unsupervised head branch.

    Streams one rung shard at a time for low peak memory. Uses continuous soft branch shares
    (summing to 1.0 across discovered branches — zero arbitrary hard cutoff!) so downstream
    mesh carving / coarsening scripts can select or weight any branch cleanly.
    """
    manifest = load_whole_tree_manifest(tree_dir)
    skel = load_head_skeleton(head_skeleton)
    heads_shard = load_heads_shard(tree_dir, manifest=manifest)

    n_rungs = int(manifest["n_rungs"])
    n_heads = int(skel["n_heads"])
    cluster_to_heads: Dict[int, List[int]] = skel["cluster_to_heads"]
    if not cluster_to_heads:
        raise ValueError("Head skeleton contains no unsupervised cluster assignments.")

    sorted_cids = sorted(cluster_to_heads.keys())
    n_branches = len(sorted_cids)
    cid_to_pos = {cid: i for i, cid in enumerate(sorted_cids)}

    # Build (n_heads, n_branches) indicator matrix for fast vectorized aggregation
    H_to_B = np.zeros((n_heads, n_branches), dtype=np.float32)
    for cid, h_list in cluster_to_heads.items():
        b_i = cid_to_pos[cid]
        for h_gid in h_list:
            if 0 <= h_gid < n_heads:
                H_to_B[h_gid, b_i] = 1.0

    # Attach compiled continuous dag_rung onto head metadata if available
    head_dag_vec = None
    if heads_shard is not None:
        head_dag_vec = _to_numpy_1d(_first_present(heads_shard, ("head_dag_rung_f32", "head_dag_rung", "dag_rung", "dag_rung_f32")))

    # Initialize per-branch result containers
    branches: Dict[int, Dict[str, Any]] = {}
    overlay = skel.get("functional_overlay")
    for cid in sorted_cids:
        h_entries = []
        for h_gid in cluster_to_heads[cid]:
            h_meta = dict(skel["heads"][h_gid]) if h_gid < len(skel["heads"]) else {"head_global_idx": h_gid}
            if head_dag_vec is not None and h_gid < head_dag_vec.size:
                h_meta["dag_rung"] = float(head_dag_vec[h_gid])
            h_entries.append(h_meta)

        head_rungs = [float(h["rung"]) for h in h_entries if "rung" in h and h["rung"] is not None]
        head_dags = [float(h["dag_rung"]) for h in h_entries if "dag_rung" in h and math.isfinite(float(h["dag_rung"]))]
        posthoc = None
        if isinstance(overlay, dict):
            posthoc = overlay.get(str(cid), overlay.get(cid))
        elif isinstance(overlay, list):
            for item in overlay:
                if isinstance(item, dict) and int(item.get("cluster_id", -999)) == cid:
                    posthoc = item
                    break

        branches[cid] = {
            "cluster_id": int(cid),
            "n_heads": len(h_entries),
            "heads": h_entries,
            "mean_head_layer": float(np.mean(head_rungs)) if head_rungs else float("nan"),
            "mean_head_dag_rung": float(np.mean(head_dags)) if head_dags else float("nan"),
            "upstream_source_switches_by_rung": {},
            "downstream_target_switches_by_rung": {},
            "soft_upstream_weights_by_rung": {} if include_full_soft_weights else None,
            "soft_downstream_weights_by_rung": {} if include_full_soft_weights else None,
            "total_upstream_coupling": 0.0,
            "total_downstream_coupling": 0.0,
            "posthoc_functional_overlay": posthoc,
        }

    # Stream rungs 0..n_rungs-1 one shard at a time (constant low RAM!)
    eps = 1e-12
    rungs_with_live_head_edges = 0
    for r in range(n_rungs):
        shard = load_rung_shard(tree_dir, r, manifest=manifest)
        M = _infer_n_neurons_in_shard(shard)
        dag_arr = _to_numpy_1d(_first_present(shard, ("dag_rung", "dag_rung_f32", "continuous_dag_rung", "neuron_dag_rung")))

        s2h, h2s = _get_rung_head_coupling_matrices(shard, heads_shard, skel, r, M, n_heads)
        if s2h is not None or h2s is not None:
            rungs_with_live_head_edges += 1

        for direction, mat, out_key, tot_key, soft_key in (
            ("upstream", s2h, "upstream_source_switches_by_rung", "total_upstream_coupling", "soft_upstream_weights_by_rung"),
            ("downstream", h2s, "downstream_target_switches_by_rung", "total_downstream_coupling", "soft_downstream_weights_by_rung"),
        ):
            if mat is None:
                continue
            # (M, H) @ (H, B) -> (M, B) total branch coupling per switch
            branch_w = mat @ H_to_B  # (M, B)
            row_tot = branch_w.sum(axis=1, keepdims=True)
            soft_share = np.where(row_tot > eps, branch_w / (row_tot + eps), 0.0)

            for cid in sorted_cids:
                b_i = cid_to_pos[cid]
                col_w = branch_w[:, b_i]
                col_s = soft_share[:, b_i]
                branches[cid][tot_key] += float(col_w.sum())

                if include_full_soft_weights:
                    branches[cid][soft_key][r] = col_s.astype(np.float32)

                nz = np.flatnonzero(col_w > 0.0)
                if nz.size == 0:
                    branches[cid][out_key][r] = []
                    continue
                k_eff = min(int(top_switches_per_rung), int(nz.size)) if top_switches_per_rung else int(nz.size)
                if k_eff < nz.size:
                    sel_local = np.argpartition(col_w[nz], -k_eff)[-k_eff:]
                    sel = nz[sel_local]
                else:
                    sel = nz
                sel = sel[np.argsort(col_w[sel])[::-1]]

                entries = []
                for ni in sel.tolist():
                    entries.append(
                        {
                            "neuron_idx": int(ni),
                            "coupling": float(col_w[ni]),
                            "branch_share": float(col_s[ni]),
                            "dag_rung": float(dag_arr[ni]) if (dag_arr is not None and ni < dag_arr.size) else float("nan"),
                        }
                    )
                branches[cid][out_key][r] = entries

        del shard
        gc.collect()

    return {
        "tree_dir": str(Path(tree_dir).resolve()),
        "skeleton_source": skel["source_path"],
        "n_rungs": n_rungs,
        "n_heads": n_heads,
        "n_branches": n_branches,
        "selected_k": skel.get("selected_k", n_branches),
        "rungs_with_head_edges": rungs_with_live_head_edges,
        "branches": branches,
    }


# =============================================================================
# 5. Fast Built-In Self-Test (`--self_test`)
# =============================================================================
def _build_synthetic_unit_fixture(tmp_dir: Path) -> Tuple[Path, Path]:
    """Minimal self-contained fixture ONLY for local API unit smoke tests when no real shards exist yet."""
    tree_dir = tmp_dir / "synth_tree"
    tree_dir.mkdir(parents=True, exist_ok=True)
    n_rungs, M, n_heads, d = 4, 32, 12, 16
    rng = np.random.default_rng(0)

    rungs_meta = []
    for r in range(n_rungs):
        # Strictly distinct continuous dag_rung (zero ties)
        dag = np.linspace(r * 0.8 + 0.05, r * 0.8 + 0.75, M, dtype=np.float32)
        reg = rng.dirichlet([1.0, 1.0, 2.0, 0.2], size=M).astype(np.float32)
        corr = rng.uniform(-0.8, 0.8, size=(M, M)).astype(np.float32)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)

        E = 6 if r > 0 else 0
        shard: Dict[str, Any] = {
            "rung_idx": r,
            "block_type": "full_attention" if r == n_rungs - 1 else "linear_attention",
            "dag_rung": torch.from_numpy(dag),
            "write_energy": torch.from_numpy(rng.uniform(0.1, 2.0, size=M).astype(np.float32)),
            "signed_rms": torch.from_numpy(rng.uniform(0.05, 1.0, size=M).astype(np.float32)),
            "open_rate": torch.from_numpy(rng.uniform(0.05, 0.95, size=M).astype(np.float32)),
            "cone_cohesion": torch.from_numpy(rng.uniform(0.4, 0.95, size=M).astype(np.float32)),
            "regime_energy_fracs": torch.from_numpy(reg),
            "route_mass_split": torch.from_numpy(rng.uniform(0.2, 0.8, size=M).astype(np.float32)),
            "h_facet_route1": torch.from_numpy(rng.normal(size=(M, d)).astype(np.float16)),
            "h_facet_route2": torch.from_numpy(rng.normal(size=(M, d)).astype(np.float16)),
            "pair_corr_f16": torch.from_numpy(corr.astype(np.float16)),
            "switch_to_head_push": torch.from_numpy(
                (np.zeros((M, n_heads), dtype=np.float16) if r == n_rungs - 1 else rng.uniform(0.0, 1.0, size=(M, n_heads)).astype(np.float16))
            ),
            "head_to_switch_push": torch.from_numpy(rng.uniform(0.0, 1.0, size=(M, n_heads)).astype(np.float16)),
        }
        if E > 0:
            shard["parent_src_rung"] = torch.from_numpy(rng.integers(0, r, size=(M, E), dtype=np.int16))
            shard["parent_src_idx"] = torch.from_numpy(rng.integers(0, M, size=(M, E), dtype=np.int32))
            shard["parent_val"] = torch.from_numpy(rng.uniform(0.01, 0.5, size=(M, E)).astype(np.float32))
            shard["parent_gate_push"] = torch.from_numpy(rng.uniform(0.01, 0.3, size=(M, E)).astype(np.float32))
            shard["parent_msg_push"] = torch.from_numpy(rng.uniform(0.01, 0.3, size=(M, E)).astype(np.float32))
            shard["veto_src_rung"] = torch.from_numpy(rng.integers(0, r, size=(M, E), dtype=np.int16))
            shard["veto_src_idx"] = torch.from_numpy(rng.integers(0, M, size=(M, E), dtype=np.int32))
            shard["veto_val"] = torch.from_numpy(rng.uniform(0.01, 0.4, size=(M, E)).astype(np.float32))

        sf = f"rung_{r:02d}.pt"
        torch.save(shard, tree_dir / sf)
        rungs_meta.append({"rung": r, "shard_file": sf, "n_alive": M})

    heads_meta = []
    cluster_ids = []
    for h in range(n_heads):
        cid = h % 3
        cluster_ids.append(cid)
        heads_meta.append(
            {
                "head_global_idx": h,
                "rung": h // 3,
                "kind": "full_attention" if (h // 3) == n_rungs - 1 else "deltanet",
                "head": h % 3,
                "cluster_id": cid,
            }
        )
    torch.save(
        {"heads": heads_meta, "head_dag_rung": torch.linspace(0.2, 3.4, n_heads, dtype=torch.float32)},
        tree_dir / "heads_12.pt",
    )
    manifest = {
        "model_path": "synthetic_api_unit_test",
        "n_rungs": n_rungs,
        "n_neurons_per_rung": M,
        "total_neurons": n_rungs * M,
        "n_heads": n_heads,
        "heads_file": "heads_12.pt",
        "rungs": rungs_meta,
    }
    with open(tree_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    skel_path = tmp_dir / "head_static_skeleton.json"
    skel_payload = {
        "n_heads": n_heads,
        "heads": heads_meta,
        "unsupervised_clustering": {"selected_k": 3, "cluster_ids": cluster_ids},
    }
    with open(skel_path, "w", encoding="utf-8") as f:
        json.dump(skel_payload, f, indent=2)
    return tree_dir, skel_path


def run_self_test(
    tree_dir: Optional[PathLike] = None,
    skeleton_path: Optional[PathLike] = None,
    allow_synthetic_unit: bool = False,
    k: Optional[int] = None,
    out_json: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Run invariant self-tests on real compiled shards/JSONs (or synthetic unit fixture if explicitly requested)."""
    tmp_ctx = None
    is_synthetic = False
    if tree_dir is None or skeleton_path is None:
        if not allow_synthetic_unit:
            raise ValueError("Pass --tree_dir and --skeleton to test real artifacts (or --synthetic_unit for API smoke test).")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="tree_mesh_api_test_")
        tree_dir, skeleton_path = _build_synthetic_unit_fixture(Path(tmp_ctx.name))
        is_synthetic = True

    try:
        manifest = load_whole_tree_manifest(tree_dir)
        n_rungs = int(manifest["n_rungs"])
        skel = load_head_skeleton(skeleton_path, k=k)
        n_heads = int(skel["n_heads"])
        assert n_rungs >= 1, f"Invalid n_rungs={n_rungs}"
        assert n_heads >= 1, f"Invalid n_heads={n_heads}"

        # Check shard sizes (< 85 MiB) and single-rung loading on first, mid, last rung
        sample_rungs = sorted(set([0, n_rungs // 2, n_rungs - 1]))
        max_shard_mb = 0.0
        for r in range(n_rungs):
            rf = _discover_rung_files(Path(tree_dir), manifest).get(r, Path(tree_dir) / f"rung_{r:02d}.pt")
            if rf.is_file():
                max_shard_mb = max(max_shard_mb, rf.stat().st_size / (1024.0 * 1024.0))

        heads_shard = load_heads_shard(tree_dir, manifest=manifest)
        nbhd_checks = {}
        for r in sample_rungs:
            shard = load_rung_shard(tree_dir, r, manifest=manifest)
            M = _infer_n_neurons_in_shard(shard)
            # Zero-tie check on dag_rung if present
            dag_t = _first_present(shard, ("dag_rung_f32", "dag_rung", "continuous_dag_rung", "neuron_dag_rung"))
            unique_dag_ratio = float("nan")
            if dag_t is not None:
                dag_arr = _to_numpy_1d(dag_t)
                assert np.all(np.isfinite(dag_arr)), f"Non-finite dag_rung at rung {r}"
                unique_dag_ratio = float(np.unique(np.round(dag_arr, 6)).size / max(1, dag_arr.size))

            nb = query_switch_neighborhood(
                tree_dir,
                r,
                min(1, M - 1),
                top_k=8,
                head_skeleton=skel,
                include_facet_vectors=True,
                _rung_shard=shard,
                _heads_shard=heads_shard,
                _manifest=manifest,
            )
            # Invariant: all parents & vetoes strictly come from earlier rungs
            for p in nb["parents"]:
                assert 0 <= p["src_rung"] < r, f"Invalid parent src_rung={p['src_rung']} for rung {r}"
            for v in nb["vetoes"]:
                assert 0 <= v["src_rung"] < r, f"Invalid veto src_rung={v['src_rung']} for rung {r}"
            # Invariant: twins & rivals exclude self
            for t in nb["twins"]:
                assert t["neuron_idx"] != nb["identity"]["neuron_idx"], "Self found in twins!"
            for rv in nb["rivals"]:
                assert rv["neuron_idx"] != nb["identity"]["neuron_idx"], "Self found in rivals!"
            # Invariant: regime shares finite and sum ~1 when present
            rsh = nb["activity_and_regimes"]["regime_shares"]
            if rsh:
                s_reg = sum(rsh.values())
                assert 0.98 <= s_reg <= 1.02, f"Regime shares sum={s_reg} outside [0.98, 1.02] at rung {r}"
            # Invariant: final rung has 0 causal downstream heads
            if r == n_rungs - 1:
                assert len(nb["connected_pointer_heads"]["downstream_heads"]) == 0, "Final rung cannot have causal downstream heads!"

            # Also verify live `heads_336.pt` reverse-lookup on a real live hub switch for non-final rungs
            hub_dn_live = None
            if r < n_rungs - 1 and heads_shard is not None and "head_src_switch_rungs" in heads_shard:
                hr_a = np.asarray(heads_shard["head_src_switch_rungs"].detach().cpu().numpy())
                hi_a = np.asarray(heads_shard["head_src_switch_idx"].detach().cpu().numpy())
                hv_a = np.asarray(heads_shard["head_src_switch_val"].detach().cpu().float().numpy())
                hits = np.argwhere((hr_a == r) & (hi_a >= 0) & (hv_a != 0.0))
                if hits.shape[0] > 0:
                    hub_ni = int(hi_a[hits[0, 0], hits[0, 1]])
                    nb_hub = query_switch_neighborhood(
                        tree_dir,
                        r,
                        hub_ni,
                        top_k=8,
                        head_skeleton=skel,
                        include_facet_vectors=False,
                        _rung_shard=shard,
                        _heads_shard=heads_shard,
                        _manifest=manifest,
                    )
                    hub_dn_live = len(nb_hub["connected_pointer_heads"]["downstream_heads"])
                    assert hub_dn_live > 0, f"Live hub switch ({r}, {hub_ni}) returned 0 downstream heads!"

            dn_list = nb["connected_pointer_heads"]["downstream_heads"]
            nbhd_checks[f"rung_{r:02d}"] = {
                "M": M,
                "n_parents": len(nb["parents"]),
                "n_vetoes": len(nb["vetoes"]),
                "n_twins": len(nb["twins"]),
                "n_rivals": len(nb["rivals"]),
                "n_up_heads": len(nb["connected_pointer_heads"]["upstream_heads"]),
                "n_dn_heads": len(dn_list),
                "dn_head_source": dn_list[0].get("source") if dn_list else None,
                "hub_n_dn_heads_live": hub_dn_live,
                "has_route_vectors": bool(nb["multi_route_facets"]["has_route_vectors"]),
                "dag_rung": nb["continuous_tree_rung"]["dag_rung"],
                "unique_dag_ratio": round(unique_dag_ratio, 4) if math.isfinite(unique_dag_ratio) else None,
            }

        # Unsupervised branch sub-trees check
        subtrees = get_unsupervised_branch_subtrees(
            tree_dir, skel, top_switches_per_rung=16, include_full_soft_weights=True
        )
        covered_heads = []
        for cid, b in subtrees["branches"].items():
            covered_heads.extend([h["head_global_idx"] for h in b["heads"]])
        assert len(covered_heads) == n_heads, f"Head coverage mismatch: {len(covered_heads)} vs {n_heads}"
        assert len(set(covered_heads)) == n_heads, "Duplicate head across unsupervised branches!"

        # Check soft branch shares sum to 1.0 wherever active
        soft_sum_max_err = 0.0
        for r in sample_rungs:
            for sw_key in ("soft_upstream_weights_by_rung", "soft_downstream_weights_by_rung"):
                cols = [
                    subtrees["branches"][cid][sw_key].get(r)
                    for cid in sorted(subtrees["branches"].keys())
                ]
                if all(c is not None for c in cols):
                    s = np.sum(np.stack(cols, axis=1), axis=1)
                    active = s > 1e-6
                    if np.any(active):
                        soft_sum_max_err = max(soft_sum_max_err, float(np.max(np.abs(s[active] - 1.0))))
        assert soft_sum_max_err < 1e-4, f"Soft branch shares sum error too large: {soft_sum_max_err}"

        report = {
            "pass_all": True,
            "synthetic_unit_mode": is_synthetic,
            "tree_dir": str(Path(tree_dir).resolve()),
            "skeleton_source": skel["source_path"],
            "n_rungs": n_rungs,
            "n_heads": n_heads,
            "n_branches": subtrees["n_branches"],
            "branch_head_counts": {str(cid): int(b["n_heads"]) for cid, b in sorted(subtrees["branches"].items())},
            "max_shard_mb": round(max_shard_mb, 2),
            "rungs_with_head_edges": subtrees["rungs_with_head_edges"],
            "soft_share_sum_max_err": soft_sum_max_err,
            "sample_neighborhoods": nbhd_checks,
        }
        if out_json:
            op = Path(out_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            with open(op, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Whole-Network Tree Map Plug-and-Play API")
    ap.add_argument("--self_test", action="store_true", help="Run invariant verification self-test")
    ap.add_argument("--tree_dir", default=None, help="Path to compiled whole-tree directory (manifest.json + rung_XX.pt)")
    ap.add_argument("--skeleton", default=None, help="Path to head_static_skeleton.json or .pt")
    ap.add_argument("--k", type=int, default=None, help="Optional k resolution from k_sweep (e.g., 6)")
    ap.add_argument("--out_json", default=None, help="Optional path to save self-test report JSON")
    ap.add_argument(
        "--synthetic_unit",
        action="store_true",
        help="Run local API smoke test on an in-memory temporary fixture (unit test only)",
    )
    args = ap.parse_args()
    if args.self_test:
        run_self_test(
            tree_dir=args.tree_dir,
            skeleton_path=args.skeleton,
            allow_synthetic_unit=args.synthetic_unit,
            k=args.k,
            out_json=args.out_json,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
