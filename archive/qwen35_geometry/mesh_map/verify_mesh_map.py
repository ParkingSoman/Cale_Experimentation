#!/usr/bin/env python3
"""Phase 3 — Non-Circular 5-Gate Certification & Two-Way Live Causal Double-Dissociation Harness.

Strictly read-only verifier for compiled pure-weight Mesh Maps (`--mesh_dir`).
ZERO text from `--ruler_pt` is EVER used to select causal targets in Gate M4!

Modes:
  - `--mode local_sym` (Mac CPU < 60s, NO 2B download):
      1. Runs `mesh_core.run_local_symmetry_unit_test()` (determinism `0.0`, signed `D_c`,
         `Pi`, `Q`, `U`, exact `qk` Frobenius norm, exact distinct-token parallelism).
      2. Verifies `mesh_grading_ruler.py` exact disjointness, balanced `logic` split
         (`[MAUD-03]`), and exact tie-handled AUROC / Spearman helpers.
      3. Verifies Split-Route orthogonalized subspace detachment math (orthonormality,
         mutual orthogonality, two-way directional annihilation/preservation, `0.0` rank-0
         identity) and runs synthetic end-to-end Gate M1/M2/M3 schema certification.
      Saves `--out_json` (`out/verify_mesh_local_sym.json`).

  - `--mode full_5gate` (remote GPU):
      - Gate M1: Purity, Completeness, Shard Cap (< 80 MiB) & Zero-Tie Continuous Coords.
      - Gate M2: All-Head Separation vs. Real Split-Half Oracle on Disjoint `Half B`
                 (9 Phase-0 head tasks, both `tierA` and `full`).
      - Gate M3: Switch, Door & Split-Route Separation vs. Real Split-Half Oracle on
                 Disjoint `Half B` (6 switch, 9 door, 3x2 route tasks, both `tierA` & `full`).
      - Gate M4: Two-Way Live Causal Double Dissociation on strictly unseen 30 Holdout Twins
                 + unseen `Half B` of `logic/math/code/everyday` (pure-weight targets ONLY!):
                   * M4A: Head Cloud-Memory vs Open-Book Copy vs same-block live-norm controls
                   * M4B: Placeholder & Control-Bus heads vs same-block live-norm controls
                   * M4C: Whole-Switch (5%, 10%) Cloud vs Strong-Path vs energy-matched controls
                          + Split-Route Directional Detachment (`k_sub=32, 64`, ZERO whole
                          switches deleted!) on top pure-weight Dual-Route shared switches.
      - Gate M5: Exact `0.0` Live Identity Hook Check + `mesh_core.py` Gauge-Symmetry Suite.
      Saves compact `--out_json` (`out/verify_mesh_5gate.json`, `< 2 MiB`).

Strict compliance:
  - ZERO scipy (pure PyTorch + NumPy + stdlib).
  - ZERO hardcoded 2B layer counts, widths, or head counts.
  - Exact determinism (`TF32=False`, `cudnn.deterministic=True`, zero random seeds).
  - Native `bf16` gated on `sm_80+` (`major >= 8 and is_bf16_supported()`).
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
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RG_DIR = os.path.dirname(SCRIPT_DIR)
SHAPE_ATLAS_DIR = os.path.join(RG_DIR, "shape_atlas")
for _p in (SCRIPT_DIR, RG_DIR, SHAPE_ATLAS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mesh_core as mc
import mesh_grading_ruler as mgr
from qwen_loader import load_qwen35_backbone, set_exact_determinism
from prompt_twins import (
    DISCOVERY_TWIN_SPECS,
    HOLDOUT_TWIN_SPECS,
    build_encyclopedia_twins,
    build_reasoning_and_everyday_suites,
    verify_disjointness,
)


# =============================================================================
# 1. Utilities, Schema Adapters & Pure-NumPy Grading Helpers
# =============================================================================
def _round_opt(v: Optional[float], ndigits: int = 4) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), ndigits)


def _pct_of_oracle_excess(val: float, oracle: Optional[float]) -> Optional[float]:
    if oracle is None or not math.isfinite(val) or not math.isfinite(oracle):
        return None
    if abs(oracle - 0.5) < 1e-6:
        return None
    return round(100.0 * (val - 0.5) / (oracle - 0.5), 2)


def _pct_of_oracle_ratio(val: float, oracle: Optional[float]) -> Optional[float]:
    if oracle is None or not math.isfinite(val) or not math.isfinite(oracle):
        return None
    if abs(oracle) < 1e-6:
        return None
    return round(100.0 * val / oracle, 2)


def _get_norm_eps(norm_mod: nn.Module) -> float:
    return float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))


def _find_mesh_rung_path(mesh_dir: Path, r: int, manifest: Dict[str, Any]) -> Path:
    rungs = manifest.get("rungs", [])
    if isinstance(rungs, list) and r < len(rungs) and isinstance(rungs[r], dict):
        sf = rungs[r].get("shard_file", rungs[r].get("file"))
        if sf:
            p = Path(sf) if os.path.isabs(sf) else (mesh_dir / sf)
            if p.is_file():
                return p
    for cand in (mesh_dir / f"mesh_rung_{r:02d}.pt", mesh_dir / f"mesh_rung_{r:03d}.pt"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Compiled mesh rung shard not found for rung {r} in {mesh_dir}")


def _extract_tier_dict(shard: Dict[str, Any], tier: str) -> Optional[Dict[str, torch.Tensor]]:
    """Extract a tier coordinate dictionary (`tierA` or `full`/`tierAB`) cleanly from a shard."""
    if tier == "full":
        for k in ("full", "tierAB", "combined_AB"):
            if isinstance(shard.get(k), dict):
                return shard[k]
        # Fallback: top-level tensor keys (excluding tierA subdict)
        top_t = {k: v for k, v in shard.items() if isinstance(v, torch.Tensor)}
        return top_t if top_t else None
    if tier == "tierA":
        for k in ("tierA", "tierA_only", "tier_a"):
            if isinstance(shard.get(k), dict):
                return shard[k]
        pref = {k[len("tierA_"):]: v for k, v in shard.items() if k.startswith("tierA_") and isinstance(v, torch.Tensor)}
        return pref if pref else None
    return None


def _get_coord(block: Dict[str, torch.Tensor], keys: Sequence[str]) -> Optional[torch.Tensor]:
    for k in keys:
        if k in block and isinstance(block[k], torch.Tensor):
            return block[k].detach().cpu().float()
    return None


def _head_local_idx(hm: Dict[str, Any]) -> int:
    return int(hm.get("head", hm.get("local_head", 0)))


def _grade_continuous_vs_mask(
    score: np.ndarray,
    target_cont: np.ndarray,
    valid_m: np.ndarray,
    pos_m: np.ndarray,
    oracle_auc: Optional[float],
    oracle_rho: Optional[float],
    active_m: Optional[np.ndarray] = None,
    oracle_rho_active: Optional[float] = None,
) -> Dict[str, Any]:
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(target_cont, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_m, dtype=bool).reshape(-1)
    pm = np.asarray(pos_m, dtype=bool).reshape(-1)

    auc = mgr.compute_auroc(s[vm], pm[vm].astype(np.int64)) if int(vm.sum()) >= 2 else float("nan")
    rho = mgr.compute_spearman(s, y)
    out = dict(
        auroc=_round_opt(auc),
        spearman=_round_opt(rho),
        oracle_auroc=_round_opt(oracle_auc),
        oracle_spearman=_round_opt(oracle_rho),
        pct_of_oracle_auroc_excess=_pct_of_oracle_excess(auc, oracle_auc),
        pct_of_oracle_auroc=_pct_of_oracle_ratio(auc, oracle_auc),
        pct_of_oracle_spearman=_pct_of_oracle_ratio(rho, oracle_rho),
        n_pos=int(pm[vm].sum()),
        n_neg=int((~pm[vm]).sum()),
    )
    if active_m is not None:
        am = np.asarray(active_m, dtype=bool).reshape(-1)
        rho_act = mgr.compute_spearman(s[am], y[am]) if int(am.sum()) >= 3 else float("nan")
        out["spearman_active"] = _round_opt(rho_act)
        out["oracle_spearman_active"] = _round_opt(oracle_rho_active)
        out["pct_of_oracle_spearman_active"] = _pct_of_oracle_ratio(rho_act, oracle_rho_active)
    return out


def _build_half_b_switch_contrast(
    pos_b_t: torch.Tensor,
    neg_b_t: torch.Tensor,
    r_slice: slice,
    top_frac: float = 0.20,
) -> Dict[str, Any]:
    """Verbatim mirror of Phase 0 `mesh_grading_ruler._eval_switch_contrast_ceiling` on Half B."""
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
    return dict(available=True, pref_b=pref_b, act_b=act_b, valid_m=valid_m, pos_m=pos_m)


# =============================================================================
# 2. Gate M1: Purity, Completeness, Shard Cap & Zero-Tie Check
# =============================================================================
HEAD_REQUIRED_COORDS = (
    "cloud_memory_score",
    "open_copy_score",
    "placeholder_score",
    "entity_bookmark_score",
    "control_bus_score",
    "enc_vs_open_score",
    "enc_vs_placeholder_score",
    "enc_vs_reas_score",
)

SWITCH_REQUIRED_COORDS = (
    "act1_entity_cloud_score",
    "act2_assoc_exit_cloud_score",
    "cloud_unified_score",
    "strong_path_score",
    "flex_open_path_score",
    "path_vs_cloud_score",
    "door_cloud_vs_path_score",
    "is_dual_route_strength",
)

ROUTE_REQUIRED_SCALARS = (
    "r1_cloud_score",
    "r2_cloud_score",
    "r1_minus_r2_cloud_score",
)


def run_gate_m1(mesh_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify Gate M1 (Purity, Completeness, Shard Cap < 80 MiB, Zero-Tie Coordinates)
    and return loaded metadata + compact coordinate stacks for Gates M2–M4."""
    mdir = Path(mesh_dir)
    mpath = mdir / "manifest.json"
    hpath = mdir / "mesh_heads.pt"
    if not mpath.is_file():
        raise FileNotFoundError(f"Compiled mesh manifest not found: {mpath}")
    if not hpath.is_file():
        raise FileNotFoundError(f"Compiled mesh_heads.pt not found: {hpath}")

    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    n_rungs = int(manifest["n_rungs"])
    M = int(manifest["n_neurons_per_rung"])
    n_heads = int(manifest["n_heads"])
    d = int(manifest["hidden_size"])
    early_end = int(manifest.get("early_end", int(round(0.625 * n_rungs))))

    purity_flags = dict(
        zero_external_text=bool(manifest.get("zero_external_text", False)),
        zero_arbitrary_constants=bool(manifest.get("zero_arbitrary_constants", False)),
        zero_random_seeds=bool(manifest.get("zero_random_seeds", False)),
        tf32_disabled=bool(manifest.get("tf32_disabled", False)),
    )
    purity_ok = all(purity_flags.values())

    heads_mb = os.path.getsize(hpath) / (1024.0 * 1024.0)
    max_shard_mb = heads_mb
    shard_sizes_mb: Dict[str, float] = {"mesh_heads.pt": round(heads_mb, 3)}

    heads_shard = mc.safe_torch_load(str(hpath), map_location="cpu")
    head_meta = list(heads_shard.get("head_meta", heads_shard.get("heads", [])))
    assert len(head_meta) == n_heads, f"head_meta length {len(head_meta)} != n_heads {n_heads}"

    total_nans = 0
    total_infs = 0
    missing_keys: List[str] = []

    heads_by_tier: Dict[str, Dict[str, torch.Tensor]] = {}
    head_unique_frac: Dict[str, Dict[str, float]] = {}
    for tier in ("full", "tierA"):
        tblock = _extract_tier_dict(heads_shard, tier)
        if tblock is None:
            continue
        heads_by_tier[tier] = {}
        head_unique_frac[tier] = {}
        for k in HEAD_REQUIRED_COORDS:
            v = _get_coord(tblock, (k,))
            if v is None:
                missing_keys.append(f"heads.{tier}.{k}")
                continue
            assert v.numel() == n_heads, f"heads.{tier}.{k} len {v.numel()} != {n_heads}"
            arr = v.numpy().reshape(-1)
            total_nans += int(np.isnan(arr).sum())
            total_infs += int(np.isinf(arr).sum())
            head_unique_frac[tier][k] = round(float(np.unique(arr).size / max(1, n_heads)), 4)
            heads_by_tier[tier][k] = v.reshape(n_heads)

    # Stream rung shards one at a time
    sw_by_tier: Dict[str, Dict[str, torch.Tensor]] = {}
    rt_by_tier: Dict[str, Dict[str, torch.Tensor]] = {}
    rung_min_unique: Dict[str, Dict[str, float]] = {}
    routes_facets_ok = True
    n_route_vecs_checked = 0

    for r in range(n_rungs):
        rpath = _find_mesh_rung_path(mdir, r, manifest)
        rmb = os.path.getsize(rpath) / (1024.0 * 1024.0)
        max_shard_mb = max(max_shard_mb, rmb)
        shard_sizes_mb[rpath.name] = round(rmb, 3)

        rshard = mc.safe_torch_load(str(rpath), map_location="cpu")
        for tier in ("full", "tierA"):
            tblock = _extract_tier_dict(rshard, tier)
            if tblock is None:
                continue
            if tier not in sw_by_tier:
                sw_by_tier[tier] = {}
                rt_by_tier[tier] = {}
                rung_min_unique[tier] = {}

            for k in SWITCH_REQUIRED_COORDS:
                v = _get_coord(tblock, (k,))
                if v is None:
                    if r == 0:
                        missing_keys.append(f"switches.{tier}.{k}")
                    continue
                assert v.numel() == M, f"rung {r} {tier}.{k} len {v.numel()} != {M}"
                arr = v.numpy().reshape(-1)
                total_nans += int(np.isnan(arr).sum())
                total_infs += int(np.isinf(arr).sum())
                uf = float(np.unique(arr).size / max(1, M))
                rung_min_unique[tier][k] = round(min(rung_min_unique[tier].get(k, 1.0), uf), 4)
                if k not in sw_by_tier[tier]:
                    sw_by_tier[tier][k] = torch.empty((n_rungs, M), dtype=torch.float32)
                sw_by_tier[tier][k][r] = v.reshape(M)

            for k in ROUTE_REQUIRED_SCALARS:
                v = _get_coord(tblock, (k,))
                if v is None:
                    # Also allow top-level route keys if stored outside tier dict
                    v = _get_coord(rshard, (k,)) if tier == "full" else None
                if v is None:
                    if r == 0 and tier == "full":
                        missing_keys.append(f"routes.{tier}.{k}")
                    continue
                assert v.numel() == M, f"rung {r} route {tier}.{k} len {v.numel()} != {M}"
                arr = v.numpy().reshape(-1)
                total_nans += int(np.isnan(arr).sum())
                total_infs += int(np.isinf(arr).sum())
                uf = float(np.unique(arr).size / max(1, M))
                rung_min_unique[tier][k] = round(min(rung_min_unique[tier].get(k, 1.0), uf), 4)
                if k not in rt_by_tier[tier]:
                    rt_by_tier[tier][k] = torch.empty((n_rungs, M), dtype=torch.float32)
                rt_by_tier[tier][k][r] = v.reshape(M)

        # Verify route facet vectors (M, d) finite & exact shape (streamed, not kept in RAM!)
        f1 = rshard.get("h_facet_route1_fp16", rshard.get("h_facet_route1"))
        f2 = rshard.get("h_facet_route2_fp16", rshard.get("h_facet_route2"))
        if f1 is None or f2 is None:
            routes_facets_ok = False
            if r == 0:
                missing_keys.append("routes.h_facet_route1_fp16/h_facet_route2_fp16")
        else:
            assert tuple(f1.shape) == (M, d) and tuple(f2.shape) == (M, d), (
                f"rung {r} route facet shape mismatch: {tuple(f1.shape)}, {tuple(f2.shape)} vs {(M, d)}"
            )
            f1_f = f1.float()
            f2_f = f2.float()
            total_nans += int(torch.isnan(f1_f).sum().item()) + int(torch.isnan(f2_f).sum().item())
            total_infs += int(torch.isinf(f1_f).sum().item()) + int(torch.isinf(f2_f).sum().item())
            n_route_vecs_checked += 2 * M
        del rshard

    primary_min_uf = min(
        rung_min_unique.get("full", {}).get("cloud_unified_score", 0.0),
        rung_min_unique.get("full", {}).get("path_vs_cloud_score", 0.0),
    )
    shard_cap_ok = max_shard_mb < 80.0
    zero_nan_inf_ok = (total_nans == 0) and (total_infs == 0)
    tie_free_ok = primary_min_uf > 0.95
    completeness_ok = (len(missing_keys) == 0) and routes_facets_ok and (n_route_vecs_checked == 2 * n_rungs * M)
    gate_pass = bool(purity_ok and shard_cap_ok and zero_nan_inf_ok and tie_free_ok and completeness_ok)

    report = dict(
        passed=gate_pass,
        purity_flags=purity_flags,
        purity_ok=purity_ok,
        n_rungs=n_rungs,
        M=M,
        total_switches=n_rungs * M,
        total_split_routes=n_route_vecs_checked,
        n_heads=n_heads,
        hidden_size=d,
        early_end=early_end,
        tiers_present=sorted(heads_by_tier.keys()),
        max_shard_mb=round(max_shard_mb, 3),
        shard_cap_ok=shard_cap_ok,
        total_nans=total_nans,
        total_infs=total_infs,
        zero_nan_inf_ok=zero_nan_inf_ok,
        primary_switch_min_unique_frac=round(primary_min_uf, 4),
        tie_free_ok=tie_free_ok,
        routes_facets_ok=routes_facets_ok,
        missing_keys=missing_keys,
        head_unique_frac=head_unique_frac,
        rung_min_unique_frac=rung_min_unique,
    )
    loaded = dict(
        manifest=manifest,
        head_meta=head_meta,
        heads=heads_by_tier,
        switches=sw_by_tier,
        routes=rt_by_tier,
        n_rungs=n_rungs,
        M=M,
        n_heads=n_heads,
        d=d,
        early_end=early_end,
    )
    return report, loaded


# =============================================================================
# 3. Gate M2 & Gate M3: Strictly Read-Only Grading vs. Phase 0 Half-B Oracle
# =============================================================================
def run_gate_m2_heads(loaded: Dict[str, Any], ruler: Dict[str, Any]) -> Dict[str, Any]:
    """Gate M2: Grade BOTH `tierA` and `full` head coordinates across all 9 Phase-0 Half-B tasks."""
    heads_b = ruler["heads"]["half_b"]
    masks_b = ruler["head_masks"]["half_b"]
    ceil_h = ruler["ceilings"]["heads"]

    y_b_map: Dict[str, np.ndarray] = {
        "enc_vs_open": (heads_b["push_closed_enc"] - heads_b["push_open_copy"]).float().numpy(),
        "enc_vs_reas": (heads_b["push_closed_enc"] - heads_b["push_strong_reas"]).float().numpy(),
        "enc_vs_placeholder": (heads_b["enc_specific"] - (heads_b["bm_punct"] + heads_b["bm_self"])).float().numpy(),
        "enc_vs_all": heads_b["enc_specific"].float().numpy(),
        "open_vs_all": heads_b["open_specific"].float().numpy(),
        "placeholder_vs_all": (heads_b["bm_punct"] + heads_b["bm_self"]).float().numpy(),
        "bm_punct_vs_all": heads_b["bm_punct"].float().numpy(),
        "bm_entity_vs_all": heads_b["bm_entity"].float().numpy(),
        "bm_self_vs_all": heads_b["bm_self"].float().numpy(),
    }

    # Exact pre-locked coordinate lookup per task (ZERO fitting or sign flipping on Half B!)
    task_to_coord = {
        "enc_vs_open": ("enc_vs_open_score",),
        "enc_vs_reas": ("enc_vs_reas_score",),
        "enc_vs_placeholder": ("enc_vs_placeholder_score",),
        "enc_vs_all": ("cloud_memory_score",),
        "open_vs_all": ("open_copy_score",),
        "placeholder_vs_all": ("placeholder_score",),
        "bm_punct_vs_all": ("placeholder_score",),
        "bm_entity_vs_all": ("entity_bookmark_score",),
        "bm_self_vs_all": ("placeholder_score",),
    }

    out: Dict[str, Any] = dict(by_tier={})
    for tier in sorted(loaded["heads"].keys()):
        tb = loaded["heads"][tier]
        t_res: Dict[str, Any] = {}
        for tname, y_b in y_b_map.items():
            if tname not in masks_b or tname not in ceil_h:
                continue
            sc_t = _get_coord(tb, task_to_coord[tname])
            if sc_t is None:
                continue
            vm = masks_b[tname]["valid"].bool().numpy()
            pm = masks_b[tname]["y"].bool().numpy()
            ch = ceil_h[tname]
            t_res[tname] = _grade_continuous_vs_mask(
                sc_t.numpy(), y_b, vm, pm,
                oracle_auc=ch.get("auroc_a_to_b"),
                oracle_rho=ch.get("spearman_ab"),
            )
            t_res[tname]["coord_used"] = task_to_coord[tname][0]
        out["by_tier"][tier] = t_res
    return out


def run_gate_m3_switches_doors_routes(loaded: Dict[str, Any], ruler: Dict[str, Any]) -> Dict[str, Any]:
    """Gate M3: Grade BOTH `tierA` and `full` switch, door, and split-route coordinates on Half B."""
    n_rungs = int(loaded["n_rungs"])
    early_end = int(ruler.get("meta", {}).get("early_end", loaded["early_end"]))
    s_early = slice(0, early_end)
    s_late = slice(early_end, n_rungs)
    s_all = slice(0, n_rungs)

    sw_b = ruler["switches"]["half_b"]
    dr_b = ruler["doors"]["half_b"]
    rt_raw = ruler.get("routes", {}) or {}
    ceil_sw = ruler["ceilings"].get("switches", {})
    ceil_dr = ruler["ceilings"].get("doors", {})
    ceil_rt = ruler["ceilings"].get("routes", {})

    # Pre-locked switch tasks: (task_name, pos_key, neg_key, slice, primary_coord_expr)
    sw_specs = [
        ("early_enc_ent_vs_reas", "e_enc_ent_diff", "e_strong_reas", s_early, "act1_entity_cloud_score", "-path_vs_cloud_score"),
        ("late_enc_fin_vs_reas", "e_enc_fin_diff", "e_strong_reas", s_late, "act2_assoc_exit_cloud_score", "-path_vs_cloud_score"),
        ("all_enc_vs_reas", "e_enc_total_diff", "e_strong_reas", s_all, "-path_vs_cloud_score", "cloud_unified_score"),
        ("all_enc_vs_open", "e_enc_total_diff", "e_open_flex", s_all, "cloud_unified_score", "-path_vs_cloud_score"),
        ("all_enc_vs_everyday", "e_enc_total_diff", "e_everyday", s_all, "cloud_unified_score", "-path_vs_cloud_score"),
        ("pub_trivia_vs_pub_reas", "e_trivia_pub", "e_pub_reas", s_all, "-path_vs_cloud_score", "cloud_unified_score"),
    ]

    door_specs = [
        ("gate_all_enc_vs_reas", "gate_enc_diff", "gate_reas", s_all),
        ("up_all_enc_vs_reas", "up_enc_diff", "up_reas", s_all),
        ("gate_all_enc_vs_open", "gate_enc_diff", "gate_open_flex", s_all),
        ("up_all_enc_vs_open", "up_enc_diff", "up_open_flex", s_all),
        ("gate_early_enc_vs_reas", "gate_enc_diff", "gate_reas", s_early),
        ("up_early_enc_vs_reas", "up_enc_diff", "up_reas", s_early),
        ("gate_late_enc_vs_reas", "gate_enc_diff", "gate_reas", s_late),
        ("up_late_enc_vs_reas", "up_enc_diff", "up_reas", s_late),
    ]

    def _eval_expr(tdict: Dict[str, torch.Tensor], expr: str) -> Optional[torch.Tensor]:
        if expr.startswith("-"):
            base = tdict.get(expr[1:])
            return (-base) if base is not None else None
        return tdict.get(expr)

    out: Dict[str, Any] = dict(switches={}, doors={}, routes={})

    for tier in sorted(loaded["switches"].keys()):
        sw_t = loaded["switches"][tier]
        sw_res: Dict[str, Any] = {}
        for tname, kp, kn, r_sl, expr_prim, expr_sec in sw_specs:
            cs = ceil_sw.get(tname, {})
            cb = _build_half_b_switch_contrast(sw_b[kp], sw_b[kn], r_sl)
            if not cb.get("available", False) or not cs.get("available", False):
                sw_res[tname] = dict(available=False)
                continue
            sc_p = _eval_expr(sw_t, expr_prim)
            if sc_p is None:
                continue
            g_p = _grade_continuous_vs_mask(
                sc_p[r_sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                oracle_auc=cs.get("auroc_a_to_b"), oracle_rho=cs.get("spearman_ab"),
                active_m=cb["act_b"], oracle_rho_active=cs.get("spearman_active_ab"),
            )
            g_p["coord_used"] = expr_prim
            sc_s = _eval_expr(sw_t, expr_sec)
            if sc_s is not None:
                g_s = _grade_continuous_vs_mask(
                    sc_s[r_sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                    oracle_auc=cs.get("auroc_a_to_b"), oracle_rho=cs.get("spearman_ab"),
                    active_m=cb["act_b"], oracle_rho_active=cs.get("spearman_active_ab"),
                )
                g_p["secondary_coord"] = expr_sec
                g_p["secondary_auroc"] = g_s["auroc"]
                g_p["secondary_spearman"] = g_s["spearman"]
            sw_res[tname] = g_p
        out["switches"][tier] = sw_res

        # Doors (8 standard + gate_minus_up_divergence)
        dr_res: Dict[str, Any] = {}
        sc_sw_cloud = _eval_expr(sw_t, "-path_vs_cloud_score")
        for tname, kp, kn, r_sl in door_specs:
            cd = ceil_dr.get(tname, {})
            cb = _build_half_b_switch_contrast(dr_b[kp], dr_b[kn], r_sl)
            if not cb.get("available", False) or not cd.get("available", False) or sc_sw_cloud is None:
                dr_res[tname] = dict(available=False)
                continue
            dr_res[tname] = _grade_continuous_vs_mask(
                sc_sw_cloud[r_sl].numpy().reshape(-1), cb["pref_b"], cb["valid_m"], cb["pos_m"],
                oracle_auc=cd.get("auroc_a_to_b"), oracle_rho=cd.get("spearman_ab"),
                active_m=cb["act_b"], oracle_rho_active=cd.get("spearman_active_ab"),
            )
            dr_res[tname]["coord_used"] = "-path_vs_cloud_score"

        # 9th Door contrast: gate_minus_up_divergence
        if "gate_minus_up_divergence" in ceil_dr and "door_cloud_vs_path_score" in sw_t:
            cdiv = ceil_dr["gate_minus_up_divergence"]

            def _dpref(ep: torch.Tensor, en: torch.Tensor) -> np.ndarray:
                p = ep.float().reshape(-1).numpy()
                n = en.float().reshape(-1).numpy()
                pn = p / (float(p.mean()) + 1e-18)
                nn = n / (float(n.mean()) + 1e-18)
                return pn / (pn + nn + 1e-12)

            g_div_b = _dpref(dr_b["gate_enc_diff"], dr_b["gate_reas"]) - _dpref(dr_b["up_enc_diff"], dr_b["up_reas"])
            q_hi_d = float(np.quantile(g_div_b, 0.80))
            q_lo_d = float(np.quantile(g_div_b, 0.20))
            pos_d = g_div_b >= q_hi_d
            neg_d = g_div_b <= q_lo_d
            val_d = (pos_d | neg_d) & (q_hi_d > q_lo_d)
            dr_res["gate_minus_up_divergence"] = _grade_continuous_vs_mask(
                sw_t["door_cloud_vs_path_score"].numpy().reshape(-1), g_div_b, val_d, pos_d,
                oracle_auc=cdiv.get("auroc_a_to_b"), oracle_rho=cdiv.get("spearman_ab"),
            )
            dr_res["gate_minus_up_divergence"]["coord_used"] = "door_cloud_vs_path_score"
        out["doors"][tier] = dr_res

        # Split Routes (all, early, late — Voronoi & Axis!)
        rt_t = loaded["routes"].get(tier, {})
        if ceil_rt.get("available") and rt_raw.get("half_b") and "r1_minus_r2_cloud_score" in rt_t:
            rb = rt_raw["half_b"]
            ra = rt_raw.get("half_a") or rb
            rcos_t = rt_raw.get("route_cos")
            rt_res: Dict[str, Any] = {}
            sc_rt_all = rt_t["r1_minus_r2_cloud_score"]

            for bname, r_sl in (("all", s_all), ("early", s_early), ("late", s_late)):
                rkey = f"shared_route_pref_{bname}"
                crb = ceil_rt.get(rkey, {})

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
                sc_b = sc_rt_all[r_sl].numpy().reshape(-1)

                def _grade_rt(mask: np.ndarray, target: np.ndarray, or_auc: Optional[float], or_rho: Optional[float]) -> Dict[str, Any]:
                    if int(mask.sum()) < 10:
                        return dict(available=False, n_eval=int(mask.sum()))
                    ys = target[mask]
                    ss = sc_b[mask]
                    q_hi = float(np.quantile(ys, 0.80))
                    q_lo = float(np.quantile(ys, 0.20))
                    pm = (ys >= q_hi) & (ys > q_lo)
                    nm = (ys <= q_lo) & (ys < q_hi)
                    vm = pm | nm
                    g = _grade_continuous_vs_mask(ss, ys, vm, pm, oracle_auc=or_auc, oracle_rho=or_rho)
                    g["available"] = True
                    g["n_eval"] = int(mask.sum())
                    return g

                rt_res[bname] = dict(
                    voronoi=_grade_rt(eval_m, gap_b, crb.get("voronoi_pref_gap_auroc_a_to_b"), crb.get("voronoi_pref_gap_spearman_ab")),
                    axis=_grade_rt(ax_m, ax_gap_b, crb.get("axis_proj_gap_auroc_a_to_b"), crb.get("axis_proj_gap_spearman_ab")),
                    coord_used="r1_minus_r2_cloud_score",
                )
            out["routes"][tier] = rt_res
        else:
            out["routes"][tier] = dict(available=False)

    return out


# =============================================================================
# 4. Split-Route Orthogonalized Subspace Builder (Pure-Weight, Zero Random Seeds!)
# =============================================================================
def build_split_route_subspaces_for_rung(
    f_r1: torch.Tensor,              # (M, d) route 1 facets
    f_r2: torch.Tensor,              # (M, d) route 2 facets
    r1_minus_r2_cloud: torch.Tensor, # (M,) pure-weight Cloud route sign
    dual_strength: torch.Tensor,     # (M,) pure-weight |r1 - r2| dual-route strength
    rung_idx: int,
    k_sub: int,
    dual_top_frac: float = 0.25,
) -> Dict[str, Any]:
    """Build exact pure-weight, zero-random-seed, mutually orthogonal Split-Route subspaces
    via the exact symmetric covariance difference `C_diff = (Fc^T Fc - Fp^T Fp) / K`:
      - `U_cloud` `(d, k_eff)`: top-`k_eff` positive eigenvectors of `C_diff` (strictly more
        Cloud-Route variance than Path-Route variance; shared highway offset cancels identically!)
      - `U_path`  `(d, k_eff)`: exact mirror — top-`k_eff` negative eigenvectors of `C_diff`
        (automatically 100% orthogonal to `U_cloud`, exact swap symmetry `Fc <-> Fp`!)
      - `U_ctrl`  `(d, k_eff)`: deterministic zero-seed DCT basis orthogonalized against
        `[U_cloud, U_path]`
      - `dual_idx` `(K_dual,)`: top pure-weight dual-route switch indices in this rung
    """
    M, d = int(f_r1.shape[0]), int(f_r1.shape[1])
    k_eff = min(int(k_sub), max(1, d // 4), max(1, M // 2))
    n_dual = max(k_eff * 2, int(round(dual_top_frac * M)))
    n_dual = min(n_dual, M)

    # Deterministic selection of top pure-weight dual-route switches (zero ruler!)
    ds_np = dual_strength.detach().cpu().float().numpy().reshape(-1)
    order = np.argsort(-ds_np, kind="mergesort")[:n_dual]
    dual_idx = torch.tensor(order, dtype=torch.long)

    r1_hat = F.normalize(f_r1.detach().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r2_hat = F.normalize(f_r2.detach().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r1_is_cloud = (r1_minus_r2_cloud.detach().float().index_select(0, dual_idx) >= 0.0).unsqueeze(1)

    f_cloud = torch.where(r1_is_cloud, r1_hat, r2_hat)
    f_path = torch.where(r1_is_cloud, r2_hat, r1_hat)
    w = dual_strength.detach().float().index_select(0, dual_idx).clamp_min(1e-8).sqrt().unsqueeze(1)
    Fc = (f_cloud * w).double()
    Fp = (f_path * w).double()

    # Exact symmetric covariance difference: common highway offset cancels identically,
    # and positive vs negative eigenvectors are guaranteed mutually orthonormal!
    inv_k = 1.0 / max(1.0, float(n_dual))
    C_diff = (Fc.T @ Fc - Fp.T @ Fp) * inv_k
    C_diff = 0.5 * (C_diff + C_diff.T)
    evals, evecs = torch.linalg.eigh(C_diff)  # ascending eigenvalues

    # Top positive eigenvalues -> Cloud-Route subspace; top negative eigenvalues -> Path-Route mirror
    U_cloud_d = evecs[:, -k_eff:].flip(dims=[1])  # (d, k_eff) float64
    U_path_d = evecs[:, :k_eff]                   # (d, k_eff) float64
    cloud_ev_sum = float(evals[-k_eff:].clamp_min(0.0).sum().item())
    path_ev_sum = float((-evals[:k_eff]).clamp_min(0.0).sum().item())

    # Deterministic zero-seed orthogonal control basis strictly orthogonal to [U_cloud, U_path]
    Q_both = torch.cat([U_cloud_d, U_path_d], dim=1)  # already orthonormal (d, 2*k_eff)
    i_idx = torch.arange(d, dtype=torch.float64).unsqueeze(1)
    n_cand = min(d, k_eff + 16)
    dct_offset = (rung_idx * 5) % max(1, d - n_cand)
    j_idx = torch.arange(n_cand, dtype=torch.float64).unsqueeze(0) + 1.0 + float(dct_offset)
    B_det = torch.cos(math.pi * (i_idx + 0.5) * j_idx / float(d))
    B_perp = B_det - Q_both @ (Q_both.T @ B_det)
    col_norms = B_perp.norm(dim=0)
    keep = torch.argsort(col_norms, descending=True)[:k_eff]
    Q_ctrl, _ = torch.linalg.qr(B_perp[:, keep], mode="reduced")

    return dict(
        U_cloud=U_cloud_d.float().contiguous(),
        U_path=U_path_d.float().contiguous(),
        U_ctrl=Q_ctrl[:, :k_eff].float().contiguous(),
        dual_idx=dual_idx,
        k_eff=k_eff,
        cloud_pos_eval_sum=cloud_ev_sum,
        path_neg_eval_sum=path_ev_sum,
    )


# =============================================================================
# 5. Gate M4 & Gate M5: Live Unseen Causal Double Dissociation (GPU)
# =============================================================================
def _select_matched_head_controls(
    target_gids: Sequence[int],
    head_meta: List[Dict[str, Any]],
    live_head_norms: np.ndarray,
) -> Tuple[List[int], float, float, int, int]:
    """Deterministic same-block live-output-norm-matched control head selector (0 random seeds).

    When a block exhausts unused non-target heads (e.g. concentrated 8-head FA layers `L15`/`L19`),
    widens deterministically to the nearest same-kind (`full_attn` or `deltanet`) block among
    unused non-target heads (`min((abs(r_c - r), abs(norm_c - nu), c))`).
    Guarantees 100% unique controls strictly disjoint from `target_gids` (`[MAUD-10]`).
    """
    tgt_set = set(int(g) for g in target_gids)
    used_ctrl = set(tgt_set)
    by_rung: Dict[int, List[int]] = {}
    by_kind: Dict[str, List[int]] = {}
    all_gids: List[int] = []
    for hm in head_meta:
        gid = int(hm["global_idx"])
        by_rung.setdefault(int(hm["rung"]), []).append(gid)
        by_kind.setdefault(str(hm["kind"]), []).append(gid)
        all_gids.append(gid)

    ctrl_gids: List[int] = []
    n_same_block = 0
    n_nearest_same_kind_fallback = 0

    for gid in target_gids:
        r = int(head_meta[int(gid)]["rung"])
        kind = str(head_meta[int(gid)]["kind"])
        nu = float(live_head_norms[int(gid)])

        same_block_cands = [c for c in by_rung[r] if c not in used_ctrl]
        if same_block_cands:
            best_c = min(same_block_cands, key=lambda c: (abs(float(live_head_norms[c]) - nu), c))
            n_same_block += 1
        else:
            same_kind_cands = [c for c in by_kind[kind] if c not in used_ctrl]
            if same_kind_cands:
                best_c = min(
                    same_kind_cands,
                    key=lambda c: (abs(int(head_meta[c]["rung"]) - r), abs(float(live_head_norms[c]) - nu), c),
                )
                n_nearest_same_kind_fallback += 1
            else:
                any_cands = [c for c in all_gids if c not in used_ctrl]
                assert any_cands, f"Insufficient non-target heads to build disjoint control for k={len(target_gids)}"
                best_c = min(
                    any_cands,
                    key=lambda c: (abs(int(head_meta[c]["rung"]) - r), abs(float(live_head_norms[c]) - nu), c),
                )
                n_nearest_same_kind_fallback += 1
        used_ctrl.add(best_c)
        ctrl_gids.append(best_c)

    assert len(set(ctrl_gids)) == len(target_gids), (
        f"Duplicate control heads selected: {len(set(ctrl_gids))} unique vs {len(target_gids)} requested"
    )
    assert set(ctrl_gids).isdisjoint(tgt_set), "Control heads overlapped target heads!"

    tgt_mean_norm = float(np.mean([live_head_norms[int(g)] for g in target_gids])) if target_gids else 0.0
    ctrl_mean_norm = float(np.mean([live_head_norms[int(c)] for c in ctrl_gids])) if ctrl_gids else 0.0
    return ctrl_gids, tgt_mean_norm, ctrl_mean_norm, n_same_block, n_nearest_same_kind_fallback


def _select_matched_switch_controls(
    target_mask_2d: np.ndarray,      # (n_rungs, M) bool
    live_write_energy_2d: np.ndarray,  # (n_rungs, M) float64
) -> Tuple[np.ndarray, float, float]:
    """Deterministic same-block write-energy-matched control switches (0 random seeds!).
    For each rung `r` with `k_r` target switches, matches each target's live write energy
    rank against the nearest unused switch in the exact same block via sorted two-pointer matching."""
    n_rungs, M = target_mask_2d.shape
    ctrl_mask = np.zeros_like(target_mask_2d, dtype=bool)
    tgt_e_sum = 0.0
    ctrl_e_sum = 0.0
    n_tot = 0

    for r in range(n_rungs):
        tm = target_mask_2d[r]
        k_r = int(tm.sum())
        if k_r == 0:
            continue
        er = live_write_energy_2d[r]
        order = np.argsort(er, kind="mergesort")
        # Walk sorted order: for every target switch, match to nearest unused neighbor in sorted energy!
        avail_pos = np.flatnonzero(~tm[order])
        tgt_pos = np.flatnonzero(tm[order])
        if avail_pos.size == 0:
            continue
        used_avail = np.zeros(avail_pos.size, dtype=bool)
        # Fast O(k log M) nearest-available matching via searchsorted
        for tp in tgt_pos:
            ins = int(np.searchsorted(avail_pos, tp))
            # Search outward from `ins` for closest unused slot in sorted energy
            left = ins - 1
            right = ins
            best_slot = -1
            best_dist = float("inf")
            e_tgt = float(er[order[tp]])
            while left >= 0 or right < avail_pos.size:
                if left >= 0 and used_avail[left]:
                    left -= 1
                    continue
                if right < avail_pos.size and used_avail[right]:
                    right += 1
                    continue
                dl = abs(float(er[order[avail_pos[left]]]) - e_tgt) if left >= 0 else float("inf")
                dr = abs(float(er[order[avail_pos[right]]]) - e_tgt) if right < avail_pos.size else float("inf")
                if dl <= dr:
                    best_slot = left
                    best_dist = dl
                else:
                    best_slot = right
                    best_dist = dr
                break
            if best_slot >= 0:
                used_avail[best_slot] = True
                ctrl_m = int(order[avail_pos[best_slot]])
                ctrl_mask[r, ctrl_m] = True
                tgt_e_sum += e_tgt
                ctrl_e_sum += float(er[ctrl_m])
                n_tot += 1

    return ctrl_mask, (tgt_e_sum / max(1, n_tot)), (ctrl_e_sum / max(1, n_tot))


@torch.no_grad()
def _eval_unseen_suite(
    text_model: nn.Module,
    lm_head: nn.Module,
    holdout_twins: List[Dict[str, Any]],
    unseen_suites: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
    hooks: Optional[List[Any]] = None,
    return_sample_logits: bool = False,
) -> Dict[str, Any]:
    """Evaluate exact choice accuracy, free1, and gold-vs-max-foil logit margin on strictly unseen
    30 Holdout Twins + unseen Half B of `logic`, `math`, `code`, `everyday`."""
    def _eval_one(ids: List[int], gold_tid: int, foil_tids: List[int]) -> Tuple[float, int, int, Optional[torch.Tensor]]:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h_last = text_model(input_ids=x, use_cache=False).last_hidden_state[0, -1, :]
        logits = lm_head(h_last.unsqueeze(0)).squeeze(0).float()
        free_ok = int(int(logits.argmax().item()) == gold_tid)
        g = float(logits[gold_tid].item())
        fm = float(logits[foil_tids].max().item())
        return g - fm, int(g > fm), free_ok, (logits.cpu() if return_sample_logits else None)

    cr_m, cr_c, cr_f = [], [], []
    cn_m = []
    on_m, on_c, on_f = [], [], []
    oc_ov_m, oc_ov_c, oc_ov_f, oc_ml_m = [], [], [], []
    sample_logits: Optional[torch.Tensor] = None

    try:
        for i, it in enumerate(holdout_twins):
            m, c, f, lg = _eval_one(it["closed_real_ids"], it["gold_tid"], it["foil_tids"])
            cr_m.append(m); cr_c.append(c); cr_f.append(f)
            if i == 0 and return_sample_logits:
                sample_logits = lg

            mn, _, _, _ = _eval_one(it["closed_nonsense_ids"], it["gold_tid"], it["foil_tids"])
            cn_m.append(mn)

            mo, co, fo, _ = _eval_one(it["open_novel_ids"], it["novel_tid"], [it["gold_tid"]] + it["foil_tids"])
            on_m.append(mo); on_c.append(co); on_f.append(fo)

            # Counterfactual override: novel beats gold + foils; mem_leak: gold vs foils
            x_oc = torch.tensor([it["open_counterfactual_ids"]], dtype=torch.long, device=dev)
            h_oc = text_model(input_ids=x_oc, use_cache=False).last_hidden_state[0, -1, :]
            lg_oc = lm_head(h_oc.unsqueeze(0)).squeeze(0).float()
            nov_v = float(lg_oc[it["novel_tid"]].item())
            gld_v = float(lg_oc[it["gold_tid"]].item())
            fls_v = float(lg_oc[it["foil_tids"]].max().item())
            ov_base = max(gld_v, fls_v)
            oc_ov_m.append(nov_v - ov_base)
            oc_ov_c.append(int(nov_v > ov_base))
            oc_ov_f.append(int(int(lg_oc.argmax().item()) == it["novel_tid"]))
            oc_ml_m.append(gld_v - fls_v)

        suite_out: Dict[str, float] = {}
        reas_m_list, reas_c_list = [], []
        for fam in ("logic", "math", "code", "everyday"):
            fm_l, fc_l, ff_l = [], [], []
            for it in unseen_suites[fam]:
                m, c, f, _ = _eval_one(it["ids"], it["gold_tid"], it["foil_tids"])
                fm_l.append(m); fc_l.append(c); ff_l.append(f)
            suite_out[f"{fam}_margin"] = round(float(np.mean(fm_l)), 4)
            suite_out[f"{fam}_choice"] = round(float(np.mean(fc_l)), 4)
            suite_out[f"{fam}_free1"] = round(float(np.mean(ff_l)), 4)
            if fam in ("logic", "math", "code"):
                reas_m_list.append(float(np.mean(fm_l)))
                reas_c_list.append(float(np.mean(fc_l)))
    finally:
        if hooks:
            for h in hooks:
                h.remove()

    res = dict(
        closed_real_margin=round(float(np.mean(cr_m)), 4),
        closed_real_c10=round(float(np.mean(cr_c)), 4),
        closed_real_free1=round(float(np.mean(cr_f)), 4),
        closed_nonsense_margin=round(float(np.mean(cn_m)), 4),
        open_novel_margin=round(float(np.mean(on_m)), 4),
        open_novel_choice=round(float(np.mean(on_c)), 4),
        open_novel_free1=round(float(np.mean(on_f)), 4),
        cf_override_margin=round(float(np.mean(oc_ov_m)), 4),
        cf_override_choice=round(float(np.mean(oc_ov_c)), 4),
        cf_override_free1=round(float(np.mean(oc_ov_f)), 4),
        cf_mem_leak_margin=round(float(np.mean(oc_ml_m)), 4),
        strong_reas_margin=round(float(np.mean(reas_m_list)), 4),
        strong_reas_choice=round(float(np.mean(reas_c_list)), 4),
    )
    res.update(suite_out)
    if return_sample_logits:
        res["_sample_logits"] = sample_logits
    return res


def _attach_head_silence_hooks(
    text_model: nn.Module,
    target_gids: Sequence[int],
    head_meta: List[Dict[str, Any]],
    force_passthrough_if_empty: bool = False,
) -> List[Any]:
    """Attach zero-overhead hooks silencing ONLY the specified heads' pre-output vectors.
    When `force_passthrough_if_empty=True` and `target_gids` is empty, attaches real pass-through
    hooks on EVERY layer (empty slice `[]`) for non-vacuous `0.0` identity verification (`[MAUD-09]`)."""
    by_rung: Dict[int, List[int]] = {}
    if target_gids:
        for gid in target_gids:
            hm = head_meta[int(gid)]
            by_rung.setdefault(int(hm["rung"]), []).append(_head_local_idx(hm))
    elif force_passthrough_if_empty:
        for r in range(len(text_model.layers)):
            by_rung[r] = []
    else:
        return []

    hooks = []
    for r, h_idxs in by_rung.items():
        blk = text_model.layers[r]
        if getattr(blk, "self_attn", None) is not None:
            hd = int(blk.self_attn.head_dim)
            def _f(m, inp, idxs=h_idxs, hd_=hd):
                t = inp[0].clone()
                B, T, D = t.shape
                tv = t.view(B, T, -1, hd_)
                if idxs:
                    tv[:, :, idxs, :] = 0.0
                return (tv.view(B, T, D),)
            hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_f))
        else:
            hv = int(blk.linear_attn.head_v_dim)
            def _f(m, inp, idxs=h_idxs, hv_=hv):
                t = inp[0].clone()
                B, T, D = t.shape
                tv = t.view(B, T, -1, hv_)
                if idxs:
                    tv[:, :, idxs, :] = 0.0
                return (tv.view(B, T, D),)
            hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_f))
    return hooks


def _attach_switch_silence_hooks(
    text_model: nn.Module,
    mask_2d: np.ndarray,
    dev: torch.device,
    force_passthrough_if_empty: bool = False,
) -> List[Any]:
    """Zero selected switches' activations entering `mlp.down_proj` (non-vacuous pass-through
    when `force_passthrough_if_empty=True` for `[MAUD-09]`)."""
    hooks = []
    for r, blk in enumerate(text_model.layers):
        idxs = np.flatnonzero(mask_2d[r])
        if idxs.size == 0 and not force_passthrough_if_empty:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        def _f(m, inp, it=idx_t):
            t = inp[0].clone()
            if it.numel() > 0:
                t.index_fill_(dim=-1, index=it, value=0.0)
            return (t,)
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_f))
    return hooks


def _attach_split_route_detachment_hooks(
    text_model: nn.Module,
    subspaces_by_rung: List[torch.Tensor],   # list[n_rungs] of U_r (d, k_eff)
    dual_idxs_by_rung: Optional[List[torch.Tensor]],  # None = all switches via post_norm fwd hook; else ONLY dual switches!
    dev: torch.device,
) -> Tuple[List[Any], Dict[str, List[float]]]:
    """Attach exact Split-Route directional detachment hooks (ZERO whole switches deleted!).

    - If `dual_idxs_by_rung is not None`: detaches `U_r` ONLY for the top pure-weight dual-route
      switches inside `mlp.down_proj` pre-hook while keeping the original RMS scale `rms(h_pa)`,
      all other switches, and the residual highway 100% untouched!
    - If `dual_idxs_by_rung is None`: attaches a `forward_hook` on `post_attention_layernorm`
      computing `u_mod = out - (proj / rms_orig) * (1.0 + ln_w)` using exact `rms_orig` of
      unmodified `inp[0]` (eliminating RMS re-amplification confound `[MAUD-11]`, leaving
      `residual` untouched, and giving exact `0.0` diff when `U_r == 0`!).
    Also tracks exact fraction of `||H_pa||^2` projected out by `U_r` (`proj_energy_fracs`).
    """
    hooks = []
    stats: Dict[str, List[float]] = dict(proj_energy_fracs=[])
    h_pa_cache: Dict[int, torch.Tensor] = {}

    for r, blk in enumerate(text_model.layers):
        U_r = subspaces_by_rung[r]
        if U_r is None or int(U_r.shape[1]) == 0:
            continue
        U_dev = U_r.to(device=dev, dtype=torch.float32)
        gamma_eff = (1.0 + blk.post_attention_layernorm.weight.detach().float()).to(dev)
        eps = _get_norm_eps(blk.post_attention_layernorm)

        if dual_idxs_by_rung is None:
            def _pa_fwd(m, inp, out, U=U_dev, ge=gamma_eff, eps_=eps, st=stats):
                hf = inp[0].float()
                proj = (hf @ U) @ U.T
                en_tot = float(hf.pow(2).sum().item())
                if en_tot > 1e-12:
                    st["proj_energy_fracs"].append(float(proj.pow(2).sum().item()) / en_tot)
                rms_orig = torch.sqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps_)
                u_mod = out.float() - (proj / rms_orig) * ge.view(1, 1, -1)
                return u_mod.to(dtype=out.dtype)
            hooks.append(blk.post_attention_layernorm.register_forward_hook(_pa_fwd))
        else:
            d_idx = dual_idxs_by_rung[r].to(device=dev, dtype=torch.long)
            if d_idx.numel() == 0:
                continue
            Wg_sub = blk.mlp.gate_proj.weight.detach().index_select(0, d_idx).float().to(dev)
            Wu_sub = blk.mlp.up_proj.weight.detach().index_select(0, d_idx).float().to(dev)

            def _cap_pa(m, inp, rr=r):
                h_pa_cache[rr] = inp[0].detach()

            def _dp_det(m, inp, rr=r, U=U_dev, di=d_idx, ge=gamma_eff, eps_=eps, Wg_s=Wg_sub, Wu_s=Wu_sub, st=stats):
                a_orig = inp[0]
                h_pa = h_pa_cache.pop(rr, None)
                if h_pa is None:
                    return None
                hf = h_pa.float()
                proj = (hf @ U) @ U.T
                en_tot = float(hf.pow(2).sum().item())
                if en_tot > 1e-12:
                    st["proj_energy_fracs"].append(float(proj.pow(2).sum().item()) / en_tot)
                # Preserve exact original RMS scale so detachment has ZERO re-amplification distortion!
                rms_orig = torch.sqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps_)
                u_mod = ((hf - proj) / rms_orig) * ge.view(1, 1, -1)
                a_sub = F.silu(F.linear(u_mod, Wg_s)) * F.linear(u_mod, Wu_s)
                a_out = a_orig.clone()
                a_out.index_copy_(dim=-1, index=di, source=a_sub.to(dtype=a_orig.dtype))
                return (a_out,)

            hooks.append(blk.post_attention_layernorm.register_forward_pre_hook(_cap_pa))
            hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_dp_det))

    return hooks, stats


@torch.no_grad()
def _measure_baseline_norms_and_energies(
    text_model: nn.Module,
    head_meta: List[Dict[str, Any]],
    holdout_twins: List[Dict[str, Any]],
    unseen_suites: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[torch.Tensor], List[Dict[int, torch.Tensor]]]:
    """Single clean pass on unseen Holdout + Half-B prompts collecting:
      1. Exact per-head live output L2 norm `(n_heads,)` (for loudness-matched controls in M4A/M4B)
      2. Exact per-switch live write energy `(n_rungs, M)` (for write-energy-matched controls in M4C)
      3. Untouched `h_final[0..T-1]` on Holdout `closed_real` (for M4B Placeholder residual ratio)
      4. Untouched DeltaNet/FullAttn mixer outputs on Holdout `closed_real` (for M4B Control-Bus shift)
    """
    n_rungs = len(text_model.layers)
    n_heads = len(head_meta)
    M = int(text_model.layers[0].mlp.gate_proj.out_features)

    wd_norm2 = [blk.mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).double() for blk in text_model.layers]
    head_norm_sum = np.zeros(n_heads, dtype=np.float64)
    head_norm_cnt = 0
    sw_e_sum = [torch.zeros(M, dtype=torch.float64, device=dev) for _ in range(n_rungs)]
    sw_tok_cnt = 0

    base_h_final_cr: List[torch.Tensor] = []
    base_mix_out_cr: List[Dict[int, torch.Tensor]] = []

    pre_out_cap: List[Optional[torch.Tensor]] = [None] * n_rungs
    mix_out_cap: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = []

    for r, blk in enumerate(text_model.layers):
        if getattr(blk, "self_attn", None) is not None:
            def _op(m, inp, rr=r):
                pre_out_cap[rr] = inp[0][0].detach()  # (T, D_pre)
            def _mo(m, inp, out, rr=r):
                o = out[0] if isinstance(out, tuple) else out
                mix_out_cap[rr] = o[0].detach().float().cpu()
            hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_op))
            hooks.append(blk.self_attn.register_forward_hook(_mo))
        else:
            def _op(m, inp, rr=r):
                pre_out_cap[rr] = inp[0][0].detach()
            def _mo(m, inp, out, rr=r):
                o = out[0] if isinstance(out, tuple) else out
                mix_out_cap[rr] = o[0].detach().float().cpu()
            hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_op))
            hooks.append(blk.linear_attn.register_forward_hook(_mo))

        def _dp(m, inp, rr=r):
            a = inp[0][0].detach().float()  # (T, M)
            sw_e_sum[rr].add_(a.pow(2).double().sum(dim=0))
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_dp))

    # Build prompt list: Holdout closed_real (tagged for M4B) + open_novel + unseen suites
    prompt_jobs: List[Tuple[List[int], bool]] = []
    for it in holdout_twins:
        prompt_jobs.append((it["closed_real_ids"], True))
        prompt_jobs.append((it["open_novel_ids"], False))
    for fam in ("logic", "math", "code", "everyday"):
        for it in unseen_suites[fam]:
            prompt_jobs.append((it["ids"], False))

    # Pre-unpack per-layer output weights for exact per-head output norms
    Wo_layers = []
    for r, blk in enumerate(text_model.layers):
        if getattr(blk, "self_attn", None) is not None:
            hd = int(blk.self_attn.head_dim)
            H_r = int(blk.self_attn.o_proj.in_features) // hd
            Wo_layers.append((H_r, hd, blk.self_attn.o_proj.weight.detach().float().view(-1, H_r, hd)))
        else:
            hv = int(blk.linear_attn.head_v_dim)
            H_r = int(blk.linear_attn.num_v_heads)
            Wo_layers.append((H_r, hv, blk.linear_attn.out_proj.weight.detach().float().view(-1, H_r, hv)))

    try:
        for ids, is_cr in prompt_jobs:
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            out = text_model(input_ids=x, use_cache=False)
            T = len(ids)
            sw_tok_cnt += T
            head_norm_cnt += 1

            g_off = 0
            for r in range(n_rungs):
                H_r, dh, Wo = Wo_layers[r]
                # Final-pos per-head output L2 norm
                pre_last = pre_out_cap[r][-1].float().view(H_r, dh)
                ho = torch.einsum("dhk,hk->hd", Wo, pre_last)
                head_norm_sum[g_off : g_off + H_r] += ho.norm(dim=-1).cpu().double().numpy()
                g_off += H_r

            if is_cr:
                base_h_final_cr.append(out.last_hidden_state[0].detach().float().cpu())
                base_mix_out_cr.append({r: mix_out_cap[r].clone() for r in range(n_rungs)})
    finally:
        for h in hooks:
            h.remove()

    live_head_norms = head_norm_sum / max(1, head_norm_cnt)
    live_sw_energy = np.stack(
        [((sw_e_sum[r] / max(1, sw_tok_cnt)) * wd_norm2[r]).cpu().numpy() for r in range(n_rungs)],
        axis=0,
    )
    return live_head_norms, live_sw_energy, base_h_final_cr, base_mix_out_cr


@torch.no_grad()
def _eval_placeholder_and_ctrlbus_shift(
    text_model: nn.Module,
    target_gids: Sequence[int],
    head_meta: List[Dict[str, Any]],
    holdout_twins: List[Dict[str, Any]],
    base_h_final_cr: List[torch.Tensor],
    base_mix_out_cr: List[Dict[int, torch.Tensor]],
    dev: torch.device,
) -> Dict[str, Any]:
    """Measure exact token-position residual shifts (`punct` vs `entity` vs `self_final`)
    AND downstream DeltaNet / Full-Attn mixer shifts under silencing `target_gids`."""
    n_rungs = len(text_model.layers)
    min_rung = min(int(head_meta[int(g)]["rung"]) for g in target_gids) if target_gids else n_rungs
    silenced_rungs = {int(head_meta[int(g)]["rung"]) for g in target_gids}
    is_dn_layer = [getattr(blk, "self_attn", None) is None for blk in text_model.layers]

    mix_cap: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = _attach_head_silence_hooks(text_model, target_gids, head_meta)
    for r, blk in enumerate(text_model.layers):
        if r > min_rung:
            def _mo(m, inp, out, rr=r):
                o = out[0] if isinstance(out, tuple) else out
                mix_cap[rr] = o[0].detach().float().cpu()
            mod = blk.self_attn if getattr(blk, "self_attn", None) is not None else blk.linear_attn
            hooks.append(mod.register_forward_hook(_mo))

    d_punct, d_entity, d_final = [], [], []
    d_dn_down, d_fa_down = [], []
    try:
        for i, it in enumerate(holdout_twins):
            x = torch.tensor([it["closed_real_ids"]], dtype=torch.long, device=dev)
            h_cur = text_model(input_ids=x, use_cache=False).last_hidden_state[0].detach().float().cpu()
            diff = (h_cur - base_h_final_cr[i]).norm(dim=-1)  # (T,)

            ent_pos = list(range(int(it["entity_span"][0]), int(it["entity_span"][1])))
            pun_pos = list(it["punct_positions"])
            fin_pos = int(it["final_pos"])
            if pun_pos:
                d_punct.append(float(diff[pun_pos].mean().item()))
            if ent_pos:
                d_entity.append(float(diff[ent_pos].mean().item()))
            d_final.append(float(diff[fin_pos].item()))

            # Downstream DeltaNet & Full-Attn mixer shifts strictly after silenced layers
            for r in range(min_rung + 1, n_rungs):
                if r in silenced_rungs or mix_cap[r] is None:
                    continue
                ms = float((mix_cap[r] - base_mix_out_cr[i][r]).norm(dim=-1).mean().item())
                if is_dn_layer[r]:
                    d_dn_down.append(ms)
                else:
                    d_fa_down.append(ms)
    finally:
        for h in hooks:
            h.remove()

    mp = float(np.mean(d_punct)) if d_punct else 0.0
    me = float(np.mean(d_entity)) if d_entity else 0.0
    mf = float(np.mean(d_final)) if d_final else 0.0
    return dict(
        delta_h_punct=round(mp, 5),
        delta_h_entity=round(me, 5),
        delta_h_final=round(mf, 5),
        punct_to_entity_ratio=round(mp / max(1e-8, me), 4),
        delta_deltanet_downstream=round(float(np.mean(d_dn_down)) if d_dn_down else 0.0, 5),
        delta_fullattn_downstream=round(float(np.mean(d_fa_down)) if d_fa_down else 0.0, 5),
    )


def _compute_drops(base: Dict[str, Any], cur: Dict[str, Any]) -> Dict[str, Any]:
    d_cr_m = round(base["closed_real_margin"] - cur["closed_real_margin"], 4)
    d_cr_c = round(base["closed_real_c10"] - cur["closed_real_c10"], 4)
    d_on_m = round(base["open_novel_margin"] - cur["open_novel_margin"], 4)
    d_on_c = round(base["open_novel_choice"] - cur["open_novel_choice"], 4)
    d_cf_m = round(base["cf_override_margin"] - cur["cf_override_margin"], 4)
    d_re_m = round(base["strong_reas_margin"] - cur["strong_reas_margin"], 4)
    d_re_c = round(base["strong_reas_choice"] - cur["strong_reas_choice"], 4)
    d_ev_m = round(base["everyday_margin"] - cur["everyday_margin"], 4)
    return dict(
        drop_closed_real_margin=d_cr_m,
        drop_closed_real_c10=d_cr_c,
        drop_open_novel_margin=d_on_m,
        drop_open_novel_choice=d_on_c,
        drop_cf_override_margin=d_cf_m,
        drop_strong_reas_margin=d_re_m,
        drop_strong_reas_choice=d_re_c,
        drop_everyday_margin=d_ev_m,
        rel_drop_closed_real=round(d_cr_m / max(0.1, abs(base["closed_real_margin"])), 4),
        rel_drop_open_novel=round(d_on_m / max(0.1, abs(base["open_novel_margin"])), 4),
        rel_drop_strong_reas=round(d_re_m / max(0.1, abs(base["strong_reas_margin"])), 4),
        rel_drop_everyday=round(d_ev_m / max(0.1, abs(base["everyday_margin"])), 4),
    )


@torch.no_grad()
def run_gate_m4_and_m5_live(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    mesh_dir: str,
    loaded: Dict[str, Any],
    dev: torch.device,
    smoke_causal: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Gate M4 (Two-Way Live Causal Double Dissociation using PURE-WEIGHT targets ONLY!)
    and Gate M5 (Exact `0.0` live identity check + `mesh_core` gauge-symmetry verification)."""
    t0 = time.perf_counter()
    disj_base = verify_disjointness()
    holdout_twins = build_encyclopedia_twins(tok, split="holdout")
    all_builtin = build_reasoning_and_everyday_suites(tok)
    unseen_suites = {
        fam: [x for i, x in enumerate(items) if mgr._suite_ab_split(fam, i) == "half_b"]
        for fam, items in all_builtin.items()
    }
    if smoke_causal:
        holdout_twins = holdout_twins[:6]
        unseen_suites = {k: v[:4] for k, v in unseen_suites.items()}

    n_rungs = int(loaded["n_rungs"])
    M = int(loaded["M"])
    early_end = int(loaded["early_end"])
    head_meta = loaded["head_meta"]
    h_full = loaded["heads"]["full"]
    sw_full = loaded["switches"]["full"]
    rt_full = loaded["routes"].get("full", {})

    print(
        f"[Gate M4] Live Causal Double Dissociation on {len(holdout_twins)} unseen Holdout twins + "
        f"{sum(len(v) for v in unseen_suites.values())} unseen Half-B reasoning/everyday prompts (ZERO ruler used!)...",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 0) Baseline + 0.0 Identity Hook Check + Unseen Live Norms/Write Energies
    # -------------------------------------------------------------------------
    base_eval = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, return_sample_logits=True)
    base_sample_logits = base_eval.pop("_sample_logits")

    # Non-vacuous 0.0 Identity check (`[MAUD-09]`): attach REAL pass-through hooks on EVERY layer
    # (empty head slices + empty switch masks + U=zeros(d,1) on `all_switches_hpa` post_norm fwd hook)
    zero_U_list = [torch.zeros((loaded["d"], 1), dtype=torch.float32) for _ in range(n_rungs)]
    id_hooks = (
        _attach_head_silence_hooks(text_model, [], head_meta, force_passthrough_if_empty=True)
        + _attach_switch_silence_hooks(text_model, np.zeros((n_rungs, M), dtype=bool), dev, force_passthrough_if_empty=True)
        + _attach_split_route_detachment_hooks(text_model, zero_U_list, None, dev)[0]
    )
    n_id_hooks = len(id_hooks)
    assert n_id_hooks >= 3 * n_rungs, f"Vacuous identity hook check: only {n_id_hooks} hooks attached!"
    id_eval = _eval_unseen_suite(
        text_model, lm_head, holdout_twins[:2], {k: v[:2] for k, v in unseen_suites.items()},
        dev, hooks=id_hooks, return_sample_logits=True,
    )
    id_logit_diff = float((base_sample_logits - id_eval.pop("_sample_logits")).abs().max().item())
    assert id_logit_diff == 0.0, f"Non-vacuous identity hook check failed: max_logit_diff={id_logit_diff}"

    # Live zero-subspace (`U = zeros(d, 1)`) `dual_switches_only` `_dp_det` parity check (`[MAUD-09]`)
    dual_probe_idxs = [torch.arange(min(64, M), dtype=torch.long) for _ in range(n_rungs)]
    dual_id_hooks, _ = _attach_split_route_detachment_hooks(text_model, zero_U_list, dual_probe_idxs, dev)
    n_dual_id_hooks = len(dual_id_hooks)
    assert n_dual_id_hooks == 2 * n_rungs, f"Expected {2 * n_rungs} dual-switch hooks, got {n_dual_id_hooks}"
    dual_id_eval = _eval_unseen_suite(
        text_model, lm_head, holdout_twins[:2], {k: v[:2] for k, v in unseen_suites.items()},
        dev, hooks=dual_id_hooks, return_sample_logits=True,
    )
    dual_diff_vec = (base_sample_logits - dual_id_eval.pop("_sample_logits")).abs()
    dual_id_max_diff = float(dual_diff_vec.max().item())
    dual_id_mean_diff = float(dual_diff_vec.mean().item())
    # Exact dtype-floor parity: fp32 SwiGLU recomputation cast back to bf16/fp16 across 24 layers
    dual_id_parity_ok = bool((dual_id_mean_diff < 1e-2) and (dual_id_max_diff < 0.25))
    assert dual_id_parity_ok, (
        f"Live dual_switches_only U=0 parity failed: max={dual_id_max_diff:.4e}, mean={dual_id_mean_diff:.4e}"
    )

    live_head_norms, live_sw_energy, base_h_final_cr, base_mix_out_cr = _measure_baseline_norms_and_energies(
        text_model, head_meta, holdout_twins, unseen_suites, dev
    )
    print(
        f"  [Baseline] closed_real: c10={base_eval['closed_real_c10']:.3f} m={base_eval['closed_real_margin']:+.2f} | "
        f"open_novel: ch={base_eval['open_novel_choice']:.3f} m={base_eval['open_novel_margin']:+.2f} | "
        f"reas: ch={base_eval['strong_reas_choice']:.3f} m={base_eval['strong_reas_margin']:+.2f} | "
        f"id_diff={id_logit_diff:.1e} ({n_id_hooks} hooks) | dual_U0_mean={dual_id_mean_diff:.2e} max={dual_id_max_diff:.2e}",
        flush=True,
    )

    def _top_k_heads(coord_name: str, k: int) -> List[int]:
        arr = h_full[coord_name].numpy().reshape(-1)
        return [int(i) for i in np.argsort(-arr, kind="mergesort")[:k]]

    # -------------------------------------------------------------------------
    # M4A: Head Two-Way Double Dissociation (Cloud vs Open-Book Copy vs Norm-Matched Ctrls)
    # -------------------------------------------------------------------------
    m4a: Dict[str, Any] = {}
    head_exp_specs = [
        ("cloud_enc_vs_open_top8", "enc_vs_open_score", 8),
        ("cloud_enc_vs_open_top16", "enc_vs_open_score", 16),
        ("cloud_memory_top16", "cloud_memory_score", 16),
        ("open_copy_top8", "open_copy_score", 8),
        ("open_copy_top16", "open_copy_score", 16),
    ]
    for exp_name, coord_name, k in head_exp_specs:
        tgt_gids = _top_k_heads(coord_name, k)
        ctrl_gids, t_norm, c_norm, n_sb, n_fb = _select_matched_head_controls(tgt_gids, head_meta, live_head_norms)
        res_t = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_head_silence_hooks(text_model, tgt_gids, head_meta))
        res_c = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_head_silence_hooks(text_model, ctrl_gids, head_meta))
        dr_t = _compute_drops(base_eval, res_t)
        dr_c = _compute_drops(base_eval, res_c)

        is_cloud = exp_name.startswith("cloud_")
        if is_cloud:
            sel_ratio = round(dr_t["drop_closed_real_margin"] / max(0.05, abs(dr_t["drop_open_novel_margin"])), 3)
            rel_sel_ratio = round(dr_t["rel_drop_closed_real"] / max(0.01, abs(dr_t["rel_drop_open_novel"])), 3)
        else:
            sel_ratio = round(dr_t["drop_open_novel_margin"] / max(0.05, abs(dr_t["drop_closed_real_margin"])), 3)
            rel_sel_ratio = round(dr_t["rel_drop_open_novel"] / max(0.01, abs(dr_t["rel_drop_closed_real"])), 3)

        m4a[exp_name] = dict(
            coord_used=coord_name,
            k=k,
            target_heads=[dict(gid=g, rung=int(head_meta[g]["rung"]), kind=head_meta[g]["kind"], head=_head_local_idx(head_meta[g])) for g in tgt_gids],
            mean_target_live_norm=round(t_norm, 4),
            mean_control_live_norm=round(c_norm, 4),
            control_n_same_block=n_sb,
            control_n_nearest_same_kind_fallback=n_fb,
            target_eval=res_t,
            control_eval=res_c,
            target_drops=dr_t,
            control_drops=dr_c,
            selectivity_margin_ratio=sel_ratio,
            selectivity_rel_ratio=rel_sel_ratio,
        )
        print(
            f"  [M4A:{exp_name:22s}] norm={t_norm:.2f}/{c_norm:.2f} (sb={n_sb},fb={n_fb}) | "
            f"drop_enc={dr_t['drop_closed_real_margin']:+.2f} (ctrl {dr_c['drop_closed_real_margin']:+.2f}) | "
            f"drop_open={dr_t['drop_open_novel_margin']:+.2f} (ctrl {dr_c['drop_open_novel_margin']:+.2f}) | "
            f"drop_reas={dr_t['drop_strong_reas_margin']:+.2f} | sel_ratio={sel_ratio:.2f}x",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # M4B: Placeholder & Control-Bus Head Causal Specificity
    # -------------------------------------------------------------------------
    m4b: Dict[str, Any] = {}
    for exp_name, coord_name, k in (
        ("placeholder_top8", "placeholder_score", 8),
        ("placeholder_top16", "placeholder_score", 16),
        ("control_bus_top4", "control_bus_score", 4),
        ("control_bus_top8", "control_bus_score", 8),
    ):
        tgt_gids = _top_k_heads(coord_name, k)
        ctrl_gids, t_norm, c_norm, n_sb, n_fb = _select_matched_head_controls(tgt_gids, head_meta, live_head_norms)
        sh_t = _eval_placeholder_and_ctrlbus_shift(text_model, tgt_gids, head_meta, holdout_twins, base_h_final_cr, base_mix_out_cr, dev)
        sh_c = _eval_placeholder_and_ctrlbus_shift(text_model, ctrl_gids, head_meta, holdout_twins, base_h_final_cr, base_mix_out_cr, dev)
        ev_t = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_head_silence_hooks(text_model, tgt_gids, head_meta))
        ev_c = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_head_silence_hooks(text_model, ctrl_gids, head_meta))
        m4b[exp_name] = dict(
            coord_used=coord_name,
            k=k,
            mean_target_live_norm=round(t_norm, 4),
            mean_control_live_norm=round(c_norm, 4),
            control_n_same_block=n_sb,
            control_n_nearest_same_kind_fallback=n_fb,
            target_shifts=sh_t,
            control_shifts=sh_c,
            target_drops=_compute_drops(base_eval, ev_t),
            control_drops=_compute_drops(base_eval, ev_c),
            punct_ratio_vs_ctrl=round(sh_t["punct_to_entity_ratio"] / max(1e-6, sh_c["punct_to_entity_ratio"]), 3),
            deltanet_down_ratio_vs_ctrl=round(sh_t["delta_deltanet_downstream"] / max(1e-6, sh_c["delta_deltanet_downstream"]), 3),
        )
        print(
            f"  [M4B:{exp_name:18s}] norm={t_norm:.2f}/{c_norm:.2f} (sb={n_sb},fb={n_fb}) | "
            f"punct/ent={sh_t['punct_to_entity_ratio']:.2f} (ctrl {sh_c['punct_to_entity_ratio']:.2f}) | "
            f"dn_down={sh_t['delta_deltanet_downstream']:.3f} (ctrl {sh_c['delta_deltanet_downstream']:.3f})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # M4C-1: Whole-Switch Knock-Out (5% & 10% Cloud vs Strong-Path vs Energy-Matched Ctrls)
    # -------------------------------------------------------------------------
    m4c_whole: Dict[str, Any] = {}

    def _build_global_top_mask(score_2d: np.ndarray, frac: float) -> np.ndarray:
        flat = score_2d.reshape(-1)
        k_tot = max(1, int(round(frac * flat.size)))
        top_idx = np.argsort(-flat, kind="mergesort")[:k_tot]
        m = np.zeros(flat.size, dtype=bool)
        m[top_idx] = True
        return m.reshape(score_2d.shape)

    def _build_per_rung_top_mask(score_2d: np.ndarray, frac: float) -> np.ndarray:
        m = np.zeros_like(score_2d, dtype=bool)
        k_r = max(1, int(round(frac * score_2d.shape[1])))
        for r in range(score_2d.shape[0]):
            top_idx = np.argsort(-score_2d[r], kind="mergesort")[:k_r]
            m[r, top_idx] = True
        return m

    # Depth-specialized Act-1 (early) + Act-2 (late) pure-weight Cloud score
    cloud_depth_act = np.empty((n_rungs, M), dtype=np.float32)
    cloud_depth_act[:early_end] = sw_full["act1_entity_cloud_score"][:early_end].numpy()
    cloud_depth_act[early_end:] = sw_full["act2_assoc_exit_cloud_score"][early_end:].numpy()
    cloud_unified_np = (-sw_full["path_vs_cloud_score"]).numpy()
    strong_path_np = sw_full["strong_path_score"].numpy()

    sw_exp_specs = [
        ("cloud_depth_act_5pct", _build_per_rung_top_mask(cloud_depth_act, 0.05), "act1(early)+act2(late) per-rung 5%"),
        ("cloud_depth_act_10pct", _build_per_rung_top_mask(cloud_depth_act, 0.10), "act1(early)+act2(late) per-rung 10%"),
        ("cloud_unified_5pct", _build_global_top_mask(cloud_unified_np, 0.05), "-path_vs_cloud_score global 5%"),
        ("cloud_unified_10pct", _build_global_top_mask(cloud_unified_np, 0.10), "-path_vs_cloud_score global 10%"),
        ("strong_path_5pct", _build_global_top_mask(strong_path_np, 0.05), "strong_path_score global 5%"),
        ("strong_path_10pct", _build_global_top_mask(strong_path_np, 0.10), "strong_path_score global 10%"),
    ]
    for exp_name, tgt_mask, desc in sw_exp_specs:
        ctrl_mask, t_en, c_en = _select_matched_switch_controls(tgt_mask, live_sw_energy)
        res_t = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_switch_silence_hooks(text_model, tgt_mask, dev))
        res_c = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=_attach_switch_silence_hooks(text_model, ctrl_mask, dev))
        dr_t = _compute_drops(base_eval, res_t)
        dr_c = _compute_drops(base_eval, res_c)
        m4c_whole[exp_name] = dict(
            description=desc,
            n_switches_silenced=int(tgt_mask.sum()),
            frac_silenced=round(float(tgt_mask.mean()), 4),
            mean_target_write_energy=round(t_en, 6),
            mean_control_write_energy=round(c_en, 6),
            target_eval=res_t,
            control_eval=res_c,
            target_drops=dr_t,
            control_drops=dr_c,
        )
        print(
            f"  [M4C-Sw:{exp_name:21s}] E={t_en:.4f}/{c_en:.4f} | "
            f"drop_enc={dr_t['drop_closed_real_margin']:+.2f} (ctrl {dr_c['drop_closed_real_margin']:+.2f}) | "
            f"drop_reas={dr_t['drop_strong_reas_margin']:+.2f} (ctrl {dr_c['drop_strong_reas_margin']:+.2f}) | "
            f"drop_open={dr_t['drop_open_novel_margin']:+.2f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # M4C-2: Split-Route Directional Detachment on Shared Dual-Route Switches
    #        (ZERO whole switches deleted! Stream facets one rung at a time!)
    # -------------------------------------------------------------------------
    m4c_routes: Dict[str, Any] = dict(available=False)
    if "r1_minus_r2_cloud_score" in rt_full and "is_dual_route_strength" in sw_full:
        m4c_routes["available"] = True
        mdir = Path(mesh_dir)
        manifest = loaded["manifest"]

        for k_sub in (32, 64):
            U_cloud_list, U_path_list, U_ctrl_list, dual_idx_list = [], [], [], []
            for r in range(n_rungs):
                rpath = _find_mesh_rung_path(mdir, r, manifest)
                rshard = mc.safe_torch_load(str(rpath), map_location="cpu")
                f1 = rshard.get("h_facet_route1_fp16", rshard.get("h_facet_route1"))
                f2 = rshard.get("h_facet_route2_fp16", rshard.get("h_facet_route2"))
                sub_r = build_split_route_subspaces_for_rung(
                    f_r1=f1, f_r2=f2,
                    r1_minus_r2_cloud=rt_full["r1_minus_r2_cloud_score"][r],
                    dual_strength=sw_full["is_dual_route_strength"][r],
                    rung_idx=r, k_sub=k_sub, dual_top_frac=0.25,
                )
                U_cloud_list.append(sub_r["U_cloud"])
                U_path_list.append(sub_r["U_path"])
                U_ctrl_list.append(sub_r["U_ctrl"])
                dual_idx_list.append(sub_r["dual_idx"])
                del rshard, f1, f2

            # Evaluate BOTH Dual-Route-Switch-Only Detachment AND Full-Rung Subspace Detachment!
            for scope_name, d_arg in (("dual_switches_only", dual_idx_list), ("all_switches_hpa", None)):
                scope_res: Dict[str, Any] = {}
                for sub_name, U_list in (("cloud_route", U_cloud_list), ("path_route", U_path_list), ("ortho_ctrl", U_ctrl_list)):
                    hooks_sr, st_sr = _attach_split_route_detachment_hooks(text_model, U_list, d_arg, dev)
                    ev_sr = _eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=hooks_sr)
                    dr_sr = _compute_drops(base_eval, ev_sr)
                    mean_efrac = float(np.mean(st_sr["proj_energy_fracs"])) if st_sr["proj_energy_fracs"] else 0.0
                    scope_res[sub_name] = dict(
                        eval=ev_sr,
                        drops=dr_sr,
                        mean_hpa_energy_projected_frac=round(mean_efrac, 5),
                    )
                key_sr = f"k{k_sub}_{scope_name}"
                m4c_routes[key_sr] = scope_res
                cr_d = scope_res["cloud_route"]["drops"]
                pr_d = scope_res["path_route"]["drops"]
                ct_d = scope_res["ortho_ctrl"]["drops"]
                print(
                    f"  [M4C-Rt:{key_sr:23s}] "
                    f"CloudRt(enc={cr_d['drop_closed_real_margin']:+.2f}, reas={cr_d['drop_strong_reas_margin']:+.2f}, open={cr_d['drop_open_novel_margin']:+.2f}) | "
                    f"PathRt(enc={pr_d['drop_closed_real_margin']:+.2f}, reas={pr_d['drop_strong_reas_margin']:+.2f}, open={pr_d['drop_open_novel_margin']:+.2f}) | "
                    f"Ctrl(enc={ct_d['drop_closed_real_margin']:+.2f}, reas={ct_d['drop_strong_reas_margin']:+.2f})",
                    flush=True,
                )
            del U_cloud_list, U_path_list, U_ctrl_list, dual_idx_list
            gc.collect()

    # Gate M4 summary verdict (comparing symmetric primary head coordinates `cloud_memory_top16` vs `open_copy_top16`)
    m4a_c16 = m4a["cloud_memory_top16"]
    m4a_o16 = m4a["open_copy_top16"]
    head_double_dissoc_ok = bool(
        (m4a_c16["target_drops"]["drop_closed_real_margin"] > m4a_c16["control_drops"]["drop_closed_real_margin"])
        and (m4a_o16["target_drops"]["drop_open_novel_margin"] > m4a_o16["control_drops"]["drop_open_novel_margin"])
        and (m4a_c16["selectivity_margin_ratio"] > 1.0)
        and (m4a_o16["selectivity_margin_ratio"] > 1.0)
    )
    sw_c10 = m4c_whole["cloud_unified_10pct"]
    sw_p10 = m4c_whole["strong_path_10pct"]
    switch_double_dissoc_ok = bool(
        (sw_c10["target_drops"]["drop_closed_real_margin"] > sw_c10["control_drops"]["drop_closed_real_margin"])
        and (sw_p10["target_drops"]["drop_strong_reas_margin"] > sw_p10["control_drops"]["drop_strong_reas_margin"])
    )

    gate_m4 = dict(
        disjointness_verified=disj_base,
        n_holdout_twins=len(holdout_twins),
        n_unseen_half_b_prompts=sum(len(v) for v in unseen_suites.values()),
        zero_ruler_used_for_targets=True,
        baseline=base_eval,
        M4A_heads=m4a,
        M4B_placeholder_and_ctrlbus=m4b,
        M4C_whole_switches=m4c_whole,
        M4C_split_routes=m4c_routes,
        head_double_dissociation_passed=head_double_dissoc_ok,
        switch_double_dissociation_passed=switch_double_dissoc_ok,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )

    # Gate M5: Non-Vacuous Live 0.0 Identity Hook + Dual-Switch U=0 Parity + Full Gauge Symmetry
    sym_res = mc.run_local_symmetry_unit_test()
    sym_ok = bool((sym_res.get("status") == "PASS") or sym_res.get("passed", False))
    gate_m5 = dict(
        n_active_identity_hooks=n_id_hooks,
        live_identity_hook_max_logit_diff=id_logit_diff,
        live_identity_exact_zero=(id_logit_diff == 0.0),
        n_active_dual_u0_hooks=n_dual_id_hooks,
        live_dual_u0_max_logit_diff=round(dual_id_max_diff, 6),
        live_dual_u0_mean_logit_diff=round(dual_id_mean_diff, 6),
        live_dual_u0_parity_ok=dual_id_parity_ok,
        mesh_core_symmetry=sym_res,
        passed=bool((n_id_hooks >= 3 * n_rungs) and (id_logit_diff == 0.0) and dual_id_parity_ok and sym_ok),
    )
    return gate_m4, gate_m5


# =============================================================================
# 6. Mode 1: Fast Mac CPU `--mode local_sym` (< 60s, NO 2B Download!)
# =============================================================================
def run_local_sym_mode(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    print("[Verify Local Sym] Running full CPU Determinism, Symmetry, Ruler & Synthetic Gate M1-M3/Subspace Audit...", flush=True)

    # 1) Full mesh_core.py symmetry & exactness test
    sym_res = mc.run_local_symmetry_unit_test()
    assert sym_res["det_diff"] == 0.0
    assert sym_res["dc_diff"] < 1e-4
    assert sym_res["dc_signed_diff"] < 1e-4
    assert sym_res["pi_diff"] < 1e-4
    assert sym_res["q_diff"] < 1e-4
    assert sym_res["u_diff"] < 1e-4
    assert sym_res["distinct_tok_parallelism_bruteforce_diff"] < 1e-4
    assert sym_res["qk_bruteforce_diff"] < 1e-4
    print(
        f"  [1/4 OK] mesh_core symmetry: det={sym_res['det_diff']}, dc={sym_res['dc_diff']:.2e}, "
        f"dc_signed={sym_res['dc_signed_diff']:.2e}, pi={sym_res['pi_diff']:.2e}, "
        f"q={sym_res['q_diff']:.2e}, u={sym_res['u_diff']:.2e}, qk_bf={sym_res['qk_bruteforce_diff']:.2e}",
        flush=True,
    )

    # 2) Phase 0 Grading Ruler disjointness + balanced logic split + exact tie-handled AUROC/Spearman
    disj_base = verify_disjointness()
    disc_mock = [dict(entity=x[3], gold=x[6]) for x in DISCOVERY_TWIN_SPECS]
    hold_mock = [dict(entity=x[3], gold=x[6]) for x in HOLDOUT_TWIN_SPECS]
    logic_mock = [dict(prompt=f"mock_logic_{i}", gold=" Yes" if (i % 2 == 0) else " No") for i in range(20)]
    pub_raw = mgr.load_public_benchmark_slices(args.benchmarks_dir, tok=None, n_per_suite=32, max_len=128)
    disj_all = mgr.verify_all_splits_disjoint(disc_mock, hold_mock, dict(logic=logic_mock), pub_raw)
    assert disj_all["twins_ab_entity_overlap"] == 0
    assert disj_all["logic_gold_balance"] == dict(half_a={"Yes": 5, "No": 5}, half_b={"Yes": 5, "No": 5})

    assert abs(mgr.compute_auroc([1.0, 2.0, 2.0, 3.0], [0, 1, 0, 1]) - 0.875) < 1e-12
    assert abs(mgr.compute_auroc([5.0, 5.0, 5.0, 5.0], [0, 1, 0, 1]) - 0.5) < 1e-12
    assert abs(mgr.compute_spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-12
    assert abs(mgr.compute_spearman([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) + 1.0) < 1e-12
    print(
        f"  [2/4 OK] Ruler disjointness & balanced logic split verified: {disj_all['logic_gold_balance']} | "
        f"pub_suites={sorted(pub_raw.keys())}",
        flush=True,
    )

    # 3) Exact Split-Route orthogonalized subspace detachment math (two-way directional selectivity + mirror symmetry!)
    M_s, d_s, k_s = 96, 64, 8
    # Construct deterministic orthogonal ground-truth Cloud subspace (dims 0..7) and Path subspace (dims 8..15)
    # with zero-mean balanced components + shared highway offset along dim 16 (which must cancel identically!)
    idx_m = torch.arange(M_s, dtype=torch.float32).unsqueeze(1)
    idx_k = torch.arange(k_s, dtype=torch.float32).unsqueeze(0)
    raw_c = torch.sin(0.31 * (idx_m + 1.0) * (idx_k + 1.0))
    raw_c = F.normalize(raw_c - raw_c.mean(dim=0, keepdim=True), p=2, dim=-1)
    raw_p = torch.cos(0.27 * (idx_m + 1.0) * (idx_k + 1.0))
    raw_p = F.normalize(raw_p - raw_p.mean(dim=0, keepdim=True), p=2, dim=-1)
    f_c_base = torch.zeros((M_s, d_s), dtype=torch.float32)
    f_p_base = torch.zeros((M_s, d_s), dtype=torch.float32)
    f_c_base[:, :k_s] = raw_c
    f_p_base[:, k_s : 2 * k_s] = raw_p
    f_c_base[:, 16] = 0.5
    f_p_base[:, 16] = 0.5
    r1_minus_r2 = torch.where((torch.arange(M_s) % 2) == 0, torch.ones(M_s), -torch.ones(M_s))
    f_r1 = torch.where(r1_minus_r2.unsqueeze(1) >= 0, f_c_base, f_p_base)
    f_r2 = torch.where(r1_minus_r2.unsqueeze(1) >= 0, f_p_base, f_c_base)
    d_str = torch.ones(M_s, dtype=torch.float32)

    sub_a = build_split_route_subspaces_for_rung(f_r1, f_r2, r1_minus_r2, d_str, rung_idx=0, k_sub=k_s)
    sub_b = build_split_route_subspaces_for_rung(f_r1, f_r2, r1_minus_r2, d_str, rung_idx=0, k_sub=k_s)
    sub_swap = build_split_route_subspaces_for_rung(f_r1, f_r2, -r1_minus_r2, d_str, rung_idx=0, k_sub=k_s)
    sub_det_diff = float((sub_a["U_cloud"] - sub_b["U_cloud"]).abs().max().item())
    assert sub_det_diff == 0.0

    Uc, Up, Uctrl = sub_a["U_cloud"], sub_a["U_path"], sub_a["U_ctrl"]
    # Exact swap-mirror projector check: swapping Cloud <-> Path swaps Uc Uc^T <-> Up Up^T!
    swap_proj_diff = float((Uc @ Uc.T - sub_swap["U_path"] @ sub_swap["U_path"].T).abs().max().item())
    assert swap_proj_diff < 1e-5, f"Swap symmetry failed: {swap_proj_diff}"

    eye_k = torch.eye(k_s)
    orth_c = float((Uc.T @ Uc - eye_k).abs().max().item())
    orth_p = float((Up.T @ Up - eye_k).abs().max().item())
    orth_ctrl = float((Uctrl.T @ Uctrl - eye_k).abs().max().item())
    cross_cp = float((Uc.T @ Up).abs().max().item())
    cross_c_ctrl = float((Uc.T @ Uctrl).abs().max().item())
    cross_p_ctrl = float((Up.T @ Uctrl).abs().max().item())
    assert max(orth_c, orth_p, orth_ctrl) < 1e-5
    assert max(cross_cp, cross_c_ctrl, cross_p_ctrl) < 1e-5

    # Two-way directional annihilation/preservation check:
    h_cloud_only = torch.zeros(d_s); h_cloud_only[:k_s] = torch.linspace(1.0, 2.0, k_s)
    h_path_only = torch.zeros(d_s); h_path_only[k_s : 2 * k_s] = torch.linspace(1.0, 2.0, k_s)
    c_rem_after_Uc = float((h_cloud_only - Uc @ (Uc.T @ h_cloud_only)).norm().item() / h_cloud_only.norm().item())
    p_rem_after_Uc = float((h_path_only - Uc @ (Uc.T @ h_path_only)).norm().item() / h_path_only.norm().item())
    p_rem_after_Up = float((h_path_only - Up @ (Up.T @ h_path_only)).norm().item() / h_path_only.norm().item())
    c_rem_after_Up = float((h_cloud_only - Up @ (Up.T @ h_cloud_only)).norm().item() / h_cloud_only.norm().item())
    assert c_rem_after_Uc < 0.05 and p_rem_after_Uc > 0.999
    assert p_rem_after_Up < 0.05 and c_rem_after_Up > 0.999
    print(
        f"  [3/4 OK] Split-Route orthogonal subspace math: det={sub_det_diff}, swap={swap_proj_diff:.2e}, "
        f"orth={max(orth_c, orth_p, orth_ctrl):.2e}, cross={max(cross_cp, cross_c_ctrl, cross_p_ctrl):.2e}, "
        f"CloudRem(Uc)={c_rem_after_Uc:.4f}/PathPres(Uc)={p_rem_after_Uc:.4f}",
        flush=True,
    )

    # 4) End-to-end synthetic Gate M1 + Gate M2 + Gate M3 verification on temp compiled mesh + temp ruler
    with tempfile.TemporaryDirectory(prefix="verify_mesh_syn_") as td:
        n_r, M_t, d_t, H_t = 4, 64, 32, 16
        e_end = int(round(0.625 * n_r))
        mdir = Path(td) / "mesh"
        mdir.mkdir()

        # Synthetic compiled manifest + mesh_heads.pt + mesh_rung_XX.pt
        h_idx = torch.arange(H_t, dtype=torch.float32)
        h_coords = dict(
            cloud_memory_score=torch.sin(0.6 * h_idx + 0.1),
            open_copy_score=torch.cos(0.6 * h_idx + 0.2),
            placeholder_score=-torch.sin(0.6 * h_idx + 0.3),
            entity_bookmark_score=torch.sin(0.4 * h_idx + 0.4),
            control_bus_score=torch.cos(0.5 * h_idx + 0.5),
            enc_vs_open_score=torch.sin(0.6 * h_idx + 0.1) - torch.cos(0.6 * h_idx + 0.2),
            enc_vs_placeholder_score=torch.sin(0.6 * h_idx + 0.1) + torch.sin(0.6 * h_idx + 0.3),
            enc_vs_reas_score=torch.sin(0.6 * h_idx + 0.1) - torch.sin(1.2 * h_idx),
        )
        head_meta = [dict(global_idx=i, rung=i // 4, kind=("full_attn" if (i // 4) == 3 else "deltanet"), head=i % 4, skel_cluster_id=i % 3) for i in range(H_t)]
        mc.atomic_torch_save(dict(head_meta=head_meta, full=h_coords, tierA=h_coords), str(mdir / "mesh_heads.pt"))

        rungs_meta = []
        sw_sig = torch.zeros((n_r, M_t), dtype=torch.float32)
        rt_sig = torch.zeros((n_r, M_t), dtype=torch.float32)
        for r in range(n_r):
            m_idx = torch.arange(M_t, dtype=torch.float32) + 0.01 * r
            c_sc = torch.linspace(-1.0, 1.0, M_t) + 0.05 * torch.sin(0.3 * m_idx)
            sw_sig[r] = c_sc
            rt_sc = torch.linspace(-0.8, 0.8, M_t) + 0.03 * torch.cos(0.2 * m_idx)
            rt_sig[r] = rt_sc
            r_coords = dict(
                act1_entity_cloud_score=c_sc,
                act2_assoc_exit_cloud_score=c_sc,
                cloud_unified_score=c_sc,
                strong_path_score=-c_sc,
                flex_open_path_score=-c_sc * 0.9,
                path_vs_cloud_score=-c_sc,
                door_cloud_vs_path_score=c_sc * 0.5,
                is_dual_route_strength=rt_sc.abs() + 0.1,
                r1_cloud_score=0.5 + 0.5 * rt_sc,
                r2_cloud_score=0.5 - 0.5 * rt_sc,
                r1_minus_r2_cloud_score=rt_sc,
            )
            f1 = torch.sin(0.11 * (torch.arange(M_t, dtype=torch.float32).unsqueeze(1) + 1) * (torch.arange(d_t, dtype=torch.float32).unsqueeze(0) + 1)).half()
            f2 = torch.cos(0.13 * (torch.arange(M_t, dtype=torch.float32).unsqueeze(1) + 1) * (torch.arange(d_t, dtype=torch.float32).unsqueeze(0) + 1)).half()
            rf = f"mesh_rung_{r:02d}.pt"
            mc.atomic_torch_save(dict(full=r_coords, tierA=r_coords, h_facet_route1_fp16=f1, h_facet_route2_fp16=f2), str(mdir / rf))
            rungs_meta.append(dict(rung=r, shard_file=rf))

        manifest = dict(
            n_rungs=n_r, n_neurons_per_rung=M_t, n_heads=H_t, hidden_size=d_t, early_end=e_end,
            zero_external_text=True, zero_arbitrary_constants=True, zero_random_seeds=True, tf32_disabled=True,
            tierA_only_available=True, rungs=rungs_meta,
        )
        mc.atomic_json_save(manifest, str(mdir / "manifest.json"))

        # Synthetic Phase 0 ruler matching exact schema
        hb_heads = dict(
            push_closed_enc=h_coords["cloud_memory_score"],
            push_open_copy=h_coords["open_copy_score"],
            push_strong_reas=torch.sin(1.2 * h_idx),
            enc_specific=h_coords["cloud_memory_score"],
            open_specific=h_coords["open_copy_score"],
            reas_specific=torch.sin(1.2 * h_idx),
            bm_punct=torch.sigmoid(h_coords["placeholder_score"]),
            bm_self=torch.sigmoid(h_coords["placeholder_score"]),
            bm_entity=torch.sigmoid(h_coords["entity_bookmark_score"]),
        )
        e_enc = torch.exp(sw_sig)
        e_reas = torch.exp(-sw_sig)
        hb_sw = {k: e_enc for k in ("e_enc_ent_diff", "e_enc_fin_diff", "e_enc_total_diff", "e_trivia_pub")}
        hb_sw.update({k: e_reas for k in ("e_strong_reas", "e_pub_reas", "e_open_flex", "e_everyday")})
        hb_dr = dict(
            gate_enc_diff=e_enc * 1.2, gate_reas=e_reas, gate_open_flex=e_reas,
            up_enc_diff=e_enc * 0.8, up_reas=e_reas, up_open_flex=e_reas,
        )
        r1_e = e_enc * torch.sigmoid(rt_sig)
        r2_e = e_enc * (1.0 - torch.sigmoid(rt_sig))
        r1_r = e_reas * (1.0 - torch.sigmoid(rt_sig))
        r2_r = e_reas * torch.sigmoid(rt_sig)
        hb_rt = dict(
            r1_enc_diff=r1_e, r2_enc_diff=r2_e, r1_reas=r1_r, r2_reas=r2_r,
            r1_open_flex=r1_r, r2_open_flex=r2_r,
            route_axis_enc=rt_sig, route_axis_reas=-rt_sig, route_axis_open=-rt_sig,
        )
        syn_heads = dict(half_a=hb_heads, half_b=hb_heads)
        syn_sw = dict(half_a=hb_sw, half_b=hb_sw)
        syn_dr = dict(half_a=hb_dr, half_b=hb_dr)
        syn_rt = dict(half_a=hb_rt, half_b=hb_rt, route_cos=torch.full((n_r, M_t), 0.5))
        ceilings, head_masks = mgr.compute_all_ceilings_and_census(syn_heads, syn_sw, syn_dr, syn_rt, n_rungs=n_r, early_end=e_end)
        syn_ruler = dict(meta=dict(early_end=e_end), heads=syn_heads, head_masks=head_masks, switches=syn_sw, doors=syn_dr, routes=syn_rt, ceilings=ceilings)

        m1_rep, loaded_syn = run_gate_m1(str(mdir))
        m2_rep = run_gate_m2_heads(loaded_syn, syn_ruler)
        m3_rep = run_gate_m3_switches_doors_routes(loaded_syn, syn_ruler)

        assert m1_rep["passed"] is True, f"Synthetic Gate M1 failed: {m1_rep}"
        assert len(m2_rep["by_tier"]["full"]) == 9
        assert m2_rep["by_tier"]["full"]["enc_vs_open"]["auroc"] == 1.0
        assert len(m3_rep["switches"]["full"]) == 6
        assert m3_rep["switches"]["full"]["all_enc_vs_reas"]["auroc"] == 1.0
        assert m3_rep["routes"]["full"]["all"]["voronoi"]["auroc"] == 1.0
        assert m3_rep["routes"]["full"]["all"]["axis"]["auroc"] == 1.0

        # Verify matched switch control selector determinism & zero overlap
        tgt_m = np.zeros((n_r, M_t), dtype=bool); tgt_m[:, :8] = True
        live_e = np.abs(sw_sig.numpy()) + 0.1
        ctrl_m, te, ce = _select_matched_switch_controls(tgt_m, live_e)
        assert int((tgt_m & ctrl_m).sum()) == 0 and int(ctrl_m.sum()) == int(tgt_m.sum())

        # Concentrated-layer head control unit test (`[MAUD-10]`):
        # 24-head layout: L0 (8 deltanet), L3 (8 full_attn), L7 (8 full_attn).
        # Target 6 of 8 heads in L3 -> only 2 same-block controls left, so 4 MUST fall back
        # deterministically to nearest same-kind (`full_attn`) block L7 with 0 duplicates & 0 overlap!
        conc_meta = []
        gid_c = 0
        for r_c, k_c in ((0, "deltanet"), (3, "full_attn"), (7, "full_attn")):
            for lh_c in range(8):
                conc_meta.append(dict(global_idx=gid_c, rung=r_c, kind=k_c, head=lh_c))
                gid_c += 1
        conc_norms = np.linspace(1.0, 3.3, len(conc_meta))
        conc_tgt = [8, 9, 10, 11, 12, 13]  # 6 of 8 full_attn heads in L3
        conc_ctrl, _, _, conc_sb, conc_fb = _select_matched_head_controls(conc_tgt, conc_meta, conc_norms)
        assert len(set(conc_ctrl)) == len(conc_tgt)
        assert set(conc_ctrl).isdisjoint(set(conc_tgt))
        assert conc_sb == 2 and conc_fb == 4, f"Expected (2, 4), got ({conc_sb}, {conc_fb})"
        assert all(conc_meta[c]["kind"] == "full_attn" for c in conc_ctrl), "Fallback escaped same kind!"

    print(
        f"  [4/4 OK] Synthetic Gate M1/M2/M3 (9 head, 6 switch, 9 door, 3x2 route tasks, all AUROC=1.000), "
        f"energy-matched controls & concentrated-layer head fallback (sb={conc_sb}, fb={conc_fb}, 0 overlap) PASSED!",
        flush=True,
    )

    out_path = args.out_json or "research/reasoning_geometry/mesh_map/out/verify_mesh_local_sym.json"
    out_obj = dict(
        mode="local_sym",
        passed=True,
        mesh_core_symmetry=sym_res,
        ruler_disjointness=disj_all,
        split_route_subspace_math=dict(
            det_diff=sub_det_diff,
            orth_max_err=max(orth_c, orth_p, orth_ctrl),
            cross_max_err=max(cross_cp, cross_c_ctrl, cross_p_ctrl),
            cloud_rem_after_Uc=round(c_rem_after_Uc, 6),
            path_pres_after_Uc=round(p_rem_after_Uc, 6),
            path_rem_after_Up=round(p_rem_after_Up, 6),
            cloud_pres_after_Up=round(c_rem_after_Up, 6),
        ),
        concentrated_head_control_test=dict(
            passed=True,
            n_targets=len(conc_tgt),
            n_unique_controls=len(set(conc_ctrl)),
            overlap=len(set(conc_tgt) & set(conc_ctrl)),
            n_same_block=conc_sb,
            n_nearest_same_kind_fallback=conc_fb,
            all_same_kind=all(conc_meta[c]["kind"] == "full_attn" for c in conc_ctrl),
        ),
        synthetic_gate_check=dict(
            m1_passed=m1_rep["passed"],
            m2_n_tasks=len(m2_rep["by_tier"]["full"]),
            m3_n_switch_tasks=len(m3_rep["switches"]["full"]),
            m3_n_door_tasks=len(m3_rep["doors"]["full"]),
            m3_route_all_voronoi_auroc=m3_rep["routes"]["full"]["all"]["voronoi"]["auroc"],
            m3_route_all_axis_auroc=m3_rep["routes"]["full"]["all"]["axis"]["auroc"],
        ),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    mc.atomic_json_save(out_obj, out_path)
    print(f"[Verify Local Sym] ALL PASSED in {out_obj['elapsed_sec']}s -> {out_path}", flush=True)


# =============================================================================
# 7. Mode 2: Full 5-Gate remote GPU Certification (`--mode full_5gate`)
# =============================================================================
def run_full_5gate_mode(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    print(f"[Verify 5-Gate] Mesh={args.mesh_dir} | Ruler={args.ruler_pt} | Device={dev}", flush=True)

    # Gate M1: Purity, Completeness & Zero-Tie Check
    gate_m1, loaded = run_gate_m1(args.mesh_dir)
    print(
        f"  [Gate M1] passed={gate_m1['passed']} | n_heads={gate_m1['n_heads']} | "
        f"switches={gate_m1['total_switches']} | routes={gate_m1['total_split_routes']} | "
        f"max_shard={gate_m1['max_shard_mb']:.2f} MiB | NaNs={gate_m1['total_nans']} | "
        f"min_unique_frac={gate_m1['primary_switch_min_unique_frac']:.4f}",
        flush=True,
    )

    # Gates M2 & M3: Strictly Read-Only Grading vs. Phase 0 Half-B Oracle
    ruler = mc.safe_torch_load(args.ruler_pt, map_location="cpu")
    gate_m2 = run_gate_m2_heads(loaded, ruler)
    gate_m3 = run_gate_m3_switches_doors_routes(loaded, ruler)
    del ruler
    gc.collect()

    print("  [Gate M2: Heads vs Half-B Oracle (full)]", flush=True)
    for k, v in gate_m2["by_tier"].get("full", {}).items():
        print(
            f"    {k:20s} | AUROC={str(v['auroc']):6s} (Or={str(v['oracle_auroc']):6s}, {str(v['pct_of_oracle_auroc_excess']):6s}% ex) | "
            f"Sp={str(v['spearman']):6s} (Or={str(v['oracle_spearman']):6s})",
            flush=True,
        )
    print("  [Gate M3: Switches & Routes vs Half-B Oracle (full)]", flush=True)
    for k, v in gate_m3["switches"].get("full", {}).items():
        if v.get("auroc") is not None:
            print(
                f"    sw:{k:24s} | AUROC={str(v['auroc']):6s} (Or={str(v['oracle_auroc']):6s}) | "
                f"Sp={str(v['spearman']):6s} (Or={str(v['oracle_spearman']):6s})",
                flush=True,
            )
    rt_full_rep = gate_m3["routes"].get("full", {})
    for bname in ("all", "early", "late"):
        if bname in rt_full_rep:
            vv = rt_full_rep[bname]["voronoi"]
            ax = rt_full_rep[bname]["axis"]
            print(
                f"    rt:{bname:5s} | Voronoi AUROC={str(vv.get('auroc')):6s} (Or={str(vv.get('oracle_auroc')):6s}) | "
                f"Axis AUROC={str(ax.get('auroc')):6s} (Or={str(ax.get('oracle_auroc')):6s})",
                flush=True,
            )

    # Gates M4 & M5: Load frozen model and run Live Two-Way Causal Double Dissociation (ZERO ruler!)
    text_model, lm_head, tok, _, dtype = load_qwen35_backbone(args.model_path, dev)
    gate_m4, gate_m5 = run_gate_m4_and_m5_live(
        text_model, lm_head, tok, args.mesh_dir, loaded, dev, smoke_causal=args.smoke_causal
    )

    out_path = args.out_json or "research/reasoning_geometry/mesh_map/out/verify_mesh_5gate.json"
    out_obj = dict(
        mode="full_5gate",
        model_path=args.model_path,
        mesh_dir=args.mesh_dir,
        ruler_pt=args.ruler_pt,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
        dtype=str(dtype),
        tf32_disabled=True,
        zero_random_seeds=True,
        gate_M1_purity_completeness=gate_m1,
        gate_M2_heads_vs_oracle=gate_m2,
        gate_M3_switches_doors_routes_vs_oracle=gate_m3,
        gate_M4_live_causal_double_dissociation=gate_m4,
        gate_M5_symmetry_and_identity=gate_m5,
        summary_verdict=dict(
            M1_passed=gate_m1["passed"],
            M4_head_double_dissociation=gate_m4["head_double_dissociation_passed"],
            M4_switch_double_dissociation=gate_m4["switch_double_dissociation_passed"],
            M5_passed=gate_m5["passed"],
        ),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    sz_mb = mc.atomic_json_save(out_obj, out_path)
    assert sz_mb < 2.0, f"verify_mesh_5gate.json exceeded 2 MiB: {sz_mb:.3f} MiB"
    print(f"[Verify 5-Gate] DONE in {out_obj['elapsed_sec']}s -> {out_path} ({sz_mb:.3f} MiB)", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3: Non-Circular 5-Gate Certification & Two-Way Causal Verifier")
    ap.add_argument("--mode", choices=("local_sym", "full_5gate"), default="local_sym")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--mesh_dir", default="/tmp/gpu_scratch/mesh_map_qwen35_2b/compiled_mesh")
    ap.add_argument("--ruler_pt", default="/tmp/gpu_scratch/mesh_map_qwen35_2b/ruler_targets.pt")
    ap.add_argument("--benchmarks_dir", default="research/reasoning_geometry/benchmarks")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--smoke_causal", action="store_true", help="Run Gate M4 on tiny subset for quick debug")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "local_sym":
        run_local_sym_mode(args)
    else:
        run_full_5gate_mode(args)


if __name__ == "__main__":
    main()
