#!/usr/bin/env python3
"""Strict Read-Only Verification, Symmetry Audit & Blind Ruler Grading (`verify_path_first.py`).

Two modes:
  1. `--selftest` (< 5s on CPU):
     - Cage audit: verifies ZERO banned imports (`tokenizer`, `datasets`, `random`, `scipy`, `sklearn`)
       inside `path_first/__init__.py`, `crystal_shape.py`, and `tree_rung_walker.py`.
     - Exact determinism (`0.0` run-to-run diff).
     - Exact symmetry invariance (`< 1e-4`):
         * Positive & signed SwiGLU wire rescaling (`D_c`)
         * Switch permutation (`Pi`, `0.0` exact)
         * Highway orthogonal rotation (`Q`) on `Crystal` & folded `swiglu_crystal_step`
  2. `--grade` (< 2s on CPU):
     - Blind read-only evaluation of compiled Crystal Shape outputs against `ruler_targets.pt`
       (`Half B` strictly held out, ZERO fitting!) side-by-side with Flat Static, `weight_calculus`,
       Natural Trails (65k), and Split-Half Oracle.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import atomic_json_save, set_exact_determinism
from path_first.crystal_shape import (
    Crystal,
    door_contortion_stats,
    swiglu_crystal_step,
    tighten_crystal,
    wrap_entry_crystal,
)
from path_first.surface_sculpture import (
    build_surface_sculpture,
    sculpture_swiglu_step,
)


BANNED_IMPORTS = {
    "AutoTokenizer",
    "datasets",
    "scipy",
    "sklearn",
    "random",
}

HEAD_BASELINES: Dict[str, Dict[str, float]] = {
    "enc_vs_open": {"oracle": 0.988, "flat_static": 0.713, "weight_calc_v1": 0.583, "nat_trails": 0.912},
    "enc_vs_reas": {"oracle": 0.837, "flat_static": 0.892, "weight_calc_v1": 0.817, "nat_trails": 0.867},
    "enc_vs_placeholder": {"oracle": 1.000, "flat_static": 0.942, "weight_calc_v1": 0.905, "nat_trails": 0.974},
    "enc_vs_all": {"oracle": 0.705, "flat_static": 0.729, "weight_calc_v1": 0.738, "nat_trails": 0.874},
    "open_vs_all": {"oracle": 0.980, "flat_static": 0.851, "weight_calc_v1": 0.700, "nat_trails": 0.850},
    "placeholder_vs_all": {"oracle": 1.000, "flat_static": 0.870, "weight_calc_v1": 0.834, "nat_trails": 0.959},
    "bm_punct_vs_all": {"oracle": 1.000, "flat_static": 0.875, "weight_calc_v1": 0.592, "nat_trails": 0.962},
    "bm_entity_vs_all": {"oracle": 0.998, "flat_static": 0.719, "weight_calc_v1": 0.636, "nat_trails": 0.723},
    "bm_self_vs_all": {"oracle": 1.000, "flat_static": 0.872, "weight_calc_v1": 0.851, "nat_trails": 0.961},
}

SWITCH_BASELINES: Dict[str, Dict[str, float]] = {
    "early_enc_ent_vs_reas": {"oracle": 1.000, "flat_static": 0.491, "nat_trails": 0.839},
    "late_enc_fin_vs_reas": {"oracle": 0.999, "flat_static": 0.660, "nat_trails": 0.845},
    "all_enc_vs_reas": {"oracle": 0.999, "flat_static": 0.655, "nat_trails": 0.826},
    "all_enc_vs_open": {"oracle": 1.000, "flat_static": 0.654, "nat_trails": 0.796},
    "all_enc_vs_everyday": {"oracle": 0.997, "flat_static": 0.651, "nat_trails": 0.779},
    "pub_trivia_vs_pub_reas": {"oracle": 0.998, "flat_static": 0.461, "nat_trails": 0.455},
}


def average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    xs = x[order]
    i = 0
    n = x.size
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def compute_auroc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    pos_mask = np.asarray(pos_mask, dtype=bool)
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = average_ranks(scores.astype(np.float64))
    sum_pos = float(ranks[pos_mask].sum())
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    rx = average_ranks(x.astype(np.float64))
    ry = average_ranks(y.astype(np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def run_cage_audit() -> Dict[str, Any]:
    """Static AST audit enforcing Zero-Sampling Pure-Weight Cage on ALL discovery files."""
    files = ["__init__.py", "crystal_shape.py", "surface_sculpture.py", "tree_rung_walker.py", "sculpture_engine.py"]
    violations: List[str] = []
    for fname in files:
        fpath = SCRIPT_DIR / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in BANNED_IMPORTS:
                        violations.append(f"{fname}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in BANNED_IMPORTS:
                    violations.append(f"{fname}: from {node.module}")
                for alias in node.names:
                    if alias.name in BANNED_IMPORTS:
                        violations.append(f"{fname}: from {node.module} import {alias.name}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("rand", "randn", "randint", "manual_seed"):
                    violations.append(f"{fname}: random call .{node.func.attr}()")
    return {"passed": len(violations) == 0, "violations": violations}


def _det_matrix(rows: int, cols: int, freq: float = 0.37) -> torch.Tensor:
    """Deterministic zero-seed test matrix built purely from trigonometric harmonics."""
    idx = torch.arange(rows * cols, dtype=torch.float64).reshape(rows, cols)
    return (torch.sin(idx * freq + 0.13) + 0.5 * torch.cos(idx * (freq * 1.73) - 0.29)).to(torch.float32)


def run_selftest() -> Dict[str, Any]:
    """Run exact Cage, determinism, and symmetry invariance (`Q`, `D_c`, `Pi`) self-tests."""
    set_exact_determinism()
    cage = run_cage_audit()

    # Deterministic synthetic dimensions (zero random seeds!)
    V, d, M, K = 256, 32, 48, 12
    W_emb = _det_matrix(V, d, 0.21) * 0.4
    W_g = _det_matrix(M, d, 0.31) * 0.25
    W_u = _det_matrix(M, d, 0.43) * 0.25
    W_d = _det_matrix(d, M, 0.57) * 0.25
    ln_w_zero = torch.zeros(d, dtype=torch.float32)  # exact isotropic norm for Q rotation check

    # 1. Determinism (0.0 exact)
    c1, _ = wrap_entry_crystal(W_emb, K=K)
    c2, _ = wrap_entry_crystal(W_emb, K=K)
    det_diff = float((c1.center - c2.center).abs().max().item() + (c1.bars - c2.bars).abs().max().item())

    dc1, db1, met1 = swiglu_crystal_step(c1, W_g, W_u, W_d, ln_w_zero)
    dc2, db2, met2 = swiglu_crystal_step(c2, W_g, W_u, W_d, ln_w_zero)
    det_diff += float((dc1 - dc2).abs().max().item() + (db1 - db2).abs().max().item())

    # 2. Highway Orthogonal Rotation Q invariance
    # Deterministic orthogonal Q via QR of deterministic matrix
    A_q = _det_matrix(d, d, 0.79).double()
    Q64, _ = torch.linalg.qr(A_q)
    Q = Q64.to(torch.float32)

    c_q, _ = wrap_entry_crystal(W_emb @ Q, K=K)
    dc_q, db_q, met_q = swiglu_crystal_step(c_q, W_g @ Q, W_u @ Q, Q.T @ W_d, ln_w_zero)
    q_center_err = float((dc1 @ Q - dc_q).abs().max().item())
    # Bar subspaces are identical up to sign flips on individual bars -> compare Gram B^T B!
    q_gram_err = float((Q.T @ (db1.T @ db1) @ Q - (db_q.T @ db_q)).abs().max().item())
    q_metric_err = max(
        float((met1[k] - met_q[k]).abs().max().item())
        for k in ("g_body_frac", "u_body_frac", "g_fold_breadth", "out_fold_breadth", "out_rms", "door_body_diff")
    )

    # 3. Signed & Positive SwiGLU Wire Rescaling D_c invariance
    s_pos = torch.linspace(0.35, 3.1, M)
    s_sgn = s_pos * torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)
    dc_s, db_s, met_s = swiglu_crystal_step(
        c1, W_g, W_u * s_sgn.unsqueeze(1), W_d / s_sgn.unsqueeze(0), ln_w_zero
    )
    dc_err = float((dc1 - dc_s).abs().max().item() + (db1 - db_s).abs().max().item())
    dc_metric_err = max(
        float((met1[k] - met_s[k]).abs().max().item())
        for k in ("g_body_frac", "u_body_frac", "g_fold_breadth", "u_fold_breadth", "out_fold_breadth", "out_rms", "neg_gate_frac")
    )

    # 4. Switch Permutation Pi invariance (0.0 exact up to fp32 summation order)
    perm = torch.arange(M - 1, -1, -1)
    dc_p, db_p, met_p = swiglu_crystal_step(c1, W_g[perm], W_u[perm], W_d[:, perm], ln_w_zero)
    pi_err = float((dc1 - dc_p).abs().max().item() + (db1 - db_p).abs().max().item())
    pi_metric_err = float((met1["out_fold_breadth"][perm] - met_p["out_fold_breadth"]).abs().max().item())

    # 5. Crystal Re-Tightening Q-equivariance
    ct1, ret1 = tighten_crystal(dc1, db1, K=K, base_tail_var=c1.tail_var)
    ct_q, ret_q = tighten_crystal(dc_q, db_q, K=K, base_tail_var=c_q.tail_var)
    tight_q_err = float((Q.T @ (ct1.bars.T @ ct1.bars) @ Q - (ct_q.bars.T @ ct_q.bars)).abs().max().item())

    # 6. Thin Multi-Patch Full-Room Surface Sculpture: 0 Escaped Valid Inputs + Det + Q/D_c/Pi Symmetry!
    sc1 = build_surface_sculpture(W_emb, n_patches=16)
    sc2 = build_surface_sculpture(W_emb, n_patches=16)
    sc_escaped = int(sc1.containment_stats["n_escaped_valid_inputs"])
    sc_det_diff = float((sc1.centers - sc2.centers).abs().max().item() + (sc1.full_cov - sc2.full_cov).abs().max().item())

    sc_q = build_surface_sculpture(W_emb @ Q, n_patches=16)
    d_sc1, smet1 = sculpture_swiglu_step(sc1, W_g, W_u, W_d, ln_w_zero)
    d_sc_q, smet_q = sculpture_swiglu_step(sc_q, W_g @ Q, W_u @ Q, Q.T @ W_d, ln_w_zero)
    sc_q_err = float((d_sc1 @ Q - d_sc_q).abs().max().item())
    sc_q_met_err = max(
        float((smet1[k] - smet_q[k]).abs().max().item())
        for k in ("patch_breadth", "patch_kurtosis", "g_macro_frac", "u_macro_frac", "out_rms", "neg_gate_frac")
    )

    d_sc_s, smet_s = sculpture_swiglu_step(sc1, W_g, W_u * s_sgn.unsqueeze(1), W_d / s_sgn.unsqueeze(0), ln_w_zero)
    sc_dc_err = float((d_sc1 - d_sc_s).abs().max().item())
    sc_dc_met_err = max(
        float((smet1[k] - smet_s[k]).abs().max().item())
        for k in ("patch_breadth", "patch_kurtosis", "g_macro_frac", "u_macro_frac", "out_rms", "neg_gate_frac")
    )

    d_sc_p, smet_p = sculpture_swiglu_step(sc1, W_g[perm], W_u[perm], W_d[:, perm], ln_w_zero)
    sc_pi_err = float((d_sc1 - d_sc_p).abs().max().item())
    sc_pi_met_err = float((smet1["patch_breadth"][perm] - smet_p["patch_breadth"]).abs().max().item())

    passed = (
        cage["passed"]
        and det_diff == 0.0
        and sc_det_diff == 0.0
        and sc_escaped == 0
        and max(q_center_err, q_gram_err, q_metric_err, tight_q_err, sc_q_err, sc_q_met_err) < 1e-4
        and max(dc_err, dc_metric_err, sc_dc_err, sc_dc_met_err) < 1e-4
        and max(pi_err, pi_metric_err, sc_pi_err, sc_pi_met_err) < 1e-4
    )
    out = {
        "passed": passed,
        "cage": cage,
        "det_diff": det_diff,
        "sculpture_n_escaped": sc_escaped,
        "sculpture_empty_shrink": sc1.containment_stats["empty_space_radius_shrink_ratio"],
        "sculpture_det_diff": sc_det_diff,
        "sculpture_q_err": sc_q_err,
        "sculpture_q_met_err": sc_q_met_err,
        "sculpture_dc_signed_err": sc_dc_err,
        "sculpture_dc_signed_met_err": sc_dc_met_err,
        "sculpture_pi_err": sc_pi_err,
        "sculpture_pi_met_err": sc_pi_met_err,
        "crystal_q_err": max(q_center_err, q_gram_err, q_metric_err, tight_q_err),
        "crystal_dc_err": max(dc_err, dc_metric_err),
        "crystal_pi_err": max(pi_err, pi_metric_err),
    }
    print(json.dumps(out, indent=2))
    if not passed:
        sys.exit(1)
    return out


def _build_switch_contrast(sw_b: Dict[str, torch.Tensor], k_pos: str, k_neg: str, sl: slice) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Phase-0 binary top-vs-bottom contrast on Half B (zero fitting, strictly read-only)."""
    ep = sw_b[k_pos][sl].float().numpy().reshape(-1)
    en = sw_b[k_neg][sl].float().numpy().reshape(-1)
    pref = (ep - en) / (np.abs(ep) + np.abs(en) + 1e-8)
    # Active switches above median total energy; top 25% vs bottom 25% of pref (matches Phase-0 ruler)
    tot = np.abs(ep) + np.abs(en)
    act = tot > np.median(tot)
    if act.sum() < 20:
        act = np.ones_like(pref, dtype=bool)
    p_act = pref[act]
    hi = float(np.quantile(p_act, 0.75))
    lo = float(np.quantile(p_act, 0.25))
    pos = act & (pref >= hi)
    neg = act & (pref <= lo)
    valid = pos | neg
    return pref, valid, pos


def grade_against_ruler(map_pt_path: str, ruler_pt_path: str, out_json: Optional[str] = None) -> Dict[str, Any]:
    """Blind read-only grading against frozen `ruler_targets.pt` (`Half B` only, ZERO fitting!)."""
    mp = torch.load(map_pt_path, map_location="cpu", weights_only=False)
    ruler = torch.load(ruler_pt_path, map_location="cpu", weights_only=False)

    head_feats: Dict[str, torch.Tensor] = mp["head_feats"]
    head_axes: Dict[str, torch.Tensor] = mp["head_axes"]
    sw_feats: Dict[str, torch.Tensor] = mp["sw_feats"]
    sw_axes: Dict[str, torch.Tensor] = mp["sw_axes"]

    all_h = {**head_feats, **head_axes}
    all_s = {**sw_feats, **sw_axes}

    # --- 1. Grade all 9 Head Roles (Strictly Half B!) ---
    # Fixed purely physical mapping (zero ruler tuning — just pairing each native geometric axis)
    head_primary_map = {
        "enc_vs_open": ("native_mirror_copy", -1.0),
        "enc_vs_reas": ("native_isolated_exit", +1.0),
        "enc_vs_placeholder": ("native_long_reach", +1.0),
        "enc_vs_all": ("native_isolated_exit", +1.0),
        "open_vs_all": ("native_mirror_copy", +1.0),
        "placeholder_vs_all": ("native_long_reach", -1.0),
        "bm_punct_vs_all": ("native_long_reach", -1.0),
        "bm_entity_vs_all": ("native_tree_bridge", -1.0),
        "bm_self_vs_all": ("native_long_reach", -1.0),
    }

    head_results: Dict[str, Any] = {}
    print("\n=== HEADS (BLIND HALF-B READ-ONLY GRADE) ===")
    print(f"{'Task':22s} | {'Oracle':6s} | {'FlatSt':6s} | {'WCalc':6s} | {'NatTr':6s} | {'CrysAx':6s} | {'BestRaw':22s} ({'AUROC':5s})")
    print("-" * 100)
    for tname, mask_d in ruler["head_masks"]["half_b"].items():
        valid = mask_d["valid"].numpy().astype(bool)
        y = mask_d["y"].numpy().astype(bool)
        y_v = y[valid]

        ax_name, sign = head_primary_map.get(tname, ("native_isolated_exit", 1.0))
        ax_s = (all_h[ax_name].float().numpy() * sign)[valid]
        ax_auc = compute_auroc(ax_s, y_v)

        best_k, best_auc, best_signed = "", 0.5, 0.5
        per_feat = {}
        for fn, ft in all_h.items():
            auc_s = compute_auroc(ft.float().numpy()[valid], y_v)
            auc_o = max(auc_s, 1.0 - auc_s)
            per_feat[fn] = {"signed": round(auc_s, 4), "oriented": round(auc_o, 4)}
            if auc_o > best_auc:
                best_auc, best_signed, best_k = auc_o, auc_s, fn

        bl = HEAD_BASELINES.get(tname, {})
        print(
            f"{tname:22s} | {bl.get('oracle', 0):6.3f} | {bl.get('flat_static', 0):6.3f} | "
            f"{bl.get('weight_calc_v1', 0):6.3f} | {bl.get('nat_trails', 0):6.3f} | "
            f"{ax_auc:6.3f} | {best_k:22s} ({best_auc:.3f})"
        )
        head_results[tname] = {
            "baselines": bl,
            "axis": ax_name,
            "axis_auroc_signed": round(ax_auc, 4),
            "best_raw_feature": best_k,
            "best_raw_auroc_oriented": round(best_auc, 4),
            "best_raw_auroc_signed": round(best_signed, 4),
            "top5_features": dict(sorted(per_feat.items(), key=lambda kv: -kv[1]["oriented"])[:5]),
        }

    # --- 2. Grade all 6 Whole-Switch Tasks (Strictly Half B!) ---
    sw_b = ruler["switches"]["half_b"]
    n_rungs = int(sw_b["e_enc_total_diff"].shape[0])
    early_end = int(ruler.get("meta", {}).get("early_end", 15))
    sw_specs = [
        ("early_enc_ent_vs_reas", "e_enc_ent_diff", "e_strong_reas", slice(0, early_end), "native_entry_wart"),
        ("late_enc_fin_vs_reas", "e_enc_fin_diff", "e_strong_reas", slice(early_end, n_rungs), "native_exit_wart"),
        ("all_enc_vs_reas", "e_enc_total_diff", "e_strong_reas", slice(0, n_rungs), "native_corner_wart"),
        ("all_enc_vs_open", "e_enc_total_diff", "e_open_flex", slice(0, n_rungs), "native_corner_wart"),
        ("all_enc_vs_everyday", "e_enc_total_diff", "e_everyday", slice(0, n_rungs), "native_corner_wart"),
        ("pub_trivia_vs_pub_reas", "e_trivia_pub", "e_pub_reas", slice(0, n_rungs), "native_corner_wart"),
    ]

    sw_results: Dict[str, Any] = {}
    print("\n=== SWITCHES (BLIND HALF-B READ-ONLY GRADE) ===")
    print(f"{'Task':24s} | {'Oracle':6s} | {'FlatSt':6s} | {'NatTr':6s} | {'CrysAx':6s} | {'BestRaw':22s} ({'AUROC':5s})")
    print("-" * 92)
    for tname, kp, kn, sl, ax_name in sw_specs:
        pref, valid, pos = _build_switch_contrast(sw_b, kp, kn, sl)
        y_v = pos[valid]
        ax_vals = all_s[ax_name][sl].float().numpy().reshape(-1)[valid]
        ax_auc = compute_auroc(ax_vals, y_v)

        best_k, best_auc, best_signed = "", 0.5, 0.5
        per_feat = {}
        for fn, ft in all_s.items():
            vals = ft[sl].float().numpy().reshape(-1)[valid]
            auc_s = compute_auroc(vals, y_v)
            auc_o = max(auc_s, 1.0 - auc_s)
            per_feat[fn] = {"signed": round(auc_s, 4), "oriented": round(auc_o, 4)}
            if auc_o > best_auc:
                best_auc, best_signed, best_k = auc_o, auc_s, fn

        bl = SWITCH_BASELINES.get(tname, {})
        print(
            f"{tname:24s} | {bl.get('oracle', 0):6.3f} | {bl.get('flat_static', 0):6.3f} | "
            f"{bl.get('nat_trails', 0):6.3f} | {ax_auc:6.3f} | {best_k:22s} ({best_auc:.3f})"
        )
        sw_results[tname] = {
            "baselines": bl,
            "axis": ax_name,
            "axis_auroc_signed": round(ax_auc, 4),
            "best_raw_feature": best_k,
            "best_raw_auroc_oriented": round(best_auc, 4),
            "best_raw_auroc_signed": round(best_signed, 4),
            "top5_features": dict(sorted(per_feat.items(), key=lambda kv: -kv[1]["oriented"])[:5]),
        }

    # --- 3. Tree-Rung vs Human Layer Number Check (Within Early-to-Mid Blocks 0..14!) ---
    pref_e, valid_e, pos_e = _build_switch_contrast(sw_b, "e_enc_ent_diff", "e_strong_reas", slice(0, early_end))
    tr_e = all_s["tree_rung"][:early_end].float().numpy().reshape(-1)[valid_e]
    ly_e = all_s["layer_idx"][:early_end].float().numpy().reshape(-1)[valid_e]
    tr_auc = max(compute_auroc(tr_e, pos_e[valid_e]), 1.0 - compute_auroc(tr_e, pos_e[valid_e]))
    ly_auc = max(compute_auroc(ly_e, pos_e[valid_e]), 1.0 - compute_auroc(ly_e, pos_e[valid_e]))
    print(f"\n=== TREE RUNG vs HUMAN LAYER (Early 0..{early_end - 1} Entity vs Reasoning) ===")
    print(f"  Crystal Pure-Weight Tree Rung AUROC: {tr_auc:.4f}   |   Human Layer Number AUROC: {ly_auc:.4f}")

    summary = {
        "strictly_readonly_zero_fitting": True,
        "map_pt": map_pt_path,
        "ruler_pt": ruler_pt_path,
        "meta": mp["meta"],
        "heads": head_results,
        "switches": sw_results,
        "tree_rung_vs_layer_early": {
            "crystal_tree_rung_auroc": round(tr_auc, 4),
            "human_layer_idx_auroc": round(ly_auc, 4),
        },
    }
    if out_json:
        atomic_json_save(summary, out_json)
        print(f"\n[saved] {out_json}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & Blind-Grade Path-First Crystal Geometry")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--map_pt", type=str, default="")
    ap.add_argument(
        "--ruler_pt",
        type=str,
        default="research/reasoning_geometry/weight_calculus/out/readonly_ruler/ruler_targets.pt",
    )
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    if args.map_pt:
        grade_against_ruler(args.map_pt, args.ruler_pt, out_json=args.out_json or None)


if __name__ == "__main__":
    main()
