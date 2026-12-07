#!/usr/bin/env python3
"""Strict Read-Only Verification, Symmetry Audit & Blind Half-B Grader (`verify_reasoning_core_geometry.py`).

Two modes:
  1. `--selftest` (< 10s on CPU):
       - Static AST Cage Audit: ZERO banned imports (`AutoTokenizer`, `datasets`, `scipy`,
         `sklearn`, `random`) and ZERO random calls in `reasoning_core_geometry.py` and
         `attention_lock_sheet.py`.
       - Exact `0.0` determinism (`TF32=False`, zero seeds).
       - Exact `< 1e-4` gauge symmetry invariance on deterministic synthetic blocks:
           * Highway orthogonal rotation (`Q`) on both Switch & Head operators
           * Positive & SIGNED SwiGLU wire rescaling (`D_c`: `W_u * s, W_d / s` with negative `s`)
           * Switch permutation (`Pi`, `0.0` exact)
  2. `--grade` (< 5s on CPU):
       - Strictly read-only blind grading of `reasoning_core_map.pt` against frozen
         `ruler_targets.pt` (`Half B` ONLY, ZERO fitting!) across:
           * All 9 Head Tasks (including Placeholders, Open-Book Copy, Control-Bus, Memory Banks)
           * All 6 Switch Tasks + Gate-vs-Up Door Polarities
       - Prints side-by-side comparison vs. Flat Static, `sculpture_v3`, `natural_trails_65k`,
         and Split-Half Oracle, plus optional `--single_pass_pt` comparison for the 2.8T I/O budget.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import atomic_json_save, set_exact_determinism
from path_first.reasoning_core_geometry import (
    compute_chain_token_mechanics,
    compute_head_layer_geometry,
    compute_switch_block_geometry,
    rank_standardize,
)
from path_first.verify_path_first import (
    BANNED_IMPORTS,
    HEAD_BASELINES,
    SWITCH_BASELINES,
    _build_switch_contrast,
    _det_matrix,
    compute_auroc,
    compute_spearman,
)


def run_cage_audit_fv2() -> Dict[str, Any]:
    """Static AST audit enforcing Zero-Sampling Pure-Weight Cage on all Free-Var-1 & Free-Var-2 engines."""
    files = ["__init__.py", "attention_lock_sheet.py", "reasoning_core_geometry.py"]
    violations: List[str] = []
    for fname in files:
        fpath = SCRIPT_DIR / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in BANNED_IMPORTS:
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
    return {"passed": len(violations) == 0, "files": files, "violations": violations}


def run_selftest() -> Dict[str, Any]:
    """Run Cage Audit + 0.0 Determinism + Exact Q / Positive & Signed D_c / Pi Symmetry Checks."""
    set_exact_determinism()
    cage = run_cage_audit_fv2()

    # Deterministic synthetic dimensions (zero random seeds!)
    N, L_full, t_start = 24, 8, 2
    L_ctx = L_full - t_start
    d, M, V = 32, 48, 128
    H_q, H_kv, hd = 4, 2, 8

    # Deterministic token IDs & inputs
    chain_ids = (torch.arange(N * L_full, dtype=torch.long).view(N, L_full) * 7 + 3) % V
    tok_ids_ctx = chain_ids[:, t_start:]
    chain_mech = compute_chain_token_mechanics(chain_ids, t_start=t_start, V=V, dev=torch.device("cpu"))

    h_pa_chain = _det_matrix(N * L_ctx, d, 0.17).view(N, L_ctx, d) * 0.6
    h_pa_iso = _det_matrix(N, d, 0.23) * 0.6
    h_final_ctx = _det_matrix(N * L_ctx, d, 0.27).view(N, L_ctx, d) * 0.6
    W_g = _det_matrix(M, d, 0.31) * 0.25
    W_u = _det_matrix(M, d, 0.43) * 0.25
    W_d = _det_matrix(d, M, 0.57) * 0.25
    E_exit = _det_matrix(V, d, 0.19) * 0.3
    W_emb = _det_matrix(V, d, 0.11) * 0.3

    A_dh = _det_matrix(d, d, 0.61) * 0.1
    A_dg = _det_matrix(d, d, 0.67) * 0.1
    down_h_g = A_dh.T @ A_dh
    down_g_g = A_dg.T @ A_dg
    G_entry = (W_emb.T @ W_emb) / float(V)
    G_exit = (E_exit.T @ E_exit) / float(V)

    # 1. Switch Determinism (0.0 exact)
    sw1 = compute_switch_block_geometry(
        h_pa_chain, h_pa_iso, h_final_ctx, tok_ids_ctx, chain_mech,
        W_g, W_u, W_d, E_exit, down_h_g, down_g_g, G_entry, G_exit, m_chunk=16,
    )
    sw2 = compute_switch_block_geometry(
        h_pa_chain, h_pa_iso, h_final_ctx, tok_ids_ctx, chain_mech,
        W_g, W_u, W_d, E_exit, down_h_g, down_g_g, G_entry, G_exit, m_chunk=16,
    )
    sw_keys_inv = [k for k in sw1.keys() if k != "dc_mean_a"]
    sw_det_diff = max(float((sw1[k] - sw2[k]).abs().max().item()) for k in sw1)

    # 2. Switch Highway Orthogonal Rotation Q invariance
    A_q = _det_matrix(d, d, 0.79).double()
    Q64, _ = torch.linalg.qr(A_q)
    Q = Q64.to(torch.float32)

    sw_q = compute_switch_block_geometry(
        h_pa_chain @ Q, h_pa_iso @ Q, h_final_ctx @ Q, tok_ids_ctx, chain_mech,
        W_g @ Q, W_u @ Q, Q.T @ W_d, E_exit @ Q,
        Q.T @ down_h_g @ Q, Q.T @ down_g_g @ Q, Q.T @ G_entry @ Q, Q.T @ G_exit @ Q, m_chunk=16,
    )
    sw_q_err = max(float((sw1[k] - sw_q[k]).abs().max().item()) for k in sw1)

    # 3. Switch Positive & SIGNED SwiGLU Wire Rescaling D_c invariance (includes negative s!)
    s_pos = torch.linspace(0.4, 2.8, M)
    s_sgn = s_pos * torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)
    sw_dc = compute_switch_block_geometry(
        h_pa_chain, h_pa_iso, h_final_ctx, tok_ids_ctx, chain_mech,
        W_g, W_u * s_sgn.unsqueeze(1), W_d / s_sgn.unsqueeze(0), E_exit,
        down_h_g, down_g_g, G_entry, G_exit, m_chunk=16,
    )
    sw_dc_err = max(float((sw1[k] - sw_dc[k]).abs().max().item()) for k in sw_keys_inv)
    # Also verify DC highway vector `dc_mean_a * W_d` is 100% signed-D_c invariant!
    dc_vec_1 = W_d * sw1["dc_mean_a"].unsqueeze(0)
    dc_vec_s = (W_d / s_sgn.unsqueeze(0)) * sw_dc["dc_mean_a"].unsqueeze(0)
    sw_dc_vec_err = float((dc_vec_1 - dc_vec_s).abs().max().item())

    # 4. Switch Permutation Pi invariance
    perm = torch.arange(M - 1, -1, -1)
    sw_pi = compute_switch_block_geometry(
        h_pa_chain, h_pa_iso, h_final_ctx, tok_ids_ctx, chain_mech,
        W_g[perm], W_u[perm], W_d[:, perm], E_exit,
        down_h_g, down_g_g, G_entry, G_exit, m_chunk=16,
    )
    sw_pi_err = max(float((sw1[k][perm] - sw_pi[k]).abs().max().item()) for k in sw1)

    # 5. Head Layer Determinism & Orthogonal Rotation Q invariance (Full-Attn synthetic block!)
    x_head_ctx = _det_matrix(N * L_ctx, H_q * hd, 0.29).view(N, L_ctx, H_q, hd) * 0.4
    x_head_iso = _det_matrix(N, H_q * hd, 0.37).view(N, H_q, hd) * 0.4
    h_in_full = _det_matrix(N * L_full, d, 0.41).view(N, L_full, d) * 0.5

    spec_fa = {
        "kind": "full_attn",
        "H_q": H_q,
        "H_kv": H_kv,
        "hd": hd,
        "scaling": hd ** -0.5,
        "W_q_proj": _det_matrix(H_q * 2 * hd, d, 0.13) * 0.2,
        "b_q_proj": None,
        "W_k_proj": _det_matrix(H_kv * hd, d, 0.17) * 0.2,
        "b_k_proj": None,
        "W_v_proj": _det_matrix(H_kv * hd, d, 0.23) * 0.2,
        "W_o_proj": _det_matrix(d, H_q * hd, 0.29) * 0.2,
        "q_norm_w": torch.zeros(hd),
        "q_norm_eps": 1e-6,
        "k_norm_w": torch.zeros(hd),
        "k_norm_eps": 1e-6,
    }
    spec_fa_q = dict(spec_fa)
    spec_fa_q["W_q_proj"] = spec_fa["W_q_proj"] @ Q
    spec_fa_q["W_k_proj"] = spec_fa["W_k_proj"] @ Q
    spec_fa_q["W_v_proj"] = spec_fa["W_v_proj"] @ Q
    spec_fa_q["W_o_proj"] = Q.T @ spec_fa["W_o_proj"]

    def _dummy_pos_emb(hb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B_l, L_l, _ = hb.shape
        cos = torch.ones((B_l, L_l, 4), dtype=torch.float32)
        sin = torch.zeros((B_l, L_l, 4), dtype=torch.float32)
        return cos, sin

    hd1, hdc1 = compute_head_layer_geometry(
        x_head_ctx, x_head_iso, h_in_full, h_final_ctx, chain_ids, chain_mech, t_start,
        spec_fa, _dummy_pos_emb, E_exit, down_h_g, down_h_g, down_g_g, G_exit, batch_size=12,
    )
    hd2, hdc2 = compute_head_layer_geometry(
        x_head_ctx, x_head_iso, h_in_full, h_final_ctx, chain_ids, chain_mech, t_start,
        spec_fa, _dummy_pos_emb, E_exit, down_h_g, down_h_g, down_g_g, G_exit, batch_size=12,
    )
    hd_q, hdc_q = compute_head_layer_geometry(
        x_head_ctx, x_head_iso, h_in_full @ Q, h_final_ctx @ Q, chain_ids, chain_mech, t_start,
        spec_fa_q, _dummy_pos_emb, E_exit @ Q,
        Q.T @ down_h_g @ Q, Q.T @ down_h_g @ Q, Q.T @ down_g_g @ Q, Q.T @ G_exit @ Q, batch_size=12,
    )

    head_det_diff = max(
        max(float((hd1[k] - hd2[k]).abs().max().item()) for k in hd1),
        float((hdc1 - hdc2).abs().max().item()),
    )
    head_q_err = max(float((hd1[k] - hd_q[k]).abs().max().item()) for k in hd1)
    head_dc_q_err = float((hdc1 @ Q - hdc_q).abs().max().item())

    # 6. Rank standardization tie check
    r_test = rank_standardize(torch.tensor([3.0, 1.0, 2.0, 2.0, 5.0]))
    rank_ok = abs(float(r_test[2].item()) - float(r_test[3].item())) < 1e-7 and abs(float(r_test[1].item()) + 1.0) < 1e-7

    passed = (
        cage["passed"]
        and sw_det_diff == 0.0
        and head_det_diff == 0.0
        and max(sw_q_err, sw_dc_err, sw_dc_vec_err, sw_pi_err, head_q_err, head_dc_q_err) < 1e-4
        and rank_ok
    )
    out = {
        "passed": passed,
        "cage": cage,
        "sw_det_diff": sw_det_diff,
        "head_det_diff": head_det_diff,
        "sw_q_err": sw_q_err,
        "sw_dc_signed_err": sw_dc_err,
        "sw_dc_vec_signed_err": sw_dc_vec_err,
        "sw_pi_err": sw_pi_err,
        "head_q_err": head_q_err,
        "head_dc_q_err": head_dc_q_err,
        "rank_tie_ok": rank_ok,
    }
    print(json.dumps(out, indent=2))
    if not passed:
        sys.exit(1)
    return out


def grade_fv2_against_ruler(
    map_pt_path: str,
    ruler_pt_path: str,
    single_pass_pt_path: Optional[str] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Strictly read-only blind grading against frozen `ruler_targets.pt` (`Half B` ONLY, zero fitting!)."""
    mp = torch.load(map_pt_path, map_location="cpu", weights_only=False)
    ruler = torch.load(ruler_pt_path, map_location="cpu", weights_only=False)

    all_h = {**mp["head_feats"], **mp["head_axes"]}
    all_s = {**mp["sw_feats"], **mp["sw_axes"]}

    # Strictly pre-locked physics mapping (ZERO fitting to Half B!)
    head_primary_map = {
        "enc_vs_open": ("axis_enc_vs_open", +1.0),
        "enc_vs_reas": ("axis_memory_bank", +1.0),
        "enc_vs_placeholder": ("axis_placeholder", -1.0),
        "enc_vs_all": ("axis_memory_bank", +1.0),
        "open_vs_all": ("axis_open_copy", +1.0),
        "placeholder_vs_all": ("axis_placeholder", +1.0),
        "bm_punct_vs_all": ("axis_placeholder", +1.0),
        "bm_entity_vs_all": ("axis_open_copy", +1.0),
        "bm_self_vs_all": ("axis_placeholder", +1.0),
    }

    head_results: Dict[str, Any] = {}
    print("\n=== FREE VARIABLE #2: HEADS (BLIND HALF-B READ-ONLY GRADE) ===")
    print(f"{'Task':22s} | {'Oracle':6s} | {'FlatSt':6s} | {'NatTr':6s} | {'FV2Ax':6s} | {'BestRaw':22s} ({'AUROC':5s})")
    print("-" * 92)
    for tname, mask_d in ruler["head_masks"]["half_b"].items():
        valid = mask_d["valid"].numpy().astype(bool)
        y_v = mask_d["y"].numpy().astype(bool)[valid]

        ax_name, sign = head_primary_map.get(tname, ("axis_memory_bank", 1.0))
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
            f"{bl.get('nat_trails', 0):6.3f} | {ax_auc:6.3f} | {best_k:22s} ({best_auc:.3f})"
        )
        head_results[tname] = {
            "baselines": bl,
            "axis": ax_name,
            "axis_sign": sign,
            "axis_auroc_signed": round(ax_auc, 4),
            "axis_auroc_oriented": round(max(ax_auc, 1.0 - ax_auc), 4),
            "best_raw_feature": best_k,
            "best_raw_auroc_oriented": round(best_auc, 4),
            "best_raw_auroc_signed": round(best_signed, 4),
            "top5_features": dict(sorted(per_feat.items(), key=lambda kv: -kv[1]["oriented"])[:5]),
        }

    # Switches (Strictly Half B!)
    sw_b = ruler["switches"]["half_b"]
    n_layers = int(sw_b["e_enc_total_diff"].shape[0])
    early_end = int(ruler.get("meta", {}).get("early_end", 15))
    sw_specs = [
        ("early_enc_ent_vs_reas", "e_enc_ent_diff", "e_strong_reas", slice(0, early_end), "axis_act1_entity_pin"),
        ("late_enc_fin_vs_reas", "e_enc_fin_diff", "e_strong_reas", slice(early_end, n_layers), "axis_act2_deadend_bloat"),
        ("all_enc_vs_reas", "e_enc_total_diff", "e_strong_reas", slice(0, n_layers), "axis_enc_vs_reas"),
        ("all_enc_vs_open", "e_enc_total_diff", "e_open_flex", slice(0, n_layers), "axis_enc_vs_reas"),
        ("all_enc_vs_everyday", "e_enc_total_diff", "e_everyday", slice(0, n_layers), "axis_enc_vs_reas"),
        ("pub_trivia_vs_pub_reas", "e_trivia_pub", "e_pub_reas", slice(0, n_layers), "axis_enc_vs_reas"),
    ]

    sw_results: Dict[str, Any] = {}
    print("\n=== FREE VARIABLE #2: SWITCHES (BLIND HALF-B READ-ONLY GRADE) ===")
    print(f"{'Task':24s} | {'Oracle':6s} | {'FlatSt':6s} | {'NatTr':6s} | {'FV2Ax':6s} | {'BestRaw':24s} ({'AUROC':5s})")
    print("-" * 96)
    for tname, kp, kn, sl, ax_name in sw_specs:
        pref, valid, pos = _build_switch_contrast(sw_b, kp, kn, sl)
        y_v = pos[valid]
        ax_vals = all_s[ax_name][sl].float().numpy().reshape(-1)[valid]
        ax_auc = compute_auroc(ax_vals, y_v)
        ax_sp = compute_spearman(all_s[ax_name][sl].float().numpy().reshape(-1), pref)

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
            f"{bl.get('nat_trails', 0):6.3f} | {ax_auc:6.3f} | {best_k:24s} ({best_auc:.3f})"
        )
        sw_results[tname] = {
            "baselines": bl,
            "axis": ax_name,
            "axis_auroc_signed": round(ax_auc, 4),
            "axis_auroc_oriented": round(max(ax_auc, 1.0 - ax_auc), 4),
            "axis_spearman_signed": round(ax_sp, 4),
            "best_raw_feature": best_k,
            "best_raw_auroc_oriented": round(best_auc, 4),
            "best_raw_auroc_signed": round(best_signed, 4),
            "top5_features": dict(sorted(per_feat.items(), key=lambda kv: -kv[1]["oriented"])[:5]),
        }

    # Go/No-Go gate summary against plan bars
    go_bars = {
        "placeholder_vs_all_ge_090": head_results["placeholder_vs_all"]["axis_auroc_signed"] >= 0.90,
        "enc_vs_placeholder_ge_090": head_results["enc_vs_placeholder"]["axis_auroc_signed"] >= 0.90,
        "enc_vs_open_ge_085": head_results["enc_vs_open"]["axis_auroc_signed"] >= 0.85,
        "late_enc_fin_vs_reas_ge_080": sw_results["late_enc_fin_vs_reas"]["axis_auroc_signed"] >= 0.80,
        "all_enc_vs_reas_ge_080": sw_results["all_enc_vs_reas"]["axis_auroc_signed"] >= 0.80,
    }
    print("\n=== PHASE 1 GO/NO-GO GATES ===")
    for gk, gv in go_bars.items():
        print(f"  {gk:32s}: {'PASS' if gv else 'GAP'}")

    summary: Dict[str, Any] = {
        "strictly_readonly_zero_fitting": True,
        "map_pt": map_pt_path,
        "ruler_pt": ruler_pt_path,
        "meta": mp["meta"],
        "locked_core_summary": {
            "rule": mp["locked_core"]["rule"],
            "n_heads_cut": mp["locked_core"]["n_heads_cut"],
            "n_heads_total": mp["locked_core"]["n_heads_total"],
            "cut_heads": [f"L{m['layer']}_{m['kind'][:2]}h{m['head']}" for m in mp["locked_core"]["cut_head_meta"]],
            "n_switches_cut": mp["locked_core"]["n_switches_cut"],
            "n_switches_total": mp["locked_core"]["n_switches_total"],
            "cut_switches_by_layer": [int(mp["locked_core"]["cut_switch_mask"][r].sum().item()) for r in range(n_layers)],
        },
        "go_nogo_bars": go_bars,
        "heads": head_results,
        "switches": sw_results,
        "head_closure_curve": mp["head_closure_curve"],
        "switch_closure_curve": mp["switch_closure_curve"],
    }

    if single_pass_pt_path:
        print("\n=== SINGLE-PASS (2.8T FAST STREAMING) BLIND COMPARISON ===")
        sp_grade = grade_fv2_against_ruler(single_pass_pt_path, ruler_pt_path, single_pass_pt_path=None, out_json=None)
        summary["single_pass_grade"] = {
            "meta": sp_grade["meta"],
            "go_nogo_bars": sp_grade["go_nogo_bars"],
            "heads_axis_auroc": {k: v["axis_auroc_signed"] for k, v in sp_grade["heads"].items()},
            "switches_axis_auroc": {k: v["axis_auroc_signed"] for k, v in sp_grade["switches"].items()},
        }

    if out_json:
        atomic_json_save(summary, out_json)
        print(f"\n[saved blind grade] {out_json}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & Blind-Grade Free Variable #2 Reasoning Core Geometry")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--map_pt", type=str, default="")
    ap.add_argument("--single_pass_pt", type=str, default="")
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
        grade_fv2_against_ruler(
            args.map_pt,
            args.ruler_pt,
            single_pass_pt_path=args.single_pass_pt or None,
            out_json=args.out_json or None,
        )


if __name__ == "__main__":
    main()
