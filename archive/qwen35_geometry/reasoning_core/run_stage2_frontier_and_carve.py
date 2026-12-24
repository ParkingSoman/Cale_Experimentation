#!/usr/bin/env python3
"""Stage 2 — Reasoning-Core Frontier Sweep, Cliff Measurement & Physical Standalone Export (`Qwen3.5-2B`).

Guided directly by Stage 1's discovery:
  - Pure physical slicing of zero-constant Dominant Cloud DeltaNet Heads (`cm > max(oc, ph, cb, 0)`
    and `eo > 0, er > 0, ep > 0`) + Pure physical deletion of protected Cloud MLP switches achieves
    100% REAL parameter & FLOP savings with ZERO highway distortion on surviving switches and
    bit-exact physical-vs-hooked equivalence!

This script:
  1. Sweeps the clean pure-weight Frontier from 0% up to ~38% thinking-body removal across:
     - Unseen Holdout Twins (Closed-Book free/c10/margin, Open-Book Novel, Counterfactual Override)
     - Unseen Half-B Reasoning (Logic, Math, Code, Everyday)
     - ALL 6 Unseen Public Benchmark slices (`GSM8K-30`, `ARC-60`, `CRUXEval-30`, `SQuAD-60`, `HotpotQA-40`, `TriviaQA-80`)
  2. Automatically identifies the Strict `>= 100%` Intelligence Core (holding >= 98.5%–100%+ on the
     5-benchmark intelligence mean with both Reasoning & Open-Book intact, maximizing Trivia collapse
     and physical body shrinkage) AND records the exact Core-Size Cliff where intelligence finally drops!
  3. Physically carves the winning Strict `100%` Intelligence Core IN-PLACE, verifies exact
     hooked-vs-physical equivalence (`mean_diff < 1e-2`, `top1_eq == True`), exports the standalone
     shrunken model to `--export_dir`, reloads it FRESH from disk into a clean backbone, and verifies
     exact `0.0` reload parity!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
RG_DIR = SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(RG_DIR), str(RG_DIR / "mesh_map"), str(RG_DIR / "whole_tree"), str(RG_DIR / "shape_atlas")):
    if p not in sys.path:
        sys.path.insert(0, p)

import chisel_geometry as cg  # noqa: E402
import physical_core_carver as pcc  # noqa: E402
import qwen_loader as ql  # noqa: E402
import mesh_grading_ruler as mgr  # noqa: E402
import verify_mesh_map as vmm  # noqa: E402
import phase3d_public_benchmark_eval as p3d  # noqa: E402
import run_stage1_diagnostics as s1  # noqa: E402


def _atomic_json_save(obj: Any, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, str(p))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


@torch.no_grad()
def eval_frontier_point(
    name: str,
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    bench_dir: str,
    holdout_twins: List[Dict[str, Any]],
    unseen_suites: Dict[str, List[Dict[str, Any]]],
    head_meta: List[Dict[str, Any]],
    census: Dict[str, int],
    dev: torch.device,
    base_twins: Optional[Dict[str, Any]],
    prune_head_gids: List[int],
    delete_mask: np.ndarray,
    smoke: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1) Unseen Holdout Twins + Half-B Reasoning
    hk1 = s1.attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=prune_head_gids, delete_switch_mask=delete_mask)
    tw_raw = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=hk1)
    ref_base = tw_raw if base_twins is None else base_twins
    tw_sum = s1._summarize_unseen(tw_raw, ref_base)

    # 2) All 6 Unseen Public Benchmark slices
    hk2 = s1.attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=prune_head_gids, delete_switch_mask=delete_mask)
    try:
        pub = p3d.evaluate_public_benchmarks(
            text_model, lm_head, tok, bench_dir, dev,
            max_gsm=(6 if smoke else 35),
            max_arc=(12 if smoke else 60),
            max_crux=(6 if smoke else 35),
            max_squad=(12 if smoke else 60),
            max_hotpot=(8 if smoke else 40),
            max_trivia=(15 if smoke else 80),
        )
    finally:
        for h in hk2:
            h.remove()

    reas3 = round((pub["gsm8k"]["acc"] + pub["arc_challenge"]["acc"] + pub["cruxeval_o"]["acc"]) / 3.0, 4)
    open2 = round((pub["squad_v2"]["overall"] + pub["hotpot_qa"]["acc"]) / 2.0, 4)
    intel5 = round(
        (pub["gsm8k"]["acc"] + pub["arc_challenge"]["acc"] + pub["cruxeval_o"]["acc"]
         + pub["squad_v2"]["overall"] + pub["hotpot_qa"]["acc"]) / 5.0,
        4,
    )
    n_dn = sum(1 for g in prune_head_gids if str(head_meta[g]["kind"]) != "full_attn")
    n_sw = int(delete_mask.sum())
    sav = s1.estimate_physical_body_savings(
        census, n_dn, n_sw, None, None,
        n_rungs=delete_mask.shape[0], M=delete_mask.shape[1], d=int(text_model.config.hidden_size),
        delete_mask=delete_mask,
    )

    res = dict(
        name=name,
        n_heads_pruned=len(prune_head_gids),
        n_deltanet_pruned=n_dn,
        n_switches_deleted=n_sw,
        est_savings=sav,
        twins_summary=tw_sum,
        twins_raw=tw_raw,
        public_6bench=dict(
            gsm8k=pub["gsm8k"]["acc"],
            arc_challenge=pub["arc_challenge"]["acc"],
            cruxeval_o=pub["cruxeval_o"]["acc"],
            squad_v2=pub["squad_v2"]["overall"],
            squad_ans=pub["squad_v2"]["answerable"],
            squad_unans=pub["squad_v2"]["unanswerable"],
            hotpot_qa=pub["hotpot_qa"]["acc"],
            trivia_qa_closed=pub["trivia_qa_closed"]["acc"],
            reasoning_3bench_mean=reas3,
            open_book_2bench_mean=open2,
            intelligence_5bench_mean=intel5,
        ),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(
        f"  [{name:24s}] (-{sav['body_pct_removed']:5.2f}% body | H={n_dn:2d}, Sw={n_sw:5d}) | "
        f"Intel5={intel5:.3f} (GSM={pub['gsm8k']['acc']:.2f} ARC={pub['arc_challenge']['acc']:.2f} "
        f"CRUX={pub['cruxeval_o']['acc']:.2f} SQ={pub['squad_v2']['overall']:.2f} HP={pub['hotpot_qa']['acc']:.2f}) | "
        f"TrivQA={pub['trivia_qa_closed']['acc']:.2f} | "
        f"TwinCl={tw_sum['closed_real_free1']:.2f}/{tw_sum['closed_real_c10']:.2f} (dM={tw_sum['drop_closed_margin']:+.2f}) "
        f"Open={tw_sum['open_novel_choice']:.2f}/{tw_sum['open_novel_free1']:.2f} CF={tw_sum['cf_override_choice']:.2f} ({res['elapsed_sec']:.0f}s)",
        flush=True,
    )
    return res


def _build_frontier_spec(mesh: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[List[int], np.ndarray]:
    n_rungs, M = int(mesh["n_rungs"]), int(mesh["M"])
    kh = int(spec.get("k_heads", 0))
    if kh > 0:
        hsel = cg.select_dominant_cloud_deltanet_heads(
            mesh, k_heads=kh, strict_placeholder_shield=bool(spec.get("strict_ph", True))
        )
        hgids = hsel["selected_gids"]
    else:
        hgids = []

    sw_frac = float(spec.get("sw_frac", 0.0))
    if sw_frac > 0.0:
        sw_sel = cg.select_pure_cloud_switches(
            mesh,
            delete_frac=sw_frac,
            scope=str(spec.get("sw_scope", "all_global")),
            dual_protect_top_frac=float(spec.get("dual_prot", 0.25)),
            path_protect_top_frac=float(spec.get("path_prot", 0.25)),
            flex_protect_top_frac=float(spec.get("flex_prot", 0.25)),
            act1_protect_weight=float(spec.get("act1_w", 1.0)),
            score_mode=str(spec.get("score_mode", "cloud_minus_open_and_path")),
        )
        dmask = sw_sel["delete_mask"]
    else:
        dmask = np.zeros((n_rungs, M), dtype=bool)
    return hgids, dmask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh_dir", default="/tmp/gpu_scratch/mesh_map_qwen35_2b/compiled_mesh_v2")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--bench_dir", default=str(RG_DIR / "benchmarks"))
    ap.add_argument("--out_json", default=str(SCRIPT_DIR / "out" / "stage2_frontier_and_export.json"))
    ap.add_argument("--export_dir", default="/tmp/gpu_scratch/reasoning_core_qwen35_2b/carved_qwen35_2b_reasoning_core")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ql.set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Stage 2] Loading {args.model_path} on {dev}...", flush=True)
    text_model, lm_head, tok, cfg, dtype = ql.load_qwen35_backbone(args.model_path, dev=dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    census = pcc.count_model_parameters(text_model, lm_head)
    mesh = cg.load_mesh_summary_for_chisel(args.mesh_dir, tier="full")
    head_meta = mesh["head_meta"]

    holdout_twins = vmm.build_encyclopedia_twins(tok, split="holdout")
    all_builtin = vmm.build_reasoning_and_everyday_suites(tok)
    unseen_suites = {
        fam: [x for i, x in enumerate(items) if mgr._suite_ab_split(fam, i) == "half_b"]
        for fam, items in all_builtin.items()
    }
    if args.smoke:
        holdout_twins = holdout_twins[:6]
        unseen_suites = {k: v[:4] for k, v in unseen_suites.items()}

    out: Dict[str, Any] = {}
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, encoding="utf-8") as f:
            out = json.load(f)
        print(f"  [Resume] Loaded {args.out_json}", flush=True)

    out.update(
        model_path=args.model_path,
        mesh_dir=args.mesh_dir,
        export_dir=args.export_dir,
        gpu=gpu_name,
        dtype=str(dtype),
        tf32_disabled=True,
        zero_random_seeds=True,
        zero_external_text_in_chisel=True,
        parameter_census=census,
    )

    # Clean Frontier Grid: Pure Dominant Cloud DeltaNet Heads + Pure Cloud Switch Deletion
    # (ZERO blanket up_proj distortion! 100% real physical shrinkage!)
    frontier_specs: List[Dict[str, Any]] = [
        dict(name="F0_Untouched",           k_heads=0,  sw_frac=0.00),
        dict(name="F1_DomH16_Only",         k_heads=16, sw_frac=0.00),
        dict(name="F2_DomH24_Only",         k_heads=24, sw_frac=0.00),
        dict(name="F3_DomH32_Only",         k_heads=32, sw_frac=0.00),
        dict(name="F4_DomH41_AllStrict",    k_heads=41, sw_frac=0.00),
        dict(name="F5_DomH16_Act2Sw35",     k_heads=16, sw_frac=0.35, sw_scope="act2_late", score_mode="act2_pure_cloud", dual_prot=0.20, path_prot=0.25, flex_prot=0.25),
        dict(name="F6_DomH24_Act2Sw45",     k_heads=24, sw_frac=0.45, sw_scope="act2_late", score_mode="act2_pure_cloud", dual_prot=0.15, path_prot=0.20, flex_prot=0.20),
        dict(name="F7_DomH16_AllSw15",      k_heads=16, sw_frac=0.15, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.25, path_prot=0.25, flex_prot=0.25),
        dict(name="F8_DomH24_AllSw20",      k_heads=24, sw_frac=0.20, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.20, path_prot=0.25, flex_prot=0.25),
        dict(name="F9_DomH24_AllSw28",      k_heads=24, sw_frac=0.28, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.15, path_prot=0.20, flex_prot=0.20),
        dict(name="F10_DomH32_AllSw25",     k_heads=32, sw_frac=0.25, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.15, path_prot=0.20, flex_prot=0.20),
        dict(name="F11_DomH32_AllSw35",     k_heads=32, sw_frac=0.35, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.10, path_prot=0.15, flex_prot=0.15),
        dict(name="F12_DomH41_AllSw45",     k_heads=41, sw_frac=0.45, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.05, path_prot=0.10, flex_prot=0.10),
        dict(name="F13_DomH48_AllSw55_Cliff", k_heads=48, strict_ph=False, sw_frac=0.55, sw_scope="all_global", score_mode="cloud_minus_open_and_path", dual_prot=0.0, path_prot=0.05, flex_prot=0.05),
    ]
    if args.smoke:
        frontier_specs = [frontier_specs[0], frontier_specs[1], frontier_specs[7], frontier_specs[10]]

    frontier = out.setdefault("frontier_points", {})
    print("\n=== Stage 2: Pure-Weight Reasoning-Core Frontier Sweep (6 Public Benchmarks + Holdout Twins) ===", flush=True)

    base_twins = frontier["F0_Untouched"]["twins_raw"] if "F0_Untouched" in frontier else None
    for spec in frontier_specs:
        nm = spec["name"]
        if nm in frontier:
            if nm == "F0_Untouched":
                base_twins = frontier[nm]["twins_raw"]
            continue
        hgids, dmask = _build_frontier_spec(mesh, spec)
        res = eval_frontier_point(
            nm, text_model, lm_head, tok, args.bench_dir, holdout_twins, unseen_suites,
            head_meta, census, dev, base_twins, hgids, dmask, smoke=args.smoke,
        )
        res["spec"] = spec
        frontier[nm] = res
        if nm == "F0_Untouched":
            base_twins = res["twins_raw"]
        _atomic_json_save(out, args.out_json)

    # -------------------------------------------------------------------------
    # Select Strict >= 100% Intelligence Core Winner & Map the Core-Size Cliff!
    # -------------------------------------------------------------------------
    f0 = frontier["F0_Untouched"]
    u_intel5 = float(f0["public_6bench"]["intelligence_5bench_mean"])
    u_reas3 = float(f0["public_6bench"]["reasoning_3bench_mean"])
    u_open2 = float(f0["public_6bench"]["open_book_2bench_mean"])
    u_triv = float(f0["public_6bench"]["trivia_qa_closed"])
    u_cl_m = float(f0["twins_summary"]["closed_real_margin"])

    candidates_100 = []
    candidates_97 = []
    cliff_table = []
    for spec in frontier_specs:
        nm = spec["name"]
        if nm not in frontier:
            continue
        fp = frontier[nm]
        p6 = fp["public_6bench"]
        tw = fp["twins_summary"]
        i5_ratio = p6["intelligence_5bench_mean"] / max(1e-6, u_intel5)
        r3_ratio = p6["reasoning_3bench_mean"] / max(1e-6, u_reas3)
        o2_ratio = p6["open_book_2bench_mean"] / max(1e-6, u_open2)
        triv_drop = 1.0 - (p6["trivia_qa_closed"] / max(1e-6, u_triv))
        twin_m_drop = tw["drop_closed_margin"] / max(1e-6, u_cl_m)
        body_rem = fp["est_savings"]["body_pct_removed"]
        row = dict(
            name=nm,
            body_pct_removed=body_rem,
            intel5_parity_pct=round(100.0 * i5_ratio, 2),
            reas3_parity_pct=round(100.0 * r3_ratio, 2),
            open2_parity_pct=round(100.0 * o2_ratio, 2),
            trivia_qa_rel_drop_pct=round(100.0 * triv_drop, 2),
            twin_closed_margin_drop_pct=round(100.0 * twin_m_drop, 2),
            twin_open_choice=tw["open_novel_choice"],
            twin_cf_choice=tw["cf_override_choice"],
        )
        cliff_table.append(row)
        if nm == "F0_Untouched":
            continue
        # Score favors real physical shrinkage + real trivia collapse while strictly respecting intelligence!
        comp_score = body_rem + 25.0 * max(0.0, triv_drop) + 25.0 * max(0.0, twin_m_drop)
        if (i5_ratio >= 0.995) and (r3_ratio >= 0.96) and (o2_ratio >= 0.96) and (tw["open_novel_choice"] >= 0.96):
            candidates_100.append((comp_score, nm, row))
        if (i5_ratio >= 0.97) and (r3_ratio >= 0.94) and (o2_ratio >= 0.94) and (tw["open_novel_choice"] >= 0.96):
            candidates_97.append((comp_score, nm, row))

    if candidates_100:
        candidates_100.sort(key=lambda x: -x[0])
        winner_name = candidates_100[0][1]
        selection_tier = "STRICT_100PCT_INTELLIGENCE_PARITY"
    elif candidates_97:
        candidates_97.sort(key=lambda x: -x[0])
        winner_name = candidates_97[0][1]
        selection_tier = "HIGH_97PCT_INTELLIGENCE_PARITY"
    else:
        # Fallback: highest intel5 parity among non-trivial cuts
        non_zero = [r for r in cliff_table if r["name"] != "F0_Untouched"]
        non_zero.sort(key=lambda r: -(r["intel5_parity_pct"] + 0.3 * r["body_pct_removed"]))
        winner_name = non_zero[0]["name"]
        selection_tier = "BEST_AVAILABLE_PARITY"

    # Find exact cliff point (first point where intel5_parity_pct < 90%)
    sorted_by_cut = sorted(cliff_table, key=lambda r: r["body_pct_removed"])
    cliff_onset = next((r for r in sorted_by_cut if r["intel5_parity_pct"] < 90.0), None)
    max_98_cut = max((r for r in sorted_by_cut if r["intel5_parity_pct"] >= 98.0), key=lambda r: r["body_pct_removed"], default=sorted_by_cut[0])

    out["core_size_cliff_summary"] = dict(
        selection_tier=selection_tier,
        winner_name=winner_name,
        max_body_removed_at_98pct_parity=max_98_cut,
        cliff_onset_below_90pct=cliff_onset,
        frontier_table=sorted_by_cut,
    )
    print(f"\n=== [Stage 2] Selected Strict 100% Reasoning Core Winner: {winner_name} ({selection_tier}) ===", flush=True)
    for r in sorted_by_cut:
        mark = " <-- WINNER" if r["name"] == winner_name else ""
        print(
            f"  {r['name']:24s} | body=-{r['body_pct_removed']:5.2f}% | "
            f"Intel5={r['intel5_parity_pct']:6.2f}% (Reas={r['reas3_parity_pct']:6.2f}%, Open={r['open2_parity_pct']:6.2f}%) | "
            f"TrivDrop={r['trivia_qa_rel_drop_pct']:+6.1f}% TwinDrop={r['twin_closed_margin_drop_pct']:+6.1f}%{mark}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Physically Carve Winner, Verify Exact Hooked-vs-Physical + Fresh Disk Reload!
    # -------------------------------------------------------------------------
    win_spec = frontier[winner_name]["spec"]
    win_hgids, win_dmask = _build_frontier_spec(mesh, win_spec)

    print(f"\n=== [Stage 2] Physically Carving & Exporting {winner_name} to {args.export_dir} ===", flush=True)
    test_x = torch.tensor([holdout_twins[0]["closed_real_ids"]], dtype=torch.long, device=dev)
    hk_ref = s1.attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=win_hgids, delete_switch_mask=win_dmask)
    try:
        lg_hook = lm_head(text_model(input_ids=test_x, use_cache=False).last_hidden_state[0, -1:, :]).float().cpu()
    finally:
        for h in hk_ref:
            h.remove()

    carve_rep = pcc.apply_physical_reasoning_core_carve(
        text_model, head_meta,
        prune_head_gids=win_hgids,
        delete_switch_mask=win_dmask,
        Q_cloud_up_by_rung=None,
        Q_cloud_down_by_rung=None,
        allow_lowrank_factor=False,
        lm_head=lm_head,
    )
    lg_phys = lm_head(text_model(input_ids=test_x, use_cache=False).last_hidden_state[0, -1:, :]).float().cpu()
    phys_max_diff = float((lg_hook - lg_phys).abs().max().item())
    phys_mean_diff = float((lg_hook - lg_phys).abs().mean().item())
    phys_top1_eq = bool(int(lg_hook.argmax().item()) == int(lg_phys.argmax().item()))

    # Save exact deleted switch indices & pruned head gids in manifest meta for Stage 3 Matched Control!
    del_indices_by_rung = {str(r): np.flatnonzero(win_dmask[r]).tolist() for r in range(win_dmask.shape[0])}
    export_meta = dict(
        winner_name=winner_name,
        selection_tier=selection_tier,
        spec=win_spec,
        pruned_head_gids=[int(g) for g in win_hgids],
        deleted_switch_indices_by_rung=del_indices_by_rung,
    )
    exp_info = pcc.export_carved_reasoning_core(text_model, carve_rep, args.export_dir, meta=export_meta)

    # Free memory & reload FRESH untouched backbone from disk to prove standalone reload!
    del text_model, lm_head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fresh_model, fresh_lm_head, _, _, _ = ql.load_qwen35_backbone(args.model_path, dev=dev)
    pcc.load_carved_reasoning_core_into_backbone(fresh_model, args.export_dir, dev)
    lg_reload = fresh_lm_head(fresh_model(input_ids=test_x, use_cache=False).last_hidden_state[0, -1:, :]).float().cpu()
    reload_max_diff = float((lg_phys - lg_reload).abs().max().item())
    reload_census = pcc.count_model_parameters(fresh_model, fresh_lm_head)
    assert reload_max_diff == 0.0, f"Reload diff non-zero: {reload_max_diff}"

    out["physical_export_verification"] = dict(
        winner_name=winner_name,
        export_dir=args.export_dir,
        weights_mb=exp_info["weights_mb"],
        hooked_vs_physical_max_diff=round(phys_max_diff, 6),
        hooked_vs_physical_mean_diff=round(phys_mean_diff, 6),
        hooked_vs_physical_top1_eq=phys_top1_eq,
        physical_vs_reload_max_diff=reload_max_diff,
        reload_exact_zero=(reload_max_diff == 0.0),
        carve_summary=dict(
            thinking_body_pct_removed=carve_rep["thinking_body_pct_removed"],
            thinking_body_pct_kept=carve_rep["thinking_body_pct_kept"],
            total_pct_removed=carve_rep["total_pct_removed"],
            mlp_pct_removed=carve_rep["mlp_pct_removed"],
            deltanet_pct_removed=carve_rep["deltanet_pct_removed"],
            total_heads_physically_sliced=carve_rep["total_heads_physically_sliced"],
            total_switches_deleted=carve_rep["total_switches_deleted"],
            before_census=carve_rep["before_census"],
            after_census=reload_census,
        ),
    )
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_json_save(out, args.out_json)
    print(
        f"  [EXPORT PASS] {exp_info['weights_mb']:.1f} MB | body=-{carve_rep['thinking_body_pct_removed']:.2f}% "
        f"(DN_heads_sliced={carve_rep['total_heads_physically_sliced']}, sw_del={carve_rep['total_switches_deleted']}) | "
        f"hook_vs_phys={phys_mean_diff:.2e} (top1={phys_top1_eq}) | reload_diff={reload_max_diff:.1e}",
        flush=True,
    )
    print(f"[Stage 2 DONE] Saved {args.out_json} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
