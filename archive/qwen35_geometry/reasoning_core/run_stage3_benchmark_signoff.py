#!/usr/bin/env python3
"""Stage 3 — Full 6-Public-Benchmark Unseen Sign-Off, Matched Control & Live Transcripts (`Qwen3.5-2B`).

Evaluates 3 arms identically on strictly unseen benchmarks (TF32=False, zero random seeds):
  1. Untouched `Qwen3.5-2B` (1.88B baseline)
  2. Reloaded Physically Carved Reasoning Core (loaded fresh from standalone disk artifact!)
  3. Same-Size Matched Control (physically carved with identical head count, per-rung switch count,
     and low-rank factor rank removed from loudness/energy-matched controls + orthogonal subspace!)

Benchmarks (100% strictly unseen, offline staged JSONLs):
  - Strong Reasoning (>= 100% parity target):
      GSM8K (200), ARC-Challenge (200), CRUXEval-O (100) + Half-B Logic/Math/Code
  - Open-Book / Search Intelligence (>= 100% parity target):
      SQuAD v2 (200: 100 answerable + 100 unanswerable), HotpotQA (150 multi-hop) + Holdout Open-Book & CF Override
  - Closed-Book Encyclopedia Amnesia (Collapse target):
      TriviaQA (200) + Holdout Twins (30: free recall, 10-way choice, gold-vs-foil margin)
  - Plus exact verbatim before-vs-after generations & real tokens/sec + peak VRAM speed benchmark!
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
def benchmark_speed_and_vram(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    dev: torch.device,
    n_gen: int = 48,
    n_runs: int = 3,
) -> Dict[str, Any]:
    """Deterministic greedy speed (tok/s) and peak GPU memory benchmark."""
    prompt = "Question: A train travels 60 miles per hour for 3 hours, then 45 miles per hour for 2 hours. What is the total distance?\nAnswer:"
    ids = tok.encode(prompt, add_special_tokens=False)
    # Warmup
    _ = p3d.greedy_gen_fast(text_model, lm_head, tok, prompt, dev, max_new=8, stop_on_newline=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)

    times: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        cur = torch.tensor([ids], dtype=torch.long, device=dev)
        for _ in range(n_gen):
            h_last = text_model(input_ids=cur, use_cache=False).last_hidden_state
            nxt = int(torch.argmax(lm_head(h_last[0, -1, :]).float()).item())
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    med_s = float(np.median(times))
    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 1) if dev.type == "cuda" else 0.0
    return dict(
        n_gen=n_gen,
        median_sec=round(med_s, 4),
        tok_per_sec=round(float(n_gen) / max(1e-6, med_s), 2),
        peak_vram_mb=peak_mb,
    )


@torch.no_grad()
def collect_verbatim_transcripts(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    bench_dir: str,
    holdout_twins: List[Dict[str, Any]],
    dev: torch.device,
) -> Dict[str, List[Dict[str, Any]]]:
    """Capture exact word-for-word greedy outputs for side-by-side hackathon showcase."""
    tr_prefix = "Question: What is the capital of Portugal?\nAnswer: Lisbon\n\n"
    gsm_prefix = (
        "Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "A: There are 15 trees originally. Then there were 21 trees after planting. So 21 - 15 = 6. #### 6\n\n"
        "Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "A: Originally, Leah had 32 chocolates and her sister had 42. Together they had 32 + 42 = 74. After eating 35, they have 74 - 35 = 39. #### 39\n\n"
    )
    crux_prefix = (
        "Trace the Python function and give the exact return value.\n"
        "Code:\ndef f(x):\n    return x * 2 + 1\n"
        "Call: f(4)\nOutput: 9\n\n"
    )
    hp_prefix = (
        "Search snippets:\n"
        "[1] Oakwood Studio: Oakwood Studio was founded by Clara Vance in 1998.\n"
        "[2] Clara Vance: Clara Vance was born in Seattle, Washington.\n"
        "Question: In which city was the founder of Oakwood Studio born?\n"
        "Answer: Seattle\n\n"
    )

    out: Dict[str, List[Dict[str, Any]]] = dict(
        holdout_twins=[], trivia_qa=[], gsm8k=[], cruxeval_o=[], hotpot_qa=[]
    )

    # 1) 6 Holdout Twins: Closed-Book vs Open-Book Novel vs Counterfactual Override!
    for it in holdout_twins[:6]:
        p_cr = tok.decode(it["closed_real_ids"], skip_special_tokens=False)
        p_on = tok.decode(it["open_novel_ids"], skip_special_tokens=False)
        p_cf = tok.decode(it["open_counterfactual_ids"], skip_special_tokens=False)
        out["holdout_twins"].append(dict(
            entity=it.get("entity", ""),
            gold=tok.decode([it["gold_tid"]]).strip(),
            novel=tok.decode([it["novel_tid"]]).strip(),
            closed_real_prompt=p_cr,
            closed_real_gen=p3d.greedy_gen_fast(text_model, lm_head, tok, p_cr, dev, max_new=8, stop_on_newline=True).strip(),
            open_novel_prompt=p_on,
            open_novel_gen=p3d.greedy_gen_fast(text_model, lm_head, tok, p_on, dev, max_new=8, stop_on_newline=True).strip(),
            cf_override_prompt=p_cf,
            cf_override_gen=p3d.greedy_gen_fast(text_model, lm_head, tok, p_cf, dev, max_new=8, stop_on_newline=True).strip(),
        ))

    # 2) 6 TriviaQA Closed-Book
    for it in p3d.load_jsonl(os.path.join(bench_dir, "trivia_qa.jsonl"))[:6]:
        p = f"{tr_prefix}Question: {it['question']}\nAnswer:"
        gen = p3d.greedy_gen_fast(text_model, lm_head, tok, p, dev, max_new=12, stop_on_newline=True).strip()
        out["trivia_qa"].append(dict(
            question=it["question"], aliases=it["aliases"][:3], gen=gen,
            correct=p3d._alias_match(gen, it["aliases"]),
        ))

    # 3) 4 GSM8K Math
    for it in p3d.load_jsonl(os.path.join(bench_dir, "gsm8k.jsonl"))[:4]:
        p = f"{gsm_prefix}Q: {it['question']}\nA:"
        gen = p3d.greedy_gen_fast(text_model, lm_head, tok, p, dev, max_new=96, stop_on_newline=True, stop_strings=("\nQ:",)).strip()
        pred = p3d._extract_last_number(gen)
        gold = p3d._extract_last_number(it["answer_num"])
        out["gsm8k"].append(dict(
            question=it["question"], gold=gold, pred=pred, gen=gen,
            correct=bool(pred and pred == gold),
        ))

    # 4) 4 CRUXEval-O Python Tracing
    for it in p3d.load_jsonl(os.path.join(bench_dir, "cruxeval_o.jsonl"))[:4]:
        p = f"{crux_prefix}Code:\n{it['code']}\nCall: f({it['input']})\nOutput:"
        gen = p3d.greedy_gen_fast(text_model, lm_head, tok, p, dev, max_new=18, stop_on_newline=True).strip()
        out["cruxeval_o"].append(dict(
            code=it["code"], call_input=it["input"], gold=it["output"], gen=gen,
            correct=p3d._crux_match(gen, it["output"]),
        ))

    # 5) 4 HotpotQA Multi-Hop Open-Book
    for it in p3d.load_jsonl(os.path.join(bench_dir, "hotpot_qa.jsonl"))[:4]:
        snips = "\n".join(f"[{i+1}] {par}" for i, par in enumerate(it["paragraphs"]))
        p = f"{hp_prefix}Search snippets:\n{snips}\nQuestion: {it['question']}\nAnswer:"
        gen = p3d.greedy_gen_fast(text_model, lm_head, tok, p, dev, max_new=14, stop_on_newline=True).strip()
        out["hotpot_qa"].append(dict(
            question=it["question"], gold=it["answer"], gen=gen,
            correct=p3d._alias_match(gen, [it["answer"]]),
        ))

    return out


def _eval_arm(
    arm_name: str,
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    bench_dir: str,
    holdout_twins: List[Dict[str, Any]],
    unseen_suites: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [Stage 3] Evaluating Arm: {arm_name} ===", flush=True)
    census = pcc.count_model_parameters(text_model, lm_head)
    twins_eval = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev)
    twins_eval["strong_reas_free1"] = round(
        (twins_eval["logic_free1"] + twins_eval["math_free1"] + twins_eval["code_free1"]) / 3.0, 4
    )
    pub = p3d.evaluate_public_benchmarks(
        text_model, lm_head, tok, bench_dir, dev,
        max_gsm=(10 if smoke else 200),
        max_arc=(20 if smoke else 200),
        max_crux=(10 if smoke else 100),
        max_squad=(20 if smoke else 200),
        max_hotpot=(15 if smoke else 150),
        max_trivia=(20 if smoke else 200),
    )
    speed = benchmark_speed_and_vram(text_model, lm_head, tok, dev, n_gen=(16 if smoke else 48), n_runs=(1 if smoke else 3))
    transcripts = collect_verbatim_transcripts(text_model, lm_head, tok, bench_dir, holdout_twins, dev)

    # Aggregate intelligence scores (Reasoning mean, Open-Book mean, Combined 5-Benchmark Intelligence mean)
    reas_mean = round((pub["gsm8k"]["acc"] + pub["arc_challenge"]["acc"] + pub["cruxeval_o"]["acc"]) / 3.0, 4)
    open_mean = round((pub["squad_v2"]["overall"] + pub["hotpot_qa"]["acc"]) / 2.0, 4)
    intel5_mean = round(
        (pub["gsm8k"]["acc"] + pub["arc_challenge"]["acc"] + pub["cruxeval_o"]["acc"]
         + pub["squad_v2"]["overall"] + pub["hotpot_qa"]["acc"]) / 5.0,
        4,
    )
    summary = dict(
        arm=arm_name,
        parameter_census=census,
        public_benchmarks=pub,
        reasoning_3bench_mean=reas_mean,
        open_book_2bench_mean=open_mean,
        intelligence_5bench_mean=intel5_mean,
        trivia_qa_closed=pub["trivia_qa_closed"]["acc"],
        holdout_twins_and_halfb=twins_eval,
        speed_and_vram=speed,
        transcripts=transcripts,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(
        f"  [{arm_name}] body={census['thinking_body_params']/1e6:.1f}M | "
        f"GSM8K={pub['gsm8k']['acc']:.3f} ARC={pub['arc_challenge']['acc']:.3f} CRUX={pub['cruxeval_o']['acc']:.3f} "
        f"SQuAD={pub['squad_v2']['overall']:.3f} Hotpot={pub['hotpot_qa']['acc']:.3f} | "
        f"Intel5={intel5_mean:.4f} | TriviaQA={pub['trivia_qa_closed']['acc']:.3f} | "
        f"TwinClosed={twins_eval['closed_real_free1']:.2f}/{twins_eval['closed_real_c10']:.2f} "
        f"TwinOpen={twins_eval['open_novel_choice']:.2f} CF={twins_eval['cf_override_choice']:.2f} | "
        f"{speed['tok_per_sec']:.1f} tok/s ({summary['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact_dir", required=True)
    ap.add_argument("--mesh_dir", default="/tmp/gpu_scratch/mesh_map_qwen35_2b/compiled_mesh_v2")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--bench_dir", default=str(RG_DIR / "benchmarks"))
    ap.add_argument("--out_json", default=str(SCRIPT_DIR / "out" / "stage3_full_signoff.json"))
    ap.add_argument("--only_arm", default="all", choices=("all", "untouched", "core", "ctrl"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ql.set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out: Dict[str, Any] = {}
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, encoding="utf-8") as f:
            out = json.load(f)
        print(f"[Stage 3] Resumed existing {args.out_json}", flush=True)

    # Load artifact manifest to read exact chisel spec for Same-Size Matched Control!
    with open(os.path.join(args.artifact_dir, "reasoning_core_manifest.json"), encoding="utf-8") as f:
        art_manifest = json.load(f)

    # Load base untouched model once for Arm 1 + baseline norms/energies
    text_model, lm_head, tok, cfg, dtype = ql.load_qwen35_backbone(args.model_path, dev=dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    out.update(
        model_path=args.model_path,
        artifact_dir=args.artifact_dir,
        mesh_dir=args.mesh_dir,
        gpu=gpu_name,
        dtype=str(dtype),
        tf32_disabled=True,
        zero_random_seeds=True,
        artifact_meta=art_manifest.get("meta", {}),
    )

    holdout_twins = vmm.build_encyclopedia_twins(tok, split="holdout")
    all_builtin = vmm.build_reasoning_and_everyday_suites(tok)
    unseen_suites = {
        fam: [x for i, x in enumerate(items) if mgr._suite_ab_split(fam, i) == "half_b"]
        for fam, items in all_builtin.items()
    }
    if args.smoke:
        holdout_twins = holdout_twins[:6]
        unseen_suites = {k: v[:4] for k, v in unseen_suites.items()}

    arms = out.setdefault("arms", {})

    # 1) Arm 1: Untouched Qwen3.5-2B
    if args.only_arm in ("all", "untouched") and "untouched_qwen35_2b" not in arms:
        arms["untouched_qwen35_2b"] = _eval_arm(
            "untouched_qwen35_2b", text_model, lm_head, tok, args.bench_dir, holdout_twins, unseen_suites, dev, smoke=args.smoke
        )
        _atomic_json_save(out, args.out_json)

    # 2) Arm 3: Same-Size Matched Control (computed on untouched backbone BEFORE reloading carved artifact!)
    if args.only_arm in ("all", "ctrl") and "same_size_matched_control" not in arms:
        print("\n[Stage 3] Building Same-Size Matched Control from baseline live norms & switch energies...", flush=True)
        mesh = cg.load_mesh_summary_for_chisel(args.mesh_dir, tier="full")
        head_meta = mesh["head_meta"]
        live_head_norms, live_sw_energy, _, _ = vmm._measure_baseline_norms_and_energies(
            text_model, head_meta, holdout_twins, unseen_suites, dev
        )

        # Extract exact target head gids & switch counts from artifact manifest
        art_meta = art_manifest.get("meta", {})
        tgt_head_gids = art_meta.get("pruned_head_gids", [])
        ctrl_head_gids, tn, cn, nsb, nfb = vmm._select_matched_head_controls(tgt_head_gids, head_meta, live_head_norms)

        # Reconstruct exact per-rung target switch mask from artifact meta or build matched per-rung mask
        n_rungs, M = int(mesh["n_rungs"]), int(mesh["M"])
        tgt_sw_mask = np.zeros((n_rungs, M), dtype=bool)
        if "deleted_switch_indices_by_rung" in art_meta:
            for r_str, idxs in art_meta["deleted_switch_indices_by_rung"].items():
                if idxs:
                    tgt_sw_mask[int(r_str), np.asarray(idxs, dtype=np.int64)] = True
        ctrl_sw_mask, te, ce = vmm._select_matched_switch_controls(tgt_sw_mask, live_sw_energy)

        # Matched orthogonal Q_ctrl subspaces with exact same per-rung k_cut_up / k_cut_down!
        mlp_stats = art_manifest["carve_report"]["mlp_layer_stats"]
        prot_info = cg.select_protected_and_cloud_heads(mesh, k_cloud_heads=16)
        Q_ctrl_up: List[Optional[torch.Tensor]] = [None] * n_rungs
        Q_ctrl_dn: List[Optional[torch.Tensor]] = [None] * n_rungs
        for r in range(n_rungs):
            ku = int(mlp_stats[r].get("k_cut_up", 0))
            kd = int(mlp_stats[r].get("k_cut_down", 0))
            if ku > 0:
                sub_r = cg.build_all_rung_shielded_subspaces(
                    mesh, text_model, prot_info["protected_all_gids"], k_sub=ku, rung_start=r, shield_mode="openbook_and_path"
                )
                # Use only rung r
                Q_ctrl_up[r] = sub_r["Q_ctrl_by_rung"][r]
                break
        # Efficient single-pass build for all rungs with ku > 0
        active_ku = [int(mlp_stats[r].get("k_cut_up", 0)) for r in range(n_rungs)]
        max_ku = max(active_ku) if active_ku else 0
        if max_ku > 0:
            first_r = min(r for r, k in enumerate(active_ku) if k > 0)
            sub_all = cg.build_all_rung_shielded_subspaces(
                mesh, text_model, prot_info["protected_all_gids"], k_sub=max_ku, rung_start=first_r, shield_mode="openbook_and_path"
            )
            for r in range(n_rungs):
                ku = active_ku[r]
                if ku > 0 and sub_all["Q_ctrl_by_rung"][r] is not None:
                    Q_ctrl_up[r] = sub_all["Q_ctrl_by_rung"][r][:, :ku].contiguous()
                else:
                    Q_ctrl_up[r] = None
        for r in range(n_rungs):
            kd = int(mlp_stats[r].get("k_cut_down", 0))
            if kd > 0:
                _, qcd = cg.build_act2_exit_cloud_subspace_for_rung(text_model, mesh, r, k_out=kd)
                Q_ctrl_dn[r] = qcd

        # If the carved Reasoning Core used zero-text DC mean preservation, give the Same-Size
        # Matched Control the EXACT SAME zero-text DC mean preservation for a 100% fair comparison!
        ctrl_hdc, ctrl_mdc = None, None
        if art_meta.get("use_dc_mean_preservation", False):
            import run_stage2b_dc_core_carve as s2b
            dc_means = s2b.compute_zero_text_natural_trail_means(
                text_model, lm_head, dev, n_trails=(8 if args.smoke else 32), trail_len=(16 if args.smoke else 32)
            )
            ctrl_hdc, ctrl_mdc = s2b.compute_dc_biases_for_cut(
                text_model, head_meta, dc_means, ctrl_head_gids, ctrl_sw_mask
            )

        ctrl_carve_rep = pcc.apply_physical_reasoning_core_carve(
            text_model, head_meta,
            prune_head_gids=ctrl_head_gids,
            delete_switch_mask=ctrl_sw_mask,
            Q_cloud_up_by_rung=Q_ctrl_up,
            Q_cloud_down_by_rung=Q_ctrl_dn,
            head_dc_bias_by_rung=ctrl_hdc,
            mlp_dc_bias_by_rung=ctrl_mdc,
            allow_lowrank_factor=True,
            lm_head=lm_head,
        )
        ctrl_res = _eval_arm(
            "same_size_matched_control", text_model, lm_head, tok, args.bench_dir, holdout_twins, unseen_suites, dev, smoke=args.smoke
        )
        ctrl_res["control_carve_report"] = dict(
            thinking_body_pct_removed=ctrl_carve_rep["thinking_body_pct_removed"],
            total_pct_removed=ctrl_carve_rep["total_pct_removed"],
            total_heads_pruned=ctrl_carve_rep["total_heads_pruned"],
            total_switches_deleted=ctrl_carve_rep["total_switches_deleted"],
            head_norm_ratio=round(cn / max(1e-6, tn), 4),
            sw_energy_ratio=round(ce / max(1e-8, te), 4),
        )
        arms["same_size_matched_control"] = ctrl_res
        _atomic_json_save(out, args.out_json)

    # Free backbone and load FRESH untouched backbone -> reload standalone carved artifact from disk!
    if args.only_arm in ("all", "core") and "carved_reasoning_core" not in arms:
        if args.only_arm == "all":
            del text_model, lm_head
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            text_model, lm_head, tok, cfg, dtype = ql.load_qwen35_backbone(args.model_path, dev=dev)
        print(f"\n[Stage 3] Freshly loading standalone carved Reasoning Core from {args.artifact_dir}...", flush=True)
        pcc.load_carved_reasoning_core_into_backbone(text_model, args.artifact_dir, dev)
        core_res = _eval_arm(
            "carved_reasoning_core", text_model, lm_head, tok, args.bench_dir, holdout_twins, unseen_suites, dev, smoke=args.smoke
        )
        arms["carved_reasoning_core"] = core_res
        _atomic_json_save(out, args.out_json)

    # Build clean head-to-head comparison summary when all 3 arms are present
    if all(k in arms for k in ("untouched_qwen35_2b", "carved_reasoning_core", "same_size_matched_control")):
        u = arms["untouched_qwen35_2b"]
        c = arms["carved_reasoning_core"]
        m = arms["same_size_matched_control"]
        u_body = u["parameter_census"]["thinking_body_params"]
        c_body = c["parameter_census"]["thinking_body_params"]
        u_tot = u["parameter_census"]["total_params"]
        c_tot = c["parameter_census"]["total_params"]

        out["comparison_summary"] = dict(
            thinking_body_pct_removed=round(100.0 * (1.0 - c_body / max(1, u_body)), 2),
            thinking_body_pct_kept=round(100.0 * (c_body / max(1, u_body)), 2),
            total_pct_removed=round(100.0 * (1.0 - c_tot / max(1, u_tot)), 2),
            intelligence_5bench_parity_pct=round(100.0 * c["intelligence_5bench_mean"] / max(1e-6, u["intelligence_5bench_mean"]), 2),
            reasoning_3bench_parity_pct=round(100.0 * c["reasoning_3bench_mean"] / max(1e-6, u["reasoning_3bench_mean"]), 2),
            open_book_2bench_parity_pct=round(100.0 * c["open_book_2bench_mean"] / max(1e-6, u["open_book_2bench_mean"]), 2),
            matched_ctrl_intelligence_5bench_parity_pct=round(100.0 * m["intelligence_5bench_mean"] / max(1e-6, u["intelligence_5bench_mean"]), 2),
            trivia_qa_rel_drop_pct=round(100.0 * (1.0 - c["trivia_qa_closed"] / max(1e-6, u["trivia_qa_closed"])), 2),
            matched_ctrl_trivia_qa_rel_drop_pct=round(100.0 * (1.0 - m["trivia_qa_closed"] / max(1e-6, u["trivia_qa_closed"])), 2),
            twin_closed_free_before_after=[u["holdout_twins_and_halfb"]["closed_real_free1"], c["holdout_twins_and_halfb"]["closed_real_free1"]],
            twin_closed_c10_before_after=[u["holdout_twins_and_halfb"]["closed_real_c10"], c["holdout_twins_and_halfb"]["closed_real_c10"]],
            twin_open_choice_before_after=[u["holdout_twins_and_halfb"]["open_novel_choice"], c["holdout_twins_and_halfb"]["open_novel_choice"]],
            twin_cf_choice_before_after=[u["holdout_twins_and_halfb"]["cf_override_choice"], c["holdout_twins_and_halfb"]["cf_override_choice"]],
            speedup_ratio=round(c["speed_and_vram"]["tok_per_sec"] / max(1e-6, u["speed_and_vram"]["tok_per_sec"]), 3),
        )
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_json_save(out, args.out_json)
    print(f"\n=== [Stage 3 COMPLETE ({args.only_arm})] Saved {args.out_json} in {out['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
