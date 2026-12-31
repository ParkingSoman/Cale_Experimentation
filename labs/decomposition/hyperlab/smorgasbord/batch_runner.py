"""Resident multi-arm batch runner (`batch_runner.py`): loads 35B parent ONCE, runs many arms back-to-back."""
from __future__ import annotations

import argparse
import gc
import json
import signal
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from . import ACCORDION_PRESETS, SMORG_OUT
from .builder import build_accordion_model, restore_parent_mlps
from .eval_suites import JEV_CHOICES, get_specialist_eval_suite
from .jev_eval import evaluate_jev_task_mlx
from .run import _format_suite_score, _generate_rows_mlx, _grade_and_summarize_suite, _save_json, parse_recipe


def run_batch_specs(specs: List[Dict[str, Any]], *, max_wall_s: int = 285) -> List[Dict[str, Any]]:
    from ..hardware_profile import apply_metal_profile, maybe_clear_cache
    from ..hyper_daemon import load_hyper_engine

    t_start = time.monotonic()
    apply_metal_profile(verbose=True)
    e, parent, _ = load_hyper_engine(enable_mtp=True)

    summary_rows: List[Dict[str, Any]] = []
    for sp in specs:
        elapsed = time.monotonic() - t_start
        if elapsed > max_wall_s - 35:
            print(f"[BatchStop] Soft wall limit reached ({elapsed:.1f}s); deferring {sp['name']}", flush=True)
            break

        name = sp["name"]
        suites = sp["suites"]
        # Skip arm if all requested outputs already exist on disk!
        all_done = True
        for s in suites:
            if s in JEV_CHOICES:
                if not (SMORG_OUT / "jev" / f"{name}__{s}.json").exists():
                    all_done = False
            elif s == "super_arena":
                if not (SMORG_OUT / "arena" / f"{name}__super_arena.json").exists():
                    all_done = False
            elif s == "python_21":
                if not (SMORG_OUT / "evals" / f"{name}__python_21.json").exists():
                    all_done = False
            else:
                if not (SMORG_OUT / "grades" / f"{name}__{s}.json").exists():
                    all_done = False
        if all_done and not sp.get("force", False):
            print(f"[BatchSkip] {name} already complete for {suites}", flush=True)
            continue

        preset = ACCORDION_PRESETS[sp.get("preset", "6b")]
        total_keep = int(sp["total_keep"]) if sp.get("total_keep") is not None else preset.total_keep_ch
        floor = int(sp["floor"]) if sp.get("floor") is not None else preset.floor
        layer_mode = sp.get("layer_mode") or preset.layer_mode
        gs = int(sp["group_size"]) if sp.get("group_size") is not None else preset.group_size
        bits = int(sp["bits"]) if sp.get("bits") is not None else preset.bits
        fit_mode = sp.get("fit_mode", "base")
        law = sp.get("law", "pullback")
        recipe = sp.get("recipe", "base:1.0")
        alpha = float(sp.get("alpha", 5.0))
        rng_seed = sp.get("rng_seed", None)
        scale_comp = bool(sp.get("scale_comp", True))
        persist = bool(sp.get("persist", False))
        max_tokens = int(sp.get("max_tokens", 1024))
        donor_fit_bank = sp.get("donor_fit_bank", None)

        if total_keep == 0:
            scores_40 = np.zeros((40, 256, 512), dtype=np.float32)
        else:
            scores_40 = parse_recipe(recipe, law=law)

        donor_dir = (SMORG_OUT / "scores" / donor_fit_bank) if donor_fit_bank else None
        packed, budget = build_accordion_model(
            e,
            parent,
            name=name,
            scores_40=scores_40,
            total_keep_ch=total_keep,
            out_dir=SMORG_OUT,
            layer_mode=layer_mode,
            floor=floor,
            fit_mode=fit_mode,
            donor_acts_dir=donor_dir,
            down_refit_alpha=alpha,
            bits=bits,
            group_size=gs,
            rng_seed=rng_seed,
            scale_comp=scale_comp,
            persist_ckpt=persist,
            install_inplace=True,
            base_fit_cache_root=SMORG_OUT.parent / "trace_study_v1" / "fit_cache",
        )
        print(
            f"[BATCH-BUILT {name}] B={budget['total_B']} keep={budget['keep_pct']}% "
            f"del={budget['deleted_pct']}% fit={fit_mode} build_s={budget['build_s']}",
            flush=True,
        )

        arm_scores: Dict[str, Any] = {"name": name, "budget": budget, "results": {}}
        for s in suites:
            if s in JEV_CHOICES:
                res = evaluate_jev_task_mlx(e, s)
                res["build"] = budget
                _save_json(SMORG_OUT / "jev" / f"{name}__{s}.json", res)
                arm_scores["results"][s] = res["metrics"]
                print(
                    f"  [JEV {name}/{s}] acc={res['metrics']['accuracy']} cal_acc={res['metrics'].get('cal_accuracy')} "
                    f"auroc={res['metrics']['auroc']} brier={res['metrics']['brier']} p50={res['metrics'].get('single_p50_ms')}ms",
                    flush=True,
                )
            elif s == "super_arena":
                from ..hyper_arena import run_unified_eval_super_arena
                from ..trace_study.arena_tools import isolated_tools

                with isolated_tools():
                    res = run_unified_eval_super_arena(
                        e,
                        tag=f"smorg_{name}",
                        model_label=name,
                        enable_mtp_tail=True,
                        verbose=True,
                    )
                _save_json(SMORG_OUT / "arena" / f"{name}__super_arena.json", res)
                arm_scores["results"][s] = {"saved": True}
            elif s == "python_21":
                from ..trace_study.run import suite as ts_suite

                rows = [dict(id=r["id"], prompt=r["prompt"]) for r in ts_suite() if r["skill"] == "python"]
                _generate_rows_mlx(e, rows, SMORG_OUT / "evals" / f"{name}__python_21.json", batch=24, max_tokens=max_tokens)
                arm_scores["results"][s] = {"generated": len(rows)}
            else:
                rows = get_specialist_eval_suite(s)
                outs = _generate_rows_mlx(
                    e, rows, SMORG_OUT / "evals" / f"{name}__{s}.json", batch=24, max_tokens=max_tokens
                )
                summary = _grade_and_summarize_suite(s, outs)
                summary["build"] = budget
                _save_json(SMORG_OUT / "grades" / f"{name}__{s}.json", summary)
                arm_scores["results"][s] = {
                    k: summary[k] for k in ("passed", "raw_passed", "strict_passed", "total", "pct")
                }
                print(f"  [EVAL {name}/{s}] {_format_suite_score(summary)}", flush=True)

        restore_parent_mlps(e.model, parent)
        del packed
        gc.collect()
        maybe_clear_cache(force=True)
        summary_rows.append(arm_scores)

    return summary_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Resident Multi-Arm Batch Runner")
    p.add_argument("spec_file", help="Path to JSON file containing list of arm specs")
    p.add_argument("--timeout", type=int, default=295)
    args = p.parse_args()
    if args.timeout > 0:
        signal.alarm(int(args.timeout))
    specs = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
    run_batch_specs(specs, max_wall_s=max(60, int(args.timeout) - 10))


if __name__ == "__main__":
    main()
