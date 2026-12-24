#!/usr/bin/env python3
"""Stage 1: Push the Exact Winning 50% Formula (`nt_sp_union4`, Pure Deletion, PLE=ON) to `<3B` (`97%`).

Reuses the already-saved `channel_scores_nt_sp_uncond_coherent.npz` (self-play dye + 4-stream
consumer pullback/Schur geometry) and `tree_map_coherent.npz`:
  1. Builds `nt_sp_{union4,core,schur}_{75,85,90,94,97}.npz` (<5s CPU, leaves 25/35/50 untouched!).
  2. Runs the fast `diag8192` probe ladder (`75 -> 85 -> 90 -> 94 -> 97%`) under `delete_nt6` (`PLE=ON`).
  3. Runs 5-problem Smoke Test + Topia `G4` (`seed=73`, `cap=4096`) on `nt_sp_union4_97` (`2.93B` core + `PLE=ON`),
     plus `G6` (`seed=73`) and `G4` (`seed=74`) if `G4` (`s73`) passes 2/2!

Usage:
  python3 nt_sp_sub3b_ladder.py --masks-only
  python3 nt_sp_sub3b_ladder.py
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
IMP_OUT = FAST_OUT / "importance"
OUT_DIR = FAST_OUT / "sp_sub3b"
SCORES_NPZ = IMP_OUT / "channel_scores_nt_sp_uncond_coherent.npz"
MAP_NPZ = FAST_OUT / "tree_map/tree_map_coherent.npz"

ROUTED_TOTAL_B = 32.212254720
BACKBONE_248K_B = 2.850
BACKBONE_32K_B = 1.964


def param_summary(actual_drop: float) -> Dict[str, float]:
    kept_routed = ROUTED_TOTAL_B * (1.0 - actual_drop)
    return dict(
        kept_routed_B=round(kept_routed, 3),
        total_248k_B=round(kept_routed + BACKBONE_248K_B, 3),
        total_32k_B=round(kept_routed + BACKBONE_32K_B, 3),
    )


def ensure_nt_sp_extreme_masks(cuts=(0.75, 0.85, 0.90, 0.94, 0.97)) -> Dict[str, Any]:
    """Build `nt_sp_{schur,union4,core}_{75..97}.npz` from cached scores without overwriting 25/35/50."""
    from nt_importance import build_tree_rung_masks

    assert SCORES_NPZ.exists(), f"Missing cached nt_sp scores: {SCORES_NPZ}"
    assert MAP_NPZ.exists(), f"Missing tree_map: {MAP_NPZ}"

    # Preserve existing summary entries for 25/35/50 before calling build_tree_rung_masks
    summary_p = IMP_OUT / "masks_summary_nt_sp.json"
    prev_summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    with np.load(SCORES_NPZ) as z:
        scores = {k: z[k].copy() for k in z.files}

    new_summary = build_tree_rung_masks(scores, MAP_NPZ, cuts=tuple(cuts), prefix="nt_sp")

    merged = {}
    for fam in set(prev_summary.keys()) | set(new_summary.keys()):
        merged[fam] = {}
        merged[fam].update(prev_summary.get(fam, {}))
        merged[fam].update(new_summary.get(fam, {}))
    summary_p.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    return new_summary


def _load_task_metrics(dest: Path, task_id: int, seed: int = 73) -> Optional[List[Dict[str, Any]]]:
    p = dest / f"long/seed{seed}/G{task_id}.metrics.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for i, t in enumerate(d.get("turns", [])):
        out.append(
            dict(
                turn=i,
                artifact_pass=bool(t.get("artifact_pass")),
                tokens=int(t.get("tokens", 0)),
                decode_s=round(float(t.get("decode_s", 0.0)), 1),
                close=str(t.get("close", "")),
                tool_count=int(t.get("tool_count", 0)),
                invalid_calls=int(t.get("invalid_calls", 0)),
                parser_errors=int(t.get("parser_errors", 0)),
            )
        )
    return out


def run_stage1(
    *,
    family: str = "nt_sp_union4",
    probe_cuts: List[int] = [75, 85, 90, 94, 97],
    eval_cut: int = 97,
    max_smoke_tokens: int = 2048,
    g4_cap: int = 4096,
    skip_probe_ladder: bool = False,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, probe_fast, run_work_fast
    from nt_fold import build_delete_model
    from nt_instant_fold_m5 import run_small_smoke_test
    from tree_run import save, worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    print("\n=== [Stage 1.1] Building nt_sp extreme masks from cached channel_scores ===", flush=True)
    mask_summary = ensure_nt_sp_extreme_masks(cuts=tuple(c / 100.0 for c in probe_cuts))

    report: Dict[str, Any] = dict(
        stage="stage1_pure_delete",
        family=family,
        eval_cut=eval_cut,
        ple_mode="on",
        masks_created=mask_summary.get(family, {}),
        probe_ladder={},
    )

    with worker():
        ref = ensure_ref_probs()

        if not skip_probe_ladder:
            print(
                f"\n=== [Stage 1.2] Fast diag8192 Probe Ladder ({family} | Pure Deletion | PLE=ON) ===\n"
                f"{'Mask':<22} {'Cut%':>5} {'Tot32K':>7} {'KL':>8} {'NLL':>7} {'Hits':>7} {'ZeroE':>6} {'Build':>6}",
                flush=True,
            )
            print("-" * 76, flush=True)
            for pct in probe_cuts:
                name = f"{family}_{pct}"
                mp = IMP_OUT / f"{name}.npz"
                mask = np.load(mp)["drop"].astype(bool)
                zero_e = int(((~mask).sum(axis=-1) == 0).sum())
                ps = param_summary(float(mask.mean()))
                e, info = build_delete_model(mask, bits=6, tile=64)
                pr = probe_fast(e, ref)
                report["probe_ladder"][name] = dict(
                    actual_drop=round(float(mask.mean()), 5),
                    zeroed_experts=zero_e,
                    params=ps,
                    probe=pr,
                    build_s=info["build_s"],
                )
                print(
                    f"{name:<22} {mask.mean()*100:5.1f} {ps['total_32k_B']:6.2f}B "
                    f"{pr['kl']:8.5f} {pr['nll']:7.4f} {pr['hits']:3d}/{pr['total']:<3d} "
                    f"{zero_e:6d} {info['build_s']:5.1f}s",
                    flush=True,
                )
                if pct != eval_cut:
                    del e
                    gc.collect()
                    mx.clear_cache()
                else:
                    eval_engine = e
                    eval_info = info
                    eval_pr = pr
                    eval_ps = ps
                    eval_zero_e = zero_e
        else:
            name = f"{family}_{eval_cut}"
            mp = IMP_OUT / f"{name}.npz"
            mask = np.load(mp)["drop"].astype(bool)
            eval_zero_e = int(((~mask).sum(axis=-1) == 0).sum())
            eval_ps = param_summary(float(mask.mean()))
            eval_engine, eval_info = build_delete_model(mask, bits=6, tile=64)
            eval_pr = probe_fast(eval_engine, ref)

        eval_name = f"{family}_{eval_cut}"
        print(
            f"\n=== [Stage 1.3] Functional Gate: {eval_name}__delete_nt6 (PLE=ON | {eval_ps['total_32k_B']}B 32K) ===",
            flush=True,
        )
        sm = run_small_smoke_test(eval_engine, max_new_tokens=max_smoke_tokens)
        sm_compact = {k: v for k, v in sm.items() if k != "rows"}
        sm_compact["rows"] = [
            {k: v for k, v in r.items() if k not in ("full_think", "full_answer")}
            for r in sm["rows"]
        ]
        print(
            f"  [Smoke {eval_name}] passed={sm['n_passed']}/5 clean_eos={sm['n_clean_eos']}/5 "
            f"garbled={sm['n_garbled']}/5 triv_leak={sm['n_triv_leak']} wall={sm['wall_s']}s",
            flush=True,
        )

        dest = OUT_DIR / f"topia_{eval_name}__delete_nt6__s73"
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [Stage 1.4] Topia G4 (seed=73, cap={g4_cap}) ===", flush=True)
        t_g4 = time.monotonic()
        run_work_fast(eval_engine, dest, tasks=[4], seed=73, cap=g4_cap)
        g4_s = round(time.monotonic() - t_g4, 1)
        g4_res = _load_task_metrics(dest, 4, seed=73)
        g4_pass = bool(g4_res and len(g4_res) >= 2 and all(t["artifact_pass"] for t in g4_res))
        print(f"  [G4 s73 {eval_name}] {g4_s:.1f}s -> {g4_res}", flush=True)

        g6_res = None
        g6_s = 0.0
        g4_s74_res = None
        if g4_pass:
            print(f"\n=== [Stage 1.5] G4 PASSED 2/2! Running Topia G6 (s73) + G4 (s74) ===", flush=True)
            t_g6 = time.monotonic()
            run_work_fast(eval_engine, dest, tasks=[6], seed=73, cap=g4_cap)
            g6_s = round(time.monotonic() - t_g6, 1)
            g6_res = _load_task_metrics(dest, 6, seed=73)
            print(f"  [G6 s73 {eval_name}] {g6_s:.1f}s -> {g6_res}", flush=True)

            dest74 = OUT_DIR / f"topia_{eval_name}__delete_nt6__s74"
            dest74.mkdir(parents=True, exist_ok=True)
            run_work_fast(eval_engine, dest74, tasks=[4], seed=74, cap=g4_cap)
            g4_s74_res = _load_task_metrics(dest74, 4, seed=74)
            print(f"  [G4 s74 {eval_name}] -> {g4_s74_res}", flush=True)

        del eval_engine
        gc.collect()
        mx.clear_cache()

    report["eval"] = dict(
        name=eval_name,
        params=eval_ps,
        zeroed_experts=eval_zero_e,
        build=eval_info,
        probe=eval_pr,
        smoke=sm_compact,
        G4_s73=g4_res,
        G4_s73_s=g4_s,
        G4_s73_pass=g4_pass,
        G6_s73=g6_res,
        G6_s73_s=g6_s,
        G4_s74=g4_s74_res,
    )
    report["total_wall_s"] = round(time.monotonic() - t_all, 1)

    out_p = OUT_DIR / f"stage1_pure_delete_{family}_{eval_cut}.json"
    save(out_p, report)
    print(f"\n[Stage 1 COMPLETE in {report['total_wall_s']:.1f}s] Saved -> {out_p}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--masks-only", action="store_true")
    p.add_argument("--family", default="nt_sp_union4", choices=["nt_sp_union4", "nt_sp_core", "nt_sp_schur"])
    p.add_argument("--eval-cut", type=int, default=97)
    p.add_argument("--g4-cap", type=int, default=4096)
    p.add_argument("--skip-probe-ladder", action="store_true")
    args = p.parse_args()

    if args.masks_only:
        ensure_nt_sp_extreme_masks()
        return

    run_stage1(
        family=args.family,
        eval_cut=args.eval_cut,
        g4_cap=args.g4_cap,
        skip_probe_ladder=args.skip_probe_ladder,
    )


if __name__ == "__main__":
    main()
