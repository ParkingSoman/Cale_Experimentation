"""Pure-Deletion Extreme Cut Ladder (`50% -> 75% -> 85% (<8B) -> 90% -> 94% (<5B) -> 97% (<3B)`).

Clean, zero-confound, zero-weight-editing evaluation of the illuminated reasoning core:
  - `probe`: Fast batched diagnostic8192 KL / NLL / top-1 sweep across all cuts & mask families
    (comparing `nt_philo_*` vs `nt_sp_*` head-to-head!).
  - `work`:  Live multi-turn Topia gauntlet (default G4 + G6, seed 73) down the extreme cut ladder,
    logging exact pass/fail, token counts, decode time, and search-space recalibration telemetry
    (`failed_then_succeeded`, tool retries, parser errors, clean `eos` vs `cycle`).
"""

import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

from tree_run import worker, save, load
from nt_fast_engine import (
    probe_fast,
    ensure_ref_probs,
    run_work_fast,
    FAST_OUT,
)
from nt_fold import build_delete_model

IMP_OUT = FAST_OUT / "importance"
LADDER_OUT = FAST_OUT / "extreme_ladder"

ROUTED_TOTAL_B = 32.212254720
BACKBONE_248K_B = 2.850  # Non-routed text params with full 248K vocab
BACKBONE_32K_B = 1.964   # Non-routed text params with 32K core-BPE vocab


def param_summary(actual_drop):
    kept_routed = ROUTED_TOTAL_B * (1.0 - actual_drop)
    return dict(
        kept_routed_B=round(kept_routed, 3),
        total_248k_B=round(kept_routed + BACKBONE_248K_B, 3),
        total_32k_B=round(kept_routed + BACKBONE_32K_B, 3),
    )


def run_probe_sweep(families, cuts):
    LADDER_OUT.mkdir(parents=True, exist_ok=True)
    rec_p = LADDER_OUT / "probe_ladder.json"
    rec = load(rec_p) if rec_p.exists() else {}
    ref = ensure_ref_probs()

    print(
        f"\n{'Mask':<28} {'Cut%':>5} {'RoutedB':>7} {'Tot248K':>7} {'Tot32K':>7} "
        f"{'KL':>8} {'NLL':>7} {'Hits':>7} {'Build':>6}",
        flush=True,
    )
    print("-" * 92, flush=True)

    for fam in families:
        for pct in cuts:
            name = f"{fam}_{pct}"
            mp = IMP_OUT / f"{name}.npz"
            if not mp.exists():
                print(f"{name:<28} [MISSING: {mp.name}]", flush=True)
                continue
            mask = np.load(mp)["drop"].astype(bool)
            e, info = build_delete_model(mask, bits=6, tile=64)
            pr = probe_fast(e, ref)
            ps = param_summary(float(mask.mean()))
            rec[name] = dict(
                mask=str(mp),
                actual_drop=round(float(mask.mean()), 5),
                params=ps,
                probe=pr,
                build_s=info["build_s"],
            )
            save(rec_p, rec)
            print(
                f"{name:<28} {mask.mean()*100:5.1f} {ps['kept_routed_B']:7.2f} "
                f"{ps['total_248k_B']:7.2f} {ps['total_32k_B']:7.2f} "
                f"{pr['kl']:8.5f} {pr['nll']:7.4f} {pr['hits']:3d}/{pr['total']:<3d} "
                f"{info['build_s']:5.1f}s",
                flush=True,
            )
            del e
            gc.collect()
            mx.clear_cache()

    print("\nSaved probe ladder to:", rec_p, flush=True)


def _summarize_work_dir(dest):
    out = {}
    for p in sorted(dest.glob("long/*/*.metrics.json")):
        m = json.loads(p.read_text())
        turns = []
        for t in m.get("turns", []):
            turns.append(
                dict(
                    artifact_pass=bool(t.get("artifact_pass")),
                    exact=(t.get("independent") or {}).get("exact"),
                    tokens=int(t.get("tokens", 0)),
                    decode_s=round(float(t.get("decode_s", 0.0)), 1),
                    close=t.get("close"),
                    recalibrated=bool(t.get("failed_then_succeeded")),
                    tool_count=int(t.get("tool_count", 0)),
                    invalid_calls=int(t.get("invalid_calls", 0)),
                    parser_errors=int(t.get("parser_errors", 0)),
                )
            )
        out[p.stem.replace(".metrics", "")] = turns
    return out


def run_work_ladder(family, cuts, tasks, seed, cap, grammar_mask=False):
    LADDER_OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{family}{'_gmask' if grammar_mask else ''}_s{seed}"
    summary_p = LADDER_OUT / f"work_ladder_{tag}.json"
    summary = load(summary_p) if summary_p.exists() else {}
    ref = ensure_ref_probs()
    gm = None

    for pct in cuts:
        name = f"{family}_{pct}"
        mp = IMP_OUT / f"{name}.npz"
        if not mp.exists():
            print(f"[SKIP] Missing mask {mp}", flush=True)
            continue
        mask = np.load(mp)["drop"].astype(bool)
        ps = param_summary(float(mask.mean()))
        print(
            f"\n==================== {name} (Pure Deletion{' + GrammarMask' if grammar_mask else ''} | "
            f"{ps['total_248k_B']}B full / {ps['total_32k_B']}B 32K) ====================",
            flush=True,
        )
        e, info = build_delete_model(mask, bits=6, tile=64)
        if grammar_mask:
            if gm is None:
                from nt_grammar_mask import ToolCallGrammarMask
                gm = ToolCallGrammarMask(e.tok)
            e._grammar_mask = gm
        pr = probe_fast(e, ref)
        print(
            f"  Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
            f"hits={pr['hits']}/{pr['total']} build={info['build_s']}s",
            flush=True,
        )
        arm = "delete_nt6_gmask" if grammar_mask else "delete_nt6"
        dest = LADDER_OUT / f"{name}__{arm}__s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        e.identity.update(nt_ladder=dict(mask=name, arm=arm, probe=pr, params=ps))
        save(dest / "build_info.json", dict(probe=pr, info=info, params=ps))
        run_work_fast(e, dest, tasks=tasks, seed=seed, cap=cap)

        task_res = _summarize_work_dir(dest)
        summary[name] = dict(params=ps, probe=pr, tasks=task_res)
        save(summary_p, summary)
        print("  Summary:", json.dumps(task_res), flush=True)

        if hasattr(e, "_grammar_mask"):
            e._grammar_mask = None
        del e
        gc.collect()
        mx.clear_cache()

    print("\nWORK LADDER COMPLETE:", summary_p, flush=True)


def main():
    import subprocess, sys
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["probe", "work"])
    p.add_argument("--families", nargs="+", default=["nt_philo_union4", "nt_philo_core", "nt_philo_schur"])
    p.add_argument("--family", default="nt_philo_union4")
    p.add_argument("--cuts", type=int, nargs="+", default=[50, 75, 85, 90, 94, 97])
    p.add_argument("--tasks", type=int, nargs="+", default=[4, 6])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--cap", type=int, default=16384)
    p.add_argument("--grammar-mask", action="store_true")
    p.add_argument("--single-proc", action="store_true")
    args = p.parse_args()

    if args.cmd == "work" and len(args.cuts) > 1 and not args.single_proc:
        # Isolate each cut in a fresh subprocess so Metal memory is 100% reclaimed between cuts
        for c in args.cuts:
            cmd = [
                sys.executable, "-Bu", __file__, "work",
                "--family", args.family, "--cuts", str(c),
                "--tasks", *[str(t) for t in args.tasks],
                "--seed", str(args.seed), "--cap", str(args.cap),
                "--single-proc",
            ]
            if args.grammar_mask:
                cmd.append("--grammar-mask")
            subprocess.run(cmd, check=True)
        return

    with worker():
        if args.cmd == "probe":
            run_probe_sweep(args.families, args.cuts)
        else:
            run_work_ladder(args.family, args.cuts, args.tasks, args.seed, args.cap, grammar_mask=args.grammar_mask)


if __name__ == "__main__":
    main()
