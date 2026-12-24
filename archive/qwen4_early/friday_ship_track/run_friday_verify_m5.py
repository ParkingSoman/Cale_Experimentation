#!/usr/bin/env python3
r"""
Friday Ship Track — Unified Local M5 + Topia 6-Domain Gauntlet Verifier (`run_friday_verify_m5.py`)
====================================================================================================
Runs 100% locally on Apple M5 Metal:
  1. Fast cold verification via `eval_rcm_m5.py` (`det==0.0`, `no_dc==0.0`, `Arith8`, `Socratic9`,
     `NativeTool 7+2`, `GLk64`, `OOD8`, real M5 `tok/s` & `RSS`).
  2. Full 6-Domain Real-World Sandbox Gauntlet via `/Users/shonusengupta/topia/eval/real_world_gauntlet.py`
     (`G1..G6`, `--seed 42`, saving playable `G1` `index.html` and verified `G2..G6` artifacts into
     `/Users/shonusengupta/topia/eval/gauntlet_out/friday_track/`).
  3. Prints an honest side-by-side comparison vs. the `U17D_1` (`0/6`, `0.104`) baseline.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
P2_DIR = LAB_DIR / "local_mac_lab" / "pillar2_lab"
TOPIA_ROOT = Path("/Users/shonusengupta/topia")
GAUNTLET_SCRIPT = TOPIA_ROOT / "eval" / "real_world_gauntlet.py"
GAUNTLET_OUT_DIR = TOPIA_ROOT / "eval" / "gauntlet_out"
GAUNTLET_BASELINE = GAUNTLET_OUT_DIR / "gauntlet_u17d_1_before_seed42.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--label", type=str, default="friday_purified")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_eval_m5", action="store_true")
    ap.add_argument("--skip_gauntlet", action="store_true")
    ap.add_argument("--tasks", type=str, default="", help="Optional comma-separated subset e.g. G1,G2")
    args = ap.parse_args()

    ckpt = Path(args.ckpt).resolve()
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    out_dir = THIS_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    m5_json = out_dir / f"m5_eval_{args.label}.json"
    if not args.skip_eval_m5:
        t0 = time.perf_counter()
        print(f"\n=== [1/2] COLD M5 VERIFICATION ({args.label}) ===", flush=True)
        cmd = [
            sys.executable,
            str(P2_DIR / "eval_rcm_m5.py"),
            "--ckpt",
            str(ckpt),
            "--out",
            str(m5_json),
        ]
        subprocess.run(cmd, check=True)
        print(f"  [M5 Eval finished in {time.perf_counter()-t0:.1f}s -> {m5_json}]", flush=True)

    gauntlet_json = GAUNTLET_OUT_DIR / f"gauntlet_{args.label}_seed{args.seed}.json"
    if not args.skip_gauntlet:
        t1 = time.perf_counter()
        print(f"\n=== [2/2] TOPIA 6-DOMAIN REAL-WORLD GAUNTLET ({args.label}, seed={args.seed}) ===", flush=True)
        cmd = [
            sys.executable,
            str(GAUNTLET_SCRIPT),
            "--checkpoint",
            str(ckpt),
            "--label",
            args.label,
            "--seed",
            str(args.seed),
            "--mode",
            "single",
        ]
        if args.tasks:
            cmd.extend(["--tasks", args.tasks])
        subprocess.run(cmd, check=True)
        print(f"  [6-Domain Gauntlet finished in {time.perf_counter()-t1:.1f}s -> {gauntlet_json}]", flush=True)

    # Print clean side-by-side summary vs U17D_1 baseline
    print("\n================ FRIDAY SHIP TRACK SCORECARD ================", flush=True)
    if m5_json.exists():
        d = json.loads(m5_json.read_text(encoding="utf-8"))
        nt = d.get("native_tool") or {}
        glk = d.get("glk64") or {}
        ood = d.get("ood_unscripted_8") or {}
        ood_rows = ood.get("rows") or {}
        ood_pass = sum(1 for r in ood_rows.values() if isinstance(r, dict) and r.get("pass"))
        print(
            f"  [M5 Suite] det={d.get('det_err')} no_dc={d.get('max_nodc')} | "
            f"Arith8={d.get('arith8')} | Soc={d.get('socratic_summary', {}).get('core6')}/"
            f"{d.get('socratic_summary', {}).get('all9')} | Tool7={nt.get('tool7')} "
            f"Fict2={nt.get('fict2')} | GLk64={glk.get('buckets')} | "
            f"OOD={ood_pass}/{len(ood_rows)} | {d.get('mean_tok_per_s')} tok/s | RSS={d.get('peak_rss_GB')} GB",
            flush=True,
        )
    if gauntlet_json.exists():
        g = json.loads(gauntlet_json.read_text(encoding="utf-8"))
        sg = g.get("modes", {}).get("single", {})
        print(
            f"  [Gauntlet {args.label}] passed={sg.get('passed')} mean_score={sg.get('mean_score')} "
            f"params={g.get('engine', {}).get('params_M')}M",
            flush=True,
        )
        for row in sg.get("rows", []):
            sig = row.get("reasoning_core_sig", {})
            print(
                f"    {row['task_id']:26s} | pass={str(row['passed']):5s} score={row['score']:.3f} "
                f"({row['subchecks']}) tc={sig.get('n_tool_calls', 0)} fail={row['failure_kind']}",
                flush=True,
            )
    if GAUNTLET_BASELINE.exists():
        b = json.loads(GAUNTLET_BASELINE.read_text(encoding="utf-8"))
        sb = b.get("modes", {}).get("single", {})
        print(
            f"  [Baseline U17D_1 (2.96B)] passed={sb.get('passed')} mean_score={sb.get('mean_score')} "
            f"(0 tool calls across all 6 tasks)",
            flush=True,
        )


if __name__ == "__main__":
    main()
