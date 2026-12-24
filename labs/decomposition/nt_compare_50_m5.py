#!/usr/bin/env python3
"""Head-to-Head 50% Cut Comparison on Apple M5 (`nt_compare_50_m5.py`).

Compares:
  - Saved Original Working 50% Cut (`nt_sp_union4_50`: self-play dye + 4-stream pullback/Schur/union4
    mask + PLE=ON + causal on-policy fold & pure delete_nt6)
  - Current Methodology at exact 50.0% keep (81,920 tiles x 32 = 2,621,440 channels, 0 anti-dye,
    full_dye_v2 bright trails, smooth layer curve + bright_energy mask, offline 1-step fold):
      Arm 1: `current_50_sple128_fold`  (reuses cached `bright_fold_bank_v1`, `sple128`)
      Arm 2: `current_50_ple_on_fold`   (apples-to-apples `PLE=ON`, 1-step fold)
      Arm 3: `current_50_ple_on_delete` (apples-to-apples `PLE=ON`, pure delete_nt6)

Usage:
  python3 nt_compare_50_m5.py --audit-only
  python3 nt_compare_50_m5.py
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

from nt_instant_fold_m5 import (
    DEFAULT_BANK_DIR,
    DEFAULT_DYE_JSON,
    DEFAULT_SPLE_NPZ,
    N_CHANNELS,
    N_EXPERTS,
    N_LAYERS,
    build_bright_fold_bank,
    compute_smooth_layer_tiles,
    run_instant_fold_m5,
    run_small_smoke_test,
    select_bright_only_mask,
)

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
ORIG_MASK_NPZ = FAST_OUT / "importance/nt_sp_union4_50.npz"
PLE_ON_BANK_DIR = FAST_OUT / "bright_fold_bank_v1_ple_on"
OUT_DIR = FAST_OUT / "compare_50"

TOTAL_TILES_50 = 81920  # 81920 * 32 = 2,621,440 == exact 50.0% of 5,242,880
TILE_50 = 32
MAX_TILES_PER_EXPERT_50 = 16  # 16 * 32 = 512 (full expert width allowed!)
MIN_LIVE_EXPERTS_50 = 128


def _band_means(per_layer: np.ndarray) -> Dict[str, float]:
    return {
        "L00-09": round(float(per_layer[0:10].mean()), 4),
        "L10-19": round(float(per_layer[10:20].mean()), 4),
        "L20-25": round(float(per_layer[20:26].mean()), 4),
        "L26-35": round(float(per_layer[26:36].mean()), 4),
        "L36-39": round(float(per_layer[36:40].mean()), 4),
    }


def _mask_stats(keep_mask: np.ndarray, name: str) -> Dict[str, Any]:
    """Summarize a `(40, 256, 512)` bool keep mask."""
    widths = keep_mask.sum(axis=2)  # (40, 256)
    per_l = keep_mask.mean(axis=(1, 2))  # (40,)
    return dict(
        name=name,
        keep_frac=round(float(keep_mask.mean()), 5),
        kept_channels=int(keep_mask.sum()),
        zeroed_experts=int((widths == 0).sum()),
        full_experts=int((widths == N_CHANNELS).sum()),
        median_width=float(np.median(widths)),
        min_layer_keep=round(float(per_l.min()), 4),
        max_layer_keep=round(float(per_l.max()), 4),
        bands=_band_means(per_l),
    )


def compute_bright_50_mask(bank_dir: Path) -> np.ndarray:
    """Compute the exact `(40, 256, 512)` bool keep mask produced by current bright-only selection at 50%."""
    layer_tiles = compute_smooth_layer_tiles(total_tiles=TOTAL_TILES_50, n_layers=N_LAYERS, tile=TILE_50)
    keep = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    for L in range(N_LAYERS):
        with np.load(bank_dir / f"L{L:02d}_bank.npz") as z:
            be = z["bright_energy"].astype(np.float32)
        mK, _mDel, _mFold, _pst = select_bright_only_mask(
            be,
            int(layer_tiles[L]),
            tile=TILE_50,
            max_tiles_per_expert=MAX_TILES_PER_EXPERT_50,
            min_live_experts=MIN_LIVE_EXPERTS_50,
        )
        keep[L] = mK
    return keep


def audit_masks(sple_bank: Path, ple_on_bank: Optional[Path] = None) -> Dict[str, Any]:
    """Compare original `nt_sp_union4_50` keep mask vs current bright-only 50% masks (<1s CPU!)."""
    orig_keep = ~np.load(ORIG_MASK_NPZ)["drop"].astype(bool)
    report: Dict[str, Any] = {
        "orig_nt_sp_union4_50": _mask_stats(orig_keep, "orig_nt_sp_union4_50"),
    }
    for label, bdir in [("bright_50_sple128", sple_bank), ("bright_50_ple_on", ple_on_bank)]:
        if bdir is None or not (bdir / "L00_bank.npz").exists():
            continue
        cur_keep = compute_bright_50_mask(bdir)
        inter = int((orig_keep & cur_keep).sum())
        overlap = inter / max(int(orig_keep.sum()), 1)
        # Width-matched random expectation within each (layer, expert)
        w1 = orig_keep.sum(axis=2, dtype=np.float64)
        w2 = cur_keep.sum(axis=2, dtype=np.float64)
        rand_exp = float((w1 * w2 / N_CHANNELS).sum() / max(int(orig_keep.sum()), 1))
        st = _mask_stats(cur_keep, label)
        st["overlap_vs_orig"] = round(overlap, 4)
        st["within_expert_rand_exp"] = round(rand_exp, 4)
        report[label] = st
    return report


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


def load_saved_original_baselines() -> Dict[str, Any]:
    """Load already-verified `nt_sp_union4_50` baseline numbers from disk."""
    fold_dir = FAST_OUT / "fold"
    probes = json.loads((fold_dir / "probe_results.json").read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    for key, run_s73 in [
        ("orig_50_onpolicy", "nt_sp_union4_50__onpolicy__s73"),
        ("orig_50_delete_nt6", "nt_sp_union4_50__delete_nt6__s73"),
    ]:
        pkey = run_s73.replace("__s73", "")
        entry: Dict[str, Any] = dict(
            probe=probes.get(pkey, {}).get("probe"),
            info=probes.get(pkey, {}).get("info"),
            G4_s73=_load_task_metrics(fold_dir / run_s73, 4, seed=73),
            G6_s73=_load_task_metrics(fold_dir / run_s73, 6, seed=73),
        )
        run_s74 = fold_dir / run_s73.replace("__s73", "__s74")
        if run_s74.exists():
            entry["G4_s74"] = _load_task_metrics(run_s74, 4, seed=74)
            entry["G6_s74"] = _load_task_metrics(run_s74, 6, seed=74)
        out[key] = entry
    return out


def run_arm(
    name: str,
    *,
    bank_dir: Path,
    ple_mode: str,
    pure_delete: bool,
    out_dir: Path,
    t_global_start: float,
    max_smoke_tokens: int = 2048,
    g4_cap: int = 4096,
    g6_time_budget_s: float = 420.0,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast, run_work_fast
    from tree_run import worker

    print(f"\n{'='*78}\n[ARM START] {name} | ple={ple_mode} | pure_delete={pure_delete}\n{'='*78}", flush=True)
    t_arm = time.monotonic()
    with worker():
        e = fast_resident()
        fold_rep = run_instant_fold_m5(
            e,
            arm="bright_1step_local",
            bank_dir=bank_dir,
            sple_npz=DEFAULT_SPLE_NPZ,
            out_ckpt_dir=None,
            ple_mode=ple_mode,
            pure_delete=pure_delete,
            total_tiles=TOTAL_TILES_50,
            tile=TILE_50,
            max_tiles_per_expert=MAX_TILES_PER_EXPERT_50,
            min_live_experts=MIN_LIVE_EXPERTS_50,
            sh_min_layer=4,
        )
        ref = ensure_ref_probs()
        pr = probe_fast(e, ref)
        print(
            f"  [diag8192 {name}] KL={pr['kl']:.5f} NLL={pr['nll']:.4f} "
            f"(parent={pr['parent_nll']:.4f}) hits={pr['hits']}/{pr['total']}",
            flush=True,
        )

        sm = run_small_smoke_test(e, max_new_tokens=max_smoke_tokens)

        dest = out_dir / f"topia_{name}__s73"
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{name}] RUNNING TOPIA G4 (seed=73, cap={g4_cap}) ===", flush=True)
        t_g4 = time.monotonic()
        run_work_fast(e, dest, tasks=[4], seed=73, cap=g4_cap)
        g4_s = round(time.monotonic() - t_g4, 1)
        g4_res = _load_task_metrics(dest, 4, seed=73)
        g4_both_pass = bool(g4_res and len(g4_res) >= 2 and all(t["artifact_pass"] for t in g4_res))
        print(f"  [{name}] G4 done in {g4_s:.1f}s -> {g4_res}", flush=True)

        g6_res = None
        g6_s = 0.0
        elapsed_tot = time.monotonic() - t_global_start
        if g4_both_pass and elapsed_tot < g6_time_budget_s:
            print(f"\n=== [{name}] G4 PASSED! RUNNING TOPIA G6 (elapsed={elapsed_tot:.0f}s) ===", flush=True)
            t_g6 = time.monotonic()
            run_work_fast(e, dest, tasks=[6], seed=73, cap=g4_cap)
            g6_s = round(time.monotonic() - t_g6, 1)
            g6_res = _load_task_metrics(dest, 6, seed=73)
            print(f"  [{name}] G6 done in {g6_s:.1f}s -> {g6_res}", flush=True)
        elif g4_both_pass:
            print(f"  [{name}] G4 PASSED! Skipping G6 to stay inside 10-min budget (elapsed={elapsed_tot:.0f}s).", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    # Keep smoke compact in top-level summary (drop giant full_think strings, keep previews)
    sm_compact = {k: v for k, v in sm.items() if k != "rows"}
    sm_compact["rows"] = [
        {k: v for k, v in r.items() if k not in ("full_think", "full_answer")}
        for r in sm["rows"]
    ]
    return dict(
        name=name,
        ple_mode=ple_mode,
        pure_delete=pure_delete,
        wall_s=round(time.monotonic() - t_arm, 1),
        fold=fold_rep,
        probe=pr,
        smoke=sm_compact,
        G4_s73=g4_res,
        G4_s=g4_s,
        G6_s73=g6_res,
        G6_s=g6_s,
    )


def _fmt_turns(turns: Optional[List[Dict[str, Any]]]) -> str:
    if not turns:
        return "—"
    return " / ".join(
        f"T{t['turn']}:{'PASS' if t['artifact_pass'] else 'FAIL'}({t['tokens']}t,{t['close']})"
        for t in turns
    )


def print_summary_table(summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("HEAD-TO-HEAD 50% CUT COMPARISON (Apple M5)")
    print("=" * 96)
    hdr = f"{'Arm':<28} {'PLE':<7} {'KL':>7} {'NLL':>7} {'Hits':>7} {'Smoke':>9} {'G4 (s73)':<30} {'G6 (s73)'}"
    print(hdr)
    print("-" * 96)
    for k, v in summary.get("orig_baselines", {}).items():
        pr = v.get("probe") or {}
        print(
            f"{k:<28} {'on':<7} {pr.get('kl', float('nan')):7.4f} {pr.get('nll', float('nan')):7.4f} "
            f"{str(pr.get('hits', '?'))+'/'+str(pr.get('total', 128)):>7} {'(saved)':>9} "
            f"{_fmt_turns(v.get('G4_s73')):<30} {_fmt_turns(v.get('G6_s73'))}"
        )
    for name, v in summary.get("arms", {}).items():
        pr = v["probe"]
        sm = v["smoke"]
        sm_s = f"{sm['n_passed']}/5(e{sm['n_clean_eos']})"
        print(
            f"{name:<28} {v['ple_mode']:<7} {pr['kl']:7.4f} {pr['nll']:7.4f} "
            f"{str(pr['hits'])+'/'+str(pr['total']):>7} {sm_s:>9} "
            f"{_fmt_turns(v.get('G4_s73')):<30} {_fmt_turns(v.get('G6_s73'))}"
        )
    print("=" * 96, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Head-to-head 50% cut comparison on Apple M5.")
    ap.add_argument("--audit-only", action="store_true", help="Pure-CPU mask overlap audit only.")
    ap.add_argument("--max-smoke-tokens", type=int, default=2048)
    ap.add_argument("--g4-cap", type=int, default=4096)
    ap.add_argument("--skip-arm1", action="store_true", help="Skip Arm 1 (sple128_fold) and run PLE=ON arms.")
    ap.add_argument("--skip-g6", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    orig_baselines = load_saved_original_baselines()
    mask_rep = audit_masks(DEFAULT_BANK_DIR, PLE_ON_BANK_DIR)
    print("[Mask Audit]", json.dumps(mask_rep, indent=2), flush=True)
    if args.audit_only:
        return

    out_json = OUT_DIR / "compare_50_summary.json"
    existing_arms: Dict[str, Any] = {}
    if out_json.exists():
        try:
            existing_arms = json.loads(out_json.read_text(encoding="utf-8")).get("arms", {})
        except Exception:
            existing_arms = {}

    summary: Dict[str, Any] = dict(
        orig_baselines=orig_baselines,
        mask_audit=mask_rep,
        arms=existing_arms,
    )
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Arm 1: Current methodology as-is (sple128, reuses existing bright_fold_bank_v1 -> 0s bank build!)
    if not args.skip_arm1:
        summary["arms"]["current_50_sple128_fold"] = run_arm(
            "current_50_sple128_fold",
            bank_dir=DEFAULT_BANK_DIR,
            ple_mode="sple128",
            pure_delete=False,
            out_dir=OUT_DIR,
            t_global_start=t0,
            max_smoke_tokens=args.max_smoke_tokens,
            g4_cap=args.g4_cap,
            g6_time_budget_s=0.0 if args.skip_g6 else 420.0,
        )
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build PLE=ON bright bank once (~85s) if not already present
    if not (PLE_ON_BANK_DIR / "meta.json").exists():
        print(f"\n[PLE=ON Bank] Building {PLE_ON_BANK_DIR} (one-time ~85s)...", flush=True)
        from tree_run import worker

        with worker():
            build_bright_fold_bank(
                dye_json=DEFAULT_DYE_JSON,
                sple_npz=DEFAULT_SPLE_NPZ,
                bank_dir=PLE_ON_BANK_DIR,
                ple_mode="on",
                target_tokens=12288,
            )

    summary["mask_audit"] = audit_masks(DEFAULT_BANK_DIR, PLE_ON_BANK_DIR)
    print("\n[Updated Mask Audit with PLE=ON Bank]", json.dumps(summary["mask_audit"], indent=2), flush=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Arm 2: Apples-to-apples PLE=ON with current 1-step fold
    summary["arms"]["current_50_ple_on_fold"] = run_arm(
        "current_50_ple_on_fold",
        bank_dir=PLE_ON_BANK_DIR,
        ple_mode="on",
        pure_delete=False,
        out_dir=OUT_DIR,
        t_global_start=t0,
        max_smoke_tokens=args.max_smoke_tokens,
        g4_cap=args.g4_cap,
        g6_time_budget_s=0.0 if args.skip_g6 else 420.0,
    )
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Arm 3: Apples-to-apples PLE=ON pure delete (isolates dye+mask from 1-step folding!)
    summary["arms"]["current_50_ple_on_delete"] = run_arm(
        "current_50_ple_on_delete",
        bank_dir=PLE_ON_BANK_DIR,
        ple_mode="on",
        pure_delete=True,
        out_dir=OUT_DIR,
        t_global_start=t0,
        max_smoke_tokens=args.max_smoke_tokens,
        g4_cap=args.g4_cap,
        g6_time_budget_s=0.0 if args.skip_g6 else 420.0,
    )

    summary["total_wall_s"] = round(time.monotonic() - t0, 1)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary_table(summary)
    print(f"\n[DONE] Total wall time: {summary['total_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
