#!/usr/bin/env python3
"""Unified Conserved Neuron-Tree `<3B` A/B Bake-Off (`nt_tree_unified_bakeoff.py`).

Tests one clean, zero-quota, zero-task-weight Conserved Neuron-Tree selection law
against matched controls (Flat-Layer, Reversed-Depth) and prior 3B baselines
(`STAGE2C`, `CLEAN_40L_RAGGED_PLE128`, `TOOLCORE_40L_L0_27_DMASK`):

  --build-masks  : Build all exact 166,400-channel (`2.986B`) unified masks & controls.
  --stage1       : Fast pure-delete selection-only screen (0 weight repair, 0 task weights,
                   sPLE128) on `probe_fast` + 15 blind tool micro-probes (`S1-S5`).
  --stage1-one   : Internal single-arm subprocess worker for Stage 1 (clean Metal RAM).
  --stage2       : Full 40L Self-Healing PCG build (`nt_warp_sub3b.py --neutral-weights
                   --turbo --teacher-cache`) for winning unified law + Flat control,
                   followed by 15 blind micro-probes + 5-task live harness (`D1-D5`).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
IMP_DIR = FAST_OUT / "importance"
MAP_DIR = FAST_OUT / "tree_map"
CLEAN_RCM_DIR = FAST_OUT / "clean_rcm"
OUT_DIR = FAST_OUT / "unified_tree_bakeoff"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"

TOTAL_CHANNELS_3B = 166400  # exact 5,200 * 32 = 2.986B standalone w/ untouched 40L BB + sPLE128


def _extract_ckpt_drop_mask(ckpt_dir: Path, out_npz: Path) -> Path:
    if out_npz.exists():
        return out_npz
    drops = []
    for li in range(40):
        drops.append(np.load(ckpt_dir / f"L{li:02d}.npz")["drop_l"].astype(bool))
    arr = np.stack(drops, axis=0)
    np.savez_compressed(out_npz, drop=arr)
    return out_npz


def build_all_masks(map_npz: Path, scores_npz: Path, prefix: str = "nt_unified_exit") -> Dict[str, Any]:
    from nt_importance import build_conserved_tree_masks

    assert map_npz.exists(), f"Missing tree map: {map_npz}"
    assert scores_npz.exists(), f"Missing conditional channel scores: {scores_npz}"
    with np.load(scores_npz) as f:
        scores_cond = {k: f[k] for k in f.files}

    summary = build_conserved_tree_masks(
        scores_cond,
        map_npz,
        total_channels=TOTAL_CHANNELS_3B,
        tiles=(8, 16, 32),
        prefix=prefix,
    )
    return summary


def run_stage1_one(tag: str, mask_path: Path, tile: int) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_tool_audit import _eval_probes_on_engine, _install_sple128_on_net, build_micro_probes
    from rung_delete import delete as delete_writes
    from tree_run import save, worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probes = build_micro_probes()
    t0 = time.monotonic()

    drop_all = np.load(mask_path)["drop"].astype(bool)
    assert drop_all.shape == (40, 256, 512), drop_all.shape
    keep_ch = int((~drop_all).sum())
    keep_frac = float((~drop_all).mean())
    dead_e = int(drop_all.all(axis=2).sum())
    kl = (~drop_all).mean(axis=(1, 2)) * 100.0
    bands_pct = [round(float(kl[i : i + 8].mean()), 2) for i in range(0, 40, 8)]

    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(64 << 20)
        _install_sple128_on_net(net)
        e._ple_off = True

        for li in range(40):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
            blk["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_del, None, None, None, None, None, None, dead_expert_mask=None)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        pr = probe_fast(e, ref)
        res = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)
        del e
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    sm = res["summary"]
    out = dict(
        tag=tag,
        mask_path=str(mask_path),
        tile=int(tile),
        kept_channels=keep_ch,
        keep_pct=round(keep_frac * 100.0, 3),
        bands_pct=bands_pct,
        dead_experts_of_10240=dead_e,
        probe_fast=pr,
        summary=sm,
        wall_s=wall_s,
    )
    save(OUT_DIR / f"_s1_{tag}.json", out)
    print(
        f"  [{tag:28s}] tile={tile:2d} ch={keep_ch:6d} bands={bands_pct} deadE={dead_e:4d} | "
        f"KL={pr['kl']:.4f} hits={pr['hits']:3d}/{pr['total']} | "
        f"ToolAll={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) "
        f"S1={sm['S1_Schema']['mean_p_good']:.2f} S2={sm['S2_CopyOutput']['mean_p_good']:.2f} "
        f"S3={sm['S3_ErrorPivot']['mean_p_good']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.2f} "
        f"S5={sm['S5_State']['mean_p_good']:.2f} Roll={sm.get('rollout_pass')} ({wall_s}s)",
        flush=True,
    )
    return out


def run_stage1_all(prefix: str = "nt_unified_exit") -> Dict[str, Any]:
    from tree_run import save

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean40l_mask = _extract_ckpt_drop_mask(
        CLEAN_RCM_DIR / "ckpt_CLEAN_40L_RAGGED_PLE128",
        OUT_DIR / "mask_baseline_CLEAN_40L_RAGGED.npz",
    )
    toolcore_mask = _extract_ckpt_drop_mask(
        CLEAN_RCM_DIR / "ckpt_TOOLCORE_40L_L0_27_DMASK_turbo",
        OUT_DIR / "mask_baseline_TOOLCORE_L0_27.npz",
    )

    arms = [
        ("Law1_ConservedTree_t8", IMP_DIR / f"{prefix}_law1_t8.npz", 8),
        ("Law1_ConservedTree_t16", IMP_DIR / f"{prefix}_law1_t16.npz", 16),
        ("Law1_ConservedTree_t32", IMP_DIR / f"{prefix}_law1_t32.npz", 32),
        ("Law2_CondSchurNorm_t8", IMP_DIR / f"{prefix}_law2_t8.npz", 8),
        ("Law2_CondSchurNorm_t32", IMP_DIR / f"{prefix}_law2_t32.npz", 32),
        ("Ctrl_FlatLayer_t8", IMP_DIR / f"{prefix}_ctrl_flat_t8.npz", 8),
        ("Ctrl_ReversedDepth_t8", IMP_DIR / f"{prefix}_ctrl_rev_t8.npz", 8),
        ("Base_STAGE2C_union4_t32", IMP_DIR / "nt_sp_union4_97.npz", 32),
        ("Base_CLEAN40L_Ragged_t32", clean40l_mask, 32),
        ("Base_TOOLCORE_L0_27_t32", toolcore_mask, 32),
    ]

    results = {}
    print("\n=== STAGE 1: ZERO-REPAIR SELECTION BAKE-OFF (~2.986B, sPLE128, 0 task weights) ===", flush=True)
    for tag, mp, tile in arms:
        assert mp.exists(), f"Missing mask for {tag}: {mp}"
        cmd = [
            str(PY_BIN),
            "-Bu",
            str(Path(__file__).resolve()),
            "--stage1-one",
            tag,
            str(mp),
            str(tile),
        ]
        subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        results[tag] = json.loads((OUT_DIR / f"_s1_{tag}.json").read_text())

    save(OUT_DIR / "stage1_summary.json", results)
    print(f"\n[STAGE 1 DONE] Saved -> {OUT_DIR / 'stage1_summary.json'}", flush=True)
    return results


def run_stage2_build_and_eval(arms_spec: List[tuple]) -> Dict[str, Any]:
    """Build selected arms via nt_warp_sub3b (--neutral-weights --turbo --teacher-cache) & eval blind!"""
    from nt_tool_audit import strict_verify_d1
    from tree_run import save

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tcache = FAST_OUT / "tcache_turbo_neutral"
    tcache.mkdir(parents=True, exist_ok=True)

    summary = {}
    for run_tag, mask_path, tile in arms_spec:
        ckpt_dir = CLEAN_RCM_DIR / f"ckpt_{run_tag}"
        if (ckpt_dir / "meta.json").exists():
            print(f"\n=== STAGE 2 BUILD SKIPPED (already exists): {ckpt_dir} ===", flush=True)
        else:
            print(f"\n=== STAGE 2 BUILD: {run_tag} (tile={tile}, --neutral-weights, --turbo) ===", flush=True)
            cmd_build = [
                str(PY_BIN),
                "-Bu",
                str(THIS_DIR / "nt_warp_sub3b.py"),
                "--preset",
                "CLEAN_40L_RAGGED_PLE128",
                "--turbo",
                "--neutral-weights",
                "--tile",
                str(tile),
                "--mask-npz",
                str(mask_path),
                "--teacher-cache",
                str(tcache),
                "--tag",
                run_tag,
            ]
            subprocess.run(cmd_build, check=True, cwd=str(THIS_DIR))

        assert ckpt_dir.exists(), f"Missing built checkpoint: {ckpt_dir}"

        print(f"\n=== STAGE 2 PROBES (15 blind tool micro-probes): {run_tag} ===", flush=True)
        cmd_probe = [
            str(PY_BIN),
            "-Bu",
            str(THIS_DIR / "nt_tool_audit.py"),
            "--probe-one",
            run_tag,
            str(ckpt_dir),
            "1",
        ]
        subprocess.run(cmd_probe, check=True, cwd=str(THIS_DIR))
        probe_res = json.loads((FAST_OUT / f"sp_sub3b/tool_audit/_probe_{run_tag}.json").read_text())

        print(f"\n=== STAGE 2 BLIND 5-TASK HARNESS (D1-D5, T=0.0, ple_off): {run_tag} ===", flush=True)
        cmd_harn = [
            str(PY_BIN),
            "-Bu",
            str(THIS_DIR / "nt_help_menu_harness.py"),
            "--ckpt",
            str(ckpt_dir),
            "--ple-off",
            "--temperature",
            "0.0",
        ]
        subprocess.run(cmd_harn, check=True, cwd=str(THIS_DIR))
        harn_json = FAST_OUT / f"sp_sub3b/normal_harness_ckpt_{run_tag}__tools_ple0_T0p0.json"
        harn_data = json.loads(harn_json.read_text())
        strict_rows = {}
        strict_pass = 0
        for r in harn_data["rows"]:
            tid = r["id"]
            if tid == "D1_Discover_Calc":
                ok, det = strict_verify_d1(r.get("final_reply", ""))
            else:
                ok, det = bool(r["passed"]), r.get("verify_detail", "")
            strict_pass += int(ok)
            strict_rows[tid] = dict(passed=ok, turns=r.get("turns"), n_errors=r.get("n_errors"), detail=det)

        summary[run_tag] = dict(
            ckpt=str(ckpt_dir),
            tile=tile,
            mask=str(mask_path),
            probe_summary=probe_res["summary"],
            harness_strict_pass=f"{strict_pass}/{len(harn_data['rows'])}",
            harness_tasks=strict_rows,
        )
        print(
            f"  [STAGE 2 VERDICT {run_tag}] Probes={probe_res['summary']['overall_p_good']:.3f} "
            f"(bad={probe_res['summary']['overall_p_bad']:.3f}, roll={probe_res['summary'].get('rollout_pass')}) | "
            f"Strict D1-D5={strict_pass}/{len(harn_data['rows'])} { {k: v['passed'] for k, v in strict_rows.items()} }",
            flush=True,
        )

    save(OUT_DIR / "stage2_summary.json", summary)
    print(f"\n[STAGE 2 DONE] Saved -> {OUT_DIR / 'stage2_summary.json'}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--build-masks", action="store_true")
    p.add_argument("--stage1", action="store_true")
    p.add_argument("--stage1-one", nargs=3, metavar=("TAG", "MASK_NPZ", "TILE"))
    p.add_argument("--stage2", nargs="+", metavar="TAG:MASK_NPZ:TILE")
    p.add_argument("--map", default=str(MAP_DIR / "tree_map_philo5_exit.npz"))
    p.add_argument("--scores", default=str(IMP_DIR / "channel_scores_cond_coherent.npz"))
    p.add_argument("--prefix", default="nt_unified_exit")
    args = p.parse_args()

    if args.stage1_one:
        tag, mp, tl = args.stage1_one
        run_stage1_one(tag, Path(mp), int(tl))
        return

    if args.build_masks:
        build_all_masks(Path(args.map), Path(args.scores), prefix=args.prefix)
    if args.stage1:
        run_stage1_all(prefix=args.prefix)
    if args.stage2:
        specs = []
        for item in args.stage2:
            t, m, tl = item.split(":")
            specs.append((t, Path(m), int(tl)))
        run_stage2_build_and_eval(specs)


if __name__ == "__main__":
    main()
