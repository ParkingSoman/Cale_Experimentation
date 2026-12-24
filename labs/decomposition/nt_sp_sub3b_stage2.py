#!/usr/bin/env python3
"""Stage 2: Causal On-Policy Joint PCG Rebalancing (`PLE=ON`, Selfplay Dye) at `<3B`.

Tests two clean `<3B` (`PLE=ON`) arms on `selfplay_n64_T192.npy` (`12,288` tokens),
stopping immediately if Arm 2A passes Topia G4 (2/2):
  - Arm 2A: Exact `nt_sp_union4_97.npz` mask (`2.93B`, 100% untouched backbone, `sh_min_layer=4`)
            + Causal On-Policy Joint PCG (`shared_expert` + kept experts).
  - Arm 2B: `DIET_40L_UNIFORM_167x32` (`2.98B`, `167x32` high-coverage experts, `PLE=ON`, no 32K mask)
            + Causal On-Policy Joint PCG on `selfplay_n64_T192.npy` (only if 2A fails G4).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
OUT_DIR = FAST_OUT / "sp_sub3b"
SELFPLAY_NPY = FAST_OUT / "trails/selfplay_n64_T192.npy"
SP_MASK_97 = FAST_OUT / "importance/nt_sp_union4_97.npz"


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


def run_arm(
    arm_tag: str,
    *,
    preset: str,
    mask_npz: Optional[Path],
    enforce_32k: bool,
    max_smoke_tokens: int = 2048,
    g4_cap: int = 4096,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, probe_fast, run_work_fast
    from nt_instant_fold_m5 import run_small_smoke_test
    from nt_warp_sub3b import extract_warp_sub3b
    from tree_run import worker

    print(f"\n{'='*78}\n[STAGE 2 ARM] {arm_tag} | preset={preset} | mask={mask_npz.name if mask_npz else 'auto'} | PLE=ON\n{'='*78}", flush=True)
    t_arm = time.monotonic()

    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir, _keep_ids = extract_warp_sub3b(
            preset=preset,
            dye_json=SELFPLAY_NPY,
            dye_mode="full",
            batch_size=8,
            sh_min_layer_override=4,
            enforce_32k_override=enforce_32k,
            tag_override=arm_tag,
            pcg_backend="metal",
            ple_on=True,
            mask_npz=mask_npz,
        )
        e.effort = "low"
        pr = probe_fast(e, ref)
        print(
            f"  [diag8192 {arm_tag}] KL={pr['kl']:.5f} NLL={pr['nll']:.4f} "
            f"(parent={pr['parent_nll']:.4f}) hits={pr['hits']}/{pr['total']} "
            f"cov={info['mean_mass_cov']*100:.1f}% pcg={info['mean_pcg_rel']:.3f} build={info['build_s']}s",
            flush=True,
        )

        sm = run_small_smoke_test(e, max_new_tokens=max_smoke_tokens)
        sm_compact = {k: v for k, v in sm.items() if k != "rows"}
        sm_compact["rows"] = [
            {k: v for k, v in r.items() if k not in ("full_think", "full_answer")}
            for r in sm["rows"]
        ]
        print(
            f"  [Smoke {arm_tag}] passed={sm['n_passed']}/5 clean_eos={sm['n_clean_eos']}/5 "
            f"garbled={sm['n_garbled']}/5 triv_leak={sm['n_triv_leak']} wall={sm['wall_s']}s",
            flush=True,
        )

        dest = OUT_DIR / f"topia_{arm_tag}__s73"
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{arm_tag}] Topia G4 (seed=73, cap={g4_cap}) ===", flush=True)
        t_g4 = time.monotonic()
        run_work_fast(e, dest, tasks=[4], seed=73, cap=g4_cap)
        g4_s = round(time.monotonic() - t_g4, 1)
        g4_res = _load_task_metrics(dest, 4, seed=73)
        g4_pass = bool(g4_res and len(g4_res) >= 2 and all(t["artifact_pass"] for t in g4_res))
        print(f"  [G4 s73 {arm_tag}] {g4_s:.1f}s -> {g4_res}", flush=True)

        g6_res = None
        g6_s = 0.0
        g4_s74_res = None
        if g4_pass:
            print(f"\n=== [{arm_tag}] G4 PASSED 2/2! Running Topia G6 (s73) + G4 (s74) ===", flush=True)
            t_g6 = time.monotonic()
            run_work_fast(e, dest, tasks=[6], seed=73, cap=g4_cap)
            g6_s = round(time.monotonic() - t_g6, 1)
            g6_res = _load_task_metrics(dest, 6, seed=73)
            print(f"  [G6 s73 {arm_tag}] {g6_s:.1f}s -> {g6_res}", flush=True)

            dest74 = OUT_DIR / f"topia_{arm_tag}__s74"
            dest74.mkdir(parents=True, exist_ok=True)
            run_work_fast(e, dest74, tasks=[4], seed=74, cap=g4_cap)
            g4_s74_res = _load_task_metrics(dest74, 4, seed=74)
            print(f"  [G4 s74 {arm_tag}] -> {g4_s74_res}", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    return dict(
        arm=arm_tag,
        ckpt=str(ckpt_dir),
        info=info,
        probe=pr,
        smoke=sm_compact,
        G4_s73=g4_res,
        G4_s73_s=g4_s,
        G4_s73_pass=g4_pass,
        G6_s73=g6_res,
        G6_s73_s=g6_s,
        G4_s74=g4_s74_res,
        wall_s=round(time.monotonic() - t_arm, 1),
    )


def main() -> None:
    from tree_run import save

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "stage2_joint_pcg_selfplay.json"
    t0 = time.monotonic()
    summary: Dict[str, Any] = dict(stage="stage2_joint_pcg_selfplay", ple_mode="on", arms={})

    # Arm 2A: Exact `nt_sp_union4_97` mask + Causal On-Policy Joint PCG (PLE=ON, selfplay dye)
    r2a = run_arm(
        "STAGE2A_nt_sp_union4_97_pcg_ple_on",
        preset="CLEAN_40L_EARLY_SAFE",
        mask_npz=SP_MASK_97,
        enforce_32k=False,
    )
    summary["arms"]["2A_nt_sp_union4_97_pcg"] = r2a
    save(out_p, summary)

    if not r2a["G4_s73_pass"]:
        # Arm 2B: Uniform `167x32` high-coverage mask (`DIET_40L_UNIFORM_167x32`) + Joint PCG (PLE=ON, selfplay)
        r2b = run_arm(
            "STAGE2B_diet_167x32_sp_pcg_ple_on",
            preset="DIET_40L_UNIFORM_167x32",
            mask_npz=None,
            enforce_32k=False,
        )
        summary["arms"]["2B_diet_167x32_sp_pcg"] = r2b
        save(out_p, summary)

    summary["total_wall_s"] = round(time.monotonic() - t0, 1)
    save(out_p, summary)
    print(f"\n[Stage 2 COMPLETE in {summary['total_wall_s']:.1f}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
