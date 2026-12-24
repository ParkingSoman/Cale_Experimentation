#!/usr/bin/env python3
"""Stage 2 Zero-Tuning ~6B Calibrated Reasoning Core A/B Runner (`run_6b_calibrated_core.py`).

Clean, 1-variable controlled experiment with ZERO tuned multipliers, ZERO band tables,
ZERO SGD, ZERO KL ranking, and PLE=ON:

  - **Build A (`6b_ols_uniform32k`):** Exact `Arm 5` geometry (`32K` ch/L, `dgu=0.40/dd=0.65`,
    `Q_trivia`, `Lev=0.35`, `PLE=ON`), changing ONLY `scale_mode="global_norm"` ->
    zero-hyperparameter `scale_mode="per_expert_ols"` (exact orthogonal projection `<= 1.00`,
    eliminating `gamma_global = 1.07-1.13x` inflation on hollowed-out experts!).
  - **Build B (`6b_ols_natural_vf0865`):** Same zero-knob `per_expert_ols`, `dgu=0.40/dd=0.65`,
    `Q_trivia`, `Lev=0.35`, replacing flat `32K` with the single dimensionless analytical
    variance law `smooth_var_frac = 0.865` (~6.0B natural size, shifting capacity organically
    from over-fed `L00/L38/L39` into starved `L14-L25` with ZERO layer bands!).

Evaluates BOTH builds on:
  1. 18-Probe Read/Write/Tool-Trust Microscope + first-token `logP(accept - doubt)`,
  2. 6 Held-Out Closed-Book Trivia Leakage probes (`0/6` target),
  3. Full `B=12` `V1-V12` Arena (`2048`-tok breathing room) + verbatim transcript digest!
Optionally stream-saves the winning sharded `L00..L39.safetensors` checkpoint (`--save-best`).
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

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, DECOMP_DIR, HYPERLAB_OUT, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

RUN6B_OUT_DIR = HYPERLAB_OUT / "core_6b_calibrated"


def audit_real_v12_passes(v12_report: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize both automated V1-V12 passes AND verbatim failure details for transcript-first review."""
    rows = v12_report.get("rows") or []
    excerpts: List[Dict[str, Any]] = []
    for r in rows:
        tid = str(r.get("id", ""))
        passed = bool(r.get("passed", False))
        trace = r.get("trace") or []
        last_t = trace[-1] if trace else {}
        excerpts.append(
            dict(
                id=tid,
                passed=passed,
                audit_cat=(r.get("audit") or {}).get("category", ""),
                turns=int(r.get("turns", len(trace))),
                stop=str(last_t.get("stop", "")),
                verify_detail=str(r.get("verify_detail", ""))[:160],
                final_reply_head=str(r.get("final_reply", ""))[:220],
                last_think_tail=str(last_t.get("think", ""))[-220:],
            )
        )
    return dict(
        auto_passed=int((v12_report.get("summary") or {}).get("total_passed", 0)),
        total_tasks=int((v12_report.get("summary") or {}).get("total_tasks", len(rows))),
        excerpts=excerpts,
    )


def run_self_test() -> None:
    fake_v12 = dict(
        summary=dict(total_passed=2, total_tasks=2),
        rows=[
            dict(id="V1", passed=True, turns=1, audit=dict(category="PASS"), verify_detail="ok", final_reply="NO", trace=[dict(stop="eos", think="proof")]),
            dict(id="V9", passed=False, turns=2, audit=dict(category="Cat_C"), verify_detail="miss", final_reply="", trace=[dict(stop="cap_hit", think="Wait...")]),
        ],
    )
    aud = audit_real_v12_passes(fake_v12)
    assert aud["auto_passed"] == 2 and len(aud["excerpts"]) == 2
    assert aud["excerpts"][1]["stop"] == "cap_hit"
    print("[run_6b_calibrated_core --self-test] PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Zero-Tuning ~6B Calibrated Reasoning Core A/B")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="core_6b_calibrated_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--purify-tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--smooth-var-frac", type=float, default=0.865)
    ap.add_argument("--arms", type=str, default="A,B", help="Comma-separated arms to run: A, B, or A,B")
    ap.add_argument("--save-arms", action="store_true", help="Stream-save sharded safetensors checkpoints for each arm")
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .bayesian_rebalance import measure_tool_trust_calibration_logits
    from .circuit_microscope import run_3axis_microscope
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core, eval_heldout_trivia_leakage

    t_start = time.monotonic()
    arm_list = [x.strip().upper() for x in args.arms.split(",") if x.strip()]

    pr_40 = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_pr40.npz")["pr"]
    qt_z = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_qtrivia.npz")
    Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
    qt_z.close()

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)

    arm_specs = {
        "A": dict(
            name=f"{args.tag}_A_ols_uniform32k",
            uniform_ch_per_layer=32768,
            smooth_var_frac=0.80,
            scale_mode="per_expert_ols",
            use_exact_obs_channels=False,
        ),
        "B": dict(
            name=f"{args.tag}_B_ols_natvf{int(round(args.smooth_var_frac * 1000))}",
            uniform_ch_per_layer=None,
            smooth_var_frac=float(args.smooth_var_frac),
            scale_mode="per_expert_ols",
            use_exact_obs_channels=False,
        ),
        "C": dict(
            name=f"{args.tag}_C_ols_exactobs32k",
            uniform_ch_per_layer=32768,
            smooth_var_frac=0.80,
            scale_mode="per_expert_ols",
            use_exact_obs_channels=True,
        ),
    }

    results: List[Dict[str, Any]] = []
    for ak in arm_list:
        if ak not in arm_specs:
            raise ValueError(f"Unknown arm {ak!r}; choose from A, B")
        spec = arm_specs[ak]
        aname = spec["name"]
        ckpt_dir = (CKPT_ROOT / aname) if args.save_arms else None
        print(f"\n==================== STAGE 2 ARM {ak}: {aname} ====================", flush=True)
        student_mlps, meta = build_purified_target_core(
            e,
            parent_mlps,
            pr_40=pr_40,
            Q_trivia_list=Q_list,
            vault_key=args.vault,
            pr_min=0.0,
            rel_pr_min=0.0,
            uniform_ch_per_layer=spec["uniform_ch_per_layer"],
            smooth_var_frac=spec["smooth_var_frac"],
            min_ch_layer=8192,
            density_gu=0.40,
            density_dn=0.65,
            tok_weight_mode="leverage",
            leverage_beta=0.35,
            max_vault_tokens=args.max_tokens,
            scale_mode=spec["scale_mode"],
            use_exact_obs_channels=bool(spec.get("use_exact_obs_channels", False)),
            save_ckpt_dir=ckpt_dir,
            return_expert_stats=False,
        )

        cal = measure_tool_trust_calibration_logits(e)
        micro = run_3axis_microscope(e, tag=aname, verbose=True)
        triv = eval_heldout_trivia_leakage(e, tag=aname, verbose=True)
        v12 = run_caveman_v2_continuous(
            e,
            tag=aname,
            model_label=aname,
            enable_mtp_tail=False,
            save_report=True,
            verbose=True,
        )
        v12_audit = audit_real_v12_passes(v12)

        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{aname}] ---", flush=True)
        for ex in v12_audit["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(
                f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}",
                flush=True,
            )
            if not ex["passed"]:
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)
                print(f"      think: {ex['last_think_tail']!r}", flush=True)

        rec = dict(
            arm=ak,
            name=aname,
            ckpt_dir=(str(ckpt_dir) if ckpt_dir is not None else None),
            total_B=meta["total_B"],
            moe_B=meta["moe_B"],
            total_keep_ch=meta["total_keep_ch"],
            mean_rel_post=meta["mean_rel_post"],
            micro_total=micro["total"],
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            calibration=cal,
            trivia=triv,
            v12_summary=v12.get("summary"),
            v12_audit=v12_audit,
            build_meta=meta,
        )
        results.append(rec)

        # Free student MLPs cleanly before next arm
        for li in range(N_LAYERS):
            e.model.model.layers[li].mlp = parent_mlps[li]
        del student_mlps
        gc.collect()
        mx.clear_cache()

    RUN6B_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RUN6B_OUT_DIR / f"{args.tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=args.tag,
                wall_s=round(time.monotonic() - t_start, 2),
                results=results,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Stage 2 Core 6B A/B] Done in {time.monotonic() - t_start:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
