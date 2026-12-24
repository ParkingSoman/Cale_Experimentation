#!/usr/bin/env python3
r"""
Unified Experiment U21: High-MoE `< 3.00B` Super-Core Breakthrough (`36L` `1.92B` MoE vs `32L` `1.85B` MoE Pure BF16!)
=======================================================================================================================
Directly attacks the ONE remaining bottleneck of our `U17D_1` (`2.96B`, `Irred=0.789, WL=0.439, OB=0.927, Soc=3/6`) champion:
  - In `U17D_1`, `1.385B` went to the backbone (`DN_qkv` alone ate `453M` raw!), leaving `1.58B` (`43.7M/L`) for MoE
    (`E=128` early, `E=64` late -> `m_drop=0.41`, capping `AR_p=0.336` and `Arith=2/8`).
  - Meanwhile `U15A` proved `DN_qkv_r1024/1280` is nearly lossless (saves `120–189M` without touching `DN.out_proj`,
    `FullAttn`, or `ShExp`!) and `32L` (`m <= 1`) saves 4 more layers (`-165M` BB).
  - Reinvesting those backbone savings directly into **Full-256 `A2` MoE (`1.85B–1.92B` MoE -> `53–58M/L`, BIGGER per-layer
    MoE than `U12_1` which hit `Arith=6/8, Soc=4/6 [All=5/9]`!)** while keeping `DN.out_proj`, `FullAttn`, and `ShExp`
    **100% UNTOUCHED** and exporting **`0.000%`-error `core_bpe_raw 32K`** (with `assistant`=74455 protected!):
      - **Arm 1 (`U21_1_36L_HighMoE_Sub3B`, `~2.97B < 3.00B`):** `36L` (`Irred=0.991` Super-Teacher!), `DN_qkv_r1024`,
        `HC_r96` (on-policy `8192`-cov), `DN_z_r128`, UNTOUCHED `DN_out`/`FullAttn`/`ShExp` (`~1.05B` BB!) + **`~1.92B` MoE (`53.3M/L`!)**!
      - **Arm 2 (`U21_2_32L_HighMoE_Sub3B`, `~2.97B < 3.00B`):** `32L` (`m <= 1`, `Irred=0.937`!), `DN_qkv_r1280`,
        `HC_r128` (on-policy `8192`-cov), `DN_z_r192`, UNTOUCHED `DN_out`/`FullAttn`/`ShExp` (`~1.12B` BB!) + **`~1.85B` MoE (`57.8M/L`!)**!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, atomic_json_save, enforce_exact_det  # noqa: E402
from exp_u1_joint_band_tomography_bf16 import FastUnifiedScreen, run_batched_live_audit  # noqa: E402
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from exp_u16_36l_selfhealing_sub3b_sub2b_bf16 import (  # noqa: E402
    DROP_36L,
    DROP_SH_LAYERS,
    KEEP_36L,
    DepthPrunedCorePluginHooks,
)
from exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16 import SH_SCALES_STAB  # noqa: E402
from exp_u18_radical_r4_ladder_1b_500m_250m_100m_bf16 import run_r4_composed_2stage_cascade  # noqa: E402
from exp_u20_32l_untouched_attn_pareto_sub1p8b_sub1p4b_sub1b_bf16 import DROP_32L, KEEP_32L  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u21_highmoe_supercore_sub3b_bf16"


def _build_u21_schedule(keep_layers: List[int], mode: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    if mode == "36l_highmoe":
        # Exact `1,817M` MoE + `1,147M` BB = `2.964B < 3.00B` (`E=160` heart + `E=96,C=96` late arith anchors!)
        for L in keep_layers:
            if L <= 5:
                e_s[L], c_s[L] = 160, 48
            elif L <= 19:
                e_s[L], c_s[L] = 160, 56
            elif L <= 25:
                e_s[L], c_s[L] = 112, 64
            elif L in (27, 28, 31, 35, 39):
                e_s[L], c_s[L] = 96, 96
            else:
                e_s[L], c_s[L] = 64, 64
        return e_s, c_s, 512, 192
    if mode == "32l_highmoe":
        # Exact `1,831M` MoE + `1,145M` BB = `2.976B < 3.00B` (`E=176,C=64` heart + `E=96,C=80` late arith anchors!)
        for L in keep_layers:
            if L <= 5:
                e_s[L], c_s[L] = 160, 56
            elif L <= 19:
                e_s[L], c_s[L] = 176, 64
            elif L <= 25:
                e_s[L], c_s[L] = 128, 64
            elif L in (27, 28, 31, 35, 39):
                e_s[L], c_s[L] = 96, 80
            else:
                e_s[L], c_s[L] = 64, 48
        return e_s, c_s, 512, 192
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u13b.U13_DOMAIN_BUDGET)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)

        def _eval_arm(label: str, hk: DepthPrunedCorePluginHooks, total_B: float, diag: Dict[str, Any]) -> None:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:30s}] Tot={total_B:5.3f}B ({diag['keep_L']}L) | relM={diag['mean_rel_moe']:.3f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[label] = {"total_B": round(total_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = run_batched_live_audit(engine, hk, label)
            ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
            for oid, r in ood_audits[label]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:120]!r}", flush=True)
            for sid in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
                sr = live_audits[label]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:110]!r}", flush=True)

        arms = [
            {
                "label": "U21_1_36L_HighMoE_Sub3B",
                "ckpt": "u21_1_36l_highmoe_supercore_sub3b_bf16.safetensors",
                "keep": KEEP_36L, "drop": DROP_36L, "sched": "36l_highmoe",
                "r_hc": 96, "r_dn_z": 128, "r_dn_qkv": 1024, "r_dn_out": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
            {
                "label": "U21_2_32L_HighMoE_Sub3B",
                "ckpt": "u21_2_32l_highmoe_supercore_sub3b_bf16.safetensors",
                "keep": KEEP_32L, "drop": DROP_32L, "sched": "32l_highmoe",
                "r_hc": 128, "r_dn_z": 192, "r_dn_qkv": 1280, "r_dn_out": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
        ]

        for sp in arms:
            lbl = sp["label"]
            e_s, c_s, f_sh, r0_w0 = _build_u21_schedule(sp["keep"], sp["sched"])
            print(f"\n=== {lbl} ({len(sp['keep'])}L, UNTOUCHED DN_out/FullAttn/ShExp + HIGH MoE!) ===", flush=True)
            bb_ctx = SafeWeightContext()
            ops_g: Dict[int, nn.Module] = {}
            try:
                ops, sh_ov, bbf, _G_hf, diag = run_r4_composed_2stage_cascade(
                    engine, cal, bb_ctx, keep_layers=sp["keep"], mlp_mode="hybrid_a2",
                    e_schedule=e_s, c_schedule=c_s, F_sh=f_sh, r0_w0=r0_w0,
                    r_hc=sp["r_hc"], r_dn_z=sp["r_dn_z"], r_dn_out=sp["r_dn_out"],
                    r_dn_qkv=sp["r_dn_qkv"], r_fa_q=sp["r_fa_q"], r_fa_o=sp["r_fa_o"], r_fa_kv=0, r_sh=0,
                )
                gc.collect(); torch.cuda.empty_cache()

                man = export_standalone_rcm_bf16(
                    engine, ops, out_dir / sp["ckpt"],
                    vocab_mode="core_bpe_raw", v_sub_target=32768,
                    dn_lr_factors=bbf["dn_lr"], fa_lr_factors=bbf["fa_lr"],
                    hc_lr_factors=bbf["hc_lr"], sh_lr_factors=bbf["sh_lr"],
                    shared_expert_down_overrides=sh_ov, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                    keep_layers=sp["keep"],
                    manifest_extra={"source_arm": lbl, "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
                )
                ops_g = {L: o.to(engine.device) for L, o in ops.items()}
                hk = DepthPrunedCorePluginHooks(lbl, engine, core_ops=ops_g, skip_layers=sp["drop"])
                _eval_arm(lbl, hk, float(man["total_B"]), diag)
                results[lbl]["export_manifest"] = {
                    k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                }
            finally:
                bb_ctx.restore_all()
                for L in list(ops_g.keys()):
                    ops_g[L].cpu()
                del ops_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U21 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U21 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
