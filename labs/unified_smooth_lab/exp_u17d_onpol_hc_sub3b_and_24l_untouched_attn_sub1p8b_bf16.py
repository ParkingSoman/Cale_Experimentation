#!/usr/bin/env python3
r"""
Unified Experiment U17D: Definitive Milestone-1 (`2.96B`) & Depth-First Untouched-Attn Milestone-2A (`1.79B`)!
==============================================================================================================
Synthesizes EVERY proven physical law from U16–U17C:
  1. `U16_1` (`2.96B`, UNTOUCHED `DN_out`, blind `HC_r128`) hit `Irred=0.739, OB=0.892, AR=0.662, OOD6 PASS`.
  2. `U17` / `U17B` / `U17C` proved:
       - NEVER compress `DN_out` when `HC` can take the cut instead (`DN_out` carries `OB` & `AR`: `0.892 vs 0.475`!).
       - NEVER use `cov=None` on `HC` or `DN/FA` (`U17C` `cov=None` crashed `1.79B` to `0.180`, whereas on-policy
         ridge-regularized covariance cuts `rel_attn` 4.2x!).
  3. **Arm 1 (`U17D_1_36L_OnPolHC_Sub3B`, `2.961B < 3.00B` — TRUE MILESTONE 1 CHAMPION!):**
     `36L`, **UNTOUCHED `DN_out`, `DN_qkv`, `FullAttn`, `ShExp`**, **On-Policy `8192`-cov `HC_r128`** (curing
     `U16_1`'s blind-HC flaw!) + **On-Policy `DN_z_r192`** + `1.58B` Full-256 `A2` MoE + `128K/r512` `core_bpe_lr`!
  4. **Arm 2 (`U17D_2_24L_UntouchedAttn_Sub1p8B`, `~1.78B < 2.00B` — DEPTH-FIRST BREAKTHROUGH!):**
     **`24L` (`ALL 9 FA + 15 DN`, R4 absorbs 12 DN layers!)**, **100% UNTOUCHED `DN_out`, `DN_qkv`, `FullAttn`, `ShExp`**,
     **On-Policy `8192`-cov `HC_r128`** + **On-Policy `DN_z_r192`** (`~0.94B` BB!) + **`0.84B` Full-256 `A2` MoE (`35M/L`!!)**
     + `128K/r512` `core_bpe_lr`!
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
    build_u16_schedule,
)
from exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16 import SH_SCALES_STAB  # noqa: E402
from exp_u18_radical_r4_ladder_1b_500m_250m_100m_bf16 import (  # noqa: E402
    FA_9_LAYERS,
    compute_36l_layer_sensitivity,
    run_r4_composed_2stage_cascade,
    select_optimal_spine,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u17d_onpol_hc_sub3b_and_24l_untouched_attn_sub1p8b_bf16"


def _build_24l_sub1p8b_schedule(keep_24l: List[int]) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    """~820M Full-256 A2 MoE across 24 layers (`34.2M/layer` — nearly U16_1's per-layer MoE density inside 1.78B!)"""
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    for L in keep_24l:
        if L <= 5:
            e_s[L], c_s[L] = 128, 72
        elif L <= 19:
            e_s[L], c_s[L] = 128, 72
        elif L <= 25:
            e_s[L], c_s[L] = 96, 80
        else:
            e_s[L], c_s[L] = 64, 128
    return e_s, c_s, 512, 192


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
        sens = compute_36l_layer_sensitivity(engine, cal, max_seqs=32)
        keep_24l = select_optimal_spine(sens, 24, keep_fa_list=FA_9_LAYERS, must_keep=(0, 1, 39), max_gap=2)
        print(f"  [U17D 24L SPINE] {keep_24l}", flush=True)

        def _eval_arm(label: str, hk: DepthPrunedCorePluginHooks, total_B: float, diag: Dict[str, Any]) -> None:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:32s}] Tot={total_B:5.3f}B ({diag['keep_L']}L) | relM={diag['mean_rel_moe']:.3f} | "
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

        e1, c1, f1, r1 = build_u16_schedule("36l_sub3b", KEEP_36L)
        e2, c2, f2, r2 = _build_24l_sub1p8b_schedule(keep_24l)

        arms = [
            {
                "label": "U17D_1_36L_OnPolHC_Sub3B",
                "ckpt": "u17d_1_36l_onpol_hc_milestone1_sub3b_bf16.safetensors",
                "keep": KEEP_36L, "e": e1, "c": c1, "f": f1, "r0": r1,
                "r_hc": 128, "r_dn_z": 192, "r_dn_out": 0, "r_dn_qkv": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
            {
                "label": "U17D_2_24L_UntouchedAttn_Sub1p8B",
                "ckpt": "u17d_2_24l_untouched_attn_sub1p8b_bf16.safetensors",
                "keep": keep_24l, "e": e2, "c": c2, "f": f2, "r0": r2,
                "r_hc": 128, "r_dn_z": 192, "r_dn_out": 0, "r_dn_qkv": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
        ]

        for sp in arms:
            lbl = sp["label"]
            keep_l = sp["keep"]
            skip_l = [L for L in range(40) if L not in set(keep_l)]
            print(f"\n=== {lbl} ({len(keep_l)}L, UNTOUCHED DN_out + FullAttn, On-Policy 8192-cov HC_r128!) ===", flush=True)
            bb_ctx = SafeWeightContext()
            ops_g: Dict[int, nn.Module] = {}
            try:
                ops, sh_ov, bbf, G_hfin, diag = run_r4_composed_2stage_cascade(
                    engine, cal, bb_ctx, keep_layers=keep_l, mlp_mode="hybrid_a2",
                    e_schedule=sp["e"], c_schedule=sp["c"], F_sh=sp["f"], r0_w0=sp["r0"],
                    r_hc=sp["r_hc"], r_dn_z=sp["r_dn_z"], r_dn_out=sp["r_dn_out"],
                    r_dn_qkv=sp["r_dn_qkv"], r_fa_q=sp["r_fa_q"], r_fa_o=sp["r_fa_o"], r_fa_kv=0, r_sh=0,
                )
                gc.collect(); torch.cuda.empty_cache()

                man = export_standalone_rcm_bf16(
                    engine, ops, out_dir / sp["ckpt"],
                    vocab_mode="core_bpe_lr", v_sub_target=128000,
                    core_bpe_lr_rank=512, lm_cov_hfin=G_hfin.to(engine.device),
                    dn_lr_factors=bbf["dn_lr"], fa_lr_factors=bbf["fa_lr"],
                    hc_lr_factors=bbf["hc_lr"], sh_lr_factors=bbf["sh_lr"],
                    shared_expert_down_overrides=sh_ov, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                    keep_layers=keep_l,
                    manifest_extra={"source_arm": lbl, "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
                )
                ops_g = {L: o.to(engine.device) for L, o in ops.items()}
                hk = DepthPrunedCorePluginHooks(lbl, engine, core_ops=ops_g, skip_layers=skip_l)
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
        print(f"[U17D RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "keep_24l": keep_24l,
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U17D DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
