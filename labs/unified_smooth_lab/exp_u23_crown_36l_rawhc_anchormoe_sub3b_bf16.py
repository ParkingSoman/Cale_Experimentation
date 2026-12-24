#!/usr/bin/env python3
r"""
Unified Experiment U23: THE CROWN JEWEL `< 3.00B` SUPER-CORE (`36L` Raw-HC + `DN_z_r192` + Anchor-Weighted `F_sh=768` MoE!)
=============================================================================================================================
Unifies our TWO best `< 3.00B` breakthroughs from the overnight sweep:
  1. From `U22_2` (`2.904B`, ALL-TIME `< 3B` RECORD `Irred=0.830, WL=0.523, OB=0.966, EOS=1.000`!):
       - `36L` (`DROP_36L = [3, 16, 24, 30]`)
       - **100% BIT-EXACT UNTOUCHED `HC` (`r_hc=0`)** + **100% UNTOUCHED `DN_qkv`, `DN_out`, `FullAttn`, `ShExp`**
       - ONLY `DN_z_r192` (which `U16B` proved preserves `Irred=0.950, WL=0.853, OB=0.998, AR=1.000`!)
       - **`0.000%`-error `core_bpe_raw 32K`** (with chat role tokens `assistant=74455` protected!)
  2. From `U17D_1` (`2.961B`, `AR=0.336, Soc=3/6 [All=4/9], GLk=0/13`!):
       - **`F_sh=768, r0_w0=192`** (instead of `U22_2`'s `F_sh=512`!)
       - **Exact proven reasoning/arithmetic anchor allocation:** `L00/04` (`E=144,C=72`), `L23/25` (`E=88,C=72`),
         **`L28/31/33/39` (`E=64, C=128` — 2.5x wider late arithmetic neurons than `U22_2`!)**,
         `L26/27/29/32/36` (`E=64, C=72`) — using the `+96M` budget `U22_2` left unused (`2.904B -> 2.971B < 3.000B`)!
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
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u23_crown_36l_rawhc_anchormoe_sub3b_bf16"


def _build_u23_crown_schedule(keep_layers: List[int]) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    """1533.5M BB+Voc + 1437.2M Core = 2.9707B < 3.000B!"""
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    for L in keep_layers:
        if L <= 5:
            e_s[L], c_s[L] = 144, (72 if L in (0, 4) else (48 if L == 2 else (32 if L == 1 else 48)))
        elif L <= 19:
            e_s[L], c_s[L] = 104, (56 if L in (6, 7, 8, 9, 13, 14, 15, 18, 19) else 40)
        elif L <= 25:
            e_s[L], c_s[L] = 88, (72 if L in (23, 25) else 48)
        else:
            e_s[L], c_s[L] = 64, (128 if L in (28, 31, 33, 39) else (72 if L in (26, 27, 29, 32, 36) else 48))
    return e_s, c_s, 768, 192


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

    lbl = "U23_CROWN_36L_RawHC_AnchorMoE_Sub3B"
    ckpt_name = "u23_crown_36l_rawhc_anchormoe_sub3b_bf16.safetensors"

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)

        e_s, c_s, f_sh, r0_w0 = _build_u23_crown_schedule(KEEP_36L)
        print(f"\n=== {lbl} (36L, r_hc=0 [100% RAW HC!], r_dn_z=192, F_sh={f_sh}, Anchor-Weighted MoE!) ===", flush=True)
        bb_ctx = SafeWeightContext()
        ops_g: Dict[int, nn.Module] = {}
        try:
            ops, sh_ov, bbf, _G_hf, diag = run_r4_composed_2stage_cascade(
                engine, cal, bb_ctx, keep_layers=KEEP_36L, mlp_mode="hybrid_a2",
                e_schedule=e_s, c_schedule=c_s, F_sh=f_sh, r0_w0=r0_w0,
                r_hc=0, r_dn_z=192, r_dn_out=0,
                r_dn_qkv=0, r_fa_q=0, r_fa_o=0, r_fa_kv=0, r_sh=0,
            )
            gc.collect(); torch.cuda.empty_cache()

            man = export_standalone_rcm_bf16(
                engine, ops, out_dir / ckpt_name,
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                dn_lr_factors=bbf["dn_lr"], fa_lr_factors=bbf["fa_lr"],
                hc_lr_factors=bbf["hc_lr"], sh_lr_factors=bbf["sh_lr"],
                shared_expert_down_overrides=sh_ov, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                keep_layers=KEEP_36L,
                manifest_extra={"source_arm": lbl, "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
            )
            ops_g = {L: o.to(engine.device) for L, o in ops.items()}
            hk = DepthPrunedCorePluginHooks(lbl, engine, core_ops=ops_g, skip_layers=DROP_36L)

            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            total_B = float(man["total_B"])
            print(
                f"  [VERDICT {lbl:35s}] Tot={total_B:5.3f}B ({diag['keep_L']}L) | relM={diag['mean_rel_moe']:.3f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[lbl] = {
                "total_B": round(total_B, 4),
                "diag": diag,
                "train36": c,
                "bb": b,
                "fast": fs,
                "export_manifest": {
                    k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                },
            }
            live_audits[lbl] = run_batched_live_audit(engine, hk, lbl)
            ood_audits[lbl] = run_ood_unscripted_audit(engine, hk, lbl)
            for oid, r in ood_audits[lbl]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:120]!r}", flush=True)
            for sid in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
                sr = live_audits[lbl]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:110]!r}", flush=True)
        finally:
            bb_ctx.restore_all()
            for L in list(ops_g.keys()):
                ops_g[L].cpu()
            del ops_g; gc.collect(); torch.cuda.empty_cache()
    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U23 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", payload)
    print(f"\n[U23 CROWN DONE] Saved {PHASE_TAG}.json in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
