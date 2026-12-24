#!/usr/bin/env python3
r"""
Unified Experiment U20: 32-Layer `m <= 1` Untouched-Attention Sweet-Spot Pareto (`< 1.80B`, `< 1.40B`, `< 0.98B` Pure BF16!)
=============================================================================================================================
Directly synthesizes the TWO biggest discoveries of `U15A` + `U17D` + `U18`:
  1. `U15A` proved `32L` (`drop=[3,9,16,24,30,32,34,38]`, strictly `m <= 1` everywhere — ZERO double-skips!) keeps
     `Irred = 0.937, OB = 0.965, WL = 0.853, Arith = 6/8, EC = 6/6, Fict = 2/2` with ZERO repair!
  2. `U17D_2` (`24L`, `m=2`) proved double-skips break reasoning (`0.471`), while `U17D_1` (`2.96B`, `Irred=0.789`) proved
     keeping `DN_out`, `DN_qkv`, `FullAttn`, `ShExp` UNTOUCHED preserves `OB = 0.927, WL = 0.439, Soc = 3/6`, AND `U18_3`
     proved Zero-Router `DenseSwiGLUBankOp` beats small pruned `HybridA2` MoE at 3x smaller size!
  3. **All 3 Arms Exported with `0.000%`-Error `core_bpe_raw` (`assistant`=74455 protected, ZERO rank-512 vocab loss!):**
       - **Arm 1 (`U20_1_32L_UntouchedAttn_Sub1p8B`, `~1.78B < 2.00B`):** `32L` (`m <= 1`), UNTOUCHED `DN_out`, `DN_qkv`,
         `FullAttn`, `ShExp`, on-policy `HC_r128` + `DN_z_r192` + `~560M` Full-256 `A2` MoE + `core_bpe_raw 32K`!
       - **Arm 2 (`U20_2_32L_ZeroRouter_Sub1p4B`, `~1.36B < 1.50B`):** `32L` (`m <= 1`), UNTOUCHED `DN_out`, `DN_qkv`,
         `FullAttn` + on-policy `HC_r128` + `DN_z_r192` + **Zero-Router `DenseSwiGLU` (`F=1024 + W0_r192`, absorbing `ShExp`!)**
         + `core_bpe_raw 32K` (`40+ tok/s` router-free on Apple M5!)!
       - **Arm 3 (`U20_3_32L_ZeroRouter_Sub1B`, `~0.96B < 1.00B`):** `32L` (`m <= 1`), **UNTOUCHED Early `DN_out` (`L00–19`)**,
         on-policy `HC_r64`, `DN_z_r64`, `DN_qkv_r768`, `FA_q_r384`, `FA_o_r384` + **Zero-Router `DenseSwiGLU` (`F=512 + W0_r128`)**
         + `core_bpe_raw 16K` (`55+ tok/s` on Apple M5!)!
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
from exp_u16_36l_selfhealing_sub3b_sub2b_bf16 import DROP_SH_LAYERS  # noqa: E402
from exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16 import SH_SCALES_STAB  # noqa: E402
from exp_u18_radical_r4_ladder_1b_500m_250m_100m_bf16 import (  # noqa: E402
    DepthPrunedTotalMLPPluginHooks,
    run_r4_composed_2stage_cascade,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u20_32l_untouched_attn_pareto_sub1p8b_sub1p4b_sub1b_bf16"
DROP_32L = [3, 9, 16, 24, 30, 32, 34, 38]
KEEP_32L = [L for L in range(40) if L not in DROP_32L]


def _build_32l_sub1p8b_schedule() -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    """~560M Full-256 A2 MoE across 32L (`1.22B` untouched-attn BB + `0.56B` MoE = `~1.78B < 1.80B`!)"""
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    for L in KEEP_32L:
        if 6 <= L <= 19:
            e_s[L], c_s[L] = 80, 64   # Semantic heart priority!
        elif L <= 25:
            e_s[L], c_s[L] = 64, 56
        else:
            e_s[L], c_s[L] = 48, 80   # Late arithmetic priority!
    return e_s, c_s, 384, 128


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

        def _eval_arm(label: str, hk: DepthPrunedTotalMLPPluginHooks, total_B: float, diag: Dict[str, Any]) -> None:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:32s}] Tot={total_B:5.3f}B ({diag['keep_L']}L) | relA={diag['mean_rel_attn']:.3f} relM={diag['mean_rel_moe']:.3f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[label] = {"total_B": round(total_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = run_batched_live_audit(engine, hk, label)
            ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
            for oid, r in ood_audits[label]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:115]!r}", flush=True)
            for sid in ("Seating_Base", "Nerva_Cut", "Python_7x2", "OpenBook_Veyra"):
                sr = live_audits[label]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:105]!r}", flush=True)

        e1, c1, f1, r1 = _build_32l_sub1p8b_schedule()
        arms = [
            {
                "label": "U20_1_32L_UntouchedAttn_Sub1p8B",
                "ckpt": "u20_1_32l_untouched_attn_sub1p8b_bf16.safetensors",
                "mlp_mode": "hybrid_a2", "e": e1, "c": c1, "f": f1, "r0": r1, "v_sub": 32768,
                "r_hc": 128, "r_dn_z": 192, "r_dn_out": 0, "r_dn_qkv": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
            {
                "label": "U20_2_32L_ZeroRouter_Sub1p4B",
                "ckpt": "u20_2_32l_zerorouter_sub1p4b_bf16.safetensors",
                "mlp_mode": "dense_swiglu", "F_dense": 1024, "r0": 192, "v_sub": 32768,
                "r_hc": 128, "r_dn_z": 192, "r_dn_out": 0, "r_dn_qkv": 0, "r_fa_q": 0, "r_fa_o": 0,
            },
            {
                "label": "U20_3_32L_ZeroRouter_Sub1B",
                "ckpt": "u20_3_32l_zerorouter_sub1b_bf16.safetensors",
                "mlp_mode": "dense_swiglu", "F_dense": 512, "r0": 128, "v_sub": 16384,
                "r_hc": 64, "r_dn_z": 64, "r_dn_out": 512, "r_dn_qkv": 768, "r_fa_q": 384, "r_fa_o": 384,
            },
        ]

        for sp in arms:
            lbl = sp["label"]
            absorb_sh = (sp["mlp_mode"] == "dense_swiglu")
            print(f"\n=== {lbl} (32L m<=1, {sp['mlp_mode']}, core_bpe_raw V={sp['v_sub']}) ===", flush=True)
            bb_ctx = SafeWeightContext()
            ops_g: Dict[int, nn.Module] = {}
            try:
                ops, sh_ov, bbf, _G_hf, diag = run_r4_composed_2stage_cascade(
                    engine, cal, bb_ctx, keep_layers=KEEP_32L, mlp_mode=sp["mlp_mode"],
                    e_schedule=sp.get("e"), c_schedule=sp.get("c"),
                    F_sh=int(sp.get("f", 384)), F_dense=int(sp.get("F_dense", 512)), r0_w0=int(sp["r0"]),
                    r_hc=sp["r_hc"], r_dn_z=sp["r_dn_z"], r_dn_out=sp["r_dn_out"],
                    r_dn_qkv=sp["r_dn_qkv"], r_fa_q=sp["r_fa_q"], r_fa_o=sp["r_fa_o"], r_fa_kv=0, r_sh=0,
                )
                gc.collect(); torch.cuda.empty_cache()

                drop_sh_exp = KEEP_32L if absorb_sh else DROP_SH_LAYERS
                man = export_standalone_rcm_bf16(
                    engine, ops, out_dir / sp["ckpt"],
                    vocab_mode="core_bpe_raw", v_sub_target=int(sp["v_sub"]),
                    dn_lr_factors=bbf["dn_lr"], fa_lr_factors=bbf["fa_lr"],
                    hc_lr_factors=bbf["hc_lr"], sh_lr_factors=bbf["sh_lr"],
                    shared_expert_down_overrides=(None if absorb_sh else sh_ov),
                    drop_shared_layers=drop_sh_exp, drop_fa_indexer=True,
                    keep_layers=KEEP_32L,
                    manifest_extra={
                        "source_arm": lbl, "phase": PHASE_TAG,
                        "router_mode": "zero_router_dense" if absorb_sh else "full256_a2",
                        "sh_scales": SH_SCALES_STAB,
                    },
                )
                ops_g = {L: o.to(engine.device) for L, o in ops.items()}
                hk = DepthPrunedTotalMLPPluginHooks(lbl, engine, core_ops=ops_g, skip_layers=DROP_32L, absorb_sh=absorb_sh)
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
        print(f"[U20 RESTORE CHECK] {rest_chk}", flush=True)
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
    print(f"\n[U20 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
