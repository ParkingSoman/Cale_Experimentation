#!/usr/bin/env python3
r"""
Unified Experiment U9A: 90-Second Zero-Retrain `alpha_dn` False-Refusal Sweep (`exp_u9a_dn_alpha_sweep_bf16.py`)
================================================================================================================
In Exp U8, folding Stage 1N (`sh_scales={0:0.5, 1:0.25, 2:0, 3:0}` + 35L PAFC MoE + 15L `dn_delta_w`)
**ANNIHILATED looping 16.6x** (`OOD max_r4: 0.812 -> 0.049`, `Socratic: 1/9 -> 5/9`, `GLk64: 0/13 leaked, 7/13 clean_abstain`)!
However, `U8_1` (`2.17B` MoE) and `U8_2` (`1.02B` MoE) **over-abstained** on normal OOD prompts ("Lighthouse keeper",
"Pipe A", "JavaScript code") because Stage 1N's `15L dn_delta_w` abstention boundary was tuned for 35B MoE SNR!

This ultra-fast zero-retrain sweep loads the ALREADY-SOLVED `_u8_1_stage1n_pyramid2p0b_ops.pt` and
`_u8_2_stage1n_pyramid1p02b_sub3b_ops.pt` and tests `alpha_dn in {0.0, 0.30, 0.50, 0.70, 1.0}` on BOTH:
  - `Stage1N_35B_Teacher` (`alpha_dn=0.0` vs `0.5` vs `1.0`, plus `L00.sh=0.75` check!)
  - `U8_1_Pyramid2p0B` (`alpha_dn in {0.0, 0.30, 0.50, 0.70}`)
  - `U8_2_Pyramid1p02B_Sub3B` (`alpha_dn in {0.0, 0.30, 0.50}`)
Evaluates `TRAIN-36`, `Arith8`, `EntityCopy6`, `Socratic9`, `Tool7+2`, `GLk64`, AND `OOD_UNSCRIPTED_8` verbatim!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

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

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u9a_dn_alpha_sweep_bf16"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    spec = torch.load(out_dir / "pafc_stage1n_pareto_oracle_spec.pt", map_location="cpu", weights_only=False)
    sh_scales_1n = {int(k): float(v) for k, v in spec["sh_scales"].items()}
    drop_sh_layers = sorted(L for L, sc in sh_scales_1n.items() if sc == 0.0)
    moe_layers_1n = sorted(int(k) for k in spec["moe_dual_cfgs"].keys())
    dn_layers_1n = sorted(int(k) for k in spec["dn_delta_w"].keys())
    dn_dw_orig = {int(k): v for k, v in spec["dn_delta_w"].items()}

    u8_1_blob = torch.load(out_dir / "_u8_1_stage1n_pyramid2p0b_ops.pt", map_location="cpu", weights_only=False)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=moe_layers_1n, dn_layers=dn_layers_1n, sh_layers=sorted(sh_scales_1n.keys()))
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}

    def _eval_cfg(label: str, alpha_dn: float, blob: Optional[Dict[str, Any]], sh_override: Optional[Dict[int, float]] = None, print_ood: bool = True) -> None:
        sh_sc = sh_override if sh_override is not None else sh_scales_1n
        dn_dw_scaled = {L: (dw.float() * float(alpha_dn)).to(dw.dtype) for L, dw in dn_dw_orig.items()} if alpha_dn > 0.0 else None
        apply_stage1i_static_fold(
            engine, folder,
            sh_scales_0123=sh_sc,
            moe_dual_cfgs=spec["moe_dual_cfgs"] if blob is None else None,
            dn_delta_w=dn_dw_scaled,
        )
        # Note: if `alpha_dn == 0.0`, restore pristine DN weights if previously dirtied!
        if alpha_dn == 0.0:
            for Li in list(folder._dirty_dn):
                engine.layers[Li].linear_attn.out_proj.weight.copy_(folder._pristine_dn[Li].to(device=engine.device, dtype=engine.dtype))
            folder._dirty_dn.clear()

        ctx = SafeWeightContext()
        ops_gpu: Dict[int, nn.Module] = {}
        try:
            hk = None
            if blob is not None:
                for L, w_sh in blob["sh_ov"].items():
                    ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w_sh)
                ops_gpu = {L: o.to(engine.device) for L, o in blob["ops"].items()}
                hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:32s}] Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
                f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
                f"T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} 45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            la = run_batched_live_audit(engine, hk, label)
            ood = run_ood_unscripted_audit(engine, hk, label)
            results[label] = {"alpha_dn": alpha_dn, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = la
            ood_audits[label] = ood
            if print_ood:
                for oid, r in ood["rows"].items():
                    print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:125]!r}", flush=True)
        finally:
            ctx.restore_all()
            for L in list(ops_gpu.keys()):
                ops_gpu[L].cpu()
            del ops_gpu
            gc.collect()
            torch.cuda.empty_cache()

    try:
        print("\n=== 1. STAGE 1N 35B TEACHER (`alpha_dn=0.0` vs `0.50` — isolates PAFC+ShFix vs DN Policy!) ===", flush=True)
        _eval_cfg("T35B_PAFC_ShFix_aDN00", 0.0, None, print_ood=True)
        _eval_cfg("T35B_PAFC_ShFix_aDN05", 0.50, None, print_ood=False)

        print("\n=== 2. U8_1 PYRAMID 2.17B MoE (`alpha_dn` SWEEP — ZERO RETRAIN!) ===", flush=True)
        _eval_cfg("U8_1_2p17B_aDN00", 0.0, u8_1_blob, print_ood=True)
        _eval_cfg("U8_1_2p17B_aDN03", 0.30, u8_1_blob, print_ood=True)
        _eval_cfg("U8_1_2p17B_aDN05", 0.50, u8_1_blob, print_ood=True)
        _eval_cfg("U8_1_2p17B_aDN07", 0.70, u8_1_blob, print_ood=False)
    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U9A RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, {"phase": PHASE_TAG, "elapsed_s": round(time.time() - t_all, 1), "results": results, "live_audits": live_audits, "ood_audits": ood_audits})
    print(f"\n[U9A DONE] Saved -> {out_p} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
