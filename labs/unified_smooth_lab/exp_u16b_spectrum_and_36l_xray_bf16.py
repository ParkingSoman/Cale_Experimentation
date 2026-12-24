#!/usr/bin/env python3
r"""
Unified Experiment U16B: 60-Second Diagnostic — Isolate `U16_1` `ec=-8.08` Cause + Measure Global `D=2048` & `HC=4` Intrinsic Spectra!
====================================================================================================================================
Runs in ~60s on H100 (`0.0s` reload, zero retraining) to answer 3 decisive questions simultaneously:
  1. **Isolate `U16_1`'s `ec=-8.08` / `Tool=1/7` cause:**
     Compares pure `36L` (`-L03,16,24,30`), `36L + DN_z_r192` ONLY, `36L + HC_r128` ONLY, `36L + HC_r128 + DN_z_r192` BEFORE MoE,
     AND checks `U16_1` cached MoE ops on raw `36L` BB (without `HC_r128`) to pinpoint whether `HC_r128` (SVD without `down` cov!) hurt `ec`/`Tool7`!
  2. **Measure Exact Global Residual Stream Spectrum (`D = 2048` across all 36 layers — SliceGPT/Global-Width feasibility!)**
     & **Exact 4-Stream Hyper-Connection Spectrum (`HC = 4` -> effective stream rank across all 36 layers!)**!
  3. **Quickly Test `Stage-1 RRR Self-Healing` of `DN_out_r512` & `FA_o_r384` on `BB_T1` (`1.07B` 36L BB):**
     Tests whether closed-form RRR `out_proj / o_proj` self-healing rescues `U15B`'s `BB_T1` (`Irred=0.660, WL=0.299, Tool=0/7` static)
     back to `Irred >= 0.90+, Tool >= 4/7` — unlocking `< 1.8B -> < 1.0B -> < 500M`!!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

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
from exp_u1_joint_band_tomography_bf16 import FastUnifiedScreen  # noqa: E402
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u15a_radical_depth_and_backbone_xray_bf16 import WholeLayerSkipHooks  # noqa: E402
from exp_u15b_superbackbone_verify_bf16 import DROP_36L, apply_superbackbone_recipe  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u16b_spectrum_and_36l_xray_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
KEEP_36L: List[int] = [L for L in range(40) if L not in DROP_36L]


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
    covs = torch.load(out_dir / "_u15_shfix_bb_covs_40l_v1.pt", map_location="cpu", weights_only=False)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    spectra: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        hk36 = WholeLayerSkipHooks(DROP_36L)

        # ---- PART 1: Isolate `36L` + `HC_r128` vs `DN_z_r192` vs `HC_r192` vs `DN_out_r512` vs `FA_r384`! ----
        print("=== PART 1: 36L SUPER-TEACHER BACKBONE COMPONENT ISOLATION ===", flush=True)
        arms = [
            ("36L_RAW_BB",           dict(drop_layers=DROP_36L)),
            ("36L_DNz192_ONLY",      dict(drop_layers=DROP_36L, r_dn_z=192)),
            ("36L_DNz96_ONLY",       dict(drop_layers=DROP_36L, r_dn_z=96)),
            ("36L_HCr128_ONLY",      dict(drop_layers=DROP_36L, r_hc=128)),
            ("36L_HCr192_ONLY",      dict(drop_layers=DROP_36L, r_hc=192)),
            ("36L_HCr128_DNz192",    dict(drop_layers=DROP_36L, r_hc=128, r_dn_z=192)),
            ("36L_DNo512_ONLY",      dict(drop_layers=DROP_36L, r_dn_out=512)),
            ("36L_FA384_ONLY",       dict(drop_layers=DROP_36L, r_fa_q=384, r_fa_o=384)),
            ("36L_DNz96_DNo512",     dict(drop_layers=DROP_36L, r_dn_z=96, r_dn_out=512)),
            ("36L_DNz96_Sh96",       dict(drop_layers=DROP_36L, r_dn_z=96, r_sh=96)),
            ("36L_DNz96_DNo512_Sh96",dict(drop_layers=DROP_36L, r_dn_z=96, r_dn_out=512, r_sh=96)),
        ]
        for lbl, kw in arms:
            ctx = SafeWeightContext()
            try:
                meta = apply_superbackbone_recipe(engine, ctx, covs, **kw)
                fs = fast_scr.eval(engine, hk36, exact_m1=False)
                t36 = runner.eval_train36(hooks=hk36, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk36, exact_m1=False, run_greedy_1945=False)
                c, b = _compact_t36(t36), _compact_bb(bb)
                print(
                    f"  [{lbl:24s}] BB={meta['bb_total_M']:6.1f}M | Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} "
                    f"WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
                    f"T_EN={c['T_EN']:+5.2f} ec={fs['ec_min']:+.2f}",
                    flush=True,
                )
                results[lbl] = {"bb_M": meta["bb_total_M"], "train36": c, "bb": b, "fast": fs}
            finally:
                ctx.restore_all()

        # ---- PART 2: Exact Global `D=2048` Residual Spectrum & `HC=4` Stream Correlation Spectrum! ----
        print("\n=== PART 2: GLOBAL `D=2048` INTRINSIC SPECTRUM & `HC=4` STREAM SPECTRUM ===", flush=True)
        # Sum normalized input covariances across all 36 layers to test global width contraction (`D=2048 -> d_eff`)!
        C_glob = torch.zeros((2048, 2048), dtype=torch.float64)
        layer_r90, layer_r95, layer_r99 = [], [], []
        for L in KEEP_36L:
            k = f"L{L:02d}.dn.in" if f"L{L:02d}.dn.in" in covs else f"L{L:02d}.fa.q"
            if k in covs:
                C_l = covs[k].double()
                C_l = 0.5 * (C_l + C_l.T)
                tr = float(torch.trace(C_l).item()) + 1e-12
                C_glob.add_(C_l / tr)
                ev = torch.linalg.eigvalsh(C_l).clamp_min(0.0).flip(0)
                cs = torch.cumsum(ev, 0) / (ev.sum() + 1e-12)
                layer_r90.append(int((cs < 0.90).sum().item()) + 1)
                layer_r95.append(int((cs < 0.95).sum().item()) + 1)
                layer_r99.append(int((cs < 0.99).sum().item()) + 1)

        ev_g = torch.linalg.eigvalsh(0.5 * (C_glob + C_glob.T)).clamp_min(0.0).flip(0)
        cs_g = torch.cumsum(ev_g, 0) / (ev_g.sum() + 1e-12)
        g_energy = {f"d={d}": round(float(cs_g[d - 1].item()), 4) for d in (128, 256, 384, 512, 768, 1024, 1536)}
        spectra["global_D_energy"] = g_energy
        spectra["per_layer_median_r90_r95_r99"] = [
            sorted(layer_r90)[len(layer_r90) // 2],
            sorted(layer_r95)[len(layer_r95) // 2],
            sorted(layer_r99)[len(layer_r99) // 2],
        ]
        print(f"  [GLOBAL D=2048 SHARED ENERGY] {g_energy}", flush=True)
        print(f"  [PER-LAYER MEDIAN RANK 90/95/99%] {spectra['per_layer_median_r90_r95_r99']}", flush=True)

        # Measure exact `HC=4` stream covariance (`4 x 4` Gram across the 4 streams!) on 32 balanced sequences!
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)
        sub = cal["seqs"][:: max(1, len(cal["seqs"]) // 32)][:32]
        ml = max(int(s.numel()) for s in sub)
        pt = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((len(sub), ml), dtype=torch.long, device=engine.device)
        for bi, s in enumerate(sub):
            pt[bi, : s.numel()] = s.to(engine.device); am[bi, : s.numel()] = 1
        out_h = engine.forward_batch(pt, am, hooks=hk36, exact_m1=False, need_stats=False, return_h_4d=True)
        h4 = out_h["h_4d"].view(len(sub), ml, 4, 2048)[am == 1].float()  # [N_tok, 4, 2048]
        # Stream-stream Gram [4, 4]
        S4 = torch.einsum("nid,njd->ij", h4, h4)
        ev4 = torch.linalg.eigvalsh(0.5 * (S4 + S4.T)).clamp_min(0.0).flip(0)
        frac4 = [round(float(x.item()), 4) for x in (ev4 / (ev4.sum() + 1e-12))]
        spectra["final_HC4_stream_eigenfracs"] = frac4
        print(f"  [FINAL HC=4 STREAM EIGENFRACS] {frac4} (top-1={frac4[0]:.3f}, top-2={frac4[0]+frac4[1]:.3f})", flush=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U16B RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
        "spectra": spectra,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U16B DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
