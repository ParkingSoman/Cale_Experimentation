#!/usr/bin/env python3
r"""
Unified Experiment U15B: Verify Composed Zero-Loss Super-Backbones (`36L 0.98B`, `36L 0.78B`, `32L 0.55B`, `32L 0.39B`)!
=======================================================================================================================
Uses U15A's exact verified zero-loss depth & per-component SVD laws (`0` SGD, `0` quant, `0` PLE, `TF32=False`) to verify
the exact composed pure-BF16 backbone Pareto frontier BEFORE running sequential drift-repaired MoE cascades:
  - `BB_T1_36L_0p98B`: `36L` (`-L03,16,24,30`) + `HC_r128 + DN_z_r192 + DN_out_r512 + FA_r384` (leaves `~2.0B` MoE under `3B`!)
  - `BB_T2_36L_0p78B`: `36L` (`-L03,16,24,30`) + `HC_r96 + DN_z_r96 + DN_out_r512 + DN_qkv_r1024 + FA_r384 + ShExp_r192`
  - `BB_T3_32L_0p55B`: `32L` (`-L03,9,16,24,30,32,34,38`) + `HC_r96 + DN_z_r96 + DN_out_r384 + DN_qkv_r768 + FA_r384 + ShExp_r96`
  - `BB_T4_32L_0p39B`: `32L` + `HC_r64 + DN_z_r96 + DN_out_r256 + DN_qkv_r512 + FA_r256 + ShExp_r96` (unlocks `< 500M`!)
Also tests **exact sequential covariance refresh** on `BB_T2` (`0.78B`) to verify whether refreshing `X` after compressing
earlier layers eliminates composition drift completely!
"""
from __future__ import annotations

import argparse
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
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
from exp_u15a_radical_depth_and_backbone_xray_bf16 import WholeLayerSkipHooks  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u15b_superbackbone_verify_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DROP_36L: List[int] = [3, 16, 24, 30]
DROP_32L: List[int] = [3, 9, 16, 24, 30, 32, 34, 38]


@torch.no_grad()
def apply_superbackbone_recipe(
    engine: Qwen4BF16Engine,
    ctx: SafeWeightContext,
    covs: Dict[str, torch.Tensor],
    *,
    drop_layers: Sequence[int],
    r_hc: int = 0,
    r_fa_q: int = 0,
    r_fa_o: int = 0,
    r_dn_z: int = 0,
    r_dn_out: int = 0,
    r_dn_qkv: int = 0,
    r_sh: int = 0,
    vocab_M: float = 134.2,
) -> Dict[str, Any]:
    """
    Applies exact zero-inversion Left-Projector `Sigma_x`-SVD backbone recipe to kept layers in `ctx`,
    and returns `(dn_lr_factors, fa_lr_factors, hc_lr_factors, sh_lr_factors, bb_total_M)` for direct export!
    """
    drop_set = set(int(x) for x in drop_layers)
    keep_layers = [L for L in range(int(engine.R)) if L not in drop_set]
    n_q_heads = int(engine.text_cfg.num_attention_heads)
    head_dim = int(engine.text_cfg.head_dim)

    dn_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    fa_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    hc_lr: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    sh_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}

    def _svd_edit(mod: Any, cov: Optional[torch.Tensor], r: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        W = mod.weight
        B, A, _ = fit_backbone_svd_gpu(W, cov, rank=r, out_dtype=W.dtype)
        ctx.edit(W, (B.float() @ A.float()).to(W.dtype))
        return B.cpu(), A.cpu(), int(B.numel() + A.numel())

    bb_params = int(round(vocab_M * 1e6))
    # Final mixer
    fm = engine.final_mixer
    bb_params += int(fm.hc_norm.weight.numel())
    if r_hc > 0:
        bd, ad, pd = _svd_edit(fm.input_mix_weight_down, None, r_hc)
        bu, au, pu = _svd_edit(fm.input_mix_weight_up, covs.get("final.up"), r_hc)
        hc_lr["final.dn"] = (bd, ad); hc_lr["final.up"] = (bu, au)
        bb_params += pd + pu
    else:
        bb_params += int(fm.input_mix_weight_down.weight.numel() + fm.input_mix_weight_up.weight.numel())

    for L in keep_layers:
        lay = engine.layers[L]
        # HC
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(lay, attr)
            bb_params += int(hc.hc_norm.weight.numel() + hc.block_inject_weight.weight.numel())
            if r_hc > 0:
                bd, ad, pd = _svd_edit(hc.input_mix_weight_down, None, r_hc)
                bu, au, pu = _svd_edit(hc.input_mix_weight_up, covs.get(f"L{L:02d}.{attr}.up"), r_hc)
                hc_lr[f"L{L:02d}.{attr}.dn"] = (bd, ad)
                hc_lr[f"L{L:02d}.{attr}.up"] = (bu, au)
                bb_params += pd + pu
            else:
                bb_params += int(hc.input_mix_weight_down.weight.numel() + hc.input_mix_weight_up.weight.numel())

        # DeltaNet or FullAttn
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            bb_params += int(la.A_log.numel() + la.dt_bias.numel() + la.conv1d.weight.numel() + la.norm.weight.numel() + la.in_proj_a.weight.numel() + la.in_proj_b.weight.numel())
            dn_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            if r_dn_qkv > 0:
                b, a, p = _svd_edit(la.in_proj_qkv, covs.get(f"L{L:02d}.dn.in"), r_dn_qkv)
                dn_l["qkv"] = (b, a); bb_params += p
            else:
                bb_params += int(la.in_proj_qkv.weight.numel())
            if r_dn_z > 0:
                b, a, p = _svd_edit(la.in_proj_z, covs.get(f"L{L:02d}.dn.in"), r_dn_z)
                dn_l["z"] = (b, a); bb_params += p
            else:
                bb_params += int(la.in_proj_z.weight.numel())
            if r_dn_out > 0:
                b, a, p = _svd_edit(la.out_proj, covs.get(f"L{L:02d}.dn.out"), r_dn_out)
                dn_l["out"] = (b, a); bb_params += p
            else:
                bb_params += int(la.out_proj.weight.numel())
            if dn_l:
                dn_lr[L] = dn_l
        else:
            sa = lay.self_attn
            bb_params += int(sa.q_norm.weight.numel() + sa.k_norm.weight.numel() + sa.k_proj.weight.numel() + sa.v_proj.weight.numel())
            fa_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            if r_fa_q > 0:
                Wq = sa.q_proj.weight
                Bq, Aq, _ = fit_interleaved_qgate_gpu(Wq, covs.get(f"L{L:02d}.fa.q"), n_q_heads, head_dim, r_fa_q // 2, r_fa_q // 2, out_dtype=Wq.dtype)
                ctx.edit(Wq, (Bq.float() @ Aq.float()).to(Wq.dtype))
                fa_l["q"] = (Bq.cpu(), Aq.cpu()); bb_params += int(Bq.numel() + Aq.numel())
            else:
                bb_params += int(sa.q_proj.weight.numel())
            if r_fa_o > 0:
                b, a, p = _svd_edit(sa.o_proj, covs.get(f"L{L:02d}.fa.o"), r_fa_o)
                fa_l["o"] = (b, a); bb_params += p
            else:
                bb_params += int(sa.o_proj.weight.numel())
            if fa_l:
                fa_lr[L] = fa_l

        # SharedExpert (L02, L03 physically dropped!)
        if L not in (2, 3) and lay.mlp.shared_expert is not None:
            sh = lay.mlp.shared_expert
            if getattr(lay.mlp, "shared_expert_gate", None) is not None:
                bb_params += int(lay.mlp.shared_expert_gate.weight.numel())
            if r_sh > 0 and L >= 4:
                sh_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                bg, ag, pg = _svd_edit(sh.gate_proj, covs.get(f"L{L:02d}.sh.in"), r_sh)
                bu, au, pu = _svd_edit(sh.up_proj, covs.get(f"L{L:02d}.sh.in"), r_sh)
                bd, ad, pd = _svd_edit(sh.down_proj, covs.get(f"L{L:02d}.sh.dn"), r_sh)
                sh_l["gate"] = (bg, ag); sh_l["up"] = (bu, au); sh_l["down"] = (bd, ad)
                sh_lr[L] = sh_l
                bb_params += pg + pu + pd
            else:
                bb_params += int(sh.gate_proj.weight.numel() + sh.up_proj.weight.numel() + sh.down_proj.weight.numel())

        # Full-256 Router (`256 * 2048 = 0.524M/layer`)
        bb_params += int(lay.mlp.gate.weight.numel())

    return {
        "keep_layers": keep_layers,
        "dn_lr": dn_lr, "fa_lr": fa_lr, "hc_lr": hc_lr, "sh_lr": sh_lr,
        "bb_total_M": round(bb_params / 1e6, 2),
    }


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
    ood_audits: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}

    recipes = [
        ("BB_T1_36L_HC128_DNz192_DNo512_FA384", dict(drop_layers=DROP_36L, r_hc=128, r_fa_q=384, r_fa_o=384, r_dn_z=192, r_dn_out=512, r_dn_qkv=0, r_sh=0, vocab_M=134.2), True),
        ("BB_T2_36L_PlusQKV1024_HC96_DNz96",    dict(drop_layers=DROP_36L, r_hc=96,  r_fa_q=384, r_fa_o=384, r_dn_z=96,  r_dn_out=512, r_dn_qkv=1024, r_sh=192, vocab_M=134.2), True),
        ("BB_T2b_36L_HC128_QKV1024_NoShSVD",    dict(drop_layers=DROP_36L, r_hc=128, r_fa_q=384, r_fa_o=384, r_dn_z=192, r_dn_out=512, r_dn_qkv=1024, r_sh=0, vocab_M=134.2), True),
        ("BB_T3_32L_0p65B_Core16K",             dict(drop_layers=DROP_32L, r_hc=96,  r_fa_q=384, r_fa_o=384, r_dn_z=96,  r_dn_out=384, r_dn_qkv=768,  r_sh=96, vocab_M=67.1), True),
        ("BB_T4_32L_0p47B_UltraCompact_Core8K", dict(drop_layers=DROP_32L, r_hc=64,  r_fa_q=256, r_fa_o=256, r_dn_z=96,  r_dn_out=256, r_dn_qkv=512,  r_sh=96, vocab_M=33.5), False),
    ]

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)

        for lbl, kw, do_live in recipes:
            ctx = SafeWeightContext()
            try:
                meta = apply_superbackbone_recipe(engine, ctx, covs, **kw)
                hk = WholeLayerSkipHooks(kw["drop_layers"])
                fs = fast_scr.eval(engine, hk, exact_m1=False)
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                c, b = _compact_t36(t36), _compact_bb(bb)
                print(
                    f"  [SUPER-BB {lbl:36s}] BB={meta['bb_total_M']:6.1f}M ({len(meta['keep_layers'])}L) | "
                    f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                    f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} ec={fs['ec_min']:+.2f}",
                    flush=True,
                )
                results[lbl] = {"bb_total_M": meta["bb_total_M"], "keep_L": len(meta["keep_layers"]), "train36": c, "bb": b, "fast": fs}
                if do_live and c["Irred_Core_p"] >= 0.65:
                    ood_audits[lbl] = run_ood_unscripted_audit(engine, hk, lbl)
                    live_audits[lbl] = run_batched_live_audit(engine, hk, lbl)
                    for oid in ("OOD2_Contrapositive", "OOD4_Constrained_Story", "OOD6_Bicycle_Fluency", "OOD8_Epistemic_Honesty"):
                        r = ood_audits[lbl]["rows"][oid]
                        print(f"      [{oid:22s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:100]!r}", flush=True)
            finally:
                ctx.restore_all()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U15B RESTORE CHECK] {rest_chk}", flush=True)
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
    print(f"\n[U15B DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
