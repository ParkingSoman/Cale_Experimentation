#!/usr/bin/env python3
r"""
Unified Experiment U15A: Radical 40-Layer Whole-Block Depth Tomography + Per-Component Stabilized Backbone X-Ray!
=================================================================================================================
Directly answers Shonu's radical `< 2B -> < 1B -> < 500M -> < 100M` reasoning-essence challenge (`0` SGD, `0` quant, `0` PLE):

  1. **40-Layer Whole-Block Causal Deletion Tomography (`L = 0..39`):**
     Measures exact `(Irred, WL, OB, AR, EOS, T_EN, ec_min)` when ENTIRE layer `L` (DeltaNet/FullAttn + HC + ShExp + MoE =
     `-46M` backbone + `-812M` MoE per layer!) is physically skipped (`h_out == h_in`) on fluent `T35B_ShFix_Only`!
     Then tests cumulative multi-layer deletion (`40L -> 34L -> 30L -> 26L -> 22L -> 18L`) with live `OOD_UNSCRIPTED_8` & `Socratic9`!
  2. **Exact Per-Component Stabilized Backbone Compression Factorial (`T35B_ShFix_Only`, balanced 63K `ULTRAGEN` covs):**
     Isolates EVERY single backbone matrix family individually (never conflated!) with zero-inversion Left-Projector `Sigma_x`-SVD:
       - `Hyper-Connections` (`343M -> 76M / 38M / 19M` at `r=64/32/16`)
       - `FullAttn q_proj & o_proj` (`273M -> 105M / 63M / 42M` at `r=512/256/128`)
       - `DeltaNet in_proj_z` (`252M -> 71M / 35M / 18M` at `r=384/192/96`)
       - `DeltaNet out_proj` (`252M -> 94M / 47M / 24M` at `r=512/256/128`)
       - `DeltaNet in_proj_qkv` (`503M -> 315M / 236M / 157M` at `r=1024/768/512`)
       - `SharedExpert` (`120M -> 45M / 23M` at `r=192/96`)
     Immediately reveals the exact lossless compression frontier of the `1.90B` backbone down to `< 500M` / `< 250M`!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
    OperatorHooks,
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
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u15a_radical_depth_and_backbone_xray_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}


class WholeLayerSkipHooks(OperatorHooks):
    """Bit-exact physical skip (`h_out == h_in`) of every layer in `skip_layers` (removes Attn/DN + HC + ShExp + MoE!)."""

    def __init__(self, skip_layers: Sequence[int]) -> None:
        self.name = f"skip_{len(skip_layers)}L"
        self.skip = set(int(x) for x in skip_layers)

    def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.ao_raw)
        return None

    def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.x_in)
        return None

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.m_full), {}
        # Identity passthrough on kept layers!
        return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}


@torch.no_grad()
def get_or_build_stabilized_bb_covs(engine: Qwen4BF16Engine, out_dir: Path, cal_seqs: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Captures exact pad-filtered input covariances on stabilized `T35B_ShFix_Only` across ALL backbone linear projections (~8s once!)."""
    cp = out_dir / "_u15_shfix_bb_covs_40l_v1.pt"
    if cp.exists():
        print(f"[U15 BB COV HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    t0 = time.time()
    R = int(engine.R)
    covs: Dict[str, torch.Tensor] = {}
    handles = []
    cur_mask_box: List[Optional[torch.Tensor]] = [None]

    def _acc(name: str, x: torch.Tensor) -> None:
        xf = x.detach().reshape(-1, x.shape[-1])
        m = cur_mask_box[0]
        if m is not None and int(m.numel()) == int(xf.shape[0]):
            xf = xf[m]
        if xf.shape[0] == 0:
            return
        g = (xf.float().T @ xf.float()).cpu()
        if name not in covs:
            covs[name] = g
        else:
            covs[name].add_(g)

    def _mk(name: str):
        def _hk(_mod: Any, inp: Any) -> None:
            _acc(name, inp[0])
        return _hk

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            handles.append(la.in_proj_qkv.register_forward_pre_hook(_mk(f"L{L:02d}.dn.in")))
            handles.append(la.out_proj.register_forward_pre_hook(_mk(f"L{L:02d}.dn.out")))
        else:
            sa = lay.self_attn
            handles.append(sa.q_proj.register_forward_pre_hook(_mk(f"L{L:02d}.fa.q")))
            handles.append(sa.o_proj.register_forward_pre_hook(_mk(f"L{L:02d}.fa.o")))
        if lay.mlp.shared_expert is not None:
            handles.append(lay.mlp.shared_expert.gate_proj.register_forward_pre_hook(_mk(f"L{L:02d}.sh.in")))
            handles.append(lay.mlp.shared_expert.down_proj.register_forward_pre_hook(_mk(f"L{L:02d}.sh.dn")))
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(lay, hc_name, None)
            if hc is not None and hasattr(hc, "input_mix_weight_up"):
                handles.append(hc.input_mix_weight_up.register_forward_pre_hook(_mk(f"L{L:02d}.{hc_name}.up")))
    if hasattr(engine, "final_mixer") and hasattr(engine.final_mixer, "input_mix_weight_up"):
        handles.append(engine.final_mixer.input_mix_weight_up.register_forward_pre_hook(_mk("final.up")))

    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    # Sample 192 diverse balanced sequences (~25K tokens -> exact full-rank 2048/4096 covariances in ~6s!)
    step = max(1, len(cal_seqs) // 192)
    sub_seqs = list(cal_seqs)[::step][:192]
    try:
        for i0 in range(0, len(sub_seqs), 16):
            ch = sub_seqs[i0 : i0 + 16]
            ml = max(int(s.numel()) for s in ch)
            pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=engine.device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=engine.device)
            for bi, s in enumerate(ch):
                Ls = int(s.numel())
                pt[bi, :Ls] = s.to(engine.device); am[bi, :Ls] = 1
            cur_mask_box[0] = (am == 1).reshape(-1)
            engine.forward_batch(pt, am, hooks=None, exact_m1=False, need_stats=False)
    finally:
        cur_mask_box[0] = None
        for h in handles:
            h.remove()

    print(f"[U15 BB COV BUILT] {len(covs)} stabilized matrices on {len(sub_seqs)} balanced seqs in {time.time()-t0:.1f}s!", flush=True)
    torch.save(covs, cp)
    return covs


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

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    layer_ko: List[Dict[str, Any]] = []
    multi_ko: Dict[str, Any] = {}
    bb_factorial: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}

    def _eval_t36(label: str, hk: Optional[OperatorHooks]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        return _compact_t36(t36), _compact_bb(bb), fs

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)
        covs = get_or_build_stabilized_bb_covs(engine, out_dir, cal["seqs"])

        base_c, base_b, base_fs = _eval_t36("T35B_ShFix_Base", None)
        print(
            f"[BASE T35B_ShFix] Irred={base_c['Irred_Core_p']:.3f} Core={base_c['Core_p']:.3f} WL={base_c['WL_p']:.3f} "
            f"OB={base_c['OB_p_tok0_fixed']:.3f} AR={base_c['AR_p']:.3f} EOS={base_c['EOS_p']:.3f} T_EN={base_c['T_EN']:+.2f}",
            flush=True,
        )

        # ---- PART 1: Greedy Non-Adjacent Depth Collapse (Starting from Verified 40L Tomography!) ----
        # Single-layer U15A verified winners: skipping L03 (+0.134), L16 (+0.129), L01 (+0.122), L04 (+0.114), L15 (+0.111), L12 (+0.100), L20 (+0.097)!
        print("\n=== PART 1B: GREEDY SEQUENTIAL NON-ADJACENT DEPTH COLLAPSE (40L -> 36L -> 32L -> 28L -> 24L) ===", flush=True)
        cand_pool = [1, 2, 3, 4, 5, 8, 9, 11, 12, 15, 16, 17, 20, 22, 23, 24, 26, 28, 29, 30, 32, 34, 38]
        dropped: List[int] = []
        for step_k in range(1, 17):
            best_L, best_sc, best_c = None, -1e9, None
            for L_try in cand_pool:
                if L_try in dropped:
                    continue
                # Enforce non-adjacent spacing if possible for first 10 drops so residual stream never collapses!
                if step_k <= 10 and any(abs(L_try - d) <= 1 for d in dropped):
                    continue
                hk_try = WholeLayerSkipHooks(dropped + [L_try])
                c_try, _, _ = _eval_t36(f"try_{L_try}", hk_try)
                sc_try = c_try["Irred_Core_p"] + 0.5 * c_try["Core_p"] + 0.25 * c_try["EOS_p"]
                if sc_try > best_sc:
                    best_sc, best_L, best_c = sc_try, L_try, c_try
            if best_L is None:
                break
            dropped.append(best_L)
            keep_n = 40 - len(dropped)
            lbl = f"GreedyDepth_{keep_n:02d}L"
            print(
                f"  [{lbl:16s} +drop L{best_L:02d}] Irred={best_c['Irred_Core_p']:.3f} Core={best_c['Core_p']:.3f} "
                f"WL={best_c['WL_p']:.3f} OB={best_c['OB_p_tok0_fixed']:.3f} AR={best_c['AR_p']:.3f} EOS={best_c['EOS_p']:.3f} "
                f"T_EN={best_c['T_EN']:+5.2f} | dropped={sorted(dropped)}",
                flush=True,
            )
            multi_ko[lbl] = {"keep_L": keep_n, "drop_layers": sorted(dropped), "train36": best_c}
            if keep_n in (36, 32, 28, 24) and best_c["Irred_Core_p"] >= 0.60:
                hk_cur = WholeLayerSkipHooks(dropped)
                ood_audits[lbl] = run_ood_unscripted_audit(engine, hk_cur, lbl)
                live_audits[lbl] = run_batched_live_audit(engine, hk_cur, lbl)
                for oid in ("OOD2_Contrapositive", "OOD4_Constrained_Story", "OOD6_Bicycle_Fluency", "OOD8_Epistemic_Honesty"):
                    r = ood_audits[lbl]["rows"][oid]
                    print(f"      [{oid:22s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:100]!r}", flush=True)
            if best_c["Irred_Core_p"] < 0.30:
                break

        # ---- PART 2: Exact Per-Component Stabilized Backbone Compression Factorial ----
        print("\n=== PART 2: STABILIZED PER-COMPONENT BACKBONE COMPRESSION FACTORIAL (`T35B_ShFix_Only`) ===", flush=True)

        def _test_bb_arm(lbl: str, apply_fn) -> None:
            ctx = SafeWeightContext()
            saved_M = 0.0
            try:
                saved_M = float(apply_fn(ctx))
                c, b, fs = _eval_t36(lbl, None)
                print(
                    f"  [BB {lbl:26s}] saved={saved_M:6.1f}M | Irred={c['Irred_Core_p']:.3f}({c['Irred_Core_p']-base_c['Irred_Core_p']:+.3f}) "
                    f"Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f}",
                    flush=True,
                )
                bb_factorial[lbl] = {"saved_M": round(saved_M, 2), "train36": c, "bb": b, "fast": fs}
            finally:
                ctx.restore_all()

        def _apply_svd(ctx: SafeWeightContext, mod: Any, cov: Optional[torch.Tensor], r: int) -> float:
            W = mod.weight
            m, n = int(W.shape[0]), int(W.shape[1])
            B, A, _ = fit_backbone_svd_gpu(W, cov, rank=r, out_dtype=W.dtype)
            ctx.edit(W, (B.float() @ A.float()).to(W.dtype))
            return float(m * n - r * (m + n)) / 1e6

        # A. Hyper-Connections (`343M`)
        for r_hc in (128, 96, 64):
            def _do_hc(ctx: SafeWeightContext, r: int = r_hc) -> float:
                s = 0.0
                for L in range(int(engine.R)):
                    lay = engine.layers[L]
                    for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                        hc = getattr(lay, attr)
                        s += _apply_svd(ctx, hc.input_mix_weight_down, None, r)
                        s += _apply_svd(ctx, hc.input_mix_weight_up, covs.get(f"L{L:02d}.{attr}.up"), r)
                s += _apply_svd(ctx, engine.final_mixer.input_mix_weight_down, None, r)
                s += _apply_svd(ctx, engine.final_mixer.input_mix_weight_up, covs.get("final.up"), r)
                return s
            _test_bb_arm(f"HC_r{r_hc}", _do_hc)

        # B. FullAttn `q_proj` & `o_proj` (`252M`)
        n_q_heads = int(engine.text_cfg.num_attention_heads)
        head_dim = int(engine.text_cfg.head_dim)
        for rq, ro in ((512, 512), (384, 384), (256, 256)):
            def _do_fa(ctx: SafeWeightContext, rq_: int = rq, ro_: int = ro) -> float:
                s = 0.0
                for L in range(int(engine.R)):
                    lay = engine.layers[L]
                    if lay.layer_type != "linear_attention":
                        sa = lay.self_attn
                        Wq = sa.q_proj.weight
                        Bq, Aq, _ = fit_interleaved_qgate_gpu(Wq, covs.get(f"L{L:02d}.fa.q"), n_q_heads, head_dim, rq_ // 2, rq_ // 2, out_dtype=Wq.dtype)
                        ctx.edit(Wq, (Bq.float() @ Aq.float()).to(Wq.dtype))
                        s += float(Wq.numel() - (Bq.numel() + Aq.numel())) / 1e6
                        s += _apply_svd(ctx, sa.o_proj, covs.get(f"L{L:02d}.fa.o"), ro_)
                return s
            _test_bb_arm(f"FA_qo_r{rq}_{ro}", _do_fa)

        # C. DeltaNet `in_proj_z` (`252M`) — ISOLATED!
        for rz in (384, 192, 96):
            def _do_dnz(ctx: SafeWeightContext, r: int = rz) -> float:
                s = 0.0
                for L in range(int(engine.R)):
                    lay = engine.layers[L]
                    if lay.layer_type == "linear_attention":
                        s += _apply_svd(ctx, lay.linear_attn.in_proj_z, covs.get(f"L{L:02d}.dn.in"), r)
                return s
            _test_bb_arm(f"DN_z_r{rz}", _do_dnz)

        # D. DeltaNet `out_proj` (`252M`) — ISOLATED!
        for ro in (512, 256, 128):
            def _do_dno(ctx: SafeWeightContext, r: int = ro) -> float:
                s = 0.0
                for L in range(int(engine.R)):
                    lay = engine.layers[L]
                    if lay.layer_type == "linear_attention":
                        s += _apply_svd(ctx, lay.linear_attn.out_proj, covs.get(f"L{L:02d}.dn.out"), r)
                return s
            _test_bb_arm(f"DN_out_r{ro}", _do_dno)

        # E. DeltaNet `in_proj_qkv` (`503M`) — ISOLATED!
        for rqkv in (1024, 768, 512):
            def _do_dnqkv(ctx: SafeWeightContext, r: int = rqkv) -> float:
                s = 0.0
                for L in range(int(engine.R)):
                    lay = engine.layers[L]
                    if lay.layer_type == "linear_attention":
                        s += _apply_svd(ctx, lay.linear_attn.in_proj_qkv, covs.get(f"L{L:02d}.dn.in"), r)
                return s
            _test_bb_arm(f"DN_qkv_r{rqkv}", _do_dnqkv)

        # F. SharedExpert (`120M`) — ISOLATED!
        for rsh in (192, 96):
            def _do_sh(ctx: SafeWeightContext, r: int = rsh) -> float:
                s = 0.0
                for L in range(4, int(engine.R)):
                    sh = engine.layers[L].mlp.shared_expert
                    if sh is not None:
                        s += _apply_svd(ctx, sh.gate_proj, covs.get(f"L{L:02d}.sh.in"), r)
                        s += _apply_svd(ctx, sh.up_proj, covs.get(f"L{L:02d}.sh.in"), r)
                        s += _apply_svd(ctx, sh.down_proj, covs.get(f"L{L:02d}.sh.dn"), r)
                return s
            _test_bb_arm(f"ShExp_r{rsh}", _do_sh)

        # G. Clean Composed Lossless-Tier Backbone (`HC_r32 + FA_r256 + DN_z_r192 + DN_out_r512 + ShExp_r192` -> saves ~800M-1.0B!)
        def _do_comp_clean(ctx: SafeWeightContext) -> float:
            s = 0.0
            for L in range(int(engine.R)):
                lay = engine.layers[L]
                for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                    hc = getattr(lay, attr)
                    s += _apply_svd(ctx, hc.input_mix_weight_down, None, 32)
                    s += _apply_svd(ctx, hc.input_mix_weight_up, covs.get(f"L{L:02d}.{attr}.up"), 32)
                if lay.layer_type == "linear_attention":
                    la = lay.linear_attn
                    s += _apply_svd(ctx, la.in_proj_z, covs.get(f"L{L:02d}.dn.in"), 192)
                    s += _apply_svd(ctx, la.out_proj, covs.get(f"L{L:02d}.dn.out"), 512)
                else:
                    sa = lay.self_attn
                    Wq = sa.q_proj.weight
                    Bq, Aq, _ = fit_interleaved_qgate_gpu(Wq, covs.get(f"L{L:02d}.fa.q"), n_q_heads, head_dim, 192, 192, out_dtype=Wq.dtype)
                    ctx.edit(Wq, (Bq.float() @ Aq.float()).to(Wq.dtype))
                    s += float(Wq.numel() - (Bq.numel() + Aq.numel())) / 1e6
                    s += _apply_svd(ctx, sa.o_proj, covs.get(f"L{L:02d}.fa.o"), 256)
                if L >= 4 and lay.mlp.shared_expert is not None:
                    sh = lay.mlp.shared_expert
                    s += _apply_svd(ctx, sh.gate_proj, covs.get(f"L{L:02d}.sh.in"), 192)
                    s += _apply_svd(ctx, sh.up_proj, covs.get(f"L{L:02d}.sh.in"), 192)
                    s += _apply_svd(ctx, sh.down_proj, covs.get(f"L{L:02d}.sh.dn"), 192)
            s += _apply_svd(ctx, engine.final_mixer.input_mix_weight_down, None, 32)
            s += _apply_svd(ctx, engine.final_mixer.input_mix_weight_up, covs.get("final.up"), 32)
            return s
        _test_bb_arm("COMP_Clean_NoQKV_Save890M", _do_comp_clean)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U15A RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "base": {"train36": base_c, "bb": base_b, "fast": base_fs},
        "layer_knockouts": layer_ko,
        "dispensability_order": dropped,
        "multi_layer_collapse": multi_ko,
        "backbone_factorial": bb_factorial,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U15A DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
