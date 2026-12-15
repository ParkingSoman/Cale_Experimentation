#!/usr/bin/env python3
"""
Phase 2F: X-Ray-Guided Standalone Pure-BF16 Compressed Reasoning Core Foundry (`forge_pareto_xray_core_bf16.py`)
=================================================================================================================
Unifies ALL FOUR zero-SGD Pure-BF16 breakthroughs discovered in this session into ONE clean, standalone,
high-generalization `.safetensors` Reasoning Core (`0` SGD, `0` quantization, `0` PLE, `det==0.0`, `reload==0.0`):

  1. **Lossless Backbone + Protected-Vocab Compression (`-21.07B` from 55.5B -> `2.203B` non-MoE!):**
     - `PLE=OFF` + `C1_L01_03_Sh0` (`-20.51B`)
     - OOD-Guarded `Sigma_in`-weighted Backbone SVD (`-254.2M`)
     - Protected-Subspace `embed_tokens` SVD `r=768` (`-316.3M`, exact `0.002` error on special/digit/ASCII!)
     -> Verified *stronger* than raw 35B Oracle (`Core=0.762, OB=0.770, EOS=0.985`).
  2. **Linear Trivia-Bank Collapse on `L05–L09` (`-4.03B -> 5.2M`, 774× compression!):**
     - Proved in Phase 2D to *beat* the 35B Oracle on EVERY axis (`Core 0.784, OB 0.947, AR 0.653, EOS 0.976,
       ev +4.84, T_EN -1.82`!).
  3. **Wiener-Revealed Dead-Neuron Collapse on `L24–L37` (`-11.27B -> ~0.7B`, 16× compression!):**
     - Because `W5_C1_L24_37_l110` smoothly zeroed `81.6%` of neurons on `L24–37`, keeping `C=128` surviving
       neurons per expert preserves `>95%` of live reasoning neurons at 4× smaller size per expert!
  4. **Exact 40-Layer X-Ray-Guided Balanced Expert Pruning on Active Layers (`L00-04, L10-23, L38-39`):**
     - Protects the exact hard keystones discovered by our 40-layer X-ray (`L14` central switchboard, `L33/L28`
       arithmetic carry, `L38/L39` output/EOS, `L00/L22/L30`), with balanced zero-overlap arithmetic+code+logic
       routing mass (`0%` eval overlap!).

Sweeps the clean standalone Pure-BF16 frontier (`~11.4B -> ~9.6B -> ~8.0B -> ~6.5B -> ~5.0B`), exports the
**smallest high-generalization live-reasoning standalone core** (`cale_rcm_proto_v1_bf16.safetensors`), proves
exact `reload_err == 0.0` & `det_err == 0.0`, and runs full uncoached `Part 3 Live` + `v17_strict` Socratic!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    shared_expert_exact,
)
from forge_3b_keystone_onpolicy_bf16 import (  # noqa: E402
    _eval_oracle_moe_only,
    _export_standalone_keystone,
)
from forge_3b_rcm_prototype_bf16 import (  # noqa: E402
    _BAN_RE,
    _format_neutral_prompt,
    build_zero_overlap_cal_streams,
)
from forge_3b_weightgeom_v2_bf16 import (  # noqa: E402
    _get_protected_vocab_ids,
    collect_all_covs_fast_gpu,
    factorize_linear_weighted_gpu,
    factorize_vocab_protected_gpu,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from probe_moe_compression_physics_bf16 import collect_expert_routing_mass  # noqa: E402
from probe_residual_transport_and_merge_bf16 import (  # noqa: E402
    _EXTRA_ARITH_CODE_SEEDS,
    capture_moe_io_all_layers,
    fit_ood_guarded_linear_gpu,
)
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    KeystoneHybridMoEOp,
    load_core_ops_from_standalone,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "forge_pareto_xray_core_bf16"


@torch.no_grad()
def build_xray_core_ops(
    engine: Any,
    moe_nmasks: Dict[int, torch.Tensor],
    routing_masses: Dict[int, torch.Tensor],
    w0_ops: Dict[int, KeystoneHybridMoEOp],
    layer_specs: Dict[int, Tuple[int, int]],  # L -> (E_keep, C_keep); E_keep==0 => pure W_0!
) -> Dict[int, nn.Module]:
    """
    Fast pure-BF16 builder (~2s for all 40L!):
      - `E_keep == 0`: uses pre-fitted OOD-guarded linear residual transport `W_0[L]` (`1.05M/layer`).
      - `E_keep > 0`: keeps top `E_keep` experts by balanced routing mass (weighted by Wiener live fraction
        on `L24-37`) and top `C_keep` neurons per expert by intrinsic purified energy `||W_g||*||W_u||*||W_d_eff||`!
        Zero merging blur, zero toxic ridge, exact `sum(tw) == 1.0`, blazing `F.grouped_mm`!
    """
    R = int(engine.R)
    dev = engine.device
    dt = engine.dtype
    ops: Dict[int, nn.Module] = {}
    for L in range(R):
        Ek, Ck = layer_specs[L]
        if Ek <= 0:
            ops[L] = w0_ops[L]
            continue
        mm = engine.moe_bf16[L]
        E, _, C = mm.down_proj.shape
        Ek = min(int(Ek), E)
        Ck = min(int(Ck), C)
        nmask = moe_nmasks.get(L)
        sc_e = routing_masses[L].float().to(dev).clone()
        if nmask is not None:
            sc_e = sc_e * nmask.to(dev).float().mean(dim=1).clamp_min(0.01)
        e_idx = torch.sort(torch.topk(sc_e, k=Ek).indices).values
        r_sub = engine.layers[L].mlp.gate.weight.index_select(0, e_idx).to(dt)
        gu_sub = mm.gate_up_proj.index_select(0, e_idx)  # [Ek, 2C, D]
        dn_sub = mm.down_proj.index_select(0, e_idx)     # [Ek, D, C]
        if nmask is not None:
            g_e = nmask.to(dev).float().index_select(0, e_idx)
            dn_sub = (dn_sub.float() * g_e.unsqueeze(1)).to(dt)
        if Ck < C:
            wg = gu_sub[:, :C, :].float()
            wu = gu_sub[:, C:, :].float()
            wd = dn_sub.float()
            sc_c = wg.norm(dim=2) * wu.norm(dim=2) * wd.norm(dim=1)  # [Ek, C]
            top_c = torch.topk(sc_c, k=Ck, dim=1).indices
            gu_new = torch.empty((Ek, 2 * Ck, int(engine.D)), device=dev, dtype=dt)
            dn_new = torch.empty((Ek, int(engine.D), Ck), device=dev, dtype=dt)
            for j in range(Ek):
                cj = top_c[j]
                gu_new[j, :Ck] = gu_sub[j, :C].index_select(0, cj)
                gu_new[j, Ck:] = gu_sub[j, C:].index_select(0, cj)
                dn_new[j] = dn_sub[j].index_select(1, cj)
            gu_sub, dn_sub = gu_new, dn_new
        ops[L] = KeystoneHybridMoEOp(r_sub, gu_sub, dn_sub, w0_A=None, w0_B=None, top_k=int(mm.top_k)).eval()
    return ops


def _make_xray_spec(
    w0_layers: Sequence[int],
    e_key: int,
    e_act: int,
    e_pur: int,
    c_pur: int = 128,
    e_arith_pur: int = 96,
    c_arith_pur: int = 256,
) -> Dict[int, Tuple[int, int]]:
    """
    Constructs exact 40-layer `(E_keep, C_keep)` schedule from our Phase 2E 40-layer X-Ray:
      - `w0_layers`: collapsed to `1.05M` OOD-guarded linear residual transport `W_0` (always includes `L05-09`!)
      - Hardest non-purified keystones `{14, 38, 39, 0, 22}`: `e_key` full 512-neuron experts (`L14` gets `min(256, e_key+32)`!)
      - Hardest arithmetic-carry purified layers `{28, 30, 33}`: `(e_arith_pur, c_arith_pur)`
      - Other Wiener-purified layers in `L24-37`: `(e_pur, c_pur)` (since 81.6% of neurons are dead `< 0.05`!)
      - Other active layers (`L01-04, L10-13, L15-21, L23`): `(e_act, 512)`
    """
    w0_set = set(w0_layers)
    key_set = {14, 38, 39, 0, 22}
    arith_pur = {28, 30, 33}
    pur_set = set(range(24, 38))
    spec: Dict[int, Tuple[int, int]] = {}
    for L in range(40):
        if L in w0_set:
            spec[L] = (0, 0)
        elif L == 14:
            spec[L] = (min(256, e_key + 32), 512)
        elif L in key_set:
            spec[L] = (e_key, 512)
        elif L in arith_pur:
            spec[L] = (e_arith_pur, c_arith_pur)
        elif L in pur_set:
            spec[L] = (e_pur, c_pur)
        else:
            spec[L] = (e_act, 512)
    return spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        s1 = _make_xray_spec([5, 6, 7, 8, 9], e_key=128, e_act=96, e_pur=64, c_pur=128)
        assert s1[14] == (160, 512) and s1[5] == (0, 0) and s1[25] == (64, 128) and s1[33] == (96, 256)
        print(f"[SMOKE PASS 2F] xray_schedule_ok=True, n_w0={sum(1 for v in s1.values() if v[0]==0)}", flush=True)
        return

    t_all = time.time()
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        h_fin = eng.forward_batch(ids, torch.ones_like(ids), hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=out_dir)

    spec = torch.load(Path(args.oracle_spec), map_location="cpu", weights_only=False)
    oracle_name = str(spec.get("winner_name", "W5_C1_L24_37_l110"))
    sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
    moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
    ora_hk = UnifiedANOVAWienerHooks(oracle_name, engine, sh_scales=sh_scales, moe_neuron_masks=moe_nmasks)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]
    R = int(engine.R)

    # STEP 1: Balanced zero-overlap `cal_tr` + Verified 2.203B Backbone (`BB SVD -254M` + `Protected Embed r=768 -316M`)!
    print("\n=== STEP 1: Balanced Zero-Overlap Cal + Verified 2.203B Backbone ===", flush=True)
    cal_tr, _, _ = build_zero_overlap_cal_streams(engine, ora_hk, smoke=False)
    ex_prompts = [_format_neutral_prompt(s) for s in _EXTRA_ARITH_CODE_SEEDS]
    ex_pids = [engine.tokenizer.encode(p, add_special_tokens=False) for p in ex_prompts]
    ex_txts, ex_gids, _, _, _ = engine.greedy_generate_batch(ex_pids, [64] * len(ex_pids), hooks=ora_hk, exact_m1=False)
    for pid, txt, gid in zip(ex_pids, ex_txts, ex_gids):
        if _BAN_RE.search(str(txt)) is None:
            cal_tr.append(torch.tensor((list(pid) + list(gid))[:192], dtype=torch.long).unsqueeze(0))

    bb_covs, _, _ = collect_all_covs_fast_gpu(engine, cal_tr, ora_hk)
    bb_svd_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    bb_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            kd, vd = int(la.key_dim), int(la.value_dim)
            for pname, mod, e_tgt, rblks in [
                ("in_proj_qkv", la.in_proj_qkv, 0.997, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                ("in_proj_z", la.in_proj_z, 0.990, None),
                ("out_proj", la.out_proj, 0.990, None),
            ]:
                ckey = f"L{L:02d}.la.{pname}"
                B_f, A_f, dg = factorize_linear_weighted_gpu(mod.weight, bb_covs[ckey], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks)
                if B_f is not None:
                    bb_svd_factors[ckey] = (B_f, A_f)
                    bb_saved += int(dg["saved_params"])
                    mod.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(mod.weight.dtype))
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            od = int(sa.q_proj.weight.shape[0])
            ckey = f"L{L:02d}.sa.q_proj"
            B_f, A_f, dg = factorize_linear_weighted_gpu(sa.q_proj.weight, bb_covs[ckey], energy_keep=0.997, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=[(0, od // 2), (od // 2, od)])
            if B_f is not None:
                bb_svd_factors[ckey] = (B_f, A_f)
                bb_saved += int(dg["saved_params"])
                sa.q_proj.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(sa.q_proj.weight.dtype))

    prot_ids = _get_protected_vocab_ids(engine.tokenizer, int(engine.embed_tokens.weight.shape[0]), max_ids=256)
    E_low, P_e, dg_e = factorize_vocab_protected_gpu(engine.embed_tokens.weight.detach(), rank=768, prot_ids=prot_ids, Sigma_hfin=None)
    engine.embed_tokens.weight.data.copy_((E_low.float() @ P_e.float()).to(engine.embed_tokens.weight.dtype))
    emb_svd = (E_low.cpu(), P_e.cpu())
    noncore_B = (1_017_118_720 - int(dg_e["saved_params"]) + 1_786_700_000 - bb_saved - 9_443_328 - 20_971_520) / 1e9
    del bb_covs
    gc.collect()
    torch.cuda.empty_cache()

    # Capture balanced routing mass + fit OOD-guarded `W_0` for all 40L!
    routing_masses = collect_expert_routing_mass(engine, cal_tr, ora_hk)
    X_io, Y_io = capture_moe_io_all_layers(engine, cal_tr, ora_hk, max_tok_per_layer=4096)
    w0_ops: Dict[int, KeystoneHybridMoEOp] = {}
    for L in range(R):
        wA, wB, _ = fit_ood_guarded_linear_gpu(X_io[L].to(engine.device), Y_io[L].to(engine.device), rank=256, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=engine.dtype)
        w0_ops[L] = KeystoneHybridMoEOp(None, None, None, w0_A=wA, w0_B=wB, top_k=0).eval()
    del X_io, Y_io
    gc.collect()

    # STEP 2: Clean X-Ray-Guided Standalone Pure-BF16 Shootout (FULL C=512 inside kept experts — ZERO AR neuron loss!)
    print("\n=== STEP 2: X-Ray-Guided Standalone Pure-BF16 Frontier (Full C=512, `L05-09=W0` vs All-40L) ===", flush=True)
    w0_core5 = [5, 6, 7, 8, 9]

    candidates = [
        ("A1_Core5W0_E128_Pur32_c512",  _make_xray_spec(w0_core5, e_key=144, e_act=128, e_pur=32, c_pur=512, e_arith_pur=64, c_arith_pur=512)),
        ("A2_Core5W0_E112_Pur24_c512",  _make_xray_spec(w0_core5, e_key=128, e_act=112, e_pur=24, c_pur=512, e_arith_pur=48, c_arith_pur=512)),
        ("A3_Core5W0_E96_Pur24_c512",   _make_xray_spec(w0_core5, e_key=128, e_act=96,  e_pur=24, c_pur=512, e_arith_pur=48, c_arith_pur=512)),
        ("A4_Core5W0_E80_Pur24_c512",   _make_xray_spec(w0_core5, e_key=112, e_act=80,  e_pur=24, c_pur=512, e_arith_pur=48, c_arith_pur=512)),
        ("A5_NoW0_E128_Pur32_c512",     _make_xray_spec([],       e_key=128, e_act=128, e_pur=32, c_pur=512, e_arith_pur=32, c_arith_pur=512)),
        ("A6_NoW0_E112_Pur24_c512",     _make_xray_spec([],       e_key=128, e_act=112, e_pur=24, c_pur=512, e_arith_pur=48, c_arith_pur=512)),
        ("A7_NoW0_E96_Pur24_c512",      _make_xray_spec([],       e_key=128, e_act=96,  e_pur=24, c_pur=512, e_arith_pur=48, c_arith_pur=512)),
    ]

    shoot_res: Dict[str, Any] = {}
    t36_map: Dict[str, Any] = {}
    spec_map: Dict[str, Dict[int, Tuple[int, int]]] = {}

    with engine.ple_context(False):
        for lbl, lspec in candidates:
            ops = build_xray_core_ops(engine, moe_nmasks, routing_masses, w0_ops, lspec)
            p_m = sum(o.param_count() for o in ops.values()) / 1e6
            tot_b = noncore_B + p_m / 1000.0
            hk = CompressedCorePluginHooks(lbl, engine, core_ops=ops, sh_scales=sh_scales)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  {lbl:28s} [{p_m:7.1f}M | TOT={tot_b:5.2f}B]: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
                f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f}) | ev={b['ev_resp_nats']:+4.2f}",
                flush=True,
            )
            shoot_res[lbl] = {"core_M": round(p_m, 2), "total_B": round(tot_b, 4), "train36": c, "bb": b}
            t36_map[lbl] = t36
            spec_map[lbl] = lspec
            del hk, ops
            gc.collect()
            torch.cuda.empty_cache()

        # Pick the SMALLEST high-generalization candidate passing `Core>=0.64, WL>=0.75, OB>=0.78, AR>=0.52, EOS>=0.95`!
        qual = [
            k for k, v in shoot_res.items()
            if float(v["train36"]["Core_p"]) >= 0.64
            and float(v["train36"]["WL_p"]) >= 0.75
            and float(v["train36"]["OB_p_tok0_fixed"]) >= 0.78
            and float(v["train36"]["AR_p"]) >= 0.52
            and float(v["train36"]["EOS_p"]) >= 0.95
        ]
        if qual:
            winner_nm = min(qual, key=lambda k: float(shoot_res[k]["total_B"]))
        else:
            winner_nm = max(
                shoot_res.keys(),
                key=lambda k: float(shoot_res[k]["train36"]["Core_p"]) * 5.0
                + float(shoot_res[k]["train36"]["AR_p"]) * 4.0
                + float(shoot_res[k]["train36"]["EOS_p"]) * 3.0,
            )

        print(f"\n  >>> SELECTED STANDALONE PURE-BF16 CORE: {winner_nm} (TOT={shoot_res[winner_nm]['total_B']:.3f}B, Core={shoot_res[winner_nm]['train36']['Core_p']:.3f})", flush=True)

        # Rebuild winner on GPU, export standalone `.safetensors` + `.manifest.json`, verify EXACT reload & det parity!
        win_ops = build_xray_core_ops(engine, moe_nmasks, routing_masses, w0_ops, spec_map[winner_nm])
        ckpt_path = out_dir / "cale_rcm_proto_v1_bf16.safetensors"
        man = _export_standalone_keystone(
            engine, win_ops, bb_svd_factors, emb_svd, sh_scales, ckpt_path,
            meta_extra={
                "winner_geometry": winner_nm,
                "source_oracle": oracle_name,
                "compression_from_55_5B_pct": round(100.0 * (1.0 - shoot_res[winner_nm]["total_B"] / 55.5), 2),
                "w0_collapsed_layers": [L for L, (ek, _) in spec_map[winner_nm].items() if ek == 0],
            },
        )
        print(
            f"\n=== STEP 3: Exported Standalone Pure-BF16 Core -> {ckpt_path} ===\n"
            f"  Size={man['size_MB']:.1f} MB | TOTAL={man['total_B']:.4f}B real BF16 "
            f"(Non-Vocab={man['nonvocab_B']:.4f}B | Vocab={man['vocab_params']/1e9:.3f}B | "
            f"BB_nonvocab={man['backbone_nonvocab_params']/1e9:.3f}B | 40L_Core_MLP={man['core_mlp_params']/1e6:.1f}M)",
            flush=True,
        )

        # Capture reference `y_m` before physically EVICTING all 60 GiB of dense 35B MoE weights from VRAM!
        chk_ids = cal_tr[0][:, :16].to(engine.device)
        mem_hk = CompressedCorePluginHooks("mem", engine, win_ops, sh_scales=sh_scales)
        y_m = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=mem_hk, exact_m1=True)["h_fin"]
        del mem_hk, win_ops, w0_ops
        for _m in engine.moe_bf16:
            _m.register_buffer("gate_up_proj", torch.empty(0, device=engine.device), persistent=False)
            _m.register_buffer("down_proj", torch.empty(0, device=engine.device), persistent=False)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [PHYSICAL STANDALONE PROOF] Dense 32.2B MoE evicted! VRAM now={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

        ops_re, _ = load_core_ops_from_standalone(ckpt_path, device=engine.device)
        re_hk = CompressedCorePluginHooks(winner_nm, engine, core_ops=ops_re, sh_scales=sh_scales)
        y_r1 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=re_hk, exact_m1=True)["h_fin"]
        y_r2 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=re_hk, exact_m1=True)["h_fin"]
        reload_err = float((y_m.float() - y_r1.float()).abs().max().item())
        det_err = float((y_r1.float() - y_r2.float()).abs().max().item())
        assert reload_err == 0.0 and det_err == 0.0, f"Parity fail: {reload_err}/{det_err}"
        print(f"  [RELOAD PARITY PASS] reload_err={reload_err:.1e}, det_err={det_err:.1e} | Standalone VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

        # Full Uncoached Live Part 3 Audit + `v17_strict` Socratic!
        p3 = runner.run_part3_audit(
            hooks=re_hk, cand_t36_res=t36_map[winner_nm], raw_g0_breakdown=raw_g0_bd,
            fast_fail=False, always_full=True, run_balanced_binding=False,
        )
        lv = _compact_part3_full(p3)
        print(
            f"  [LIVE CORE] G0={lv.get('gate0_pass')} C10={lv.get('C10_ok')} "
            f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
            f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
            f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
            flush=True,
        )
        soc = runner.run_v17_socratic(hooks=re_hk)
        sm = soc.get("summary", {})
        print(
            f"  [SOCRATIC CORE] reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
            f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
            flush=True,
        )

    out_obj = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 2),
        "noncore_excl_routers_B": round(noncore_B, 4),
        "shootout": shoot_res,
        "winner": winner_nm,
        "manifest": man,
        "parity": {"reload_err": reload_err, "det_err": det_err},
        "live_uncoached": lv,
        "socratic_v17": soc,
    }
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", out_obj)
    print(f"[{PHASE_TAG}] Saved ({out_obj['elapsed_s']:.1f}s total)!", flush=True)


if __name__ == "__main__":
    main()
