#!/usr/bin/env python3
"""Iteration 50b (~6 min on A100):

PART A (~2 min) — `bb_compress` SMOKING-GUN AUTOPSY + FULL 4-ROOM SOCRATIC ON `zo_iter47` (`B5_Full40`, `72.2% REAS, 0% Triv`!):
  - Iter 50 Part 1 just caught a MASSIVE silent bug: `zo_iter47` scored `38.9% REAS (p=0.32)` with `meta47["bb_lowrank_factors"]`
    (which excluded `pos < 4` sink tokens!) YET jumped straight to **`72.2% REAS (Ded=83%, CF=83%, Code=50%), p=0.49, Triv=0%`**
    on uncompressed backbone (`B5_Full40`), and **`72.2%, p=0.67, col=7.7%`** on `B4_Back36 (L04-39)`!
  - Runs FULL 4-Room Multi-Turn Socratic Interview on `zo_iter47` (`B5_Full40` clean backbone) RIGHT NOW!
  - Isolates WHICH matrix group in `bb_compress` broke `72.2% -> 38.9%` (`AttnOnly` vs `HCOnly` vs `All`), AND tests
    FIXED sink-inclusive (`pos >= 0`!) `bb_compress` (`All 0.995/0.990/0.995`, `AttnOnly`, `Attn+HC0.999`) directly on `B5_Full40`!

PART B (~4 min) — 10,000x PILLAR-2 OPERATOR REVOLUTION (`TuckerLinear`, `SubspaceWide M=17,408`, `Hybrid 24k-Unit`, ALL AT ~42.6M ISO-PARAM!):
  - Races `B0..B5` head-to-head on `L15` (against BOTH `Soft_T0.50` AND our NEW `77.8% / p=0.84` Pillar-1 Winner `Soft_T0.75`!)
    AND on `L02` (`Soft_T0.75`, pinpointing the `B4 -> B5` `L00-L03` dip!).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter41_backbone_svd_and_m7_sobolev_xray import (  # noqa: E402
    factorize_weighted_from_input_cov,
    factorize_weighted_from_output_cov,
    sqrt_psd_fp64,
)
from iter49_oracle_4room_zo34_and_10kx_cores_xray import (  # noqa: E402
    eval_router_thresh_uniswiglu,
    fit_router_thresh_refinement,
)
from iter50_50k_zoomout_phase_despike_tucker_xray import (  # noqa: E402
    eval_subspace_wide_uniswiglu,
    eval_tucker_linear,
    fit_orthonormal_basis,
    fit_subspace_wide_uniswiglu,
    fit_tucker_linear_closed_form,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(501)
    y = torch.randn(64, 16)
    cm = eval_centered_metrics(y, y * 0.9 + 0.05 * torch.randn_like(y))
    assert "cos_delta" in cm and cm["cos_delta"] > 0.95
    print(f"[iter50b SMOKE PASS] cos_delta={cm['cos_delta']:.4f}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--ckpt_iter47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter50b_bbcompress_bug_and_tucker_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    # =========================================================================
    # PART A: `bb_compress` SMOKING-GUN AUTOPSY + FULL 4-ROOM ON `zo_iter47` (`B5_Full40`!)
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART A: `bb_compress` SMOKING-GUN AUTOPSY + FULL 4-ROOM ON `zo_iter47` (`B5_Full40`, 72.2% REAS!)", flush=True)
    print("=" * 92, flush=True)
    tpa = time.time()

    def _bb_mods(L: int) -> Dict[str, Any]:
        lay = engine.layers[L]
        d = {
            "sh_down": lay.mlp.shared_expert.down_proj,
            "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            d["in_proj_qkv"] = lay.linear_attn.in_proj_qkv
            d["in_proj_z"] = lay.linear_attn.in_proj_z
            d["out_proj"] = lay.linear_attn.out_proj
        else:
            d["q_proj"] = lay.self_attn.q_proj
            d["o_proj"] = lay.self_attn.o_proj
        return d

    orig_bb: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        for nm, mod in _bb_mods(L).items():
            orig_bb[(L, nm)] = mod.weight.data.detach().cpu().clone()

    def _restore_bb() -> None:
        for L in range(R):
            for nm, mod in _bb_mods(L).items():
                mod.weight.data.copy_(orig_bb[(L, nm)].to(dev, dtype=engine.dtype))

    # First collect SINK-INCLUSIVE (`pos >= 0`!) backbone covariances on clean Raw 35B (`96` clean river seqs)
    cov_a_in = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_dy = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_ux = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_dy = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_ux = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cur_m: List[Any] = [None]
    n_tok_bb = 0
    hks = []

    def _mk_ih(st_list: List[torch.Tensor], li: int):
        def _h(_m, inp, _o):
            m = cur_m[0]
            if m is not None:
                x = inp[0].reshape(-1, int(inp[0].shape[-1]))[m].double()
                st_list[li].addmm_(x.T, x)
        return _h

    def _mk_oh(st_list: List[torch.Tensor], li: int):
        def _h(_m, _i, out):
            m = cur_m[0]
            if m is not None:
                y = out.reshape(-1, int(out.shape[-1]))[m].double()
                st_list[li].addmm_(y.T, y)
        return _h

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            hks.append(lay.linear_attn.in_proj_qkv.register_forward_hook(_mk_ih(cov_a_in, L)))
        else:
            hks.append(lay.self_attn.q_proj.register_forward_hook(_mk_ih(cov_a_in, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_dy, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_ux, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_dy, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_ux, L)))

    # Collect BOTH sink-inclusive covariances AND Part B river states for `L02` & `L15` in ONE pass!
    test_layers = [2, 15]
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in test_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in test_layers}
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        if i0 < 96:
            mm = (ab > 0).reshape(-1)  # ALL VALID TOKENS INCLUDING SINKS `pos=0..3`!
            cur_m[0] = mm
            n_tok_bb += int(mm.sum().item())
        else:
            cur_m[0] = None
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=test_layers)
        cur_m[0] = None
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            for L in test_layers:
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                ym = ro["moe_out"][L][bi, 4:sl].float()
                if di < 64:
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
                if di < n_tr_d:
                    x_tr_L[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    x_va_L[L].append(xm)
                else:
                    x_od_L[L].append(xm)
        del ro
    for hk in hks:
        hk.remove()
    hks.clear()
    inv_nb = 1.0 / float(max(n_tok_bb, 1))

    # Also grab probe states on `L02, L15` while clean Raw 35B is loaded!
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=test_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in test_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in test_layers}
    del ro_p

    # Load `zo_iter47`
    ops47, meta47 = load_rcm_core_file(Path(args.ckpt_iter47), dtype=engine.dtype)
    ops47 = [op.to(dev) for op in ops47]
    sh47 = meta47.get("sh_down_deltas", [None] * R)
    op47 = meta47.get("o_proj_deltas", [None] * R)
    bb47 = meta47.get("bb_lowrank_factors", [{} for _ in range(R)])

    def _apply_deltas_only() -> None:
        for L in range(R):
            mods = _bb_mods(L)
            if sh47[L] is not None:
                mods["sh_down"].weight.data.add_(sh47[L].to(dev, dtype=engine.dtype))
            if op47[L] is not None:
                om = mods["out_proj"] if "out_proj" in mods else mods["o_proj"]
                om.weight.data.add_(op47[L].to(dev, dtype=engine.dtype))

    @torch.no_grad()
    def _eval_40L_probes(label: str, saved_M: float = 0.0) -> Dict[str, Any]:
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_i.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = ops47[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        hf = engine.final_mixer(h)[idx_ar, lp_t]
        lp = F.linear(hf, engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{label:36s}] save={saved_M:5.0f}M | REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        return {"saved_M": round(saved_M, 1), "probe_summary": sc}

    partA_res: Dict[str, Any] = {}

    # C0: Clean uncompressed backbone + ops47 + sh47 + op47 (`B5_Full40`!) -> AND RUN FULL 4-ROOM SOCRATIC!
    _restore_bb()
    _apply_deltas_only()
    partA_res["C0_CleanBackbone_B5_Full40"] = _eval_40L_probes("C0_CleanBackbone_B5_Full40", 0.0)
    print("\n  --- FULL 4-ROOM MULTI-TURN SOCRATIC INTERVIEW ON `zo_iter47` (`C0_CleanBackbone`, 72.2% REAS, 0% Triv!) ---", flush=True)
    partA_4room = run_full_4room_socratic_gpu(engine, ops47, label="zo_iter47_CleanBackbone_72pct", max_new_tokens=96)

    # C1..C3: Saved `meta47["bb_lowrank_factors"]` ablation (All vs AttnOnly vs HCOnly!)
    for cname, keep_keys in [
        ("C1_SavedBB_All_NoSinks", {"in_proj_qkv", "in_proj_z", "q_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"}),
        ("C2_SavedBB_AttnOnly_NoSinks", {"in_proj_qkv", "in_proj_z", "q_proj"}),
        ("C3_SavedBB_HCOnly_NoSinks", {"ahc_down", "ahc_up", "mhc_down", "mhc_up"}),
        ("C3b_SavedBB_QKVOnly_NoSinks", {"in_proj_qkv"}),
        ("C3c_SavedBB_ZOnly_NoSinks", {"in_proj_z"}),
        ("C3d_SavedBB_QProjOnly_NoSinks", {"q_proj"}),
    ]:
        _restore_bb()
        sv_p = 0
        for L in range(R):
            mods = _bb_mods(L)
            for nm, (Bf, Af) in bb47[L].items():
                if nm in keep_keys and nm in mods:
                    raw_p = int(mods[nm].weight.numel())
                    kept_p = int(Bf.numel() + Af.numel())
                    sv_p += max(0, raw_p - kept_p)
                    mods[nm].weight.data.copy_((Bf.to(dev).float() @ Af.to(dev).float()).to(engine.dtype))
        _apply_deltas_only()
        partA_res[cname] = _eval_40L_probes(cname, sv_p / 1e6)

    # C4..C7: SINK-INCLUSIVE (`pos >= 0`!) FIXED `bb_compress` directly tested on `zo_iter47` (`B5_Full40`)!
    for cname, (eqkv, eq, ez, ehc) in [
        ("C4_FixedWithSinks_All_995_990_995", (0.995, 0.990, 0.990, 0.995)),
        ("C5_FixedWithSinks_AttnOnly_995_990", (0.995, 0.990, 0.990, 1.000)),
        ("C6_FixedWithSinks_Attn995_HC999", (0.995, 0.990, 0.990, 0.999)),
        ("C7_FixedWithSinks_UltraSafe_998_995", (0.998, 0.995, 0.995, 0.999)),
    ]:
        _restore_bb()
        sv_p = 0
        for L in range(R):
            mods = _bb_mods(L)
            ca_h = sqrt_psd_fp64(cov_a_in[L] * inv_nb)
            specs: List[Tuple[str, float, str, torch.Tensor]] = []
            if "in_proj_qkv" in mods:
                specs.append(("in_proj_qkv", eqkv, "in", ca_h))
                specs.append(("in_proj_z", ez, "in", ca_h))
            else:
                specs.append(("q_proj", eq, "in", ca_h))
            if ehc < 1.0:
                specs.append(("ahc_down", ehc, "out", cov_ahc_dy[L] * inv_nb))
                specs.append(("ahc_up", ehc, "in", sqrt_psd_fp64(cov_ahc_ux[L] * inv_nb)))
                specs.append(("mhc_down", ehc, "out", cov_mhc_dy[L] * inv_nb))
                specs.append(("mhc_up", ehc, "in", sqrt_psd_fp64(cov_mhc_ux[L] * inv_nb)))
            for nm, eth, kind, cm in specs:
                if eth >= 1.0:
                    continue
                Bf, Af, st = (
                    factorize_weighted_from_input_cov(mods[nm].weight.data, cm, eth)
                    if kind == "in"
                    else factorize_weighted_from_output_cov(mods[nm].weight.data, cm, eth)
                )
                if Bf is not None and Af is not None:
                    mods[nm].weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                sv_p += int(st["raw_p"] - st["kept_p"])
            del ca_h
        _apply_deltas_only()
        partA_res[cname] = _eval_40L_probes(cname, sv_p / 1e6)

    _restore_bb()
    del ops47, meta47, sh47, op47, bb47, orig_bb
    del cov_a_in, cov_ahc_dy, cov_ahc_ux, cov_mhc_dy, cov_mhc_ux
    torch.cuda.empty_cache()
    print(f"  Part A complete in {time.time() - tpa:.1f}s!", flush=True)

    # =========================================================================
    # PART B: 10,000x PILLAR-2 OPERATOR REVOLUTION ON `L15` (`Soft_T0.50` & `Soft_T0.75`) AND `L02` (`Soft_T0.75`)!
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART B: 10,000x PILLAR-2 OPERATOR REVOLUTION ON L15 (T0.50 & T0.75) & L02 (T0.75) AT ~42.6M ISO-PARAM!", flush=True)
    print("=" * 92, flush=True)
    tpb = time.time()
    partB_res: Dict[str, Any] = {}

    cases = [
        (15, "Soft_T0.50", 0.50),
        (15, "Soft_T0.75", 0.75),
        (2, "Soft_T0.75", 0.75),
    ]
    for L_cur, tname, ttemp in cases:
        ckey = f"L{L_cur:02d}_{tname}"
        print(f"\n  === {ckey} (M=6,656 = 42.6M ISO-PARAM PARITY!) ===", flush=True)
        x_tr = torch.cat(x_tr_L[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L_cur], dim=0).to(dev)
        x_rb, x_rd = x_rb_L[L_cur], x_rd_L[L_cur]

        chunks_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        mu_L, S_half_L = build_river_geometry(x_tr)
        r_raw_L = math.sqrt(max(raw_sq_L[L_cur] / max(raw_cnt_L[L_cur], 1), 1e-12))

        sc_t = min(10.0, max(0.5, r_raw_L / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", ttemp, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        pfn = lambda xx, _tt=ttemp: F.softmax(F.linear(xx, rw_f) / _tt, dim=-1)
        tfn = lambda xx, _tt=ttemp, _sc=sc_t: eval_chunks_mode(chunks_L, xx, rw_L, "soft", _tt, None, _sc)

        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd = tfn(x_rb), tfn(x_rd)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd)

        def _extra_fn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5050 + L_cur * 100 + sw)
            return xe, pfn(xe), tfn(xe)

        c_rec: Dict[str, Any] = {}

        def _report(mname: str, params_M: float, sec: float, p_od_m: torch.Tensor, p_rb_m: torch.Tensor, p_rd_m: torch.Tensor) -> None:
            m_od = eval_field_metrics(y_od, p_od_m)
            m_rb = eval_field_metrics(y_rb, p_rb_m)
            m_rd = eval_field_metrics(y_rd, p_rd_m)
            c_rd = eval_centered_metrics(y_rd, p_rd_m)
            print(
                f"    [{mname:44s}] {params_M:5.1f}M {sec:5.1f}s | CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
                f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} (dCos={c_rd['cos_delta']:.4f})",
                flush=True,
            )
            c_rec[mname] = {
                "params_M": params_M,
                "time_s": round(sec, 1),
                "cal_ood_r2": round(m_od["r2"], 4),
                "cal_ood_cos": round(m_od["cos"], 4),
                "body_r2": round(m_rb["r2"], 4),
                "reas_dec_r2": round(m_rd["r2"], 4),
                "reas_dec_cos_delta": round(c_rd["cos_delta"], 4),
            }

        # B0: Baseline UniSwiGLU M=6,656 (42.6M)
        t_m = time.time()
        G6, U6, R6 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=6656, mirror_cap=0.0)
        fit_b0 = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G6, U6, R6, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "B0_UniSwiGLU_M6656",
            42.6,
            time.time() - t_m,
            _eval_uniswiglu_chunks(x_od, p_od, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rb, p_rb, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rd, p_rd, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
        )
        del G6, U6, R6, fit_b0
        torch.cuda.empty_cache()

        # B1: Compact TuckerLinear (K=32, r_in=384, r_out=768, 15.8M — 0.37x params! Pure closed-form!)
        fit_b1 = fit_tucker_linear_closed_form(x_tr, p_tr, y_tr, x_va, p_va, y_va, K=32, r_in=384, r_out=768, extra_batch_fn=_extra_fn, n_extra_batches=3)
        p1_od = eval_tucker_linear(x_od, p_od, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        p1_rb = eval_tucker_linear(x_rb, p_rb, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        p1_rd = eval_tucker_linear(x_rd, p_rd, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        _report("B1_TuckerLin_K32_r384_o768", fit_b1["n_params_M"], fit_b1["time_s"], p1_od, p1_rb, p1_rd)

        # B2: Iso-Param TuckerLinear (K=48, r_in=512, r_out=1408, 42.5M — 24,576 Kronecker modes!)
        fit_b2 = fit_tucker_linear_closed_form(x_tr, p_tr, y_tr, x_va, p_va, y_va, K=48, r_in=512, r_out=1408, extra_batch_fn=_extra_fn, n_extra_batches=3)
        _report(
            "B2_TuckerLin_K48_r512_o1408",
            fit_b2["n_params_M"],
            fit_b2["time_s"],
            eval_tucker_linear(x_od, p_od, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
            eval_tucker_linear(x_rb, p_rb, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
            eval_tucker_linear(x_rd, p_rd, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
        )
        del fit_b2
        torch.cuda.empty_cache()

        # B3: Hybrid TuckerLin(15.8M) + UniSwiGLU+C1_RouterThresh(M=4,096, 26.8M) = 42.6M ISO-PARAM!
        t_m = time.time()
        r1_tr = y_tr - eval_tucker_linear(x_tr, p_tr, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        r1_va = y_va - eval_tucker_linear(x_va, p_va, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])

        def _extra_res1(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe, pe, ye = _extra_fn(sw)
            re = ye - eval_tucker_linear(xe, pe, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
            return xe, pe, re

        G4, U4, R4 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=4096, mirror_cap=0.0)
        fit_b3_s = fit_uniswiglu_fast_tc(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, G4, U4, R4, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_res1)
        fit_b3 = fit_router_thresh_refinement(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, fit_b3_s, mirror_cap=0.0, n_sweeps=2, n_cg=6, extra_batch_fn=_extra_res1)
        _report(
            "B3_Hybrid_Tucker16M_plus_UniSwiGLU4096_C1",
            round(fit_b1["n_params_M"] + 4096 * (3 * D + 2 * 256) / 1e6, 1),
            fit_b1["time_s"] + (time.time() - t_m),
            p1_od + eval_router_thresh_uniswiglu(x_od, p_od, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
            p1_rb + eval_router_thresh_uniswiglu(x_rb, p_rb, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
            p1_rd + eval_router_thresh_uniswiglu(x_rd, p_rd, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
        )
        del G4, U4, R4, fit_b3_s, fit_b3
        torch.cuda.empty_cache()

        # B4: SubspaceWide UniSwiGLU (r_in=512, r_out=768, M=17,408 = 42.5M ISO-PARAM -> 2.62x MORE SwiGLU neurons!)
        t_m = time.time()
        G17, U17, R17 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=17408, mirror_cap=0.0)
        fit_b4 = fit_subspace_wide_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17, U17, R17, r_in=512, r_out=768, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "B4_SubspaceWide_r512_o768_M17408",
            fit_b4["n_params_M"],
            time.time() - t_m,
            eval_subspace_wide_uniswiglu(x_od, p_od, fit_b4, 0.0),
            eval_subspace_wide_uniswiglu(x_rb, p_rb, fit_b4, 0.0),
            eval_subspace_wide_uniswiglu(x_rd, p_rd, fit_b4, 0.0),
        )
        del fit_b4
        torch.cuda.empty_cache()

        # B5: Hybrid TuckerLin(15.8M) + SubspaceWide(r_in=512, r_out=768, M=12,288, 27.8M) = 43.6M (`24,576` EFFECTIVE UNITS!)
        t_m = time.time()
        fit_b5 = fit_subspace_wide_uniswiglu(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, G17[:12288], U17[:12288], R17[:12288], r_in=512, r_out=768, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_res1)
        _report(
            "B5_Hybrid_Tucker16M_plus_WideSwiGLU_M12288",
            round(fit_b1["n_params_M"] + fit_b5["n_params_M"] - 4.2, 1),
            fit_b1["time_s"] + (time.time() - t_m),
            p1_od + eval_subspace_wide_uniswiglu(x_od, p_od, fit_b5, 0.0),
            p1_rb + eval_subspace_wide_uniswiglu(x_rb, p_rb, fit_b5, 0.0),
            p1_rd + eval_subspace_wide_uniswiglu(x_rd, p_rd, fit_b5, 0.0),
        )
        del G17, U17, R17, fit_b5, fit_b1, r1_tr, r1_va, p1_od, p1_rb, p1_rd
        del y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd, x_tr, x_va, x_od, chunks_L
        torch.cuda.empty_cache()
        partB_res[ckey] = c_rec
    print(f"  Part B complete in {time.time() - tpb:.1f}s!", flush=True)

    payload = {
        "phase": "iter50b_bbcompress_bug_and_tucker_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "partA_bb_autopsy": partA_res,
        "partA_4room_clean_zo47": partA_4room,
        "partB_10kx_operators": partB_res,
    }
    _atomic_json_save(out_json, payload)
    print(f"\n[iter50b] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
