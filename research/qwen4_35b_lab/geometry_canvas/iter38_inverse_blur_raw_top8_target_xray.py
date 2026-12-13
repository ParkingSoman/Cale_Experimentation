#!/usr/bin/env python3
"""Iteration 38: Inverse-Blurring Law X-Ray — Fitting TRUE `Raw 35B Top-8` (`scale = 1.00`, `0` Double-Blur!) Directly (`0` SGD, `0` of `256` Rooms!).

Iteration 37 proved a crucial physical law:
  Our `< 0.9B` `UniSwiGLU` core is itself a smooth low-pass filter (`+Delta_T ~ 0.4-0.5`).
  Targeting an already-blurred `Soft_T0.85` oracle (`mean_scale = 4.78`) pushed `L00-L19` OVER the `T=1.50`
  phase-transition cliff (`Nerva` -> `import numpy`, `Ded = 0%`), whereas targeting `T=0.50` (`zo_iter36`)
  held `Ded = 50% / REAS = 56%` and clean English!

In ~4.5 minutes on A100 (strictly Public Clean River `skip_sink=4`, ZERO puzzle cousins), this X-ray compares
8 `33M` zero-SGD `UniSwiGLU` configurations on `L15` & `L28`, ALL evaluated DIRECTLY against the TRUE `100%`
frontier `y_raw_top8` (`CalOOD`, `ReasBody`, `ReasDec`, `DeltaR2`, `DeltaCos`, `J`, AND `TrivDec`):
  - `M0_FitSoft085_Chart085`          (Iter 37 double-blurred baseline)
  - `M1_FitSoft050_Chart050`          (Iter 34/36 front baseline)
  - `M2_FitRawTop8_Chart050_PC96`     (Fit TRUE `Raw Top-8` directly, `chart_temp=0.50`, `r_pc=96`)
  - `M3_FitRawTop8_Chart035_PC96`     (Fit TRUE `Raw Top-8` directly, `chart_temp=0.35`, `r_pc=96`)
  - `M4_FitRawTop8_Chart020_PC96`     (Fit TRUE `Raw Top-8` directly, `chart_temp=0.20`, `r_pc=96`)
  - `M5_FitRawTop8_Chart020_Sob4`     (`M4` + exact 0-SGD Sobolev `beta=4.0`)
  - `M6_FitRawTop8_Chart020_Full256`  (Fit TRUE `Raw Top-8` directly, sharp `C^inf` `chart_temp=0.20`, FULL `256`-D router features!)
  - `M7_FitRawTop8_Top8Feat_Full256`  (Fit TRUE `Raw Top-8` directly, exact sparse Top-8 router features `p_top8(x)` into `R [M, 256]`, `0` of `256` expert rooms!)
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
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter32_smooth_chart_atlas_and_causal_j_xray import eval_causal_and_euclid_metrics  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp, eval_centered_metrics, fit_uniswiglu_sobolev  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


@torch.no_grad()
def router_top8_probs(x: torch.Tensor, rw_f: torch.Tensor) -> torch.Tensor:
    """Exact sparse Top-8 normalized router probability vector `[N, E]` (uses ONLY `gate.weight`, `0` expert rooms!)."""
    rl = F.linear(x.float(), rw_f)
    probs = F.softmax(rl, dim=-1)
    tv, ti = torch.topk(probs, k=8, dim=-1)
    tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(1, ti, tw)
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    x = torch.randn(8, 16)
    rw = torch.randn(32, 16)
    p8 = router_top8_probs(x, rw)
    assert p8.shape == (8, 32)
    assert torch.allclose(p8.sum(dim=-1), torch.ones(8), atol=1e-5)
    assert int((p8 > 0).sum(dim=-1).max().item()) == 8
    print("[iter38 SMOKE PASS] router_top8_probs verified (exact 8 nonzeros, sum=1.0)!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--j_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--layers", type=str, default="15,28")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_layers = [int(s.strip()) for s in args.layers.split(",") if s.strip()]

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_sd = load_safetensors(str(args.j_path))
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B = int(ids_all.shape[0])

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_rb = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_td = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 5:
                is_rb[i, 4 : len(s) - 1] = True
            is_rd[i, len(s) - 1] = True
        else:
            is_td[i, len(s) - 1] = True

    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    y_raw_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    tid_tr_l, tid_va_l = [], []
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in test_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in test_layers}

    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=test_layers)
        bm = ba.clone()
        bm[:, :4] = 0
        bm_c = bm.bool().cpu()
        if i0 < n_tr_d:
            tid_tr_l.append(ids_all[i0:i1][bm_c])
        elif i0 < n_tr_d + n_va_d:
            tid_va_l.append(ids_all[i0:i1][bm_c])
        for L in test_layers:
            mv = ro["m_in"][L][bm_c].float()
            if i0 < n_tr_d:
                x_tr_L[L].append(mv)
                if i0 < 64:
                    ym = ro["moe_out"][L][bm_c].float()
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
            elif i0 < n_tr_d + n_va_d:
                x_va_L[L].append(mv)
            else:
                x_od_L[L].append(mv)
                y_raw_od_L[L].append(ro["moe_out"][L][bm_c].float())
        del ro
    gop_tr = GroupCenterOp(torch.cat(tid_tr_l, dim=0).to(dev))
    gop_va = GroupCenterOp(torch.cat(tid_va_l, dim=0).to(dev))

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=test_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_rb].float().to(dev) for L in test_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_rd].float().to(dev) for L in test_layers}
    x_td_L = {L: ro_p["m_in"][L][is_td].float().to(dev) for L in test_layers}
    y_raw_rb_L = {L: ro_p["moe_out"][L][is_rb].float().to(dev) for L in test_layers}
    y_raw_rd_L = {L: ro_p["moe_out"][L][is_rd].float().to(dev) for L in test_layers}
    y_raw_td_L = {L: ro_p["moe_out"][L][is_td].float().to(dev) for L in test_layers}
    del ro_p
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {}
    for L in test_layers:
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        y_raw_od = torch.cat(y_raw_od_L[L], dim=0).to(dev)
        x_rb, x_rd, x_td = x_rb_L[L], x_rd_L[L], x_td_L[L]
        y_raw_rb, y_raw_rd, y_raw_td = y_raw_rb_L[L], y_raw_rd_L[L], y_raw_td_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L], y_raw_od_L[L]

        Jm = j_sd["J_mlp"][L].double().to(dev)
        ev_j, ec_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
        lam_J = ev_j.flip(0).clamp_min(0.0).float()
        U_J = ec_j.flip(1).float().contiguous()
        del Jm, ev_j, ec_j

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        r_raw = math.sqrt(max(raw_sq_L[L] / max(raw_cnt_L[L], 1), 1e-12))
        sc85 = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", 0.85, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        sc50 = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", 0.50, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        mu_L, S_half_L = build_river_geometry(x_tr)

        print(f"\n=== LAYER L{L:02d} — ALL EVALUATED DIRECTLY AGAINST TRUE `Raw 35B Top-8` (sc50={sc50:.2f}, sc85={sc85:.2f}) ===", flush=True)

        # Print ceiling of Soft_T0.50 & Soft_T0.85 oracles themselves vs Raw Top-8!
        for onm, tp, sc in (("Oracle_Soft_T0.85", 0.85, sc85), ("Oracle_Soft_T0.50", 0.50, sc50)):
            po = eval_chunks_mode(chunks_L, x_od, rw_L, "soft", tp, None, sc)
            prb = eval_chunks_mode(chunks_L, x_rb, rw_L, "soft", tp, None, sc)
            prd = eval_chunks_mode(chunks_L, x_rd, rw_L, "soft", tp, None, sc)
            ptd = eval_chunks_mode(chunks_L, x_td, rw_L, "soft", tp, None, sc)
            mo = eval_field_metrics(y_raw_od, po)
            mrb = eval_field_metrics(y_raw_rb, prb)
            mrd = eval_centered_metrics(y_raw_rd, prd)
            mtd = eval_centered_metrics(y_raw_td, ptd)
            print(
                f"  [CEILING {onm:24s}] vsRawTop8: CalOOD={mo['r2']:.4f} (cos={mo['cos']:.4f}) | "
                f"ReasBody={mrb['r2']:.4f} | ReasDec(R2={mrd['r2']:.4f}, DeltaCos={mrd['cos_delta']:.4f}) | TrivDec(DeltaCos={mtd['cos_delta']:.4f})",
                flush=True,
            )

        configs = [
            # (name, target_rt, target_tp, target_sc, feat_mode, feat_tp, full256, sob_beta)
            ("M0_FitSoft085_Chart085_PC96",   "soft", 0.85, sc85, "soft", 0.85, False, 0.0),
            ("M1_FitSoft050_Chart050_PC96",   "soft", 0.50, sc50, "soft", 0.50, False, 0.0),
            ("M2_FitRawTop8_Chart050_PC96",   "top8", 1.00, 1.00, "soft", 0.50, False, 0.0),
            ("M3_FitRawTop8_Chart035_PC96",   "top8", 1.00, 1.00, "soft", 0.35, False, 0.0),
            ("M4_FitRawTop8_Chart020_PC96",   "top8", 1.00, 1.00, "soft", 0.20, False, 0.0),
            ("M5_FitRawTop8_Chart020_Sob4",   "top8", 1.00, 1.00, "soft", 0.20, False, 4.0),
            ("M6_FitRawTop8_Chart020_Full256","top8", 1.00, 1.00, "soft", 0.20, True,  0.0),
            ("M7_FitRawTop8_Top8Feat_Full256","top8", 1.00, 1.00, "top8", 1.00, True,  0.0),
        ]

        # Precompute y_tr_raw, y_va_raw once for speed!
        y_tr_raw = eval_chunks_mode(chunks_L, x_tr, rw_L, "top8", 1.0, None, 1.0)
        y_va_raw = eval_chunks_mode(chunks_L, x_va, rw_L, "top8", 1.0, None, 1.0)

        for cname, t_rt, t_tp, t_sc, f_md, f_tp, f256, sob_b in configs:
            tc = time.time()
            tfn = lambda xi, _rt=t_rt, _tp=t_tp, _sc=t_sc: eval_chunks_mode(chunks_L, xi, rw_L, _rt, _tp, None, _sc)
            y_tr_c = y_tr_raw if t_rt == "top8" else tfn(x_tr)
            y_va_c = y_va_raw if t_rt == "top8" else tfn(x_va)

            def _raw_p(xi: torch.Tensor, _fmd=f_md, _ftp=f_tp) -> torch.Tensor:
                if _fmd == "top8":
                    return router_top8_probs(xi, rw_f)
                return F.softmax(F.linear(xi.float(), rw_f) / float(_ftp), dim=-1)

            p_tr = _raw_p(x_tr)
            p_va = _raw_p(x_va)
            p_od = _raw_p(x_od)

            if f256:
                p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
                inv_r = 1.0 / p_rms
                pr_tr, pr_va, pr_od = p_tr * inv_r, p_va * inv_r, p_od * inv_r

                def _mk_pr(xi: torch.Tensor, _rp=_raw_p, _ir=inv_r) -> torch.Tensor:
                    return _rp(xi) * _ir

                G0, U0, R0 = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=4608, mirror_cap=0.0)
                R0 = R0 * (1.0 / inv_r)
                p_M = 33.7
            else:
                pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=96)
                pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

                def _mk_pr(xi: torch.Tensor, _rp=_raw_p, _pb=pb_v, _Cr=Cr_v, _ir=inv_r) -> torch.Tensor:
                    pp = _rp(xi)
                    return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - _pb.unsqueeze(0)) @ _Cr) * _ir], dim=-1)

                G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=4608, mirror_cap=0.0)
                p_M = 33.0
            pr_rb, pr_rd, pr_td = _mk_pr(x_rb), _mk_pr(x_rd), _mk_pr(x_td)
            del p_tr, p_va, p_od

            if sob_b > 0.0:
                def _st_s(sw: int, _mk=_mk_pr, _t=tfn) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
                    xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=38000 + L * 100 + sw)
                    return xe, _mk(xe), _t(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))
                fit = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr_c, gop_tr, x_va, pr_va, y_va_c, gop_va, G0, U0, R0, beta=sob_b, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_s, chunk_n=8192)
            else:
                def _st(sw: int, _mk=_mk_pr, _t=tfn) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=38000 + L * 100 + sw)
                    return xe, _mk(xe), _t(xe)
                fit = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr_c, x_va, pr_va, y_va_c, G0, U0, R0, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)

            po = _eval_uniswiglu_chunks(x_od, pr_od, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prb = _eval_uniswiglu_chunks(x_rb, pr_rb, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prd = _eval_uniswiglu_chunks(x_rd, pr_rd, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            ptd = _eval_uniswiglu_chunks(x_td, pr_td, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)

            mo = eval_field_metrics(y_raw_od, po)
            mrb = eval_field_metrics(y_raw_rb, prb)
            mrd = eval_centered_metrics(y_raw_rd, prd)
            mrj = eval_causal_and_euclid_metrics(y_raw_rd, prd, U_J, lam_J)
            mtd = eval_centered_metrics(y_raw_td, ptd)
            dt_s = time.time() - tc
            results[f"L{L:02d}_{cname}"] = {
                "params_M": p_M, "time_s": round(dt_s, 1),
                "vs_raw_cal_ood_r2": round(float(mo["r2"]), 4), "vs_raw_cal_ood_cos": round(float(mo["cos"]), 4),
                "vs_raw_reas_body_r2": round(float(mrb["r2"]), 4),
                "vs_raw_reas_dec_r2": mrd["r2"], "vs_raw_reas_dec_delta_r2": mrd["r2_delta"],
                "vs_raw_reas_dec_delta_cos": mrd["cos_delta"], "vs_raw_reas_dec_J": mrj["r2_J"],
                "vs_raw_triv_dec_delta_cos": mtd["cos_delta"],
            }
            print(
                f"  [{cname:32s} ({p_M:4.1f}M, {dt_s:4.1f}s)] "
                f"vsRawTop8: CalOOD={mo['r2']:.4f} (cos={mo['cos']:.4f}) | Body={mrb['r2']:.4f} | "
                f"ReasDec(R2={mrd['r2']:.4f}, dR2={mrd['r2_delta']:+.4f}, dCos={mrd['cos_delta']:.4f}, J={mrj['r2_J']:+.4f}) | Triv_dCos={mtd['cos_delta']:.4f}",
                flush=True,
            )
            del fit, G0, U0, R0, po, prb, prd, ptd, pr_tr, pr_va, pr_od, pr_rb, pr_rd, pr_td
            if t_rt != "top8":
                del y_tr_c, y_va_c
        del chunks_L, y_tr_raw, y_va_raw, x_tr, x_va, x_od, y_raw_od, U_J, lam_J
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter38_inverse_blur_raw_top8_target",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    out_p = out_dir / "iter38_inverse_blur_raw_top8_target.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter38] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
