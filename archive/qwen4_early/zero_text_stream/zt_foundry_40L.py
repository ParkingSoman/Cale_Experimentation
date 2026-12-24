#!/usr/bin/env python3
"""Isolated 40-Layer Dual-Metric Gauge `< 2.95B` RCM Foundry (`zt_foundry_40L.py`).

100% ZERO External Human Datasets (`0` TinyStories, `0` Alpaca, `0` hand-written puzzles),
100% ZERO SGD, ZERO `best_mult` probe tuning (`core_mult = 1.0` fixed), exact `no_dc` & `det = 0.0`!

Exports standard `UniSwiGLUCoreOp` checkpoints compatible out-of-the-box with native Apple M5
`rcm_interview.py --int4_vocab` without touching any sibling file.
Supports:
  - `--source tier0` (literally `0` text tokens — 256-Basin Router Free-Energy Atlas!)
  - `--source tier1` (`0` external datasets — Bug-Fixed Stationary Fixed-Point + Tier-0 Free-Energy Fusion!)
  - `--use_circuit_metric`: steers `(G, U, R)` strictly inside the 0-token Intrinsic Circuit Metric
    `G_circuit = P_perp_ent @ G_read_multi @ P_perp_ent` and projects out `lm_head[V_pure_entity]`!
  - Flexible per-layer target temp / mirror_cap / width schedules (e.g. `0-19:0.50:0.0,20-39:1.25:1.28`)
  - Works on BOTH 40–94 GB GPUs AND 20–24 GB GPUs (Colab L4 / Ada) via `load_engine_adaptive`!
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
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import UniSwiGLUCoreOp  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_fast_bench_builder import (  # noqa: E402
    _build_zero_text_vocab_subspaces,
    _extract_rms_gamma,
    _linear_read_gramians_for_layer,
    _linear_write_gramians_for_layer,
)
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    metric_sqrt,
    sample_zero_text_measures,
)
from zt_iter2_router_tilted_gauge_solver import (  # noqa: E402
    fit_dual_metric_uniswiglu_tc,
    select_top_swiglu_circuit_init,
)
from zt_iter3_stationary_fixed_point_fusion import (  # noqa: E402
    FP_RIVER_CACHE,
    build_or_load_bugfixed_stationary_river,
)


def parse_schedule_int(spec: str, R: int = 40) -> List[int]:
    out = [2048] * R
    for seg in spec.split(","):
        seg = seg.strip()
        if not seg:
            continue
        rng, val = seg.split(":")
        a, b = (int(rng), int(rng)) if "-" not in rng else tuple(int(x) for x in rng.split("-"))
        for L in range(max(0, a), min(R, b + 1)):
            out[L] = int(val)
    return out


def parse_schedule_target(spec: str, R: int = 40) -> List[Tuple[float, float]]:
    out = [(0.50, 0.0)] * R
    for seg in spec.split(","):
        seg = seg.strip()
        if not seg:
            continue
        rng, tp, mc = seg.split(":")
        a, b = (int(rng), int(rng)) if "-" not in rng else tuple(int(x) for x in rng.split("-"))
        for L in range(max(0, a), min(R, b + 1)):
            out[L] = (float(tp), float(mc))
    return out


def pack_uniswiglu_layer(
    op: UniSwiGLUCoreOp, L: int, sd: Dict[str, torch.Tensor], dW_sh: Optional[torch.Tensor] = None
) -> None:
    pfx = f"L{L:02d}."
    sd[pfx + "us_w0"] = op.w0.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "us_g_mat"] = op.g_mat.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "us_u_mat"] = op.u_mat.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "us_d_mat"] = op.d_mat.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "us_r_mat"] = op.r_mat.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "us_p_bar"] = op.p_bar.detach().float().cpu().contiguous()
    sd[pfx + "us_c_route"] = op.c_route.detach().float().cpu().contiguous()
    sd[pfx + "us_inv_pc_rms"] = torch.tensor(float(op.inv_pc_rms), dtype=torch.float32)
    sd[pfx + "us_chart_temp"] = torch.tensor(float(op.chart_temp), dtype=torch.float32)
    sd[pfx + "us_mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
    sd[pfx + "us_out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
    if dW_sh is not None:
        sd[pfx + "us_dW_sh_down"] = dW_sh.detach().to(torch.bfloat16).cpu().contiguous()


def run_smoke_test() -> None:
    set_exact_det_autograd()
    ms = parse_schedule_int("0-19:3584,20-39:1536", 40)
    ts = parse_schedule_target("0-19:0.50:0.0,20-39:1.25:1.28", 40)
    assert ms[0] == 3584 and ms[20] == 1536 and ts[19] == (0.50, 0.0) and ts[20] == (1.25, 1.28)
    # Parameter budget check: 20*(4.19+3584*6.4k) + 20*(4.19+1536*6.4k) ~ 0.82B core + 2.07B backbone = 2.89B < 2.95B!
    core_p = sum(2048 * 2048 + m * (3 * 2048 + 256) for m in ms) / 1e9
    assert core_p < 0.88, f"Core budget exceeded: {core_p:.4f}B"
    print(f"[zt_foundry_40L SMOKE PASS] schedule OK | core={core_p:.4f}B | total_int4={2.07+core_p:.4f}B < 2.95B!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--tag", type=str, default="zt_core_v1")
    ap.add_argument("--source", type=str, choices=("tier0", "tier1"), default="tier0")
    ap.add_argument("--m_sched", type=str, default="0-19:3584,20-39:1536")
    ap.add_argument("--target_sched", type=str, default="0-19:0.50:0.0,20-39:1.25:1.28")
    ap.add_argument("--use_circuit_metric", action="store_true")
    ap.add_argument("--n_sweeps", type=int, default=5)
    ap.add_argument("--n_cg", type=int, default=6)
    ap.add_argument("--fp_cache", type=str, default=str(FP_RIVER_CACHE))
    ap.add_argument("--out_json", type=str, default="zt_foundry_40L_latest.json")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    m_sched = parse_schedule_int(args.m_sched, R)
    t_sched = parse_schedule_target(args.target_sched, R)

    # Zero-text embed & vocab geometry (built strictly from frozen weights!)
    emb_w = engine.embed_tokens.weight.float()
    emb_mu = emb_w.double().mean(dim=0)
    emb_c = emb_w.double() - emb_mu.unsqueeze(0)
    embed_cov = 0.5 * ((emb_c.T @ emb_c) / float(int(emb_w.shape[0])))
    embed_cov = (embed_cov + embed_cov.T).float()
    vocab_geo = _build_zero_text_vocab_subspaces(engine.tokenizer, engine.lm_head_weight)
    U_ent = vocab_geo["U_entity_top256"].to(dev).float()

    # Optional Tier-1 stationary fixed-point river (`0` external human datasets!)
    ids_all = am_all = None
    h_ora_buf = h_rcm_buf = None
    n_tr_d = n_va_d = 0
    if args.source == "tier1":
        river = build_or_load_bugfixed_stationary_river(engine, cache_path=Path(args.fp_cache), n_seqs=256, gen_len=128)
        ids_all, am_all = river["ids"], river["am"]
        B = int(ids_all.shape[0])
        n_tr_d = int(river["n_tr"])
        n_va_d = B - n_tr_d
        # Initialize 4-stream hidden states on CPU fp16
        h_ora_buf, h_rcm_buf = [], []
        for i0 in range(0, B, 32):
            hi = engine.embed_tokens(ids_all[i0 : i0 + 32].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
            h_ora_buf.append(hi)
            h_rcm_buf.append(hi.clone())

    export_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "uniswiglu_mode_code": torch.tensor(1, dtype=torch.int32),
        "chart_temp": torch.tensor(float(t_sched[0][0]), dtype=torch.float32),
        "mirror_cap": torch.tensor(float(t_sched[0][1]), dtype=torch.float32),
    }
    ops_gpu: List[UniSwiGLUCoreOp] = []
    layer_logs: List[Dict[str, Any]] = []
    tot_core_params = 0

    for L in range(R):
        tl = time.time()
        M_L = m_sched[L]
        tp_L, mc_L = t_sched[L]
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)

        # Build 0-token layer weight geometry for Circuit Metric & Tier-0 Router Free-Energy Atlas
        wr = _linear_write_gramians_for_layer(engine.layers, L, D, dev)
        rd_next = _linear_read_gramians_for_layer(engine.layers[min(L + 1, R - 1)], D, dev)
        M_rm = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for k, l_dn in enumerate(range(L + 1, min(L + 5, R))):
            rd_k = _linear_read_gramians_for_layer(engine.layers[l_dn], D, dev)
            M_rm.add_((rd_k["M_read_attn"].double() + 0.5 * rd_k["M_read_router"].double() + 0.5 * rd_k["M_read_shared"].double()), alpha=0.7 ** k)
        M_rm = 0.5 * (M_rm + M_rm.T)
        M_rm = (M_rm * (float(D) / max(float(torch.diagonal(M_rm).sum().item()), 1e-12))).float()
        w_L = {
            "rms_gamma": _extract_rms_gamma(layer.mlp_hyper_connection, D, dev),
            "router_w": rw_f,
            "M_write_attn": wr["M_write_attn"],
            "M_write_sh_prev": wr["M_write_sh_prev"],
            "M_read_attn_next": rd_next["M_read_attn"],
            "M_read_router_next": rd_next["M_read_router"],
            "M_read_shared_next": rd_next["M_read_shared"],
            "M_read_multi": M_rm,
        }
        metrics = build_circuit_metrics(w_L, vocab_geo, dev)
        M_use = metrics["G_circuit_antient"] if args.use_circuit_metric else metrics["G_euclid"]
        L_use = metric_sqrt(M_use) if args.use_circuit_metric else torch.eye(D, dtype=torch.float32, device=dev)

        # Calibrate exact smooth target RMS scale strictly on zero-dataset points!
        zm_cal = sample_zero_text_measures(w_L, chunks_L, embed_cov, n_samples=4096, dev=dev, seed=80000 + L, router_temp=min(tp_L, 1.5))
        x_cal = zm_cal["Z4_Combined_FE_Atlas"]
        y_raw_cal = eval_chunks_mode(chunks_L, x_cal, rw_f, "top8", 1.0, None, 1.0)
        y_sm_cal = eval_chunks_mode(chunks_L, x_cal, rw_f, "soft", tp_L, (mc_L if mc_L > 0 else None), 1.0)
        sc_L = min(10.0, max(0.5, float(y_raw_cal.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm_cal.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del y_raw_cal, y_sm_cal

        def _tgt(xi: torch.Tensor) -> torch.Tensor:
            y = eval_chunks_mode(chunks_L, xi, rw_f, "soft", tp_L, (mc_L if mc_L > 0 else None), sc_L)
            if args.use_circuit_metric:
                y = y - (y @ U_ent) @ U_ent.T
            return y

        # Build zero-dataset validation & fresh infinite stream!
        if args.source == "tier0":
            x_va = x_cal
            y_va = _tgt(x_va)
            p_va = F.softmax(F.linear(x_va, rw_f) / max(tp_L, 1e-4), dim=-1)
            p_rms = float(p_va.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw_f) / max(tp_L, 1e-4), dim=-1) * inv_pr

            def _stream(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                zm = sample_zero_text_measures(w_L, chunks_L, embed_cov, n_samples=24576, dev=dev, seed=90000 + L * 100 + sw, router_temp=min(tp_L, 1.5))
                xe = zm["Z4_Combined_FE_Atlas"]
                return xe, _pr(xe), _tgt(xe)

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_va, p_va, M_use, M=M_L, mirror_cap=mc_L)
        else:
            # Tier-1 self-consistent rollout on bug-fixed stationary river!
            assert ids_all is not None and am_all is not None and h_ora_buf is not None and h_rcm_buf is not None
            B = int(ids_all.shape[0])
            x_tr_l, x_va_l = [], []
            ora_hm, ora_mi, ora_min = [], [], []
            rcm_hm, rcm_mi, rcm_min = [], [], []
            se = layer.mlp.shared_expert
            for k, i0 in enumerate(range(0, B, 32)):
                i1 = min(i0 + 32, B)
                bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                for is_rcm, h_buf, hm_l, mi_l, min_l in (
                    (False, h_ora_buf, ora_hm, ora_mi, ora_min),
                    (True, h_rcm_buf, rcm_hm, rcm_mi, rcm_min),
                ):
                    h = h_buf[k].to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    hm_l.append(hm.to(torch.float16).cpu())
                    mi_l.append(mi.to(torch.float16).cpu())
                    min_l.append(mf.to(torch.float16).cpu())
                    for j in range(i1 - i0):
                        nv = int(ba[j].sum().item())
                        if nv <= 4:
                            continue
                        xm = m_in[j, 4:nv].float().cpu()
                        if (i0 + j) < n_tr_d:
                            if is_rcm or L == 0:
                                x_tr_l.append(xm)
                        else:
                            if is_rcm:
                                x_va_l.append(xm)
            x_tr = torch.cat(x_tr_l, dim=0).to(dev)
            x_va = torch.cat(x_va_l, dim=0).to(dev)
            y_va = _tgt(x_va)
            p_tr = F.softmax(F.linear(x_tr, rw_f) / max(tp_L, 1e-4), dim=-1)
            p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms
            mu_r, S_r = build_river_geometry(x_tr)

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw_f) / max(tp_L, 1e-4), dim=-1) * inv_pr

            def _stream(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe_loc = draw_weight_anchored_river_batch(x_tr, mu_r, S_r, n_local=20480, n_global=4096, sigma_local=0.22, seed=91000 + L * 100 + sw)
                zm = sample_zero_text_measures(w_L, chunks_L, embed_cov, n_samples=8192, dev=dev, seed=92000 + L * 100 + sw, router_temp=min(tp_L, 1.5))
                xe = torch.cat([xe_loc, zm["Z4_Combined_FE_Atlas"]], dim=0)
                return xe, _pr(xe), _tgt(xe)

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_tr[:4096], p_tr[:4096], M_use, M=M_L, mirror_cap=mc_L)

        res = fit_dual_metric_uniswiglu_tc(
            x_va, _pr(x_va), y_va, G0, U0, R0 * p_rms, L_use, _stream,
            mirror_cap=mc_L, n_sweeps=int(args.n_sweeps), n_cg=int(args.n_cg),
        )
        op_L = UniSwiGLUCoreOp(
            w0=res["w0"].to(engine.dtype),
            g_mat=res["G"].to(engine.dtype),
            u_mat=res["U"].to(engine.dtype),
            d_mat=res["D_mat"].to(engine.dtype),
            r_mat=res["R"].to(engine.dtype),
            p_bar=torch.full((256,), 1.0 / 256.0, dtype=torch.float32, device=dev),
            c_route=torch.empty((0,), dtype=torch.float32, device=dev),
            inv_pc_rms=inv_pr,
            chart_temp=tp_L,
            mirror_cap=mc_L,
            out_scale=1.0,
        ).to(dev).eval()
        ops_gpu.append(op_L)
        pack_uniswiglu_layer(op_L, L, export_sd)
        tot_core_params += sum(b.numel() for b in op_L.buffers())

        # Advance Tier-1 buffers if active
        if args.source == "tier1":
            assert h_ora_buf is not None and h_rcm_buf is not None and ids_all is not None
            B = int(ids_all.shape[0])
            se = layer.mlp.shared_expert
            for k, i0 in enumerate(range(0, B, 32)):
                bs_k = min(32, B - i0)
                T_k = int(ids_all.shape[1])
                mf_o = ora_min[k].to(dev, dtype=engine.dtype)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * se(mf_o)
                yo = eval_chunks_mode(chunks_L, mf_o.float(), rw_f, "soft", tp_L, (mc_L if mc_L > 0 else None), sc_L).to(engine.dtype) + sh_o
                h_ora_buf[k] = (ora_hm[k].to(dev, dtype=engine.dtype) + (yo.view(bs_k, T_k, D).unsqueeze(-2) * ora_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

                mf_r = rcm_min[k].to(dev, dtype=engine.dtype)
                sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * se(mf_r)
                rl_r = F.linear(mf_r.float(), rw_f)
                yr = op_L(mf_r, mf_r, router_logits=rl_r).to(engine.dtype) + sh_r
                h_rcm_buf[k] = (rcm_hm[k].to(dev, dtype=engine.dtype) + (yr.view(bs_k, T_k, D).unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

        layer_logs.append({"L": L, "M": M_L, "temp": tp_L, "cap": mc_L, "sc": round(sc_L, 3), "va_r2": res["best_va_r2"], "time_s": round(time.time() - tl, 1)})
        print(f"  [L{L:02d}/{R-1} M={M_L:4d} T={tp_L:4.2f} sc={sc_L:.2f}] va_r2={res['best_va_r2']:.4f} ({time.time()-tl:.1f}s)", flush=True)
        del chunks_L, metrics, G0, U0, R0, res
        torch.cuda.empty_cache()

    ckpt_path = out_dir / f"rcm_{args.tag}_40L.safetensors"
    save_safetensors(export_sd, str(ckpt_path))
    core_B = round(tot_core_params / 1e9, 4)
    tot_B = round(2.07 + core_B, 4)
    print(f"\n[zt_foundry_40L] Forged {ckpt_path.name}: core={core_B:.4f}B | total_int4={tot_B:.4f}B in {(time.time()-t0)/60:.2f} min!", flush=True)

    # Honest GPU 26-probe microscope + 4-Room Interactive Socratic Interview (core_mult = 1.0 FIXED — ZERO probe tuning!)
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            rl = F.linear(mf, layer.mlp.gate.weight)
            co = ops_gpu[L](mf, mf, rl)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
        lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    probes_eval = score_variant_logits(lg_p, probes, engine.tokenizer)["summary"]
    socratic_eval = run_full_4room_socratic_gpu(engine, ops_gpu, label=args.tag, max_new_tokens=96, core_mult=1.0)
    sealed_eval = None
    if float(socratic_eval.get("mean_rep4", 1.0)) < 0.15 and not bool(socratic_eval.get("trivia_leaked", True)):
        sealed_eval = run_sealed_blind_socratic_gpu(engine, ops_gpu, label=args.tag, max_new_tokens=112)

    payload = {
        "tag": args.tag,
        "source": args.source,
        "use_circuit_metric": bool(args.use_circuit_metric),
        "external_datasets_used": 0,
        "training_steps": 0,
        "core_B": core_B,
        "total_int4_B": tot_B,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "probes_m100": probes_eval,
        "socratic_4room": socratic_eval,
        "sealed_blind": sealed_eval,
        "layers": layer_logs,
    }
    _atomic_json_save(payload, out_dir / args.out_json)
    print(f"[zt_foundry_40L] DONE -> {out_dir / args.out_json}", flush=True)


if __name__ == "__main__":
    main()
