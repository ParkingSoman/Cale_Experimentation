#!/usr/bin/env python3
"""Iteration 3 (1,000x Outscope): 40-Layer Smooth-Core CAT Scan (`cat_scan_smooth_core.py`).

Ultra-fast (~3.5 min on A100), 0 SGD, 0 eval leakage, strict `no_dc`, exact `TF32=False` determinism.

Pinpoints the EXACT minimal smooth core inside `B1_Soft_T1.0_Mir128` (proven in Phase 2 to keep
`100%` of Full 35B REAS at `-75%` trivia with zero task labels!) across FOUR orthogonal axes:
  1. Pure Linear Spine Floor (`OnlyLinear W_0 x`, `0.17B` total across all 40 layers!) + live Socratic replies.
  2. Nonlinear Residual Output-Rank CAT Scan: `W_0 x + P_{r_out}(B1(x) - W_0 x)` for `r_out in {16, 32, 64, 128, 256, 512}`
     AND direct output projection `P_{r_out}(B1(x))`.
  3. Nonlinear Residual Input-Rank CAT Scan: `W_0 x + (B1(P_{r_in} x) - W_0(P_{r_in} x))` for `r_in in {128, 256, 512, 1024}`
     (keeping `100%` full-2048-D linear spine `W_0 x` intact!) + joint `(r_in, r_out)` bottlenecks.
  4. Depth Nonlinearity Necessity CAT Scan: `W_0 x` everywhere, turning nonlinear `R_L` ON only in
     10 Full-Attn layers, 30 DeltaNet layers, even 20L, odd 20L, or dropping early/mid/late 10L blocks!
  5. Fine Smoothness Frontier: `Soft T in {0.75, 1.00, 1.15, 1.30}` + `Soft_T1.0 + HK_0.50`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    _collect_diverse_texts,
    build_ellipsoid_stencil,
    eval_field_metrics,
    solve_ridge_eigen_cv,
    spectrum_summary_from_evals,
)
from smooth_core_oracle_curve import (  # noqa: E402
    eval_local_weierstrass_hk,
    eval_nf4_moe_smooth,
)
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from tangent_atlas_and_subspace_probe import (  # noqa: E402
    forward_40l_custom_moe,
    generate_40l_custom_greedy,
)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, N = 32, 256
    x = torch.randn(N, D)
    w_true = torch.randn(D, D) * 0.2
    u_r = torch.linalg.qr(torch.randn(D, 4))[0]
    y = F.linear(x, w_true) + (x[:, :4].pow(2) @ u_r.T)
    w0, st = solve_ridge_eigen_cv(x[:200], y[:200], x[200:], y[200:])
    r = y - F.linear(x, w0)
    co = r.T @ r
    _, vo = torch.linalg.eigh(co)
    u4 = vo[:, -4:]
    y_proj = F.linear(x, w0) + (r @ u4) @ u4.T
    m = eval_field_metrics(y, y_proj)
    assert m["r2"] > 0.99, f"Residual projection failed: {m}"
    print(f"[cat_scan_smooth_core SMOKE PASS — 0 SGD] lin_r2={st['r2_va']} | res_proj_r4_r2={m['r2']}!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_docs", type=int, default=80)
    ap.add_argument("--seq_len", type=int, default=128)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # 1. Collect real diverse token states across all 40 layers (tr=60 docs, va=20 docs — ~35s!)
    docs = _collect_diverse_texts(n_docs=args.n_docs, seed=5050)
    seqs: List[List[int]] = []
    for txt in docs:
        ids = engine.tokenizer.encode(txt, add_special_tokens=False)[: args.seq_len]
        if len(ids) >= 48:
            seqs.append(ids)
    n_tr_docs = (3 * len(seqs)) // 4
    all_L = list(range(R))
    x_tr_l: List[List[torch.Tensor]] = [[] for _ in range(R)]
    x_va_l: List[List[torch.Tensor]] = [[] for _ in range(R)]
    y_raw_tr_l: List[List[torch.Tensor]] = [[] for _ in range(R)]
    y_raw_va_l: List[List[torch.Tensor]] = [[] for _ in range(R)]

    print(f"[catscan] Collecting 40-layer real states ({len(seqs)} docs: tr={n_tr_docs}, va={len(seqs)-n_tr_docs})...", flush=True)
    for s0 in range(0, len(seqs), 8):
        batch = seqs[s0 : min(s0 + 8, len(seqs))]
        b_c = len(batch)
        t_c = max(len(s) for s in batch)
        t_ids = torch.full((b_c, t_c), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((b_c, t_c), dtype=torch.long, device=dev)
        for bi, s in enumerate(batch):
            t_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=all_L)
        for bi, s in enumerate(batch):
            si = s0 + bi
            sl = len(s)
            if sl <= 8:
                continue
            for L in range(R):
                xm = out["m_in"][L][bi, 8:sl].float()
                ym = out["moe_out"][L][bi, 8:sl].float()
                if si < n_tr_docs:
                    x_tr_l[L].append(xm)
                    y_raw_tr_l[L].append(ym)
                else:
                    x_va_l[L].append(xm)
                    y_raw_va_l[L].append(ym)
        del out, t_ids, am

    # 2. Precompute ALL 40 layers' exact `W_0_soft`, `W_0_raw`, `U_res_out`, `U_full_out`, `V_in_pca`, `hk_stencils`, `raw_rms` (~30s!)
    w0_soft_by_L: List[torch.Tensor] = []     # [D, D] bf16 GPU (only 320 MB for all 40L!)
    w0_raw_by_L: List[torch.Tensor] = []      # [D, D] bf16 GPU
    u_res_by_L: List[torch.Tensor] = []       # [D, 512] bf16 CPU (top-512 output modes of R = B1 - W0 x)
    u_full_by_L: List[torch.Tensor] = []      # [D, 512] bf16 CPU (top-512 output modes of B1)
    v_in_by_L: List[torch.Tensor] = []        # [D, 1024] bf16 CPU (top-1024 input manifold modes)
    hk_stencils: List[torch.Tensor] = []
    x_cal_sub: List[torch.Tensor] = []
    raw_rms_by_L: List[float] = []
    layer_geom: List[Dict[str, Any]] = []

    print("[catscan] Solving 40-layer W_0 spines + residual input/output bases (0 SGD)...", flush=True)
    for L in range(R):
        xtr = torch.cat(x_tr_l[L], dim=0).to(dev)
        xva = torch.cat(x_va_l[L], dim=0).to(dev)
        yr_tr = torch.cat(y_raw_tr_l[L], dim=0).to(dev)
        yr_va = torch.cat(y_raw_va_l[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)

        raw_rms_by_L.append(float(yr_tr.pow(2).mean().sqrt().clamp_min(1e-6).item()))
        step = max(1, xtr.shape[0] // 512)
        x_cal_sub.append(xtr[::step][:512].to(engine.dtype).contiguous())

        # Exact B1_Soft_T1.0_Mir128 outputs on real tokens
        ys_tr = eval_nf4_moe_smooth(engine.moe_nf4[L], xtr.bfloat16(), rw, routing_mode="soft", temp=1.0, mirror_cap=1.28).float()
        ys_va = eval_nf4_moe_smooth(engine.moe_nf4[L], xva.bfloat16(), rw, routing_mode="soft", temp=1.0, mirror_cap=1.28).float()

        w0_s, st_s = solve_ridge_eigen_cv(xtr, ys_tr, xva, ys_va)
        w0_r, st_r = solve_ridge_eigen_cv(xtr, yr_tr, xva, yr_va)
        w0_soft_by_L.append(w0_s.to(torch.bfloat16).contiguous())
        w0_raw_by_L.append(w0_r.to(torch.bfloat16).contiguous())

        # Residual output spectrum & basis (R = B1 - W_0 x)
        res_tr = ys_tr - F.linear(xtr, w0_s)
        res_va = ys_va - F.linear(xva, w0_s)
        c_res = (res_tr.double().T @ res_tr.double()) / float(xtr.shape[0])
        c_res = 0.5 * (c_res + c_res.T)
        ev_ro, vec_ro = torch.linalg.eigh(c_res)
        ev_ro = ev_ro.clamp_min(0.0).flip(0)
        vec_ro = vec_ro.flip(1)
        u_res_by_L.append(vec_ro[:, :512].to(torch.bfloat16).cpu().contiguous())

        # Direct full output basis of B1
        c_fo = (ys_tr.double().T @ ys_tr.double()) / float(xtr.shape[0])
        c_fo = 0.5 * (c_fo + c_fo.T)
        ev_fo, vec_fo = torch.linalg.eigh(c_fo)
        vec_fo = vec_fo.flip(1)
        u_full_by_L.append(vec_fo[:, :512].to(torch.bfloat16).cpu().contiguous())

        # Input manifold basis & centered HK stencil
        c_in = (xtr.double().T @ xtr.double()) / float(xtr.shape[0])
        c_in = 0.5 * (c_in + c_in.T)
        ev_in, vec_in = torch.linalg.eigh(c_in)
        v_in_by_L.append(vec_in[:, -1024:].flip(1).to(torch.bfloat16).cpu().contiguous())

        xc_c = xtr.double() - xtr.double().mean(dim=0, keepdim=True)
        cov_c = (xc_c.T @ xc_c) / float(max(xtr.shape[0] - 1, 1))
        cov_c = 0.5 * (cov_c + cov_c.T)
        ev_c, vc_c = torch.linalg.eigh(cov_c)
        hk_stencils.append(build_ellipsoid_stencil(vc_c, ev_c.clamp_min(1e-10).sqrt(), n_pairs=6, seed=8000 + L))

        # Log how much of B1's total variance is captured by W0 + top-r_out residual on held-out real tokens!
        cap_out = {}
        y_va_w0 = F.linear(xva, w0_s)
        for ro in (16, 32, 64, 128, 256, 512):
            ur = vec_ro[:, :ro].float()
            yp = y_va_w0 + (res_va @ ur) @ ur.T
            cap_out[f"r{ro}"] = eval_field_metrics(ys_va, yp)["r2"]

        layer_geom.append({
            "L": L,
            "layer_type": engine.layers[L].layer_type,
            "w0_soft_va_r2": st_s["r2_va"],
            "w0_raw_va_r2": st_r["r2_va"],
            "res_out_spec": spectrum_summary_from_evals(ev_ro),
            "full_out_spec": spectrum_summary_from_evals(ev_fo.clamp_min(0.0).flip(0)),
            "in_spec": spectrum_summary_from_evals(ev_in.clamp_min(0.0).flip(0)),
            "w0_plus_res_out_va_r2": cap_out,
        })
        del xtr, xva, yr_tr, yr_va, ys_tr, ys_va, res_tr, res_va, c_res, c_fo, c_in, cov_c
        x_tr_l[L] = []
        x_va_l[L] = []
        y_raw_tr_l[L] = []
        y_raw_va_l[L] = []
        if (L + 1) % 10 == 0 or L == R - 1:
            g = layer_geom[-1]
            print(
                f"  [L{L:02d}] W0_soft={g['w0_soft_va_r2']:.3f} W0_raw={g['w0_raw_va_r2']:.3f} | "
                f"res_out_er={g['res_out_spec']['eff_rank']:5.1f} | W0+res_r64={g['w0_plus_res_out_va_r2']['r64']:.3f} "
                f"r128={g['w0_plus_res_out_va_r2']['r128']:.3f} r256={g['w0_plus_res_out_va_r2']['r256']:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    torch.cuda.empty_cache()

    # 3. Prepare fast batched 26-probe microscope (`mb = 13`) + Socratic prompts for fast linear/winner variants!
    probes = build_microscope_probes()
    probe_ids_list: List[List[int]] = []
    for pr in probes:
        fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}])
        probe_ids_list.append(engine.tokenizer.encode(fmt, add_special_tokens=False))
    probe_batches: List[Tuple[torch.Tensor, torch.Tensor, List[int]]] = []
    for b0 in range(0, len(probe_ids_list), 13):
        sub = probe_ids_list[b0 : min(b0 + 13, len(probe_ids_list))]
        tmax = max(len(s) for s in sub)
        t_b = torch.full((len(sub), tmax), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(sub), tmax), dtype=torch.long, device=dev)
        lens_b = []
        for bi, s in enumerate(sub):
            t_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
            lens_b.append(len(s) - 1)
        probe_batches.append((t_b, am_b, lens_b))

    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain briefly.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    # Helper: calibrate RMS scales for any MoE function (cap at 6.0)
    def _cal_rms(fn_raw: Callable[[int, torch.Tensor], torch.Tensor], cap_max: float = 6.0) -> List[float]:
        scs = []
        for L in range(R):
            ys = fn_raw(L, x_cal_sub[L]).float()
            sr = float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())
            ratio = sr / max(raw_rms_by_L[L], 1e-6)
            scs.append(min(cap_max, max(0.5, 1.0 / max(ratio, 1.0 / cap_max))))
        return scs

    # Pre-cache B1_Soft_T1.0_Mir128 RMS scales once (reused across all B1-based CAT scan probes -> ~4s per variant!)
    def _b1_raw(L: int, xm: torch.Tensor) -> torch.Tensor:
        return eval_nf4_moe_smooth(
            engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=1.0, mirror_cap=1.28
        )
    b1_scs = _cal_rms(_b1_raw, cap_max=4.0)

    def _run_probe(
        name: str,
        fn_raw: Callable[[int, torch.Tensor], torch.Tensor],
        rms_mode: str = "recal",  # "none" | "b1" | "recal"
        run_live_gen: bool = False,
    ) -> Dict[str, Any]:
        tv = time.time()
        if rms_mode == "none":
            scs = [1.0] * R
        elif rms_mode == "b1":
            scs = b1_scs
        else:
            scs = _cal_rms(fn_raw, cap_max=6.0)
        fn = lambda L, xm: fn_raw(L, xm) * scs[L]
        logits_list: List[torch.Tensor] = []
        for t_b, am_b, lens_b in probe_batches:
            lg_b = forward_40l_custom_moe(engine, t_b, am_b, fn)
            for bi, pos_end in enumerate(lens_b):
                logits_list.append(lg_b[bi, pos_end].cpu())
        ev = score_variant_logits(torch.stack(logits_list, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]

        gens: List[Dict[str, str]] = []
        if run_live_gen:
            for sp in socratic_prompts:
                ans = generate_40l_custom_greedy(engine, sp, fn, max_new_tokens=48)
                gens.append({"prompt": sp, "reply": ans})

        mean_sc = round(sum(scs) / R, 2)
        print(
            f"  [{name:<32} ({time.time()-tv:4.1f}s, sc={mean_sc:4.2f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
            f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
            f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        for g in gens:
            print(f"      [Live] {g['prompt'][:42]!r} -> {g['reply'][:115]!r}", flush=True)
        return {
            "mean_rms_scale": mean_sc,
            "elapsed_s": round(time.time() - tv, 1),
            "four_axis": ev,
            "live_socratic": gens,
        }

    print("\n=== 40-LAYER SMOOTH-CORE CAT SCAN (ALL 4 AXES, FAST BATCHED) ===", flush=True)
    res: Dict[str, Any] = {}

    # --- AXIS 0: Baselines & Pure `0.17B` Linear Spine Floor (FAST LIVE GEN!) ---
    res["A0_Raw_35B"] = _run_probe(
        "A0_Raw_35B",
        lambda L, xm: eval_nf4_moe_smooth(engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="top8"),
        rms_mode="none",
    )
    res["B1_SoftT1_Mir128_RMS"] = _run_probe("B1_SoftT1_Mir128_RMS", _b1_raw, rms_mode="b1")
    res["Lin0_W0soft_0.17B_B1sc"] = _run_probe(
        "Lin0_W0soft_0.17B_B1sc",
        lambda L, xm: F.linear(xm, w0_soft_by_L[L]),
        rms_mode="b1", run_live_gen=True,
    )
    res["Lin0_W0soft_0.17B_Recal"] = _run_probe(
        "Lin0_W0soft_0.17B_Recal",
        lambda L, xm: F.linear(xm, w0_soft_by_L[L]),
        rms_mode="recal", run_live_gen=True,
    )
    res["Lin0_W0raw_0.17B_Raw"] = _run_probe(
        "Lin0_W0raw_0.17B_Raw",
        lambda L, xm: F.linear(xm, w0_raw_by_L[L]),
        rms_mode="none", run_live_gen=True,
    )
    res["Lin0_W0raw_0.17B_Recal"] = _run_probe(
        "Lin0_W0raw_0.17B_Recal",
        lambda L, xm: F.linear(xm, w0_raw_by_L[L]),
        rms_mode="recal", run_live_gen=True,
    )

    # --- AXIS 1: Nonlinear Residual Output Rank CAT Scan (`W_0 x + P_{r_out}(B1(x) - W_0 x)`) ---
    for ro in (16, 32, 64, 128, 256, 512):
        def _mk_res_out(_ro=ro):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                y_w0 = F.linear(xm, w0_soft_by_L[L])
                y_nl = _b1_raw(L, xm) - y_w0
                u = u_res_by_L[L][:, :_ro].to(dev)
                return y_w0 + (y_nl @ u) @ u.T
            return _f
        res[f"ResOut_r{ro}_B1sc"] = _run_probe(f"ResOut_r{ro}_B1sc", _mk_res_out(ro), rms_mode="b1")

    for ro in (64, 128, 256, 512):
        def _mk_full_out(_ro=ro):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                y = _b1_raw(L, xm)
                u = u_full_by_L[L][:, :_ro].to(dev)
                return (y @ u) @ u.T
            return _f
        res[f"FullOut_r{ro}_Recal"] = _run_probe(f"FullOut_r{ro}_Recal", _mk_full_out(ro), rms_mode="recal")

    # --- AXIS 2: Nonlinear Residual Input Rank CAT Scan (`W_0 x + R(P_{r_in} x)`) ---
    for ri in (128, 256, 512, 1024):
        def _mk_res_in(_ri=ri):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                y_w0 = F.linear(xm, w0_soft_by_L[L])
                v = v_in_by_L[L][:, :_ri].to(dev)
                xp = (xm @ v) @ v.T
                y_nl = _b1_raw(L, xp) - F.linear(xp, w0_soft_by_L[L])
                return y_w0 + y_nl
            return _f
        res[f"ResIn_r{ri}_B1sc"] = _run_probe(f"ResIn_r{ri}_B1sc", _mk_res_in(ri), rms_mode="b1")

    # Joint `(r_in, r_out)` bottleneck keeping full `2048`-D `W_0 x`!
    for ri, ro in ((256, 128), (512, 128), (512, 256)):
        def _mk_joint(_ri=ri, _ro=ro):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                y_w0 = F.linear(xm, w0_soft_by_L[L])
                v = v_in_by_L[L][:, :_ri].to(dev)
                u = u_res_by_L[L][:, :_ro].to(dev)
                xp = (xm @ v) @ v.T
                y_nl = _b1_raw(L, xp) - F.linear(xp, w0_soft_by_L[L])
                return y_w0 + (y_nl @ u) @ u.T
            return _f
        res[f"Joint_ri{ri}_ro{ro}_B1sc"] = _run_probe(f"Joint_ri{ri}_ro{ro}_B1sc", _mk_joint(ri, ro), rms_mode="b1")

    # --- AXIS 3: Depth Nonlinearity Necessity CAT Scan (Where Does Nonlinearity Actually Matter?) ---
    full_attn_set = {L for L in range(R) if engine.layers[L].layer_type != "linear_attention"}
    depth_masks = [
        ("NL_OnlyFullAttn10", full_attn_set),
        ("NL_OnlyDeltaNet30", set(range(R)) - full_attn_set),
        ("NL_DropEarly10",    set(range(10, R))),
        ("NL_DropMid10",      set(range(0, 15)) | set(range(25, R))),
        ("NL_DropLate10",     set(range(0, 30))),
        ("NL_OnlyEven20",     {L for L in range(R) if L % 2 == 0}),
        ("NL_OnlyOdd20",      {L for L in range(R) if L % 2 == 1}),
    ]
    for dname, active_set in depth_masks:
        def _mk_depth(_aset=active_set):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                if L in _aset:
                    return _b1_raw(L, xm)
                return F.linear(xm, w0_soft_by_L[L])
            return _f
        res[dname] = _run_probe(dname, _mk_depth(active_set), rms_mode="b1")

    # --- AXIS 4: Fine Smooth-Router Temperature & HK Frontier (Locking Down `>=61%` REAS + `0%` Trivia!) ---
    for tv in (0.75, 1.15, 1.30):
        res[f"Soft_T{tv:.2f}_Mir128_RMS"] = _run_probe(
            f"Soft_T{tv:.2f}_Mir128_RMS",
            lambda L, xm, _tv=tv: eval_nf4_moe_smooth(
                engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=_tv, mirror_cap=1.28
            ),
            rms_mode="recal",
        )
    res["Soft_T1.00_Mir128_HK0.50_RMS"] = _run_probe(
        "Soft_T1.00_Mir128_HK0.50_RMS",
        lambda L, xm: eval_local_weierstrass_hk(
            lambda z: _b1_raw(L, z.to(engine.dtype)).float(), xm.float(), hk_stencils[L], sigma=0.50
        ).to(engine.dtype),
        rms_mode="recal",
    )

    out_json = out_dir / "cat_scan_smooth_core.json"
    _atomic_json_save(
        {
            "phase": "iter3_40L_smooth_core_cat_scan",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layer_geom": layer_geom,
            "variants": res,
        },
        out_json,
    )
    print(f"\n[catscan] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
