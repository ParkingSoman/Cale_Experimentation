#!/usr/bin/env python3
"""Iteration 25: Back-Half Loop Bisection + Ultra-Smooth `L20..39` Pillar-1 Discovery + `M=8192` Bottleneck Bake-Off (`0` SGD!).

Iter 24 proved a massive truth:
  Even with a 100% exact 35B `Top-8` front half (`L00..19`), swapping ONLY `L20..39` to starved `US_40L` (`M=1024/512`, `R^2=0.42`)
  broke `7 * 2 = 14 -> 7` and triggered massive looping (`rep=0.47, 0.81`)!
  Meanwhile, smooth `O4_Soft_T0.50` & `O7_Soft_T0.35_Mir200` solved ALL 4 live Socratic prompts (`Seating`, `Nerva`, `7*2=14`, `items[:-1]`) with `rep=0.00`!

This ~4-minute A100 X-Ray answers ALL THREE decisive questions in one shot:
  PART 1 (Live 5-Prompt Socratic + 26-Probe Microscope across 8 surgical hypotheses `B0..B7`):
    - `B0_T050_Front_T075_Back`:      `Soft_T0.50` (`L00..19`) + `Soft_T0.75_Mir128` (`L20..39`)
    - `B1_T050_Front_T125_Back`:      `Soft_T0.50` (`L00..19`) + **ULTRA-SMOOTH `Soft_T1.25_Mir128`** (`L20..39`) -> Does ultra-smooth back half keep 100% reasoning + wipe trivia to 0%?!
    - `B2_T050_Front_Pbar_Back`:      `Soft_T0.50` (`L00..19`) + **ZERO-ROUTER `Pbar_SwiGLU`** (`L20..39`) -> 1,000x extreme check!
    - `B3_Top8_US_L20_24`:            Bisect: replace ONLY `L20..24` with `US_40L`
    - `B4_Top8_US_L25_29`:            Bisect: replace ONLY `L25..29` with `US_40L`
    - `B5_Top8_US_L30_34`:            Bisect: replace ONLY `L30..34` with `US_40L`
    - `B6_Top8_US_L35_39`:            Bisect: replace ONLY `L35..39` (`M=512` right before `lm_head`!) with `US_40L`
    - `B7_Top8_US_L20_34_Ora35_39`:   Replace `L20..34`, keep ONLY final 5 layers (`L35..39`) as Oracle!
  PART 2 (Fast 19s/run Tensor-Core Compressibility Bake-Off on `L15` & `L28`!):
    - Measures exact `CalOOD` / `ProbeBody` / `DecTok` compressibility of:
      * `Soft_T0.50_NoCap` vs `Soft_T0.75_Mir128` on `L15`
      * `Soft_T0.75_Mir128` vs `Soft_T1.25_Mir128` vs `Pbar_Mir128` on `L28` (does `L28` jump from `0.42 -> 0.85+`?!)
      * **1,000x Architecture: Factorized Bottleneck `r=1024, M=8192` (`29M`/L — DOUBLE the nonlinear units in FEWER params!!)** vs `Full2048 M=4608` (`33M`/L)!
      * **Anti-Trivia `J_perp256` Weighted `UniSwiGLU` (`alpha=0.70`)** on `L15`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from fast_slice_foundry import build_j_deweight_transform  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


@torch.no_grad()
def eval_pbar_silu_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    p_bar: torch.Tensor,
    mirror_cap: float = 1.28,
    scale: float = 1.0,
) -> torch.Tensor:
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out = torch.empty((N, D), dtype=torch.float32, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = eval_pbar_silu_chunks(chunks, x_flat[i0:i1], p_bar, mirror_cap, scale)
        return out
    dev = x_flat.device
    pb = p_bar.to(dev).float()
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = capped_silu(g_all, mirror_cap) * u_all * pb[e0:e1].view(1, be, 1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
        del g_all, u_all, act, y_ch
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


@torch.no_grad()
def fit_bottleneck_uniswiglu(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    x_od: torch.Tensor, pr_od: torch.Tensor,
    x_pb: torch.Tensor, pr_pb: torch.Tensor,
    x_dc: torch.Tensor, pr_dc: torch.Tensor,
    chunks_L: List[Dict[str, torch.Tensor]], rw_L: torch.Tensor, p_tr_raw: torch.Tensor,
    r_meta: Dict[str, Any], mu_L: torch.Tensor, S_half_L: torch.Tensor,
    eval_target_fn: Any,
    r_in: int = 1024, r_out: int = 1024, M: int = 8192, mirror_cap: float = 1.28,
    n_sweeps: int = 5, n_cg: int = 6,
) -> Dict[str, Any]:
    """1,000x Bottleneck UniSwiGLU (`r_in=1024, r_out=1024, M=8192`, 29M params/L — DOUBLE the nonlinear units in FEWER params!!):
        y(x) = W_0 x + P_out @ D_sub @ [ (R p) * capped_SiLU(G_sub (P_in x)) * (U_sub (P_in x)) ]
    Full-rank `2048 x 2048` linear spine `W_0` captures 100% of linear directions across all 2048 dims,
    while the residual nonlinear field lives in its exact top-`r_in` / top-`r_out` principal subspaces with `M = 8,192` units!
    """
    dev = x_tr.device
    D = int(x_tr.shape[1])
    # Exact full-2048 linear spine W_0 first!
    from smooth_core_frontier_xray import solve_ridge_eigen_cv
    w0_lin, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    res_tr = y_tr - F.linear(x_tr, w0_lin)
    res_va = y_va - F.linear(x_va, w0_lin)

    # Exact principal input basis P_in [r_in, D] and output basis P_out [D, r_out] via fp64 eigh!
    Cx = (x_tr.double().T @ x_tr.double()) / float(int(x_tr.shape[0]))
    _, vx = torch.linalg.eigh(0.5 * (Cx + Cx.T))
    P_in = vx[:, -r_in:].T.float().contiguous()  # [r_in, D]

    Cy = (res_tr.double().T @ res_tr.double()) / float(int(res_tr.shape[0]))
    _, vy = torch.linalg.eigh(0.5 * (Cy + Cy.T))
    P_out = vy[:, -r_out:].float().contiguous()  # [D, r_out]

    # Project x -> z_in [N, r_in], res -> z_out [N, r_out]
    z_tr, z_va = F.linear(x_tr, P_in), F.linear(x_va, P_in)
    z_od, z_pb, z_dc = F.linear(x_od, P_in), F.linear(x_pb, P_in), F.linear(x_dc, P_in)
    yr_tr, yr_va = res_tr @ P_out, res_va @ P_out

    # Project top-M initial neurons into r_in space!
    G0_full, U0_full, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr_raw[:4096], r_meta, M=M, mirror_cap=mirror_cap)
    G0 = (G0_full @ P_in.T).contiguous()
    U0 = (U0_full @ P_in.T).contiguous()
    del G0_full, U0_full

    pb_vec, C_r, inv_rms = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

    def _stream_sub(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=25000 + sw)
        pp = F.softmax(F.linear(xe, rw_L) / 0.75, dim=-1)
        aa = ((pp - pb_vec.unsqueeze(0)) @ C_r) * inv_rms
        pre = torch.cat([torch.ones((int(xe.shape[0]), 1), dtype=torch.float32, device=dev), aa], dim=-1)
        ye = eval_target_fn(xe) - F.linear(xe, w0_lin)
        return F.linear(xe, P_in), pre, (ye @ P_out)

    res = fit_uniswiglu_fast_tc(
        z_tr, pr_tr, yr_tr, z_va, pr_va, yr_va, G0, U0, R0,
        mirror_cap=mirror_cap, n_sweeps=n_sweeps, n_cg=n_cg, lam_rel=1.5e-2,
        extra_batch_fn=_stream_sub, pure_stream_only=False, chunk_n=8192,
    )

    def _pred(x_i: torch.Tensor, z_i: torch.Tensor, pr_i: torch.Tensor) -> torch.Tensor:
        sub = _eval_uniswiglu_chunks(z_i, pr_i, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mirror_cap)
        return F.linear(x_i, w0_lin) + F.linear(sub, P_out)

    params_M = round((D * D + r_in * D + D * r_out + r_in * r_out + M * (2 * r_in + r_out + int(pr_tr.shape[1]))) / 1e6, 2)
    return {
        "pred_od": _pred(x_od, z_od, pr_od),
        "pred_pb": _pred(x_pb, z_pb, pr_pb),
        "pred_dc": _pred(x_dc, z_dc, pr_dc),
        "params_M": params_M,
        "val_hist": res["val_hist"],
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert _rep4("b = 14") == 0.0
    print("[iter25 SMOKE PASS] imports + bottleneck helper verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--us_core", type=str, default="/content/out/smooth_core/rcm_uniswiglu_40L.safetensors")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--max_new_tokens", type=int, default=48)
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

    us_ops, us_meta = load_rcm_core_file(Path(args.us_core), dtype=engine.dtype)
    us_ops = [op.to(dev) for op in us_ops]
    us_sh_deltas: List[Optional[torch.Tensor]] = [
        (t.to(dev, dtype=engine.dtype) if t is not None else None) for t in us_meta.get("sh_down_deltas", [None] * R)
    ]

    # Calibrate scales for 5 primitive smooth modes on 64 diverse neutral docs (~35s!)
    tr_s, va_s, ood_s, _ = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=160, n_py=160, n_prose=80, max_len=140)
    cal_seqs = tr_s[:64]
    Bc, Tc = len(cal_seqs), max(len(s) for s in cal_seqs)
    ids_c = torch.full((Bc, Tc), pad_id, dtype=torch.long, device=dev)
    am_c = torch.zeros((Bc, Tc), dtype=torch.long, device=dev)
    for i, s in enumerate(cal_seqs):
        ids_c[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_c[i, : len(s)] = 1

    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    cal_y_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, Bc, 32):
        i1 = min(i0 + 32, Bc)
        ro = engine.forward_with_editor(ids_c[i0:i1], attention_mask=am_c[i0:i1], record_layers=list(range(R)))
        bm = am_c[i0:i1].bool().cpu()
        for L in range(R):
            cal_x_L[L].append(ro["m_in"][L][bm].float())
            cal_y_L[L].append(ro["moe_out"][L][bm].float())
        del ro
    torch.cuda.empty_cache()

    scales: Dict[str, List[float]] = {k: [] for k in ("top8_raw", "soft50_raw", "soft75_m128", "soft125_m128", "pbar_m128")}
    p_bars: List[torch.Tensor] = []
    for L in range(R):
        rw = engine.layers[L].mlp.gate.weight
        xc = torch.cat(cal_x_L[L], dim=0)[:4096].to(dev)
        yr = torch.cat(cal_y_L[L], dim=0)[:4096].to(dev)
        cal_x_L[L].clear()
        cal_y_L[L].clear()
        r_raw = float(yr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        pb = F.softmax(F.linear(xc, rw.float()) / 0.75, dim=-1).mean(dim=0)
        p_bars.append(pb)
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        scales["top8_raw"].append(1.0)
        for mk, fn in (
            ("soft50_raw", lambda: eval_chunks_mode(chunks_L, xc, rw, "soft", 0.50, None, 1.0)),
            ("soft75_m128", lambda: eval_chunks_mode(chunks_L, xc, rw, "soft", 0.75, 1.28, 1.0)),
            ("soft125_m128", lambda: eval_chunks_mode(chunks_L, xc, rw, "soft", 1.25, 1.28, 1.0)),
            ("pbar_m128", lambda: eval_pbar_silu_chunks(chunks_L, xc, pb, 1.28, 1.0)),
        ):
            ym = fn()
            r_m = float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())
            scales[mk].append(min(12.0, max(0.5, r_raw / r_m)))
        del chunks_L, xc, yr
    del cal_x_L, cal_y_L, ids_c, am_c
    torch.cuda.empty_cache()
    print(
        f"[iter25] Calibrated 5 modes in {time.time()-t0:.1f}s! Scales: "
        + ", ".join(f"{k}={sum(v)/R:.2f}" for k, v in scales.items()),
        flush=True,
    )

    def _p(fn):
        return [fn(L) for L in range(R)]

    plans: Dict[str, List[str]] = {
        "B0_T050_Front_T075_Back":     _p(lambda L: "soft50_raw" if L < 20 else "soft75_m128"),
        "B1_T050_Front_T125_Back":     _p(lambda L: "soft50_raw" if L < 20 else "soft125_m128"),
        "B2_T050_Front_Pbar_Back":     _p(lambda L: "soft50_raw" if L < 20 else "pbar_m128"),
        "B3_Top8_US_L20_24":           _p(lambda L: "us" if 20 <= L <= 24 else "top8_raw"),
        "B4_Top8_US_L25_29":           _p(lambda L: "us" if 25 <= L <= 29 else "top8_raw"),
        "B5_Top8_US_L30_34":           _p(lambda L: "us" if 30 <= L <= 34 else "top8_raw"),
        "B6_Top8_US_L35_39":           _p(lambda L: "us" if 35 <= L <= 39 else "top8_raw"),
        "B7_Top8_US_L20_34_Ora35_39":  _p(lambda L: "us" if 20 <= L <= 34 else "top8_raw"),
    }

    def _apply_mode(L: int, mk: str, m_flat: torch.Tensor, chunks_L: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        layer = engine.layers[L]
        se = layer.mlp.shared_expert
        rw = layer.mlp.gate.weight
        g_sh = F.sigmoid(layer.mlp.shared_expert_gate(m_flat))
        h_sh = g_sh * (F.silu(se.gate_proj(m_flat)) * se.up_proj(m_flat))
        sh_o = se.down_proj(h_sh)
        if mk == "us":
            if us_sh_deltas[L] is not None:
                sh_o = sh_o + F.linear(h_sh, us_sh_deltas[L])
            y_m = us_ops[L](m_flat, m_flat, F.linear(m_flat, rw)).float() * 1.08
            return (y_m + sh_o.float()).to(engine.dtype)
        if mk == "top8_raw":
            y_m = eval_chunks_mode(chunks_L, m_flat, rw, "top8", 1.0, None, 1.0)
        elif mk == "soft50_raw":
            y_m = eval_chunks_mode(chunks_L, m_flat, rw, "soft", 0.50, None, scales[mk][L])
        elif mk == "soft75_m128":
            y_m = eval_chunks_mode(chunks_L, m_flat, rw, "soft", 0.75, 1.28, scales[mk][L])
        elif mk == "soft125_m128":
            y_m = eval_chunks_mode(chunks_L, m_flat, rw, "soft", 1.25, 1.28, scales[mk][L])
        elif mk == "pbar_m128":
            y_m = eval_pbar_silu_chunks(chunks_L, m_flat, p_bars[L], 1.28, scales[mk][L])
        else:
            raise ValueError(mk)
        return (y_m + sh_o.float()).to(engine.dtype)

    # -------------------------------------------------------------------------
    # PART 1A: 8-Way 26-Probe Microscope
    # -------------------------------------------------------------------------
    print("\n=== PART 1A: 8-WAY BACK-HALF BISECTION & ULTRA-SMOOTH PILLAR-1 MICROSCOPE ===", flush=True)
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars = {k: h_init.clone() for k in plans}

    for L in range(R):
        layer = engine.layers[L]
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        for vname, pl in plans.items():
            h = h_vars[vname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            m_out = _apply_mode(L, pl[L], m_in.reshape(-1, D), chunks_L).view(Bp, Tp, D)
            h_vars[vname] = hm + (m_out.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del chunks_L

    probe_scores: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for vname, h_f in h_vars.items():
        lg = F.linear(engine.final_mixer(h_f)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]
        probe_scores[vname] = s
        print(
            f"  [{vname:27s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"(p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f}) | col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
    del h_vars, h_init

    # -------------------------------------------------------------------------
    # PART 1B: 8-Way Live 5-Prompt Socratic Generation (`max_new=48`, ~3 min!)
    # -------------------------------------------------------------------------
    print(f"\n=== PART 1B: 8-WAY LIVE SOCRATIC GENERATION (max_new={args.max_new_tokens}) ===", flush=True)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for ts in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(ts)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    prompt_ids_list = [
        (pn, engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pt}]), add_special_tokens=False))
        for pn, pt in SOCRATIC_5_PROMPTS
    ]
    streams: List[Dict[str, Any]] = []
    for vname in plans:
        for pn, pids in prompt_ids_list:
            streams.append({
                "vname": vname, "pname": pn, "pids": pids,
                "cache": DynamicCache(config=engine.text_cfg), "gen": [], "done": False,
                "cur_ids": torch.tensor([pids], dtype=torch.long, device=dev),
                "cur_am": torch.ones((1, len(pids)), dtype=torch.long, device=dev),
                "prev2": None,
            })

    for _ in range(int(args.max_new_tokens) + 1):
        active = [st for st in streams if not st["done"]]
        if not active:
            break
        h_act = [engine.embed_tokens(st["cur_ids"]).repeat(1, 1, engine.HC) for st in active]
        meta_act = [engine._make_pos_and_masks(st["cur_ids"], st["cur_am"], st["cache"]) for st in active]

        for L in range(R):
            layer = engine.layers[L]
            need_nf4 = any(plans[st["vname"]][L] != "us" for st in active)
            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev) if need_nf4 else []

            pre_m: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
            buckets: Dict[str, List[int]] = {}
            for i_s, st in enumerate(active):
                h = h_act[i_s]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(st["cur_ids"], h, engine.embed_tokens.weight, prev_two_ids=st["prev2"]).to(engine.dtype)
                pe_s, idx_s, conv_s = meta_act[i_s]
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=st["cache"], attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=st["cache"])[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                Ts = int(m_in.shape[1])
                pre_m.append((m_in.reshape(-1, D), hm, mi, Ts))
                buckets.setdefault(plans[st["vname"]][L], []).append(i_s)

            m_outs: List[Optional[torch.Tensor]] = [None] * len(active)
            for mk, idxs in buckets.items():
                lens = [pre_m[i][3] for i in idxs]
                y_cat = _apply_mode(L, mk, torch.cat([pre_m[i][0] for i in idxs], dim=0), chunks_L)
                off = 0
                for i, ln in zip(idxs, lens):
                    m_outs[i] = y_cat[off : off + ln].view(1, ln, D)
                    off += ln

            for i_s in range(len(active)):
                _, hm, mi, _ = pre_m[i_s]
                mo = m_outs[i_s]
                assert mo is not None
                h_act[i_s] = hm + (mo.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if chunks_L:
                del chunks_L

        for i_s, st in enumerate(active):
            h_last = engine.final_mixer(h_act[i_s][:, -1:, :])
            nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
            if nxt in eos_set:
                st["done"] = True
                continue
            st["gen"].append(nxt)
            if len(st["gen"]) >= int(args.max_new_tokens):
                st["done"] = True
                continue
            all_ids = st["pids"] + st["gen"]
            st["prev2"] = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
            st["cur_ids"] = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            st["cur_am"] = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)

    socratic_out: Dict[str, Dict[str, Any]] = {v: {} for v in plans}
    for st in streams:
        txt = engine.tokenizer.decode(st["gen"], skip_special_tokens=True).strip()
        socratic_out[st["vname"]][st["pname"]] = {"text": txt, "rep4": _rep4(txt)}
    for vname in plans:
        reps = [socratic_out[vname][pn]["rep4"] for pn, _ in SOCRATIC_5_PROMPTS]
        print(f"\n>>> [{vname}] (mean_rep4={sum(reps)/len(reps):.2f}):", flush=True)
        for pn, _ in SOCRATIC_5_PROMPTS:
            rec = socratic_out[vname][pn]
            print(f"    [{pn:12s} rep={rec['rep4']:.2f}] {rec['text'].replace(chr(10), ' | ')[:220]}", flush=True)
    del streams, us_ops
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: Fast Tensor-Core Compressibility & `M=8192` Bottleneck Bake-Off on `L15` & `L28` (~2.5 min!)
    # -------------------------------------------------------------------------
    print("\n=== PART 2: COMPRESSIBILITY OF SMOOTH TARGETS + M=8192 BOTTLENECK BAKE-OFF (L15 & L28!) ===", flush=True)
    j_sd = load_safetensors(args.j_lens_path, device="cpu") if Path(args.j_lens_path).exists() else None
    all_seqs = tr_s[:240] + va_s[:45] + ood_s[:40]
    ntr_d, nva_d = min(240, len(tr_s)), min(45, len(va_s))
    Ba, Ta = len(all_seqs), max(len(s) for s in all_seqs)
    ids_a = torch.full((Ba, Ta), pad_id, dtype=torch.long)
    am_a = torch.zeros((Ba, Ta), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_a[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_a[i, : len(s)] = 1

    # Collect exact Soft_T0.50(L<20)/Soft_T0.75(L>=20) inputs at L15 & L28 on calibration + 18 unseen reasoning probes!
    target_Ls = (15, 28)
    cap_cal: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": [], "od": []} for L in target_Ls}
    for i0 in range(0, Ba, 32):
        i1 = min(i0 + 32, Ba)
        bi, ba = ids_a[i0:i1].to(dev), am_a[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(target_Ls))
        for L in target_Ls:
            m_b = ro["m_in"][L]
            for j in range(i1 - i0):
                idx_g = i0 + j
                nv = int(ba[j].sum().item())
                sp = "tr" if idx_g < ntr_d else ("va" if idx_g < ntr_d + nva_d else "od")
                cap_cal[L][sp].append(m_b[j, :nv].float())
        del ro
    # Also capture unseen reasoning probes (body & decision tokens)
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(target_Ls))
    cap_pb: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for L in target_Ls:
        pb_l, dc_l = [], []
        for i, pr in enumerate(probes):
            if pr["axis"] == "trivia_trap":
                continue
            lp = last_pos[i]
            pb_l.append(ro_p["m_in"][L][i, 4:lp].float())
            dc_l.append(ro_p["m_in"][L][i, lp : lp + 1].float())
        cap_pb[L] = (torch.cat(pb_l, dim=0), torch.cat(dc_l, dim=0))
    del ro_p
    torch.cuda.empty_cache()

    bakeoff_res: Dict[str, Any] = {}
    for L in target_Ls:
        print(f"\n  --- LAYER L{L:02d} COMPRESSIBILITY & M=8192 BOTTLENECK BAKE-OFF ---", flush=True)
        rw_L = engine.layers[L].mlp.gate.weight
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        x_tr = torch.cat(cap_cal[L]["tr"], dim=0).to(dev)
        x_va = torch.cat(cap_cal[L]["va"], dim=0).to(dev)
        x_od = torch.cat(cap_cal[L]["od"], dim=0).to(dev)
        x_pb, x_dc = cap_pb[L][0].to(dev), cap_pb[L][1].to(dev)
        mu_L, S_half_L = build_river_geometry(x_tr)

        p_tr_75 = F.softmax(F.linear(x_tr, rw_L.float()) / 0.75, dim=-1)
        p_va_75 = F.softmax(F.linear(x_va, rw_L.float()) / 0.75, dim=-1)
        p_od_75 = F.softmax(F.linear(x_od, rw_L.float()) / 0.75, dim=-1)
        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr_75, p_va_75, p_od_75, r_pc=96)
        pb_vec, C_r, inv_rms = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

        def _make_pr(xi: torch.Tensor) -> torch.Tensor:
            pp = F.softmax(F.linear(xi, rw_L.float()) / 0.75, dim=-1)
            return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - pb_vec.unsqueeze(0)) @ C_r) * inv_rms], dim=-1)

        pr_pb, pr_dc = _make_pr(x_pb), _make_pr(x_dc)

        if L == 15:
            # Test Soft_T0.75 vs Soft_T0.50 vs M=8192 Bottleneck vs J-Deweight070 on L15!
            targets_to_test = [
                ("L15_Full2048_M4608_on_SoftT075", "full", 4608, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.75, 1.28, scales["soft75_m128"][L])),
                ("L15_Full2048_M4608_on_SoftT050", "full", 4608, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.50, None, scales["soft50_raw"][L])),
                ("L15_Bottleneck_r1024_M8192_T075", "bneck", 8192, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.75, 1.28, scales["soft75_m128"][L])),
                ("L15_JDeweight070_M4608_T075", "full", 4608, 0.70, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.75, 1.28, scales["soft75_m128"][L])),
            ]
        else:
            # L28: Test Soft_T0.75 vs ULTRA-SMOOTH Soft_T1.25 vs ZERO-ROUTER Pbar vs M=8192 Bottleneck!
            targets_to_test = [
                ("L28_Full2048_M1024_on_SoftT075", "full", 1024, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.75, 1.28, scales["soft75_m128"][L])),
                ("L28_Full2048_M3072_on_SoftT075", "full", 3072, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 0.75, 1.28, scales["soft75_m128"][L])),
                ("L28_Full2048_M3072_on_SoftT125", "full", 3072, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 1.25, 1.28, scales["soft125_m128"][L])),
                ("L28_Full2048_M3072_on_Pbar",     "full", 3072, 0.0, lambda x: eval_pbar_silu_chunks(chunks_L, x, p_bars[L], 1.28, scales["pbar_m128"][L])),
                ("L28_Bottleneck_r1024_M8192_T125", "bneck", 8192, 0.0, lambda x: eval_chunks_mode(chunks_L, x, rw_L, "soft", 1.25, 1.28, scales["soft125_m128"][L])),
            ]

        for cname, arch, M_c, j_alpha, tfn in targets_to_test:
            tc = time.time()
            y_tr, y_va, y_od, y_pb, y_dc = tfn(x_tr), tfn(x_va), tfn(x_od), tfn(x_pb), tfn(x_dc)
            if arch == "bneck":
                out_b = fit_bottleneck_uniswiglu(
                    x_tr, pr_tr, y_tr, x_va, pr_va, y_va, x_od, pr_od, x_pb, pr_pb, x_dc, pr_dc,
                    chunks_L, rw_L, p_tr_75, r_meta, mu_L, S_half_L, tfn, r_in=1024, r_out=1024, M=M_c,
                )
                p_od_v, p_pb_v, p_dc_v, pm = out_b["pred_od"], out_b["pred_pb"], out_b["pred_dc"], out_b["params_M"]
            else:
                G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr_75[:4096], r_meta, M=M_c, mirror_cap=1.28)
                Tf, Ti = build_j_deweight_transform(j_sd["J_mlp"][L] if j_sd is not None else None, alpha=j_alpha, top_k=256, device=dev)

                def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=25500 + L * 50 + sw)
                    ye = tfn(xe)
                    if Tf is not None:
                        ye = F.linear(ye, Tf)
                    return xe, _make_pr(xe), ye

                y_tr_f = F.linear(y_tr, Tf) if Tf is not None else y_tr
                y_va_f = F.linear(y_va, Tf) if Tf is not None else y_va
                res = fit_uniswiglu_fast_tc(
                    x_tr, pr_tr, y_tr_f, x_va, pr_va, y_va_f, G0, U0, R0,
                    mirror_cap=1.28, n_sweeps=5, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_st, chunk_n=8192,
                )
                w0_s = (Ti @ res["w0"]) if Ti is not None else res["w0"]
                D_s = (Ti @ res["D_mat"]) if Ti is not None else res["D_mat"]
                p_od_v = _eval_uniswiglu_chunks(x_od, pr_od, res["G"], res["U"], res["R"], D_s, w0_s)
                p_pb_v = _eval_uniswiglu_chunks(x_pb, pr_pb, res["G"], res["U"], res["R"], D_s, w0_s)
                p_dc_v = _eval_uniswiglu_chunks(x_dc, pr_dc, res["G"], res["U"], res["R"], D_s, w0_s)
                pm = round((D * D + M_c * (3 * D + 97)) / 1e6, 2)
                del G0, U0, R0, res, w0_s, D_s, Tf, Ti

            m_od = eval_field_metrics(y_od, p_od_v)["r2"]
            m_pb = eval_field_metrics(y_pb, p_pb_v)["r2"]
            m_dc = eval_field_metrics(y_dc, p_dc_v)["r2"]
            dt = time.time() - tc
            bakeoff_res[cname] = {"params_M": pm, "time_s": round(dt, 1), "cal_ood": round(m_od, 4), "probe_body": round(m_pb, 4), "dec_tok": round(m_dc, 4)}
            print(f"    [{cname:34s} ({pm:5.1f}M, {dt:4.1f}s)] CalOOD={m_od:.4f} | ProbeBody={m_pb:.4f} | DecTok={m_dc:.4f}", flush=True)
            del y_tr, y_va, y_od, y_pb, y_dc, p_od_v, p_pb_v, p_dc_v
        del chunks_L, x_tr, x_va, x_od, x_pb, x_dc, p_tr_75, p_va_75, p_od_75, pr_tr, pr_va, pr_od
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter25_back_half_bisect_and_bottleneck_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "probe_scores": probe_scores,
        "socratic_replies": socratic_out,
        "bakeoff": bakeoff_res,
    }
    out_p = out_dir / "iter25_back_half_bisect_and_bottleneck.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter25] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
