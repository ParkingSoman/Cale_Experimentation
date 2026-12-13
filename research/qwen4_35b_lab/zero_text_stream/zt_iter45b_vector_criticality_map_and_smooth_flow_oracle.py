#!/usr/bin/env python3
"""ZT-Iter 45B (Follow-the-Vector Part 2): 40-Floor Criticality Map + Pure Vector Trivia-Wipe Oracles + Concentrated Critical-Bend `< 2.85B` Standalone `Full_40L` Test!

Directly follows ZT-Iter 45A's bombshell discoveries:
  1. `L00` bends the thought vector by `74°` (`kick/h = 1.858, step_cos = 0.276`), while `L02..L38` turn gently (`step_cos = 0.93–0.99`).
  2. Scaling ALL 40 MoEs down to `0.50x` (`66.7% t1`) or `0.75x` (`72.2% t1`) BEATS the 35B teacher (`55.6%`) — proving `0.75x` amplitude
     was NEVER what killed `Full_40L`!
  3. Deleting ENTIRE 10-layer MoE blocks (`Zero L10–19 = 50.0% t1`, `Zero L20–29 = 44.4% t1`, `Zero L30–39 = 61.1% ch / 44.4% t1`!) barely hurts
     reasoning — whereas deleting `L00–09` (`0% t1`) or deleting `L00` (`Stride2_Odd = 5.6%` vs `Stride2_Even = 72.2% ch / 44.4% t1`!) kills it!
  4. Pure vector spike clamping (`CoordSpikeClamp 1.5 rms`) jumped reasoning to `66.7% t1 (+2.66 m, C=100%)` while dropping trivia `87.5% -> 62.5%`!

This ~2.5-minute A100 run executes 3 decisive experiments:
  - **Part 1 (15s) — Exact 40-Floor Leave-One-Out & Cumulative Criticality Map:**
    Measures `Zero ONLY L` for every `L = 0..39`, plus Prefix-Only (`Keep L00..K`, Zero `K+1..39`) and Middle-Zero (`Zero L_a..L_b`)!
  - **Part 2 (30s) — Pure Vector-Trajectory Trivia-Wipe Oracles (`0` Expert Editing!):**
    Combines vector spike clamping + late-vector tapering (`L20–39` / `L30–39`) + keeping ONLY top-K critical bending floors!
    Runs live verbatim Socratic interviews on any oracle achieving `t1 >= 0.50 & TRIV <= 0.125`!
  - **Part 3 (90s) — FIRST `< 2.85B` STANDALONE `Full_40L` TEST OF CRITICAL-BEND CONCENTRATION (`0` Dreams, `0` Human Data, `0` Regression, `0` Drift-Heal Overfit!):**
    Instead of spreading `143,360` real `SiLU` switches thinly (`3,584`/floor) across 40 floors (starving `L00` with `1,721` while wasting `8,192`
    on `L39`'s trivia spikes!), concentrates our `< 2.85B` budget straight onto the critical bending floors revealed by Part 1 — using ultra-clean
    `0`-overfit smooth Voronoi Linear `(V0, V1, J_bar)` (or `0.00B` Zero MoE on trivia-heavy late floors!) everywhere else!
    Judged strictly on `Full_40L` 26-probe + Live Verbatim Socratic Dialogue!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import (  # noqa: E402
    build_silu_plus_voronoi_stein_op,
    eval_silu_voronoi_op,
)
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import eval_40L_43b  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    build_s8_uncond_wgraph,
    build_silu_voronoi_op_with_dD,
)
from zt_iter45a_follow_the_vector_40L_trajectory_xray import run_vector_oracle  # noqa: E402


def _make_zero_op(D: int, dev: torch.device) -> Dict[str, Any]:
    """Exact `0.000B` Zero-MoE operator compatible with `eval_silu_voronoi_op`."""
    return {
        "mcap": 0.0,
        "e0": torch.zeros((D,), dtype=torch.float32, device=dev),
        "p_bar": torch.zeros((256,), dtype=torch.float32, device=dev),
        "keep_e": torch.empty(0, dtype=torch.long, device=dev),
        "G_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "U_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "D_keep": torch.empty((D, 0), dtype=torch.bfloat16, device=dev),
        "V0": torch.zeros((D, 256), dtype=torch.bfloat16, device=dev),
        "V1": torch.zeros((D, 256), dtype=torch.bfloat16, device=dev),
        "J_bar": torch.zeros((D, D), dtype=torch.bfloat16, device=dev),
        "cp3": None,
    }


def _scale_op(op: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    if abs(alpha - 1.0) < 1e-6:
        return op
    out = dict(op)
    for k in ("V0", "V1", "J_bar", "D_keep"):
        if isinstance(out[k], torch.Tensor) and out[k].numel() > 0:
            out[k] = (out[k].float() * float(alpha)).to(out[k].dtype)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter45b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # Capture teacher 40L trajectory on probes for drift tracking
    h_teacher_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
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
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_teacher_40.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1: EXACT 40-FLOOR LEAVE-ONE-OUT & CUMULATIVE CRITICALITY MAP (~18s!)
    # =========================================================================
    print("\n=== [PART 1: EXACT 40-FLOOR LEAVE-ONE-OUT & PREFIX/SUFFIX VECTOR CRITICALITY MAP] ===", flush=True)
    loo_rows: List[Dict[str, Any]] = []
    for L_drop in range(R):
        r = run_vector_oracle(
            engine, probes, ids_p, am_p, lp_list,
            lambda L, co, x, st, _Ld=L_drop: torch.zeros_like(co) if L == _Ld else co,
            run_socratic=False,
        )
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        loo_rows.append({
            "L": L_drop,
            "ch": round(float(ov["choice_acc"]), 3),
            "t1": round(float(ov["top1_acc"]), 3),
            "p": round(float(ov["mean_prob"]), 3),
            "m": round(float(ov["mean_margin"]), 2),
            "triv": round(float(tv["top1_acc"]), 3),
        })
    print("  [Leave-One-Out: Zero ONLY Floor L (Teacher baseline: ch=0.556 t1=0.556 p=0.521 m=+2.38 | TRIV=0.875)]", flush=True)
    for r in loo_rows:
        flag = "  <-- CRITICAL!" if r["t1"] <= 0.444 or r["p"] <= 0.42 else ("  <-- HELPS!" if r["t1"] >= 0.611 else "")
        print(f"    Drop L{r['L']:02d}: ch={r['ch']:.3f} t1={r['t1']:.3f} p={r['p']:.3f} m={r['m']:+.2f} | TRIV={r['triv']:.3f}{flag}", flush=True)

    # Prefix-only & Multi-block ablations:
    prefix_res: Dict[str, Any] = {}
    print("\n  [Prefix-Only & Block-Zero Map (Where Does the Vector Actually Need MoE?)]", flush=True)
    block_specs: List[Tuple[str, Set[int]]] = [
        ("Keep_ONLY_L00 (1/40)", {0}),
        ("Keep_L00_01   (2/40)", set(range(2))),
        ("Keep_L00_03   (4/40)", set(range(4))),
        ("Keep_L00_04   (5/40)", set(range(5))),
        ("Keep_L00_07   (8/40)", set(range(8))),
        ("Keep_L00_09   (10/40)", set(range(10))),
        ("Keep_L00_14   (15/40)", set(range(15))),
        ("Keep_L00_19   (20/40)", set(range(20))),
        ("Keep_L00_24   (25/40)", set(range(25))),
        ("Keep_L00_29   (30/40)", set(range(30))),
        ("Keep_L00_34   (35/40)", set(range(35))),
        ("Zero_L01_09   (keep L00+L10-39)", {0} | set(range(10, 40))),
        ("Zero_L02_19   (keep L00-01+L20-39)", {0, 1} | set(range(20, 40))),
        ("Zero_L05_19   (keep L00-04+L20-39)", set(range(5)) | set(range(20, 40))),
        ("Zero_L10_29   (keep L00-09+L30-39)", set(range(10)) | set(range(30, 40))),
        ("Keep_L00_04+L20_29 (15/40)", set(range(5)) | set(range(20, 30))),
    ]
    for bname, keep_set in block_specs:
        r = run_vector_oracle(
            engine, probes, ids_p, am_p, lp_list,
            lambda L, co, x, st, _ks=keep_set: co if L in _ks else torch.zeros_like(co),
            run_socratic=False,
        )
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"    [{bname:34s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f})",
            flush=True,
        )
        prefix_res[bname] = r

    # =========================================================================
    # PART 2: PURE VECTOR-TRAJECTORY TRIVIA-WIPE ORACLES (`0` EXPERT EDITING!)
    # =========================================================================
    print("\n=== [PART 2: PURE VECTOR-TRAJECTORY TRIVIA-WIPE ORACLES (`0` EXPERT/ROUTER EDITING!)] ===", flush=True)

    def _clamp_scale(c_mult: float, early_s: float, late_s: float, split_L: int = 20) -> Callable:
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            sc = early_s if L < split_L else late_s
            if sc == 0.0:
                return torch.zeros_like(co)
            if c_mult > 0.0:
                c = c_mult * co.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                co = c * torch.tanh(co / c)
            return sc * co
        return _fn

    def _cosine_taper(c_mult: float, min_s: float, pow_v: float = 1.0) -> Callable:
        # ONE smooth continuous curve along depth `t = L / 39` (`0` band splits!): `s(t) = min_s + (1 - min_s)*(1 - t)^pow`
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            t = float(L) / 39.0
            sc = float(min_s) + (1.0 - float(min_s)) * ((1.0 - t) ** float(pow_v))
            if c_mult > 0.0:
                c = c_mult * co.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                co = c * torch.tanh(co / c)
            return sc * co
        return _fn

    vec_oracles: List[Tuple[str, Callable]] = [
        ("V1_DepthTaper_1.0_to_0.0_lin", _cosine_taper(0.0, 0.0, 1.0)),
        ("V2_DepthTaper_1.0_to_0.0_sq", _cosine_taper(0.0, 0.0, 2.0)),
        ("V3_DepthTaper_1.0_to_0.2_Clamp1.5", _cosine_taper(1.5, 0.2, 1.5)),
        ("V4_DepthTaper_1.0_to_0.0_Clamp1.5", _cosine_taper(1.5, 0.0, 1.5)),
        ("V5_DepthTaper_1.0_to_0.0_Clamp1.0", _cosine_taper(1.0, 0.0, 1.5)),
        ("V6_Clamp1.5_Early0.75_Late0.25", _clamp_scale(1.5, 0.75, 0.25, 20)),
        ("V7_Clamp1.5_Early0.75_Late0.00", _clamp_scale(1.5, 0.75, 0.00, 24)),
        ("V8_Clamp1.0_Early0.75_Late0.25", _clamp_scale(1.0, 0.75, 0.25, 20)),
        ("V9_KeepL00_02_Plus_Stride3 (15/40)", lambda L, co, x, st: co if (L <= 2 or L % 3 == 0) else torch.zeros_like(co)),
        ("V10_KeepL00_03_Plus_Stride4 (13/40)", lambda L, co, x, st: co if (L <= 3 or L % 4 == 0) else torch.zeros_like(co)),
    ]
    vec_res: Dict[str, Any] = {}
    for vname, fn in vec_oracles:
        r = run_vector_oracle(engine, probes, ids_p, am_p, lp_list, fn, run_socratic=False)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{vname:34s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f})",
            flush=True,
        )
        if float(ov["top1_acc"]) >= 0.44 and float(tv["top1_acc"]) <= 0.25:
            r_soc = run_vector_oracle(engine, probes, ids_p, am_p, lp_list, fn, run_socratic=True, max_new_tokens=72)
            r["socratic"] = r_soc["socratic"]
            for sname, sd in r["socratic"].items():
                print(f"    [{vname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)
        vec_res[vname] = r

    # =========================================================================
    # PART 3: CONCENTRATED CRITICAL-BEND `< 2.85B` STANDALONE `Full_40L` CORES!
    # =========================================================================
    print("\n=== [PART 3: CONCENTRATED CRITICAL-BEND `< 2.85B` STANDALONE `Full_40L` CORES (`0` DREAMS, `0` REG, `0` DRIFT-HEAL!)] ===", flush=True)
    # Build clean `S8` stream & capture teacher activations (`6s`!) + load cached `G_sys` (`0.2s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s8, dec_s8 = build_s8_uncond_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=128, seq_len=44, seed=452)
    G_sys = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]

    m_in_s8_40: List[torch.Tensor] = []
    with torch.no_grad():
        ids_dev = ids_s8.to(dev)
        ht = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
        for L in range(R):
            layer = engine.layers[L]
            m_buf = torch.empty((128, 44, D), dtype=torch.bfloat16, device="cpu")
            for i0 in range(0, 128, 32):
                i1 = i0 + 32
                bi = ids_dev[i0:i1]
                ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                h_b = ht[i0:i1]
                if L == 1 and engine.ple_absorber is not None:
                    h_b = h_b + engine.ple_absorber(bi, h_b, engine.embed_tokens.weight).to(engine.dtype)
                a_t, ha_t, ai_t = layer.attn_hyper_connection(h_b)
                ao_t = layer.linear_attn(a_t, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_t, pe, attention_mask=idx_m, cache=None)[0]
                hpa_t = ha_t + (ao_t.unsqueeze(-2) * ai_t.unsqueeze(-1)).flatten(-2)
                m_t, hm_t, mi_t = layer.mlp_hyper_connection(hpa_t)
                m_buf[i0:i1] = m_t.cpu()
                mf_t = m_t.reshape(-1, D)
                sh_t = F.sigmoid(layer.mlp.shared_expert_gate(mf_t)) * layer.mlp.shared_expert(mf_t)
                co_t, _ = engine.moe_nf4[L](mf_t, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                ht[i0:i1] = hm_t + ((co_t + sh_t).view(32, 44, D).unsqueeze(-2) * mi_t.unsqueeze(-1)).flatten(-2)
            m_in_s8_40.append(m_buf)
        del ht, ids_dev

    ar_seq = torch.arange(128)
    dec_idx_cpu = torch.tensor(dec_s8, dtype=torch.long)

    # Test 3 ultra-clean `< 2.85B` allocations (ALL strictly `sum M_L <= 143,360` = `0.881B` SiLU, total `< 2.78B` w/ `QKVZ_995`!):
    #   C1: Pure `tr(G_sys[L])`-proportional allocation (gives `L00–09` ~`10K–18K` real switches, `L20–39` tiny smooth linear Voronoi!)
    #   C2: Hyper-concentrated Early+Mid Bend (`L00–09`: ~`12,288`/floor = `122,880`; `L10–29`: `1,024`/floor = `20,480`; `L30–39`: `0` SiLU, pure Voronoi linear!)
    #   C3: Same C2, WITH `0.00B` Zero MoE on `L30–39` (trivia wipe!) + smooth depth taper `0.75` on `L10–29`!
    tr_g = np.array([float(torch.trace(g).item()) for g in G_sys], dtype=np.float64)
    raw_alloc = (tr_g / tr_g.sum()) * (40 * 3584)
    M_prop = [int(max(0, min(20480, round(x)))) for x in raw_alloc]
    # Normalize exact sum <= 143,360
    while sum(M_prop) > 40 * 3584:
        imax = int(np.argmax(M_prop))
        M_prop[imax] -= 1
    print(f"  [M_prop (pure tr(G_sys) proportional, sum={sum(M_prop)})] L00-09={M_prop[:10]} | L10-19={M_prop[10:20]} | L20-39={M_prop[20:]}", flush=True)

    M_conc = [12288] * 10 + [1024] * 20 + [0] * 10  # sum = 143,360 exact (`2.78B` total!)
    # Also test C4: Pure Coupled Compressed Flow (`gamma_heal = 0.0`, NO drift-healer overfitting!) on `M_prop`!

    def _build_40L_fast(M_list: List[int], zero_set: Set[int], scale_fn: Callable[[int], float], coupled: bool = False) -> List[Dict[str, Any]]:
        ops: List[Dict[str, Any]] = []
        if not coupled:
            for L in range(R):
                if L in zero_set:
                    ops.append(_make_zero_op(D, dev))
                    continue
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
                m_L = m_in_s8_40[L].float()
                X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[ar_seq, dec_idx_cpu, :].repeat(4, 1)], dim=0).to(dev)
                G_L = G_sys[L].to(dev)
                op = build_silu_plus_voronoi_stein_op(chunks_L, X_bal, rw_f, -1.0, 0.0, 1.0, M_silu=M_list[L], M_cp3=0, G_out=G_L)
                ops.append(_scale_op(op, scale_fn(L)))
                del chunks_L, X_bal, G_L
            return ops

        # Coupled compressed flow (`gamma_heal = 0.0`, `0` sample overfitting!)
        ids_dev = ids_s8.to(dev)
        h_rcm = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
        for L in range(R):
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            m_in_r = torch.empty((128, 44, D), dtype=torch.float32, device=dev)
            hm_r_all = torch.empty((128, 44, HC * D), dtype=engine.dtype, device=dev)
            mi_r_all = torch.empty((128, 44, HC), dtype=engine.dtype, device=dev)
            sh_r_all = torch.empty((128, 44, D), dtype=engine.dtype, device=dev)
            for i0 in range(0, 128, 32):
                i1 = i0 + 32
                bi = ids_dev[i0:i1]
                ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                hr = h_rcm[i0:i1]
                if L == 1 and engine.ple_absorber is not None:
                    hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                a_r, ha_r, ai_r = layer.attn_hyper_connection(hr)
                ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
                hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                mf_r = m_r.reshape(-1, D)
                sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                m_in_r[i0:i1] = m_r.float()
                hm_r_all[i0:i1] = hm_r
                mi_r_all[i0:i1] = mi_r
                sh_r_all[i0:i1] = sh_r.view(32, 44, D)
            if L in zero_set:
                op = _make_zero_op(D, dev)
                y_op = torch.zeros((128 * 44, D), dtype=torch.float32, device=dev)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                X_bal = torch.cat([m_in_r.reshape(-1, D), m_in_r[:, 0, :].repeat(4, 1), m_in_r[ar_seq.to(dev), dec_idx_cpu.to(dev), :].repeat(4, 1)], dim=0)
                G_L = G_sys[L].to(dev)
                op = build_silu_plus_voronoi_stein_op(chunks_L, X_bal, rw_f, -1.0, 0.0, 1.0, M_silu=M_list[L], M_cp3=0, G_out=G_L)
                op = _scale_op(op, scale_fn(L))
                del chunks_L, X_bal, G_L
                xf = m_in_r.reshape(-1, D)
                pf = router_probs_any(xf, rw_f, -1.0)
                y_op = eval_silu_voronoi_op(xf, pf, op)
            h_rcm = hm_r_all + ((y_op.to(engine.dtype).view(128, 44, D) + sh_r_all).unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
            ops.append(op)
            del m_in_r, hm_r_all, mi_r_all, sh_r_all, y_op
        del h_rcm, ids_dev
        return ops

    core_specs = (
        ("C1_PropGsys_Isolated_Full40L", M_prop, set(), lambda L: 1.0, False),
        ("C2_PropGsys_Coupled_NoHeal_Full40L", M_prop, set(), lambda L: 1.0, True),
        ("C3_Conc12kL00_09_VorLinL10_39_Coupled", M_conc, set(), lambda L: 1.0, True),
        ("C4_Conc12kL00_09_ZeroL30_39_Taper_Coupled", M_conc, set(range(30, 40)), lambda L: 1.0 if L < 10 else 0.75, True),
    )
    core_res: Dict[str, Any] = {}
    T_top8 = [-1.0] * R
    for cname, Ml, zset, sfn, cpl in core_specs:
        tc0 = time.time()
        ops = _build_40L_fast(Ml, zset, sfn, coupled=cpl)
        r = eval_40L_43b(engine, ops, T_top8, set(range(R)), probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=True, max_new_tokens=72)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{cname:41s} {time.time()-tc0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | traj={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)
        core_res[cname] = r
        del ops
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter45b_vector_criticality_map_and_smooth_flow_oracle.json"
    _atomic_json_save(
        {
            "phase": "zt_iter45b_vector_criticality_map_and_smooth_flow_oracle",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "loo_rows": loo_rows,
            "prefix_res": prefix_res,
            "vec_res": vec_res,
            "M_prop": M_prop,
            "core_res": core_res,
        },
        out_p,
    )
    print(f"\n[zt_iter45b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
