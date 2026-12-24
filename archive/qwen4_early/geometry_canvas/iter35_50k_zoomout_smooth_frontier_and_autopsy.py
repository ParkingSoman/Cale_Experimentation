#!/usr/bin/env python3
"""Iteration 35 (MANDATORY DIVISIBLE-BY-5 50,000-FOOT 10,000x ZOOM-OUT!):
True High-Smoothness Pillar-1 Frontier (`T=0.5..2.0, Pbar=ZeroRouter, LowRankRouter r=8/16`)
+ Surgical Band Autopsy of `zo_iter34_sob_cl_oproj` (`L00-09 / L10-19 / L20-29 / L30-39 / Back20 / Front20`)
+ Exact `33M` Compressibility Curve across Smoothness Regimes on `L15` & `L28` (`0` SGD, ZERO Puzzle Cousins!).

Answers Shonu's exact draconian 100% law directly on A100 in ~9 minutes:
  - Why did EVERY `33M` dense core (`Iter 26-34`) stall at `~0.46-0.52` non-sink `CalOOD R2` against `Soft_T0.50`?
    Because `T = 0.50` actually SHARPENED the router `2x` vs native `T = 1.0`, leaving giant 256-way high-frequency
    lexical switching inside our target!
  - PART 1 (~5.5 min): 14-way 26-probe + 5-prompt LIVE SOCRATIC generation (shared-dequant KV loop):
      * Smoothness Frontier: `F0_Soft_T0.50_NoCap`, `F1_Soft_T1.00_NoCap`, `F2_Soft_T1.50_NoCap`,
        `F3_Soft_T2.00_NoCap`, `F4_Pbar_NoCap_ZeroRouter`, `F5_LowRankRouter_r16_T0.50`,
        `F6_LowRankRouter_r8_T0.50`, `F7_T050_Front20_Pbar_Back20`!
      * Surgical `zo_iter34` Band Autopsy: `Z1_L00_09`, `Z2_L10_19`, `Z3_L20_29`, `Z4_L30_39`,
        `Z5_Back20_L20_39`, `Z6_Front20_L00_19`!
  - PART 2 (~3 min): Exact `33M` `UniSwiGLU` compressibility (`CalOOD`, `ReasBody`, `ReasDec`, `DeltaR2`, `DeltaCos`)
    on `L15` & `L28` across `T=0.50`, `T=1.00`, `T=1.50`, `T=2.00`, `Pbar (Zero Router!)`, and `LowRankRouter_r16`!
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
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import PUBLIC_RIVER_CACHE, build_or_load_public_clean_river  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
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
def make_lowrank_rw(rw: torch.Tensor, rank: int) -> torch.Tensor:
    """Exact rank-`r` SVD truncation of router weight `rw [E, D]` (erasing `E - r` high-rank lexical routing spikes!)."""
    U, S, Vh = torch.linalg.svd(rw.float(), full_matrices=False)
    r = min(int(rank), int(S.shape[0]))
    return ((U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]).contiguous()


@torch.no_grad()
def eval_chunks_general(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    rw_eff: Optional[torch.Tensor],   # [E, D] router weight (or None for static p_bar!)
    p_static: Optional[torch.Tensor], # [E] static prob vector (for Pbar / Zero Router!)
    temp: float = 1.0,
    scale: float = 1.0,
) -> torch.Tensor:
    """Evaluate smooth NoCap SiLU MoE for ANY smooth router (Soft-T, LowRankRouter, or Zero-Router Pbar)."""
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out = torch.empty((N, D), dtype=torch.float32, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = eval_chunks_general(chunks, x_flat[i0:i1], rw_eff, p_static, temp, scale)
        return out

    dev = x_flat.device
    if p_static is not None:
        p_mat = p_static.unsqueeze(0).expand(N, -1)
    else:
        assert rw_eff is not None
        p_mat = F.softmax(F.linear(x_flat.float(), rw_eff.float()) / max(float(temp), 1e-4), dim=-1)

    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_a = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_a = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = F.silu(g_a) * u_a * p_mat[:, e0:e1].unsqueeze(-1)
        acc.add_(torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
        del g_a, u_a, act
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def run_smoke_test() -> None:
    set_exact_det_autograd()
    D, E, C = 16, 12, 4
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D).bfloat16(), "u_full": torch.randn(E, C, D).bfloat16(), "dn_full": torch.randn(E, D, C).bfloat16()}]
    rw = torch.randn(E, D)
    rw_r = make_lowrank_rw(rw, rank=4)
    assert torch.linalg.matrix_rank(rw_r).item() <= 4
    x = torch.randn(8, D)
    y_soft = eval_chunks_general(chunks, x, rw_r, None, temp=1.5, scale=1.2)
    y_pb = eval_chunks_general(chunks, x, None, torch.full((E,), 1.0 / E), temp=1.0, scale=1.2)
    assert y_soft.shape == (8, D) and y_pb.shape == (8, D) and torch.isfinite(y_soft).all() and torch.isfinite(y_pb).all()
    print("[iter35 SMOKE PASS] LowRankRouter SVD + Pbar ZeroRouter + general smooth evaluator verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--iter34_ckpt", type=str, default="/content/out/smooth_core/rcm_zo_iter34_sob_cl_oproj_40L.safetensors")
    ap.add_argument("--max_new_tokens", type=int, default=56)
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

    # Load Iter 34 checkpoint (with sh_down_deltas + o_proj_deltas!)
    ops_34, meta_34 = load_rcm_core_file(Path(args.iter34_ckpt), dtype=engine.dtype)
    ops_34 = [op.to(dev) for op in ops_34]
    sh_d34 = [t.to(dev, dtype=engine.dtype) if t is not None else None for t in meta_34.get("sh_down_deltas", [None] * R)]
    o_d34 = [t.to(dev, dtype=engine.dtype) if t is not None else None for t in meta_34.get("o_proj_deltas", [None] * R)]

    # Calibrate scales & static p_bar strictly on 96 Public Clean River docs (skip_sink=4, ZERO probes!)
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B = int(ids_all.shape[0])

    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    cal_y_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, min(B, 96), 32):
        i1 = min(i0 + 32, min(B, 96))
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        bm = ba.clone()
        bm[:, :4] = 0
        bm_c = bm.bool().cpu()
        for L in range(R):
            cal_x_L[L].append(ro["m_in"][L][bm_c].float())
            cal_y_L[L].append(ro["moe_out"][L][bm_c].float())
        del ro
    torch.cuda.empty_cache()

    # Precompute low-rank routers & natural p_bar + exact RMS scales for ALL 7 smooth primitives across all 40 layers!
    prim_keys = ("soft50", "soft100", "soft150", "soft200", "pbar", "lr16_t50", "lr8_t50")
    scales: Dict[str, List[float]] = {k: [] for k in prim_keys}
    pbar_L: List[torch.Tensor] = []
    rw_lr16_L: List[torch.Tensor] = []
    rw_lr8_L: List[torch.Tensor] = []

    for L in range(R):
        rw = engine.layers[L].mlp.gate.weight.float()
        rw16 = make_lowrank_rw(rw, 16)
        rw8 = make_lowrank_rw(rw, 8)
        rw_lr16_L.append(rw16)
        rw_lr8_L.append(rw8)

        xc = torch.cat(cal_x_L[L], dim=0)[:4096].to(dev)
        yr = torch.cat(cal_y_L[L], dim=0)[:4096].to(dev)
        cal_x_L[L].clear()
        cal_y_L[L].clear()
        # Natural mean routing distribution p_bar on clean public river (Top-8 mass average!)
        p_raw = F.softmax(F.linear(xc, rw), dim=-1)
        tv, ti = torch.topk(p_raw, k=8, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pb = torch.zeros((int(rw.shape[0]),), dtype=torch.float32, device=dev)
        pb.scatter_add_(0, ti.reshape(-1), tw.reshape(-1))
        pb = pb / pb.sum().clamp_min(1e-12)
        pbar_L.append(pb)

        r_raw = float(yr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        for pk, rwe, pst, tp in (
            ("soft50",   rw,   None, 0.50),
            ("soft100",  rw,   None, 1.00),
            ("soft150",  rw,   None, 1.50),
            ("soft200",  rw,   None, 2.00),
            ("pbar",     None, pb,   1.00),
            ("lr16_t50", rw16, None, 0.50),
            ("lr8_t50",  rw8,  None, 0.50),
        ):
            ym = eval_chunks_general(chunks_L, xc, rwe, pst, temp=tp, scale=1.0)
            rm = float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())
            scales[pk].append(min(10.0, max(0.5, r_raw / rm)))
        del chunks_L, xc, yr
    del cal_x_L, cal_y_L
    torch.cuda.empty_cache()
    print(
        f"[iter35] Calibrated 7 high-smoothness primitives in {time.time()-t0:.1f}s! Mean scales: "
        + ", ".join(f"{k}={sum(v)/R:.2f}" for k, v in scales.items()),
        flush=True,
    )

    def _p(fn):
        return [fn(L) for L in range(R)]

    plans: Dict[str, List[str]] = {
        # Part 1A: True High-Smoothness Pillar-1 Frontier!
        "F0_Soft_T0.50_NoCap":        _p(lambda L: "soft50"),
        "F1_Soft_T1.00_NoCap":        _p(lambda L: "soft100"),
        "F2_Soft_T1.50_NoCap":        _p(lambda L: "soft150"),
        "F3_Soft_T2.00_NoCap":        _p(lambda L: "soft200"),
        "F4_Pbar_NoCap_ZeroRouter":   _p(lambda L: "pbar"),
        "F5_LowRankRouter_r16_T0.50": _p(lambda L: "lr16_t50"),
        "F6_LowRankRouter_r8_T0.50":  _p(lambda L: "lr8_t50"),
        "F7_T050_Front20_Pbar_Back":  _p(lambda L: "soft50" if L < 20 else "pbar"),
        # Part 1B: Exact Surgical Band Autopsy of `zo_iter34` (`2.94B`)!
        "Z1_Iter34_L00_09_Only":      _p(lambda L: "i34" if L < 10 else "soft50"),
        "Z2_Iter34_L10_19_Only":      _p(lambda L: "i34" if 10 <= L < 20 else "soft50"),
        "Z3_Iter34_L20_29_Only":      _p(lambda L: "i34" if 20 <= L < 30 else "soft50"),
        "Z4_Iter34_L30_39_Only":      _p(lambda L: "i34" if L >= 30 else "soft50"),
        "Z5_Iter34_Back20_L20_39":    _p(lambda L: "i34" if L >= 20 else "soft50"),
        "Z6_Iter34_Front20_L00_19":   _p(lambda L: "i34" if L < 20 else "soft50"),
    }

    def _run_layer_step(
        L: int, mk: str, h_in: torch.Tensor,
        ids_b: torch.Tensor, pe_b: Any, idx_b: Any, conv_b: Any,
        cache: Optional[Any], chunks_L: List[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        layer = engine.layers[L]
        se = layer.mlp.shared_expert
        rw = layer.mlp.gate.weight
        o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        use_o = (mk == "i34") and (o_d34[L] is not None)
        if use_o:
            o_mod.weight.data.add_(o_d34[L])
        try:
            if L == 1 and engine.ple_absorber is not None:
                h_in = h_in + engine.ple_absorber(ids_b, h_in, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h_in)
            ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=cache)[0]
        finally:
            if use_o:
                o_mod.weight.data.sub_(o_d34[L])
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        bsz, tlen, _ = m_in.shape
        mf = m_in.reshape(-1, D)
        g_sh = F.sigmoid(layer.mlp.shared_expert_gate(mf))
        h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
        sh_o = se.down_proj(h_sh).float()
        if mk == "i34":
            if sh_d34[L] is not None:
                sh_o = sh_o + F.linear(h_sh, sh_d34[L]).float()
            y_m = ops_34[L](mf, mf, F.linear(mf, rw)).float()
        elif mk == "soft50":
            y_m = eval_chunks_general(chunks_L, mf, rw, None, temp=0.50, scale=scales[mk][L])
        elif mk == "soft100":
            y_m = eval_chunks_general(chunks_L, mf, rw, None, temp=1.00, scale=scales[mk][L])
        elif mk == "soft150":
            y_m = eval_chunks_general(chunks_L, mf, rw, None, temp=1.50, scale=scales[mk][L])
        elif mk == "soft200":
            y_m = eval_chunks_general(chunks_L, mf, rw, None, temp=2.00, scale=scales[mk][L])
        elif mk == "pbar":
            y_m = eval_chunks_general(chunks_L, mf, None, pbar_L[L], temp=1.00, scale=scales[mk][L])
        elif mk == "lr16_t50":
            y_m = eval_chunks_general(chunks_L, mf, rw_lr16_L[L], None, temp=0.50, scale=scales[mk][L])
        elif mk == "lr8_t50":
            y_m = eval_chunks_general(chunks_L, mf, rw_lr8_L[L], None, temp=0.50, scale=scales[mk][L])
        else:
            raise ValueError(mk)
        mo = (y_m + sh_o).to(engine.dtype).view(bsz, tlen, D)
        return hm + (mo.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    # -------------------------------------------------------------------------
    # PART 1A: 14-WAY 26-PROBE MICROSCOPE (~25s!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1A: 14-WAY SMOOTHNESS FRONTIER + ITER 34 SURGICAL AUTOPSY (26 PROBES) ===", flush=True)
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
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        for vn, pl in plans.items():
            h_vars[vn] = _run_layer_step(L, pl[L], h_vars[vn], ids_p, pe_p, idx_p, conv_p, None, chunks_L)
        del chunks_L

    probe_scores: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for vn, hf in h_vars.items():
        lg = F.linear(engine.final_mixer(hf)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]
        probe_scores[vn] = s
        print(
            f"  [{vn:28s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"(p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f}) | col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
    del h_vars, h_init
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 1B: 14-WAY LIVE 5-PROMPT SOCRATIC GENERATION (SHARED-DEQUANT KV LOOP!)
    # -------------------------------------------------------------------------
    print(f"\n=== PART 1B: 14-WAY LIVE 5-PROMPT SOCRATIC GENERATION (max_new={args.max_new_tokens}) ===", flush=True)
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
    for vn in plans:
        for pn, pids in prompt_ids_list:
            streams.append({
                "vname": vn, "pname": pn, "plan": plans[vn],
                "hist": list(pids), "gen": [], "done": False,
                "cache": DynamicCache(config=engine.text_cfg), "h": None,
            })

    t_gen = time.time()
    for step in range(int(args.max_new_tokens)):
        active = [st for st in streams if not st["done"]]
        if not active:
            break
        # Prepare step input embeddings + masks per active stream
        for st in active:
            if step == 0:
                cur_ids = torch.tensor([st["hist"]], dtype=torch.long, device=dev)
                cur_am = torch.ones_like(cur_ids)
            else:
                cur_ids = torch.tensor([[st["hist"][-1]]], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(st["hist"])), dtype=torch.long, device=dev)
            pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, cur_am, cache=st["cache"])
            st["cur_ids"], st["pe"], st["idx"], st["conv"] = cur_ids, pe_s, idx_s, conv_s
            st["h"] = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)

        # ONE shared dequantization per layer across ALL active streams!
        for L in range(R):
            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
            for st in active:
                st["h"] = _run_layer_step(L, st["plan"][L], st["h"], st["cur_ids"], st["pe"], st["idx"], st["conv"], st["cache"], chunks_L)
            del chunks_L

        for st in active:
            lg = F.linear(engine.final_mixer(st["h"])[0, -1], engine.lm_head_weight).float()
            nxt = int(torch.argmax(lg).item())
            st["h"] = None
            if nxt in eos_set:
                st["done"] = True
            else:
                st["gen"].append(nxt)
                st["hist"].append(nxt)

    socratic_out: Dict[str, Dict[str, Any]] = {vn: {} for vn in plans}
    for st in streams:
        txt = engine.tokenizer.decode(st["gen"], skip_special_tokens=True).strip()
        socratic_out[st["vname"]][st["pname"]] = {"text": txt, "rep4": _rep4(txt)}
        st["cache"] = None
    del streams
    torch.cuda.empty_cache()

    print(f"  [Live gen complete in {time.time()-t_gen:.1f}s!]", flush=True)
    for vn in plans:
        reps = [socratic_out[vn][pn]["rep4"] for pn, _ in SOCRATIC_5_PROMPTS]
        print(f"\n--- [{vn}] mean_rep4={sum(reps)/len(reps):.3f} ---", flush=True)
        for pn, _ in SOCRATIC_5_PROMPTS:
            t_one = socratic_out[vn][pn]["text"].replace("\n", " | ")[:210]
            print(f"  {pn:12s} (rep={socratic_out[vn][pn]['rep4']:.2f}): {t_one}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: EXACT `33M` COMPRESSIBILITY CURVE ACROSS SMOOTHNESS REGIMES ON `L15` & `L28`!
    # -------------------------------------------------------------------------
    print("\n=== PART 2: `33M` UniSwiGLU COMPRESSIBILITY ACROSS SMOOTHNESS REGIMES ON L15 & L28 ===", flush=True)
    bake_layers = [15, 28]
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in bake_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in bake_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in bake_layers}
    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=bake_layers)
        bm = ba.clone()
        bm[:, :4] = 0
        bm_c = bm.bool().cpu()
        for L in bake_layers:
            mv = ro["m_in"][L][bm_c].float()
            if i0 < n_tr_d:
                x_tr_L[L].append(mv)
            elif i0 < n_tr_d + n_va_d:
                x_va_L[L].append(mv)
            else:
                x_od_L[L].append(mv)
        del ro

    is_rb = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            if len(s) > 5:
                is_rb[i, 4 : len(s) - 1] = True
            is_rd[i, len(s) - 1] = True
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=bake_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_rb].float().to(dev) for L in bake_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_rd].float().to(dev) for L in bake_layers}
    del ro_p
    torch.cuda.empty_cache()

    comp_res: Dict[str, Any] = {}
    for L in bake_layers:
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        x_rb, x_rd = x_rb_L[L], x_rd_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L]
        mu_L, S_half_L = build_river_geometry(x_tr)
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float()

        print(f"\n  --- LAYER L{L:02d} COMPRESSIBILITY PARETO (`33.0M`, `M=4608`, `skip_sink=4`) ---", flush=True)
        for pk, rwe, pst, tp in (
            ("soft50",   rw_f,         None,      0.50),
            ("soft100",  rw_f,         None,      1.00),
            ("soft150",  rw_f,         None,      1.50),
            ("soft200",  rw_f,         None,      2.00),
            ("pbar",     None,         pbar_L[L], 1.00),
            ("lr16_t50", rw_lr16_L[L], None,      0.50),
        ):
            tc = time.time()
            sc_k = scales[pk][L]
            tfn = lambda xi, _rwe=rwe, _pst=pst, _tp=tp, _sc=sc_k: eval_chunks_general(chunks_L, xi, _rwe, _pst, temp=_tp, scale=_sc)
            y_tr, y_va, y_od, y_rb, y_rd = tfn(x_tr), tfn(x_va), tfn(x_od), tfn(x_rb), tfn(x_rd)

            # Router features matched to the target's exact routing distribution!
            if pst is not None:
                # Zero-router target: give constant 1-D router feature `[1.0]`!
                pr_tr = torch.ones((int(x_tr.shape[0]), 1), dtype=torch.float32, device=dev)
                pr_va = torch.ones((int(x_va.shape[0]), 1), dtype=torch.float32, device=dev)
                pr_od = torch.ones((int(x_od.shape[0]), 1), dtype=torch.float32, device=dev)
                pr_rb = torch.ones((int(x_rb.shape[0]), 1), dtype=torch.float32, device=dev)
                pr_rd = torch.ones((int(x_rd.shape[0]), 1), dtype=torch.float32, device=dev)
                p_init = pst.unsqueeze(0).expand(4096, -1)
                # Dummy r_meta for init -> replace R0 with ones([M, 1])!
                _, _, _, r_meta_d = build_natural_router_features(F.softmax(F.linear(x_tr[:4096], rw_f), dim=-1), F.softmax(F.linear(x_va[:256], rw_f), dim=-1), F.softmax(F.linear(x_od[:256], rw_f), dim=-1), r_pc=8)
                G0, U0, _ = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_init, r_meta_d, M=4608, mirror_cap=0.0)
                R0 = torch.ones((4608, 1), dtype=torch.float32, device=dev)

                def _mk_p(xi: torch.Tensor) -> torch.Tensor:
                    return torch.ones((int(xi.shape[0]), 1), dtype=torch.float32, device=dev)
            else:
                assert rwe is not None
                p_tr = F.softmax(F.linear(x_tr, rwe) / tp, dim=-1)
                p_va = F.softmax(F.linear(x_va, rwe) / tp, dim=-1)
                p_od = F.softmax(F.linear(x_od, rwe) / tp, dim=-1)
                r_use = 16 if pk == "lr16_t50" else 96
                pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=r_use)
                pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

                def _mk_p(xi: torch.Tensor, _rwe=rwe, _tp=tp, _pb=pb_v, _Cr=Cr_v, _ir=inv_r) -> torch.Tensor:
                    pp = F.softmax(F.linear(xi, _rwe) / _tp, dim=-1)
                    return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - _pb.unsqueeze(0)) @ _Cr) * _ir], dim=-1)

                pr_rb, pr_rd = _mk_p(x_rb), _mk_p(x_rd)
                G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=4608, mirror_cap=0.0)
                del p_tr, p_va, p_od

            def _st(sw: int, _mk=_mk_p, _t=tfn) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=35000 + L * 100 + sw)
                return xe, _mk(xe), _t(xe)

            fit = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
            po = _eval_uniswiglu_chunks(x_od, pr_od, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prb = _eval_uniswiglu_chunks(x_rb, pr_rb, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prd = _eval_uniswiglu_chunks(x_rd, pr_rd, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)

            m_od = eval_field_metrics(y_od, po)
            m_rb = eval_field_metrics(y_rb, prb)
            m_rd = eval_centered_metrics(y_rd, prd)
            comp_res[f"L{L:02d}_{pk}"] = {
                "time_s": round(time.time() - tc, 1),
                "cal_ood_r2": round(float(m_od["r2"]), 4), "cal_ood_cos": round(float(m_od["cos"]), 4),
                "reas_body_r2": round(float(m_rb["r2"]), 4),
                "reas_dec_r2": m_rd["r2"], "reas_dec_delta_r2": m_rd["r2_delta"], "reas_dec_delta_cos": m_rd["cos_delta"],
            }
            print(
                f"    [{pk:12s} ({time.time()-tc:4.1f}s)] CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
                f"ReasBody={m_rb['r2']:.4f} | ReasDec(R2={m_rd['r2']:.4f}, DeltaR2={m_rd['r2_delta']:+.4f}, DeltaCos={m_rd['cos_delta']:.4f})",
                flush=True,
            )
            del fit, G0, U0, R0, y_tr, y_va, y_od, y_rb, y_rd, po, prb, prd
        del chunks_L, x_tr, x_va, x_od
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter35_50k_zoomout_smooth_frontier_and_autopsy",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "mean_scales": {k: round(sum(v) / R, 3) for k, v in scales.items()},
        "probe_scores": probe_scores,
        "socratic_replies": socratic_out,
        "compressibility_pareto": comp_res,
    }
    out_p = out_dir / "iter35_50k_zoomout_smooth_frontier_and_autopsy.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter35] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
