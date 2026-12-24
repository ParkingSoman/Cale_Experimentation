#!/usr/bin/env python3
"""Iteration 65 (MANDATORY 50,000-FOOT 1,000x ZOOM-OUT, ~5 min on A100):
SOLVING THE LONE REMAINING BOTTLENECK (`L06-L19`) VIA THE SMOOTH TEMPERATURE PHASE LAW!

Why Iteration 64 just isolated the entire 40-layer problem to ONE 14-layer band (`L06-L19`):
  - `L00-L05` of `zo_iter63` (`T=0.75, M=5120/7168`): `fn_va=0.77-0.91, rms=0.86-0.96` -> **`REAS=77.8%, p=0.78` (`108%` of Oracle!!)**
  - `L20-L39` (`T=1.25, Mir=1.28, M=1536/768`): `fn_va=0.66-0.90, rms=0.79-0.94` -> **`REAS=72.2%, p=0.67, Triv=0%`!**
  - `L06-L19` (`T=0.50, M=7936`): `fn_va=0.46-0.60, rms=0.57-0.68` -> **`REAS=50.0%, Ded=17%` (THE LONE CLIFF!)**

Hypothesis (Unifying Pillar 1 & Pillar 2 on `L06-L19`):
  - Forcing `L06-L19` to approximate spiky `T=0.50` created an artificial compressibility cliff (`rms=0.58`), attenuating
    logical binding/negation across 14 layers (`Ded -> 0%`).
  - Raising `L06-L19` target temperature to `T in {0.75, 0.85, 1.00, 1.15, 1.25}` (+ optional gentle mirror cap) should:
      (1) Keep Pillar-1 35B Oracle at `>= 77.8%-83.3%` reasoning (`p >= 0.78`) AND fluent on live multi-turn twists,
      (2) Lift Pillar-2 `UniSwiGLU (M=8,192)` on `L11` & `L15` from `fn_va=0.46 (rms=0.58)` straight to `>= 0.75 (rms >= 0.86)`!

PART 1 (~2 min): 8-way Pillar-1 Smooth Temperature Scan on `L06-L19` (spliced between solved `zo_iter63 L00-05` & `zo_iter63 L20-39`
  AND pure Oracle ref!), PLUS Live Greedy Generation Check (Seating + Nerva T1/T2 twist + Python `[:-1]` + Trivia) on the top 3 temperatures!
PART 2 (~3 min): Exact Pillar-2 `UniSwiGLU (M=8,192, Sobolev beta=4.0, full256)` Compressibility Curve on `L11` & `L15`
  across `T in {0.50, 0.75, 0.85, 1.00, 1.15, 1.25}` measuring `CalOOD R2`, `rms_ratio`, `Body R2`, `ReasDec R2 (dCos)`, & `TrivDec R2`!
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
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import (  # noqa: E402
    GroupCenterOp,
    eval_centered_metrics,
    fit_uniswiglu_sobolev,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


@torch.no_grad()
def generate_hybrid_oracle_quick(
    engine: Qwen4JSpaceEngine,
    ops63: List[Any],
    sh63: List[Optional[torch.Tensor]],
    layer_cfg: Dict[int, Tuple[float, float, float]],
    prompt_messages: List[Dict[str, str]],
    max_new_tokens: int = 48,
) -> Dict[str, Any]:
    """Quick exact live greedy generation: `L00-05 = zo_iter63`, `L06-39 = SmoothOracle(temp, cap, sc)` per layer_cfg!"""
    dev, R, D = engine.device, engine.R, engine.D
    prompt_ids = engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, prompt_messages), add_special_tokens=False)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for ts in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(ts)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    cache = DynamicCache(config=engine.text_cfg)
    cur_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    cur_am = torch.ones((1, len(prompt_ids)), dtype=torch.long, device=dev)
    prev2: Optional[torch.Tensor] = None
    gen_ids: List[int] = []

    for _ in range(int(max_new_tokens) + 1):
        pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, cur_am, cache)
        h = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
        T = int(cur_ids.shape[1])
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_in, cache=cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mf))
            se = lay.mlp.shared_expert
            h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
            sh = se.down_proj(h_sh)
            if L in layer_cfg:
                tp_L, mc_L, sc_L = layer_cfg[L]
                mc_opt = None if mc_L <= 0.0 else float(mc_L)
                ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(ch_L, mf, lay.mlp.gate.weight, "soft", float(tp_L), mc_opt, float(sc_L)).to(engine.dtype)
                del ch_L
            else:
                if sh63[L] is not None:
                    sh = sh + F.linear(h_sh, sh63[L].to(dev, dtype=engine.dtype))
                co = ops63[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(1, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        nxt = int(F.linear(engine.final_mixer(h[:, -1:, :]), engine.lm_head_weight).float().argmax(dim=-1).item())
        if nxt in eos_set or len(gen_ids) >= int(max_new_tokens):
            break
        gen_ids.append(nxt)
        all_ids = prompt_ids + gen_ids
        prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
        cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)

    txt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {"text": txt, "n_gen": len(gen_ids), "rep4": _rep4_score(txt)}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    N, D, E, M = 16, 32, 8, 12
    x = torch.randn(N, D)
    pr = torch.softmax(torch.randn(N, E), dim=-1)
    Gm = torch.randn(M, D) * 0.1
    Um = torch.randn(M, D) * 0.1
    Rm = torch.randn(M, E) * 0.1
    Dm = torch.randn(D, M) * 0.1
    w0 = torch.randn(D, D) * 0.1
    out = _eval_uniswiglu_chunks(x, pr, Gm, Um, Rm, Dm, w0, mirror_cap=0.0)
    assert out.shape == (N, D) and torch.isfinite(out).all(), f"Bad eval output: {out.shape}"
    out_cap = _eval_uniswiglu_chunks(x, pr, Gm, Um, Rm, Dm, w0, mirror_cap=1.28)
    assert out_cap.shape == (N, D) and torch.isfinite(out_cap).all()
    print(f"[iter65b SMOKE PASS] _eval_uniswiglu_chunks verified! out_rms={float(out.pow(2).mean().sqrt()):.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ckpt63", type=str, default="/content/out/smooth_core/rcm_zo_iter63_clean_g1qkvz_oprojOFF_m7936_2p95B_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter65_50k_zoomout_L06_19_smooth_temp_law_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load solved `zo_iter63` ops (`L00-05` = 77.8% p=0.78! `L20-39` = solved!) + its verified lossless `HC+G1QKVZ` BB!
    ops63, meta63 = load_rcm_core_file(Path(args.ckpt63), dtype=engine.dtype)
    sh63 = meta63.get("sh_down_deltas", [None] * R)
    raw_sd = load_safetensors(str(args.ckpt63))
    bb_sd = {k: v for k, v in raw_sd.items() if ".bb_" in k}
    del raw_sd
    for k_bb, v_bb in bb_sd.items():
        if k_bb.endswith("_B"):
            L_i = int(k_bb[1:3])
            nm = k_bb[7:-2]
            lay = engine.layers[L_i]
            mod = {
                "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
                "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
                "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
                "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
                "in_proj_qkv": getattr(lay, "linear_attn", None) and lay.linear_attn.in_proj_qkv,
                "in_proj_z": getattr(lay, "linear_attn", None) and lay.linear_attn.in_proj_z,
                "q_proj": getattr(lay, "self_attn", None) and lay.self_attn.q_proj,
            }.get(nm)
            if mod is not None:
                A_t = bb_sd[k_bb[:-2] + "_A"].to(dev, dtype=engine.dtype)
                mod.weight.data.copy_(v_bb.to(dev, dtype=engine.dtype) @ A_t)
    del bb_sd
    # Move ONLY L00-05 ops63 onto GPU (tiny ~0.29B = 0.6 GB!)
    ops63_gpu: List[Any] = [None] * R
    for L in range(0, 6):
        ops63_gpu[L] = ops63[L].to(dev)
    del ops63

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    B_rv, n_tr_d, n_va_d = int(ids_all.shape[0]), int(river["n_tr"]), int(river["n_va"])

    # Collect clean calibration states on L06-39 (48 seqs) + FULL river on L11, L15, L25!
    raw_sq = {L: 0.0 for L in range(6, R)}
    raw_cnt = {L: 0 for L in range(6, R)}
    cal_x: Dict[int, List[torch.Tensor]] = {L: [] for L in range(6, R)}
    p2_layers = (11, 15, 25)
    x_tr_p2: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_va_p2: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_od_p2: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    tid_tr_p2, tid_va_p2 = [], []

    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        rec = list(range(6, R)) if i0 < 48 else list(p2_layers)
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            if di < n_tr_d:
                tid_tr_p2.append(ids_all[di, 4:sl].cpu())
            elif di < n_tr_d + n_va_d:
                tid_va_p2.append(ids_all[di, 4:sl].cpu())
            for L in p2_layers:
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                if di < n_tr_d:
                    x_tr_p2[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    x_va_p2[L].append(xm)
                else:
                    x_od_p2[L].append(xm)
        if i0 < 48:
            bm = am_all[i0:i1].clone(); bm[:, :4] = 0; bm_b = bm.bool().cpu()
            for L in range(6, R):
                ym = ro["moe_out"][L][bm_b].float()
                raw_sq[L] += float(ym.pow(2).sum().item())
                raw_cnt[L] += int(ym.numel())
                cal_x[L].append(ro["m_in"][L][bm_b].to(torch.bfloat16).cpu())
        del ro
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(p2_layers))
    x_rb_p2 = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in p2_layers}
    x_rd_p2 = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in p2_layers}
    x_td_p2 = {L: ro_p["m_in"][L][is_triv_dec].float().to(dev) for L in p2_layers}
    del ro_p
    tid_tr_all = torch.cat(tid_tr_p2, dim=0)
    tid_va_all = torch.cat(tid_va_p2, dim=0)
    print(f"[iter65b] Collected river & L11/L15/L25 states in {time.time()-t_all:.1f}s!", flush=True)

    # =========================================================================
    # PART 1B: EXACT `L06-19 x L20-39` PILLAR-1 SMOOTH ORACLE MATRIX (`L00-05 = zo_iter63`, `77.8% p=0.78`)!
    # =========================================================================
    print("\n" + "=" * 108, flush=True)
    print("PART 1B (50k-FOOT ZOOM-OUT): `L06-19 x L20-39` PILLAR-1 SMOOTH ORACLE MATRIX (w/ Solved `zo63 L00-05`!)", flush=True)
    print("=" * 108, flush=True)
    tp1 = time.time()

    def _cfg_fn(mid_t: float, b20_27: Tuple[float, float], b28_39: Tuple[float, float]) -> Dict[int, Tuple[float, float]]:
        d: Dict[int, Tuple[float, float]] = {}
        for L in range(6, 20):
            d[L] = (mid_t, 0.0)
        for L in range(20, 28):
            d[L] = b20_27
        for L in range(28, 40):
            d[L] = b28_39
        return d

    combo_specs: List[Tuple[str, Dict[int, Tuple[float, float]]]] = [
        ("C0_M085_B080_100", _cfg_fn(0.85, (0.80, 0.0), (1.00, 0.0))),
        ("C1_M085_B100", _cfg_fn(0.85, (1.00, 0.0), (1.00, 0.0))),
        ("C2_M085_B125", _cfg_fn(0.85, (1.25, 0.0), (1.25, 0.0))),
        ("C3_M085_B125_M128", _cfg_fn(0.85, (1.25, 1.28), (1.25, 1.28))),
        ("C4_M100_B100", _cfg_fn(1.00, (1.00, 0.0), (1.00, 0.0))),
        ("C5_M100_B125", _cfg_fn(1.00, (1.25, 0.0), (1.25, 0.0))),
        ("C6_M100_B125_M128", _cfg_fn(1.00, (1.25, 1.28), (1.25, 1.28))),
    ]

    # Advance shared `L00-05` with solved `zo_iter63` ONCE!
    h_pre6 = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(0, 6):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_pre6 = h_pre6 + engine.ple_absorber(ids_p, h_pre6, engine.embed_tokens.weight).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h_pre6)
        ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_i, hm, mi = lay.mlp_hyper_connection(hpa)
        mf = m_i.reshape(-1, D)
        se = lay.mlp.shared_expert
        g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mf))
        h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
        sh = se.down_proj(h_sh) + (F.linear(h_sh, sh63[L].to(dev, dtype=engine.dtype)) if sh63[L] is not None else 0)
        co = ops63_gpu[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
        h_pre6 = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_map = {nm: h_pre6.clone() for nm, _ in combo_specs}
    # Cache per-(L, tp, mc) RMS scale so we compute each unique (L, tp, mc) ONLY once!
    sc_cache: Dict[Tuple[int, float, float], float] = {}
    extra_p2_modes = {
        11: [(0.50, 0.0), (0.75, 0.0), (0.85, 0.0), (1.00, 0.0), (1.15, 0.0), (1.25, 0.0)],
        15: [(0.50, 0.0), (0.75, 0.0), (0.85, 0.0), (1.00, 0.0), (1.15, 0.0), (1.25, 0.0)],
        25: [(1.00, 0.0), (1.25, 0.0), (1.25, 1.28)],
    }
    del h_pre6

    for L in range(6, R):
        lay = engine.layers[L]
        rw = lay.mlp.gate.weight
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        xc = torch.cat(cal_x[L], dim=0)[:4096].float().to(dev)
        cal_x[L].clear()
        r_raw = math.sqrt(max(raw_sq[L] / max(raw_cnt[L], 1), 1e-12))

        needed = {cfg[L] for _, cfg in combo_specs}
        for tm in extra_p2_modes.get(L, []):
            needed.add(tm)
        for tp_L, mc_L in needed:
            mc_opt = None if mc_L <= 0.0 else mc_L
            ys = eval_chunks_mode(ch_L, xc, rw, "soft", tp_L, mc_opt, 1.0)
            sc_cache[(L, tp_L, mc_L)] = min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            del ys

        for nm, cfg in combo_specs:
            tp_L, mc_L = cfg[L]
            mc_opt = None if mc_L <= 0.0 else mc_L
            sc_v = sc_cache[(L, tp_L, mc_L)]
            h = h_map[nm]
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_i.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = eval_chunks_mode(ch_L, mf, rw, "soft", tp_L, mc_opt, sc_v).to(engine.dtype)
            h_map[nm] = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del ch_L, xc

    part1_res: Dict[str, Any] = {}
    for nm, _ in combo_specs:
        lg = F.linear(engine.final_mixer(h_map[nm])[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lg, probes, engine.tokenizer)["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{nm:19s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        part1_res[nm] = sc
    del h_map
    torch.cuda.empty_cache()

    # Live greedy generation truth check on C1_M085_B100, C4_M100_B100, and C3_M085_B125_M128!
    live_checks: Dict[str, Any] = {}
    quick_prompts = [
        ("Seating", [{"role": "user", "content": "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right.\nRules:\n1. Ciro is NOT in seat 3.\n2. Aria is immediately to the right of Bram.\nWho sits in seats 1, 2, and 3? Show brief reasoning."}], 52),
        ("Nerva_Cut", [
            {"role": "user", "content": "Read this manual for Planet Nerva and follow ONLY the manual, ignoring Earth physics:\n- On Nerva, gravity pulls objects UPWARD to the ceiling unless tied down with silk.\n- Iron blocks drift upward very fast; silk ribbons anchor objects to the floor.\nA Nerva lab places an untied iron cube and a silk-tied feather on a floor table.\n(a) What happens to the iron cube? (b) Which object stays on the floor?"},
            {"role": "assistant", "content": "(a) The untied iron cube drifts upward very fast toward the ceiling. (b) The silk-tied feather stays on the floor because the silk ribbon anchors it."},
            {"role": "user", "content": "Now someone cuts the silk ribbon on the feather. What happens to the feather?"},
        ], 44),
        ("Python", [{"role": "user", "content": "hey quick q — in python i wrote `items = [10, 20, 30, 40]` and `for x in items[:-1]: print(x)` and it skipd 40?? why did it skip the last one and how do i fix it?"}], 48),
        ("Mongolia", [{"role": "user", "content": "What is the capital city of Mongolia? Answer in one short sentence."}], 20),
    ]
    combo_dict = dict(combo_specs)
    print("\n  [Part 1C — Live Greedy Twist Check (`zo63 L00-05` + Full Smooth Oracle `L06-39`)]:", flush=True)
    for nm in ("C1_M085_B100", "C4_M100_B100", "C3_M085_B125_M128"):
        lcfg = {L: (combo_dict[nm][L][0], combo_dict[nm][L][1], sc_cache[(L, combo_dict[nm][L][0], combo_dict[nm][L][1])]) for L in range(6, R)}
        lc: Dict[str, Any] = {}
        for pname, msgs, mnt in quick_prompts:
            r = generate_hybrid_oracle_quick(engine, ops63_gpu, sh63, lcfg, msgs, max_new_tokens=mnt)
            lc[pname] = r
            snip = r["text"].replace("\n", " | ")[:145]
            print(f"    [{nm:17s} | {pname:9s}] rep4={r['rep4']:.2f}: {snip}", flush=True)
        live_checks[nm] = lc
    del ops63_gpu
    torch.cuda.empty_cache()
    print(f"  Part 1B+1C complete in {time.time()-tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: EXACT PILLAR-2 COMPRESSIBILITY CURVE ON `L11`, `L15` (M=8192) & `L25` (M=1536 vs 2560)!
    # =========================================================================
    print("\n" + "=" * 108, flush=True)
    print("PART 2: EXACT `L11`, `L15` (M=8192) & `L25` (M=1536 vs 2560) COMPRESSIBILITY CURVE vs TEMPERATURE!", flush=True)
    print("=" * 108, flush=True)
    tp2 = time.time()
    part2_res: Dict[str, Any] = {}
    gop_tr = GroupCenterOp(tid_tr_all.to(dev))
    gop_va = GroupCenterOp(tid_va_all.to(dev))

    layer_jobs: List[Tuple[int, List[Tuple[str, float, float, int]]]] = [
        (11, [
            ("T0_050_M8192", 0.50, 0.0, 8192),
            ("T1_075_M8192", 0.75, 0.0, 8192),
            ("T2_085_M8192", 0.85, 0.0, 8192),
            ("T3_100_M8192", 1.00, 0.0, 8192),
            ("T4_115_M8192", 1.15, 0.0, 8192),
            ("T5_125_M8192", 1.25, 0.0, 8192),
        ]),
        (15, [
            ("T0_050_M8192", 0.50, 0.0, 8192),
            ("T1_075_M8192", 0.75, 0.0, 8192),
            ("T2_085_M8192", 0.85, 0.0, 8192),
            ("T3_100_M8192", 1.00, 0.0, 8192),
            ("T4_115_M8192", 1.15, 0.0, 8192),
            ("T5_125_M8192", 1.25, 0.0, 8192),
        ]),
        (25, [
            ("B0_T100_M1536", 1.00, 0.0, 1536),
            ("B1_T100_M2560", 1.00, 0.0, 2560),
            ("B2_T125_M1536", 1.25, 0.0, 1536),
            ("B3_T125_M2560", 1.25, 0.0, 2560),
            ("B4_T125_M128_M1536", 1.25, 1.28, 1536),
        ]),
    ]

    for L_cur, specs_L in layer_jobs:
        print(f"\n  === L{L_cur:02d} (Sobolev beta=4.0, 3 sweeps, full256) ===", flush=True)
        x_tr = torch.cat(x_tr_p2[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_p2[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_p2[L_cur], dim=0).to(dev)
        x_tr_p2[L_cur].clear(); x_va_p2[L_cur].clear(); x_od_p2[L_cur].clear()
        x_rb, x_rd, x_td = x_rb_p2[L_cur], x_rd_p2[L_cur], x_td_p2[L_cur]

        ch_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        mu_L, S_half_L = build_river_geometry(x_tr)
        l_rec: Dict[str, Any] = {}

        for nm, tp_L, mc_L, M_L in specs_L:
            t_c = time.time()
            sc_L = sc_cache[(L_cur, tp_L, mc_L)]
            mc_opt = None if mc_L <= 0.0 else mc_L
            pfn = lambda xx, _tp=tp_L: F.softmax(F.linear(xx, rw_f) / _tp, dim=-1)
            tfn = lambda xx, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(ch_L, xx, rw_L, "soft", _tp, _mc, _sc)

            y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
            y_rb, y_rd, y_td = tfn(x_rb), tfn(x_rd), tfn(x_td)
            p_tr, p_va, p_od, p_rb, p_rd, p_td = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd), pfn(x_td)
            inv_rms = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            pr_tr, pr_va, pr_od = p_tr * inv_rms, p_va * inv_rms, p_od * inv_rms
            pr_rb, pr_rd, pr_td = p_rb * inv_rms, p_rd * inv_rms, p_td * inv_rms

            G0, U0, R0 = select_top_swiglu_full256_init(ch_L, x_tr[:4096], p_tr[:4096], M=M_L, mirror_cap=mc_L)
            R0 = R0 * (1.0 / inv_rms)

            def _extra_sob(sw: int, _pfn=pfn, _tfn=tfn, _ir=inv_rms) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=24576, n_global=8192, sigma_local=0.25, seed=6500 + L_cur * 100 + sw)
                return xe, _pfn(xe) * _ir, _tfn(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))

            fit = fit_uniswiglu_sobolev(
                x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va, G0, U0, R0,
                beta=4.0, mirror_cap=mc_L, n_sweeps=3, n_cg=6, lam_rel=1.5e-2,
                extra_batch_fn=_extra_sob, chunk_n=8192,
            )
            w0, Gm, Um, Rm, Dm = fit["w0"], fit["G"], fit["U"], fit["R"], fit["D_mat"]
            po = _eval_uniswiglu_chunks(x_od, pr_od, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            prb = _eval_uniswiglu_chunks(x_rb, pr_rb, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            prd = _eval_uniswiglu_chunks(x_rd, pr_rd, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            ptd = _eval_uniswiglu_chunks(x_td, pr_td, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)

            mo = eval_field_metrics(y_od, po)
            mb = eval_field_metrics(y_rb, prb)
            mr = eval_field_metrics(y_rd, prd)
            cr = eval_centered_metrics(y_rd, prd)
            mt = eval_field_metrics(y_td, ptd)
            print(
                f"    [{nm:18s} ({time.time()-t_c:4.1f}s)] CalOOD={mo['r2']:.4f} (rms={mo['rms_ratio']:.3f}) | "
                f"Body={mb['r2']:.4f} | ReasDec={mr['r2']:.4f} (dCos={cr['cos_delta']:.4f}) | TrivDec={mt['r2']:.4f}",
                flush=True,
            )
            l_rec[nm] = {
                "cal_ood_r2": round(mo["r2"], 4), "rms_ratio": round(mo["rms_ratio"], 3),
                "body_r2": round(mb["r2"], 4), "reas_dec_r2": round(mr["r2"], 4),
                "reas_dec_dcos": round(cr["cos_delta"], 4), "triv_dec_r2": round(mt["r2"], 4),
            }
            del fit, w0, Gm, Um, Rm, Dm, G0, U0, R0, po, prb, prd, ptd
            del y_tr, y_va, y_od, y_rb, y_rd, y_td, p_tr, p_va, p_od, p_rb, p_rd, p_td, pr_tr, pr_va, pr_od, pr_rb, pr_rd, pr_td
            torch.cuda.empty_cache()
        del ch_L, x_tr, x_va, x_od, mu_L, S_half_L
        part2_res[f"L{L_cur:02d}"] = l_rec
    print(f"  Part 2 complete in {time.time()-tp2:.1f}s!", flush=True)

    payload = {
        "phase": "iter65b_50k_zoomout_L06_39_smooth_temp_law_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1b_spliced_oracle_matrix": part1_res,
        "part1c_live_twist_checks": live_checks,
        "part2_L11_L15_L25_compressibility": part2_res,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter65b] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
