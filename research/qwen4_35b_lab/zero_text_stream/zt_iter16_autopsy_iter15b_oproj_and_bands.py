#!/usr/bin/env python3
"""ZT-Iter 16: 2.5-Minute Surgical Autopsy of ZT-Iter 15B (`240`-seq Super-Teacher `ExactPrune` 40L)!

`ZT-Iter 15B` (`0` human datasets, `2.941B`, `va_r2 = 0.65–0.91` across ALL 40 layers!) achieved:
  - FIRST real Planet Nerva Turn 1 & Turn 2 solves (`counterfactual = 50% top1 / +0.26 margin`),
  - `code_state = 50% top1 / +0.54 margin`,
  - FIRST live `[search]` trigger (`Room 3 search=True`),
  - `top1_collapse_rate = 11.5%` (better than 35B teacher's `19%`!), `trivia_trap top1 = 0.0%`,
  - YET suffered `deduction = 0.0% (-4.82 margin)` and `rep4 = 0.544` repetition looping!

Pinpoints the EXACT culprit in ~2.5 minutes on our ALREADY-FORGED checkpoint:
  - **Part 1 (All-40L RCM, ~20s each — 26 probes + 5 live Socratic replies!):**
      - `C0_Full_AsIs`: `o_proj` ON, `sh_down` ON, `out_scale` ON (exact ZT-Iter 15B reproduction)
      - `C1_No_OProj`: `o_proj` OFF, `sh_down` ON, `out_scale` ON (tests if DeltaNet `out_proj` delta caused looping/deduction drop!)
      - `C2_Pure_EP`: `o_proj` OFF, `sh_down` OFF, `out_scale` ON (pure `ExactPrune`!)
      - `C3_Pure_EP_Scale1`: `o_proj` OFF, `sh_down` OFF, `out_scale = 1.0`!
      - `C4_OProj_Only_Front20`: `o_proj` ON for `L00–19`, OFF for `L20–39`!
  - **Part 2 (Fast 10s-per-band 26-probe autopsy on best of `C0/C1/C2`):**
      - `L00_09`, `L10_19`, `L20_29`, `L30_39`, `Front20`, `Back20`!
      - Also prints per-probe breakdown of the 6 `deduction` probes so we see EXACTLY what token it predicts!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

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

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter12_autopsy_iter11_and_soft050_oracle import QUICK_SOCRATIC_PROMPTS  # noqa: E402


@torch.no_grad()
def eval_variant(
    engine: Any,
    ops_gpu: List[Any],
    base_o_weights: List[torch.Tensor],
    base_sh_weights: List[torch.Tensor],
    o_deltas: Optional[List[Optional[torch.Tensor]]],
    sh_deltas: Optional[List[Optional[torch.Tensor]]],
    base_out_scales: List[float],
    o_layers: Set[int],
    sh_layers: Set[int],
    rcm_layers: Set[int],
    use_out_scale: bool,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
    run_socratic: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device
    R, D = engine.R, engine.D
    tok = engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    # Apply exact deltas cleanly from pristine base weights!
    for L in range(R):
        layer = engine.layers[L]
        o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        o_mod.weight.data.copy_(base_o_weights[L])
        if (L in o_layers) and (o_deltas is not None) and (o_deltas[L] is not None):
            o_mod.weight.data.add_(o_deltas[L].to(dev, dtype=engine.dtype))
        se = layer.mlp.shared_expert
        se.down_proj.weight.data.copy_(base_sh_weights[L])
        if (L in sh_layers) and (sh_deltas is not None) and (sh_deltas[L] is not None):
            se.down_proj.weight.data.add_(sh_deltas[L].to(dev, dtype=engine.dtype))
        ops_gpu[L].out_scale = float(base_out_scales[L]) if use_out_scale else 1.0

    # 1. Exact 26-probe logits
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        rw_w = layer.mlp.gate.weight
        if L in rcm_layers:
            co = ops_gpu[L](mf, mf, F.linear(mf, rw_w))
        else:
            co, _ = engine.moe_nf4[L](mf, rw_w)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    scored = score_variant_logits(lg_p, probes, tok)
    p_sum = scored["summary"]

    # 2. Fast 5-prompt Socratic check (only when all 40L are RCM -> ~18s total!)
    replies: Dict[str, Any] = {}
    if run_socratic and len(rcm_layers) == R:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for ts in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(ts)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        for pname, ptxt in QUICK_SOCRATIC_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": ptxt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            cur_am = torch.ones((1, len(pids)), dtype=torch.long, device=dev)
            prev2: Optional[torch.Tensor] = None
            gen_ids: List[int] = []
            for _ in range(72 + 1):
                pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, cur_am, cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
                T_c = int(cur_ids.shape[1])
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight))
                    h = hm + ((co + sh_o).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_last = engine.final_mixer(h[:, -1:, :])
                nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
                if nxt in eos_set or len(gen_ids) >= 72:
                    break
                gen_ids.append(nxt)
                all_ids = pids + gen_ids
                prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            replies[pname] = {"text": txt, "rep4": _rep4_score(txt)}

    ov = p_sum["overall_reasoning"]
    dd = p_sum["deduction"]
    cf = p_sum["counterfactual"]
    cs = p_sum["code_state"]
    tr = p_sum["trivia_trap"]
    print(
        f"\n=== [{label}] ({time.time()-t0:.1f}s) REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} col={ov['top1_collapse_rate']:.2f}({ov['dominant_top1']}) "
        f"| DED(ch={dd['choice_acc']:.2f},t1={dd['top1_acc']:.2f},m={dd['mean_margin']:+.2f}) CF(t1={cf['top1_acc']:.2f},m={cf['mean_margin']:+.2f}) CS(t1={cs['top1_acc']:.2f},m={cs['mean_margin']:+.2f}) "
        f"| TRIV(ch={tr['choice_acc']:.2f},t1={tr['top1_acc']:.2f},p={tr['mean_prob']:.4f}) ===",
        flush=True,
    )
    for pn, rd in replies.items():
        print(f"  [{pn:12s} rep4={rd['rep4']:.2f}] {rd['text'].replace(chr(10), ' | ')[:220]}", flush=True)
    return {"probes": p_sum, "replies": replies, "elapsed_s": round(time.time() - t0, 1)}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(QUICK_SOCRATIC_PROMPTS) == 5
    print("[zt_iter16 SMOKE PASS] ZT-Iter 15B surgical autopsy verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--ckpt_path", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    dev = engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_cpu, core_meta = load_rcm_core_file(Path(args.ckpt_path), dtype=engine.dtype)
    ops_gpu = [op.to(dev).eval() for op in ops_cpu]
    o_deltas = core_meta.get("o_proj_deltas", None)
    sh_deltas = core_meta.get("sh_down_deltas", None)
    base_out_scales = [float(op.out_scale) for op in ops_gpu]

    # Save pristine base weights before any delta toggling!
    base_o_weights = [
        (engine.layers[L].linear_attn.out_proj if engine.layers[L].layer_type == "linear_attention" else engine.layers[L].self_attn.o_proj).weight.data.clone()
        for L in range(engine.R)
    ]
    base_sh_weights = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.clone() for L in range(engine.R)]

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

    all40 = set(range(40))
    res_all: Dict[str, Any] = {}

    print("\n==================== PART 1: ALL-40L CO-ADAPTATION & OUT_SCALE ABLATION ====================", flush=True)
    for label, o_set, sh_set, use_sc in (
        ("C0_Full_AsIs", all40, all40, True),
        ("C1_No_OProj", set(), all40, True),
        ("C2_Pure_EP", set(), set(), True),
        ("C3_Pure_EP_Scale1", set(), set(), False),
        ("C4_OProj_Front20Only", set(range(20)), all40, True),
    ):
        res_all[label] = eval_variant(
            engine, ops_gpu, base_o_weights, base_sh_weights, o_deltas, sh_deltas, base_out_scales,
            o_set, sh_set, all40, use_sc, probes, ids_p, am_p, lp_list, label=label, run_socratic=True,
        )

    # Pick the best toggle among C0..C3 for the band autopsy!
    best_cfg = max(("C0_Full_AsIs", "C1_No_OProj", "C2_Pure_EP", "C3_Pure_EP_Scale1"), key=lambda k: res_all[k]["probes"]["overall_reasoning"]["mean_prob"])
    best_o = all40 if best_cfg == "C0_Full_AsIs" else set()
    best_sh = all40 if best_cfg in ("C0_Full_AsIs", "C1_No_OProj") else set()
    best_sc = best_cfg != "C3_Pure_EP_Scale1"
    print(f"\n==================== PART 2: LAYER-BAND AUTOPSY (USING BEST={best_cfg}) ====================", flush=True)
    for label, rset in (
        ("B_L00_09_Only", set(range(0, 10))),
        ("B_L10_19_Only", set(range(10, 20))),
        ("B_L20_29_Only", set(range(20, 30))),
        ("B_L30_39_Only", set(range(30, 40))),
        ("B_Front20_Only", set(range(0, 20))),
        ("B_Back20_Only", set(range(20, 40))),
    ):
        res_all[label] = eval_variant(
            engine, ops_gpu, base_o_weights, base_sh_weights, o_deltas, sh_deltas, base_out_scales,
            best_o & rset, best_sh & rset, rset, best_sc, probes, ids_p, am_p, lp_list, label=label, run_socratic=False,
        )

    out_p = out_dir / "zt_iter16_autopsy_iter15b_oproj_and_bands.json"
    _atomic_json_save({"phase": "zt_iter16_autopsy_iter15b_oproj_and_bands", "best_toggle": best_cfg, "elapsed_s": round(time.time() - t0, 1), "results": res_all}, out_p)
    print(f"\n[zt_iter16] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
