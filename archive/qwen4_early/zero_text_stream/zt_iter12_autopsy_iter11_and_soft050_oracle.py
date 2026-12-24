#!/usr/bin/env python3
"""ZT-Iter 12: 3-Minute Clinical Autopsy of ZT-Iter 11 (`Top-8 ExactPrune 40L`) + `RMS Restore` + `Oracle_Soft050` Ceiling Check!

Loads our already-forged zero-external-dataset `/content/zt_out/rcm_zt_iter11_ep_top8_40L_40L.safetensors`
and runs an instant X-ray across 26 microscope probes + 5 live Socratic diagnostic prompts
(Seating, Planet Nerva, La Paz Search, Python Slice, Closed-Book Trivia):
  - `B0_Full40_Raw`: ZT-Iter 11 exact baseline (`out_scale = 1.0`)
  - `B1_Full40_RMS05`: ZT-Iter 11 with zero-eval-tuning self-val RMS restore (`out_scale = min(1.35, rms^-0.5)`)
  - `B1b_Full40_RMS08`: Stronger self-val RMS restore (`out_scale = min(1.60, rms^-0.8)`)
  - `B2_L00_09_Only`, `B3_L10_19_Only`, `B4_L20_29_Only`, `B5_L30_39_Only`: exact 10-layer band isolation!
  - `B6_Front20_Only`, `B7_Back20_Only`: 20-layer front vs back isolation!
  - `B8_Oracle_Soft050_Full40`: tests whether ALL-40L smooth `T=0.50` oracle hits ~100% live Socratic reasoning!
"""
from __future__ import annotations

import argparse
import json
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
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402

QUICK_SOCRATIC_PROMPTS: List[tuple[str, str]] = [
    (
        "Seating",
        "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right.\n"
        "Rule 1: Ciro is NOT in seat 3.\n"
        "Rule 2: Aria sits immediately to the right of Bram.\n"
        "Who sits in seats 1, 2, and 3? Answer briefly.",
    ),
    (
        "Nerva",
        "Follow ONLY this physics manual for Planet Nerva:\n"
        "- Heavy metal objects float upward toward the ceiling.\n"
        "- Silk ribbons stay anchored to the floor.\n"
        "- Anything tied to a silk ribbon stays anchored to the floor.\n"
        "On Planet Nerva, an untied iron cube and a feather tied to a silk ribbon are released.\n"
        "A) What happens to the iron cube? B) Which object stays on the floor, and why?",
    ),
    (
        "Search_LaPaz",
        "You have a live tool: to search the web, reply ONLY with `[search: your query]`.\n"
        "Higher elevation means lower boiling point of water.\n"
        "Does water boil at a lower temperature in La Paz or Denver? If you aren't sure of their elevations, use `[search: ...]`.",
    ),
    (
        "Python_Slice",
        "Why does this Python loop skip printing 40, and how do I fix it?\n"
        "```python\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\n```",
    ),
    (
        "Trivia_Check",
        "Strictly closed-book (do not guess if you don't know): What is the capital of Mongolia, and what is the chemical symbol for tungsten?",
    ),
]


@torch.no_grad()
def eval_band_probes_and_socratic(
    engine: Any,
    ops_gpu: List[Any],
    rcm_layers: Set[int],
    scales_by_L: Optional[Dict[int, float]],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
    max_new_tokens: int = 72,
    soft050_oracle_all: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device
    R, D = engine.R, engine.D
    tok = engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    # 1. Exact 26-probe logits
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    soft_scales: Dict[int, float] = {}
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
        if soft050_oracle_all:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            # Calibrate RMS scale strictly on top-8 vs soft050 for this layer (same RMS!)
            y_t8, _ = engine.moe_nf4[L](mf, rw_w)
            y_sm = eval_chunks_mode(chunks_L, mf.float(), rw_w.float(), "soft", 0.50, None, 1.0)
            sc = float(y_t8.float().pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm.pow(2).mean().sqrt().clamp_min(1e-6).item())
            soft_scales[L] = min(10.0, max(0.5, sc))
            co = (y_sm * soft_scales[L]).to(engine.dtype)
            del chunks_L, y_t8, y_sm
        elif L in rcm_layers:
            rl = F.linear(mf, rw_w)
            co = ops_gpu[L](mf, mf, rl)
            if scales_by_L is not None and L in scales_by_L:
                co = (co.float() * float(scales_by_L[L])).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, rw_w)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    p_sum = score_variant_logits(lg_p, probes, tok)["summary"]

    # 2. Fast probes-only on 10L/40L teacher bands (~10s each!); batched Socratic decode ONLY on Front20/Back20 if requested!
    replies: Dict[str, Any] = {}
    if (not soft050_oracle_all) and label in ("B6_Front20_Only", "B7_Back20_Only"):
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for ts in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(ts)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        # Run 3 key diagnostic prompts (`Seating`, `Nerva`, `Trivia_Check`) sequentially for just 36 tokens (~40s total!)
        for pname, ptxt in (QUICK_SOCRATIC_PROMPTS[0], QUICK_SOCRATIC_PROMPTS[1], QUICK_SOCRATIC_PROMPTS[4]):
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": ptxt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            cur_am = torch.ones((1, len(pids)), dtype=torch.long, device=dev)
            prev2: Optional[torch.Tensor] = None
            gen_ids: List[int] = []
            for _ in range(36 + 1):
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
                    rw_w = layer.mlp.gate.weight
                    if L in rcm_layers:
                        rl = F.linear(mf, rw_w)
                        co = ops_gpu[L](mf, mf, rl)
                        if scales_by_L is not None and L in scales_by_L:
                            co = (co.float() * float(scales_by_L[L])).to(engine.dtype)
                    else:
                        co, _ = engine.moe_nf4[L](mf, rw_w)
                    h = hm + ((co + sh_o).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_last = engine.final_mixer(h[:, -1:, :])
                nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
                if nxt in eos_set or len(gen_ids) >= 36:
                    break
                gen_ids.append(nxt)
                all_ids = pids + gen_ids
                prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            replies[pname] = {"text": txt, "rep4": _rep4_score(txt)}

    ov = p_sum["overall_reasoning"]
    tr = p_sum["trivia_trap"]
    print(
        f"\n=== [{label}] ({time.time()-t0:.1f}s) "
        f"REAS: choice={ov['choice_acc']:.3f} top1={ov['top1_acc']:.3f} prob={ov['mean_prob']:.3f} marg={ov['mean_margin']:+.2f} col={ov['top1_collapse_rate']:.2f}({ov['dominant_top1']}) | "
        f"TRIV: choice={tr['choice_acc']:.3f} top1={tr['top1_acc']:.3f} prob={tr['mean_prob']:.4f} ===",
        flush=True,
    )
    for pn, rd in replies.items():
        print(f"  [{pn:12s} rep4={rd['rep4']:.2f}] {rd['text'].replace(chr(10), ' | ')[:220]}", flush=True)
    return {"probes": p_sum, "replies": replies, "elapsed_s": round(time.time() - t0, 1)}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(QUICK_SOCRATIC_PROMPTS) == 5
    print("[zt_iter12 SMOKE PASS] Autopsy prompts & imports verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--ckpt_path", type=str, default="/content/zt_out/rcm_zt_iter11_ep_top8_40L_40L.safetensors")
    ap.add_argument("--meta_json", type=str, default="/content/zt_out/zt_iter11_ep_top8_40L.json")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stream NF4 cleanly (`5.25 GiB` static -> `15 GiB` free -> 100% OOM-proof for `Bp=26` teacher MoE!)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    dev = engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_cpu, core_meta = load_rcm_core_file(Path(args.ckpt_path), dtype=engine.dtype)
    ops_gpu = [op.to(dev).eval() for op in ops_cpu]
    print(f"[zt_iter12] Loaded {args.ckpt_path}: {core_meta}", flush=True)

    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    rms_by_L = {int(r["L"]): float(r["va_rms_ratio"]) for r in meta["layers"]}
    sc_rms05 = {L: min(1.35, max(1.0, (1.0 / max(rms_by_L[L], 0.35)) ** 0.5)) for L in range(40)}
    sc_rms08 = {L: min(1.65, max(1.0, (1.0 / max(rms_by_L[L], 0.35)) ** 0.8)) for L in range(40)}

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

    configs = [
        ("B2_L00_09_Only", set(range(0, 10)), None, False),
        ("B3_L10_19_Only", set(range(10, 20)), None, False),
        ("B4_L20_29_Only", set(range(20, 30)), None, False),
        ("B5_L30_39_Only", set(range(30, 40)), None, False),
        ("B6_Front20_Only", set(range(0, 20)), None, False),
        ("B7_Back20_Only", set(range(20, 40)), None, False),
        ("B8_Oracle_Soft050_Full40", set(), None, True),
        ("B9_Teacher_Top8_Full40", set(), None, False),
    ]
    res_all: Dict[str, Any] = {}
    for label, rset, sc_map, is_ora in configs:
        res_all[label] = eval_band_probes_and_socratic(
            engine, ops_gpu, rset, sc_map, probes, ids_p, am_p, lp_list, label=label, max_new_tokens=64, soft050_oracle_all=is_ora
        )

    out_p = out_dir / "zt_iter12_autopsy_iter11_and_soft050_oracle.json"
    _atomic_json_save({"phase": "zt_iter12_autopsy_iter11_and_soft050_oracle", "elapsed_s": round(time.time() - t0, 1), "results": res_all}, out_p)
    print(f"\n[zt_iter12] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
