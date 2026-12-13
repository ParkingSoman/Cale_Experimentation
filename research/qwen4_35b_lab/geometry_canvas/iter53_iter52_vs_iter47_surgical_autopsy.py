#!/usr/bin/env python3
"""Iteration 53 (~2.5 min on A100): Surgical Autopsy & Cross-Transplant of `zo_iter52` (`2.96B`, `in_cos=0.902`!) vs `zo_iter47` (`72.2% REAS`!).

Answers EVERY critical question in 150 seconds with ZERO forging:
  - `T0_Iter52_ExactLoad`: Full `zo_iter52` (verifies exact checkpoint reload = `39%, p=0.33`).
  - `T1_Iter52_Front20_ONLY`: `L00-19` of `zo_iter52` + `L20-39` Raw 35B.
  - `T2_Iter52_Back20_ONLY`: `L00-19` Raw 35B + `L20-39` of `zo_iter52` (did no-reanchor break Back20?!).
  - `T3_Iter52_NO_Ma`: Strip ONLY `M_a_fold` from `zo_iter52` (did 40L Q/K/V warping break chat?!).
  - `T4_Iter52_NoBB`: Clean uncompressed backbone on `zo_iter52` (did `in_proj_z 0.992` hurt?!).
  - `T5_Iter52_Front20_plus_Iter47_Back20`: `zo_iter52 L00-19` + `zo_iter47 L20-39` (`72%` Back20!).
  - `T6_Iter52_L00_03_plus_Iter47_L04_39`: `zo_iter52 L00-03` (`M=6,656 T=0.75`) + `zo_iter47 L04-39` (`72%, p=0.67` B4!).
  - `T7_Iter52_L00_05_plus_Iter47_L06_39`: `zo_iter52 L00-05` (`T=0.75`) + `zo_iter47 L06-39`!
  - `T8_Iter52_Front20_NoMa_plus_Iter47_Back20`: `zo_iter52 L00-19` WITHOUT `M_a` + `zo_iter47 L20-39`!
  - Runs FULL 4-Room Socratic on the highest-scoring full-40L combo automatically!
"""
from __future__ import annotations

import argparse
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
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _rep4  # noqa: E402
from iter48_preblock_transport_and_mhead_xray import fold_input_transport  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


def run_smoke_test() -> None:
    set_exact_det_autograd()
    W = torch.randn(8, 4)
    M = torch.eye(4) + 0.1 * torch.randn(4, 4)
    x = torch.randn(6, 4)
    y1 = F.linear(x @ M.T, W)
    y2 = F.linear(x, fold_input_transport(W, M))
    assert float((y1 - y2).abs().max().item()) < 1e-5
    print("[iter53 SMOKE PASS] fold_input_transport exact identity verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--ckpt52", type=str, default="/content/out/smooth_core/rcm_zo_iter52_clean_inloop_transport_2p96B_40L.safetensors")
    ap.add_argument("--ckpt47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter53_iter52_vs_iter47_surgical_autopsy.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    def _all_mods(L: int) -> Dict[str, Any]:
        lay = engine.layers[L]
        d = {
            "mlp_gate": lay.mlp.gate,
            "sh_gate": lay.mlp.shared_expert_gate,
            "sh_g": lay.mlp.shared_expert.gate_proj,
            "sh_u": lay.mlp.shared_expert.up_proj,
            "sh_down": lay.mlp.shared_expert.down_proj,
            "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            d["in_proj_qkv"] = lay.linear_attn.in_proj_qkv
            d["in_proj_z"] = lay.linear_attn.in_proj_z
            d["in_proj_a"] = lay.linear_attn.in_proj_a
            d["in_proj_b"] = lay.linear_attn.in_proj_b
            d["out_proj"] = lay.linear_attn.out_proj
        else:
            d["q_proj"] = lay.self_attn.q_proj
            d["k_proj"] = lay.self_attn.k_proj
            d["v_proj"] = lay.self_attn.v_proj
            d["o_proj"] = lay.self_attn.o_proj
            if hasattr(lay.self_attn, "indexer") and hasattr(lay.self_attn.indexer, "index_qk_proj"):
                d["index_qk_proj"] = lay.self_attn.indexer.index_qk_proj
        return d

    orig_w: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        for nm, mod in _all_mods(L).items():
            orig_w[(L, nm)] = mod.weight.data.detach().cpu().clone()

    def _restore() -> None:
        for L in range(R):
            for nm, mod in _all_mods(L).items():
                mod.weight.data.copy_(orig_w[(L, nm)].to(dev, dtype=engine.dtype))

    ops52, meta52 = load_rcm_core_file(Path(args.ckpt52), dtype=engine.dtype)
    ops47, meta47 = load_rcm_core_file(Path(args.ckpt47), dtype=engine.dtype)
    ops52 = [op.to(dev) for op in ops52]
    ops47 = [op.to(dev) for op in ops47]

    def _apply_layer_cfg(L: int, meta: Optional[Dict[str, Any]], use_bb: bool = True, use_ma: bool = True, use_mm: bool = True) -> None:
        if meta is None:
            return
        mods = _all_mods(L)
        bb_f = meta.get("bb_lowrank_factors", [{} for _ in range(R)])[L] if use_bb else {}
        for nm, (Bf, Af) in bb_f.items():
            if nm in mods:
                mods[nm].weight.data.copy_((Bf.to(dev).float() @ Af.to(dev).float()).to(engine.dtype))
        ma_f = meta.get("M_a_folds", [None] * R)[L] if use_ma else None
        if ma_f is not None:
            Ma = ma_f.to(dev).float()
            a_names = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b") if "in_proj_qkv" in mods else ("q_proj", "k_proj", "v_proj", "index_qk_proj")
            for nm in a_names:
                if nm in mods and nm not in bb_f:  # bb_in_proj_z_A already has M_a folded in!
                    mods[nm].weight.data.copy_(fold_input_transport(mods[nm].weight.data, Ma))
        elif use_bb and "in_proj_z" in bb_f and meta.get("M_a_folds", [None] * R)[L] is not None:
            # If stripping M_a while keeping bb_in_proj_z, restore clean in_proj_z to avoid stale M_a inside bb_in_proj_z_A!
            mods["in_proj_z"].weight.data.copy_(orig_w[(L, "in_proj_z")].to(dev, dtype=engine.dtype))
        mm_f = meta.get("M_m_folds", [None] * R)[L] if use_mm else None
        if mm_f is not None:
            Mm = mm_f.to(dev).float()
            for nm in ("mlp_gate", "sh_gate", "sh_g", "sh_u"):
                mods[nm].weight.data.copy_(fold_input_transport(mods[nm].weight.data, Mm))
        sh_d = meta.get("sh_down_deltas", [None] * R)[L]
        if sh_d is not None:
            mods["sh_down"].weight.data.add_(sh_d.to(dev, dtype=engine.dtype))
        o_d = meta.get("o_proj_deltas", [None] * R)[L]
        if o_d is not None:
            om = mods["out_proj"] if "out_proj" in mods else mods["o_proj"]
            om.weight.data.add_(o_d.to(dev, dtype=engine.dtype))

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_seqs):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    @torch.no_grad()
    def _eval_cfg(name: str, layer_ops: List[Optional[Any]]) -> Dict[str, Any]:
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
            if layer_ops[L] is None:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            else:
                co = layer_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        lp = F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]

        # Quick Nerva + Seating generation (44 tokens each!)
        reps = {}
        for pname, ptxt in [("Seating", SOCRATIC_5_PROMPTS[0][1]), ("Nerva", SOCRATIC_5_PROMPTS[1][1])]:
            pids = engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": ptxt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            p_t = torch.tensor([pids], dtype=torch.long, device=dev)
            am = torch.ones_like(p_t)
            gen_ids: List[int] = []
            hist = list(pids)

            def _st(ci: torch.Tensor, ca: torch.Tensor, p2: Optional[torch.Tensor]) -> int:
                pe, im, cm = engine._make_pos_and_masks(ci, ca, cache=cache)
                hs = engine.embed_tokens(ci).repeat(1, 1, engine.HC)
                Tc = int(ci.shape[1])
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        hs = hs + engine.ple_absorber(ci, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_i, ha, ai = lay.attn_hyper_connection(hs)
                    ao = lay.linear_attn(a_i, cache=cache, attention_mask=cm) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=im, cache=cache)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                    mf = m_i.reshape(-1, D)
                    sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    if layer_ops[L] is None:
                        co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
                    else:
                        co = layer_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
                    hs = hm + ((co + sh).view(1, Tc, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                return int(F.linear(engine.final_mixer(hs)[0, -1], engine.lm_head_weight).argmax().item())

            nid = _st(p_t, am, None)
            for _ in range(44):
                if nid in eos_set:
                    break
                gen_ids.append(nid)
                p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
                hist.append(nid)
                nid = _st(torch.tensor([[nid]], dtype=torch.long, device=dev), torch.ones((1, len(pids) + len(gen_ids)), dtype=torch.long, device=dev), p2)
            txt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            reps[pname] = {"text": txt, "rep4": round(_rep4(txt), 3)}

        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{name:38s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f}) | "
            f"Nerva='{reps['Nerva']['text'][:62].replace(chr(10), ' ')}'",
            flush=True,
        )
        return {"probe_summary": sc, "replies": reps}

    res: Dict[str, Any] = {}
    specs = [
        ("T0_Iter52_ExactLoad", lambda L: (ops52[L], meta52, True, True, True)),
        ("T1_Iter52_Front20_ONLY", lambda L: (ops52[L], meta52, True, True, True) if L < 20 else (None, None, False, False, False)),
        ("T2_Iter52_Back20_ONLY", lambda L: (ops52[L], meta52, True, True, True) if L >= 20 else (None, None, False, False, False)),
        ("T3_Iter52_NO_Ma", lambda L: (ops52[L], meta52, True, False, True)),
        ("T4_Iter52_NoBB", lambda L: (ops52[L], meta52, False, True, True)),
        ("T5_Iter52_Front20_plus_Iter47_Back20", lambda L: (ops52[L], meta52, True, True, True) if L < 20 else (ops47[L], meta47, False, False, False)),
        ("T6_Iter52_L00_03_plus_Iter47_L04_39", lambda L: (ops52[L], meta52, False, True, True) if L < 4 else (ops47[L], meta47, False, False, False)),
        ("T7_Iter52_L00_05_plus_Iter47_L06_39", lambda L: (ops52[L], meta52, False, True, True) if L < 6 else (ops47[L], meta47, False, False, False)),
        ("T8_Iter52_Front20_NoMa_Iter47_Back20", lambda L: (ops52[L], meta52, False, False, True) if L < 20 else (ops47[L], meta47, False, False, False)),
    ]
    best_full_name, best_full_score, best_full_spec = None, -1.0, None
    for sname, sfn in specs:
        _restore()
        l_ops: List[Optional[Any]] = []
        for L in range(R):
            op_l, m_l, ubb, uma, umm = sfn(L)
            _apply_layer_cfg(L, m_l, use_bb=ubb, use_ma=uma, use_mm=umm)
            l_ops.append(op_l)
        out_r = _eval_cfg(sname, l_ops)
        res[sname] = out_r
        if all(op is not None for op in l_ops):
            sc_ov = out_r["probe_summary"]["overall_reasoning"]
            score_v = sc_ov["choice_acc"] + 0.5 * sc_ov["mean_prob"]
            if score_v > best_full_score:
                best_full_score, best_full_name, best_full_spec = score_v, sname, sfn

    # Run FULL 4-Room Socratic on the winning full-40L combo!
    best_4room = None
    if best_full_name is not None and best_full_spec is not None:
        print(f"\n=== RUNNING FULL 4-ROOM SOCRATIC ON WINNER: {best_full_name} ===", flush=True)
        _restore()
        w_ops = []
        for L in range(R):
            op_l, m_l, ubb, uma, umm = best_full_spec(L)
            _apply_layer_cfg(L, m_l, use_bb=ubb, use_ma=uma, use_mm=umm)
            w_ops.append(op_l)
        best_4room = run_full_4room_socratic_gpu(engine, w_ops, label=best_full_name, max_new_tokens=96)

    payload = {
        "phase": "iter53_iter52_vs_iter47_surgical_autopsy",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": res,
        "best_full_40L": best_full_name,
        "best_4room": best_4room,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter53] COMPLETE in {(time.time()-t0)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
