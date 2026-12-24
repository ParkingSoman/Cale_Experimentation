#!/usr/bin/env python3
"""Iteration 44 (~3.5 min on A100): Smoking-Gun Autopsy of the `p = 0.07` & `#` Prefix Paradox in `zo_iter43` (`2.9453B`)!

In Iteration 43, `zo_iter43_mega_m7_bbh1_sob2_reanchor5` (`+58%` wider M7 core, lossless `-0.511B` SVD backbone,
Sobolev `beta=2`, 5-layer re-anchoring) jumped `tot_OOD` by `+0.08 to +0.21` on EVERY layer over `zo_iter39`,
cut collapse `46% -> 31%`, fixed Planet Nerva T1, and hit `0%` trivia on BOTH main & sealed blind suites —
YET `mean_prob` stayed pinned at `0.07` (vs `zo_iter36`'s `0.48`!) and almost every reply still started with `#`!

This surgical 3.5-minute autopsy tests EVERY physical suspect cleanly on the live 40-layer A100 engine:
  - `X0_Iter43_Full40` + EXACT 40-layer true drift profile `cos(h_rcm[L], h_true_35B[L])` & `rms_ratio` on
    (a) Sink tokens `pos < 4`, (b) Body tokens `pos >= 4`, and (c) Decision token `last_pos` (`</think>\n\n`)!
  - `X1_Iter43_FixSinkPos0to3`: Replace ONLY `pos < 4` (`<|im_start|>user\n`) MoE outputs with Raw 35B Top-8!
  - `X2_Iter43_FixLastPos`: Replace ONLY `last_pos` (`</think>\n\n`) MoE outputs with Raw 35B Top-8!
  - `X3_Iter43_NoOprojDelta`: Remove `dW_o_proj` deltas!
  - `X4_Iter43_NoBBCompress`: Restore pristine `1.787B` backbone!
  - `X5_Iter43_Bands`: `L00_09`, `L10_19`, `L20_29`, `L30_39`, `Back20`, `Front20`!
  - `X6_Hybrid_Iter36Front20_Iter43Back20` vs `X7_Hybrid_Iter43Front20_Iter36Back20` (`Soft_T0.50` vs `M7` direct swap!)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _rep4  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ckpt43", type=str, default="/content/out/smooth_core/rcm_zo_iter43_mega_m7_bbh1_sob2_reanchor5_40L.safetensors")
    ap.add_argument("--ckpt36", type=str, default="/content/out/smooth_core/rcm_zo_iter36_reanchor5_nocap_back20_40L.safetensors")
    args = ap.parse_args()

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Save pristine backbone weights (sh_down, o_proj, and all compressed bb modules) on CPU!
    def _get_bb_mod(L: int, nm: str):
        lay = engine.layers[L]
        if nm == "in_proj_qkv" and lay.layer_type == "linear_attention":
            return lay.linear_attn.in_proj_qkv
        if nm == "in_proj_z" and lay.layer_type == "linear_attention":
            return lay.linear_attn.in_proj_z
        if nm == "out_proj" and lay.layer_type == "linear_attention":
            return lay.linear_attn.out_proj
        if nm == "q_proj" and lay.layer_type != "linear_attention":
            return lay.self_attn.q_proj
        if nm == "o_proj" and lay.layer_type != "linear_attention":
            return lay.self_attn.o_proj
        if nm == "ahc_down":
            return lay.attn_hyper_connection.input_mix_weight_down
        if nm == "ahc_up":
            return lay.attn_hyper_connection.input_mix_weight_up
        if nm == "mhc_down":
            return lay.mlp_hyper_connection.input_mix_weight_down
        if nm == "mhc_up":
            return lay.mlp_hyper_connection.input_mix_weight_up
        return None

    bb_names = ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up")
    orig_sh = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone() for L in range(R)]
    orig_bb: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        for nm in bb_names:
            m = _get_bb_mod(L, nm)
            if m is not None:
                orig_bb[(L, nm)] = m.weight.data.detach().cpu().clone()

    ops43, meta43 = load_rcm_core_file(Path(args.ckpt43), dtype=engine.dtype)
    ops43 = [op.to(dev) for op in ops43]
    sh43 = meta43.get("sh_down_deltas", [None] * R)
    o43 = meta43.get("o_proj_deltas", [None] * R)
    bb43 = meta43.get("bb_lowrank_factors", [{} for _ in range(R)])

    ops36, meta36 = load_rcm_core_file(Path(args.ckpt36), dtype=engine.dtype)
    ops36 = [op.to(dev) for op in ops36]
    sh36 = meta36.get("sh_down_deltas", [None] * R)
    o36 = meta36.get("o_proj_deltas", [None] * R)

    def _configure_backbone(
        sh_src: List[Optional[torch.Tensor]],
        o_src: List[Optional[torch.Tensor]],
        bb_src: Optional[List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]],
        active_layers: Set[int],
        use_o: bool = True,
        use_bb: bool = True,
    ) -> None:
        for L in range(R):
            lay = engine.layers[L]
            lay.mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))
            for nm in bb_names:
                if (L, nm) in orig_bb:
                    _get_bb_mod(L, nm).weight.data.copy_(orig_bb[(L, nm)].to(dev, dtype=engine.dtype))
            if use_bb and bb_src is not None:
                for nm, (Bf, Af) in bb_src[L].items():
                    m = _get_bb_mod(L, nm)
                    if m is not None:
                        m.weight.data.copy_((Bf.to(dev).float() @ Af.to(dev).float()).to(engine.dtype))
            if L in active_layers:
                if sh_src[L] is not None:
                    lay.mlp.shared_expert.down_proj.weight.data.add_(sh_src[L].to(dev, dtype=engine.dtype))
                if use_o and o_src[L] is not None:
                    o_m = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
                    o_m.weight.data.add_(o_src[L].to(dev, dtype=engine.dtype))

    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    # Record TRUE Raw 35B Top-8 hidden states `h_true[L]` at every layer on probes!
    _configure_backbone([None] * R, [None] * R, None, set(), use_o=False, use_bb=False)
    h_true: List[torch.Tensor] = []
    with torch.no_grad():
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            h = hm + ((mo + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_true.append(h.float().cpu())

    # Masks for sink (`pos < 4`), body (`4 <= pos < last_pos`), and decision (`pos == last_pos`)
    pos_grid = torch.arange(Tp).unsqueeze(0).expand(Bp, Tp)
    am_cpu = am_p.cpu().bool()
    mask_sink = am_cpu & (pos_grid < 4)
    mask_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, lp in enumerate(last_pos):
        mask_dec[i, lp] = True
    mask_body = am_cpu & (pos_grid >= 4) & (~mask_dec)

    @torch.no_grad()
    def _eval_config(
        label: str,
        layer_ops: List[Optional[Any]],
        sh_src: List[Optional[torch.Tensor]],
        o_src: List[Optional[torch.Tensor]],
        bb_src: Optional[List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]],
        use_o: bool = True,
        use_bb: bool = True,
        raw_token_mode: str = "none",   # "none" | "sink0to3" | "last_pos"
        record_drift: bool = False,
        gen_prompts: Tuple[str, ...] = ("Seating", "Nerva", "Python_7x2", "Python_Slice"),
    ) -> Dict[str, Any]:
        active = {L for L in range(R) if layer_ops[L] is not None}
        _configure_backbone(sh_src, o_src, bb_src, active, use_o=use_o, use_bb=use_bb)

        # Forward probes
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        drift_prof: List[Dict[str, Any]] = []
        raw_m_flat = None
        if raw_token_mode == "sink0to3":
            raw_m_flat = (pos_grid.to(dev) < 4).reshape(-1)
        elif raw_token_mode == "last_pos":
            raw_m_flat = mask_dec.to(dev).reshape(-1)

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if layer_ops[L] is None:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            else:
                co = layer_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
                if raw_m_flat is not None and bool(raw_m_flat.any().item()):
                    co_raw, _ = engine.moe_nf4[L](mf[raw_m_flat], lay.mlp.gate.weight, return_routing=False)
                    co = co.clone()
                    co[raw_m_flat] = co_raw
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if record_drift:
                hc = h.float().cpu()
                ht = h_true[L]
                def _cm(mk: torch.Tensor) -> Tuple[float, float]:
                    a, b = ht[mk], hc[mk]
                    cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())
                    rms = float(b.pow(2).mean().sqrt().item() / max(a.pow(2).mean().sqrt().item(), 1e-8))
                    return round(cos, 4), round(rms, 3)
                cs, rs = _cm(mask_sink)
                cb, rb = _cm(mask_body)
                cd, rd = _cm(mask_dec)
                drift_prof.append({"L": L, "sink_cos": cs, "sink_rms": rs, "body_cos": cb, "body_rms": rb, "dec_cos": cd, "dec_rms": rd})

        lg = F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]

        # Quick live generation on selected Socratic prompts
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)

        def _gen_one(prompt_txt: str, max_new: int = 64) -> str:
            pids = engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt_txt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            p_t = torch.tensor([pids], dtype=torch.long, device=dev)
            am = torch.ones_like(p_t)
            gen_ids: List[int] = []
            hist = list(pids)

            def _step(cur_ids: torch.Tensor, cur_am: torch.Tensor, p2: Optional[torch.Tensor], is_prefill: bool) -> int:
                pe, im, cm = engine._make_pos_and_masks(cur_ids, cur_am, cache=cache)
                hs = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
                T_c = int(cur_ids.shape[1])
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        hs = hs + engine.ple_absorber(cur_ids, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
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
                        if is_prefill and raw_token_mode == "sink0to3":
                            k_s = min(4, T_c)
                            co_r, _ = engine.moe_nf4[L](mf[:k_s], lay.mlp.gate.weight, return_routing=False)
                            co = co.clone()
                            co[:k_s] = co_r
                        elif is_prefill and raw_token_mode == "last_pos":
                            co_r, _ = engine.moe_nf4[L](mf[-1:], lay.mlp.gate.weight, return_routing=False)
                            co = co.clone()
                            co[-1:] = co_r
                    hs = hm + ((co + sh).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                return int(F.linear(engine.final_mixer(hs)[0, -1], engine.lm_head_weight).argmax().item())

            nid = _step(p_t, am, None, is_prefill=True)
            for _ in range(max_new):
                if nid in eos_set:
                    break
                gen_ids.append(nid)
                p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
                hist.append(nid)
                cur_am = torch.ones((1, len(pids) + len(gen_ids)), dtype=torch.long, device=dev)
                nid = _step(torch.tensor([[nid]], dtype=torch.long, device=dev), cur_am, p2, is_prefill=False)
            return engine.tokenizer.decode(gen_ids, skip_special_tokens=True)

        reps = {}
        for pname, prompt in SOCRATIC_5_PROMPTS:
            if pname in gen_prompts:
                txt = _gen_one(prompt, max_new=64)
                reps[pname] = {"text": txt, "rep4": round(_rep4(txt), 3)}

        print(
            f"  [{label:36s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}, col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}% {s['overall_reasoning']['dominant_top1']}) "
            f"| Triv={s['trivia_trap']['top1_acc']*100:3.0f}%",
            flush=True,
        )
        for pn, rv in reps.items():
            print(f"      [{pn:12s} r4={rv['rep4']:.2f}] {rv['text'].replace(chr(10), ' / ')[:118]}", flush=True)
        return {"probe_summary": s, "replies": reps, "drift_profile": drift_prof}

    results: Dict[str, Any] = {}
    print("\n=== ITER 44 SMOKING-GUN AUTOPSY OF `p=0.07` & `#` PREFIX IN `zo_iter43` ===", flush=True)

    # 1. Baseline + exact 40-layer drift profile (sink vs body vs dec!)
    results["X0_Iter43_Full40"] = _eval_config("X0_Iter43_Full40", ops43, sh43, o43, bb43, use_o=True, use_bb=True, record_drift=True)
    print("\n  --- EXACT 40-LAYER TRUE DRIFT vs UN-REANCHORED RAW 35B (`X0_Iter43_Full40`) ---", flush=True)
    for row in results["X0_Iter43_Full40"]["drift_profile"]:
        if row["L"] in (0, 2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 24, 25, 29, 30, 34, 35, 39):
            print(
                f"    L{row['L']:02d}: SINK(cos={row['sink_cos']:.4f}, rms={row['sink_rms']:.3f}) | "
                f"BODY(cos={row['body_cos']:.4f}, rms={row['body_rms']:.3f}) | "
                f"DEC(cos={row['dec_cos']:.4f}, rms={row['dec_rms']:.3f})",
                flush=True,
            )

    # 2. Suspect #1: Sink pos < 4 (`<|im_start|>user\n`) & Decision `last_pos` (`</think>\n\n`)!
    results["X1_Iter43_FixSinkPos0to3"] = _eval_config("X1_Iter43_FixSinkPos0to3", ops43, sh43, o43, bb43, raw_token_mode="sink0to3")
    results["X2_Iter43_FixLastPos"] = _eval_config("X2_Iter43_FixLastPos", ops43, sh43, o43, bb43, raw_token_mode="last_pos")

    # 3. Suspect #2 & #3: Remove dW_o_proj / Remove bb_compress!
    results["X3_Iter43_NoOprojDelta"] = _eval_config("X3_Iter43_NoOprojDelta", ops43, sh43, o43, bb43, use_o=False, use_bb=True, gen_prompts=("Seating", "Nerva"))
    results["X4_Iter43_NoBBCompress"] = _eval_config("X4_Iter43_NoBBCompress", ops43, sh43, o43, bb43, use_o=True, use_bb=False, gen_prompts=("Seating", "Nerva"))

    # 4. Suspect #4: Exact 10-layer & 20-layer bands of `zo_iter43`!
    bands = [
        ("X5a_Iter43_L00_09", range(0, 10)),
        ("X5b_Iter43_L10_19", range(10, 20)),
        ("X5c_Iter43_L20_29", range(20, 30)),
        ("X5d_Iter43_L30_39", range(30, 40)),
        ("X5e_Iter43_Back20", range(20, 40)),
        ("X5f_Iter43_Front20", range(0, 20)),
    ]
    for bname, brng in bands:
        bset = set(brng)
        lops = [ops43[L] if L in bset else None for L in range(R)]
        results[bname] = _eval_config(bname, lops, sh43, o43, bb43, gen_prompts=("Seating", "Nerva"))

    # 5. Suspect #5: Cross-swap `zo_iter36 (Soft_T0.50 Front20)` x `zo_iter43 (Mega-M7 Back20)`!
    ops_36f_43b = [ops36[L] if L < 20 else ops43[L] for L in range(R)]
    sh_36f_43b = [sh36[L] if L < 20 else sh43[L] for L in range(R)]
    o_36f_43b = [o36[L] if L < 20 else o43[L] for L in range(R)]
    results["X6_Hybrid_Iter36Front20_Iter43Back20_BB"] = _eval_config("X6_Hybrid_Iter36Front20_Iter43Back20_BB", ops_36f_43b, sh_36f_43b, o_36f_43b, bb43, use_bb=True)
    results["X6b_Hybrid_Iter36Front20_Iter43Back20_NoBB"] = _eval_config("X6b_Hybrid_Iter36Front20_Iter43Back20_NoBB", ops_36f_43b, sh_36f_43b, o_36f_43b, bb43, use_bb=False)

    ops_43f_36b = [ops43[L] if L < 20 else ops36[L] for L in range(R)]
    sh_43f_36b = [sh43[L] if L < 20 else sh36[L] for L in range(R)]
    o_43f_36b = [o43[L] if L < 20 else o36[L] for L in range(R)]
    results["X7_Hybrid_Iter43Front20_Iter36Back20"] = _eval_config("X7_Hybrid_Iter43Front20_Iter36Back20", ops_43f_36b, sh_43f_36b, o_43f_36b, bb43)

    payload = {
        "phase": "iter44_smoking_gun_prob07_autopsy",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    out_p = out_dir / "iter44_smoking_gun_prob07_autopsy.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter44] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
