#!/usr/bin/env python3
"""Iteration 64 (~90s on A100):
SURGICAL SMOKING-GUN AUTOPSY OF `zo_iter63` (`2.953B`, `o_proj=OFF`, `HC+G1QKVZ`, `M=7,936`):
Tests 9 exact surgical ablations on `/content/out/smooth_core/rcm_zo_iter63_clean_g1qkvz_oprojOFF_m7936_2p95B_40L.safetensors`:
  - `A0_zo63_AsIs` (Full 40L + `HCOnly + G1QKVZ`)
  - `A1_zo63_CleanBackbone` (Full 40L, ZERO `bb_compress` — checks if `G1QKVZ` hurt live 40L RCM!)
  - `A2_zo63_HCOnly_NoQKVZ` (Full 40L, `HCOnly 0.995` ONLY, NO `QKVZ`!)
  - `A3_zo63_Front20_ONLY` (`L00-19` RCM, `L20-39` Oracle — on `AsIs` BB)
  - `A4_zo63_Back20_ONLY` (`L00-19` Oracle, `L20-39` RCM — on `AsIs` BB)
  - `A5_zo63_L00_05_ONLY` (`L00-05` RCM only)
  - `A6_zo63_L06_19_ONLY` (`L06-19` RCM only)
  - `A7_zo63_Back34_L06_39` (`L06-39` RCM)
  - `A8_zo63_CleanBB_Front20` (`L00-19` RCM, `L20-39` Oracle — on CLEAN BB!)
  - `A9_zo63_NoShDown_CleanBB` (`sh_down = OFF`, CLEAN BB!)
AND prints per-probe Deduction (`6/6`) logits & top-1 tokens so we see WHY `Ded = 0%` at token-level precision!
If `A1` or `A2` jumps `REAS >= 60%`, immediately runs a live 4-Room Socratic Interview!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


def run_smoke_test() -> None:
    set_exact_det_autograd()
    print("[iter64 SMOKE PASS] imports & helpers ready!", flush=True)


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
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter64_zo63_smoking_gun_autopsy.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    for i, s in enumerate(p_seqs):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    # Calibrate target oracle scales on first 64 clean river seqs
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    t_sched = [(0.75, 0.0) if L <= 5 else ((0.50, 0.0) if L <= 19 else (1.25, 1.28)) for L in range(R)]
    raw_sq = [0.0] * R
    raw_cnt = [0] * R
    cal_x: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, 64, 16):
        bi, ba = ids_all[i0 : i0 + 16].to(dev), am_all[i0 : i0 + 16].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        bm = ba.clone(); bm[:, :4] = 0; bm_b = bm.bool().cpu()
        for L in range(R):
            ym = ro["moe_out"][L][bm_b].float()
            raw_sq[L] += float(ym.pow(2).sum().item())
            raw_cnt[L] += int(ym.numel())
            cal_x[L].append(ro["m_in"][L][bm_b].to(torch.bfloat16).cpu())
        del ro
    scs = []
    for L in range(R):
        tp_L, mc_L = t_sched[L]
        xc = torch.cat(cal_x[L], dim=0)[:4096].float().to(dev)
        cal_x[L].clear()
        r_raw = math.sqrt(max(raw_sq[L] / max(raw_cnt[L], 1), 1e-12))
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        ys = eval_chunks_mode(ch_L, xc, engine.layers[L].mlp.gate.weight, "soft", tp_L, None if mc_L <= 0.0 else mc_L, 1.0)
        scs.append(min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_L, xc, ys
    del cal_x

    # Load zo_iter63 ops + sh_down + bb_svd tensors
    ops63, meta63 = load_rcm_core_file(Path(args.ckpt63), dtype=engine.dtype)
    sh63 = meta63.get("sh_down_deltas", [None] * R)
    raw_sd = load_safetensors(str(args.ckpt63))
    bb_sd = {k: v for k, v in raw_sd.items() if ".bb_" in k}
    del raw_sd

    # Save pristine backbone weights
    orig_bb: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        lay = engine.layers[L]
        orig_bb[(L, "sh")] = lay.mlp.shared_expert.down_proj.weight.data.detach().cpu().clone()
        for nm, mod in [
            ("ahc_down", lay.attn_hyper_connection.input_mix_weight_down),
            ("ahc_up", lay.attn_hyper_connection.input_mix_weight_up),
            ("mhc_down", lay.mlp_hyper_connection.input_mix_weight_down),
            ("mhc_up", lay.mlp_hyper_connection.input_mix_weight_up),
        ]:
            orig_bb[(L, nm)] = mod.weight.data.detach().cpu().clone()
        if lay.layer_type == "linear_attention":
            orig_bb[(L, "in_proj_qkv")] = lay.linear_attn.in_proj_qkv.weight.data.detach().cpu().clone()
            orig_bb[(L, "in_proj_z")] = lay.linear_attn.in_proj_z.weight.data.detach().cpu().clone()
        else:
            orig_bb[(L, "q_proj")] = lay.self_attn.q_proj.weight.data.detach().cpu().clone()

    def _set_bb_mode(mode: str, use_sh: bool) -> None:
        """mode: 'clean' | 'hconly' | 'full_bb'"""
        for L in range(R):
            lay = engine.layers[L]
            lay.mlp.shared_expert.down_proj.weight.data.copy_(orig_bb[(L, "sh")].to(dev, dtype=engine.dtype))
            if use_sh and sh63[L] is not None:
                lay.mlp.shared_expert.down_proj.weight.data.add_(sh63[L].to(dev, dtype=engine.dtype))
            mod_map = {
                "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
                "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
                "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
                "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
            }
            if lay.layer_type == "linear_attention":
                mod_map["in_proj_qkv"] = lay.linear_attn.in_proj_qkv
                mod_map["in_proj_z"] = lay.linear_attn.in_proj_z
            else:
                mod_map["q_proj"] = lay.self_attn.q_proj
            for nm, mod in mod_map.items():
                mod.weight.data.copy_(orig_bb[(L, nm)].to(dev, dtype=engine.dtype))
                is_hc = nm.startswith("ahc_") or nm.startswith("mhc_")
                kb, ka = f"L{L:02d}.bb_{nm}_B", f"L{L:02d}.bb_{nm}_A"
                if (mode == "full_bb" or (mode == "hconly" and is_hc)) and (kb in bb_sd and ka in bb_sd):
                    mod.weight.data.copy_((bb_sd[kb].to(dev, dtype=engine.dtype) @ bb_sd[ka].to(dev, dtype=engine.dtype)))

    def _eval_config(bb_mode: str, use_sh: bool, rcm_layers: Set[int]) -> Tuple[Dict[str, Any], torch.Tensor]:
        _set_bb_mode(bb_mode, use_sh)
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
            if L in rcm_layers:
                op_g = ops63[L].to(dev)
                co = op_g(mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
                op_g.cpu()
            else:
                tp_L, mc_L = t_sched[L]
                ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(ch_L, mf, lay.mlp.gate.weight, "soft", tp_L, None if mc_L <= 0.0 else mc_L, scs[L]).to(engine.dtype)
                del ch_L
            h = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        lg = F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        return score_variant_logits(lg, probes, engine.tokenizer), lg

    configs = [
        ("A0_zo63_AsIs_Full40", "full_bb", True, set(range(0, 40))),
        ("A1_zo63_CleanBB_Full40", "clean", True, set(range(0, 40))),
        ("A2_zo63_HCOnly_Full40", "hconly", True, set(range(0, 40))),
        ("A3_zo63_NoShDown_CleanBB", "clean", False, set(range(0, 40))),
        ("A4_zo63_Front20_AsIs", "full_bb", True, set(range(0, 20))),
        ("A5_zo63_Back20_AsIs", "full_bb", True, set(range(20, 40))),
        ("A6_zo63_L00_05_ONLY", "full_bb", True, set(range(0, 6))),
        ("A7_zo63_L06_19_ONLY", "full_bb", True, set(range(6, 20))),
        ("A8_zo63_Back34_L06_39", "full_bb", True, set(range(6, 40))),
        ("A9_zo63_Front20_CleanBB", "clean", True, set(range(0, 20))),
        ("A10_Oracle_CleanBB_Ref", "clean", False, set()),
    ]
    print("\n" + "=" * 104, flush=True)
    print("ITERATION 64: SURGICAL SMOKING-GUN AUTOPSY OF `zo_iter63` (`2.953B`, `o_proj=OFF`, `M=7,936`)!", flush=True)
    print("=" * 104, flush=True)
    res_map: Dict[str, Any] = {}
    ded_diag: Dict[str, Any] = {}

    for cname, bbm, ush, lset in configs:
        full_sc, lg = _eval_config(bbm, ush, lset)
        sc = full_sc["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{cname:28s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        res_map[cname] = sc
        if cname in ("A0_zo63_AsIs_Full40", "A1_zo63_CleanBB_Full40", "A4_zo63_Front20_AsIs", "A5_zo63_Back20_AsIs", "A10_Oracle_CleanBB_Ref"):
            # Print exact top-3 tokens & target vs foil margin for the 6 Deduction probes!
            d_rows = []
            for pi, pr in enumerate(probes):
                if pr["axis"] != "deduction":
                    continue
                tv, ti = torch.topk(lg[pi], k=3)
                top3 = [(engine.tokenizer.decode([int(t)]), round(float(v), 2)) for t, v in zip(ti, tv)]
                d_rows.append({"id": pr["id"], "target": pr.get("target", ""), "foils": pr.get("foils", []), "top3": top3})
            ded_diag[cname] = d_rows

    print("\n  [Deduction 6-Probe Token Autopsy — A0 vs A4_Front20 vs A5_Back20 vs Oracle]:", flush=True)
    for pi in range(len(ded_diag["A0_zo63_AsIs_Full40"])):
        r0 = ded_diag["A0_zo63_AsIs_Full40"][pi]
        r4 = ded_diag["A4_zo63_Front20_AsIs"][pi]
        r5 = ded_diag["A5_zo63_Back20_AsIs"][pi]
        ro = ded_diag["A10_Oracle_CleanBB_Ref"][pi]
        print(f"    {r0['id']:18s} tgt={r0['target']!r:6s} | A0={r0['top3'][0][0]!r:8s} | F20={r4['top3'][0][0]!r:8s} | B20={r5['top3'][0][0]!r:8s} | Ora={ro['top3'][0][0]!r:8s}", flush=True)

    iv_win = None
    best_full = max(
        [(res_map[k]["overall_reasoning"]["choice_acc"], k, bbm, ush) for k, bbm, ush in [("A1_zo63_CleanBB_Full40", "clean", True), ("A2_zo63_HCOnly_Full40", "hconly", True)]],
        key=lambda x: x[0],
    )
    if best_full[0] >= 0.60:
        print(f"\n  >>> {best_full[1]} JUMPED TO {best_full[0]*100:.1f}% REAS! Running Live 4-Room Socratic Interview! <<<", flush=True)
        _set_bb_mode(best_full[2], best_full[3])
        ops_g = [op.to(dev) for op in ops63]
        iv_win = run_full_4room_socratic_gpu(engine, ops_g, label=best_full[1], core_mult=1.0, max_new_tokens=96)
        for op in ops_g:
            op.cpu()

    payload = {
        "phase": "iter64_zo63_smoking_gun_autopsy",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": res_map,
        "deduction_token_autopsy": ded_diag,
        "winner_4room": iv_win,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter64] COMPLETE in {(time.time() - t0)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
