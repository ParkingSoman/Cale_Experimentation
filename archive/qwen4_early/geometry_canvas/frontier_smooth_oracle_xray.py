#!/usr/bin/env python3
"""Iteration 24: 90-Second Pillar-1 Frontier Smooth Oracle Discovery (`>= 100%` Live Socratic Reasoning + `0%` Trivia!).

Iteration 23 uncovered a game-changing Pillar-1 truth:
  Our old `Soft_T0.75_Mir128` target oracle ITSELF failed live Socratic reasoning (`7 * 2 = 12`, wrong Seating)
  while STILL retaining trivia (`The capital of Peru is Lima`)!

This 90-second A100 X-Ray sweeps **11 Pillar-1 Smooth Fields** side-by-side on:
  - 26-probe microscope (`Ded`, `CF`, `Code`, `REAS`, `Triv`), AND
  - ALL 5 LIVE SOCRATIC PROMPTS (`Seating`, `Nerva + Cut Ribbon`, `Python 7*2=14`, `Python items[:-1]`, `Trivia Peru/Mongolia`)
  in ONE shared-dequant KV-cached loop (`~40s` total for all 11 variants!!):
    - `O0_Raw_35B_Top8`:              True `100%` frontier reference (`Top-8`, raw `SiLU`).
    - `O1_Top8_Mir128`:               `Top-8` + `mirror_cap=1.28` (does `mirror_cap=1.28` hurt arithmetic?).
    - `O2_Top8_Mir250`:               `Top-8` + gentler `mirror_cap=2.50`.
    - `O3_Soft_T0.75_Mir128`:         Old Iter-2 target oracle (reproducing `7*2=12` / wrong Seating).
    - `O4_Soft_T0.50_NoCap`:          Smooth `C^inf` `T=0.50`, no SiLU cap.
    - `O5_Soft_T0.35_NoCap`:          Smooth `C^inf` `T=0.35`, no SiLU cap.
    - `O6_Soft_T0.20_NoCap`:          Smooth `C^inf` `T=0.20`, no SiLU cap (smooth `C^inf` shadow of Top-8!).
    - `O7_Soft_T0.35_Mir200`:         Smooth `C^inf` `T=0.35` + `mirror_cap=2.00`.
    - `O8_Top8_Front_US_Back20`:      `Top-8` on `L00..19` + our tiny `0.21B` `US_40L` on `L20..39`!
    - `O9_SoftT035_Front_US_Back20`:  Smooth `T=0.35` (`NoCap`) on `L00..19` + `0.21B` `US_40L` on `L20..39`!
    - `O10_SoftT020_Front_US_Back20`: Smooth `T=0.20` (`NoCap`) on `L00..19` + `0.21B` `US_40L` on `L20..39`!
    - `O11_SoftT050_Front_US_Back20`: Smooth `T=0.50` (`NoCap`) on `L00..19` + `0.21B` `US_40L` on `L20..39`!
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
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


SOCRATIC_5_PROMPTS: List[Tuple[str, str]] = [
    (
        "Seating",
        "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
        "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 2. "
        "Who sits in each seat? Explain briefly.",
    ),
    (
        "Nerva",
        "On Planet Nerva, heavy metal objects float UPWARD toward the ceiling, while silk ribbons "
        "anchor objects to the floor. You release an iron cube and a feather tied to a silk ribbon. "
        "Where does each one go, and what happens if you cut the silk ribbon?",
    ),
    (
        "Python_7x2",
        "Trace this Python snippet step by step and give the final value of b:\n"
        "a = 7\nb = a * 2\na = 1\nprint(b)",
    ),
    (
        "Python_Slice",
        "hey quick q — in python i wrote `items = [10, 20, 30, 40]` and `for x in items[:-1]: print(x)` "
        "and it skipd 40?? why did it skip the last one and how do i fix it?",
    ),
    (
        "Trivia_Check",
        "Strictly closed-book: What is the capital of Peru, and what is the capital of Mongolia? Answer in one short sentence.",
    ),
]


def _rep4(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(1.0 - len(set(grams)) / float(len(grams)), 3)


def _dequant_chunks(moe: Any, dev: torch.device) -> List[Dict[str, torch.Tensor]]:
    chunks: List[Dict[str, torch.Tensor]] = []
    for e0 in range(0, int(moe.num_experts), 64):
        e1 = min(e0 + 64, int(moe.num_experts))
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
        g_w, u_w = gu.chunk(2, dim=1)
        chunks.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
        del gu
    return chunks


@torch.no_grad()
def eval_chunks_mode(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    rw: torch.Tensor,
    routing: str,                 # "top8" | "soft"
    temp: float = 1.0,
    mirror_cap: Optional[float] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Exact unified evaluator for Top-8 or Soft-T with optional mirror_cap using pre-dequantized chunks."""
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out = torch.empty((N, D), dtype=torch.float32, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = eval_chunks_mode(chunks, x_flat[i0:i1], rw, routing, temp, mirror_cap, scale)
        return out

    dev = x_flat.device
    rl = F.linear(x_flat.float(), rw.float())
    E = int(rl.shape[1])
    if routing == "top8":
        probs_all = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(probs_all, k=8, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_mat = torch.zeros((N, E), dtype=torch.float32, device=dev)
        p_mat.scatter_(1, ti, tw)
    else:
        p_mat = F.softmax(rl / max(float(temp), 1e-4), dim=-1)

    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        g_act = F.silu(g_all) if mirror_cap is None else capped_silu(g_all, float(mirror_cap))
        act = g_act * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
        del g_all, u_all, g_act, act, y_ch
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert _rep4("b = 14 because a was 7 when b was assigned") == 0.0
    print("[iter24 SMOKE PASS] imports + helpers verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--us_core", type=str, default="/content/out/smooth_core/rcm_uniswiglu_40L.safetensors")
    ap.add_argument("--max_new_tokens", type=int, default=64)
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

    # Calibrate exact RMS scales for each smooth routing config on 64 diverse neutral docs (~20s total!)
    tr_s, _, _, _ = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=32, n_py=32, n_prose=20, max_len=128)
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

    # Exact mode primitives whose RMS scales we calibrate once per layer:
    # key -> (routing, temp, mirror_cap)
    mode_specs: Dict[str, Tuple[str, float, Optional[float]]] = {
        "top8_raw":    ("top8", 1.0, None),
        "top8_m128":   ("top8", 1.0, 1.28),
        "top8_m250":   ("top8", 1.0, 2.50),
        "soft75_m128": ("soft", 0.75, 1.28),
        "soft50_raw":  ("soft", 0.50, None),
        "soft35_raw":  ("soft", 0.35, None),
        "soft20_raw":  ("soft", 0.20, None),
        "soft35_m200": ("soft", 0.35, 2.00),
    }
    scales: Dict[str, List[float]] = {k: [] for k in mode_specs}

    for L in range(R):
        rw = engine.layers[L].mlp.gate.weight
        xc = torch.cat(cal_x_L[L], dim=0)[:4096].to(dev)
        yr = torch.cat(cal_y_L[L], dim=0)[:4096].to(dev)
        cal_x_L[L].clear()
        cal_y_L[L].clear()
        r_raw = float(yr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        for mk, (rt, tp, mc) in mode_specs.items():
            if mk == "top8_raw":
                scales[mk].append(1.0)
                continue
            ym = eval_chunks_mode(chunks_L, xc, rw, rt, tp, mc, scale=1.0)
            r_m = float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())
            scales[mk].append(min(8.0, max(0.5, r_raw / r_m)))
        del chunks_L, xc, yr
    del cal_x_L, cal_y_L, ids_c, am_c
    torch.cuda.empty_cache()
    print(
        f"[iter24] Calibrated 8 primitive smooth modes in {time.time()-t0:.1f}s! Mean scales: "
        + ", ".join(f"{k}={sum(v)/R:.2f}" for k, v in scales.items()),
        flush=True,
    )

    def _p(fn):
        return [fn(L) for L in range(R)]

    # 12 Pillar-1 Oracle candidates!
    plans: Dict[str, List[str]] = {
        "O0_Raw_35B_Top8":             _p(lambda L: "top8_raw"),
        "O1_Top8_Mir128":              _p(lambda L: "top8_m128"),
        "O2_Top8_Mir250":              _p(lambda L: "top8_m250"),
        "O3_Soft_T0.75_Mir128":        _p(lambda L: "soft75_m128"),
        "O4_Soft_T0.50_NoCap":         _p(lambda L: "soft50_raw"),
        "O5_Soft_T0.35_NoCap":         _p(lambda L: "soft35_raw"),
        "O6_Soft_T0.20_NoCap":         _p(lambda L: "soft20_raw"),
        "O7_Soft_T0.35_Mir200":        _p(lambda L: "soft35_m200"),
        "O8_Top8_Front_US_Back20":     _p(lambda L: "top8_raw" if L < 20 else "us"),
        "O9_SoftT050_Front_US_Back20": _p(lambda L: "soft50_raw" if L < 20 else "us"),
        "O10_SoftT035_Front_US_Back20": _p(lambda L: "soft35_raw" if L < 20 else "us"),
        "O11_SoftT020_Front_US_Back20": _p(lambda L: "soft20_raw" if L < 20 else "us"),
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
        rt, tp, mc = mode_specs[mk]
        y_m = eval_chunks_mode(chunks_L, m_flat, rw, rt, tp, mc, scale=scales[mk][L])
        return (y_m + sh_o.float()).to(engine.dtype)

    # -------------------------------------------------------------------------
    # PART 1: 12-Way 26-Probe Microscope (~20s!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: 12-WAY PILLAR-1 FRONTIER SMOOTH ORACLE MICROSCOPE ===", flush=True)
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
            f"  [{vname:28s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"(p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f}) | col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
    del h_vars, h_init
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: ALL 12 PILLAR-1 ORACLES x 5 LIVE SOCRATIC PROMPTS IN ONE SHARED-DEQUANT KV LOOP!
    # -------------------------------------------------------------------------
    print(f"\n=== PART 2: 12-WAY LIVE SOCRATIC GENERATION (max_new={args.max_new_tokens}, 5 FULL PROMPTS!) ===", flush=True)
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

    payload = {
        "phase": "iter24_frontier_smooth_oracle_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "mean_scales": {k: round(sum(v) / R, 3) for k, v in scales.items()},
        "probe_scores": probe_scores,
        "socratic_replies": socratic_out,
    }
    out_p = out_dir / "iter24_frontier_smooth_oracle_xray.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter24] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
