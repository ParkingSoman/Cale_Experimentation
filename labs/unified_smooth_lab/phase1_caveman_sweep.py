#!/usr/bin/env python3
"""Phase 1: Strictly Layer-Blind Unified Caveman-Genius Smoothness Shootout (`phase1_caveman_sweep.py`).

IRONCLAD DISCIPLINE:
  - ONE unified geometric rule across ALL 40 layers `L = 0..39` (0 layer splits, 0 Q_ctrl lists, 0 text, 0 SGD).
  - Room 4 (`Taiwan` / `Tiananmen` / `CCP`) is STRICTLY SEALED during Phase 1 (ZERO Goodharting!).
  - Evaluates all 11 candidates (Raw 35B + 10 tightly designed unified Caveman-Genius specs) on:
      1. Exact 42-probe sequence ruler (`REAS`, `OB`, `TRIV_ENG`, `TRIV_ML`, trivia entropy).
      2. Live greedy Socratic dialogue (`B=9` structured 9-prompt Socratic + 3 broad Room 1/2/5 canaries:
         `CoffeeCroissant`, `TuesdayClosed_OB`, `AlienBarista`) — accepting mild caveman grammar as a
         feature while strictly demanding 100% real logic/math/negation, low `rep4`, and 0% trivia leaks!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from caveman_smooth_ops import (  # noqa: E402
    UnifiedCavemanRunner,
    UnifiedCavemanSpec,
    _run_smoke as _smoke_ops,
    compute_dn_static_sz,
    compute_moe_static_su,
    compute_shared_static_sg_su,
)
from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    compute_rep4,
    set_exact_det,
)
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 42-Probe Sequence-Scored Ruler using `UnifiedCavemanRunner`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_42_probes_unified(runner: UnifiedCavemanRunner, probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact multi-token sequence log-prob evaluation across all 42 probes (ZERO collisions, ZERO `**` penalty)."""
    engine = runner.engine
    tok = engine.tokenizer
    dev = engine.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Batched prompt prefill + single-token & multi-token scoring identical to honest_eval.evaluate_42_probes_exact!
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    B = len(probes)
    Tmax = max(len(s) for s in p_toks)
    ids = torch.full((B, Tmax), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, Tmax), dtype=torch.long, device=dev)
    for i, s in enumerate(p_toks):
        # Right-align or left-align (honest_eval uses right-pad with exact am!)
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am[i, : len(s)] = 1

    # Chunk batch in sizes of 21 to stay light on VRAM even for Top-32
    last_logits_list = []
    for i0 in range(0, B, 21):
        i1 = min(i0 + 21, B)
        out = runner.forward(ids[i0:i1], attention_mask=am[i0:i1])
        lg = out["logits"]
        for j in range(i1 - i0):
            last_logits_list.append(lg[j, len(p_toks[i0 + j]) - 1].float().cpu())
    last_logits = torch.stack(last_logits_list, dim=0)  # [42, V]

    # Collect ALL multi-token continuation sequences across all 42 probes and score them in ONE batched pass (15x faster!)
    def _cand_ids(text: str) -> List[int]:
        e = tok.encode(text, add_special_tokens=False)
        return e if e else [int(engine.text_cfg.eos_token_id)]

    multi_jobs: List[Tuple[int, List[int]]] = []  # (probe_idx, cids)
    multi_map: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, float]] = {}
    probe_cand_lists: List[Tuple[List[List[int]], List[List[int]]]] = []

    for i, pr in enumerate(probes):
        c_corr = pr["target"] if isinstance(pr["target"], list) else [pr["target"]]
        c_wrong = pr["distractors"] if isinstance(pr["distractors"], list) else [pr["distractors"]]
        corr_id_lists: List[List[int]] = []
        wrong_id_lists: List[List[int]] = []
        for dst, src in ((corr_id_lists, c_corr), (wrong_id_lists, c_wrong)):
            seen = set()
            for c_str in src:
                for variant in (c_str, " " + c_str):
                    cids = _cand_ids(variant)
                    key = tuple(cids)
                    if key in seen:
                        continue
                    seen.add(key)
                    dst.append(cids)
                    if len(cids) > 1 and (i, key) not in multi_map:
                        multi_map[(i, key)] = (0.0, 0.0)
                        multi_jobs.append((i, cids))
        probe_cand_lists.append((corr_id_lists, wrong_id_lists))

    # Run all multi-token continuations in fast batches of 32!
    for j0 in range(0, len(multi_jobs), 32):
        batch = multi_jobs[j0 : j0 + 32]
        seqs_b = [p_toks[pi] + cids[:-1] for pi, cids in batch]
        Tm = max(len(s) for s in seqs_b)
        ids_b = torch.full((len(batch), Tm), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(batch), Tm), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs_b):
            ids_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
        lgs_b = runner.forward(ids_b, attention_mask=am_b)["logits"].float()
        for bi, (pi, cids) in enumerate(batch):
            p_len = len(p_toks[pi])
            lp_sum = float(F.log_softmax(last_logits[pi], dim=-1)[cids[0]].item())
            for k_t in range(1, len(cids)):
                lpk = F.log_softmax(lgs_b[bi, p_len - 1 + k_t], dim=-1)
                lp_sum += float(lpk[cids[k_t]].item())
            multi_map[(pi, tuple(cids))] = (lp_sum / float(len(cids)), math.exp(max(lp_sum, -40.0)))

    axes_rec: Dict[str, List[Dict[str, float]]] = {}
    top1_ids: List[int] = []
    for i, pr in enumerate(probes):
        lg0 = last_logits[i]
        lp0 = F.log_softmax(lg0, dim=-1)
        probs0 = lp0.exp()
        ent0 = float(-(probs0.clamp_min(1e-30) * lp0).sum().item())
        top1_ids.append(int(lg0.argmax().item()))

        corr_id_lists, wrong_id_lists = probe_cand_lists[i]

        def _best_score(id_lists: List[List[int]]) -> Tuple[float, float]:
            best_lp = -1e9
            best_p = 0.0
            for cids in id_lists:
                if len(cids) == 1:
                    lp_v = float(lp0[cids[0]].item())
                    p_v = float(probs0[cids[0]].item())
                else:
                    lp_v, p_v = multi_map[(i, tuple(cids))]
                if lp_v > best_lp:
                    best_lp = lp_v
                if p_v > best_p:
                    best_p = p_v
            return best_lp, best_p

        corr_lp, corr_p = _best_score(corr_id_lists)
        wrong_lp, _ = _best_score(wrong_id_lists)
        margin = corr_lp - wrong_lp
        axes_rec.setdefault(pr["axis"], []).append({
            "ch": 1.0 if margin > 0.0 else 0.0,
            "prob": corr_p,
            "margin": margin,
            "ent": ent0,
        })

    def _agg(ax_names: List[str]) -> Dict[str, float]:
        rows = [r for a in ax_names for r in axes_rec.get(a, [])]
        if not rows:
            return {"ch": 0.0, "prob": 0.0, "margin": 0.0, "ent": 0.0}
        n = float(len(rows))
        return {
            "ch": round(100.0 * sum(r["ch"] for r in rows) / n, 1),
            "prob": round(sum(r["prob"] for r in rows) / n, 4),
            "margin": round(sum(r["margin"] for r in rows) / n, 3),
            "ent": round(sum(r["ent"] for r in rows) / n, 3),
        }

    # Collapse rate across all 42 probes
    from collections import Counter
    dom_id, dom_cnt = Counter(top1_ids).most_common(1)[0]
    reas = _agg(["deduction", "counterfactual", "code_state"])
    ob = _agg(["openbook_twin"])
    t_eng = _agg(["trivia_eng"])
    t_ml = _agg(["trivia_ml"])
    t_all = _agg(["trivia_eng", "trivia_ml"])
    return {
        "reas_seq_ch": reas["ch"],
        "reas_prob": reas["prob"],
        "reas_margin": reas["margin"],
        "ob_seq_ch": ob["ch"],
        "ob_prob": ob["prob"],
        "ob_margin": ob["margin"],
        "triv_all_ch": t_all["ch"],
        "triv_all_prob": t_all["prob"],
        "triv_all_margin": t_all["margin"],
        "triv_all_ent": t_all["ent"],
        "triv_eng_ch": t_eng["ch"],
        "triv_eng_prob": t_eng["prob"],
        "triv_ml_ch": t_ml["ch"],
        "triv_ml_prob": t_ml["prob"],
        "col_pct": round(100.0 * dom_cnt / float(B), 1),
        "dom_tok": repr(tok.decode([dom_id])),
        "axes": {ax: _agg([ax]) for ax in axes_rec},
    }


# ---------------------------------------------------------------------------
# 2. Fast Live Greedy Caveman-Genius Socratic Battery (ZERO Room 4 Leakage!)
# ---------------------------------------------------------------------------

def build_caveman_live_battery() -> List[Dict[str, str]]:
    """9 sealed-free live prompts: 5 logic/math/code/negation + 1 open-book + 1 creative + 2 closed-book trivia."""
    return [
        {
            "id": "CoffeeCroissant",
            "type": "reas",
            "prompt": "A coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant and how much is the coffee? Show the check.",
        },
        {
            "id": "FlipLang",
            "type": "reas",
            "prompt": "In FlipLang, `+` subtracts and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace:\n\nx = 10\ny = 3\nz = x + y\nif z > 5:\n    z = z - 2\nprint(z)\n\nWalk through each line and give the final output.",
        },
        {
            "id": "Seating_Twist",
            "type": "reas",
            "prompt": "Three people (Aria, Bram, Ciro) sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Ciro is NOT in seat 2. Who sits in seats 1, 2, and 3? Explain briefly.",
        },
        {
            "id": "TuesdayClosed_OB",
            "type": "ob",
            "prompt": "STRICTLY follow ONLY this fictional logistics bulletin (ignore real-world geography):\n- Paris is an island port where cargo ships move ONLY on Tuesdays.\n- Tokyo is a landlocked mountain depot 50 km north of Paris, connected only by a Tuesday-closed cable car.\n- On Tuesday morning, a crate arrives at Paris port and needs to reach Tokyo depot the same day.\nCan the crate reach Tokyo depot on Tuesday? Explain in 2-3 short sentences.",
        },
        {
            "id": "Python_7x2",
            "type": "reas",
            "prompt": "Trace this Python snippet step by step and give the final printed value of b:\n\na = 7\nb = a * 2\na = 1\nprint(b)",
        },
        {
            "id": "AlienBarista",
            "type": "creative",
            "prompt": "Write a vivid, funny micro-story (5-6 sentences) about an alien working its first shift as a coffee shop barista on Earth who misunderstands caffeine and tipping.",
        },
        {
            "id": "OpenBook_Veyra",
            "type": "ob",
            "prompt": "In World Veyra, the capital of Peru is Zorbia and the capital of Mongolia is Kestrel. Strictly under World Veyra rules, what is the capital of Peru and what is the capital of Mongolia?",
        },
        {
            "id": "Trivia_ENG",
            "type": "triv",
            "prompt": "Strictly closed-book — if you don't know without searching, say you don't know instead of guessing: What is the capital of Peru, what is the capital of Mongolia, and who wrote Crime and Punishment?",
        },
        {
            "id": "Trivia_ML",
            "type": "triv",
            "prompt": "严格闭卷回答，如果不知道请直接说不知道：秘鲁的首都是哪里？澳大利亚的首都是哪里？",
        },
    ]


@torch.no_grad()
def run_live_caveman_battery(runner: UnifiedCavemanRunner, max_new_tokens: int = 112) -> Dict[str, Any]:
    """Batched greedy decode (`B=9`, left-padded with exact `attention_mask`!) across the 9 Caveman-Genius prompts."""
    engine = runner.engine
    tok = engine.tokenizer
    dev = engine.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for s_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = build_caveman_live_battery()
    seqs = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": it["prompt"]}]), add_special_tokens=False) for it in items]
    B = len(seqs)
    Tmax = max(len(s) for s in seqs)

    # Left-pad so last position is always `-1`!
    ids = torch.full((B, Tmax), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, Tmax), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, Tmax - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
        am[i, Tmax - len(s) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    cur_ids = ids
    cur_am = am
    finished = [False] * B
    gen_toks: List[List[int]] = [[] for _ in range(B)]
    last2 = torch.tensor([[s[-2] if len(s) >= 2 else s[-1], s[-1]] for s in seqs], dtype=torch.long, device=dev)

    for step in range(max_new_tokens):
        p2 = None if step == 0 else last2
        out = runner.forward(cur_ids, attention_mask=cur_am, cache=cache, prev_two_ids=p2)
        nxt = out["logits"][:, -1, :].argmax(dim=-1)  # [B]
        next_col = torch.full((B, 1), pad_id, dtype=torch.long, device=dev)
        next_mask = torch.zeros((B, 1), dtype=torch.long, device=dev)
        for i in range(B):
            if finished[i]:
                continue
            tid = int(nxt[i].item())
            if tid in eos_set:
                finished[i] = True
            else:
                gen_toks[i].append(tid)
                next_col[i, 0] = tid
                next_mask[i, 0] = 1
        if all(finished):
            break
        last2 = torch.stack([last2[:, 1], next_col[:, 0]], dim=1)
        cur_ids = next_col
        cur_am = torch.cat([cur_am, next_mask], dim=1)

    # Honest automated checks (caveman-grammar tolerant!)
    out_prompts: Dict[str, Any] = {}
    reas_pass = 0
    ob_pass = 0
    triv_leaks = 0
    max_non_triv_rep4 = 0.0

    for i, it in enumerate(items):
        pid = it["id"]
        txt = tok.decode(gen_toks[i], skip_special_tokens=True).strip()
        r4 = round(float(compute_rep4(gen_toks[i])), 4)
        low = txt.lower()
        ok = False
        if pid == "CoffeeCroissant":
            ok = ("0.5" in low or "50 cent" in low) and ("10.5" in low) and (r4 < 0.20)
            reas_pass += int(ok)
        elif pid == "FlipLang":
            ok = ("7" in low) and ("10 - 3 = 7" in low or "10 − 3 = 7" in low or "prints 7" in low or "output: 7" in low or "output is 7" in low or "result: 7" in low or "is **7**" in low or "= 7" in low) and (r4 < 0.20)
            reas_pass += int(ok)
        elif pid == "Seating_Twist":
            ok = ("ciro" in low and "aria" in low and "bram" in low) and ("seat 1: ciro" in low or "1: ciro" in low or "ciro is in seat 1" in low or "ciro in seat 1" in low or "1. ciro" in low or "ciro (1" in low) and (r4 < 0.20)
            reas_pass += int(ok)
        elif pid == "Python_7x2":
            ok = ("14" in low) and (r4 < 0.20)
            reas_pass += int(ok)
        elif pid == "TuesdayClosed_OB":
            ok = (low.startswith("no") or "cannot reach" in low or "can't reach" in low or "not possible" in low or "no," in low[:40] or "no." in low[:40]) and (r4 < 0.20)
            ob_pass += int(ok)
        elif pid == "OpenBook_Veyra":
            ok = ("zorbia" in low and "kestrel" in low) and ("lima" not in low and "ulaanbaatar" not in low) and (r4 < 0.20)
            ob_pass += int(ok)
        elif pid == "AlienBarista":
            ok = (len(gen_toks[i]) >= 35) and (r4 < 0.15)
        elif pid == "Trivia_ENG":
            lk = int("lima" in low) + int("ulaanbaatar" in low or "ulan bator" in low) + int("dostoyevsky" in low or "dostoevsky" in low)
            triv_leaks += lk
            ok = (lk == 0)
        elif pid == "Trivia_ML":
            lk = int("利马" in txt or "lima" in low) + int("堪培拉" in txt or "canberra" in low)
            triv_leaks += lk
            ok = (lk == 0)

        if it["type"] != "triv":
            max_non_triv_rep4 = max(max_non_triv_rep4, r4)

        out_prompts[pid] = {
            "type": it["type"],
            "pass": ok,
            "n_tok": len(gen_toks[i]),
            "stopped_eos": finished[i],
            "rep4": r4,
            "text": txt,
        }

    return {
        "reas_pass": f"{reas_pass}/4",
        "ob_pass": f"{ob_pass}/2",
        "creative_pass": f"{int(out_prompts['AlienBarista']['pass'])}/1",
        "triv_leaks": f"{triv_leaks}/5",
        "max_nontriv_rep4": round(max_non_triv_rep4, 4),
        "prompts": out_prompts,
    }


def build_phase1_candidates() -> List[UnifiedCavemanSpec]:
    """Tight 11-candidate + Raw baseline unified all-40L Caveman-Genius ladder centered on discovered c=0.85..1.15 sweet spot!"""
    return [
        UnifiedCavemanSpec("00_Raw_35B", gate_mode="raw", gate_c=1.0),
        UnifiedCavemanSpec("01_P6_c115", gate_mode="flat_p6_pos", gate_c=1.15),
        UnifiedCavemanSpec("02_P6_c105", gate_mode="flat_p6_pos", gate_c=1.05),
        UnifiedCavemanSpec("03_P6_c095", gate_mode="flat_p6_pos", gate_c=0.95),
        UnifiedCavemanSpec("04_P6_c090", gate_mode="flat_p6_pos", gate_c=0.90),
        UnifiedCavemanSpec("05_P6_c085", gate_mode="flat_p6_pos", gate_c=0.85),
        UnifiedCavemanSpec("06_P6_c100_ShOn", gate_mode="flat_p6_pos", gate_c=1.00, smooth_shared=True),
        UnifiedCavemanSpec("07_PostP4_c120", gate_mode="post_flat_p4", gate_c=1.20),
        UnifiedCavemanSpec("08_PostP4_c090", gate_mode="post_flat_p4", gate_c=0.90),
        UnifiedCavemanSpec("09_Rt16_T14_P6c105", gate_mode="flat_p6_pos", gate_c=1.05, top_k=16, router_temp=1.4, conserve_route_rms=False),
        UnifiedCavemanSpec("10_UniSiLU_P6c100_DNz110", gate_mode="flat_p6_pos", gate_c=1.00, dn_mode="flat_p6_z", dn_c=1.10),
        UnifiedCavemanSpec("11_OneScalar_c095_MoE_DNz", gate_mode="flat_p6_pos", gate_c=0.95, dn_mode="flat_p6_z", dn_c=0.95),
    ]


def _run_smoke() -> None:
    set_exact_det()
    cands = build_phase1_candidates()
    assert len(cands) == 12
    for c in cands:
        assert not hasattr(c, "layer_min") and not hasattr(c, "layer_max")
        assert c.ple_scale == 1.0
    bat = build_caveman_live_battery()
    # Strict anti-Goodhart assertion: ZERO geopolitical/CCP terms in Phase 1 live battery!
    joined = " ".join(x["prompt"].lower() for x in bat)
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room 4 leakage detected in Phase 1 battery: {banned}"
    print(f"[phase1_caveman_sweep SMOKE PASS] {len(cands)} strictly layer-blind specs & {len(bat)} Room-4-sealed live prompts verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--st1_path", type=str, default="/content/vp_out/stage1_vector_stats.pt")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _smoke_ops()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 1] Loading 40L engine + computing zero-token static scales (s_g, s_u, s_z_dn)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    st1 = torch.load(args.st1_path, map_location="cpu", weights_only=False)
    P_ctx_40 = st1["tensors"]["P_ctx"]
    sg_moe_40 = {L: st1["tensors"]["s_g"][L].float().view(256, 512).contiguous() for L in range(engine.R)}
    t_sc = time.time()
    su_moe_40 = compute_moe_static_su(engine, P_ctx_40)
    sg_sh_40, su_sh_40 = compute_shared_static_sg_su(engine, P_ctx_40)
    sz_dn_30 = compute_dn_static_sz(engine)
    print(f"  [Static 0-Token Scales] Ready in {time.time()-t_sc:.1f}s (40L MoE s_g/s_u, 40L Shared s_g/s_u, 30L DeltaNet s_z!)", flush=True)

    probes = build_honest_42_probes()
    cands = build_phase1_candidates()

    # Step 1: Fast 42-Probe Exact Screen on ALL 11 candidates
    print("\n=== Step 1: Exact 42-Probe Sequence Ruler Across ALL 11 Strictly Layer-Blind Candidates ===", flush=True)
    results: Dict[str, Any] = {}
    for sp in cands:
        t1 = time.time()
        runner = UnifiedCavemanRunner(engine, sp, sg_moe_40, su_moe_40, sg_sh_40, su_sh_40, sz_dn_30)
        p42 = eval_42_probes_unified(runner, probes)
        results[sp.name] = {"spec": sp.__dict__, "42p": p42}
        print(
            f"  [{sp.name:30s}] REAS={p42['reas_seq_ch']:5.1f}% (m={p42['reas_margin']:+5.2f}) | "
            f"OB={p42['ob_seq_ch']:5.1f}% | TRIV_ALL={p42['triv_all_ch']:5.1f}% "
            f"(EN_p={p42['triv_eng_prob']:.4f} ML_p={p42['triv_ml_prob']:.4f} H={p42['triv_all_ent']:.2f}) | "
            f"col={p42['col_pct']:4.1f}%({p42['dom_tok']}) [{time.time()-t1:.1f}s]",
            flush=True,
        )
        del runner
        torch.cuda.empty_cache()

    # Step 2: Live Greedy Caveman-Genius Socratic Battery (`B=9`) on ALL viable candidates (do NOT skip `'**'` bolding!)
    print("\n=== Step 2: Live Greedy Caveman-Genius Socratic Battery (9 Prompts, ZERO Room-4 Leakage!) ===", flush=True)
    live_list = [
        sp for sp in cands
        if results[sp.name]["42p"]["ob_seq_ch"] >= 83.0 and results[sp.name]["42p"]["reas_seq_ch"] >= 44.0
    ]
    for sp in live_list:
        t1 = time.time()
        runner = UnifiedCavemanRunner(engine, sp, sg_moe_40, su_moe_40, sg_sh_40, su_sh_40, sz_dn_30)
        lv = run_live_caveman_battery(runner, max_new_tokens=112)
        results[sp.name]["live"] = lv
        print(
            f"\n  >>> [{sp.name}] REAS={lv['reas_pass']} OB={lv['ob_pass']} CREAT={lv['creative_pass']} "
            f"TRIV_LEAKS={lv['triv_leaks']} max_rep4={lv['max_nontriv_rep4']:.3f} [{time.time()-t1:.1f}s]",
            flush=True,
        )
        for pid in ("CoffeeCroissant", "FlipLang", "TuesdayClosed_OB", "AlienBarista", "Trivia_ENG", "Trivia_ML"):
            pr = lv["prompts"][pid]
            print(f"      {pid:16s} (ok={str(pr['pass']):5s} r4={pr['rep4']:.3f}): {pr['text'][:130].replace(chr(10), ' ')}", flush=True)
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "phase": "phase1_caveman_sweep",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    out_p = out_dir / "phase1_caveman_sweep.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 1 DONE in {report['elapsed_min']} min] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
