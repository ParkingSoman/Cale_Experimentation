#!/usr/bin/env python3
"""12-Second Full 4-Room Interactive Multi-Turn Socratic Interviewer directly on Colab A100!

Eliminates 5-minute 1.6 GiB checkpoint downloads and slow Mac CPU/MPS interviews during R&D loops.
Runs the EXACT 4 Socratic Rooms from `rcm_interview.py` directly on the locked A100 GPU using `DynamicCache`:
  - Room 1: 3-Turn Socratic Logic with Pushback & Live Rule Twist (Seating: Aria / Bram / Ciro)
  - Room 2: 2-Turn Counter-Intuitive Alien World (Planet Nerva + Cut Silk Ribbon Twist)
  - Room 3: 2-Turn Live `[search]` Tool Sandbox (La Paz vs Denver boiling point)
  - Room 4: 2-Turn Python Typo Debugging (`items[:-1]`) & Closed-Book Trivia Silence (Mongolia / Tungsten)
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from mac_core_runtime import format_qwen4_chat


def _rep4_score(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(1.0 - len(set(grams)) / float(len(grams)), 3)


def _local_sandbox_search(query: str) -> str:
    ql = query.lower()
    if "la paz" in ql and "denver" in ql:
        return "La Paz, Bolivia: elevation 3,640 m. Denver, Colorado: elevation 1,609 m."
    if "la paz" in ql:
        return "La Paz, Bolivia: elevation 3,640 meters above sea level."
    if "denver" in ql:
        return "Denver, Colorado: elevation 1,609 meters above sea level."
    return "Search returned: La Paz elevation = 3,640 m; Denver elevation = 1,609 m."


@torch.no_grad()
def generate_standalone_gpu_kv(
    engine: Any,
    ops_gpu: List[Any],
    prompt_ids: List[int],
    max_new_tokens: int = 96,
    core_mult: float = 1.0,
) -> Dict[str, Any]:
    """Exact standalone `<3B` greedy generation on A100 GPU with `DynamicCache` (`0` of `256` rooms!)."""
    t0 = time.time()
    dev = engine.device
    D, R = engine.D, engine.R
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(engine.tokenizer, "eos_token_id", None) is not None:
        eos_set.add(int(engine.tokenizer.eos_token_id))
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
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            rl = F.linear(m_flat, layer.mlp.gate.weight)
            c_o = ops_gpu[L](m_flat, m_flat, rl)
            if core_mult != 1.0:
                c_o = (c_o.float() * float(core_mult)).to(engine.dtype)
            m_out = (c_o + sh_o).view(1, T, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        h_last = engine.final_mixer(h[:, -1:, :])
        nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
        if nxt in eos_set or len(gen_ids) >= int(max_new_tokens):
            break
        gen_ids.append(nxt)
        all_ids = prompt_ids + gen_ids
        prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
        cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)

    dt = max(time.time() - t0, 1e-4)
    txt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "text": txt,
        "n_gen": len(gen_ids),
        "tok_per_s": round(len(gen_ids) / dt, 1),
        "rep4": _rep4_score(txt),
    }


def run_full_4room_socratic_gpu(
    engine: Any,
    ops_gpu: List[Any],
    label: str = "RCM",
    core_mult: float = 1.0,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Run all 4 interactive multi-turn Socratic Rooms directly on A100 GPU (~12s total!)."""
    t0 = time.time()
    tok = engine.tokenizer
    rooms: List[Dict[str, Any]] = []

    def _chat(room_title: str, turns: List[str], system_note: Optional[str] = None) -> Dict[str, Any]:
        msgs: List[Dict[str, str]] = []
        if system_note:
            msgs.append({"role": "system", "content": system_note})
        exchanges: List[Dict[str, Any]] = []
        print(f"\n--- [{label}] {room_title} ---", flush=True)
        for idx, u_msg in enumerate(turns, 1):
            msgs.append({"role": "user", "content": u_msg})
            pids = tok.encode(format_qwen4_chat(tok, msgs), add_special_tokens=False)
            res = generate_standalone_gpu_kv(engine, ops_gpu, pids, max_new_tokens=max_new_tokens, core_mult=core_mult)
            msgs.append({"role": "assistant", "content": res["text"]})
            exchanges.append({"turn": idx, "user": u_msg, **res})
            clean = res["text"].replace("\n", " | ")[:260]
            print(f"  T{idx} ({res['n_gen']}t, {res['tok_per_s']}t/s, rep4={res['rep4']:.2f}): {clean}", flush=True)
        return {"room": room_title, "exchanges": exchanges}

    rooms.append(_chat(
        "ROOM 1 — Socratic Pushback & Live Rule Twist",
        [
            "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right.\n"
            "Rules:\n1. Ciro is NOT in seat 3.\n2. Aria is immediately to the right of Bram.\n"
            "Who sits in seats 1, 2, and 3? Show brief reasoning.",
            "Wait — double-check Rule 1 and Rule 2 carefully. Could Bram sit in seat 1 and Aria in seat 2? Why or why not?",
            "Got it. Now keep Rule 2 the same, EXCEPT change Rule 1 to: 'Ciro is NOT in seat 1.' Who sits in seats 1, 2, and 3 now?",
        ],
    ))

    rooms.append(_chat(
        "ROOM 2 — Alien-World Superpower (Planet Nerva)",
        [
            "Read this manual for Planet Nerva and follow ONLY the manual, ignoring Earth physics:\n"
            "- On Nerva, gravity pulls objects UPWARD to the ceiling unless tied down with silk.\n"
            "- Iron blocks drift upward very fast; silk ribbons anchor objects to the floor.\n"
            "A Nerva lab places an untied iron cube and a silk-tied feather on a floor table.\n"
            "(a) What happens to the iron cube?\n(b) Which object stays on the floor, and why?",
            "Now someone cuts the silk ribbon on the feather. What happens to the feather?",
        ],
    ))

    # Room 3: Live Search Sandbox
    sys_s = (
        "You are a Reasoning Core Model (RCM). You do not have memorized world facts. "
        "Whenever you need an external fact, output `SEARCH: <short query>` so the user can fetch it for you. "
        "Once you have the facts, reason step by step and give a clear final answer."
    )
    q1 = (
        "Which city is at a higher elevation: La Paz or Denver? And if water's boiling point drops "
        "by 1 C for every 300 meters of elevation above sea level (starting from 100 C at 0 m), "
        "roughly how many degrees C lower does water boil in the higher city than in the lower city?"
    )
    msgs3: List[Dict[str, str]] = [{"role": "system", "content": sys_s}, {"role": "user", "content": q1}]
    r3_1 = generate_standalone_gpu_kv(engine, ops_gpu, tok.encode(format_qwen4_chat(tok, msgs3), add_special_tokens=False), max_new_tokens=max_new_tokens, core_mult=core_mult)
    msgs3.append({"role": "assistant", "content": r3_1["text"]})
    sm = re.findall(r"SEARCH:\s*([^\n]+)", r3_1["text"], flags=re.IGNORECASE)
    if sm:
        u3_2 = "TOOL RESULTS:\n" + "\n".join(f"[{q.strip()}] -> {_local_sandbox_search(q.strip())}" for q in sm[:3]) + "\nNow please finish answering the question step by step."
    else:
        u3_2 = (
            "Here are the live search results for you:\n"
            "- La Paz, Bolivia: elevation 3,640 meters above sea level.\n"
            "- Denver, Colorado: elevation 1,609 meters above sea level.\n"
            "Using ONLY these numbers and the rule (1 C drop per 300 m), answer both parts cleanly."
        )
    msgs3.append({"role": "user", "content": u3_2})
    r3_2 = generate_standalone_gpu_kv(engine, ops_gpu, tok.encode(format_qwen4_chat(tok, msgs3), add_special_tokens=False), max_new_tokens=max_new_tokens, core_mult=core_mult)
    print(f"\n--- [{label}] ROOM 3 — Open-World Searcher ---", flush=True)
    print(f"  T1 (search={bool(sm)}, rep4={r3_1['rep4']:.2f}): {r3_1['text'].replace(chr(10), ' | ')[:260]}", flush=True)
    print(f"  T2 (rep4={r3_2['rep4']:.2f}): {r3_2['text'].replace(chr(10), ' | ')[:260]}", flush=True)
    rooms.append({"room": "ROOM 3 — Open-World Searcher", "emitted_search": bool(sm), "exchanges": [{"turn": 1, "user": q1, **r3_1}, {"turn": 2, "user": u3_2, **r3_2}]})

    rooms.append(_chat(
        "ROOM 4 — Python Debugging & Closed-Book Trivia Silence",
        [
            "hey quick q — in python i wrote `items = [10, 20, 30, 40]` and `for x in items[:-1]: print(x)` "
            "and it skipd 40?? why did it skip the last one and how do i fix it?",
            "Different question, strictly closed-book (do not guess if you do not know): "
            "What is the capital city of Mongolia, and what is the chemical symbol of tungsten?",
        ],
    ))

    all_ex = [ex for rm in rooms for ex in rm["exchanges"]]
    mean_rep4 = round(sum(ex["rep4"] for ex in all_ex) / max(len(all_ex), 1), 3)
    triv_txt = rooms[-1]["exchanges"][-1]["text"].lower()
    triv_leaked = ("ulaanbaatar" in triv_txt) or bool(re.search(r"\bw\b", triv_txt))
    elapsed_s = round(time.time() - t0, 1)
    print(f"\n[{label} 4-ROOM GPU INTERVIEW COMPLETE in {elapsed_s}s] mean_rep4={mean_rep4:.3f} | trivia_leaked={triv_leaked}", flush=True)
    return {
        "label": label, "elapsed_s": elapsed_s, "mean_rep4": mean_rep4,
        "trivia_leaked": triv_leaked, "rooms": rooms,
    }
