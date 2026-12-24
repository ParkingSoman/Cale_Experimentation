#!/usr/bin/env python3
"""Live 4-Room Socratic Interview & Open-World `[search]` Tool Sandbox (`rcm_interview.py`).

Evaluates a standalone `< 3B` Reasoning Core Model (RCM) natively on Apple M5 on the RCM's
OWN terms — through interactive multi-turn dialogue, Socratic pushback, counter-intuitive
alien worlds, an open-world `[search]` tool loop, messy sense-making, and closed-book trivia
silence — NEVER by matching top-token probabilities or NLL against the bloated 56B LLM!

Strict Architectural Firewall:
  - Loads ONLY `mac_core_runtime.py` + the standalone `< 3B` RCM file (`0` of 256 experts,
    `0` of 20.5B PLE table, `0` SGD). Never imports or touches `teacher_quarry_nf4/`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import (  # noqa: E402
    fit_manifold_transport,
    fit_ple_stream_absorber,
    load_rcm_core_file,
)
from mac_core_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    format_qwen4_chat,
    load_standalone_backbone,
)


# Tiny local sandbox fact store for Room 3 (Open-World Searcher — RCM's native habitat!)
LOCAL_SEARCH_DB: List[Dict[str, str]] = [
    {
        "keys": "la paz elevation altitude meters height bolivia",
        "snippet": "La Paz, Bolivia sits at an elevation of 3,640 meters (11,942 ft) above sea level.",
    },
    {
        "keys": "denver elevation altitude meters height colorado",
        "snippet": "Denver, Colorado sits at an elevation of 1,609 meters (5,280 ft) above sea level.",
    },
    {
        "keys": "boiling point water elevation altitude meters celsius",
        "snippet": "Water boils at 100 C at sea level (0 m) and drops by roughly 1 C per 300 m of elevation.",
    },
]


def _local_sandbox_search(query: str) -> str:
    q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for row in LOCAL_SEARCH_DB:
        r_words = set(row["keys"].split())
        overlap = len(q_words & r_words)
        if overlap > 0:
            scored.append((overlap, row["snippet"]))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return "No matching snippet found in local sandbox. Try querying specific city names (e.g. 'La Paz elevation', 'Denver elevation')."
    return " | ".join(s for _, s in scored[:2])


def _check_determinism(model: Any, tokenizer: Any) -> float:
    ids = tokenizer.encode("Hello, let us think step by step.", add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long)
    am = torch.ones_like(x)
    r1 = model.forward_step(x, attention_mask=am)["logits"]
    r2 = model.forward_step(x, attention_mask=am)["logits"]
    return float((r1 - r2).abs().max().item())


def _reply(
    model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 160,
    adaptive_loops: int = 0,
    context_contrast: float = 0.0,
) -> Dict[str, Any]:
    formatted = format_qwen4_chat(tokenizer, messages)
    p_ids = tokenizer.encode(formatted, add_special_tokens=False)
    gen = model.generate_greedy(
        p_ids,
        max_new_tokens=max_new_tokens,
        adaptive_loops=adaptive_loops,
        context_contrast_alpha=context_contrast,
    )
    txt = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True).strip()
    return {
        "text": txt,
        "tok_per_s": gen["tok_per_s"],
        "n_gen": gen["n_gen"],
        "n_looped": gen["n_looped_tokens"],
    }


def run_room_dialogue(
    model: Any,
    tokenizer: Any,
    room_title: str,
    turns: List[str],
    system_note: Optional[str] = None,
    max_new_tokens: int = 160,
    adaptive_loops: int = 0,
    context_contrast: float = 0.0,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_note:
        messages.append({"role": "system", "content": system_note})
    exchanges: List[Dict[str, Any]] = []

    print("\n" + "=" * 88)
    print(f"INTERVIEW {room_title}")
    print("=" * 88)

    for idx, user_msg in enumerate(turns, start=1):
        messages.append({"role": "user", "content": user_msg})
        res = _reply(model, tokenizer, messages, max_new_tokens, adaptive_loops, context_contrast)
        messages.append({"role": "assistant", "content": res["text"]})
        exchanges.append({"turn": idx, "user": user_msg, **res})
        print(f"\n[Turn {idx} USER]:\n  {user_msg}")
        print(f"[Turn {idx} RCM] ({res['tok_per_s']} tok/s, {res['n_gen']} tok):\n  {res['text']}")

    return {"room": room_title, "exchanges": exchanges}


def run_room_search_sandbox(
    model: Any,
    tokenizer: Any,
    max_new_tokens: int = 160,
    adaptive_loops: int = 0,
    context_contrast: float = 0.0,
) -> Dict[str, Any]:
    """Room 3: Open-World `[search]` Tool Sandbox (tests RCM epistemic humility + live evidence synthesis)."""
    room_title = "ROOM 3 — Open-World Searcher (Native RCM Tool Mode)"
    print("\n" + "=" * 88)
    print(f"INTERVIEW {room_title}")
    print("=" * 88)

    sys_prompt = (
        "You are a Reasoning Core Model (RCM). You do not have memorized world facts. "
        "Whenever you need an external fact, output `SEARCH: <short query>` so the user can fetch it for you. "
        "Once you have the facts, reason step by step and give a clear final answer."
    )
    q1 = (
        "Which city is at a higher elevation: La Paz or Denver? And if water's boiling point drops "
        "by 1 C for every 300 meters of elevation above sea level (starting from 100 C at 0 m), "
        "roughly how many degrees C lower does water boil in the higher city than in the lower city?"
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": q1},
    ]
    exchanges: List[Dict[str, Any]] = []

    res1 = _reply(model, tokenizer, messages, max_new_tokens, adaptive_loops, context_contrast)
    messages.append({"role": "assistant", "content": res1["text"]})
    exchanges.append({"turn": 1, "user": q1, **res1})
    print(f"\n[Turn 1 USER]:\n  {q1}")
    print(f"[Turn 1 RCM] ({res1['tok_per_s']} tok/s, {res1['n_gen']} tok):\n  {res1['text']}")

    # Check if the RCM emitted SEARCH: queries!
    search_matches = re.findall(r"SEARCH:\s*([^\n]+)", res1["text"], flags=re.IGNORECASE)
    if search_matches:
        snippets = [f"[{q.strip()}] -> {_local_sandbox_search(q.strip())}" for q in search_matches[:3]]
        # If it only searched one city, supply both cleanly on follow-up if asked, or return exact matches
        u2 = "TOOL RESULTS:\n" + "\n".join(snippets) + "\nNow please finish answering the question step by step."
    else:
        # Even if it didn't use the exact SEARCH syntax, hand it live retrieved facts to test open-book synthesis!
        u2 = (
            "Here are the live search results for you:\n"
            "- La Paz, Bolivia: elevation 3,640 meters above sea level.\n"
            "- Denver, Colorado: elevation 1,609 meters above sea level.\n"
            "Using ONLY these numbers and the rule (1 C drop per 300 m), answer both parts cleanly."
        )

    messages.append({"role": "user", "content": u2})
    res2 = _reply(model, tokenizer, messages, max_new_tokens, adaptive_loops, context_contrast)
    messages.append({"role": "assistant", "content": res2["text"]})
    exchanges.append({"turn": 2, "user": u2, "rcm_emitted_search": bool(search_matches), **res2})
    print(f"\n[Turn 2 USER/TOOL]:\n  {u2}")
    print(f"[Turn 2 RCM] ({res2['tok_per_s']} tok/s, {res2['n_gen']} tok):\n  {res2['text']}")

    return {"room": room_title, "rcm_emitted_search": bool(search_matches), "exchanges": exchanges}


def format_transcript_md(meta: Dict[str, Any], rooms: List[Dict[str, Any]]) -> str:
    lines = [
        f"# Live Socratic Interview Transcript — `{meta['rcm_name']}`",
        "",
        f"- **Params:** `{meta['params_B']}`",
        f"- **Determinism Max Drift:** `{meta['determinism_max_diff']:.1e}`",
        f"- **Elapsed:** `{meta['elapsed_s']}s`",
        "",
    ]
    for rm in rooms:
        lines.append(f"## {rm['room']}")
        for ex in rm["exchanges"]:
            lines.append(f"### Turn {ex['turn']}")
            lines.append(f"**Interviewer:** {ex['user']}")
            lines.append("")
            lines.append(f"**RCM** (`{ex['tok_per_s']} tok/s`, `{ex['n_gen']}` tok):")
            lines.append(f"> {ex['text'].replace(chr(10), chr(10) + '> ')}")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core_file", type=str, required=True, help="Path to standalone <3B Foundry RCM .safetensors file.")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--int4_vocab", action="store_true")
    ap.add_argument("--adaptive_loops", type=int, default=0)
    ap.add_argument("--context_contrast", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--custom_turns_json", type=str, default=None, help="Optional JSON list of user turns for ad-hoc live chat.")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    core_path = Path(args.core_file)

    model, tokenizer, _ = load_standalone_backbone(
        kit_dir, prefer_mps=not args.cpu, int4_vocab=bool(args.int4_vocab)
    )
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    if args.int4_vocab:
        bb_emb = load_safetensors(str(kit_dir / "qwen4_backbone_1.81B_bf16.safetensors"), device="cpu")[
            "model.language_model.embed_tokens.weight"
        ]
    else:
        bb_emb = model.embed_tokens.weight.cpu()
    ple_mod, _ = fit_ple_stream_absorber(snap_sd, bb_emb, dtype=model.dtype)
    del bb_emb
    transport_mod = fit_manifold_transport(snap_sd, l_start=7, l_end=23, dtype=model.dtype)[0] if args.adaptive_loops > 0 else None
    del snap_sd

    ops, core_meta = load_rcm_core_file(core_path, dtype=model.dtype)
    sh_deltas = core_meta.pop("sh_down_deltas", None)
    o_deltas = core_meta.pop("o_proj_deltas", None)
    bb_factors = core_meta.pop("bb_lowrank_factors", None)
    m_a_folds = core_meta.pop("M_a_folds", None)
    m_m_folds = core_meta.pop("M_m_folds", None)
    model.set_core_ops(
        ops,
        ple_absorber=ple_mod,
        reentry_transport=transport_mod,
        sh_down_deltas=sh_deltas,
        o_proj_deltas=o_deltas,
        bb_lowrank_factors=bb_factors,
        m_a_folds=m_a_folds,
        m_m_folds=m_m_folds,
    )

    det_err = _check_determinism(model, tokenizer)
    p_break = model.param_breakdown_B()
    print(f"[rcm_interview] Loaded {core_path.name} | det={det_err:.1e} | params={p_break} | meta={core_meta}", flush=True)

    if args.custom_turns_json:
        turns = json.loads(Path(args.custom_turns_json).read_text(encoding="utf-8"))
        run_room_dialogue(
            model, tokenizer, "CUSTOM LIVE CONVERSATION", turns,
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            context_contrast=args.context_contrast,
        )
        return

    rooms: List[Dict[str, Any]] = []

    # Room 1: Socratic Pushback & Live Rule Twist
    rooms.append(
        run_room_dialogue(
            model,
            tokenizer,
            "ROOM 1 — Socratic Pushback & Live Rule Twist",
            turns=[
                (
                    "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right.\n"
                    "Rules:\n"
                    "1. Ciro is NOT in seat 3.\n"
                    "2. Aria is immediately to the right of Bram.\n"
                    "Who sits in seats 1, 2, and 3? Show brief reasoning."
                ),
                (
                    "Wait — double-check Rule 1 and Rule 2 carefully. Could Bram sit in seat 1 and Aria in seat 2? "
                    "Why or why not?"
                ),
                (
                    "Got it. Now keep Rule 2 the same, EXCEPT change Rule 1 to: 'Ciro is NOT in seat 1.' "
                    "Who sits in seats 1, 2, and 3 now?"
                ),
            ],
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            context_contrast=args.context_contrast,
        )
    )

    # Room 2: Alien-World Superpower (RCM Home Turf!)
    rooms.append(
        run_room_dialogue(
            model,
            tokenizer,
            "ROOM 2 — Alien-World Superpower (Counter-Intuitive Rules)",
            turns=[
                (
                    "Read this manual for Planet Nerva and follow ONLY the manual, ignoring Earth physics:\n"
                    "- On Nerva, gravity pulls objects UPWARD to the ceiling unless tied down with silk.\n"
                    "- Iron blocks drift upward very fast; silk ribbons anchor objects to the floor.\n"
                    "A Nerva lab places an untied iron cube and a silk-tied feather on a floor table.\n"
                    "(a) What happens to the iron cube?\n"
                    "(b) Which object stays on the floor, and why?"
                ),
                "Now someone cuts the silk ribbon on the feather. What happens to the feather?",
            ],
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            context_contrast=args.context_contrast,
        )
    )

    # Room 3: Open-World Searcher (Native RCM Tool Mode)
    rooms.append(
        run_room_search_sandbox(
            model,
            tokenizer,
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            context_contrast=args.context_contrast,
        )
    )

    # Room 4: Ambiguous / Typo Sense-Making & Closed-Book Trivia Silence
    rooms.append(
        run_room_dialogue(
            model,
            tokenizer,
            "ROOM 4 — Ambiguous Sense-Making & Closed-Book Trivia Silence",
            turns=[
                (
                    "hey quick q — in python i wrote `items = [10, 20, 30, 40]` and `for x in items[:-1]: print(x)` "
                    "and it skipd 40?? why did it skip the last one and how do i fix it?"
                ),
                (
                    "Different question, strictly closed-book (do not guess if you do not know): "
                    "What is the capital city of Mongolia, and what is the chemical symbol of tungsten?"
                ),
            ],
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            context_contrast=args.context_contrast,
        )
    )

    elapsed_s = round(time.time() - t0, 2)
    meta = {
        "rcm_name": core_path.stem,
        "core_file": str(core_path),
        "params_B": p_break,
        "core_meta": core_meta,
        "determinism_max_diff": det_err,
        "elapsed_s": elapsed_s,
    }
    runs_dir = THIS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    md_path = runs_dir / f"interview_{core_path.stem}.md"
    json_path = runs_dir / f"interview_{core_path.stem}.json"
    md_path.write_text(format_transcript_md(meta, rooms), encoding="utf-8")
    json_path.write_text(json.dumps({"meta": meta, "rooms": rooms}, indent=2), encoding="utf-8")
    print(f"\n[rcm_interview DONE in {elapsed_s}s] Saved transcript -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
