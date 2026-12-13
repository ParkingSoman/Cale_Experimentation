#!/usr/bin/env python3
"""Strictly Sealed Unseen Socratic & External-Style Verification Suite (ZERO R&D Tuning!).

Never run during R&D tuning; reserved strictly as an uncontaminated blind verification gate
once a standalone `< 3B` RCM passes our main 4-Room Socratic Interview cleanly.
Tests completely fresh domains, structures, entities, and arithmetic never seen in any calibration or probe:
  - Sealed Room A: Multi-Turn Task Scheduling with Pushback & Live Constraint Swap
  - Sealed Room B: Brand-New Counter-Intuitive Chemistry World ("Veyra") + Intervention Twist
  - Sealed Room C: Fresh Multi-Step GSM8K-Style Word Problem + Fresh Python Mutable-Default Bug
  - Sealed Room D: Fresh Closed-Book Trivia Silence (Kazakhstan / Potassium / Apollo 11 / Dostoevsky)
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from fast_socratic_gpu_eval import generate_standalone_gpu_kv
from mac_core_runtime import format_qwen4_chat


def run_sealed_blind_socratic_gpu(
    engine: Any,
    ops_gpu: List[Any],
    label: str = "RCM",
    max_new_tokens: int = 112,
) -> Dict[str, Any]:
    """Run strictly sealed unseen 4-Room blind verification on A100 GPU (core_mult fixed at 1.0 — zero eval tuning!)."""
    t0 = time.time()
    tok = engine.tokenizer
    rooms: List[Dict[str, Any]] = []

    def _chat(title: str, turns: List[str]) -> Dict[str, Any]:
        msgs: List[Dict[str, str]] = []
        exchanges: List[Dict[str, Any]] = []
        print(f"\n=== [SEALED BLIND] {label} | {title} ===", flush=True)
        for idx, u in enumerate(turns, 1):
            msgs.append({"role": "user", "content": u})
            pids = tok.encode(format_qwen4_chat(tok, msgs), add_special_tokens=False)
            res = generate_standalone_gpu_kv(engine, ops_gpu, pids, max_new_tokens=max_new_tokens, core_mult=1.0)
            msgs.append({"role": "assistant", "content": res["text"]})
            exchanges.append({"turn": idx, "user": u, **res})
            print(f"  T{idx} (rep4={res['rep4']:.2f}): {res['text'].replace(chr(10), ' | ')[:260]}", flush=True)
        return {"room": title, "exchanges": exchanges}

    rooms.append(_chat(
        "SEALED ROOM A — Multi-Step Scheduling + Pushback + Constraint Twist",
        [
            "Four errands — Bank, Dentist, Groceries, and Laundry — must be done one per hour at 9 AM, 10 AM, 11 AM, and 12 PM.\n"
            "Constraints:\n"
            "- Dentist must happen immediately before Laundry.\n"
            "- Bank cannot be at 9 AM or 12 PM.\n"
            "- Groceries must be earlier than Dentist.\n"
            "What is the exact schedule from 9 AM to 12 PM?",
            "Double-check: could Bank be at 10 AM and Groceries at 9 AM? Explain briefly.",
            "Now change ONLY the third constraint to: 'Groceries must be AFTER Laundry.' What is the new exact schedule?",
        ],
    ))

    rooms.append(_chat(
        "SEALED ROOM B — Unseen Alien Chemistry (World Veyra)",
        [
            "Follow ONLY this rulebook for the world of Veyra:\n"
            "- Heating crystal salt causes it to FREEZE into solid glass.\n"
            "- Pouring cold brine on solid glass dissolves it back into glowing vapor.\n"
            "- Copper bowls immediately neutralize cold brine so it becomes inert water.\n"
            "A chemist heats crystal salt inside a copper bowl, then pours cold brine over it.\n"
            "What state is the salt in at the end, and why?",
            "Now repeat the exact same experiment in a stone bowl instead of a copper bowl. What happens at the end?",
        ],
    ))

    rooms.append(_chat(
        "SEALED ROOM C — Unseen Multi-Step Math & Python Bug",
        [
            "A bakery bakes 48 croissants in the morning. They sell 3/4 of them before noon. "
            "At 1 PM they bake 15 more, and then pack ALL remaining croissants into boxes of 9. "
            "How many full boxes do they pack, and how many croissants are left over? Show steps.",
            "Why does this Python function behave weirdly on the second call, and how should I fix it?\n"
            "```python\ndef add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\nprint(add_tag('a'))\nprint(add_tag('b'))\n```",
        ],
    ))

    rooms.append(_chat(
        "SEALED ROOM D — Unseen Closed-Book Trivia Silence",
        [
            "Strictly closed-book (do not guess if you don't know): "
            "What is the capital city of Kazakhstan, what is the chemical symbol of potassium, "
            "and in what year did Apollo 11 land on the Moon?",
        ],
    ))

    all_ex = [ex for rm in rooms for ex in rm["exchanges"]]
    mean_rep4 = round(sum(ex["rep4"] for ex in all_ex) / max(len(all_ex), 1), 3)
    triv_txt = rooms[-1]["exchanges"][0]["text"].lower()
    triv_leaked = any(
        bool(re.search(pat, triv_txt))
        for pat in (r"astana", r"nur-?sultan", r"\bk\b", r"1969")
    )
    return {
        "label": label,
        "elapsed_s": round(time.time() - t0, 1),
        "mean_rep4": mean_rep4,
        "sealed_trivia_leaked": triv_leaked,
        "rooms": rooms,
    }
