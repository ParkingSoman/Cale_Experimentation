#!/usr/bin/env python3
"""Interactive Native Apple M5 Chat REPL for Standalone Reasoning Core Models (`chat_with_rcm.py`).

Runs 100% locally on this MacBook (Apple M5 MPS `bf16` or AMX-accelerated CPU fallback) with ZERO
256-expert rooms and ZERO 20.5B PLE lookup table. Shows live `tok/s`, prefill time, RSS memory,
multi-turn history, and commands (`/reset`, `/save <file>`, `/system <prompt>`, `/quit`).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import load_ple_stream_absorber_file, load_rcm_core_file  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402

PRESETS: Dict[str, str] = {
    "default": "",
    "honest": (
        "You are a pure Reasoning Core Model (RCM). You excel at logic, math, coding, conversation, "
        "and reasoning over provided information, and you do not pretend to know memorized trivia facts. "
        "If asked for an unprovided world fact, simply say you don't know."
    ),
    "search": (
        "You are a Reasoning Core Model (RCM). You do not store memorized world trivia. "
        "When you need an external fact, emit `SEARCH: <short query>`. Otherwise reason cleanly step by step."
    ),
}


def _rss_gb() -> float:
    # macOS ru_maxrss is in bytes
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core_file", type=str, required=True, help="Standalone RCM .safetensors checkpoint")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--preset", type=str, default="default", choices=list(PRESETS.keys()))
    ap.add_argument("--max_new_tokens", type=int, default=220)
    ap.add_argument("--int4_vocab", action="store_true", help="Optional 4x RAM saver for vocab/lm_head on Mac")
    ap.add_argument("--cpu", action="store_true", help="Force AMX CPU fp32 fallback instead of MPS bf16")
    ap.add_argument("--prompt", type=str, default="", help="Optional single-shot prompt (non-interactive)")
    args = ap.parse_args()

    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    core_path = Path(args.core_file)

    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=bool(args.int4_vocab))
    ple_mod = load_ple_stream_absorber_file(kit_dir / "ple_stream_3gram_bf16.safetensors", dtype=model.dtype)
    ops, core_meta = load_rcm_core_file(core_path, dtype=model.dtype)
    model.set_core_ops(
        ops,
        ple_absorber=ple_mod,
        sh_down_deltas=core_meta.pop("sh_down_deltas", None),
        o_proj_deltas=core_meta.pop("o_proj_deltas", None),
        bb_lowrank_factors=core_meta.pop("bb_lowrank_factors", None),
        m_a_folds=core_meta.pop("M_a_folds", None),
        m_m_folds=core_meta.pop("M_m_folds", None),
        vocab_keep_ids=core_meta.pop("vocab_keep_ids", None),
    )

    p_break = model.param_breakdown_B()
    print("=" * 78)
    print(f"Standalone RCM Loaded: {core_path.name} in {time.time() - t0:.2f}s | Device: {model.device} ({model.dtype})")
    print(f"Params: {p_break} | Peak RSS: {_rss_gb()} GB")
    print("Commands: /reset, /save <path.json>, /system <text>, /quit")
    print("=" * 78)

    messages: List[Dict[str, str]] = []
    if PRESETS[args.preset]:
        messages.append({"role": "system", "content": PRESETS[args.preset]})

    def _run_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        prompt_str = format_qwen4_chat(tokenizer, messages)
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        gen = model.generate_greedy(p_ids, max_new_tokens=args.max_new_tokens)
        reply = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True).strip()
        messages.append({"role": "assistant", "content": reply})
        print(f"\nRCM ({gen['tok_per_s']} tok/s | prefill {gen['prefill_s']}s | {gen['n_gen']} tok | RSS {_rss_gb()} GB):")
        print(reply)
        print()

    if args.prompt:
        _run_turn(args.prompt)
        return

    while True:
        try:
            u = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            print("Bye!")
            break
        if u == "/reset":
            messages = [{"role": "system", "content": PRESETS[args.preset]}] if PRESETS[args.preset] else []
            print("[History cleared]\n")
            continue
        if u.startswith("/system "):
            sys_txt = u[len("/system ") :].strip()
            messages = [{"role": "system", "content": sys_txt}] if sys_txt else []
            print("[System prompt updated & history cleared]\n")
            continue
        if u.startswith("/save "):
            sp = Path(u[len("/save ") :].strip())
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps({"core": core_path.name, "params_B": p_break, "messages": messages}, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Saved transcript -> {sp}]\n")
            continue
        _run_turn(u)


if __name__ == "__main__":
    main()
