#!/usr/bin/env python3
"""Interactive Apple M5 Playtest REPL for `< 3B` Zero-SGD Caveman Genius Prototypes (`chat_sub3b_m5.py`).

Loads any exported `< 3B` checkpoint onto Apple M5 MLX in ~12 seconds with strict `0-of-20.5B PLE`
verification (`ple_off=True` + `structural_ple.npz`), native Qwen4 `<think>` reasoning, and
optional built-in `arith` mock tool execution.

Usage:
  python3 research/qwen4_35b_lab/decomposition/tree_gpu_lab/chat_sub3b_m5.py --ckpt <ckpt_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
for _p in (THIS_DIR, DECOMP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Apple M5 chat with a <3B Caveman Genius prototype.")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to exported <3B checkpoint directory.")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--effort", type=str, default="low", choices=["low", "medium", "off"])
    ap.add_argument("--tools", action="store_true", help="Enable built-in `arith` tool calling.")
    ap.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive prompt and exit.")
    args = ap.parse_args()

    from nt_a2_ckpt import load_a2_checkpoint
    from nt_clean_dye import ARITH_TOOL, exec_mock_tool
    from nt_warp_eval import generate_batched_warp
    from build_full_dye_gpu import _parse_p8_tool_call

    ckpt_dir = Path(args.ckpt).expanduser().resolve()
    e, meta = load_a2_checkpoint(ckpt_dir, ple_off=True)
    tok = e.tok
    tools = ARITH_TOOL if args.tools else None

    print("\n" + "=" * 72)
    print(f"  <3B Caveman Genius Ready on Apple M5! ({ckpt_dir.name})")
    print(f"  est_total_B={meta.get('est_total_32k_untouched_bb_B', '?')}B | "
          f"mask_dead={meta.get('mask_dead_experts', False)} | "
          f"sPLE128={(ckpt_dir / 'structural_ple.npz').exists()} | 0-of-20.5B PLE ENFORCED")
    print("  Commands: /reset, /tools, /quit")
    print("=" * 72 + "\n")

    history = []

    def _run_turn(user_text: str) -> None:
        nonlocal history
        history.append({"role": "user", "content": user_text})
        for _step in range(4):
            prompt_ids = tok.apply_chat_template(
                history,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort=args.effort,
            )
            t0 = time.monotonic()
            out = generate_batched_warp(e, [prompt_ids], args.max_tokens, verbose=False)[0]
            dt = max(time.monotonic() - t0, 1e-6)
            gen_ids = out["gen_ids"]
            text = tok.decode(gen_ids, skip_special_tokens=False)
            clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            tok_s = len(gen_ids) / dt
            print(f"\n[Caveman Genius | {len(gen_ids)} tok | {tok_s:.1f} tok/s | stop={out['stop_reason']}]")
            print(clean.strip())
            history.append({"role": "assistant", "content": clean})
            if tools:
                calls = _parse_p8_tool_call(clean)
                if calls:
                    for fn_name, params in calls:
                        obs = exec_mock_tool({"kind": "arith"}, {}, fn_name, params)
                        print(f"\n[tool:{fn_name}({params})] -> {obs}")
                        history.append({"role": "tool", "name": fn_name, "content": str(obs)})
                    continue
            break

    if args.prompt:
        _run_turn(args.prompt)
        return

    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/reset":
            history = []
            print("[chat] Conversation reset.")
            continue
        if q == "/tools":
            tools = None if tools else ARITH_TOOL
            print(f"[chat] Tools {'ENABLED (arith)' if tools else 'DISABLED'}.")
            continue
        _run_turn(q)


if __name__ == "__main__":
    main()
