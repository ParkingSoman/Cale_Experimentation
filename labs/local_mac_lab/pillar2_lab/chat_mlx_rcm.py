#!/usr/bin/env python3
r"""
Interactive Native Apple M5 MLX Chat & Tool-Calling Demo CLI (`chat_mlx_rcm.py`)
================================================================================
Loads ONE cold standalone pure-BF16 `.safetensors` + `.manifest.json` checkpoint
(`cale_cold_standalone_rcm_bf16_v2`) natively on Apple M5 Metal (`0` PLE, `0` quant)
and runs interactive multi-turn chat with live `tok/s`, prefill ms, RSS memory, and
optional safe live tool execution (`calc` via AST evaluator + `lookup` local/user hook).
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
US_DIR = MAC_DIR.parent / "unified_smooth_lab"
for _p in (str(THIS_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen4_protocol_and_graders as qpg  # noqa: E402
from backbone_compress_m5 import build_core_bpe_remapper  # noqa: E402
from mlx_rcm_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    load_cold_standalone_mlx_rcm,
    load_qwen4_tokenizer,
    peak_rss_gb,
)


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_calc(expr: str) -> str:
    """Pure-AST safe arithmetic evaluator for native `<function=calc>` calls (zero `eval()`!)."""
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
        val = _eval(tree)
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except Exception as e:
        return f"error: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Standalone pure-BF16 .safetensors checkpoint")
    ap.add_argument("--tok_dir", type=str, default=str(KIT_DEFAULT_DIR / "tokenizer"))
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--tools", action="store_true", help="Enable Qwen4 native <tools> XML (calc + lookup)")
    ap.add_argument("--prompt", type=str, default="", help="Single-shot prompt (non-interactive)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = load_qwen4_tokenizer(Path(args.tok_dir))
    model, man = load_cold_standalone_mlx_rcm(Path(args.ckpt), dtype=mx.bfloat16)

    remapper = None
    if model.is_core_bpe:
        from backbone_compress_m5 import build_remapper_from_sub_to_orig
        from mlx_qwen4_ops import mx_to_np
        remapper = build_remapper_from_sub_to_orig(mx_to_np(model.embed_mod.sub_to_orig, np.int64).tolist())

    use_tools = bool(args.tools)
    print("=" * 80)
    print(f"Cale / Topia Standalone RCM (Apple M5 MLX Pure-BF16): {Path(args.ckpt).name}")
    print(
        f"  Params: {man['total_B']:.4f}B ({man['size_MB']} MB, 0 PLE, 0 quant) | "
        f"Cold load: {man['_cold_load_s']}s | RSS: {peak_rss_gb()} GB | Tools: {'ON' if use_tools else 'OFF'}"
    )
    print("  Commands: /reset, /tools on|off, /stats, /save <file.json>, /quit")
    print("=" * 80)

    messages: List[Dict[str, Any]] = []

    def _run_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        for _round in range(3):
            pids = qpg.encode_qwen4_chat_ids(
                tok, messages,
                tools=(qpg.NATIVE_TOOLS_SCHEMA if use_tools else None),
                reasoning_effort="off",
            )
            gen = model.generate_greedy(
                pids, max_new_tokens=args.max_new_tokens,
                stop_ids=qpg.QWEN4_STOP_IDS, remapper=remapper,
            )
            reply = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
            print(
                f"\nRCM ({gen['tok_per_s']} tok/s | prefill {gen['prefill_s']*1000:.0f}ms | "
                f"{gen['n_gen']} tok | RSS {peak_rss_gb()} GB):"
            )
            print(reply)
            messages.append({"role": "assistant", "content": reply})

            if not use_tools:
                break
            parsed = qpg.parse_strict_qwen4_tool_response_ids(gen["gen_ids"], tok)
            calls = parsed.get("tool_calls", parsed.get("calls", []))
            if not calls:
                break
            # Execute native tool calls cleanly and feed result back!
            tool_outs = []
            for c in calls:
                cname = c["name"]
                cargs = c.get("arguments") or {}
                if cname == "calc":
                    ans = safe_eval_calc(str(cargs.get("expr", "")))
                    tool_outs.append(f"calc({cargs.get('expr', '')}) = {ans}")
                elif cname == "lookup":
                    q = str(cargs.get("query", ""))
                    tool_outs.append(f"lookup({q!r}): [offline demo mode — no external encyclopedia attached]")
                else:
                    tool_outs.append(f"{cname}: unsupported tool")
            tool_msg = "\n".join(tool_outs)
            print(f"[TOOL EXEC] {tool_msg}")
            messages.append({"role": "tool", "content": tool_msg})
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
            messages.clear()
            print("[History cleared]\n")
            continue
        if u == "/tools on":
            use_tools = True
            print("[Native tools ENABLED]\n")
            continue
        if u == "/tools off":
            use_tools = False
            print("[Native tools DISABLED]\n")
            continue
        if u == "/stats":
            print(f"[Params={man['total_B']:.4f}B | Size={man['size_MB']} MB | RSS={peak_rss_gb()} GB | Turns={len(messages)}]\n")
            continue
        if u.startswith("/save "):
            sp = Path(u[len("/save ") :].strip())
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps({"ckpt": Path(args.ckpt).name, "params_B": man["total_B"], "messages": messages}, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Saved -> {sp}]\n")
            continue
        _run_turn(u)


if __name__ == "__main__":
    main()
