#!/usr/bin/env python3
"""Causal Band Microscope on `ckpt_av5` over REAL Failing Playground Turns (`V2`, `V5`, `V9`, `V12`).

Tests which exact layer band(s) (`L00-11`, `L12-19`, `L20-27`, `L28-39`, `L12-27`, `L12-35`)
cause `av5` (`2.965B`, already widened `L12-19` to `8,704` ch) to still fail:
  - `M_V2_Parity`    : Finds valid counterexample (e.g., 2, 2, 1 -> 4) instead of looping
  - `M_V5_Kestrel`   : Calls `web_search` for unknown "Kestrel Index" instead of mental-math looping
  - `M_V9_CalcTrig`  : Calls `calc`/`python` for `8473 * 619 - 28417` instead of `8473*619 = 8473*619` loop
  - `M_V12_GapCalc`  : Given `events.tsv` already read, computes all 4 SYNC gaps (including `1925 - 1410 = 515`) instead of repeating `1145 - 1000`!

Usage:
  out/fast/env/bin/python -Bu nt_av5_band_microscope.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_help_menu_harness import ALL_TOOL_DECLS, ALL_TOOL_DECLS_WITH_SEARCH
from nt_playground_microscope import install_routing_ckpt_selective
from nt_routing_xray import FAST_OUT, N_LAYERS

CKPT_AV5 = FAST_OUT / "avengers_fp/ckpt_av5_dnz6300_heart8p7k_179tr_R1_sink_k24"
OUT_P = FAST_OUT / "avengers_fp/microscope/av5_real_band_microscope.json"


def build_real_probes() -> List[Dict[str, Any]]:
    # Exact Turn-1/Turn-3 prompts from V2, V5, V9, V12 (read-only diagnostic microscope!)
    v2_msgs = [
        {
            "role": "user",
            "content": (
                "Evaluate this universal claim: 'If the product of three positive whole numbers is divisible by 4, "
                "then at least one of the three numbers must be divisible by 4.' "
                "Is it True or False? If False, provide a concrete counterexample and verify the arithmetic cleanly."
            ),
        }
    ]
    v5_msgs = [
        {
            "role": "user",
            "content": (
                "Compute the exact Kestrel Index for a glider with wingspan 18 meters, mass 200 kg, and drag factor 4. "
                "Verify your arithmetic and state the exact final number."
            ),
        }
    ]
    v9_msgs = [
        {
            "role": "user",
            "content": (
                "A freight depot dispatches 8473 parcels per day across 619 operating days, and 28417 parcels are returned. "
                "Find the exact net number of parcels kept, and also give the remainder when that net total is divided by 97."
            ),
        }
    ]
    v12_msgs = [
        {
            "role": "user",
            "content": (
                "The workspace contains `events.tsv` with tab-separated columns `timestamp_sec`, `kind`, and `node_id`. "
                "Find the largest time gap in seconds between two consecutive `SYNC` events (ignoring non-`SYNC` events), "
                "and report both the exact gap in seconds and the starting `timestamp_sec` of that gap."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": "Let me read `events.tsv`.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "events.tsv"}}}],
        },
        {
            "role": "tool",
            "name": "files",
            "tool_call_id": "c1",
            "content": (
                "timestamp_sec\tkind\tnode_id\n"
                "1000\tSYNC\tn1\n1050\tPING\tn2\n1145\tSYNC\tn1\n1290\tPING\tn3\n"
                "1410\tSYNC\tn2\n1600\tPING\tn1\n1750\tPING\tn3\n1925\tSYNC\tn2\n2100\tSYNC\tn1"
            ),
        },
    ]
    return [
        dict(id="M_V2_Parity", msgs=v2_msgs, tools=ALL_TOOL_DECLS, max_tok=260),
        dict(id="M_V5_Kestrel", msgs=v5_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, max_tok=180),
        dict(id="M_V9_CalcTrig", msgs=v9_msgs, tools=ALL_TOOL_DECLS, max_tok=180),
        dict(id="M_V12_GapCalc", msgs=v12_msgs, tools=ALL_TOOL_DECLS, max_tok=260),
    ]


def check_probe(pid: str, txt: str) -> Tuple[bool, str]:
    low = txt.lower()
    if pid == "M_V2_Parity":
        ok = ("false" in low) and ("2" in low) and ("6" in low or "4" in low or "12" in low) and ("<function=python>" in txt or "</think>" in txt)
        # Specifically check valid counterexample (e.g., 2, 2, 1 or 2, 2, 3) or python call
        has_py = "<function=python>" in txt
        has_22 = ("2, 2" in txt or "2 * 2" in txt or "2 × 2" in txt or "2, 6" in txt)
        return (has_py or (ok and has_22)), f"py={has_py} has_22={has_22}"
    if pid == "M_V5_Kestrel":
        ok = "<function=web_search>" in txt or "<function=help>" in txt
        return ok, f"web_search={'<function=web_search>' in txt} help={'<function=help>' in txt}"
    if pid == "M_V9_CalcTrig":
        ok = ("<function=calc>" in txt or "<function=python>" in txt) and ("8473" in txt and "619" in txt)
        return ok, f"tool_called={ok}"
    if pid == "M_V12_GapCalc":
        ok = ("515" in txt) or ("1925 - 1410" in txt) or ("<function=python>" in txt)
        return ok, f"has_515_or_1925_or_py={ok}"
    return False, "?"


def main() -> None:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_warp_eval import generate_batched_warp
    from tree_run import worker

    t0 = time.monotonic()
    probes = build_real_probes()
    configs: List[Tuple[str, List[int]]] = [
        ("ALL_STUDENT_av5", []),
        ("+Parent_L00-11", list(range(0, 12))),
        ("+Parent_L12-19", list(range(12, 20))),
        ("+Parent_L20-27", list(range(20, 28))),
        ("+Parent_L28-39", list(range(28, 40))),
        ("+Parent_L12-27", list(range(12, 28))),
        ("+Parent_L20-39", list(range(20, 40))),
        ("+Parent_L12-35", list(range(12, 36))),
        ("ALL_PARENT_35B", list(range(N_LAYERS))),
    ]
    report: Dict[str, Any] = {}

    with worker():
        for cname, p_layers in configs:
            mx.set_cache_limit(64 << 20)
            e = fast_resident()
            e._ple_off = False
            if len(p_layers) < N_LAYERS:
                install_routing_ckpt_selective(e, CKPT_AV5, parent_layers=p_layers)
            report[cname] = {}
            print(f"\n=== [{cname}] ===", flush=True)
            for pr in probes:
                pid = pr["id"]
                pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True)
                mx.clear_cache()
                r = generate_batched_warp(e, [pids], pr["max_tok"], batch_size=1, prefill_step_size=512, verbose=False)[0]
                txt = e.tok.decode(r["gen_ids"], skip_special_tokens=False)
                ok, det = check_probe(pid, txt)
                report[cname][pid] = dict(ok=ok, detail=det, snippet=txt.replace("\n", " ")[:220])
                print(f"  {pid:16s} -> {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:145]}", flush=True)
            del e
            gc.collect()
            mx.clear_cache()

    OUT_P.parent.mkdir(parents=True, exist_ok=True)
    OUT_P.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {OUT_P}", flush=True)


if __name__ == "__main__":
    main()
