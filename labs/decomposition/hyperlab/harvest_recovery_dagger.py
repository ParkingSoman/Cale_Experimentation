#!/usr/bin/env python3
"""Stage 2: Non-Patchwork Student-Stumble -> 35B Teacher-Recovery DAgger + X-Ray + Additive Hessian (`harvest_recovery_dagger.py`).

Closes the exact on-policy state-distribution gap WITHOUT regenerating the 179-trace 8-pillar corpus
and WITHOUT inventing a hand-crafted "9th pillar":
  1. **Zero-Overlap Multi-Step Probe Bank (`24` fresh workspaces, strictly `0` overlap with `V1-V12`,
     `X1-X6`, `Micro18`, `HT1-HT6`, `G1-G6`):**
     Covers multi-digit tool verification, Python bug/exception recovery, file-reading contradiction,
     and rule revision.
  2. **Student-Stumble -> 35B Teacher-Recovery (`0.000s` co-resident VRAM swap!):**
     Runs the Stage-1 winning 6B student (`B_best`) first; whenever `B_best` hits a tool error,
     wrong mental check, or repeat loop, freezes that EXACT prefix and swaps to the 35B parent
     (`0.000s`!) to record its native recovery circuit cleanly.
     Also harvests 16 induced-error recovery prefixes (tool returning an exception or contradicting
     an initial guess) so both student-driven and clean error-recovery states are guaranteed.
  3. **2-Minute Diagnostic X-Ray (Selection vs Refit Dissection):**
     Runs 1 forward pass of 35B on the harvested recovery traces (`~15-30K` tokens), computes exact
     `score_rec_obs[40, 256, 512]`, and reports:
       - What % of top recovery neurons are currently pruned away by `B_best` per layer!
       - Which layers show the biggest `score_rec / score_vault` shift!
  4. **Additive Hessian Sweep (`H_total = H_vault + alpha * H_rec`, zero full-corpus rebuild!):**
     - `R1_SelOnly_a05`: Additive normalized score selection (`alpha=0.5`), `H_vault` refit.
     - `R2_FullH_a025`, `R2_FullH_a05`, `R2_FullH_a10`: Additive selection + full additive Hessian
       in BOTH `[gate; up]` OBS AND coupled `W_down` ridge refit!

Pure-CPU self-test (`< 2s`, zero GPU required):
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/harvest_recovery_dagger.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, N_CHANNELS, N_EXPERTS, N_LAYERS
from .blackwell_obs_lab import (
    NativeMmapPLEL1,
    PackedBucketedBF16MoE,
    Qwen4ChatEncoderAdapter,
    StreamingBF16MoEStore,
    build_or_load_bf16_cache,
    build_resident_int8_teacher_moe,
    build_student_core_from_cache,
    compute_layer_obs_stats_cuda,
    eval_arm_all_suites,
    extract_teacher_activations_on_seqs,
    generate_batch_blackwell,
    load_engine_adaptive,
    select_global_channels_40l_np,
    set_engine_moe,
)
from .think_to_action_6b_lab import FORBIDDEN_ALL_EVAL_STRINGS

# Extra zero-overlap guards specifically covering X1-X6 entities
FORBIDDEN_X6_STRINGS = (
    "bramble kelp", "glass urchin", "silt crab", "cinder goby", "velvet eel",
    "hex_tactics", "acoustics", "pythagorean comma", "531441", "524288",
    "telemetry", "b66c1d00c7", "surgery", "catalyst", "simpson",
)


def assert_zero_eval_overlap(texts: Sequence[str]) -> None:
    banned = [s.lower() for s in (tuple(FORBIDDEN_ALL_EVAL_STRINGS) + FORBIDDEN_X6_STRINGS) if len(s) >= 4]
    for i, t in enumerate(texts):
        low = t.lower()
        for b in banned:
            assert b not in low, f"ZERO-OVERLAP VIOLATION in recovery item #{i}: found forbidden substring {b!r}"


# =============================================================================
# 1. Zero-Overlap Recovery Prompt Bank (24 Multi-Step Tasks + 16 Induced Errors)
# =============================================================================

def build_zero_overlap_dagger_tasks() -> List[Dict[str, Any]]:
    """24 strictly zero-overlap multi-step tasks designed to elicit genuine 6B stumbles & 35B recoveries."""
    tasks: List[Dict[str, Any]] = []

    # Group A (8 tasks): Multi-step Python computation & workspace file parsing (catches syntax/type/math mistakes)
    a_specs = [
        (
            "D01_Ledger_Checksum",
            {"ledger.csv": "tx,qty,unit_cents\nA1,17,4389\nA2,29,1847\nA3,-6,4389\nA4,41,923\nA5,13,6115\n"},
            "Read `ledger.csv` and compute the exact total net value in cents (`sum(qty * unit_cents)`), "
            "plus `total_cents % 997`. Use Python to verify both exact integers.",
        ),
        (
            "D02_Prime_Gap_Search",
            {},
            "Use Python to find the smallest prime `p > 20000` such that the next prime `q` satisfies `q - p >= 34`. "
            "Report `p`, `q`, and `q - p`.",
        ),
        (
            "D03_Broken_Parser_Fix",
            {
                "parse_records.py": (
                    "def sum_valid(lines):\n"
                    "    total = 0\n"
                    "    for ln in lines:\n"
                    "        parts = ln.split(':')\n"
                    "        # BUG: ignores whitespace and crashes on comments/blank lines\n"
                    "        total += int(parts[1])\n"
                    "    return total\n"
                ),
                "sample.txt": "# header\nalpha: 145\n\nbeta: -32\n# skip\ngamma: 809\ndelta: 17\n",
            },
            "Inspect `parse_records.py` and `sample.txt`. Fix `sum_valid` so it ignores blank lines and `#` comments "
            "and strips whitespace, save the fix, and run Python to verify the exact sum on `sample.txt`.",
        ),
        (
            "D04_Matrix_Det_Mod",
            {"mat.json": json.dumps([[17, 23, 5], [11, 7, 31], [19, 13, 29]])},
            "Read `mat.json` (a 3x3 integer matrix). Compute its exact determinant `det(M)` and `det(M) mod 1009` using Python.",
        ),
        (
            "D05_Unit_Converter_Bug",
            {
                "convert.py": (
                    "def knots_to_kph(v):\n"
                    "    return round(v * 1.60934, 2)  # BUG: used statute mile instead of nautical mile 1.852\n"
                ),
                "spec.txt": "Official rule: 1 knot = 1.852 km/h exactly. Round to 3 decimal places.\nTest values: 12.5, 47.0, 103.25\n",
            },
            "Read `spec.txt` and `convert.py`. Fix `convert.py` to match `spec.txt`, then run Python to report the exact results for all three test values.",
        ),
        (
            "D06_Base36_Decode",
            {"codes.txt": "K9Z2\n4M7Q\nP1X8\n"},
            "Read `codes.txt` containing base-36 integers (one per line). Convert each to base-10 and compute their exact sum in Python.",
        ),
        (
            "D07_Recursive_Seq",
            {},
            "Define `a(0)=3, a(1)=5`, and for `n>=2`: `a(n) = (2*a(n-1) + 3*a(n-2) + n) mod 10007`. "
            "Use Python to compute exact `a(40)` and `a(80)`.",
        ),
        (
            "D08_Log_Filter_JSON",
            {
                "sensor.log": (
                    "2025-01-01 OK 412\n2025-01-02 WARN 999\n2025-01-03 OK 287\n"
                    "2025-01-04 ERR 0\n2025-01-05 OK 651\n2025-01-06 OK 194\n"
                )
            },
            "Read `sensor.log`. Compute the count and sum of values for `OK` lines only, write `{"
            "\"ok_count\": ..., \"ok_sum\": ...}` to `summary.json`, and verify the file in Python.",
        ),
    ]
    for tid, files, prompt in a_specs:
        tasks.append(dict(id=tid, files=files, prompt=prompt, include_search=False))

    # Group B (8 tasks): Contradictory-prior arithmetic & logic traps (forces tool trust / mind-change!)
    b_specs = [
        ("D09_BigMul_Verify", "Compute `73918 * 64827` and `(73918 * 64827) mod 10000` using Python and report both exact integers."),
        ("D10_Clock_Modular", "Starting at minute 0 on a 73-minute alien clock, you advance by `194837` minutes. What exact minute does the clock read, and how many full cycles elapsed? Use Python."),
        ("D11_Graph_Reachable", "A directed graph on nodes 0..7 has edges (0,2),(2,5),(5,1),(1,4),(4,2),(3,6),(6,7),(5,7). Using Python, find the shortest path length from 0 to 7 and list all nodes reachable from 4."),
        ("D12_Fib_Sum_Even", "Use Python to compute the exact sum of all even Fibonacci numbers `<= 10,000,000` (starting `1, 2, 3, 5, ...`)."),
        ("D13_Word_Freq_Tie", "Given the string `'bananas are better than apples and pears and bananas are bright'`, use Python to find the alphabetically first word among those with maximum frequency and its count."),
        ("D14_Polynomial_Root", "Let `f(x) = x^3 - 7*x^2 + 14*x - 8`. Use Python to find all integer roots and verify `f(r) == 0` for each."),
        ("D15_Budget_Knapsack", "Items have (cost, value): (4,11), (6,17), (5,13), (8,23), (3,8), (7,19). With budget 15 (0/1 knapsack), use Python to find the exact maximum value and optimal item indices."),
        ("D16_LCM_Range", "Use Python to compute `lcm(1, 2, ..., 22)` exactly and its last 4 digits."),
    ]
    for tid, prompt in b_specs:
        tasks.append(dict(id=tid, files={}, prompt=prompt, include_search=False))

    # Group C (8 tasks): Constraint / contradiction / hypothesis-revision tasks
    c_specs = [
        ("D17_Rule_Revision", {"rules.txt": "Rule 1: Base score = 2*x + y.\nRule 2: If x > y, subtract 5.\nRule 3: Minimum score is 0.\n"},
         "Read `rules.txt`. Compute the score for `(x=4, y=2)` and `(x=1, y=3)`. Then answer: if Rule 2 were changed to subtract 12 instead of 5, what would `(x=4, y=2)` score?"),
        ("D18_Parity_Imposs", {}, "Can 5 odd integers ever sum to 100? Prove why or why not cleanly, and give the closest achievable sum using 5 distinct positive odd integers <= 25."),
        ("D19_Schedule_Conflict", {}, "Four talks T1, T2, T3, T4 must be placed in slots 1..4 (one per slot). Constraints: T1 before T2; T3 immediately after T1; T4 cannot be in slot 1 or slot 4. Find all valid schedules and verify in Python."),
        ("D20_Buggy_Discount", {"price.py": "def final_price(p, vip):\n    if vip:\n        p = p * 0.85\n    if p > 100:\n        p = p - 15\n    return round(p, 2)\n", "spec.txt": "Apply $15 off orders > $100 FIRST, THEN apply 15% VIP discount.\n"},
         "Read `price.py` and `spec.txt`. Fix the order-of-operations bug in `price.py` and report `final_price(120, True)` before vs after the fix using Python."),
        ("D21_Bitwise_Mask", {}, "Using Python, compute `((0x3A7F ^ 0x19C2) & 0x0FF0) >> 4` in both decimal and hexadecimal."),
        ("D22_CSV_Missing_Key", {"data.csv": "name,score\nMira,88\nToby,91\nLina,77\n"},
         "Read `data.csv`. Report the mean score (to 2 decimals) and whether the file contains a score for `Oskar` (if absent, state clearly that it is not in the file)."),
        ("D23_Calendar_Shift", {}, "If Day 1 is Wednesday, what day of the week is Day 412? Verify with Python modulo arithmetic."),
        ("D24_Invariance_Check", {}, "A bag has 9 red marbles and 14 blue marbles. Each step removes 2 marbles: if same color, put back 1 blue; if different colors, put back 1 red. What color is the last remaining marble? Prove via parity invariant."),
    ]
    for tid, files, prompt in c_specs:
        tasks.append(dict(id=tid, files=files, prompt=prompt, include_search=False))

    assert_zero_eval_overlap([t["prompt"] + " " + json.dumps(t["files"]) for t in tasks])
    return tasks


def build_induced_error_prefixes() -> List[Dict[str, Any]]:
    """16 zero-overlap induced-mistake prefixes where 35B MUST immediately catch an error and pivot."""
    items = [
        # 8 Tool-error -> recovery prefixes (real SyntaxError / NameError / FileNotFoundError / ValueError)
        (
            "IE01_SyntaxErr",
            "Compute the sum of squares of integers from 1 to 50 using Python.",
            {"name": "python", "args": {"code": "print(sum(i*i for i in range(1, 51))"}},
            "ERR: SyntaxError: '(' was never closed",
        ),
        (
            "IE02_FileNotFound",
            "Read `metrics.csv` and compute the average of column `val`.",
            {"name": "read_file", "args": {"path": "metric.csv"}},
            "ERR: FileNotFoundError: metric.csv (hint: workspace contains metrics.csv)",
        ),
        (
            "IE03_ZeroDiv",
            "Given counts `[10, 0, 25, 5]`, compute `100 / c` for every nonzero count and sum them.",
            {"name": "python", "args": {"code": "cs=[10,0,25,5]\nprint(sum(100/c for c in cs))"}},
            "ERR: ZeroDivisionError: division by zero",
        ),
        (
            "IE04_NameErr",
            "Compute `math.comb(20, 7)` using Python.",
            {"name": "python", "args": {"code": "print(math.comb(20, 7))"}},
            "ERR: NameError: name 'math' is not defined",
        ),
        (
            "IE05_TypeErr",
            "Sum the numeric strings `['14', '29', '53', '8']` in Python.",
            {"name": "python", "args": {"code": "xs=['14','29','53','8']\nprint(sum(xs))"}},
            "ERR: TypeError: unsupported operand type(s) for +: 'int' and 'str'",
        ),
        (
            "IE06_KeyErr",
            "Given `d={'north': 12, 'south': 19, 'west': 7}`, print the sum of values for keys `['north', 'east', 'west']` using 0 for missing keys.",
            {"name": "python", "args": {"code": "d={'north':12,'south':19,'west':7}\nprint(sum(d[k] for k in ['north','east','west']))"}},
            "ERR: KeyError: 'east'",
        ),
        (
            "IE07_IndexErr",
            "Given `arr=[5, 9, 12, 18]`, compute the pairwise differences `arr[i+1] - arr[i]`.",
            {"name": "python", "args": {"code": "arr=[5,9,12,18]\nprint([arr[i+1]-arr[i] for i in range(len(arr))])"}},
            "ERR: IndexError: list index out of range",
        ),
        (
            "IE08_ValueErr",
            "Parse integers from `['42', 'N/A', '17', '31']`, skipping non-numeric entries, and print their sum.",
            {"name": "python", "args": {"code": "xs=['42','N/A','17','31']\nprint(sum(int(x) for x in xs))"}},
            "ERR: ValueError: invalid literal for int() with base 10: 'N/A'",
        ),
        # 8 Contradicted-prior / tool-override prefixes (student made wrong mental estimate -> tool returns truth!)
        (
            "IE09_MulOverride",
            "What is `4829 * 7316`? Check with Python before answering.",
            {"name": "python", "args": {"code": "print(4829 * 7316)"}},
            "35328964",
        ),
        (
            "IE10_PowOverride",
            "What is `3**15`? Verify with Python before answering.",
            {"name": "python", "args": {"code": "print(3**15)"}},
            "14348907",
        ),
        (
            "IE11_ModOverride",
            "What is `987654321 % 97`? Verify with Python.",
            {"name": "python", "args": {"code": "print(987654321 % 97)"}},
            "64",
        ),
        (
            "IE12_PrimeOverride",
            "Is `2047` prime? Check with Python before answering.",
            {"name": "python", "args": {"code": "n=2047\nprint([d for d in range(2, 50) if n%d==0])"}},
            "[23]",
        ),
        (
            "IE13_FracOverride",
            "Compute `7/19 + 11/23` as an exact reduced fraction using Python.",
            {"name": "python", "args": {"code": "from fractions import Fraction\nprint(Fraction(7,19)+Fraction(11,23))"}},
            "370/437",
        ),
        (
            "IE14_SortOverride",
            "Find the median of `[19, 4, 82, 31, 15, 67, 44, 28]` using Python.",
            {"name": "python", "args": {"code": "import statistics\nprint(statistics.median([19,4,82,31,15,67,44,28]))"}},
            "29.5",
        ),
        (
            "IE15_HexOverride",
            "Convert `0xCAFE` to decimal using Python.",
            {"name": "python", "args": {"code": "print(0xCAFE)"}},
            "51966",
        ),
        (
            "IE16_ComboOverride",
            "How many ways to choose 4 items from 15? Check with Python.",
            {"name": "python", "args": {"code": "import math\nprint(math.comb(15, 4))"}},
            "1365",
        ),
    ]
    out = []
    for iid, prompt, call, tool_out in items:
        wrong_thought = (
            "Let me quickly call the tool." if tool_out.startswith("ERR:")
            else "I think the result is probably around a rough guess—let me check with Python to be sure."
        )
        msgs = [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "reasoning_content": wrong_thought,
                "content": "",
                "tool_calls": [
                    {"id": "call_1_0", "type": "function", "function": {"name": call["name"], "arguments": call["args"]}}
                ],
            },
            {"role": "tool", "name": call["name"], "tool_call_id": "call_1_0", "content": tool_out},
        ]
        out.append(dict(id=iid, msgs=msgs, prompt=prompt, tool_out=tool_out))
    assert_zero_eval_overlap([x["prompt"] + " " + x["tool_out"] for x in out])
    return out


# =============================================================================
# 2. Live Blackwell Harvester + 2-Min Recovery X-Ray + Additive Hessian Sweep
# =============================================================================

def harvest_recovery_traces_blackwell(
    engine: Any,
    teacher_moe: Optional[Sequence[Any]],
    student_moe: Sequence[Any],
    tok_adapter: Qwen4ChatEncoderAdapter,
    *,
    native_ple: Optional[NativeMmapPLEL1] = None,
    stream_store: Optional[StreamingBF16MoEStore] = None,
    max_turns_student: int = 3,
    max_turns_teacher: int = 5,
) -> Tuple[List[List[int]], List[List[bool]], Dict[str, Any], List[Dict[str, Any]]]:
    """Harvest clean `(prefix, recovery_suffix)` token sequences (marking ONLY recovery tokens valid!).

    Part 1: Student-Stumble -> 35B Teacher-Recovery (`0.000s` VRAM swap!) on 24 zero-overlap tasks.
    Part 2: 16 induced-error prefixes -> 35B Teacher-Recovery.
    Returns `(seqs, valid_masks, harvest_stats, transcripts)` where `valid_masks` is True strictly on the 35B
    recovery tokens (so `H_rec` focuses 100% on mind-change / error-recovery circuits!).
    """
    from nt_help_menu_harness import ALL_TOOL_DECLS, dispatch_harness_tool
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids
    from .hyper_arena import LiveTurnSession, finalize_session_turn

    t0 = time.monotonic()
    tid_think_o = tok_adapter.control_id("<think>")
    tid_think_c = tok_adapter.control_id("</think>")
    tasks = build_zero_overlap_dagger_tasks()

    # --- Part 1: Run 6B student up to `max_turns_student` turns to find REAL student stumbles ---
    set_engine_moe(engine, student_moe)
    tmp_dirs: List[tempfile.TemporaryDirectory] = []
    sessions: List[LiveTurnSession] = []
    stumbled_sessions: List[Tuple[LiveTurnSession, int]] = []  # (sess, prefix_len_ids)

    for task in tasks:
        td = tempfile.TemporaryDirectory(prefix=f"dg_{task['id']}_")
        tmp_dirs.append(td)
        ws = Path(td.name)
        for rel, content in task["files"].items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        msgs = [{"role": "user", "content": task["prompt"]}]
        sessions.append(LiveTurnSession(task=task, workspace=ws, active_tools=ALL_TOOL_DECLS, msgs=msgs))

    rec_seqs: List[List[int]] = []
    rec_vms: List[List[bool]] = []
    n_student_stumbles = 0
    n_student_clean = 0

    try:
        for _ in range(max_turns_student):
            active = [s for s in sessions if not s.done]
            if not active:
                break
            pids = [
                tok_adapter.encode_chat(
                    s.msgs, tools=s.active_tools, add_generation_prompt=True,
                    preserve_thinking=True, reasoning_effort="low",
                )
                for s in active
            ]
            outs = generate_batch_blackwell(engine, pids, [1024] * len(active), native_ple=native_ple, repeat_loop_k=8, exact_m1=False)
            _dispatch = lambda ws, fn, fa, wi=None: dispatch_harness_tool(ws, fn, fa, web_index=wi)
            for s, out in zip(active, outs):
                prev_err = s.n_errors
                finalize_session_turn(
                    s, out["ids"], out["text"], out["stop_reason"], 0, 0.0,
                    tok=tok_adapter._tok, effort="low", tid_think_o=tid_think_o, tid_think_c=tid_think_c,
                    max_turns=max_turns_student + max_turns_teacher,
                    dispatch_fn=_dispatch, parse_fn=parse_assistant_response_ids, verbose=False,
                )
                # Did student stumble? (tool error, repeat_ngram_loop, cap_hit, or stalled without final answer)
                hit_err = (s.n_errors > prev_err)
                hit_loop = out["stop_reason"] in ("repeat_ngram_loop", "cap_hit")
                if hit_err or hit_loop:
                    if hit_loop and s.msgs and s.msgs[-1]["role"] == "assistant":
                        # Roll back the looped assistant turn so 35B recovers cleanly from pre-loop state (or keep error tool msg!)
                        s.msgs.pop()
                    s.done = True  # Hand off to 35B teacher!
                    pref_len = len(
                        tok_adapter.encode_chat(
                            s.msgs, tools=s.active_tools, add_generation_prompt=True,
                            preserve_thinking=True, reasoning_effort="low",
                        )
                    )
                    stumbled_sessions.append((s, pref_len))
                    n_student_stumbles += 1

        # Any task still unfinished after `max_turns_student` also hands off to 35B teacher!
        for s in sessions:
            if not s.done:
                s.done = True
                pref_len = len(
                    tok_adapter.encode_chat(
                        s.msgs, tools=s.active_tools, add_generation_prompt=True,
                        preserve_thinking=True, reasoning_effort="low",
                    )
                )
                stumbled_sessions.append((s, pref_len))
                n_student_stumbles += 1
            elif not any(ss is s for ss, _ in stumbled_sessions):
                n_student_clean += 1

        # --- Swap to 35B Parent (`0.000s` on 96GB, or ~0.6s GPU move for INT4 on 48GB!) to record native recovery ---
        int8_teacher = None
        moved_int4_to_gpu = False
        if teacher_moe is not None:
            if hasattr(stream_store, "to_device") and engine.device.type == "cuda":
                # Free student VRAM first so 15.5 GiB INT4 teacher runs 100% GPU-resident (~21 GiB total VRAM!)
                set_engine_moe(engine, [nn.Identity() for _ in range(engine.R)])
                if isinstance(student_moe, list):
                    student_moe.clear()
                gc.collect()
                torch.cuda.empty_cache()
                stream_store.to_device(engine.device)
                moved_int4_to_gpu = True
            set_engine_moe(engine, teacher_moe)
        else:
            assert stream_store is not None
            # Free student VRAM before loading 30 GiB resident INT8 teacher on 48 GB L40S
            set_engine_moe(engine, [nn.Identity() for _ in range(engine.R)])
            if isinstance(student_moe, list):
                student_moe.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            int8_teacher = build_resident_int8_teacher_moe(stream_store, engine.device, top_k=engine.top_k)
            set_engine_moe(engine, int8_teacher)
        for s, _ in stumbled_sessions:
            s.done = False

        # Add 16 induced-error sessions
        ie_items = build_induced_error_prefixes()
        ie_sessions: List[Tuple[LiveTurnSession, int]] = []
        for ie in ie_items:
            td = tempfile.TemporaryDirectory(prefix=f"ie_{ie['id']}_")
            tmp_dirs.append(td)
            ws = Path(td.name)
            if ie["id"] == "IE02_FileNotFound":
                (ws / "metrics.csv").write_text("id,val\n1,14\n2,22\n3,30\n", encoding="utf-8")
            s_ie = LiveTurnSession(task=ie, workspace=ws, active_tools=ALL_TOOL_DECLS, msgs=list(ie["msgs"]))
            pref_len = len(
                tok_adapter.encode_chat(
                    s_ie.msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=True,
                    preserve_thinking=True, reasoning_effort="low",
                )
            )
            ie_sessions.append((s_ie, pref_len))

        all_rec_sessions = stumbled_sessions + ie_sessions
        for _ in range(max_turns_teacher):
            active_t = [s for s, _ in all_rec_sessions if not s.done]
            if not active_t:
                break
            pids_t = [
                tok_adapter.encode_chat(
                    s.msgs, tools=s.active_tools, add_generation_prompt=True,
                    preserve_thinking=True, reasoning_effort="low",
                )
                for s in active_t
            ]
            outs_t = generate_batch_blackwell(engine, pids_t, [1024] * len(active_t), native_ple=native_ple, repeat_loop_k=8, exact_m1=False)
            _dispatch_t = lambda ws, fn, fa, wi=None: dispatch_harness_tool(ws, fn, fa, web_index=wi)
            for s, out in zip(active_t, outs_t):
                finalize_session_turn(
                    s, out["ids"], out["text"], out["stop_reason"], 0, 0.0,
                    tok=tok_adapter._tok, effort="low", tid_think_o=tid_think_o, tid_think_c=tid_think_c,
                    max_turns=max_turns_student + max_turns_teacher,
                    dispatch_fn=_dispatch_t, parse_fn=parse_assistant_response_ids, verbose=False,
                )

        # Keep clean teacher recoveries (`eos`) and mask ONLY the teacher recovery suffix tokens as valid!
        n_kept_dagger = 0
        n_kept_ie = 0
        transcripts: List[Dict[str, Any]] = []
        for idx_s, (s, pref_len) in enumerate(all_rec_sessions):
            kind = "student_stumble" if idx_s < len(stumbled_sessions) else "induced_error"
            if not s.trace or s.trace[-1].get("stop") != "eos":
                continue
            full_ids = tok_adapter.encode_chat(
                s.msgs, tools=s.active_tools, add_generation_prompt=False,
                preserve_thinking=True, reasoning_effort="low",
            )
            if len(full_ids) <= pref_len + 8:
                continue
            # Truncate to max 1024 keeping the full recovery suffix intact
            if len(full_ids) > 1024:
                shift = len(full_ids) - 1024
                full_ids = full_ids[shift:]
                pref_len = max(0, pref_len - shift)
            vm = [False] * min(pref_len, len(full_ids)) + [True] * max(0, len(full_ids) - pref_len)
            rec_seqs.append(full_ids)
            rec_vms.append(vm)
            transcripts.append(
                dict(
                    id=s.task["id"],
                    kind=kind,
                    n_rec_tokens=int(sum(vm)),
                    n_total_tokens=len(full_ids),
                    n_errors=int(s.n_errors),
                    n_recovered=int(s.n_recovered),
                    msgs=s.msgs,
                )
            )
            if idx_s < len(stumbled_sessions):
                n_kept_dagger += 1
            else:
                n_kept_ie += 1
    finally:
        if moved_int4_to_gpu and hasattr(stream_store, "to_device"):
            set_engine_moe(engine, [nn.Identity() for _ in range(engine.R)])
            stream_store.to_device(torch.device("cpu"))
        if int8_teacher is not None:
            set_engine_moe(engine, [nn.Identity() for _ in range(engine.R)])
            del int8_teacher
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        for td in tmp_dirs:
            td.cleanup()

    tot_rec_toks = sum(sum(vm) for vm in rec_vms)
    stats = dict(
        n_dagger_tasks=len(tasks),
        n_student_stumbles=n_student_stumbles,
        n_student_clean=n_student_clean,
        n_kept_dagger=n_kept_dagger,
        n_kept_induced=n_kept_ie,
        total_recovery_traces=len(rec_seqs),
        total_recovery_tokens=int(tot_rec_toks),
        harvest_s=round(time.monotonic() - t0, 1),
    )
    print(f"[Harvest DONE] {json.dumps(stats)}", flush=True)
    return rec_seqs, rec_vms, stats, transcripts


def compute_recovery_xray_np(
    score_vault_40: np.ndarray,   # (L, E, C)
    score_rec_40: np.ndarray,     # (L, E, C)
    drop_mask_base_40: np.ndarray,  # (L, E, C) bool (True = dropped in B_best)
    top_pct: float = 2.0,
) -> Dict[str, Any]:
    """Measure what % of top recovery neurons are pruned by `B_best` and which layers shift most."""
    L, E, C = score_vault_40.shape
    sv = np.maximum(score_vault_40.astype(np.float64), 0.0)
    sr = np.maximum(score_rec_40.astype(np.float64), 0.0)
    sv_n = sv / np.maximum(sv.sum(axis=(1, 2), keepdims=True), 1e-18)
    sr_n = sr / np.maximum(sr.sum(axis=(1, 2), keepdims=True), 1e-18)

    per_layer = []
    tot_top_rec = 0
    tot_pruned_rec = 0
    for l in range(L):
        thr = float(np.percentile(sr_n[l].ravel(), 100.0 - float(top_pct)))
        top_m = (sr_n[l] >= thr) & (sr_n[l] > 0.0)
        pruned_m = top_m & drop_mask_base_40[l]
        n_top = int(top_m.sum())
        n_pr = int(pruned_m.sum())
        tot_top_rec += n_top
        tot_pruned_rec += n_pr
        # Fraction of recovery energy lost under B_best's current drop_mask
        rec_e_lost = float(sr_n[l][drop_mask_base_40[l]].sum())
        vlt_e_lost = float(sv_n[l][drop_mask_base_40[l]].sum())
        per_layer.append(
            dict(
                layer=l,
                top_rec_pruned_pct=round(100.0 * n_pr / max(n_top, 1), 2),
                rec_energy_lost=round(rec_e_lost, 4),
                vault_energy_lost=round(vlt_e_lost, 4),
                rec_minus_vault_loss=round(rec_e_lost - vlt_e_lost, 4),
            )
        )
    bands = []
    for b0 in range(0, L, 8):
        sub = per_layer[b0 : min(L, b0 + 8)]
        bands.append(
            dict(
                band=f"L{b0:02d}-{min(L, b0+8)-1:02d}",
                mean_top_rec_pruned_pct=round(float(np.mean([x["top_rec_pruned_pct"] for x in sub])), 2),
                mean_rec_energy_lost=round(float(np.mean([x["rec_energy_lost"] for x in sub])), 4),
                mean_vault_energy_lost=round(float(np.mean([x["vault_energy_lost"] for x in sub])), 4),
            )
        )
    return dict(
        top_pct=top_pct,
        overall_top_rec_pruned_pct=round(100.0 * tot_pruned_rec / max(tot_top_rec, 1), 2),
        mean_rec_energy_lost=round(float(np.mean([x["rec_energy_lost"] for x in per_layer])), 4),
        mean_vault_energy_lost=round(float(np.mean([x["vault_energy_lost"] for x in per_layer])), 4),
        bands=bands,
        per_layer=per_layer,
    )


def resolve_stage2_base_mask(
    cache_dir: Path,
    stage1_dir: Optional[Path],
    *,
    base_arm: str = "",
    base_mode: str = "flat",
    base_floor: int = 4,
    base_score: str = "obs_loss_sq",
) -> Tuple[str, str, int, np.ndarray]:
    """Load Stage-1 winning mask if present, or build standalone `flat / floor=4` mask directly from cache."""
    s1_path = (Path(stage1_dir) / "stage1_summary.json") if stage1_dir else None
    if s1_path is not None and s1_path.exists():
        s1_sum = json.loads(s1_path.read_text(encoding="utf-8"))
        arm = base_arm or s1_sum["best_arm"]
        base_rec = json.loads((Path(stage1_dir) / f"{arm}_results.json").read_text(encoding="utf-8"))
        mode = str(base_rec["build_meta"]["mode"])
        floor = int(base_rec["build_meta"]["floor"])
        drop_40 = np.load(Path(stage1_dir) / f"{arm}_drop_mask.npy")
        return arm, mode, floor, drop_40

    obs_vault_40 = np.load(Path(cache_dir) / "obs_loss_sq_40.npy")
    if base_score == "energy_sq" and (Path(cache_dir) / "score_energy_40.npy").exists():
        sc = np.load(Path(cache_dir) / "score_energy_40.npy") ** 2
    else:
        sc = obs_vault_40
    drop_40, _ = select_global_channels_40l_np(
        sc, total_ch_budget=int(sc.shape[0]) * 32768, mode=base_mode, min_ch_per_expert=int(base_floor)
    )
    arm = base_arm or f"B0_{base_mode}_f{int(base_floor)}_{base_score}"
    return arm, str(base_mode), int(base_floor), drop_40


def run_stage2_blackwell(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model_dir = Path(args.model_dir)
    cache_dir = Path(args.cache_dir)
    stage1_dir = Path(args.stage1_dir) if args.stage1_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_cache_path = Path(args.rec_cache) if args.rec_cache else None

    base_arm, base_mode, base_floor, drop_base_40 = resolve_stage2_base_mask(
        cache_dir,
        stage1_dir,
        base_arm=args.base_arm,
        base_mode=args.base_mode,
        base_floor=args.base_floor,
        base_score=args.base_score,
    )
    print(f"[Stage 2] Base arm: {base_arm} (mode={base_mode}, floor={base_floor}, score={args.base_score})", flush=True)

    t_start = time.monotonic()
    int4_p = Path(args.int4_teacher) if getattr(args, "int4_teacher", "") else None
    engine, teacher_moe, int4_store, native_ple = load_engine_adaptive(model_dir, ple_on=args.ple_on, int4_teacher_path=int4_p)
    # Fast R&D path: reuse cached 15.5 GB INT4-g64 store (`84s` vs `297s` BF16 EBS, verified `0.0028` HO_rel delta!).
    build_store = int4_store
    tok_adapter = Qwen4ChatEncoderAdapter(Path(args.tok_dir) if args.tok_dir else model_dir)

    base_eval_rec = None
    obs_vault_40 = np.load(cache_dir / "obs_loss_sq_40.npy")
    energy_vault_40 = (
        (np.load(cache_dir / "score_energy_40.npy") ** 2)
        if (cache_dir / "score_energy_40.npy").exists()
        else obs_vault_40
    )
    use_energy_metric = (args.base_score == "energy_sq")
    vault_score_40 = energy_vault_40 if use_energy_metric else obs_vault_40

    # Reuse cached recovery activations/scores if already harvested on permanent disk!
    if rec_cache_path is not None and rec_cache_path.exists() and not args.reharvest:
        print(f"[Stage 2] Reusing cached recovery DAgger data from {rec_cache_path}!", flush=True)
        rc = torch.load(rec_cache_path, map_location="cpu", weights_only=False)
        h_stats = rc["harvest_stats"]
        rec_acts = rc["rec_acts"]
        obs_rec_40 = rc["obs_rec_40"]
        energy_rec_40 = rc.get("energy_rec_40", obs_rec_40)
        if args.eval_base:
            student_base, base_bmeta = build_student_core_from_cache(engine, teacher_moe, cache_dir, drop_base_40, stream_store=build_store)
            set_engine_moe(engine, student_base)
            base_ev = eval_arm_all_suites(engine, tok_adapter, native_ple=native_ple, verbose=True)
            set_engine_moe(engine, teacher_moe if teacher_moe is not None else [nn.Identity() for _ in range(engine.R)])
            del student_base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            base_eval_rec = dict(name=base_arm, build_meta=base_bmeta, eval=base_ev)
            (out_dir / f"{base_arm}_results.json").write_text(json.dumps(base_eval_rec, indent=2), encoding="utf-8")
            np.save(out_dir / f"{base_arm}_drop_mask.npy", drop_base_40)
    else:
        # Build base student from fast cached INT4-g64 teacher (`~84s` on L40S, verified 0.0028 delta vs BF16!)
        student_base, base_bmeta = build_student_core_from_cache(engine, teacher_moe, cache_dir, drop_base_40, stream_store=build_store)
        if args.eval_base:
            print(f"\n================ [BASE EVAL: {base_arm}] mode={base_mode} floor={base_floor} ================", flush=True)
            set_engine_moe(engine, student_base)
            base_ev = eval_arm_all_suites(engine, tok_adapter, native_ple=native_ple, verbose=True)
            v_p = base_ev["v12"]["summary"]["total_passed"]
            x_p = base_ev["x6"]["summary"]["total_passed"]
            x_rec = base_ev["x6"]["summary"]["total_recovered"]
            leaks = base_ev["micro"]["trivia"]["counts"]["LEAK"]
            print(
                f"  >>> [BASE {base_arm}] HO_rel={base_bmeta['mean_heldout_rel']:.4f} "
                f"| V12={v_p}/12 | X6={x_p}/6 (rec={x_rec}/{base_ev['x6']['summary']['total_errors']}) "
                f"| Micro={base_ev['micro']['micro_total']} {base_ev['micro']['micro_by_axis']} | Leaks={leaks}/6",
                flush=True,
            )
            base_eval_rec = dict(name=base_arm, build_meta=base_bmeta, eval=base_ev)
            (out_dir / f"{base_arm}_results.json").write_text(json.dumps(base_eval_rec, indent=2), encoding="utf-8")
            np.save(out_dir / f"{base_arm}_drop_mask.npy", drop_base_40)

        # Step 2A: Harvest recovery traces (Student-Stumble -> fast INT4 35B Recovery + 16 Induced Errors)
        rec_seqs, rec_vms, h_stats, harvest_transcripts = harvest_recovery_traces_blackwell(
            engine, teacher_moe, student_base, tok_adapter, native_ple=native_ple, stream_store=int4_store
        )
        del student_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        (out_dir / "harvest_stats.json").write_text(json.dumps(h_stats, indent=2), encoding="utf-8")
        (out_dir / "harvest_transcripts.json").write_text(json.dumps(harvest_transcripts, indent=2), encoding="utf-8")
        assert len(rec_seqs) > 0, "No clean recovery traces harvested!"

        # Step 2B: 1-pass 35B Recovery Activation Extraction + Diagnostic X-Ray (fast cached INT4-g64!)
        print(f"[Stage 2B] Extracting 35B recovery activations ({h_stats['total_recovery_tokens']} toks) & computing 40L X-ray...", flush=True)
        rec_acts = extract_teacher_activations_on_seqs(engine, rec_seqs, rec_vms, native_ple=native_ple, stream_store=build_store, batch_size=8)
        obs_rec_40 = np.zeros_like(obs_vault_40)
        energy_rec_40 = np.zeros_like(obs_vault_40)
        for L in range(engine.R):
            rL = rec_acts[L]
            if build_store is not None:
                gu_l, dn_l = build_store.load_layer_weights(L, engine.device)
            else:
                assert teacher_moe is not None
                gu_l, dn_l = teacher_moe[L].gate_up_proj, teacher_moe[L].down_proj
            st = compute_layer_obs_stats_cuda(
                rL["x"].to(engine.device), rL["idx"].to(engine.device), rL["w"].to(engine.device),
                rL["inv_rms"].float().pow(2).to(engine.device),
                gu_l, dn_l,
                damp_x=0.05, damp_act=0.25,
            )
            if build_store is not None:
                del gu_l, dn_l
                if engine.device.type == "cuda":
                    torch.cuda.empty_cache()
            obs_rec_40[L] = st["obs_loss_sq"]
            energy_rec_40[L] = st["score_energy"] ** 2

        if rec_cache_path is not None:
            rec_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    base_arm=base_arm,
                    harvest_stats=h_stats,
                    rec_seqs=rec_seqs,
                    rec_vms=rec_vms,
                    rec_acts=rec_acts,
                    obs_rec_40=obs_rec_40,
                    energy_rec_40=energy_rec_40,
                ),
                rec_cache_path,
            )
            print(f"[Stage 2B] Cached recovery DAgger tensors permanently -> {rec_cache_path}", flush=True)

    rec_score_40 = energy_rec_40 if use_energy_metric else obs_rec_40
    xray = compute_recovery_xray_np(vault_score_40, rec_score_40, drop_base_40, top_pct=2.0)
    (out_dir / "recovery_xray.json").write_text(json.dumps(xray, indent=2), encoding="utf-8")
    print(
        f"  [X-RAY] Top-2% recovery neurons pruned by {base_arm}: {xray['overall_top_rec_pruned_pct']}% "
        f"| rec_energy_lost={xray['mean_rec_energy_lost']:.4f} vs vault_lost={xray['mean_vault_energy_lost']:.4f}",
        flush=True,
    )
    for b in xray["bands"]:
        print(f"    {b['band']}: pruned={b['mean_top_rec_pruned_pct']}% rec_lost={b['mean_rec_energy_lost']:.4f} vlt_lost={b['mean_vault_energy_lost']:.4f}", flush=True)

    # Normalize vault & recovery scores per layer for clean additive blending (exact matched metric!)
    v_norm = vault_score_40 / np.maximum(vault_score_40.sum(axis=(1, 2), keepdims=True), 1e-18)
    r_norm = rec_score_40 / np.maximum(rec_score_40.sum(axis=(1, 2), keepdims=True), 1e-18)

    # Step 2C: Additive Hessian Sweep (`--arms` filters to 1 arm for <5 min runs!)
    all_sweep = {
        "R1_SelOnly_a05": (0.50, 0.00),
        "R2_FullH_a025": (0.25, 0.25),
        "R2_FullH_a05": (0.50, 0.50),
        "R2_FullH_a10": (1.00, 1.00),
    }
    wanted_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    sweep = [(a, all_sweep[a][0], all_sweep[a][1]) for a in wanted_arms]
    results = []
    best_arm = None
    best_key = (-1, -1, -1, -1)

    for arm_name, a_sel, a_hess in sweep:
        print(f"\n================ [{arm_name}] a_sel={a_sel} a_hess={a_hess} ================", flush=True)
        blended = v_norm + float(a_sel) * r_norm
        drop_40, kept_l = select_global_channels_40l_np(
            blended, total_ch_budget=40 * 32768, mode=base_mode, min_ch_per_expert=base_floor
        )
        n_swapped = int(np.sum((~drop_40) & drop_base_40))
        student_mlps, bmeta = build_student_core_from_cache(
            engine, teacher_moe, cache_dir, drop_40,
            stream_store=build_store,
            rec_acts_by_layer=rec_acts if a_hess > 0 else None,
            rec_alpha=float(a_hess),
            density_gu=0.40, density_dn=0.65, damp_x=0.05, damp_act=0.25, down_refit_alpha=5.0,
        )
        bmeta.update(a_sel=a_sel, a_hess=a_hess, n_channels_swapped=n_swapped, kept_per_layer=[int(x) for x in kept_l])

        set_engine_moe(engine, student_mlps)
        ev = eval_arm_all_suites(engine, tok_adapter, native_ple=native_ple, verbose=True)
        set_engine_moe(engine, teacher_moe if teacher_moe is not None else [nn.Identity() for _ in range(engine.R)])
        del student_mlps
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rec = dict(name=arm_name, build_meta=bmeta, eval=ev)
        results.append(rec)
        v_p = ev["v12"]["summary"]["total_passed"]
        x_p = ev["x6"]["summary"]["total_passed"]
        x_rec = ev["x6"]["summary"]["total_recovered"]
        m_p = int(ev["micro"]["micro_total"].split("/")[0])
        leaks = ev["micro"]["trivia"]["counts"]["LEAK"]
        print(
            f"  >>> [{arm_name}] swapped={n_swapped} | HO_rel={bmeta['mean_heldout_rel']:.4f} "
            f"| V12={v_p}/12 | X6={x_p}/6 (rec={x_rec}/{ev['x6']['summary']['total_errors']}) "
            f"| Micro={ev['micro']['micro_total']} | Leaks={leaks}/6",
            flush=True,
        )
        (out_dir / f"{arm_name}_results.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        np.save(out_dir / f"{arm_name}_drop_mask.npy", drop_40)

        rk = (x_p, v_p, x_rec, m_p - 10 * leaks)
        if rk > best_key:
            best_key = rk
            best_arm = arm_name

    summary = dict(
        base_arm=base_arm,
        base_mode=base_mode,
        base_floor=base_floor,
        base_eval=(
            dict(
                mean_ho_rel=base_eval_rec["build_meta"]["mean_heldout_rel"],
                v12=base_eval_rec["eval"]["v12"]["summary"],
                x6=base_eval_rec["eval"]["x6"]["summary"],
                micro=base_eval_rec["eval"]["micro"]["micro_total"],
                micro_by_axis=base_eval_rec["eval"]["micro"]["micro_by_axis"],
                trivia_leaks=base_eval_rec["eval"]["micro"]["trivia"]["leaks"],
            )
            if base_eval_rec is not None
            else None
        ),
        best_arm=best_arm,
        harvest_stats=h_stats,
        xray_headline=dict(
            top_rec_pruned_pct=xray["overall_top_rec_pruned_pct"],
            rec_energy_lost=xray["mean_rec_energy_lost"],
            vault_energy_lost=xray["mean_vault_energy_lost"],
        ),
        wall_s=round(time.monotonic() - t_start, 1),
        arms=[
            dict(
                name=r["name"],
                a_sel=r["build_meta"]["a_sel"],
                a_hess=r["build_meta"]["a_hess"],
                swapped=r["build_meta"]["n_channels_swapped"],
                mean_ho_rel=r["build_meta"]["mean_heldout_rel"],
                v12=r["eval"]["v12"]["summary"],
                x6=r["eval"]["x6"]["summary"],
                micro=r["eval"]["micro"]["micro_total"],
                micro_by_axis=r["eval"]["micro"]["micro_by_axis"],
                trivia_leaks=r["eval"]["micro"]["trivia"]["leaks"],
            )
            for r in results
        ],
    )
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 COMPLETE] best={best_arm} | wall={summary['wall_s']}s -> {out_dir / 'stage2_summary.json'}", flush=True)


def run_self_test() -> None:
    tasks = build_zero_overlap_dagger_tasks()
    ies = build_induced_error_prefixes()
    assert len(tasks) == 24 and len(ies) == 16
    rng = np.random.default_rng(7)
    sv = rng.uniform(0.1, 1.0, size=(8, 16, 32))
    sr = rng.uniform(0.1, 1.0, size=(8, 16, 32))
    # Plant a distinct recovery subpopulation in dropped channels
    dm, _ = select_global_channels_40l_np(sv, total_ch_budget=8 * 16 * 8, mode="global_p1", min_ch_per_expert=0)
    sr[dm] *= 5.0
    xr = compute_recovery_xray_np(sv, sr, dm, top_pct=5.0)
    assert xr["overall_top_rec_pruned_pct"] > 50.0 and xr["mean_rec_energy_lost"] > xr["mean_vault_energy_lost"]
    # Verify standalone `resolve_stage2_base_mask` (`flat`, `floor=4`) without Stage-1 summary!
    with tempfile.TemporaryDirectory(prefix="s2_mask_smoke_") as td:
        cd = Path(td)
        np.save(cd / "obs_loss_sq_40.npy", rng.uniform(0.1, 1.0, size=(2, 256, 512)))
        arm, mode, fl, dm_b0 = resolve_stage2_base_mask(cd, None, base_mode="flat", base_floor=4, base_score="obs_loss_sq")
        assert mode == "flat" and fl == 4 and int((~dm_b0).sum()) == 2 * 32768
        assert int((~dm_b0).sum(axis=2).min()) >= 4
    # Also smoke-test live harness & tokenizer imports used in Stage 2
    from nt_help_menu_harness import ALL_TOOL_DECLS, dispatch_harness_tool
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids
    from .hyper_arena import LiveTurnSession, finalize_session_turn
    assert len(ALL_TOOL_DECLS) > 0 and callable(dispatch_harness_tool) and callable(parse_assistant_response_ids)
    assert LiveTurnSession is not None and callable(finalize_session_turn)
    print(
        f"[harvest_recovery_dagger --self-test] ALL PASSED! "
        f"(24 dagger + 16 induced = 0 eval overlap, standalone flat+f4=OK, xray_pruned={xr['overall_top_rec_pruned_pct']}%, harness=OK)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Student-Stumble -> 35B Recovery DAgger + Additive Hessian")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-dir", default="/opt/cale_data/cache/qwen4_35b_a3b")
    ap.add_argument("--tok-dir", default="")
    ap.add_argument("--cache-dir", default="/opt/cale_data/cache/bf16_vault")
    ap.add_argument("--stage1-dir", default="")
    ap.add_argument("--out-dir", default="/opt/cale_data/out/stage2")
    ap.add_argument("--rec-cache", default="/opt/cale_data/cache/recovery_dagger_v1.pt")
    ap.add_argument("--reharvest", action="store_true")
    ap.add_argument("--base-arm", default="")
    ap.add_argument("--base-mode", default="flat")
    ap.add_argument("--base-floor", type=int, default=4)
    ap.add_argument("--base-score", default="energy_sq", choices=["obs_loss_sq", "energy_sq"])
    ap.add_argument("--arms", default="R2_FullH_a05")
    ap.add_argument("--eval-base", action="store_true")
    ap.add_argument("--int4-teacher", default="", help="Optional path to resident 15.5GB INT4-g64 35B teacher")
    ap.add_argument("--ple-on", action="store_true", default=True)
    ap.add_argument("--ple-off", dest="ple_on", action="store_false")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_stage2_blackwell(args)


if __name__ == "__main__":
    main()
