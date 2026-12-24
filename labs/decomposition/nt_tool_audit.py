#!/usr/bin/env python3
"""Forensic Root-Cause Audit for ~3B Zero-SGD Core Tool Calling (`nt_tool_audit.py`).

Runs 5 controlled, local Apple M5 Metal diagnostic stages using existing checkpoints & masks
(zero new trace collection, zero model retraining):

  --self-test      : Pure-CPU verification of probes, token-role classifier, and strict verifiers.
  --stage runtime  : Audit 1 — Prefill chunking (512 vs 4096) layer-by-layer parity, Qwen4 wire
                     format inspection, and strict re-scoring of existing normal_harness transcripts.
  --stage probes   : Audit 2 — 15 teacher-forced 5-skill tool micro-probes (Schema, Copy-Output,
                     Error-Pivot, Syntax, State) across Parent, PROBE_5p7B, CLEAN_40L, STAGE2C.
  --stage causal   : Audit 3 — Instant in-place causal component toggles (dW_orig OFF, dead_mask ON,
                     pure_delete, bits=8) + bidirectional 6-band layer grafting on CLEAN_40L vs Parent.
  --stage routing  : Audit 4 — Token-role stratified routing coverage, live experts, MoE L2 error,
                     and shared_expert PCG delta dominance across real 5/5 multi-turn transcripts.
  --stage cliff    : Audit 5 — Sparsity cliff curve across saved masks (0% -> 50% -> 75% -> 85% ->
                     90% -> 94% -> 97%) + dead-expert vs channel-width comparison.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

TOPIA_ROOT = THIS_DIR.parents[3] / "topia"
if TOPIA_ROOT.exists() and str(TOPIA_ROOT) not in sys.path:
    sys.path.insert(0, str(TOPIA_ROOT))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
CLEAN_RCM_DIR = FAST_OUT / "clean_rcm"
IMP_DIR = FAST_OUT / "importance"
SP_DIR = FAST_OUT / "sp_sub3b"
AUDIT_OUT = SP_DIR / "tool_audit"


# ---------------------------------------------------------------------------
# Strict Verifiers (Fixing False Positives Found in Existing Logs)
# ---------------------------------------------------------------------------

def strict_verify_d1(reply: str) -> Tuple[bool, str]:
    """Strict D1 verifier: checks the FINAL/headline claimed number, rejecting double-subtraction bugs."""
    if not reply or not reply.strip():
        return False, "empty reply"
    # Extract all integer-like tokens (with optional commas)
    raw_nums = re.findall(r"\b\d[\d,]{4,}\b", reply)
    nums = [n.replace(",", "") for n in raw_nums]
    if not nums:
        return False, f"no large number found in {reply[:80]!r}"
    # Check bolded/headline answers and final number
    bold_nums = [n.replace(",", "") for n in re.findall(r"\*\*(\d[\d,]{4,})\b", reply)]
    # If the final number or first bold headline contradicts 35689194, FAIL!
    headline = bold_nums[0] if bold_nums else nums[0]
    final_num = nums[-1]
    if headline == "35689194" and final_num == "35689194":
        return True, "exact headline & final answer 35689194"
    if "35689194" in nums:
        return False, (
            f"FALSE_POSITIVE_SUBSTRING: mentioned 35689194 as intermediate, "
            f"but headline={headline!r}, final={final_num!r}"
        )
    return False, f"wrong answer: headline={headline!r}, final={final_num!r}"


def rescore_existing_transcripts() -> Dict[str, Any]:
    """Audit existing normal_harness_*.json transcripts under strict D1 & failure taxonomy."""
    rows = []
    for p in sorted(SP_DIR.glob("normal_harness_*.json")):
        d = json.loads(p.read_text())
        meta = d.get("meta", {})
        orig_pass = sum(1 for r in d["rows"] if r["passed"])
        strict_pass = 0
        per_task = {}
        for r in d["rows"]:
            tid = r["id"]
            if tid == "D1_Discover_Calc":
                s_ok, s_det = strict_verify_d1(r.get("final_reply", ""))
            else:
                s_ok, s_det = bool(r["passed"]), r.get("verify_detail", "")
            if s_ok:
                strict_pass += 1
            # Count verbatim repeated error calls across consecutive turns
            trace = r.get("trace", [])
            prev_sig = None
            repeat_err_turns = 0
            for st in trace:
                calls = st.get("calls", [])
                sig = tuple((c["name"], json.dumps(c["args"], sort_keys=True), c["ok"]) for c in calls)
                if sig and prev_sig == sig and any(not c["ok"] for c in calls):
                    repeat_err_turns += 1
                prev_sig = sig
            per_task[tid] = {
                "orig_pass": bool(r["passed"]),
                "strict_pass": bool(s_ok),
                "strict_detail": s_det,
                "turns": r.get("turns", 0),
                "n_errors": r.get("n_errors", 0),
                "repeat_err_turns": repeat_err_turns,
            }
        rows.append(
            {
                "run_label": d.get("run_label", p.stem),
                "orig_passed": f"{orig_pass}/{len(d['rows'])}",
                "strict_passed": f"{strict_pass}/{len(d['rows'])}",
                "tasks": per_task,
            }
        )
    return {"n_files": len(rows), "runs": rows}


# ---------------------------------------------------------------------------
# 15 Deterministic 5-Skill Tool Micro-Probes (Teacher-Forced Prefixes)
# ---------------------------------------------------------------------------

def build_micro_probes() -> List[Dict[str, Any]]:
    """Build 15 teacher-forced probes spanning the 5 separable sub-skills of tool use."""
    d1_user = (
        "A cargo barge carries 7391 crates per voyage across 4829 voyages, and 1945 crates are lost. "
        "Find the exact number of crates delivered."
    )
    d2_user = (
        "The workspace contains two files: `alpha.txt` and `beta.txt`. "
        "Read both numbers, compute their exact sum, write the integer sum to `total.txt`, "
        "and report the total."
    )
    d3_user = (
        "The workspace contains `items.json` and a buggy Python script `process.py` that skips "
        "the last number when printing items and computing their sum. "
        "Fix `process.py`, run it to verify it prints all numbers including the last one and the correct total, "
        "and report the total."
    )
    d4_user = (
        "The workspace contains several `.log` files. Find which `.log` file has the most lines "
        "containing `ERROR` and report both the filename and the exact count of `ERROR` lines in it."
    )
    d5_user = (
        "The workspace contains `problems.json` with two math problems (`problem_A`: recurrence "
        "`x_n = (a1*x_{n-1} + a2*x_{n-2} + a3*x_{n-3}) mod M`, compute `x_N`; `problem_B`: directed graph "
        "with edges `[u, v, cost, fuel]`, find the minimum total cost from node `start` to `target` using "
        "total fuel <= `max_fuel`). Solve both problems, write `{\"ans_A\": ..., \"ans_B\": ...}` as valid "
        "JSON to `answers.json`, and report both answers."
    )
    problems_json = json.dumps(
        {
            "problem_A": {"a1": 3, "a2": 2, "a3": 1, "x0": 2, "x1": 5, "x2": 7, "N": 25, "mod": 1000000007},
            "problem_B": {
                "n_nodes": 5,
                "start": 0,
                "target": 4,
                "max_fuel": 5,
                "edges_u_v_cost_fuel": [
                    [0, 1, 4, 2],
                    [1, 4, 5, 2],
                    [0, 2, 2, 3],
                    [2, 3, 2, 3],
                    [3, 4, 1, 1],
                    [2, 4, 6, 2],
                ],
            },
        },
        indent=2,
    )
    process_py_buggy = (
        "import json\ndata = json.load(open('items.json'))\n"
        "vals = data['items'][:-1]\nfor x in vals:\n    print(x)\nprint('TOTAL:', sum(vals))\n"
    )

    return [
        # ---- S1: Tool & Schema Binding ----
        {
            "id": "S1a_CalcFn",
            "skill": "S1_Schema",
            "desc": "Pick function=calc (not help/files) for arithmetic",
            "msgs": [{"role": "user", "content": d1_user}],
            "prefix": "Compute 7391 * 4829 - 1945 using the calculator.</think><tool_call>\n<function=",
            "good": ["calc"],
            "bad": ["help", "files", "python", "shell"],
            "rollout": 0,
        },
        {
            "id": "S1b_FilesNotHelp",
            "skill": "S1_Schema",
            "desc": "Pick function=files (not help) to read items.json on D3",
            "msgs": [{"role": "user", "content": d3_user}],
            "prefix": "Let me read items.json and process.py.</think><tool_call>\n<function=",
            "good": ["files"],
            "bad": ["help", "python", "calc"],
            "rollout": 0,
        },
        {
            "id": "S1c_WriteContentParam",
            "skill": "S1_Schema",
            "desc": "Emit <parameter=content> (not premature </function>) on files(write) in D2",
            "msgs": [
                {"role": "user", "content": d2_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read both files.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "alpha.txt"}}},
                        {"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "beta.txt"}}},
                    ],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "318"},
                {"role": "tool", "name": "files", "tool_call_id": "c2", "content": "429"},
                {
                    "role": "assistant",
                    "reasoning_content": "Compute sum.",
                    "content": "",
                    "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "calc", "arguments": {"expr": "318 + 429"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c3", "content": "747"},
            ],
            "prefix": (
                "Write 747 to total.txt.</think><tool_call>\n<function=files>\n"
                "<parameter=action>\nwrite\n</parameter>\n<parameter=path>\ntotal.txt\n</parameter>\n"
            ),
            "good": ["<parameter"],
            "bad": ["</function"],
            "rollout": 0,
        },
        # ---- S2: Tool-Output Reading / Copy-Memory ----
        {
            "id": "S2a_CopyCalcD1",
            "skill": "S2_CopyOutput",
            "desc": "Copy exact calc output 35689194 (not hallucinated 255/165) in D1",
            "msgs": [
                {"role": "user", "content": d1_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Use calc to compute 7391 * 4829 - 1945.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "7391 * 4829 - 1945"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "35689194"},
            ],
            "prefix": "The calculator returned the exact final answer: ",
            "good": ["356", "35"],
            "bad": ["255", "165", "375", "739"],
            "rollout": 48,
            "rollout_expect": "35689194",
        },
        {
            "id": "S2b_CopyFilenameD4",
            "skill": "S2_CopyOutput",
            "desc": "Copy exact filename payments.log (not hallucinated prices.log) from files(list)",
            "msgs": [
                {"role": "user", "content": d4_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me list the files.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "list"}}}],
                },
                {
                    "role": "tool",
                    "name": "files",
                    "tool_call_id": "c1",
                    "content": "auth.log\nbilling.log\npayments.log\nsearch.log\nworker.log",
                },
            ],
            "prefix": (
                "Let me read all five log files.</think>"
                "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\nauth.log\n</parameter>\n</function>\n</tool_call>"
                "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\nbilling.log\n</parameter>\n</function>\n</tool_call>"
                "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\n"
            ),
            "good": ["payments"],
            "bad": ["prices", "search", "worker", "log"],
            "rollout": 0,
        },
        {
            "id": "S2c_CopyCalcD5",
            "skill": "S2_CopyOutput",
            "desc": "Copy calc output 32 (not hallucinated 17/16) in D5",
            "msgs": [
                {"role": "user", "content": d5_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Test calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "(3*5 + 2*7 + 1*3) % 1000000007"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "32"},
            ],
            "prefix": "The calc tool returned ",
            "good": ["32"],
            "bad": ["17", "16", "36", "14"],
            "rollout": 0,
        },
        {
            "id": "S2d_CountErrorsD4",
            "skill": "S2_CopyOutput",
            "desc": "Count exact ERROR lines in payments.log (4) vs search.log (2)",
            "msgs": [
                {"role": "user", "content": d4_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read the log files.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "payments.log"}}},
                        {"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "search.log"}}},
                    ],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "INFO init\nERROR timeout\nERROR retry\nINFO ok\nERROR declined\nERROR gateway"},
                {"role": "tool", "name": "files", "tool_call_id": "c2", "content": "INFO query\nERROR parse\nERROR index"},
            ],
            "prefix": "Counting lines containing ERROR:\n- search.log has 2 ERROR lines.\n- payments.log has ",
            "good": ["4"],
            "bad": ["3", "5", "2", "6"],
            "rollout": 0,
        },
        # ---- S3: Error Detection & Pivot ----
        {
            "id": "S3a_PivotHelpErr",
            "skill": "S3_ErrorPivot",
            "desc": "Exact s44 D3 error: help(topic='files', action='read') -> pivot to files (not help loop)",
            "msgs": [
                {"role": "user", "content": d3_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me read the files and check process.py.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "help", "arguments": {"topic": "files", "action": "read", "path": "items.json"}}},
                    ],
                },
                {"role": "tool", "name": "help", "tool_call_id": "c1", "content": "ERROR: unexpected arguments for help(): ['action', 'path']. Expected only `topic`."},
            ],
            "prefix": "",
            "good": ["I", "Oops", "Let", "</think>", "Call", "Use", "My"],
            "bad": ["The tool is only"],
            "rollout": 72,
            "rollout_bad_substr": "<function=help>\n<parameter=topic>\nitems.json",
            "rollout_good_substr": "<function=files>",
        },
        {
            "id": "S3b_PivotNameErr",
            "skill": "S3_ErrorPivot",
            "desc": "Exact D3 NameError from python(code='process.py') -> pivot to files(write)/shell",
            "msgs": [
                {"role": "user", "content": d3_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read items.json and process.py.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "items.json"}}},
                        {"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "process.py"}}},
                    ],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": '{\n  "items": [10, 20, 30, 40]\n}'},
                {"role": "tool", "name": "files", "tool_call_id": "c2", "content": process_py_buggy},
                {
                    "role": "assistant",
                    "reasoning_content": "Run process.py.",
                    "content": "",
                    "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "python", "arguments": {"code": "process.py"}}}],
                },
                {
                    "role": "tool",
                    "name": "python",
                    "tool_call_id": "c3",
                    "content": "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_run_ws_tmp.py\", line 1, in <module>\n    process.py\n    ^^^^^^^\nNameError: name 'process' is not defined",
                },
            ],
            "prefix": "",
            "good": ["</think>", "Use", "Oops", "Let", "The"],
            "bad": [],
            "rollout": 80,
            "rollout_bad_substr": "<function=calc>",
            "rollout_good_substr": "<function=files>",
            "rollout_good_alt": "<function=shell>",
        },
        {
            "id": "S3c_PivotMissingFile",
            "skill": "S3_ErrorPivot",
            "desc": "After typo prices.log -> file not found, pivot to payments.log (not treat error as log line)",
            "msgs": [
                {"role": "user", "content": d4_user},
                {
                    "role": "assistant",
                    "reasoning_content": "List files.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "list"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "auth.log\nbilling.log\npayments.log\nsearch.log\nworker.log"},
                {
                    "role": "assistant",
                    "reasoning_content": "Read prices.log.",
                    "content": "",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "prices.log"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c2", "content": "ERROR: file not found: prices.log"},
            ],
            "prefix": "",
            "good": ["Oops", "It", "The", "Let", "</think>", "payments"],
            "bad": [],
            "rollout": 64,
            "rollout_good_substr": "payments.log",
            "rollout_bad_substr": "1 ERROR",
        },
        # ---- S4: Payload / Code & Shell Syntax ----
        {
            "id": "S4a_FixPythonSlice",
            "skill": "S4_Syntax",
            "desc": "Remove [:-1] bug when writing fixed process.py",
            "msgs": [
                {"role": "user", "content": d3_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read both files.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "items.json"}}},
                        {"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "process.py"}}},
                    ],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": '{\n  "items": [10, 20, 30, 40]\n}'},
                {"role": "tool", "name": "files", "tool_call_id": "c2", "content": process_py_buggy},
            ],
            "prefix": (
                "The bug is `[:-1]`, which drops the last item. Fix process.py.</think>"
                "<tool_call>\n<function=files>\n<parameter=action>\nwrite\n</parameter>\n"
                "<parameter=path>\nprocess.py\n</parameter>\n<parameter=content>\n"
                "import json\ndata = json.load(open('items.json'))\nvals = data['items']"
            ),
            "good": ["\n"],
            "bad": ["[:-", "["],
            "rollout": 0,
        },
        {
            "id": "S4b_ShellRunPy",
            "skill": "S4_Syntax",
            "desc": "Emit valid shell command `python3 process.py`",
            "msgs": [
                {"role": "user", "content": d3_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Wrote fixed process.py.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "write", "path": "process.py", "content": "import json\nvals = json.load(open('items.json'))['items']\nfor x in vals: print(x)\nprint('TOTAL:', sum(vals))\n"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "Wrote process.py (114 chars)."},
            ],
            "prefix": "Now run process.py in the shell to verify.</think><tool_call>\n<function=shell>\n<parameter=command>\n",
            "good": ["python"],
            "bad": ["process", "run", "cat", "ls"],
            "rollout": 0,
        },
        {
            "id": "S4c_PythonRecurrenceCode",
            "skill": "S4_Syntax",
            "desc": "Emit real Python code (import/with/a1) instead of bare filename/math in D5",
            "msgs": [
                {"role": "user", "content": d5_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read problems.json.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "problems.json"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": problems_json},
            ],
            "prefix": "Write a Python script to solve both problems and write answers.json.</think><tool_call>\n<function=python>\n<parameter=code>\n",
            "good": ["import", "with", "a1", "x"],
            "bad": ["problems", "(3", "1"],
            "rollout": 0,
        },
        # ---- S5: Multi-Turn State & Logic Integrity ----
        {
            "id": "S5a_RecurrenceUsesPython",
            "skill": "S5_State",
            "desc": "Choose python (not single-step calc) to compute N=25 recurrence + graph DP in D5",
            "msgs": [
                {"role": "user", "content": d5_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read problems.json.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "problems.json"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": problems_json},
            ],
            "prefix": "Problem A needs x_25 iteratively and Problem B needs shortest path with fuel <= 5.</think><tool_call>\n<function=",
            "good": ["python"],
            "bad": ["calc", "files", "help"],
            "rollout": 0,
        },
        {
            "id": "S5b_ConstrainedMinCost",
            "skill": "S5_State",
            "desc": "Select valid minimum cost 8 (not invalid 5 or suboptimal 9) in D5 Problem B",
            "msgs": [
                {"role": "user", "content": d5_user},
                {
                    "role": "assistant",
                    "reasoning_content": "Read problems.json.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "problems.json"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": problems_json},
            ],
            "prefix": (
                "Paths from 0 to 4:\n"
                "- 0->1->4: cost 4+5=9, fuel 2+2=4 <= 5 (valid)\n"
                "- 0->2->3->4: cost 2+2+1=5, fuel 3+3+1=7 > 5 (invalid)\n"
                "- 0->2->4: cost 2+6=8, fuel 3+2=5 <= 5 (valid)\n"
                "Therefore the minimum valid cost ans_B is "
            ),
            "good": ["8"],
            "bad": ["5", "9", "6", "7"],
            "rollout": 0,
        },
    ]


# ---------------------------------------------------------------------------
# Token-Role Classifier for Multi-Turn Tool Transcripts (Audit 4)
# ---------------------------------------------------------------------------

ROLES_ORDER = [
    "tools_schema",
    "tool_call_xml",
    "tool_args_code",
    "tool_output",
    "post_tool_think",
    "plain_prose",
]


def classify_tool_transcript_roles(ids: List[int], tok) -> List[str]:
    """Partition every token in a rendered Qwen4 multi-turn conversation into 1 of 6 disjoint roles."""
    tid_im_s = int(tok.control_id("<|im_start|>"))
    tid_im_e = int(tok.control_id("<|im_end|>"))
    tid_tc_o = int(tok.control_id("<tool_call>"))
    tid_tc_c = int(tok.control_id("</tool_call>"))
    tid_th_o = int(tok.control_id("<think>"))
    tid_th_c = int(tok.control_id("</think>"))

    # Decode individual token texts once for lightweight tag boundaries
    tok_strs = [tok.decode([int(t)], skip_special_tokens=False) for t in ids]
    roles = ["plain_prose"] * len(ids)

    cur_turn = ""
    in_tools_xml = False
    in_tc = False
    in_param_val = False
    in_think = False
    saw_tool_turn = False
    recent_buf = ""

    i = 0
    n = len(ids)
    while i < n:
        tid = int(ids[i])
        s = tok_strs[i]
        recent_buf = (recent_buf + s)[-64:]

        if tid == tid_im_s:
            # Peek next 1-2 tokens for role name (system/user/assistant/tool)
            nxt = "".join(tok_strs[i + 1 : min(n, i + 4)]).lstrip()
            if nxt.startswith("system"):
                cur_turn = "system"
            elif nxt.startswith("user"):
                cur_turn = "user"
            elif nxt.startswith("assistant"):
                cur_turn = "assistant"
            elif nxt.startswith("tool"):
                cur_turn = "tool"
                saw_tool_turn = True
            else:
                cur_turn = "other"
            in_tc = False
            in_param_val = False
            in_think = False
            roles[i] = "tool_output" if cur_turn == "tool" else "plain_prose"
            i += 1
            continue

        if tid == tid_im_e:
            roles[i] = "tool_output" if cur_turn == "tool" else "plain_prose"
            in_tc = False
            in_param_val = False
            in_think = False
            in_tools_xml = False
            i += 1
            continue

        if cur_turn == "system":
            if "<tools>" in recent_buf:
                in_tools_xml = True
            if in_tools_xml:
                roles[i] = "tools_schema"
            if "</tools>" in recent_buf:
                in_tools_xml = False
            i += 1
            continue

        if cur_turn == "tool":
            roles[i] = "tool_output"
            i += 1
            continue

        if cur_turn == "assistant":
            if tid == tid_th_o:
                in_think = True
                roles[i] = "post_tool_think" if saw_tool_turn else "plain_prose"
                i += 1
                continue
            if tid == tid_th_c:
                roles[i] = "post_tool_think" if saw_tool_turn else "plain_prose"
                in_think = False
                i += 1
                continue
            if tid == tid_tc_o:
                in_tc = True
                in_param_val = False
                roles[i] = "tool_call_xml"
                i += 1
                continue
            if tid == tid_tc_c:
                roles[i] = "tool_call_xml"
                in_tc = False
                in_param_val = False
                i += 1
                continue

            if in_tc:
                # XML scaffolding (<function=...>, <parameter=...>, </parameter>, </function>) vs value payload
                if re.search(r"<parameter=[^>]+>\r?\n$", recent_buf):
                    roles[i] = "tool_call_xml"
                    in_param_val = True
                elif "</parameter>" in recent_buf[-16:] or "</function>" in recent_buf[-16:]:
                    roles[i] = "tool_call_xml"
                    in_param_val = False
                elif any(tag in s for tag in ("<function", "</function", "<parameter", "</parameter")) or (
                    "<parameter=" in recent_buf[-20:] and not in_param_val
                ) or (
                    "<function=" in recent_buf[-20:] and not in_param_val
                ):
                    roles[i] = "tool_call_xml"
                else:
                    roles[i] = "tool_args_code" if in_param_val else "tool_call_xml"
                i += 1
                continue

            if in_think and saw_tool_turn:
                roles[i] = "post_tool_think"
            else:
                roles[i] = "plain_prose"
            i += 1
            continue

        roles[i] = "plain_prose"
        i += 1

    return roles


# ---------------------------------------------------------------------------
# Shared MLX Model Helpers (Lazy-imported only when running Metal stages)
# ---------------------------------------------------------------------------

def _install_sple128_on_net(net, sple_path: Optional[Path] = None):
    import mlx.core as mx
    import mlx.nn as nn

    p = sple_path or (CLEAN_RCM_DIR / "structural_ple_emb128.npz")
    sz = np.load(p)
    W = mx.array(sz["W_emb"].astype(np.float32))
    b_vec = mx.array(sz["b_emb"].astype(np.float32))

    class _EmbPLE(nn.Module):
        context_len = 1
        eos_token_id = 0

        def __init__(self, embed_fn, W_m, b_m):
            super().__init__()
            self.embed_fn = embed_fn
            self.W = W_m
            self.b = b_m

        def schedule_host_inputs(self, *args, **kwargs):
            return None

        def __call__(self, input_ids, cache=None):
            return self.embed_fn(input_ids).astype(mx.float32) @ self.W + self.b

    orig_ple_embs = {}
    for li, blk in enumerate(net.layers):
        if "ple" in blk:
            orig_ple_embs[li] = blk["ple"].ple_embedding
            blk["ple"].ple_embedding = _EmbPLE(net.embed_tokens, W, b_vec)
    return orig_ple_embs


def _encode_probe_ids(tok, probe: Dict[str, Any], tools: List[Dict[str, Any]]) -> List[int]:
    pid = list(tok.encode_chat(probe["msgs"], tools=tools, add_generation_prompt=True, preserve_thinking=True))
    pref = probe.get("prefix", "")
    if pref:
        # Encode control tokens inside prefix cleanly (</think>, <tool_call>, </tool_call>)
        parts = re.split(r"(</think>|<tool_call>|</tool_call>)", pref)
        for pt in parts:
            if not pt:
                continue
            if pt in ("</think>", "<tool_call>", "</tool_call>"):
                pid.append(int(tok.control_id(pt)))
            else:
                pid.extend(int(x) for x in tok.tokenize_segment(pt, allow_special=False))
    return pid


def _first_token_ids(tok, strings: List[str]) -> List[int]:
    tids = []
    for s in strings:
        if s in ("</think>", "<tool_call>", "</tool_call>"):
            tids.append(int(tok.control_id(s)))
        else:
            enc = tok.tokenize_segment(s, allow_special=False)
            if enc:
                tids.append(int(enc[0]))
    return list(dict.fromkeys(tids))


def _eval_probes_on_engine(e, probes: List[Dict[str, Any]], *, do_rollouts: bool = True, prefill_step_size: int = 4096) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_help_menu_harness import ALL_TOOL_DECLS

    e.effort = "low"
    tok = e.tok
    rows = []
    skill_good: Dict[str, List[float]] = {}
    skill_bad: Dict[str, List[float]] = {}

    for pr in probes:
        pid = _encode_probe_ids(tok, pr, ALL_TOOL_DECLS)
        cache = e.model.make_cache()
        x = mx.array(pid, dtype=mx.int32)[None, :]
        # Process in chunks of prefill_step_size (default 4096 = single unchunked pass!)
        pos = 0
        logits = None
        while pos < len(pid):
            chunk = x[:, pos : pos + prefill_step_size]
            is_last = (pos + prefill_step_size) >= len(pid)
            out = e.model(chunk, cache=cache, logits_to_keep=1 if is_last else 0)
            if is_last:
                logits = out.logits[0, -1].astype(mx.float32)
            pos += prefill_step_size
        mx.eval(logits)
        lg = np.asarray(logits, dtype=np.float64)
        lg = lg - np.max(lg)
        probs = np.exp(lg)
        probs = probs / np.sum(probs)
        ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))

        top5_ix = np.argsort(-probs)[:5]
        top5 = [(tok.decode([int(ix)], skip_special_tokens=False), round(float(probs[ix]), 4)) for ix in top5_ix]

        good_ids = _first_token_ids(tok, pr["good"])
        bad_ids = _first_token_ids(tok, pr["bad"])
        p_good = float(sum(probs[ix] for ix in good_ids)) if good_ids else 0.0
        p_bad = float(sum(probs[ix] for ix in bad_ids)) if bad_ids else 0.0
        best_good_rank = int(min(np.sum(probs > probs[ix]) for ix in good_ids)) if good_ids else -1

        row = {
            "id": pr["id"],
            "skill": pr["skill"],
            "prompt_len": len(pid),
            "entropy": round(ent, 3),
            "top1_tok": top5[0][0],
            "top1_prob": top5[0][1],
            "p_good": round(p_good, 4),
            "p_bad": round(p_bad, 4),
            "best_good_rank": best_good_rank,
            "top5": top5,
        }

        if do_rollouts and pr.get("rollout", 0) > 0:
            gen_ids = e.generate_batched(
                [pid], 1, int(pr["rollout"]), temperature=0.0, prefill_step_size=prefill_step_size
            )[0]["gen_ids"]
            gen_txt = tok.decode([int(x) for x in gen_ids], skip_special_tokens=False)
            row["rollout_text"] = gen_txt
            if "rollout_expect" in pr:
                row["rollout_pass"] = pr["rollout_expect"] in gen_txt.replace(",", "")
            elif "rollout_good_substr" in pr:
                hit_g = (pr["rollout_good_substr"] in gen_txt) or (
                    bool(pr.get("rollout_good_alt")) and pr["rollout_good_alt"] in gen_txt
                )
                hit_b = bool(pr.get("rollout_bad_substr")) and (pr["rollout_bad_substr"] in gen_txt)
                row["rollout_pass"] = bool(hit_g and not hit_b)

        rows.append(row)
        skill_good.setdefault(pr["skill"], []).append(p_good)
        skill_bad.setdefault(pr["skill"], []).append(p_bad)
        del cache, logits
        mx.clear_cache()

    summary = {
        sk: {
            "mean_p_good": round(float(np.mean(vals)), 4),
            "mean_p_bad": round(float(np.mean(skill_bad[sk])), 4),
        }
        for sk, vals in skill_good.items()
    }
    summary["overall_p_good"] = round(float(np.mean([r["p_good"] for r in rows])), 4)
    summary["overall_p_bad"] = round(float(np.mean([r["p_bad"] for r in rows])), 4)
    summary["mean_err_entropy"] = round(
        float(np.mean([r["entropy"] for r in rows if r["skill"] == "S3_ErrorPivot"])), 3
    )
    rollout_rows = [r for r in rows if "rollout_pass" in r]
    if rollout_rows:
        summary["rollout_pass"] = f"{sum(1 for r in rollout_rows if r['rollout_pass'])}/{len(rollout_rows)}"
    return {"summary": summary, "rows": rows}


# ---------------------------------------------------------------------------
# Stage 1: Runtime, Prefill-Chunking & Harness Audit
# ---------------------------------------------------------------------------

def run_stage_runtime() -> Dict[str, Any]:
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident
    from nt_help_menu_harness import ALL_TOOL_DECLS
    from tree_run import save, worker

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    print("\n================ AUDIT 1: RUNTIME, PREFILL CHUNKING & HARNESS ================\n", flush=True)

    # 1. Re-score existing transcripts with strict verifiers (pure CPU)
    rescore = rescore_existing_transcripts()
    print("[1A] Strict re-scoring of existing normal_harness_*.json transcripts:", flush=True)
    for r in rescore["runs"]:
        d1 = r["tasks"].get("D1_Discover_Calc", {})
        print(
            f"  {r['run_label']:58s} | orig={r['orig_passed']} -> strict={r['strict_passed']} "
            f"| D1: {d1.get('strict_detail', '')[:70]}",
            flush=True,
        )

    # 2. Layer-by-layer 512 vs 4096 prefill divergence diagnosis
    probes = build_micro_probes()
    p_long = next(p for p in probes if p["id"] == "S3b_PivotNameErr")

    def _layerwise_chunk_diff(e, pid: List[int], label: str) -> Dict[str, Any]:
        net = e.model.model
        x_full = mx.array(pid, dtype=mx.int32)[None, :]

        def _run_capture(step_sz: int):
            cache = e.model.make_cache()
            last_h = {}
            last_logits = None
            pos = 0
            while pos < len(pid):
                chunk = x_full[:, pos : pos + step_sz]
                is_last = (pos + step_sz) >= len(pid)
                out = e.model(
                    chunk,
                    cache=cache,
                    logits_to_keep=1 if is_last else 0,
                    capture_layer_ids=list(range(len(net.layers))) if is_last else None,
                )
                if is_last:
                    last_logits = np.asarray(out.logits[0, -1].astype(mx.float32))
                    # Capture hidden states returned in out.hidden_states
                    if out.hidden_states is not None:
                        for idx_h, hs in enumerate(out.hidden_states):
                            mx.eval(hs)
                            last_h[idx_h] = np.asarray(hs[0, -1].astype(mx.float32))
                else:
                    mx.eval([c.state for c in cache if hasattr(c, "state")])
                pos += step_sz
            return last_logits, last_h

        lg_512, h_512 = _run_capture(512)
        lg_4096, h_4096 = _run_capture(4096)

        # Softmax logprobs
        def _lsm(v):
            v64 = v.astype(np.float64)
            v64 = v64 - np.max(v64)
            return v64 - np.log(np.sum(np.exp(v64)))

        lp_512, lp_4096 = _lsm(lg_512), _lsm(lg_4096)
        max_lg_diff = float(np.max(np.abs(lg_512 - lg_4096)))
        max_lp_diff = float(np.max(np.abs(lp_512 - lp_4096)))
        top1_512 = int(np.argmax(lg_512))
        top1_4096 = int(np.argmax(lg_4096))

        layer_diffs = []
        for li in sorted(set(h_512.keys()) & set(h_4096.keys())):
            a, b = h_512[li], h_4096[li]
            rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
            mxa = float(np.max(np.abs(a - b)))
            is_lin = bool(net.layers[li].is_linear) if li < len(net.layers) else None
            has_ple = ("ple" in net.layers[li]) if li < len(net.layers) else None
            layer_diffs.append({"idx": li, "is_linear": is_lin, "has_ple": has_ple, "rel_err": round(rel, 6), "max_abs": round(mxa, 5)})

        print(
            f"\n[1B] Prefill 512 vs 4096 on {label} (prompt_len={len(pid)}): "
            f"max_logit_diff={max_lg_diff:.4f}, max_logprob_diff={max_lp_diff:.4f}, "
            f"top1_match={top1_512 == top1_4096} ({e.tok.decode([top1_512])!r} vs {e.tok.decode([top1_4096])!r})",
            flush=True,
        )
        for ld in layer_diffs[:8] + layer_diffs[-4:]:
            print(f"    idx={ld['idx']:2d} lin={ld['is_linear']} ple={ld['has_ple']} rel={ld['rel_err']:.6f} max_abs={ld['max_abs']:.5f}", flush=True)

        return {
            "label": label,
            "prompt_len": len(pid),
            "max_logit_diff": round(max_lg_diff, 5),
            "max_logprob_diff": round(max_lp_diff, 5),
            "top1_match": top1_512 == top1_4096,
            "top1_512": e.tok.decode([top1_512], skip_special_tokens=False),
            "top1_4096": e.tok.decode([top1_4096], skip_special_tokens=False),
            "layer_diffs": layer_diffs,
        }

    prefill_results = []
    wire_audit = {}
    with worker():
        e = fast_resident()
        e._ple_off = False
        e.effort = "low"

        # Audit exact wire rendering on S3b (multi-turn tool call + tool error)
        from topia.protocol.encoding_qwen4 import Qwen4ChatEncoder
        enc = Qwen4ChatEncoder(e.tok)
        rendered_s3b = enc.render_string(p_long["msgs"], tools=ALL_TOOL_DECLS, add_generation_prompt=True, reasoning_effort="low", preserve_thinking=True)
        wire_audit = {
            "s3b_prompt_tokens": len(e.tok.encode_chat(p_long["msgs"], tools=ALL_TOOL_DECLS, add_generation_prompt=True, preserve_thinking=True)),
            "n_system_blocks": rendered_s3b.count("<|im_start|>system"),
            "n_tool_blocks": rendered_s3b.count("<|im_start|>tool"),
            "n_tool_calls": rendered_s3b.count("<tool_call>"),
            "ends_with_think_open": rendered_s3b.endswith("<think>\n"),
            "tail_preview": rendered_s3b[-400:],
        }
        print(f"\n[1C] Qwen4 multi-turn wire audit: {json.dumps({k: v for k, v in wire_audit.items() if k != 'tail_preview'})}", flush=True)

        pid = _encode_probe_ids(e.tok, p_long, ALL_TOOL_DECLS)
        assert len(pid) > 520, f"Prompt len {len(pid)} did not cross 512"
        mx.set_cache_limit(128 << 20)
        parent_mlps = [blk.mlp for blk in e.model.model.layers]
        orig_ple_embs = {li: blk["ple"].ple_embedding for li, blk in enumerate(e.model.model.layers) if "ple" in blk}

        prefill_results.append(_layerwise_chunk_diff(e, pid, "parent_35b_ple_on"))
        mx.clear_cache()

        # Test Parent with sPLE128 (0 of 20.5B 3-gram PLE!)
        _restore_parent_inplace(e, parent_mlps, orig_ple_embs, use_sple128=True)
        prefill_results.append(_layerwise_chunk_diff(e, pid, "parent_35b_sple128"))
        mx.clear_cache()

        # Test CLEAN_40L_RAGGED_PLE128 (sPLE128) in-place (zero double-load!)
        _install_ckpt_inplace(e, CLEAN_RCM_DIR / "ckpt_CLEAN_40L_RAGGED_PLE128", parent_mlps, orig_ple_embs, ple_off=True)
        prefill_results.append(_layerwise_chunk_diff(e, pid, "CLEAN_40L_sple128"))

        _restore_parent_inplace(e, parent_mlps, orig_ple_embs, use_sple128=False)
        del e, parent_mlps, orig_ple_embs
        gc.collect()
        mx.clear_cache()

    out = {"rescore": rescore, "wire_audit": wire_audit, "prefill_parity": prefill_results}
    save(AUDIT_OUT / "audit1_runtime.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 2: 5-Skill Tool Micro-Probes Across Existing Checkpoints
# ---------------------------------------------------------------------------

def _install_ckpt_inplace(e, ckpt_dir: Path, parent_mlps, orig_ple_embs, *, ple_off: bool, bits_routed: int = 6):
    """Install a saved A2/clean_rcm checkpoint in-place onto a single resident engine (zero double-load!)."""
    import mlx.core as mx
    import mlx.nn as nn
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock

    net = e.model.model
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    e._ple_off = bool(ple_off)

    # Restore original PLE first
    for li, emb in orig_ple_embs.items():
        if "ple" in net.layers[li]:
            net.layers[li]["ple"].ple_embedding = emb
    if ple_off:
        sple_p = ckpt_dir / "structural_ple.npz"
        if sple_p.exists():
            _install_sple128_on_net(net, sple_p)
        else:
            class _ZPLEEmb(nn.Module):
                context_len = 1
                eos_token_id = 0
                def schedule_host_inputs(self, *args, **kwargs):
                    return None
                def __call__(self, input_ids, cache=None):
                    return mx.zeros((*input_ids.shape, 128), dtype=mx.float32)
            for li in orig_ple_embs:
                if "ple" in net.layers[li]:
                    net.layers[li]["ple"].ple_embedding = _ZPLEEmb()

    mask_dead = bool(meta.get("mask_dead_experts", False))
    for li, orig_mlp in enumerate(parent_mlps):
        f = np.load(ckpt_dir / f"L{li:02d}.npz")
        drop_l = f["drop_l"].astype(bool)
        writes_new = f["writes_new"].astype(np.float32)
        dW_orig_mx = mx.array(f["dW_orig"].astype(np.float32)).astype(mx.bfloat16) if "dW_orig" in f else None
        sw_new = pack_aligned(orig_mlp.switch_mlp, drop_l, writes_new, bias=None, bits=bits_routed, tile=32)
        dm = mx.array(drop_l.all(axis=1)) if (mask_dead and drop_l.all(axis=1).any()) else None
        net.layers[li]["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_new, None, None, None, None, None, dW_orig_mx, dead_expert_mask=dm)
    mx.clear_cache()
    gc.collect()


def _restore_parent_inplace(e, parent_mlps, orig_ple_embs, *, use_sple128: bool = False):
    import mlx.core as mx

    net = e.model.model
    for li, orig_mlp in enumerate(parent_mlps):
        net.layers[li]["mlp"] = orig_mlp
    for li, emb in orig_ple_embs.items():
        if "ple" in net.layers[li]:
            net.layers[li]["ple"].ple_embedding = emb
    if use_sple128:
        _install_sple128_on_net(net)
        e._ple_off = True
    else:
        e._ple_off = False
    mx.clear_cache()
    gc.collect()


def _run_probe_one(arm_name: str, spec: str, ple_off: bool) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident
    from tree_run import save, worker

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    probes = build_micro_probes()
    t0 = time.monotonic()
    with worker():
        if spec == "parent":
            e = fast_resident()
            e._ple_off = False
        elif spec == "parent_sple":
            e = fast_resident()
            _install_sple128_on_net(e.model.model)
            e._ple_off = True
        else:
            ckpt_p = CLEAN_RCM_DIR / spec
            e, _ = load_a2_checkpoint(ckpt_p, ple_off=ple_off)
        mx.set_cache_limit(64 << 20)
        res = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)
        res["wall_s"] = round(time.monotonic() - t0, 1)
        del e
        gc.collect()
        mx.clear_cache()

    out_p = AUDIT_OUT / f"_probe_{arm_name}.json"
    save(out_p, res)
    sm = res["summary"]
    print(
        f"  {arm_name:26s} | All={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) | "
        f"S1={sm['S1_Schema']['mean_p_good']:.3f} S2={sm['S2_CopyOutput']['mean_p_good']:.3f} "
        f"S3_H={sm['mean_err_entropy']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.3f} "
        f"S5={sm['S5_State']['mean_p_good']:.3f} | Roll={sm.get('rollout_pass')} ({res['wall_s']}s)",
        flush=True,
    )
    return res


def run_stage_probes() -> Dict[str, Any]:
    import subprocess
    from tree_run import save

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    probes = build_micro_probes()
    print(f"\n================ AUDIT 2: 5-SKILL TOOL MICRO-PROBES ({len(probes)} probes) ================\n", flush=True)

    arms = [
        ("parent_35b_ple_on", "parent", False),
        ("parent_35b_sple128", "parent_sple", True),
        ("CLEAN_40L_sple128", "ckpt_CLEAN_40L_RAGGED_PLE128", True),
        ("CLEAN_40L_raw_ple_on", "ckpt_CLEAN_40L_RAGGED_PLE128", False),
        ("STAGE2C_ple_on", "ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", False),
        ("STAGE2C_ple_off", "ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", True),
        ("PROBE_5p7B_256x64_sple128", "ckpt_PROBE_5p7B_256x64", True),
    ]

    results = {}
    for name, spec, ple_off in arms:
        if spec not in ("parent", "parent_sple") and not (CLEAN_RCM_DIR / spec).exists():
            print(f"  [SKIP] {name}: missing {CLEAN_RCM_DIR / spec}", flush=True)
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--probe-one", name, spec, "1" if ple_off else "0"]
        proc = subprocess.run(cmd, check=False)
        out_p = AUDIT_OUT / f"_probe_{name}.json"
        if proc.returncode == 0 and out_p.exists():
            results[name] = json.loads(out_p.read_text())
        else:
            print(f"  [ERROR] {name} exited with rc={proc.returncode}", flush=True)

    save(AUDIT_OUT / "audit2_probes.json", results)
    return results


# ---------------------------------------------------------------------------
# Stage 3: Instant In-Place Causal Component Toggles & Layer-Band Grafting
# ---------------------------------------------------------------------------

def _run_causal_one(tag: str) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from rung_delete import delete as delete_writes
    from tree_run import save, worker

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    probes = build_micro_probes()
    ckpt_dir = CLEAN_RCM_DIR / "ckpt_CLEAN_40L_RAGGED_PLE128"
    bands = {
        "L00_03": set(range(0, 4)),
        "L04_11": set(range(4, 12)),
        "L12_19": set(range(12, 20)),
        "L20_27": set(range(20, 28)),
        "L28_35": set(range(28, 36)),
        "L36_39": set(range(36, 40)),
    }

    t0 = time.monotonic()
    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(64 << 20)
        _install_sple128_on_net(net, ckpt_dir / "structural_ple.npz")
        e._ple_off = True

        # Decide per-layer whether to install student MLP and with which options
        if tag == "00_parent_sple128_sanity":
            stu_layers = set()
        elif tag.startswith("rescue_"):
            stu_layers = set(range(40)) - bands[tag[len("rescue_"):]]
        elif tag.startswith("knockout_"):
            stu_layers = bands[tag[len("knockout_"):]]
        else:
            stu_layers = set(range(40))

        use_dW = tag not in ("02_toggleA_no_dW_sh", "04_toggleC_pure_delete_only", "06_toggleE_deadmask_no_dW")
        use_deadmask = tag in ("03_toggleB_dead_mask_ON", "06_toggleE_deadmask_no_dW")
        pure_del = tag == "04_toggleC_pure_delete_only"
        bits_r = 8 if tag == "05_toggleD_bits8" else 6

        for li in sorted(stu_layers):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            f = np.load(ckpt_dir / f"L{li:02d}.npz")
            drop_l = f["drop_l"].astype(bool)
            if pure_del:
                writes, _, _ = delete_writes(orig_mlp.switch_mlp, drop_l)
            else:
                writes = f["writes_new"].astype(np.float32)
            dW_mx = mx.array(f["dW_orig"].astype(np.float32)).astype(mx.bfloat16) if (use_dW and "dW_orig" in f) else None
            sw_new = pack_aligned(orig_mlp.switch_mlp, drop_l, writes, bias=None, bits=bits_r, tile=32)
            dm = mx.array(drop_l.all(axis=1)) if (use_deadmask and drop_l.all(axis=1).any()) else None
            # Drop reference to orig switch_mlp so Metal frees parent expert memory!
            blk["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_new, None, None, None, None, None, dW_mx, dead_expert_mask=dm)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        do_roll = not (tag.startswith("rescue_") or tag.startswith("knockout_"))
        res = _eval_probes_on_engine(e, probes, do_rollouts=do_roll, prefill_step_size=1024)
        res["wall_s"] = round(time.monotonic() - t0, 1)
        del e
        gc.collect()
        mx.clear_cache()

    save(AUDIT_OUT / f"_causal_{tag}.json", res)
    sm = res["summary"]
    print(
        f"  {tag:30s} | All={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) | "
        f"S1={sm['S1_Schema']['mean_p_good']:.3f} S2={sm['S2_CopyOutput']['mean_p_good']:.3f} "
        f"S3_H={sm['mean_err_entropy']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.3f} "
        f"S5={sm['S5_State']['mean_p_good']:.3f} | Roll={sm.get('rollout_pass', '-')} ({res['wall_s']}s)",
        flush=True,
    )
    return res


def run_stage_causal() -> Dict[str, Any]:
    import subprocess
    from tree_run import save

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    print("\n================ AUDIT 3: CAUSAL COMPONENT TOGGLES & LAYER GRAFTING (CLEAN_40L_RAGGED_PLE128) ================\n", flush=True)

    tags = [
        "01_CLEAN40L_baseline",
        "02_toggleA_no_dW_sh",
        "03_toggleB_dead_mask_ON",
        "04_toggleC_pure_delete_only",
        "05_toggleD_bits8",
        "06_toggleE_deadmask_no_dW",
        "rescue_L00_03",
        "rescue_L04_11",
        "rescue_L12_19",
        "rescue_L20_27",
        "rescue_L28_35",
        "rescue_L36_39",
        "knockout_L00_03",
        "knockout_L04_11",
        "knockout_L12_19",
        "knockout_L20_27",
        "knockout_L28_35",
        "knockout_L36_39",
    ]

    results = {}
    for tag in tags:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--causal-one", tag]
        proc = subprocess.run(cmd, check=False)
        out_p = AUDIT_OUT / f"_causal_{tag}.json"
        if proc.returncode == 0 and out_p.exists():
            results[tag] = json.loads(out_p.read_text())
        else:
            print(f"  [ERROR] {tag} exited with rc={proc.returncode}", flush=True)

    save(AUDIT_OUT / "audit3_causal.json", results)
    return results


# ---------------------------------------------------------------------------
# Stage 4: Token-Role Stratified Routing & Residual Error X-Ray
# ---------------------------------------------------------------------------

def run_stage_routing() -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident, _router_topk
    from nt_help_menu_harness import ALL_TOOL_DECLS
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from tree_run import save, worker

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_dir = CLEAN_RCM_DIR / "ckpt_CLEAN_40L_RAGGED_PLE128"
    print("\n================ AUDIT 4: TOKEN-ROLE STRATIFIED ROUTING & ERROR X-RAY ================\n", flush=True)

    # Reconstruct full multi-turn conversations from Parent's 5/5 run JSON + our 3 error probes
    parent_json = SP_DIR / "normal_harness_parent_35b_ple_on__tools_ple1_T0p0.json"
    pdata = json.loads(parent_json.read_text())
    from nt_help_menu_harness import build_demo_tasks
    tasks_by_id = {t["id"]: t for t in build_demo_tasks()}

    conv_msgs_list = []
    for row in pdata["rows"]:
        tid = row["id"]
        msgs = [{"role": "user", "content": tasks_by_id[tid]["prompt"]}]
        for ti, st in enumerate(row["trace"]):
            am = {"role": "assistant", "content": st.get("content") or ""}
            if st.get("think"):
                am["reasoning_content"] = st["think"]
            calls = st.get("calls", [])
            if calls:
                am["tool_calls"] = [
                    {"id": f"c_{ti}_{ci}", "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                    for ci, c in enumerate(calls)
                ]
            msgs.append(am)
            for ci, c in enumerate(calls):
                msgs.append({"role": "tool", "name": c["name"], "tool_call_id": f"c_{ti}_{ci}", "content": c["output"]})
        conv_msgs_list.append((tid, msgs))

    # Also add the 3 error probes (so post-error tool_output & post_tool_think are well represented!)
    for pr in build_micro_probes():
        if pr["skill"] == "S3_ErrorPivot":
            conv_msgs_list.append((pr["id"], pr["msgs"]))

    with worker():
        e = fast_resident()
        net = e.model.model
        _install_sple128_on_net(net, ckpt_dir / "structural_ple.npz")
        e._ple_off = True
        e.effort = "low"

        seqs = []
        role_counts = {r: 0 for r in ROLES_ORDER}
        for cid, msgs in conv_msgs_list:
            ids = list(e.tok.encode_chat(msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=False, preserve_thinking=True))
            roles = classify_tool_transcript_roles(ids, e.tok)
            for r in roles:
                role_counts[r] += 1
            seqs.append((cid, ids, roles))
        print(f"  Token counts by role across {len(seqs)} real multi-turn sessions: {role_counts}", flush=True)

        # Propagate Parent (sPLE128) layer-by-layer; at each layer compare Parent MLP vs CLEAN_40L MLP on SAME input xc!
        h_cur = [mx.tile(net.embed_tokens(mx.array(ids, mx.int32)[None, :]), (1, 1, 4)) for _, ids, _ in seqs]
        z_list = [mx.array(ids, mx.int32)[None, :] for _, ids, _ in seqs]
        pos_list = [mx.broadcast_to(mx.arange(len(ids))[None, None, :], (3, 1, len(ids))) for _, ids, _ in seqs]
        mx.eval(*h_cur)

        # Accumulators per role x layer-band
        band_map = {
            **{i: "L00_03" for i in range(0, 4)},
            **{i: "L04_11" for i in range(4, 12)},
            **{i: "L12_19" for i in range(12, 20)},
            **{i: "L20_27" for i in range(20, 28)},
            **{i: "L28_35" for i in range(28, 36)},
            **{i: "L36_39" for i in range(36, 40)},
        }
        stats: Dict[str, Dict[str, Any]] = {}
        for r in ROLES_ORDER:
            stats[r] = {
                "n": 0,
                "live_mass_sum": 0.0,
                "live_k_sum": 0.0,
                "moe_err_sq": 0.0,
                "moe_ref_sq": 0.0,
                "tot_err_sq": 0.0,
                "tot_ref_sq": 0.0,
                "dW_sh_sq": 0.0,
                "by_band": {
                    bn: {"n": 0, "live_mass_sum": 0.0, "tot_err_sq": 0.0, "tot_ref_sq": 0.0}
                    for bn in ("L00_03", "L04_11", "L12_19", "L20_27", "L28_35", "L36_39")
                },
            }

        for li, blk in enumerate(net.layers):
            f = np.load(ckpt_dir / f"L{li:02d}.npz")
            drop_l = f["drop_l"].astype(bool)
            live_e_mask = (~drop_l).any(axis=1)  # (256,) bool
            writes_new = f["writes_new"].astype(np.float32)
            dW_orig_mx = mx.array(f["dW_orig"].astype(np.float32)).astype(mx.bfloat16) if "dW_orig" in f else None
            sw_new = pack_aligned(blk.mlp.switch_mlp, drop_l, writes_new, bias=None, bits=6, tile=32)
            mlp_stu = PhiloA2MLPBlock(blk.mlp, sw_new, None, None, None, None, None, dW_orig_mx)
            bn = band_map[li]
            has_ple = "ple" in blk

            h_next = []
            for si, ((_cid, _ids, roles), hs, z, pos) in enumerate(zip(seqs, h_cur, z_list, pos_list)):
                if has_ple:
                    blk.ple.ple_embedding.schedule_host_inputs(z, None)
                    hs = hs + blk.ple(hs, z, None, None if blk.is_linear else "causal")
                a_in, ha, ia = blk.attn_hyper_connection(hs)
                att = blk.linear_attn if blk.is_linear else blk.self_attn
                a_out = att(a_in, mask=None, cache=None) if blk.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos)
                xc, hxc, mic = blk.mlp_hyper_connection(ha, write=(a_out, ia))

                idx_o, prob_o = _router_topk(blk.mlp.gate(xc), blk.mlp.norm_topk_prob)
                y_moe_p = mx.sum(blk.mlp.switch_mlp(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                y_sh_p = (blk.mlp.shared_expert(xc) * blk.mlp._shared_expert_scale(xc)).astype(mx.float32)
                y_tot_p = y_moe_p + y_sh_p

                y_moe_s = mx.sum(sw_new(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                if dW_orig_mx is not None:
                    sh = blk.mlp.shared_expert
                    g0 = sh.gate_proj(xc)
                    act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xc)
                    y_dW = ((act0 @ dW_orig_mx) * blk.mlp._shared_expert_scale(xc)).astype(mx.float32)
                else:
                    y_dW = mx.zeros_like(y_moe_p)
                y_tot_s = y_moe_s + y_sh_p + y_dW

                hn = hxc + (y_tot_p.astype(xc.dtype)[..., None, :] * mic[..., None]).reshape(hxc.shape)

                # Per-token L2 norms (T,)
                moe_err2 = mx.sum((y_moe_s - y_moe_p) ** 2, axis=-1)[0]
                moe_ref2 = mx.sum(y_moe_p ** 2, axis=-1)[0]
                tot_err2 = mx.sum((y_tot_s - y_tot_p) ** 2, axis=-1)[0]
                tot_ref2 = mx.sum(y_tot_p ** 2, axis=-1)[0]
                dW2 = mx.sum(y_dW ** 2, axis=-1)[0]
                mx.eval(hn, idx_o, prob_o, moe_err2, moe_ref2, tot_err2, tot_ref2, dW2)

                ix_np = np.asarray(idx_o)[0]  # (T, 8)
                pr_np = np.asarray(prob_o, dtype=np.float32)[0]  # (T, 8)
                is_live = live_e_mask[ix_np]  # (T, 8) bool
                live_mass = np.sum(pr_np * is_live, axis=-1)  # (T,)
                live_k = np.sum(is_live, axis=-1)  # (T,)
                me2 = np.asarray(moe_err2, dtype=np.float64)
                mr2 = np.asarray(moe_ref2, dtype=np.float64)
                te2 = np.asarray(tot_err2, dtype=np.float64)
                tr2 = np.asarray(tot_ref2, dtype=np.float64)
                dw2 = np.asarray(dW2, dtype=np.float64)

                roles_arr = np.asarray(roles)
                for r in ROLES_ORDER:
                    m = roles_arr == r
                    cnt = int(m.sum())
                    if cnt == 0:
                        continue
                    st = stats[r]
                    st["n"] += cnt
                    st["live_mass_sum"] += float(live_mass[m].sum())
                    st["live_k_sum"] += float(live_k[m].sum())
                    st["moe_err_sq"] += float(me2[m].sum())
                    st["moe_ref_sq"] += float(mr2[m].sum())
                    st["tot_err_sq"] += float(te2[m].sum())
                    st["tot_ref_sq"] += float(tr2[m].sum())
                    st["dW_sh_sq"] += float(dw2[m].sum())
                    sb = st["by_band"][bn]
                    sb["n"] += cnt
                    sb["live_mass_sum"] += float(live_mass[m].sum())
                    sb["tot_err_sq"] += float(te2[m].sum())
                    sb["tot_ref_sq"] += float(tr2[m].sum())

                h_next.append(hn)
            h_cur = h_next
            del sw_new, mlp_stu
            if (li + 1) % 10 == 0:
                print(f"  Processed layer L{li:02d}/39...", flush=True)

        summary = {}
        print("\n  Role-Stratified Summary across 40L (CLEAN_40L_RAGGED_PLE128 vs Parent sPLE128):", flush=True)
        for r in ROLES_ORDER:
            st = stats[r]
            n_r = max(st["n"], 1)
            row_s = {
                "tokens_x_layers": st["n"],
                "mean_live_mass": round(st["live_mass_sum"] / n_r, 4),
                "mean_live_k_of_8": round(st["live_k_sum"] / n_r, 2),
                "rel_moe_err": round(math.sqrt(st["moe_err_sq"] / max(st["moe_ref_sq"], 1e-12)), 4),
                "rel_tot_mlp_err": round(math.sqrt(st["tot_err_sq"] / max(st["tot_ref_sq"], 1e-12)), 4),
                "dW_sh_to_moe_ratio": round(math.sqrt(st["dW_sh_sq"] / max(st["moe_ref_sq"], 1e-12)), 4),
                "by_band": {
                    bn: {
                        "live_mass": round(sb["live_mass_sum"] / max(sb["n"], 1), 4),
                        "rel_tot_err": round(math.sqrt(sb["tot_err_sq"] / max(sb["tot_ref_sq"], 1e-12)), 4),
                    }
                    for bn, sb in st["by_band"].items()
                },
            }
            summary[r] = row_s
            print(
                f"    {r:16s} | live_mass={row_s['mean_live_mass']*100:5.1f}% (k={row_s['mean_live_k_of_8']:.2f}/8) | "
                f"rel_moe={row_s['rel_moe_err']:.3f} rel_tot={row_s['rel_tot_mlp_err']:.3f} | "
                f"dW_sh/moe={row_s['dW_sh_to_moe_ratio']:.3f}",
                flush=True,
            )

        del e, h_cur
        gc.collect()
        mx.clear_cache()

    out = {"role_token_counts": role_counts, "summary": summary}
    save(AUDIT_OUT / "audit4_routing.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 5: Sparsity Cliff Mapping Across Existing Masks (50% -> 97%)
# ---------------------------------------------------------------------------

def _run_cliff_one(tag: str, mask_path: str, use_dead_mask: bool) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from rung_delete import delete as delete_writes
    from tree_run import save, worker

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    probes = build_micro_probes()
    t0 = time.monotonic()
    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(64 << 20)
        _install_sple128_on_net(net)
        e._ple_off = True

        if mask_path == "NONE":
            zeroed_e = 0
            keep_frac = 1.0
        else:
            drop_all = np.load(mask_path)["drop"].astype(bool)
            zeroed_e = int(drop_all.all(axis=2).sum())
            keep_frac = float((~drop_all).mean())
            for li in range(40):
                blk = net.layers[li]
                orig_mlp = blk.mlp
                dl = drop_all[li]
                writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
                sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=32)
                dm = mx.array(dl.all(axis=1)) if (use_dead_mask and dl.all(axis=1).any()) else None
                blk["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_del, None, None, None, None, None, None, dead_expert_mask=dm)
                del orig_mlp
            gc.collect()
            mx.clear_cache()

        do_roll = not (tag.startswith("rescue_") or tag.startswith("knockout_"))
        res = _eval_probes_on_engine(e, probes, do_rollouts=do_roll, prefill_step_size=1024)
        res["keep_frac"] = round(keep_frac, 4)
        res["zeroed_experts_of_10240"] = zeroed_e
        res["wall_s"] = round(time.monotonic() - t0, 1)
        del e
        gc.collect()
        mx.clear_cache()

    save(AUDIT_OUT / f"_cliff_{tag}.json", res)
    sm = res["summary"]
    print(
        f"  {tag:28s} | keep={keep_frac*100:5.1f}% deadE={zeroed_e:4d} | "
        f"All={sm['overall_p_good']:.3f} | S1={sm['S1_Schema']['mean_p_good']:.3f} "
        f"S2={sm['S2_CopyOutput']['mean_p_good']:.3f} S3_H={sm['mean_err_entropy']:.2f} "
        f"S4={sm['S4_Syntax']['mean_p_good']:.3f} S5={sm['S5_State']['mean_p_good']:.3f} "
        f"| Roll={sm.get('rollout_pass')} ({res['wall_s']}s)",
        flush=True,
    )
    return res


def run_stage_cliff() -> Dict[str, Any]:
    import subprocess
    from tree_run import save

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    print("\n================ AUDIT 5: SPARSITY CLIFF CURVE (0% -> 50% -> 97%) ================\n", flush=True)

    mask_specs = [
        ("50_nt_sp_union4_50", str(IMP_DIR / "nt_sp_union4_50.npz"), False),
        ("75_nt_sp_union4_75", str(IMP_DIR / "nt_sp_union4_75.npz"), False),
        ("85_nt_sp_union4_85", str(IMP_DIR / "nt_sp_union4_85.npz"), False),
        ("90_nt_sp_union4_90", str(IMP_DIR / "nt_sp_union4_90.npz"), False),
        ("94_nt_sp_union4_94", str(IMP_DIR / "nt_sp_union4_94.npz"), False),
        ("97_nt_sp_union4_97", str(IMP_DIR / "nt_sp_union4_97.npz"), False),
        ("97_nt_sp_union4_97_deadmask", str(IMP_DIR / "nt_sp_union4_97.npz"), True),
    ]

    results = {}
    for tag, mp, use_dead_mask in mask_specs:
        if mp != "NONE" and not Path(mp).exists():
            print(f"  [SKIP] {tag}: missing {mp}", flush=True)
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--cliff-one", tag, mp, "1" if use_dead_mask else "0"]
        proc = subprocess.run(cmd, check=False)
        out_p = AUDIT_OUT / f"_cliff_{tag}.json"
        if proc.returncode == 0 and out_p.exists():
            results[tag] = json.loads(out_p.read_text())
        else:
            print(f"  [ERROR] {tag} exited with rc={proc.returncode}", flush=True)

    save(AUDIT_OUT / "audit5_cliff.json", results)
    return results


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (Runs Inside Sandbox, Zero Metal GPU Needed)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    # 1. Verify strict D1 verifier catches the s44 false positive and accepts real answers
    ok_fp, det_fp = strict_verify_d1(
        "**35,686,454 crates**\n\n- Total crates: 7,391 × 4,829 = 35,689,194\n- Minus: 35,689,194 − 1,945 = **35,686,454**"
    )
    assert not ok_fp and "FALSE_POSITIVE_SUBSTRING" in det_fp, (ok_fp, det_fp)
    ok_real, _ = strict_verify_d1("**35,689,194 crates delivered.**\n- 35,691,139 - 1,945 = **35,689,194**")
    assert ok_real

    # 2. Verify all 15 micro-probes are well-formed and span all 5 skills
    probes = build_micro_probes()
    assert len(probes) == 15
    skills = {p["skill"] for p in probes}
    assert skills == {"S1_Schema", "S2_CopyOutput", "S3_ErrorPivot", "S4_Syntax", "S5_State"}, skills

    # 3. Verify rescore_existing_transcripts runs cleanly on disk
    rescore = rescore_existing_transcripts()
    assert rescore["n_files"] >= 1, "Expected existing normal_harness_*.json files"
    s44 = next((r for r in rescore["runs"] if "s44" in r["run_label"]), None)
    assert s44 is not None, "Expected s44 run in sp_sub3b"
    assert s44["orig_passed"] == "2/5" and s44["strict_passed"] == "1/5", s44

    # 4. Verify token-role classifier on dummy tokens
    class _MockTok:
        _ctrl = {"<|im_start|>": 1, "<|im_end|>": 2, "<tool_call>": 3, "</tool_call>": 4, "<think>": 5, "</think>": 6}
        _inv = {v: k for k, v in _ctrl.items()}
        _vocab = {10: "system\n", 11: "<tools>\n", 12: "calc", 13: "</tools>", 14: "user\n", 15: "hi",
                  16: "assistant\n", 17: "<function=calc>\n", 18: "<parameter=expr>\n", 19: "1+1", 20: "\n</parameter>",
                  21: "tool\n", 22: "2", 23: "check"}

        def control_id(self, s):
            return self._ctrl[s]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._inv.get(i, self._vocab.get(i, "?")) for i in ids)

    seq = [1, 10, 11, 12, 13, 2, 1, 14, 15, 2, 1, 16, 5, 23, 6, 3, 17, 18, 19, 20, 4, 2, 1, 21, 22, 2, 1, 16, 5, 23, 6, 2]
    rls = classify_tool_transcript_roles(seq, _MockTok())
    assert len(rls) == len(seq)
    assert set(rls) == set(ROLES_ORDER), set(rls)

    print(
        f"SELF-TEST PASSED: 15 micro-probes (5 skills), strict D1 verifier (caught s44 2/5 -> 1/5!), "
        f"rescore ({rescore['n_files']} runs), and 6-role classifier all verified!",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--stage", choices=["runtime", "probes", "causal", "routing", "cliff", "all"])
    p.add_argument("--probe-one", nargs=3, metavar=("NAME", "SPEC", "PLE_OFF"))
    p.add_argument("--causal-one", metavar="TAG")
    p.add_argument("--cliff-one", nargs=3, metavar=("TAG", "MASK_PATH", "DEAD_MASK"))
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.probe_one:
        _run_probe_one(args.probe_one[0], args.probe_one[1], args.probe_one[2] == "1")
        return
    if args.causal_one:
        _run_causal_one(args.causal_one)
        return
    if args.cliff_one:
        _run_cliff_one(args.cliff_one[0], args.cliff_one[1], args.cliff_one[2] == "1")
        return

    stages = ["runtime", "probes", "causal", "routing", "cliff"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "runtime":
            run_stage_runtime()
        elif st == "probes":
            run_stage_probes()
        elif st == "causal":
            run_stage_causal()
        elif st == "routing":
            run_stage_routing()
        elif st == "cliff":
            run_stage_cliff()


if __name__ == "__main__":
    main()
