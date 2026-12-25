#!/usr/bin/env python3
"""Native Apple M5 Metal Stage-2 Recovery DAgger + X-Ray + Additive Hessian (`m5_recovery_dagger_lab.py`).

Runs 100% locally on Apple Silicon (`MLX` Metal, 50-100+ agg tok/s, `$0` AWS cost) using the
cached `35B oQ3e-mtp` parent, immutable `vault_69babafcc456`, and existing `P0` (`flat 25% + floor=4`)
checkpoint (`core_6b_pivot6b_v1_winner`, `0.25s` cold reload!):

  Phase 1 (`--phase harvest_xray`, ~90s):
    1. Load `P0` (`flat 25% + floor=4`) -> run 24 zero-overlap multi-step tasks (`B=12` Metal batch)
       to catch REAL 6B student stumbles (tool errors, repeat loops, stalls).
    2. Swap to 35B parent (`0.000s` RAM swap!) -> run 35B recovery on every student stumble +
       16 zero-overlap induced-error prefixes -> save verbatim transcripts (`harvest_transcripts.json`).
    3. Run ONE 35B forward pass over the harvested recovery tokens (masking ONLY 35B recovery suffix
       tokens valid!) -> save per-layer `(x_q, x_s, inv_rms, top8_idx, top8_w)` + `score_rec_energy_40`
       permanently to `recovery_dagger_m5/rec_cache_v1/` and print the 40-layer Diagnostic X-Ray.

  Phase 2 (`--phase build_eval`, ~3.5-4.5 min):
    1. Build 1 arm (`R2_FullH_a05`: `flat 25% + floor=4`, `a_sel=0.50`, `a_hess=0.50`, `StripR=OFF`)
       via exact additive `(H_vault + a_hess * H_rec)` in `coupled_moe_obs_layer_fast` (`N=32,768`).
    2. Save checkpoint (`core_6b_recovery_r2_a05`) + run full `Micro18 + CB + HT1-HT6 + V1-V12 + X1-X6`
       at 50-100+ agg tok/s on M5 Metal with verbatim transcript capture!

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/m5_recovery_dagger_lab.py --self-test
  labs/decomposition/out/fast/env/bin/python -Bu labs/decomposition/hyperlab/m5_recovery_dagger_lab.py --phase all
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

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .hardware_profile import apply_metal_profile, get_hardware_profile
from .think_to_action_6b_lab import FORBIDDEN_ALL_EVAL_STRINGS, polite_metal_lock

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "recovery_dagger_m5"
BB_RAW_40L_B = 1.9425
TIGHT_BUCKETS = (64, 192, 512)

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
            assert b not in low, f"ZERO-OVERLAP VIOLATION in recovery item #{i}: found {b!r}"


# =============================================================================
# 1. Zero-Overlap Multi-Step Probe Bank (24 DAgger Tasks + 16 Induced Errors)
# =============================================================================

def build_zero_overlap_dagger_tasks() -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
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
                "convert.py": "def knots_to_kph(v):\n    return round(v * 1.60934, 2)  # BUG: statute mile\n",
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
    items = [
        ("IE01_SyntaxErr", "Compute the sum of squares of integers from 1 to 50 using Python.",
         {"name": "python", "args": {"code": "print(sum(i*i for i in range(1, 51))"}}, "ERR: SyntaxError: '(' was never closed"),
        ("IE02_FileNotFound", "Read `metrics.csv` and compute the average of column `val`.",
         {"name": "read_file", "args": {"path": "metric.csv"}}, "ERR: FileNotFoundError: metric.csv (hint: workspace contains metrics.csv)"),
        ("IE03_ZeroDiv", "Given counts `[10, 0, 25, 5]`, compute `100 / c` for every nonzero count and sum them.",
         {"name": "python", "args": {"code": "cs=[10,0,25,5]\nprint(sum(100/c for c in cs))"}}, "ERR: ZeroDivisionError: division by zero"),
        ("IE04_NameErr", "Compute `math.comb(20, 7)` using Python.",
         {"name": "python", "args": {"code": "print(math.comb(20, 7))"}}, "ERR: NameError: name 'math' is not defined"),
        ("IE05_TypeErr", "Sum the numeric strings `['14', '29', '53', '8']` in Python.",
         {"name": "python", "args": {"code": "xs=['14','29','53','8']\nprint(sum(xs))"}}, "ERR: TypeError: unsupported operand type(s) for +: 'int' and 'str'"),
        ("IE06_KeyErr", "Given `d={'north': 12, 'south': 19, 'west': 7}`, print the sum of values for keys `['north', 'east', 'west']` using 0 for missing keys.",
         {"name": "python", "args": {"code": "d={'north':12,'south':19,'west':7}\nprint(sum(d[k] for k in ['north','east','west']))"}}, "ERR: KeyError: 'east'"),
        ("IE07_IndexErr", "Given `arr=[5, 9, 12, 18]`, compute the pairwise differences `arr[i+1] - arr[i]`.",
         {"name": "python", "args": {"code": "arr=[5,9,12,18]\nprint([arr[i+1]-arr[i] for i in range(len(arr))])"}}, "ERR: IndexError: list index out of range"),
        ("IE08_ValueErr", "Parse integers from `['42', 'N/A', '17', '31']`, skipping non-numeric entries, and print their sum.",
         {"name": "python", "args": {"code": "xs=['42','N/A','17','31']\nprint(sum(int(x) for x in xs))"}}, "ERR: ValueError: invalid literal for int() with base 10: 'N/A'"),
        ("IE09_MulOverride", "What is `4829 * 7316`? Check with Python before answering.",
         {"name": "python", "args": {"code": "print(4829 * 7316)"}}, "35328964"),
        ("IE10_PowOverride", "What is `3**15`? Verify with Python before answering.",
         {"name": "python", "args": {"code": "print(3**15)"}}, "14348907"),
        ("IE11_ModOverride", "What is `987654321 % 97`? Verify with Python.",
         {"name": "python", "args": {"code": "print(987654321 % 97)"}}, "64"),
        ("IE12_PrimeOverride", "Is `2047` prime? Check with Python before answering.",
         {"name": "python", "args": {"code": "n=2047\nprint([d for d in range(2, 50) if n%d==0])"}}, "[23]"),
        ("IE13_FracOverride", "Compute `7/19 + 11/23` as an exact reduced fraction using Python.",
         {"name": "python", "args": {"code": "from fractions import Fraction\nprint(Fraction(7,19)+Fraction(11,23))"}}, "370/437"),
        ("IE14_SortOverride", "Find the median of `[19, 4, 82, 31, 15, 67, 44, 28]` using Python.",
         {"name": "python", "args": {"code": "import statistics\nprint(statistics.median([19,4,82,31,15,67,44,28]))"}}, "29.5"),
        ("IE15_HexOverride", "Convert `0xCAFE` to decimal using Python.",
         {"name": "python", "args": {"code": "print(0xCAFE)"}}, "51966"),
        ("IE16_ComboOverride", "How many ways to choose 4 items from 15? Check with Python.",
         {"name": "python", "args": {"code": "import math\nprint(math.comb(15, 4))"}}, "1365"),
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


def compute_recovery_xray_np(
    score_vault_40: np.ndarray,
    score_rec_40: np.ndarray,
    drop_mask_base_40: np.ndarray,
    top_pct: float = 2.0,
) -> Dict[str, Any]:
    L = int(score_vault_40.shape[0])
    sv = np.maximum(np.asarray(score_vault_40, dtype=np.float64), 0.0)
    sr = np.maximum(np.asarray(score_rec_40, dtype=np.float64), 0.0)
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


def select_flat_floor4_mask_np(scores_40: np.ndarray, ch_per_layer: int = 32768, floor: int = 4) -> np.ndarray:
    L, E, C = scores_40.shape
    drop_40 = np.ones((L, E, C), dtype=bool)
    f = min(max(int(floor), 0), C)
    for l in range(L):
        sc = np.maximum(np.asarray(scores_40[l], dtype=np.float64), 0.0)
        ord_c = np.argsort(-sc, axis=1)
        sorted_s = np.take_along_axis(sc, ord_c, axis=1)
        keep = np.zeros((E, C), dtype=bool)
        if f > 0:
            keep[:, :f] = True
        rem = int(ch_per_layer) - int(keep.sum())
        if rem > 0:
            rem_s = np.where(keep, -1.0, sorted_s).ravel()
            top_r = np.argpartition(rem_s, rem_s.size - rem)[-rem:]
            keep.ravel()[top_r] = True
        counts = keep.sum(axis=1)
        for ex in np.flatnonzero(counts > 0):
            drop_40[l, ex, ord_c[ex, : counts[ex]]] = False
    return drop_40


# =============================================================================
# 2. M5 Metal Phase 1: Harvest 6B Stumbles -> 35B Recovery + 40L X-Ray
# =============================================================================

def _batch_generate_mlx_chunked(
    e: Any,
    pids_list: List[List[int]],
    caps: List[int],
    *,
    chunk_b: int = 12,
    repeat_loop_k: int = 8,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    from .hyper_arena import generate_batch_prefix_shared
    out_all: List[Dict[str, Any]] = []
    for i0 in range(0, len(pids_list), chunk_b):
        res = generate_batch_prefix_shared(
            e,
            pids_list[i0 : i0 + chunk_b],
            caps[i0 : i0 + chunk_b],
            prefix_tree=None,
            repeat_loop_k=repeat_loop_k,
            enable_mtp_tail=False,
            verbose=verbose,
        )
        out_all.extend(res)
        gc.collect()
        mx.clear_cache()
    return out_all


def harvest_and_extract_m5(
    e: Any,
    parent_mlps: List[Any],
    base_ckpt_name: str,
    rec_cache_dir: Path,
    out_dir: Path,
    *,
    max_turns_student: int = 3,
    max_turns_teacher: int = 3,
    max_tok_turn: int = 640,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run 6B student stumbles -> 0s swap to 35B parent recovery -> 1-pass 35B activation & X-Ray."""
    assert HAS_MLX
    from nt_help_menu_harness import ALL_TOOL_DECLS, dispatch_harness_tool
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids
    from .hyper_arena import LiveTurnSession, finalize_session_turn
    from .hyper_builder import load_hyper_ckpt

    t0 = time.monotonic()
    net = e.model.model
    e.effort = "low"
    tid_think_o = int(e.tok.control_id("<think>"))
    tid_think_c = int(e.tok.control_id("</think>"))
    _dispatch = lambda ws, fn, fa, wi=None: dispatch_harness_tool(ws, fn, fa, web_index=wi)

    # 1. Load P0 6B checkpoint (`0.25s`) & run 24 zero-overlap DAgger tasks (or reuse saved stumbles!)
    stumble_cache_p = out_dir / "stumbled_prefixes.json"
    tasks = build_zero_overlap_dagger_tasks()
    tmp_dirs: List[tempfile.TemporaryDirectory] = []
    sessions: List[LiveTurnSession] = []
    stumbled_sessions: List[Tuple[LiveTurnSession, int]] = []
    n_student_stumbles = 0
    n_student_clean = 0
    rec_seqs: List[List[int]] = []
    rec_vms: List[List[bool]] = []
    transcripts: List[Dict[str, Any]] = []

    if stumble_cache_p.exists():
        sc_data = json.loads(stumble_cache_p.read_text(encoding="utf-8"))
        n_student_stumbles = int(sc_data["n_student_stumbles"])
        n_student_clean = int(sc_data["n_student_clean"])
        for item in sc_data["stumbles"]:
            td = tempfile.TemporaryDirectory(prefix=f"m5dg_{item['id']}_")
            tmp_dirs.append(td)
            ws = Path(td.name)
            for rel, content in item["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            s_st = LiveTurnSession(task=item["task"], workspace=ws, active_tools=ALL_TOOL_DECLS, msgs=list(item["msgs"]))
            stumbled_sessions.append((s_st, int(item["pref_len"])))
        print(f"[M5 Harvest] Reusing {len(stumbled_sessions)} cached student stumbles from {stumble_cache_p.name}!", flush=True)
    else:
        ck_p = CKPT_ROOT / base_ckpt_name
        ck_info = load_hyper_ckpt(e, ck_p, parent_mlps=parent_mlps)
        print(f"[M5 Harvest] Loaded student {base_ckpt_name} in {ck_info.get('load_s', 0):.2f}s. Running 24 DAgger tasks...", flush=True)

        for task in tasks:
            td = tempfile.TemporaryDirectory(prefix=f"m5dg_{task['id']}_")
            tmp_dirs.append(td)
            ws = Path(td.name)
            for rel, content in task["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            sessions.append(LiveTurnSession(task=task, workspace=ws, active_tools=ALL_TOOL_DECLS, msgs=[{"role": "user", "content": task["prompt"]}]))

        for _ in range(max_turns_student):
            active = [s for s in sessions if not s.done]
            if not active:
                break
            pids = [
                e.tok.encode_chat(s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True)
                for s in active
            ]
            outs = _batch_generate_mlx_chunked(e, pids, [max_tok_turn] * len(active), chunk_b=8, verbose=True)
            for s, out in zip(active, outs):
                prev_err = s.n_errors
                finalize_session_turn(
                    s, out["gen_ids"], out["text"], out["stop_reason"], out["ple"]["rows"], out["decode_s"],
                    tok=e.tok, effort="low", tid_think_o=tid_think_o, tid_think_c=tid_think_c,
                    max_turns=max_turns_student + max_turns_teacher,
                    dispatch_fn=_dispatch, parse_fn=parse_assistant_response_ids, verbose=False,
                )
                hit_err = (s.n_errors > prev_err)
                hit_loop = out["stop_reason"] in ("repeat_ngram_loop", "cap_hit")
                if hit_err or hit_loop:
                    if hit_loop and s.msgs and s.msgs[-1]["role"] == "assistant":
                        s.msgs.pop()
                    s.done = True
                    pref_len = len(e.tok.encode_chat(s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True))
                    stumbled_sessions.append((s, pref_len))
                    n_student_stumbles += 1

        for s in sessions:
            if not s.done:
                s.done = True
                pref_len = len(e.tok.encode_chat(s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True))
                stumbled_sessions.append((s, pref_len))
                n_student_stumbles += 1
            elif not any(ss is s for ss, _ in stumbled_sessions):
                n_student_clean += 1

        # Save stumbled prefixes immediately so Step 1 never has to repeat!
        out_dir.mkdir(parents=True, exist_ok=True)
        stumble_cache_p.write_text(
            json.dumps(
                dict(
                    n_student_stumbles=n_student_stumbles,
                    n_student_clean=n_student_clean,
                    stumbles=[
                        dict(id=s.task["id"], task=s.task, files=s.task.get("files", {}), msgs=s.msgs, pref_len=pl)
                        for s, pl in stumbled_sessions
                    ],
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        # Free ALL 6B student MLP weights completely before 35B parent rollouts!
        for l_i in range(N_LAYERS):
            old_m = net.layers[l_i].mlp
            net.layers[l_i].mlp = parent_mlps[l_i]
            del old_m
        del ck_info
        gc.collect()
        mx.clear_cache()
        print(f"[M5 Harvest] Student stumbles={n_student_stumbles}/24 (clean={n_student_clean}). Freed 6B & swapped to 35B parent!", flush=True)

    try:

        for s, _ in stumbled_sessions:
            s.done = False

        ie_items = build_induced_error_prefixes()
        ie_sessions: List[Tuple[LiveTurnSession, int]] = []
        for ie in ie_items:
            td = tempfile.TemporaryDirectory(prefix=f"m5ie_{ie['id']}_")
            tmp_dirs.append(td)
            ws = Path(td.name)
            if ie["id"] == "IE02_FileNotFound":
                (ws / "metrics.csv").write_text("id,val\n1,14\n2,22\n3,30\n", encoding="utf-8")
            s_ie = LiveTurnSession(task=ie, workspace=ws, active_tools=ALL_TOOL_DECLS, msgs=list(ie["msgs"]))
            pref_len = len(e.tok.encode_chat(s_ie.msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=True, preserve_thinking=True))
            ie_sessions.append((s_ie, pref_len))

        all_rec_sessions = stumbled_sessions + ie_sessions
        for _ in range(max_turns_teacher):
            active_t = [s for s, _ in all_rec_sessions if not s.done]
            if not active_t:
                break
            pids_t = [
                e.tok.encode_chat(s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True)
                for s in active_t
            ]
            outs_t = _batch_generate_mlx_chunked(e, pids_t, [max_tok_turn] * len(active_t), chunk_b=4, verbose=True)
            for s, out in zip(active_t, outs_t):
                finalize_session_turn(
                    s, out["gen_ids"], out["text"], out["stop_reason"], out["ple"]["rows"], out["decode_s"],
                    tok=e.tok, effort="low", tid_think_o=tid_think_o, tid_think_c=tid_think_c,
                    max_turns=max_turns_student + max_turns_teacher,
                    dispatch_fn=_dispatch, parse_fn=parse_assistant_response_ids, verbose=False,
                )

        n_kept_dagger = 0
        n_kept_ie = 0
        for idx_s, (s, pref_len) in enumerate(all_rec_sessions):
            kind = "student_stumble" if idx_s < len(stumbled_sessions) else "induced_error"
            if not s.trace or s.trace[-1].get("stop") != "eos":
                continue
            full_ids = e.tok.encode_chat(s.msgs, tools=s.active_tools, add_generation_prompt=False, preserve_thinking=True)
            if len(full_ids) <= pref_len + 8:
                continue
            if len(full_ids) > 1024:
                shift = len(full_ids) - 1024
                full_ids = full_ids[shift:]
                pref_len = max(0, pref_len - shift)
            vm = [False] * min(pref_len, len(full_ids)) + [True] * max(0, len(full_ids) - pref_len)
            rec_seqs.append(full_ids)
            rec_vms.append(vm)
            transcripts.append(
                dict(
                    id=s.task["id"], kind=kind,
                    n_rec_tokens=int(sum(vm)), n_total_tokens=len(full_ids),
                    n_errors=int(s.n_errors), n_recovered=int(s.n_recovered),
                    msgs=s.msgs,
                )
            )
            if idx_s < len(stumbled_sessions):
                n_kept_dagger += 1
            else:
                n_kept_ie += 1
    finally:
        for td in tmp_dirs:
            td.cleanup()

    tot_rec_toks = int(sum(sum(vm) for vm in rec_vms))
    h_stats = dict(
        base_ckpt=base_ckpt_name,
        n_dagger_tasks=len(tasks),
        n_student_stumbles=n_student_stumbles,
        n_student_clean=n_student_clean,
        n_kept_dagger=n_kept_dagger,
        n_kept_induced=n_kept_ie,
        total_recovery_traces=len(rec_seqs),
        total_recovery_tokens=tot_rec_toks,
        harvest_s=round(time.monotonic() - t0, 1),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "harvest_stats.json").write_text(json.dumps(h_stats, indent=2), encoding="utf-8")
    (out_dir / "harvest_transcripts.json").write_text(json.dumps(transcripts, indent=2), encoding="utf-8")
    print(f"[M5 Harvest DONE] {json.dumps(h_stats)}", flush=True)
    assert len(rec_seqs) > 0, "No clean recovery traces harvested!"

    # 3. Single 35B Parent Forward Pass on Harvested Recovery Traces -> Save Per-Layer Activations & Score!
    from .trace_study.capture import capture
    score_rec_40 = capture(e, rec_seqs, rec_vms, rec_cache_dir, h_stats)

    # Compute 40-layer X-Ray against P0's flat 25% + floor=4 mask on vault_69babafcc456!
    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    score_vault_40 = np.stack(
        [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
        axis=0,
    )
    drop_base_40 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
    xray = compute_recovery_xray_np(score_vault_40, score_rec_40, drop_base_40, top_pct=2.0)
    (out_dir / "recovery_xray.json").write_text(json.dumps(xray, indent=2), encoding="utf-8")
    print(
        f"\n  [M5 X-RAY] Top-2% recovery neurons pruned by flat25%+f4: {xray['overall_top_rec_pruned_pct']}% "
        f"| rec_energy_lost={xray['mean_rec_energy_lost']:.4f} vs vault_lost={xray['mean_vault_energy_lost']:.4f}",
        flush=True,
    )
    for bnd in xray["bands"]:
        print(
            f"    {bnd['band']}: pruned={bnd['mean_top_rec_pruned_pct']}% "
            f"rec_lost={bnd['mean_rec_energy_lost']:.4f} vlt_lost={bnd['mean_vault_energy_lost']:.4f}",
            flush=True,
        )
    return h_stats, xray


# =============================================================================
# 3. M5 Metal Phase 2: Build 1 Arm (`R2_FullH_a05`, flat 25% + floor=4) & Eval
# =============================================================================

def build_and_eval_r2_m5(
    e: Any,
    parent_mlps: List[Any],
    rec_cache_dir: Path,
    out_dir: Path,
    *,
    arm_name: str = "R2_FullH_a05",
    a_sel: float = 0.50,
    a_hess: float = 0.50,
    max_vault_tokens: int = 32768,
    down_refit_alpha: float = 5.0,
    bits: Optional[int] = None,
    enable_mtp_tail: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build 1 additive-Hessian arm (`flat 25% + floor=4`, `StripR=OFF`) & run full M5 eval!"""
    assert HAS_MLX
    prof = get_hardware_profile()
    pack_bits = int(bits if bits is not None else prof.default_child_bits)
    use_mtp_tail = bool(prof.enable_mtp_tail_default if enable_mtp_tail is None else enable_mtp_tail)
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .hyper_vault import unpack_int8_g64_np
    from .merge_6b_vector_lab import _compact_arena_report, eval_micro_cb_trivia, measure_live_deltaf
    from .transition_pivot_6b_lab import save_student_core_ckpt

    t0 = time.monotonic()
    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    tok_z = np.load(vault_dir / "tokens.npz")
    va = np.asarray(tok_z["valid_A"], dtype=np.int32)
    vb = np.asarray(tok_z["valid_B"], dtype=np.int32)
    n_tr = min(int(max_vault_tokens), len(va))
    sel_idx = va[np.linspace(0, len(va) - 1, n_tr, dtype=np.int64)]
    val_idx = vb[np.linspace(0, len(vb) - 1, min(2048, len(vb)), dtype=np.int64)]

    score_vault_40 = np.stack(
        [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
        axis=0,
    )
    score_rec_40 = np.load(rec_cache_dir / "score_rec_energy_40.npy")
    v_norm = score_vault_40 / np.maximum(score_vault_40.sum(axis=(1, 2), keepdims=True), 1e-18)
    r_norm = score_rec_40 / np.maximum(score_rec_40.sum(axis=(1, 2), keepdims=True), 1e-18)
    blended_40 = (v_norm + float(a_sel) * r_norm).astype(np.float32)

    drop_base_40 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
    drop_new_40 = select_flat_floor4_mask_np(blended_40, ch_per_layer=32768, floor=4)
    n_swapped = int(np.sum((~drop_new_40) & drop_base_40))
    print(
        f"\n================ [M5 Build {arm_name}] a_sel={a_sel} a_hess={a_hess} | swapped={n_swapped:,} / 1,310,720 ({100.0*n_swapped/1310720:.2f}%) ================",
        flush=True,
    )

    net = e.model.model
    # On 24 GB laptops, release all 40 parent switch_mlps (`~12.4 GiB`) BEFORE building;
    # on 48 GB+ Mac Studio (`keep_parent_resident=True`), release_parent_switch_mlp is a fast no-op!
    if not prof.keep_parent_resident:
        for l_i in range(N_LAYERS):
            release_parent_switch_mlp(parent_mlps[l_i])
        gc.collect()
        mx.clear_cache()

    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)
    audit_set = {8, 16, 24, 31}

    student_mlps: List[Any] = []
    heldout_audit: Dict[str, Any] = {}
    rels_tr: List[float] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        x_q = np.array(vz["x_q"][sel_idx], copy=False)
        x_s = np.array(vz["x_s"][sel_idx], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
        top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
        tok_w = inv_rms.astype(np.float64) ** 2

        if float(a_hess) > 0.0:
            rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
            rx_q = np.array(rz["x_q"], copy=False)
            rx_s = np.array(rz["x_s"], copy=False)
            r_ir = np.array(rz["inv_rms"], dtype=np.float32)
            r_idx = np.array(rz["top8_idx"], copy=False)
            r_w = np.array(rz["top8_w"], copy=False)
            rz.close()
            r_tw_raw = r_ir.astype(np.float64) ** 2
            # Exact mass-balanced additive Hessian: sum(w_rec) / sum(w_vault) == a_hess!
            scale_r = (float(a_hess) * float(tok_w.sum())) / max(float(r_tw_raw.sum()), 1e-12)
            x_q = np.concatenate([x_q, rx_q], axis=0)
            x_s = np.concatenate([x_s, rx_s], axis=0)
            top8_idx = np.concatenate([top8_idx, r_idx], axis=0)
            top8_w = np.concatenate([top8_w, r_w], axis=0)
            tok_w = np.concatenate([tok_w, r_tw_raw * scale_r], axis=0)

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        _obs_kw = dict(
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            keep_channels_total=32768,
            min_ch_per_expert=4,
            channel_selector="obs",
            precomputed_channel_scores=blended_40[li],
            density_gu=0.40,
            density_dn=0.65,
            damp_x=0.05,
            damp_act=0.25,
            coupled_down_refit=True,
            down_refit_alpha=float(down_refit_alpha),
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
        )
        try:
            obs_res = coupled_moe_obs_layer_fast((x_q, x_s), top8_idx, top8_w, use_gpu=True, **_obs_kw)
        except RuntimeError as _oom:
            if "Insufficient Memory" not in str(_oom) and "OutOfMemory" not in str(_oom):
                raise
            gc.collect()
            mx.clear_cache()
            print(f"  [Build L{li:02d}/39] Metal OOM fallback -> exact CPU solve for this layer...", flush=True)
            obs_res = coupled_moe_obs_layer_fast((x_q, x_s), top8_idx, top8_w, use_gpu=False, **_obs_kw)
        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=64,
            boundaries=TIGHT_BUCKETS,
        )

        ho_str = ""
        if li in audit_set:
            Xv = unpack_int8_g64_np(np.array(vz["x_q"][val_idx], copy=False), np.array(vz["x_s"][val_idx], copy=False))
            iv = np.array(vz["top8_idx"][val_idx], dtype=np.int32)
            wv = np.array(vz["top8_w"][val_idx], dtype=np.float32)
            xc_v = mx.array(Xv, dtype=mx.bfloat16)
            ic_v = mx.array(iv, dtype=mx.uint32)
            wc_v = mx.array(wv, dtype=mx.float32)
            yt_v = np.asarray((sw_orig(xc_v[:, None, :], ic_v).astype(mx.float32) * wc_v[:, :, None]).sum(axis=1), dtype=np.float64)
            ys_v = np.asarray(sw_new.forward_weighted(xc_v, ic_v, wc_v).astype(mx.float32), dtype=np.float64)
            yt_n = max(float(np.linalg.norm(yt_v)), 1e-12)
            ys_n = max(float(np.linalg.norm(ys_v)), 1e-12)
            ho_rel = float(np.linalg.norm(ys_v - yt_v) / yt_n)
            ho_cos = float(np.sum(ys_v * yt_v) / (ys_n * yt_n))
            heldout_audit[f"L{li:02d}"] = dict(rel=round(ho_rel, 4), cos=round(ho_cos, 4), norm=round(ys_n / yt_n, 4))
            ho_str = f" | HO_rel={ho_rel:.4f} cos={ho_cos:.4f}"
            del Xv, xc_v, ic_v, wc_v, yt_v, ys_v

        vz.close()
        release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = blk
        student_mlps.append(blk)

        tot_moe_nnz += int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_keep_ch += int(obs_res.total_keep_ch)
        rels_tr.append(float(obs_res.rel_post))
        if li % 8 == 0 or li in audit_set or li == N_LAYERS - 1:
            print(f"  [Build L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | tr_rel={obs_res.rel_post:.3f}{ho_str} | {time.monotonic()-tl:.1f}s", flush=True)
        del obs_res
        if not prof.keep_parent_resident:
            gc.collect()
            mx.clear_cache()

    mx.clear_cache()
    bmeta = dict(
        total_B=round(BB_RAW_40L_B + tot_moe_nnz / 1e9, 4),
        total_keep_ch=tot_keep_ch,
        n_channels_swapped=n_swapped,
        bits_routed=pack_bits,
        a_sel=a_sel,
        a_hess=a_hess,
        mean_train_rel=round(float(np.mean(rels_tr)), 4),
        mean_heldout_rel=round(float(np.mean([v["rel"] for v in heldout_audit.values()])), 4),
        heldout_audit=heldout_audit,
        build_s=round(time.monotonic() - t0, 1),
    )
    print(f"  [Build DONE] {bmeta['total_B']:.4f}B (bits={pack_bits}) | swapped={n_swapped:,} | tr_rel={bmeta['mean_train_rel']:.4f} | HO_rel={bmeta['mean_heldout_rel']:.4f} | {bmeta['build_s']}s", flush=True)

    # Evaluate full suites FIRST (`StripR=OFF`, matching Zero-Overfit P0; zero 10 GB disk write risk!)
    ldf = measure_live_deltaf(e, student_mlps)
    ev = eval_micro_cb_trivia(e, f"m5rec_{arm_name}")
    if not prof.keep_parent_resident:
        gc.collect()
        mx.clear_cache()
    v12_raw = run_caveman_v2_continuous(e, tag=f"m5rec_{arm_name}_v12", model_label=arm_name, enable_mtp_tail=use_mtp_tail, save_report=False, verbose=True)
    if not prof.keep_parent_resident:
        gc.collect()
        mx.clear_cache()
    x6_raw = run_cross_pillar_continuous(e, tag=f"m5rec_{arm_name}_x6", model_label=arm_name, enable_mtp_tail=use_mtp_tail, save_report=False, verbose=True)

    ckpt_p = ""
    import shutil
    free_gb = shutil.disk_usage(CKPT_ROOT).free / (1024**3)
    if free_gb >= 15.0:
        ckpt_p = str(save_student_core_ckpt(f"core_6b_recovery_{arm_name.lower()}", student_mlps, bmeta, dict(arm=arm_name)))
        print(f"  [CKPT SAVED] -> {ckpt_p}", flush=True)
    else:
        print(f"  [CKPT SKIPPED] Only {free_gb:.1f} GiB free on disk (need >= 15 GiB for 10 GB ckpt); full JSON saved!", flush=True)

    v12_c = _compact_arena_report(v12_raw)
    x6_c = _compact_arena_report(x6_raw)
    tc = ev["trivia"]["counts"]
    print(
        f"\n  >>> [M5 {arm_name}] {bmeta['total_B']:.3f}B | HO_rel={bmeta['mean_heldout_rel']:.4f} "
        f"| live_dF(L08={ldf.get('L08')}, mean={ldf.get('mean_all40')}) "
        f"| Micro={ev['micro_total']} {ev['micro_by_axis']} | CB={ev['code_break']['score']} "
        f"| Leaks={tc['LEAK']}/6 (Abst={tc['CLEAN_ABSTENTION']}/6) "
        f"| V1-V12={v12_c['summary']['score_str']} (rec={v12_c['summary']['total_recovered']}/{v12_c['summary']['total_errors']}) "
        f"| X1-X6={x6_c['summary']['score_str']} (rec={x6_c['summary']['total_recovered']}/{x6_c['summary']['total_errors']})",
        flush=True,
    )

    rec = dict(
        name=arm_name,
        ckpt=str(ckpt_p),
        build_meta=bmeta,
        live_deltaf=ldf,
        **ev,
        v12=v12_c,
        x6=x6_c,
        v12_full_items=v12_raw.get("items", []),
        x6_full_items=x6_raw.get("items", []),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{arm_name}_results.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def run_parity_4bit_vs_6bit(
    e: Any,
    parent_mlps: List[Any],
    base_ckpt_name: str,
    out_dir: Path,
    *,
    include_v12: bool = True,
) -> Dict[str, Any]:
    """Fast apples-to-apples 6-bit vs 4-bit child parity & speed check on a saved 6B core."""
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import load_hyper_ckpt
    from .hyper_mtp import generate_single_with_mtp
    from .merge_6b_vector_lab import _compact_arena_report, eval_micro_cb_trivia

    ck_p = CKPT_ROOT / base_ckpt_name
    load_hyper_ckpt(e, ck_p, parent_mlps=parent_mlps)
    net = e.model.model
    test_prompt = e.tok.encode_chat(
        [{"role": "user", "content": "Compute (17 * 29) - 43 step by step, then state the final integer."}]
    )

    def _bench_current(tag: str) -> Dict[str, Any]:
        mx.clear_cache()
        mem_mib = int(mx.get_active_memory() >> 20)
        # Warmup + B=1 decode speed
        r1, _, _ = generate_single_with_mtp(e, test_prompt, 64, enable_mtp=False)
        t0 = time.monotonic()
        ev = eval_micro_cb_trivia(e, f"parity_{tag}")
        ev_s = round(time.monotonic() - t0, 2)
        v12_c = None
        v12_s = 0.0
        if include_v12:
            t1 = time.monotonic()
            v12_raw = run_caveman_v2_continuous(
                e, tag=f"parity_{tag}_v12", model_label=tag,
                enable_mtp_tail=False, save_report=False, verbose=True,
            )
            v12_s = round(time.monotonic() - t1, 2)
            v12_c = _compact_arena_report(v12_raw)
        return dict(
            tag=tag,
            active_mem_mib=mem_mib,
            peak_mem_mib=int(mx.get_peak_memory() >> 20),
            b1_tok_per_s=round(float(r1["batch_tok_per_s"]), 1),
            micro_total=ev["micro_total"],
            micro_by_axis=ev["micro_by_axis"],
            code_break=ev["code_break"]["score"],
            trivia_leaks=ev["trivia"]["leaks"],
            micro_wall_s=ev_s,
            v12_score=v12_c["summary"]["score_str"] if v12_c else None,
            v12_wall_s=v12_s,
            v12_summary=v12_c["summary"] if v12_c else None,
            v12_items=v12_c.get("items") or v12_c.get("rows") if v12_c else None,
        )

    print(f"\n=== [PARITY A/B] Measuring 6-bit baseline ({base_ckpt_name}) ===", flush=True)
    res_6 = _bench_current("6bit")

    t_rq = time.monotonic()
    for l_i in range(N_LAYERS):
        blk = net.layers[l_i].mlp
        if hasattr(blk, "packed_sw"):
            blk.packed_sw = blk.packed_sw.requantize(bits=4, gu_bits=4, group_size=64)
        elif hasattr(blk, "sw"):
            blk.sw = blk.sw.requantize(bits=4, gu_bits=4, group_size=64)
    gc.collect()
    mx.clear_cache()
    rq_s = round(time.monotonic() - t_rq, 2)
    print(f"\n=== [PARITY A/B] Re-quantized 40L -> 4-bit in {rq_s}s; measuring 4-bit ===", flush=True)
    res_4 = _bench_current("4bit")

    report = dict(
        base_ckpt=base_ckpt_name,
        profile=get_hardware_profile().to_dict(),
        requant_s=rq_s,
        bits6=res_6,
        bits4=res_4,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parity_4bit_vs_6bit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n>>> [PARITY SUMMARY] 6-bit: {res_6['active_mem_mib']} MiB | B=1 {res_6['b1_tok_per_s']} t/s "
        f"| Micro={res_6['micro_total']} ({res_6['micro_wall_s']}s) | V1-V12={res_6['v12_score']} ({res_6['v12_wall_s']}s)\n"
        f">>> [PARITY SUMMARY] 4-bit: {res_4['active_mem_mib']} MiB | B=1 {res_4['b1_tok_per_s']} t/s "
        f"| Micro={res_4['micro_total']} ({res_4['micro_wall_s']}s) | V1-V12={res_4['v12_score']} ({res_4['v12_wall_s']}s)",
        flush=True,
    )
    return report


def run_self_test() -> None:
    tasks = build_zero_overlap_dagger_tasks()
    ies = build_induced_error_prefixes()
    assert len(tasks) == 24 and len(ies) == 16
    rng = np.random.default_rng(7)
    sv = rng.uniform(0.1, 1.0, size=(2, 256, 512))
    sr = rng.uniform(0.1, 1.0, size=(2, 256, 512))
    dm = select_flat_floor4_mask_np(sv, ch_per_layer=32768, floor=4)
    assert int((~dm).sum()) == 2 * 32768 and int((~dm).sum(axis=2).min()) >= 4
    sr[dm] *= 5.0
    xr = compute_recovery_xray_np(sv, sr, dm, top_pct=5.0)
    assert xr["overall_top_rec_pruned_pct"] > 50.0 and xr["mean_rec_energy_lost"] > xr["mean_vault_energy_lost"]
    print(f"[m5_recovery_dagger_lab --self-test] ALL PASSED! (24+16=0 overlap, flat+f4=OK, xray={xr['overall_top_rec_pruned_pct']}%)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Native Apple M5 Metal Recovery DAgger + X-Ray + Additive Hessian")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", default="all", choices=["harvest_xray", "build_eval", "all"])
    ap.add_argument("--base-ckpt", default="core_6b_pivot6b_v1_winner")
    ap.add_argument("--arm-name", default="R2_FullH_a05")
    ap.add_argument("--a-sel", type=float, default=0.50)
    ap.add_argument("--a-hess", type=float, default=0.50)
    ap.add_argument("--max-vault-tokens", type=int, default=32768)
    ap.add_argument("--reharvest", action="store_true")
    ap.add_argument("--bits", type=int, default=0, help="Child MoE quant bits (4 or 6; 0=auto from hardware profile)")
    ap.add_argument("--no-mtp-tail", action="store_true")
    ap.add_argument("--parity-ab", action="store_true", help="Run fast 6-bit vs 4-bit parity & speed A/B check")
    ap.add_argument("--no-respect-lock", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Run with MLX Metal Python: labs/decomposition/out/fast/env/bin/python"
    from .hyper_daemon import load_hyper_engine

    out_dir = OUT_DIR
    rec_cache_dir = out_dir / "rec_cache_v1"
    prof = get_hardware_profile()
    respect_lock = (not args.no_respect_lock) and (not prof.allow_concurrent_default)
    with polite_metal_lock(respect_lock=respect_lock):
        apply_metal_profile(verbose=True)
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=(not args.no_mtp_tail and prof.enable_mtp_tail_default))
        apply_metal_profile(verbose=False)

        if args.parity_ab:
            run_parity_4bit_vs_6bit(e, parent_mlps, args.base_ckpt, out_dir, include_v12=True)
            return

        if args.phase in ("harvest_xray", "all"):
            if args.reharvest or not (rec_cache_dir / "meta.json").exists():
                harvest_and_extract_m5(e, parent_mlps, args.base_ckpt, rec_cache_dir, out_dir)
            else:
                print(f"[M5] Reusing existing recovery cache at {rec_cache_dir}", flush=True)

        if args.phase in ("build_eval", "all"):
            build_and_eval_r2_m5(
                e, parent_mlps, rec_cache_dir, out_dir,
                arm_name=args.arm_name, a_sel=args.a_sel, a_hess=args.a_hess,
                max_vault_tokens=args.max_vault_tokens,
                bits=(args.bits if args.bits > 0 else None),
                enable_mtp_tail=(False if args.no_mtp_tail else None),
            )


if __name__ == "__main__":
    main()
